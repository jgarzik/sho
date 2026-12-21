use super::{CompileError, FuncCompiler, VMCTX, check_compile_budget, emit_call_helper};
use crate::binary::{GcInstr, StorageType, ValType};
use crate::gc::TAG_I31;
use crate::runtime::{NULL_REF, RuntimeHelpers, StoreRuntime, VmCtx, encode_heap_type_imm};
use crate::trap::TrapCode;
use crate::x64::{Cc, Reg, Xmm};
use std::mem::offset_of;

impl<'a> FuncCompiler<'a> {
    pub(super) fn emit_gc(&mut self, gc: GcInstr) -> Result<(), CompileError> {
        match gc {
            GcInstr::StructNew(type_idx) => {
                let fields = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields
                    .as_slice();
                let n = fields.len();
                self.flush_all();
                let base = self.vstack.len() - n;
                if n > 0 {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    for (i, f) in fields.iter().enumerate() {
                        if f.storage == StorageType::Val(ValType::V128) {
                            self.asm
                                .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                            self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                        } else {
                            self.asm
                                .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                            self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                        }
                        if (i & 63) == 63 {
                            check_compile_budget(self.asm, self.config)?;
                        }
                    }
                }
                self.truncate_stack(base);
                self.reg_in_use = 0;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_struct_new), base);
                self.push_rax_result_gc(true);
            }
            GcInstr::StructNewDefault(type_idx) => {
                self.flush_all();
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_struct_new_default),
                    live,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::StructGet {
                type_idx,
                field_idx,
            } => {
                let storage = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields[field_idx as usize]
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get));
                if storage == StorageType::Val(ValType::V128) {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_rets) as i32,
                    );
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.storage_is_gc(storage);
                    self.push_rax_result_gc(is_gc);
                }
            }
            GcInstr::StructGetS {
                type_idx,
                field_idx,
            } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get_s));
                self.push_rax_result();
            }
            GcInstr::StructGetU {
                type_idx,
                field_idx,
            } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get_u));
                self.push_rax_result();
            }
            GcInstr::StructSet {
                type_idx,
                field_idx,
            } => {
                let storage = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields[field_idx as usize]
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    self.asm.xor_rr32(Reg::R8, Reg::R8);
                } else {
                    self.pop_slot64(Reg::R8);
                }
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_set));
            }
            GcInstr::ArrayNew(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.pop_slot32(Reg::Rdx); // len
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R10,
                    Reg::R10,
                    offset_of!(StoreRuntime, call_args) as i32,
                );
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    self.pop_slot64(Reg::Rax);
                    self.asm.store64(Reg::R10, 0, Reg::Rax);
                }
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewDefault(type_idx) => {
                self.flush_all();
                self.pop_slot32(Reg::Rdx); // len
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_array_new_default),
                    live,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewFixed { type_idx, len } => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                let n = len as usize;
                self.flush_all();
                let base = self.vstack.len() - n;
                if n > 0 {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    let is_v128 = storage == StorageType::Val(ValType::V128);
                    if n >= 4 {
                        // Emit a compact loop so large `array.new_fixed` literals
                        // stay O(1) in emitted machine code size.
                        let stride = self.slot_bytes() as i32;
                        self.asm.lea_mem(Reg::R11, Reg::Rbp, self.stack_off(base));
                        self.asm.mov_ri32(Reg::Rcx, len);
                        let loop_lbl = self.asm.label();
                        self.asm.bind(loop_lbl);
                        if is_v128 {
                            self.asm.movdqu_xm(Xmm::Xmm0, Reg::R11, 0);
                            self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                        } else {
                            self.asm.load64(Reg::Rax, Reg::R11, 0);
                            self.asm.store64(Reg::R10, 0, Reg::Rax);
                        }
                        self.asm.sub_ri64(Reg::R11, stride);
                        self.asm.add_ri64(Reg::R10, 16);
                        self.asm.sub_ri64(Reg::Rcx, 1);
                        self.asm.jcc(Cc::Ne, loop_lbl);
                    } else {
                        for i in 0..n {
                            if is_v128 {
                                self.asm
                                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                                self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                            } else {
                                self.asm
                                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                                self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                            }
                        }
                    }
                }
                self.truncate_stack(base);
                self.reg_in_use = 0;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, len);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_array_new_fixed),
                    base,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewData { type_idx, data_idx } => {
                self.flush_all();
                self.pop_slot32(Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // data_off
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, data_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new_data), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewElem { type_idx, elem_idx } => {
                self.flush_all();
                self.pop_slot32(Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // elem_off
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, elem_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new_elem), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayGet(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get));
                if storage == StorageType::Val(ValType::V128) {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_rets) as i32,
                    );
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.storage_is_gc(storage);
                    self.push_rax_result_gc(is_gc);
                }
            }
            GcInstr::ArrayGetS(type_idx) => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get_s));
                self.push_rax_result();
            }
            GcInstr::ArrayGetU(type_idx) => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get_u));
                self.push_rax_result();
            }
            GcInstr::ArraySet(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    self.asm.xor_rr32(Reg::R8, Reg::R8);
                } else {
                    self.pop_slot64(Reg::R8);
                }
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_set));
            }
            GcInstr::ArrayLen => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_len));
                self.push_rax_result();
            }
            GcInstr::ArrayFill(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R8); // len
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R10,
                    Reg::R10,
                    offset_of!(StoreRuntime, call_args) as i32,
                );
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    self.pop_slot64(Reg::Rax);
                    self.asm.store64(Reg::R10, 0, Reg::Rax);
                }
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_fill));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayCopy { .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot64(Reg::Rcx); // src_ref
                self.pop_slot32(Reg::Rdx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_copy));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayInitData { data_idx, .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, data_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_init_data));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayInitElem { elem_idx, .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, elem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_init_elem));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::RefTest(rt) => {
                self.flush_all();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, u32::from(rt.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(rt.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                self.push_rax_result();
            }
            GcInstr::RefCast(rt) => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(rt.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(rt.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let ok = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::CastFailure);
                self.asm.bind(ok);
                let is_gc = self.val_is_gc(ValType::Ref(rt));
                self.vstack.set_top_gc(is_gc);
            }
            GcInstr::BrOnCast { label_idx, to, .. } => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(to.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(to.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let skip = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::E, skip);
                self.emit_branch(label_idx);
                self.asm.bind(skip);
            }
            GcInstr::BrOnCastFail { label_idx, to, .. } => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(to.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(to.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let skip = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::Ne, skip);
                self.emit_branch(label_idx);
                self.asm.bind(skip);
            }
            GcInstr::AnyConvertExtern | GcInstr::ExternConvertAny => {
                // Disjoint self-identifying RawVal tags make any <-> extern a zero-instruction no-op.
                self.vstack.set_top_gc(true);
            }
            GcInstr::RefI31 => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, false);
                self.asm.and_ri32(r, 0x7fff_ffff);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, TAG_I31);
                self.asm.or_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg_gc(r, true);
            }
            GcInstr::I31GetS => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullI31Reference);
                self.asm.bind(ok);
                self.asm.shl_ri32(r, 1);
                self.asm.sar_ri32(r, 1);
                self.push_reg(r);
            }
            GcInstr::I31GetU => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullI31Reference);
                self.asm.bind(ok);
                self.asm.and_ri32(r, 0x7fff_ffff);
                self.push_reg(r);
            }
        }
        Ok(())
    }
}
