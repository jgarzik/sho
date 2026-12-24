//! Inline WebAssembly element load/store fast paths for dense `Array` and
//! numeric `%TypedArray%` objects, plus per-module shared `$__ta_get` /
//! `$__ta_set` helper builders.

use crate::value::{TAG_OBJECT, V_EMPTY, V_I32_LO, V_INT_BIAS, V_INT_LO, V_TAG_BASE};
use crate::wasm_emit::{FuncBody, FuncSig, WasmType};

use super::{FuncCompiler, ModuleCompiler, P_RT, SymRef, V_POLY_THROW};

/// Canonical positive quiet NaN bit pattern safe under NaN-boxing (`< V_TAG_BASE`).
const CANONICAL_NAN_BITS: i64 = 0x7FF8_0000_0000_0000u64 as i64;

impl<'a> ModuleCompiler<'a> {
    /// Reserves (once per module) the internal TypedArray element-read helper
    /// `(obj_ptr: i32, idx: i32) -> i64` returning the NaN-boxed element value
    /// for numeric kinds `0..=8` or `V_EMPTY` to fall back to `js_rt_get_elem`.
    pub(super) fn ensure_ta_get(&mut self) -> usize {
        if let Some(idx) = self.ta_get_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ta_get_fn = Some(idx);
        idx
    }

    /// Reserves (once per module) the internal TypedArray element-write helper
    /// `(obj_ptr: i32, idx: i32, val: i64) -> i32` returning `1` when stored
    /// inline or `0` to fall back to `js_rt_set_elem`.
    pub(super) fn ensure_ta_set(&mut self) -> usize {
        if let Some(idx) = self.ta_set_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32, WasmType::I64],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ta_set_fn = Some(idx);
        idx
    }

    /// Finalizes the per-module `$__ta_get` and `$__ta_set` bodies if reserved.
    pub(super) fn finish_ta_helpers(&mut self) {
        if let Some(def_idx) = self.ta_get_fn {
            let body = self.build_ta_get_body();
            self.wasm.set_defined_func_body(def_idx, body);
        }
        if let Some(def_idx) = self.ta_set_fn {
            let body = self.build_ta_set_body();
            self.wasm.set_defined_func_body(def_idx, body);
        }
    }

    /// Builds `$__ta_get(obj_ptr: i32, idx: i32) -> i64`.
    /// Caller guarantees `kind_tag == OBJ_KIND_TYPED_ARRAY` and `0 <= idx < live_len`,
    /// which guarantees `data_ptr != null` and in-bounds access.
    pub(super) fn build_ta_get_body(&self) -> FuncBody {
        let mut b = FuncBody::new();
        let l_ptr = b.add_local(2, WasmType::I32);
        let l_f64 = b.add_local(2, WasmType::F64);

        b.local_get(0);
        b.i32_load(2, crate::gc::OBJ_OFF_TA_DATA_PTR);
        b.local_set(l_ptr);

        // 9 nested blocks: 0=$i8, 1=$u8/$u8c, 2=$i16, 3=$u16, 4=$i32, 5=$u32,
        // 6=$f32, 7=$f64, 8=$fallback (Float16/BigInt64/BigUint64).
        for _ in 0..9 {
            b.block_void();
        }
        b.local_get(0);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_TA_KIND);
        b.br_table(&[0, 1, 1, 2, 3, 4, 5, 6, 7], 8);
        b.end(); // 0: Int8
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_add();
        b.i32_load8_s(0, 0);
        b.i64_extend_i32_s();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 1: Uint8 / Uint8Clamped
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_add();
        b.i32_load8_u(0, 0);
        b.i64_extend_i32_u();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 2: Int16
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(1);
        b.i32_shl();
        b.i32_add();
        b.i32_load16_s(0, 0);
        b.i64_extend_i32_s();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 3: Uint16
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(1);
        b.i32_shl();
        b.i32_add();
        b.i32_load16_u(0, 0);
        b.i64_extend_i32_u();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 4: Int32
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(2);
        b.i32_shl();
        b.i32_add();
        b.i32_load(0, 0);
        b.i64_extend_i32_s();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 5: Uint32 (fits exactly in Int50!)
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(2);
        b.i32_shl();
        b.i32_add();
        b.i32_load(0, 0);
        b.i64_extend_i32_u();
        b.i64_const(V_INT_BIAS as i64);
        b.i64_add();
        b.return_op();

        b.end(); // 6: Float32 (canonicalize NaN)
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(2);
        b.i32_shl();
        b.i32_add();
        b.f32_load(0, 0);
        b.f64_promote_f32();
        b.local_tee(l_f64);
        b.i64_reinterpret_f64();
        b.i64_const(CANONICAL_NAN_BITS);
        b.local_get(l_f64);
        b.local_get(l_f64);
        b.f64_eq();
        b.select();
        b.return_op();

        b.end(); // 7: Float64 (canonicalize NaN)
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.f64_load(0, 0);
        b.local_tee(l_f64);
        b.i64_reinterpret_f64();
        b.i64_const(CANONICAL_NAN_BITS);
        b.local_get(l_f64);
        b.local_get(l_f64);
        b.f64_eq();
        b.select();
        b.return_op();

        b.end(); // 8: fallback (Float16 / BigInt64 / BigUint64)
        b.i64_const(V_EMPTY as i64);
        b
    }

    /// Builds `$__ta_set(obj_ptr: i32, idx: i32, val: i64) -> i32`.
    /// Caller guarantees `kind_tag == OBJ_KIND_TYPED_ARRAY` and `0 <= idx < live_len`.
    pub(super) fn build_ta_set_body(&self) -> FuncBody {
        let mut b = FuncBody::new();
        let l_ptr = b.add_local(3, WasmType::I32);
        let l_kind = b.add_local(3, WasmType::I32);
        let l_i32 = b.add_local(3, WasmType::I32);
        let l_f64 = b.add_local(3, WasmType::F64);
        let l_i64 = b.add_local(3, WasmType::I64);

        b.local_get(0);
        b.i32_load(2, crate::gc::OBJ_OFF_TA_DATA_PTR);
        b.local_set(l_ptr);

        b.local_get(0);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_TA_KIND);
        b.local_tee(l_kind);

        // Integer kinds 0..=6: Int8(0), Uint8(1), Uint8Clamped(2), Int16(3), Uint16(4), Int32(5), Uint32(6).
        b.i32_const(6);
        b.i32_le_u();
        b.if_void();

        // Special-case Uint8Clamped (kind == 2): fast-path boxed Int50 only; let f64
        // fall back for exact ECMA-262 round-half-to-even.
        b.local_get(l_kind);
        b.i32_const(2);
        b.i32_eq();
        b.if_void();
        b.local_get(2);
        b.i64_const(V_INT_LO as i64);
        b.i64_ge_u();
        b.if_void();
        b.local_get(2);
        b.i64_const(V_INT_BIAS as i64);
        b.i64_sub();
        b.local_tee(l_i64);
        b.i64_const(0);
        b.i64_lt_s();
        b.if_void();
        b.i32_const(0);
        b.local_set(l_i32);
        b.else_op();
        b.local_get(l_i64);
        b.i64_const(255);
        b.i64_gt_s();
        b.if_void();
        b.i32_const(255);
        b.local_set(l_i32);
        b.else_op();
        b.local_get(l_i64);
        b.i32_wrap_i64();
        b.local_set(l_i32);
        b.end();
        b.end();
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_add();
        b.local_get(l_i32);
        b.i32_store8(0, 0);
        b.i32_const(1);
        b.return_op();
        b.end();
        b.i32_const(0);
        b.return_op();
        b.end(); // end Uint8Clamped

        // Non-clamped integer kinds: extract exact low 32 bits from Int50 or in-range f64.
        b.local_get(2);
        b.i64_const(V_INT_LO as i64);
        b.i64_ge_u();
        b.if_void();
        b.local_get(2);
        b.i64_const(V_INT_BIAS as i64);
        b.i64_sub();
        b.i32_wrap_i64();
        b.local_set(l_i32);
        b.else_op();
        b.local_get(2);
        b.i64_const(V_TAG_BASE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(2);
        b.f64_reinterpret_i64();
        b.local_tee(l_f64);
        b.f64_const(-2147483648.0);
        b.f64_ge();
        b.local_get(l_f64);
        b.f64_const(4294967296.0);
        b.f64_lt();
        b.i32_and();
        b.if_void();
        b.local_get(l_f64);
        b.i64_trunc_f64_s();
        b.i32_wrap_i64();
        b.local_set(l_i32);
        b.else_op();
        b.i32_const(0);
        b.return_op();
        b.end();
        b.else_op();
        b.i32_const(0);
        b.return_op();
        b.end();
        b.end();

        // Store width: 0..=1 -> 1B, 3..=4 -> 2B, 5..=6 -> 4B.
        b.local_get(l_kind);
        b.i32_const(1);
        b.i32_le_u();
        b.if_void();
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_add();
        b.local_get(l_i32);
        b.i32_store8(0, 0);
        b.i32_const(1);
        b.return_op();
        b.end();

        b.local_get(l_kind);
        b.i32_const(4);
        b.i32_le_u();
        b.if_void();
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(1);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_i32);
        b.i32_store16(0, 0);
        b.i32_const(1);
        b.return_op();
        b.end();

        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(2);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_i32);
        b.i32_store(0, 0);
        b.i32_const(1);
        b.return_op();

        b.end(); // end kind <= 6

        // Float kinds: Float32 (7) and Float64 (8).
        b.local_get(l_kind);
        b.i32_const(8);
        b.i32_le_u();
        b.if_void();
        b.local_get(2);
        b.i64_const(V_TAG_BASE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(2);
        b.f64_reinterpret_i64();
        b.local_set(l_f64);
        b.else_op();
        b.local_get(2);
        b.i64_const(V_INT_LO as i64);
        b.i64_ge_u();
        b.if_void();
        b.local_get(2);
        b.i64_const(V_INT_BIAS as i64);
        b.i64_sub();
        b.f64_convert_i64_s();
        b.local_set(l_f64);
        b.else_op();
        b.i32_const(0);
        b.return_op();
        b.end();
        b.end();

        b.local_get(l_kind);
        b.i32_const(7);
        b.i32_eq();
        b.if_void();
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(2);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_f64);
        b.f32_demote_f64();
        b.f32_store(0, 0);
        b.else_op();
        b.local_get(l_ptr);
        b.local_get(1);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_f64);
        b.f64_store(0, 0);
        b.end();
        b.i32_const(1);
        b.return_op();
        b.end();

        // Fallback (Float16 / BigInt64 / BigUint64).
        b.i32_const(0);
        b
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    /// Emits the inline TypedArray element-read branch inside an already-opened
    /// `if (obj is TAG_OBJECT)` block (where `self.l_tmp_i32_a` holds `obj_ptr`,
    /// `idx_local_i64` holds the non-negative `i64` index, and `$done` is at
    /// branch depth `done_depth` from inside the `if (kind == TYPED_ARRAY && idx < live_len)`).
    pub(super) fn emit_typed_array_get_branch(
        &mut self,
        idx_local_i64: u32,
        dst_loc: Option<u32>,
        dst_slot: Option<u32>,
        done_depth: u32,
    ) {
        let ta_get = self.mc.ensure_ta_get();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_TYPED_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(idx_local_i64);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_TA_LIVE_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.call_defined(ta_get);
        if let Some(loc) = dst_loc {
            self.body.local_tee(loc);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.br_if(done_depth);
        } else if let Some(slot) = dst_slot {
            self.body.local_tee(self.l_tmp_i64_b);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_b);
            self.body.i64_store(3, slot * 8);
            self.body.br(done_depth + 1);
            self.body.end();
        }
        self.body.end();
    }

    /// Emits the inline TypedArray element-write branch inside an already-opened
    /// `if (obj is TAG_OBJECT)` block (where `self.l_tmp_i32_a` holds `obj_ptr`,
    /// `idx_local_i64` holds the non-negative `i64` index, `val_loc` holds the
    /// value to write, and `$done` is at `done_depth`).
    pub(super) fn emit_typed_array_set_branch(
        &mut self,
        idx_local_i64: u32,
        val_loc: u32,
        done_depth: u32,
    ) {
        let ta_set = self.mc.ensure_ta_set();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_TYPED_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(idx_local_i64);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_TA_LIVE_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.local_get(val_loc);
        self.body.call_defined(ta_set);
        self.body.br_if(done_depth);

        self.body.end();
    }

    /// Dense-array and TypedArray GET fast path when `idx_val` is already an unboxed signed `i64`.
    pub(super) fn emit_get_elem_fast_int_val(&mut self, obj_val: u32, idx_val: u32, res_loc: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetElem);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(idx_val);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_get_body(idx_val, Some(res_loc), None);

        self.body.else_op();
        self.emit_typed_array_get_branch(idx_val, Some(res_loc), None, 3);
        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(idx_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Dense-array and TypedArray SET fast path when `idx_val` is already an unboxed signed `i64`.
    pub(super) fn emit_set_elem_fast_int_val(&mut self, obj_val: u32, idx_val: u32, val_loc: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
        self.body.i32_const(0xFF00_00FFu32 as i32);
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(idx_val);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_set_body(idx_val, val_loc);

        self.body.else_op();
        self.emit_typed_array_set_branch(idx_val, val_loc, 3);
        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let val_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(idx_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, val_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(val_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Dense-array and TypedArray GET fast path when `key_f` is an unboxed `f64`
    /// (e.g. a dynamic-bound `for` loop counter). Exact non-negative u32 integers
    /// dispatch directly to [`Self::emit_get_elem_fast_int_val`].
    pub(super) fn emit_get_elem_fast_f64_val(&mut self, obj_val: u32, key_f: u32, res_loc: u32) {
        let key_i64 = self.alloc_i64_temp();
        self.body.local_get(key_f);
        self.body.f64_const(0.0);
        self.body.f64_ge();
        self.body.local_get(key_f);
        self.body.f64_const(4_294_967_296.0);
        self.body.f64_lt();
        self.body.i32_and();
        self.body.local_get(key_f);
        self.body.f64_trunc();
        self.body.local_get(key_f);
        self.body.f64_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(key_f);
        self.body.i64_trunc_f64_s();
        self.body.local_set(key_i64);
        self.emit_get_elem_fast_int_val(obj_val, key_i64, res_loc);
        self.body.else_op();
        self.body.local_get(key_f);
        self.body.i64_reinterpret_f64();
        self.body.local_set(key_i64);
        self.emit_get_elem_fast_val(obj_val, key_i64, res_loc);
        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(key_i64);
    }

    /// Dense-array and TypedArray SET fast path when `key_f` is an unboxed `f64`.
    pub(super) fn emit_set_elem_fast_f64_val(&mut self, obj_val: u32, key_f: u32, val_loc: u32) {
        let key_i64 = self.alloc_i64_temp();
        self.body.local_get(key_f);
        self.body.f64_const(0.0);
        self.body.f64_ge();
        self.body.local_get(key_f);
        self.body.f64_const(4_294_967_296.0);
        self.body.f64_lt();
        self.body.i32_and();
        self.body.local_get(key_f);
        self.body.f64_trunc();
        self.body.local_get(key_f);
        self.body.f64_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(key_f);
        self.body.i64_trunc_f64_s();
        self.body.local_set(key_i64);
        self.emit_set_elem_fast_int_val(obj_val, key_i64, val_loc);
        self.body.else_op();
        self.body.local_get(key_f);
        self.body.i64_reinterpret_f64();
        self.body.local_set(key_i64);
        self.emit_set_elem_fast_val(obj_val, key_i64, val_loc);
        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(key_i64);
    }

    /// Dense-array and TypedArray GET fast path for boxed `key_val`.
    pub(super) fn emit_get_elem_fast_val(&mut self, obj_val: u32, key_val: u32, res_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_get_body(self.l_tmp_i64_a, Some(res_loc), None);

        self.body.else_op();
        self.emit_typed_array_get_branch(self.l_tmp_i64_a, Some(res_loc), None, 3);
        self.body.end();
        self.body.end();

        // Out-of-line cold fallback (zero caller shadow slots).
        let slow = self.mc.ensure_get_elem_slow();
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.local_get(key_val);
        self.body.call_defined(slow);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_const(V_POLY_THROW as i64);
        self.body.i64_eq();
        self.emit_check_throw();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.local_set(res_loc);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Dense-array and TypedArray SET fast path for boxed `key_val`.
    pub(super) fn emit_set_elem_fast_val(&mut self, obj_val: u32, key_val: u32, val_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
        self.body.i32_const(0xFF00_00FFu32 as i32);
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_set_body(self.l_tmp_i64_a, val_loc);

        self.body.else_op();
        self.emit_typed_array_set_branch(self.l_tmp_i64_a, val_loc, 3);
        self.body.end();
        self.body.end();

        // Out-of-line cold fallback (zero caller shadow slots).
        let slow = self.mc.ensure_set_elem_slow();
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.local_get(key_val);
        self.body.local_get(val_loc);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call_defined(slow);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits the inline element-read body for dense `ARRAY_ELEM_I32` (4-byte,
    /// hole-free) and `ARRAY_ELEM_BOXED`/`ARRAY_ELEM_F64` (8-byte + non-hole
    /// check). Expects `self.l_tmp_i32_a` to hold `obj_ptr`, `idx_local_i64`
    /// to hold a bounds-checked index `< arr.len`, and `$done` at branch depth 2.
    pub(super) fn emit_dense_array_get_body(
        &mut self,
        idx_local_i64: u32,
        dst_loc: Option<u32>,
        dst_slot: Option<u32>,
    ) {
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
        self.body.i32_eq();
        self.body.if_void();
        if dst_slot.is_some() {
            self.body.local_get(self.l_faddr);
        }
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(2);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, 0);
        self.body.i64_extend_i32_s();
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        if let Some(loc) = dst_loc {
            self.body.local_set(loc);
        } else if let Some(slot) = dst_slot {
            self.body.i64_store(3, slot * 8);
        }
        self.body.br(3);
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i64_load(3, 0);
        if let Some(loc) = dst_loc {
            self.body.local_tee(loc);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.br_if(3);
        } else if let Some(slot) = dst_slot {
            self.body.local_tee(self.l_tmp_i64_b);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_b);
            self.body.i64_store(3, slot * 8);
            self.body.br(4);
            self.body.end();
        }
        self.body.end();
    }

    /// Emits the inline element-write body for dense `ARRAY_ELEM_I32`,
    /// `ARRAY_ELEM_BOXED`, and `ARRAY_ELEM_F64`. Falls through to `js_rt_set_elem`
    /// on holes or representation transitions (`I32 -> F64 -> BOXED`).
    /// Expects `self.l_tmp_i32_a` to hold `obj_ptr`, `idx_local_i64` to hold a
    /// bounds-checked index `< arr.len`, `val_loc` to hold the value, and `$done`
    /// at branch depth 2.
    pub(super) fn emit_dense_array_set_body(&mut self, idx_local_i64: u32, val_loc: u32) {
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
        self.body.i32_eq();
        self.body.if_void();
        // `ARRAY_ELEM_I32`: direct 4-byte store iff `val_loc` is exact signed `i32` (no hole check).
        self.body.local_get(val_loc);
        self.body.i64_const(V_I32_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(0x1_0000_0000u64 as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(2);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i32_wrap_i64();
        self.body.i32_store(2, 0);
        self.body.br(4);
        self.body.end();
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_eqz(); // ARRAY_ELEM_BOXED == 0
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i64_load(3, 0);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.emit_obj_gc_barrier_ptr(self.l_tmp_i32_a, val_loc);
        self.body.br(5);
        self.body.end();
        self.body.else_op();
        // `ARRAY_ELEM_F64`: direct 8-byte store for raw `f64` or converted `Int50` (no hole check).
        self.body.local_get(val_loc);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(5);
        self.body.else_op();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        self.body.f64_store(3, 0);
        self.body.br(6);
        self.body.end();
        self.body.end();
        self.body.end();
        self.body.end();
    }

    /// Emits an inline read of a top-level global lexical cell (`Runtime::global_lex_cells`)
    /// into `res_loc`, falling back to `js_rt_global_get` on TDZ (`V_EMPTY`),
    /// undeclared cells, or `vm.runInContext` sandbox swaps (`global_lex_len == 0`).
    pub(super) fn emit_global_lex_get_val(&mut self, sym: SymRef, cell_idx: u32, res_loc: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GlobalGet);
        let byte_off = cell_idx * crate::gc::GLOBAL_LEX_CELL_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.i32_const(cell_idx as i32);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_LEN);
        self.body.i32_lt_u();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_PTR);
        self.body
            .i64_load(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.local_tee(res_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.br_if(1);

        self.body.end();

        let mark = self.save_temps();
        let dst_slot = self.alloc_slot();
        self.body.local_get(P_RT);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline write of `val_loc` into a mutable top-level global lexical
    /// cell (`flags == GLOBAL_LEX_LET` and `val != V_EMPTY`), falling back to
    /// `js_rt_global_set` on `const` TypeError, TDZ, undeclared cells, or
    /// `vm.runInContext`.
    pub(super) fn emit_global_lex_set_val(&mut self, sym: SymRef, cell_idx: u32, val_loc: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GlobalSet);
        let byte_off = cell_idx * crate::gc::GLOBAL_LEX_CELL_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.i32_const(cell_idx as i32);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_LEN);
        self.body.i32_lt_u();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_PTR);
        self.body.local_tee(self.l_tmp_i32_a);
        self.body
            .i64_load(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.local_get(self.l_tmp_i32_a);
        self.body
            .i32_load(2, byte_off + crate::gc::GLOBAL_LEX_OFF_FLAGS);
        self.body.i32_const(crate::gc::GLOBAL_LEX_LET as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(val_loc);
        self.body
            .i64_store(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.br(2);

        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let src_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, src_slot * 8);
        self.body.local_get(P_RT);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(src_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }
}
