//! Polymorphic property inline-cache (IC) stub builders and slot-based
//! monomorphic property/element fast-path emitters.

use crate::value::{
    TAG_OBJECT, TAG_STRING, V_EMPTY, V_GC_LO, V_GC_RANGE, V_INT_BIAS, V_INT_LO, V_TAG_BASE,
    V_UNDEFINED,
};
use crate::wasm_emit::{FuncBody, FuncSig, WasmType};

use super::{
    FuncCompiler, JS_PARAM_COUNT, ModuleCompiler, P_ARGC, P_ARGS, P_ENV, P_RET_THIS, P_RT, SymRef,
    V_POLY_THROW,
};

/// Emits a guarded shadow-stack frame push of `slots` entries into `l_sp`
/// (old `shadow_len`), `l_tmp` (`l_sp + slots`), and `l_tmp2` (`shadow_ptr + l_sp * 8`).
/// Calls `f_overflow` and executes `on_overflow` if capacity is exceeded.
fn emit_helper_shadow_push(
    b: &mut FuncBody,
    f_overflow: u32,
    slots: u32,
    l_sp: u32,
    l_tmp: u32,
    l_tmp2: u32,
    on_overflow: impl FnOnce(&mut FuncBody),
) {
    const P_RT_H: u32 = 0;
    b.local_get(P_RT_H);
    b.i32_load(2, 0);
    b.local_tee(l_sp);
    b.i32_const(slots as i32);
    b.i32_add();
    b.local_tee(l_tmp);
    b.local_get(P_RT_H);
    b.i32_load(2, 4);
    b.i32_gt_u();
    b.local_get(l_tmp);
    b.local_get(l_sp);
    b.i32_lt_u();
    b.i32_or();
    b.if_void();
    b.local_get(P_RT_H);
    b.call_no_inval(f_overflow);
    on_overflow(b);
    b.return_op();
    b.end();

    b.local_get(P_RT_H);
    b.i32_load(2, 8);
    b.local_get(l_sp);
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_set(l_tmp2);
}

impl<'a> ModuleCompiler<'a> {
    pub(super) fn ensure_to_f64_slow(&mut self) -> usize {
        if let Some(idx) = self.to_f64_slow_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I64],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.to_f64_slow_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_binop_slow(&mut self) -> usize {
        if let Some(idx) = self.binop_slow_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32, WasmType::I64, WasmType::I64],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.binop_slow_fn = Some(idx);
        idx
    }

    pub(super) fn finish_ic_helpers(&mut self) {
        if let Some(d) = self.ic_get_poly_fn {
            let b = self.build_ic_get_poly_body();
            self.wasm.set_defined_func_body(d, b);
        }
        if let Some(d) = self.ic_set_poly_fn {
            let b = self.build_ic_set_poly_body();
            self.wasm.set_defined_func_body(d, b);
        }
        if let Some(d) = self.to_f64_slow_fn {
            let b = self.build_to_f64_slow_body();
            self.wasm.set_defined_func_body(d, b);
        }
        if let Some(d) = self.binop_slow_fn {
            let b = self.build_binop_slow_body();
            self.wasm.set_defined_func_body(d, b);
        }
        if let Some(d) = self.get_elem_slow_fn {
            let b = self.build_get_elem_slow_body();
            self.wasm.set_defined_func_body(d, b);
        }
        if let Some(d) = self.set_elem_slow_fn {
            let b = self.build_set_elem_slow_body();
            self.wasm.set_defined_func_body(d, b);
        }
    }

    pub(super) fn ensure_lazy_enter(&mut self) -> usize {
        if let Some(idx) = self.lazy_enter_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.lazy_enter_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_get_elem_slow(&mut self) -> usize {
        if let Some(idx) = self.get_elem_slow_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I64, WasmType::I64],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.get_elem_slow_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_set_elem_slow(&mut self) -> usize {
        if let Some(idx) = self.set_elem_slow_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![
                WasmType::I32,
                WasmType::I64,
                WasmType::I64,
                WasmType::I64,
                WasmType::I32,
            ],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.set_elem_slow_fn = Some(idx);
        idx
    }

    /// Out-of-line `ToNumber` helper `(rt, val) -> i64` returning the IEEE-754
    /// `f64` bit pattern (`< V_TAG_BASE`) on success or `V_POLY_THROW` on throw.
    pub(super) fn build_to_f64_slow_body(&mut self) -> FuncBody {
        let f_unary = self.import_rt(crate::rt_abi::RtFn::Unary);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_VAL: u32 = 1;

        let mut b = FuncBody::new();
        let l_sp = b.add_local(2, WasmType::I32);
        let l_tmp = b.add_local(2, WasmType::I32);
        let l_base = b.add_local(2, WasmType::I32);
        let l_err = b.add_local(2, WasmType::I32);
        let l_res = b.add_local(2, WasmType::I64);

        emit_helper_shadow_push(&mut b, f_overflow, 2, l_sp, l_tmp, l_base, |b| {
            b.i64_const(V_POLY_THROW as i64);
        });
        b.local_get(l_base);
        b.local_get(P_VAL);
        b.i64_store(3, 0);
        b.local_get(l_base);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.i32_const(crate::abi::UNOP_POS as i32);
        b.local_get(l_sp);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.call(f_unary);
        b.local_set(l_err);

        b.local_get(l_base);
        b.i64_load(3, 8);
        b.local_set(l_res);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_err);
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();

        // Convert the numeric `JsValue` (raw `f64` or `Int50`) to raw IEEE-754 `f64` bits.
        b.local_get(l_res);
        b.i64_const(V_TAG_BASE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(l_res);
        b.return_op();
        b.end();

        b.local_get(l_res);
        b.i64_const(V_INT_LO as i64);
        b.i64_ge_u();
        b.if_void();
        b.local_get(l_res);
        b.i64_const(V_INT_BIAS as i64);
        b.i64_sub();
        b.f64_convert_i64_s();
        b.i64_reinterpret_f64();
        b.return_op();
        b.end();

        b.i64_const(f64::NAN.to_bits() as i64);
        b
    }

    /// Out-of-line `RtFn::Binop` helper `(rt, code, l, r) -> i64` returning the
    /// result `JsValue` on success or `V_POLY_THROW` on throw.
    pub(super) fn build_binop_slow_body(&mut self) -> FuncBody {
        let f_binop = self.import_rt(crate::rt_abi::RtFn::Binop);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_CODE: u32 = 1;
        const P_L: u32 = 2;
        const P_R: u32 = 3;

        let mut b = FuncBody::new();
        let l_sp = b.add_local(4, WasmType::I32);
        let l_tmp = b.add_local(4, WasmType::I32);
        let l_base = b.add_local(4, WasmType::I32);
        let l_err = b.add_local(4, WasmType::I32);
        let l_res = b.add_local(4, WasmType::I64);

        emit_helper_shadow_push(&mut b, f_overflow, 3, l_sp, l_tmp, l_base, |b| {
            b.i64_const(V_POLY_THROW as i64);
        });
        b.local_get(l_base);
        b.local_get(P_L);
        b.i64_store(3, 0);
        b.local_get(l_base);
        b.local_get(P_R);
        b.i64_store(3, 8);
        b.local_get(l_base);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 16);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.local_get(P_CODE);
        b.local_get(l_sp);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.local_get(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.call(f_binop);
        b.local_set(l_err);

        b.local_get(l_base);
        b.i64_load(3, 16);
        b.local_set(l_res);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_err);
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_res);
        b
    }

    /// Out-of-line `RtFn::GetElem` helper `(rt, obj, key) -> i64` returning the
    /// element `JsValue` on success or `V_POLY_THROW` on throw.
    pub(super) fn build_get_elem_slow_body(&mut self) -> FuncBody {
        let f_get = self.import_rt(crate::rt_abi::RtFn::GetElem);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_OBJ: u32 = 1;
        const P_KEY: u32 = 2;

        let mut b = FuncBody::new();
        let l_sp = b.add_local(3, WasmType::I32);
        let l_tmp = b.add_local(3, WasmType::I32);
        let l_base = b.add_local(3, WasmType::I32);
        let l_err = b.add_local(3, WasmType::I32);
        let l_res = b.add_local(3, WasmType::I64);

        emit_helper_shadow_push(&mut b, f_overflow, 3, l_sp, l_tmp, l_base, |b| {
            b.i64_const(V_POLY_THROW as i64);
        });
        b.local_get(l_base);
        b.local_get(P_OBJ);
        b.i64_store(3, 0);
        b.local_get(l_base);
        b.local_get(P_KEY);
        b.i64_store(3, 8);
        b.local_get(l_base);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 16);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.local_get(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.call(f_get);
        b.local_set(l_err);

        b.local_get(l_base);
        b.i64_load(3, 16);
        b.local_set(l_res);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_err);
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_res);
        b
    }

    /// Out-of-line `RtFn::SetElem` helper `(rt, obj, key, val, strict) -> i32`.
    pub(super) fn build_set_elem_slow_body(&mut self) -> FuncBody {
        let f_set = self.import_rt(crate::rt_abi::RtFn::SetElem);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_OBJ: u32 = 1;
        const P_KEY: u32 = 2;
        const P_VAL: u32 = 3;
        const P_STRICT: u32 = 4;

        let mut b = FuncBody::new();
        let l_sp = b.add_local(5, WasmType::I32);
        let l_tmp = b.add_local(5, WasmType::I32);
        let l_base = b.add_local(5, WasmType::I32);
        let l_err = b.add_local(5, WasmType::I32);

        emit_helper_shadow_push(&mut b, f_overflow, 3, l_sp, l_tmp, l_base, |b| {
            b.i32_const(1);
        });
        b.local_get(l_base);
        b.local_get(P_OBJ);
        b.i64_store(3, 0);
        b.local_get(l_base);
        b.local_get(P_KEY);
        b.i64_store(3, 8);
        b.local_get(l_base);
        b.local_get(P_VAL);
        b.i64_store(3, 16);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.local_get(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.local_get(P_STRICT);
        b.call(f_set);
        b.local_set(l_err);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);
        b.local_get(l_err);
        b
    }

    pub(super) fn ensure_ic_get_poly(&mut self) -> usize {
        if let Some(idx) = self.ic_get_poly_fn {
            return idx;
        }
        self.wasm.enable_table_import();
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32, WasmType::I64, WasmType::I32],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ic_get_poly_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_ic_set_poly(&mut self) -> usize {
        if let Some(idx) = self.ic_set_poly_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![
                WasmType::I32,
                WasmType::I32,
                WasmType::I64,
                WasmType::I64,
                WasmType::I64,
            ],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ic_set_poly_fn = Some(idx);
        idx
    }

    /// Builds the per-module shared out-of-line property GET miss helper
    /// `(rt: i32, ic_ptr: i32, obj_val: i64, sym_id: i32) -> i64`:
    /// 1. If `obj_val` is an object, probes all 4 `FastIc` entries unrolled with
    ///    zero loop/epoch checks (own data, proto data, or compiled 0-arg getter
    ///    via fast register ABI / standard ABI).
    /// 2. On miss or non-object, pushes 2 temporary `ShadowStack` slots and
    ///    invokes `js_rt_get_prop_ic` out of line, shrinking per-site WASM by ~5x.
    ///
    /// Returns the resolved `JsValue`, or `V_POLY_THROW` on exception.
    pub(super) fn build_ic_get_poly_body(&mut self) -> FuncBody {
        let f_get_ic = self.import_rt(crate::rt_abi::RtFn::GetPropIc);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_VAL: u32 = 2;
        const P_SYM_ID: u32 = 3;

        let mut b = FuncBody::new();
        let l_shadow_ptr = b.add_local(4, WasmType::I32);
        let l_objs_ptr = b.add_local(4, WasmType::I32);
        let l_obj_ptr = b.add_local(4, WasmType::I32);
        let l_shape = b.add_local(4, WasmType::I32);
        let l_proto_shape = b.add_local(4, WasmType::I32);
        let l_kind_tag = b.add_local(4, WasmType::I32);
        let l_proto_raw = b.add_local(4, WasmType::I32);
        let l_holder_ref = b.add_local(4, WasmType::I32);
        let l_sk = b.add_local(4, WasmType::I32);
        let l_kind = b.add_local(4, WasmType::I32);
        let l_tmp = b.add_local(4, WasmType::I32);
        let l_tmp2 = b.add_local(4, WasmType::I32);
        let l_sp = b.add_local(4, WasmType::I32);
        let l_depth = b.add_local(4, WasmType::I32);
        let l_env_raw = b.add_local(4, WasmType::I32);
        let l_val = b.add_local(4, WasmType::I64);

        // Fast polymorphic path when `hi32(P_OBJ_VAL) == TAG_OBJECT`.
        b.local_get(P_OBJ_VAL);
        b.i64_const(32);
        b.i64_shr_u();
        b.i32_wrap_i64();
        b.i32_const(TAG_OBJECT as i32);
        b.i32_eq();
        b.if_void();

        // l_objs_ptr = *(u32*)(rt + RT_OFF_OBJECTS_PTR)
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_tee(l_objs_ptr);

        // l_obj_ptr = l_objs_ptr + ((P_OBJ_VAL as i32) << OBJ_SLOT_SHIFT)
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_obj_ptr);

        b.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_set(l_shape);

        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_tee(l_kind_tag);

        // 1. Unrolled own-data probe (Ordinary objects, high bit 0).
        b.i32_eqz();
        b.if_void();
        b.block_void(); // $own_hit (l_sk holds slot index)
        for &idx in &[1u32, 2, 3, 0] {
            let off = idx * crate::gc::FAST_IC_ENTRY_STRIDE;
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SHAPE);
            b.local_get(l_shape);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            b.local_set(l_sk);
            b.br(1);
            b.end();
        }
        b.br(1); // miss -> exit own-data if
        b.end(); // $own_hit
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp);
        b.select();
        b.local_get(l_sk);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.return_op();
        b.end();

        // 2. Unrolled proto-data / proto-getter probe (high bit 1).
        b.local_get(l_kind_tag);
        b.i32_const(crate::gc::OBJ_KIND_MAX_PROTO_CACHEABLE as i32);
        b.i32_le_u();
        b.local_get(P_IC);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_EPOCH);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_PROTO_EPOCH);
        b.i32_eq();
        b.i32_and();
        b.if_void();

        b.local_get(l_shape);
        b.i32_const(crate::gc::FAST_IC_SHAPE_PROTO_BIT as i32);
        b.i32_or();
        b.local_set(l_proto_shape);
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        b.local_tee(l_proto_raw);
        b.i32_const(-1);
        b.i32_eq();
        b.if_void();
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.i32_const(crate::gc::FAST_IC_NS_RECEIVER_BIT as i32);
        b.i32_or();
        b.local_set(l_proto_raw);
        b.end();

        b.block_void(); // $proto_hit (l_holder_ref and l_sk populated)
        for idx in 0u32..4 {
            let off = idx * crate::gc::FAST_IC_ENTRY_STRIDE;
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SHAPE);
            b.local_get(l_proto_shape);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_PROTO_REF);
            b.local_get(l_proto_raw);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_HOLDER_REF);
            b.local_set(l_holder_ref);
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            b.local_set(l_sk);
            b.br(2);
            b.end();
            b.end();
        }
        b.br(1); // miss -> exit proto_ok if
        b.end(); // $proto_hit

        b.local_get(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.local_tee(l_kind);
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_DATA as i32);
        b.i32_eq();
        b.if_void();
        b.local_get(l_objs_ptr);
        b.local_get(l_holder_ref);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_set(l_tmp);

        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp2);
        b.local_get(l_tmp);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp2);
        b.select();
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.return_op();
        b.else_op();
        b.local_get(l_kind);
        b.i32_const(crate::gc::FAST_IC_KIND_MODULE_GETTER as i32);
        b.i32_eq();
        b.if_void();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        b.local_get(l_holder_ref);
        b.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.local_tee(l_val);
        b.i64_const(V_EMPTY as i64);
        b.i64_ne();
        b.if_void();
        b.local_get(l_val);
        b.return_op();
        b.end();
        b.else_op();
        b.local_get(l_kind);
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_GETTER as i32);
        b.i32_eq();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        b.local_get(l_objs_ptr);
        b.local_get(l_holder_ref);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp);

        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        b.i32_eq();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        b.i32_eqz();
        b.i32_and();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_SCRIPT_FAST_OK_PTR);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        b.local_tee(l_tmp2);
        b.i32_add();
        b.i32_load8_u(0, 0);
        b.i32_and();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        b.i32_const(crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK as i32);
        b.i32_and();
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FAST_ARITY);
        b.i32_eqz();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.i32_and();
        b.if_void();

        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.local_tee(l_env_raw);
        b.i32_const(-1);
        b.i32_eq();
        b.local_get(l_tmp2);
        b.i32_const(self.script_id as i32);
        b.i32_eq();
        b.i32_and();
        b.if_void();
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(P_RT_H);
        b.i32_const(-1);
        b.local_get(P_OBJ_VAL);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_FAST_TABLE_SLOT);
        b.call_indirect(self.fast_reg_types[0], 0);
        b.local_set(l_val);
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(l_val);
        b.i64_const(V_EMPTY as i64);
        b.i64_eq();
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_val);
        b.return_op();
        b.else_op();
        b.local_get(P_RT_H);
        b.i32_load(2, 0);
        b.local_tee(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.local_get(P_RT_H);
        b.i32_load(2, 4);
        b.i32_le_u();
        b.if_void();
        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_holder_ref);
        b.i64_extend_i32_u();
        b.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        b.i64_or();
        b.i64_store(3, 0);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, 0);
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(P_RT_H);
        b.local_get(l_env_raw);
        b.local_get(P_OBJ_VAL);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_FAST_TABLE_SLOT);
        b.call_indirect(self.fast_reg_types[0], 0);
        b.local_set(l_val);
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);
        b.local_get(l_val);
        b.i64_const(V_EMPTY as i64);
        b.i64_eq();
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_val);
        b.return_op();
        b.end();
        b.end();
        b.end();

        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.local_get(P_RT_H);
        b.i32_load(2, 0);
        b.local_tee(l_sp);
        b.i32_const(3);
        b.i32_add();
        b.local_get(P_RT_H);
        b.i32_load(2, 4);
        b.i32_le_u();
        b.i32_and();
        b.if_void();

        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_tee(l_shadow_ptr);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp2);
        b.local_get(l_holder_ref);
        b.i64_extend_i32_u();
        b.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        b.i64_or();
        b.i64_store(3, 0);

        b.local_get(l_tmp2);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);

        b.local_get(l_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 16);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_add();
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.i64_extend_i32_u();
        b.local_get(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.i64_extend_i32_u();
        b.i64_const(32);
        b.i64_shl();
        b.i64_or();
        b.i32_const(0);
        b.i32_const(0);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_TABLE_SLOT);
        b.call_indirect(self.js_fn_type, 0);
        b.local_set(l_sk);

        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        b.local_get(l_tmp2);
        b.i64_load(3, 8);
        b.local_set(l_val);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_sk);
        b.i32_eqz();
        b.if_void();
        b.local_get(l_val);
        b.return_op();
        b.end();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();

        b.end(); // standard getter depth/shadow guard
        b.end(); // fn valid
        b.end(); // proto getter guard
        b.end(); // module getter vs proto getter
        b.end(); // proto data vs getter/module
        b.end(); // proto_ok if
        b.end(); // hi32 == TAG_OBJECT

        // Cold runtime fallback: push 2 temporary ShadowStack slots and call `js_rt_get_prop_ic`.
        b.local_get(P_RT_H);
        b.i32_load(2, 0);
        b.local_tee(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.local_tee(l_tmp);
        b.local_get(P_RT_H);
        b.i32_load(2, 4);
        b.i32_gt_u();
        b.local_get(l_tmp);
        b.local_get(l_sp);
        b.i32_lt_u();
        b.i32_or();
        b.if_void();
        b.local_get(P_RT_H);
        b.call_no_inval(f_overflow);
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();

        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 0);
        b.local_get(l_tmp2);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.i64_const(((self.script_id as u64) << 32) as i64);
        b.local_get(P_IC);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_IC_TABLE_PTR);
        b.i32_load(2, self.script_id * 4);
        b.i32_sub();
        b.i32_const(crate::gc::FAST_IC_STRIDE as i32);
        b.i32_div_u();
        b.i64_extend_i32_u();
        b.i64_or();
        b.local_get(l_sp);
        b.local_get(P_SYM_ID);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.call(f_get_ic);
        b.local_set(l_sk);

        b.local_get(l_tmp2);
        b.i64_load(3, 8);
        b.local_set(l_val);
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_sk);
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_val);
        b
    }

    /// Builds the per-module shared out-of-line property SET miss helper
    /// `(rt: i32, ic_ptr: i32, obj_val: i64, val: i64, sym_strict: i64) -> i32`:
    /// 1. If `obj_val` is a non-proto Ordinary object, probes all 4 `FastIc`
    ///    entries unrolled directly in registers (with generational write barrier).
    /// 2. On miss or non-ordinary/proto receiver, pushes 2 temporary `ShadowStack`
    ///    slots and invokes `js_rt_set_prop_ic` out of line.
    ///
    /// Returns `0` on success or `1` on exception.
    pub(super) fn build_ic_set_poly_body(&mut self) -> FuncBody {
        let barrier_fn = self.import_rt(crate::rt_abi::RtFn::GcBarrierObj);
        let f_set_ic = self.import_rt(crate::rt_abi::RtFn::SetPropIc);
        let f_overflow = self.import_rt(crate::rt_abi::RtFn::StackOverflow);
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_VAL: u32 = 2;
        const P_VAL: u32 = 3;
        const P_SYM_STRICT: u32 = 4;

        let mut b = FuncBody::new();
        let l_obj_ptr = b.add_local(5, WasmType::I32);
        let l_shape = b.add_local(5, WasmType::I32);
        let l_sk = b.add_local(5, WasmType::I32);
        let l_tmp = b.add_local(5, WasmType::I32);
        let l_tmp2 = b.add_local(5, WasmType::I32);
        let l_sp = b.add_local(5, WasmType::I32);

        b.local_get(P_OBJ_VAL);
        b.i64_const(32);
        b.i64_shr_u();
        b.i32_wrap_i64();
        b.i32_const(TAG_OBJECT as i32);
        b.i32_eq();
        b.if_void();

        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_obj_ptr);

        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        b.i32_or();
        b.i32_eqz();
        b.if_void();

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_set(l_shape);

        b.block_void(); // $set_hit
        for &idx in &[1u32, 2, 3, 0] {
            let off = idx * crate::gc::FAST_IC_ENTRY_STRIDE;
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SHAPE);
            b.local_get(l_shape);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            b.local_tee(l_sk);
            b.i32_const(16);
            b.i32_shr_u();
            b.i32_eqz();
            b.br_if(1);
            b.end();
        }
        b.br(1); // miss -> exit ordinary && !is_proto
        b.end(); // $set_hit

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp);
        b.select();
        b.local_get(l_sk);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_get(P_VAL);
        b.i64_store(3, 0);
        b.local_get(P_VAL);
        b.i64_const(V_GC_LO as i64);
        b.i64_sub();
        b.i64_const(V_GC_RANGE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_GC_BARRIER);
        b.if_void();
        b.local_get(P_RT_H);
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.call_no_inval(barrier_fn);
        b.end();
        b.end();
        b.i32_const(0);
        b.return_op();

        b.end(); // ordinary && !is_proto
        b.end(); // hi32 == TAG_OBJECT

        b.local_get(P_RT_H);
        b.i32_load(2, 0);
        b.local_tee(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.local_tee(l_tmp);
        b.local_get(P_RT_H);
        b.i32_load(2, 4);
        b.i32_gt_u();
        b.local_get(l_tmp);
        b.local_get(l_sp);
        b.i32_lt_u();
        b.i32_or();
        b.if_void();
        b.local_get(P_RT_H);
        b.call_no_inval(f_overflow);
        b.i32_const(1);
        b.return_op();
        b.end();

        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 0);
        b.local_get(l_tmp2);
        b.local_get(P_VAL);
        b.i64_store(3, 8);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.i64_const(((self.script_id as u64) << 32) as i64);
        b.local_get(P_IC);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_IC_TABLE_PTR);
        b.i32_load(2, self.script_id * 4);
        b.i32_sub();
        b.i32_const(crate::gc::FAST_IC_STRIDE as i32);
        b.i32_div_u();
        b.i64_extend_i32_u();
        b.i64_or();
        b.local_get(l_sp);
        b.local_get(P_SYM_STRICT);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.call(f_set_ic);
        b.local_set(l_sk);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);
        b.local_get(l_sk);
        b
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    /// Emits a generational write barrier for a compiled WASM store of `val_loc`
    /// into the `JsObject` at linear-memory pointer `obj_ptr_loc`.
    pub(super) fn emit_obj_gc_barrier_ptr(&mut self, obj_ptr_loc: u32, val_loc: u32) {
        self.body.local_get(val_loc);
        self.body.i64_const(V_GC_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(V_GC_RANGE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(obj_ptr_loc);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_GC_BARRIER);
        self.body.if_void();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GcBarrierObj);
        self.body.local_get(P_RT);
        self.body.local_get(obj_ptr_loc);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.i32_sub();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shr_u();
        self.body.call_no_inval(f);
        self.body.end();
        self.body.end();
    }

    /// Emits a generational write barrier for a compiled WASM store of `val_loc`
    /// into object `JsValue` `obj_val_loc` (PropCSE direct-slot store sites).
    pub(super) fn emit_obj_gc_barrier_val(&mut self, obj_val_loc: u32, val_loc: u32) {
        self.body.local_get(val_loc);
        self.body.i64_const(V_GC_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(V_GC_RANGE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val_loc);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_GC_BARRIER);
        self.body.if_void();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GcBarrierObj);
        self.body.local_get(P_RT);
        self.body.local_get(obj_val_loc);
        self.body.i32_wrap_i64();
        self.body.call_no_inval(f);
        self.body.end();
        self.body.end();
    }

    /// Emits a generational write barrier for a compiled WASM store of `val_loc`
    /// into `l_cur_env` at linear-memory pointer `env_ptr_loc`.
    pub(super) fn emit_env_gc_barrier(&mut self, env_ptr_loc: u32, val_loc: u32) {
        self.body.local_get(val_loc);
        self.body.i64_const(V_GC_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(V_GC_RANGE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(env_ptr_loc);
        self.body.i32_load8_u(0, crate::gc::ENV_OFF_GC_BARRIER);
        self.body.if_void();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GcBarrierEnv);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.call_no_inval(f);
        self.body.end();
        self.body.end();
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    /// Emits an inline monomorphic own-data-property GET fast path directly in
    /// WASM, falling back to `js_rt_get_prop_ic` only on cache miss, exotic
    /// receiver, or prototype-chain lookup.
    pub(super) fn emit_get_prop_ic(&mut self, obj_slot: u32, sym: SymRef, dst_slot: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetPropIc);

        self.body.block_void();
        self.wasm_depth += 1;

        // 0. Fast inline `String.length` when property key is statically `"length"`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, obj_slot * 8 + 4);
            self.body.i32_const(TAG_STRING as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_STRINGS_PTR);
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, obj_slot * 8);
            self.body.i32_const(crate::gc::STR_SLOT_SHIFT as i32);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.i32_load(2, crate::gc::STR_OFF_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(1);
            self.body.end();
        }

        // 1. Tag check: `hi32(shadow[obj_slot]) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);

        // 2b. Fast inline `Array.length` and `TypedArray.length` for `"length"`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(2);
            self.body.end();

            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_const(crate::gc::OBJ_KIND_TYPED_ARRAY as i32);
            self.body.i32_eq();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_FAST_TA_VALID);
            self.body.i32_and();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_TA_LIVE_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(2);
            self.body.end();
        }

        // 3. Monomorphic Entry 0 own-data hit (proto entries set high bit on shape):
        //    `obj.shape == fast_ic[ic].entries[0].shape && obj.kind_tag == 0`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: select inline vs heap slot base and load `slots[slot]`.
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i64_load(3, 0);
        self.body.i64_store(3, dst_slot * 8);
        self.body.br(2);
        self.body.end(); // inner if

        self.body.end(); // outer if
        self.wasm_depth -= 1;

        // 5. Out-of-line polymorphic + runtime miss path.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_get_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, obj_slot * 8);
            self.emit_sym_ref(sym);
            self.body.call_defined(poly_fn);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(V_POLY_THROW as i64);
            self.body.i64_eq();
            self.emit_check_throw();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_store(3, dst_slot * 8);
        } else {
            self.body.local_get(P_RT);
            self.body.i64_const(ic_packed as i64);
            self.emit_abs_slot(obj_slot);
            self.emit_sym_ref(sym);
            self.emit_abs_slot(dst_slot);
            self.body.call(f);
            self.emit_check_throw();
        }

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline 4-way own-writable-data-property SET fast path directly
    /// in WASM (Entry 0 inline + shared `$__ic_set_poly` on miss), falling back
    /// to `js_rt_set_prop_ic` on cache miss, shape transition, prototype
    /// mutation, or non-ordinary receiver.
    pub(super) fn emit_set_prop_ic(&mut self, obj_slot: u32, sym: SymRef, val_slot: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let strict_hi = if self.is_strict { 1u64 << 32 } else { 0u64 };
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetPropIc);

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Tag check: `hi32(shadow[obj_slot]) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. Monomorphic Entry 0 own-writable hit (proto entries set high bit on shape):
        //    `obj.shape == fast_ic[ic].entries[0].shape && (obj.kind_tag | obj.is_proto) == 0`.
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: select inline vs heap slot base and store `shadow[val_slot]`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, val_slot * 8);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_store(3, 0);
        self.emit_obj_gc_barrier_ptr(self.l_tmp_i32_a, self.l_tmp_i64_a);
        self.body.br(2);
        self.body.end(); // inner if

        self.body.end(); // outer if

        // 5. Out-of-line polymorphic + runtime miss path.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_set_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, obj_slot * 8);
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, val_slot * 8);
            self.emit_sym_strict_i64(sym, strict_hi);
            self.body.call_defined(poly_fn);
            self.emit_check_throw();
        } else {
            self.body.local_get(P_RT);
            self.body.i64_const(ic_packed as i64);
            self.emit_abs_slot(obj_slot);
            self.emit_sym_strict_i64(sym, strict_hi);
            self.emit_abs_slot(val_slot);
            self.body.call(f);
            self.emit_check_throw();
        }

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    pub(super) fn emit_sym_strict_i64(&mut self, sym: SymRef, strict_hi: u64) {
        match sym {
            SymRef::Direct(id) => {
                self.body.i64_const((strict_hi | (id as u64)) as i64);
            }
            SymRef::Portable(idx) => {
                let fs = self.mc.import_rt(crate::rt_abi::RtFn::ScriptSym);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.body.call(fs);
                self.body.i64_extend_i32_u();
                if strict_hi != 0 {
                    self.body.i64_const(strict_hi as i64);
                    self.body.i64_or();
                }
            }
        }
    }

    /// Emits an inline dense-array element GET fast path directly in WASM for
    /// non-negative `Int50` indices (`0 <= i < arr.len`) on non-hole elements,
    /// falling back to `js_rt_get_elem` on non-arrays, holes, or out-of-bounds.
    pub(super) fn emit_get_elem_fast(&mut self, obj_slot: u32, key_slot: u32, dst_slot: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetElem);

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. `key >=u V_INT_BIAS` (non-negative Int50) && `hi32(obj) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, key_slot * 8);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. `obj.kind_tag == OBJ_KIND_ARRAY && (key - V_INT_BIAS) <u (arr.len as u64)`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        // 4. Load element (`ARRAY_ELEM_I32` 4-byte or `BOXED`/`F64` 8-byte + non-hole check).
        self.emit_dense_array_get_body(self.l_tmp_i64_a, None, Some(dst_slot));

        if !self.is_suspendable() {
            self.body.else_op();
            self.emit_typed_array_get_branch(self.l_tmp_i64_a, None, Some(dst_slot), 3);
        }
        self.body.end();
        self.body.end();

        // 5. Cold fallback.
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline dense-array element SET fast path directly in WASM for
    /// non-negative `Int50` indices (`0 <= i < arr.len`) overwriting an existing
    /// non-hole element on a non-frozen, non-prototype array.
    pub(super) fn emit_set_elem_fast(&mut self, obj_slot: u32, key_slot: u32, val_slot: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. `key >=u V_INT_BIAS` (non-negative Int50) && `hi32(obj) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, key_slot * 8);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. `kind_tag == ARRAY && (is_proto | frozen_elements) == 0 && idx <u arr.len`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FROZEN_ELEMENTS);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        // 4. Store element (`ARRAY_ELEM_I32`, `BOXED`, or `F64`), falling back on holes/transitions.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, val_slot * 8);
        self.body.local_set(self.l_tmp_i64_b);
        self.emit_dense_array_set_body(self.l_tmp_i64_a, self.l_tmp_i64_b);

        if !self.is_suspendable() {
            self.body.else_op();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, val_slot * 8);
            self.body.local_set(self.l_tmp_i64_b);
            self.emit_typed_array_set_branch(self.l_tmp_i64_a, self.l_tmp_i64_b, 3);
        }
        self.body.end();
        self.body.end();

        // 5. Cold fallback.
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(val_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Inlines a `hops == 0` closure cell read (`envs[l_cur_env].slots[slot]`)
    /// directly in linear memory, falling back to `js_rt_env_get` only on TDZ
    /// (`V_EMPTY`) or null environment.
    pub(super) fn emit_env_get_hop0_val(&mut self, slot: u32, res_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_cur_env);
        self.body.i32_const(-1);
        self.body.i32_ne();
        self.body.if_void();
        // `env_ptr = *(u32*)(P_RT + RT_OFF_ENVS_PTR) + (l_cur_env << ENV_SLOT_SHIFT)`
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        self.body.i64_load(3, slot * 8);
        self.body.local_tee(res_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.br_if(1); // exits if (0), $done (1)!
        self.body.end();

        // Cold fallback (TDZ ReferenceError).
        let mark = self.save_temps();
        let dst_slot = self.alloc_slot();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvGet);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(0);
        self.body.i32_const(slot as i32);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Inlines a mutable `hops == 0` closure cell write (`envs[l_cur_env].slots[slot] = val`),
    /// falling back to `js_rt_env_set` only on TDZ (`V_EMPTY`) or null environment.
    pub(super) fn emit_env_set_hop0_val(&mut self, slot: u32, val_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_cur_env);
        self.body.i32_const(-1);
        self.body.i32_ne();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        self.body.local_tee(self.l_tmp_i32_a);
        self.body.i64_load(3, slot * 8);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(val_loc);
        self.body.i64_store(3, slot * 8);
        self.emit_env_gc_barrier(self.l_tmp_i32_b, val_loc);
        self.body.br(2);
        self.body.end();
        self.body.end();

        // Cold fallback (TDZ ReferenceError).
        let mark = self.save_temps();
        let src_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, src_slot * 8);
        let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvSet);
        let hops_slot = u64::from(slot) << 32;
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i64_const(hops_slot as i64);
        self.emit_abs_slot(src_slot);
        self.body.i32_const(0);
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Reads a hop-0 closure cell into `res_loc` and records its `slots_ptr`
    /// into `slots_ptr_loc` (or `0` if resolved via cold fallback), allowing a
    /// subsequent non-GC compound assign to write back without repeating the
    /// `envs_ptr`, `slots_ptr`, or TDZ checks.
    pub(super) fn emit_env_get_hop0_with_slots(
        &mut self,
        slot: u32,
        res_loc: u32,
        slots_ptr_loc: u32,
    ) {
        self.body.i32_const(0);
        self.body.local_set(slots_ptr_loc);
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_cur_env);
        self.body.i32_const(-1);
        self.body.i32_ne();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        self.body.local_tee(slots_ptr_loc);
        self.body.i64_load(3, slot * 8);
        self.body.local_tee(res_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.br_if(1);
        self.body.i32_const(0);
        self.body.local_set(slots_ptr_loc);
        self.body.end();

        // Cold fallback (TDZ ReferenceError).
        let mark = self.save_temps();
        let dst_slot = self.alloc_slot();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvGet);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(0);
        self.body.i32_const(slot as i32);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Emits a generational write barrier for `l_cur_env` reloading `env_ptr`
    /// only when `val_loc` is actually a GC pointer (safe even across calls
    /// that may grow `rt.heap.envs`).
    pub(super) fn emit_env_gc_barrier_cur_env(&mut self, val_loc: u32) {
        self.body.local_get(val_loc);
        self.body.i64_const(V_GC_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(V_GC_RANGE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load8_u(0, crate::gc::ENV_OFF_GC_BARRIER);
        self.body.if_void();
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GcBarrierEnv);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.call_no_inval(f);
        self.body.end();
        self.body.end();
    }
}

/// Builds the per-module shared `$__lazy_enter(rt: i32, num_slots: i32) -> i32`
/// helper invoked on demand by lazy-frame fast functions on cold slow paths.
/// Returns non-zero `faddr` on success, or `0` on `ShadowStack` overflow.
pub(super) fn build_lazy_enter_body(f_overflow: u32) -> FuncBody {
    let mut b = FuncBody::new();
    let l_base = b.add_local(2, WasmType::I32);
    let l_new_sp = b.add_local(2, WasmType::I32);
    let l_faddr = b.add_local(2, WasmType::I32);
    let l_cur = b.add_local(2, WasmType::I32);
    let l_end = b.add_local(2, WasmType::I32);

    b.local_get(0);
    b.i32_load(2, 0);
    b.local_tee(l_base);
    b.local_get(1);
    b.i32_add();
    b.local_set(l_new_sp);

    b.local_get(0);
    b.i32_load(2, 4);
    b.local_get(l_new_sp);
    b.i32_lt_u();
    b.local_get(l_new_sp);
    b.local_get(l_base);
    b.i32_lt_u();
    b.i32_or();
    b.if_void();
    b.local_get(0);
    b.call(f_overflow);
    b.i32_const(0);
    b.return_op();
    b.end();

    b.local_get(0);
    b.local_get(l_new_sp);
    b.i32_store(2, 0);

    b.local_get(0);
    b.i32_load(2, 8);
    b.local_get(l_base);
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_tee(l_faddr);
    b.local_tee(l_cur);
    b.local_get(1);
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_set(l_end);

    b.loop_void();
    b.local_get(l_cur);
    b.i64_const(V_UNDEFINED as i64);
    b.i64_store(3, 0);
    b.local_get(l_cur);
    b.i32_const(8);
    b.i32_add();
    b.local_tee(l_cur);
    b.local_get(l_end);
    b.i32_lt_u();
    b.br_if(0);
    b.end();

    b.local_get(l_faddr);
    b
}

/// Builds the thin standard-ABI wrapper thunk `f<N>(rt, ret_this, args, argc, env) -> i32`
/// that forwards into the fast register-ABI entry `r<N>(rt, env, this, a0..a_{k-1}) -> i64`
/// without duplicating function body code or double-counting `rt.call_depth`.
pub(super) fn build_fast_abi_thunk(
    fast_slot_idx: usize,
    fast_arity: u8,
    is_leaf: bool,
) -> FuncBody {
    let mut b = FuncBody::new();
    let l_sbase = b.add_local(JS_PARAM_COUNT, WasmType::I32);
    let l_res = b.add_local(JS_PARAM_COUNT, WasmType::I64);
    let l_depth = b.add_local(JS_PARAM_COUNT, WasmType::I32);

    // Load `sbase = rt.shadow.ptr`.
    b.local_get(P_RT);
    b.i32_load(2, 8);
    b.local_set(l_sbase);

    // Standard ABI callers already incremented `rt.call_depth`; undo 1 unit
    // around non-leaf `$fn_fast` so depth is never double-counted.
    if !is_leaf {
        b.local_get(P_RT);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.if_void();
        b.local_get(P_RT);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_sub();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.end();
    }

    // Call `$fn_fast(rt, env, this_val, a0..a_{k-1})`.
    b.local_get(P_RT);
    b.local_get(P_ENV);
    b.local_get(l_sbase);
    b.local_get(P_RET_THIS);
    b.i64_const(32);
    b.i64_shr_u();
    b.i32_wrap_i64();
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.i64_load(3, 0);

    for i in 0..u32::from(fast_arity) {
        b.local_get(P_ARGC);
        b.i32_const(i as i32);
        b.i32_gt_u();
        b.op(0x04); // if (result i64)
        b.op(0x7E);
        b.local_get(l_sbase);
        b.local_get(P_ARGS);
        if i > 0 {
            b.i32_const(i as i32);
            b.i32_add();
        }
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.else_op();
        b.i64_const(V_UNDEFINED as i64);
        b.end();
    }

    b.call_defined(fast_slot_idx);
    b.local_set(l_res);

    if !is_leaf {
        b.local_get(P_RT);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
    }

    b.local_get(l_res);
    b.i64_const(V_EMPTY as i64);
    b.i64_eq();
    b.if_void();
    b.i32_const(1);
    b.return_op();
    b.end();

    b.local_get(l_sbase);
    b.local_get(P_RET_THIS);
    b.i32_wrap_i64();
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_get(l_res);
    b.i64_store(3, 0);
    b.i32_const(0);
    b
}
