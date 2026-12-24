//! Per-module out-of-line polymorphic property GET and SET inline-cache stubs
//! (`$__ic_get_poly` and `$__ic_set_poly`).

use crate::value::{TAG_OBJECT, V_EMPTY, V_GC_LO, V_GC_RANGE, V_UNDEFINED};
use crate::wasm_emit::{FuncBody, WasmType};

use super::{ModuleCompiler, V_POLY_THROW};

impl<'a> ModuleCompiler<'a> {
    /// Builds the per-module shared out-of-line property GET miss helper
    /// `(rt: i32, ic_ptr: i32, obj_val: i64, sym_id: i32) -> i64`:
    /// 1. If `obj_val` is an object, probes all 4 `FastIc` entries unrolled with
    ///    zero loop/epoch checks (own data, proto data, ES module namespace
    ///    `ModuleGetter`, or compiled 0-arg getter via fast register / standard ABI).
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
        let l_shadow_ptr = b.add_local(4, WasmType::PTR);
        let l_objs_ptr = b.add_local(4, WasmType::PTR);
        let l_obj_ptr = b.add_local(4, WasmType::PTR);
        let l_ptr_tmp = b.add_local(4, WasmType::PTR);
        let l_ptr_tmp2 = b.add_local(4, WasmType::PTR);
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

        // l_objs_ptr = *(usize*)(rt + RT_OFF_OBJECTS_PTR)
        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_tee(l_objs_ptr);

        // l_obj_ptr = l_objs_ptr + ((P_OBJ_VAL as u32) << OBJ_SLOT_SHIFT)
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.ptr_shl_u32(crate::gc::OBJ_SLOT_SHIFT);
        b.ptr_add();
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
        b.ptr_load(crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_ptr_tmp);
        b.local_get(l_obj_ptr);
        b.ptr_const(crate::gc::OBJ_OFF_SLOTS_INLINE as usize);
        b.ptr_add();
        b.local_get(l_ptr_tmp);
        b.ptr_is_non_null();
        b.select();
        b.local_get(l_sk);
        b.ptr_shl_u32(3);
        b.ptr_add();
        b.i64_load(3, 0);
        b.return_op();
        b.end();

        // 2. Unrolled proto-data / module-getter / proto-getter probe (high bit 1).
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
        b.ptr_shl_u32(crate::gc::OBJ_SLOT_SHIFT);
        b.ptr_add();
        b.local_set(l_ptr_tmp);

        b.local_get(l_ptr_tmp);
        b.ptr_load(crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_ptr_tmp2);
        b.local_get(l_ptr_tmp);
        b.ptr_const(crate::gc::OBJ_OFF_SLOTS_INLINE as usize);
        b.ptr_add();
        b.local_get(l_ptr_tmp2);
        b.ptr_is_non_null();
        b.select();
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.ptr_shl_u32(3);
        b.ptr_add();
        b.i64_load(3, 0);
        b.return_op();
        b.else_op();
        b.local_get(l_kind);
        b.i32_const(crate::gc::FAST_IC_KIND_MODULE_GETTER as i32);
        b.i32_eq();
        b.if_void();
        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_ENVS_PTR);
        b.local_get(l_holder_ref);
        b.ptr_shl_u32(crate::gc::ENV_SLOT_SHIFT);
        b.ptr_add();
        b.ptr_load(crate::gc::ENV_OFF_SLOTS_PTR);
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.ptr_shl_u32(3);
        b.ptr_add();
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
        b.ptr_shl_u32(crate::gc::OBJ_SLOT_SHIFT);
        b.ptr_add();
        b.local_tee(l_ptr_tmp);

        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        b.i32_eq();
        b.local_get(l_ptr_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        b.i32_eqz();
        b.i32_and();
        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_SCRIPT_FAST_OK_PTR);
        b.local_get(l_ptr_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        b.local_tee(l_tmp2);
        b.ptr_extend_u32();
        b.ptr_add();
        b.i32_load8_u(0, 0);
        b.i32_and();
        b.local_get(l_ptr_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        b.i32_const(crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK as i32);
        b.i32_and();
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        b.local_get(l_ptr_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FAST_ARITY);
        b.i32_eqz();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.i32_and();
        b.if_void();

        b.local_get(l_ptr_tmp);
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
        b.local_get(l_ptr_tmp);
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
        b.ptr_load(8);
        b.local_get(l_sp);
        b.ptr_shl_u32(3);
        b.ptr_add();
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
        b.local_get(l_ptr_tmp);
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
        b.ptr_load(8);
        b.local_tee(l_shadow_ptr);
        b.local_get(l_sp);
        b.ptr_shl_u32(3);
        b.ptr_add();
        b.local_tee(l_ptr_tmp2);
        b.local_get(l_holder_ref);
        b.i64_extend_i32_u();
        b.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        b.i64_or();
        b.i64_store(3, 0);

        b.local_get(l_ptr_tmp2);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);

        b.local_get(l_ptr_tmp2);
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
        b.local_get(l_ptr_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.local_get(l_ptr_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_TABLE_SLOT);
        b.call_indirect(self.js_fn_type, 0);
        b.local_set(l_sk);

        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        b.local_get(l_ptr_tmp2);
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
        b.ptr_load(8);
        b.local_get(l_sp);
        b.ptr_shl_u32(3);
        b.ptr_add();
        b.local_tee(l_ptr_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 0);
        b.local_get(l_ptr_tmp2);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.i64_const(((self.script_id as u64) << 32) as i64);
        b.local_get(P_IC);
        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_IC_TABLE_PTR);
        b.ptr_load(self.script_id * crate::wasm_emit::PTR_SIZE);
        b.ptr_sub();
        b.ptr_wrap_u32();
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

        b.local_get(l_ptr_tmp2);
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
    ///    entries unrolled for own-property overwrite (with write barrier).
    /// 2. On own-property miss, probes `FAST_IC_KIND_SET_TRANSITION` entries for
    ///    inline-slot property creation (`slot < INLINE_PROP_SLOTS`) directly in
    ///    registers, avoiding host calls on `this.a = ...` constructor chains.
    /// 3. On miss or non-ordinary/proto receiver, pushes 2 temporary `ShadowStack`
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
        let l_obj_ptr = b.add_local(5, WasmType::PTR);
        let l_ptr_tmp = b.add_local(5, WasmType::PTR);
        let l_ptr_tmp2 = b.add_local(5, WasmType::PTR);
        let l_shape = b.add_local(5, WasmType::I32);
        let l_sk = b.add_local(5, WasmType::I32);
        let l_tmp = b.add_local(5, WasmType::I32);
        let l_tmp2 = b.add_local(5, WasmType::I32);
        let l_sp = b.add_local(5, WasmType::I32);
        let l_new_shape = b.add_local(5, WasmType::I32);

        b.local_get(P_OBJ_VAL);
        b.i64_const(32);
        b.i64_shr_u();
        b.i32_wrap_i64();
        b.i32_const(TAG_OBJECT as i32);
        b.i32_eq();
        b.if_void();

        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.ptr_shl_u32(crate::gc::OBJ_SLOT_SHIFT);
        b.ptr_add();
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

        // 1. Own-data overwrite probe (high bit 0).
        b.block_void(); // $own_done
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
        b.br(1); // miss -> exit $own_done and try inline shape transition
        b.end(); // $set_hit

        b.local_get(l_obj_ptr);
        b.ptr_load(crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_ptr_tmp);
        b.local_get(l_obj_ptr);
        b.ptr_const(crate::gc::OBJ_OFF_SLOTS_INLINE as usize);
        b.ptr_add();
        b.local_get(l_ptr_tmp);
        b.ptr_is_non_null();
        b.select();
        b.local_get(l_sk);
        b.ptr_shl_u32(3);
        b.ptr_add();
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
        b.end(); // $own_done

        // 2. Inline shape-transition probe (adding an inline slot 0..3).
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_EXTENSIBLE);
        b.local_get(P_IC);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_EPOCH);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_PROTO_EPOCH);
        b.i32_eq();
        b.i32_and();
        b.local_get(l_obj_ptr);
        b.ptr_load(crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.ptr_is_null();
        b.i32_and();
        b.if_void();

        b.local_get(l_shape);
        b.i32_const(crate::gc::FAST_IC_SHAPE_PROTO_BIT as i32);
        b.i32_or();
        b.local_set(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        b.local_set(l_tmp2);

        b.block_void(); // $trans_hit
        for idx in 0u32..4 {
            let off = idx * crate::gc::FAST_IC_ENTRY_STRIDE;
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SHAPE);
            b.local_get(l_tmp);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_PROTO_REF);
            b.local_get(l_tmp2);
            b.i32_eq();
            b.if_void();
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_HOLDER_REF);
            b.local_set(l_new_shape);
            b.local_get(P_IC);
            b.i32_load(2, off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            b.local_set(l_sk);
            b.br(2);
            b.end();
            b.end();
        }
        b.br(1); // miss -> exit trans_ok
        b.end(); // $trans_hit

        b.local_get(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.i32_const(crate::gc::FAST_IC_KIND_SET_TRANSITION as i32);
        b.i32_eq();
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.local_tee(l_sk);
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_LEN);
        b.i32_eq();
        b.i32_and();
        b.if_void();

        b.local_get(l_obj_ptr);
        b.local_get(l_new_shape);
        b.i32_store(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_get(l_obj_ptr);
        b.local_get(l_sk);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::OBJ_OFF_SLOTS_LEN);
        b.local_get(l_obj_ptr);
        b.ptr_const(crate::gc::OBJ_OFF_SLOTS_INLINE as usize);
        b.ptr_add();
        b.local_get(l_sk);
        b.ptr_shl_u32(3);
        b.ptr_add();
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
        b.end();
        b.end(); // trans_ok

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
        b.ptr_load(8);
        b.local_get(l_sp);
        b.ptr_shl_u32(3);
        b.ptr_add();
        b.local_tee(l_ptr_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 0);
        b.local_get(l_ptr_tmp2);
        b.local_get(P_VAL);
        b.i64_store(3, 8);
        b.local_get(P_RT_H);
        b.local_get(l_tmp);
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.i64_const(((self.script_id as u64) << 32) as i64);
        b.local_get(P_IC);
        b.local_get(P_RT_H);
        b.ptr_load(crate::gc::RT_OFF_IC_TABLE_PTR);
        b.ptr_load(self.script_id * crate::wasm_emit::PTR_SIZE);
        b.ptr_sub();
        b.ptr_wrap_u32();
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
