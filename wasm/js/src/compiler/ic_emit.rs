//! Polymorphic property inline-cache (IC) stub builders and slot-based
//! monomorphic property/element fast-path emitters.

use crate::value::{TAG_OBJECT, TAG_STRING, V_EMPTY, V_GC_LO, V_GC_RANGE, V_INT_BIAS, V_UNDEFINED};
use crate::wasm_emit::{FuncBody, WasmType};

use super::{FuncCompiler, ModuleCompiler, P_RT, SymRef, V_POLY_THROW};

impl<'a> ModuleCompiler<'a> {
    /// Builds the per-module shared 4-way polymorphic + prototype-chain +
    /// compiled-getter property GET helper `(rt: i32, ic_ptr: i32, obj_val: i64) -> i64`:
    /// - valid `JsValue`: hit (own data, proto data, or compiled getter result)
    /// - `V_EMPTY`: miss (caller falls back to `js_rt_get_prop_ic`)
    /// - `V_POLY_THROW`: compiled getter threw (`rt.pending_exception` set)
    pub(super) fn build_ic_get_poly_body(&self) -> FuncBody {
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_VAL: u32 = 2;

        let mut b = FuncBody::new();
        let l_shadow_ptr = b.add_local(3, WasmType::I32);
        let l_objs_ptr = b.add_local(3, WasmType::I32);
        let l_obj_ptr = b.add_local(3, WasmType::I32);
        let l_shape = b.add_local(3, WasmType::I32);
        let l_proto_shape = b.add_local(3, WasmType::I32);
        let l_kind_tag = b.add_local(3, WasmType::I32);
        let l_proto_ok = b.add_local(3, WasmType::I32);
        let l_proto_raw = b.add_local(3, WasmType::I32);
        let l_cur = b.add_local(3, WasmType::I32);
        let l_end = b.add_local(3, WasmType::I32);
        let l_sk = b.add_local(3, WasmType::I32);
        let l_entry_shape = b.add_local(3, WasmType::I32);
        let l_tmp = b.add_local(3, WasmType::I32);
        let l_tmp2 = b.add_local(3, WasmType::I32);
        let l_sp = b.add_local(3, WasmType::I32);
        let l_depth = b.add_local(3, WasmType::I32);
        let l_val = b.add_local(3, WasmType::I64);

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
        b.local_tee(l_shape);
        b.i32_const(crate::gc::FAST_IC_SHAPE_PROTO_BIT as i32);
        b.i32_or();
        b.local_set(l_proto_shape);

        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_tee(l_kind_tag);
        b.i32_const(crate::gc::OBJ_KIND_MAX_PROTO_CACHEABLE as i32);
        b.i32_le_u();
        b.local_get(P_IC);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_EPOCH);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_PROTO_EPOCH);
        b.i32_eq();
        b.i32_and();
        b.local_set(l_proto_ok);

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        b.local_set(l_proto_raw);

        b.local_get(P_IC);
        b.local_set(l_cur);
        b.local_get(P_IC);
        b.i32_const(crate::gc::FAST_IC_ENTRIES_BYTES as i32);
        b.i32_add();
        b.local_set(l_end);

        b.loop_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SHAPE);
        b.local_tee(l_entry_shape);
        b.local_get(l_shape);
        b.i32_eq();
        b.if_void();
        // Own data (high bit 0): requires Ordinary (l_kind_tag == 0).
        b.local_get(l_kind_tag);
        b.i32_eqz();
        b.if_void();
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp);
        b.select();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.return_op();
        b.end();
        b.else_op();
        // Proto data or proto getter (high bit 1).
        b.local_get(l_entry_shape);
        b.local_get(l_proto_shape);
        b.i32_eq();
        b.local_get(l_proto_ok);
        b.i32_and();
        b.local_get(l_proto_raw);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_REF);
        b.i32_eq();
        b.i32_and();
        b.if_void();

        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.local_tee(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.local_tee(l_entry_shape); // reuse for kind
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_DATA as i32);
        b.i32_eq();
        b.if_void();
        // Proto data: return holder.slots[l_sk & 0xFFFF] directly in RAX.
        b.local_get(l_objs_ptr);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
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
        // Proto compiled getter (`kind == FAST_IC_KIND_PROTO_GETTER`).
        b.local_get(l_entry_shape);
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_GETTER as i32);
        b.i32_eq();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        // l_tmp = fn_ptr for getter_ref
        b.local_get(l_objs_ptr);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp);

        // Verify same-script non-slow compiled function.
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        b.i32_eq();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        b.i32_eqz();
        b.i32_and();
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        b.i32_const(self.script_id as i32);
        b.i32_eq();
        b.i32_and();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        b.i32_const(crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK as i32);
        b.i32_and();
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        // Fast register-ABI getter dispatch (`fast_arity == 0 && env_raw == u32::MAX`):
        // zero ShadowStack push/pop while still checking/bumping `rt.call_depth` so
        // infinitely recursive leaf getters throw catchable `RangeError`.
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FAST_ARITY);
        b.i32_eqz();
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.i32_const(-1);
        b.i32_eq();
        b.i32_and();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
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
        b.end();

        // Standard ABI getter fallback: verify call_depth and 3 ShadowStack slots.
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.local_get(P_RT_H);
        b.i32_load(2, 0); // shadow.sp
        b.local_tee(l_sp);
        b.i32_const(3);
        b.i32_add();
        b.local_get(P_RT_H);
        b.i32_load(2, 4); // shadow.cap
        b.i32_le_u();
        b.i32_and();
        b.if_void();

        // Root getter at shadow[l_sp], ret = V_UNDEFINED at [l_sp+1], this = obj_val at [l_sp+2].
        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_tee(l_shadow_ptr);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp2);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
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

        // call_indirect(rt, (l_sp + 1) | ((l_sp + 2) << 32), 0, 0, env_raw, table_slot)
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
        b.local_set(l_sk); // reuse l_sk for call status

        // Restore call_depth, read ret val, restore shadow.sp.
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
        b.end(); // proto data vs getter
        b.end(); // proto match
        b.end(); // own vs proto

        b.local_get(l_cur);
        b.i32_const(crate::gc::FAST_IC_ENTRY_STRIDE as i32);
        b.i32_add();
        b.local_tee(l_cur);
        b.local_get(l_end);
        b.i32_lt_u();
        b.br_if(0);
        b.end(); // loop

        b.i64_const(V_EMPTY as i64); // miss
        b
    }

    /// Builds the per-module shared 4-way polymorphic own-writable property SET
    /// helper `(rt, ic_ptr, obj_slot, val_slot) -> i32`:
    /// - `0`: hit (stored `shadow[val_slot]` into `obj.slots[slot]`)
    /// - `2`: miss (caller falls back to `js_rt_set_prop_ic`)
    pub(super) fn build_ic_set_poly_body(&mut self) -> FuncBody {
        let barrier_fn = self.import_rt(crate::rt_abi::RtFn::GcBarrierObj);
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_SLOT: u32 = 2;
        const P_VAL_SLOT: u32 = 3;

        let mut b = FuncBody::new();
        let l_shadow_ptr = b.add_local(4, WasmType::I32);
        let l_obj_ptr = b.add_local(4, WasmType::I32);
        let l_shape = b.add_local(4, WasmType::I32);
        let l_cur = b.add_local(4, WasmType::I32);
        let l_end = b.add_local(4, WasmType::I32);
        let l_sk = b.add_local(4, WasmType::I32);
        let l_tmp = b.add_local(4, WasmType::I32);
        let l_val = b.add_local(4, WasmType::I64);

        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_set(l_shadow_ptr);

        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_get(l_shadow_ptr);
        b.local_get(P_OBJ_SLOT);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i32_load(2, 0);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_obj_ptr);

        // Must be Ordinary and not a prototype.
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        b.i32_or();
        b.if_void();
        b.i32_const(2);
        b.return_op();
        b.end();

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_set(l_shape);

        b.local_get(P_IC);
        b.local_set(l_cur);
        b.local_get(P_IC);
        b.i32_const(crate::gc::FAST_IC_ENTRIES_BYTES as i32);
        b.i32_add();
        b.local_set(l_end);

        b.loop_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SHAPE);
        b.local_get(l_shape);
        b.i32_eq();
        b.if_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.local_tee(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.i32_eqz();
        b.if_void();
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
        b.local_get(l_shadow_ptr);
        b.local_get(P_VAL_SLOT);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.local_tee(l_val);
        b.i64_store(3, 0);
        // Generational write barrier when storing a GC ref into a tenured object.
        b.local_get(l_val);
        b.i64_const(V_GC_LO as i64);
        b.i64_sub();
        b.i64_const(V_GC_RANGE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_GC_BARRIER);
        b.if_void();
        b.local_get(P_RT_H);
        b.local_get(l_shadow_ptr);
        b.local_get(P_OBJ_SLOT);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i32_load(2, 0);
        b.call(barrier_fn);
        b.end();
        b.end();
        b.i32_const(0);
        b.return_op();
        b.end();
        b.end();

        b.local_get(l_cur);
        b.i32_const(crate::gc::FAST_IC_ENTRY_STRIDE as i32);
        b.i32_add();
        b.local_tee(l_cur);
        b.local_get(l_end);
        b.i32_lt_u();
        b.br_if(0);
        b.end();

        b.i32_const(2);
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
        self.body.call(f);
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
        self.body.call(f);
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
        self.body.call(f);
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

        // 2b. Fast inline `Array.length` when property key is statically `"length"`.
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

        // 4b. Polymorphic / prototype-chain / compiled-getter helper.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_get_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, obj_slot * 8);
            self.body.call_defined(poly_fn);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(V_POLY_THROW as i64);
            self.body.i64_eq();
            self.emit_check_throw();
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(2); // exits inner if (0), outer if (1), $done (2)
            self.body.end();
        }

        self.body.end(); // outer if
        self.wasm_depth -= 1;

        // 5. Cold miss path.
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();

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

        // 4b. Polymorphic own-writable SET helper.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_set_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.emit_abs_slot(obj_slot);
            self.emit_abs_slot(val_slot);
            self.body.call_defined(poly_fn);
            self.body.i32_eqz();
            self.body.br_if(1);
        }

        self.body.end(); // outer if

        // 5. Cold miss path.
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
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
        self.emit_abs_slot(val_slot);
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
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
}
