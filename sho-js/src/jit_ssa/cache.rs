//! PIC-eligible `jit_ssa` Tier-2 code-cache eligibility, canonical SSA
//! fingerprinting, ASLR-neutral GOT serialization, and fail-open loading.
//!
//! Only JS-SSA functions free of process-specific live heap constants (no
//! `ShapeId`, `GcRef`, `proto_epoch`, `table_slot`, global slot, or closure
//! environment indices) are eligible for cross-process caching. Pure numeric,
//! `Math.*`, `TypedArray`, dense `Array`, and `CallSelfFast` recursive kernels
//! are 100% PIC-cacheable: their local `RtFn` GOT slots are zeroed on store and
//! re-patched with current-process `RtFn` addresses before W^X publication.

use std::sync::Arc;

use shoken::jit::{CodeArena, CodeOffset};
use shoken::{CodeCache, CodeCacheKey};

use crate::gc::{
    OBJ_OFF_ARRAY_CAP, OBJ_OFF_ARRAY_ELEM_KIND, OBJ_OFF_ARRAY_LEN, OBJ_OFF_ARRAY_PTR,
    OBJ_OFF_EXTENSIBLE, OBJ_OFF_FROZEN_ELEMENTS, OBJ_OFF_GC_BARRIER, OBJ_OFF_IS_PROTO,
    OBJ_OFF_KIND_TAG, OBJ_OFF_PROTO_RAW, OBJ_OFF_SHAPE, OBJ_OFF_TA_DATA_PTR, OBJ_OFF_TA_KIND,
    OBJ_OFF_TA_LIVE_LEN, OBJ_SLOT_SHIFT, RT_OFF_CALL_DEPTH, RT_OFF_FAST_ARRAY_PROTO,
    RT_OFF_FAST_MATH_VALID, RT_OFF_FAST_TA_VALID, RT_OFF_OBJECTS_PTR, RT_OFF_SHADOW_PTR,
    RT_OFF_SSA_EXIT_FRAME,
};
use crate::jit_ssa::deopt::SsaStackMapEntry;
use crate::jit_ssa::ir::{CmpOp, SsaFunc, SsaOp, SsaTerm, SsaType};
use crate::jit_ssa::lower::{
    GOT_SLOT_COMPILE_ID, LoweredSsaArtifact, SsaCompiledFunc, lower_ssa_func_unpatched,
};
use crate::rt_abi::RtFn;
use crate::value::JsValue;

const SSA_CACHE_MAGIC: &[u8; 4] = b"SJSS";
const SSA_CACHE_VERSION: u32 = 2;
/// Minimum optimized SSA instruction count required before storing a kernel in
/// the disk code cache, preventing trivial one-line helpers from churning out
/// large built-in bundle artifacts.
pub const MIN_SSA_CACHE_INSTS: usize = 16;
const MAX_SSA_CACHED_CODE_BYTES: usize = 16 * 1024 * 1024;
const MAX_SSA_CACHED_GOT_ENTRIES: usize = 64;
const MAX_SSA_CACHED_STACK_MAPS: usize = 65_536;
const MAX_SSA_CACHED_MAP_OFFSETS: usize = 4096;

/// Deterministic ABI fingerprint covering every struct offset embedded directly
/// into lowered PIC `jit_ssa` machine code.
const fn js_ssa_abi_fingerprint() -> u64 {
    let fields: &[u64] = &[
        2, // epoch
        OBJ_SLOT_SHIFT as u64,
        OBJ_OFF_SHAPE as u64,
        OBJ_OFF_IS_PROTO as u64,
        OBJ_OFF_PROTO_RAW as u64,
        OBJ_OFF_EXTENSIBLE as u64,
        OBJ_OFF_GC_BARRIER as u64,
        OBJ_OFF_KIND_TAG as u64,
        OBJ_OFF_TA_DATA_PTR as u64,
        OBJ_OFF_TA_KIND as u64,
        OBJ_OFF_TA_LIVE_LEN as u64,
        OBJ_OFF_ARRAY_PTR as u64,
        OBJ_OFF_ARRAY_LEN as u64,
        OBJ_OFF_ARRAY_CAP as u64,
        OBJ_OFF_ARRAY_ELEM_KIND as u64,
        OBJ_OFF_FROZEN_ELEMENTS as u64,
        RT_OFF_CALL_DEPTH as u64,
        RT_OFF_FAST_MATH_VALID as u64,
        RT_OFF_FAST_TA_VALID as u64,
        RT_OFF_FAST_ARRAY_PROTO as u64,
        RT_OFF_OBJECTS_PTR as u64,
        RT_OFF_SHADOW_PTR as u64,
        RT_OFF_SSA_EXIT_FRAME as u64,
    ];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < fields.len() {
        h ^= fields[i];
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Returns the total optimized SSA instruction count across all blocks.
#[inline]
pub fn ssa_func_inst_count(func: &SsaFunc) -> usize {
    func.blocks.iter().map(|b| b.insts.len()).sum()
}

/// Returns `true` iff `func` exceeds the minimum compile-cost threshold
/// ([`MIN_SSA_CACHE_INSTS`]) and contains ZERO process-specific live heap,
/// shape, prototype-epoch, global-slot, closure-env, or function-table
/// constants, making its lowered x86-64-v3 machine code worthwhile and safe to
/// cache across runs and processes.
pub fn is_ssa_func_pic_cacheable(func: &SsaFunc) -> bool {
    if ssa_func_inst_count(func) < MIN_SSA_CACHE_INSTS {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            let ok = match &inst.op {
                // Pure primitive constants & entry values
                SsaOp::ConstI32(_)
                | SsaOp::ConstF64(_)
                | SsaOp::ConstBool(_)
                | SsaOp::Param(_)
                | SsaOp::ThisVal
                | SsaOp::BlockParam(_) => true,
                SsaOp::ConstBits(bits) => {
                    let v = JsValue::from_bits(*bits);
                    v.is_undefined() || v.is_null() || v.is_bool() || v.is_number() || v.is_empty()
                }
                // Process-independent guards
                SsaOp::GuardInt32 { .. }
                | SsaOp::GuardNumber { .. }
                | SsaOp::GuardTypedArray { .. }
                | SsaOp::GuardDenseArray { .. }
                | SsaOp::GuardThisObject { .. }
                | SsaOp::GuardGeZeroI32 { .. }
                | SsaOp::GuardLoopBound { .. }
                | SsaOp::GuardFastMathValid { .. }
                | SsaOp::GuardFastTaValid { .. }
                | SsaOp::GuardFastArrayValid { .. }
                | SsaOp::GuardNotHole { .. } => true,
                // Boxing / unboxing / numeric / comparisons / boolean
                SsaOp::BoxI32(_)
                | SsaOp::BoxF64(_)
                | SsaOp::BoxBool(_)
                | SsaOp::BoxObj(_)
                | SsaOp::I32ToF64(_)
                | SsaOp::U32ToF64(_)
                | SsaOp::F64ToI32Trunc(_)
                | SsaOp::I32ToU32(_)
                | SsaOp::U32ToI32(_)
                | SsaOp::I32Add(_, _)
                | SsaOp::I32AddNoOvf(_, _)
                | SsaOp::I32Sub(_, _)
                | SsaOp::I32Mul(_, _)
                | SsaOp::I32AddChecked { .. }
                | SsaOp::I32SubChecked { .. }
                | SsaOp::I32MulChecked { .. }
                | SsaOp::I32BitAnd(_, _)
                | SsaOp::I32BitOr(_, _)
                | SsaOp::I32BitXor(_, _)
                | SsaOp::I32Shl(_, _)
                | SsaOp::I32Shr(_, _)
                | SsaOp::I32Ushr(_, _)
                | SsaOp::I32BitNot(_)
                | SsaOp::F64Add(_, _)
                | SsaOp::F64Sub(_, _)
                | SsaOp::F64Mul(_, _)
                | SsaOp::F64Div(_, _)
                | SsaOp::F64Min(_, _)
                | SsaOp::F64Max(_, _)
                | SsaOp::F64Neg(_)
                | SsaOp::F64Abs(_)
                | SsaOp::F64Sqrt(_)
                | SsaOp::F64Floor(_)
                | SsaOp::F64Ceil(_)
                | SsaOp::F64Trunc(_)
                | SsaOp::F64Round(_)
                | SsaOp::I32Cmp { .. }
                | SsaOp::F64Cmp { .. }
                | SsaOp::F64IsTruthy(_)
                | SsaOp::BoolNot(_) => true,
                // Process-independent TypedArray & dense Array ops
                SsaOp::AllocArr { .. }
                | SsaOp::ArrayPush { .. }
                | SsaOp::LoadTaPtr { .. }
                | SsaOp::LoadTaLen { .. }
                | SsaOp::BoundsCheck { .. }
                | SsaOp::LoadTaElem { .. }
                | SsaOp::StoreTaElem { .. }
                | SsaOp::LoadArrPtr { .. }
                | SsaOp::LoadArrLen { .. }
                | SsaOp::LoadArrElem { .. }
                | SsaOp::StoreArrElem { .. } => true,
                // Direct self-recursion & cooperative loop safepoints
                SsaOp::CallSelfFast { .. } | SsaOp::LoopTickCheck | SsaOp::LoopTickCheckIv(_) => {
                    true
                }
                // Process-specific live heap/shape/slot/epoch/callee ops: NOT PIC-cacheable.
                SsaOp::GuardShape { .. }
                | SsaOp::GuardCallee { .. }
                | SsaOp::GuardGlobalCallee { .. }
                | SsaOp::LoadObjProp { .. }
                | SsaOp::StoreObjProp { .. }
                | SsaOp::StoreObjPropTransition { .. }
                | SsaOp::AllocObj { .. }
                | SsaOp::LoadGlobalSlot { .. }
                | SsaOp::LoadGlobalLex { .. }
                | SsaOp::IsCallee { .. }
                | SsaOp::LoadFnEnv { .. }
                | SsaOp::LoadEnvSlot { .. }
                | SsaOp::StoreEnvSlot { .. }
                | SsaOp::CallJsVal { .. }
                | SsaOp::GuardProtoEpoch { .. }
                | SsaOp::GuardPolyProto { .. }
                | SsaOp::LoadPolyOwnProp { .. } => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

#[inline]
fn ssa_type_tag(ty: SsaType) -> u8 {
    match ty {
        SsaType::Any => 0,
        SsaType::Int32 => 1,
        SsaType::Float64 => 2,
        SsaType::Bool => 3,
        SsaType::U32 => 4,
        SsaType::ObjRef => 5,
        SsaType::Ptr => 6,
    }
}

#[inline]
fn cmp_op_tag(cc: CmpOp) -> u8 {
    match cc {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::StrictEq => 2,
        CmpOp::StrictNe => 3,
        CmpOp::Lt => 4,
        CmpOp::Le => 5,
        CmpOp::Gt => 6,
        CmpOp::Ge => 7,
    }
}

/// Encodes every codegen-relevant field of a PIC-eligible [`SsaFunc`] into a
/// canonical byte vector for cryptographic key hashing.
fn encode_pic_ssa_canonical(func: &SsaFunc) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"SHOJSSSA1");
    out.extend_from_slice(&func.param_count.to_le_bytes());
    out.extend_from_slice(&(func.blocks.len() as u32).to_le_bytes());
    for bb in &func.blocks {
        out.extend_from_slice(&bb.id.0.to_le_bytes());
        out.push(u8::from(bb.is_loop_header));
        out.extend_from_slice(&(bb.params.len() as u32).to_le_bytes());
        for &(vid, ty) in &bb.params {
            out.extend_from_slice(&vid.0.to_le_bytes());
            out.push(ssa_type_tag(ty));
        }
        out.extend_from_slice(&(bb.insts.len() as u32).to_le_bytes());
        for inst in &bb.insts {
            out.extend_from_slice(&inst.id.0.to_le_bytes());
            out.push(ssa_type_tag(inst.ty));
            encode_ssa_op_canonical(&inst.op, &mut out);
        }
        match &bb.term {
            SsaTerm::Jump { target, args } => {
                out.push(0);
                out.extend_from_slice(&target.0.to_le_bytes());
                out.extend_from_slice(&(args.len() as u32).to_le_bytes());
                for a in args {
                    out.extend_from_slice(&a.0.to_le_bytes());
                }
            }
            SsaTerm::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                out.push(1);
                out.extend_from_slice(&cond.0.to_le_bytes());
                out.extend_from_slice(&then_bb.0.to_le_bytes());
                out.extend_from_slice(&(then_args.len() as u32).to_le_bytes());
                for a in then_args {
                    out.extend_from_slice(&a.0.to_le_bytes());
                }
                out.extend_from_slice(&else_bb.0.to_le_bytes());
                out.extend_from_slice(&(else_args.len() as u32).to_le_bytes());
                for a in else_args {
                    out.extend_from_slice(&a.0.to_le_bytes());
                }
            }
            SsaTerm::Return(v) => {
                out.push(2);
                out.extend_from_slice(&v.0.to_le_bytes());
            }
            SsaTerm::Deopt(d) => {
                out.push(3);
                out.extend_from_slice(&d.0.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(func.deopts.len() as u32).to_le_bytes());
    for d in &func.deopts {
        out.extend_from_slice(&d.id.0.to_le_bytes());
        out.extend_from_slice(&d.reason.to_le_bytes());
        out.push(u8::from(d.is_pure_prefix));
        out.extend_from_slice(&(d.live_vals.len() as u32).to_le_bytes());
        for &(vid, ty) in &d.live_vals {
            out.extend_from_slice(&vid.0.to_le_bytes());
            out.push(ssa_type_tag(ty));
        }
    }
    out
}

fn encode_ssa_op_canonical(op: &SsaOp, out: &mut Vec<u8>) {
    let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    match op {
        SsaOp::ConstI32(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        SsaOp::ConstF64(bits) => {
            out.push(2);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        SsaOp::ConstBool(b) => {
            out.push(3);
            out.push(u8::from(*b));
        }
        SsaOp::ConstBits(bits) => {
            out.push(4);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        SsaOp::Param(i) => {
            out.push(5);
            out.extend_from_slice(&i.to_le_bytes());
        }
        SsaOp::ThisVal => out.push(6),
        SsaOp::BlockParam(i) => {
            out.push(7);
            out.extend_from_slice(&i.to_le_bytes());
        }
        SsaOp::GuardInt32 { val, deopt } => {
            out.push(8);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardNumber { val, deopt } => {
            out.push(9);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardTypedArray { obj, kind, deopt } => {
            out.push(10);
            push_u32(out, obj.0);
            out.push(*kind as u8);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardDenseArray {
            obj,
            elem_kind,
            deopt,
        } => {
            out.push(11);
            push_u32(out, obj.0);
            out.push(*elem_kind);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardThisObject { val, deopt } => {
            out.push(12);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardGeZeroI32 { val, deopt } => {
            out.push(13);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardLoopBound {
            limit_i32,
            len_u32,
            deopt,
        } => {
            out.push(14);
            push_u32(out, limit_i32.0);
            push_u32(out, len_u32.0);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardFastMathValid { deopt } => {
            out.push(15);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardFastTaValid { deopt } => {
            out.push(16);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardFastArrayValid { deopt } => {
            out.push(17);
            push_u32(out, deopt.0);
        }
        SsaOp::GuardNotHole {
            arr_ref,
            idx,
            val,
            deopt,
        } => {
            out.push(18);
            push_u32(out, arr_ref.0);
            push_u32(out, idx.0);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::BoxI32(v) => {
            out.push(19);
            push_u32(out, v.0);
        }
        SsaOp::BoxF64(v) => {
            out.push(20);
            push_u32(out, v.0);
        }
        SsaOp::BoxBool(v) => {
            out.push(21);
            push_u32(out, v.0);
        }
        SsaOp::BoxObj(v) => {
            out.push(22);
            push_u32(out, v.0);
        }
        SsaOp::I32ToF64(v) => {
            out.push(23);
            push_u32(out, v.0);
        }
        SsaOp::U32ToF64(v) => {
            out.push(24);
            push_u32(out, v.0);
        }
        SsaOp::F64ToI32Trunc(v) => {
            out.push(25);
            push_u32(out, v.0);
        }
        SsaOp::I32ToU32(v) => {
            out.push(26);
            push_u32(out, v.0);
        }
        SsaOp::U32ToI32(v) => {
            out.push(27);
            push_u32(out, v.0);
        }
        SsaOp::I32Add(a, b) => {
            out.push(28);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32AddNoOvf(a, b) => {
            out.push(29);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32Sub(a, b) => {
            out.push(30);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32Mul(a, b) => {
            out.push(31);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32AddChecked { lhs, rhs, deopt } => {
            out.push(32);
            push_u32(out, lhs.0);
            push_u32(out, rhs.0);
            push_u32(out, deopt.0);
        }
        SsaOp::I32SubChecked { lhs, rhs, deopt } => {
            out.push(33);
            push_u32(out, lhs.0);
            push_u32(out, rhs.0);
            push_u32(out, deopt.0);
        }
        SsaOp::I32MulChecked { lhs, rhs, deopt } => {
            out.push(34);
            push_u32(out, lhs.0);
            push_u32(out, rhs.0);
            push_u32(out, deopt.0);
        }
        SsaOp::I32BitAnd(a, b) => {
            out.push(35);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32BitOr(a, b) => {
            out.push(36);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32BitXor(a, b) => {
            out.push(37);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32Shl(a, b) => {
            out.push(38);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32Shr(a, b) => {
            out.push(39);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32Ushr(a, b) => {
            out.push(40);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::I32BitNot(v) => {
            out.push(41);
            push_u32(out, v.0);
        }
        SsaOp::F64Add(a, b) => {
            out.push(42);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Sub(a, b) => {
            out.push(43);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Mul(a, b) => {
            out.push(44);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Div(a, b) => {
            out.push(45);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Min(a, b) => {
            out.push(46);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Max(a, b) => {
            out.push(47);
            push_u32(out, a.0);
            push_u32(out, b.0);
        }
        SsaOp::F64Neg(v) => {
            out.push(48);
            push_u32(out, v.0);
        }
        SsaOp::F64Abs(v) => {
            out.push(49);
            push_u32(out, v.0);
        }
        SsaOp::F64Sqrt(v) => {
            out.push(50);
            push_u32(out, v.0);
        }
        SsaOp::F64Floor(v) => {
            out.push(51);
            push_u32(out, v.0);
        }
        SsaOp::F64Ceil(v) => {
            out.push(52);
            push_u32(out, v.0);
        }
        SsaOp::F64Trunc(v) => {
            out.push(53);
            push_u32(out, v.0);
        }
        SsaOp::F64Round(v) => {
            out.push(54);
            push_u32(out, v.0);
        }
        SsaOp::I32Cmp { cc, lhs, rhs } => {
            out.push(55);
            out.push(cmp_op_tag(*cc));
            push_u32(out, lhs.0);
            push_u32(out, rhs.0);
        }
        SsaOp::F64Cmp { cc, lhs, rhs } => {
            out.push(56);
            out.push(cmp_op_tag(*cc));
            push_u32(out, lhs.0);
            push_u32(out, rhs.0);
        }
        SsaOp::F64IsTruthy(v) => {
            out.push(57);
            push_u32(out, v.0);
        }
        SsaOp::BoolNot(v) => {
            out.push(58);
            push_u32(out, v.0);
        }
        SsaOp::AllocArr { elem_kind, elems } => {
            out.push(59);
            out.push(*elem_kind);
            push_u32(out, elems.len() as u32);
            for e in elems {
                push_u32(out, e.0);
            }
        }
        SsaOp::ArrayPush {
            arr_ref,
            elem_kind,
            val,
            deopt,
        } => {
            out.push(60);
            push_u32(out, arr_ref.0);
            out.push(*elem_kind);
            push_u32(out, val.0);
            push_u32(out, deopt.0);
        }
        SsaOp::LoadTaPtr { ta_ref } => {
            out.push(61);
            push_u32(out, ta_ref.0);
        }
        SsaOp::LoadTaLen { ta_ref } => {
            out.push(62);
            push_u32(out, ta_ref.0);
        }
        SsaOp::BoundsCheck { idx, len, deopt } => {
            out.push(63);
            push_u32(out, idx.0);
            push_u32(out, len.0);
            push_u32(out, deopt.0);
        }
        SsaOp::LoadTaElem {
            ta_ref,
            ptr,
            idx,
            kind,
        } => {
            out.push(64);
            push_u32(out, ta_ref.0);
            push_u32(out, ptr.0);
            push_u32(out, idx.0);
            out.push(*kind as u8);
        }
        SsaOp::StoreTaElem {
            ta_ref,
            ptr,
            idx,
            kind,
            val,
        } => {
            out.push(65);
            push_u32(out, ta_ref.0);
            push_u32(out, ptr.0);
            push_u32(out, idx.0);
            out.push(*kind as u8);
            push_u32(out, val.0);
        }
        SsaOp::LoadArrPtr { arr_ref } => {
            out.push(66);
            push_u32(out, arr_ref.0);
        }
        SsaOp::LoadArrLen { arr_ref } => {
            out.push(67);
            push_u32(out, arr_ref.0);
        }
        SsaOp::LoadArrElem {
            arr_ref,
            ptr,
            idx,
            elem_kind,
        } => {
            out.push(68);
            push_u32(out, arr_ref.0);
            push_u32(out, ptr.0);
            push_u32(out, idx.0);
            out.push(*elem_kind);
        }
        SsaOp::StoreArrElem {
            arr_ref,
            ptr,
            idx,
            elem_kind,
            val,
        } => {
            out.push(69);
            push_u32(out, arr_ref.0);
            push_u32(out, ptr.0);
            push_u32(out, idx.0);
            out.push(*elem_kind);
            push_u32(out, val.0);
        }
        SsaOp::CallSelfFast { args } => {
            out.push(70);
            push_u32(out, args.len() as u32);
            for a in args {
                push_u32(out, a.0);
            }
        }
        SsaOp::LoopTickCheck => out.push(71),
        SsaOp::LoopTickCheckIv(v) => {
            out.push(72);
            push_u32(out, v.0);
        }
        // Unreachable for `is_ssa_func_pic_cacheable == true`; keep exhaustive
        // so new `SsaOp` variants force explicit review.
        SsaOp::GuardShape { .. }
        | SsaOp::GuardCallee { .. }
        | SsaOp::GuardGlobalCallee { .. }
        | SsaOp::LoadObjProp { .. }
        | SsaOp::StoreObjProp { .. }
        | SsaOp::StoreObjPropTransition { .. }
        | SsaOp::AllocObj { .. }
        | SsaOp::LoadGlobalSlot { .. }
        | SsaOp::LoadGlobalLex { .. }
        | SsaOp::IsCallee { .. }
        | SsaOp::LoadFnEnv { .. }
        | SsaOp::LoadEnvSlot { .. }
        | SsaOp::StoreEnvSlot { .. }
        | SsaOp::CallJsVal { .. }
        | SsaOp::GuardProtoEpoch { .. }
        | SsaOp::GuardPolyProto { .. }
        | SsaOp::LoadPolyOwnProp { .. } => {
            out.push(255);
        }
    }
}

/// Computes the deterministic [`CodeCacheKey`] for a PIC-eligible [`SsaFunc`].
pub fn ssa_cache_key(func: &SsaFunc, cache: &dyn CodeCache) -> CodeCacheKey {
    let canonical = encode_pic_ssa_canonical(func);
    let hash = cache.hash_wasm(&canonical);
    CodeCacheKey::for_js_ssa(hash, js_ssa_abi_fingerprint())
}

/// Patches current-process `RtFn` addresses and the unique per-install
/// `compile_id` into the local GOT of `artifact`, publishes W^X machine code
/// into a [`CodeArena`], and computes absolute `SsaStackMapEntry` PCs.
pub(crate) fn materialize_ssa_artifact(
    mut artifact: LoweredSsaArtifact,
    compile_id: u64,
) -> Result<SsaCompiledFunc, String> {
    if !artifact.got_rt_fns.is_empty() {
        let got_bytes = artifact
            .got_rt_fns
            .len()
            .checked_mul(8)
            .ok_or_else(|| "SSA GOT size overflow".to_owned())?;
        let got_end = artifact
            .got_base
            .checked_add(got_bytes)
            .ok_or_else(|| "SSA GOT end overflow".to_owned())?;
        if got_end > artifact.code.len() {
            return Err("SSA GOT out of code bounds".to_owned());
        }
        for (i, &rt_id) in artifact.got_rt_fns.iter().enumerate() {
            let val = if rt_id == GOT_SLOT_COMPILE_ID {
                compile_id
            } else {
                let rt_fn = RtFn::from_index(rt_id as usize)
                    .ok_or_else(|| format!("invalid RtFn index {rt_id}"))?;
                rt_fn.native_ptr() as usize as u64
            };
            let off = artifact.got_base + i * 8;
            artifact.code[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
    }

    let arena = Arc::new(
        CodeArena::publish(&artifact.code)
            .map_err(|e| format!("SSA CodeArena publish failed: {e}"))?,
    );
    let base_addr = arena.base() as usize;
    let mut stack_maps: Vec<SsaStackMapEntry> = artifact
        .raw_stack_maps
        .into_iter()
        .map(|(off, any_offsets, obj_offsets)| SsaStackMapEntry {
            pc: base_addr + off,
            any_offsets,
            obj_offsets,
        })
        .collect();
    stack_maps.sort_unstable_by_key(|e| e.pc);

    Ok(SsaCompiledFunc {
        arena,
        std_offset: CodeOffset(artifact.std_offset),
        fast_offset: artifact.fast_offset.map(CodeOffset),
        stack_maps,
    })
}

fn encode_ssa_artifact(art: &LoweredSsaArtifact) -> Option<Vec<u8>> {
    let code_len = u32::try_from(art.code.len()).ok()?;
    let std_off = u32::try_from(art.std_offset).ok()?;
    let fast_off = match art.fast_offset {
        Some(o) => u32::try_from(o).ok()?,
        None => u32::MAX,
    };
    let got_base = u32::try_from(art.got_base).ok()?;
    let got_len = u32::try_from(art.got_rt_fns.len()).ok()?;
    let maps_len = u32::try_from(art.raw_stack_maps.len()).ok()?;

    let mut out = Vec::with_capacity(32 + art.code.len() + art.got_rt_fns.len() * 2);
    out.extend_from_slice(SSA_CACHE_MAGIC);
    out.extend_from_slice(&SSA_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&std_off.to_le_bytes());
    out.extend_from_slice(&fast_off.to_le_bytes());
    out.extend_from_slice(&got_base.to_le_bytes());
    out.extend_from_slice(&code_len.to_le_bytes());
    out.extend_from_slice(&got_len.to_le_bytes());
    out.extend_from_slice(&maps_len.to_le_bytes());
    out.extend_from_slice(&art.code);
    for &rt_id in &art.got_rt_fns {
        out.extend_from_slice(&rt_id.to_le_bytes());
    }
    for (off, any_offs, obj_offs) in &art.raw_stack_maps {
        let off_u32 = u32::try_from(*off).ok()?;
        let any_len = u32::try_from(any_offs.len()).ok()?;
        let obj_len = u32::try_from(obj_offs.len()).ok()?;
        out.extend_from_slice(&off_u32.to_le_bytes());
        out.extend_from_slice(&any_len.to_le_bytes());
        out.extend_from_slice(&obj_len.to_le_bytes());
        for &a in any_offs {
            out.extend_from_slice(&a.to_le_bytes());
        }
        for &o in obj_offs {
            out.extend_from_slice(&o.to_le_bytes());
        }
    }
    Some(out)
}

fn decode_ssa_artifact(bytes: &[u8]) -> Option<LoweredSsaArtifact> {
    if bytes.len() < 32 || &bytes[0..4] != SSA_CACHE_MAGIC {
        return None;
    }
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let slice = bytes.get(*pos..*pos + 4)?;
        *pos += 4;
        Some(u32::from_le_bytes(slice.try_into().unwrap()))
    };
    let read_u16 = |pos: &mut usize| -> Option<u16> {
        let slice = bytes.get(*pos..*pos + 2)?;
        *pos += 2;
        Some(u16::from_le_bytes(slice.try_into().unwrap()))
    };

    let mut pos = 4usize;
    if read_u32(&mut pos)? != SSA_CACHE_VERSION {
        return None;
    }
    let std_offset = read_u32(&mut pos)? as usize;
    let fast_raw = read_u32(&mut pos)?;
    let got_base = read_u32(&mut pos)? as usize;
    let code_len = read_u32(&mut pos)? as usize;
    let got_len = read_u32(&mut pos)? as usize;
    let maps_len = read_u32(&mut pos)? as usize;

    if code_len == 0
        || code_len > MAX_SSA_CACHED_CODE_BYTES
        || std_offset >= code_len
        || got_len > MAX_SSA_CACHED_GOT_ENTRIES
        || maps_len > MAX_SSA_CACHED_STACK_MAPS
    {
        return None;
    }
    let fast_offset = if fast_raw == u32::MAX {
        None
    } else {
        let off = fast_raw as usize;
        if off >= code_len {
            return None;
        }
        Some(off)
    };
    let got_end = got_base.checked_add(got_len.checked_mul(8)?)?;
    if got_end > code_len {
        return None;
    }

    let code = bytes.get(pos..pos + code_len)?.to_vec();
    pos += code_len;

    let mut got_rt_fns = Vec::with_capacity(got_len);
    for _ in 0..got_len {
        let rt_id = read_u16(&mut pos)?;
        if rt_id != GOT_SLOT_COMPILE_ID {
            RtFn::from_index(rt_id as usize)?;
        }
        got_rt_fns.push(rt_id);
    }

    let mut raw_stack_maps = Vec::with_capacity(maps_len);
    for _ in 0..maps_len {
        let off = read_u32(&mut pos)? as usize;
        if off >= code_len {
            return None;
        }
        let any_len = read_u32(&mut pos)? as usize;
        let obj_len = read_u32(&mut pos)? as usize;
        if any_len > MAX_SSA_CACHED_MAP_OFFSETS || obj_len > MAX_SSA_CACHED_MAP_OFFSETS {
            return None;
        }
        let mut any_offs = Vec::with_capacity(any_len);
        for _ in 0..any_len {
            any_offs.push(read_u32(&mut pos)?);
        }
        let mut obj_offs = Vec::with_capacity(obj_len);
        for _ in 0..obj_len {
            obj_offs.push(read_u32(&mut pos)?);
        }
        raw_stack_maps.push((off, any_offs, obj_offs));
    }

    if pos != bytes.len() {
        return None;
    }

    Some(LoweredSsaArtifact {
        code,
        std_offset,
        fast_offset,
        got_base,
        got_rt_fns,
        raw_stack_maps,
    })
}

/// Lowers `func` via `cache` when a valid cached artifact exists (skipping
/// Cranelift compilation and patching the fresh per-install `compile_id` into
/// its local GOT slot), otherwise compiles via [`lower_ssa_func_unpatched`]
/// and stores the ASLR-neutral, `compile_id`-independent artifact fail-open.
///
/// Returns `(compiled, cache_hit)`.
pub fn lower_ssa_func_cached(
    func: &SsaFunc,
    compile_id: u64,
    key: &CodeCacheKey,
    cache: &dyn CodeCache,
) -> Result<(SsaCompiledFunc, bool), String> {
    if let Some(raw) = cache.load(key)
        && let Some(decoded) = decode_ssa_artifact(&raw)
        && let Ok(compiled) = materialize_ssa_artifact(decoded, compile_id)
    {
        return Ok((compiled, true));
    }
    let unpatched = lower_ssa_func_unpatched(func)?;
    if let Some(encoded) = encode_ssa_artifact(&unpatched) {
        cache.store(key, &encoded);
    }
    let compiled = materialize_ssa_artifact(unpatched, compile_id)?;
    Ok((compiled, false))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use shoken::{CodeCache, CodeCacheKey};

    use super::*;
    use crate::ast::Stmt;
    use crate::feedback::{FunctionFeedback, TypeFeedback};
    use crate::jit_ssa::{BuildContext, LiteralShapeCatalog, build_ssa_func, optimize_ssa_func};
    use crate::parser::parse_program;
    use crate::runtime::Runtime;
    use crate::value::ShapeId;

    struct TestSsaCache {
        map: Mutex<HashMap<[u8; 65], Vec<u8>>>,
        hits: AtomicUsize,
        stores: AtomicUsize,
    }

    impl TestSsaCache {
        fn new() -> Self {
            Self {
                map: Mutex::new(HashMap::new()),
                hits: AtomicUsize::new(0),
                stores: AtomicUsize::new(0),
            }
        }
    }

    impl CodeCache for TestSsaCache {
        fn hash_wasm(&self, bytes: &[u8]) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (lane, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((lane as u64).wrapping_mul(0x9e37_79b9));
                for &b in bytes {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                chunk.copy_from_slice(&h.to_le_bytes());
            }
            out
        }

        fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
            let got = self.map.lock().unwrap().get(&key.to_key_bytes()).cloned();
            if got.is_some() {
                self.hits.fetch_add(1, Ordering::Relaxed);
            }
            got
        }

        fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
            self.map
                .lock()
                .unwrap()
                .insert(key.to_key_bytes(), artifact.to_vec());
            self.stores.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn build_numeric_ssa() -> SsaFunc {
        let prog = parse_program(
            r#"
            function mix(a, b, n) {
                a = a | 0;
                b = b | 0;
                n = n | 0;
                var acc = 0;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    acc = (acc + ((a ^ i) + b)) | 0;
                }
                return acc;
            }
            "#,
            false,
        )
        .expect("parse");
        let Stmt::FuncDecl(func) = &prog.body[0] else {
            panic!("expected func");
        };
        let mut fb = FunctionFeedback::new(3);
        fb.param_types = vec![TypeFeedback::INT32; 3];
        let ctx = BuildContext {
            script_id: 1,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &crate::fxhash::FxHashMap::default(),
            callees_by_id: &crate::fxhash::FxHashMap::default(),
            mono_props: &crate::fxhash::FxHashMap::default(),
            poly_props: &crate::fxhash::FxHashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &crate::fxhash::FxHashMap::default(),
            global_lex_slots: &crate::fxhash::FxHashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
        };
        let mut ssa = build_ssa_func(func, &ctx).expect("build");
        optimize_ssa_func(&mut ssa);
        ssa
    }

    #[test]
    fn pic_eligibility_filters_tiny_helpers_and_live_heap_ops() {
        let mut ssa = build_numeric_ssa();
        assert!(is_ssa_func_pic_cacheable(&ssa));

        // Tiny one-line helper below `MIN_SSA_CACHE_INSTS` must not churn disk cache.
        let tiny_prog = parse_program("function inc(x) { return (x + 1) | 0; }", false).unwrap();
        let Stmt::FuncDecl(tiny_fn) = &tiny_prog.body[0] else {
            panic!("expected func");
        };
        let mut fb = FunctionFeedback::new(1);
        fb.param_types = vec![TypeFeedback::INT32];
        let ctx = BuildContext {
            script_id: 2,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &crate::fxhash::FxHashMap::default(),
            callees_by_id: &crate::fxhash::FxHashMap::default(),
            mono_props: &crate::fxhash::FxHashMap::default(),
            poly_props: &crate::fxhash::FxHashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &crate::fxhash::FxHashMap::default(),
            global_lex_slots: &crate::fxhash::FxHashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
        };
        let mut tiny_ssa = build_ssa_func(tiny_fn, &ctx).expect("build tiny");
        optimize_ssa_func(&mut tiny_ssa);
        assert!(ssa_func_inst_count(&tiny_ssa) < MIN_SSA_CACHE_INSTS);
        assert!(!is_ssa_func_pic_cacheable(&tiny_ssa));

        // Adding a process-specific `GuardShape` immediately marks it non-cacheable.
        let p0 = ssa.blocks[0].insts[0].id;
        let did = ssa.add_deopt(1, 0, Vec::new());
        ssa.emit(
            ssa.blocks[0].id,
            SsaType::ObjRef,
            SsaOp::GuardShape {
                obj: p0,
                shape: ShapeId(7),
                deopt: did,
            },
        );
        assert!(!is_ssa_func_pic_cacheable(&ssa));
    }

    #[test]
    fn ssa_cache_roundtrip_hits_with_distinct_compile_ids_and_rejects_corrupt_bytes() {
        let ssa = build_numeric_ssa();
        let cache = TestSsaCache::new();
        let key = ssa_cache_key(&ssa, &cache);
        assert_eq!(key.tier, shoken::CACHE_TIER_JS_SSA);

        let id1 = crate::jit_ssa::next_ssa_compile_id();
        let id2 = crate::jit_ssa::next_ssa_compile_id();
        assert_ne!(id1, id2);

        let (c1, hit1) = lower_ssa_func_cached(&ssa, id1, &key, &cache).expect("miss");
        assert!(!hit1);
        assert_eq!(cache.stores.load(Ordering::Relaxed), 1);

        // Second materialization with a DIFFERENT compile_id still hits the exact same cache entry!
        let (c2, hit2) = lower_ssa_func_cached(&ssa, id2, &key, &cache).expect("hit");
        assert!(hit2);
        assert_eq!(cache.stores.load(Ordering::Relaxed), 1);
        assert_eq!(c1.std_offset, c2.std_offset);
        assert_eq!(c1.fast_offset, c2.fast_offset);

        // Corrupt cached bytes: must fail open and recompile cleanly.
        {
            let mut m = cache.map.lock().unwrap();
            let entry = m.get_mut(&key.to_key_bytes()).unwrap();
            entry[0] ^= 0xff;
        }
        let id3 = crate::jit_ssa::next_ssa_compile_id();
        let (_c3, hit3) = lower_ssa_func_cached(&ssa, id3, &key, &cache).expect("recomp");
        assert!(!hit3);
        assert_eq!(cache.stores.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn identical_hot_functions_in_two_scripts_both_hit_cache_and_install_independently() {
        let cache = Arc::new(TestSsaCache::new());
        let make_script = |name: &str| {
            format!(
                r#"
                function {name}(a, b, n) {{
                    var acc = 0;
                    for (var i = 0; i < n; i++) {{
                        acc = acc + a + b;
                    }}
                    return acc;
                }}
                var out = 0;
                for (var r = 0; r < 600; r++) {{
                    out = {name}(3, 4, 200);
                }}
                out;
                "#
            )
        };
        let mut rt = Box::new(Runtime::new());
        rt.code_cache = Some(cache.clone());
        let v1 = crate::compiler::eval_script_source(&mut rt, &make_script("kernA"), false)
            .expect("eval A");
        let v2 = crate::compiler::eval_script_source(&mut rt, &make_script("kernB"), false)
            .expect("eval B");
        assert_eq!(v1.as_number(), Some(1400.0));
        assert_eq!(v2.as_number(), Some(1400.0));
        // Submit both scripts concurrently so both Tier-2 jobs are pending at once
        // (the exact race that previously dropped the second script on compile_id collision).
        let sids: Vec<u32> = rt
            .scripts
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i as u32))
            .collect();
        for sid in sids {
            for _ in 0..8 {
                rt.maybe_tier_up_script(sid, false, 65_536);
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !rt.pending_tier2_scripts.is_empty() {
            rt.poll_pending_tier2();
            if !rt.pending_tier2_scripts.is_empty() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for Tier-2 JS-SSA background compile"
                );
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        assert!(
            rt.ssa_tier2_metas.len() >= 2,
            "both scripts with identical kernels must install under distinct compile_ids, got {}",
            rt.ssa_tier2_metas.len()
        );
        // Both kernels must execute AND deopt independently via their patched GOT compile_ids.
        let r = crate::compiler::eval_script_source(
            &mut rt,
            "kernA(3, 4, 200) + kernB(3, 4, 200) + kernA(1.5, 2.5, 4) + kernB(2.5, 3.5, 4)",
            false,
        )
        .expect("eval both + deopt");
        assert_eq!(r.as_number(), Some(2840.0));
    }

    #[test]
    fn cached_js_ssa_executes_and_deopts_cleanly_across_runtimes() {
        let cache = Arc::new(TestSsaCache::new());
        let src = r#"
            function sumKernel(a, b, n) {
                var acc = 0;
                for (var i = 0; i < n; i++) {
                    acc = acc + a + b;
                }
                return acc;
            }
            var total = 0;
            for (var r = 0; r < 600; r++) {
                total = sumKernel(3, 4, 200);
            }
            // Trigger deopt after Tier-2 install by passing non-int32 floats.
            total + sumKernel(1.5, 2.5, 4);
        "#;

        let run_once = |cache: Arc<TestSsaCache>| -> f64 {
            let mut rt = Box::new(Runtime::new());
            rt.code_cache = Some(cache);
            let res = crate::compiler::eval_script_source(&mut rt, src, false).expect("eval");
            // Wait briefly for background Tier-2 if still in flight, then re-call.
            for _ in 0..200 {
                if !rt.pending_tier2_scripts.is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    rt.poll_pending_tier2();
                } else {
                    break;
                }
            }
            let r2 = crate::compiler::eval_script_source(
                &mut rt,
                "sumKernel(3, 4, 200) + sumKernel(1.5, 2.5, 4)",
                false,
            )
            .expect("eval 2");
            let _ = res;
            r2.as_number().expect("number")
        };

        let v1 = run_once(cache.clone());
        assert_eq!(v1, 1416.0);
        let stores_after_1 = cache.stores.load(Ordering::Relaxed);
        assert!(
            stores_after_1 >= 1,
            "first run should store cached artifacts"
        );

        let v2 = run_once(cache.clone());
        assert_eq!(v2, 1416.0);
        assert!(
            cache.hits.load(Ordering::Relaxed) >= 1,
            "second runtime should hit shared CodeCache"
        );
    }
}
