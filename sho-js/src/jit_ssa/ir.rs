//! JS-semantic typed SSA IR for the Rank-2 optimizing compiler (`jit_ssa`).
//!
//! Operates above Cranelift CLIF so JavaScript-specific invariants — hidden
//! shapes (`ShapeId`), `TypedArray` kinds/detachment, dense array element
//! kinds, JS alias classes, speculative call targets, and deoptimization
//! snapshots — are first-class typed SSA values that can be analyzed,
//! unboxed, inlined, hoisted (LICM), and bounds-check eliminated (BCE) before
//! lowering to `cranelift-frontend`.

use crate::gc::TypedArrayKind;
use crate::value::ShapeId;

/// Basic block identifier inside an [`SsaFunc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// SSA value identifier inside an [`SsaFunc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValId(pub u32);

/// Deoptimization safepoint identifier indexing [`SsaFunc::deopts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeoptId(pub u32);

/// Static machine/JS representation of an [`SsaInst`] result or block parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaType {
    /// NaN-boxed 64-bit `JsValue` (GC-traceable when holding an object/string/env/bigint).
    Any,
    /// Unboxed signed 32-bit integer (exact JS integer in `i32::MIN..=i32::MAX`).
    Int32,
    /// Unboxed IEEE-754 double (`f64`).
    Float64,
    /// Unboxed boolean (`0` or `1` in `i32`).
    Bool,
    /// Unboxed unsigned 32-bit value (array/TypedArray length or index).
    U32,
    /// Guarded 32-bit `GcRef` index of a live JS heap object (GC-traceable
    /// in Cranelift `user_stack_maps` as an `I32` object root).
    ObjRef,
    /// Unboxed 64-bit native memory pointer (TypedArray/Array element buffer).
    Ptr,
}

impl SsaType {
    /// True iff values of this type may hold a GC heap pointer and must be
    /// tracked in Cranelift `user_stack_maps` across safepoint calls.
    #[inline]
    pub const fn needs_gc_root(self) -> bool {
        matches!(self, Self::Any | Self::ObjRef)
    }
}

/// Disjoint JS-semantic memory alias classes used by LICM and Cranelift `MemFlags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AliasClass {
    /// Pure value computation with no heap memory reads or writes.
    None,
    /// Object hidden-class (`ShapeId`) header field; mutated only by shape
    /// transitions / generic calls (`HeapAny`), disjoint from own-slot stores
    /// and TypedArray/Array element stores.
    ObjShape,
    /// Specific own data property slot on a specific object shape.
    ObjProp { shape: ShapeId, slot: u16 },
    /// Element buffer bytes of any `TypedArray` (disjoint from JS object slots & headers).
    TypedArrayData,
    /// `TypedArray` header fields (`data_ptr`, `live_len`; mutated only by detach/resize/calls).
    TypedArrayHeader,
    /// Backing element buffer of a dense JS `Array`.
    ArrayData,
    /// Dense JS `Array` header (`ptr`, `len`, `elem_kind`; mutated by push/pop/resize/calls).
    ArrayHeader,
    /// Mutation of both dense JS `Array` header and element data (e.g. `ArrayPush`).
    ArrayMut,
    /// Runtime global validity flags (`fast_math_valid`, `fast_ta_valid`, `fast_array_proto`),
    /// mutated only by generic heap/prototype effects (`HeapAny`), never by
    /// element or own-property stores.
    RuntimeFlags,
    /// Specific slot on `globalThis` (used by `GuardGlobalCallee` / `LoadGlobalSlot`),
    /// disjoint from TypedArray/Array data and headers.
    GlobalSlot { slot: u16 },
    /// Specific slot in a captured `JsEnv` closure environment.
    EnvSlot { slot: u16 },
    /// Specific global lexical cell in `rt.global_lex_cells` (`let` / `const`).
    GlobalLex { slot: u32 },
    /// Arbitrary JS heap effect (calls, unknown stores); aliases all classes.
    HeapAny,
}

impl AliasClass {
    /// Returns `true` if a read of `self` may alias a write of `written`.
    #[inline]
    pub const fn may_alias(self, written: Self) -> bool {
        match (self, written) {
            (Self::None, _) | (_, Self::None) => false,
            (Self::HeapAny, _) | (_, Self::HeapAny) => true,
            (
                Self::ObjProp {
                    shape: s1,
                    slot: k1,
                },
                Self::ObjProp {
                    shape: s2,
                    slot: k2,
                },
            ) => s1.0 == s2.0 && k1 == k2,
            (Self::GlobalSlot { slot: k1 }, Self::GlobalSlot { slot: k2 })
            | (Self::GlobalSlot { slot: k1 }, Self::ObjProp { slot: k2, .. })
            | (Self::ObjProp { slot: k1, .. }, Self::GlobalSlot { slot: k2 }) => k1 == k2,
            (Self::EnvSlot { slot: k1 }, Self::EnvSlot { slot: k2 }) => k1 == k2,
            (Self::GlobalLex { slot: k1 }, Self::GlobalLex { slot: k2 }) => k1 == k2,
            (Self::GlobalSlot { .. }, Self::ObjShape)
            | (Self::ObjShape, Self::GlobalSlot { .. }) => true,
            (Self::ObjShape, Self::ObjShape)
            | (Self::TypedArrayData, Self::TypedArrayData)
            | (Self::TypedArrayHeader, Self::TypedArrayHeader)
            | (Self::ArrayData, Self::ArrayData)
            | (Self::ArrayHeader, Self::ArrayHeader)
            | (Self::ArrayMut, Self::ArrayMut)
            | (Self::ArrayMut, Self::ArrayData)
            | (Self::ArrayData, Self::ArrayMut)
            | (Self::ArrayMut, Self::ArrayHeader)
            | (Self::ArrayHeader, Self::ArrayMut)
            | (Self::RuntimeFlags, Self::RuntimeFlags) => true,
            _ => false,
        }
    }
}

/// Comparison predicate shared by unboxed `i32` and `f64` comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Snapshot of live JS variable bindings and SSA state captured at a
/// speculative guard so a cold deopt side-exit can either fast-restart
/// (pure prefix) or resume exact mid-function execution in the deopt
/// interpreter without duplicating any side effect.
#[derive(Clone, Debug)]
pub struct DeoptSnapshot {
    pub id: DeoptId,
    /// Bitmask from [`crate::feedback::deopt_reason`].
    pub reason: u32,
    /// Logical statement index inside the function.
    pub resume_site: u32,
    /// Live JS local bindings `(var_name, ssa_value)` at this guard point.
    pub locals: Vec<(String, ValId)>,
    /// Block containing the guarding instruction (populated by `compute_deopt_liveness`).
    pub bb: BlockId,
    /// Instruction index inside `bb` (populated by `compute_deopt_liveness`).
    pub inst_idx: u32,
    /// True iff no `Store*` or `Call*` can execute along any path from entry
    /// to this guard, permitting zero-overhead entry restart on baseline code.
    pub is_pure_prefix: bool,
    /// Exact `(ValId, SsaType)` values live across this guard for mid-function
    /// deopt continuation (excludes non-serializable `SsaType::Ptr`).
    pub live_vals: Vec<(ValId, SsaType)>,
}

/// Typed JS-semantic SSA instruction opcode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SsaOp {
    // --- Constants & entry ---
    ConstI32(i32),
    /// IEEE-754 f64 bit pattern (`f64::to_bits()`).
    ConstF64(u64),
    ConstBool(bool),
    /// Raw NaN-boxed `JsValue` bit pattern.
    ConstBits(u64),
    /// Function formal parameter `idx` (arrives as `SsaType::Any`).
    Param(u16),
    /// Receiver `this` value (`SsaType::Any`).
    ThisVal,
    /// Block parameter (SSA phi) `idx` of the enclosing block.
    BlockParam(u16),

    // --- Speculative guards (jump to cold deopt side-exit on failure) ---
    GuardInt32 {
        val: ValId,
        deopt: DeoptId,
    },
    GuardNumber {
        val: ValId,
        deopt: DeoptId,
    },
    GuardShape {
        obj: ValId,
        shape: ShapeId,
        deopt: DeoptId,
    },
    GuardTypedArray {
        obj: ValId,
        kind: TypedArrayKind,
        deopt: DeoptId,
    },
    GuardDenseArray {
        obj: ValId,
        elem_kind: u8,
        deopt: DeoptId,
    },
    GuardCallee {
        callee: ValId,
        expected_table_slot: u32,
        deopt: DeoptId,
    },
    /// Guards that `globalThis` (`global_obj_ref`, `proto_epoch`) at `slot`
    /// still holds the compiled function at `expected_table_slot` (hoistable out
    /// of call-free loops!).
    GuardGlobalCallee {
        global_obj_ref: u32,
        proto_epoch: u32,
        slot: u16,
        expected_table_slot: u32,
        deopt: DeoptId,
    },
    /// Guards that sloppy-mode `this` is already a JS object (not primitive/nullish).
    GuardThisObject {
        val: ValId,
        deopt: DeoptId,
    },
    GuardGeZeroI32 {
        val: ValId,
        deopt: DeoptId,
    },
    /// Hoisted loop-bound check: succeeds if `limit_i32 <= 0` OR `(limit_i32 as u32) <= len_u32`.
    GuardLoopBound {
        limit_i32: ValId,
        len_u32: ValId,
        deopt: DeoptId,
    },
    GuardFastMathValid {
        deopt: DeoptId,
    },
    GuardFastTaValid {
        deopt: DeoptId,
    },
    GuardFastArrayValid {
        deopt: DeoptId,
    },
    /// Deopts if a boxed `JsValue` loaded from `ARRAY_ELEM_BOXED` is `JsValue::EMPTY` (hole);
    /// returns `val` on fast path or falls back to `get_property_val(arr_ref, idx)` in deopt.
    GuardNotHole {
        arr_ref: ValId,
        idx: ValId,
        val: ValId,
        deopt: DeoptId,
    },

    // --- Boxing / unboxing / numeric conversions ---
    BoxI32(ValId),
    BoxF64(ValId),
    BoxBool(ValId),
    /// Boxes a guarded `ObjRef` (`u32`) into a NaN-boxed `JsValue` (`TAG_OBJECT`).
    BoxObj(ValId),
    I32ToF64(ValId),
    /// Converts an unsigned 32-bit integer (`SsaType::U32`) to an exact IEEE-754 `f64`.
    U32ToF64(ValId),
    /// JavaScript `ToInt32` (`| 0`) truncation of `f64` -> `i32`.
    F64ToI32Trunc(ValId),
    I32ToU32(ValId),
    U32ToI32(ValId),

    // --- Unboxed i32 arithmetic & bitwise ---
    I32Add(ValId, ValId),
    /// BCE-proven non-overflowing `i32` addition (lowers identically to `I32Add`,
    /// but uses full JS `op_add` in mid-function deopt instead of wrapping `i32`).
    I32AddNoOvf(ValId, ValId),
    I32Sub(ValId, ValId),
    I32Mul(ValId, ValId),
    I32AddChecked {
        lhs: ValId,
        rhs: ValId,
        deopt: DeoptId,
    },
    I32SubChecked {
        lhs: ValId,
        rhs: ValId,
        deopt: DeoptId,
    },
    I32MulChecked {
        lhs: ValId,
        rhs: ValId,
        deopt: DeoptId,
    },
    I32BitAnd(ValId, ValId),
    I32BitOr(ValId, ValId),
    I32BitXor(ValId, ValId),
    I32Shl(ValId, ValId),
    I32Shr(ValId, ValId),
    I32Ushr(ValId, ValId),
    I32BitNot(ValId),

    // --- Unboxed f64 arithmetic & math intrinsics ---
    F64Add(ValId, ValId),
    F64Sub(ValId, ValId),
    F64Mul(ValId, ValId),
    F64Div(ValId, ValId),
    F64Min(ValId, ValId),
    F64Max(ValId, ValId),
    F64Neg(ValId),
    F64Abs(ValId),
    F64Sqrt(ValId),
    F64Floor(ValId),
    F64Ceil(ValId),
    F64Trunc(ValId),
    F64Round(ValId),

    // --- Comparisons & boolean logic ---
    I32Cmp {
        cc: CmpOp,
        lhs: ValId,
        rhs: ValId,
    },
    F64Cmp {
        cc: CmpOp,
        lhs: ValId,
        rhs: ValId,
    },
    /// ECMA-262 `ToBoolean(f64)`: true iff `!val.is_nan() && val != 0.0` (ordered `!= 0.0`).
    F64IsTruthy(ValId),
    BoolNot(ValId),

    // --- JS-alias-tagged object, TypedArray, and dense Array memory ops ---
    LoadObjProp {
        obj_ref: ValId,
        shape: ShapeId,
        slot: u16,
        is_inline: bool,
        prop_name: String,
    },
    StoreObjProp {
        obj_ref: ValId,
        shape: ShapeId,
        slot: u16,
        is_inline: bool,
        prop_name: String,
        val: ValId,
    },
    /// Adds a new own data property to an object, advancing `from_shape` -> `to_shape`.
    StoreObjPropTransition {
        obj_ref: ValId,
        from_shape: ShapeId,
        to_shape: ShapeId,
        slot: u16,
        is_inline: bool,
        prop_name: String,
        val: ValId,
        deopt: DeoptId,
    },
    /// Allocates an ordinary JS object with pre-built `shape` and initial boxed `slots`.
    AllocObj {
        shape: ShapeId,
        slots: Vec<ValId>,
    },
    /// Allocates a dense JS `Array` of `elem_kind` initialized with `elems`.
    AllocArr {
        elem_kind: u8,
        elems: Vec<ValId>,
    },
    /// Single-element `Array.prototype.push(val)` on a guarded dense `Array`.
    ArrayPush {
        arr_ref: ValId,
        elem_kind: u8,
        val: ValId,
        deopt: DeoptId,
    },
    LoadTaPtr {
        ta_ref: ValId,
    },
    LoadTaLen {
        ta_ref: ValId,
    },
    BoundsCheck {
        idx: ValId,
        len: ValId,
        deopt: DeoptId,
    },
    LoadTaElem {
        ta_ref: ValId,
        ptr: ValId,
        idx: ValId,
        kind: TypedArrayKind,
    },
    StoreTaElem {
        ta_ref: ValId,
        ptr: ValId,
        idx: ValId,
        kind: TypedArrayKind,
        val: ValId,
    },
    LoadArrPtr {
        arr_ref: ValId,
    },
    LoadArrLen {
        arr_ref: ValId,
    },
    LoadArrElem {
        arr_ref: ValId,
        ptr: ValId,
        idx: ValId,
        elem_kind: u8,
    },
    StoreArrElem {
        arr_ref: ValId,
        ptr: ValId,
        idx: ValId,
        elem_kind: u8,
        val: ValId,
    },

    // --- Global, closure environment, and general JS call ops ---
    /// Reads `globalThis.slots[slot]` guarded by `rt.global_obj == global_obj_ref`
    /// and `rt.proto_epoch == proto_epoch`.
    LoadGlobalSlot {
        global_obj_ref: u32,
        proto_epoch: u32,
        slot: u16,
        name: String,
        deopt: DeoptId,
    },
    /// Reads `rt.global_lex_cells[slot].val` after checking `global_lex_ptr != 0`,
    /// `slot < global_lex_len`, and `flags != GLOBAL_LEX_UNDECLARED`.
    LoadGlobalLex {
        slot: u32,
        is_const: bool,
        name: String,
        deopt: DeoptId,
    },
    /// Pure boolean check: `callee` is a `JsFunction::Compiled` whose
    /// `table_slot == expected_table_slot` (no deopt; used with 2-way inline/slow CFG).
    IsCallee {
        callee: ValId,
        expected_table_slot: u32,
    },
    /// Loads `CompiledFnData::env_raw` (`ObjRef`) from a `callee` that passed `IsCallee`.
    LoadFnEnv {
        callee: ValId,
    },
    /// Loads `rt.envs[env_ref].slots[slot]`, deopting if uninitialized (`V_EMPTY` TDZ).
    LoadEnvSlot {
        env_ref: ValId,
        slot: u16,
        deopt: DeoptId,
    },
    /// Stores `val` into `rt.envs[env_ref].slots[slot]` (deopting on TDZ `V_EMPTY`)
    /// with generational GC write barrier when `val` may hold a GC reference.
    StoreEnvSlot {
        env_ref: ValId,
        slot: u16,
        val: ValId,
        deopt: DeoptId,
    },
    /// Invokes an arbitrary JS value `callee(args...)` with `this = undefined`,
    /// propagating exceptions (`V_EMPTY`).
    CallJsVal {
        callee: ValId,
        args: Vec<ValId>,
    },

    /// Guards that `rt.proto_epoch == proto_epoch` (for speculative prototype
    /// method/getter/property specialization).
    GuardProtoEpoch {
        proto_epoch: u32,
        deopt: DeoptId,
    },
    /// Guards that `obj` is an ordinary object whose `proto_raw == proto_ref`
    /// and whose `shape` is one of `shapes` (up to 4 polymorphic shapes).
    GuardPolyProto {
        obj: ValId,
        proto_ref: u32,
        shapes: Vec<ShapeId>,
        deopt: DeoptId,
    },
    /// 2–4-way polymorphic own data property load `(shape, slot, is_inline)`.
    LoadPolyOwnProp {
        obj: ValId,
        entries: Vec<(ShapeId, u16, bool)>,
        prop_name: String,
        deopt: DeoptId,
    },

    // --- Direct calls & cooperative loop safepoints ---
    CallSelfFast {
        args: Vec<ValId>,
    },
    LoopTickCheck,
    /// Zero-memory cooperative loop poll for counted `+1` induction variables:
    /// polls runtime every 4096 iterations via `(iv & 4095) == 0` in registers.
    LoopTickCheckIv(ValId),
}

impl SsaOp {
    /// Returns the memory alias class read by this instruction.
    #[inline]
    pub const fn read_alias(&self) -> AliasClass {
        match *self {
            Self::LoadObjProp { shape, slot, .. } => AliasClass::ObjProp { shape, slot },
            Self::LoadTaPtr { .. } | Self::LoadTaLen { .. } | Self::GuardTypedArray { .. } => {
                AliasClass::TypedArrayHeader
            }
            Self::LoadTaElem { .. } => AliasClass::TypedArrayData,
            Self::LoadArrPtr { .. }
            | Self::LoadArrLen { .. }
            | Self::GuardDenseArray { .. }
            | Self::ArrayPush { .. } => AliasClass::ArrayHeader,
            Self::LoadArrElem { .. } => AliasClass::ArrayData,
            Self::GuardShape { .. }
            | Self::StoreObjPropTransition { .. }
            | Self::LoadFnEnv { .. } => AliasClass::ObjShape,
            Self::GuardFastMathValid { .. }
            | Self::GuardFastTaValid { .. }
            | Self::GuardFastArrayValid { .. }
            | Self::GuardProtoEpoch { .. } => AliasClass::RuntimeFlags,
            Self::GuardPolyProto { .. } | Self::LoadPolyOwnProp { .. } => AliasClass::ObjShape,
            Self::GuardGlobalCallee { slot, .. } | Self::LoadGlobalSlot { slot, .. } => {
                AliasClass::GlobalSlot { slot }
            }
            Self::LoadGlobalLex { slot, is_const, .. } => {
                if is_const {
                    AliasClass::None
                } else {
                    AliasClass::GlobalLex { slot }
                }
            }
            Self::LoadEnvSlot { slot, .. } => AliasClass::EnvSlot { slot },
            Self::CallSelfFast { .. } | Self::CallJsVal { .. } => AliasClass::HeapAny,
            _ => AliasClass::None,
        }
    }

    /// Returns the memory alias class written by this instruction.
    #[inline]
    pub const fn write_alias(&self) -> AliasClass {
        match *self {
            Self::StoreObjProp { shape, slot, .. } => AliasClass::ObjProp { shape, slot },
            Self::StoreObjPropTransition { .. } => AliasClass::ObjShape,
            Self::StoreTaElem { .. } => AliasClass::TypedArrayData,
            Self::StoreArrElem { .. } => AliasClass::ArrayData,
            Self::ArrayPush { .. } => AliasClass::ArrayMut,
            Self::StoreEnvSlot { slot, .. } => AliasClass::EnvSlot { slot },
            Self::CallSelfFast { .. } | Self::CallJsVal { .. } => AliasClass::HeapAny,
            _ => AliasClass::None,
        }
    }

    /// True if this instruction is a speculative guard or traps/exits (cannot be
    /// deleted by DCE even if its result value is unused).
    #[inline]
    pub const fn is_guard_or_effect(&self) -> bool {
        matches!(
            self,
            Self::GuardInt32 { .. }
                | Self::GuardNumber { .. }
                | Self::GuardShape { .. }
                | Self::GuardTypedArray { .. }
                | Self::GuardDenseArray { .. }
                | Self::GuardCallee { .. }
                | Self::GuardGlobalCallee { .. }
                | Self::GuardThisObject { .. }
                | Self::GuardGeZeroI32 { .. }
                | Self::GuardLoopBound { .. }
                | Self::GuardFastMathValid { .. }
                | Self::GuardFastTaValid { .. }
                | Self::GuardFastArrayValid { .. }
                | Self::GuardProtoEpoch { .. }
                | Self::GuardPolyProto { .. }
                | Self::LoadPolyOwnProp { .. }
                | Self::GuardNotHole { .. }
                | Self::I32AddChecked { .. }
                | Self::I32SubChecked { .. }
                | Self::I32MulChecked { .. }
                | Self::BoundsCheck { .. }
                | Self::LoadGlobalSlot { .. }
                | Self::LoadGlobalLex { .. }
                | Self::LoadEnvSlot { .. }
                | Self::StoreEnvSlot { .. }
                | Self::CallJsVal { .. }
                | Self::StoreObjProp { .. }
                | Self::StoreObjPropTransition { .. }
                | Self::AllocObj { .. }
                | Self::AllocArr { .. }
                | Self::ArrayPush { .. }
                | Self::StoreTaElem { .. }
                | Self::StoreArrElem { .. }
                | Self::CallSelfFast { .. }
                | Self::LoopTickCheck
                | Self::LoopTickCheckIv(_)
        )
    }

    /// True if this instruction can be hoisted out of a loop when all operands
    /// are loop-invariant and its `read_alias()` does not alias any loop write.
    #[inline]
    pub const fn is_hoistable(&self) -> bool {
        matches!(
            self,
            Self::ConstI32(_)
                | Self::ConstF64(_)
                | Self::ConstBool(_)
                | Self::ConstBits(_)
                | Self::GuardInt32 { .. }
                | Self::GuardNumber { .. }
                | Self::GuardShape { .. }
                | Self::GuardTypedArray { .. }
                | Self::GuardDenseArray { .. }
                | Self::GuardCallee { .. }
                | Self::GuardGlobalCallee { .. }
                | Self::GuardThisObject { .. }
                | Self::GuardGeZeroI32 { .. }
                | Self::GuardLoopBound { .. }
                | Self::GuardFastMathValid { .. }
                | Self::GuardFastTaValid { .. }
                | Self::GuardFastArrayValid { .. }
                | Self::GuardProtoEpoch { .. }
                | Self::GuardPolyProto { .. }
                | Self::LoadPolyOwnProp { .. }
                | Self::BoxI32(_)
                | Self::BoxF64(_)
                | Self::BoxBool(_)
                | Self::BoxObj(_)
                | Self::I32ToF64(_)
                | Self::U32ToF64(_)
                | Self::F64ToI32Trunc(_)
                | Self::I32ToU32(_)
                | Self::U32ToI32(_)
                | Self::I32Add(_, _)
                | Self::I32AddNoOvf(_, _)
                | Self::I32Sub(_, _)
                | Self::I32Mul(_, _)
                | Self::I32BitAnd(_, _)
                | Self::I32BitOr(_, _)
                | Self::I32BitXor(_, _)
                | Self::I32Shl(_, _)
                | Self::I32Shr(_, _)
                | Self::I32Ushr(_, _)
                | Self::I32BitNot(_)
                | Self::F64Add(_, _)
                | Self::F64Sub(_, _)
                | Self::F64Mul(_, _)
                | Self::F64Div(_, _)
                | Self::F64Min(_, _)
                | Self::F64Max(_, _)
                | Self::F64Neg(_)
                | Self::F64Abs(_)
                | Self::F64Sqrt(_)
                | Self::F64Floor(_)
                | Self::F64Ceil(_)
                | Self::F64Trunc(_)
                | Self::F64Round(_)
                | Self::I32Cmp { .. }
                | Self::F64Cmp { .. }
                | Self::F64IsTruthy(_)
                | Self::BoolNot(_)
                | Self::LoadObjProp { .. }
                | Self::LoadGlobalSlot { .. }
                | Self::LoadGlobalLex { .. }
                | Self::IsCallee { .. }
                | Self::LoadFnEnv { .. }
                | Self::LoadEnvSlot { .. }
                | Self::LoadTaPtr { .. }
                | Self::LoadTaLen { .. }
                | Self::LoadArrPtr { .. }
                | Self::LoadArrLen { .. }
        )
    }

    /// Visits every [`ValId`] operand read by this instruction.
    pub fn visit_operands(&self, mut f: impl FnMut(ValId)) {
        match self {
            Self::ConstI32(_)
            | Self::ConstF64(_)
            | Self::ConstBool(_)
            | Self::ConstBits(_)
            | Self::Param(_)
            | Self::ThisVal
            | Self::BlockParam(_)
            | Self::GuardFastMathValid { .. }
            | Self::GuardFastTaValid { .. }
            | Self::GuardFastArrayValid { .. }
            | Self::GuardProtoEpoch { .. }
            | Self::GuardGlobalCallee { .. }
            | Self::LoadGlobalSlot { .. }
            | Self::LoadGlobalLex { .. }
            | Self::LoopTickCheck => {}
            Self::GuardInt32 { val, .. }
            | Self::GuardNumber { val, .. }
            | Self::GuardThisObject { val, .. }
            | Self::GuardGeZeroI32 { val, .. }
            | Self::BoxI32(val)
            | Self::BoxF64(val)
            | Self::BoxBool(val)
            | Self::BoxObj(val)
            | Self::I32ToF64(val)
            | Self::U32ToF64(val)
            | Self::F64ToI32Trunc(val)
            | Self::I32ToU32(val)
            | Self::U32ToI32(val)
            | Self::I32BitNot(val)
            | Self::F64Neg(val)
            | Self::F64Abs(val)
            | Self::F64Sqrt(val)
            | Self::F64Floor(val)
            | Self::F64Ceil(val)
            | Self::F64Trunc(val)
            | Self::F64Round(val)
            | Self::F64IsTruthy(val)
            | Self::BoolNot(val)
            | Self::LoopTickCheckIv(val) => f(*val),
            Self::GuardNotHole {
                arr_ref, idx, val, ..
            } => {
                f(*arr_ref);
                f(*idx);
                f(*val);
            }
            Self::GuardShape { obj, .. }
            | Self::GuardTypedArray { obj, .. }
            | Self::GuardDenseArray { obj, .. } => f(*obj),
            Self::GuardCallee { callee, .. } => f(*callee),
            Self::GuardLoopBound {
                limit_i32: lhs,
                len_u32: rhs,
                ..
            }
            | Self::I32Add(lhs, rhs)
            | Self::I32AddNoOvf(lhs, rhs)
            | Self::I32Sub(lhs, rhs)
            | Self::I32Mul(lhs, rhs)
            | Self::I32AddChecked { lhs, rhs, .. }
            | Self::I32SubChecked { lhs, rhs, .. }
            | Self::I32MulChecked { lhs, rhs, .. }
            | Self::I32BitAnd(lhs, rhs)
            | Self::I32BitOr(lhs, rhs)
            | Self::I32BitXor(lhs, rhs)
            | Self::I32Shl(lhs, rhs)
            | Self::I32Shr(lhs, rhs)
            | Self::I32Ushr(lhs, rhs)
            | Self::F64Add(lhs, rhs)
            | Self::F64Sub(lhs, rhs)
            | Self::F64Mul(lhs, rhs)
            | Self::F64Div(lhs, rhs)
            | Self::F64Min(lhs, rhs)
            | Self::F64Max(lhs, rhs)
            | Self::I32Cmp { lhs, rhs, .. }
            | Self::F64Cmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::LoadObjProp { obj_ref, .. } => f(*obj_ref),
            Self::StoreObjProp { obj_ref, val, .. }
            | Self::StoreObjPropTransition { obj_ref, val, .. }
            | Self::ArrayPush {
                arr_ref: obj_ref,
                val,
                ..
            } => {
                f(*obj_ref);
                f(*val);
            }
            Self::AllocObj { slots: args, .. }
            | Self::AllocArr { elems: args, .. }
            | Self::CallSelfFast { args } => {
                for &a in args {
                    f(a);
                }
            }
            Self::LoadTaPtr { ta_ref } | Self::LoadTaLen { ta_ref } => f(*ta_ref),
            Self::LoadArrPtr { arr_ref } | Self::LoadArrLen { arr_ref } => f(*arr_ref),
            Self::BoundsCheck { idx, len, .. } => {
                f(*idx);
                f(*len);
            }
            Self::LoadTaElem {
                ta_ref: obj_ref,
                ptr,
                idx,
                ..
            }
            | Self::LoadArrElem {
                arr_ref: obj_ref,
                ptr,
                idx,
                ..
            } => {
                f(*obj_ref);
                f(*ptr);
                f(*idx);
            }
            Self::IsCallee { callee: v, .. }
            | Self::LoadFnEnv { callee: v }
            | Self::LoadEnvSlot { env_ref: v, .. }
            | Self::GuardPolyProto { obj: v, .. }
            | Self::LoadPolyOwnProp { obj: v, .. } => f(*v),
            Self::StoreEnvSlot { env_ref, val, .. } => {
                f(*env_ref);
                f(*val);
            }
            Self::CallJsVal { callee, args } => {
                f(*callee);
                for &a in args {
                    f(a);
                }
            }
            Self::StoreTaElem {
                ta_ref: obj_ref,
                ptr,
                idx,
                val,
                ..
            }
            | Self::StoreArrElem {
                arr_ref: obj_ref,
                ptr,
                idx,
                val,
                ..
            } => {
                f(*obj_ref);
                f(*ptr);
                f(*idx);
                f(*val);
            }
        }
    }

    /// Rewrites every [`ValId`] operand using `f`.
    pub fn map_operands(&mut self, mut f: impl FnMut(ValId) -> ValId) {
        match self {
            Self::ConstI32(_)
            | Self::ConstF64(_)
            | Self::ConstBool(_)
            | Self::ConstBits(_)
            | Self::Param(_)
            | Self::ThisVal
            | Self::BlockParam(_)
            | Self::GuardFastMathValid { .. }
            | Self::GuardFastTaValid { .. }
            | Self::GuardFastArrayValid { .. }
            | Self::GuardProtoEpoch { .. }
            | Self::GuardGlobalCallee { .. }
            | Self::LoadGlobalSlot { .. }
            | Self::LoadGlobalLex { .. }
            | Self::LoopTickCheck => {}
            Self::GuardInt32 { val, .. }
            | Self::GuardNumber { val, .. }
            | Self::GuardThisObject { val, .. }
            | Self::GuardGeZeroI32 { val, .. }
            | Self::BoxI32(val)
            | Self::BoxF64(val)
            | Self::BoxBool(val)
            | Self::BoxObj(val)
            | Self::I32ToF64(val)
            | Self::U32ToF64(val)
            | Self::F64ToI32Trunc(val)
            | Self::I32ToU32(val)
            | Self::U32ToI32(val)
            | Self::I32BitNot(val)
            | Self::F64Neg(val)
            | Self::F64Abs(val)
            | Self::F64Sqrt(val)
            | Self::F64Floor(val)
            | Self::F64Ceil(val)
            | Self::F64Trunc(val)
            | Self::F64Round(val)
            | Self::F64IsTruthy(val)
            | Self::BoolNot(val)
            | Self::LoopTickCheckIv(val) => *val = f(*val),
            Self::GuardNotHole {
                arr_ref, idx, val, ..
            } => {
                *arr_ref = f(*arr_ref);
                *idx = f(*idx);
                *val = f(*val);
            }
            Self::GuardShape { obj, .. }
            | Self::GuardTypedArray { obj, .. }
            | Self::GuardDenseArray { obj, .. } => *obj = f(*obj),
            Self::GuardCallee { callee, .. } => *callee = f(*callee),
            Self::GuardLoopBound {
                limit_i32: lhs,
                len_u32: rhs,
                ..
            }
            | Self::I32Add(lhs, rhs)
            | Self::I32AddNoOvf(lhs, rhs)
            | Self::I32Sub(lhs, rhs)
            | Self::I32Mul(lhs, rhs)
            | Self::I32AddChecked { lhs, rhs, .. }
            | Self::I32SubChecked { lhs, rhs, .. }
            | Self::I32MulChecked { lhs, rhs, .. }
            | Self::I32BitAnd(lhs, rhs)
            | Self::I32BitOr(lhs, rhs)
            | Self::I32BitXor(lhs, rhs)
            | Self::I32Shl(lhs, rhs)
            | Self::I32Shr(lhs, rhs)
            | Self::I32Ushr(lhs, rhs)
            | Self::F64Add(lhs, rhs)
            | Self::F64Sub(lhs, rhs)
            | Self::F64Mul(lhs, rhs)
            | Self::F64Div(lhs, rhs)
            | Self::F64Min(lhs, rhs)
            | Self::F64Max(lhs, rhs)
            | Self::I32Cmp { lhs, rhs, .. }
            | Self::F64Cmp { lhs, rhs, .. } => {
                *lhs = f(*lhs);
                *rhs = f(*rhs);
            }
            Self::LoadObjProp { obj_ref, .. } => *obj_ref = f(*obj_ref),
            Self::StoreObjProp { obj_ref, val, .. }
            | Self::StoreObjPropTransition { obj_ref, val, .. }
            | Self::ArrayPush {
                arr_ref: obj_ref,
                val,
                ..
            } => {
                *obj_ref = f(*obj_ref);
                *val = f(*val);
            }
            Self::AllocObj { slots: args, .. }
            | Self::AllocArr { elems: args, .. }
            | Self::CallSelfFast { args } => {
                for a in args {
                    *a = f(*a);
                }
            }
            Self::LoadTaPtr { ta_ref } | Self::LoadTaLen { ta_ref } => *ta_ref = f(*ta_ref),
            Self::LoadArrPtr { arr_ref } | Self::LoadArrLen { arr_ref } => *arr_ref = f(*arr_ref),
            Self::BoundsCheck { idx, len, .. } => {
                *idx = f(*idx);
                *len = f(*len);
            }
            Self::LoadTaElem {
                ta_ref: obj_ref,
                ptr,
                idx,
                ..
            }
            | Self::LoadArrElem {
                arr_ref: obj_ref,
                ptr,
                idx,
                ..
            } => {
                *obj_ref = f(*obj_ref);
                *ptr = f(*ptr);
                *idx = f(*idx);
            }
            Self::IsCallee { callee: v, .. }
            | Self::LoadFnEnv { callee: v }
            | Self::LoadEnvSlot { env_ref: v, .. }
            | Self::GuardPolyProto { obj: v, .. }
            | Self::LoadPolyOwnProp { obj: v, .. } => *v = f(*v),
            Self::StoreEnvSlot { env_ref, val, .. } => {
                *env_ref = f(*env_ref);
                *val = f(*val);
            }
            Self::CallJsVal { callee, args } => {
                *callee = f(*callee);
                for a in args {
                    *a = f(*a);
                }
            }
            Self::StoreTaElem {
                ta_ref: obj_ref,
                ptr,
                idx,
                val,
                ..
            }
            | Self::StoreArrElem {
                arr_ref: obj_ref,
                ptr,
                idx,
                val,
                ..
            } => {
                *obj_ref = f(*obj_ref);
                *ptr = f(*ptr);
                *idx = f(*idx);
                *val = f(*val);
            }
        }
    }
}

/// Single SSA instruction defining [`Self::id`] with type [`Self::ty`].
#[derive(Clone, Debug)]
pub struct SsaInst {
    pub id: ValId,
    pub ty: SsaType,
    pub op: SsaOp,
}

/// Control-flow terminator ending an [`SsaBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SsaTerm {
    Jump {
        target: BlockId,
        args: Vec<ValId>,
    },
    Branch {
        cond: ValId,
        then_bb: BlockId,
        then_args: Vec<ValId>,
        else_bb: BlockId,
        else_args: Vec<ValId>,
    },
    Return(ValId),
    Deopt(DeoptId),
}

impl SsaTerm {
    pub fn successors(&self) -> Vec<BlockId> {
        match *self {
            Self::Jump { target, .. } => vec![target],
            Self::Branch {
                then_bb, else_bb, ..
            } => vec![then_bb, else_bb],
            Self::Return(_) | Self::Deopt(_) => Vec::new(),
        }
    }

    pub fn visit_operands(&self, mut f: impl FnMut(ValId)) {
        match self {
            Self::Jump { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(*cond);
                for &a in then_args {
                    f(a);
                }
                for &a in else_args {
                    f(a);
                }
            }
            Self::Return(v) => f(*v),
            Self::Deopt(_) => {}
        }
    }

    pub fn map_operands(&mut self, mut f: impl FnMut(ValId) -> ValId) {
        match self {
            Self::Jump { args, .. } => {
                for a in args {
                    *a = f(*a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                *cond = f(*cond);
                for a in then_args {
                    *a = f(*a);
                }
                for a in else_args {
                    *a = f(*a);
                }
            }
            Self::Return(v) => *v = f(*v),
            Self::Deopt(_) => {}
        }
    }
}

/// Basic block in an [`SsaFunc`] using block-argument SSA (Cranelift-native).
#[derive(Clone, Debug)]
pub struct SsaBlock {
    pub id: BlockId,
    /// Block parameter `(ValId, SsaType)` entries (SSA phis).
    pub params: Vec<(ValId, SsaType)>,
    pub insts: Vec<SsaInst>,
    pub term: SsaTerm,
    /// True if this block is a natural loop header created by the builder.
    pub is_loop_header: bool,
}

/// Complete JS-semantic SSA function ready for optimization and Cranelift lowering.
#[derive(Clone, Debug)]
pub struct SsaFunc {
    pub name: String,
    pub script_id: u32,
    pub func_idx: u32,
    pub param_count: u16,
    pub blocks: Vec<SsaBlock>,
    pub next_val: u32,
    pub deopts: Vec<DeoptSnapshot>,
    /// Number of speculative inline expansions performed in this function.
    pub inlined_calls: u32,
}

impl SsaFunc {
    pub fn new(name: String, script_id: u32, func_idx: u32, param_count: u16) -> Self {
        let entry = SsaBlock {
            id: BlockId(0),
            params: Vec::new(),
            insts: Vec::new(),
            term: SsaTerm::Return(ValId(0)),
            is_loop_header: false,
        };
        Self {
            name,
            script_id,
            func_idx,
            param_count,
            blocks: vec![entry],
            next_val: 0,
            deopts: Vec::new(),
            inlined_calls: 0,
        }
    }

    pub fn new_block(&mut self, is_loop_header: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(SsaBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: SsaTerm::Deopt(DeoptId(0)),
            is_loop_header,
        });
        id
    }

    pub fn alloc_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub fn add_block_param(&mut self, bb: BlockId, ty: SsaType) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        self.blocks[bb.0 as usize].params.push((id, ty));
        id
    }

    pub fn emit(&mut self, bb: BlockId, ty: SsaType, op: SsaOp) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        self.blocks[bb.0 as usize]
            .insts
            .push(SsaInst { id, ty, op });
        id
    }

    /// Prepends a zero-operand pure-prefix runtime-flag guard to entry `bb0` so
    /// it always executes before any heap side effect and restarts cleanly on
    /// deopt even when the intrinsic/method call appears after a loop or store.
    pub fn emit_entry_guard(&mut self, op: SsaOp) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        self.blocks[0].insts.insert(
            0,
            SsaInst {
                id,
                ty: SsaType::Bool,
                op,
            },
        );
        id
    }

    pub fn set_term(&mut self, bb: BlockId, term: SsaTerm) {
        self.blocks[bb.0 as usize].term = term;
    }

    pub fn add_deopt(
        &mut self,
        reason: u32,
        resume_site: u32,
        locals: Vec<(String, ValId)>,
    ) -> DeoptId {
        let id = DeoptId(self.deopts.len() as u32);
        self.deopts.push(DeoptSnapshot {
            id,
            reason,
            resume_site,
            locals,
            bb: BlockId(0),
            inst_idx: 0,
            is_pure_prefix: true,
            live_vals: Vec::new(),
        });
        id
    }

    /// Returns the static [`SsaType`] of `val` across all block params and instructions.
    pub fn value_type(&self, val: ValId) -> Option<SsaType> {
        for b in &self.blocks {
            for &(pid, ty) in &b.params {
                if pid == val {
                    return Some(ty);
                }
            }
            for inst in &b.insts {
                if inst.id == val {
                    return Some(inst.ty);
                }
            }
        }
        None
    }

    /// Total SSA instruction count across all basic blocks.
    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}
