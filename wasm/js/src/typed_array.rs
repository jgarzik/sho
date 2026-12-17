//! ECMAScript `ArrayBuffer`, `DataView`, and all 11 `%TypedArray%` constructors
//! and prototype methods (ECMA-262 23.2, 25.1, 25.3).

use crate::bigint::JsBigInt;
use crate::builtins::{
    alloc_rooted_empty_array, define_data, define_method, define_to_string_tag, link_ctor_proto,
    push_array_elem,
};
use crate::gc::{
    ArrayBufferData, BuiltinIterator, DataViewData, IterKind, JsObject, NativeFn, ObjectKind,
    PropertyAttrs, SharedArrayBufferData, TypedArrayData, TypedArrayKind,
};
use crate::intern::{SYM_LENGTH, SYM_WK_ITERATOR, SYM_WK_SPECIES, SYM_WK_TO_STRING_TAG};
use crate::runtime::Runtime;
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, to_int32, to_integer_or_infinity, to_uint32,
};

/// Upper bound on a single `ArrayBuffer` allocation (64 MiB) against guest OOM DoS.
const MAX_ARRAY_BUFFER_BYTES: usize = 64 * 1024 * 1024;

pub const ALL_TYPED_ARRAY_KINDS: [TypedArrayKind; 12] = [
    TypedArrayKind::Int8,
    TypedArrayKind::Uint8,
    TypedArrayKind::Uint8Clamped,
    TypedArrayKind::Int16,
    TypedArrayKind::Uint16,
    TypedArrayKind::Int32,
    TypedArrayKind::Uint32,
    TypedArrayKind::Float32,
    TypedArrayKind::Float64,
    TypedArrayKind::BigInt64,
    TypedArrayKind::BigUint64,
    TypedArrayKind::Float16,
];

/// Pure-Rust IEEE-754 binary16 conversion (`f64` -> `u16`) with exact
/// round-to-nearest-even (no intermediate `f32` double-rounding).
#[inline]
pub fn f64_to_f16_bits(val: f64) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        if mant != 0 {
            return 0x7E00; // Canonical quiet NaN
        }
        return sign | 0x7C00; // +/- Infinity
    }
    if exp == 0 {
        return sign; // +/- 0.0 (and f64 subnormals underflow to +/- 0.0)
    }

    let e = exp - 1023;
    let sig = (1u64 << 52) | mant;

    if e >= -14 {
        // Normal binary16 range
        let frac = (sig >> 42) & 0x3FF;
        let rem = sig & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let round_up = rem > half || (rem == half && (frac & 1) == 1);
        let mut h_exp = (e + 15) as u32;
        let mut h_mant = (frac as u32) + u32::from(round_up);
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
        }
        if h_exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    } else if e >= -25 {
        // Subnormal binary16 range
        let shift = (42 + (-14 - e)) as u32;
        let h_mant = (sig >> shift) as u16;
        let mask = (1u64 << shift) - 1;
        let rem = sig & mask;
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (h_mant & 1) == 1);
        let res = h_mant + u16::from(round_up);
        // If `res == 0x400`, it naturally encodes min normal (exp=1, mant=0).
        sign | res
    } else {
        sign
    }
}

/// Pure-Rust IEEE-754 binary16 conversion (`u16` -> `f64`).
#[inline]
pub fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u64::from(bits >> 15) << 63;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;

    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign);
        }
        // Normalize subnormal binary16: value = mant * 2^(-24)
        let lz = mant.leading_zeros() - 5; // bit 10 is at position 10 (5 leading zeros in u16)
        let norm_mant = (u64::from(mant) << lz) & 0x3FF;
        let f64_exp = u64::from(1023u32 - 14 - lz) << 52;
        return f64::from_bits(sign | f64_exp | (norm_mant << 42));
    }
    if exp == 0x1F {
        if mant == 0 {
            return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
        }
        return f64::NAN;
    }
    let f64_exp = u64::from(u32::from(exp) + (1023 - 15)) << 52;
    let f64_mant = u64::from(mant) << 42;
    f64::from_bits(sign | f64_exp | f64_mant)
}

/// ES2025 `Math.f16round(x)`.
#[inline]
pub fn f16_round(n: f64) -> f64 {
    if n.is_nan() {
        return f64::NAN;
    }
    if n == 0.0 || n.is_infinite() {
        return n;
    }
    f16_bits_to_f64(f64_to_f16_bits(n))
}

fn raw_buffer_byte_len(heap: &crate::gc::Heap, buf_ref: GcRef) -> Option<usize> {
    match &heap.get_object(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(ab.data.len()),
        ObjectKind::SharedArrayBuffer(sab) => Some(sab.data.len()),
        _ => None,
    }
}

fn is_buffer_resizable_or_growable(heap: &crate::gc::Heap, buf_ref: GcRef) -> bool {
    match &heap.get_object(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) => ab.resizable,
        ObjectKind::SharedArrayBuffer(sab) => sab.growable,
        _ => false,
    }
}

/// Returns the live element count of a `TypedArray`, or `None` if its buffer is
/// detached or has shrunk out-of-bounds of the view.
pub fn typed_array_live_len(heap: &crate::gc::Heap, ta: TypedArrayData) -> Option<usize> {
    let buf_len = raw_buffer_byte_len(heap, ta.buffer)?;
    let elem_size = ta.kind.elem_size();
    if ta.byte_offset > buf_len {
        return None;
    }
    if ta.auto_length {
        Some((buf_len - ta.byte_offset) / elem_size)
    } else {
        let byte_len = ta.length.checked_mul(elem_size)?;
        let end = ta.byte_offset.checked_add(byte_len)?;
        if end > buf_len { None } else { Some(ta.length) }
    }
}

/// Returns the live element count of a `TypedArray`, or `0` if detached or OOB.
#[inline]
pub fn typed_array_effective_len(heap: &crate::gc::Heap, ta: TypedArrayData) -> usize {
    typed_array_live_len(heap, ta).unwrap_or(0)
}

/// Returns the live byte length of a `DataView`, or `None` if detached or OOB.
pub fn data_view_live_byte_len(heap: &crate::gc::Heap, dv: DataViewData) -> Option<usize> {
    let buf_len = raw_buffer_byte_len(heap, dv.buffer)?;
    if dv.byte_offset > buf_len {
        return None;
    }
    if dv.auto_length {
        Some(buf_len - dv.byte_offset)
    } else {
        let end = dv.byte_offset.checked_add(dv.byte_length)?;
        if end > buf_len {
            None
        } else {
            Some(dv.byte_length)
        }
    }
}

#[inline]
fn root_push(rt: &mut Runtime, v: JsValue) -> JsResult<()> {
    if rt.shadow.push(v).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    Ok(())
}

fn define_getter(rt: &mut Runtime, obj: GcRef, name: &str, func: NativeFn) {
    let sym = rt.interner.intern(name);
    let getter = rt.alloc_native_fn(&format!("get {name}"), func, 0, false);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

fn define_sym_getter(
    rt: &mut Runtime,
    obj: GcRef,
    sym: crate::value::SymId,
    fn_name: &str,
    func: NativeFn,
) {
    let getter = rt.alloc_native_fn(fn_name, func, 0, false);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

/// Installs `ArrayBuffer`, `DataView`, `%TypedArray%`, and all 11 concrete TypedArrays.
pub fn install_typed_array_builtins(rt: &mut Runtime, global: GcRef) {
    // 1. `ArrayBuffer`
    let ab_proto = rt.intrinsics.array_buffer_proto;
    let ab_ctor = rt.alloc_native_fn("ArrayBuffer", NativeFn::ArrayBufferCtor, 1, true);
    link_ctor_proto(rt, ab_ctor, ab_proto);
    define_method(rt, ab_ctor, "isView", NativeFn::ArrayBufferIsView, 1);
    define_sym_getter(
        rt,
        ab_ctor,
        SYM_WK_SPECIES,
        "get [Symbol.species]",
        NativeFn::ArrayBufferSpecies,
    );
    define_getter(
        rt,
        ab_proto,
        "byteLength",
        NativeFn::ArrayBufferProtoByteLength,
    );
    define_getter(
        rt,
        ab_proto,
        "maxByteLength",
        NativeFn::ArrayBufferProtoMaxByteLength,
    );
    define_getter(
        rt,
        ab_proto,
        "resizable",
        NativeFn::ArrayBufferProtoResizable,
    );
    define_getter(rt, ab_proto, "detached", NativeFn::ArrayBufferProtoDetached);
    define_method(rt, ab_proto, "resize", NativeFn::ArrayBufferProtoResize, 1);
    define_method(
        rt,
        ab_proto,
        "transfer",
        NativeFn::ArrayBufferProtoTransfer,
        0,
    );
    define_method(
        rt,
        ab_proto,
        "transferToFixedLength",
        NativeFn::ArrayBufferProtoTransferToFixedLength,
        0,
    );
    define_method(rt, ab_proto, "slice", NativeFn::ArrayBufferProtoSlice, 2);
    define_to_string_tag(rt, ab_proto, "ArrayBuffer");
    define_data(
        rt,
        global,
        "ArrayBuffer",
        JsValue::from_object(ab_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 1b. `SharedArrayBuffer`
    let sab_proto = rt.intrinsics.shared_array_buffer_proto;
    let sab_ctor = rt.alloc_native_fn(
        "SharedArrayBuffer",
        NativeFn::SharedArrayBufferCtor,
        1,
        true,
    );
    link_ctor_proto(rt, sab_ctor, sab_proto);
    define_sym_getter(
        rt,
        sab_ctor,
        SYM_WK_SPECIES,
        "get [Symbol.species]",
        NativeFn::ArrayBufferSpecies,
    );
    define_getter(
        rt,
        sab_proto,
        "byteLength",
        NativeFn::SharedArrayBufferProtoByteLength,
    );
    define_getter(
        rt,
        sab_proto,
        "maxByteLength",
        NativeFn::SharedArrayBufferProtoMaxByteLength,
    );
    define_getter(
        rt,
        sab_proto,
        "growable",
        NativeFn::SharedArrayBufferProtoGrowable,
    );
    define_method(
        rt,
        sab_proto,
        "grow",
        NativeFn::SharedArrayBufferProtoGrow,
        1,
    );
    define_method(
        rt,
        sab_proto,
        "slice",
        NativeFn::SharedArrayBufferProtoSlice,
        2,
    );
    define_to_string_tag(rt, sab_proto, "SharedArrayBuffer");
    define_data(
        rt,
        global,
        "SharedArrayBuffer",
        JsValue::from_object(sab_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 1c. `Atomics` namespace
    let atomics_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    define_data(
        rt,
        global,
        "Atomics",
        JsValue::from_object(atomics_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );
    for (name, func, arity) in [
        ("load", NativeFn::AtomicsLoad, 2),
        ("store", NativeFn::AtomicsStore, 3),
        ("add", NativeFn::AtomicsAdd, 3),
        ("sub", NativeFn::AtomicsSub, 3),
        ("and", NativeFn::AtomicsAnd, 3),
        ("or", NativeFn::AtomicsOr, 3),
        ("xor", NativeFn::AtomicsXor, 3),
        ("exchange", NativeFn::AtomicsExchange, 3),
        ("compareExchange", NativeFn::AtomicsCompareExchange, 4),
        ("isLockFree", NativeFn::AtomicsIsLockFree, 1),
        ("pause", NativeFn::AtomicsPause, 0),
        ("wait", NativeFn::AtomicsWait, 4),
        ("waitAsync", NativeFn::AtomicsWaitAsync, 4),
        ("notify", NativeFn::AtomicsNotify, 3),
    ] {
        define_method(rt, atomics_obj, name, func, arity);
    }
    define_to_string_tag(rt, atomics_obj, "Atomics");

    // 2. `DataView`
    let dv_proto = rt.intrinsics.data_view_proto;
    let dv_ctor = rt.alloc_native_fn("DataView", NativeFn::DataViewCtor, 1, true);
    link_ctor_proto(rt, dv_ctor, dv_proto);
    define_getter(rt, dv_proto, "buffer", NativeFn::DataViewProtoBuffer);
    define_getter(
        rt,
        dv_proto,
        "byteLength",
        NativeFn::DataViewProtoByteLength,
    );
    define_getter(
        rt,
        dv_proto,
        "byteOffset",
        NativeFn::DataViewProtoByteOffset,
    );
    for (name, func, arity) in [
        ("getInt8", NativeFn::DataViewGetInt8, 1),
        ("getUint8", NativeFn::DataViewGetUint8, 1),
        ("getInt16", NativeFn::DataViewGetInt16, 1),
        ("getUint16", NativeFn::DataViewGetUint16, 1),
        ("getInt32", NativeFn::DataViewGetInt32, 1),
        ("getUint32", NativeFn::DataViewGetUint32, 1),
        ("getFloat16", NativeFn::DataViewGetFloat16, 1),
        ("getFloat32", NativeFn::DataViewGetFloat32, 1),
        ("getFloat64", NativeFn::DataViewGetFloat64, 1),
        ("getBigInt64", NativeFn::DataViewGetBigInt64, 1),
        ("getBigUint64", NativeFn::DataViewGetBigUint64, 1),
        ("setInt8", NativeFn::DataViewSetInt8, 2),
        ("setUint8", NativeFn::DataViewSetUint8, 2),
        ("setInt16", NativeFn::DataViewSetInt16, 2),
        ("setUint16", NativeFn::DataViewSetUint16, 2),
        ("setInt32", NativeFn::DataViewSetInt32, 2),
        ("setUint32", NativeFn::DataViewSetUint32, 2),
        ("setFloat16", NativeFn::DataViewSetFloat16, 2),
        ("setFloat32", NativeFn::DataViewSetFloat32, 2),
        ("setFloat64", NativeFn::DataViewSetFloat64, 2),
        ("setBigInt64", NativeFn::DataViewSetBigInt64, 2),
        ("setBigUint64", NativeFn::DataViewSetBigUint64, 2),
    ] {
        define_method(rt, dv_proto, name, func, arity);
    }
    define_to_string_tag(rt, dv_proto, "DataView");
    define_data(
        rt,
        global,
        "DataView",
        JsValue::from_object(dv_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 3. `%TypedArray%` intrinsic & `%TypedArray%.prototype`
    let ta_proto = rt.intrinsics.typed_array_proto;
    let ta_ctor = rt.alloc_native_fn("TypedArray", NativeFn::TypedArrayBaseCtor, 0, true);
    link_ctor_proto(rt, ta_ctor, ta_proto);
    define_method(rt, ta_ctor, "from", NativeFn::TypedArrayFrom, 1);
    define_method(rt, ta_ctor, "of", NativeFn::TypedArrayOf, 0);
    define_sym_getter(
        rt,
        ta_ctor,
        SYM_WK_SPECIES,
        "get [Symbol.species]",
        NativeFn::ArrayBufferSpecies,
    );
    define_getter(rt, ta_proto, "buffer", NativeFn::TypedArrayProtoBuffer);
    define_getter(
        rt,
        ta_proto,
        "byteLength",
        NativeFn::TypedArrayProtoByteLength,
    );
    define_getter(
        rt,
        ta_proto,
        "byteOffset",
        NativeFn::TypedArrayProtoByteOffset,
    );
    define_getter(rt, ta_proto, "length", NativeFn::TypedArrayProtoLength);
    define_sym_getter(
        rt,
        ta_proto,
        SYM_WK_TO_STRING_TAG,
        "get [Symbol.toStringTag]",
        NativeFn::TypedArrayProtoToStringTag,
    );
    for (name, func, arity) in [
        ("set", NativeFn::TypedArrayProtoSet, 1),
        ("subarray", NativeFn::TypedArrayProtoSubarray, 2),
        ("slice", NativeFn::TypedArrayProtoSlice, 2),
        ("fill", NativeFn::TypedArrayProtoFill, 1),
        ("copyWithin", NativeFn::TypedArrayProtoCopyWithin, 2),
        ("map", NativeFn::TypedArrayProtoMap, 1),
        ("filter", NativeFn::TypedArrayProtoFilter, 1),
        ("forEach", NativeFn::TypedArrayProtoForEach, 1),
        ("reduce", NativeFn::TypedArrayProtoReduce, 1),
        ("reduceRight", NativeFn::TypedArrayProtoReduceRight, 1),
        ("find", NativeFn::TypedArrayProtoFind, 1),
        ("findIndex", NativeFn::TypedArrayProtoFindIndex, 1),
        ("findLast", NativeFn::TypedArrayProtoFindLast, 1),
        ("findLastIndex", NativeFn::TypedArrayProtoFindLastIndex, 1),
        ("every", NativeFn::TypedArrayProtoEvery, 1),
        ("some", NativeFn::TypedArrayProtoSome, 1),
        ("includes", NativeFn::TypedArrayProtoIncludes, 1),
        ("indexOf", NativeFn::TypedArrayProtoIndexOf, 1),
        ("lastIndexOf", NativeFn::TypedArrayProtoLastIndexOf, 1),
        ("join", NativeFn::TypedArrayProtoJoin, 1),
        ("toString", NativeFn::TypedArrayProtoJoin, 0),
        ("reverse", NativeFn::TypedArrayProtoReverse, 0),
        ("toReversed", NativeFn::TypedArrayProtoToReversed, 0),
        ("sort", NativeFn::TypedArrayProtoSort, 1),
        ("toSorted", NativeFn::TypedArrayProtoToSorted, 1),
        ("with", NativeFn::TypedArrayProtoWith, 2),
        ("at", NativeFn::TypedArrayProtoAt, 1),
        ("keys", NativeFn::TypedArrayProtoKeys, 0),
        ("entries", NativeFn::TypedArrayProtoEntries, 0),
    ] {
        define_method(rt, ta_proto, name, func, arity);
    }
    let ta_values_fn = rt.alloc_native_fn("values", NativeFn::TypedArrayProtoValues, 0, false);
    define_data(
        rt,
        ta_proto,
        "values",
        JsValue::from_object(ta_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    rt.define_own_data_property(
        ta_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(ta_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // 4. All 11 concrete TypedArray constructors & prototypes
    for (i, kind) in ALL_TYPED_ARRAY_KINDS.iter().copied().enumerate() {
        let proto = rt.intrinsics.typed_array_protos[i];
        let ctor = rt.alloc_native_fn(kind.name(), NativeFn::TypedArrayCtor(kind), 3, true);
        rt.heap.get_object_mut(ctor).proto = Some(ta_ctor);
        link_ctor_proto(rt, ctor, proto);
        let bpe = JsValue::from_i32(kind.elem_size() as i32);
        define_data(
            rt,
            ctor,
            "BYTES_PER_ELEMENT",
            bpe,
            PropertyAttrs::CONST_HIDDEN,
        );
        define_data(
            rt,
            proto,
            "BYTES_PER_ELEMENT",
            bpe,
            PropertyAttrs::CONST_HIDDEN,
        );
        define_data(
            rt,
            global,
            kind.name(),
            JsValue::from_object(ctor),
            PropertyAttrs::METHOD_DEFAULT,
        );
        rt.intrinsics.typed_array_ctors[i] = ctor;
    }
}

// ---------------------------------------------------------------------------
// Element encoding / decoding helpers
// ---------------------------------------------------------------------------

/// ECMA-262 7.1.11 `ToUint8Clamp(number)`.
#[inline]
pub fn to_uint8_clamp(n: f64) -> u8 {
    if n.is_nan() || n <= 0.0 {
        return 0;
    }
    if n >= 255.0 {
        return 255;
    }
    let f = n.floor();
    if f + 0.5 < n {
        (f + 1.0) as u8
    } else if n < f + 0.5 {
        f as u8
    } else if (f as u8) % 2 == 1 {
        (f + 1.0) as u8
    } else {
        f as u8
    }
}

#[inline]
fn decode_num_from_bytes(kind: TypedArrayKind, bytes: &[u8]) -> f64 {
    match kind {
        TypedArrayKind::Int8 => f64::from(bytes[0] as i8),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => f64::from(bytes[0]),
        TypedArrayKind::Int16 => f64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        TypedArrayKind::Uint16 => f64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        TypedArrayKind::Int32 => {
            f64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        TypedArrayKind::Uint32 => {
            f64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        TypedArrayKind::Float16 => f16_bits_to_f64(u16::from_le_bytes([bytes[0], bytes[1]])),
        TypedArrayKind::Float32 => {
            f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        TypedArrayKind::Float64 => f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => 0.0,
    }
}

#[inline]
fn encode_num_to_bytes(kind: TypedArrayKind, n: f64) -> [u8; 8] {
    let mut bytes = [0u8; 8];
    match kind {
        TypedArrayKind::Int8 => bytes[0] = (to_int32(n) as i8) as u8,
        TypedArrayKind::Uint8 => bytes[0] = to_uint32(n) as u8,
        TypedArrayKind::Uint8Clamped => bytes[0] = to_uint8_clamp(n),
        TypedArrayKind::Int16 => {
            bytes[..2].copy_from_slice(&(to_int32(n) as i16).to_le_bytes());
        }
        TypedArrayKind::Uint16 => {
            bytes[..2].copy_from_slice(&(to_uint32(n) as u16).to_le_bytes());
        }
        TypedArrayKind::Int32 => {
            bytes[..4].copy_from_slice(&to_int32(n).to_le_bytes());
        }
        TypedArrayKind::Uint32 => {
            bytes[..4].copy_from_slice(&to_uint32(n).to_le_bytes());
        }
        TypedArrayKind::Float16 => {
            bytes[..2].copy_from_slice(&f64_to_f16_bits(n).to_le_bytes());
        }
        TypedArrayKind::Float32 => {
            bytes[..4].copy_from_slice(&(n as f32).to_le_bytes());
        }
        TypedArrayKind::Float64 => {
            bytes = n.to_le_bytes();
        }
        TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {}
    }
    bytes
}

/// Reads element `index` of a `TypedArray` as a `JsValue` (returns `UNDEFINED` if OOB/detached).
pub fn read_typed_array_elem(rt: &mut Runtime, ta_ref: GcRef, index: usize) -> JsValue {
    let ta = match &rt.heap.get_object(ta_ref).kind {
        ObjectKind::TypedArray(d) => *d,
        _ => return JsValue::UNDEFINED,
    };
    let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
        return JsValue::UNDEFINED;
    };
    if index >= live_len {
        return JsValue::UNDEFINED;
    }
    let size = ta.kind.elem_size();
    let off = ta.byte_offset + index * size;
    let bytes: [u8; 8] = {
        let Some(data) = buffer_bytes(rt, ta.buffer) else {
            return JsValue::UNDEFINED;
        };
        if off + size > data.len() {
            return JsValue::UNDEFINED;
        }
        let mut tmp = [0u8; 8];
        tmp[..size].copy_from_slice(&data[off..off + size]);
        tmp
    };
    match ta.kind {
        TypedArrayKind::Int8 => JsValue::from_i32(i32::from(bytes[0] as i8)),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            JsValue::from_i32(i32::from(bytes[0]))
        }
        TypedArrayKind::Int16 => {
            JsValue::from_i32(i32::from(i16::from_le_bytes([bytes[0], bytes[1]])))
        }
        TypedArrayKind::Uint16 => {
            JsValue::from_i32(i32::from(u16::from_le_bytes([bytes[0], bytes[1]])))
        }
        TypedArrayKind::Int32 => {
            JsValue::from_i32(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        TypedArrayKind::Uint32 => JsValue::from_number(f64::from(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]))),
        TypedArrayKind::Float16 => {
            JsValue::from_number(f16_bits_to_f64(u16::from_le_bytes([bytes[0], bytes[1]])))
        }
        TypedArrayKind::Float32 => JsValue::from_number(f64::from(f32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]))),
        TypedArrayKind::Float64 => JsValue::from_number(f64::from_le_bytes(bytes)),
        TypedArrayKind::BigInt64 => rt.alloc_bigint(JsBigInt::from_i64(i64::from_le_bytes(bytes))),
        TypedArrayKind::BigUint64 => rt.alloc_bigint(JsBigInt::from_u64(u64::from_le_bytes(bytes))),
    }
}

/// Writes `val` into element `index` of a `TypedArray` (coerces BEFORE checking bounds per spec!).
pub fn write_typed_array_elem(
    rt: &mut Runtime,
    ta_ref: GcRef,
    index: usize,
    val: JsValue,
) -> JsResult<()> {
    let ta = match &rt.heap.get_object(ta_ref).kind {
        ObjectKind::TypedArray(d) => *d,
        _ => return Ok(()),
    };
    let size = ta.kind.elem_size();
    let mut bytes = [0u8; 8];
    if ta.kind.is_bigint() {
        let bi = rt.to_bigint(val)?;
        match ta.kind {
            TypedArrayKind::BigInt64 => bytes = bi.to_i64_wrapping().to_le_bytes(),
            TypedArrayKind::BigUint64 => bytes = bi.to_u64_wrapping().to_le_bytes(),
            _ => unreachable!(),
        }
    } else {
        let n = rt.to_number(val)?;
        match ta.kind {
            TypedArrayKind::Int8 => bytes[0] = (to_int32(n) as i8) as u8,
            TypedArrayKind::Uint8 => bytes[0] = to_uint32(n) as u8,
            TypedArrayKind::Uint8Clamped => bytes[0] = to_uint8_clamp(n),
            TypedArrayKind::Int16 => {
                let b = (to_int32(n) as i16).to_le_bytes();
                bytes[..2].copy_from_slice(&b);
            }
            TypedArrayKind::Uint16 => {
                let b = (to_uint32(n) as u16).to_le_bytes();
                bytes[..2].copy_from_slice(&b);
            }
            TypedArrayKind::Int32 => {
                let b = to_int32(n).to_le_bytes();
                bytes[..4].copy_from_slice(&b);
            }
            TypedArrayKind::Uint32 => {
                let b = to_uint32(n).to_le_bytes();
                bytes[..4].copy_from_slice(&b);
            }
            TypedArrayKind::Float16 => {
                let b = f64_to_f16_bits(n).to_le_bytes();
                bytes[..2].copy_from_slice(&b);
            }
            TypedArrayKind::Float32 => {
                let b = (n as f32).to_le_bytes();
                bytes[..4].copy_from_slice(&b);
            }
            TypedArrayKind::Float64 => {
                bytes = n.to_le_bytes();
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => unreachable!(),
        }
    }
    let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
        return Ok(());
    };
    if index >= live_len {
        return Ok(());
    }
    let off = ta.byte_offset + index * size;
    if let Some(data) = buffer_bytes_mut(rt, ta.buffer)
        && off + size <= data.len()
    {
        data[off..off + size].copy_from_slice(&bytes[..size]);
    }
    Ok(())
}

fn buffer_bytes(rt: &Runtime, buf_ref: GcRef) -> Option<&[u8]> {
    match &rt.heap.get_object(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(&ab.data),
        ObjectKind::SharedArrayBuffer(sab) => Some(&sab.data),
        _ => None,
    }
}

fn buffer_bytes_mut(rt: &mut Runtime, buf_ref: GcRef) -> Option<&mut [u8]> {
    match &mut rt.heap.get_object_mut(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(&mut ab.data),
        ObjectKind::SharedArrayBuffer(sab) => Some(&mut sab.data),
        _ => None,
    }
}

fn alloc_shared_array_buffer(
    rt: &mut Runtime,
    byte_len: usize,
    max_byte_len: usize,
    growable: bool,
) -> JsResult<GcRef> {
    if byte_len > MAX_ARRAY_BUFFER_BYTES || max_byte_len > MAX_ARRAY_BUFFER_BYTES {
        if let Some(&nt) = rt.new_target_stack.last()
            && nt.is_object()
        {
            let _ = rt.get_property_sym(nt, crate::intern::SYM_PROTOTYPE)?;
        }
        rt.throw_range_error("SharedArrayBuffer allocation failed");
        return Err(JsThrow);
    }
    if byte_len > max_byte_len {
        rt.throw_range_error("SharedArrayBuffer byteLength exceeds maxByteLength");
        return Err(JsThrow);
    }
    rt.maybe_gc();
    let mut data = Vec::new();
    if data.try_reserve_exact(byte_len).is_err() {
        rt.gc_collect();
        if data.try_reserve_exact(byte_len).is_err() {
            rt.throw_range_error("SharedArrayBuffer allocation failed");
            return Err(JsThrow);
        }
    }
    data.resize(byte_len, 0);
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.shared_array_buffer_proto));
    obj.kind = ObjectKind::SharedArrayBuffer(SharedArrayBufferData {
        data,
        max_byte_length: max_byte_len,
        growable,
    });
    Ok(rt.heap.alloc_object(obj))
}

fn alloc_array_buffer_with_max(
    rt: &mut Runtime,
    byte_len: usize,
    max_byte_len: usize,
    resizable: bool,
) -> JsResult<GcRef> {
    if byte_len > MAX_ARRAY_BUFFER_BYTES || max_byte_len > MAX_ARRAY_BUFFER_BYTES {
        rt.throw_range_error("ArrayBuffer allocation failed");
        return Err(JsThrow);
    }
    if byte_len > max_byte_len {
        rt.throw_range_error("ArrayBuffer byteLength exceeds maxByteLength");
        return Err(JsThrow);
    }
    rt.maybe_gc();
    let mut data = Vec::new();
    if data.try_reserve_exact(byte_len).is_err() {
        rt.gc_collect();
        if data.try_reserve_exact(byte_len).is_err() {
            rt.throw_range_error("ArrayBuffer allocation failed");
            return Err(JsThrow);
        }
    }
    data.resize(byte_len, 0);
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    obj.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
        data,
        max_byte_length: max_byte_len,
        resizable,
        detached: false,
        wasm_memory: None,
    });
    Ok(rt.heap.alloc_object(obj))
}

fn alloc_array_buffer(rt: &mut Runtime, byte_len: usize) -> JsResult<GcRef> {
    alloc_array_buffer_with_max(rt, byte_len, byte_len, false)
}

fn alloc_typed_array_ex(
    rt: &mut Runtime,
    kind: TypedArrayKind,
    buffer: GcRef,
    byte_offset: usize,
    length: usize,
    auto_length: bool,
) -> GcRef {
    let proto = rt.intrinsics.typed_array_protos[kind.intrinsic_index()];
    let mut obj = JsObject::new_ordinary(Some(proto));
    obj.kind = ObjectKind::TypedArray(TypedArrayData {
        buffer,
        kind,
        byte_offset,
        length,
        auto_length,
    });
    rt.heap.alloc_object(obj)
}

fn alloc_typed_array(
    rt: &mut Runtime,
    kind: TypedArrayKind,
    buffer: GcRef,
    byte_offset: usize,
    length: usize,
) -> GcRef {
    alloc_typed_array_ex(rt, kind, buffer, byte_offset, length, false)
}

fn to_index(rt: &mut Runtime, v: JsValue) -> JsResult<usize> {
    if v.is_undefined() {
        return Ok(0);
    }
    let n = to_integer_or_infinity(rt.to_number(v)?);
    if n < 0.0 || !n.is_finite() || n > 9_007_199_254_740_991.0 {
        rt.throw_range_error("Invalid index");
        return Err(JsThrow);
    }
    Ok(n as usize)
}

fn normalize_slice_idx(idx: isize, len: isize) -> usize {
    if idx < 0 {
        (len + idx).max(0) as usize
    } else {
        idx.min(len) as usize
    }
}

fn require_array_buffer(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && matches!(rt.heap.get_object(r).kind, ObjectKind::ArrayBuffer(_))
    {
        return Ok(r);
    }
    rt.throw_type_error("Method called on incompatible ArrayBuffer receiver");
    Err(JsThrow)
}

fn require_shared_array_buffer(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && matches!(rt.heap.get_object(r).kind, ObjectKind::SharedArrayBuffer(_))
    {
        return Ok(r);
    }
    rt.throw_type_error("Method called on incompatible SharedArrayBuffer receiver");
    Err(JsThrow)
}

fn require_any_buffer(rt: &mut Runtime, v: JsValue) -> JsResult<GcRef> {
    if let Some(r) = v.as_object_ref()
        && matches!(
            rt.heap.get_object(r).kind,
            ObjectKind::ArrayBuffer(_) | ObjectKind::SharedArrayBuffer(_)
        )
    {
        return Ok(r);
    }
    rt.throw_type_error("First argument must be an ArrayBuffer or SharedArrayBuffer");
    Err(JsThrow)
}

fn require_data_view(rt: &mut Runtime, v: JsValue) -> JsResult<DataViewData> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::DataView(dv) = rt.heap.get_object(r).kind
    {
        return Ok(dv);
    }
    rt.throw_type_error("Method called on incompatible DataView receiver");
    Err(JsThrow)
}

fn require_typed_array_raw(rt: &mut Runtime, v: JsValue) -> JsResult<(GcRef, TypedArrayData)> {
    if let Some(r) = v.as_object_ref()
        && let ObjectKind::TypedArray(ta) = rt.heap.get_object(r).kind
    {
        return Ok((r, ta));
    }
    rt.throw_type_error("this is not a TypedArray");
    Err(JsThrow)
}

fn require_typed_array(rt: &mut Runtime, v: JsValue) -> JsResult<(GcRef, TypedArrayData)> {
    let (r, mut ta) = require_typed_array_raw(rt, v)?;
    let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
        rt.throw_type_error("Cannot perform operation on a detached or out-of-bounds TypedArray");
        return Err(JsThrow);
    };
    ta.length = live_len;
    Ok((r, ta))
}

fn dv_read_bytes(
    rt: &mut Runtime,
    this_arg: JsValue,
    byte_off_val: JsValue,
    size: usize,
) -> JsResult<[u8; 8]> {
    let dv = require_data_view(rt, this_arg)?;
    let offset = to_index(rt, byte_off_val)?;
    let Some(live_byte_len) = data_view_live_byte_len(&rt.heap, dv) else {
        rt.throw_type_error("DataView buffer is detached or out of bounds");
        return Err(JsThrow);
    };
    let Some(data) = buffer_bytes(rt, dv.buffer) else {
        rt.throw_type_error("ArrayBuffer is detached");
        return Err(JsThrow);
    };
    if offset.checked_add(size).is_none_or(|e| e > live_byte_len) {
        rt.throw_range_error("Offset is outside the bounds of the DataView");
        return Err(JsThrow);
    }
    let mut out = [0u8; 8];
    let start = dv.byte_offset + offset;
    if start + size > data.len() {
        rt.throw_range_error("Offset is outside the bounds of the DataView");
        return Err(JsThrow);
    }
    out[..size].copy_from_slice(&data[start..start + size]);
    Ok(out)
}

fn dv_write_bytes(
    rt: &mut Runtime,
    this_arg: JsValue,
    byte_off_val: JsValue,
    bytes: &[u8],
) -> JsResult<JsValue> {
    let dv = require_data_view(rt, this_arg)?;
    let offset = to_index(rt, byte_off_val)?;
    let Some(live_byte_len) = data_view_live_byte_len(&rt.heap, dv) else {
        rt.throw_type_error("DataView buffer is detached or out of bounds");
        return Err(JsThrow);
    };
    let Some(data) = buffer_bytes_mut(rt, dv.buffer) else {
        rt.throw_type_error("ArrayBuffer is detached");
        return Err(JsThrow);
    };
    if offset
        .checked_add(bytes.len())
        .is_none_or(|e| e > live_byte_len)
    {
        rt.throw_range_error("Offset is outside the bounds of the DataView");
        return Err(JsThrow);
    }
    let start = dv.byte_offset + offset;
    if start + bytes.len() > data.len() {
        rt.throw_range_error("Offset is outside the bounds of the DataView");
        return Err(JsThrow);
    }
    data[start..start + bytes.len()].copy_from_slice(bytes);
    Ok(JsValue::UNDEFINED)
}

fn construct_typed_array(
    rt: &mut Runtime,
    kind: TypedArrayKind,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error(&format!("Constructor {} requires 'new'", kind.name()));
        return Err(JsThrow);
    }
    let elem_size = kind.elem_size();
    if args.is_empty() {
        let ab = alloc_array_buffer(rt, 0)?;
        let ta = alloc_typed_array(rt, kind, ab, 0, 0);
        return Ok(JsValue::from_object(ta));
    }
    let first = args[0];
    if !first.is_object() {
        let len = to_index(rt, first)?;
        let Some(byte_len) = len.checked_mul(elem_size) else {
            rt.throw_range_error("Invalid typed array length");
            return Err(JsThrow);
        };
        let ab = alloc_array_buffer(rt, byte_len)?;
        let ta = alloc_typed_array(rt, kind, ab, 0, len);
        return Ok(JsValue::from_object(ta));
    }
    let first_ref = first.as_object_ref().unwrap();
    // Case A: `new TypedArray(arrayBuffer | sharedArrayBuffer [, byteOffset [, length]])`
    if matches!(
        rt.heap.get_object(first_ref).kind,
        ObjectKind::ArrayBuffer(_) | ObjectKind::SharedArrayBuffer(_)
    ) {
        let byte_offset = if args.len() >= 2 && !args[1].is_undefined() {
            to_index(rt, args[1])?
        } else {
            0
        };
        if byte_offset % elem_size != 0 {
            rt.throw_range_error(&format!(
                "start offset of {} should be a multiple of {elem_size}",
                kind.name()
            ));
            return Err(JsThrow);
        }
        let ab_len = match buffer_bytes(rt, first_ref) {
            Some(d) => d.len(),
            None => {
                rt.throw_type_error("Cannot construct TypedArray on detached ArrayBuffer");
                return Err(JsThrow);
            }
        };
        let (length, auto_length) = if args.len() >= 3 && !args[2].is_undefined() {
            let l = to_index(rt, args[2])?;
            let ab_len = match buffer_bytes(rt, first_ref) {
                Some(d) => d.len(),
                None => {
                    rt.throw_type_error("Cannot construct TypedArray on detached ArrayBuffer");
                    return Err(JsThrow);
                }
            };
            if l.checked_mul(elem_size)
                .and_then(|bl| byte_offset.checked_add(bl))
                .is_none_or(|end| end > ab_len)
            {
                rt.throw_range_error("Invalid typed array length");
                return Err(JsThrow);
            }
            (l, false)
        } else {
            let is_res = is_buffer_resizable_or_growable(&rt.heap, first_ref);
            if byte_offset > ab_len || (!is_res && (ab_len - byte_offset) % elem_size != 0) {
                rt.throw_range_error("Invalid typed array byte length");
                return Err(JsThrow);
            }
            ((ab_len - byte_offset) / elem_size, is_res)
        };
        let ta = alloc_typed_array_ex(rt, kind, first_ref, byte_offset, length, auto_length);
        return Ok(JsValue::from_object(ta));
    }

    // Case B: `new TypedArray(typedArray)`
    if let ObjectKind::TypedArray(src_ta) = rt.heap.get_object(first_ref).kind {
        let Some(len) = typed_array_live_len(&rt.heap, src_ta) else {
            rt.throw_type_error("Source TypedArray is detached or out of bounds");
            return Err(JsThrow);
        };
        if src_ta.kind.is_bigint() != kind.is_bigint() {
            rt.throw_type_error("Cannot mix BigInt and other types in TypedArray constructor");
            return Err(JsThrow);
        }
        let byte_len = len * elem_size;
        let ab = alloc_array_buffer(rt, byte_len)?;
        let ta_ref = alloc_typed_array(rt, kind, ab, 0, len);
        let ta_val = JsValue::from_object(ta_ref);
        let saved = rt.shadow.sp();
        root_push(rt, ta_val)?;
        root_push(rt, first)?;
        let res = (|| -> JsResult<()> {
            for i in 0..len {
                let v = read_typed_array_elem(rt, first_ref, i);
                write_typed_array_elem(rt, ta_ref, i, v)?;
            }
            Ok(())
        })();
        rt.shadow.pop_to(saved);
        res?;
        return Ok(ta_val);
    }

    // Case C: iterable or array-like object
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        root_push(rt, first)?;
        let iter_method = rt.get_method(first, SYM_WK_ITERATOR)?;
        let (_, items_val, items_ref) = alloc_rooted_empty_array(rt)?;
        if let Some(m) = iter_method {
            root_push(rt, m)?;
            let iter = rt.call_value(m, first, &[])?;
            if !iter.is_object() {
                rt.throw_type_error("Iterator must be an object");
                return Err(JsThrow);
            }
            root_push(rt, iter)?;
            let next_fn = rt.get_property_sym(iter, crate::intern::SYM_NEXT)?;
            root_push(rt, next_fn)?;
            while let Some(v) = rt.iterator_step(iter, next_fn)? {
                push_array_elem(rt, items_ref, v);
            }
        } else {
            let lv = rt.get_property_sym(first, SYM_LENGTH)?;
            let l_f = to_integer_or_infinity(rt.to_number(lv)?);
            let len = if l_f <= 0.0 {
                0usize
            } else {
                l_f.min(1_000_000.0) as usize
            };
            for i in 0..len {
                let v = rt.get_property_val(first, JsValue::from_number(i as f64))?;
                push_array_elem(rt, items_ref, v);
            }
        }
        let len = match &rt.heap.get_object(items_ref).kind {
            ObjectKind::Array(e) => e.len(),
            _ => 0,
        };
        let ab = alloc_array_buffer(rt, len * elem_size)?;
        let ta_ref = alloc_typed_array(rt, kind, ab, 0, len);
        let ta_val = JsValue::from_object(ta_ref);
        root_push(rt, ta_val)?;
        let _ = items_val;
        for i in 0..len {
            let v = match &rt.heap.get_object(items_ref).kind {
                ObjectKind::Array(e) => e[i],
                _ => JsValue::UNDEFINED,
            };
            write_typed_array_elem(rt, ta_ref, i, v)?;
        }
        Ok(ta_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

fn create_ta_iterator(rt: &mut Runtime, this_arg: JsValue, kind: IterKind) -> JsResult<JsValue> {
    let (ta_ref, _) = require_typed_array(rt, this_arg)?;
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.array_iterator_proto));
    obj.kind = ObjectKind::BuiltinIterator(BuiltinIterator {
        target: Some(ta_ref),
        index: 0,
        kind,
    });
    Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
}

// ---------------------------------------------------------------------------
// Native function dispatcher
// ---------------------------------------------------------------------------

pub fn call_typed_array_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        // ---- ArrayBuffer ----
        NativeFn::ArrayBufferCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor ArrayBuffer requires 'new'");
                return Err(JsThrow);
            }
            let len = to_index(rt, arg(0))?;
            let opts = arg(1);
            let (max_len, resizable) = if opts.is_object() {
                let sym_max = rt.interner.intern("maxByteLength");
                let max_v = rt.get_property_sym(opts, sym_max)?;
                if max_v.is_undefined() {
                    (len, false)
                } else {
                    (to_index(rt, max_v)?, true)
                }
            } else {
                (len, false)
            };
            let ab = alloc_array_buffer_with_max(rt, len, max_len, resizable)?;
            Ok(JsValue::from_object(ab))
        }
        NativeFn::ArrayBufferIsView => {
            let is_view = arg(0).as_object_ref().is_some_and(|r| {
                matches!(
                    rt.heap.get_object(r).kind,
                    ObjectKind::TypedArray(_) | ObjectKind::DataView(_)
                )
            });
            Ok(JsValue::from_bool(is_view))
        }
        NativeFn::ArrayBufferSpecies => Ok(this_arg),
        NativeFn::ArrayBufferProtoByteLength => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached => ab.data.len(),
                _ => 0,
            };
            Ok(JsValue::from_number(len as f64))
        }
        NativeFn::ArrayBufferProtoMaxByteLength => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached => ab.max_byte_length,
                _ => 0,
            };
            Ok(JsValue::from_number(len as f64))
        }
        NativeFn::ArrayBufferProtoResizable => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let res = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => ab.resizable,
                _ => false,
            };
            Ok(JsValue::from_bool(res))
        }
        NativeFn::ArrayBufferProtoDetached => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let det = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => ab.detached,
                _ => false,
            };
            Ok(JsValue::from_bool(det))
        }
        NativeFn::ArrayBufferProtoResize => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let resizable = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => ab.resizable,
                _ => false,
            };
            if !resizable {
                rt.throw_type_error("ArrayBuffer is not resizable");
                return Err(JsThrow);
            }
            let new_len = to_index(rt, arg(0))?;
            match &mut rt.heap.get_object_mut(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => {
                    if ab.detached {
                        rt.throw_type_error("Cannot resize a detached ArrayBuffer");
                        return Err(JsThrow);
                    }
                    if new_len > ab.max_byte_length {
                        rt.throw_range_error("ArrayBuffer.prototype.resize exceeds maxByteLength");
                        return Err(JsThrow);
                    }
                    ab.data.resize(new_len, 0);
                }
                _ => unreachable!(),
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::ArrayBufferProtoTransfer | NativeFn::ArrayBufferProtoTransferToFixedLength => {
            let preserve_resizability = matches!(func, NativeFn::ArrayBufferProtoTransfer);
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let new_len_opt = if arg(0).is_undefined() {
                None
            } else {
                Some(to_index(rt, arg(0))?)
            };
            let (mut data, new_len, new_max, new_resizable) =
                match &mut rt.heap.get_object_mut(ab_ref).kind {
                    ObjectKind::ArrayBuffer(ab) => {
                        if ab.detached {
                            rt.throw_type_error("Cannot transfer a detached ArrayBuffer");
                            return Err(JsThrow);
                        }
                        if ab.wasm_memory.is_some() {
                            rt.throw_type_error("Cannot transfer a WebAssembly.Memory ArrayBuffer");
                            return Err(JsThrow);
                        }
                        let target_len = new_len_opt.unwrap_or(ab.data.len());
                        if target_len > MAX_ARRAY_BUFFER_BYTES {
                            rt.throw_range_error("ArrayBuffer allocation failed");
                            return Err(JsThrow);
                        }
                        let (max_len, resizable) = if preserve_resizability && ab.resizable {
                            if target_len > ab.max_byte_length {
                                rt.throw_range_error("New length exceeds maxByteLength");
                                return Err(JsThrow);
                            }
                            (ab.max_byte_length, true)
                        } else {
                            (target_len, false)
                        };
                        if target_len > ab.data.len()
                            && ab
                                .data
                                .try_reserve_exact(target_len - ab.data.len())
                                .is_err()
                        {
                            rt.throw_range_error("ArrayBuffer allocation failed");
                            return Err(JsThrow);
                        }
                        let moved = std::mem::take(&mut ab.data);
                        ab.detached = true;
                        (moved, target_len, max_len, resizable)
                    }
                    _ => unreachable!(),
                };
            data.resize(new_len, 0);
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
            obj.kind = ObjectKind::ArrayBuffer(ArrayBufferData {
                data,
                max_byte_length: new_max,
                resizable: new_resizable,
                detached: false,
                wasm_memory: None,
            });
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        NativeFn::ArrayBufferProtoSlice => {
            let ab_ref = require_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => {
                    if ab.detached {
                        rt.throw_type_error("ArrayBuffer is detached");
                        return Err(JsThrow);
                    }
                    ab.data.len() as isize
                }
                _ => 0,
            };
            let start = if arg(0).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(0))?) as isize
            };
            let end = if arg(1).is_undefined() {
                len
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let first = normalize_slice_idx(start, len);
            let final_idx = normalize_slice_idx(end, len);
            let new_len = final_idx.saturating_sub(first);
            // Re-check detached state and current byte length after `to_number`
            // coercions, because user `valueOf()` callbacks may detach the buffer.
            let copied = match &rt.heap.get_object(ab_ref).kind {
                ObjectKind::ArrayBuffer(ab) => {
                    if ab.detached {
                        rt.throw_type_error("ArrayBuffer is detached");
                        return Err(JsThrow);
                    }
                    let cur_len = ab.data.len();
                    let start_c = first.min(cur_len);
                    let end_c = first.saturating_add(new_len).min(cur_len);
                    ab.data[start_c..end_c].to_vec()
                }
                _ => Vec::new(),
            };
            let new_ab = alloc_array_buffer(rt, copied.len())?;
            if let ObjectKind::ArrayBuffer(ab) = &mut rt.heap.get_object_mut(new_ab).kind {
                ab.data.copy_from_slice(&copied);
            }
            Ok(JsValue::from_object(new_ab))
        }

        // ---- DataView ----
        NativeFn::DataViewCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor DataView requires 'new'");
                return Err(JsThrow);
            }
            let ab_ref = require_any_buffer(rt, arg(0))?;
            let offset = to_index(rt, arg(1))?;
            let ab_len = match buffer_bytes(rt, ab_ref) {
                Some(d) => d.len(),
                None => {
                    rt.throw_type_error("Cannot construct DataView on detached ArrayBuffer");
                    return Err(JsThrow);
                }
            };
            if offset > ab_len {
                rt.throw_range_error("Start offset is outside the bounds of the buffer");
                return Err(JsThrow);
            }
            let (view_len, auto_length) = if args.len() >= 3 && !args[2].is_undefined() {
                let l = to_index(rt, args[2])?;
                let cur_len = match buffer_bytes(rt, ab_ref) {
                    Some(d) => d.len(),
                    None => {
                        rt.throw_type_error("Cannot construct DataView on detached ArrayBuffer");
                        return Err(JsThrow);
                    }
                };
                if offset.checked_add(l).is_none_or(|e| e > cur_len) {
                    rt.throw_range_error("Invalid DataView length");
                    return Err(JsThrow);
                }
                (l, false)
            } else {
                let is_res = is_buffer_resizable_or_growable(&rt.heap, ab_ref);
                (ab_len - offset, is_res)
            };
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.data_view_proto));
            obj.kind = ObjectKind::DataView(DataViewData {
                buffer: ab_ref,
                byte_offset: offset,
                byte_length: view_len,
                auto_length,
            });
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        NativeFn::DataViewProtoBuffer => {
            let dv = require_data_view(rt, this_arg)?;
            Ok(JsValue::from_object(dv.buffer))
        }
        NativeFn::DataViewProtoByteLength => {
            let dv = require_data_view(rt, this_arg)?;
            let Some(live_len) = data_view_live_byte_len(&rt.heap, dv) else {
                rt.throw_type_error("DataView buffer is detached or out of bounds");
                return Err(JsThrow);
            };
            Ok(JsValue::from_number(live_len as f64))
        }
        NativeFn::DataViewProtoByteOffset => {
            let dv = require_data_view(rt, this_arg)?;
            if data_view_live_byte_len(&rt.heap, dv).is_none() {
                rt.throw_type_error("DataView buffer is detached or out of bounds");
                return Err(JsThrow);
            }
            Ok(JsValue::from_number(dv.byte_offset as f64))
        }
        NativeFn::DataViewGetInt8 => {
            let b = dv_read_bytes(rt, this_arg, arg(0), 1)?;
            Ok(JsValue::from_i32(i32::from(b[0] as i8)))
        }
        NativeFn::DataViewGetUint8 => {
            let b = dv_read_bytes(rt, this_arg, arg(0), 1)?;
            Ok(JsValue::from_i32(i32::from(b[0])))
        }
        NativeFn::DataViewGetInt16 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 2)?;
            let v = if le {
                i16::from_le_bytes([b[0], b[1]])
            } else {
                i16::from_be_bytes([b[0], b[1]])
            };
            Ok(JsValue::from_i32(i32::from(v)))
        }
        NativeFn::DataViewGetUint16 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 2)?;
            let v = if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            Ok(JsValue::from_i32(i32::from(v)))
        }
        NativeFn::DataViewGetInt32 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 4)?;
            let v = if le {
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                i32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Ok(JsValue::from_i32(v))
        }
        NativeFn::DataViewGetUint32 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 4)?;
            let v = if le {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Ok(JsValue::from_number(f64::from(v)))
        }
        NativeFn::DataViewGetFloat16 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 2)?;
            let bits = if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            Ok(JsValue::from_number(f16_bits_to_f64(bits)))
        }
        NativeFn::DataViewGetFloat32 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 4)?;
            let v = if le {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                f32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Ok(JsValue::from_number(f64::from(v)))
        }
        NativeFn::DataViewGetFloat64 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 8)?;
            let v = if le {
                f64::from_le_bytes(b)
            } else {
                f64::from_be_bytes(b)
            };
            Ok(JsValue::from_number(v))
        }
        NativeFn::DataViewGetBigInt64 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 8)?;
            let v = if le {
                i64::from_le_bytes(b)
            } else {
                i64::from_be_bytes(b)
            };
            Ok(rt.alloc_bigint(JsBigInt::from_i64(v)))
        }
        NativeFn::DataViewGetBigUint64 => {
            let le = rt.to_boolean(arg(1));
            let b = dv_read_bytes(rt, this_arg, arg(0), 8)?;
            let v = if le {
                u64::from_le_bytes(b)
            } else {
                u64::from_be_bytes(b)
            };
            Ok(rt.alloc_bigint(JsBigInt::from_u64(v)))
        }
        NativeFn::DataViewSetInt8 => {
            let v = (to_int32(rt.to_number(arg(1))?) as i8) as u8;
            dv_write_bytes(rt, this_arg, arg(0), &[v])
        }
        NativeFn::DataViewSetUint8 => {
            let v = to_uint32(rt.to_number(arg(1))?) as u8;
            dv_write_bytes(rt, this_arg, arg(0), &[v])
        }
        NativeFn::DataViewSetInt16 => {
            let v = to_int32(rt.to_number(arg(1))?) as i16;
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetUint16 => {
            let v = to_uint32(rt.to_number(arg(1))?) as u16;
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetInt32 => {
            let v = to_int32(rt.to_number(arg(1))?);
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetUint32 => {
            let v = to_uint32(rt.to_number(arg(1))?);
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetFloat16 => {
            let bits = f64_to_f16_bits(rt.to_number(arg(1))?);
            let le = rt.to_boolean(arg(2));
            let bytes = if le {
                bits.to_le_bytes()
            } else {
                bits.to_be_bytes()
            };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetFloat32 => {
            let v = rt.to_number(arg(1))? as f32;
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetFloat64 => {
            let v = rt.to_number(arg(1))?;
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetBigInt64 => {
            let bi = rt.to_bigint(arg(1))?;
            let v = bi.to_i64_wrapping();
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }
        NativeFn::DataViewSetBigUint64 => {
            let bi = rt.to_bigint(arg(1))?;
            let v = bi.to_u64_wrapping();
            let le = rt.to_boolean(arg(2));
            let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            dv_write_bytes(rt, this_arg, arg(0), &bytes)
        }

        // ---- TypedArray constructors & statics ----
        NativeFn::TypedArrayBaseCtor => {
            rt.throw_type_error("Abstract class TypedArray not directly constructable");
            Err(JsThrow)
        }
        NativeFn::TypedArrayCtor(kind) => construct_typed_array(rt, kind, args, is_construct),
        NativeFn::TypedArrayOf => {
            if !rt.is_constructor(this_arg) {
                rt.throw_type_error("TypedArray.of requires a constructor");
                return Err(JsThrow);
            }
            let len_v = JsValue::from_number(args.len() as f64);
            let out = rt.construct_value(this_arg, &[len_v])?;
            let (out_ref, _) = require_typed_array(rt, out)?;
            let saved = rt.shadow.sp();
            root_push(rt, out)?;
            let res = (|| -> JsResult<JsValue> {
                for (i, &v) in args.iter().enumerate() {
                    write_typed_array_elem(rt, out_ref, i, v)?;
                }
                Ok(out)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayFrom => {
            if !rt.is_constructor(this_arg) {
                rt.throw_type_error("TypedArray.from requires a constructor");
                return Err(JsThrow);
            }
            let src = arg(0);
            let map_fn = arg(1);
            let map_this = arg(2);
            let has_map = !map_fn.is_undefined();
            if has_map && !rt.is_callable(map_fn) {
                rt.throw_type_error("TypedArray.from mapFn is not callable");
                return Err(JsThrow);
            }
            let saved = rt.shadow.sp();
            let res = (|| -> JsResult<JsValue> {
                root_push(rt, this_arg)?;
                root_push(rt, src)?;
                let (_, _, items_ref) = alloc_rooted_empty_array(rt)?;
                if let Some(m) = rt.get_method(src, SYM_WK_ITERATOR)? {
                    let iter = rt.call_value(m, src, &[])?;
                    root_push(rt, iter)?;
                    let next_fn = rt.get_property_sym(iter, crate::intern::SYM_NEXT)?;
                    root_push(rt, next_fn)?;
                    while let Some(v) = rt.iterator_step(iter, next_fn)? {
                        push_array_elem(rt, items_ref, v);
                    }
                } else {
                    let lv = rt.get_property_sym(src, SYM_LENGTH)?;
                    let len =
                        to_integer_or_infinity(rt.to_number(lv)?).clamp(0.0, 1_000_000.0) as usize;
                    for i in 0..len {
                        let v = rt.get_property_val(src, JsValue::from_number(i as f64))?;
                        push_array_elem(rt, items_ref, v);
                    }
                }
                let len = match &rt.heap.get_object(items_ref).kind {
                    ObjectKind::Array(e) => e.len(),
                    _ => 0,
                };
                let out = rt.construct_value(this_arg, &[JsValue::from_number(len as f64)])?;
                root_push(rt, out)?;
                let (out_ref, _) = require_typed_array(rt, out)?;
                for i in 0..len {
                    let raw = match &rt.heap.get_object(items_ref).kind {
                        ObjectKind::Array(e) => e[i],
                        _ => JsValue::UNDEFINED,
                    };
                    let val = if has_map {
                        rt.call_value(map_fn, map_this, &[raw, JsValue::from_number(i as f64)])?
                    } else {
                        raw
                    };
                    write_typed_array_elem(rt, out_ref, i, val)?;
                }
                Ok(out)
            })();
            rt.shadow.pop_to(saved);
            res
        }

        // ---- TypedArray.prototype accessors ----
        NativeFn::TypedArrayProtoBuffer => {
            let (_, ta) = require_typed_array_raw(rt, this_arg)?;
            Ok(JsValue::from_object(ta.buffer))
        }
        NativeFn::TypedArrayProtoByteLength => {
            let (_, ta) = require_typed_array_raw(rt, this_arg)?;
            let live_len = typed_array_effective_len(&rt.heap, ta);
            Ok(JsValue::from_number(
                (live_len * ta.kind.elem_size()) as f64,
            ))
        }
        NativeFn::TypedArrayProtoByteOffset => {
            let (_, ta) = require_typed_array_raw(rt, this_arg)?;
            let off = if typed_array_live_len(&rt.heap, ta).is_some() {
                ta.byte_offset
            } else {
                0
            };
            Ok(JsValue::from_number(off as f64))
        }
        NativeFn::TypedArrayProtoLength => {
            let (_, ta) = require_typed_array_raw(rt, this_arg)?;
            let live_len = typed_array_effective_len(&rt.heap, ta);
            Ok(JsValue::from_number(live_len as f64))
        }
        NativeFn::TypedArrayProtoToStringTag => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::TypedArray(ta) = rt.heap.get_object(r).kind
            {
                return Ok(rt.alloc_string(ta.kind.name().to_owned()));
            }
            Ok(JsValue::UNDEFINED)
        }

        // ---- TypedArray.prototype methods ----
        NativeFn::TypedArrayProtoSet => {
            let (dst_ref, dst_ta) = require_typed_array(rt, this_arg)?;
            let offset_f = if args.len() >= 2 && !args[1].is_undefined() {
                to_integer_or_infinity(rt.to_number(args[1])?)
            } else {
                0.0
            };
            if offset_f < 0.0 || !offset_f.is_finite() {
                rt.throw_range_error("Offset is out of bounds");
                return Err(JsThrow);
            }
            let offset = offset_f as usize;
            let src = arg(0);
            if src.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            if let Some(src_ref) = src.as_object_ref()
                && let ObjectKind::TypedArray(mut src_ta) = rt.heap.get_object(src_ref).kind
            {
                let Some(src_live) = typed_array_live_len(&rt.heap, src_ta) else {
                    rt.throw_type_error("Source ArrayBuffer is detached or out of bounds");
                    return Err(JsThrow);
                };
                src_ta.length = src_live;
                if src_ta.kind.is_bigint() != dst_ta.kind.is_bigint() {
                    rt.throw_type_error("Cannot mix BigInt and other types in TypedArray.set");
                    return Err(JsThrow);
                }
                if offset
                    .checked_add(src_ta.length)
                    .is_none_or(|e| e > dst_ta.length)
                {
                    rt.throw_range_error("Source is too large");
                    return Err(JsThrow);
                }
                // Snapshot raw bytes directly (O(1) shadow stack, safe on overlapping buffers).
                let src_elem = src_ta.kind.elem_size();
                let src_byte_len = src_ta.length * src_elem;
                let src_bytes = match buffer_bytes(rt, src_ta.buffer) {
                    Some(data) => {
                        if src_ta.byte_offset + src_byte_len > data.len() {
                            rt.throw_range_error("Source is out of bounds");
                            return Err(JsThrow);
                        }
                        data[src_ta.byte_offset..src_ta.byte_offset + src_byte_len].to_vec()
                    }
                    None => {
                        rt.throw_type_error("Source ArrayBuffer is detached");
                        return Err(JsThrow);
                    }
                };
                let dst_elem = dst_ta.kind.elem_size();
                let dst_start = dst_ta.byte_offset + offset * dst_elem;
                if let Some(dst_data) = buffer_bytes_mut(rt, dst_ta.buffer) {
                    let dst_byte_len = src_ta.length * dst_elem;
                    if dst_start + dst_byte_len > dst_data.len() {
                        rt.throw_range_error("Target is out of bounds");
                        return Err(JsThrow);
                    }
                    if src_ta.kind == dst_ta.kind || src_ta.kind.is_bigint() {
                        // Same element type or BigInt64 <-> BigUint64 (identical 8-byte two's complement).
                        dst_data[dst_start..dst_start + src_bytes.len()]
                            .copy_from_slice(&src_bytes);
                    } else {
                        for i in 0..src_ta.length {
                            let n = decode_num_from_bytes(
                                src_ta.kind,
                                &src_bytes[i * src_elem..(i + 1) * src_elem],
                            );
                            let enc = encode_num_to_bytes(dst_ta.kind, n);
                            let d_off = dst_start + i * dst_elem;
                            dst_data[d_off..d_off + dst_elem].copy_from_slice(&enc[..dst_elem]);
                        }
                    }
                } else {
                    rt.throw_type_error("Target ArrayBuffer is detached");
                    return Err(JsThrow);
                }
                return Ok(JsValue::UNDEFINED);
            }
            let lv = rt.get_property_sym(src, SYM_LENGTH)?;
            let src_len = to_integer_or_infinity(rt.to_number(lv)?).max(0.0) as usize;
            if offset
                .checked_add(src_len)
                .is_none_or(|e| e > dst_ta.length)
            {
                rt.throw_range_error("Source is too large");
                return Err(JsThrow);
            }
            for i in 0..src_len {
                let v = rt.get_property_val(src, JsValue::from_number(i as f64))?;
                write_typed_array_elem(rt, dst_ref, offset + i, v)?;
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::TypedArrayProtoSubarray => {
            let (_, ta) = require_typed_array_raw(rt, this_arg)?;
            let live_len = typed_array_effective_len(&rt.heap, ta) as isize;
            let start = if arg(0).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(0))?) as isize
            };
            let end_omitted = arg(1).is_undefined();
            let end = if end_omitted {
                live_len
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let begin = normalize_slice_idx(start, live_len);
            let final_idx = normalize_slice_idx(end, live_len);
            let new_len = final_idx.saturating_sub(begin);
            let new_off = ta.byte_offset + begin * ta.kind.elem_size();
            let auto_length = ta.auto_length && end_omitted;
            let sub = alloc_typed_array_ex(rt, ta.kind, ta.buffer, new_off, new_len, auto_length);
            Ok(JsValue::from_object(sub))
        }
        NativeFn::TypedArrayProtoSlice => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let len = ta.length as isize;
            let start = if arg(0).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(0))?) as isize
            };
            let end = if arg(1).is_undefined() {
                len
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let begin = normalize_slice_idx(start, len);
            let final_idx = normalize_slice_idx(end, len);
            let count = final_idx.saturating_sub(begin);
            let elem_size = ta.kind.elem_size();
            let ab = alloc_array_buffer(rt, count * elem_size)?;
            let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, count);
            let out_val = JsValue::from_object(out_ref);
            let saved = rt.shadow.sp();
            root_push(rt, out_val)?;
            let res = (|| -> JsResult<JsValue> {
                for i in 0..count {
                    let v = read_typed_array_elem(rt, ta_ref, begin + i);
                    write_typed_array_elem(rt, out_ref, i, v)?;
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoFill => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let len = ta.length as isize;
            let val = arg(0);
            let start = if arg(1).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let end = if arg(2).is_undefined() {
                len
            } else {
                to_integer_or_infinity(rt.to_number(arg(2))?) as isize
            };
            let a = normalize_slice_idx(start, len);
            let b = normalize_slice_idx(end, len);
            for i in a..b {
                write_typed_array_elem(rt, ta_ref, i, val)?;
            }
            Ok(this_arg)
        }
        NativeFn::TypedArrayProtoCopyWithin => {
            let (_, ta) = require_typed_array(rt, this_arg)?;
            let Some(init_len) = typed_array_live_len(&rt.heap, ta) else {
                rt.throw_type_error("TypedArray buffer is detached or out of bounds");
                return Err(JsThrow);
            };
            let len = init_len as isize;
            let target =
                normalize_slice_idx(to_integer_or_infinity(rt.to_number(arg(0))?) as isize, len);
            let start =
                normalize_slice_idx(to_integer_or_infinity(rt.to_number(arg(1))?) as isize, len);
            let end = if arg(2).is_undefined() {
                init_len
            } else {
                normalize_slice_idx(to_integer_or_infinity(rt.to_number(arg(2))?) as isize, len)
            };
            // Re-validate live length after `to_number` coercions in case user
            // `valueOf()` callbacks shrunk or detached the underlying buffer.
            let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
                rt.throw_type_error("TypedArray buffer is detached or out of bounds");
                return Err(JsThrow);
            };
            let count = end
                .saturating_sub(start)
                .min(live_len.saturating_sub(start))
                .min(live_len.saturating_sub(target));
            let es = ta.kind.elem_size();
            if count > 0
                && let Some(data) = buffer_bytes_mut(rt, ta.buffer)
            {
                let src_start = ta.byte_offset + start * es;
                let dst_start = ta.byte_offset + target * es;
                let byte_count = count * es;
                if src_start.saturating_add(byte_count) <= data.len()
                    && dst_start.saturating_add(byte_count) <= data.len()
                {
                    data.copy_within(src_start..src_start + byte_count, dst_start);
                }
            }
            Ok(this_arg)
        }
        NativeFn::TypedArrayProtoMap => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray.prototype.map callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            let ab = alloc_array_buffer(rt, ta.length * ta.kind.elem_size())?;
            let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, ta.length);
            let out_val = JsValue::from_object(out_ref);
            let saved = rt.shadow.sp();
            root_push(rt, out_val)?;
            let res = (|| -> JsResult<JsValue> {
                for i in 0..ta.length {
                    let v = read_typed_array_elem(rt, ta_ref, i);
                    let mapped =
                        rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg])?;
                    write_typed_array_elem(rt, out_ref, i, mapped)?;
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoFilter => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray.prototype.filter callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            let (saved, _, kept_ref) = alloc_rooted_empty_array(rt)?;
            let res = (|| -> JsResult<JsValue> {
                for i in 0..ta.length {
                    let v = read_typed_array_elem(rt, ta_ref, i);
                    let keep =
                        rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg])?;
                    if rt.to_boolean(keep) {
                        push_array_elem(rt, kept_ref, v);
                    }
                }
                let klen = match &rt.heap.get_object(kept_ref).kind {
                    ObjectKind::Array(e) => e.len(),
                    _ => 0,
                };
                let ab = alloc_array_buffer(rt, klen * ta.kind.elem_size())?;
                let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, klen);
                let out_val = JsValue::from_object(out_ref);
                root_push(rt, out_val)?;
                for i in 0..klen {
                    let v = match &rt.heap.get_object(kept_ref).kind {
                        ObjectKind::Array(e) => e[i],
                        _ => JsValue::UNDEFINED,
                    };
                    write_typed_array_elem(rt, out_ref, i, v)?;
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoForEach => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray.prototype.forEach callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            for i in 0..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg])?;
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::TypedArrayProtoReduce | NativeFn::TypedArrayProtoReduceRight => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray reduce callback is not a function");
                return Err(JsThrow);
            }
            let right = func == NativeFn::TypedArrayProtoReduceRight;
            let has_init = args.len() >= 2;
            if ta.length == 0 && !has_init {
                rt.throw_type_error("Reduce of empty typed array with no initial value");
                return Err(JsThrow);
            }
            let saved = rt.shadow.sp();
            let mut acc = if has_init {
                args[1]
            } else if right {
                read_typed_array_elem(rt, ta_ref, ta.length - 1)
            } else {
                read_typed_array_elem(rt, ta_ref, 0)
            };
            root_push(rt, acc)?;
            let res = (|| -> JsResult<JsValue> {
                if right {
                    let end = if has_init { ta.length } else { ta.length - 1 };
                    for i in (0..end).rev() {
                        let v = read_typed_array_elem(rt, ta_ref, i);
                        acc = rt.call_value(
                            cb,
                            JsValue::UNDEFINED,
                            &[acc, v, JsValue::from_number(i as f64), this_arg],
                        )?;
                        rt.shadow.set(saved, acc);
                    }
                } else {
                    let start = usize::from(!has_init);
                    for i in start..ta.length {
                        let v = read_typed_array_elem(rt, ta_ref, i);
                        acc = rt.call_value(
                            cb,
                            JsValue::UNDEFINED,
                            &[acc, v, JsValue::from_number(i as f64), this_arg],
                        )?;
                        rt.shadow.set(saved, acc);
                    }
                }
                Ok(acc)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoFind | NativeFn::TypedArrayProtoFindIndex => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray find callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            for i in 0..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                let ok =
                    rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg])?;
                if rt.to_boolean(ok) {
                    return Ok(if func == NativeFn::TypedArrayProtoFind {
                        v
                    } else {
                        JsValue::from_number(i as f64)
                    });
                }
            }
            Ok(if func == NativeFn::TypedArrayProtoFind {
                JsValue::UNDEFINED
            } else {
                JsValue::from_i32(-1)
            })
        }
        NativeFn::TypedArrayProtoEvery | NativeFn::TypedArrayProtoSome => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            let is_every = func == NativeFn::TypedArrayProtoEvery;
            for i in 0..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                let res_v =
                    rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg])?;
                let ok = rt.to_boolean(res_v);
                if is_every && !ok {
                    return Ok(JsValue::FALSE);
                }
                if !is_every && ok {
                    return Ok(JsValue::TRUE);
                }
            }
            Ok(JsValue::from_bool(is_every))
        }
        NativeFn::TypedArrayProtoIncludes | NativeFn::TypedArrayProtoIndexOf => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let search = arg(0);
            let from = if args.len() >= 2 && !args[1].is_undefined() {
                normalize_slice_idx(
                    to_integer_or_infinity(rt.to_number(args[1])?) as isize,
                    ta.length as isize,
                )
            } else {
                0
            };
            let is_inc = func == NativeFn::TypedArrayProtoIncludes;
            for i in from..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                let eq = if is_inc {
                    rt.same_value_zero(v, search)
                } else {
                    rt.strict_eq(v, search)
                };
                if eq {
                    return Ok(if is_inc {
                        JsValue::TRUE
                    } else {
                        JsValue::from_number(i as f64)
                    });
                }
            }
            Ok(if is_inc {
                JsValue::FALSE
            } else {
                JsValue::from_i32(-1)
            })
        }
        NativeFn::TypedArrayProtoLastIndexOf => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            if ta.length == 0 {
                return Ok(JsValue::from_i32(-1));
            }
            let search = arg(0);
            let from = if args.len() >= 2 {
                let n = to_integer_or_infinity(rt.to_number(args[1])?);
                if n >= 0.0 {
                    (n as usize).min(ta.length - 1)
                } else {
                    let k = (ta.length as f64) + n;
                    if k < 0.0 {
                        return Ok(JsValue::from_i32(-1));
                    }
                    k as usize
                }
            } else {
                ta.length - 1
            };
            for i in (0..=from).rev() {
                let v = read_typed_array_elem(rt, ta_ref, i);
                if rt.strict_eq(v, search) {
                    return Ok(JsValue::from_number(i as f64));
                }
            }
            Ok(JsValue::from_i32(-1))
        }
        NativeFn::TypedArrayProtoJoin => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let sep = if arg(0).is_undefined() {
                ",".to_owned()
            } else {
                rt.to_string_rust(arg(0))?
            };
            let mut parts = Vec::with_capacity(ta.length);
            for i in 0..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                parts.push(rt.to_string_rust(v)?);
            }
            Ok(rt.alloc_string(parts.join(&sep)))
        }
        NativeFn::TypedArrayProtoReverse => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let half = ta.length / 2;
            for i in 0..half {
                let j = ta.length - 1 - i;
                let a = read_typed_array_elem(rt, ta_ref, i);
                let b = read_typed_array_elem(rt, ta_ref, j);
                write_typed_array_elem(rt, ta_ref, i, b)?;
                write_typed_array_elem(rt, ta_ref, j, a)?;
            }
            Ok(this_arg)
        }
        NativeFn::TypedArrayProtoSort => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cmp_fn = arg(0);
            if !cmp_fn.is_undefined() && !rt.is_callable(cmp_fn) {
                rt.throw_type_error("TypedArray.prototype.sort comparator must be a function");
                return Err(JsThrow);
            }
            if cmp_fn.is_undefined() {
                // Default numeric/BigInt sort directly over raw buffer bytes (O(1) shadow stack).
                let elem_size = ta.kind.elem_size();
                let byte_len = ta.length * elem_size;
                let raw = match buffer_bytes(rt, ta.buffer) {
                    Some(data) => {
                        if ta.byte_offset + byte_len > data.len() {
                            return Ok(this_arg);
                        }
                        data[ta.byte_offset..ta.byte_offset + byte_len].to_vec()
                    }
                    None => {
                        rt.throw_type_error("Cannot sort detached TypedArray");
                        return Err(JsThrow);
                    }
                };
                match ta.kind {
                    TypedArrayKind::BigInt64 => {
                        let mut vals: Vec<i64> = raw
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|&c| i64::from_le_bytes(c))
                            .collect();
                        vals.sort_unstable();
                        if let Some(data) = buffer_bytes_mut(rt, ta.buffer)
                            && ta.byte_offset + byte_len <= data.len()
                        {
                            for (i, v) in vals.into_iter().enumerate() {
                                let off = ta.byte_offset + i * 8;
                                data[off..off + 8].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    TypedArrayKind::BigUint64 => {
                        let mut vals: Vec<u64> = raw
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|&c| u64::from_le_bytes(c))
                            .collect();
                        vals.sort_unstable();
                        if let Some(data) = buffer_bytes_mut(rt, ta.buffer)
                            && ta.byte_offset + byte_len <= data.len()
                        {
                            for (i, v) in vals.into_iter().enumerate() {
                                let off = ta.byte_offset + i * 8;
                                data[off..off + 8].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    _ => {
                        let mut vals: Vec<f64> = raw
                            .chunks_exact(elem_size)
                            .map(|c| decode_num_from_bytes(ta.kind, c))
                            .collect();
                        vals.sort_by(|&na, &nb| match (na.is_nan(), nb.is_nan()) {
                            (true, true) => std::cmp::Ordering::Equal,
                            (true, false) => std::cmp::Ordering::Greater,
                            (false, true) => std::cmp::Ordering::Less,
                            (false, false) => {
                                if na == 0.0 && nb == 0.0 {
                                    nb.is_sign_positive().cmp(&na.is_sign_positive())
                                } else {
                                    na.partial_cmp(&nb).unwrap_or(std::cmp::Ordering::Equal)
                                }
                            }
                        });
                        if let Some(data) = buffer_bytes_mut(rt, ta.buffer)
                            && ta.byte_offset + byte_len <= data.len()
                        {
                            for (i, v) in vals.into_iter().enumerate() {
                                let enc = encode_num_to_bytes(ta.kind, v);
                                let off = ta.byte_offset + i * elem_size;
                                data[off..off + elem_size].copy_from_slice(&enc[..elem_size]);
                            }
                        }
                    }
                }
                return Ok(this_arg);
            }

            // Custom JS comparator: root a single snapshot Array (O(1) shadow-stack slots).
            let (saved, snap_val, snap_ref) = alloc_rooted_empty_array(rt)?;
            let _ = snap_val;
            for i in 0..ta.length {
                let v = read_typed_array_elem(rt, ta_ref, i);
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(snap_ref).kind {
                    elems.push(v);
                }
            }
            let res = (|| -> JsResult<()> {
                let n = ta.length;
                for i in 1..n {
                    let key = match &rt.heap.get_object(snap_ref).kind {
                        ObjectKind::Array(e) => e[i],
                        _ => JsValue::UNDEFINED,
                    };
                    let mut j = i;
                    while j > 0 {
                        let prev = match &rt.heap.get_object(snap_ref).kind {
                            ObjectKind::Array(e) => e[j - 1],
                            _ => JsValue::UNDEFINED,
                        };
                        let ord_v = rt.call_value(cmp_fn, JsValue::UNDEFINED, &[prev, key])?;
                        let ord = rt.to_number(ord_v)?;
                        if ord > 0.0 {
                            if let ObjectKind::Array(e) = &mut rt.heap.get_object_mut(snap_ref).kind
                            {
                                e[j] = prev;
                            }
                            j -= 1;
                        } else {
                            break;
                        }
                    }
                    if let ObjectKind::Array(e) = &mut rt.heap.get_object_mut(snap_ref).kind {
                        e[j] = key;
                    }
                }
                for i in 0..n {
                    let v = match &rt.heap.get_object(snap_ref).kind {
                        ObjectKind::Array(e) => e[i],
                        _ => JsValue::UNDEFINED,
                    };
                    write_typed_array_elem(rt, ta_ref, i, v)?;
                }
                Ok(())
            })();
            rt.shadow.pop_to(saved);
            res?;
            Ok(this_arg)
        }
        NativeFn::TypedArrayProtoFindLast | NativeFn::TypedArrayProtoFindLastIndex => {
            let is_index = matches!(func, NativeFn::TypedArrayProtoFindLastIndex);
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("TypedArray callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            let saved = rt.shadow.sp();
            root_push(rt, this_arg)?;
            root_push(rt, cb)?;
            root_push(rt, cb_this)?;
            let res = (|| -> JsResult<JsValue> {
                for i in (0..ta.length).rev() {
                    let v = read_typed_array_elem(rt, ta_ref, i);
                    let step_sp = rt.shadow.sp();
                    root_push(rt, v)?;
                    let r =
                        rt.call_value(cb, cb_this, &[v, JsValue::from_number(i as f64), this_arg]);
                    rt.shadow.pop_to(step_sp);
                    if rt.to_boolean(r?) {
                        return Ok(if is_index {
                            JsValue::from_number(i as f64)
                        } else {
                            v
                        });
                    }
                }
                Ok(if is_index {
                    JsValue::from_i32(-1)
                } else {
                    JsValue::UNDEFINED
                })
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoToReversed => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let elem_size = ta.kind.elem_size();
            let ab = alloc_array_buffer(rt, ta.length * elem_size)?;
            let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, ta.length);
            let out_val = JsValue::from_object(out_ref);
            let saved = rt.shadow.sp();
            root_push(rt, out_val)?;
            let res = (|| -> JsResult<JsValue> {
                for i in 0..ta.length {
                    let v = read_typed_array_elem(rt, ta_ref, ta.length - 1 - i);
                    write_typed_array_elem(rt, out_ref, i, v)?;
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoToSorted => {
            let cmp_fn = arg(0);
            if !cmp_fn.is_undefined() && !rt.is_callable(cmp_fn) {
                rt.throw_type_error("TypedArray.prototype.toSorted comparator must be a function");
                return Err(JsThrow);
            }
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let elem_size = ta.kind.elem_size();
            let byte_len = ta.length * elem_size;
            let ab = alloc_array_buffer(rt, byte_len)?;
            if let Some(src_bytes) = buffer_bytes(rt, ta.buffer)
                && ta.byte_offset + byte_len <= src_bytes.len()
            {
                let copied = src_bytes[ta.byte_offset..ta.byte_offset + byte_len].to_vec();
                if let Some(dst_bytes) = buffer_bytes_mut(rt, ab) {
                    dst_bytes.copy_from_slice(&copied);
                }
            }
            let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, ta.length);
            let out_val = JsValue::from_object(out_ref);
            let saved = rt.shadow.sp();
            root_push(rt, out_val)?;
            let _ = ta_ref;
            let res = call_typed_array_native(
                rt,
                NativeFn::TypedArrayProtoSort,
                out_val,
                &[cmp_fn],
                false,
            );
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoWith => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let rel = to_integer_or_infinity(rt.to_number(arg(0))?);
            let actual = if rel >= 0.0 {
                rel
            } else {
                (ta.length as f64) + rel
            };
            // Coerce replacement value before throwing RangeError per ECMA-262 23.2.3.36.
            let coerced = if ta.kind.is_bigint() {
                let bi = rt.to_bigint(arg(1))?;
                rt.alloc_bigint(bi)
            } else {
                JsValue::from_number(rt.to_number(arg(1))?)
            };
            let saved = rt.shadow.sp();
            root_push(rt, coerced)?;
            let res = (|| -> JsResult<JsValue> {
                let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
                    rt.throw_type_error("TypedArray buffer is detached or out of bounds");
                    return Err(JsThrow);
                };
                if actual < 0.0 || actual >= live_len as f64 {
                    rt.throw_range_error("Invalid index for TypedArray.prototype.with");
                    return Err(JsThrow);
                }
                let idx = actual as usize;
                let elem_size = ta.kind.elem_size();
                let ab = alloc_array_buffer(rt, ta.length * elem_size)?;
                let out_ref = alloc_typed_array(rt, ta.kind, ab, 0, ta.length);
                let out_val = JsValue::from_object(out_ref);
                root_push(rt, out_val)?;
                for i in 0..ta.length {
                    let v = if i == idx {
                        coerced
                    } else {
                        read_typed_array_elem(rt, ta_ref, i)
                    };
                    write_typed_array_elem(rt, out_ref, i, v)?;
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::TypedArrayProtoAt => {
            let (ta_ref, ta) = require_typed_array(rt, this_arg)?;
            let rel = to_integer_or_infinity(rt.to_number(arg(0))?);
            let k = if rel >= 0.0 {
                rel
            } else {
                (ta.length as f64) + rel
            };
            if k < 0.0 || k >= ta.length as f64 {
                return Ok(JsValue::UNDEFINED);
            }
            Ok(read_typed_array_elem(rt, ta_ref, k as usize))
        }
        NativeFn::TypedArrayProtoKeys => create_ta_iterator(rt, this_arg, IterKind::TypedArrayKeys),
        NativeFn::TypedArrayProtoValues => {
            create_ta_iterator(rt, this_arg, IterKind::TypedArrayValues)
        }
        NativeFn::TypedArrayProtoEntries => {
            create_ta_iterator(rt, this_arg, IterKind::TypedArrayEntries)
        }

        // ---- SharedArrayBuffer ----
        NativeFn::SharedArrayBufferCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor SharedArrayBuffer requires 'new'");
                return Err(JsThrow);
            }
            let byte_len = to_index(rt, arg(0))?;
            let opts = arg(1);
            let (max_byte_len, growable) = if opts.is_object() {
                let sym_max = rt.interner.intern("maxByteLength");
                let max_val = rt.get_property_sym(opts, sym_max)?;
                if max_val.is_undefined() {
                    (byte_len, false)
                } else {
                    let m = to_index(rt, max_val)?;
                    (m, true)
                }
            } else {
                (byte_len, false)
            };
            let sab = alloc_shared_array_buffer(rt, byte_len, max_byte_len, growable)?;
            Ok(JsValue::from_object(sab))
        }
        NativeFn::SharedArrayBufferProtoByteLength => {
            let sab_ref = require_shared_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => sab.data.len(),
                _ => 0,
            };
            Ok(JsValue::from_number(len as f64))
        }
        NativeFn::SharedArrayBufferProtoMaxByteLength => {
            let sab_ref = require_shared_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => sab.max_byte_length,
                _ => 0,
            };
            Ok(JsValue::from_number(len as f64))
        }
        NativeFn::SharedArrayBufferProtoGrowable => {
            let sab_ref = require_shared_array_buffer(rt, this_arg)?;
            let g = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => sab.growable,
                _ => false,
            };
            Ok(JsValue::from_bool(g))
        }
        NativeFn::SharedArrayBufferProtoGrow => {
            let sab_ref = require_shared_array_buffer(rt, this_arg)?;
            let (growable, max_len) = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => (sab.growable, sab.max_byte_length),
                _ => unreachable!(),
            };
            if !growable {
                rt.throw_type_error("SharedArrayBuffer is not growable");
                return Err(JsThrow);
            }
            let new_len = to_index(rt, arg(0))?;
            // Re-read current length after `ToIndex` because user `valueOf()` may have grown it.
            let cur_len = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => sab.data.len(),
                _ => unreachable!(),
            };
            if new_len < cur_len || new_len > max_len {
                rt.throw_range_error("Invalid SharedArrayBuffer grow length");
                return Err(JsThrow);
            }
            if let ObjectKind::SharedArrayBuffer(sab) = &mut rt.heap.get_object_mut(sab_ref).kind {
                sab.data.resize(new_len, 0);
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::SharedArrayBufferProtoSlice => {
            let sab_ref = require_shared_array_buffer(rt, this_arg)?;
            let len = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => sab.data.len() as isize,
                _ => 0,
            };
            let start = if arg(0).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(0))?) as isize
            };
            let end = if arg(1).is_undefined() {
                len
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let first = normalize_slice_idx(start, len);
            let final_idx = normalize_slice_idx(end, len);
            let new_len = final_idx.saturating_sub(first);
            // ECMA-262 SpeciesConstructor(O, %SharedArrayBuffer%)
            let ctor = rt.get_property_sym(this_arg, crate::intern::SYM_CONSTRUCTOR)?;
            let species = if ctor.is_undefined() {
                None
            } else if !ctor.is_object() {
                rt.throw_type_error(
                    "SharedArrayBuffer.prototype.slice constructor is not an object",
                );
                return Err(JsThrow);
            } else {
                let sp = rt.get_property_sym(ctor, SYM_WK_SPECIES)?;
                if sp.is_nullish() {
                    None
                } else if !rt.is_callable(sp) {
                    rt.throw_type_error(
                        "SharedArrayBuffer.prototype.slice species is not a constructor",
                    );
                    return Err(JsThrow);
                } else {
                    Some(sp)
                }
            };
            let new_sab_val = if let Some(sp) = species {
                let constructed =
                    rt.construct_value(sp, &[JsValue::from_number(new_len as f64)])?;
                let Some(nr) = constructed.as_object_ref() else {
                    rt.throw_type_error("Species constructor did not return a SharedArrayBuffer");
                    return Err(JsThrow);
                };
                if nr == sab_ref {
                    rt.throw_type_error(
                        "SharedArrayBuffer.prototype.slice species returned the same buffer",
                    );
                    return Err(JsThrow);
                }
                match &rt.heap.get_object(nr).kind {
                    ObjectKind::SharedArrayBuffer(nsab) if nsab.data.len() >= new_len => {}
                    ObjectKind::SharedArrayBuffer(_) => {
                        rt.throw_type_error(
                            "SharedArrayBuffer.prototype.slice species buffer is too small",
                        );
                        return Err(JsThrow);
                    }
                    _ => {
                        rt.throw_type_error(
                            "SharedArrayBuffer.prototype.slice species did not return a SharedArrayBuffer",
                        );
                        return Err(JsThrow);
                    }
                }
                constructed
            } else {
                let nsab = alloc_shared_array_buffer(rt, new_len, new_len, false)?;
                JsValue::from_object(nsab)
            };
            let copied = match &rt.heap.get_object(sab_ref).kind {
                ObjectKind::SharedArrayBuffer(sab) => {
                    let cur = sab.data.len();
                    let s = first.min(cur);
                    let e = first.saturating_add(new_len).min(cur);
                    sab.data[s..e].to_vec()
                }
                _ => Vec::new(),
            };
            if let Some(nr) = new_sab_val.as_object_ref()
                && let ObjectKind::SharedArrayBuffer(sab) = &mut rt.heap.get_object_mut(nr).kind
            {
                let n = copied.len().min(sab.data.len());
                sab.data[..n].copy_from_slice(&copied[..n]);
            }
            Ok(new_sab_val)
        }

        // ---- Atomics ----
        NativeFn::AtomicsLoad => {
            let (_, ta) = validate_integer_typed_array(rt, arg(0))?;
            let idx = validate_atomic_access(rt, &ta, arg(1))?;
            // Re-validate buffer after `ToIndex` in case user `valueOf()` detached it.
            let Some(bits) = read_atomic_bits(rt, &ta, idx) else {
                rt.throw_type_error("Cannot perform atomic operation on detached ArrayBuffer");
                return Err(JsThrow);
            };
            Ok(bits_to_atomic_jsval(rt, ta.kind, bits))
        }
        NativeFn::AtomicsStore => {
            let (_, ta) = validate_integer_typed_array(rt, arg(0))?;
            let idx = validate_atomic_access(rt, &ta, arg(1))?;
            let val = arg(2);
            let (ret, bits) = if ta.kind.is_bigint() {
                let bi = rt.to_bigint(val)?;
                let b = match ta.kind {
                    TypedArrayKind::BigInt64 => bi.to_i64_wrapping() as u64,
                    TypedArrayKind::BigUint64 => bi.to_u64_wrapping(),
                    _ => unreachable!(),
                };
                (rt.alloc_bigint(bi), b)
            } else {
                let n = to_integer_or_infinity(rt.to_number(val)?);
                let ret_v = JsValue::from_number(if n == 0.0 { 0.0 } else { n });
                let b = match ta.kind {
                    TypedArrayKind::Int8 => u64::from((to_int32(n) as i8) as u8),
                    TypedArrayKind::Uint8 => u64::from(to_uint32(n) as u8),
                    TypedArrayKind::Int16 => u64::from((to_int32(n) as i16) as u16),
                    TypedArrayKind::Uint16 => u64::from(to_uint32(n) as u16),
                    TypedArrayKind::Int32 => u64::from(to_int32(n) as u32),
                    TypedArrayKind::Uint32 => u64::from(to_uint32(n)),
                    _ => unreachable!(),
                };
                (ret_v, b)
            };
            // Re-validates buffer attachment/bounds after argument coercions.
            write_atomic_bits(rt, &ta, idx, bits)?;
            Ok(ret)
        }
        NativeFn::AtomicsAdd
        | NativeFn::AtomicsSub
        | NativeFn::AtomicsAnd
        | NativeFn::AtomicsOr
        | NativeFn::AtomicsXor
        | NativeFn::AtomicsExchange => atomics_read_modify_write(rt, func, arg(0), arg(1), arg(2)),
        NativeFn::AtomicsCompareExchange => {
            atomics_compare_exchange(rt, arg(0), arg(1), arg(2), arg(3))
        }
        NativeFn::AtomicsIsLockFree => {
            let n = to_integer_or_infinity(rt.to_number(arg(0))?);
            Ok(JsValue::from_bool(
                matches!(n as i64, 1 | 2 | 4 | 8) && n.fract() == 0.0,
            ))
        }
        NativeFn::AtomicsPause => {
            let v = arg(0);
            if !v.is_undefined() {
                let Some(n) = v.as_number() else {
                    rt.throw_type_error("Atomics.pause argument must be an integral number");
                    return Err(JsThrow);
                };
                if !n.is_finite() || n.trunc() != n {
                    rt.throw_type_error("Atomics.pause argument must be an integral number");
                    return Err(JsThrow);
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::AtomicsNotify => {
            let (_, ta) = validate_waitable_typed_array(rt, arg(0), false)?;
            let idx = validate_atomic_access(rt, &ta, arg(1))?;
            let count_arg = arg(2);
            let max_wake: usize = if count_arg.is_undefined() {
                usize::MAX
            } else {
                let c = to_integer_or_infinity(rt.to_number(count_arg)?);
                if c <= 0.0 {
                    0
                } else if c.is_infinite() || c >= usize::MAX as f64 {
                    usize::MAX
                } else {
                    c as usize
                }
            };
            if !matches!(
                rt.heap.get_object(ta.buffer).kind,
                ObjectKind::SharedArrayBuffer(_)
            ) || max_wake == 0
            {
                return Ok(JsValue::from_i32(0));
            }
            let byte_offset = ta.byte_offset + idx * ta.kind.elem_size();
            let mut woken: Vec<crate::runtime::AsyncWaiter> = Vec::new();
            let mut i = 0usize;
            while i < rt.async_waiters.len() && woken.len() < max_wake {
                if rt.async_waiters[i].buffer == ta.buffer
                    && rt.async_waiters[i].byte_offset == byte_offset
                {
                    woken.push(rt.async_waiters.remove(i));
                } else {
                    i += 1;
                }
            }
            let woken_count = woken.len();
            if woken_count > 0 {
                let saved = rt.shadow.sp();
                let res = (|| -> JsResult<()> {
                    for w in &woken {
                        root_push(rt, w.resolve_fn)?;
                    }
                    let ok_str = rt.alloc_string("ok");
                    root_push(rt, ok_str)?;
                    for w in woken {
                        if let Some(tid) = w.timer_id {
                            rt.timers.retain(|t| t.id != tid);
                        }
                        let _ = rt.call_value(w.resolve_fn, JsValue::UNDEFINED, &[ok_str]);
                    }
                    Ok(())
                })();
                rt.shadow.pop_to(saved);
                res?;
            }
            Ok(JsValue::from_number(woken_count as f64))
        }
        NativeFn::AtomicsWait => {
            let (_, ta) = validate_waitable_typed_array(rt, arg(0), true)?;
            let _idx = validate_atomic_access(rt, &ta, arg(1))?;
            if ta.kind == TypedArrayKind::BigInt64 {
                let _ = rt.to_bigint(arg(2))?;
            } else {
                let _ = to_int32(rt.to_number(arg(2))?);
            }
            let _ = rt.to_number(arg(3))?;
            // Single-agent main thread has [[CanBlock]] === false per ECMA-262 25.4.13.
            rt.throw_type_error("Atomics.wait cannot be called in this context");
            Err(JsThrow)
        }
        NativeFn::AtomicsWaitAsync => {
            let (ta_ref, ta) = validate_waitable_typed_array(rt, arg(0), true)?;
            let idx = validate_atomic_access(rt, &ta, arg(1))?;
            // Per ECMA-262 DoWait, coerce both `value` and `timeout` before loading the element.
            let expected_i64 = if ta.kind == TypedArrayKind::BigInt64 {
                Some(rt.to_bigint(arg(2))?.to_i64_wrapping())
            } else {
                None
            };
            let expected_i32 = if ta.kind == TypedArrayKind::BigInt64 {
                0
            } else {
                to_int32(rt.to_number(arg(2))?)
            };
            let timeout = if arg(3).is_undefined() {
                f64::INFINITY
            } else {
                let q = rt.to_number(arg(3))?;
                if q.is_nan() {
                    f64::INFINITY
                } else {
                    q.max(0.0)
                }
            };
            let equal = if let Some(expected) = expected_i64 {
                let cur_val = read_typed_array_elem(rt, ta_ref, idx);
                let cur = rt.to_bigint(cur_val)?.to_i64_wrapping();
                cur == expected
            } else {
                let cur_val = read_typed_array_elem(rt, ta_ref, idx);
                let cur = cur_val.as_number().map_or(0, to_int32);
                cur == expected_i32
            };
            let res_obj = rt.alloc_ordinary_object();
            let res_ref = res_obj.as_object_ref().unwrap();
            let saved = rt.shadow.sp();
            root_push(rt, res_obj)?;
            let out = (|| -> JsResult<JsValue> {
                let sym_async = rt.interner.intern("async");
                let sym_value = rt.interner.intern("value");
                if !equal {
                    let s = rt.alloc_string("not-equal");
                    rt.define_own_data_property(
                        res_ref,
                        sym_async,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(res_ref, sym_value, s, PropertyAttrs::DATA_DEFAULT);
                    return Ok(res_obj);
                }
                if timeout == 0.0 {
                    let s = rt.alloc_string("timed-out");
                    rt.define_own_data_property(
                        res_ref,
                        sym_async,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(res_ref, sym_value, s, PropertyAttrs::DATA_DEFAULT);
                    return Ok(res_obj);
                }
                let promise_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
                let promise_val = JsValue::from_object(promise_ref);
                root_push(rt, promise_val)?;
                let (resolve_fn, _reject_fn) = rt.create_resolving_functions(promise_ref);
                root_push(rt, resolve_fn)?;
                let timer_id = if timeout.is_finite() {
                    let timed_out_str = rt.alloc_string("timed-out");
                    let now = crate::host::host_clock_now_ms();
                    let delay_ms = if timeout >= i64::MAX as f64 {
                        i64::MAX
                    } else {
                        (timeout.ceil() as i64).max(0)
                    };
                    let id = rt.next_timer_id;
                    rt.next_timer_id = rt.next_timer_id.wrapping_add(1).max(1);
                    rt.timers.push(crate::runtime::TimerEntry {
                        id,
                        callback: resolve_fn,
                        args: vec![timed_out_str],
                        due_ms: now.saturating_add(delay_ms),
                        interval_ms: None,
                        refed: true,
                    });
                    Some(id)
                } else {
                    None
                };
                rt.async_waiters.push(crate::runtime::AsyncWaiter {
                    buffer: ta.buffer,
                    byte_offset: ta.byte_offset + idx * ta.kind.elem_size(),
                    resolve_fn,
                    timer_id,
                });
                rt.define_own_data_property(
                    res_ref,
                    sym_async,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                rt.define_own_data_property(
                    res_ref,
                    sym_value,
                    promise_val,
                    PropertyAttrs::DATA_DEFAULT,
                );
                Ok(res_obj)
            })();
            rt.shadow.pop_to(saved);
            out
        }
        _ => unreachable!("unexpected NativeFn in call_typed_array_native"),
    }
}

fn validate_waitable_typed_array(
    rt: &mut Runtime,
    v: JsValue,
    require_shared: bool,
) -> JsResult<(GcRef, TypedArrayData)> {
    let Some(r) = v.as_object_ref() else {
        rt.throw_type_error("Atomics argument must be an integer TypedArray");
        return Err(JsThrow);
    };
    let ObjectKind::TypedArray(ta) = rt.heap.get_object(r).kind else {
        rt.throw_type_error("Atomics argument must be an integer TypedArray");
        return Err(JsThrow);
    };
    if !matches!(ta.kind, TypedArrayKind::Int32 | TypedArrayKind::BigInt64) {
        rt.throw_type_error("Atomics wait/notify requires Int32Array or BigInt64Array");
        return Err(JsThrow);
    }
    if require_shared
        && !matches!(
            rt.heap.get_object(ta.buffer).kind,
            ObjectKind::SharedArrayBuffer(_)
        )
    {
        rt.throw_type_error("Atomics wait requires a SharedArrayBuffer-backed TypedArray");
        return Err(JsThrow);
    }
    if buffer_bytes(rt, ta.buffer).is_none() {
        rt.throw_type_error("Cannot perform atomic operation on detached ArrayBuffer");
        return Err(JsThrow);
    }
    Ok((r, ta))
}

fn validate_integer_typed_array(rt: &mut Runtime, v: JsValue) -> JsResult<(GcRef, TypedArrayData)> {
    let Some(r) = v.as_object_ref() else {
        rt.throw_type_error("Atomics argument must be an integer TypedArray");
        return Err(JsThrow);
    };
    let ObjectKind::TypedArray(ta) = rt.heap.get_object(r).kind else {
        rt.throw_type_error("Atomics argument must be an integer TypedArray");
        return Err(JsThrow);
    };
    if matches!(
        ta.kind,
        TypedArrayKind::Uint8Clamped
            | TypedArrayKind::Float16
            | TypedArrayKind::Float32
            | TypedArrayKind::Float64
    ) {
        rt.throw_type_error("Atomics requires an integer TypedArray");
        return Err(JsThrow);
    }
    let Some(live_len) = typed_array_live_len(&rt.heap, ta) else {
        rt.throw_type_error("Cannot perform atomic operation on detached or OOB ArrayBuffer");
        return Err(JsThrow);
    };
    Ok((
        r,
        TypedArrayData {
            length: live_len,
            ..ta
        },
    ))
}

fn validate_atomic_access(
    rt: &mut Runtime,
    ta: &TypedArrayData,
    idx_val: JsValue,
) -> JsResult<usize> {
    let idx = to_index(rt, idx_val)?;
    if idx >= ta.length {
        rt.throw_range_error("Atomics index out of bounds");
        return Err(JsThrow);
    }
    Ok(idx)
}

fn read_atomic_bits(rt: &Runtime, ta: &TypedArrayData, idx: usize) -> Option<u64> {
    let size = ta.kind.elem_size();
    let off = ta.byte_offset + idx * size;
    let data = buffer_bytes(rt, ta.buffer)?;
    if off + size > data.len() {
        return None;
    }
    let slice = &data[off..off + size];
    Some(match size {
        1 => u64::from(slice[0]),
        2 => u64::from(u16::from_le_bytes([slice[0], slice[1]])),
        4 => u64::from(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        8 => u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
        _ => unreachable!(),
    })
}

fn write_atomic_bits(rt: &mut Runtime, ta: &TypedArrayData, idx: usize, val: u64) -> JsResult<()> {
    let size = ta.kind.elem_size();
    let off = ta.byte_offset + idx * size;
    let Some(data) = buffer_bytes_mut(rt, ta.buffer) else {
        rt.throw_type_error("Cannot perform atomic operation on detached ArrayBuffer");
        return Err(JsThrow);
    };
    if off + size > data.len() {
        rt.throw_range_error("Atomics index out of bounds");
        return Err(JsThrow);
    }
    let bytes = val.to_le_bytes();
    data[off..off + size].copy_from_slice(&bytes[..size]);
    Ok(())
}

fn bits_to_atomic_jsval(rt: &mut Runtime, kind: TypedArrayKind, bits: u64) -> JsValue {
    match kind {
        TypedArrayKind::Int8 => JsValue::from_i32(i32::from(bits as i8)),
        TypedArrayKind::Uint8 => JsValue::from_i32(i32::from(bits as u8)),
        TypedArrayKind::Int16 => JsValue::from_i32(i32::from(bits as i16)),
        TypedArrayKind::Uint16 => JsValue::from_i32(i32::from(bits as u16)),
        TypedArrayKind::Int32 => JsValue::from_i32(bits as i32),
        TypedArrayKind::Uint32 => JsValue::from_number(f64::from(bits as u32)),
        TypedArrayKind::BigInt64 => rt.alloc_bigint(JsBigInt::from_i64(bits as i64)),
        TypedArrayKind::BigUint64 => rt.alloc_bigint(JsBigInt::from_u64(bits)),
        _ => unreachable!(),
    }
}

fn jsval_to_atomic_bits(rt: &mut Runtime, kind: TypedArrayKind, v: JsValue) -> JsResult<u64> {
    if kind.is_bigint() {
        let bi = rt.to_bigint(v)?;
        return Ok(match kind {
            TypedArrayKind::BigInt64 => bi.to_i64_wrapping() as u64,
            TypedArrayKind::BigUint64 => bi.to_u64_wrapping(),
            _ => unreachable!(),
        });
    }
    let n = rt.to_number(v)?;
    Ok(match kind {
        TypedArrayKind::Int8 => u64::from((to_int32(n) as i8) as u8),
        TypedArrayKind::Uint8 => u64::from(to_uint32(n) as u8),
        TypedArrayKind::Int16 => u64::from((to_int32(n) as i16) as u16),
        TypedArrayKind::Uint16 => u64::from(to_uint32(n) as u16),
        TypedArrayKind::Int32 => u64::from(to_int32(n) as u32),
        TypedArrayKind::Uint32 => u64::from(to_uint32(n)),
        _ => unreachable!(),
    })
}

fn atomics_read_modify_write(
    rt: &mut Runtime,
    op: NativeFn,
    ta_val: JsValue,
    idx_val: JsValue,
    rhs_val: JsValue,
) -> JsResult<JsValue> {
    let (_, ta) = validate_integer_typed_array(rt, ta_val)?;
    let idx = validate_atomic_access(rt, &ta, idx_val)?;
    let rhs = jsval_to_atomic_bits(rt, ta.kind, rhs_val)?;
    let Some(old) = read_atomic_bits(rt, &ta, idx) else {
        rt.throw_type_error("Cannot perform atomic operation on detached ArrayBuffer");
        return Err(JsThrow);
    };
    let next = match op {
        NativeFn::AtomicsAdd => old.wrapping_add(rhs),
        NativeFn::AtomicsSub => old.wrapping_sub(rhs),
        NativeFn::AtomicsAnd => old & rhs,
        NativeFn::AtomicsOr => old | rhs,
        NativeFn::AtomicsXor => old ^ rhs,
        NativeFn::AtomicsExchange => rhs,
        _ => unreachable!(),
    };
    write_atomic_bits(rt, &ta, idx, next)?;
    Ok(bits_to_atomic_jsval(rt, ta.kind, old))
}

fn atomics_compare_exchange(
    rt: &mut Runtime,
    ta_val: JsValue,
    idx_val: JsValue,
    expected_val: JsValue,
    replacement_val: JsValue,
) -> JsResult<JsValue> {
    let (_, ta) = validate_integer_typed_array(rt, ta_val)?;
    let idx = validate_atomic_access(rt, &ta, idx_val)?;
    let expected = jsval_to_atomic_bits(rt, ta.kind, expected_val)?;
    let replacement = jsval_to_atomic_bits(rt, ta.kind, replacement_val)?;
    let Some(old) = read_atomic_bits(rt, &ta, idx) else {
        rt.throw_type_error("Cannot perform atomic operation on detached ArrayBuffer");
        return Err(JsThrow);
    };
    if old == expected {
        write_atomic_bits(rt, &ta, idx, replacement)?;
    }
    Ok(bits_to_atomic_jsval(rt, ta.kind, old))
}
