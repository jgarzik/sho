//! Full Component Model Canonical ABI value representation, layout, lifting,
//! and lowering across isolated core linear memories.
//!
//! Supports all Canonical ABI types (primitives, UTF-8/UTF-16/Latin1+UTF-16
//! strings, lists, records, tuples, variants, enums, flags, options, results,
//! and `own<T>`/`borrow<T>` resource handles) with bounded recursion and byte
//! caps so untrusted components cannot OOM or stack-overflow the runtime.

use std::collections::BTreeSet;

use crate::host::{CoreVal, guest_mem_read, guest_mem_write, module_call};
use crate::plan::{
    HostResourceKind, PlanDefinedType, PlanFuncType, PlanPrim, PlanType, PlanValType,
    StringEncoding,
};
use crate::resources::{HostResource, ResourceTable};

pub const MAX_FLAT_PARAMS: usize = 16;
pub const MAX_FLAT_ASYNC_PARAMS: usize = 4;
pub const MAX_FLAT_RESULTS: usize = 1;

const MAX_TYPE_DEPTH: usize = 64;
const MAX_LIST_BYTES: usize = 16 * 1024 * 1024;
const MAX_LIST_ELEMS: usize = 1_048_576;

/// Canonical ABI flat core value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlatType {
    I32,
    I64,
    F32,
    F64,
}

impl FlatType {
    fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else if matches!(
            (self, other),
            (Self::I32, Self::F32) | (Self::F32, Self::I32)
        ) {
            Self::I32
        } else {
            Self::I64
        }
    }
}

/// Expected resource identity for Canonical ABI `own<T>` / `borrow<T>` checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceExpectation {
    /// Guest-defined component resource with globally unique runtime type ID
    /// and optional defining component scope (for `borrow<T>` -> `rep` lowering).
    Runtime {
        type_id: u32,
        defining_scope: Option<usize>,
    },
    /// Host-provided WASI resource kind (strictly checked against `HostResourceKind`).
    Host(HostResourceKind),
}

/// Active borrow guard tracked across a cross-component call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BorrowGuard {
    /// `borrow<T>` lowered as `rep` into the defining component (`owner_handle` lent directly).
    DirectRep { owner_handle: u32 },
    /// `borrow<T>` lowered as a fresh borrow handle into a non-defining component.
    BorrowHandle { borrow_handle: u32 },
}

/// Resolved Canonical ABI type (fully expanded without component-scope type
/// indices so cross-component calls can inspect both sides safely).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedType {
    Prim(PlanPrim),
    Record(Vec<ResolvedType>),
    Variant(Vec<Option<ResolvedType>>),
    List(Box<ResolvedType>),
    Tuple(Vec<ResolvedType>),
    Flags(usize),
    Enum(usize),
    Option(Box<ResolvedType>),
    Result {
        ok: Option<Box<ResolvedType>>,
        err: Option<Box<ResolvedType>>,
    },
    /// Owned resource with expected runtime or host type identity.
    Own(ResourceExpectation),
    /// Borrowed resource with expected runtime or host type identity.
    Borrow(ResourceExpectation),
    /// Async future handle (`future<T?>`).
    Future(Option<Box<ResolvedType>>),
    /// Async stream handle (`stream<T?>`).
    Stream(Option<Box<ResolvedType>>),
}

/// Resolved Canonical ABI function signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedFuncType {
    pub is_async: bool,
    pub params: Vec<ResolvedType>,
    pub result: Option<ResolvedType>,
}

/// Intermediate Canonical ABI value marshaled across component boundaries.
#[derive(Clone, Debug, PartialEq)]
pub enum CanonVal {
    Bool(bool),
    S8(i8),
    U8(u8),
    S16(i16),
    U16(u16),
    S32(i32),
    U32(u32),
    S64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Char(char),
    String(String),
    ErrorContext(u32),
    Record(Vec<CanonVal>),
    Variant(u32, Option<Box<CanonVal>>),
    List(Vec<CanonVal>),
    /// Fast bulk-byte representation for `list<u8>` avoiding per-byte enum boxing.
    Bytes(Vec<u8>),
    Tuple(Vec<CanonVal>),
    Flags(Vec<u32>),
    Enum(u32),
    Option(Option<Box<CanonVal>>),
    Result(Result<Option<Box<CanonVal>>, Option<Box<CanonVal>>>),
    Own(u32),
    Borrow(u32),
    Future(u32),
    Stream(u32),
}

/// Resolves a scope-local [`PlanValType`] into a self-contained [`ResolvedType`].
pub fn resolve_val_type(
    vt: PlanValType,
    types: &[PlanType],
    depth: usize,
) -> Result<ResolvedType, String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI type nesting depth exceeded".to_owned());
    }
    match vt {
        PlanValType::Primitive(p) => Ok(ResolvedType::Prim(p)),
        PlanValType::Defined(idx) => {
            let ty = types
                .get(idx as usize)
                .ok_or_else(|| format!("invalid canonical type index {idx}"))?;
            match ty {
                PlanType::ResolvedDefined(rt) => Ok(rt.clone()),
                PlanType::Defined(dt) => match dt {
                    PlanDefinedType::Primitive(p) => Ok(ResolvedType::Prim(*p)),
                    PlanDefinedType::Record(fields) => {
                        let mut out = Vec::with_capacity(fields.len());
                        for (_, fvt) in fields {
                            out.push(resolve_val_type(*fvt, types, depth + 1)?);
                        }
                        Ok(ResolvedType::Record(out))
                    }
                    PlanDefinedType::Variant(cases) => {
                        let mut out = Vec::with_capacity(cases.len());
                        for (_, opt) in cases {
                            out.push(match opt {
                                None => None,
                                Some(cvt) => Some(resolve_val_type(*cvt, types, depth + 1)?),
                            });
                        }
                        Ok(ResolvedType::Variant(out))
                    }
                    PlanDefinedType::List(elem) => Ok(ResolvedType::List(Box::new(
                        resolve_val_type(*elem, types, depth + 1)?,
                    ))),
                    PlanDefinedType::Tuple(elems) => {
                        let mut out = Vec::with_capacity(elems.len());
                        for evt in elems {
                            out.push(resolve_val_type(*evt, types, depth + 1)?);
                        }
                        Ok(ResolvedType::Tuple(out))
                    }
                    PlanDefinedType::Flags(names) => Ok(ResolvedType::Flags(names.len())),
                    PlanDefinedType::Enum(names) => Ok(ResolvedType::Enum(names.len())),
                    PlanDefinedType::Option(inner) => Ok(ResolvedType::Option(Box::new(
                        resolve_val_type(*inner, types, depth + 1)?,
                    ))),
                    PlanDefinedType::Result { ok, err } => Ok(ResolvedType::Result {
                        ok: match ok {
                            None => None,
                            Some(t) => Some(Box::new(resolve_val_type(*t, types, depth + 1)?)),
                        },
                        err: match err {
                            None => None,
                            Some(t) => Some(Box::new(resolve_val_type(*t, types, depth + 1)?)),
                        },
                    }),
                    PlanDefinedType::Own(r_idx) => {
                        let exp = match types.get(*r_idx as usize) {
                            Some(PlanType::RuntimeResource {
                                type_id,
                                defining_scope,
                                ..
                            }) => ResourceExpectation::Runtime {
                                type_id: *type_id,
                                defining_scope: *defining_scope,
                            },
                            Some(PlanType::HostResource(kind)) => ResourceExpectation::Host(*kind),
                            _ => {
                                return Err(format!(
                                    "own<T> type index {r_idx} is not a resource type"
                                ));
                            }
                        };
                        Ok(ResolvedType::Own(exp))
                    }
                    PlanDefinedType::Borrow(r_idx) => {
                        let exp = match types.get(*r_idx as usize) {
                            Some(PlanType::RuntimeResource {
                                type_id,
                                defining_scope,
                                ..
                            }) => ResourceExpectation::Runtime {
                                type_id: *type_id,
                                defining_scope: *defining_scope,
                            },
                            Some(PlanType::HostResource(kind)) => ResourceExpectation::Host(*kind),
                            _ => {
                                return Err(format!(
                                    "borrow<T> type index {r_idx} is not a resource type"
                                ));
                            }
                        };
                        Ok(ResolvedType::Borrow(exp))
                    }
                    PlanDefinedType::Future(inner) => Ok(ResolvedType::Future(match inner {
                        None => None,
                        Some(t) => Some(Box::new(resolve_val_type(*t, types, depth + 1)?)),
                    })),
                    PlanDefinedType::Stream(inner) => Ok(ResolvedType::Stream(match inner {
                        None => None,
                        Some(t) => Some(Box::new(resolve_val_type(*t, types, depth + 1)?)),
                    })),
                },
                _ => Err(format!("type index {idx} is not a value type")),
            }
        }
    }
}

pub fn resolve_func_type(
    ft: &PlanFuncType,
    types: &[PlanType],
) -> Result<ResolvedFuncType, String> {
    let mut params = Vec::with_capacity(ft.params.len());
    for (_, vt) in &ft.params {
        params.push(resolve_val_type(*vt, types, 0)?);
    }
    let result = match ft.result {
        None => None,
        Some(vt) => Some(resolve_val_type(vt, types, 0)?),
    };
    Ok(ResolvedFuncType {
        is_async: ft.is_async,
        params,
        result,
    })
}

#[inline]
pub fn align_to(offset: u32, align: u32) -> Result<u32, String> {
    let align = align.max(1);
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(align - rem)
            .ok_or_else(|| "canonical ABI layout overflow".to_owned())
    }
}

#[inline]
pub fn discriminant_size(num_cases: usize) -> u32 {
    if num_cases <= 256 {
        1
    } else if num_cases <= 65_536 {
        2
    } else {
        4
    }
}

#[inline]
pub fn flags_word_count(num_flags: usize) -> usize {
    num_flags.div_ceil(32)
}

/// Returns `(byte_size, byte_align)` for `ty` in Canonical ABI linear memory.
pub fn size_align(ty: &ResolvedType) -> Result<(u32, u32), String> {
    match ty {
        ResolvedType::Prim(p) => Ok(match p {
            PlanPrim::Bool | PlanPrim::S8 | PlanPrim::U8 => (1, 1),
            PlanPrim::S16 | PlanPrim::U16 => (2, 2),
            PlanPrim::S32
            | PlanPrim::U32
            | PlanPrim::F32
            | PlanPrim::Char
            | PlanPrim::ErrorContext => (4, 4),
            PlanPrim::S64 | PlanPrim::U64 | PlanPrim::F64 => (8, 8),
            PlanPrim::String => (8, 4),
        }),
        ResolvedType::List(_) => Ok((8, 4)),
        ResolvedType::Own(_)
        | ResolvedType::Borrow(_)
        | ResolvedType::Future(_)
        | ResolvedType::Stream(_) => Ok((4, 4)),
        ResolvedType::Enum(n) => {
            let s = discriminant_size(*n);
            Ok((s, s))
        }
        ResolvedType::Flags(n) => {
            let (s, a) = match *n {
                0 => (0, 1),
                1..=8 => (1, 1),
                9..=16 => (2, 2),
                17..=32 => (4, 4),
                _ => ((flags_word_count(*n) as u32) * 4, 4),
            };
            Ok((s, a))
        }
        ResolvedType::Record(fields) | ResolvedType::Tuple(fields) => {
            let mut offset = 0u32;
            let mut max_align = 1u32;
            for f in fields {
                let (fs, fa) = size_align(f)?;
                max_align = max_align.max(fa);
                offset = align_to(offset, fa)?;
                offset = offset
                    .checked_add(fs)
                    .ok_or_else(|| "canonical ABI record overflow".to_owned())?;
            }
            Ok((align_to(offset, max_align)?, max_align))
        }
        ResolvedType::Option(inner) => variant_size_align(&[None, Some(inner.as_ref())]),
        ResolvedType::Result { ok, err } => variant_size_align(&[ok.as_deref(), err.as_deref()]),
        ResolvedType::Variant(cases) => {
            let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
            variant_size_align(&refs)
        }
    }
}

fn variant_size_align(cases: &[Option<&ResolvedType>]) -> Result<(u32, u32), String> {
    let disc = discriminant_size(cases.len());
    let mut max_payload_align = 1u32;
    let mut max_payload_size = 0u32;
    for payload in cases.iter().flatten() {
        let (ps, pa) = size_align(payload)?;
        max_payload_align = max_payload_align.max(pa);
        max_payload_size = max_payload_size.max(ps);
    }
    let align = disc.max(max_payload_align);
    let payload_off = align_to(disc, max_payload_align)?;
    let total = payload_off
        .checked_add(max_payload_size)
        .ok_or_else(|| "canonical ABI variant overflow".to_owned())?;
    Ok((align_to(total, align)?, align))
}

fn variant_payload_offset(cases: &[Option<&ResolvedType>]) -> Result<u32, String> {
    let disc = discriminant_size(cases.len());
    let mut max_payload_align = 1u32;
    for payload in cases.iter().flatten() {
        let (_, pa) = size_align(payload)?;
        max_payload_align = max_payload_align.max(pa);
    }
    align_to(disc, max_payload_align)
}

/// Flattens `ty` into its Canonical ABI flat core value types.
pub fn flatten_type(ty: &ResolvedType) -> Vec<FlatType> {
    match ty {
        ResolvedType::Prim(p) => match p {
            PlanPrim::Bool
            | PlanPrim::S8
            | PlanPrim::U8
            | PlanPrim::S16
            | PlanPrim::U16
            | PlanPrim::S32
            | PlanPrim::U32
            | PlanPrim::Char
            | PlanPrim::ErrorContext => vec![FlatType::I32],
            PlanPrim::S64 | PlanPrim::U64 => vec![FlatType::I64],
            PlanPrim::F32 => vec![FlatType::F32],
            PlanPrim::F64 => vec![FlatType::F64],
            PlanPrim::String => vec![FlatType::I32, FlatType::I32],
        },
        ResolvedType::List(_) => vec![FlatType::I32, FlatType::I32],
        ResolvedType::Own(_)
        | ResolvedType::Borrow(_)
        | ResolvedType::Future(_)
        | ResolvedType::Stream(_)
        | ResolvedType::Enum(_) => {
            vec![FlatType::I32]
        }
        ResolvedType::Flags(n) => vec![FlatType::I32; flags_word_count(*n)],
        ResolvedType::Record(fields) | ResolvedType::Tuple(fields) => {
            let mut out = Vec::new();
            for f in fields {
                out.extend(flatten_type(f));
            }
            out
        }
        ResolvedType::Option(inner) => flatten_variant(&[None, Some(inner.as_ref())]),
        ResolvedType::Result { ok, err } => flatten_variant(&[ok.as_deref(), err.as_deref()]),
        ResolvedType::Variant(cases) => {
            let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
            flatten_variant(&refs)
        }
    }
}

fn flatten_variant(cases: &[Option<&ResolvedType>]) -> Vec<FlatType> {
    let mut joined: Vec<FlatType> = Vec::new();
    for payload in cases.iter().flatten() {
        let flat = flatten_type(payload);
        for (i, ft) in flat.into_iter().enumerate() {
            if i < joined.len() {
                joined[i] = joined[i].join(ft);
            } else {
                joined.push(ft);
            }
        }
    }
    let mut out = Vec::with_capacity(1 + joined.len());
    out.push(FlatType::I32);
    out.extend(joined);
    out
}

pub fn flatten_params(params: &[ResolvedType]) -> Vec<FlatType> {
    let mut out = Vec::new();
    for p in params {
        out.extend(flatten_type(p));
    }
    out
}

// ---------------------------------------------------------------------------
// Core memory allocation and string codecs
// ---------------------------------------------------------------------------

pub fn cabi_alloc(realloc_slot: Option<u32>, align: u32, size: u32) -> Result<u32, String> {
    let align = align.max(1);
    if size == 0 {
        return Ok(align);
    }
    let slot = realloc_slot.ok_or_else(|| "missing cabi_realloc in canonical ABI".to_owned())?;
    let vals = module_call(
        slot,
        &[
            CoreVal::I32(0),
            CoreVal::I32(0),
            CoreVal::I32(align as i32),
            CoreVal::I32(size as i32),
        ],
    )
    .map_err(|cqe| format!("cabi_realloc trapped ({})", cqe.status))?;
    let ptr = vals.first().map_or(0u32, |v| v.as_i32() as u32);
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return Err("cabi_realloc returned null or misaligned pointer".to_owned());
    }
    Ok(ptr)
}

pub fn write_cabi_bytes(
    mem_id: u32,
    realloc_slot: Option<u32>,
    bytes: &[u8],
) -> Result<(u32, u32), String> {
    let len = bytes.len() as u32;
    let ptr = cabi_alloc(realloc_slot, 1, len)?;
    if !bytes.is_empty() && !guest_mem_write(mem_id, ptr, bytes) {
        return Err("guest memory write fault in canonical ABI".to_owned());
    }
    Ok((ptr, len))
}

pub fn write_cabi_string(
    mem_id: u32,
    realloc_slot: Option<u32>,
    encoding: StringEncoding,
    s: &str,
) -> Result<(u32, u32), String> {
    match encoding {
        StringEncoding::Utf8 => write_cabi_bytes(mem_id, realloc_slot, s.as_bytes()),
        StringEncoding::Utf16 => {
            let units: Vec<u16> = s.encode_utf16().collect();
            let byte_len =
                u32::try_from(units.len().checked_mul(2).ok_or("UTF-16 string overflow")?)
                    .map_err(|_| "UTF-16 string overflow".to_owned())?;
            let ptr = cabi_alloc(realloc_slot, 2, byte_len)?;
            let mut raw = Vec::with_capacity(byte_len as usize);
            for u in &units {
                raw.extend_from_slice(&u.to_le_bytes());
            }
            if !raw.is_empty() && !guest_mem_write(mem_id, ptr, &raw) {
                return Err("guest memory write fault in UTF-16 string".to_owned());
            }
            Ok((ptr, units.len() as u32))
        }
        StringEncoding::Latin1Utf16 => {
            if s.chars().all(|c| (c as u32) <= 0xFF) {
                let latin1: Vec<u8> = s.chars().map(|c| c as u8).collect();
                write_cabi_bytes(mem_id, realloc_slot, &latin1)
            } else {
                let units: Vec<u16> = s.encode_utf16().collect();
                if units.len() > 0x7FFF_FFFF {
                    return Err("latin1+utf16 string exceeds maximum length".to_owned());
                }
                let byte_len = (units.len() * 2) as u32;
                let ptr = cabi_alloc(realloc_slot, 2, byte_len)?;
                let mut raw = Vec::with_capacity(byte_len as usize);
                for u in &units {
                    raw.extend_from_slice(&u.to_le_bytes());
                }
                if !raw.is_empty() && !guest_mem_write(mem_id, ptr, &raw) {
                    return Err("guest memory write fault in latin1+utf16 string".to_owned());
                }
                Ok((ptr, (units.len() as u32) | 0x8000_0000))
            }
        }
    }
}

pub fn read_cabi_string(
    mem_id: u32,
    encoding: StringEncoding,
    ptr: u32,
    tagged_len: u32,
) -> Result<String, String> {
    let mut unlimited = MAX_LIST_BYTES;
    read_cabi_string_budgeted(mem_id, encoding, ptr, tagged_len, &mut unlimited)
}

pub fn read_cabi_string_budgeted(
    mem_id: u32,
    encoding: StringEncoding,
    ptr: u32,
    tagged_len: u32,
    budget: &mut usize,
) -> Result<String, String> {
    match encoding {
        StringEncoding::Utf8 => {
            let len = tagged_len as usize;
            if len > MAX_LIST_BYTES {
                return Err("UTF-8 string exceeds 16 MiB limit".to_owned());
            }
            charge_lift_budget(budget, len.max(1))?;
            let mut buf = vec![0u8; len];
            if len > 0 && !guest_mem_read(mem_id, ptr, &mut buf) {
                return Err("guest memory read fault in UTF-8 string".to_owned());
            }
            String::from_utf8(buf).map_err(|_| "invalid UTF-8 in canonical string".to_owned())
        }
        StringEncoding::Utf16 => read_utf16_string(mem_id, ptr, tagged_len as usize, budget),
        StringEncoding::Latin1Utf16 => {
            let is_utf16 = (tagged_len & 0x8000_0000) != 0;
            let len = (tagged_len & 0x7FFF_FFFF) as usize;
            if is_utf16 {
                read_utf16_string(mem_id, ptr, len, budget)
            } else {
                if len > MAX_LIST_BYTES {
                    return Err("Latin1 string exceeds 16 MiB limit".to_owned());
                }
                charge_lift_budget(budget, len.max(1))?;
                let mut buf = vec![0u8; len];
                if len > 0 && !guest_mem_read(mem_id, ptr, &mut buf) {
                    return Err("guest memory read fault in Latin1 string".to_owned());
                }
                Ok(buf.into_iter().map(char::from).collect())
            }
        }
    }
}

fn read_utf16_string(
    mem_id: u32,
    ptr: u32,
    code_units: usize,
    budget: &mut usize,
) -> Result<String, String> {
    let byte_len = code_units
        .checked_mul(2)
        .ok_or_else(|| "UTF-16 byte length overflow".to_owned())?;
    if byte_len > MAX_LIST_BYTES {
        return Err("UTF-16 string exceeds 16 MiB limit".to_owned());
    }
    if code_units > 0 && !ptr.is_multiple_of(2) {
        return Err("misaligned UTF-16 string pointer".to_owned());
    }
    charge_lift_budget(budget, byte_len.max(1))?;
    let mut raw = vec![0u8; byte_len];
    if byte_len > 0 && !guest_mem_read(mem_id, ptr, &mut raw) {
        return Err("guest memory read fault in UTF-16 string".to_owned());
    }
    let units: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    String::from_utf16(&units).map_err(|_| "invalid UTF-16 in canonical string".to_owned())
}

// ---------------------------------------------------------------------------
// Lifting (core memory / flat core args -> CanonVal)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct LiftCtx {
    pub mem_id: Option<u32>,
    pub encoding: StringEncoding,
}

impl LiftCtx {
    fn require_mem(&self) -> Result<u32, String> {
        self.mem_id
            .ok_or_else(|| "missing canonical memory for lift".to_owned())
    }
}

fn charge_lift_budget(budget: &mut usize, bytes: usize) -> Result<(), String> {
    if bytes > *budget {
        return Err("canonical ABI cumulative lift byte budget exceeded".to_owned());
    }
    *budget -= bytes;
    Ok(())
}

pub fn lift_value_from_mem(
    ctx: LiftCtx,
    ty: &ResolvedType,
    ptr: u32,
    depth: usize,
    budget: &mut usize,
) -> Result<CanonVal, String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI lift depth exceeded".to_owned());
    }
    let m = ctx.require_mem()?;
    match ty {
        ResolvedType::Prim(p) => match p {
            PlanPrim::Bool => {
                let mut b = [0u8; 1];
                if !guest_mem_read(m, ptr, &mut b) {
                    return Err("guest memory read fault".to_owned());
                }
                Ok(CanonVal::Bool(b[0] != 0))
            }
            PlanPrim::S8 => {
                let mut b = [0u8; 1];
                if !guest_mem_read(m, ptr, &mut b) {
                    return Err("guest memory read fault".to_owned());
                }
                Ok(CanonVal::S8(b[0] as i8))
            }
            PlanPrim::U8 => {
                let mut b = [0u8; 1];
                if !guest_mem_read(m, ptr, &mut b) {
                    return Err("guest memory read fault".to_owned());
                }
                Ok(CanonVal::U8(b[0]))
            }
            PlanPrim::S16 => Ok(CanonVal::S16(read_u16_mem(m, ptr)? as i16)),
            PlanPrim::U16 => Ok(CanonVal::U16(read_u16_mem(m, ptr)?)),
            PlanPrim::S32 => Ok(CanonVal::S32(read_u32_mem(m, ptr)? as i32)),
            PlanPrim::U32 => Ok(CanonVal::U32(read_u32_mem(m, ptr)?)),
            PlanPrim::S64 => Ok(CanonVal::S64(read_u64_mem(m, ptr)? as i64)),
            PlanPrim::U64 => Ok(CanonVal::U64(read_u64_mem(m, ptr)?)),
            PlanPrim::F32 => Ok(CanonVal::F32(f32::from_bits(read_u32_mem(m, ptr)?))),
            PlanPrim::F64 => Ok(CanonVal::F64(f64::from_bits(read_u64_mem(m, ptr)?))),
            PlanPrim::Char => {
                let code = read_u32_mem(m, ptr)?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| format!("invalid Unicode scalar char 0x{code:x}"))?;
                Ok(CanonVal::Char(ch))
            }
            PlanPrim::String => {
                let sp = read_u32_mem(m, ptr)?;
                let sl = read_u32_mem(m, ptr.checked_add(4).ok_or("ptr overflow")?)?;
                let s = read_cabi_string_budgeted(m, ctx.encoding, sp, sl, budget)?;
                Ok(CanonVal::String(s))
            }
            PlanPrim::ErrorContext => Ok(CanonVal::ErrorContext(read_u32_mem(m, ptr)?)),
        },
        ResolvedType::Own(_) => Ok(CanonVal::Own(read_u32_mem(m, ptr)?)),
        ResolvedType::Borrow(_) => Ok(CanonVal::Borrow(read_u32_mem(m, ptr)?)),
        ResolvedType::Future(_) => Ok(CanonVal::Future(read_u32_mem(m, ptr)?)),
        ResolvedType::Stream(_) => Ok(CanonVal::Stream(read_u32_mem(m, ptr)?)),
        ResolvedType::Enum(n) => {
            let d = read_disc_mem(m, ptr, *n)?;
            if (d as usize) >= *n {
                return Err(format!("enum discriminant {d} out of range ({n})"));
            }
            Ok(CanonVal::Enum(d))
        }
        ResolvedType::Flags(n) => {
            let words = match *n {
                0 => Vec::new(),
                1..=8 => {
                    let mut b = [0u8; 1];
                    if !guest_mem_read(m, ptr, &mut b) {
                        return Err("guest memory read fault".to_owned());
                    }
                    vec![u32::from(b[0])]
                }
                9..=16 => vec![u32::from(read_u16_mem(m, ptr)?)],
                _ => {
                    let wc = flags_word_count(*n);
                    let mut out = Vec::with_capacity(wc);
                    for i in 0..wc {
                        let off = ptr
                            .checked_add((i * 4) as u32)
                            .ok_or("flags pointer overflow")?;
                        out.push(read_u32_mem(m, off)?);
                    }
                    out
                }
            };
            Ok(CanonVal::Flags(words))
        }
        ResolvedType::Record(fields) => {
            let vals = lift_fields_from_mem(ctx, fields, ptr, depth + 1, budget)?;
            Ok(CanonVal::Record(vals))
        }
        ResolvedType::Tuple(elems) => {
            let vals = lift_fields_from_mem(ctx, elems, ptr, depth + 1, budget)?;
            Ok(CanonVal::Tuple(vals))
        }
        ResolvedType::List(elem) => {
            let lp = read_u32_mem(m, ptr)?;
            let ll = read_u32_mem(m, ptr.checked_add(4).ok_or("ptr overflow")?)? as usize;
            lift_list_from_mem(ctx, elem, lp, ll, depth + 1, budget)
        }
        ResolvedType::Option(inner) => {
            let disc = read_disc_mem(m, ptr, 2)?;
            match disc {
                0 => Ok(CanonVal::Option(None)),
                1 => {
                    let poff = variant_payload_offset(&[None, Some(inner.as_ref())])?;
                    let v = lift_value_from_mem(
                        ctx,
                        inner,
                        ptr.checked_add(poff).ok_or("option ptr overflow")?,
                        depth + 1,
                        budget,
                    )?;
                    Ok(CanonVal::Option(Some(Box::new(v))))
                }
                other => Err(format!("invalid option discriminant {other}")),
            }
        }
        ResolvedType::Result { ok, err } => {
            let disc = read_disc_mem(m, ptr, 2)?;
            let poff = variant_payload_offset(&[ok.as_deref(), err.as_deref()])?;
            let paddr = ptr.checked_add(poff).ok_or("result ptr overflow")?;
            match disc {
                0 => {
                    let v = match ok {
                        None => None,
                        Some(t) => Some(Box::new(lift_value_from_mem(
                            ctx,
                            t,
                            paddr,
                            depth + 1,
                            budget,
                        )?)),
                    };
                    Ok(CanonVal::Result(Ok(v)))
                }
                1 => {
                    let v = match err {
                        None => None,
                        Some(t) => Some(Box::new(lift_value_from_mem(
                            ctx,
                            t,
                            paddr,
                            depth + 1,
                            budget,
                        )?)),
                    };
                    Ok(CanonVal::Result(Err(v)))
                }
                other => Err(format!("invalid result discriminant {other}")),
            }
        }
        ResolvedType::Variant(cases) => {
            let disc = read_disc_mem(m, ptr, cases.len())?;
            let Some(case_ty) = cases.get(disc as usize) else {
                return Err(format!(
                    "variant discriminant {disc} out of range ({})",
                    cases.len()
                ));
            };
            let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
            let poff = variant_payload_offset(&refs)?;
            let paddr = ptr.checked_add(poff).ok_or("variant ptr overflow")?;
            let payload = match case_ty {
                None => None,
                Some(t) => Some(Box::new(lift_value_from_mem(
                    ctx,
                    t,
                    paddr,
                    depth + 1,
                    budget,
                )?)),
            };
            Ok(CanonVal::Variant(disc, payload))
        }
    }
}

fn lift_fields_from_mem(
    ctx: LiftCtx,
    fields: &[ResolvedType],
    base_ptr: u32,
    depth: usize,
    budget: &mut usize,
) -> Result<Vec<CanonVal>, String> {
    let mut off = 0u32;
    let mut out = Vec::with_capacity(fields.len());
    for f in fields {
        let (fs, fa) = size_align(f)?;
        off = align_to(off, fa)?;
        let addr = base_ptr.checked_add(off).ok_or("field ptr overflow")?;
        out.push(lift_value_from_mem(ctx, f, addr, depth, budget)?);
        off = off.checked_add(fs).ok_or("field offset overflow")?;
    }
    Ok(out)
}

fn lift_list_from_mem(
    ctx: LiftCtx,
    elem: &ResolvedType,
    ptr: u32,
    len: usize,
    depth: usize,
    budget: &mut usize,
) -> Result<CanonVal, String> {
    let (es, ea) = size_align(elem)?;
    if es == 0 && len > MAX_LIST_ELEMS {
        return Err("canonical list element count limit exceeded".to_owned());
    }
    let total_bytes = (len as u64).saturating_mul(u64::from(es.max(1)));
    if total_bytes > MAX_LIST_BYTES as u64 {
        return Err("canonical list byte size limit exceeded".to_owned());
    }
    charge_lift_budget(budget, total_bytes as usize)?;
    if len > 0 && !ptr.is_multiple_of(ea) {
        return Err("misaligned list pointer".to_owned());
    }
    // Fast path for `list<u8>`.
    if matches!(elem, ResolvedType::Prim(PlanPrim::U8)) {
        let m = ctx.require_mem()?;
        let mut raw = vec![0u8; len];
        if len > 0 && !guest_mem_read(m, ptr, &mut raw) {
            return Err("guest memory read fault in list<u8>".to_owned());
        }
        return Ok(CanonVal::List(raw.into_iter().map(CanonVal::U8).collect()));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let addr = ptr
            .checked_add((i as u32).checked_mul(es).ok_or("list offset overflow")?)
            .ok_or("list ptr overflow")?;
        out.push(lift_value_from_mem(ctx, elem, addr, depth, budget)?);
    }
    Ok(CanonVal::List(out))
}

fn read_u16_mem(m: u32, ptr: u32) -> Result<u16, String> {
    let mut b = [0u8; 2];
    if !guest_mem_read(m, ptr, &mut b) {
        return Err("guest memory read fault".to_owned());
    }
    Ok(u16::from_le_bytes(b))
}

fn read_u32_mem(m: u32, ptr: u32) -> Result<u32, String> {
    let mut b = [0u8; 4];
    if !guest_mem_read(m, ptr, &mut b) {
        return Err("guest memory read fault".to_owned());
    }
    Ok(u32::from_le_bytes(b))
}

fn read_u64_mem(m: u32, ptr: u32) -> Result<u64, String> {
    let mut b = [0u8; 8];
    if !guest_mem_read(m, ptr, &mut b) {
        return Err("guest memory read fault".to_owned());
    }
    Ok(u64::from_le_bytes(b))
}

fn read_disc_mem(m: u32, ptr: u32, num_cases: usize) -> Result<u32, String> {
    match discriminant_size(num_cases) {
        1 => {
            let mut b = [0u8; 1];
            if !guest_mem_read(m, ptr, &mut b) {
                return Err("guest memory read fault".to_owned());
            }
            Ok(u32::from(b[0]))
        }
        2 => Ok(u32::from(read_u16_mem(m, ptr)?)),
        _ => read_u32_mem(m, ptr),
    }
}

/// Lifts a value from a flat core slice cursor.
pub fn lift_value_flat(
    ctx: LiftCtx,
    ty: &ResolvedType,
    flat: &[CoreVal],
    pos: &mut usize,
    depth: usize,
    budget: &mut usize,
) -> Result<CanonVal, String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI flat lift depth exceeded".to_owned());
    }
    let next = |pos: &mut usize| -> Result<CoreVal, String> {
        let &v = flat
            .get(*pos)
            .ok_or_else(|| "insufficient flat canonical arguments".to_owned())?;
        *pos += 1;
        Ok(v)
    };
    match ty {
        ResolvedType::Prim(p) => match p {
            PlanPrim::Bool => Ok(CanonVal::Bool(next(pos)?.as_i32() != 0)),
            PlanPrim::S8 => Ok(CanonVal::S8(next(pos)?.as_i32() as i8)),
            PlanPrim::U8 => Ok(CanonVal::U8(next(pos)?.as_i32() as u8)),
            PlanPrim::S16 => Ok(CanonVal::S16(next(pos)?.as_i32() as i16)),
            PlanPrim::U16 => Ok(CanonVal::U16(next(pos)?.as_i32() as u16)),
            PlanPrim::S32 => Ok(CanonVal::S32(next(pos)?.as_i32())),
            PlanPrim::U32 => Ok(CanonVal::U32(next(pos)?.as_i32() as u32)),
            PlanPrim::S64 => Ok(CanonVal::S64(next(pos)?.as_i64())),
            PlanPrim::U64 => Ok(CanonVal::U64(next(pos)?.as_i64() as u64)),
            PlanPrim::F32 => Ok(CanonVal::F32(match next(pos)? {
                CoreVal::F32(f) => f,
                CoreVal::I32(i) => f32::from_bits(i as u32),
                CoreVal::I64(i) => f32::from_bits(i as u32),
                CoreVal::F64(f) => f32::from_bits(f.to_bits() as u32),
            })),
            PlanPrim::F64 => Ok(CanonVal::F64(match next(pos)? {
                CoreVal::F64(f) => f,
                CoreVal::I64(i) => f64::from_bits(i as u64),
                _ => return Err("mismatched flat f64 canonical value".to_owned()),
            })),
            PlanPrim::Char => {
                let code = next(pos)?.as_i32() as u32;
                let ch = char::from_u32(code)
                    .ok_or_else(|| format!("invalid Unicode scalar char 0x{code:x}"))?;
                Ok(CanonVal::Char(ch))
            }
            PlanPrim::String => {
                let m = ctx.require_mem()?;
                let sp = next(pos)?.as_i32() as u32;
                let sl = next(pos)?.as_i32() as u32;
                let s = read_cabi_string_budgeted(m, ctx.encoding, sp, sl, budget)?;
                Ok(CanonVal::String(s))
            }
            PlanPrim::ErrorContext => Ok(CanonVal::ErrorContext(next(pos)?.as_i32() as u32)),
        },
        ResolvedType::Own(_) => Ok(CanonVal::Own(next(pos)?.as_i32() as u32)),
        ResolvedType::Borrow(_) => Ok(CanonVal::Borrow(next(pos)?.as_i32() as u32)),
        ResolvedType::Future(_) => Ok(CanonVal::Future(next(pos)?.as_i32() as u32)),
        ResolvedType::Stream(_) => Ok(CanonVal::Stream(next(pos)?.as_i32() as u32)),
        ResolvedType::Enum(n) => {
            let d = next(pos)?.as_i32() as u32;
            if (d as usize) >= *n {
                return Err(format!("enum discriminant {d} out of range ({n})"));
            }
            Ok(CanonVal::Enum(d))
        }
        ResolvedType::Flags(n) => {
            let wc = flags_word_count(*n);
            let mut words = Vec::with_capacity(wc);
            for _ in 0..wc {
                words.push(next(pos)?.as_i32() as u32);
            }
            Ok(CanonVal::Flags(words))
        }
        ResolvedType::Record(fields) => {
            let mut out = Vec::with_capacity(fields.len());
            for f in fields {
                out.push(lift_value_flat(ctx, f, flat, pos, depth + 1, budget)?);
            }
            Ok(CanonVal::Record(out))
        }
        ResolvedType::Tuple(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                out.push(lift_value_flat(ctx, e, flat, pos, depth + 1, budget)?);
            }
            Ok(CanonVal::Tuple(out))
        }
        ResolvedType::List(elem) => {
            let lp = next(pos)?.as_i32() as u32;
            let ll = next(pos)?.as_i32() as u32 as usize;
            lift_list_from_mem(ctx, elem, lp, ll, depth + 1, budget)
        }
        ResolvedType::Option(inner) => {
            let total_slots = flatten_variant(&[None, Some(inner.as_ref())]).len();
            let start = *pos;
            let disc = next(pos)?.as_i32() as u32;
            let val = match disc {
                0 => CanonVal::Option(None),
                1 => {
                    let v = lift_value_flat(ctx, inner, flat, pos, depth + 1, budget)?;
                    CanonVal::Option(Some(Box::new(v)))
                }
                other => return Err(format!("invalid option discriminant {other}")),
            };
            *pos = start + total_slots;
            Ok(val)
        }
        ResolvedType::Result { ok, err } => {
            let total_slots = flatten_variant(&[ok.as_deref(), err.as_deref()]).len();
            let start = *pos;
            let disc = next(pos)?.as_i32() as u32;
            let val = match disc {
                0 => {
                    let v = match ok {
                        None => None,
                        Some(t) => Some(Box::new(lift_value_flat(
                            ctx,
                            t,
                            flat,
                            pos,
                            depth + 1,
                            budget,
                        )?)),
                    };
                    CanonVal::Result(Ok(v))
                }
                1 => {
                    let v = match err {
                        None => None,
                        Some(t) => Some(Box::new(lift_value_flat(
                            ctx,
                            t,
                            flat,
                            pos,
                            depth + 1,
                            budget,
                        )?)),
                    };
                    CanonVal::Result(Err(v))
                }
                other => return Err(format!("invalid result discriminant {other}")),
            };
            *pos = start + total_slots;
            Ok(val)
        }
        ResolvedType::Variant(cases) => {
            let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
            let total_slots = flatten_variant(&refs).len();
            let start = *pos;
            let disc = next(pos)?.as_i32() as u32;
            let Some(case_ty) = cases.get(disc as usize) else {
                return Err(format!(
                    "variant discriminant {disc} out of range ({})",
                    cases.len()
                ));
            };
            let payload = match case_ty {
                None => None,
                Some(t) => Some(Box::new(lift_value_flat(
                    ctx,
                    t,
                    flat,
                    pos,
                    depth + 1,
                    budget,
                )?)),
            };
            *pos = start + total_slots;
            Ok(CanonVal::Variant(disc, payload))
        }
    }
}

/// Lifts a function's parameters from caller core arguments (handling both flat
/// params <= 16 and indirect tuple pointer > 16) and also extracts the caller's
/// trailing `retptr` if the result does not fit in `MAX_FLAT_RESULTS`.
pub fn lift_lowered_call_args(
    ctx: LiftCtx,
    sig: &ResolvedFuncType,
    core_args: &[CoreVal],
) -> Result<(Vec<CanonVal>, Option<u32>), String> {
    let flat_params = flatten_params(&sig.params);
    let mut pos = 0usize;
    let mut budget = MAX_LIST_BYTES;
    let vals = if flat_params.len() <= MAX_FLAT_PARAMS {
        let mut out = Vec::with_capacity(sig.params.len());
        for pty in &sig.params {
            out.push(lift_value_flat(
                ctx,
                pty,
                core_args,
                &mut pos,
                0,
                &mut budget,
            )?);
        }
        out
    } else {
        let tuple_ptr = core_args
            .first()
            .ok_or_else(|| "missing indirect params pointer".to_owned())?
            .as_i32() as u32;
        let mut tuple_align = 1u32;
        for pty in &sig.params {
            let (_, a) = size_align(pty)?;
            tuple_align = tuple_align.max(a);
        }
        if !tuple_ptr.is_multiple_of(tuple_align) {
            return Err("misaligned indirect params pointer".to_owned());
        }
        pos = 1;
        lift_fields_from_mem(ctx, &sig.params, tuple_ptr, 0, &mut budget)?
    };
    let needs_retptr = sig
        .result
        .as_ref()
        .is_some_and(|r| flatten_type(r).len() > MAX_FLAT_RESULTS);
    let retptr = if needs_retptr {
        let rp = core_args
            .get(pos)
            .ok_or_else(|| "missing trailing retptr argument".to_owned())?
            .as_i32() as u32;
        Some(rp)
    } else {
        None
    };
    Ok((vals, retptr))
}

/// Lifts arguments from a `canon lower ... async` call (where parameters spill
/// to a single indirect tuple pointer above `MAX_FLAT_ASYNC_PARAMS = 4`, and
/// any non-empty result ALWAYS carries a trailing `retptr`).
pub fn lift_async_lowered_call_args(
    ctx: LiftCtx,
    sig: &ResolvedFuncType,
    core_args: &[CoreVal],
) -> Result<(Vec<CanonVal>, Option<u32>), String> {
    let flat_params = flatten_params(&sig.params);
    let mut pos = 0usize;
    let mut budget = MAX_LIST_BYTES;
    let vals = if flat_params.len() <= MAX_FLAT_ASYNC_PARAMS {
        let mut out = Vec::with_capacity(sig.params.len());
        for pty in &sig.params {
            out.push(lift_value_flat(
                ctx,
                pty,
                core_args,
                &mut pos,
                0,
                &mut budget,
            )?);
        }
        out
    } else {
        let tuple_ptr = core_args
            .first()
            .ok_or_else(|| "missing indirect params pointer".to_owned())?
            .as_i32() as u32;
        let mut tuple_align = 1u32;
        for pty in &sig.params {
            let (_, a) = size_align(pty)?;
            tuple_align = tuple_align.max(a);
        }
        if !tuple_ptr.is_multiple_of(tuple_align) {
            return Err("misaligned indirect params pointer".to_owned());
        }
        pos = 1;
        lift_fields_from_mem(ctx, &sig.params, tuple_ptr, 0, &mut budget)?
    };
    let retptr = if let Some(rty) = sig.result.as_ref() {
        let rp = core_args
            .get(pos)
            .ok_or_else(|| "missing trailing async retptr argument".to_owned())?
            .as_i32() as u32;
        let (_, align) = size_align(rty)?;
        if !rp.is_multiple_of(align) {
            return Err("misaligned async retptr argument".to_owned());
        }
        Some(rp)
    } else {
        None
    };
    Ok((vals, retptr))
}

fn coerce_flat_core_val(v: CoreVal, dst: FlatType) -> CoreVal {
    match (v, dst) {
        (CoreVal::I32(x), FlatType::I32) => CoreVal::I32(x),
        (CoreVal::I32(x), FlatType::I64) => CoreVal::I64(u64::from(x as u32) as i64),
        (CoreVal::F32(x), FlatType::F32) => CoreVal::F32(x),
        (CoreVal::F32(x), FlatType::I32) => CoreVal::I32(x.to_bits() as i32),
        (CoreVal::F32(x), FlatType::I64) => CoreVal::I64(u64::from(x.to_bits()) as i64),
        (CoreVal::I64(x), FlatType::I64) => CoreVal::I64(x),
        (CoreVal::F64(x), FlatType::F64) => CoreVal::F64(x),
        (CoreVal::F64(x), FlatType::I64) => CoreVal::I64(x.to_bits() as i64),
        (other, _) => other,
    }
}

fn zero_core_val(ft: FlatType) -> CoreVal {
    match ft {
        FlatType::I32 => CoreVal::I32(0),
        FlatType::I64 => CoreVal::I64(0),
        FlatType::F32 => CoreVal::F32(0.0),
        FlatType::F64 => CoreVal::F64(0.0),
    }
}

fn read_mem_u8(mem_id: u32, ptr: u32) -> Result<u8, String> {
    let mut b = [0u8; 1];
    if !guest_mem_read(mem_id, ptr, &mut b) {
        return Err("guest memory read fault unpacking async params".to_owned());
    }
    Ok(b[0])
}

fn read_mem_u16(mem_id: u32, ptr: u32) -> Result<u16, String> {
    let mut b = [0u8; 2];
    if !guest_mem_read(mem_id, ptr, &mut b) {
        return Err("guest memory read fault unpacking async params".to_owned());
    }
    Ok(u16::from_le_bytes(b))
}

fn read_mem_u32(mem_id: u32, ptr: u32) -> Result<u32, String> {
    let mut b = [0u8; 4];
    if !guest_mem_read(mem_id, ptr, &mut b) {
        return Err("guest memory read fault unpacking async params".to_owned());
    }
    Ok(u32::from_le_bytes(b))
}

fn read_mem_u64(mem_id: u32, ptr: u32) -> Result<u64, String> {
    let mut b = [0u8; 8];
    if !guest_mem_read(mem_id, ptr, &mut b) {
        return Err("guest memory read fault unpacking async params".to_owned());
    }
    Ok(u64::from_le_bytes(b))
}

fn unpack_val_mem_to_flat(
    mem_id: u32,
    ty: &ResolvedType,
    ptr: u32,
    depth: usize,
    out: &mut Vec<CoreVal>,
) -> Result<(), String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI unpack nesting depth exceeded".to_owned());
    }
    match ty {
        ResolvedType::Prim(p) => match p {
            PlanPrim::Bool => out.push(CoreVal::I32(i32::from(read_mem_u8(mem_id, ptr)? != 0))),
            PlanPrim::U8 => out.push(CoreVal::I32(i32::from(read_mem_u8(mem_id, ptr)?))),
            PlanPrim::S8 => out.push(CoreVal::I32(i32::from(read_mem_u8(mem_id, ptr)? as i8))),
            PlanPrim::U16 => out.push(CoreVal::I32(i32::from(read_mem_u16(mem_id, ptr)?))),
            PlanPrim::S16 => out.push(CoreVal::I32(i32::from(read_mem_u16(mem_id, ptr)? as i16))),
            PlanPrim::U32 | PlanPrim::S32 | PlanPrim::Char | PlanPrim::ErrorContext => {
                out.push(CoreVal::I32(read_mem_u32(mem_id, ptr)? as i32));
            }
            PlanPrim::U64 | PlanPrim::S64 => {
                out.push(CoreVal::I64(read_mem_u64(mem_id, ptr)? as i64));
            }
            PlanPrim::F32 => out.push(CoreVal::F32(f32::from_bits(read_mem_u32(mem_id, ptr)?))),
            PlanPrim::F64 => out.push(CoreVal::F64(f64::from_bits(read_mem_u64(mem_id, ptr)?))),
            PlanPrim::String => {
                let p = read_mem_u32(mem_id, ptr)?;
                let l = read_mem_u32(
                    mem_id,
                    ptr.checked_add(4).ok_or("async param pointer overflow")?,
                )?;
                out.push(CoreVal::I32(p as i32));
                out.push(CoreVal::I32(l as i32));
            }
        },
        ResolvedType::List(_) => {
            let p = read_mem_u32(mem_id, ptr)?;
            let l = read_mem_u32(
                mem_id,
                ptr.checked_add(4).ok_or("async param pointer overflow")?,
            )?;
            out.push(CoreVal::I32(p as i32));
            out.push(CoreVal::I32(l as i32));
        }
        ResolvedType::Own(_)
        | ResolvedType::Borrow(_)
        | ResolvedType::Future(_)
        | ResolvedType::Stream(_) => {
            out.push(CoreVal::I32(read_mem_u32(mem_id, ptr)? as i32));
        }
        ResolvedType::Enum(n) => {
            let tag = if *n <= 256 {
                u32::from(read_mem_u8(mem_id, ptr)?)
            } else if *n <= 65_536 {
                u32::from(read_mem_u16(mem_id, ptr)?)
            } else {
                read_mem_u32(mem_id, ptr)?
            };
            out.push(CoreVal::I32(tag as i32));
        }
        ResolvedType::Flags(n) => {
            if *n == 0 {
                // zero-sized flags
            } else if *n <= 8 {
                out.push(CoreVal::I32(i32::from(read_mem_u8(mem_id, ptr)?)));
            } else if *n <= 16 {
                out.push(CoreVal::I32(i32::from(read_mem_u16(mem_id, ptr)?)));
            } else {
                let words = n.div_ceil(32);
                for w in 0..words {
                    let wp = ptr
                        .checked_add((w as u32) * 4)
                        .ok_or("async param pointer overflow")?;
                    out.push(CoreVal::I32(read_mem_u32(mem_id, wp)? as i32));
                }
            }
        }
        ResolvedType::Record(fields) | ResolvedType::Tuple(fields) => {
            let mut off = 0u32;
            for f in fields {
                let (fsz, falign) = size_align(f)?;
                off = align_to(off, falign)?;
                let fp = ptr.checked_add(off).ok_or("async param pointer overflow")?;
                unpack_val_mem_to_flat(mem_id, f, fp, depth + 1, out)?;
                off = off.checked_add(fsz).ok_or("async param size overflow")?;
            }
        }
        ResolvedType::Option(inner) => {
            let cases = [None, Some((**inner).clone())];
            unpack_variant_mem_to_flat(mem_id, &cases, ptr, depth + 1, out)?;
        }
        ResolvedType::Result { ok, err } => {
            let cases = [ok.as_deref().cloned(), err.as_deref().cloned()];
            unpack_variant_mem_to_flat(mem_id, &cases, ptr, depth + 1, out)?;
        }
        ResolvedType::Variant(cases) => {
            unpack_variant_mem_to_flat(mem_id, cases, ptr, depth + 1, out)?;
        }
    }
    Ok(())
}

fn unpack_variant_mem_to_flat(
    mem_id: u32,
    cases: &[Option<ResolvedType>],
    ptr: u32,
    depth: usize,
    out: &mut Vec<CoreVal>,
) -> Result<(), String> {
    let disc_sz = discriminant_size(cases.len());
    let tag = match disc_sz {
        1 => u32::from(read_mem_u8(mem_id, ptr)?),
        2 => u32::from(read_mem_u16(mem_id, ptr)?),
        _ => read_mem_u32(mem_id, ptr)?,
    };
    if tag as usize >= cases.len() {
        return Err(format!(
            "invalid variant discriminant {tag} in async params"
        ));
    }
    out.push(CoreVal::I32(tag as i32));

    let mut joined: Vec<FlatType> = Vec::new();
    let mut max_payload_align = 1u32;
    for case_ty in cases.iter().flatten() {
        let (_, a) = size_align(case_ty)?;
        max_payload_align = max_payload_align.max(a);
        let cf = flatten_type(case_ty);
        for (i, ft) in cf.into_iter().enumerate() {
            if i < joined.len() {
                joined[i] = joined[i].join(ft);
            } else {
                joined.push(ft);
            }
        }
    }
    if joined.is_empty() {
        return Ok(());
    }
    let payload_off = align_to(disc_sz, max_payload_align)?;
    let mut raw_case = Vec::new();
    if let Some(case_ty) = &cases[tag as usize] {
        let pp = ptr
            .checked_add(payload_off)
            .ok_or("async param pointer overflow")?;
        unpack_val_mem_to_flat(mem_id, case_ty, pp, depth + 1, &mut raw_case)?;
    }
    for (i, dst_ft) in joined.into_iter().enumerate() {
        let v = raw_case.get(i).copied().map_or_else(
            || zero_core_val(dst_ft),
            |cv| coerce_flat_core_val(cv, dst_ft),
        );
        out.push(v);
    }
    Ok(())
}

/// Unpacks indirect `canon lower ... async` parameters (`flat_params > 4`) from
/// linear memory at `params_ptr` into the exact flat `CoreVal` slice expected
/// by host handlers, appending `trailing_retptr` when present.
pub fn unpack_async_indirect_params_to_flat(
    mem_id: Option<u32>,
    params: &[ResolvedType],
    params_ptr: u32,
    trailing_retptr: Option<u32>,
) -> Result<Vec<CoreVal>, String> {
    let mem = mem_id.ok_or_else(|| "indirect async params require memory option".to_owned())?;
    let mut tuple_align = 1u32;
    for pty in params {
        let (_, a) = size_align(pty)?;
        tuple_align = tuple_align.max(a);
    }
    if !params_ptr.is_multiple_of(tuple_align) {
        return Err("misaligned indirect async params pointer".to_owned());
    }
    let mut out = Vec::new();
    let mut off = 0u32;
    for pty in params {
        let (sz, align) = size_align(pty)?;
        off = align_to(off, align)?;
        let fp = params_ptr
            .checked_add(off)
            .ok_or("async params pointer overflow")?;
        unpack_val_mem_to_flat(mem, pty, fp, 0, &mut out)?;
        off = off.checked_add(sz).ok_or("async params size overflow")?;
    }
    if let Some(rp) = trailing_retptr {
        out.push(CoreVal::I32(rp as i32));
    }
    Ok(out)
}

/// Writes a flat single-value host return (`flatten_type(rty).len() <= 1`) into
/// `retptr` for an async-lowered host call (never invokes `realloc`).
pub fn store_flat_result_to_mem(
    mem_id: Option<u32>,
    encoding: StringEncoding,
    result_ty: &ResolvedType,
    flat_vals: &[CoreVal],
    retptr: u32,
) -> Result<(), String> {
    let (_, align) = size_align(result_ty)?;
    if !retptr.is_multiple_of(align) {
        return Err("misaligned async retptr".to_owned());
    }
    let mut pos = 0usize;
    let mut budget = MAX_LIST_BYTES;
    let lctx = LiftCtx { mem_id, encoding };
    let val = lift_value_flat(lctx, result_ty, flat_vals, &mut pos, 0, &mut budget)?;
    let lower_ctx = LowerCtx {
        mem_id,
        realloc_slot: None,
        encoding,
    };
    lower_value_to_mem(lower_ctx, result_ty, &val, retptr, 0)
}

/// Lifts the payload passed to `canon task.return` (which uses flat parameter
/// ABI up to `MAX_FLAT_PARAMS`, falling back to a single indirect pointer).
pub fn lift_task_return_value(
    ctx: LiftCtx,
    result_ty: Option<&ResolvedType>,
    core_args: &[CoreVal],
) -> Result<Option<CanonVal>, String> {
    let Some(rty) = result_ty else {
        return Ok(None);
    };
    let flat = flatten_type(rty);
    let mut budget = MAX_LIST_BYTES;
    if flat.len() <= MAX_FLAT_PARAMS {
        let mut pos = 0usize;
        Ok(Some(lift_value_flat(
            ctx,
            rty,
            core_args,
            &mut pos,
            0,
            &mut budget,
        )?))
    } else {
        let ptr = core_args
            .first()
            .ok_or_else(|| "missing indirect task.return pointer".to_owned())?
            .as_i32() as u32;
        let (_, align) = size_align(rty)?;
        if !ptr.is_multiple_of(align) {
            return Err("misaligned indirect task.return pointer".to_owned());
        }
        Ok(Some(lift_value_from_mem(ctx, rty, ptr, 0, &mut budget)?))
    }
}

/// Lifts a callee's core return values from a `canon lift` export.
pub fn lift_lifted_call_result(
    ctx: LiftCtx,
    result_ty: Option<&ResolvedType>,
    core_rets: &[CoreVal],
) -> Result<Option<CanonVal>, String> {
    let Some(rty) = result_ty else {
        return Ok(None);
    };
    let flat = flatten_type(rty);
    let mut budget = MAX_LIST_BYTES;
    if flat.is_empty() {
        let mut pos = 0usize;
        return Ok(Some(lift_value_flat(
            ctx,
            rty,
            core_rets,
            &mut pos,
            0,
            &mut budget,
        )?));
    }
    if flat.len() <= MAX_FLAT_RESULTS {
        let mut pos = 0usize;
        Ok(Some(lift_value_flat(
            ctx,
            rty,
            core_rets,
            &mut pos,
            0,
            &mut budget,
        )?))
    } else {
        let retptr = core_rets
            .first()
            .ok_or_else(|| "missing lifted return pointer".to_owned())?
            .as_i32() as u32;
        let (_, align) = size_align(rty)?;
        if !retptr.is_multiple_of(align) {
            return Err("misaligned lifted return pointer".to_owned());
        }
        Ok(Some(lift_value_from_mem(ctx, rty, retptr, 0, &mut budget)?))
    }
}

// ---------------------------------------------------------------------------
// Lowering (CanonVal -> core memory / flat core values)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct LowerCtx {
    pub mem_id: Option<u32>,
    pub realloc_slot: Option<u32>,
    pub encoding: StringEncoding,
}

impl LowerCtx {
    fn require_mem(&self) -> Result<u32, String> {
        self.mem_id
            .ok_or_else(|| "missing canonical memory for lower".to_owned())
    }
}

pub fn lower_value_to_mem(
    ctx: LowerCtx,
    ty: &ResolvedType,
    val: &CanonVal,
    ptr: u32,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI lower depth exceeded".to_owned());
    }
    let m = ctx.require_mem()?;
    match (ty, val) {
        (ResolvedType::Prim(PlanPrim::Bool), CanonVal::Bool(b)) => {
            write_mem_checked(m, ptr, &[u8::from(*b)])
        }
        (ResolvedType::Prim(PlanPrim::S8), CanonVal::S8(v)) => {
            write_mem_checked(m, ptr, &[*v as u8])
        }
        (ResolvedType::Prim(PlanPrim::U8), CanonVal::U8(v)) => write_mem_checked(m, ptr, &[*v]),
        (ResolvedType::Prim(PlanPrim::S16), CanonVal::S16(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::U16), CanonVal::U16(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::S32), CanonVal::S32(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::U32), CanonVal::U32(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::S64), CanonVal::S64(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::U64), CanonVal::U64(v)) => {
            write_mem_checked(m, ptr, &v.to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::F32), CanonVal::F32(v)) => {
            write_mem_checked(m, ptr, &v.to_bits().to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::F64), CanonVal::F64(v)) => {
            write_mem_checked(m, ptr, &v.to_bits().to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::Char), CanonVal::Char(c)) => {
            write_mem_checked(m, ptr, &(*c as u32).to_le_bytes())
        }
        (ResolvedType::Prim(PlanPrim::String), CanonVal::String(s)) => {
            let (sp, sl) = write_cabi_string(m, ctx.realloc_slot, ctx.encoding, s)?;
            let mut pair = [0u8; 8];
            pair[0..4].copy_from_slice(&sp.to_le_bytes());
            pair[4..8].copy_from_slice(&sl.to_le_bytes());
            write_mem_checked(m, ptr, &pair)
        }
        (ResolvedType::Prim(PlanPrim::ErrorContext), CanonVal::ErrorContext(h))
        | (ResolvedType::Own(_), CanonVal::Own(h))
        | (ResolvedType::Borrow(_), CanonVal::Borrow(h))
        | (ResolvedType::Future(_), CanonVal::Future(h))
        | (ResolvedType::Stream(_), CanonVal::Stream(h)) => {
            write_mem_checked(m, ptr, &h.to_le_bytes())
        }
        (ResolvedType::Enum(n), CanonVal::Enum(d)) => write_disc_mem(m, ptr, *n, *d),
        (ResolvedType::Flags(n), CanonVal::Flags(words)) => match *n {
            0 => Ok(()),
            1..=8 => write_mem_checked(m, ptr, &[words.first().copied().unwrap_or(0) as u8]),
            9..=16 => write_mem_checked(
                m,
                ptr,
                &(words.first().copied().unwrap_or(0) as u16).to_le_bytes(),
            ),
            _ => {
                let wc = flags_word_count(*n);
                for i in 0..wc {
                    let w = words.get(i).copied().unwrap_or(0);
                    let off = ptr
                        .checked_add((i * 4) as u32)
                        .ok_or("flags pointer overflow")?;
                    write_mem_checked(m, off, &w.to_le_bytes())?;
                }
                Ok(())
            }
        },
        (ResolvedType::Record(fields), CanonVal::Record(vals))
        | (ResolvedType::Tuple(fields), CanonVal::Tuple(vals)) => {
            lower_fields_to_mem(ctx, fields, vals, ptr, depth + 1)
        }
        (ResolvedType::List(elem), CanonVal::List(items)) => {
            let (lp, ll) = lower_list_to_mem(ctx, elem, items, depth + 1)?;
            let mut pair = [0u8; 8];
            pair[0..4].copy_from_slice(&lp.to_le_bytes());
            pair[4..8].copy_from_slice(&ll.to_le_bytes());
            write_mem_checked(m, ptr, &pair)
        }
        (ResolvedType::List(elem), CanonVal::Bytes(raw))
            if matches!(elem.as_ref(), ResolvedType::Prim(PlanPrim::U8)) =>
        {
            let (lp, ll) = write_cabi_bytes(m, ctx.realloc_slot, raw)?;
            let mut pair = [0u8; 8];
            pair[0..4].copy_from_slice(&lp.to_le_bytes());
            pair[4..8].copy_from_slice(&ll.to_le_bytes());
            write_mem_checked(m, ptr, &pair)
        }
        (ResolvedType::Option(inner), CanonVal::Option(opt)) => match opt {
            None => write_disc_mem(m, ptr, 2, 0),
            Some(v) => {
                write_disc_mem(m, ptr, 2, 1)?;
                let poff = variant_payload_offset(&[None, Some(inner.as_ref())])?;
                lower_value_to_mem(
                    ctx,
                    inner,
                    v,
                    ptr.checked_add(poff).ok_or("option ptr overflow")?,
                    depth + 1,
                )
            }
        },
        (ResolvedType::Result { ok, err }, CanonVal::Result(res)) => {
            let poff = variant_payload_offset(&[ok.as_deref(), err.as_deref()])?;
            let paddr = ptr.checked_add(poff).ok_or("result ptr overflow")?;
            match res {
                Ok(v) => {
                    write_disc_mem(m, ptr, 2, 0)?;
                    if let (Some(t), Some(val)) = (ok, v) {
                        lower_value_to_mem(ctx, t, val, paddr, depth + 1)?;
                    }
                    Ok(())
                }
                Err(v) => {
                    write_disc_mem(m, ptr, 2, 1)?;
                    if let (Some(t), Some(val)) = (err, v) {
                        lower_value_to_mem(ctx, t, val, paddr, depth + 1)?;
                    }
                    Ok(())
                }
            }
        }
        (ResolvedType::Variant(cases), CanonVal::Variant(disc, payload)) => {
            write_disc_mem(m, ptr, cases.len(), *disc)?;
            if let (Some(Some(t)), Some(val)) = (cases.get(*disc as usize), payload) {
                let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
                let poff = variant_payload_offset(&refs)?;
                let paddr = ptr.checked_add(poff).ok_or("variant ptr overflow")?;
                lower_value_to_mem(ctx, t, val, paddr, depth + 1)?;
            }
            Ok(())
        }
        _ => Err("canonical ABI type/value mismatch during memory lower".to_owned()),
    }
}

fn lower_fields_to_mem(
    ctx: LowerCtx,
    fields: &[ResolvedType],
    vals: &[CanonVal],
    base_ptr: u32,
    depth: usize,
) -> Result<(), String> {
    if fields.len() != vals.len() {
        return Err("canonical ABI field count mismatch".to_owned());
    }
    let mut off = 0u32;
    for (f, v) in fields.iter().zip(vals.iter()) {
        let (fs, fa) = size_align(f)?;
        off = align_to(off, fa)?;
        let addr = base_ptr.checked_add(off).ok_or("field ptr overflow")?;
        lower_value_to_mem(ctx, f, v, addr, depth)?;
        off = off.checked_add(fs).ok_or("field offset overflow")?;
    }
    Ok(())
}

fn lower_list_to_mem(
    ctx: LowerCtx,
    elem: &ResolvedType,
    items: &[CanonVal],
    depth: usize,
) -> Result<(u32, u32), String> {
    let m = ctx.require_mem()?;
    // Fast path for `list<u8>`.
    if matches!(elem, ResolvedType::Prim(PlanPrim::U8)) {
        let mut raw = Vec::with_capacity(items.len());
        for it in items {
            let CanonVal::U8(b) = it else {
                return Err("non-u8 element in list<u8>".to_owned());
            };
            raw.push(*b);
        }
        return write_cabi_bytes(m, ctx.realloc_slot, &raw);
    }
    let (es, ea) = size_align(elem)?;
    let total = u32::try_from(items.len())
        .ok()
        .and_then(|n| n.checked_mul(es))
        .ok_or_else(|| "list allocation overflow".to_owned())?;
    let ptr = cabi_alloc(ctx.realloc_slot, ea, total)?;
    for (i, item) in items.iter().enumerate() {
        let addr = ptr
            .checked_add((i as u32) * es)
            .ok_or("list element ptr overflow")?;
        lower_value_to_mem(ctx, elem, item, addr, depth)?;
    }
    Ok((ptr, items.len() as u32))
}

fn write_mem_checked(m: u32, ptr: u32, bytes: &[u8]) -> Result<(), String> {
    if !bytes.is_empty() && !guest_mem_write(m, ptr, bytes) {
        return Err("guest memory write fault in canonical ABI".to_owned());
    }
    Ok(())
}

fn write_disc_mem(m: u32, ptr: u32, num_cases: usize, disc: u32) -> Result<(), String> {
    match discriminant_size(num_cases) {
        1 => write_mem_checked(m, ptr, &[disc as u8]),
        2 => write_mem_checked(m, ptr, &(disc as u16).to_le_bytes()),
        _ => write_mem_checked(m, ptr, &disc.to_le_bytes()),
    }
}

pub fn lower_value_flat(
    ctx: LowerCtx,
    ty: &ResolvedType,
    val: &CanonVal,
    out: &mut Vec<CoreVal>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("canonical ABI flat lower depth exceeded".to_owned());
    }
    match (ty, val) {
        (ResolvedType::Prim(PlanPrim::Bool), CanonVal::Bool(b)) => {
            out.push(CoreVal::I32(i32::from(*b)));
        }
        (ResolvedType::Prim(PlanPrim::S8), CanonVal::S8(v)) => {
            out.push(CoreVal::I32(i32::from(*v)))
        }
        (ResolvedType::Prim(PlanPrim::U8), CanonVal::U8(v)) => {
            out.push(CoreVal::I32(i32::from(*v)))
        }
        (ResolvedType::Prim(PlanPrim::S16), CanonVal::S16(v)) => {
            out.push(CoreVal::I32(i32::from(*v)));
        }
        (ResolvedType::Prim(PlanPrim::U16), CanonVal::U16(v)) => {
            out.push(CoreVal::I32(i32::from(*v)));
        }
        (ResolvedType::Prim(PlanPrim::S32), CanonVal::S32(v)) => out.push(CoreVal::I32(*v)),
        (ResolvedType::Prim(PlanPrim::U32), CanonVal::U32(v)) => out.push(CoreVal::I32(*v as i32)),
        (ResolvedType::Prim(PlanPrim::S64), CanonVal::S64(v)) => out.push(CoreVal::I64(*v)),
        (ResolvedType::Prim(PlanPrim::U64), CanonVal::U64(v)) => out.push(CoreVal::I64(*v as i64)),
        (ResolvedType::Prim(PlanPrim::F32), CanonVal::F32(v)) => out.push(CoreVal::F32(*v)),
        (ResolvedType::Prim(PlanPrim::F64), CanonVal::F64(v)) => out.push(CoreVal::F64(*v)),
        (ResolvedType::Prim(PlanPrim::Char), CanonVal::Char(c)) => {
            out.push(CoreVal::I32(*c as u32 as i32));
        }
        (ResolvedType::Prim(PlanPrim::String), CanonVal::String(s)) => {
            let m = ctx.require_mem()?;
            let (sp, sl) = write_cabi_string(m, ctx.realloc_slot, ctx.encoding, s)?;
            out.push(CoreVal::I32(sp as i32));
            out.push(CoreVal::I32(sl as i32));
        }
        (ResolvedType::Prim(PlanPrim::ErrorContext), CanonVal::ErrorContext(h))
        | (ResolvedType::Own(_), CanonVal::Own(h))
        | (ResolvedType::Borrow(_), CanonVal::Borrow(h))
        | (ResolvedType::Future(_), CanonVal::Future(h))
        | (ResolvedType::Stream(_), CanonVal::Stream(h)) => {
            out.push(CoreVal::I32(*h as i32));
        }
        (ResolvedType::Enum(_), CanonVal::Enum(d)) => out.push(CoreVal::I32(*d as i32)),
        (ResolvedType::Flags(n), CanonVal::Flags(words)) => {
            let wc = flags_word_count(*n);
            for i in 0..wc {
                out.push(CoreVal::I32(words.get(i).copied().unwrap_or(0) as i32));
            }
        }
        (ResolvedType::Record(fields), CanonVal::Record(vals))
        | (ResolvedType::Tuple(fields), CanonVal::Tuple(vals)) => {
            if fields.len() != vals.len() {
                return Err("canonical ABI field count mismatch".to_owned());
            }
            for (f, v) in fields.iter().zip(vals.iter()) {
                lower_value_flat(ctx, f, v, out, depth + 1)?;
            }
        }
        (ResolvedType::List(elem), CanonVal::List(items)) => {
            let (lp, ll) = lower_list_to_mem(ctx, elem, items, depth + 1)?;
            out.push(CoreVal::I32(lp as i32));
            out.push(CoreVal::I32(ll as i32));
        }
        (ResolvedType::List(elem), CanonVal::Bytes(raw))
            if matches!(elem.as_ref(), ResolvedType::Prim(PlanPrim::U8)) =>
        {
            let m = ctx.require_mem()?;
            let (lp, ll) = write_cabi_bytes(m, ctx.realloc_slot, raw)?;
            out.push(CoreVal::I32(lp as i32));
            out.push(CoreVal::I32(ll as i32));
        }
        (ResolvedType::Option(inner), CanonVal::Option(opt)) => {
            let joined = flatten_variant(&[None, Some(inner.as_ref())]);
            match opt {
                None => {
                    out.push(CoreVal::I32(0));
                    pad_joined_slots(&joined[1..], &[], out);
                }
                Some(v) => {
                    out.push(CoreVal::I32(1));
                    let mut payload_flat = Vec::new();
                    lower_value_flat(ctx, inner, v, &mut payload_flat, depth + 1)?;
                    pad_joined_slots(&joined[1..], &payload_flat, out);
                }
            }
        }
        (ResolvedType::Result { ok, err }, CanonVal::Result(res)) => {
            let joined = flatten_variant(&[ok.as_deref(), err.as_deref()]);
            let mut payload_flat = Vec::new();
            match res {
                Ok(v) => {
                    out.push(CoreVal::I32(0));
                    if let (Some(t), Some(val)) = (ok, v) {
                        lower_value_flat(ctx, t, val, &mut payload_flat, depth + 1)?;
                    }
                }
                Err(v) => {
                    out.push(CoreVal::I32(1));
                    if let (Some(t), Some(val)) = (err, v) {
                        lower_value_flat(ctx, t, val, &mut payload_flat, depth + 1)?;
                    }
                }
            }
            pad_joined_slots(&joined[1..], &payload_flat, out);
        }
        (ResolvedType::Variant(cases), CanonVal::Variant(disc, payload)) => {
            let refs: Vec<Option<&ResolvedType>> = cases.iter().map(|c| c.as_ref()).collect();
            let joined = flatten_variant(&refs);
            out.push(CoreVal::I32(*disc as i32));
            let mut payload_flat = Vec::new();
            if let (Some(Some(t)), Some(val)) = (cases.get(*disc as usize), payload) {
                lower_value_flat(ctx, t, val, &mut payload_flat, depth + 1)?;
            }
            pad_joined_slots(&joined[1..], &payload_flat, out);
        }
        _ => return Err("canonical ABI type/value mismatch during flat lower".to_owned()),
    }
    Ok(())
}

fn pad_joined_slots(target: &[FlatType], src: &[CoreVal], out: &mut Vec<CoreVal>) {
    for (i, &ft) in target.iter().enumerate() {
        if let Some(&v) = src.get(i) {
            out.push(coerce_flat(v, ft));
        } else {
            out.push(match ft {
                FlatType::I32 => CoreVal::I32(0),
                FlatType::I64 => CoreVal::I64(0),
                FlatType::F32 => CoreVal::F32(0.0),
                FlatType::F64 => CoreVal::F64(0.0),
            });
        }
    }
}

fn coerce_flat(val: CoreVal, target: FlatType) -> CoreVal {
    match (val, target) {
        (CoreVal::I32(v), FlatType::I32) => CoreVal::I32(v),
        (CoreVal::F32(v), FlatType::I32) => CoreVal::I32(v.to_bits() as i32),
        (CoreVal::I32(v), FlatType::I64) => CoreVal::I64(i64::from(v as u32)),
        (CoreVal::F32(v), FlatType::I64) => CoreVal::I64(i64::from(v.to_bits())),
        (CoreVal::F64(v), FlatType::I64) => CoreVal::I64(v.to_bits() as i64),
        (CoreVal::I64(v), FlatType::I64) => CoreVal::I64(v),
        (CoreVal::F32(v), FlatType::F32) => CoreVal::F32(v),
        (CoreVal::F64(v), FlatType::F64) => CoreVal::F64(v),
        (v, _) => v,
    }
}

/// Lowers `CanonVal` params into core args for calling a callee's `canon lift`
/// core export (allocating an indirect tuple via `cabi_realloc` if > 16 flat args).
pub fn lower_lifted_call_params(
    ctx: LowerCtx,
    sig: &ResolvedFuncType,
    vals: &[CanonVal],
) -> Result<Vec<CoreVal>, String> {
    if sig.params.len() != vals.len() {
        return Err("canonical ABI parameter count mismatch".to_owned());
    }
    let flat_params = flatten_params(&sig.params);
    if flat_params.len() <= MAX_FLAT_PARAMS {
        let mut out = Vec::with_capacity(flat_params.len());
        for (pty, v) in sig.params.iter().zip(vals.iter()) {
            lower_value_flat(ctx, pty, v, &mut out, 0)?;
        }
        Ok(out)
    } else {
        let tuple_ty = ResolvedType::Tuple(sig.params.clone());
        let (size, align) = size_align(&tuple_ty)?;
        let ptr = cabi_alloc(ctx.realloc_slot, align, size)?;
        lower_fields_to_mem(ctx, &sig.params, vals, ptr, 0)?;
        Ok(vec![CoreVal::I32(ptr as i32)])
    }
}

/// Lowers a return `CanonVal` back into a caller's lowered core return values
/// (or writes to caller's `retptr` if > 1 flat result).
pub fn lower_lowered_call_result(
    ctx: LowerCtx,
    result_ty: Option<&ResolvedType>,
    val: Option<&CanonVal>,
    retptr: Option<u32>,
) -> Result<Vec<CoreVal>, String> {
    let (Some(rty), Some(v)) = (result_ty, val) else {
        return Ok(Vec::new());
    };
    let flat = flatten_type(rty);
    if flat.len() <= MAX_FLAT_RESULTS {
        let mut out = Vec::with_capacity(flat.len());
        lower_value_flat(ctx, rty, v, &mut out, 0)?;
        Ok(out)
    } else {
        let rp = retptr.ok_or_else(|| "missing retptr for lowered compound result".to_owned())?;
        let (_, align) = size_align(rty)?;
        if !rp.is_multiple_of(align) {
            return Err("misaligned lowered retptr".to_owned());
        }
        lower_value_to_mem(ctx, rty, v, rp, 0)?;
        Ok(Vec::new())
    }
}

// ---------------------------------------------------------------------------
// Resource ownership & borrow tracking across component calls
// ---------------------------------------------------------------------------

/// Validates and moves any `own<T>` resources returned by a cross-component
/// callee (and rejects any illegal `borrow<T>` return handles). Returns the
/// newly-allocated handle IDs so the caller can reclaim them on lowering error.
pub fn ty_bytes() -> ResolvedType {
    ResolvedType::List(Box::new(ResolvedType::Prim(PlanPrim::U8)))
}

pub fn ty_string() -> ResolvedType {
    ResolvedType::Prim(PlanPrim::String)
}

pub fn ty_option(inner: ResolvedType) -> ResolvedType {
    ResolvedType::Option(Box::new(inner))
}

pub fn ty_list(elem: ResolvedType) -> ResolvedType {
    ResolvedType::List(Box::new(elem))
}

pub fn ty_result(ok: Option<ResolvedType>, err: Option<ResolvedType>) -> ResolvedType {
    ResolvedType::Result {
        ok: ok.map(Box::new),
        err: err.map(Box::new),
    }
}

pub fn ty_ip_address() -> ResolvedType {
    let ipv4 = ResolvedType::Tuple(vec![ResolvedType::Prim(PlanPrim::U8); 4]);
    let ipv6 = ResolvedType::Tuple(vec![ResolvedType::Prim(PlanPrim::U16); 8]);
    ResolvedType::Variant(vec![Some(ipv4), Some(ipv6)])
}

pub fn ty_ip_socket_address() -> ResolvedType {
    let ipv4 = ResolvedType::Record(vec![
        ResolvedType::Prim(PlanPrim::U16),
        ResolvedType::Tuple(vec![ResolvedType::Prim(PlanPrim::U8); 4]),
    ]);
    let ipv6 = ResolvedType::Record(vec![
        ResolvedType::Prim(PlanPrim::U16),
        ResolvedType::Prim(PlanPrim::U32),
        ResolvedType::Tuple(vec![ResolvedType::Prim(PlanPrim::U16); 8]),
        ResolvedType::Prim(PlanPrim::U32),
    ]);
    ResolvedType::Variant(vec![Some(ipv4), Some(ipv6)])
}

/// Converts a 18-byte WASI `ip-address` wire block into a typed [`CanonVal`].
pub fn ip_address_bytes_to_canon(raw: &[u8; 18]) -> CanonVal {
    if raw[0] == 0 {
        CanonVal::Variant(
            0,
            Some(Box::new(CanonVal::Tuple(vec![
                CanonVal::U8(raw[2]),
                CanonVal::U8(raw[3]),
                CanonVal::U8(raw[4]),
                CanonVal::U8(raw[5]),
            ]))),
        )
    } else {
        let segs = (0..8)
            .map(|i| CanonVal::U16(u16::from_le_bytes([raw[2 + i * 2], raw[3 + i * 2]])))
            .collect();
        CanonVal::Variant(1, Some(Box::new(CanonVal::Tuple(segs))))
    }
}

/// Converts a 32-byte WASI `ip-socket-address` wire block into a typed [`CanonVal`].
pub fn ip_socket_address_bytes_to_canon(raw: &[u8; 32]) -> CanonVal {
    let port = u16::from_le_bytes([raw[4], raw[5]]);
    if raw[0] == 0 {
        CanonVal::Variant(
            0,
            Some(Box::new(CanonVal::Record(vec![
                CanonVal::U16(port),
                CanonVal::Tuple(vec![
                    CanonVal::U8(raw[6]),
                    CanonVal::U8(raw[7]),
                    CanonVal::U8(raw[8]),
                    CanonVal::U8(raw[9]),
                ]),
            ]))),
        )
    } else {
        let flow = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let segs = (0..8)
            .map(|i| CanonVal::U16(u16::from_le_bytes([raw[12 + i * 2], raw[13 + i * 2]])))
            .collect();
        let scope = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);
        CanonVal::Variant(
            1,
            Some(Box::new(CanonVal::Record(vec![
                CanonVal::U16(port),
                CanonVal::U32(flow),
                CanonVal::Tuple(segs),
                CanonVal::U32(scope),
            ]))),
        )
    }
}

pub fn validate_return_resource(
    resources: &mut ResourceTable,
    ty: &ResolvedType,
    val: &mut CanonVal,
) -> Result<Vec<u32>, String> {
    let mut seen_own = BTreeSet::new();
    prevalidate_one_resource(resources, ty, val, &mut seen_own, true, 0)?;
    let mut moved_own = Vec::new();
    if let Err(e) = apply_one_resource(
        resources,
        ty,
        val,
        None,
        &mut Vec::new(),
        &mut moved_own,
        true,
        0,
    ) {
        for h in moved_own {
            let _ = resources.drop_handle(h);
        }
        return Err(e);
    }
    Ok(moved_own)
}

/// Validates and transfers resource handles inside `vals` before crossing a
/// component boundary:
/// - `Own(h)` verifies handle is owned (matching type) and not currently
///   borrowed, removes `h` from the caller's handle space, and re-inserts it
///   under a fresh handle ID (true move semantics so the caller cannot
///   use-after-move).
/// - `Borrow(h)` verifies handle exists (matching type); when targeting the
///   defining component of a guest resource, lowers its `rep` directly and
///   tracks `BorrowGuard::DirectRep`; otherwise allocates a distinct borrow
///   handle (`BorrowGuard::BorrowHandle`) so non-defining callees can call
///   `canon resource.drop` without running the destructor.
///
/// Returns the newly-allocated `own<T>` handle IDs so the caller can reclaim
/// them if parameter lowering traps before invoking the callee.
pub fn validate_and_borrow_resources(
    resources: &mut ResourceTable,
    callee_scope: usize,
    types: &[ResolvedType],
    vals: &mut [CanonVal],
    borrowed_out: &mut Vec<BorrowGuard>,
) -> Result<Vec<u32>, String> {
    let mut seen_own = BTreeSet::new();
    for (ty, val) in types.iter().zip(vals.iter()) {
        prevalidate_one_resource(resources, ty, val, &mut seen_own, false, 0)?;
    }
    let mut moved_own = Vec::new();
    for (ty, val) in types.iter().zip(vals.iter_mut()) {
        if let Err(e) = apply_one_resource(
            resources,
            ty,
            val,
            Some(callee_scope),
            borrowed_out,
            &mut moved_own,
            false,
            0,
        ) {
            for guard in borrowed_out.drain(..) {
                match guard {
                    BorrowGuard::DirectRep { owner_handle } => resources.borrow_exit(owner_handle),
                    BorrowGuard::BorrowHandle { borrow_handle } => {
                        resources.release_borrow_handle(borrow_handle);
                    }
                }
            }
            for h in moved_own {
                let _ = resources.drop_handle(h);
            }
            return Err(e);
        }
    }
    Ok(moved_own)
}

fn prevalidate_one_resource(
    resources: &ResourceTable,
    ty: &ResolvedType,
    val: &CanonVal,
    seen_own: &mut BTreeSet<u32>,
    is_return: bool,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("resource validation depth exceeded".to_owned());
    }
    match (ty, val) {
        (ResolvedType::Own(expected), CanonVal::Own(h)) => {
            if !resources.is_owned(*h) {
                return Err(format!("resource handle {h} is not owned"));
            }
            if resources.is_borrowed_out(*h) {
                return Err(format!("cannot move borrowed resource handle {h}"));
            }
            if !seen_own.insert(*h) {
                return Err(format!("duplicate own resource handle {h} in call"));
            }
            check_resource_type(resources, *h, *expected)
        }
        (ResolvedType::Borrow(expected), CanonVal::Borrow(h)) => {
            if is_return {
                return Err("cannot return a borrowed resource handle".to_owned());
            }
            check_resource_type(resources, *h, *expected)
        }
        (ResolvedType::Record(fs), CanonVal::Record(vs))
        | (ResolvedType::Tuple(fs), CanonVal::Tuple(vs)) => {
            for (f, v) in fs.iter().zip(vs.iter()) {
                prevalidate_one_resource(resources, f, v, seen_own, is_return, depth + 1)?;
            }
            Ok(())
        }
        (ResolvedType::List(elem), CanonVal::List(items)) => {
            for it in items {
                prevalidate_one_resource(resources, elem, it, seen_own, is_return, depth + 1)?;
            }
            Ok(())
        }
        (ResolvedType::Option(inner), CanonVal::Option(Some(v))) => {
            prevalidate_one_resource(resources, inner, v, seen_own, is_return, depth + 1)
        }
        (ResolvedType::Result { ok: Some(t), .. }, CanonVal::Result(Ok(Some(v)))) => {
            prevalidate_one_resource(resources, t, v, seen_own, is_return, depth + 1)
        }
        (ResolvedType::Result { err: Some(t), .. }, CanonVal::Result(Err(Some(v)))) => {
            prevalidate_one_resource(resources, t, v, seen_own, is_return, depth + 1)
        }
        (ResolvedType::Variant(cases), CanonVal::Variant(d, Some(v))) => {
            if let Some(Some(t)) = cases.get(*d as usize) {
                prevalidate_one_resource(resources, t, v, seen_own, is_return, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_one_resource(
    resources: &mut ResourceTable,
    ty: &ResolvedType,
    val: &mut CanonVal,
    callee_scope: Option<usize>,
    borrowed_out: &mut Vec<BorrowGuard>,
    moved_own: &mut Vec<u32>,
    is_return: bool,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_TYPE_DEPTH {
        return Err("resource validation depth exceeded".to_owned());
    }
    match (ty, val) {
        (ResolvedType::Own(expected), CanonVal::Own(h)) => {
            check_resource_type(resources, *h, *expected)?;
            let res = resources.drop_handle(*h)?;
            let new_h = resources.insert(res)?;
            *h = new_h;
            moved_own.push(new_h);
            Ok(())
        }
        (ResolvedType::Borrow(expected), CanonVal::Borrow(h)) => {
            if is_return {
                return Err("cannot return a borrowed resource handle".to_owned());
            }
            check_resource_type(resources, *h, *expected)?;
            if let (
                Some(cscope),
                ResourceExpectation::Runtime {
                    defining_scope: Some(ds),
                    ..
                },
            ) = (callee_scope, *expected)
                && cscope == ds
            {
                let rep = match resources.get(*h) {
                    Some(HostResource::Guest { rep, .. }) => *rep,
                    _ => return Err(format!("invalid guest resource handle {h}")),
                };
                resources.borrow_enter(*h)?;
                borrowed_out.push(BorrowGuard::DirectRep { owner_handle: *h });
                *h = rep;
                return Ok(());
            }
            let bh = resources.insert_borrow(*h)?;
            borrowed_out.push(BorrowGuard::BorrowHandle { borrow_handle: bh });
            *h = bh;
            Ok(())
        }
        (ResolvedType::Record(fs), CanonVal::Record(vs))
        | (ResolvedType::Tuple(fs), CanonVal::Tuple(vs)) => {
            for (f, v) in fs.iter().zip(vs.iter_mut()) {
                apply_one_resource(
                    resources,
                    f,
                    v,
                    callee_scope,
                    borrowed_out,
                    moved_own,
                    is_return,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        (ResolvedType::List(elem), CanonVal::List(items)) => {
            for it in items.iter_mut() {
                apply_one_resource(
                    resources,
                    elem,
                    it,
                    callee_scope,
                    borrowed_out,
                    moved_own,
                    is_return,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        (ResolvedType::Option(inner), CanonVal::Option(Some(v))) => apply_one_resource(
            resources,
            inner,
            v,
            callee_scope,
            borrowed_out,
            moved_own,
            is_return,
            depth + 1,
        ),
        (ResolvedType::Result { ok: Some(t), .. }, CanonVal::Result(Ok(Some(v)))) => {
            apply_one_resource(
                resources,
                t,
                v,
                callee_scope,
                borrowed_out,
                moved_own,
                is_return,
                depth + 1,
            )
        }
        (ResolvedType::Result { err: Some(t), .. }, CanonVal::Result(Err(Some(v)))) => {
            apply_one_resource(
                resources,
                t,
                v,
                callee_scope,
                borrowed_out,
                moved_own,
                is_return,
                depth + 1,
            )
        }
        (ResolvedType::Variant(cases), CanonVal::Variant(d, Some(v))) => {
            if let Some(Some(t)) = cases.get(*d as usize) {
                apply_one_resource(
                    resources,
                    t,
                    v,
                    callee_scope,
                    borrowed_out,
                    moved_own,
                    is_return,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn check_resource_type(
    resources: &ResourceTable,
    handle: u32,
    expected: ResourceExpectation,
) -> Result<(), String> {
    let Some(res) = resources.get(handle) else {
        return Err(format!("invalid resource handle {handle}"));
    };
    match expected {
        ResourceExpectation::Runtime { type_id: tid, .. } => match res {
            HostResource::Guest { type_id, .. } if *type_id == tid => Ok(()),
            _ => Err(format!("resource handle {handle} type mismatch")),
        },
        ResourceExpectation::Host(kind) => {
            if res.matches_host_kind(kind) {
                Ok(())
            } else {
                Err(format!("host resource handle {handle} type mismatch"))
            }
        }
    }
}
