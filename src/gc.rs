//! Per-store WebAssembly Core 3.0 WasmGC managed heap and precise collector.
//!
//! All WasmGC objects (`struct`, `array`, and boxed host `externref` values)
//! live inside a store-owned generational slot arena ([`GcHeap`]). Internal
//! JIT execution uses compact single-word tagged [`RawVal`] handles that never
//! expose raw host pointers to guest code:
//!
//! - `u64::MAX`: null reference (all null families)
//! - tag `0x0000`: `funcref` (low 32 bits = store `func_addr`) or `exnref`
//!   (low 32 bits = store `exn_id`)
//! - tag `0x0001`: unboxed 31-bit integer [`I31`] (zero heap allocation)
//! - tag `0x0002`: GC heap object (`struct` or `array`), carrying a 16-bit
//!   generation and 32-bit slot index
//! - tag `0x0003`: boxed host `externref` (`u64`), carrying a 16-bit
//!   generation and 32-bit slot index so arbitrary host `u64` values can never
//!   collide with GC handles or `i31` across `any.convert_extern` /
//!   `extern.convert_any` round-trips
//!
//! Collection is stop-the-world, iterative (bounded Rust stack), and 100%
//! precise, tracing globals, tables, exception payloads, active host roots,
//! and live native JIT frames via PC-indexed [`StackMapEntry`] side tables.

use std::collections::{HashMap, VecDeque};

use crate::binary::PackedType;
use crate::runtime::{RawVal, ValSlot};
use crate::types::{CanonHeapType, CanonStorageType, CanonValType, CanonicalTypeId, TypeRegistry};

/// Default upper bound on live WasmGC objects per [`crate::Store`].
pub const DEFAULT_MAX_GC_OBJECTS: usize = 1_000_000;

/// Default upper bound on live WasmGC heap bytes per [`crate::Store`] (64 MiB).
pub const DEFAULT_MAX_GC_BYTES: usize = 64 * 1024 * 1024;

/// Initial automatic GC trigger threshold in live heap bytes (256 KiB).
const INITIAL_GC_THRESHOLD_BYTES: usize = 256 * 1024;

/// Mask covering the 4-bit tag in bits `60..64` of an internal tagged [`RawVal`].
/// Leaving bits `32..60` for a 28-bit generation (268M reuses/slot).
pub(crate) const TAG_MASK: u64 = 0xF000_0000_0000_0000;

/// Maximum 28-bit generation counter before a slot is permanently retired.
const MAX_GC_GEN: u32 = 0x0FFF_FFFF;

/// Tag for unboxed 31-bit [`I31`] values (`TAG_I31 | (u31)`).
pub(crate) const TAG_I31: u64 = 0x1000_0000_0000_0000;

/// Tag for heap-allocated WasmGC `struct` and `array` objects.
pub(crate) const TAG_GC_OBJ: u64 = 0x2000_0000_0000_0000;

/// Tag for heap-boxed host `externref` values (`HostExtern(u64)`).
pub(crate) const TAG_HOST_EXTERN: u64 = 0x3000_0000_0000_0000;

/// Unboxed 31-bit WebAssembly `i31ref` integer value.
///
/// Internally stores the canonical low 31 bits (`0..=0x7FFF_FFFF`). Use
/// [`Self::get_i32`] for sign-extended extraction (`i31.get_s`) and
/// [`Self::get_u32`] for zero-extended extraction (`i31.get_u`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct I31(u32);

impl I31 {
    /// Smallest signed 31-bit integer (`-2^30`).
    pub const MIN_I32: i32 = -(1 << 30);

    /// Largest signed 31-bit integer (`2^30 - 1`).
    pub const MAX_I32: i32 = (1 << 30) - 1;

    /// Largest unsigned 31-bit integer (`2^31 - 1`).
    pub const MAX_U32: u32 = (1 << 31) - 1;

    /// Constructs an [`I31`] if `v` fits in signed 31-bit range
    /// (`MIN_I32..=MAX_I32`).
    #[inline]
    pub const fn new_i32(v: i32) -> Option<Self> {
        if v >= Self::MIN_I32 && v <= Self::MAX_I32 {
            Some(Self((v as u32) & Self::MAX_U32))
        } else {
            None
        }
    }

    /// Constructs an [`I31`] if `v` fits in unsigned 31-bit range
    /// (`0..=MAX_U32`).
    #[inline]
    pub const fn new_u32(v: u32) -> Option<Self> {
        if v <= Self::MAX_U32 {
            Some(Self(v))
        } else {
            None
        }
    }

    /// Constructs an [`I31`] by wrapping `v` to its low 31 bits (matching
    /// WebAssembly `ref.i31`).
    #[inline]
    pub const fn wrapping_i32(v: i32) -> Self {
        Self((v as u32) & Self::MAX_U32)
    }

    /// Constructs an [`I31`] by wrapping `v` to its low 31 bits.
    #[inline]
    pub const fn wrapping_u32(v: u32) -> Self {
        Self(v & Self::MAX_U32)
    }

    /// Extracts the sign-extended 32-bit signed value (matching `i31.get_s`).
    #[inline]
    pub const fn get_i32(self) -> i32 {
        ((self.0 as i32) << 1) >> 1
    }

    /// Extracts the zero-extended 32-bit unsigned value (matching `i31.get_u`).
    #[inline]
    pub const fn get_u32(self) -> u32 {
        self.0
    }

    /// Encodes this `i31` into an internal tagged [`RawVal`].
    #[inline]
    pub(crate) const fn to_raw(self) -> RawVal {
        RawVal(TAG_I31 | (self.0 as u64))
    }
}

/// Opaque, store-scoped, generation-checked handle to a WasmGC managed
/// reference (struct, array, internalized host value, or externalized GC
/// reference).
///
/// Handles are validated against their originating [`crate::Store`] and slot
/// generation on every boundary crossing. Passing a handle from another store
/// or after its unrooted object has been collected returns an explicit
/// [`crate::LinkError`]. To keep a `GcRef` alive across garbage collection
/// cycles while held outside WebAssembly state, register it with
/// [`crate::Store::root_gc_ref`] and release it with
/// [`crate::Store::unroot_gc_ref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GcRef {
    pub(crate) store_id: u64,
    pub(crate) raw: RawVal,
    pub(crate) externalized: bool,
}

impl GcRef {
    /// Returns `true` if this handle represents an internal GC/i31 value that
    /// crossed out into the `externref` hierarchy via `extern.convert_any`.
    #[inline]
    pub const fn is_externalized(self) -> bool {
        self.externalized
    }
}

/// Encodes a 31-bit integer into its internal tagged [`RawVal`].
#[inline]
pub(crate) const fn encode_i31(v: i32) -> RawVal {
    I31::wrapping_i32(v).to_raw()
}

/// Decodes an internal tagged [`RawVal`] if it carries [`TAG_I31`].
#[inline]
pub(crate) const fn decode_i31(raw: RawVal) -> Option<I31> {
    let bits = raw.as_u64();
    if (bits & TAG_MASK) == TAG_I31 {
        Some(I31::wrapping_u32(bits as u32))
    } else {
        None
    }
}

/// Encodes a GC heap object `(slot, generation)` into a tagged [`RawVal`].
#[inline]
pub(crate) const fn encode_gc_obj(slot: u32, generation: u32) -> RawVal {
    RawVal(TAG_GC_OBJ | ((generation as u64) << 32) | (slot as u64))
}

/// Decodes a [`TAG_GC_OBJ`] tagged [`RawVal`] into `(slot, generation)`.
#[inline]
pub(crate) const fn decode_gc_obj(raw: RawVal) -> Option<(u32, u32)> {
    let bits = raw.as_u64();
    if (bits & TAG_MASK) == TAG_GC_OBJ {
        Some((bits as u32, ((bits >> 32) as u32) & MAX_GC_GEN))
    } else {
        None
    }
}

/// Encodes a boxed host `externref` `(slot, generation)` into a tagged [`RawVal`].
#[inline]
pub(crate) const fn encode_host_extern(slot: u32, generation: u32) -> RawVal {
    RawVal(TAG_HOST_EXTERN | ((generation as u64) << 32) | (slot as u64))
}

/// Decodes either [`TAG_GC_OBJ`] or [`TAG_HOST_EXTERN`] into `(slot, generation)`.
#[inline]
pub(crate) const fn decode_heap_handle(raw: RawVal) -> Option<(u32, u32)> {
    let bits = raw.as_u64();
    let tag = bits & TAG_MASK;
    if tag == TAG_GC_OBJ || tag == TAG_HOST_EXTERN {
        Some((bits as u32, ((bits >> 32) as u32) & MAX_GC_GEN))
    } else {
        None
    }
}

/// Compact backing storage for a WasmGC array object.
#[derive(Clone, Debug)]
pub(crate) enum GcArrayData {
    I8(Box<[u8]>),
    I16(Box<[u16]>),
    I32(Box<[u32]>),
    I64(Box<[u64]>),
    F32(Box<[u32]>),
    F64(Box<[u64]>),
    V128(Box<[ValSlot]>),
    Ref {
        elems: Box<[RawVal]>,
        trace_refs: bool,
    },
}

impl GcArrayData {
    /// Returns the number of elements in the array.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::I32(v) | Self::F32(v) => v.len(),
            Self::I64(v) | Self::F64(v) => v.len(),
            Self::V128(v) => v.len(),
            Self::Ref { elems, .. } => elems.len(),
        }
    }

    /// Returns the approximate byte footprint of the backing storage.
    #[inline]
    pub(crate) fn byte_size(&self) -> usize {
        match self {
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len() * 2,
            Self::I32(v) | Self::F32(v) => v.len() * 4,
            Self::I64(v) | Self::F64(v) => v.len() * 8,
            Self::V128(v) => v.len() * 16,
            Self::Ref { elems, .. } => elems.len() * 8,
        }
    }

    /// Allocates a new array filled with `init` for the given canonical storage type.
    pub(crate) fn new_filled(
        storage: CanonStorageType,
        len: usize,
        init: ValSlot,
        trace_refs: bool,
    ) -> Result<Self, GcAllocError> {
        Ok(match storage {
            CanonStorageType::Packed(PackedType::I8) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo as u8);
                Self::I8(v.into_boxed_slice())
            }
            CanonStorageType::Packed(PackedType::I16) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo as u16);
                Self::I16(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::I32) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo as u32);
                Self::I32(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::I64) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo);
                Self::I64(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::F32) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo as u32);
                Self::F32(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::F64) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.lo);
                Self::F64(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::V128) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init);
                Self::V128(v.into_boxed_slice())
            }
            CanonStorageType::Val(CanonValType::Ref(_)) => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|_| GcAllocError::Oom)?;
                v.resize(len, init.as_raw());
                Self::Ref {
                    elems: v.into_boxed_slice(),
                    trace_refs,
                }
            }
        })
    }

    /// Reads element `idx` as a [`ValSlot`] (raw low bits for packed types).
    #[inline]
    pub(crate) fn get_slot(&self, idx: usize) -> Option<ValSlot> {
        Some(match self {
            Self::I8(v) => ValSlot::from_u64(u64::from(*v.get(idx)?)),
            Self::I16(v) => ValSlot::from_u64(u64::from(*v.get(idx)?)),
            Self::I32(v) | Self::F32(v) => ValSlot::from_u64(u64::from(*v.get(idx)?)),
            Self::I64(v) | Self::F64(v) => ValSlot::from_u64(*v.get(idx)?),
            Self::V128(v) => *v.get(idx)?,
            Self::Ref { elems, .. } => ValSlot::from_raw(*elems.get(idx)?),
        })
    }

    /// Reads packed element `idx` with sign extension (`array.get_s`).
    #[inline]
    pub(crate) fn get_packed_s(&self, idx: usize) -> Option<i32> {
        match self {
            Self::I8(v) => Some(i32::from(*v.get(idx)? as i8)),
            Self::I16(v) => Some(i32::from(*v.get(idx)? as i16)),
            _ => None,
        }
    }

    /// Reads packed element `idx` with zero extension (`array.get_u`).
    #[inline]
    pub(crate) fn get_packed_u(&self, idx: usize) -> Option<u32> {
        match self {
            Self::I8(v) => Some(u32::from(*v.get(idx)?)),
            Self::I16(v) => Some(u32::from(*v.get(idx)?)),
            _ => None,
        }
    }

    /// Writes `val` into element `idx`.
    #[inline]
    pub(crate) fn set_slot(&mut self, idx: usize, val: ValSlot) -> Option<()> {
        match self {
            Self::I8(v) => *v.get_mut(idx)? = val.lo as u8,
            Self::I16(v) => *v.get_mut(idx)? = val.lo as u16,
            Self::I32(v) | Self::F32(v) => *v.get_mut(idx)? = val.lo as u32,
            Self::I64(v) | Self::F64(v) => *v.get_mut(idx)? = val.lo,
            Self::V128(v) => *v.get_mut(idx)? = val,
            Self::Ref { elems, .. } => *elems.get_mut(idx)? = val.as_raw(),
        }
        Some(())
    }

    /// Fills `range` with `val`.
    pub(crate) fn fill_range(&mut self, start: usize, len: usize, val: ValSlot) -> Option<()> {
        let end = start.checked_add(len)?;
        if end > self.len() {
            return None;
        }
        match self {
            Self::I8(v) => v[start..end].fill(val.lo as u8),
            Self::I16(v) => v[start..end].fill(val.lo as u16),
            Self::I32(v) | Self::F32(v) => v[start..end].fill(val.lo as u32),
            Self::I64(v) | Self::F64(v) => v[start..end].fill(val.lo),
            Self::V128(v) => v[start..end].fill(val),
            Self::Ref { elems, .. } => elems[start..end].fill(val.as_raw()),
        }
        Some(())
    }

    /// Writes raw little-endian bytes from a data segment into `start..start+len`.
    pub(crate) fn init_from_bytes(&mut self, start: usize, len: usize, bytes: &[u8]) -> Option<()> {
        let elem_bytes = self.elem_byte_width()?;
        let byte_len = len.checked_mul(elem_bytes)?;
        if bytes.len() < byte_len || start.checked_add(len)? > self.len() {
            return None;
        }
        match self {
            Self::I8(v) => v[start..start + len].copy_from_slice(&bytes[..byte_len]),
            Self::I16(v) => {
                for (i, dst) in v[start..start + len].iter_mut().enumerate() {
                    let b = &bytes[i * 2..i * 2 + 2];
                    *dst = u16::from_le_bytes([b[0], b[1]]);
                }
            }
            Self::I32(v) | Self::F32(v) => {
                for (i, dst) in v[start..start + len].iter_mut().enumerate() {
                    let b = &bytes[i * 4..i * 4 + 4];
                    *dst = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            Self::I64(v) | Self::F64(v) => {
                for (i, dst) in v[start..start + len].iter_mut().enumerate() {
                    let b = &bytes[i * 8..i * 8 + 8];
                    *dst = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                }
            }
            Self::V128(v) => {
                for (i, dst) in v[start..start + len].iter_mut().enumerate() {
                    let b = &bytes[i * 16..i * 16 + 16];
                    let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    let hi =
                        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
                    *dst = ValSlot::new(lo, hi);
                }
            }
            Self::Ref { .. } => return None,
        }
        Some(())
    }

    /// Byte width per element for numeric/vector/packed arrays (`None` for refs).
    #[inline]
    pub(crate) fn elem_byte_width(&self) -> Option<usize> {
        Some(match self {
            Self::I8(_) => 1,
            Self::I16(_) => 2,
            Self::I32(_) | Self::F32(_) => 4,
            Self::I64(_) | Self::F64(_) => 8,
            Self::V128(_) => 16,
            Self::Ref { .. } => return None,
        })
    }

    /// Copies `len` elements within the same array, handling overlapping ranges.
    pub(crate) fn copy_within_checked(&mut self, dst: usize, src: usize, len: usize) -> Option<()> {
        let src_end = src.checked_add(len)?;
        let dst_end = dst.checked_add(len)?;
        if src_end > self.len() || dst_end > self.len() {
            return None;
        }
        match self {
            Self::I8(v) => v.copy_within(src..src_end, dst),
            Self::I16(v) => v.copy_within(src..src_end, dst),
            Self::I32(v) | Self::F32(v) => v.copy_within(src..src_end, dst),
            Self::I64(v) | Self::F64(v) => v.copy_within(src..src_end, dst),
            Self::V128(v) => v.copy_within(src..src_end, dst),
            Self::Ref { elems, .. } => elems.copy_within(src..src_end, dst),
        }
        Some(())
    }

    /// Copies `len` elements from `src_arr[src..src+len]` into `self[dst..dst+len]`.
    pub(crate) fn copy_from_other(
        &mut self,
        dst: usize,
        src_arr: &Self,
        src: usize,
        len: usize,
    ) -> Option<()> {
        let src_end = src.checked_add(len)?;
        let dst_end = dst.checked_add(len)?;
        if src_end > src_arr.len() || dst_end > self.len() {
            return None;
        }
        match (self, src_arr) {
            (Self::I8(d), Self::I8(s)) => d[dst..dst_end].copy_from_slice(&s[src..src_end]),
            (Self::I16(d), Self::I16(s)) => d[dst..dst_end].copy_from_slice(&s[src..src_end]),
            (Self::I32(d), Self::I32(s)) | (Self::F32(d), Self::F32(s)) => {
                d[dst..dst_end].copy_from_slice(&s[src..src_end])
            }
            (Self::I64(d), Self::I64(s)) | (Self::F64(d), Self::F64(s)) => {
                d[dst..dst_end].copy_from_slice(&s[src..src_end])
            }
            (Self::V128(d), Self::V128(s)) => d[dst..dst_end].copy_from_slice(&s[src..src_end]),
            (Self::Ref { elems: d, .. }, Self::Ref { elems: s, .. }) => {
                d[dst..dst_end].copy_from_slice(&s[src..src_end])
            }
            _ => return None,
        }
        Some(())
    }
}

/// Payload stored inside a live [`GcObject`].
#[derive(Clone, Debug)]
pub(crate) enum GcObjKind {
    Struct(Box<[ValSlot]>),
    Array(GcArrayData),
    /// Arbitrary host `u64` value boxed for lossless `externref <-> anyref`.
    HostExtern(u64),
}

/// Live object stored in a [`GcHeap`] slot.
#[derive(Clone, Debug)]
pub(crate) struct GcObject {
    /// Canonical concrete type ID for `Struct`/`Array` (`CanonicalTypeId(u32::MAX)`
    /// for `HostExtern`).
    pub(crate) type_id: CanonicalTypeId,
    /// Charged byte footprint (header + payload) for deterministic quota enforcement.
    pub(crate) bytes: usize,
    pub(crate) kind: GcObjKind,
}

/// Sentinel type ID for `GcObjKind::HostExtern`.
const HOST_EXTERN_TYPE_ID: CanonicalTypeId = CanonicalTypeId(u32::MAX);

/// Fixed per-object header overhead charged against `max_gc_bytes`.
pub(crate) const OBJECT_HEADER_BYTES: usize = 32;

/// Errors returned by [`GcHeap`] allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GcAllocError {
    QuotaExceeded,
    Oom,
}

#[derive(Clone, Debug)]
struct GcSlot {
    /// Non-zero 28-bit generation counter (`1..=MAX_GC_GEN`). A slot whose
    /// generation reaches `MAX_GC_GEN` is permanently retired to prevent ABA.
    generation: u32,
    marked: bool,
    obj: Option<GcObject>,
}

/// Per-store generational WasmGC heap and precise iterative mark-sweep GC.
#[derive(Debug)]
pub(crate) struct GcHeap {
    slots: Vec<GcSlot>,
    /// FIFO free list so slot generation wear is amortized across the arena.
    free_list: VecDeque<u32>,
    live_objects: usize,
    live_bytes: usize,
    max_objects: usize,
    max_bytes: usize,
    next_gc_bytes: usize,
    gc_cycles: u64,
    /// Explicit host roots (`raw.as_u64() -> refcount`).
    host_roots: HashMap<u64, u32>,
    /// Reusable iterative DFS mark stack (never recurses on the Rust stack).
    mark_worklist: Vec<u32>,
    /// Reusable per-node child scratch buffer (avoids per-GC heap allocation).
    mark_child_buf: Vec<RawVal>,
}

impl GcHeap {
    pub(crate) fn new(max_objects: usize, max_bytes: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_list: VecDeque::new(),
            live_objects: 0,
            live_bytes: 0,
            max_objects,
            max_bytes,
            next_gc_bytes: INITIAL_GC_THRESHOLD_BYTES.min(max_bytes.max(1024)),
            gc_cycles: 0,
            host_roots: HashMap::new(),
            mark_worklist: Vec::new(),
            mark_child_buf: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn live_objects(&self) -> usize {
        self.live_objects
    }

    #[inline]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(crate) fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    #[inline]
    pub(crate) fn gc_cycles(&self) -> u64 {
        self.gc_cycles
    }

    /// Returns `true` if adding an allocation of `bytes` should trigger a
    /// collection cycle before allocating.
    #[inline]
    pub(crate) fn should_collect(&self, incoming_bytes: usize) -> bool {
        let next_bytes = self.live_bytes.saturating_add(incoming_bytes);
        let next_objs = self.live_objects.saturating_add(1);
        next_bytes > self.next_gc_bytes
            || next_bytes > self.max_bytes
            || next_objs > self.max_objects
    }

    /// Pre-checks object count and byte quotas for a single allocation of
    /// `incoming_bytes` BEFORE allocating backing storage so oversized guest
    /// requests cannot trigger multi-GiB allocations before quota rejection.
    #[inline]
    pub(crate) fn check_quota(&self, incoming_bytes: usize) -> Result<(), GcAllocError> {
        let next_objs = self
            .live_objects
            .checked_add(1)
            .ok_or(GcAllocError::QuotaExceeded)?;
        let next_bytes = self
            .live_bytes
            .checked_add(incoming_bytes)
            .ok_or(GcAllocError::QuotaExceeded)?;
        if next_objs > self.max_objects || next_bytes > self.max_bytes {
            return Err(GcAllocError::QuotaExceeded);
        }
        Ok(())
    }

    /// Computes charged byte size for a struct with `num_fields` fields.
    #[inline]
    pub(crate) const fn struct_bytes(num_fields: usize) -> usize {
        OBJECT_HEADER_BYTES.saturating_add(num_fields.saturating_mul(16))
    }

    /// Computes charged byte size for an array of `len` elements of `storage`.
    #[inline]
    pub(crate) const fn array_bytes(storage: CanonStorageType, len: usize) -> usize {
        let elem = match storage {
            CanonStorageType::Packed(PackedType::I8) => 1,
            CanonStorageType::Packed(PackedType::I16) => 2,
            CanonStorageType::Val(CanonValType::I32 | CanonValType::F32) => 4,
            CanonStorageType::Val(CanonValType::I64 | CanonValType::F64 | CanonValType::Ref(_)) => {
                8
            }
            CanonStorageType::Val(CanonValType::V128) => 16,
        };
        OBJECT_HEADER_BYTES.saturating_add(len.saturating_mul(elem))
    }

    fn alloc_raw(&mut self, obj: GcObject, is_host_extern: bool) -> Result<RawVal, GcAllocError> {
        self.check_quota(obj.bytes)?;
        let next_objs = self.live_objects + 1;
        let next_bytes = self.live_bytes + obj.bytes;

        let (slot_idx, generation) = if let Some(idx) = self.free_list.pop_front() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.obj.is_none());
            slot.marked = false;
            slot.obj = Some(obj);
            (idx, slot.generation)
        } else {
            let idx = u32::try_from(self.slots.len()).map_err(|_| GcAllocError::QuotaExceeded)?;
            self.slots.try_reserve(1).map_err(|_| GcAllocError::Oom)?;
            self.slots.push(GcSlot {
                generation: 1,
                marked: false,
                obj: Some(obj),
            });
            (idx, 1)
        };

        self.live_objects = next_objs;
        self.live_bytes = next_bytes;
        Ok(if is_host_extern {
            encode_host_extern(slot_idx, generation)
        } else {
            encode_gc_obj(slot_idx, generation)
        })
    }

    /// Maximum live byte budget enforced by this GC heap.
    #[inline]
    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Allocates a new WasmGC `struct` object.
    pub(crate) fn alloc_struct(
        &mut self,
        type_id: CanonicalTypeId,
        fields: Box<[ValSlot]>,
    ) -> Result<RawVal, GcAllocError> {
        let bytes = Self::struct_bytes(fields.len());
        self.alloc_raw(
            GcObject {
                type_id,
                bytes,
                kind: GcObjKind::Struct(fields),
            },
            false,
        )
    }

    /// Allocates a new WasmGC `array` object.
    pub(crate) fn alloc_array(
        &mut self,
        type_id: CanonicalTypeId,
        data: GcArrayData,
    ) -> Result<RawVal, GcAllocError> {
        let bytes = OBJECT_HEADER_BYTES.saturating_add(data.byte_size());
        self.alloc_raw(
            GcObject {
                type_id,
                bytes,
                kind: GcObjKind::Array(data),
            },
            false,
        )
    }

    /// Boxes a host `u64` `externref` value into a GC-managed `HostExtern` slot.
    pub(crate) fn alloc_host_extern(&mut self, value: u64) -> Result<RawVal, GcAllocError> {
        self.alloc_raw(
            GcObject {
                type_id: HOST_EXTERN_TYPE_ID,
                bytes: OBJECT_HEADER_BYTES,
                kind: GcObjKind::HostExtern(value),
            },
            true,
        )
    }

    /// Returns all currently live boxed host `externref` `u64` payloads.
    pub(crate) fn live_host_extern_ids(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for slot in &self.slots {
            if let Some(obj) = &slot.obj
                && let GcObjKind::HostExtern(id) = obj.kind
            {
                out.push(id);
            }
        }
        out
    }

    /// Resolves a live [`GcObject`] by tagged [`RawVal`], enforcing exact
    /// generation and tag match.
    #[inline]
    pub(crate) fn get(&self, raw: RawVal) -> Option<&GcObject> {
        let (slot_idx, generation) = decode_heap_handle(raw)?;
        let slot = self.slots.get(slot_idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        let obj = slot.obj.as_ref()?;
        let expect_host = (raw.as_u64() & TAG_MASK) == TAG_HOST_EXTERN;
        let actual_host = matches!(obj.kind, GcObjKind::HostExtern(_));
        if expect_host != actual_host {
            return None;
        }
        Some(obj)
    }

    /// Resolves a mutable live [`GcObject`] by tagged [`RawVal`], enforcing
    /// exact generation and tag match.
    #[inline]
    pub(crate) fn get_mut(&mut self, raw: RawVal) -> Option<&mut GcObject> {
        let (slot_idx, generation) = decode_heap_handle(raw)?;
        let slot = self.slots.get_mut(slot_idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        let obj = slot.obj.as_mut()?;
        let expect_host = (raw.as_u64() & TAG_MASK) == TAG_HOST_EXTERN;
        let actual_host = matches!(obj.kind, GcObjKind::HostExtern(_));
        if expect_host != actual_host {
            return None;
        }
        Some(obj)
    }

    /// Resolves two distinct mutable `GcObject`s (for `array.copy` between
    /// different arrays). Returns `None` if either is stale or `a == b`.
    pub(crate) fn get_two_mut(
        &mut self,
        a: RawVal,
        b: RawVal,
    ) -> Option<(&mut GcObject, &mut GcObject)> {
        let (idx_a, gen_a) = decode_gc_obj(a)?;
        let (idx_b, gen_b) = decode_gc_obj(b)?;
        if idx_a == idx_b {
            return None;
        }
        let len = self.slots.len();
        if (idx_a as usize) >= len || (idx_b as usize) >= len {
            return None;
        }
        let (slot_a, slot_b) = if idx_a < idx_b {
            let (left, right) = self.slots.split_at_mut(idx_b as usize);
            (&mut left[idx_a as usize], &mut right[0])
        } else {
            let (left, right) = self.slots.split_at_mut(idx_a as usize);
            (&mut right[0], &mut left[idx_b as usize])
        };
        if slot_a.generation != gen_a || slot_b.generation != gen_b {
            return None;
        }
        Some((slot_a.obj.as_mut()?, slot_b.obj.as_mut()?))
    }

    /// Returns `true` if `raw` refers to a currently live object (or unboxed `i31`).
    #[inline]
    pub(crate) fn is_live_ref(&self, raw: RawVal) -> bool {
        decode_i31(raw).is_some() || self.get(raw).is_some()
    }

    /// Evaluates Core 3.0 `ref.test` for `raw` against `(nullable, target_heap)`
    /// in the `Any` or `Extern` hierarchy.
    pub(crate) fn ref_matches_heap(
        &self,
        raw: RawVal,
        nullable: bool,
        target: CanonHeapType,
        registry: &TypeRegistry,
    ) -> bool {
        if raw.is_null_ref() {
            return nullable;
        }
        match target {
            CanonHeapType::Extern => true,
            CanonHeapType::NoExtern => false,
            CanonHeapType::Any => true,
            CanonHeapType::None => false,
            CanonHeapType::Eq => {
                if decode_i31(raw).is_some() {
                    return true;
                }
                matches!(
                    self.get(raw).map(|o| &o.kind),
                    Some(GcObjKind::Struct(_) | GcObjKind::Array(_))
                )
            }
            CanonHeapType::I31 => decode_i31(raw).is_some(),
            CanonHeapType::Struct => {
                matches!(self.get(raw).map(|o| &o.kind), Some(GcObjKind::Struct(_)))
            }
            CanonHeapType::Array => {
                matches!(self.get(raw).map(|o| &o.kind), Some(GcObjKind::Array(_)))
            }
            CanonHeapType::Canonical(target_cid) => {
                let Some(obj) = self.get(raw) else {
                    return false;
                };
                if obj.type_id == HOST_EXTERN_TYPE_ID {
                    return false;
                }
                registry.is_subtype_id(obj.type_id, target_cid)
            }
            // Func / Exn hierarchies are handled by the caller via Store::funcs / ExnTable.
            CanonHeapType::Func
            | CanonHeapType::NoFunc
            | CanonHeapType::Exn
            | CanonHeapType::NoExn
            | CanonHeapType::RecGroupIdx(_) => false,
        }
    }

    /// Registers an explicit host root (incrementing its pin refcount).
    pub(crate) fn root_host_raw(&mut self, raw: RawVal) -> bool {
        if decode_i31(raw).is_some() {
            return true;
        }
        if self.get(raw).is_none() {
            return false;
        }
        let entry = self.host_roots.entry(raw.as_u64()).or_insert(0);
        let Some(next) = entry.checked_add(1) else {
            return false;
        };
        *entry = next;
        true
    }

    /// Releases one explicit host root pin.
    pub(crate) fn unroot_host_raw(&mut self, raw: RawVal) -> bool {
        if decode_i31(raw).is_some() {
            return true;
        }
        let key = raw.as_u64();
        let Some(count) = self.host_roots.get_mut(&key) else {
            return false;
        };
        if *count <= 1 {
            self.host_roots.remove(&key);
        } else {
            *count -= 1;
        }
        true
    }

    #[inline]
    fn mark_slot(slots: &mut [GcSlot], mark_worklist: &mut Vec<u32>, raw: RawVal) {
        let Some((slot_idx, generation)) = decode_heap_handle(raw) else {
            return;
        };
        let Some(slot) = slots.get_mut(slot_idx as usize) else {
            return;
        };
        if slot.generation != generation || slot.marked {
            return;
        }
        if let Some(obj) = &slot.obj {
            let expect_host = (raw.as_u64() & TAG_MASK) == TAG_HOST_EXTERN;
            let actual_host = matches!(obj.kind, GcObjKind::HostExtern(_));
            if expect_host != actual_host {
                return;
            }
            slot.marked = true;
            mark_worklist.push(slot_idx);
        }
    }

    /// Begins a mark phase by clearing worklist and marking all explicit host roots.
    pub(crate) fn begin_mark(&mut self) {
        self.mark_worklist.clear();
        for &bits in self.host_roots.keys() {
            Self::mark_slot(&mut self.slots, &mut self.mark_worklist, RawVal(bits));
        }
    }

    /// Marks the GC heap object referenced by `raw`, if any, pushing its slot
    /// onto the iterative tracing worklist.
    #[inline]
    pub(crate) fn mark_raw(&mut self, raw: RawVal) {
        Self::mark_slot(&mut self.slots, &mut self.mark_worklist, raw);
    }

    /// Drains the iterative mark worklist, tracing all reachable child
    /// references using `registry`, then sweeps unreachable objects and updates
    /// the adaptive collection threshold.
    pub(crate) fn finish_mark_and_sweep(&mut self, registry: &TypeRegistry) {
        while let Some(slot_idx) = self.mark_worklist.pop() {
            self.mark_child_buf.clear();
            if let Some(obj) = self.slots[slot_idx as usize].obj.as_ref() {
                match &obj.kind {
                    GcObjKind::Struct(fields) => {
                        if let Some(st) = registry.get(obj.type_id).and_then(|e| e.as_struct()) {
                            for (field_def, slot_val) in st.fields.iter().zip(fields.iter()) {
                                if storage_may_hold_gc_ref(registry, field_def.storage) {
                                    self.mark_child_buf.push(slot_val.as_raw());
                                }
                            }
                        }
                    }
                    GcObjKind::Array(GcArrayData::Ref {
                        elems,
                        trace_refs: true,
                    }) => {
                        self.mark_child_buf.extend_from_slice(elems);
                    }
                    GcObjKind::Array(_) | GcObjKind::HostExtern(_) => {}
                }
            }
            for &raw in &self.mark_child_buf {
                Self::mark_slot(&mut self.slots, &mut self.mark_worklist, raw);
            }
        }
        self.mark_child_buf.clear();

        // Sweep phase: clear marks on live slots, reclaim unmarked slots.
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.marked {
                slot.marked = false;
                continue;
            }
            if let Some(dead) = slot.obj.take() {
                self.live_objects -= 1;
                self.live_bytes -= dead.bytes;
                if slot.generation < MAX_GC_GEN {
                    slot.generation += 1;
                    self.free_list.push_back(idx as u32);
                } else {
                    // Generation exhausted: retire slot permanently to guarantee ABA safety.
                    slot.generation = MAX_GC_GEN;
                }
            }
        }

        self.gc_cycles = self.gc_cycles.wrapping_add(1);
        // Adaptive threshold: 2x live bytes, clamped to [INITIAL, max_bytes].
        self.next_gc_bytes = self
            .live_bytes
            .saturating_mul(2)
            .max(INITIAL_GC_THRESHOLD_BYTES)
            .min(self.max_bytes.max(1024));
    }
}

/// Returns `true` if a canonical storage type can hold a GC heap handle
/// (either `Any`-hierarchy or `Extern`-hierarchy via `extern.convert_any`).
#[inline]
pub(crate) fn storage_may_hold_gc_ref(registry: &TypeRegistry, storage: CanonStorageType) -> bool {
    match storage {
        CanonStorageType::Val(CanonValType::Ref(rt)) => matches!(
            registry.top_heap_type(rt.heap),
            Some(CanonHeapType::Any | CanonHeapType::Extern)
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{
        ArrayType, CompositeType, FieldType, HeapType, RecGroup, RefType, StorageType, StructType,
        SubType, ValType,
    };

    #[test]
    fn i31_checked_wrapping_and_sign_extension() {
        assert_eq!(I31::new_i32(I31::MIN_I32).unwrap().get_i32(), I31::MIN_I32);
        assert_eq!(I31::new_i32(I31::MAX_I32).unwrap().get_i32(), I31::MAX_I32);
        assert_eq!(I31::new_i32(I31::MIN_I32 - 1), None);
        assert_eq!(I31::new_i32(I31::MAX_I32 + 1), None);

        assert_eq!(I31::new_u32(0).unwrap().get_u32(), 0);
        assert_eq!(I31::new_u32(I31::MAX_U32).unwrap().get_u32(), I31::MAX_U32);
        assert_eq!(I31::new_u32(I31::MAX_U32 + 1), None);

        let neg_one = I31::wrapping_i32(-1);
        assert_eq!(neg_one.get_i32(), -1);
        assert_eq!(neg_one.get_u32(), 0x7FFF_FFFF);
        assert_eq!(decode_i31(neg_one.to_raw()), Some(neg_one));
        assert!(!neg_one.to_raw().is_null_ref());
    }

    #[test]
    fn gc_heap_collects_cycles_and_rejects_stale_generations() {
        // Recursive struct node: (struct (field (mut (ref null 0))))
        let mut reg = TypeRegistry::new();
        let ids = reg
            .register_rec_groups(&[RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: vec![],
                    composite: CompositeType::Struct(StructType {
                        fields: vec![FieldType {
                            storage: StorageType::Val(ValType::Ref(RefType::new(
                                true,
                                HeapType::Concrete(0),
                            ))),
                            mutable: true,
                        }],
                    }),
                }],
            }])
            .unwrap();
        let node_ty = ids[0];

        let mut heap = GcHeap::new(1024, 1024 * 1024);
        // Allocate a cyclic pair A <-> B and a rooted node R.
        let a = heap
            .alloc_struct(node_ty, vec![ValSlot::from_raw(RawVal::NULL_REF)].into())
            .unwrap();
        let b = heap
            .alloc_struct(node_ty, vec![ValSlot::from_raw(a)].into())
            .unwrap();
        if let GcObjKind::Struct(fields) = &mut heap.get_mut(a).unwrap().kind {
            fields[0] = ValSlot::from_raw(b);
        }
        let r = heap
            .alloc_struct(node_ty, vec![ValSlot::from_raw(RawVal::NULL_REF)].into())
            .unwrap();
        assert!(heap.root_host_raw(r));
        assert_eq!(heap.live_objects(), 3);

        // Collect: A <-> B cycle is unreachable and collected; R survives!
        heap.begin_mark();
        heap.finish_mark_and_sweep(&reg);
        assert_eq!(heap.live_objects(), 1);
        assert!(heap.get(r).is_some());
        assert!(heap.get(a).is_none());
        assert!(heap.get(b).is_none());

        // Re-allocating reuses slot with bumped generation; stale `a` still rejected!
        let c = heap
            .alloc_struct(node_ty, vec![ValSlot::from_raw(RawVal::NULL_REF)].into())
            .unwrap();
        assert_ne!(a, c);
        assert!(heap.get(a).is_none());
        assert!(heap.get(c).is_some());

        // Unroot R and collect everything.
        assert!(heap.unroot_host_raw(r));
        heap.begin_mark();
        heap.finish_mark_and_sweep(&reg);
        assert_eq!(heap.live_objects(), 0);
        assert_eq!(heap.live_bytes(), 0);
    }

    #[test]
    fn gc_heap_enforces_quotas_and_array_operations() {
        let mut reg = TypeRegistry::new();
        let ids = reg
            .register_rec_groups(&[RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: vec![],
                    composite: CompositeType::Array(ArrayType {
                        element: FieldType {
                            storage: StorageType::Packed(PackedType::I8),
                            mutable: true,
                        },
                    }),
                }],
            }])
            .unwrap();
        let arr_ty = ids[0];

        let mut heap = GcHeap::new(2, 128);
        let data = GcArrayData::new_filled(
            CanonStorageType::Packed(PackedType::I8),
            4,
            ValSlot::from_u64(0xFE),
            false,
        )
        .unwrap();
        let r1 = heap.alloc_array(arr_ty, data.clone()).unwrap();
        let r2 = heap.alloc_array(arr_ty, data.clone()).unwrap();
        // 3rd object hits max_objects = 2 quota.
        assert_eq!(
            heap.alloc_array(arr_ty, data),
            Err(GcAllocError::QuotaExceeded)
        );

        let GcObjKind::Array(arr) = &heap.get(r1).unwrap().kind else {
            panic!("expected array");
        };
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get_packed_s(0), Some(-2));
        assert_eq!(arr.get_packed_u(0), Some(254));
        assert!(heap.get(r2).is_some());
    }
}
