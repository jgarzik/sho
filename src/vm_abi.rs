//! Leaf low-level VM ABI value slot types (`RawVal`, `ValSlot`, `NULL_REF`)
//! shared across `gc`, `runtime`, `compile`, `cranelift`, and `aot` without
//! introducing upward dependencies into `runtime`.

/// Strongly-typed raw 64-bit WebAssembly ABI slot value used for reference
/// tables and scalar slots.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawVal(pub u64);

impl RawVal {
    /// Zero-initialized numeric slot.
    pub const ZERO: Self = Self(0);

    /// Sentinel value representing a null `funcref`, `externref`, or `exnref` in 64-bit slots.
    pub const NULL_REF: Self = Self(u64::MAX);

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_null_ref(self) -> bool {
        self.0 == Self::NULL_REF.0
    }
}

/// 16-byte aligned ABI slot capable of storing any WebAssembly value including `v128`.
///
/// For all scalar and reference types, the low 64 bits (`lo`) hold the [`RawVal`]
/// representation and `hi` is zero.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValSlot {
    pub lo: u64,
    pub hi: u64,
}

impl ValSlot {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self { lo: v, hi: 0 }
    }

    #[inline]
    pub const fn from_raw(raw: RawVal) -> Self {
        Self {
            lo: raw.as_u64(),
            hi: 0,
        }
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
        }
    }

    #[inline]
    pub const fn as_raw(self) -> RawVal {
        RawVal(self.lo)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.lo
    }

    #[inline]
    pub const fn as_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }
}

/// Sentinel value representing a null `funcref` or `externref` in 64-bit slots.
pub const NULL_REF: u64 = RawVal::NULL_REF.as_u64();
