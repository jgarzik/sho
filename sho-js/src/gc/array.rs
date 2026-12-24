//! Compact `#[repr(C)]` slot vectors and unboxed/boxed `JsArray` backing storage.

use crate::value::JsValue;

/// used by [`JsEnv::slots`] for direct linear-memory closure cell indexing.
#[repr(C)]
pub struct JsSlotVec {
    pub(super) ptr: *mut JsValue,
    len: usize,
    cap: usize,
}

// SAFETY: `JsSlotVec` owns its heap allocation exclusively, identical to `Vec<JsValue>`.
unsafe impl Send for JsSlotVec {}
// SAFETY: `JsSlotVec` owns its backing allocation exclusively and contains only
// plain `JsValue` bits with no interior mutability.
unsafe impl Sync for JsSlotVec {}

struct JsSlotVecMutGuard<'a> {
    arr: &'a mut JsSlotVec,
    vec: std::mem::ManuallyDrop<Vec<JsValue>>,
}

impl<'a> Drop for JsSlotVecMutGuard<'a> {
    #[inline]
    fn drop(&mut self) {
        self.arr.ptr = self.vec.as_mut_ptr();
        self.arr.len = self.vec.len();
        self.arr.cap = self.vec.capacity();
    }
}

impl JsSlotVec {
    #[inline]
    pub fn new() -> Self {
        Self::from(Vec::new())
    }

    #[inline]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        // SAFETY: `(self.ptr, self.len, self.cap)` always came from a live `Vec<JsValue>`.
        let vec = unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) };
        self.ptr = std::ptr::NonNull::dangling().as_ptr();
        self.len = 0;
        self.cap = 0;
        let mut guard = JsSlotVecMutGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    pub fn as_slice(&self) -> &[JsValue] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized `JsValue` elements.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [JsValue] {
        // SAFETY: `self.ptr` is exclusively owned and valid for `self.len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn push(&mut self, val: JsValue) {
        self.with_vec_mut(|v| v.push(val));
    }
}

impl Default for JsSlotVec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl From<Vec<JsValue>> for JsSlotVec {
    #[inline]
    fn from(vec: Vec<JsValue>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
            cap: vec.capacity(),
        }
    }
}

impl Clone for JsSlotVec {
    #[inline]
    fn clone(&self) -> Self {
        Self::from(self.as_slice().to_vec())
    }
}

impl std::fmt::Debug for JsSlotVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl Drop for JsSlotVec {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `(self.ptr, self.len, self.cap)` always came from a live `Vec<JsValue>`.
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
        }
    }
}

impl std::ops::Deref for JsSlotVec {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for JsSlotVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a JsSlotVec {
    type Item = &'a JsValue;
    type IntoIter = std::slice::Iter<'a, JsValue>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Dense [`JsArray`] backing representation tags stored at `JsArray::elem_kind`.
pub const ARRAY_ELEM_BOXED: u8 = 0;
pub const ARRAY_ELEM_I32: u8 = 1;
pub const ARRAY_ELEM_F64: u8 = 2;

#[inline]
fn canonical_f64(f: f64) -> f64 {
    if f.is_nan() {
        f64::from_bits(0x7ff8_0000_0000_0000)
    } else {
        f
    }
}

/// Owned `#[repr(C)]` dense JS array backing buffer with guaranteed
/// `(ptr, len, cap, elem_kind)` layout so inline compiled JS-to-WASM element
/// GET/SET, `push`, and `.length` fast paths can index dense `i32` (`4 B`),
/// `f64` (`8 B`), or NaN-boxed `JsValue` (`8 B`) buffers directly.
///
/// Empty arrays start in `ARRAY_ELEM_I32` mode and transition monotonically
/// (`I32 -> F64 -> BOXED`) on non-i32 numeric writes, non-numeric writes, or
/// hole creation, keeping numeric arrays hole-free and zero-cost for GC tracing.
#[repr(C)]
/// Error returned by [`JsArray::try_reserve`] when an allocation exceeds
/// [`JsArray::MAX_DENSE_LEN`] or the host allocator cannot reserve capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrayReserveError;

pub struct JsArray {
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
    pub(super) cap: usize,
    pub(super) elem_kind: u8,
}

// SAFETY: `JsArray` owns its heap allocation exclusively, identical to `Vec<T>`.
unsafe impl Send for JsArray {}
// SAFETY: `JsArray` owns its typed backing buffer exclusively and mutates only
// through `&mut self`.
unsafe impl Sync for JsArray {}

struct TypedVecGuard<'a, T> {
    arr: &'a mut JsArray,
    vec: std::mem::ManuallyDrop<Vec<T>>,
}

impl<'a, T> Drop for TypedVecGuard<'a, T> {
    #[inline]
    fn drop(&mut self) {
        self.arr.ptr = self.vec.as_mut_ptr().cast::<u8>();
        self.arr.len = self.vec.len();
        self.arr.cap = self.vec.capacity();
    }
}

impl JsArray {
    #[inline]
    pub fn new() -> Self {
        Self::from_i32_vec(Vec::new())
    }

    #[inline]
    pub fn from_i32_vec(vec: Vec<i32>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_I32,
        }
    }

    #[inline]
    pub fn from_f64_vec(vec: Vec<f64>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_F64,
        }
    }

    #[inline]
    pub fn from_boxed_vec(vec: Vec<JsValue>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_BOXED,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn elem_kind(&self) -> u8 {
        self.elem_kind
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        let elem_size = if self.elem_kind == ARRAY_ELEM_I32 {
            4
        } else {
            8
        };
        self.cap.saturating_mul(elem_size)
    }

    #[inline]
    fn with_i32_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<i32>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_I32);
        // SAFETY: `elem_kind == ARRAY_ELEM_I32` guarantees `(ptr, len, cap)` came from `Vec<i32>`.
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    fn with_f64_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<f64>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_F64);
        // SAFETY: `elem_kind == ARRAY_ELEM_F64` guarantees `(ptr, len, cap)` came from `Vec<f64>`.
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<f64>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<f64>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    fn with_boxed_raw_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_BOXED);
        // SAFETY: `elem_kind == ARRAY_ELEM_BOXED` guarantees `(ptr, len, cap)` came from `Vec<JsValue>`.
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<JsValue>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<JsValue>::dangling()
            .as_ptr()
            .cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    /// Transitions `ARRAY_ELEM_I32` -> `ARRAY_ELEM_F64` in place (unwind-safe).
    #[cold]
    fn transition_i32_to_f64(&mut self) {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_I32);
        // SAFETY: `elem_kind == ARRAY_ELEM_I32` guarantees `(ptr, len, cap)` came from `Vec<i32>`.
        let old = unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
        // Clear fields immediately so `JsArray::drop` cannot double-free `old` if
        // `Vec::with_capacity` unwinds (keep properly aligned dangling ptr for `i32`).
        self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut out = Vec::with_capacity(old.capacity().max(old.len()));
        for x in old {
            out.push(f64::from(x));
        }
        let mut out = std::mem::ManuallyDrop::new(out);
        self.ptr = out.as_mut_ptr().cast::<u8>();
        self.len = out.len();
        self.cap = out.capacity();
        self.elem_kind = ARRAY_ELEM_F64;
    }

    /// Transitions `ARRAY_ELEM_I32` or `ARRAY_ELEM_F64` -> `ARRAY_ELEM_BOXED`
    /// in place (unwind-safe).
    #[cold]
    pub fn ensure_boxed_mode(&mut self) {
        match self.elem_kind {
            ARRAY_ELEM_BOXED => {}
            ARRAY_ELEM_I32 => {
                // SAFETY: `elem_kind == ARRAY_ELEM_I32` guarantees `(ptr, len, cap)` came from `Vec<i32>`.
                let old =
                    unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
                self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
                self.len = 0;
                self.cap = 0;
                let mut out = Vec::with_capacity(old.capacity().max(old.len()));
                for x in old {
                    out.push(JsValue::from_i32(x));
                }
                let mut out = std::mem::ManuallyDrop::new(out);
                self.ptr = out.as_mut_ptr().cast::<u8>();
                self.len = out.len();
                self.cap = out.capacity();
                self.elem_kind = ARRAY_ELEM_BOXED;
            }
            ARRAY_ELEM_F64 => {
                // SAFETY: `elem_kind == ARRAY_ELEM_F64` guarantees `(ptr, len, cap)` came from `Vec<f64>`.
                let old =
                    unsafe { Vec::from_raw_parts(self.ptr.cast::<f64>(), self.len, self.cap) };
                self.ptr = std::ptr::NonNull::<f64>::dangling().as_ptr().cast::<u8>();
                self.len = 0;
                self.cap = 0;
                let mut out = Vec::with_capacity(old.capacity().max(old.len()));
                for x in old {
                    out.push(JsValue::from_number(x));
                }
                let mut out = std::mem::ManuallyDrop::new(out);
                self.ptr = out.as_mut_ptr().cast::<u8>();
                self.len = out.len();
                self.cap = out.capacity();
                self.elem_kind = ARRAY_ELEM_BOXED;
            }
            _ => unreachable!(),
        }
    }

    /// Returns `Some(&[JsValue])` iff this array is in boxed mode (`None` for
    /// unboxed `i32`/`f64` arrays, allowing O(1) GC trace skipping).
    #[inline]
    pub fn as_boxed_slice(&self) -> Option<&[JsValue]> {
        if self.elem_kind == ARRAY_ELEM_BOXED {
            // SAFETY: `elem_kind == ARRAY_ELEM_BOXED` guarantees `ptr` points to `len` initialized `JsValue`s.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<JsValue>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        if self.elem_kind == ARRAY_ELEM_I32 {
            // SAFETY: `elem_kind == ARRAY_ELEM_I32` guarantees `ptr` points to `len` initialized `i32`s.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<i32>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        if self.elem_kind == ARRAY_ELEM_F64 {
            // SAFETY: `elem_kind == ARRAY_ELEM_F64` guarantees `ptr` points to `len` initialized `f64`s.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<f64>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn ensure_boxed_slice_mut(&mut self) -> &mut [JsValue] {
        self.ensure_boxed_mode();
        // SAFETY: `ensure_boxed_mode` establishes `ARRAY_ELEM_BOXED` with `len` initialized `JsValue`s.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<JsValue>(), self.len) }
    }

    #[inline]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        self.ensure_boxed_mode();
        self.with_boxed_raw_mut(f)
    }

    #[inline]
    pub fn get_val(&self, idx: usize) -> Option<JsValue> {
        if idx >= self.len {
            return None;
        }
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                // SAFETY: `idx < self.len` was checked above and `elem_kind == ARRAY_ELEM_I32`.
                let v = unsafe { *self.ptr.cast::<i32>().add(idx) };
                Some(JsValue::from_i32(v))
            }
            ARRAY_ELEM_F64 => {
                // SAFETY: `idx < self.len` was checked above and `elem_kind == ARRAY_ELEM_F64`.
                let v = unsafe { *self.ptr.cast::<f64>().add(idx) };
                Some(JsValue::from_bits(v.to_bits()))
            }
            // SAFETY: `idx < self.len` was checked above and `elem_kind == ARRAY_ELEM_BOXED`.
            ARRAY_ELEM_BOXED => Some(unsafe { *self.ptr.cast::<JsValue>().add(idx) }),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn set_val(&mut self, idx: usize, val: JsValue) {
        assert!(idx < self.len, "JsArray index out of bounds");
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = val.as_i32_exact() {
                    // SAFETY: `idx < self.len` asserted above and `elem_kind == ARRAY_ELEM_I32`.
                    unsafe { self.ptr.cast::<i32>().add(idx).write(n) };
                } else if let Some(f) = val.as_number() {
                    self.transition_i32_to_f64();
                    // SAFETY: `idx < self.len` asserted above and storage is now `ARRAY_ELEM_F64`.
                    unsafe { self.ptr.cast::<f64>().add(idx).write(canonical_f64(f)) };
                } else {
                    self.ensure_boxed_mode();
                    // SAFETY: `idx < self.len` asserted above and storage is now `ARRAY_ELEM_BOXED`.
                    unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = val.as_number() {
                    // SAFETY: `idx < self.len` asserted above and `elem_kind == ARRAY_ELEM_F64`.
                    unsafe { self.ptr.cast::<f64>().add(idx).write(canonical_f64(f)) };
                } else {
                    self.ensure_boxed_mode();
                    // SAFETY: `idx < self.len` asserted above and storage is now `ARRAY_ELEM_BOXED`.
                    unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
                }
            }
            ARRAY_ELEM_BOXED => {
                // SAFETY: `idx < self.len` asserted above and `elem_kind == ARRAY_ELEM_BOXED`.
                unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn push(&mut self, val: JsValue) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = val.as_i32_exact() {
                    if self.len < self.cap {
                        // SAFETY: `self.len < self.cap` guarantees the spare `i32` slot is in bounds.
                        unsafe { self.ptr.cast::<i32>().add(self.len).write(n) };
                        self.len += 1;
                    } else {
                        self.with_i32_vec_mut(|v| v.push(n));
                    }
                } else if let Some(f) = val.as_number() {
                    self.transition_i32_to_f64();
                    self.with_f64_vec_mut(|v| v.push(canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = val.as_number() {
                    let cf = canonical_f64(f);
                    if self.len < self.cap {
                        // SAFETY: `self.len < self.cap` guarantees the spare `f64` slot is in bounds.
                        unsafe { self.ptr.cast::<f64>().add(self.len).write(cf) };
                        self.len += 1;
                    } else {
                        self.with_f64_vec_mut(|v| v.push(cf));
                    }
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            ARRAY_ELEM_BOXED => {
                if self.len < self.cap {
                    // SAFETY: `self.len < self.cap` guarantees the spare `JsValue` slot is in bounds.
                    unsafe { self.ptr.cast::<JsValue>().add(self.len).write(val) };
                    self.len += 1;
                } else {
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<JsValue> {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(Vec::pop).map(JsValue::from_i32),
            ARRAY_ELEM_F64 => self
                .with_f64_vec_mut(Vec::pop)
                .map(|f| JsValue::from_bits(f.to_bits())),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(Vec::pop),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, fill: JsValue) {
        if new_len <= self.len {
            self.truncate(new_len);
            return;
        }
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = fill.as_i32_exact() {
                    self.with_i32_vec_mut(|v| v.resize(new_len, n));
                } else if let Some(f) = fill.as_number() {
                    self.transition_i32_to_f64();
                    self.with_f64_vec_mut(|v| v.resize(new_len, canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = fill.as_number() {
                    self.with_f64_vec_mut(|v| v.resize(new_len, canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
                }
            }
            ARRAY_ELEM_BOXED => {
                self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.truncate(new_len)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.truncate(new_len)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.truncate(new_len)),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(Vec::clear),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(Vec::clear),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(Vec::clear),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn reverse(&mut self) {
        match self.elem_kind {
            // SAFETY: `elem_kind == ARRAY_ELEM_I32` guarantees `ptr` points to `len` initialized `i32`s.
            ARRAY_ELEM_I32 => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<i32>(), self.len).reverse();
            },
            // SAFETY: `elem_kind == ARRAY_ELEM_F64` guarantees `ptr` points to `len` initialized `f64`s.
            ARRAY_ELEM_F64 => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<f64>(), self.len).reverse();
            },
            // SAFETY: `elem_kind == ARRAY_ELEM_BOXED` guarantees `ptr` points to `len` initialized `JsValue`s.
            ARRAY_ELEM_BOXED => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<JsValue>(), self.len).reverse();
            },
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.reserve(additional)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.reserve(additional)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.reserve(additional)),
            _ => unreachable!(),
        }
    }

    /// Maximum dense array backing length (32M elements, <= 256 MiB) so
    /// untrusted 64-bit scripts cannot trigger Linux overcommit / OOM kills
    /// with sparse-index assignments like `a[2147483647] = 1`.
    pub const MAX_DENSE_LEN: usize = 33_554_432;

    #[inline]
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), ArrayReserveError> {
        if self
            .len()
            .checked_add(additional)
            .is_none_or(|n| n > Self::MAX_DENSE_LEN)
        {
            return Err(ArrayReserveError);
        }
        let res = match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.try_reserve(additional)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.try_reserve(additional)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.try_reserve(additional)),
            _ => unreachable!(),
        };
        res.map_err(|_| ArrayReserveError)
    }

    #[inline]
    pub fn extend_from_slice(&mut self, other: &[JsValue]) {
        for &v in other {
            self.push(v);
        }
    }

    #[inline]
    pub fn insert(&mut self, index: usize, val: JsValue) {
        self.with_vec_mut(|v| v.insert(index, val));
    }

    #[inline]
    pub fn remove(&mut self, index: usize) -> JsValue {
        match self.elem_kind {
            ARRAY_ELEM_I32 => JsValue::from_i32(self.with_i32_vec_mut(|v| v.remove(index))),
            ARRAY_ELEM_F64 => {
                let f = self.with_f64_vec_mut(|v| v.remove(index));
                JsValue::from_bits(f.to_bits())
            }
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.remove(index)),
            _ => unreachable!(),
        }
    }

    pub fn to_boxed_vec(&self) -> Vec<JsValue> {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self
                .as_i32_slice()
                .unwrap()
                .iter()
                .map(|&x| JsValue::from_i32(x))
                .collect(),
            ARRAY_ELEM_F64 => self
                .as_f64_slice()
                .unwrap()
                .iter()
                .map(|&x| JsValue::from_bits(x.to_bits()))
                .collect(),
            ARRAY_ELEM_BOXED => self.as_boxed_slice().unwrap().to_vec(),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn with_capacity_i32(cap: usize) -> Self {
        Self::from_i32_vec(Vec::with_capacity(cap))
    }

    #[inline]
    pub fn from_dense_slice(slice: &[JsValue]) -> Self {
        if slice.is_empty() {
            return Self::new();
        }
        let mut all_i32 = true;
        let mut all_num = true;
        for &v in slice {
            if v.as_i32_exact().is_none() {
                all_i32 = false;
                if v.as_number().is_none() {
                    all_num = false;
                    break;
                }
            }
        }
        if all_i32 {
            let mut out = Vec::with_capacity(slice.len());
            for &v in slice {
                out.push(v.as_i32_exact().unwrap());
            }
            Self::from_i32_vec(out)
        } else if all_num {
            let mut out = Vec::with_capacity(slice.len());
            for &v in slice {
                out.push(canonical_f64(v.as_number().unwrap()));
            }
            Self::from_f64_vec(out)
        } else {
            Self::from_boxed_vec(slice.to_vec())
        }
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<JsValue> {
        self.to_boxed_vec()
    }

    #[inline]
    pub fn iter_vals(&self) -> JsArrayIter<'_> {
        JsArrayIter {
            arr: self,
            idx: 0,
            end: self.len,
        }
    }
}

pub struct JsArrayIter<'a> {
    arr: &'a JsArray,
    idx: usize,
    end: usize,
}

impl Iterator for JsArrayIter<'_> {
    type Item = JsValue;

    #[inline]
    fn next(&mut self) -> Option<JsValue> {
        if self.idx >= self.end {
            return None;
        }
        let v = self.arr.get_val(self.idx);
        self.idx += 1;
        v
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for JsArrayIter<'_> {}

impl Default for JsArray {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl From<Vec<JsValue>> for JsArray {
    #[inline]
    fn from(vec: Vec<JsValue>) -> Self {
        if vec.is_empty() {
            Self::new()
        } else {
            Self::from_boxed_vec(vec)
        }
    }
}

impl Clone for JsArray {
    #[inline]
    fn clone(&self) -> Self {
        match self.elem_kind {
            ARRAY_ELEM_I32 => Self::from_i32_vec(self.as_i32_slice().unwrap().to_vec()),
            ARRAY_ELEM_F64 => Self::from_f64_vec(self.as_f64_slice().unwrap().to_vec()),
            ARRAY_ELEM_BOXED => Self::from_boxed_vec(self.as_boxed_slice().unwrap().to_vec()),
            _ => unreachable!(),
        }
    }
}

impl std::fmt::Debug for JsArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.to_boxed_vec().fmt(f)
    }
}

impl Drop for JsArray {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `(ptr, len, cap)` always matches the owning `Vec<T>` for `self.elem_kind`
        // (or a dangling 0-cap pointer when empty/already taken).
        unsafe {
            match self.elem_kind {
                ARRAY_ELEM_I32 => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<i32>(),
                        self.len,
                        self.cap,
                    ));
                }
                ARRAY_ELEM_F64 => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<f64>(),
                        self.len,
                        self.cap,
                    ));
                }
                ARRAY_ELEM_BOXED => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<JsValue>(),
                        self.len,
                        self.cap,
                    ));
                }
                _ => unreachable!(),
            }
        }
    }
}
