//! Dense typed arenas (`ObjectArena`, `EnvArena`, `StringArena`, `TypedArena`)
//! and the linear-memory GC [`ShadowStack`].

use crate::js_string::JsString;
use crate::value::{GcRef, JsValue};

use crate::gc::SHADOW_STACK_CAPACITY;
use crate::gc::object::{JsEnv, JsObject};

/// Fixed-base virtual-slab-backed dense slot storage for native x86-64 GC
/// arenas: `as_ptr()` never moves across growth, and uncommitted tail pages
/// remain `PROT_NONE` guard pages.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct FixedSlabVec<T> {
    slab: shoken::jit::VirtualSlab,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> FixedSlabVec<T> {
    fn reserve(reserve_bytes: usize, initial_cap: usize) -> Self {
        debug_assert!(std::mem::align_of::<T>() <= 4096);
        let mut slab =
            shoken::jit::VirtualSlab::reserve(reserve_bytes).expect("reserve GC arena VirtualSlab");
        if initial_cap > 0 {
            let init_bytes = initial_cap.saturating_mul(std::mem::size_of::<T>());
            let _ = slab.ensure_committed(init_bytes.min(slab.reserved_bytes()));
        }
        Self {
            slab,
            len: 0,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    fn base_typed(&self) -> *mut T {
        self.slab.base_ptr().cast::<T>()
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const T {
        self.base_typed()
    }

    #[inline]
    pub(super) fn push(&mut self, val: T) {
        let next_len = self.len + 1;
        let need_bytes = next_len
            .checked_mul(std::mem::size_of::<T>())
            .expect("GC arena byte size overflow");
        self.slab
            .ensure_committed(need_bytes)
            .expect("GC arena VirtualSlab exhausted");
        // SAFETY: `self.len * size_of::<T>() + size_of::<T>() <= committed`,
        // `base_typed()` is page-aligned (>= align_of::<T>()), and slot `self.len`
        // is uninitialized.
        unsafe {
            self.base_typed().add(self.len).write(val);
        }
        self.len = next_len;
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> std::ops::Deref for FixedSlabVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `[0..self.len)` are initialized and committed inside `self.slab`.
            unsafe { std::slice::from_raw_parts(self.base_typed(), self.len) }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> std::ops::DerefMut for FixedSlabVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `[0..self.len)` are exclusively owned, initialized, and committed.
            unsafe { std::slice::from_raw_parts_mut(self.base_typed(), self.len) }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a, T> IntoIterator for &'a FixedSlabVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a, T> IntoIterator for &'a mut FixedSlabVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> Drop for FixedSlabVec<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            let ptr = self.base_typed();
            let len = self.len;
            self.len = 0;
            // SAFETY: Every slot in `[0..len)` was initialized by `push` and
            // has not been dropped yet; `self.slab` remains mapped until after this drop.
            unsafe {
                std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(ptr, len));
            }
        }
    }
}

/// Power-of-two-aligned environment slot so compiled code indexes
/// `envs_ptr + (id << ENV_SLOT_SHIFT)` directly with zero helper calls.
#[cfg_attr(target_arch = "wasm32", repr(C, align(64)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(128)))]
pub(super) struct EnvArenaSlot {
    pub(super) val: JsEnv,
}

/// Dense `JsEnv` arena keeping `fast_ptr` at offset 0 for direct memory
/// closure reads/writes from compiled JS code.
#[repr(C)]
pub(super) struct EnvArena {
    pub(super) fast_ptr: usize,
    #[cfg(target_arch = "wasm32")]
    pub(super) slots: Vec<EnvArenaSlot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) slots: FixedSlabVec<EnvArenaSlot>,
    pub(super) free: Vec<u32>,
    pub(super) live_count: usize,
}

impl EnvArena {
    pub(super) fn with_capacity(cap: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        let slots = Vec::with_capacity(cap);
        #[cfg(not(target_arch = "wasm32"))]
        let slots = FixedSlabVec::reserve(64 * 1024 * 1024, cap);
        let fast_ptr = slots.as_ptr() as usize;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    pub(super) fn alloc(&mut self, mut val: JsEnv) -> GcRef {
        val.gc_live = true;
        val.gc_marked = false;
        val.gc_old = false;
        val.gc_barrier = 0;
        self.live_count += 1;
        if let Some(id) = self.free.pop() {
            self.slots[id as usize].val = val;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(EnvArenaSlot { val });
            self.fast_ptr = self.slots.as_ptr() as usize;
            GcRef(id)
        }
    }

    #[inline]
    pub(super) fn get(&self, r: GcRef) -> &JsEnv {
        let env = &self.slots[r.0 as usize].val;
        debug_assert!(env.gc_live, "dangling JsEnv GcRef");
        env
    }

    #[inline]
    pub(super) fn get_mut(&mut self, r: GcRef) -> &mut JsEnv {
        let env = &mut self.slots[r.0 as usize].val;
        debug_assert!(env.gc_live, "dangling JsEnv GcRef");
        env
    }

    #[inline]
    pub(super) fn get_opt(&self, r: GcRef) -> Option<&JsEnv> {
        let env = &self.slots.get(r.0 as usize)?.val;
        env.gc_live.then_some(env)
    }

    #[inline]
    pub(super) fn get_opt_mut(&mut self, r: GcRef) -> Option<&mut JsEnv> {
        let env = &mut self.slots.get_mut(r.0 as usize)?.val;
        env.gc_live.then_some(env)
    }

    #[inline]
    pub(super) fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.val.gc_live)
    }

    #[inline]
    pub(super) fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_marked)
    }

    #[inline]
    pub(super) fn is_old(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_old)
    }

    #[inline]
    pub(super) fn is_alive_minor(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && (s.val.gc_old || s.val.gc_marked))
    }

    #[inline]
    pub(super) fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn mark_young(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_old
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }

    pub(super) fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.val.gc_live {
                if slot.val.gc_marked {
                    slot.val.gc_marked = false;
                    slot.val.gc_old = true;
                    slot.val.gc_barrier = 1;
                } else {
                    slot.val = JsEnv::dead_empty();
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }

    pub(super) fn sweep_young(&mut self, young: &mut Vec<u32>) -> (usize, usize) {
        let mut freed = 0usize;
        let mut promoted = 0usize;
        for id in young.drain(..) {
            let slot = &mut self.slots[id as usize];
            if !slot.val.gc_live {
                continue;
            }
            if slot.val.gc_marked {
                slot.val.gc_marked = false;
                slot.val.gc_old = true;
                slot.val.gc_barrier = 1;
                promoted += 1;
            } else {
                slot.val = JsEnv::dead_empty();
                self.free.push(id);
                self.live_count -= 1;
                freed += 1;
            }
        }
        (freed, promoted)
    }
}

/// Power-of-two-aligned object slot so compiled inline ICs index
/// `objects_ptr + (id << OBJ_SLOT_SHIFT)` directly with zero helper call.
#[cfg_attr(target_arch = "wasm32", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(256)))]
pub(super) struct ObjectArenaSlot {
    pub(super) val: JsObject,
}

/// Specialized dense object arena keeping `fast_ptr` at offset 0 for direct
/// memory reads from compiled inline property caches.
#[repr(C)]
pub(super) struct ObjectArena {
    pub(super) fast_ptr: usize,
    #[cfg(target_arch = "wasm32")]
    pub(super) slots: Vec<ObjectArenaSlot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) slots: FixedSlabVec<ObjectArenaSlot>,
    pub(super) free: Vec<u32>,
    pub(super) live_count: usize,
}

impl ObjectArena {
    pub(super) fn with_capacity(cap: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        let slots = Vec::with_capacity(cap);
        #[cfg(not(target_arch = "wasm32"))]
        let slots = FixedSlabVec::reserve(512 * 1024 * 1024, cap);
        let fast_ptr = slots.as_ptr() as usize;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    pub(super) fn alloc(&mut self, mut val: JsObject) -> GcRef {
        val.gc_live = true;
        val.gc_marked = false;
        val.gc_old = false;
        val.gc_barrier = 0;
        self.live_count += 1;
        if let Some(id) = self.free.pop() {
            self.slots[id as usize].val = val;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(ObjectArenaSlot { val });
            self.fast_ptr = self.slots.as_ptr() as usize;
            GcRef(id)
        }
    }

    #[inline]
    pub(super) fn get(&self, r: GcRef) -> &JsObject {
        let obj = &self.slots[r.0 as usize].val;
        debug_assert!(obj.gc_live, "dangling GcRef");
        obj
    }

    #[inline]
    pub(super) fn get_mut(&mut self, r: GcRef) -> &mut JsObject {
        let obj = &mut self.slots[r.0 as usize].val;
        debug_assert!(obj.gc_live, "dangling GcRef");
        obj
    }

    #[inline]
    pub(super) fn get_opt(&self, r: GcRef) -> Option<&JsObject> {
        let obj = &self.slots.get(r.0 as usize)?.val;
        obj.gc_live.then_some(obj)
    }

    #[inline]
    pub(super) fn get_opt_mut(&mut self, r: GcRef) -> Option<&mut JsObject> {
        let obj = &mut self.slots.get_mut(r.0 as usize)?.val;
        obj.gc_live.then_some(obj)
    }

    #[inline]
    pub(super) fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.val.gc_live)
    }

    #[inline]
    pub(super) fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_marked)
    }

    #[inline]
    pub(super) fn is_old(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_old)
    }

    #[inline]
    pub(super) fn is_alive_minor(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && (s.val.gc_old || s.val.gc_marked))
    }

    #[inline]
    pub(super) fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn mark_young(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_old
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }
}

/// Power-of-two-aligned string slot exposing `(data_ptr, len, is_utf16)`
/// directly to inline `String.length` and `String.prototype.charCodeAt`.
#[cfg_attr(target_arch = "wasm32", repr(C, align(32)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
pub(super) struct StringArenaSlot {
    pub(super) data_ptr: usize,
    pub(super) len: u32,
    pub(super) is_utf16: u8,
    live: bool,
    marked: bool,
    old: bool,
    val: JsString,
}

impl StringArenaSlot {
    #[inline]
    pub(super) fn new_live(val: JsString) -> Self {
        let (data_ptr, len, is_utf16) = val.raw_header();
        Self {
            data_ptr,
            len,
            is_utf16,
            live: true,
            marked: false,
            old: false,
            val,
        }
    }

    #[inline]
    pub(super) fn dead_empty() -> Self {
        Self {
            data_ptr: 0,
            len: 0,
            is_utf16: 0,
            live: false,
            marked: false,
            old: false,
            val: JsString::empty(),
        }
    }
}

/// Specialized dense string arena keeping `fast_ptr` at offset 0 for direct
/// memory reads from compiled string fast paths.
#[repr(C)]
pub(super) struct StringArena {
    pub(super) fast_ptr: usize,
    #[cfg(target_arch = "wasm32")]
    pub(super) slots: Vec<StringArenaSlot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) slots: FixedSlabVec<StringArenaSlot>,
    pub(super) free: Vec<u32>,
    pub(super) live_count: usize,
}

impl StringArena {
    pub(super) fn with_capacity(cap: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        let slots = Vec::with_capacity(cap);
        #[cfg(not(target_arch = "wasm32"))]
        let slots = FixedSlabVec::reserve(256 * 1024 * 1024, cap);
        let fast_ptr = slots.as_ptr() as usize;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    pub(super) fn alloc(&mut self, val: JsString) -> GcRef {
        self.live_count += 1;
        let slot = StringArenaSlot::new_live(val);
        if let Some(id) = self.free.pop() {
            self.slots[id as usize] = slot;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(slot);
            self.fast_ptr = self.slots.as_ptr() as usize;
            GcRef(id)
        }
    }

    #[inline]
    pub(super) fn get(&self, r: GcRef) -> &JsString {
        let slot = &self.slots[r.0 as usize];
        debug_assert!(slot.live, "dangling string GcRef");
        &slot.val
    }

    #[inline]
    pub(super) fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.live)
    }

    #[inline]
    pub(super) fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.live && s.marked)
    }

    #[inline]
    pub(super) fn is_old(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.live && s.old)
    }

    #[inline]
    pub(super) fn is_alive_minor(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.live && (s.old || s.marked))
    }

    #[inline]
    pub(super) fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.live
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn mark_young(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.live
            && !slot.old
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    pub(super) fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.live {
                if slot.marked {
                    slot.marked = false;
                    slot.old = true;
                } else {
                    *slot = StringArenaSlot::dead_empty();
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }

    pub(super) fn sweep_young(&mut self, young: &mut Vec<u32>) -> (usize, usize, usize) {
        let mut freed = 0usize;
        let mut promoted = 0usize;
        let mut promoted_bytes = 0usize;
        for id in young.drain(..) {
            let slot = &mut self.slots[id as usize];
            if !slot.live {
                continue;
            }
            if slot.marked {
                slot.marked = false;
                slot.old = true;
                promoted += 1;
                let s = &slot.val;
                promoted_bytes =
                    promoted_bytes.saturating_add(s.utf16_len().saturating_mul(if s.is_ascii() {
                        1
                    } else {
                        2
                    }));
            } else {
                *slot = StringArenaSlot::dead_empty();
                self.free.push(id);
                self.live_count -= 1;
                freed += 1;
            }
        }
        (freed, promoted, promoted_bytes)
    }
}

pub(super) struct ArenaSlot<T> {
    marked: bool,
    old: bool,
    remembered: bool,
    val: T,
}

/// Dense typed arena backing one GC heap class (`JsObject`, `JsString`, `JsEnv`,
/// `JsBigInt`, or `(JsValue, JsValue)` accessor pair) with O(1) free-list reuse.
pub(super) struct TypedArena<T> {
    slots: Vec<Option<ArenaSlot<T>>>,
    pub(super) free: Vec<u32>,
    pub(super) live_count: usize,
}

impl<T> TypedArena<T> {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    pub(super) fn alloc(&mut self, val: T) -> GcRef {
        self.live_count += 1;
        let entry = ArenaSlot {
            marked: false,
            old: false,
            remembered: false,
            val,
        };
        if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(entry);
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(Some(entry));
            GcRef(id)
        }
    }

    #[inline]
    pub(super) fn get(&self, r: GcRef) -> &T {
        &self.slots[r.0 as usize]
            .as_ref()
            .expect("dangling GcRef")
            .val
    }

    #[inline]
    pub(super) fn get_mut(&mut self, r: GcRef) -> &mut T {
        &mut self.slots[r.0 as usize]
            .as_mut()
            .expect("dangling GcRef")
            .val
    }

    #[inline]
    pub(super) fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(Option::is_some)
    }

    #[inline]
    pub(super) fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.marked)
    }

    #[inline]
    pub(super) fn is_old(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.old)
    }

    #[inline]
    pub(super) fn is_alive_minor(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.old || s.marked)
    }

    #[inline]
    pub(super) fn needs_remember(&mut self, r: GcRef) -> bool {
        if let Some(Some(slot)) = self.slots.get_mut(r.0 as usize)
            && slot.old
            && !slot.remembered
        {
            slot.remembered = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn clear_remembered(&mut self, r: GcRef) {
        if let Some(Some(slot)) = self.slots.get_mut(r.0 as usize) {
            slot.remembered = false;
        }
    }

    #[inline]
    pub(super) fn mark(&mut self, r: GcRef) -> bool {
        if let Some(Some(slot)) = self.slots.get_mut(r.0 as usize)
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn mark_young(&mut self, r: GcRef) -> bool {
        if let Some(Some(slot)) = self.slots.get_mut(r.0 as usize)
            && !slot.old
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    pub(super) fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(s) = slot {
                if s.marked {
                    s.marked = false;
                    s.old = true;
                    s.remembered = false;
                } else {
                    *slot = None;
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }

    pub(super) fn sweep_young(&mut self, young: &mut Vec<u32>) -> (usize, usize) {
        let mut freed = 0usize;
        let mut promoted = 0usize;
        for id in young.drain(..) {
            let slot = &mut self.slots[id as usize];
            if let Some(s) = slot {
                if s.marked {
                    s.marked = false;
                    s.old = true;
                    s.remembered = false;
                    promoted += 1;
                } else {
                    *slot = None;
                    self.free.push(id);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        (freed, promoted)
    }
}

/// Fixed-capacity 8-byte-aligned linear-memory shadow stack for precise GC
/// rooting of active compiled JS frames, locals, temporaries, and arguments.
///
/// `#[repr(C)]` layout (`sp` at +0, `cap` at +4, `ptr` at +8) matches both
/// `wasm32` and 64-bit hosts with zero padding so compiled JS-to-WASM
/// prologues/epilogues can inline frame bumps and pops directly off `P_RT`.
#[repr(C)]
pub struct ShadowStack {
    sp: u32,
    cap: u32,
    ptr: std::ptr::NonNull<JsValue>,
}

const _: () = {
    assert!(std::mem::offset_of!(ShadowStack, sp) == 0);
    assert!(std::mem::offset_of!(ShadowStack, cap) == 4);
    assert!(std::mem::offset_of!(ShadowStack, ptr) == 8);
};

impl Default for ShadowStack {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ShadowStack {
    fn drop(&mut self) {
        let layout =
            std::alloc::Layout::array::<JsValue>(self.cap as usize).expect("shadow stack layout");
        // SAFETY: `self.ptr` was allocated once with this exact `layout` in `ShadowStack::new`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), layout) };
    }
}

impl ShadowStack {
    pub fn new() -> Self {
        let cap = SHADOW_STACK_CAPACITY;
        let layout = std::alloc::Layout::array::<JsValue>(cap).expect("shadow stack layout");
        // SAFETY: `cap > 0` and `size_of::<JsValue>() == 8`, so layout size is non-zero.
        let raw = unsafe { std::alloc::alloc(layout).cast::<JsValue>() };
        let ptr =
            std::ptr::NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        for i in 0..cap {
            // SAFETY: `i < cap` within the newly allocated buffer.
            unsafe { ptr.as_ptr().add(i).write(JsValue::UNDEFINED) };
        }
        Self {
            sp: 0,
            cap: cap as u32,
            ptr,
        }
    }

    #[inline]
    pub fn sp(&self) -> usize {
        self.sp as usize
    }

    /// Pushes one rooted [`JsValue`] onto the shadow stack and returns its slot index.
    #[inline]
    pub fn push(&mut self, val: JsValue) -> Option<usize> {
        if self.sp >= self.cap {
            return None;
        }
        let idx = self.sp as usize;
        // SAFETY: `idx < self.cap`.
        unsafe { self.ptr.as_ptr().add(idx).write(val) };
        self.sp += 1;
        Some(idx)
    }

    /// Restores the shadow stack pointer to `saved_sp` in O(1).
    ///
    /// GC only scans `0..self.sp`, and every future `push`/`push_frame`
    /// overwrites reserved slots before any GC safepoint can observe them.
    #[inline]
    pub fn pop_to(&mut self, saved_sp: usize) {
        debug_assert!(saved_sp <= self.sp as usize);
        self.sp = saved_sp as u32;
    }

    #[inline]
    pub fn get(&self, slot: usize) -> JsValue {
        assert!(slot < self.cap as usize, "shadow stack slot out of bounds");
        // SAFETY: Bounds checked above.
        unsafe { self.ptr.as_ptr().add(slot).read() }
    }

    #[inline]
    pub fn set(&mut self, slot: usize, val: JsValue) {
        assert!(slot < self.cap as usize, "shadow stack slot out of bounds");
        // SAFETY: Bounds checked above.
        unsafe { self.ptr.as_ptr().add(slot).write(val) };
    }

    /// Copies `len` slots starting at `base` into `dst` (reusing `dst`'s capacity).
    #[inline]
    pub fn copy_range_into(&self, base: usize, len: usize, dst: &mut Vec<JsValue>) {
        assert!(
            base.checked_add(len)
                .is_some_and(|end| end <= self.cap as usize),
            "shadow stack range out of bounds"
        );
        dst.clear();
        dst.reserve(len);
        // SAFETY: Bounds checked above; `dst`'s heap buffer is disjoint from `self.ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr().add(base), dst.as_mut_ptr(), len);
            dst.set_len(len);
        }
    }

    /// Copies `src` into shadow-stack slots starting at `base`.
    #[inline]
    pub fn copy_from_slice(&mut self, base: usize, src: &[JsValue]) {
        assert!(
            base.checked_add(src.len())
                .is_some_and(|end| end <= self.cap as usize),
            "shadow stack range out of bounds"
        );
        // SAFETY: Bounds checked above; `src` is disjoint from `self.ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(base), src.len());
        }
    }

    /// Visits every active rooted slot via raw reads (never forming a slice reference).
    #[inline]
    pub fn for_each_active(&self, mut f: impl FnMut(JsValue)) {
        for i in 0..self.sp as usize {
            // SAFETY: `i < self.sp <= self.cap`.
            f(unsafe { self.ptr.as_ptr().add(i).read() });
        }
    }
}

impl super::Heap {
    /// Total byte length of all currently live non-detached `ArrayBuffer` and
    /// `SharedArrayBuffer` backing stores.
    pub fn live_buffer_bytes(&self) -> usize {
        let mut sum = 0usize;
        for slot in self.objects.slots.iter() {
            if !slot.val.gc_live {
                continue;
            }
            match &slot.val.kind {
                super::ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                    sum = sum.saturating_add(ab.data.len());
                }
                super::ObjectKind::SharedArrayBuffer(sab) => {
                    sum = sum.saturating_add(sab.data.len());
                }
                _ => {}
            }
        }
        sum
    }
}
