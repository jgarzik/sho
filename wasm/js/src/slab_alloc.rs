//! Single-threaded segregated free-list + bump slab allocator with an O(1)
//! scoped compiler scratch bump arena for `wasm32`.
//!
//! Replaces `dlmalloc` on the small-allocation hot path (`<= 2048 B`, 8 power-of-2
//! size classes: `16, 32, 64, 128, 256, 512, 1024, 2048` bytes) with O(1) LIFO
//! free-list pop/push, zero-copy same-class `realloc`, and bump allocation from
//! 4 KiB / 16 KiB slabs obtained from [`std::alloc::System`]. Larger allocations
//! (`> 2048 B`) delegate directly to `System` so bulk buffers can be coalesced and
//! returned without fragmenting small slabs.
//!
//! During JS lexing, parsing, static analysis, and WASM emission,
//! [`with_compile_scratch`] activates a single contiguous 512 KiB bump arena
//! (`O(1)` range check via one subtraction + unsigned compare, `O(1)` bump
//! `alloc`, zero-copy tip `realloc`, `O(1)` LIFO tip `dealloc`, and `O(1)`
//! checkpoint/scope rewind). Allocations larger than `MAX_SCRATCH_ALLOC` or
//! overflow beyond the 512 KiB slab fall through cleanly to `SmallSlabAlloc` /
//! `System`, bounding scratch memory strictly to 512 KiB with zero linked-list
//! traversal.

#[cfg(any(target_arch = "wasm32", test))]
mod inner {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::UnsafeCell;
    use std::ptr;

    const NUM_CLASSES: usize = 8;
    const MAX_SMALL: usize = 16 << (NUM_CLASSES - 1); // 2048 B
    const SLAB_ALIGN: usize = 4096;

    /// Fixed-size contiguous warm bump arena (512 KiB, L2-friendly, O(1) check).
    const SCRATCH_CAP: usize = 512 * 1024;
    /// Individual allocations above 64 KiB stay on `System` so bulk buffers do
    /// not crowd out high-frequency AST/IR/compiler temporaries.
    const MAX_SCRATCH_ALLOC: usize = 64 * 1024;
    /// Maximum nested checkpoint frames tracked for exact `live_above` accounting.
    const MAX_SCRATCH_MARKS: usize = 16;

    #[derive(Clone, Copy)]
    struct ClassState {
        free_head: *mut u8,
        slab_cur: *mut u8,
        slab_end: *mut u8,
    }

    impl ClassState {
        const fn new() -> Self {
            Self {
                free_head: ptr::null_mut(),
                slab_cur: ptr::null_mut(),
                slab_end: ptr::null_mut(),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct MarkEntry {
        cur: *mut u8,
        /// Exact count of currently live scratch allocations at addresses `>= cur`.
        live_above: usize,
    }

    impl MarkEntry {
        const fn empty() -> Self {
            Self {
                cur: ptr::null_mut(),
                live_above: 0,
            }
        }
    }

    struct ScratchState {
        active_depth: u32,
        pause_depth: u32,
        live_allocs: usize,
        base: *mut u8,
        cur: *mut u8,
        end: *mut u8,
        marks: [MarkEntry; MAX_SCRATCH_MARKS],
        mark_depth: usize,
    }

    impl ScratchState {
        const fn new() -> Self {
            Self {
                active_depth: 0,
                pause_depth: 0,
                live_allocs: 0,
                base: ptr::null_mut(),
                cur: ptr::null_mut(),
                end: ptr::null_mut(),
                marks: [MarkEntry::empty(); MAX_SCRATCH_MARKS],
                mark_depth: 0,
            }
        }

        #[inline]
        fn note_alloc(&mut self, ptr: *mut u8) {
            self.live_allocs += 1;
            let addr = ptr as usize;
            for m in &mut self.marks[..self.mark_depth] {
                if addr >= m.cur as usize {
                    m.live_above += 1;
                }
            }
        }

        #[inline]
        fn note_dealloc(&mut self, ptr: *mut u8) {
            self.live_allocs -= 1;
            let addr = ptr as usize;
            for m in &mut self.marks[..self.mark_depth] {
                if addr >= m.cur as usize {
                    m.live_above -= 1;
                }
            }
        }

        #[inline]
        fn is_active(&self) -> bool {
            self.active_depth > 0 && self.pause_depth == 0
        }

        #[inline]
        fn contains_ptr(&self, ptr: *mut u8) -> bool {
            // Single subtraction + unsigned compare; false when `base` is null
            // because `live_allocs == 0` guards the caller.
            (ptr as usize).wrapping_sub(self.base as usize) < SCRATCH_CAP
        }

        #[cold]
        unsafe fn ensure_init(&mut self) -> bool {
            if !self.base.is_null() {
                return true;
            }
            // SAFETY: `SCRATCH_CAP` is a non-zero multiple of `SLAB_ALIGN`.
            let layout = unsafe { Layout::from_size_align_unchecked(SCRATCH_CAP, SLAB_ALIGN) };
            // SAFETY: `layout` has non-zero size (`SCRATCH_CAP`).
            let base = unsafe { System.alloc(layout) };
            if base.is_null() {
                return false;
            }
            self.base = base;
            self.cur = base;
            // SAFETY: `base` points to a valid allocation of `SCRATCH_CAP` bytes.
            self.end = unsafe { base.add(SCRATCH_CAP) };
            true
        }

        #[inline]
        unsafe fn try_alloc(&mut self, layout: Layout) -> *mut u8 {
            let size = layout.size();
            let align = layout.align();
            if size > MAX_SCRATCH_ALLOC || align > SLAB_ALIGN {
                return ptr::null_mut();
            }
            // SAFETY: Single-threaded allocator initialization guarded by `self.base.is_null()`.
            if self.base.is_null() && !unsafe { self.ensure_init() } {
                return ptr::null_mut();
            }
            let cur = self.cur as usize;
            let mask = align - 1;
            let Some(aligned) = cur.checked_add(mask).map(|v| v & !mask) else {
                return ptr::null_mut();
            };
            let Some(next) = aligned.checked_add(size) else {
                return ptr::null_mut();
            };
            if next > self.end as usize {
                return ptr::null_mut();
            }
            self.cur = next as *mut u8;
            self.note_alloc(aligned as *mut u8);
            aligned as *mut u8
        }

        #[inline]
        fn push_mark(&mut self) -> bool {
            if self.base.is_null() || self.mark_depth >= MAX_SCRATCH_MARKS {
                return false;
            }
            self.marks[self.mark_depth] = MarkEntry {
                cur: self.cur,
                live_above: 0,
            };
            self.mark_depth += 1;
            true
        }

        #[inline]
        fn pop_mark(&mut self) {
            if self.mark_depth == 0 {
                return;
            }
            self.mark_depth -= 1;
            let m = self.marks[self.mark_depth];
            // Sound iff literally zero live allocations remain at addresses `>= m.cur`.
            if !self.base.is_null() && m.live_above == 0 && !m.cur.is_null() {
                self.cur = m.cur;
            }
        }

        #[inline]
        fn rewind_if_empty(&mut self) {
            if self.live_allocs == 0 && !self.base.is_null() {
                self.cur = self.base;
            }
        }
    }

    /// Fast single-threaded segregated small-object slab allocator with an
    /// O(1) scoped compiler scratch bump arena.
    ///
    /// Installed as `#[global_allocator]` on `wasm32-unknown-unknown` (which is
    /// strictly single-threaded with no atomics).
    pub(crate) struct SmallSlabAlloc {
        classes: UnsafeCell<[ClassState; NUM_CLASSES]>,
        scratch: UnsafeCell<ScratchState>,
    }

    // SAFETY: Only implemented on single-threaded `wasm32-unknown-unknown` where
    // `#[global_allocator]` requires `Sync` and no OS threads exist.
    #[cfg(target_arch = "wasm32")]
    unsafe impl Sync for SmallSlabAlloc {}

    impl Default for SmallSlabAlloc {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SmallSlabAlloc {
        pub const fn new() -> Self {
            Self {
                classes: UnsafeCell::new([ClassState::new(); NUM_CLASSES]),
                scratch: UnsafeCell::new(ScratchState::new()),
            }
        }

        #[inline]
        pub fn enter_scratch(&self) {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.active_depth += 1;
        }

        #[inline]
        pub fn exit_scratch(&self) {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.active_depth = s.active_depth.saturating_sub(1);
            if s.active_depth == 0 {
                s.rewind_if_empty();
            }
        }

        #[inline]
        pub fn pause_scratch(&self) {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.pause_depth += 1;
        }

        #[inline]
        pub fn resume_scratch(&self) {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.pause_depth = s.pause_depth.saturating_sub(1);
        }

        #[inline]
        pub(super) fn push_scratch_mark(&self) -> bool {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.push_mark()
        }

        #[inline]
        pub(super) fn pop_scratch_mark(&self) {
            // SAFETY: `SmallSlabAlloc` is single-threaded with no re-entrant aliasing of `scratch`.
            let s = unsafe { &mut *self.scratch.get() };
            s.pop_mark();
        }

        #[cfg(test)]
        pub fn scratch_live_allocs(&self) -> usize {
            // SAFETY: Single-threaded test access; no concurrent mutable borrow of `scratch`.
            unsafe { (*self.scratch.get()).live_allocs }
        }

        #[inline]
        pub(super) const fn class_index(eff_size: usize) -> usize {
            if eff_size <= 16 {
                0
            } else {
                (usize::BITS - (eff_size - 1).leading_zeros() - 4) as usize
            }
        }

        #[inline]
        const fn class_size(class: usize) -> usize {
            16usize << class
        }

        #[inline]
        const fn slab_size_for(class: usize) -> usize {
            if class <= 4 { 4096 } else { 16384 }
        }

        #[cold]
        unsafe fn refill_class(state: &mut ClassState, class: usize) -> *mut u8 {
            let slab_size = Self::slab_size_for(class);
            let step = Self::class_size(class);
            // SAFETY: `slab_size` is a non-zero multiple of `SLAB_ALIGN` (4096).
            let slab_layout = unsafe { Layout::from_size_align_unchecked(slab_size, SLAB_ALIGN) };
            // SAFETY: `slab_layout` has non-zero size (`4096` or `16384`).
            let base = unsafe { System.alloc(slab_layout) };
            if base.is_null() {
                return ptr::null_mut();
            }
            // SAFETY: `step <= slab_size` and `base` points to an allocation of `slab_size` bytes.
            state.slab_cur = unsafe { base.add(step) };
            // SAFETY: `base` points to an allocation of `slab_size` bytes.
            state.slab_end = unsafe { base.add(slab_size) };
            base
        }

        #[inline]
        unsafe fn alloc_normal(&self, layout: Layout) -> *mut u8 {
            let size = layout.size();
            let eff = size.max(layout.align());
            if eff > MAX_SMALL {
                // SAFETY: Caller guarantees `layout.size() > 0`.
                return unsafe { System.alloc(layout) };
            }
            let class = Self::class_index(eff);
            // SAFETY: Single-threaded allocator; `class < NUM_CLASSES` and no re-entrant borrow.
            let state = unsafe { &mut (*self.classes.get())[class] };
            let head = state.free_head;
            if !head.is_null() {
                // SAFETY: `head` is an aligned slab slot storing the next free-list pointer.
                state.free_head = unsafe { *(head as *const *mut u8) };
                return head;
            }
            let cur = state.slab_cur;
            let step = Self::class_size(class);
            if (state.slab_end as usize).wrapping_sub(cur as usize) >= step {
                // SAFETY: Remaining slab span is at least `step` bytes within the same allocation.
                state.slab_cur = unsafe { cur.add(step) };
                return cur;
            }
            // SAFETY: `class < NUM_CLASSES` and `state` is the corresponding class state.
            unsafe { Self::refill_class(state, class) }
        }

        #[inline]
        unsafe fn dealloc_normal(&self, ptr: *mut u8, layout: Layout) {
            let eff = layout.size().max(layout.align());
            if eff > MAX_SMALL {
                // SAFETY: `ptr` was allocated by `System.alloc(layout)` when `eff > MAX_SMALL`.
                unsafe { System.dealloc(ptr, layout) };
                return;
            }
            let class = Self::class_index(eff);
            // SAFETY: Single-threaded allocator; `class < NUM_CLASSES` and no re-entrant borrow.
            let state = unsafe { &mut (*self.classes.get())[class] };
            // SAFETY: `ptr` is an owned slab slot (`>= 16` bytes, pointer-aligned) returned by `alloc_normal`.
            unsafe { *(ptr as *mut *mut u8) = state.free_head };
            state.free_head = ptr;
        }

        #[inline]
        unsafe fn realloc_normal(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let old_eff = layout.size().max(layout.align());
            let new_eff = new_size.max(layout.align());
            if old_eff <= MAX_SMALL && new_eff <= MAX_SMALL {
                if Self::class_index(old_eff) == Self::class_index(new_eff) {
                    return ptr;
                }
            } else if old_eff > MAX_SMALL && new_eff > MAX_SMALL {
                // SAFETY: `ptr` came from `System` and caller guarantees `new_size` satisfies `GlobalAlloc::realloc`.
                return unsafe { System.realloc(ptr, layout, new_size) };
            }
            // SAFETY: Caller guarantees `new_size > 0` and `layout.align()` is a valid power of two.
            let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
            // SAFETY: `new_layout.size() > 0`.
            let new_ptr = unsafe { self.alloc_normal(new_layout) };
            if !new_ptr.is_null() {
                // SAFETY: `ptr` and `new_ptr` are distinct valid allocations of at least `min(old, new)` bytes.
                unsafe {
                    ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
                    self.dealloc_normal(ptr, layout);
                }
            }
            new_ptr
        }
    }

    // SAFETY: `SmallSlabAlloc` preserves `GlobalAlloc` alignment, size, zeroing,
    // and deallocation invariants across its scratch bump arena, small-object
    // segregated slabs, and `System` fallback on single-threaded `wasm32`.
    unsafe impl GlobalAlloc for SmallSlabAlloc {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let size = layout.size();
            if size == 0 {
                return layout.align() as *mut u8;
            }
            // SAFETY: Single-threaded allocator; no concurrent mutable borrow of `scratch`.
            let scratch = unsafe { &mut *self.scratch.get() };
            if scratch.is_active() {
                // SAFETY: `layout.size() > 0` checked above.
                let p = unsafe { scratch.try_alloc(layout) };
                if !p.is_null() {
                    return p;
                }
            }
            // SAFETY: `layout.size() > 0` checked above.
            unsafe { self.alloc_normal(layout) }
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let size = layout.size();
            if size == 0 {
                return layout.align() as *mut u8;
            }
            // SAFETY: Single-threaded allocator; no concurrent mutable borrow of `scratch`.
            let scratch = unsafe { &mut *self.scratch.get() };
            if scratch.is_active() {
                // SAFETY: `layout.size() > 0` checked above.
                let p = unsafe { scratch.try_alloc(layout) };
                if !p.is_null() {
                    // SAFETY: `p` is a newly allocated non-null buffer of `size` bytes.
                    unsafe { ptr::write_bytes(p, 0, size) };
                    return p;
                }
            }
            let eff = size.max(layout.align());
            if eff > MAX_SMALL {
                // SAFETY: `layout.size() > 0` checked above.
                return unsafe { System.alloc_zeroed(layout) };
            }
            // SAFETY: `layout.size() > 0` checked above.
            let p = unsafe { self.alloc_normal(layout) };
            if !p.is_null() {
                // SAFETY: `p` is a newly allocated non-null buffer of `size` bytes.
                unsafe { ptr::write_bytes(p, 0, size) };
            }
            p
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let size = layout.size();
            if size == 0 {
                return;
            }
            // SAFETY: Single-threaded allocator; no concurrent mutable borrow of `scratch`.
            let scratch = unsafe { &mut *self.scratch.get() };
            if scratch.live_allocs > 0 && scratch.contains_ptr(ptr) {
                scratch.note_dealloc(ptr);
                let above_top_mark = scratch.mark_depth == 0
                    || (ptr as usize) >= scratch.marks[scratch.mark_depth - 1].cur as usize;
                if above_top_mark && (ptr as usize).wrapping_add(size) == scratch.cur as usize {
                    scratch.cur = ptr;
                }
                if scratch.live_allocs == 0 {
                    scratch.cur = scratch.base;
                }
                return;
            }
            // SAFETY: `ptr` did not come from `scratch`, so it belongs to `alloc_normal` with `layout`.
            unsafe { self.dealloc_normal(ptr, layout) };
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if new_size == 0 {
                // SAFETY: Caller guarantees `ptr` and `layout` satisfy `GlobalAlloc::dealloc`.
                unsafe { self.dealloc(ptr, layout) };
                return layout.align() as *mut u8;
            }
            if layout.size() == 0 {
                // SAFETY: `new_size > 0` and `layout.align()` is valid per `GlobalAlloc::realloc`.
                let new_layout =
                    unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
                // SAFETY: `new_layout.size() > 0`.
                return unsafe { self.alloc(new_layout) };
            }
            // SAFETY: Single-threaded allocator; no concurrent mutable borrow of `scratch`.
            let scratch = unsafe { &mut *self.scratch.get() };
            if scratch.live_allocs > 0 && scratch.contains_ptr(ptr) {
                let above_top_mark = scratch.mark_depth == 0
                    || (ptr as usize) >= scratch.marks[scratch.mark_depth - 1].cur as usize;
                if new_size <= layout.size() {
                    if above_top_mark
                        && (ptr as usize).wrapping_add(layout.size()) == scratch.cur as usize
                    {
                        // SAFETY: `new_size <= layout.size()` keeps `ptr.add(new_size)` inside scratch bounds.
                        scratch.cur = unsafe { ptr.add(new_size) };
                    }
                    return ptr;
                }
                // Zero-copy in-place bump growth when `ptr` sits at the bump tip
                // and does not cross an active checkpoint mark boundary.
                if above_top_mark
                    && (ptr as usize).wrapping_add(layout.size()) == scratch.cur as usize
                    && new_size <= MAX_SCRATCH_ALLOC
                    && (ptr as usize)
                        .checked_add(new_size)
                        .is_some_and(|next| next <= scratch.end as usize)
                {
                    // SAFETY: Checked `ptr + new_size <= scratch.end` within the scratch allocation.
                    scratch.cur = unsafe { ptr.add(new_size) };
                    return ptr;
                }
                // SAFETY: `new_size > 0` and `layout.align()` is valid per `GlobalAlloc::realloc`.
                let new_layout =
                    unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
                let new_ptr = if scratch.is_active() {
                    // SAFETY: `new_layout.size() > 0`.
                    let p = unsafe { scratch.try_alloc(new_layout) };
                    if !p.is_null() {
                        p
                    } else {
                        // SAFETY: `new_layout.size() > 0`.
                        unsafe { self.alloc_normal(new_layout) }
                    }
                } else {
                    // SAFETY: `new_layout.size() > 0`.
                    unsafe { self.alloc_normal(new_layout) }
                };
                if !new_ptr.is_null() {
                    // SAFETY: `ptr` and `new_ptr` are distinct valid allocations of at least `min(old, new)` bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
                    }
                    scratch.note_dealloc(ptr);
                    if scratch.live_allocs == 0 {
                        scratch.cur = scratch.base;
                    }
                }
                return new_ptr;
            }
            // Keep existing normal-heap allocations on normal heap even if scratch
            // is currently active so they never silently migrate into scratch.
            // SAFETY: `ptr` belongs to `alloc_normal` and `new_size > 0`.
            unsafe { self.realloc_normal(ptr, layout, new_size) }
        }
    }
} // mod inner

#[cfg(target_arch = "wasm32")]
pub(crate) use inner::SmallSlabAlloc;

/// Runs `f` with the `wasm32` compiler scratch bump arena active, rewinding
/// the bump cursor in O(1) when the outermost scope exits cleanly.
#[inline]
pub(crate) fn with_compile_scratch<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        struct Guard;
        impl Drop for Guard {
            #[inline]
            fn drop(&mut self) {
                crate::GLOBAL_ALLOC.exit_scratch();
            }
        }
        crate::GLOBAL_ALLOC.enter_scratch();
        let _guard = Guard;
        f()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        f()
    }
}

/// Runs `f` inside a scratch-arena checkpoint that rewinds the bump cursor to
/// its entry watermark whenever zero live allocations remain above that mark.
#[inline]
pub(crate) fn with_scratch_checkpoint<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        struct MarkGuard(bool);
        impl Drop for MarkGuard {
            #[inline]
            fn drop(&mut self) {
                if self.0 {
                    crate::GLOBAL_ALLOC.pop_scratch_mark();
                }
            }
        }
        let _guard = MarkGuard(crate::GLOBAL_ALLOC.push_scratch_mark());
        f()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        f()
    }
}

/// Temporarily routes allocations inside `f` to the normal slab/heap allocator
/// while inside [`with_compile_scratch`], used for outputs that escape the
/// compile phase (`Runtime` interning/shapes and `CompiledProgram`).
#[inline]
pub(crate) fn with_scratch_paused<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        struct PauseGuard;
        impl Drop for PauseGuard {
            #[inline]
            fn drop(&mut self) {
                crate::GLOBAL_ALLOC.resume_scratch();
            }
        }
        crate::GLOBAL_ALLOC.pause_scratch();
        let _guard = PauseGuard;
        f()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        f()
    }
}

#[cfg(test)]
mod tests {
    use super::inner::*;
    use std::alloc::{GlobalAlloc, Layout};
    use std::ptr;

    #[test]
    fn small_slab_alloc_classes_reuse_alignment_and_realloc() {
        assert_eq!(SmallSlabAlloc::class_index(1), 0);
        assert_eq!(SmallSlabAlloc::class_index(16), 0);
        assert_eq!(SmallSlabAlloc::class_index(17), 1);
        assert_eq!(SmallSlabAlloc::class_index(32), 1);
        assert_eq!(SmallSlabAlloc::class_index(33), 2);
        assert_eq!(SmallSlabAlloc::class_index(1024), 6);
        assert_eq!(SmallSlabAlloc::class_index(1025), 7);
        assert_eq!(SmallSlabAlloc::class_index(2048), 7);

        let alloc = SmallSlabAlloc::new();
        // SAFETY: Single-threaded unit test exercising `GlobalAlloc` contract with matching layouts.
        unsafe {
            // Alignment & LIFO reuse across all small classes.
            for &sz in &[8usize, 16, 24, 64, 128, 300, 1024, 2048] {
                let l = Layout::from_size_align(sz, sz.min(64).next_power_of_two()).unwrap();
                let p1 = alloc.alloc(l);
                assert!(!p1.is_null());
                assert_eq!(p1 as usize % l.align(), 0);
                ptr::write_bytes(p1, 0xAB, sz);
                alloc.dealloc(p1, l);
                let p2 = alloc.alloc(l);
                assert_eq!(p1, p2, "expected LIFO free-list reuse for size {sz}");
                alloc.dealloc(p2, l);
            }

            // Same-class realloc is zero-copy in place.
            let l20 = Layout::from_size_align(20, 4).unwrap();
            let p = alloc.alloc(l20);
            ptr::write_bytes(p, 0x5A, 20);
            let p_same = alloc.realloc(p, l20, 32);
            assert_eq!(p, p_same);
            assert_eq!(*p_same.add(19), 0x5A);

            // Cross-class small -> small and small -> large realloc preserve data.
            let l32 = Layout::from_size_align(32, 4).unwrap();
            let p_bigger = alloc.realloc(p_same, l32, 128);
            assert_ne!(p_bigger, p_same);
            assert_eq!(*p_bigger.add(19), 0x5A);
            let l128 = Layout::from_size_align(128, 4).unwrap();
            let p_large = alloc.realloc(p_bigger, l128, 4096);
            assert!(!p_large.is_null());
            assert_eq!(*p_large.add(19), 0x5A);
            alloc.dealloc(p_large, Layout::from_size_align(4096, 4).unwrap());

            // alloc_zeroed clears recycled dirty memory.
            let l64 = Layout::from_size_align(64, 8).unwrap();
            let dirty = alloc.alloc(l64);
            ptr::write_bytes(dirty, 0xFF, 64);
            alloc.dealloc(dirty, l64);
            let clean = alloc.alloc_zeroed(l64);
            assert_eq!(clean, dirty);
            for i in 0..64 {
                assert_eq!(*clean.add(i), 0);
            }
            alloc.dealloc(clean, l64);
        }
    }

    #[test]
    fn scratch_arena_bump_inplace_realloc_checkpoint_pause_and_overflow() {
        let alloc = SmallSlabAlloc::new();
        // SAFETY: Single-threaded unit test exercising `GlobalAlloc` contract with matching layouts.
        unsafe {
            // Normal-heap object before entering scratch.
            let l_norm = Layout::from_size_align(64, 8).unwrap();
            let p_norm = alloc.alloc(l_norm);
            ptr::write_bytes(p_norm, 0x11, 64);

            alloc.enter_scratch();
            assert_eq!(alloc.scratch_live_allocs(), 0);

            // Bump allocation + in-place tip realloc.
            let l1 = Layout::from_size_align(32, 8).unwrap();
            let p1 = alloc.alloc(l1);
            assert!(!p1.is_null());
            assert_eq!(alloc.scratch_live_allocs(), 1);
            ptr::write_bytes(p1, 0x22, 32);
            let p1_grown = alloc.realloc(p1, l1, 128);
            assert_eq!(p1, p1_grown, "tip realloc must grow in place");
            assert_eq!(*p1_grown.add(31), 0x22);
            assert_eq!(alloc.scratch_live_allocs(), 1);

            // Checkpoint rewind reuses the exact same interior bump address.
            assert!(alloc.push_scratch_mark());
            let p_tmp = alloc.alloc(Layout::from_size_align(256, 8).unwrap());
            assert_eq!(alloc.scratch_live_allocs(), 2);
            alloc.dealloc(p_tmp, Layout::from_size_align(256, 8).unwrap());
            alloc.pop_scratch_mark();
            let p_tmp2 = alloc.alloc(Layout::from_size_align(256, 8).unwrap());
            assert_eq!(p_tmp, p_tmp2, "checkpoint rewind must reuse scratch memory");
            alloc.dealloc(p_tmp2, Layout::from_size_align(256, 8).unwrap());

            // Regression test: freeing an older allocation (< mark.cur) while
            // keeping a newer allocation (>= mark.cur) live must NOT rewind
            // over the newer allocation even though total live_allocs matches!
            let l_ab = Layout::from_size_align(64, 8).unwrap();
            let p_older = alloc.alloc(l_ab);
            ptr::write_bytes(p_older, 0xAA, 64);
            assert!(alloc.push_scratch_mark());
            let p_newer = alloc.alloc(l_ab);
            ptr::write_bytes(p_newer, 0xBB, 64);
            alloc.dealloc(p_older, l_ab);
            alloc.pop_scratch_mark();
            // Allocate again: must NOT alias or overwrite `p_newer`!
            let p_after = alloc.alloc(l_ab);
            assert!(
                (p_after as usize) >= (p_newer as usize) + 64,
                "checkpoint must not rewind over live allocation above mark"
            );
            assert_eq!(*p_newer, 0xBB);
            assert_eq!(*p_newer.add(63), 0xBB);
            alloc.dealloc(p_after, l_ab);
            alloc.dealloc(p_newer, l_ab);

            // Regression test (self-review): tip realloc and tip dealloc of an
            // allocation below an active mark must never cross or rewind below
            // the mark boundary.
            let p_tip = alloc.alloc(l_ab);
            ptr::write_bytes(p_tip, 0xCC, 64);
            assert!(alloc.push_scratch_mark());
            let p_tip_grown = alloc.realloc(p_tip, l_ab, 128);
            assert_ne!(
                p_tip_grown, p_tip,
                "realloc below active mark must relocate above mark"
            );
            ptr::write_bytes(p_tip_grown.add(64), 0xDD, 64);
            alloc.pop_scratch_mark();
            let p_probe = alloc.alloc(l_ab);
            assert!(
                (p_probe as usize) >= (p_tip_grown as usize) + 128,
                "mark must not rewind over relocated allocation"
            );
            assert_eq!(*p_tip_grown, 0xCC);
            assert_eq!(*p_tip_grown.add(127), 0xDD);
            alloc.dealloc(p_probe, l_ab);
            alloc.dealloc(p_tip_grown, Layout::from_size_align(128, 8).unwrap());

            let p_below = alloc.alloc(l_ab);
            assert!(alloc.push_scratch_mark());
            alloc.dealloc(p_below, l_ab);
            let p_inside = alloc.alloc(Layout::from_size_align(128, 8).unwrap());
            ptr::write_bytes(p_inside, 0xEE, 128);
            alloc.pop_scratch_mark();
            let p_probe2 = alloc.alloc(l_ab);
            assert!(
                (p_probe2 as usize) >= (p_inside as usize) + 128,
                "dealloc below mark must not rewind cur below mark"
            );
            assert_eq!(*p_inside, 0xEE);
            assert_eq!(*p_inside.add(127), 0xEE);
            alloc.dealloc(p_probe2, l_ab);
            alloc.dealloc(p_inside, Layout::from_size_align(128, 8).unwrap());

            // Normal-heap object reallocated during active scratch stays off scratch.
            let p_norm2 = alloc.realloc(p_norm, l_norm, 256);
            assert_eq!(*p_norm2.add(63), 0x11);
            assert_eq!(alloc.scratch_live_allocs(), 1);

            // Paused allocation goes to normal slab and does not touch live_allocs.
            alloc.pause_scratch();
            let p_escaped = alloc.alloc(Layout::from_size_align(48, 8).unwrap());
            ptr::write_bytes(p_escaped, 0x33, 48);
            assert_eq!(alloc.scratch_live_allocs(), 1);
            alloc.resume_scratch();

            // Oversized allocation (> MAX_SCRATCH_ALLOC) falls through to System.
            let l_big = Layout::from_size_align(200 * 1024, 16).unwrap();
            let p_big = alloc.alloc(l_big);
            assert!(!p_big.is_null());
            assert_eq!(alloc.scratch_live_allocs(), 1);
            *p_big = 0x77;
            *p_big.add(200 * 1024 - 1) = 0x88;
            alloc.dealloc(p_big, l_big);

            // Free scratch allocation and exit scope -> O(1) rewind to base.
            alloc.dealloc(p1_grown, Layout::from_size_align(128, 8).unwrap());
            assert_eq!(alloc.scratch_live_allocs(), 0);
            alloc.exit_scratch();

            // Re-entering scratch reuses the warm first byte of the slab.
            alloc.enter_scratch();
            let p_reused = alloc.alloc(l1);
            assert_eq!(p_reused, p1, "expected O(1) warm scratch slab reuse");

            // Fail-safe leak guard: exiting while still live defers rewind until dealloc.
            alloc.exit_scratch();
            assert_eq!(alloc.scratch_live_allocs(), 1);
            ptr::write_bytes(p_reused, 0x44, 32);
            alloc.dealloc(p_reused, l1);
            assert_eq!(alloc.scratch_live_allocs(), 0);

            // Clean up normal-heap allocations.
            assert_eq!(*p_escaped.add(47), 0x33);
            alloc.dealloc(p_escaped, Layout::from_size_align(48, 8).unwrap());
            alloc.dealloc(p_norm2, Layout::from_size_align(256, 8).unwrap());
        }
    }
}
