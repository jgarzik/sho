//! Single-threaded segregated free-list + bump slab allocator for `wasm32`.
//!
//! Replaces `dlmalloc` on the small-allocation hot path (`<= 2048 B`, 8 power-of-2
//! size classes: `16, 32, 64, 128, 256, 512, 1024, 2048` bytes) with O(1) LIFO
//! free-list pop/push, zero-copy same-class `realloc`, and bump allocation from
//! 4 KiB / 16 KiB slabs obtained from [`std::alloc::System`]. Larger allocations
//! (`> 2048 B`) delegate directly to `System` so bulk buffers can be coalesced and
//! returned without fragmenting small slabs.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::ptr;

const NUM_CLASSES: usize = 8;
const MAX_SMALL: usize = 16 << (NUM_CLASSES - 1); // 2048 B
const SLAB_ALIGN: usize = 4096;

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

/// Fast single-threaded segregated small-object slab allocator.
///
/// Installed as `#[global_allocator]` on `wasm32-unknown-unknown` (which is
/// strictly single-threaded with no atomics).
pub(crate) struct SmallSlabAlloc {
    classes: UnsafeCell<[ClassState; NUM_CLASSES]>,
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
        }
    }

    #[inline]
    const fn class_index(eff_size: usize) -> usize {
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
        let base = unsafe { System.alloc(slab_layout) };
        if base.is_null() {
            return ptr::null_mut();
        }
        state.slab_cur = unsafe { base.add(step) };
        state.slab_end = unsafe { base.add(slab_size) };
        base
    }
}

unsafe impl GlobalAlloc for SmallSlabAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        if size == 0 {
            return layout.align() as *mut u8;
        }
        let eff = size.max(layout.align());
        if eff > MAX_SMALL {
            return unsafe { System.alloc(layout) };
        }
        let class = Self::class_index(eff);
        let state = unsafe { &mut (*self.classes.get())[class] };
        let head = state.free_head;
        if !head.is_null() {
            state.free_head = unsafe { *(head as *const *mut u8) };
            return head;
        }
        let cur = state.slab_cur;
        let step = Self::class_size(class);
        if (state.slab_end as usize).wrapping_sub(cur as usize) >= step {
            state.slab_cur = unsafe { cur.add(step) };
            return cur;
        }
        unsafe { Self::refill_class(state, class) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        if size == 0 {
            return layout.align() as *mut u8;
        }
        let eff = size.max(layout.align());
        if eff > MAX_SMALL {
            return unsafe { System.alloc_zeroed(layout) };
        }
        let p = unsafe { self.alloc(layout) };
        if !p.is_null() {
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
        let eff = size.max(layout.align());
        if eff > MAX_SMALL {
            unsafe { System.dealloc(ptr, layout) };
            return;
        }
        let class = Self::class_index(eff);
        let state = unsafe { &mut (*self.classes.get())[class] };
        unsafe { *(ptr as *mut *mut u8) = state.free_head };
        state.free_head = ptr;
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size == 0 {
            unsafe { self.dealloc(ptr, layout) };
            return layout.align() as *mut u8;
        }
        if layout.size() == 0 {
            let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
            return unsafe { self.alloc(new_layout) };
        }
        let old_eff = layout.size().max(layout.align());
        let new_eff = new_size.max(layout.align());
        if old_eff <= MAX_SMALL && new_eff <= MAX_SMALL {
            if Self::class_index(old_eff) == Self::class_index(new_eff) {
                return ptr;
            }
        } else if old_eff > MAX_SMALL && new_eff > MAX_SMALL {
            return unsafe { System.realloc(ptr, layout, new_size) };
        }
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        let new_ptr = unsafe { self.alloc(new_layout) };
        if !new_ptr.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
        }
        new_ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
