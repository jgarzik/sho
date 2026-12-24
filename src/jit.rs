//! Curated x86-64-v3 JIT, W^X code-arena, Cranelift ISA, compiler-pool, and
//! fixed-base virtual-memory slab facade for native language engines (such as
//! `sho-js`) sharing `shoken`'s infrastructure.

use crate::compile::CompileError;
use crate::memory::{MapKind, MmapRegion, Prot, round_up_page};

pub use crate::memory::{CodeArena, CodeOffset, MemoryError};
pub use crate::wx_arena::{WxArenaConfig, WxArenaPool};
pub use cranelift_codegen;
pub use cranelift_frontend;

/// Commit granularity (64 KiB) used by [`VirtualSlab::ensure_committed`] to
/// amortize `mprotect` syscalls while keeping RSS tight.
const VIRTUAL_SLAB_COMMIT_CHUNK: usize = 64 * 1024;

/// Returns the process-wide cached x86-64-v3 Cranelift ISA configured for
/// 100% PIC `opt_level=speed` emission with preserved frame pointers.
pub fn x86_64_v3_speed_isa() -> Result<&'static dyn cranelift_codegen::isa::TargetIsa, CompileError>
{
    crate::cranelift::cached_isa()
}

/// Returns the process-wide cached x86-64-v3 Cranelift ISA configured for
/// 100% PIC `opt_level=none` fast baseline emission with preserved frame
/// pointers.
pub fn x86_64_v3_fast_isa() -> Result<&'static dyn cranelift_codegen::isa::TargetIsa, CompileError>
{
    crate::cranelift::cached_fast_isa()
}

/// Runs `f` synchronously on a dedicated Cranelift worker thread with an 8 MiB
/// stack, returning its result.
pub fn run_on_compiler_stack<T, F>(f: F) -> Result<T, CompileError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, CompileError> + Send + 'static,
{
    crate::cranelift::run_on_compiler_stack(f)
}

/// Submits a non-blocking background compilation job prioritized by ascending
/// `cost` (smallest/fastest hot units compile first).
pub fn submit_bg_compile_prioritized<F>(cost: usize, f: F) -> bool
where
    F: FnOnce() + Send + 'static,
{
    crate::cranelift::submit_bg_compile_prioritized(cost, f)
}

/// Fixed-base anonymous `PROT_NONE` virtual reservation with on-demand
/// `PROT_READ | PROT_WRITE` page commitment.
///
/// Designed for dense indexed GC arenas (`objects`, `envs`, `strings`):
/// - [`Self::base_ptr`] never moves across growth, so JIT code can hoist or
///   bake the base pointer once per function without reloading after safepoints.
/// - Uncommitted tail pages remain `PROT_NONE` guard pages, trapping any
///   out-of-bounds index deterministically without leaking adjacent host heap.
pub struct VirtualSlab {
    region: MmapRegion,
    committed: usize,
}

impl VirtualSlab {
    /// Reserves `reserve_bytes` of `PROT_NONE` virtual address space
    /// (`MAP_NORESERVE`, zero physical pages committed initially).
    pub fn reserve(reserve_bytes: usize) -> Result<Self, MemoryError> {
        let len = round_up_page(reserve_bytes.max(1))?;
        let region = MmapRegion::new(len, Prot::None, MapKind::PrivateAnonNoReserve)?;
        Ok(Self {
            region,
            committed: 0,
        })
    }

    /// Fixed base pointer of the virtual reservation (never moves on growth).
    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.region.as_ptr()
    }

    /// Currently committed read/write byte prefix `[0..committed)`.
    #[inline]
    pub fn committed_bytes(&self) -> usize {
        self.committed
    }

    /// Total reserved virtual address span in bytes.
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.region.len()
    }

    /// Ensures at least `min_bytes` from the start of the slab are committed
    /// `PROT_READ | PROT_WRITE` (zero-filled by the kernel on first touch).
    pub fn ensure_committed(&mut self, min_bytes: usize) -> Result<(), MemoryError> {
        if min_bytes <= self.committed {
            return Ok(());
        }
        if min_bytes > self.region.len() {
            return Err(MemoryError::LimitExceeded);
        }
        let page = crate::host_page_size().max(VIRTUAL_SLAB_COMMIT_CHUNK);
        let target = min_bytes
            .checked_add(page - 1)
            .map(|n| (n & !(page - 1)).min(self.region.len()))
            .ok_or(MemoryError::LimitExceeded)?;
        let delta = target - self.committed;
        self.region
            .protect(self.committed, delta, Prot::ReadWrite)?;
        self.committed = target;
        Ok(())
    }

    /// Discards physical pages above `keep_bytes` (rounded up to host page
    /// boundary) and restores `PROT_NONE` guard protection on the tail.
    pub fn decommit_tail(&mut self, keep_bytes: usize) -> Result<(), MemoryError> {
        let page = crate::host_page_size();
        let aligned_keep = keep_bytes
            .checked_add(page - 1)
            .map(|n| n & !(page - 1))
            .unwrap_or(self.committed)
            .min(self.committed);
        if aligned_keep >= self.committed {
            return Ok(());
        }
        let tail_len = self.committed - aligned_keep;
        let _ = self.region.advise_dontneed(aligned_keep, tail_len);
        self.region.protect(aligned_keep, tail_len, Prot::None)?;
        self.committed = aligned_keep;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{CodeArena, CodeOffset, VirtualSlab, x86_64_v3_fast_isa, x86_64_v3_speed_isa};

    #[test]
    fn virtual_slab_preserves_base_across_commit_and_decommit() {
        let mut slab = VirtualSlab::reserve(4 * 1024 * 1024).expect("reserve 4 MiB");
        let base = slab.base_ptr();
        assert_eq!(slab.committed_bytes(), 0);
        assert!(slab.reserved_bytes() >= 4 * 1024 * 1024);

        slab.ensure_committed(1024).expect("commit first chunk");
        assert_eq!(slab.base_ptr(), base);
        assert!(slab.committed_bytes() >= 1024);

        // SAFETY: `[0..1024)` is committed `PROT_READ | PROT_WRITE`.
        unsafe {
            *base = 0x5A;
            *base.add(1023) = 0xA5;
            assert_eq!(*base, 0x5A);
            assert_eq!(*base.add(1023), 0xA5);
        }

        slab.ensure_committed(256 * 1024).expect("grow commit");
        assert_eq!(slab.base_ptr(), base);
        // SAFETY: Earlier committed bytes remain intact and new bytes are zeroed.
        unsafe {
            assert_eq!(*base, 0x5A);
            assert_eq!(*base.add(200 * 1024), 0);
        }

        slab.decommit_tail(4096).expect("decommit tail");
        assert_eq!(slab.committed_bytes(), 4096);
        assert!(slab.ensure_committed(8 * 1024 * 1024).is_err());
    }

    #[test]
    fn jit_facade_exposes_cached_isas_and_wx_code_arena() {
        let speed = x86_64_v3_speed_isa().expect("speed isa");
        let fast = x86_64_v3_fast_isa().expect("fast isa");
        assert_eq!(speed.triple().architecture, fast.triple().architecture);

        // `mov eax, 42; ret`
        let code = [0xb8u8, 42, 0, 0, 0, 0xc3];
        let arena = CodeArena::publish(&code).expect("publish W^X code");
        let ptr = arena.ptr_at(CodeOffset(0));
        // SAFETY: `code` is a valid System V x86-64 function returning `i32` (`42`).
        let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(f(), 42);
    }
}
