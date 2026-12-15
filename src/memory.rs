//! Guard-page linear memory and W^X executable code arenas for x86-64 Linux.
//!
//! - [`CodeArena`] allocates anonymous `RW` pages, copies assembled x86-64-v3
//!   bytes, and switches protections to `RX` (`PROT_READ | PROT_EXEC`) before
//!   execution. Pages are never simultaneously writable and executable.
//! - [`LinearMemory`] reserves an 8 GiB + 64 KiB `PROT_NONE` virtual slab
//!   (`MAP_NORESERVE`) and enables active 64 KiB WebAssembly pages in place
//!   with `mprotect(PROT_READ | PROT_WRITE)`. Any 32-bit guest address plus
//!   32-bit `memarg` offset stays inside the guard slab, allowing zero-branch
//!   bounds checks backed by `SIGSEGV` recovery.

use std::fmt;
use std::ptr::{self, NonNull};

use crate::binary::{MAX_MEM32_PAGES, PAGE_SIZE};

/// Virtual reservation for each 32-bit linear memory: 8 GiB + 64 KiB guard.
///
/// Maximum effective offset is `u32::MAX + u32::MAX + 8 < 0x2_0001_0000`.
pub const GUARD_SLAB_BYTES: usize = (8usize << 30) + (PAGE_SIZE as usize);

/// Errors returned by virtual-memory allocation and protection operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryError {
    MmapFailed(i32),
    MprotectFailed(i32),
    LimitExceeded,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MmapFailed(e) => write!(f, "mmap failed (errno {e})"),
            Self::MprotectFailed(e) => write!(f, "mprotect failed (errno {e})"),
            Self::LimitExceeded => write!(f, "linear memory size exceeds configured limit"),
        }
    }
}

impl std::error::Error for MemoryError {}

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn round_up_page(len: usize) -> usize {
    let page = crate::host_page_size();
    len.checked_add(page - 1)
        .map_or(usize::MAX & !(page - 1), |n| n & !(page - 1))
}

/// Immutable W^X (`PROT_READ | PROT_EXEC`) machine-code mapping.
pub struct CodeArena {
    ptr: NonNull<u8>,
    mapped_len: usize,
    code_len: usize,
}

// SAFETY: `CodeArena` is immutable after publication (`PROT_READ | PROT_EXEC`)
// and may be safely executed concurrently from multiple worker threads.
unsafe impl Send for CodeArena {}
unsafe impl Sync for CodeArena {}

impl CodeArena {
    /// Copies `code` into a fresh anonymous mapping and marks it `PROT_READ | PROT_EXEC`.
    pub fn publish(code: &[u8]) -> Result<Self, MemoryError> {
        let mapped_len = round_up_page(code.len().max(1));
        // SAFETY: Anonymous private RW mapping with valid page-aligned size.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                mapped_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;

        if !code.is_empty() {
            // SAFETY: `ptr` is valid and writable for `mapped_len >= code.len()`.
            unsafe {
                ptr::copy_nonoverlapping(code.as_ptr(), ptr.as_ptr(), code.len());
            }
        }

        // SAFETY: Switching freshly populated code pages from RW to RX (W^X).
        let rc = unsafe {
            libc::mprotect(
                ptr.as_ptr().cast::<libc::c_void>(),
                mapped_len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if rc != 0 {
            let err = last_errno();
            // SAFETY: Unmap on failure to prevent leaks.
            unsafe {
                libc::munmap(ptr.as_ptr().cast::<libc::c_void>(), mapped_len);
            }
            return Err(MemoryError::MprotectFailed(err));
        }

        Ok(Self {
            ptr,
            mapped_len,
            code_len: code.len(),
        })
    }

    /// Base address of the executable code mapping.
    #[inline]
    pub fn base(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Exclusive end address of the mapped code region.
    #[inline]
    pub fn end(&self) -> usize {
        self.ptr.as_ptr() as usize + self.mapped_len
    }

    /// Byte length of the published machine code.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    /// Returns a pointer to the instruction at `offset` bytes from the base.
    ///
    /// # Panics
    /// Panics if `offset` lies outside the mapped executable region.
    #[inline]
    pub fn ptr_at(&self, offset: usize) -> *const u8 {
        assert!(
            offset < self.mapped_len,
            "code offset {offset} out of bounds for arena length {}",
            self.mapped_len
        );
        // SAFETY: Bounds checked above against `self.mapped_len`.
        unsafe { self.ptr.as_ptr().add(offset) }
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `mmap` of size `self.mapped_len`.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.mapped_len);
        }
    }
}

/// Guard-page-backed 32-bit WebAssembly linear memory.
pub struct LinearMemory {
    base: NonNull<u8>,
    pages: u32,
    max_pages: u32,
}

// SAFETY: A `LinearMemory` owns its exclusive mmap slab and is not shared
// concurrently across threads without external synchronization.
unsafe impl Send for LinearMemory {}

impl LinearMemory {
    /// Reserves an 8 GiB + 64 KiB `PROT_NONE` virtual slab and commits `initial_pages`.
    pub fn new(
        initial_pages: u32,
        max_pages: Option<u32>,
        hard_cap_pages: u32,
    ) -> Result<Self, MemoryError> {
        let effective_max = max_pages
            .unwrap_or(MAX_MEM32_PAGES)
            .min(MAX_MEM32_PAGES)
            .min(hard_cap_pages);
        if initial_pages > effective_max {
            return Err(MemoryError::LimitExceeded);
        }

        // SAFETY: `PROT_NONE | MAP_NORESERVE` reserves virtual address space only.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                GUARD_SLAB_BYTES,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let base = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;

        if initial_pages > 0 {
            let bytes = (initial_pages as usize) * (PAGE_SIZE as usize);
            // SAFETY: `bytes <= 4 GiB < GUARD_SLAB_BYTES`.
            let rc = unsafe {
                libc::mprotect(
                    base.as_ptr().cast::<libc::c_void>(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            if rc != 0 {
                let err = last_errno();
                unsafe {
                    libc::munmap(base.as_ptr().cast::<libc::c_void>(), GUARD_SLAB_BYTES);
                }
                return Err(MemoryError::MprotectFailed(err));
            }
        }

        Ok(Self {
            base,
            pages: initial_pages,
            max_pages: effective_max,
        })
    }

    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    #[inline]
    pub fn pages(&self) -> u32 {
        self.pages
    }

    #[inline]
    pub fn max_pages(&self) -> u32 {
        self.max_pages
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        (self.pages as usize) * (PAGE_SIZE as usize)
    }

    /// Returns an immutable slice over the committed linear memory bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[base, base + byte_len)` is `PROT_READ | PROT_WRITE`.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.byte_len()) }
    }

    /// Returns a mutable slice over the committed linear memory bytes.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `[base, base + byte_len)` is `PROT_READ | PROT_WRITE` and uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.byte_len()) }
    }

    /// Grows linear memory in place by `delta` 64 KiB pages. Returns previous page count.
    pub fn grow(&mut self, delta: u32) -> Option<u32> {
        let old_pages = self.pages;
        let new_pages = old_pages.checked_add(delta)?;
        if new_pages > self.max_pages {
            return None;
        }
        if delta > 0 {
            let old_bytes = (old_pages as usize) * (PAGE_SIZE as usize);
            let add_bytes = (delta as usize) * (PAGE_SIZE as usize);
            // SAFETY: `[base + old_bytes, base + old_bytes + add_bytes)` lies within the
            // 8 GiB virtual reservation and is newly promoted from `PROT_NONE` to zeroed `RW`.
            let rc = unsafe {
                libc::mprotect(
                    self.base.as_ptr().add(old_bytes).cast::<libc::c_void>(),
                    add_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            if rc != 0 {
                return None;
            }
            self.pages = new_pages;
        }
        Some(old_pages)
    }
}

impl Drop for LinearMemory {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated with `mmap` of size `GUARD_SLAB_BYTES`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast::<libc::c_void>(), GUARD_SLAB_BYTES);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::{Asm, Reg};

    #[test]
    fn code_arena_executes_emitted_x64_function() {
        // Emit: mov eax, edi; add eax, esi; ret
        let mut asm = Asm::default();
        asm.mov_rr32(Reg::Rax, Reg::Rdi);
        asm.add_rr32(Reg::Rax, Reg::Rsi);
        asm.ret();
        let arena = CodeArena::publish(asm.finish()).expect("publish W^X code");
        // SAFETY: Emitted code matches SysV `extern "C" fn(i32, i32) -> i32`.
        let f: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(arena.base()) };
        assert_eq!(f(19, 23), 42);
        assert_eq!(f(-10, 4), -6);
    }

    #[test]
    fn linear_memory_grow_keeps_base_stable_and_enforces_cap() {
        let mut mem = LinearMemory::new(1, Some(3), 16).expect("allocate memory");
        let base = mem.base_ptr();
        assert_eq!(mem.byte_len(), 65_536);
        mem.as_mut_slice()[123] = 0xab;

        assert_eq!(mem.grow(2), Some(1));
        assert_eq!(mem.base_ptr(), base);
        assert_eq!(mem.pages(), 3);
        assert_eq!(mem.as_slice()[123], 0xab);
        assert_eq!(mem.as_slice()[65_536 + 10], 0);

        // Exceeding max_pages must return None without mutating size.
        assert_eq!(mem.grow(1), None);
        assert_eq!(mem.pages(), 3);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn code_arena_ptr_at_rejects_out_of_bounds_offset() {
        let mut asm = Asm::default();
        asm.ret();
        let arena = CodeArena::publish(asm.finish()).expect("publish W^X code");
        let _ = arena.ptr_at(arena.end() - arena.base() as usize);
    }
}
