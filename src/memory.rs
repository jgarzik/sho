//! Guard-page linear memory, W^X executable code arenas, and RAII `mmap`
//! wrappers for x86-64 Linux.
//!
//! - [`MmapRegion`] centralizes all `mmap`/`mprotect`/`munmap` syscalls behind
//!   a single RAII owner with compile-time W^X protection enums ([`Prot`]).
//! - [`CodeArena`] allocates anonymous `RW` pages, copies assembled x86-64-v3
//!   bytes, and transitions protections to `RX` before execution.
//! - [`LinearMemory`] reserves an 8 GiB + 64 KiB `PROT_NONE` virtual slab
//!   (`MAP_NORESERVE`) for 32-bit memories, or a bounded `PROT_NONE` slab plus
//!   64 KiB guard tail for 64-bit memories, and enables active 64 KiB
//!   WebAssembly pages in place with `mprotect(PROT_READ | PROT_WRITE)`.

use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::binary::{MAX_MEM32_PAGES, PAGE_SIZE};

/// Virtual reservation for each 32-bit linear memory: 8 GiB + 64 KiB guard.
///
/// Maximum effective offset is `u32::MAX + u32::MAX + 16 < 0x2_0001_0000`.
pub const GUARD_SLAB_BYTES: usize = (8usize << 30) + (PAGE_SIZE as usize);

/// x86-64 2 MiB PMD transparent huge page size.
pub(crate) const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

/// Committed linear memory threshold above which transparent huge pages are
/// advised (32 MiB). Keeping smaller memories on 4 KiB pages avoids RSS bloat
/// on short-lived scripts while eliminating page-fault and dTLB overhead on
/// large heaps.
pub(crate) const HUGEPAGE_THRESHOLD_BYTES: usize = 32 * 1024 * 1024;

/// Linux 6.1+ `madvise` advice code for synchronous THP collapse (`MADV_COLLAPSE`).
const MADV_COLLAPSE: libc::c_int = 25;

/// Validated byte offset into a published [`CodeArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodeOffset(pub usize);

impl CodeOffset {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

/// Memory protection state enforcing W^X at the type level (no `RWX` variant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prot {
    None,
    ReadWrite,
    ReadExec,
}

impl Prot {
    #[inline]
    const fn to_libc(self) -> libc::c_int {
        match self {
            Self::None => libc::PROT_NONE,
            Self::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            Self::ReadExec => libc::PROT_READ | libc::PROT_EXEC,
        }
    }
}

/// Anonymous mapping mode for [`MmapRegion::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MapKind {
    PrivateAnon,
    PrivateAnonNoReserve,
}

impl MapKind {
    #[inline]
    const fn to_libc(self) -> libc::c_int {
        match self {
            Self::PrivateAnon => libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            Self::PrivateAnonNoReserve => {
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE
            }
        }
    }
}

/// Errors returned by virtual-memory allocation, protection, and signal setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryError {
    MmapFailed(i32),
    MprotectFailed(i32),
    SignalSetupFailed(i32),
    LimitExceeded,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MmapFailed(e) => write!(f, "mmap failed (errno {e})"),
            Self::MprotectFailed(e) => write!(f, "mprotect failed (errno {e})"),
            Self::SignalSetupFailed(e) => {
                write!(f, "signal handler/stack setup failed (errno {e})")
            }
            Self::LimitExceeded => write!(f, "memory or resource limit exceeded"),
        }
    }
}

impl std::error::Error for MemoryError {}

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

pub(crate) fn round_up_page(len: usize) -> Result<usize, MemoryError> {
    let page = crate::host_page_size();
    len.checked_add(page - 1)
        .map(|n| n & !(page - 1))
        .ok_or(MemoryError::LimitExceeded)
}

/// RAII owner of an anonymous Linux `mmap` virtual memory region.
///
/// Always unmaps the reservation on [`Drop`], including on partial
/// initialization failures after `mmap` succeeds.
pub(crate) struct MmapRegion {
    base: NonNull<u8>,
    len: usize,
}

// SAFETY: An `MmapRegion` owns its anonymous mapping and has no thread affinity;
// moving or sharing an `Arc<MmapRegion>` across threads is safe because base/len
// are immutable, `protect_grow_rw` only monotonically enables `PROT_READ|PROT_WRITE`,
// and `munmap` runs strictly in `Drop` when the last owner is released.
unsafe impl Send for MmapRegion {}
// SAFETY: `MmapRegion` owns an OS virtual address mapping whose thread-safe operations
// enforce exclusive/atomic access at higher layers.
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    /// Reserves `len` bytes (`len > 0`) with initial `prot` and mapping `kind`.
    pub(crate) fn new(len: usize, prot: Prot, kind: MapKind) -> Result<Self, MemoryError> {
        if len == 0 {
            return Err(MemoryError::LimitExceeded);
        }
        // SAFETY: Anonymous private mapping with validated non-zero length and
        // typed Linux `PROT_*` / `MAP_*` flags.
        let raw =
            unsafe { libc::mmap(ptr::null_mut(), len, prot.to_libc(), kind.to_libc(), -1, 0) };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let base = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;
        Ok(Self { base, len })
    }

    /// Maps `len` bytes (`len > 0`) starting at offset 0 of an open file
    /// descriptor (`memfd`) under W^X [`Prot`] (`MAP_SHARED` or `MAP_PRIVATE`).
    pub(crate) fn from_fd(
        fd: std::os::fd::RawFd,
        len: usize,
        prot: Prot,
        shared: bool,
    ) -> Result<Self, MemoryError> {
        if len == 0 || fd < 0 {
            return Err(MemoryError::LimitExceeded);
        }
        let flags = if shared {
            libc::MAP_SHARED
        } else {
            libc::MAP_PRIVATE
        };
        // SAFETY: `fd` is a caller-validated open file descriptor (sealed memfd)
        // with validated non-zero `len` and typed W^X `Prot`.
        let raw = unsafe { libc::mmap(ptr::null_mut(), len, prot.to_libc(), flags, fd, 0) };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let base = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;
        Ok(Self { base, len })
    }

    /// Reserves `len` bytes (`len > 0`) aligned to `align` bytes (power of two).
    ///
    /// Over-reserves virtual address space and unmaps any leading/trailing
    /// unaligned slack so the returned mapping has exact length
    /// `round_up_page(len)` and `base % align == 0`.
    pub(crate) fn new_aligned(
        len: usize,
        align: usize,
        prot: Prot,
        kind: MapKind,
    ) -> Result<Self, MemoryError> {
        if len == 0 || !align.is_power_of_two() {
            return Err(MemoryError::LimitExceeded);
        }
        let page = crate::host_page_size();
        if align <= page {
            return Self::new(len, prot, kind);
        }
        let aligned_len = round_up_page(len)?;
        let slack = align - page;
        let over_len = aligned_len
            .checked_add(slack)
            .ok_or(MemoryError::LimitExceeded)?;

        // SAFETY: Anonymous private mapping with validated non-zero length and
        // typed Linux `PROT_*` / `MAP_*` flags.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                over_len,
                prot.to_libc(),
                kind.to_libc(),
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let raw_ptr = raw.cast::<u8>();
        let raw_addr = raw_ptr as usize;
        let Some(aligned_addr) = raw_addr.checked_add(align - 1).map(|n| n & !(align - 1)) else {
            // SAFETY: Unmap the fresh reservation on address overflow.
            unsafe {
                libc::munmap(raw, over_len);
            }
            return Err(MemoryError::LimitExceeded);
        };
        let prefix = aligned_addr - raw_addr;
        debug_assert!(prefix <= slack && prefix.is_multiple_of(page));
        let suffix = slack - prefix;
        debug_assert!(suffix.is_multiple_of(page));

        if prefix > 0 {
            // SAFETY: `[raw_ptr, raw_ptr + prefix)` is page-aligned leading slack
            // inside the fresh anonymous mapping we exclusively own.
            let rc = unsafe { libc::munmap(raw, prefix) };
            if rc != 0 {
                let err = last_errno();
                // SAFETY: Unmap the entire original reservation on failure.
                unsafe {
                    libc::munmap(raw, over_len);
                }
                return Err(MemoryError::MmapFailed(err));
            }
        }
        // SAFETY: `prefix <= slack < over_len`, keeping the derived pointer
        // inside the same OS mapping and preserving strict provenance.
        let aligned_ptr = unsafe { raw_ptr.add(prefix) };
        if suffix > 0 {
            // SAFETY: `[aligned_ptr + aligned_len, aligned_ptr + aligned_len + suffix)`
            // is page-aligned trailing slack inside the fresh mapping we own.
            let rc = unsafe {
                libc::munmap(aligned_ptr.add(aligned_len).cast::<libc::c_void>(), suffix)
            };
            if rc != 0 {
                let err = last_errno();
                // SAFETY: Unmap the remaining `[aligned_ptr, aligned_ptr + aligned_len + suffix)`.
                unsafe {
                    libc::munmap(aligned_ptr.cast::<libc::c_void>(), aligned_len + suffix);
                }
                return Err(MemoryError::MmapFailed(err));
            }
        }
        let base = NonNull::new(aligned_ptr).ok_or(MemoryError::MmapFailed(0))?;
        Ok(Self {
            base,
            len: aligned_len,
        })
    }

    /// Advises the kernel to back `[offset, offset + len)` with transparent huge
    /// pages (`MADV_HUGEPAGE`). Strictly fail-open: errors (e.g. THP disabled)
    /// are ignored.
    pub(crate) fn advise_hugepage(&self, offset: usize, len: usize) {
        let Some(end) = offset.checked_add(len) else {
            return;
        };
        if len == 0 || end > self.len {
            return;
        }
        // SAFETY: `[self.base + offset, self.base + end)` lies inside this mapping;
        // `MADV_HUGEPAGE` is a non-destructive kernel VMA hint.
        let _ = unsafe {
            libc::madvise(
                self.base.as_ptr().add(offset).cast::<libc::c_void>(),
                len,
                libc::MADV_HUGEPAGE,
            )
        };
    }

    /// Best-effort synchronous collapse (`MADV_COLLAPSE`, Linux 6.1+) of complete
    /// 2 MiB-aligned subranges inside `[offset, offset + len)`. Strictly fail-open.
    pub(crate) fn collapse_hugepages(&self, offset: usize, len: usize) {
        let Some(end) = offset.checked_add(len) else {
            return;
        };
        if len < HUGE_PAGE_BYTES || end > self.len {
            return;
        }
        let base_addr = self.base.as_ptr() as usize;
        let Some(start_addr) = base_addr
            .checked_add(offset)
            .and_then(|a| a.checked_add(HUGE_PAGE_BYTES - 1))
            .map(|a| a & !(HUGE_PAGE_BYTES - 1))
        else {
            return;
        };
        let Some(end_addr) = base_addr
            .checked_add(end)
            .map(|a| a & !(HUGE_PAGE_BYTES - 1))
        else {
            return;
        };
        if end_addr <= start_addr {
            return;
        }
        let start_off = start_addr - base_addr;
        let collapse_len = end_addr - start_addr;
        // SAFETY: `[self.base + start_off, self.base + start_off + collapse_len)`
        // is a 2 MiB-aligned subrange inside this mapping; `MADV_COLLAPSE` is a
        // non-destructive kernel THP promotion request.
        let _ = unsafe {
            libc::madvise(
                self.base.as_ptr().add(start_off).cast::<libc::c_void>(),
                collapse_len,
                MADV_COLLAPSE,
            )
        };
    }

    /// Discards physical pages backing `[offset, offset + len)` via Linux
    /// `MADV_DONTNEED`, guaranteeing subsequent reads return zero-filled pages
    /// while keeping the VMA intact. Returns `true` only if `madvise` succeeded.
    ///
    /// Takes `&mut self` to ensure exclusive ownership (zero active stack frames
    /// or live slices referencing the scrubbed range).
    pub(crate) fn advise_dontneed(&mut self, offset: usize, len: usize) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        if len == 0 {
            return true;
        }
        // SAFETY: `[self.base + offset, self.base + end)` lies inside this
        // exclusively-owned anonymous private mapping (`&mut self`).
        let rc = unsafe {
            libc::madvise(
                self.base.as_ptr().add(offset).cast::<libc::c_void>(),
                len,
                libc::MADV_DONTNEED,
            )
        };
        rc == 0
    }

    /// Maps `len` bytes (`len > 0`) from an open file descriptor (`MAP_SHARED | MAP_POPULATE`),
    /// such as a Linux `io_uring` ring buffer at `IORING_OFF_*`.
    pub(crate) fn map_shared_fd(
        fd: std::os::fd::BorrowedFd<'_>,
        offset: libc::off_t,
        len: usize,
        prot: Prot,
    ) -> Result<Self, MemoryError> {
        use std::os::fd::AsRawFd;
        if len == 0 {
            return Err(MemoryError::LimitExceeded);
        }
        // SAFETY: Validated non-zero length, typed `Prot`, and `MAP_SHARED | MAP_POPULATE`
        // over caller-provided open kernel file descriptor `fd`.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                prot.to_libc(),
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd.as_raw_fd(),
                offset,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let base = NonNull::new(raw.cast::<u8>()).ok_or(MemoryError::MmapFailed(0))?;
        Ok(Self { base, len })
    }

    /// Updates page protections on `[offset, offset + len)` after bounds checking.
    ///
    /// Takes `&mut self` so permissions cannot be revoked while `&[u8]` slices exist.
    pub(crate) fn protect(
        &mut self,
        offset: usize,
        len: usize,
        prot: Prot,
    ) -> Result<(), MemoryError> {
        let end = offset.checked_add(len).ok_or(MemoryError::LimitExceeded)?;
        if end > self.len {
            return Err(MemoryError::LimitExceeded);
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: `[self.base + offset, self.base + end)` lies inside the mapping.
        let rc = unsafe {
            libc::mprotect(
                self.base.as_ptr().add(offset).cast::<libc::c_void>(),
                len,
                prot.to_libc(),
            )
        };
        if rc != 0 {
            return Err(MemoryError::MprotectFailed(last_errno()));
        }
        Ok(())
    }

    /// Monotonically enables `PROT_READ | PROT_WRITE` on newly grown linear-memory
    /// pages `[offset, offset + len)`. Never revokes permissions on already-mapped
    /// pages, so concurrent pinned `io_uring` DMA on earlier ranges stays valid.
    ///
    /// # Safety
    /// The caller must guarantee `[offset, offset + len)` is currently mapped
    /// `PROT_NONE` (unaccessible guard/reserve pages) and not aliased by any
    /// executable or active Rust slice reference.
    pub(crate) unsafe fn protect_grow_rw(
        &self,
        offset: usize,
        len: usize,
    ) -> Result<(), MemoryError> {
        let end = offset.checked_add(len).ok_or(MemoryError::LimitExceeded)?;
        if end > self.len {
            return Err(MemoryError::LimitExceeded);
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: `[self.base + offset, self.base + end)` lies inside the mapping.
        let rc = unsafe {
            libc::mprotect(
                self.base.as_ptr().add(offset).cast::<libc::c_void>(),
                len,
                Prot::ReadWrite.to_libc(),
            )
        };
        if rc != 0 {
            return Err(MemoryError::MprotectFailed(last_errno()));
        }
        Ok(())
    }

    /// Updates page protections on a disjoint page range `[offset, offset + len)`
    /// inside an immutable address-stable mapping (used by `WxSlab` under its
    /// explicit page-state ownership protocol).
    ///
    /// # Safety
    /// Caller must guarantee exclusive ownership of `[offset, offset + len)`
    /// (no concurrent readers, writers, or executors on those pages) and that
    /// `offset` and `len` are page-aligned.
    pub(crate) unsafe fn protect_disjoint(
        &self,
        offset: usize,
        len: usize,
        prot: Prot,
    ) -> Result<(), MemoryError> {
        let end = offset.checked_add(len).ok_or(MemoryError::LimitExceeded)?;
        if end > self.len {
            return Err(MemoryError::LimitExceeded);
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: `[self.base + offset, self.base + end)` lies inside the mapping
        // and caller guarantees exclusive ownership of those disjoint pages.
        let rc = unsafe {
            libc::mprotect(
                self.base.as_ptr().add(offset).cast::<libc::c_void>(),
                len,
                prot.to_libc(),
            )
        };
        if rc != 0 {
            return Err(MemoryError::MprotectFailed(last_errno()));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn end(&self) -> usize {
        self.base.as_ptr() as usize + self.len
    }

    /// Returns a shared byte slice over `[offset, offset + len)`.
    ///
    /// # Safety
    /// The caller must guarantee `[offset, offset + len)` is currently mapped
    /// with at least read permission (`Prot::ReadWrite` or `Prot::ReadExec`).
    #[inline]
    pub(crate) unsafe fn as_slice(&self, offset: usize, len: usize) -> &[u8] {
        let end = offset.checked_add(len).expect("slice offset overflow");
        assert!(end <= self.len, "slice out of mmap bounds");
        // SAFETY: Bounds checked above; readability guaranteed by caller.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr().add(offset), len) }
    }

    /// Returns an exclusive mutable byte slice over `[offset, offset + len)`.
    ///
    /// # Safety
    /// The caller must guarantee `[offset, offset + len)` is currently mapped
    /// writable (`Prot::ReadWrite`).
    #[inline]
    pub(crate) unsafe fn as_mut_slice(&mut self, offset: usize, len: usize) -> &mut [u8] {
        let end = offset.checked_add(len).expect("slice offset overflow");
        assert!(end <= self.len, "slice out of mmap bounds");
        // SAFETY: Bounds checked above; writability and uniqueness guaranteed by caller.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr().add(offset), len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated via `libc::mmap` with length `self.len`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast::<libc::c_void>(), self.len);
        }
    }
}

enum CodeBacking {
    Mmap(MmapRegion),
    /// Page-aligned slice inside a 2 MiB strict single-mapping W^X slab.
    Slab {
        slice: Arc<crate::wx_arena::WxSlabSlice>,
        offset: usize,
    },
    /// Immutable executable machine code linked directly into an ELF `.text`
    /// section (zero `mmap`/`mprotect`, OS-shared across processes).
    Static(*const u8),
}

/// Immutable W^X (`PROT_READ | PROT_EXEC`) machine-code mapping or static ELF
/// `.text` section.
pub struct CodeArena {
    backing: CodeBacking,
    code_len: usize,
}

impl std::fmt::Debug for CodeArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeArena")
            .field("base", &self.base())
            .field("code_len", &self.code_len)
            .finish()
    }
}

// SAFETY: `MmapRegion` (published `PROT_READ | PROT_EXEC`), `WxSlabSlice`
// (strictly immutable `Executable` slab slice), and `Static` (`'static` ELF
// `.text`) are safe to move and execute concurrently across threads.
unsafe impl Send for CodeArena {}
// SAFETY: `CodeArena` points to immutable W^X executable code pages.
unsafe impl Sync for CodeArena {}

impl CodeArena {
    /// Publishes `code` into strict single-mapping W^X (`PROT_READ | PROT_EXEC`)
    /// memory via the global 2 MiB slab pool (or a dedicated `mmap` for payloads
    /// exceeding `WX_MAX_POOLED_BYTES`).
    pub fn publish(code: &[u8]) -> Result<Self, MemoryError> {
        crate::wx_arena::global_wx_pool().publish(code)
    }

    /// Packs multiple related machine-code units into a single contiguous W^X
    /// publication span with one `mprotect(RX)` transition.
    pub fn publish_batch(units: &[&[u8]]) -> Result<Vec<Self>, MemoryError> {
        crate::wx_arena::global_wx_pool().publish_batch(units)
    }

    /// Allocates a dedicated anonymous mapping for a single code payload and
    /// switches it to `PROT_READ | PROT_EXEC` (used for oversized `> 1 MiB` units).
    pub(crate) fn publish_dedicated(code: &[u8]) -> Result<Self, MemoryError> {
        let mapped_len = round_up_page(code.len().max(1))?;
        let mut region = MmapRegion::new(mapped_len, Prot::ReadWrite, MapKind::PrivateAnon)?;

        if !code.is_empty() {
            // SAFETY: `region` was just mapped `Prot::ReadWrite` for `mapped_len >= code.len()`.
            let dst = unsafe { region.as_mut_slice(0, code.len()) };
            dst.copy_from_slice(code);
        }
        if mapped_len > code.len() {
            // SAFETY: Trailing bytes in the freshly allocated RW page are padded with `int3`.
            let pad = unsafe { region.as_mut_slice(code.len(), mapped_len - code.len()) };
            pad.fill(0xcc);
        }

        // Enforce W^X: transition pages from RW to RX before exposing the arena.
        // If `protect` fails, `region` automatically unmaps on drop.
        region.protect(0, mapped_len, Prot::ReadExec)?;

        Ok(Self {
            backing: CodeBacking::Mmap(region),
            code_len: code.len(),
        })
    }

    /// Maps an immutable, fully-sealed Linux `memfd` (`F_SEAL_WRITE |
    /// F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`) as `MAP_SHARED`
    /// `PROT_READ | PROT_EXEC` so multiple OS processes share identical physical
    /// executable pages while kernel seals guarantee immutability (no TOCTOU,
    /// no `SIGBUS`, and no `mprotect(PROT_WRITE)` escalation).
    pub fn from_shared_memfd(fd: std::os::fd::RawFd, code_len: usize) -> Result<Self, MemoryError> {
        if code_len == 0 {
            return Err(MemoryError::LimitExceeded);
        }
        let required_seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        // SAFETY: `fd` is an open descriptor; `F_GET_SEALS` takes no extra args.
        let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
        if seals < 0 || (seals & required_seals) != required_seals {
            return Err(MemoryError::MmapFailed(libc::EPERM));
        }

        // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `fd` is open and `&mut st` points to valid writable storage;
        // invoke `SYS_fstat` directly so glibc 2.33–2.38 does not rewrite `fstat`
        // into `newfstatat` (which strict renderer seccomp filters deny).
        if unsafe { libc::syscall(libc::SYS_fstat, fd, &raw mut st) } != 0 {
            return Err(MemoryError::MmapFailed(last_errno()));
        }
        let file_len = usize::try_from(st.st_size).map_err(|_| MemoryError::LimitExceeded)?;
        let mapped_len = round_up_page(code_len)?;
        if file_len < mapped_len {
            return Err(MemoryError::LimitExceeded);
        }

        let region = MmapRegion::from_fd(fd, mapped_len, Prot::ReadExec, true)?;
        Ok(Self {
            backing: CodeBacking::Mmap(region),
            code_len,
        })
    }

    #[inline]
    pub(crate) fn from_slab_slice(
        slice: Arc<crate::wx_arena::WxSlabSlice>,
        offset: usize,
        code_len: usize,
    ) -> Self {
        Self {
            backing: CodeBacking::Slab { slice, offset },
            code_len,
        }
    }

    /// Wraps an already-mapped immutable `'static` executable `.text` range.
    ///
    /// # Safety
    /// `[base, base + code_len)` must remain mapped `PROT_READ | PROT_EXEC` and
    /// immutable for `'static`.
    #[inline]
    pub(crate) unsafe fn from_static_text(base: *const u8, code_len: usize) -> Self {
        Self {
            backing: CodeBacking::Static(base),
            code_len,
        }
    }

    /// Base address of the executable code mapping.
    #[inline]
    pub fn base(&self) -> *const u8 {
        match &self.backing {
            CodeBacking::Mmap(r) => r.as_ptr(),
            CodeBacking::Slab { slice, offset } => {
                // SAFETY: `offset` was validated inside `slice` at publication time.
                unsafe { slice.base_ptr().add(*offset) }
            }
            CodeBacking::Static(base) => *base,
        }
    }

    /// Immutable byte view over the published executable machine code.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.code_len == 0 {
            return &[];
        }
        // SAFETY: `[self.base(), self.base() + self.code_len)` is always mapped
        // immutable `PROT_READ | PROT_EXEC` (or `'static` `.text`).
        unsafe { std::slice::from_raw_parts(self.base(), self.code_len) }
    }

    /// Exclusive end address of the published machine code (`base + code_len`).
    #[inline]
    pub fn end(&self) -> usize {
        self.base() as usize + self.code_len
    }

    /// Byte length of the published machine code.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    /// Returns a pointer to the instruction at `offset` bytes from the base.
    ///
    /// # Panics
    /// Panics if `offset` lies outside the published code (`offset >= code_len`).
    #[inline]
    pub fn ptr_at(&self, offset: CodeOffset) -> *const u8 {
        assert!(
            offset.0 < self.code_len,
            "code offset {} out of bounds for code length {}",
            offset.0,
            self.code_len
        );
        // SAFETY: Bounds checked above against `self.code_len`.
        unsafe { self.base().add(offset.0) }
    }

    /// Casts the verified entry point at `offset` to a typed `extern "C"` function pointer.
    ///
    /// # Safety
    /// Caller must ensure `T` is a function pointer whose ABI matches the
    /// emitted machine code at `offset`.
    #[inline]
    pub(crate) unsafe fn fn_ptr<T: Copy>(&self, offset: CodeOffset) -> T {
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*const u8>(),
            "CodeArena::fn_ptr requires a function-pointer type"
        );
        let ptr = self.ptr_at(offset);
        // SAFETY: Size verified above; ABI compatibility guaranteed by caller.
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

/// Linear memory backed by `PROT_NONE` virtual reservation and in-place `mprotect` growth.
///
/// 32-bit memories reserve an 8 GiB + 64 KiB guard slab for zero-branch SFI bounds
/// checking. 64-bit memories (`Memory64`) reserve a bounded slab capped by
/// `hard_cap_pages` plus a 64 KiB `PROT_NONE` guard tail so the base pointer never
/// moves while explicit Spectre-v1-clamped software bounds checks enforce 64-bit limits.
pub struct LinearMemory {
    region: Option<Arc<MmapRegion>>,
    pages: u64,
    max_pages: u64,
    hugepage_advised: bool,
}

impl LinearMemory {
    /// Reserves an 8 GiB + 64 KiB `PROT_NONE` virtual slab and commits `initial_pages`
    /// for a 32-bit linear memory.
    #[cfg(test)]
    pub fn new(
        initial_pages: u32,
        max_pages: Option<u32>,
        hard_cap_pages: u32,
    ) -> Result<Self, MemoryError> {
        Self::new_with_mode(
            false,
            u64::from(initial_pages),
            max_pages.map(u64::from),
            hard_cap_pages,
        )
    }

    /// Allocates a 32-bit (8 GiB guard slab) or 64-bit (bounded reservation + guard tail)
    /// linear memory and commits `initial_pages`.
    pub fn new_with_mode(
        is_64: bool,
        initial_pages: u64,
        max_pages: Option<u64>,
        hard_cap_pages: u32,
    ) -> Result<Self, MemoryError> {
        let cap = u64::from(hard_cap_pages);
        let spec_cap = if is_64 {
            crate::binary::MAX_MEM64_PAGES
        } else {
            u64::from(MAX_MEM32_PAGES)
        };
        let effective_max = max_pages.unwrap_or(spec_cap).min(spec_cap).min(cap);
        if initial_pages > effective_max {
            return Err(MemoryError::LimitExceeded);
        }

        let slab_bytes = if is_64 {
            // Bounded reservation for Memory64 plus one 64 KiB `PROT_NONE` guard tail
            // (so even a 0-page memory has a non-null `PROT_NONE` base for Spectre clamping).
            let max_bytes = usize::try_from(effective_max)
                .ok()
                .and_then(|p| p.checked_mul(PAGE_SIZE as usize))
                .ok_or(MemoryError::LimitExceeded)?;
            max_bytes
                .checked_add(PAGE_SIZE as usize)
                .ok_or(MemoryError::LimitExceeded)?
        } else {
            GUARD_SLAB_BYTES
        };

        let mut region = if slab_bytes >= HUGE_PAGE_BYTES {
            MmapRegion::new_aligned(
                slab_bytes,
                HUGE_PAGE_BYTES,
                Prot::None,
                MapKind::PrivateAnonNoReserve,
            )?
        } else {
            MmapRegion::new(slab_bytes, Prot::None, MapKind::PrivateAnonNoReserve)?
        };
        let mut hugepage_advised = false;
        if initial_pages > 0 {
            let bytes = usize::try_from(initial_pages)
                .ok()
                .and_then(|p| p.checked_mul(PAGE_SIZE as usize))
                .ok_or(MemoryError::LimitExceeded)?;
            region.protect(0, bytes, Prot::ReadWrite)?;
            if bytes >= HUGEPAGE_THRESHOLD_BYTES {
                region.advise_hugepage(0, bytes);
                hugepage_advised = true;
            }
        }

        Ok(Self {
            region: Some(Arc::new(region)),
            pages: initial_pages,
            max_pages: effective_max,
            hugepage_advised,
        })
    }

    /// Releases this handle's reference to the virtual memory slab and resets
    /// `pages` to 0. The underlying OS mapping is unmapped once all pinned
    /// `Arc<MmapRegion>` DMA references have dropped.
    pub(crate) fn release(&mut self) {
        self.region = None;
        self.pages = 0;
        self.max_pages = 0;
        self.hugepage_advised = false;
    }

    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.region.as_ref().map_or(ptr::null_mut(), |r| r.as_ptr())
    }

    /// Total reserved virtual address slab length in bytes (committed + guard pages).
    #[inline]
    pub fn slab_len(&self) -> usize {
        self.region.as_ref().map_or(0, |r| r.len())
    }

    #[inline]
    pub fn pages(&self) -> u64 {
        self.pages
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        (self.pages as usize) * (PAGE_SIZE as usize)
    }

    /// Returns an immutable slice over the committed linear memory bytes.
    ///
    /// Callers must ensure no concurrent kernel `io_uring` DMA is mutating
    /// memory while this slice is live; kernel/runtime paths with active DMA
    /// should use [`Self::read_raw`] / [`Self::write_raw`] instead.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.region {
            // SAFETY: `[0, self.byte_len())` is committed `Prot::ReadWrite`.
            Some(r) => unsafe { r.as_slice(0, self.byte_len()) },
            None => &[],
        }
    }

    /// Returns a mutable slice over the committed linear memory bytes.
    ///
    /// Callers must ensure no concurrent kernel `io_uring` DMA overlaps this
    /// borrow; kernel/runtime paths with active DMA should use
    /// [`Self::write_raw`] / [`Self::fill_raw`] instead.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.byte_len();
        match &self.region {
            // SAFETY: `[0, len)` is committed `Prot::ReadWrite` and `&mut self`
            // serializes host Rust slice borrows; pinned `io_uring` regions keep
            // the backing mapping alive via `Arc<MmapRegion>`.
            Some(r) => unsafe { std::slice::from_raw_parts_mut(r.as_ptr(), len) },
            None => &mut [],
        }
    }

    /// Validates `[offset, offset + len)` lies inside committed linear memory and
    /// returns a lifetime-pinning `Arc<MmapRegion>` alongside the raw pointer to
    /// `base + offset` for zero-copy `io_uring` DMA.
    #[inline]
    pub(crate) fn pin_range(
        &self,
        offset: usize,
        len: usize,
    ) -> Option<(Arc<MmapRegion>, *mut u8)> {
        let end = offset.checked_add(len)?;
        if end > self.byte_len() {
            return None;
        }
        let region = Arc::clone(self.region.as_ref()?);
        // SAFETY: `end <= self.byte_len() <= region.len()`.
        let ptr = unsafe { region.as_ptr().add(offset) };
        Some((region, ptr))
    }

    /// Copies `dst.len()` bytes out of `[offset, offset + dst.len())` via raw
    /// pointer copy without forming a whole-memory slice borrow.
    #[inline]
    pub(crate) fn read_raw(&self, offset: usize, dst: &mut [u8]) -> bool {
        let Some(end) = offset.checked_add(dst.len()) else {
            return false;
        };
        if end > self.byte_len() {
            return false;
        }
        let Some(region) = self.region.as_ref() else {
            return dst.is_empty();
        };
        if !dst.is_empty() {
            // SAFETY: `[offset, end)` is committed readable memory disjoint from `dst`.
            unsafe {
                ptr::copy_nonoverlapping(region.as_ptr().add(offset), dst.as_mut_ptr(), dst.len());
            }
        }
        true
    }

    /// Copies `src` into `[offset, offset + src.len())` via raw pointer copy
    /// without forming a whole-memory mutable slice borrow.
    #[inline]
    pub(crate) fn write_raw(&mut self, offset: usize, src: &[u8]) -> bool {
        let Some(end) = offset.checked_add(src.len()) else {
            return false;
        };
        if end > self.byte_len() {
            return false;
        }
        let Some(region) = self.region.as_ref() else {
            return src.is_empty();
        };
        if !src.is_empty() {
            // SAFETY: `[offset, end)` is committed writable memory disjoint from `src`.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), region.as_ptr().add(offset), src.len());
            }
        }
        true
    }

    /// Fills `[offset, offset + len)` with `val` via raw pointer write without
    /// forming a whole-memory mutable slice borrow.
    #[inline]
    pub(crate) fn fill_raw(&mut self, offset: usize, val: u8, len: usize) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > self.byte_len() {
            return false;
        }
        let Some(region) = self.region.as_ref() else {
            return len == 0;
        };
        if len > 0 {
            // SAFETY: `[offset, end)` is committed writable memory owned by `self`.
            unsafe {
                ptr::write_bytes(region.as_ptr().add(offset), val, len);
            }
        }
        true
    }

    /// Copies `len` bytes within this linear memory via raw pointer copy
    /// (handling overlapping ranges safely without forming whole-memory slices).
    #[inline]
    pub fn copy_within_bytes(&mut self, src: usize, dst: usize, len: usize) -> bool {
        let byte_len = self.byte_len();
        let Some(src_end) = src.checked_add(len) else {
            return false;
        };
        let Some(dst_end) = dst.checked_add(len) else {
            return false;
        };
        if src_end > byte_len || dst_end > byte_len {
            return false;
        }
        if len > 0 {
            let Some(region) = self.region.as_ref() else {
                return false;
            };
            // SAFETY: Both `[src, src_end)` and `[dst, dst_end)` lie inside
            // committed `ReadWrite` memory; `ptr::copy` permits overlap.
            unsafe {
                ptr::copy(region.as_ptr().add(src), region.as_ptr().add(dst), len);
            }
        }
        true
    }

    /// Copies `len` bytes from another linear memory at `src` into `self` at `dst`
    /// via raw pointer copy without forming whole-memory slices.
    #[inline]
    pub fn copy_from_memory(&mut self, other: &Self, src: usize, dst: usize, len: usize) -> bool {
        let Some(src_end) = src.checked_add(len) else {
            return false;
        };
        let Some(dst_end) = dst.checked_add(len) else {
            return false;
        };
        if src_end > other.byte_len() || dst_end > self.byte_len() {
            return false;
        }
        if len > 0 {
            let (Some(src_reg), Some(dst_reg)) = (other.region.as_ref(), self.region.as_ref())
            else {
                return false;
            };
            // SAFETY: `self` and `other` are distinct `LinearMemory` allocations
            // (`&mut self` vs `&Self`) with validated committed ranges.
            unsafe {
                ptr::copy_nonoverlapping(src_reg.as_ptr().add(src), dst_reg.as_ptr().add(dst), len);
            }
        }
        true
    }

    /// Grows linear memory in place by `delta` 64 KiB pages. Returns previous page count.
    pub fn grow(&mut self, delta: u64) -> Option<u64> {
        let old_pages = self.pages;
        let new_pages = old_pages.checked_add(delta)?;
        if new_pages > self.max_pages {
            return None;
        }
        let region = self.region.as_ref()?;
        if delta > 0 {
            let old_bytes = usize::try_from(old_pages)
                .ok()?
                .checked_mul(PAGE_SIZE as usize)?;
            let add_bytes = usize::try_from(delta)
                .ok()?
                .checked_mul(PAGE_SIZE as usize)?;
            // SAFETY: `[old_bytes, old_bytes + add_bytes)` are currently unmapped
            // `PROT_NONE` reserve pages past the active linear memory end.
            unsafe { region.protect_grow_rw(old_bytes, add_bytes) }.ok()?;
            self.pages = new_pages;
            let new_bytes = old_bytes + add_bytes;
            if new_bytes >= HUGEPAGE_THRESHOLD_BYTES {
                if !self.hugepage_advised {
                    region.advise_hugepage(0, new_bytes);
                    if old_bytes >= HUGE_PAGE_BYTES {
                        region.collapse_hugepages(0, old_bytes);
                    }
                    self.hugepage_advised = true;
                } else {
                    region.advise_hugepage(old_bytes, add_bytes);
                }
            }
        }
        Some(old_pages)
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
        let arena = CodeArena::publish(asm.try_finish().expect("valid x64 label fixups"))
            .expect("publish W^X code");
        // SAFETY: Emitted code matches SysV `extern "C" fn(i32, i32) -> i32`.
        let f: extern "C" fn(i32, i32) -> i32 = unsafe { arena.fn_ptr(CodeOffset(0)) };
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
        let arena = CodeArena::publish(asm.try_finish().expect("valid x64 label fixups"))
            .expect("publish W^X code");
        assert_eq!(arena.end(), arena.base() as usize + arena.code_len());
        let _ = arena.ptr_at(CodeOffset(arena.code_len()));
    }

    #[test]
    fn mmap_region_rejects_zero_and_oob_protect() {
        assert_eq!(
            MmapRegion::new(0, Prot::ReadWrite, MapKind::PrivateAnon).err(),
            Some(MemoryError::LimitExceeded)
        );
        let mut r = MmapRegion::new(
            crate::host_page_size(),
            Prot::ReadWrite,
            MapKind::PrivateAnon,
        )
        .expect("allocate 1 page");
        assert_eq!(
            r.protect(0, r.len() + 1, Prot::None),
            Err(MemoryError::LimitExceeded)
        );
        assert_eq!(
            r.protect(usize::MAX, 1, Prot::None),
            Err(MemoryError::LimitExceeded)
        );
    }

    #[test]
    fn linear_memory_is_2mib_aligned_and_advises_hugepages_above_threshold() {
        let mut mem = LinearMemory::new(32, Some(1024), 1024).expect("allocate 2 MiB initial");
        assert_eq!(mem.base_ptr() as usize % HUGE_PAGE_BYTES, 0);
        assert_eq!(mem.slab_len(), GUARD_SLAB_BYTES);
        assert!(!mem.hugepage_advised);

        // Touch the first 2 MiB prefix so crossing the 32 MiB threshold exercises
        // both `MADV_HUGEPAGE` and fail-open `MADV_COLLAPSE`.
        let slice = mem.as_mut_slice();
        slice[0] = 0x5a;
        slice[HUGE_PAGE_BYTES - 1] = 0xa5;

        // Grow across the 32 MiB threshold (32 + 512 = 544 pages = 34 MiB).
        assert_eq!(mem.grow(512), Some(32));
        assert!(mem.hugepage_advised);
        assert_eq!(mem.base_ptr() as usize % HUGE_PAGE_BYTES, 0);
        assert_eq!(mem.as_slice()[0], 0x5a);
        assert_eq!(mem.as_slice()[HUGE_PAGE_BYTES - 1], 0xa5);

        // Touch newly grown region and grow further past threshold.
        mem.as_mut_slice()[HUGEPAGE_THRESHOLD_BYTES] = 0x3c;
        assert_eq!(mem.grow(64), Some(544));
        assert_eq!(mem.as_slice()[HUGEPAGE_THRESHOLD_BYTES], 0x3c);

        // `MmapRegion::new_aligned` rejects invalid alignments.
        assert_eq!(
            MmapRegion::new_aligned(4096, 3, Prot::None, MapKind::PrivateAnonNoReserve).err(),
            Some(MemoryError::LimitExceeded)
        );
    }
}
