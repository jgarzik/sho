//! Pure-Rust Linux 6.6+ `io_uring` wrapper built strictly over `libc::syscall`
//! and RAII [`MmapRegion`]s.
//!
//! Uses `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
//! IORING_SETUP_TASKRUN_FLAG | IORING_SETUP_NO_SQARRAY` for optimal per-worker
//! thread-local submission and `IORING_OP_MSG_RING` for lockless inter-worker /
//! host-to-worker wakeups.

use std::cell::RefCell;
use std::io;
use std::marker::PhantomData;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::memory::{MmapRegion, Prot};

// x86-64 Linux io_uring syscall numbers (`asm/unistd_64.h`).
const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const SYS_IO_URING_REGISTER: libc::c_long = 427;

// `io_uring_setup` flags (`linux/io_uring.h`).
const IORING_SETUP_TASKRUN_FLAG: u32 = 1 << 9;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
const IORING_SETUP_NO_SQARRAY: u32 = 1 << 16;

// `io_uring_enter` flags.
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_REGISTERED_RING: u32 = 1 << 4;

// `io_uring_register` opcodes and flags (`linux/io_uring.h`).
const IORING_REGISTER_RING_FDS: u32 = 20;
const IORING_UNREGISTER_RING_FDS: u32 = 21;

// `io_uring_sqe.flags`.
const IOSQE_ASYNC: u8 = 1 << 4;

// `sq_ring->flags`.
const IORING_SQ_CQ_OVERFLOW: u32 = 1 << 1;
const IORING_SQ_TASKRUN: u32 = 1 << 2;

// `io_uring_params.features`.
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;

// `mmap` ring offsets.
const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

// Opcodes (`enum io_uring_op`).
#[cfg(test)]
const IORING_OP_NOP: u8 = 0;
const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_SENDMSG: u8 = 9;
const IORING_OP_RECVMSG: u8 = 10;
const IORING_OP_TIMEOUT: u8 = 11;
const IORING_OP_ACCEPT: u8 = 13;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_CONNECT: u8 = 16;
const IORING_OP_CLOSE: u8 = 19;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_OP_SEND: u8 = 26;
const IORING_OP_RECV: u8 = 27;
const IORING_OP_OPENAT2: u8 = 28;
const IORING_OP_SHUTDOWN: u8 = 34;
const IORING_OP_RENAMEAT: u8 = 35;
const IORING_OP_UNLINKAT: u8 = 36;
const IORING_OP_MKDIRAT: u8 = 37;
const IORING_OP_MSG_RING: u8 = 40;
const IORING_OP_SOCKET: u8 = 45;

/// `IORING_OP_FSYNC` flag for `fdatasync(2)`.
pub(crate) const IORING_FSYNC_DATASYNC: u32 = 1 << 0;
/// `IoUringCqe.flags`: multishot SQE remains armed and will emit more CQEs.
pub(crate) const IORING_CQE_F_MORE: u32 = 1 << 1;
/// `IORING_OP_ACCEPT` `ioprio` flag: multishot accept.
const IORING_ACCEPT_MULTISHOT: u16 = 1 << 0;

// `IORING_OP_MSG_RING` command type (`sqe.addr`).
const IORING_MSG_DATA: u64 = 0;

// `IORING_OP_ASYNC_CANCEL` flags.
const IORING_ASYNC_CANCEL_ALL: u32 = 1 << 0;
const IORING_ASYNC_CANCEL_ANY: u32 = 1 << 2;
const IORING_ASYNC_CANCEL_USERDATA: u32 = 1 << 4;

/// Kernel `struct __kernel_timespec` for `IORING_OP_TIMEOUT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KernelTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

impl KernelTimespec {
    pub const fn from_duration(d: Duration) -> Self {
        let secs = d.as_secs();
        let clamped_secs = if secs > i64::MAX as u64 {
            i64::MAX
        } else {
            secs as i64
        };
        Self {
            tv_sec: clamped_secs,
            tv_nsec: d.subsec_nanos() as i64,
        }
    }
}

/// Linux `struct io_uring_sqe` (exact 64-byte ABI layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off_or_addr2: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad2: u64,
}

impl Default for IoUringSqe {
    fn default() -> Self {
        Self {
            opcode: 0,
            flags: 0,
            ioprio: 0,
            fd: -1,
            off_or_addr2: 0,
            addr: 0,
            len: 0,
            op_flags: 0,
            user_data: 0,
            buf_index: 0,
            personality: 0,
            splice_fd_in: 0,
            addr3: 0,
            pad2: 0,
        }
    }
}

/// Linux `struct io_uring_cqe` (exact 16-byte ABI layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoSqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoCqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqRingOffsets,
    cq_off: IoCqRingOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoUringRsrcUpdate {
    offset: u32,
    resv: u32,
    data: u64,
}

const _: () = {
    assert!(std::mem::size_of::<IoUringSqe>() == 64);
    assert!(std::mem::size_of::<IoUringCqe>() == 16);
    assert!(std::mem::size_of::<IoUringParams>() == 120);
    assert!(std::mem::size_of::<IoUringRsrcUpdate>() == 16);
};

/// Shared RAII owner of an `io_uring` file descriptor.
///
/// Holding an `Arc<IoUringFd>` guarantees the kernel ring fd remains open (and
/// never subject to fd-number reuse) for cross-thread `IORING_OP_MSG_RING`
/// wakeups until every reference is dropped.
pub(crate) struct IoUringFd(OwnedFd);

impl IoUringFd {
    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Error returned when the local SQ ring has no free slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RingFull;

/// Single-issuer Linux 6.6+ `io_uring` instance backed by RAII [`MmapRegion`]s.
///
/// Always enables `IORING_SETUP_NO_SQARRAY` so the SQ ring indexes directly
/// into the `sqes` array without an indirection table. Intentionally `!Send`
/// and `!Sync` because `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`
/// binds submissions to the creating OS thread.
pub(crate) struct IoUring {
    fd: Arc<IoUringFd>,
    /// Optional per-thread registered ring fd index from
    /// `IORING_REGISTER_RING_FDS` (set only on `IORING_SETUP_SINGLE_ISSUER`
    /// rings and unregistered in `Drop` on the owning thread).
    registered_ring_index: Option<u32>,
    // Keep ring mappings alive for the entire lifetime of the ring.
    sq_ring: MmapRegion,
    cq_ring: Option<MmapRegion>,
    sqes: MmapRegion,
    sq_head_off: usize,
    sq_tail_off: usize,
    sq_flags_off: usize,
    sq_mask: u32,
    sq_entries: u32,
    sq_local_tail: u32,
    cq_head_off: usize,
    cq_tail_off: usize,
    cq_cqes_off: usize,
    cq_mask: u32,
    _not_send: PhantomData<*const ()>,
}

impl IoUring {
    /// Creates a new `io_uring` with `IORING_SETUP_SINGLE_ISSUER |
    /// IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG |
    /// IORING_SETUP_NO_SQARRAY` bound to the calling thread.
    pub fn new(entries: u32) -> io::Result<Self> {
        Self::new_with_flags(
            entries,
            IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG,
        )
    }

    fn new_with_flags(entries: u32, flags: u32) -> io::Result<Self> {
        let mut params = IoUringParams {
            flags: flags | IORING_SETUP_NO_SQARRAY,
            ..IoUringParams::default()
        };
        // SAFETY: `io_uring_setup` syscall with valid pointer to zeroed `IoUringParams`.
        let ret = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries as libc::c_uint,
                (&raw mut params) as *mut libc::c_void,
            )
        };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: Kernel returned a fresh valid file descriptor.
        let owned_fd = unsafe { OwnedFd::from_raw_fd(ret as RawFd) };
        let borrowed_fd = owned_fd.as_fd();

        // With `IORING_SETUP_NO_SQARRAY` (Linux 6.6+), the kernel omits the
        // `sq_array` indirection table (`params.sq_off.array == 0`).
        let sq_ring_sz = [
            params.sq_off.head,
            params.sq_off.tail,
            params.sq_off.ring_mask,
            params.sq_off.ring_entries,
            params.sq_off.flags,
            params.sq_off.dropped,
        ]
        .into_iter()
        .max()
        .unwrap_or(0) as usize
            + std::mem::size_of::<u32>();
        let cq_ring_sz = params.cq_off.cqes as usize
            + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;

        let sq_map_len = if single_mmap {
            sq_ring_sz.max(cq_ring_sz)
        } else {
            sq_ring_sz
        };
        let sq_ring =
            MmapRegion::map_shared_fd(borrowed_fd, IORING_OFF_SQ_RING, sq_map_len, Prot::ReadWrite)
                .map_err(|e| io::Error::other(e.to_string()))?;
        let cq_ring = if single_mmap {
            None
        } else {
            Some(
                MmapRegion::map_shared_fd(
                    borrowed_fd,
                    IORING_OFF_CQ_RING,
                    cq_ring_sz,
                    Prot::ReadWrite,
                )
                .map_err(|e| io::Error::other(e.to_string()))?,
            )
        };
        let sqes_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let sqes =
            MmapRegion::map_shared_fd(borrowed_fd, IORING_OFF_SQES, sqes_len, Prot::ReadWrite)
                .map_err(|e| io::Error::other(e.to_string()))?;

        // SAFETY: `params.sq_off.ring_mask` is a kernel-validated `u32` offset inside `sq_ring`.
        let sq_mask = unsafe {
            *(sq_ring
                .as_ptr()
                .add(params.sq_off.ring_mask as usize)
                .cast::<u32>())
        };
        // SAFETY: `params.sq_off.ring_entries` is a kernel-validated `u32` offset inside `sq_ring`.
        let sq_entries = unsafe {
            *(sq_ring
                .as_ptr()
                .add(params.sq_off.ring_entries as usize)
                .cast::<u32>())
        };
        let cq_base = cq_ring.as_ref().unwrap_or(&sq_ring).as_ptr();
        // SAFETY: `params.cq_off.ring_mask` is a kernel-validated `u32` offset inside `cq_base`.
        let cq_mask = unsafe { *(cq_base.add(params.cq_off.ring_mask as usize).cast::<u32>()) };
        // SAFETY: `params.sq_off.tail` is a kernel-validated `AtomicU32` offset inside `sq_ring`.
        let sq_local_tail = unsafe {
            (*(sq_ring
                .as_ptr()
                .add(params.sq_off.tail as usize)
                .cast::<AtomicU32>()))
            .load(Ordering::Relaxed)
        };

        // Register the ring fd on `SINGLE_ISSUER` rings to bypass kernel
        // `fget`/`fput` refcount traffic on every `io_uring_enter`. Shared
        // cross-thread fallback rings omit `SINGLE_ISSUER` and keep raw fd
        // enters; per-thread slot exhaustion (`ENOSPC` above 16 rings/thread)
        // also degrades cleanly to raw fd enters.
        let registered_ring_index = if (flags & IORING_SETUP_SINGLE_ISSUER) != 0 {
            let mut up = IoUringRsrcUpdate {
                offset: u32::MAX,
                resv: 0,
                data: owned_fd.as_raw_fd() as u32 as u64,
            };
            // SAFETY: Valid `io_uring_register(IORING_REGISTER_RING_FDS)` over
            // the freshly created thread-affine ring fd with a 1-element struct.
            let reg_ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_REGISTER,
                    owned_fd.as_raw_fd() as libc::c_uint,
                    IORING_REGISTER_RING_FDS as libc::c_uint,
                    (&raw mut up).cast::<libc::c_void>(),
                    1 as libc::c_uint,
                )
            };
            if reg_ret == 1 { Some(up.offset) } else { None }
        } else {
            None
        };

        Ok(Self {
            fd: Arc::new(IoUringFd(owned_fd)),
            registered_ring_index,
            sq_ring,
            cq_ring,
            sqes,
            sq_head_off: params.sq_off.head as usize,
            sq_tail_off: params.sq_off.tail as usize,
            sq_flags_off: params.sq_off.flags as usize,
            sq_mask,
            sq_entries,
            sq_local_tail,
            cq_head_off: params.cq_off.head as usize,
            cq_tail_off: params.cq_off.tail as usize,
            cq_cqes_off: params.cq_off.cqes as usize,
            cq_mask,
            _not_send: PhantomData,
        })
    }

    #[inline]
    pub fn fd_handle(&self) -> Arc<IoUringFd> {
        Arc::clone(&self.fd)
    }

    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    #[inline]
    fn enter_fd_and_flags(&self, flags: u32) -> (libc::c_uint, libc::c_uint) {
        match self.registered_ring_index {
            Some(idx) => (
                idx as libc::c_uint,
                (flags | IORING_ENTER_REGISTERED_RING) as libc::c_uint,
            ),
            None => (self.fd.as_raw_fd() as libc::c_uint, flags as libc::c_uint),
        }
    }

    #[inline]
    fn sq_head(&self) -> &AtomicU32 {
        // SAFETY: `sq_head_off` is kernel-validated within `sq_ring`.
        unsafe {
            &*(self
                .sq_ring
                .as_ptr()
                .add(self.sq_head_off)
                .cast::<AtomicU32>())
        }
    }

    #[inline]
    fn sq_tail(&self) -> &AtomicU32 {
        // SAFETY: `sq_tail_off` is kernel-validated within `sq_ring`.
        unsafe {
            &*(self
                .sq_ring
                .as_ptr()
                .add(self.sq_tail_off)
                .cast::<AtomicU32>())
        }
    }

    #[inline]
    fn sq_flags(&self) -> &AtomicU32 {
        // SAFETY: `sq_flags_off` is kernel-validated within `sq_ring`.
        unsafe {
            &*(self
                .sq_ring
                .as_ptr()
                .add(self.sq_flags_off)
                .cast::<AtomicU32>())
        }
    }

    #[inline]
    fn cq_base(&self) -> *const u8 {
        self.cq_ring.as_ref().unwrap_or(&self.sq_ring).as_ptr()
    }

    #[inline]
    fn cq_head(&self) -> &AtomicU32 {
        // SAFETY: `cq_head_off` is kernel-validated within the CQ ring mapping.
        unsafe { &*(self.cq_base().add(self.cq_head_off).cast::<AtomicU32>()) }
    }

    #[inline]
    fn cq_tail(&self) -> &AtomicU32 {
        // SAFETY: `cq_tail_off` is kernel-validated within the CQ ring mapping.
        unsafe { &*(self.cq_base().add(self.cq_tail_off).cast::<AtomicU32>()) }
    }

    fn push_sqe(&mut self, sqe: IoUringSqe) -> Result<(), RingFull> {
        let head = self.sq_head().load(Ordering::Acquire);
        if self.sq_local_tail.wrapping_sub(head) >= self.sq_entries {
            return Err(RingFull);
        }
        let idx = self.sq_local_tail & self.sq_mask;
        // SAFETY: `idx < sq_entries` and `sqes` has `sq_entries` slots; with
        // `IORING_SETUP_NO_SQARRAY`, the kernel consumes `sqes[sq_head & mask]` directly.
        unsafe {
            let slot = self.sqes.as_ptr().cast::<IoUringSqe>().add(idx as usize);
            slot.write(sqe);
        }
        self.sq_local_tail = self.sq_local_tail.wrapping_add(1);
        Ok(())
    }

    /// Enqueues an `IORING_OP_NOP`.
    #[cfg(test)]
    pub fn push_nop(&mut self, user_data: u64) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_NOP,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_MSG_RING` posting `(res = len_res, user_data = target_user_data)`
    /// into `target_fd`'s completion queue.
    pub fn push_msg_ring(
        &mut self,
        target_fd: RawFd,
        len_res: u32,
        target_user_data: u64,
        local_user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_MSG_RING,
            fd: target_fd,
            off_or_addr2: target_user_data,
            addr: IORING_MSG_DATA,
            len: len_res,
            user_data: local_user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_TIMEOUT` referencing `ts`.
    ///
    /// # Safety
    /// `ts` must remain at a stable memory address until the SQE is submitted
    /// (`submit` or `submit_and_wait`, which copies `ts` into the kernel on
    /// Linux 6.6+ via `IORING_FEAT_SUBMIT_STABLE`).
    pub unsafe fn push_timeout(
        &mut self,
        ts: *const KernelTimespec,
        count: u32,
        flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_TIMEOUT,
            addr: ts as u64,
            len: 1,
            off_or_addr2: u64::from(count),
            op_flags: flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_POLL_ADD` monitoring `fd` for `poll_mask` events.
    pub fn push_poll_add(
        &mut self,
        fd: RawFd,
        poll_mask: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_POLL_ADD,
            fd,
            op_flags: poll_mask,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_ASYNC_CANCEL` targeting in-flight request `target_user_data`.
    pub fn push_async_cancel(
        &mut self,
        target_user_data: u64,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_ASYNC_CANCEL,
            addr: target_user_data,
            op_flags: IORING_ASYNC_CANCEL_USERDATA,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_ASYNC_CANCEL` canceling ALL in-flight requests on this ring.
    pub fn push_async_cancel_all(&mut self, user_data: u64) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_ASYNC_CANCEL,
            op_flags: IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_OPENAT2` opening `path` beneath `dir_fd` with `how`.
    /// When `async_wq` is `true`, sets `IOSQE_ASYNC` so Linux dispatches the
    /// open directly to `io-wq` (blocking off the worker thread with full POSIX
    /// FIFO semantics while remaining cancellable via `IORING_OP_ASYNC_CANCEL`).
    ///
    /// # Safety
    /// `path` and `how` must remain valid at stable addresses until the CQE is reaped.
    pub unsafe fn push_openat2(
        &mut self,
        dir_fd: RawFd,
        path: *const libc::c_char,
        how: *const crate::io::OpenHow,
        async_wq: bool,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_OPENAT2,
            flags: if async_wq { IOSQE_ASYNC } else { 0 },
            fd: dir_fd,
            addr: path as u64,
            len: std::mem::size_of::<crate::io::OpenHow>() as u32,
            off_or_addr2: how as u64,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_READ` into `buf[..len]` at `offset` (`u64::MAX` = current fd offset).
    ///
    /// # Safety
    /// `buf` must remain valid writable memory for `len` bytes and `fd` must stay open
    /// until the CQE is reaped.
    pub unsafe fn push_read(
        &mut self,
        fd: RawFd,
        buf: *mut u8,
        len: u32,
        offset: u64,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_READ,
            fd,
            addr: buf as u64,
            len,
            off_or_addr2: offset,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_WRITE` from `buf[..len]` at `offset` (`u64::MAX` = current fd offset)
    /// with Linux `rw_flags` (e.g. `libc::RWF_APPEND`).
    ///
    /// # Safety
    /// `buf` must remain valid readable memory for `len` bytes and `fd` must stay open
    /// until the CQE is reaped.
    pub unsafe fn push_write(
        &mut self,
        fd: RawFd,
        buf: *const u8,
        len: u32,
        offset: u64,
        rw_flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_WRITE,
            fd,
            addr: buf as u64,
            len,
            off_or_addr2: offset,
            op_flags: rw_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_MKDIRAT`.
    ///
    /// # Safety
    /// `path` must remain valid and `dir_fd` must stay open until the CQE is reaped.
    pub unsafe fn push_mkdirat(
        &mut self,
        dir_fd: RawFd,
        path: *const libc::c_char,
        mode: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_MKDIRAT,
            fd: dir_fd,
            addr: path as u64,
            len: mode,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_RENAMEAT`.
    ///
    /// # Safety
    /// `old_path` and `new_path` must remain valid and both dir fds must stay open
    /// until the CQE is reaped.
    pub unsafe fn push_renameat(
        &mut self,
        old_dir_fd: RawFd,
        old_path: *const libc::c_char,
        new_dir_fd: RawFd,
        new_path: *const libc::c_char,
        flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_RENAMEAT,
            fd: old_dir_fd,
            addr: old_path as u64,
            len: new_dir_fd as u32,
            off_or_addr2: new_path as u64,
            op_flags: flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_UNLINKAT`.
    ///
    /// # Safety
    /// `path` must remain valid and `dir_fd` must stay open until the CQE is reaped.
    pub unsafe fn push_unlinkat(
        &mut self,
        dir_fd: RawFd,
        path: *const libc::c_char,
        flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_UNLINKAT,
            fd: dir_fd,
            addr: path as u64,
            op_flags: flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_FSYNC` on `fd`.
    pub fn push_fsync(&mut self, fd: RawFd, flags: u32, user_data: u64) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_FSYNC,
            fd,
            op_flags: flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_CLOSE` on `fd` (ownership of `fd` transfers to the kernel).
    pub fn push_close(&mut self, fd: RawFd, user_data: u64) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_CLOSE,
            fd,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_SOCKET` creating a socket `(domain, sock_type, protocol)`.
    pub fn push_socket(
        &mut self,
        domain: i32,
        sock_type: i32,
        protocol: i32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_SOCKET,
            fd: domain,
            off_or_addr2: sock_type as u32 as u64,
            len: protocol as u32,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_ACCEPT` (single-shot or `multishot`).
    ///
    /// # Safety
    /// When `multishot == false` and `addr` is non-null, `addr` and `addr_len`
    /// must remain valid at stable addresses until the CQE is reaped.
    pub unsafe fn push_accept(
        &mut self,
        fd: RawFd,
        addr: *mut libc::sockaddr,
        addr_len: *mut libc::socklen_t,
        accept_flags: u32,
        multishot: bool,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_ACCEPT,
            ioprio: if multishot {
                IORING_ACCEPT_MULTISHOT
            } else {
                0
            },
            fd,
            addr: if multishot { 0 } else { addr as u64 },
            off_or_addr2: if multishot { 0 } else { addr_len as u64 },
            op_flags: accept_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_CONNECT` on `fd`.
    ///
    /// # Safety
    /// `addr` must remain valid for `addr_len` bytes until the CQE is reaped.
    pub unsafe fn push_connect(
        &mut self,
        fd: RawFd,
        addr: *const libc::sockaddr,
        addr_len: libc::socklen_t,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_CONNECT,
            fd,
            addr: addr as u64,
            off_or_addr2: u64::from(addr_len),
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_SEND` on `fd`.
    ///
    /// # Safety
    /// `buf` must remain valid readable memory for `len` bytes until the CQE is reaped.
    pub unsafe fn push_send(
        &mut self,
        fd: RawFd,
        buf: *const u8,
        len: u32,
        msg_flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_SEND,
            fd,
            addr: buf as u64,
            len,
            op_flags: msg_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_RECV` on `fd`.
    ///
    /// # Safety
    /// `buf` must remain valid writable memory for `len` bytes until the CQE is reaped.
    pub unsafe fn push_recv(
        &mut self,
        fd: RawFd,
        buf: *mut u8,
        len: u32,
        msg_flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_RECV,
            fd,
            addr: buf as u64,
            len,
            op_flags: msg_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_SENDMSG` on `fd`.
    ///
    /// # Safety
    /// `msg` and all pointers referenced inside it (`msg_name`, `msg_iov`, `iov_base`)
    /// must remain valid at stable addresses until the CQE is reaped.
    pub unsafe fn push_sendmsg(
        &mut self,
        fd: RawFd,
        msg: *const libc::msghdr,
        msg_flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_SENDMSG,
            fd,
            addr: msg as u64,
            len: 1,
            op_flags: msg_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_RECVMSG` on `fd`.
    ///
    /// # Safety
    /// `msg` and all buffers referenced inside it must remain valid at stable addresses
    /// until the CQE is reaped.
    pub unsafe fn push_recvmsg(
        &mut self,
        fd: RawFd,
        msg: *mut libc::msghdr,
        msg_flags: u32,
        user_data: u64,
    ) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_RECVMSG,
            fd,
            addr: msg as u64,
            len: 1,
            op_flags: msg_flags,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Enqueues an `IORING_OP_SHUTDOWN` on `fd` with `how` (`SHUT_RD`/`SHUT_WR`/`SHUT_RDWR`).
    pub fn push_shutdown(&mut self, fd: RawFd, how: i32, user_data: u64) -> Result<(), RingFull> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_SHUTDOWN,
            fd,
            len: how as u32,
            user_data,
            ..IoUringSqe::default()
        })
    }

    /// Flushes deferred `DEFER_TASKRUN` task work or CQ overflow into the
    /// userspace CQ ring without blocking (non-blocking `IORING_ENTER_GETEVENTS`).
    pub fn flush_deferred(&mut self) -> io::Result<()> {
        let sq_flags = self.sq_flags().load(Ordering::Acquire);
        if (sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)) == 0 {
            return Ok(());
        }
        let (enter_fd, enter_flags) = self.enter_fd_and_flags(IORING_ENTER_GETEVENTS);
        loop {
            // SAFETY: Valid non-blocking `io_uring_enter(GETEVENTS, min_complete=0)`
            // over either our registered ring index or owned raw ring fd.
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    enter_fd,
                    0 as libc::c_uint,
                    0 as libc::c_uint,
                    enter_flags,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    /// Rewinds any unconsumed staged SQEs back to the kernel's `sq_head`, used
    /// on submission failure so a stack/heap argument referenced by an unsubmitted
    /// SQE cannot dangle on a later `submit`.
    pub fn discard_unsubmitted(&mut self) {
        let head = self.sq_head().load(Ordering::Acquire);
        self.sq_local_tail = head;
        self.sq_tail().store(head, Ordering::Release);
    }

    /// Publishes staged SQEs and enters the kernel, optionally waiting for
    /// `min_complete` CQEs (`EINTR` retries transparently).
    pub fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<u32> {
        let head = self.sq_head().load(Ordering::Acquire);
        let mut to_submit = self.sq_local_tail.wrapping_sub(head);
        if to_submit > 0 {
            self.sq_tail().store(self.sq_local_tail, Ordering::Release);
        }
        let mut flags = 0u32;
        if min_complete > 0 {
            flags |= IORING_ENTER_GETEVENTS;
        }
        if to_submit == 0 && min_complete == 0 {
            return Ok(0);
        }
        let (enter_fd, enter_flags) = self.enter_fd_and_flags(flags);
        let mut total_submitted = 0u32;
        loop {
            // SAFETY: Valid `io_uring_enter` syscall over either our registered
            // ring index or owned raw ring fd.
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    enter_fd,
                    to_submit as libc::c_uint,
                    min_complete as libc::c_uint,
                    enter_flags,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                total_submitted = total_submitted.saturating_add(ret as u32);
                return Ok(total_submitted);
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                // Recompute remaining unsubmitted entries in case the kernel
                // consumed some before returning EINTR.
                let new_head = self.sq_head().load(Ordering::Acquire);
                to_submit = self.sq_local_tail.wrapping_sub(new_head);
                continue;
            }
            return Err(err);
        }
    }

    /// Submits all staged SQEs and flushes any `IORING_SETUP_DEFER_TASKRUN`
    /// task-work in a single `io_uring_enter` syscall whenever work is pending.
    pub fn submit_and_flush(&mut self) -> io::Result<u32> {
        let head = self.sq_head().load(Ordering::Acquire);
        let mut to_submit = self.sq_local_tail.wrapping_sub(head);
        if to_submit > 0 {
            self.sq_tail().store(self.sq_local_tail, Ordering::Release);
        } else {
            let sq_flags = self.sq_flags().load(Ordering::Acquire);
            if (sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)) == 0 {
                return Ok(0);
            }
        }
        let (enter_fd, enter_flags) = self.enter_fd_and_flags(IORING_ENTER_GETEVENTS);
        let mut total_submitted = 0u32;
        loop {
            // SAFETY: Valid non-blocking `io_uring_enter(to_submit, 0, GETEVENTS)`
            // over either our registered ring index or owned raw ring fd.
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    enter_fd,
                    to_submit as libc::c_uint,
                    0 as libc::c_uint,
                    enter_flags,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                total_submitted = total_submitted.saturating_add(ret as u32);
                return Ok(total_submitted);
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                let new_head = self.sq_head().load(Ordering::Acquire);
                to_submit = self.sq_local_tail.wrapping_sub(new_head);
                continue;
            }
            return Err(err);
        }
    }

    /// Submits all staged SQEs without blocking for completions.
    pub fn submit(&mut self) -> io::Result<u32> {
        self.submit_and_wait(0)
    }

    /// Returns `true` if at least one CQE is currently ready to pop.
    #[inline]
    pub fn has_cqe(&self) -> bool {
        let head = self.cq_head().load(Ordering::Relaxed);
        let tail = self.cq_tail().load(Ordering::Acquire);
        head != tail
    }

    /// Pops one ready CQE from the completion ring without entering the kernel.
    pub fn try_pop_cqe(&mut self) -> Option<IoUringCqe> {
        let head = self.cq_head().load(Ordering::Relaxed);
        let tail = self.cq_tail().load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.cq_mask;
        // SAFETY: `idx <= cq_mask` is within the kernel-mapped CQE array.
        let cqe = unsafe {
            self.cq_base()
                .add(self.cq_cqes_off)
                .cast::<IoUringCqe>()
                .add(idx as usize)
                .read()
        };
        self.cq_head()
            .store(head.wrapping_add(1), Ordering::Release);
        Some(cqe)
    }

    /// Drains all currently visible CQEs into `f`.
    pub fn drain_cqes(&mut self, mut f: impl FnMut(IoUringCqe)) {
        while let Some(cqe) = self.try_pop_cqe() {
            f(cqe);
        }
    }
}

impl Drop for IoUring {
    fn drop(&mut self) {
        if let Some(offset) = self.registered_ring_index.take() {
            let mut up = IoUringRsrcUpdate {
                offset,
                resv: 0,
                data: 0,
            };
            // SAFETY: `self.fd` remains open until field drops run after `Drop::drop`,
            // and `IoUring` is `!Send` so `drop` executes on the owning thread that
            // registered `offset`.
            let _ = unsafe {
                libc::syscall(
                    SYS_IO_URING_REGISTER,
                    self.fd.as_raw_fd() as libc::c_uint,
                    IORING_UNREGISTER_RING_FDS as libc::c_uint,
                    (&raw mut up).cast::<libc::c_void>(),
                    1 as libc::c_uint,
                )
            };
        }
    }
}

thread_local! {
    /// Per-thread lightweight `IoUring` used exclusively to send lockless
    /// `IORING_OP_MSG_RING` wakeups to any target ring fd (worker or host ring).
    static WAKE_RING: RefCell<Option<IoUring>> = const { RefCell::new(None) };
}

/// Cross-thread fallback sender ring created without `IORING_SETUP_SINGLE_ISSUER`
/// so wakeups still succeed during thread-local destruction or when per-thread
/// ring allocation hits `RLIMIT_MEMLOCK` / `EMFILE`.
struct SharedWakeRing(IoUring);

// SAFETY: Created with `flags = 0` (no `IORING_SETUP_SINGLE_ISSUER`), and all
// access is serialized through the enclosing `Mutex`.
unsafe impl Send for SharedWakeRing {}

static FALLBACK_WAKE_RING: OnceLock<Option<Mutex<SharedWakeRing>>> = OnceLock::new();

fn submit_msg_ring_wakeup(ring: &mut IoUring, target_fd: RawFd, code: u32, tag: u64) -> bool {
    let pushed = if ring.push_msg_ring(target_fd, code, tag, 1).is_ok() {
        true
    } else {
        let _ = ring.submit();
        ring.drain_cqes(|_| {});
        ring.push_msg_ring(target_fd, code, tag, 1).is_ok()
    };
    if !pushed {
        return false;
    }
    if ring.submit_and_wait(1).is_err() {
        ring.discard_unsubmitted();
        ring.drain_cqes(|_| {});
        return false;
    }
    let mut delivered = false;
    ring.drain_cqes(|cqe| {
        if cqe.res >= 0 || cqe.res == -libc::EOVERFLOW || cqe.res == -libc::EBUSY {
            delivered = true;
        }
    });
    delivered
}

/// Sends a lockless `IORING_OP_MSG_RING` wakeup CQE `(res = code, user_data = tag)`
/// to `target_fd` from the calling thread's cached sender ring (falling back to a
/// shared process-wide sender ring if TLS is unavailable or ring setup fails).
///
/// Returns `true` when the wakeup was delivered (or the target CQ is already
/// overflowing/busy, which guarantees immediate wakeup).
pub(crate) fn send_msg_ring_wakeup(target_fd: RawFd, code: u32, tag: u64) -> bool {
    let tls_result = WAKE_RING.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return None;
        };
        let ring = match slot.as_mut() {
            Some(r) => r,
            None => {
                let Ok(r) = IoUring::new(8) else {
                    return None;
                };
                slot.insert(r)
            }
        };
        Some(submit_msg_ring_wakeup(ring, target_fd, code, tag))
    });
    if let Ok(Some(delivered)) = tls_result {
        return delivered;
    }
    let fallback = FALLBACK_WAKE_RING.get_or_init(|| {
        IoUring::new_with_flags(8, 0)
            .ok()
            .map(|r| Mutex::new(SharedWakeRing(r)))
    });
    if let Some(mtx) = fallback {
        let mut guard = mtx.lock().unwrap_or_else(|p| p.into_inner());
        return submit_msg_ring_wakeup(&mut guard.0, target_fd, code, tag);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Instant;

    #[test]
    fn uring_nop_and_timeout_and_cancel() {
        let mut ring = IoUring::new(16).expect("io_uring_setup on Linux 6.6+");

        // 1. NOP round-trip.
        ring.push_nop(0x1234).unwrap();
        ring.submit_and_wait(1).unwrap();
        let cqe = ring.try_pop_cqe().expect("nop cqe");
        assert_eq!(cqe.user_data, 0x1234);
        assert_eq!(cqe.res, 0);

        // 2. Short timeout (5ms).
        let start = Instant::now();
        let ts = KernelTimespec::from_duration(Duration::from_millis(5));
        // SAFETY: `ts` stays alive through `submit_and_wait`.
        unsafe { ring.push_timeout(&raw const ts, 0, 0, 0x5678).unwrap() };
        ring.submit_and_wait(1).unwrap();
        let cqe = ring.try_pop_cqe().expect("timeout cqe");
        assert_eq!(cqe.user_data, 0x5678);
        assert_eq!(cqe.res, -libc::ETIME);
        assert!(start.elapsed() >= Duration::from_millis(3));

        // 3. Long timeout cancelled cleanly via IORING_OP_ASYNC_CANCEL.
        let long_ts = KernelTimespec::from_duration(Duration::from_secs(60));
        // SAFETY: `long_ts` stays alive through `submit`.
        unsafe { ring.push_timeout(&raw const long_ts, 0, 0, 0xaaaa).unwrap() };
        ring.submit().unwrap();
        ring.push_async_cancel(0xaaaa, 0xbbbb).unwrap();
        ring.submit_and_wait(2).unwrap();
        let mut saw_timer = None;
        let mut saw_cancel = None;
        ring.drain_cqes(|c| {
            if c.user_data == 0xaaaa {
                saw_timer = Some(c.res);
            } else if c.user_data == 0xbbbb {
                saw_cancel = Some(c.res);
            }
        });
        assert_eq!(saw_timer, Some(-libc::ECANCELED));
        assert_eq!(saw_cancel, Some(0));
    }

    #[test]
    fn uring_msg_ring_cross_thread_wakeup_and_poll_add() {
        let mut ring = IoUring::new(16).unwrap();
        let target_fd = ring.fd_handle();

        // Cross-thread wakeup via IORING_OP_MSG_RING.
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            send_msg_ring_wakeup(target_fd.as_raw_fd(), 77, 0xdead_beef);
        });
        ring.submit_and_wait(1).unwrap();
        let cqe = ring.try_pop_cqe().expect("msg_ring cqe");
        assert_eq!(cqe.user_data, 0xdead_beef);
        assert_eq!(cqe.res, 77);
        handle.join().unwrap();

        // POLL_ADD on a pipe readable end.
        let mut fds = [0i32; 2];
        // SAFETY: Valid 2-element fd array for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        // SAFETY: Kernel returned two open fds.
        let rfd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        // SAFETY: `fds[1]` is the fresh write end returned by `pipe2`.
        let wfd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

        ring.push_poll_add(rfd.as_raw_fd(), libc::POLLIN as u32, 0x9999)
            .unwrap();
        ring.submit().unwrap();
        let byte = [42u8];
        // SAFETY: Valid write of 1 byte to open pipe write end.
        assert_eq!(
            // SAFETY: `wfd` is a valid open pipe fd and `byte` is a 1-byte readable buffer.
            unsafe { libc::write(wfd.as_raw_fd(), byte.as_ptr().cast(), 1) },
            1
        );
        ring.submit_and_wait(1).unwrap();
        let cqe = ring.try_pop_cqe().expect("poll cqe");
        assert_eq!(cqe.user_data, 0x9999);
        assert!((cqe.res as u32 & libc::POLLIN as u32) != 0);
    }

    #[test]
    fn uring_no_sqarray_wraparound_and_ring_full() {
        let mut ring = IoUring::new(8).expect("io_uring_setup with NO_SQARRAY");
        // Verify SQ ring capacity enforcement and direct-index wraparound across
        // multiple full ring generations without an `sq_array` indirection table.
        for round in 0u64..6 {
            let mut pushed = 0u64;
            while ring.push_nop((round << 16) | pushed).is_ok() {
                pushed += 1;
            }
            assert_eq!(pushed, u64::from(ring.sq_entries));
            assert_eq!(ring.push_nop(u64::MAX), Err(RingFull));
            let submitted = ring.submit_and_wait(pushed as u32).unwrap();
            assert_eq!(submitted, pushed as u32);
            let mut seen = Vec::new();
            ring.drain_cqes(|cqe| {
                assert_eq!(cqe.res, 0);
                seen.push(cqe.user_data);
            });
            assert_eq!(seen.len(), pushed as usize);
            for (i, ud) in seen.into_iter().enumerate() {
                assert_eq!(ud, (round << 16) | (i as u64));
            }
        }
    }

    #[test]
    fn uring_registered_ring_fd_lifecycle_and_overflow_fallback() {
        // Run on a dedicated thread with a clean per-task registered ring table.
        thread::spawn(|| {
            let mut rings = Vec::new();
            for i in 0u64..20 {
                let mut r = IoUring::new(8).expect("io_uring_setup");
                r.push_nop(0x4000 + i).unwrap();
                r.submit_and_flush().unwrap();
                let cqe = r.try_pop_cqe().expect("nop cqe");
                assert_eq!(cqe.user_data, 0x4000 + i);
                assert_eq!(cqe.res, 0);
                rings.push(r);
            }
            let registered = rings
                .iter()
                .filter(|r| r.registered_ring_index.is_some())
                .count();
            let fallback = rings.len() - registered;
            // Linux provides 16 registered ring fd slots per task.
            assert!(registered >= 1, "expected registered ring fds");
            assert!(
                fallback >= 1,
                "expected overflow rings beyond per-task limit to fall back cleanly"
            );

            // Dropping all rings must unregister every slot so a fresh ring registers cleanly.
            drop(rings);
            let mut fresh = IoUring::new(8).expect("fresh ring after drop");
            assert!(fresh.registered_ring_index.is_some());
            fresh.push_nop(0x9999).unwrap();
            fresh.submit_and_wait(1).unwrap();
            let cqe = fresh.try_pop_cqe().expect("fresh nop cqe");
            assert_eq!(cqe.user_data, 0x9999);
            assert_eq!(cqe.res, 0);
        })
        .join()
        .unwrap();
    }
}
