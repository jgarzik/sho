use super::abi::{
    MAX_DOMAIN_BLOCKING_OPS, WORKER_CANCEL_TAG, WORKER_IO_TAG_BASE, WORKER_IO_TAG_MASK,
    WORKER_TIMER_TAG_BASE, cap_err_to_status, os_errno_to_cqe,
};
use super::sched::{ACTIVE_FIBER, DomainSlot, KernelShared};
use super::{
    GuestCqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP,
    MAX_DOMAIN_INFLIGHT_IO_BYTES, MAX_PENDING_GUEST_SQES, MAX_READY_GUEST_CQES, RING_ECANCELED,
    RING_ECLOSED, RING_ELIMIT, RING_MORE, RING_OK,
};
use crate::io::{OpenHow, encode_sockaddr_wire, reap_pidfd_nonblocking};
use crate::ipc::{
    CapHandle, CapTable, ChannelTransport, DomainId, FdQuotaGuard, Rights, TrackedFd,
    lock_unpoisoned,
};
use crate::runtime::HostCaller;
use crate::uring::{IORING_CQE_F_MORE, IoUring, IoUringCqe, KernelTimespec};
use std::collections::VecDeque;
use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Persistent per-domain guest ring state
// ---------------------------------------------------------------------------

/// Tracks one in-flight worker `io_uring` `POLL_ADD` armed on an
/// [`crate::os_ipc::OsProcessChannel`] `eventfd` so repeated `poll_pending_non_io`
/// passes never leak duplicate `POLL_ADD`s and cancellation/completion/drop
/// cleanly releases the `in_flight` slot.
pub(super) struct OsWakeHandle {
    pub(super) io_id: u64,
    pub(super) liveness_io_id: Option<u64>,
    pub(super) owner_worker: usize,
    pub(super) active: Arc<AtomicBool>,
}

pub(super) enum PendingGuestSqe {
    IpcSend {
        user_data: u64,
        handle: CapHandle,
        channel: ChannelTransport,
        payload: Vec<u8>,
        os_wake: Option<OsWakeHandle>,
    },
    IpcRecv {
        user_data: u64,
        handle: CapHandle,
        channel: ChannelTransport,
        ptr: u32,
        cap: u32,
        os_wake: Option<OsWakeHandle>,
    },
    Timeout {
        user_data: u64,
        deadline: Instant,
        armed_cancel: Option<Arc<AtomicBool>>,
    },
    AsyncIo {
        user_data: u64,
        io_id: u64,
        owner_worker: usize,
        target_handle: Option<CapHandle>,
        cancelled: Arc<AtomicBool>,
        /// True for zero-copy guest-DMA ops (`Read`, `Write`, `Recv`, `Send`)
        /// where `RING_ECANCELED` must be deferred until the real `io_uring`
        /// CQE is reaped so the guest cannot reuse the buffer while the kernel
        /// is still reading/writing it.
        uses_guest_dma: bool,
        /// True for `Send` / `SendMsg` ops so synchronous non-blocking sends
        /// never overtake an in-flight `io_uring` send on the same socket.
        is_net_send: bool,
        /// True for `Recv` / `RecvMsg` ops so synchronous non-blocking recvs
        /// never overtake an in-flight `io_uring` recv on the same socket.
        is_net_recv: bool,
    },
    BlockingIo {
        user_data: u64,
        target_handle: Option<CapHandle>,
        cancelled: Arc<AtomicBool>,
    },
}

impl PendingGuestSqe {
    pub(super) const fn user_data(&self) -> u64 {
        match self {
            Self::IpcSend { user_data, .. }
            | Self::IpcRecv { user_data, .. }
            | Self::Timeout { user_data, .. }
            | Self::AsyncIo { user_data, .. }
            | Self::BlockingIo { user_data, .. } => *user_data,
        }
    }
}

/// Lock-free RAII guard releasing reserved host I/O buffer bytes back to a
/// domain's `MAX_DOMAIN_INFLIGHT_IO_BYTES` budget on drop.
pub(super) struct IoBufQuotaGuard {
    pub(super) inflight_io_bytes: Arc<AtomicUsize>,
    pub(super) bytes: usize,
}

impl Drop for IoBufQuotaGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.inflight_io_bytes
                .fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

/// Lock-free RAII guard releasing a domain's blocking-pool task slot on drop.
pub(super) struct BlockingOpGuard {
    pub(super) blocking_in_flight: Arc<AtomicUsize>,
}

impl Drop for BlockingOpGuard {
    fn drop(&mut self) {
        self.blocking_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Completed kernel-side async I/O result waiting for guest delivery inside `ring_enter`.
pub(super) enum CompletedIo {
    /// Ready CQE requiring no guest memory writes or additional fuel.
    Cqe(GuestCqe),
    /// Ready CQE from zero-copy pinned guest linear-memory DMA; charges fuel
    /// proportional to `fuel_bytes` inside `ring_enter` without any host copy.
    DirectCqe { cqe: GuestCqe, fuel_bytes: usize },
    /// Copy `data` into guest linear memory at `dst_ptr`, then emit `GuestCqe { status, aux }`.
    CopyBytes {
        user_data: u64,
        dst_ptr: u32,
        data: Vec<u8>,
        status: i32,
        aux: u32,
        _buf_guard: Option<IoBufQuotaGuard>,
    },
    /// Copy two buffers (`first` -> `first_ptr`, `second` -> `second_ptr`), then emit `GuestCqe`.
    CopyTwo {
        user_data: u64,
        first_ptr: u32,
        first: Vec<u8>,
        second_ptr: u32,
        second: Vec<u8>,
        status: i32,
        aux: u32,
        _buf_guard: Option<IoBufQuotaGuard>,
    },
}

#[derive(Default)]
pub(super) struct DomainRingState {
    pub(super) pending: Vec<PendingGuestSqe>,
    pub(super) ready_cqes: VecDeque<GuestCqe>,
    pub(super) completed_io: VecDeque<CompletedIo>,
    pub(super) inflight_io_bytes: Arc<AtomicUsize>,
    pub(super) blocking_in_flight: Arc<AtomicUsize>,
    pub(super) inflight_net_sends: usize,
    pub(super) inflight_net_recvs: usize,
    /// Number of non-`io_uring` pending entries (`IpcSend`, `IpcRecv`, `Timeout`).
    pub(super) non_io_pending: usize,
    /// Number of pending `BlockingIo` entries.
    pub(super) blocking_pending: usize,
    /// Single worker owning all current `AsyncIo` entries when `!mixed_async_workers`.
    pub(super) sole_async_worker: Option<usize>,
    /// Set once `AsyncIo` entries from more than one worker have coexisted; reset when `pending` empties.
    pub(super) mixed_async_workers: bool,
}

impl DomainRingState {
    pub(super) fn push_pending(&mut self, op: PendingGuestSqe) {
        match &op {
            PendingGuestSqe::IpcSend { .. }
            | PendingGuestSqe::IpcRecv { .. }
            | PendingGuestSqe::Timeout { .. } => {
                self.non_io_pending += 1;
            }
            PendingGuestSqe::BlockingIo { .. } => {
                self.blocking_pending += 1;
            }
            PendingGuestSqe::AsyncIo {
                owner_worker,
                is_net_send,
                is_net_recv,
                ..
            } => {
                if *is_net_send {
                    self.inflight_net_sends += 1;
                }
                if *is_net_recv {
                    self.inflight_net_recvs += 1;
                }
                match self.sole_async_worker {
                    None => self.sole_async_worker = Some(*owner_worker),
                    Some(w) if w != *owner_worker => self.mixed_async_workers = true,
                    Some(_) => {}
                }
            }
        }
        self.pending.push(op);
    }

    fn account_removed(&mut self, op: &PendingGuestSqe) {
        match op {
            PendingGuestSqe::IpcSend { .. }
            | PendingGuestSqe::IpcRecv { .. }
            | PendingGuestSqe::Timeout { .. } => {
                self.non_io_pending = self.non_io_pending.saturating_sub(1);
            }
            PendingGuestSqe::BlockingIo { .. } => {
                self.blocking_pending = self.blocking_pending.saturating_sub(1);
            }
            PendingGuestSqe::AsyncIo {
                is_net_send,
                is_net_recv,
                ..
            } => {
                if *is_net_send {
                    self.inflight_net_sends = self.inflight_net_sends.saturating_sub(1);
                }
                if *is_net_recv {
                    self.inflight_net_recvs = self.inflight_net_recvs.saturating_sub(1);
                }
            }
        }
        if self.pending.is_empty() {
            self.sole_async_worker = None;
            self.mixed_async_workers = false;
        }
    }

    pub(super) fn remove_pending_at(&mut self, pos: usize) -> PendingGuestSqe {
        let removed = self.pending.remove(pos);
        self.account_removed(&removed);
        removed
    }

    pub(super) fn swap_remove_pending_at(&mut self, pos: usize) -> PendingGuestSqe {
        let removed = self.pending.swap_remove(pos);
        self.account_removed(&removed);
        removed
    }

    pub(super) fn rebuild_pending_counts(&mut self) {
        self.inflight_net_sends = 0;
        self.inflight_net_recvs = 0;
        self.non_io_pending = 0;
        self.blocking_pending = 0;
        self.sole_async_worker = None;
        self.mixed_async_workers = false;
        for op in &self.pending {
            match op {
                PendingGuestSqe::IpcSend { .. }
                | PendingGuestSqe::IpcRecv { .. }
                | PendingGuestSqe::Timeout { .. } => self.non_io_pending += 1,
                PendingGuestSqe::BlockingIo { .. } => self.blocking_pending += 1,
                PendingGuestSqe::AsyncIo {
                    owner_worker,
                    is_net_send,
                    is_net_recv,
                    ..
                } => {
                    if *is_net_send {
                        self.inflight_net_sends += 1;
                    }
                    if *is_net_recv {
                        self.inflight_net_recvs += 1;
                    }
                    match self.sole_async_worker {
                        None => self.sole_async_worker = Some(*owner_worker),
                        Some(w) if w != *owner_worker => self.mixed_async_workers = true,
                        Some(_) => {}
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn all_pending_async_on_worker(&self, worker_id: usize) -> bool {
        if self.pending.is_empty() || self.non_io_pending != 0 || self.blocking_pending != 0 {
            return false;
        }
        if !self.mixed_async_workers {
            return self.sole_async_worker == Some(worker_id);
        }
        self.pending.iter().all(|op| {
            matches!(op, PendingGuestSqe::AsyncIo { owner_worker, .. } if *owner_worker == worker_id)
        })
    }

    #[inline]
    pub(super) fn has_pending_net_send(&self, handle: CapHandle) -> bool {
        self.inflight_net_sends > 0
            && self.pending.iter().any(|op| {
                matches!(
                    op,
                    PendingGuestSqe::AsyncIo {
                        target_handle: Some(h),
                        is_net_send: true,
                        ..
                    } if *h == handle
                )
            })
    }

    #[inline]
    pub(super) fn has_pending_net_recv(&self, handle: CapHandle) -> bool {
        self.inflight_net_recvs > 0
            && self.pending.iter().any(|op| {
                matches!(
                    op,
                    PendingGuestSqe::AsyncIo {
                        target_handle: Some(h),
                        is_net_recv: true,
                        ..
                    } if *h == handle
                )
            })
    }

    pub(super) fn remove_pending_io(&mut self, owner_worker: usize, io_id: u64) -> bool {
        if let Some(pos) = self.pending.iter().position(|p| {
            matches!(
                p,
                PendingGuestSqe::AsyncIo {
                    io_id: id,
                    owner_worker: w,
                    ..
                } if *id == io_id && *w == owner_worker
            )
        }) {
            let _ = self.swap_remove_pending_at(pos);
            true
        } else {
            false
        }
    }
}

impl DomainRingState {
    pub(super) fn reserve_io_buf(&self, bytes: usize) -> Option<IoBufQuotaGuard> {
        if bytes == 0 {
            return Some(IoBufQuotaGuard {
                inflight_io_bytes: Arc::clone(&self.inflight_io_bytes),
                bytes: 0,
            });
        }
        let mut cur = self.inflight_io_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > MAX_DOMAIN_INFLIGHT_IO_BYTES {
                return None;
            }
            match self.inflight_io_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(IoBufQuotaGuard {
                        inflight_io_bytes: Arc::clone(&self.inflight_io_bytes),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub(super) fn reserve_blocking_op(&self) -> Option<BlockingOpGuard> {
        let mut cur = self.blocking_in_flight.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_DOMAIN_BLOCKING_OPS {
                return None;
            }
            match self.blocking_in_flight.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(BlockingOpGuard {
                        blocking_in_flight: Arc::clone(&self.blocking_in_flight),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
    pub(super) fn clear_all(&mut self, dom_id: DomainId, shared: &KernelShared) {
        for op in self.pending.drain(..) {
            match op {
                PendingGuestSqe::IpcSend {
                    channel, os_wake, ..
                }
                | PendingGuestSqe::IpcRecv {
                    channel, os_wake, ..
                } => {
                    channel.remove_waiter(dom_id);
                    if let Some(w) = os_wake
                        && w.active.swap(false, Ordering::AcqRel)
                    {
                        shared.request_io_cancel(w.owner_worker, w.io_id);
                    }
                }
                PendingGuestSqe::Timeout { armed_cancel, .. } => {
                    if let Some(cancel) = armed_cancel {
                        shared.cancel_timer(&cancel);
                    }
                }
                PendingGuestSqe::AsyncIo {
                    io_id,
                    owner_worker,
                    cancelled,
                    ..
                } => {
                    cancelled.store(true, Ordering::SeqCst);
                    shared.request_io_cancel(owner_worker, io_id);
                }
                PendingGuestSqe::BlockingIo { cancelled, .. } => {
                    cancelled.store(true, Ordering::SeqCst);
                }
            }
        }
        self.inflight_net_sends = 0;
        self.inflight_net_recvs = 0;
        self.non_io_pending = 0;
        self.blocking_pending = 0;
        self.sole_async_worker = None;
        self.mixed_async_workers = false;
        self.ready_cqes.clear();
        self.completed_io.clear();
    }
}

/// Kernel-pinned buffers, descriptors, and `Arc<TrackedFd>` references kept alive
/// inside a worker thread's `in_flight` map until the Linux `io_uring` CQE is reaped.
pub(super) enum IoOpResources {
    OpenAt2 {
        _dir_fd: Arc<TrackedFd>,
        _path: CString,
        _how: Box<OpenHow>,
        child_rights: Rights,
        is_dir: bool,
        fd_guard: FdQuotaGuard,
    },
    Read {
        _fd: Arc<TrackedFd>,
        _mem: Arc<crate::memory::MmapRegion>,
    },
    Write {
        _fd: Arc<TrackedFd>,
        _mem: Arc<crate::memory::MmapRegion>,
    },
    MkdirAt {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _leaf: CString,
    },
    RenameAt {
        _old_base: Arc<TrackedFd>,
        _old_parent: Option<OwnedFd>,
        _old_leaf: CString,
        _new_base: Arc<TrackedFd>,
        _new_parent: Option<OwnedFd>,
        _new_leaf: CString,
    },
    UnlinkAt {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _leaf: CString,
    },
    Fsync {
        _fd: Arc<TrackedFd>,
    },
    PollFd {
        _fd: Arc<TrackedFd>,
    },
    Close {
        raw_fd: RawFd,
        _fd_guard: FdQuotaGuard,
    },
    Socket {
        domain: i32,
        sock_type: i32,
        rights: Rights,
        fd_guard: FdQuotaGuard,
    },
    Accept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
        addr: Box<libc::sockaddr_storage>,
        addr_len: Box<libc::socklen_t>,
        dst_addr_ptr: u32,
        dst_addr_cap: u32,
        fd_guard: FdQuotaGuard,
    },
    MultishotAccept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
    },
    Connect {
        _fd: Arc<TrackedFd>,
        _unix_parent: Option<OwnedFd>,
        _addr: Box<libc::sockaddr_storage>,
    },
    Send {
        _fd: Arc<TrackedFd>,
        _mem: Arc<crate::memory::MmapRegion>,
    },
    Recv {
        _fd: Arc<TrackedFd>,
        _mem: Arc<crate::memory::MmapRegion>,
    },
    SendMsg {
        _fd: Arc<TrackedFd>,
        _unix_parent: Option<OwnedFd>,
        _addr: Box<libc::sockaddr_storage>,
        _buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        _msg: Box<libc::msghdr>,
    },
    RecvMsg {
        _fd: Arc<TrackedFd>,
        addr: Box<libc::sockaddr_storage>,
        buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        msg: Box<libc::msghdr>,
        dst_addr_ptr: u32,
        dst_addr_cap: u32,
        dst_data_ptr: u32,
    },
    Shutdown {
        _fd: Arc<TrackedFd>,
    },
    ProcWait {
        pidfd: Arc<TrackedFd>,
        reaped: Arc<AtomicBool>,
    },
    /// Internal `IORING_OP_POLL_ADD` on an [`crate::os_ipc::OsProcessChannel`]
    /// `eventfd` doorbell; wakes the parked domain without producing a guest CQE.
    OsChannelWake {
        channel: Arc<crate::os_ipc::OsProcessChannel>,
        is_send: bool,
        is_liveness: bool,
        active: Arc<AtomicBool>,
    },
}

impl IoOpResources {
    /// Returns `true` when cancelling this operation must keep its `rs.pending`
    /// slot alive and defer `RING_ECANCELED` until the kernel `io_uring` CQE is
    /// reaped (preventing guest DMA buffer reuse and preserving `inflight_net_*`
    /// ordering while async socket ops are still live in the kernel).
    pub(super) const fn uses_guest_dma(&self) -> bool {
        matches!(
            self,
            Self::Read { .. }
                | Self::Write { .. }
                | Self::Recv { .. }
                | Self::Send { .. }
                | Self::RecvMsg { .. }
                | Self::SendMsg { .. }
        )
    }
}

pub(super) struct InFlightIo {
    pub(super) domain_id: DomainId,
    pub(super) domain_slot: Weak<DomainSlot>,
    pub(super) ring_state: Arc<Mutex<DomainRingState>>,
    pub(super) caps: Arc<Mutex<CapTable>>,
    pub(super) user_data: u64,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) buf_guard: Option<IoBufQuotaGuard>,
    pub(super) resources: IoOpResources,
}

/// Slot inside a worker-local O(1) generational [`IoSlab`].
struct IoSlabSlot {
    generation: u64,
    entry: Option<InFlightIo>,
}

/// Worker-local O(1) generational slab for in-flight `io_uring` operations.
///
/// Encodes `(WORKER_IO_TAG_BASE | (generation << SLOT_BITS) | slot_idx)` into
/// the 64-bit `io_uring` `user_data` tag, eliminating SipHash map lookups and
/// global cross-core `AtomicU64` ID contention on every async I/O op.
pub(super) struct IoSlab {
    slots: Vec<IoSlabSlot>,
    free: Vec<u32>,
    len: usize,
}

impl IoSlab {
    const SLOT_BITS: u32 = 20;
    const SLOT_MASK: u64 = (1u64 << Self::SLOT_BITS) - 1;
    const GEN_BITS: u32 = 41;
    const GEN_MASK: u64 = (1u64 << Self::GEN_BITS) - 1;
}

const _: () = {
    assert!(IoSlab::SLOT_BITS + IoSlab::GEN_BITS == 61);
    assert!(
        ((IoSlab::GEN_MASK << IoSlab::SLOT_BITS) | IoSlab::SLOT_MASK)
            == !WORKER_IO_TAG_MASK & ((1u64 << 61) - 1)
    );
    assert!((WORKER_IO_TAG_BASE & WORKER_IO_TAG_MASK) == WORKER_IO_TAG_BASE);
};

impl IoSlab {
    fn new() -> Self {
        Self {
            slots: Vec::with_capacity(64),
            free: Vec::with_capacity(64),
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn decode(io_id: u64) -> Option<(usize, u64)> {
        if (io_id & WORKER_IO_TAG_MASK) != WORKER_IO_TAG_BASE {
            return None;
        }
        let payload = io_id & !WORKER_IO_TAG_MASK;
        let idx = (payload & Self::SLOT_MASK) as usize;
        let generation = (payload >> Self::SLOT_BITS) & Self::GEN_MASK;
        if generation == 0 {
            return None;
        }
        Some((idx, generation))
    }

    #[inline]
    fn insert(&mut self, entry: InFlightIo) -> Option<(u64, &mut InFlightIo)> {
        let idx = if let Some(free_idx) = self.free.pop() {
            free_idx as usize
        } else {
            let next = self.slots.len();
            if next > Self::SLOT_MASK as usize {
                return None;
            }
            self.slots.push(IoSlabSlot {
                generation: 0,
                entry: None,
            });
            next
        };
        let slot = &mut self.slots[idx];
        let mut next_gen = slot.generation.wrapping_add(1) & Self::GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        slot.generation = next_gen;
        slot.entry = Some(entry);
        self.len += 1;
        let io_id = WORKER_IO_TAG_BASE | (next_gen << Self::SLOT_BITS) | (idx as u64);
        Some((io_id, slot.entry.as_mut().expect("just inserted")))
    }

    #[inline]
    fn contains(&self, io_id: u64) -> bool {
        let Some((idx, generation)) = Self::decode(io_id) else {
            return false;
        };
        self.slots
            .get(idx)
            .is_some_and(|s| s.generation == generation && s.entry.is_some())
    }

    #[inline]
    fn get(&self, io_id: u64) -> Option<&InFlightIo> {
        let (idx, generation) = Self::decode(io_id)?;
        let slot = self.slots.get(idx)?;
        if slot.generation == generation {
            slot.entry.as_ref()
        } else {
            None
        }
    }

    #[inline]
    fn get_mut(&mut self, io_id: u64) -> Option<&mut InFlightIo> {
        let (idx, generation) = Self::decode(io_id)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation == generation {
            slot.entry.as_mut()
        } else {
            None
        }
    }

    #[inline]
    fn remove(&mut self, io_id: u64) -> Option<InFlightIo> {
        let (idx, generation) = Self::decode(io_id)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != generation {
            return None;
        }
        let entry = slot.entry.take()?;
        self.len -= 1;
        self.free.push(idx as u32);
        Some(entry)
    }
}

/// Worker-thread-exclusive `io_uring` submission and completion context.
///
/// Always lives on the owning worker OS thread stack inside `worker_loop`,
/// upholding `IORING_SETUP_SINGLE_ISSUER`.
pub(super) struct WorkerIoCtx {
    pub(super) worker_id: usize,
    pub(super) ring: IoUring,
    pub(super) in_flight: IoSlab,
    pub(super) sleep_epoch: u64,
}

impl WorkerIoCtx {
    pub(super) fn new(worker_id: usize, ring: IoUring) -> Self {
        Self {
            worker_id,
            ring,
            in_flight: IoSlab::new(),
            sleep_epoch: 0,
        }
    }

    /// Cancels `io_id` on this worker's single-issuer ring; if the SQ remains
    /// full after one flush, re-queues `io_id` onto `pending_cancels` so it is
    /// never silently dropped.
    pub(super) fn cancel_in_flight(&mut self, shared: &KernelShared, io_id: u64) {
        if self
            .ring
            .push_async_cancel(io_id, WORKER_CANCEL_TAG)
            .is_err()
        {
            let _ = self.ring.submit();
            if self
                .ring
                .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                .is_err()
            {
                lock_unpoisoned(&shared.workers[self.worker_id].pending_cancels).push(io_id);
                return;
            }
        }
        let _ = self.ring.submit();
    }

    pub(super) fn drain_pending_cancels(&mut self, shared: &KernelShared) {
        let cancels: Vec<u64> = {
            let mut q = lock_unpoisoned(&shared.workers[self.worker_id].pending_cancels);
            if q.is_empty() {
                return;
            }
            std::mem::take(&mut *q)
        };
        let mut pushed = false;
        let mut requeue = Vec::new();
        for io_id in cancels {
            if self.in_flight.contains(io_id) {
                if self
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = self.ring.submit();
                    if self
                        .ring
                        .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                        .is_err()
                    {
                        requeue.push(io_id);
                        continue;
                    }
                }
                pushed = true;
            }
        }
        if pushed {
            let _ = self.ring.submit();
        }
        if !requeue.is_empty() {
            lock_unpoisoned(&shared.workers[self.worker_id].pending_cancels).extend(requeue);
        }
    }

    pub(super) fn submit_and_poll(
        &mut self,
        shared: &KernelShared,
        active_domain: Option<DomainId>,
    ) {
        let _ = self.ring.submit_and_flush();
        self.drain_cqes_for(shared, active_domain);
    }

    pub(super) fn drain_cqes(&mut self, shared: &KernelShared) {
        self.drain_cqes_for(shared, None);
    }

    pub(super) fn drain_cqes_for(
        &mut self,
        shared: &KernelShared,
        active_domain: Option<DomainId>,
    ) {
        let mut stack_cqes = [IoUringCqe {
            user_data: 0,
            res: 0,
            flags: 0,
        }; 64];
        let mut stack_len = 0usize;
        let mut overflow: Vec<IoUringCqe> = Vec::new();
        self.ring.drain_cqes(|cqe| {
            if stack_len < stack_cqes.len() {
                stack_cqes[stack_len] = cqe;
                stack_len += 1;
            } else {
                overflow.push(cqe);
            }
        });
        for &cqe in &stack_cqes[..stack_len] {
            self.handle_cqe_for(shared, cqe, active_domain);
        }
        for cqe in overflow {
            self.handle_cqe_for(shared, cqe, active_domain);
        }
    }

    pub(super) fn handle_cqe(&mut self, shared: &KernelShared, cqe: IoUringCqe) {
        self.handle_cqe_for(shared, cqe, None);
    }

    pub(super) fn handle_cqe_for(
        &mut self,
        shared: &KernelShared,
        cqe: IoUringCqe,
        active_domain: Option<DomainId>,
    ) {
        if (cqe.user_data & WORKER_IO_TAG_MASK) != WORKER_IO_TAG_BASE {
            return;
        }
        let io_id = cqe.user_data;
        if (cqe.flags & IORING_CQE_F_MORE) != 0 {
            self.handle_multishot_accept_cqe(shared, io_id, cqe, active_domain);
            return;
        }

        let Some(entry) = self.in_flight.remove(io_id) else {
            return;
        };
        let needs_wake = active_domain != Some(entry.domain_id);
        if let IoOpResources::OsChannelWake {
            channel,
            is_send,
            is_liveness,
            active,
        } = entry.resources
        {
            let was_active = active.swap(false, Ordering::AcqRel);
            if !is_liveness && cqe.res != -libc::ECANCELED {
                if is_send {
                    channel.drain_space_efd();
                } else {
                    channel.drain_data_efd();
                }
            }
            if was_active
                && needs_wake
                && let Some(slot) = entry.domain_slot.upgrade()
            {
                shared.wake_domain_on_worker(&slot, self.worker_id);
            }
            return;
        }
        let uses_guest_dma = entry.resources.uses_guest_dma();
        if entry.cancelled.load(Ordering::SeqCst) {
            Self::reap_cancelled_io(entry.resources, cqe.res);
            drop(entry.buf_guard);
            if uses_guest_dma {
                // Deliver deferred `RING_ECANCELED` strictly AFTER the kernel
                // CQE has been reaped so the guest buffer is safe to reuse.
                let delivered = {
                    let mut rs = lock_unpoisoned(&entry.ring_state);
                    if rs.remove_pending_io(self.worker_id, io_id) {
                        rs.completed_io.push_back(CompletedIo::Cqe(GuestCqe::err(
                            entry.user_data,
                            RING_ECANCELED,
                        )));
                        true
                    } else {
                        false
                    }
                };
                if delivered
                    && needs_wake
                    && let Some(slot) = entry.domain_slot.upgrade()
                {
                    shared.wake_domain_on_worker(&slot, self.worker_id);
                }
            }
            return;
        }
        let (completed, created_handle) = Self::complete_single_io(
            entry.user_data,
            &entry.caps,
            entry.buf_guard,
            entry.resources,
            cqe.res,
        );

        let (raced_cancel, should_wake) = {
            let mut rs = lock_unpoisoned(&entry.ring_state);
            if entry.cancelled.load(Ordering::SeqCst) {
                let delivered = if uses_guest_dma {
                    if rs.remove_pending_io(self.worker_id, io_id) {
                        rs.completed_io.push_back(CompletedIo::Cqe(GuestCqe::err(
                            entry.user_data,
                            RING_ECANCELED,
                        )));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                (true, delivered)
            } else {
                rs.remove_pending_io(self.worker_id, io_id);
                rs.completed_io.push_back(completed);
                (false, true)
            }
        };
        if raced_cancel && let Some(h) = created_handle {
            let _ = lock_unpoisoned(&entry.caps).revoke(h);
        }
        if should_wake
            && needs_wake
            && let Some(slot) = entry.domain_slot.upgrade()
        {
            shared.wake_domain_on_worker(&slot, self.worker_id);
        }
    }

    fn handle_multishot_accept_cqe(
        &mut self,
        shared: &KernelShared,
        io_id: u64,
        cqe: IoUringCqe,
        active_domain: Option<DomainId>,
    ) {
        // Multishot accept with `IORING_CQE_F_MORE` keeps the entry in `in_flight`
        // and keeps the pending SQE armed in `ring_state.pending`.
        let Some(entry) = self.in_flight.get(io_id) else {
            return;
        };
        let needs_wake = active_domain != Some(entry.domain_id);
        if entry.cancelled.load(Ordering::SeqCst) {
            if cqe.res >= 0 {
                // SAFETY: Kernel returned a fresh accepted fd; drop cleanly on cancel.
                let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
            }
            return;
        }
        let IoOpResources::MultishotAccept {
            domain, sock_type, ..
        } = entry.resources
        else {
            return;
        };
        let (saturated, should_wake) = {
            let mut rs = lock_unpoisoned(&entry.ring_state);
            if entry.cancelled.load(Ordering::SeqCst) {
                if cqe.res >= 0 {
                    // SAFETY: Drop accepted fd cleanly if cancelled concurrently.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                return;
            }
            if rs.completed_io.len().saturating_add(rs.ready_cqes.len()) >= MAX_READY_GUEST_CQES {
                entry.cancelled.store(true, Ordering::SeqCst);
                let _ = rs.remove_pending_io(self.worker_id, io_id);
                // Deliver a terminal RING_ELIMIT CQE so the guest always observes
                // that the multishot listener terminated instead of hanging silently.
                rs.completed_io.push_back(CompletedIo::Cqe(GuestCqe::err(
                    entry.user_data,
                    RING_ELIMIT,
                )));
                (true, true)
            } else {
                (false, false)
            }
        };
        if saturated {
            if cqe.res >= 0 {
                // SAFETY: Drop accepted fd cleanly on queue saturation.
                let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
            }
            let wake_slot = if should_wake && needs_wake {
                entry.domain_slot.upgrade()
            } else {
                None
            };
            self.cancel_in_flight(shared, io_id);
            if let Some(slot) = wake_slot {
                shared.wake_domain_on_worker(&slot, self.worker_id);
            }
            return;
        }
        let (completed, created_handle, terminate_multishot) = if cqe.res < 0 {
            (
                CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res)),
                None,
                true,
            )
        } else {
            // SAFETY: `IORING_OP_ACCEPT` returned a fresh valid client fd.
            let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
            let client_rights = Rights::NET_SEND
                .union(Rights::NET_RECV)
                .union(Rights::NET_CTL);
            match lock_unpoisoned(&entry.caps).insert_socket_fd(
                owned,
                domain,
                sock_type,
                client_rights,
            ) {
                Ok(h) => (
                    CompletedIo::Cqe(GuestCqe::new(entry.user_data, RING_MORE, h.raw())),
                    Some(h),
                    false,
                ),
                Err(e) => (
                    // Terminate the multishot accept on fd-limit error so every
                    // negative CQE status on `OP_NET_ACCEPT` is strictly terminal.
                    CompletedIo::Cqe(GuestCqe::new(entry.user_data, cap_err_to_status(e), 0)),
                    None,
                    true,
                ),
            }
        };
        let raced_cancel = {
            let mut rs = lock_unpoisoned(&entry.ring_state);
            if entry.cancelled.load(Ordering::SeqCst) {
                true
            } else {
                if terminate_multishot {
                    entry.cancelled.store(true, Ordering::SeqCst);
                    let _ = rs.remove_pending_io(self.worker_id, io_id);
                }
                rs.completed_io.push_back(completed);
                false
            }
        };
        if raced_cancel {
            if let Some(h) = created_handle {
                let _ = lock_unpoisoned(&entry.caps).revoke(h);
            }
            return;
        }
        let wake_slot = if needs_wake {
            entry.domain_slot.upgrade()
        } else {
            None
        };
        if terminate_multishot {
            self.cancel_in_flight(shared, io_id);
        }
        if let Some(slot) = wake_slot {
            shared.wake_domain_on_worker(&slot, self.worker_id);
        }
    }

    fn reap_cancelled_io(resources: IoOpResources, res: i32) {
        // Drop any newly-created fd cleanly if OPENAT2/SOCKET/ACCEPT raced with cancellation,
        // and reclaim raw_fd if IORING_OP_CLOSE was cancelled before closing it.
        match resources {
            IoOpResources::OpenAt2 { .. }
            | IoOpResources::Socket { .. }
            | IoOpResources::Accept { .. }
            | IoOpResources::MultishotAccept { .. }
                if res >= 0 =>
            {
                // SAFETY: Kernel returned a fresh valid fd; close it immediately.
                let _ = unsafe { OwnedFd::from_raw_fd(res) };
            }
            IoOpResources::Close { raw_fd, .. } if res == -libc::ECANCELED => {
                // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            }
            _ => {}
        }
    }

    fn complete_single_io(
        user_data: u64,
        caps: &Arc<Mutex<CapTable>>,
        buf_guard: Option<IoBufQuotaGuard>,
        resources: IoOpResources,
        res: i32,
    ) -> (CompletedIo, Option<CapHandle>) {
        let mut created_handle: Option<CapHandle> = None;
        let completed = match resources {
            IoOpResources::OpenAt2 {
                child_rights,
                is_dir,
                fd_guard,
                ..
            } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    // SAFETY: `IORING_OP_OPENAT2` succeeded and returned a fresh fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(res) };
                    let mut table = lock_unpoisoned(caps);
                    let inserted = if is_dir {
                        table.insert_dir_fd_reserved(owned, child_rights, fd_guard)
                    } else {
                        table.insert_file_fd_reserved(owned, child_rights, fd_guard)
                    };
                    match inserted {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe::ok(user_data, h.raw()))
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe::err(user_data, cap_err_to_status(e))),
                    }
                }
            }
            IoOpResources::Read { .. } | IoOpResources::Recv { .. } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    CompletedIo::DirectCqe {
                        cqe: GuestCqe::new(user_data, res, res as u32),
                        fuel_bytes: res as usize,
                    }
                }
            }
            IoOpResources::Write { .. }
            | IoOpResources::Send { .. }
            | IoOpResources::SendMsg { .. } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    CompletedIo::Cqe(GuestCqe::new(user_data, res, res as u32))
                }
            }
            IoOpResources::Socket {
                domain,
                sock_type,
                rights,
                fd_guard,
            } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    // SAFETY: `IORING_OP_SOCKET` succeeded and returned a fresh socket fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(res) };
                    match lock_unpoisoned(caps)
                        .insert_socket_fd_reserved(owned, domain, sock_type, rights, fd_guard)
                    {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe::ok(user_data, h.raw()))
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe::err(user_data, cap_err_to_status(e))),
                    }
                }
            }
            IoOpResources::Accept {
                domain,
                sock_type,
                addr,
                addr_len,
                dst_addr_ptr,
                dst_addr_cap,
                fd_guard,
                ..
            } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    // SAFETY: `IORING_OP_ACCEPT` returned a fresh valid client fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(res) };
                    let client_rights = Rights::NET_SEND
                        .union(Rights::NET_RECV)
                        .union(Rights::NET_CTL);
                    match lock_unpoisoned(caps).insert_socket_fd_reserved(
                        owned,
                        domain,
                        sock_type,
                        client_rights,
                        fd_guard,
                    ) {
                        Ok(h) => {
                            created_handle = Some(h);
                            if dst_addr_cap > 0 {
                                let mut wire = encode_sockaddr_wire(&addr, *addr_len);
                                wire.truncate(dst_addr_cap as usize);
                                CompletedIo::CopyBytes {
                                    user_data,
                                    dst_ptr: dst_addr_ptr,
                                    data: wire,
                                    status: RING_OK,
                                    aux: h.raw(),
                                    _buf_guard: None,
                                }
                            } else {
                                CompletedIo::Cqe(GuestCqe::ok(user_data, h.raw()))
                            }
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe::err(user_data, cap_err_to_status(e))),
                    }
                }
            }
            IoOpResources::MultishotAccept {
                domain, sock_type, ..
            } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    // SAFETY: Final CQE of multishot accept returned a valid client fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(res) };
                    let client_rights = Rights::NET_SEND
                        .union(Rights::NET_RECV)
                        .union(Rights::NET_CTL);
                    match lock_unpoisoned(caps).insert_socket_fd(
                        owned,
                        domain,
                        sock_type,
                        client_rights,
                    ) {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe::ok(user_data, h.raw()))
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe::err(user_data, cap_err_to_status(e))),
                    }
                }
            }
            IoOpResources::RecvMsg {
                addr,
                buf,
                msg,
                dst_addr_ptr,
                dst_addr_cap,
                dst_data_ptr,
                ..
            } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    let n = res as usize;
                    let mut data = Vec::from(buf);
                    data.truncate(n);
                    let mut wire = encode_sockaddr_wire(&addr, msg.msg_namelen);
                    wire.truncate(dst_addr_cap as usize);
                    let wire_len = wire.len() as u32;
                    CompletedIo::CopyTwo {
                        user_data,
                        first_ptr: dst_addr_ptr,
                        first: wire,
                        second_ptr: dst_data_ptr,
                        second: data,
                        status: res,
                        aux: wire_len,
                        _buf_guard: buf_guard,
                    }
                }
            }
            IoOpResources::ProcWait { pidfd, reaped } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    match reap_pidfd_nonblocking(pidfd.as_raw_fd()) {
                        Ok(Some(wait_status)) => {
                            reaped.store(true, Ordering::SeqCst);
                            CompletedIo::Cqe(GuestCqe::ok(user_data, wait_status as u32))
                        }
                        Ok(None) => CompletedIo::Cqe(os_errno_to_cqe(user_data, libc::EAGAIN)),
                        Err(errno) => CompletedIo::Cqe(os_errno_to_cqe(user_data, errno)),
                    }
                }
            }
            IoOpResources::PollFd { .. } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    let revents = res as libc::c_int;
                    let mut bits = 0u32;
                    if (revents & libc::POLLIN as libc::c_int) != 0 {
                        bits |= IO_POLL_IN as u32;
                    }
                    if (revents & libc::POLLOUT as libc::c_int) != 0 {
                        bits |= IO_POLL_OUT as u32;
                    }
                    if (revents & libc::POLLERR as libc::c_int) != 0 {
                        bits |= IO_POLL_ERR as u32;
                    }
                    if (revents & libc::POLLHUP as libc::c_int) != 0 {
                        bits |= IO_POLL_HUP as u32;
                    }
                    if (revents & libc::POLLRDHUP as libc::c_int) != 0 {
                        bits |= IO_POLL_RDHUP as u32;
                    }
                    CompletedIo::Cqe(GuestCqe::ok(user_data, bits))
                }
            }
            IoOpResources::Close { raw_fd, .. } => {
                if res == -libc::ECANCELED {
                    // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                    let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, libc::ECANCELED))
                } else if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    CompletedIo::Cqe(GuestCqe::ok(user_data, 0))
                }
            }
            IoOpResources::MkdirAt { .. }
            | IoOpResources::RenameAt { .. }
            | IoOpResources::UnlinkAt { .. }
            | IoOpResources::Fsync { .. }
            | IoOpResources::Connect { .. }
            | IoOpResources::Shutdown { .. }
            | IoOpResources::OsChannelWake { .. } => {
                if res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(user_data, -res))
                } else {
                    CompletedIo::Cqe(GuestCqe::ok(user_data, 0))
                }
            }
        };
        (completed, created_handle)
    }

    pub(super) fn drain_all_on_shutdown(&mut self, shared: &KernelShared) {
        if self.in_flight.is_empty() {
            return;
        }
        if self.ring.push_async_cancel_all(WORKER_CANCEL_TAG).is_err() {
            let _ = self.ring.submit();
            let _ = self.ring.flush_deferred();
            self.drain_cqes(shared);
            let _ = self.ring.push_async_cancel_all(WORKER_CANCEL_TAG);
        }
        let _ = self.ring.submit();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.in_flight.is_empty() && Instant::now() < deadline {
            let _ = self.ring.flush_deferred();
            self.drain_cqes(shared);
            if self.in_flight.is_empty() {
                break;
            }
            // Flush any previously staged SQEs before pushing the stack-local timeout
            // so `discard_unsubmitted()` only ever rewinds `ts`.
            let _ = self.ring.submit();
            let ts = KernelTimespec::from_duration(Duration::from_millis(5));
            // SAFETY: `ts` stays alive through `submit_and_wait(1)` and is discarded on error.
            if unsafe {
                self.ring
                    .push_timeout(&raw const ts, 1, 0, WORKER_TIMER_TAG_BASE)
            }
            .is_ok()
                && self.ring.submit_and_wait(1).is_err()
            {
                self.ring.discard_unsubmitted();
            }
            self.drain_cqes(shared);
        }
        if !self.in_flight.is_empty() {
            let leaked = std::mem::replace(&mut self.in_flight, IoSlab::new());
            std::mem::forget(leaked);
        }
    }
}

/// Bounded lazy helper threadpool strictly for non-`io_uring` blocking Linux
/// libc/NSS syscalls (`getdents64`, `getaddrinfo`). Spawns zero threads until
/// the first blocking task is submitted.
pub(super) const MAX_BLOCKING_TASKS: usize = 256;

pub(super) struct BlockingPoolState {
    pub(super) queue: VecDeque<Box<dyn FnOnce() + Send>>,
    pub(super) shutdown: bool,
}

pub(super) struct BlockingPool {
    pub(super) state: Arc<(Mutex<BlockingPoolState>, Condvar)>,
    pub(super) threads: Mutex<Vec<JoinHandle<()>>>,
}

impl BlockingPool {
    pub(super) fn new(name_prefix: &'static str, max_threads: usize) -> Self {
        let count = max_threads.clamp(1, 4);
        let state = Arc::new((
            Mutex::new(BlockingPoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(count);
        for i in 0..count {
            let st = Arc::clone(&state);
            let h = thread::Builder::new()
                .name(format!("{name_prefix}-{i}"))
                .spawn(move || {
                    loop {
                        let task = {
                            let (lock, cv) = &*st;
                            let mut guard = lock_unpoisoned(lock);
                            loop {
                                if let Some(t) = guard.queue.pop_front() {
                                    break Some(t);
                                }
                                if guard.shutdown {
                                    break None;
                                }
                                guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                            }
                        };
                        match task {
                            Some(t) => t(),
                            None => return,
                        }
                    }
                })
                .expect("spawn blocking io helper thread");
            threads.push(h);
        }
        Self {
            state,
            threads: Mutex::new(threads),
        }
    }

    pub(super) fn submit(&self, task: Box<dyn FnOnce() + Send>) -> Result<(), ()> {
        let (lock, cv) = &*self.state;
        let mut guard = lock_unpoisoned(lock);
        if guard.shutdown || guard.queue.len() >= MAX_BLOCKING_TASKS {
            return Err(());
        }
        guard.queue.push_back(task);
        cv.notify_one();
        Ok(())
    }

    pub(super) fn shutdown(&self, detach: bool) {
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock_unpoisoned(lock);
            guard.shutdown = true;
            guard.queue.clear();
            cv.notify_all();
        }
        let handles = std::mem::take(&mut *lock_unpoisoned(&self.threads));
        if !detach {
            for h in handles {
                let _ = h.join();
            }
        }
    }
}

/// Cancels an armed [`OsWakeHandle`] if its `POLL_ADD` has not yet fired.
pub(super) fn cancel_os_wake(os_wake: Option<OsWakeHandle>) {
    if let Some(w) = os_wake
        && w.active.swap(false, Ordering::AcqRel)
    {
        cancel_worker_io(w.owner_worker, w.io_id);
        if let Some(lid) = w.liveness_io_id {
            cancel_worker_io(w.owner_worker, lid);
        }
    }
}

/// Arms a Linux `io_uring` `IORING_OP_POLL_ADD` on the channel's `eventfd`
/// doorbell (and optional peer-crash liveness fd) at most once per pending op.
/// Callers must invoke `arm_send_wait()` / `arm_recv_wait()` and re-check the
/// ring BEFORE calling this function (Dekker protocol).
pub(super) fn arm_current_worker_os_channel_wake(
    os_wake: &mut Option<OsWakeHandle>,
    channel: Arc<crate::os_ipc::OsProcessChannel>,
    is_send: bool,
    ring_state: &Arc<Mutex<DomainRingState>>,
    caps: &Arc<Mutex<CapTable>>,
) -> bool {
    if os_wake
        .as_ref()
        .is_some_and(|w| w.active.load(Ordering::Acquire))
    {
        return true;
    }
    let efd = if is_send {
        channel.space_eventfd()
    } else {
        channel.data_eventfd()
    };
    let liveness_poll = channel.peer_liveness_poll();
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return false;
        };
        let active = Arc::new(AtomicBool::new(true));
        let make_entry = |is_liveness: bool| InFlightIo {
            domain_id: ctx.slot.id,
            domain_slot: Arc::downgrade(&ctx.slot),
            ring_state: Arc::clone(ring_state),
            caps: Arc::clone(caps),
            user_data: 0,
            cancelled: Arc::new(AtomicBool::new(false)),
            buf_guard: None,
            resources: IoOpResources::OsChannelWake {
                channel: Arc::clone(&channel),
                is_send,
                is_liveness,
                active: Arc::clone(&active),
            },
        };
        // SAFETY: `worker_io` is exclusively owned by the current worker OS thread
        // while this fiber executes inside `ring_enter`.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        let worker_id = io_ctx.worker_id;
        let Some((io_id, _)) = io_ctx.in_flight.insert(make_entry(false)) else {
            return false;
        };
        if io_ctx
            .ring
            .push_poll_add(efd, libc::POLLIN as u32, io_id)
            .is_err()
        {
            let _ = io_ctx.ring.submit();
            if io_ctx
                .ring
                .push_poll_add(efd, libc::POLLIN as u32, io_id)
                .is_err()
            {
                let _ = io_ctx.in_flight.remove(io_id);
                return false;
            }
        }
        let mut liveness_io_id = None;
        if let Some((lfd, lmask)) = liveness_poll
            && let Some((lid, _)) = io_ctx.in_flight.insert(make_entry(true))
        {
            if io_ctx.ring.push_poll_add(lfd, lmask, lid).is_ok()
                || (io_ctx.ring.submit().is_ok()
                    && io_ctx.ring.push_poll_add(lfd, lmask, lid).is_ok())
            {
                liveness_io_id = Some(lid);
            } else {
                let _ = io_ctx.in_flight.remove(lid);
            }
        }
        let _ = io_ctx.ring.submit();
        *os_wake = Some(OsWakeHandle {
            io_id,
            liveness_io_id,
            owner_worker: worker_id,
            active,
        });
        true
    })
}

/// Submits a Linux `io_uring` operation on the active worker thread's single-issuer
/// ring, pinning `resources` (and optional buffer quota guard) until the final CQE is reaped.
pub(super) fn submit_worker_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    caps: &Arc<Mutex<CapTable>>,
    user_data: u64,
    target_handle: Option<CapHandle>,
    buf_guard: Option<IoBufQuotaGuard>,
    resources: IoOpResources,
    mut push_fn: F,
) -> Result<(), GuestCqe>
where
    F: FnMut(&mut IoUring, &mut IoOpResources, u64) -> Result<(), crate::uring::RingFull>,
{
    {
        let rs = lock_unpoisoned(ring_state);
        if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
            return Err(GuestCqe::err(user_data, RING_ELIMIT));
        }
    }
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return Err(GuestCqe::err(user_data, RING_ECLOSED));
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let uses_guest_dma = resources.uses_guest_dma();
        let is_net_send = matches!(
            resources,
            IoOpResources::Send { .. } | IoOpResources::SendMsg { .. }
        );
        let is_net_recv = matches!(
            resources,
            IoOpResources::Recv { .. } | IoOpResources::RecvMsg { .. }
        );
        let entry = InFlightIo {
            domain_id: ctx.slot.id,
            domain_slot: Arc::downgrade(&ctx.slot),
            ring_state: Arc::clone(ring_state),
            caps: Arc::clone(caps),
            user_data,
            cancelled: Arc::clone(&cancelled),
            buf_guard,
            resources,
        };
        // SAFETY: `worker_io` is exclusively owned by the current worker OS thread
        // while this fiber executes inside `ring_enter`.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        let worker_id = io_ctx.worker_id;
        // Insert into `in_flight` BEFORE pushing SQE so `entry.resources` heap pointers
        // remain at their final location (only inner `Box`/`CString` pointers are passed).
        let Some((io_id, stored)) = io_ctx.in_flight.insert(entry) else {
            return Err(GuestCqe::err(user_data, RING_ELIMIT));
        };
        let pushed = if push_fn(&mut io_ctx.ring, &mut stored.resources, io_id).is_ok() {
            true
        } else {
            let _ = io_ctx.ring.submit();
            let stored2 = io_ctx.in_flight.get_mut(io_id).expect("still present");
            push_fn(&mut io_ctx.ring, &mut stored2.resources, io_id).is_ok()
        };
        if !pushed {
            let _ = io_ctx.in_flight.remove(io_id);
            return Err(GuestCqe::err(user_data, RING_ELIMIT));
        }
        let mut rs = lock_unpoisoned(ring_state);
        rs.push_pending(PendingGuestSqe::AsyncIo {
            user_data,
            io_id,
            owner_worker: worker_id,
            target_handle,
            cancelled,
            uses_guest_dma,
            is_net_send,
            is_net_recv,
        });
        Ok(())
    })
}

/// Flushes staged worker `io_uring` SQEs and reaps any ready CQEs into domain
/// completion queues without blocking.
pub(super) fn poll_current_worker_io() {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return;
        };
        // SAFETY: `worker_io` is exclusively owned by this worker OS thread.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        io_ctx.submit_and_poll(&ctx.shared, Some(ctx.slot.id));
    });
}

/// Returns `true` when any peer runnable domain is currently queued across the
/// kernel, so synchronous fast paths yield back to async `io_uring` for fairness.
pub(super) fn current_kernel_has_runnable() -> bool {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        borrow
            .as_ref()
            .is_some_and(|ctx| ctx.shared.has_any_runnable())
    })
}

/// Cancels an armed kernel timer handle if running inside a kernel fiber.
pub(super) fn cancel_current_kernel_timer(cancelled: &AtomicBool) {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        if let Some(ctx) = borrow.as_ref() {
            ctx.shared.cancel_timer(cancelled);
        }
    });
}

/// Fast-path direct `io_uring_enter(to_submit, 1, GETEVENTS)` without fiber
/// yield/resume when the current worker has no other runnable domains, no
/// active kernel timers, no pending cancels, and all of this domain's pending
/// ops are `AsyncIo` owned by this worker.
///
/// Arms `WorkerQueue::arm_sleep` before entering `submit_and_wait(1)` so any
/// concurrent `DomainHandle::cancel()`, `Kernel::spawn()`, or cross-worker
/// wakeup breaks out immediately via `IORING_OP_MSG_RING`.
pub(super) fn try_solo_wait_current_worker_io(
    ring_state: &Arc<Mutex<DomainRingState>>,
    min_complete: usize,
) -> bool {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return false;
        };
        // SAFETY: `worker_io` is exclusively owned by this worker OS thread.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        let worker_id = io_ctx.worker_id;
        if ctx.slot.cancelled.load(Ordering::SeqCst)
            || ctx.shared.has_any_runnable()
            || ctx.shared.has_pending_timers()
            || !lock_unpoisoned(&ctx.shared.workers[worker_id].pending_cancels).is_empty()
        {
            return false;
        }
        let solo_eligible = {
            let rs = lock_unpoisoned(ring_state);
            rs.ready_cqes.len() < min_complete
                && rs.completed_io.is_empty()
                && rs.all_pending_async_on_worker(worker_id)
        };
        if !solo_eligible {
            return false;
        }
        let sleep_guard = ctx.shared.workers[worker_id].arm_sleep(&mut io_ctx.sleep_epoch);
        if ctx.slot.cancelled.load(Ordering::SeqCst)
            || ctx.shared.has_any_runnable()
            || ctx.shared.has_pending_timers()
            || !lock_unpoisoned(&ctx.shared.workers[worker_id].pending_cancels).is_empty()
        {
            drop(sleep_guard);
            return false;
        }
        if io_ctx.ring.has_cqe() {
            drop(sleep_guard);
            let _ = io_ctx.ring.submit();
            io_ctx.drain_cqes_for(&ctx.shared, Some(ctx.slot.id));
            return true;
        }
        let wait_ok = io_ctx.ring.submit_and_wait(1).is_ok();
        drop(sleep_guard);
        io_ctx.drain_cqes_for(&ctx.shared, Some(ctx.slot.id));
        wait_ok
    })
}

/// Cancels an in-flight `io_uring` op owned by `owner_worker` (directly if local,
/// or via `pending_cancels` + `IORING_OP_MSG_RING` if owned by another worker).
pub(super) fn cancel_worker_io(owner_worker: usize, io_id: u64) {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return;
        };
        // SAFETY: `worker_io` is exclusively owned by this worker OS thread.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        if io_ctx.worker_id == owner_worker {
            if io_ctx.in_flight.contains(io_id) {
                if io_ctx
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = io_ctx.ring.submit();
                    if io_ctx
                        .ring
                        .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                        .is_err()
                    {
                        // SQ remained full even after flushing; re-queue on
                        // `pending_cancels` so the next worker loop retries it.
                        ctx.shared.request_io_cancel(owner_worker, io_id);
                        return;
                    }
                }
                let _ = io_ctx.ring.submit();
            }
        } else {
            ctx.shared.request_io_cancel(owner_worker, io_id);
        }
    });
}

/// Submits a non-`io_uring` blocking libc/NSS DNS operation (`getaddrinfo`) to
/// the dedicated lazy bounded DNS helper pool.
pub(super) fn submit_blocking_dns_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    user_data: u64,
    target_handle: Option<CapHandle>,
    work: F,
) -> Result<(), GuestCqe>
where
    F: FnOnce() -> CompletedIo + Send + 'static,
{
    submit_blocking_pool_io(
        ring_state,
        user_data,
        target_handle,
        |shared| shared.dns_blocking_pool(),
        work,
    )
}

/// Submits a potentially blocking filesystem metadata/directory operation
/// (`statx`/`openat2`/`getdents64`) to the lazy bounded FS helper pool when
/// peer domains are runnable or the call is asynchronous.
pub(super) fn submit_blocking_fs_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    user_data: u64,
    target_handle: Option<CapHandle>,
    work: F,
) -> Result<(), GuestCqe>
where
    F: FnOnce() -> CompletedIo + Send + 'static,
{
    submit_blocking_pool_io(
        ring_state,
        user_data,
        target_handle,
        |shared| shared.fs_blocking_pool(),
        work,
    )
}

fn submit_blocking_pool_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    user_data: u64,
    target_handle: Option<CapHandle>,
    select_pool: fn(&KernelShared) -> &BlockingPool,
    work: F,
) -> Result<(), GuestCqe>
where
    F: FnOnce() -> CompletedIo + Send + 'static,
{
    let blocking_guard = {
        let rs = lock_unpoisoned(ring_state);
        if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
            return Err(GuestCqe::err(user_data, RING_ELIMIT));
        }
        let Some(guard) = rs.reserve_blocking_op() else {
            return Err(GuestCqe::err(user_data, RING_ELIMIT));
        };
        guard
    };
    let (slot, shared) = ACTIVE_FIBER
        .with(|cell| {
            let borrow = cell.borrow();
            let ctx = borrow.as_ref()?;
            Some((Arc::clone(&ctx.slot), Arc::clone(&ctx.shared)))
        })
        .ok_or_else(|| GuestCqe::err(user_data, RING_ECLOSED))?;

    let cancelled = Arc::new(AtomicBool::new(false));
    {
        let mut rs = lock_unpoisoned(ring_state);
        rs.push_pending(PendingGuestSqe::BlockingIo {
            user_data,
            target_handle,
            cancelled: Arc::clone(&cancelled),
        });
    }
    let rs_clone = Arc::clone(ring_state);
    let slot_weak = Arc::downgrade(&slot);
    let shared_clone = Arc::clone(&shared);
    let cancel_clone = Arc::clone(&cancelled);
    let submitted = select_pool(&shared).submit(Box::new(move || {
        let _blocking_guard = blocking_guard;
        if cancel_clone.load(Ordering::SeqCst) {
            return;
        }
        let completed = work();
        let delivered = {
            let mut rs = lock_unpoisoned(&rs_clone);
            if cancel_clone.load(Ordering::SeqCst) {
                false
            } else {
                if let Some(pos) = rs.pending.iter().position(|p| {
                    matches!(p, PendingGuestSqe::BlockingIo { cancelled: c, .. } if Arc::ptr_eq(c, &cancel_clone))
                }) {
                    let _ = rs.swap_remove_pending_at(pos);
                }
                rs.completed_io.push_back(completed);
                true
            }
        };
        if delivered && let Some(s) = slot_weak.upgrade() {
            shared_clone.wake_domain(&s);
        }
    }));
    if submitted.is_err() {
        let mut rs = lock_unpoisoned(ring_state);
        if let Some(pos) = rs.pending.iter().position(|p| {
            matches!(p, PendingGuestSqe::BlockingIo { cancelled: c, .. } if Arc::ptr_eq(c, &cancelled))
        }) {
            let _ = rs.swap_remove_pending_at(pos);
        }
        return Err(GuestCqe::err(user_data, RING_ELIMIT));
    }
    Ok(())
}

pub(super) fn read_guest_bytes_checked(
    caller: &HostCaller<'_>,
    ptr: u32,
    len: usize,
) -> Option<Vec<u8>> {
    caller.read_bytes(ptr, len).ok()
}

/// Reads `N` little-endian `u32` words from guest linear memory at `ptr`.
pub(super) fn read_guest_u32s<const N: usize>(
    caller: &HostCaller<'_>,
    ptr: u32,
) -> Option<[u32; N]> {
    let byte_len = N.checked_mul(4)?;
    let bytes = caller.read_bytes(ptr, byte_len).ok()?;
    let mut out = [0u32; N];
    let (chunks, _) = bytes.as_chunks::<4>();
    for (dst, chunk) in out.iter_mut().zip(chunks) {
        *dst = u32::from_le_bytes(*chunk);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_in_flight(user_data: u64) -> InFlightIo {
        InFlightIo {
            domain_id: DomainId(1),
            domain_slot: Weak::new(),
            ring_state: Arc::new(Mutex::new(DomainRingState::default())),
            caps: Arc::new(Mutex::new(CapTable::default())),
            user_data,
            cancelled: Arc::new(AtomicBool::new(false)),
            buf_guard: None,
            resources: IoOpResources::Close {
                raw_fd: -1,
                _fd_guard: CapTable::default()
                    .reserve_fd_quota()
                    .expect("fd quota guard"),
            },
        }
    }

    #[test]
    fn io_slab_generational_aba_and_slot_reuse() {
        let mut slab = IoSlab::new();
        assert!(slab.is_empty());

        let id1 = slab.insert(dummy_in_flight(10)).expect("insert 1").0;
        let id2 = slab.insert(dummy_in_flight(20)).expect("insert 2").0;
        assert_ne!(id1, id2);
        assert!(slab.contains(id1));
        assert!(slab.contains(id2));
        assert_eq!(slab.get(id1).unwrap().user_data, 10);

        let removed = slab.remove(id1).expect("remove 1");
        assert_eq!(removed.user_data, 10);
        assert!(!slab.contains(id1));
        assert!(slab.remove(id1).is_none());

        // Reusing slot 0 must bump generation so stale `id1` never aliases `id3`.
        let id3 = slab.insert(dummy_in_flight(30)).expect("insert 3").0;
        assert_ne!(id1, id3);
        assert_eq!(id1 & IoSlab::SLOT_MASK, id3 & IoSlab::SLOT_MASK);
        assert!(!slab.contains(id1));
        assert!(slab.get(id1).is_none());
        assert_eq!(slab.get(id3).unwrap().user_data, 30);

        assert!(slab.remove(id2).is_some());
        assert!(slab.remove(id3).is_some());
        assert!(slab.is_empty());
    }
}
