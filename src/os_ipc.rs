//! Cross-process sealed `memfd` SPSC ring buffers, `eventfd` doorbells, and
//! `SCM_RIGHTS` ancillary file descriptor passing for Linux 6.6+.
//!
//! Security properties:
//! - Every ring `memfd` is created with `MFD_CLOEXEC | MFD_ALLOW_SEALING`,
//!   sized via `ftruncate`, and sealed with `F_SEAL_SHRINK | F_SEAL_GROW |
//!   F_SEAL_SEAL` BEFORE being mapped or shared, making cross-process
//!   truncation `SIGBUS` attacks impossible.
//! - Attaching to a peer-supplied `memfd` verifies the required seals, exact
//!   file size, magic/version header, and power-of-two ring capacity.
//! - Every ring read/write snapshots shared atomic cursors into local
//!   variables before bounds checks (eliminating TOCTOU double-fetch races
//!   against a compromised child process) and fails closed with
//!   [`ChannelError::Closed`] on any corrupted cursor or message length.
//! - All received `SCM_RIGHTS` descriptors are requested with
//!   `MSG_CMSG_CLOEXEC` and bounded by [`MAX_SCM_FDS`].

use std::ffi::CString;
use std::io;
use std::mem::{size_of, zeroed};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::ipc::{
    ChannelEndpoint, ChannelError, ChannelTransport, DomainId, Rights, WakeFn,
    alloc_host_waiter_id, lock_unpoisoned,
};
use crate::memory::{CodeArena, MemoryError, MmapRegion, Prot};

/// Magic tag written at offset 0 of every `OsProcessChannel` `memfd` header (`"SHOR"`).
const RING_MAGIC: u32 = 0x5348_4F52;
const RING_VERSION: u32 = 1;
/// Header page size (4 KiB; ring data starts at byte offset 4096).
const RING_HEADER_BYTES: usize = 4096;
/// Minimum and maximum power-of-two ring data capacities.
const MIN_RING_CAPACITY: usize = 4096;
const MAX_RING_CAPACITY: usize = 64 * 1024 * 1024;
/// Maximum file descriptors transferred in a single `SCM_RIGHTS` control message.
pub const MAX_SCM_FDS: usize = 8;

/// Cache-line-isolated header mapped at offset 0 of the sealed ring `memfd`.
#[repr(C)]
struct RingHeader {
    // Immutable metadata (written once before sharing).
    magic: AtomicU32,
    version: AtomicU32,
    capacity: AtomicU64,
    max_msg_bytes: AtomicU64,
    _pad0: [u8; 40],

    // Producer cache line (offset 64).
    write_pos: AtomicU64,
    sender_closed: AtomicU32,
    producer_waiting: AtomicU32,
    _pad1: [u8; 48],

    // Consumer cache line (offset 128).
    read_pos: AtomicU64,
    receiver_closed: AtomicU32,
    consumer_waiting: AtomicU32,
    _pad2: [u8; 48],
}

const _: () = assert!(size_of::<RingHeader>() <= RING_HEADER_BYTES);

/// Raw owned descriptor bundle transferring one endpoint of an
/// [`OsProcessChannel`] across an `AF_UNIX` `SCM_RIGHTS` socket.
pub struct OsChannelFds {
    pub memfd: OwnedFd,
    pub data_efd: OwnedFd,
    pub space_efd: OwnedFd,
}

/// Cross-process bounded SPSC message channel backed by a sealed `memfd` ring
/// buffer and two non-blocking `eventfd` doorbells (`data_efd` for consumer
/// wakeup, `space_efd` for producer wakeup).
pub struct OsProcessChannel {
    memfd: OwnedFd,
    data_efd: OwnedFd,
    space_efd: OwnedFd,
    /// Optional peer-crash liveness fd and `poll(2)` events mask (`POLLIN | POLLHUP | POLLERR`
    /// for a `pidfd`, or `POLLHUP | POLLERR | POLLRDHUP` for a socket/pipe).
    peer_liveness: Option<(OwnedFd, i16)>,
    mapping: MmapRegion,
    capacity: usize,
    mask: usize,
    max_msg_bytes: usize,
    open_senders: AtomicUsize,
    open_receivers: AtomicUsize,
    local_send_waiters: AtomicUsize,
    local_recv_waiters: AtomicUsize,
    /// Local producer serializer making `Sync` sound when `ChannelEndpoint::try_clone`
    /// shares one endpoint across multiple threads/domains in the same process.
    send_lock: Mutex<()>,
    /// Local consumer serializer making `Sync` sound across cloned endpoints.
    recv_lock: Mutex<()>,
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

// SAFETY: `OsProcessChannel` accesses shared ring memory solely through atomic
// operations on `RingHeader` and synchronized disjoint slices of the data ring;
// the owned fds and mapping have no thread affinity.
unsafe impl Send for OsProcessChannel {}
// SAFETY: Concurrent access is synchronized by `RingHeader` atomics (SPSC) and
// OS kernel synchronization on `eventfd`s.
unsafe impl Sync for OsProcessChannel {}

impl OsProcessChannel {
    /// Creates a new sealed `memfd` SPSC channel with power-of-two ring capacity
    /// `capacity_bytes` (rounded up to `[4 KiB .. 64 MiB]`) and per-message cap
    /// `max_msg_bytes`.
    pub fn create(capacity_bytes: usize, max_msg_bytes: usize) -> io::Result<Self> {
        let cap = capacity_bytes
            .max(MIN_RING_CAPACITY)
            .checked_next_power_of_two()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ring capacity overflow"))?;
        if cap > MAX_RING_CAPACITY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ring capacity exceeds 64 MiB limit",
            ));
        }
        // Each message occupies `[4-byte len][payload padded to 4B]`.
        let max_fit = cap.saturating_sub(8);
        let max_msg = max_msg_bytes.min(max_fit);
        if max_msg == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_msg_bytes must be non-zero",
            ));
        }

        let total_len = RING_HEADER_BYTES + cap;
        let memfd = create_sealed_memfd(c"sho-ipc-ring", total_len, false)?;
        let data_efd = create_eventfd()?;
        let space_efd = create_eventfd()?;

        let mapping = MmapRegion::from_fd(memfd.as_raw_fd(), total_len, Prot::ReadWrite, true)
            .map_err(|e| io::Error::other(e.to_string()))?;

        // Initialize header once before exposing `memfd` to any peer.
        // SAFETY: `mapping` is a fresh `MAP_SHARED` `ReadWrite` mapping of at
        // least `RING_HEADER_BYTES` bytes aligned to page size (>= align_of::<RingHeader>()).
        let hdr = unsafe { &*mapping.as_ptr().cast::<RingHeader>() };
        hdr.magic.store(RING_MAGIC, Ordering::Relaxed);
        hdr.version.store(RING_VERSION, Ordering::Relaxed);
        hdr.capacity.store(cap as u64, Ordering::Relaxed);
        hdr.max_msg_bytes.store(max_msg as u64, Ordering::Relaxed);
        hdr.write_pos.store(0, Ordering::Relaxed);
        hdr.sender_closed.store(0, Ordering::Relaxed);
        hdr.producer_waiting.store(0, Ordering::Relaxed);
        hdr.read_pos.store(0, Ordering::Relaxed);
        hdr.receiver_closed.store(0, Ordering::Relaxed);
        hdr.consumer_waiting.store(0, Ordering::Release);

        Ok(Self {
            memfd,
            data_efd,
            space_efd,
            peer_liveness: None,
            mapping,
            capacity: cap,
            mask: cap - 1,
            max_msg_bytes: max_msg,
            open_senders: AtomicUsize::new(0),
            open_receivers: AtomicUsize::new(0),
            local_send_waiters: AtomicUsize::new(0),
            local_recv_waiters: AtomicUsize::new(0),
            send_lock: Mutex::new(()),
            recv_lock: Mutex::new(()),
        })
    }

    /// Attaches to an existing peer-created `OsProcessChannel` from transferred
    /// fds after strictly verifying `memfd` size seals (`F_SEAL_SHRINK |
    /// F_SEAL_GROW | F_SEAL_SEAL`), exact backing size, eventfd descriptor types,
    /// and header invariants.
    pub fn from_fds(fds: OsChannelFds) -> io::Result<Self> {
        let required_seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        let seals = get_memfd_seals(fds.memfd.as_raw_fd())?;
        if (seals & required_seals) != required_seals {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "ring memfd missing required shrink/grow/seal seals",
            ));
        }
        validate_eventfd(fds.data_efd.as_raw_fd())?;
        validate_eventfd(fds.space_efd.as_raw_fd())?;

        let file_len = stat_fd_size(fds.memfd.as_raw_fd())?;
        if !(RING_HEADER_BYTES + MIN_RING_CAPACITY..=RING_HEADER_BYTES + MAX_RING_CAPACITY)
            .contains(&file_len)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ring memfd size out of bounds",
            ));
        }
        let expected_cap = file_len - RING_HEADER_BYTES;
        if !expected_cap.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ring memfd capacity is not a power of two",
            ));
        }

        let mapping = MmapRegion::from_fd(fds.memfd.as_raw_fd(), file_len, Prot::ReadWrite, true)
            .map_err(|e| io::Error::other(e.to_string()))?;

        // SAFETY: `mapping` is page-aligned and at least `RING_HEADER_BYTES` bytes.
        let hdr = unsafe { &*mapping.as_ptr().cast::<RingHeader>() };
        if hdr.magic.load(Ordering::Acquire) != RING_MAGIC
            || hdr.version.load(Ordering::Acquire) != RING_VERSION
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ring memfd magic or version",
            ));
        }
        let hdr_cap = hdr.capacity.load(Ordering::Acquire) as usize;
        let hdr_max_msg = hdr.max_msg_bytes.load(Ordering::Acquire) as usize;
        if hdr_cap != expected_cap
            || hdr_max_msg == 0
            || hdr_max_msg > expected_cap.saturating_sub(8)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ring header capacity/max_msg mismatch",
            ));
        }

        Ok(Self {
            memfd: fds.memfd,
            data_efd: fds.data_efd,
            space_efd: fds.space_efd,
            peer_liveness: None,
            mapping,
            capacity: expected_cap,
            mask: expected_cap - 1,
            max_msg_bytes: hdr_max_msg,
            open_senders: AtomicUsize::new(0),
            open_receivers: AtomicUsize::new(0),
            local_send_waiters: AtomicUsize::new(0),
            local_recv_waiters: AtomicUsize::new(0),
            send_lock: Mutex::new(()),
            recv_lock: Mutex::new(()),
        })
    }

    /// Attaches a Linux `pidfd` monitoring the remote peer process so blocked
    /// waiters wake immediately with [`ChannelError::Closed`] if the peer dies
    /// abruptly (`SIGKILL`, OOM, crash) without closing the shared ring.
    pub fn with_peer_pidfd(mut self, pidfd: OwnedFd) -> Self {
        self.peer_liveness = Some((pidfd, libc::POLLIN | libc::POLLHUP | libc::POLLERR));
        self
    }

    /// Attaches a hangup-monitored fd (such as an `AF_UNIX` control socket or
    /// dedicated pipe) whose `POLLHUP`/`POLLERR`/`POLLRDHUP` indicates peer crash,
    /// waking all blocked waiters immediately with [`ChannelError::Closed`].
    pub fn with_peer_hangup_fd(mut self, fd: OwnedFd) -> Self {
        self.peer_liveness = Some((fd, libc::POLLHUP | libc::POLLERR | libc::POLLRDHUP));
        self
    }

    /// Returns `(fd, poll_events)` if a peer-crash liveness fd is attached.
    #[inline]
    pub fn peer_liveness_poll(&self) -> Option<(RawFd, u32)> {
        self.peer_liveness
            .as_ref()
            .map(|(fd, ev)| (fd.as_raw_fd(), (*ev as u16) as u32))
    }

    /// Returns `true` if an attached peer liveness fd indicates the peer has died.
    pub fn is_peer_dead(&self) -> bool {
        let Some((ref fd, events)) = self.peer_liveness else {
            return false;
        };
        let mut pfd = libc::pollfd {
            fd: fd.as_raw_fd(),
            events,
            revents: 0,
        };
        // SAFETY: `pfd` points to 1 initialized `pollfd`.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, 0) };
        rc > 0 && (pfd.revents & (events | libc::POLLNVAL)) != 0
    }

    /// Sends this channel's descriptors across an `AF_UNIX` socket via `SCM_RIGHTS`.
    pub fn send_to_peer(&self, sock: RawFd) -> io::Result<()> {
        let tag = [0x52u8]; // 'R'
        let fds = [
            self.memfd.as_raw_fd(),
            self.data_efd.as_raw_fd(),
            self.space_efd.as_raw_fd(),
        ];
        let n = send_with_fds(sock, &tag, &fds)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "peer closed socket during OsProcessChannel handoff",
            ));
        }
        Ok(())
    }

    /// Receives an [`OsProcessChannel`] transferred by [`Self::send_to_peer`].
    pub fn recv_from_peer(sock: RawFd) -> io::Result<Self> {
        let mut tag = [0u8; 1];
        let (n, mut fds) = recv_with_fds(sock, &mut tag, 3)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF while receiving OsProcessChannel",
            ));
        }
        if tag[0] != 0x52 || fds.len() != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid OsProcessChannel SCM_RIGHTS handoff",
            ));
        }
        let space_efd = fds.pop().unwrap();
        let data_efd = fds.pop().unwrap();
        let memfd = fds.pop().unwrap();
        Self::from_fds(OsChannelFds {
            memfd,
            data_efd,
            space_efd,
        })
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_msg_bytes
    }

    #[inline]
    pub fn data_eventfd(&self) -> RawFd {
        self.data_efd.as_raw_fd()
    }

    #[inline]
    pub fn space_eventfd(&self) -> RawFd {
        self.space_efd.as_raw_fd()
    }

    #[inline]
    fn header(&self) -> &RingHeader {
        // SAFETY: `self.mapping` is page-aligned and valid for `RING_HEADER_BYTES + capacity`.
        unsafe { &*self.mapping.as_ptr().cast::<RingHeader>() }
    }

    #[inline]
    fn data_base(&self) -> *mut u8 {
        // SAFETY: `RING_HEADER_BYTES <= self.mapping.len()`.
        unsafe { self.mapping.as_ptr().add(RING_HEADER_BYTES) }
    }

    /// Arms producer space-available wakeup (`SeqCst` Dekker fence).
    #[inline]
    pub fn arm_send_wait(&self) {
        self.header().producer_waiting.store(1, Ordering::SeqCst);
    }

    /// Arms consumer data-available wakeup (`SeqCst` Dekker fence).
    #[inline]
    pub fn arm_recv_wait(&self) {
        self.header().consumer_waiting.store(1, Ordering::SeqCst);
    }

    /// Drains any pending counter from `data_efd` (non-blocking), while keeping
    /// the doorbell permanently readable once closed/peer-dead and re-arming
    /// `consumer_waiting` when multiple local receivers share this channel.
    pub fn drain_data_efd(&self) {
        let hdr = self.header();
        if hdr.sender_closed.load(Ordering::Acquire) != 0 || self.is_peer_dead() {
            return;
        }
        drain_eventfd(self.data_efd.as_raw_fd());
        if self.open_receivers.load(Ordering::Acquire) > 1
            || self.local_recv_waiters.load(Ordering::Acquire) > 0
        {
            hdr.consumer_waiting.store(1, Ordering::SeqCst);
            let w = hdr.write_pos.load(Ordering::SeqCst);
            let r = hdr.read_pos.load(Ordering::SeqCst);
            if w != r || hdr.sender_closed.load(Ordering::SeqCst) != 0 {
                let _ = signal_eventfd(self.data_efd.as_raw_fd());
            }
        }
    }

    /// Drains any pending counter from `space_efd` (non-blocking), while keeping
    /// the doorbell permanently readable once closed/peer-dead and re-arming
    /// `producer_waiting` when multiple local senders share this channel.
    pub fn drain_space_efd(&self) {
        let hdr = self.header();
        if hdr.receiver_closed.load(Ordering::Acquire) != 0 || self.is_peer_dead() {
            return;
        }
        drain_eventfd(self.space_efd.as_raw_fd());
        if self.open_senders.load(Ordering::Acquire) > 1
            || self.local_send_waiters.load(Ordering::Acquire) > 0
        {
            hdr.producer_waiting.store(1, Ordering::SeqCst);
            let w = hdr.write_pos.load(Ordering::SeqCst);
            let r = hdr.read_pos.load(Ordering::SeqCst);
            if (w.wrapping_sub(r) as usize) < self.capacity
                || hdr.receiver_closed.load(Ordering::SeqCst) != 0
            {
                let _ = signal_eventfd(self.space_efd.as_raw_fd());
            }
        }
    }

    /// Increments local handle reference counts for `rights` when wrapping or
    /// cloning a [`ChannelEndpoint`].
    pub(crate) fn add_endpoint_counts(&self, rights: Rights) {
        if rights.contains(Rights::SEND) {
            self.open_senders.fetch_add(1, Ordering::AcqRel);
        }
        if rights.contains(Rights::RECV) {
            self.open_receivers.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Decrements local handle reference counts for an endpoint handed off to a
    /// peer process without marking the shared ring direction closed.
    pub(crate) fn release_handed_off_counts(&self, rights: Rights) {
        if rights.contains(Rights::SEND) {
            self.open_senders.fetch_sub(1, Ordering::AcqRel);
        }
        if rights.contains(Rights::RECV) {
            self.open_receivers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Decrements local sender endpoint refcount and closes the shared channel's
    /// sender side once the last local sender handle closes.
    pub(crate) fn close_sender_endpoint(&self) {
        if self.open_senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.close_sender();
        }
    }

    /// Decrements local receiver endpoint refcount and closes the shared channel's
    /// receiver side once the last local receiver handle closes.
    pub(crate) fn close_receiver_endpoint(&self) {
        if self.open_receivers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.close_receiver();
        }
    }

    /// Marks the sender side closed and wakes any waiting consumer.
    pub fn close_sender(&self) {
        self.header().sender_closed.store(1, Ordering::SeqCst);
        let _ = signal_eventfd(self.data_efd.as_raw_fd());
    }

    /// Marks the receiver side closed and wakes any waiting producer.
    pub fn close_receiver(&self) {
        self.header().receiver_closed.store(1, Ordering::SeqCst);
        let _ = signal_eventfd(self.space_efd.as_raw_fd());
    }

    /// Non-blocking send into the sealed `memfd` ring (serialized locally so
    /// cloned endpoints sharing this `OsProcessChannel` across threads are race-free).
    pub fn try_send(&self, msg: Vec<u8>) -> Result<(), (ChannelError, Vec<u8>)> {
        let _guard = lock_unpoisoned(&self.send_lock);
        if msg.len() > self.max_msg_bytes {
            return Err((ChannelError::MessageTooLarge, msg));
        }
        let hdr = self.header();
        if hdr.receiver_closed.load(Ordering::Acquire) != 0 || self.is_peer_dead() {
            return Err((ChannelError::Closed, msg));
        }

        let aligned_payload = (msg.len() + 3) & !3;
        let frame_bytes = 4 + aligned_payload;
        let w = hdr.write_pos.load(Ordering::Relaxed);
        let r = hdr.read_pos.load(Ordering::Acquire);
        let used = w.wrapping_sub(r) as usize;
        if used > self.capacity {
            // Peer corrupted shared `read_pos`; fail closed.
            return Err((ChannelError::Closed, msg));
        }
        let free = self.capacity - used;
        if frame_bytes > free {
            return Err((ChannelError::Full, msg));
        }

        let len_le = (msg.len() as u32).to_le_bytes();
        let w_idx = w as usize;
        self.write_ring_bytes(w_idx & self.mask, &len_le);
        if !msg.is_empty() {
            self.write_ring_bytes(w_idx.wrapping_add(4) & self.mask, &msg);
        }
        let pad = aligned_payload - msg.len();
        if pad > 0 {
            let zeros = [0u8; 4];
            self.write_ring_bytes(
                w_idx.wrapping_add(4).wrapping_add(msg.len()) & self.mask,
                &zeros[..pad],
            );
        }

        let new_w = w.wrapping_add(frame_bytes as u64);
        hdr.write_pos.store(new_w, Ordering::SeqCst);
        if hdr.consumer_waiting.swap(0, Ordering::SeqCst) != 0 {
            let _ = signal_eventfd(self.data_efd.as_raw_fd());
        }
        if (self.open_senders.load(Ordering::Acquire) > 1
            || self.local_send_waiters.load(Ordering::Acquire) > 0)
            && (new_w.wrapping_sub(hdr.read_pos.load(Ordering::Acquire)) as usize) < self.capacity
        {
            let _ = signal_eventfd(self.space_efd.as_raw_fd());
        }
        Ok(())
    }

    /// Non-blocking receive bounded by `max_len` bytes (serialized locally so
    /// cloned endpoints sharing this `OsProcessChannel` across threads are race-free).
    /// If the next queued message exceeds `max_len`, it remains queued and
    /// [`ChannelError::BufferTooSmall`] is returned.
    pub fn try_recv_bounded(&self, max_len: usize) -> Result<Vec<u8>, ChannelError> {
        let _guard = lock_unpoisoned(&self.recv_lock);
        let hdr = self.header();
        let r = hdr.read_pos.load(Ordering::Relaxed);
        let w = hdr.write_pos.load(Ordering::Acquire);
        let used = w.wrapping_sub(r) as usize;
        if used > self.capacity {
            // Peer corrupted shared `write_pos`; fail closed.
            return Err(ChannelError::Closed);
        }
        if used == 0 {
            if hdr.sender_closed.load(Ordering::Acquire) != 0 || self.is_peer_dead() {
                // Re-check `write_pos` after observing `sender_closed` or peer death so
                // no final message written right before close is ever dropped.
                let w2 = hdr.write_pos.load(Ordering::Acquire);
                if w2 == r {
                    return Err(ChannelError::Closed);
                }
            } else {
                return Err(ChannelError::Empty);
            }
        }
        // Re-snapshot `used` cleanly if the final-message race triggered.
        let w = hdr.write_pos.load(Ordering::Acquire);
        let used = w.wrapping_sub(r) as usize;
        if used > self.capacity || used < 4 {
            return Err(ChannelError::Closed);
        }

        let mut len_buf = [0u8; 4];
        let r_idx = r as usize;
        self.read_ring_bytes(r_idx & self.mask, &mut len_buf);
        let msg_len = u32::from_le_bytes(len_buf) as usize;
        if msg_len > self.max_msg_bytes {
            return Err(ChannelError::Closed);
        }
        let aligned_payload = (msg_len + 3) & !3;
        let frame_bytes = 4 + aligned_payload;
        if frame_bytes > used {
            // Hostile or corrupted producer wrote an impossible frame length.
            return Err(ChannelError::Closed);
        }
        if msg_len > max_len {
            return Err(ChannelError::BufferTooSmall(msg_len));
        }

        let mut out = vec![0u8; msg_len];
        if msg_len > 0 {
            self.read_ring_bytes(r_idx.wrapping_add(4) & self.mask, &mut out);
        }

        let new_r = r.wrapping_add(frame_bytes as u64);
        hdr.read_pos.store(new_r, Ordering::SeqCst);
        if hdr.producer_waiting.swap(0, Ordering::SeqCst) != 0 {
            let _ = signal_eventfd(self.space_efd.as_raw_fd());
        }
        if (self.open_receivers.load(Ordering::Acquire) > 1
            || self.local_recv_waiters.load(Ordering::Acquire) > 0)
            && hdr.write_pos.load(Ordering::Acquire) != new_r
        {
            let _ = signal_eventfd(self.data_efd.as_raw_fd());
        }
        Ok(out)
    }

    /// Blocking send using `space_efd` + `poll(2)` until ring space frees or peer closes.
    pub fn send_blocking(&self, mut msg: Vec<u8>) -> Result<(), ChannelError> {
        loop {
            match self.try_send(msg) {
                Ok(()) => return Ok(()),
                Err((ChannelError::Full, returned)) => {
                    msg = returned;
                    let _waiter = WaiterGuard::enter(&self.local_send_waiters);
                    self.arm_send_wait();
                    // Re-check after arming to close Dekker race window.
                    match self.try_send(msg) {
                        Ok(()) => return Ok(()),
                        Err((ChannelError::Full, returned)) => {
                            msg = returned;
                            match poll_readable_with_liveness(
                                self.space_efd.as_raw_fd(),
                                self.peer_liveness.as_ref(),
                                -1,
                            ) {
                                Ok(PollOutcome::Doorbell) => self.drain_space_efd(),
                                Ok(PollOutcome::PeerDead) | Err(_) => {
                                    return Err(ChannelError::Closed);
                                }
                                Ok(PollOutcome::Timeout) => {}
                            }
                        }
                        Err((e, _)) => return Err(e),
                    }
                }
                Err((e, _)) => return Err(e),
            }
        }
    }

    /// Blocking receive using `data_efd` + `poll(2)` until a message arrives or sender closes.
    pub fn recv_blocking(&self) -> Result<Vec<u8>, ChannelError> {
        self.recv_blocking_timeout(-1)
    }

    /// Blocking receive with a millisecond timeout (`-1` = infinite). Returns
    /// `Err(ChannelError::Empty)` if the overall deadline expires before data arrives.
    pub fn recv_blocking_timeout(&self, timeout_ms: i32) -> Result<Vec<u8>, ChannelError> {
        let deadline =
            (timeout_ms >= 0).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
        loop {
            match self.try_recv_bounded(self.max_msg_bytes) {
                Ok(msg) => return Ok(msg),
                Err(ChannelError::Empty) => {
                    let _waiter = WaiterGuard::enter(&self.local_recv_waiters);
                    self.arm_recv_wait();
                    match self.try_recv_bounded(self.max_msg_bytes) {
                        Ok(msg) => return Ok(msg),
                        Err(ChannelError::Empty) => {
                            let rem_ms = match deadline {
                                None => -1,
                                Some(dl) => {
                                    let now = Instant::now();
                                    if now >= dl {
                                        return Err(ChannelError::Empty);
                                    }
                                    dl.duration_since(now)
                                        .as_millis()
                                        .clamp(1, i32::MAX as u128)
                                        as i32
                                }
                            };
                            match poll_readable_with_liveness(
                                self.data_efd.as_raw_fd(),
                                self.peer_liveness.as_ref(),
                                rem_ms,
                            ) {
                                Ok(PollOutcome::Doorbell) => self.drain_data_efd(),
                                Ok(PollOutcome::Timeout) => return Err(ChannelError::Empty),
                                Ok(PollOutcome::PeerDead) => {
                                    // Loop once more to drain any final message buffered before crash.
                                }
                                Err(_) => return Err(ChannelError::Closed),
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn write_ring_bytes(&self, start_off: usize, src: &[u8]) {
        let first = src.len().min(self.capacity - start_off);
        let base = self.data_base();
        // SAFETY: `start_off < self.capacity`, `first <= self.capacity - start_off`,
        // and the SPSC protocol ensures the consumer never reads `[write_pos..write_pos+frame]`
        // until `write_pos` is advanced with `SeqCst`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), base.add(start_off), first);
            if first < src.len() {
                ptr::copy_nonoverlapping(src.as_ptr().add(first), base, src.len() - first);
            }
        }
    }

    fn read_ring_bytes(&self, start_off: usize, dst: &mut [u8]) {
        let first = dst.len().min(self.capacity - start_off);
        let base = self.data_base();
        // SAFETY: `start_off < self.capacity` and `first <= self.capacity - start_off`;
        // `dst` is an exclusive local buffer and `[read_pos..write_pos)` lies in the
        // sealed `memfd` mapping.
        unsafe {
            ptr::copy_nonoverlapping(base.add(start_off), dst.as_mut_ptr(), first);
            if first < dst.len() {
                ptr::copy_nonoverlapping(base, dst.as_mut_ptr().add(first), dst.len() - first);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linux memfd / eventfd / SCM_RIGHTS helpers
// ---------------------------------------------------------------------------

/// Immutable, kernel-sealed executable code blob backed by a Linux `memfd`
/// (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`).
///
/// Designed for zero-copy cross-process sharing of verified PIC machine code:
/// a trusted parent/broker writes machine code (padded with `int3` to a page
/// boundary) and applies all four seals BEFORE any process maps it `MAP_SHARED`
/// `PROT_READ | PROT_EXEC`. Once sealed, no process can mutate, truncate, or
/// `mprotect(PROT_WRITE)` the shared pages.
pub struct SharedCodeMemfd {
    fd: OwnedFd,
    code_len: usize,
}

// SAFETY: `SharedCodeMemfd` owns an immutable sealed `memfd` with no thread affinity.
unsafe impl Send for SharedCodeMemfd {}
// SAFETY: Sealed `memfd` contents are immutable across threads and processes.
unsafe impl Sync for SharedCodeMemfd {}

impl SharedCodeMemfd {
    /// Writes `code` into a fresh `memfd` padded with `0xcc` (`int3`) to a full
    /// OS page boundary and applies `F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW
    /// | F_SEAL_SEAL` before returning.
    pub fn from_code(name: &str, code: &[u8]) -> io::Result<Self> {
        if code.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared code memfd cannot be empty",
            ));
        }
        let page = crate::host_page_size();
        let mapped_len = code
            .len()
            .checked_add(page - 1)
            .map(|n| n & !(page - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "code size overflow"))?;

        let cname = CString::new(name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid memfd name"))?;
        // SAFETY: `cname` is valid NUL-terminated UTF-8.
        let raw = unsafe {
            libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a newly created valid fd owned exclusively by us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };

        let off = libc::off_t::try_from(mapped_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "memfd size overflow"))?;
        // SAFETY: `fd` is a valid open `memfd`.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), off) } != 0 {
            return Err(io::Error::last_os_error());
        }

        write_all_fd(fd.as_raw_fd(), code)?;
        let pad_len = mapped_len - code.len();
        if pad_len > 0 {
            let pad = [0xccu8; 4096];
            let mut rem = pad_len;
            while rem > 0 {
                let chunk = rem.min(pad.len());
                write_all_fd(fd.as_raw_fd(), &pad[..chunk])?;
                rem -= chunk;
            }
        }

        // Apply all four immutability seals BEFORE any mapping exists so
        // `F_SEAL_WRITE` always succeeds and prevents any future write or
        // `MAP_SHARED` `PROT_WRITE` escalation.
        let seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        // SAFETY: `fd` was created with `MFD_ALLOW_SEALING` and has no writable mappings.
        if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) } != 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            fd,
            code_len: code.len(),
        })
    }

    /// Validates an existing transferred `memfd` has all four immutability seals
    /// (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`) and sufficient
    /// page-aligned backing length for `code_len`.
    pub fn from_fd(fd: OwnedFd, code_len: usize) -> io::Result<Self> {
        if code_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shared code memfd code_len is zero",
            ));
        }
        let required =
            libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        let seals = get_memfd_seals(fd.as_raw_fd())?;
        if (seals & required) != required {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "shared code memfd missing required write/shrink/grow/seal seals",
            ));
        }
        let page = crate::host_page_size();
        let mapped_len = code_len
            .checked_add(page - 1)
            .map(|n| n & !(page - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "code_len overflow"))?;
        let file_len = stat_fd_size(fd.as_raw_fd())?;
        if file_len < mapped_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shared code memfd smaller than page-aligned code_len",
            ));
        }
        Ok(Self { fd, code_len })
    }

    /// Length in bytes of the executable machine-code payload.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    /// Raw file descriptor of the sealed `memfd`.
    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Duplicates the underlying sealed `memfd` with `F_DUPFD_CLOEXEC`.
    pub fn duplicate(&self) -> io::Result<Self> {
        Ok(Self {
            fd: dup_cloexec(self.fd.as_raw_fd())?,
            code_len: self.code_len,
        })
    }

    /// Maps this sealed `memfd` as a shared `PROT_READ | PROT_EXEC` [`CodeArena`].
    pub fn to_code_arena(&self) -> Result<CodeArena, MemoryError> {
        CodeArena::from_shared_memfd(self.fd.as_raw_fd(), self.code_len)
    }

    /// Transfers this sealed `SharedCodeMemfd` to a peer process over an
    /// `AF_UNIX` socket via `SCM_RIGHTS`.
    pub fn send_to_peer(&self, sock: RawFd) -> io::Result<()> {
        let len_bytes = (self.code_len as u64).to_le_bytes();
        let n = send_with_fds(sock, &len_bytes, &[self.fd.as_raw_fd()])?;
        if n != len_bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write sending SharedCodeMemfd",
            ));
        }
        Ok(())
    }

    /// Receives a [`SharedCodeMemfd`] sent by [`Self::send_to_peer`] over an
    /// `AF_UNIX` socket via `SCM_RIGHTS` and verifies all four seals and size.
    pub fn recv_from_peer(sock: RawFd) -> io::Result<Self> {
        let mut hdr = [0u8; 8];
        let (n, mut fds) = recv_with_fds(sock, &mut hdr, 1)?;
        if n != hdr.len() || fds.len() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SharedCodeMemfd SCM_RIGHTS handoff",
            ));
        }
        let code_len = usize::try_from(u64::from_le_bytes(hdr))
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "code_len overflow"))?;
        let fd = fds.remove(0);
        Self::from_fd(fd, code_len)
    }
}

fn write_all_fd(fd: RawFd, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        // SAFETY: `fd` is open and `data` is a valid readable slice.
        let rc = unsafe { libc::write(fd, data.as_ptr().cast::<libc::c_void>(), data.len()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "zero-byte write to memfd",
            ));
        }
        data = &data[rc as usize..];
    }
    Ok(())
}

/// Creates a `memfd` of `size` bytes sealed with `F_SEAL_SHRINK | F_SEAL_GROW |
/// F_SEAL_SEAL` (and `F_SEAL_WRITE` when `seal_write` is true).
pub fn create_sealed_memfd(
    name: &std::ffi::CStr,
    size: usize,
    seal_write: bool,
) -> io::Result<OwnedFd> {
    let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    // SAFETY: `name` is a valid NUL-terminated C string; `memfd_create` returns a fresh fd.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), flags) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a newly created valid fd owned exclusively by us.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };

    let off = libc::off_t::try_from(size)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "memfd size overflow"))?;
    // SAFETY: `fd` is a valid open `memfd`.
    if unsafe { libc::ftruncate(fd.as_raw_fd(), off) } != 0 {
        return Err(io::Error::last_os_error());
    }

    let mut seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    if seal_write {
        seals |= libc::F_SEAL_WRITE;
    }
    // SAFETY: `fd` was created with `MFD_ALLOW_SEALING` and is not mapped yet.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(fd)
}

/// Returns the active `F_SEAL_*` bitmask on `fd`.
pub fn get_memfd_seals(fd: RawFd) -> io::Result<libc::c_int> {
    // SAFETY: `fd` is an open file descriptor; `F_GET_SEALS` takes no extra args.
    let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
    if seals < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(seals)
}

/// Returns the byte length of `fd` via direct `SYS_fstat` (avoiding glibc
/// 2.33–2.38 translating `libc::fstat` into `newfstatat`, which seccomp jails block).
pub fn stat_fd_size(fd: RawFd) -> io::Result<usize> {
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize before `SYS_fstat`.
    let mut st: libc::stat = unsafe { zeroed() };
    // SAFETY: `fd` is open and `&mut st` points to valid writable storage; on x86-64
    // Linux `SYS_fstat` writes the exact `libc::stat` layout.
    if unsafe { libc::syscall(libc::SYS_fstat, fd, &raw mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    usize::try_from(st.st_size)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "negative fd size"))
}

/// Verifies `fd` is an anonymous-inode `eventfd` rather than a peer-substituted
/// regular file, pipe, or socket.
fn validate_eventfd(fd: RawFd) -> io::Result<()> {
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize before `SYS_fstat`.
    let mut st: libc::stat = unsafe { zeroed() };
    // SAFETY: `fd` is open and `&mut st` points to valid writable storage.
    if unsafe { libc::syscall(libc::SYS_fstat, fd, &raw mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if (st.st_mode & libc::S_IFMT) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "doorbell fd is not an anonymous-inode eventfd",
        ));
    }
    if let Ok(target) = std::fs::read_link(format!("/proc/self/fd/{fd}"))
        && target.as_os_str() != "anon_inode:[eventfd]"
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "doorbell fd is not an eventfd",
        ));
    }
    Ok(())
}

/// Creates a non-blocking, close-on-exec Linux `eventfd`.
pub fn create_eventfd() -> io::Result<OwnedFd> {
    // SAFETY: `eventfd` with `EFD_CLOEXEC | EFD_NONBLOCK` takes no pointers.
    let raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh fd exclusively owned by us.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

/// Increments an `eventfd` counter by 1 without blocking even if a hostile peer
/// cleared `O_NONBLOCK` on the shared open file description.
pub fn signal_eventfd(fd: RawFd) -> io::Result<()> {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    // SAFETY: `pfd` points to 1 initialized `pollfd`.
    let prc = unsafe { libc::poll(&raw mut pfd, 1, 0) };
    if prc < 0 {
        return Err(io::Error::last_os_error());
    }
    // On Linux `eventfd`, `POLLOUT` is set whenever `counter < u64::MAX - 1`.
    // If `!POLLOUT`, the counter is already saturated/readable; skip `write` to
    // guarantee this call never blocks even without `O_NONBLOCK`.
    if prc == 0 || (pfd.revents & libc::POLLOUT) == 0 {
        return Ok(());
    }
    let val: u64 = 1;
    // SAFETY: `fd` is an open `eventfd` with `POLLOUT` ready and `&val` is 8 readable bytes.
    let rc = unsafe { libc::write(fd, (&raw const val).cast::<libc::c_void>(), 8) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::WouldBlock {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

/// Drains an `eventfd` counter without blocking, using `preadv2(..., RWF_NOWAIT)`
/// so a hostile peer clearing `O_NONBLOCK` on the shared fd cannot freeze callers.
pub fn drain_eventfd(fd: RawFd) {
    const RWF_NOWAIT: libc::c_int = 0x0000_0008;
    let mut val: u64 = 0;
    let iov = libc::iovec {
        iov_base: (&raw mut val).cast::<libc::c_void>(),
        iov_len: size_of::<u64>(),
    };
    // SAFETY: `fd` is an open descriptor, `iov` points to 8 writable bytes, and
    // `offset = -1` uses the descriptor's current position with `RWF_NOWAIT`.
    let _ = unsafe {
        libc::syscall(
            libc::SYS_preadv2,
            fd,
            &raw const iov,
            1usize,
            -1isize,
            -1isize,
            RWF_NOWAIT,
        )
    };
}

/// Duplicates `fd` with `F_DUPFD_CLOEXEC`.
pub fn dup_cloexec(fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: `fd` is an open file descriptor; `F_DUPFD_CLOEXEC` returns a new fd >= 0.
    let raw = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a freshly duplicated fd owned exclusively by us.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PollOutcome {
    Doorbell,
    PeerDead,
    Timeout,
}

fn poll_readable_with_liveness(
    efd: RawFd,
    liveness: Option<&(OwnedFd, i16)>,
    timeout_ms: i32,
) -> io::Result<PollOutcome> {
    loop {
        let mut pfds = [
            libc::pollfd {
                fd: efd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: liveness.map_or(-1, |(f, _)| f.as_raw_fd()),
                events: liveness.map_or(0, |(_, ev)| *ev),
                revents: 0,
            },
        ];
        let nfds: libc::nfds_t = if liveness.is_some() { 2 } else { 1 };
        // SAFETY: `pfds` points to `nfds` initialized `pollfd` entries.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Ok(PollOutcome::Timeout);
        }
        if pfds[0].revents != 0 {
            return Ok(PollOutcome::Doorbell);
        }
        if liveness.is_some() && pfds[1].revents != 0 {
            return Ok(PollOutcome::PeerDead);
        }
    }
}

/// Sends `data` (must be non-empty on `AF_UNIX` stream/seqpacket sockets) plus
/// up to [`MAX_SCM_FDS`] file descriptors via `SCM_RIGHTS`.
pub fn send_with_fds(sock: RawFd, data: &[u8], fds: &[RawFd]) -> io::Result<usize> {
    if data.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SCM_RIGHTS send requires at least 1 payload byte",
        ));
    }
    if fds.len() > MAX_SCM_FDS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SCM_RIGHTS fd count exceeds MAX_SCM_FDS",
        ));
    }

    let mut iov = libc::iovec {
        iov_base: data.as_ptr().cast_mut().cast::<libc::c_void>(),
        iov_len: data.len(),
    };
    let fd_bytes = std::mem::size_of_val(fds);
    // SAFETY: `CMSG_SPACE` is a pure size calculation for `MAX_SCM_FDS` `RawFd`s.
    let mut cmsg_buf =
        vec![0u64; (unsafe { libc::CMSG_SPACE((MAX_SCM_FDS * 4) as u32) } as usize).div_ceil(8)];

    // SAFETY: `msghdr` is a plain C struct safe to zero-initialize before populating fields.
    let mut msg: libc::msghdr = unsafe { zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        // SAFETY: `CMSG_SPACE` computes valid ancillary buffer length for `fd_bytes`.
        let cmsg_space = unsafe { libc::CMSG_SPACE(fd_bytes as u32) } as usize;
        msg.msg_control = cmsg_buf.as_mut_ptr().cast::<libc::c_void>();
        msg.msg_controllen = cmsg_space;
        // SAFETY: `msg_control` is 8-byte aligned and sized >= `CMSG_SPACE(fd_bytes)`.
        let cmsg = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
        if cmsg.is_null() {
            return Err(io::Error::other("CMSG_FIRSTHDR returned null"));
        }
        // SAFETY: `cmsg` is valid and writable within `cmsg_buf`; `CMSG_DATA` has `fd_bytes` room.
        unsafe {
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(fd_bytes as u32) as usize;
            ptr::copy_nonoverlapping(fds.as_ptr().cast::<u8>(), libc::CMSG_DATA(cmsg), fd_bytes);
        }
    }

    loop {
        // SAFETY: `sock` is an open `AF_UNIX` socket and `msg` points to valid local buffers.
        let rc = unsafe { libc::sendmsg(sock, &raw const msg, libc::MSG_NOSIGNAL) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        return Ok(rc as usize);
    }
}

/// Receives payload bytes into `buf` and up to `max_fds` (`<= MAX_SCM_FDS`)
/// `O_CLOEXEC` file descriptors via `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`).
pub fn recv_with_fds(
    sock: RawFd,
    buf: &mut [u8],
    max_fds: usize,
) -> io::Result<(usize, Vec<OwnedFd>)> {
    if buf.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SCM_RIGHTS recv requires non-empty buffer",
        ));
    }
    let cap_fds = max_fds.min(MAX_SCM_FDS);
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: buf.len(),
    };
    let cmsg_cap =
        // SAFETY: `CMSG_SPACE` is a pure size calculation.
        unsafe { libc::CMSG_SPACE((cap_fds.max(1) * size_of::<RawFd>()) as u32) } as usize;
    let mut cmsg_buf = vec![0u64; cmsg_cap.div_ceil(8)];

    // SAFETY: `msghdr` is a plain C struct safe to zero-initialize.
    let mut msg: libc::msghdr = unsafe { zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr().cast::<libc::c_void>();
    msg.msg_controllen = cmsg_cap;

    let n = loop {
        // SAFETY: `sock` is an open `AF_UNIX` socket and `msg` points to valid writable buffers.
        let rc = unsafe { libc::recvmsg(sock, &raw mut msg, libc::MSG_CMSG_CLOEXEC) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        break rc as usize;
    };

    let mut received = Vec::new();
    // SAFETY: `msg` was populated by the kernel via `recvmsg`.
    let mut cmsg = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
    while !cmsg.is_null() {
        // SAFETY: `cmsg` is a valid `cmsghdr` inside `cmsg_buf`.
        let (level, ty, len) = unsafe { ((*cmsg).cmsg_level, (*cmsg).cmsg_type, (*cmsg).cmsg_len) };
        if level == libc::SOL_SOCKET && ty == libc::SCM_RIGHTS {
            // SAFETY: `CMSG_LEN(0)` is the header size preceding the fd array.
            let hdr_len = unsafe { libc::CMSG_LEN(0) } as usize;
            if len >= hdr_len {
                let count = (len - hdr_len) / size_of::<RawFd>();
                // SAFETY: `CMSG_DATA(cmsg)` contains `count` kernel-installed `RawFd`s.
                let data_ptr = unsafe { libc::CMSG_DATA(cmsg) };
                for i in 0..count {
                    let mut raw_fd: RawFd = -1;
                    // SAFETY: `i < count` stays strictly within `cmsg_len`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            data_ptr.add(i * size_of::<RawFd>()),
                            (&raw mut raw_fd).cast::<u8>(),
                            size_of::<RawFd>(),
                        );
                    }
                    if raw_fd >= 0 {
                        // SAFETY: Kernel transferred ownership of `raw_fd` with `O_CLOEXEC`.
                        received.push(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                    }
                }
            }
        }
        // SAFETY: Advances to the next valid `cmsghdr` in `cmsg_buf` or null.
        cmsg = unsafe { libc::CMSG_NXTHDR(&raw const msg, cmsg) };
    }

    if (msg.msg_flags & libc::MSG_CTRUNC) != 0 {
        // Drop any partially-received fds and fail closed on control truncation.
        drop(received);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SCM_RIGHTS ancillary data truncated (MSG_CTRUNC)",
        ));
    }

    Ok((n, received))
}

impl ChannelTransport {
    #[inline]
    pub fn max_bytes(&self) -> usize {
        match self {
            Self::InProcess(ch) => ch.max_bytes(),
            Self::OsProcess(ch) => ch.max_bytes(),
        }
    }

    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::InProcess(a), Self::InProcess(b)) => Arc::ptr_eq(a, b),
            (Self::OsProcess(a), Self::OsProcess(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[inline]
    pub fn try_send(
        &self,
        msg: Vec<u8>,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<(), (ChannelError, Vec<u8>)> {
        match self {
            Self::InProcess(ch) => ch.try_send(msg, waiter),
            Self::OsProcess(ch) => ch.try_send(msg),
        }
    }

    #[inline]
    pub fn try_recv(&self, waiter: Option<(DomainId, WakeFn)>) -> Result<Vec<u8>, ChannelError> {
        match self {
            Self::InProcess(ch) => ch.try_recv(waiter),
            Self::OsProcess(ch) => ch.try_recv_bounded(ch.max_bytes()),
        }
    }

    #[inline]
    pub fn try_recv_bounded(
        &self,
        max_len: usize,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<Vec<u8>, ChannelError> {
        match self {
            Self::InProcess(ch) => ch.try_recv_bounded(max_len, waiter),
            Self::OsProcess(ch) => ch.try_recv_bounded(max_len),
        }
    }

    #[inline]
    pub fn remove_waiter(&self, id: DomainId) {
        if let Self::InProcess(ch) = self {
            ch.remove_waiter(id);
        }
    }

    #[inline]
    pub fn os_channel(&self) -> Option<&Arc<OsProcessChannel>> {
        match self {
            Self::OsProcess(ch) => Some(ch),
            Self::InProcess(_) => None,
        }
    }
}

impl ChannelEndpoint {
    /// Creates a connected cross-process `(sender, receiver)` pair backed by a
    /// sealed `memfd` ring buffer and non-blocking `eventfd` doorbells.
    ///
    /// To hand one side off to a remote OS process without closing that
    /// direction in the shared ring, consume it with [`Self::into_peer_handoff`].
    pub fn os_process_pair(
        capacity_bytes: usize,
        max_msg_bytes: usize,
    ) -> io::Result<(Self, Self)> {
        let ch = Arc::new(OsProcessChannel::create(capacity_bytes, max_msg_bytes)?);
        let tx = Self::from_os_channel(Arc::clone(&ch), Rights::SEND);
        let rx = Self::from_os_channel(ch, Rights::RECV);
        Ok((tx, rx))
    }

    /// Wraps a transferred [`OsProcessChannel`] with directional `rights`.
    pub fn from_os_channel(ch: Arc<OsProcessChannel>, rights: Rights) -> Self {
        ch.add_endpoint_counts(rights);
        Self {
            transport: ChannelTransport::OsProcess(ch),
            rights,
            closed: false,
        }
    }

    /// Sends this `OsProcess` endpoint's descriptors to a peer process over an
    /// `AF_UNIX` socket via `SCM_RIGHTS` and consumes this local handle WITHOUT
    /// marking the shared ring side closed (since ownership moved to the peer).
    pub fn into_peer_handoff(mut self, sock: RawFd) -> io::Result<()> {
        if self.closed {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot hand off a closed ChannelEndpoint",
            ));
        }
        let Some(os_ch) = self.transport.os_channel() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "into_peer_handoff requires an OsProcess ChannelEndpoint",
            ));
        };
        os_ch.send_to_peer(sock)?;
        os_ch.release_handed_off_counts(self.rights);
        self.closed = true;
        Ok(())
    }

    /// Sends a message from host code, blocking until queue space is available
    /// or the peer closes.
    pub fn send_blocking(&self, mut msg: Vec<u8>) -> Result<(), ChannelError> {
        if self.closed || !self.rights.contains(Rights::SEND) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::OsProcess(ch) => ch.send_blocking(msg),
            ChannelTransport::InProcess(ch) => {
                let waiter_id = alloc_host_waiter_id();
                let notify = Arc::new((Mutex::new(false), Condvar::new()));
                let notify_wake = Arc::clone(&notify);
                let wake: WakeFn = Arc::new(move |_| {
                    let (lock, cv) = &*notify_wake;
                    *lock_unpoisoned(lock) = true;
                    cv.notify_one();
                });
                loop {
                    *lock_unpoisoned(&notify.0) = false;
                    match ch.try_send(msg, Some((waiter_id, Arc::clone(&wake)))) {
                        Ok(()) => return Ok(()),
                        Err((ChannelError::Full, returned)) => {
                            msg = returned;
                            let (lock, cv) = &*notify;
                            let mut ready = lock_unpoisoned(lock);
                            while !*ready {
                                ready = cv.wait(ready).unwrap_or_else(|p| p.into_inner());
                            }
                        }
                        Err((err, _)) => return Err(err),
                    }
                }
            }
        }
    }

    /// Receives a message from host code, blocking until a message arrives or
    /// all senders close.
    pub fn recv_blocking(&self) -> Result<Vec<u8>, ChannelError> {
        if self.closed || !self.rights.contains(Rights::RECV) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::OsProcess(ch) => ch.recv_blocking(),
            ChannelTransport::InProcess(ch) => {
                let waiter_id = alloc_host_waiter_id();
                let notify = Arc::new((Mutex::new(false), Condvar::new()));
                let notify_wake = Arc::clone(&notify);
                let wake: WakeFn = Arc::new(move |_| {
                    let (lock, cv) = &*notify_wake;
                    *lock_unpoisoned(lock) = true;
                    cv.notify_one();
                });
                loop {
                    *lock_unpoisoned(&notify.0) = false;
                    match ch.try_recv(Some((waiter_id, Arc::clone(&wake)))) {
                        Ok(msg) => return Ok(msg),
                        Err(ChannelError::Empty) => {
                            let (lock, cv) = &*notify;
                            let mut ready = lock_unpoisoned(lock);
                            while !*ready {
                                ready = cv.wait(ready).unwrap_or_else(|p| p.into_inner());
                            }
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unix_pair() -> (OwnedFd, OwnedFd) {
        let mut fds = [-1; 2];
        // SAFETY: `fds` is a 2-element `c_int` array for `socketpair`.
        let rc = unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
                0,
                fds.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "socketpair failed");
        // SAFETY: `socketpair` returned two valid owned fds.
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
    }

    #[test]
    fn memfd_ring_roundtrip_wraparound_backpressure_and_close() {
        let ch = OsProcessChannel::create(4096, 1024).expect("create ring");
        // Verify seals prevent truncation (`SIGBUS` defense).
        // SAFETY: Testing that `ftruncate` fails with EPERM on sealed memfd.
        assert_ne!(unsafe { libc::ftruncate(ch.memfd.as_raw_fd(), 0) }, 0);

        // Send and receive across multiple wraparounds (32 KiB through 4 KiB ring).
        for i in 0u32..40 {
            let payload = vec![(i & 0xff) as u8; 777];
            ch.try_send(payload.clone()).expect("send");
            let got = ch.try_recv_bounded(1024).expect("recv");
            assert_eq!(got, payload);
        }

        // Fill ring until `Full`, verify short buffer preserves message, then drain.
        let mut sent = 0usize;
        while ch.try_send(vec![0xAB; 500]).is_ok() {
            sent += 1;
        }
        assert!(sent >= 7);
        assert_eq!(
            ch.try_recv_bounded(100),
            Err(ChannelError::BufferTooSmall(500))
        );
        for _ in 0..sent {
            assert_eq!(ch.try_recv_bounded(500).unwrap().len(), 500);
        }
        assert_eq!(ch.try_recv_bounded(500), Err(ChannelError::Empty));

        // Message queued before close is still delivered; next recv sees `Closed`.
        ch.try_send(b"final".to_vec()).unwrap();
        ch.close_sender();
        assert_eq!(ch.try_recv_bounded(64).unwrap(), b"final");
        assert_eq!(ch.try_recv_bounded(64), Err(ChannelError::Closed));
    }

    #[test]
    fn scm_rights_handoff_and_rejects_unsealed_or_corrupted_ring() {
        let (a, b) = unix_pair();
        let tx = OsProcessChannel::create(8192, 4096).expect("create");
        tx.send_to_peer(a.as_raw_fd()).expect("send_to_peer");
        let rx = OsProcessChannel::recv_from_peer(b.as_raw_fd()).expect("recv_from_peer");

        tx.try_send(b"cross-endpoint-hello".to_vec()).unwrap();
        assert_eq!(rx.try_recv_bounded(4096).unwrap(), b"cross-endpoint-hello");

        // Adversarial: unsealed memfd MUST be rejected by `from_fds`.
        // SAFETY: Creating an unsealed memfd to test rejection.
        let raw_unsealed = unsafe { libc::memfd_create(c"unsealed".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(raw_unsealed >= 0);
        // SAFETY: Freshly created fd owned by us.
        let unsealed_fd = unsafe { OwnedFd::from_raw_fd(raw_unsealed) };
        // SAFETY: Resizing our unsealed memfd.
        assert_eq!(unsafe { libc::ftruncate(unsealed_fd.as_raw_fd(), 8192) }, 0);
        let bad = OsProcessChannel::from_fds(OsChannelFds {
            memfd: unsealed_fd,
            data_efd: create_eventfd().unwrap(),
            space_efd: create_eventfd().unwrap(),
        });
        assert!(bad.is_err(), "unsealed memfd must be rejected");

        // Adversarial: corrupted header `write_pos` (used > capacity) must fail closed.
        tx.header()
            .write_pos
            .store(tx.capacity as u64 + 64, Ordering::SeqCst);
        assert_eq!(rx.try_recv_bounded(4096), Err(ChannelError::Closed));

        // Wraparound boundary: `write_pos == read_pos == u64::MAX - 2` must never
        // overflow/panic in debug builds.
        let wrap_ch = OsProcessChannel::create(4096, 256).expect("wrap ch");
        let edge = u64::MAX - 2;
        wrap_ch.header().read_pos.store(edge, Ordering::SeqCst);
        wrap_ch.header().write_pos.store(edge, Ordering::SeqCst);
        wrap_ch.try_send(b"wrap-ok".to_vec()).expect("wrap send");
        assert_eq!(wrap_ch.try_recv_bounded(256).unwrap(), b"wrap-ok");
    }

    #[test]
    fn shared_code_memfd_seals_immutability_and_scm_rights_transfer() {
        // `mov eax, 42; ret`
        let code = [0xb8u8, 42, 0, 0, 0, 0xc3];
        let memfd = SharedCodeMemfd::from_code("test-code", &code).expect("from_code");
        assert_eq!(memfd.code_len(), code.len());

        // Attempting write or ftruncate on a sealed SharedCodeMemfd MUST fail with EPERM.
        // SAFETY: Testing write rejection on a sealed fd.
        let w = unsafe { libc::write(memfd.as_raw_fd(), code.as_ptr().cast(), 1) };
        assert_eq!(w, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        // SAFETY: Testing ftruncate rejection on a sealed fd.
        let t = unsafe { libc::ftruncate(memfd.as_raw_fd(), 0) };
        assert_eq!(t, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));

        // Transfer over AF_UNIX via SCM_RIGHTS, map RX, verify bytes, and verify
        // `mprotect(PROT_READ | PROT_WRITE)` fails on the sealed MAP_SHARED mapping.
        let (a, b) = unix_pair();
        memfd.send_to_peer(a.as_raw_fd()).expect("send_to_peer");
        let peer_memfd = SharedCodeMemfd::recv_from_peer(b.as_raw_fd()).expect("recv_from_peer");
        let arena = peer_memfd.to_code_arena().expect("to_code_arena");
        assert_eq!(arena.as_bytes(), &code);

        // SAFETY: Attempting to escalate a `MAP_SHARED` `F_SEAL_WRITE` mapping to writable;
        // kernel must deny with EACCES/EPERM.
        let mp = unsafe {
            libc::mprotect(
                arena.base() as *mut libc::c_void,
                crate::host_page_size(),
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(mp, -1, "mprotect(RW) must fail on sealed SharedCodeMemfd");

        // Adversarial: memfd missing F_SEAL_WRITE must be rejected by both
        // `SharedCodeMemfd::from_fd` and `CodeArena::from_shared_memfd`.
        let writable_sealed = create_sealed_memfd(c"no-write-seal", crate::host_page_size(), false)
            .expect("size-only sealed memfd");
        assert!(CodeArena::from_shared_memfd(writable_sealed.as_raw_fd(), 6).is_err());
        assert!(SharedCodeMemfd::from_fd(writable_sealed, 6).is_err());
    }

    #[test]
    fn cloned_os_receivers_both_wake_for_messages_and_close() {
        let (tx, rx1) = ChannelEndpoint::os_process_pair(4096, 256).expect("pair");
        let rx2 = rx1.try_clone().expect("clone rx");
        // Barrier ensures the first thread to wake and consume `msg-1` pauses
        // without re-entering `recv_blocking`, guaranteeing the second parked
        // thread must wake for `msg-2` (the exact multi-waiter race).
        let got_one = Arc::new(std::sync::Barrier::new(3));
        let b1 = Arc::clone(&got_one);
        let b2 = Arc::clone(&got_one);
        let rx1_t = std::thread::spawn(move || {
            let m = rx1.recv_blocking().expect("rx1 msg");
            b1.wait();
            let end = rx1.recv_blocking();
            (m, end)
        });
        let rx2_t = std::thread::spawn(move || {
            let m = rx2.recv_blocking().expect("rx2 msg");
            b2.wait();
            let end = rx2.recv_blocking();
            (m, end)
        });
        // Give both threads time to park on `data_efd`.
        std::thread::sleep(Duration::from_millis(20));
        tx.send_blocking(b"msg-1".to_vec()).expect("send 1");
        std::thread::sleep(Duration::from_millis(10));
        tx.send_blocking(b"msg-2".to_vec()).expect("send 2");
        got_one.wait();
        std::thread::sleep(Duration::from_millis(10));
        drop(tx);

        let (m1, e1) = rx1_t.join().expect("join rx1");
        let (m2, e2) = rx2_t.join().expect("join rx2");
        let mut msgs = [m1, m2];
        msgs.sort();
        assert_eq!(msgs, [b"msg-1".to_vec(), b"msg-2".to_vec()]);
        assert_eq!(e1, Err(ChannelError::Closed));
        assert_eq!(e2, Err(ChannelError::Closed));
    }

    #[test]
    fn peer_liveness_hangup_wakes_blocked_os_channel_waiter() {
        let (peer_end, local_end) = unix_pair();
        let ch = Arc::new(
            OsProcessChannel::create(4096, 256)
                .expect("create")
                .with_peer_hangup_fd(local_end),
        );
        let ch_bg = Arc::clone(&ch);
        let t = std::thread::spawn(move || ch_bg.recv_blocking());
        std::thread::sleep(Duration::from_millis(20));
        // Simulate abrupt peer death (socket closes without calling `close_sender`).
        drop(peer_end);
        let res = t.join().expect("join");
        assert_eq!(res, Err(ChannelError::Closed));
    }

    #[test]
    fn doorbell_drain_and_signal_never_block_without_o_nonblock_and_validate_fd_type() {
        let efd = create_eventfd().expect("eventfd");
        // Hostile peer clears `O_NONBLOCK` on the shared open file description.
        // SAFETY: `efd` is a valid open descriptor.
        let flags = unsafe { libc::fcntl(efd.as_raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0);
        // SAFETY: Clearing `O_NONBLOCK` on our test eventfd to simulate peer attack.
        let rc = unsafe { libc::fcntl(efd.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK) };
        assert_eq!(rc, 0);
        // Draining an empty blocking eventfd MUST return immediately via `preadv2(RWF_NOWAIT)`.
        drain_eventfd(efd.as_raw_fd());
        signal_eventfd(efd.as_raw_fd()).expect("signal_eventfd");
        drain_eventfd(efd.as_raw_fd());
        drain_eventfd(efd.as_raw_fd());

        // Passing a non-eventfd (socket) as `data_efd` MUST be rejected by `from_fds`.
        let (sock, _peer) = unix_pair();
        let ring_fd = create_sealed_memfd(c"test-ring", RING_HEADER_BYTES + 4096, false).unwrap();
        assert!(
            OsProcessChannel::from_fds(OsChannelFds {
                memfd: ring_fd,
                data_efd: sock,
                space_efd: create_eventfd().unwrap(),
            })
            .is_err()
        );
    }

    #[test]
    fn into_peer_handoff_transfers_endpoint_without_closing_channel() {
        let (a, b) = unix_pair();
        let (tx, rx) = ChannelEndpoint::os_process_pair(4096, 256).expect("pair");
        rx.into_peer_handoff(a.as_raw_fd()).expect("handoff rx");
        // Local `rx` was consumed without setting `receiver_closed`, so `tx` remains open!
        let peer_ch = Arc::new(OsProcessChannel::recv_from_peer(b.as_raw_fd()).expect("recv"));
        let peer_rx = ChannelEndpoint::from_os_channel(peer_ch, Rights::RECV);
        tx.send_blocking(b"after-handoff".to_vec())
            .expect("tx still open after handoff");
        assert_eq!(peer_rx.recv_blocking().unwrap(), b"after-handoff");
    }
}
