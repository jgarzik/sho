//! Capability tables and bounded IPC channels.
//!
//! Domains hold zero ambient authority. Every external resource or peer channel
//! is referenced through a generation-checked [`CapHandle`] carrying explicit
//! [`Rights`]. Channels expose one uniform transport abstraction
//! ([`ChannelTransport`]) behind `sho.ring_enter`.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Allocates a synthetic [`DomainId`] in the host-reserved upper bit range
/// (`bit 63 = 1`) for host blocking calls and [`crate::CompletionRing`] waiters.
pub(crate) fn alloc_host_waiter_id() -> DomainId {
    static NEXT_HOST_WAITER: AtomicU64 = AtomicU64::new(1u64 << 63);
    DomainId(NEXT_HOST_WAITER.fetch_add(1, Ordering::Relaxed))
}

/// Unique identifier for a scheduled domain inside a kernel instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DomainId(pub u64);

/// Explicit capability permission bitmask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rights(u32);

impl Rights {
    pub const NONE: Self = Self(0);
    pub const SEND: Self = Self(1 << 0);
    pub const RECV: Self = Self(1 << 1);
    pub const LOG: Self = Self(1 << 2);
    pub const CODE_LOAD: Self = Self(1 << 3);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Generation-checked capability handle exposed to 32-bit WASM guests.
///
/// Layout: bits `0..16` store the table slot index; bits `16..31` store a
/// non-zero generation counter (keeping the value positive as an `i32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapHandle(u32);

impl CapHandle {
    pub const fn from_parts(slot: u16, generation: u16) -> Self {
        let g = (generation & 0x7fff) as u32;
        Self((g << 16) | (slot as u32))
    }

    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }

    pub const fn generation(self) -> u16 {
        ((self.0 >> 16) & 0x7fff) as u16
    }
}

/// Errors returned by capability table validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    InvalidHandle,
    StaleHandle,
    InsufficientRights,
    TableFull,
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => write!(f, "invalid capability handle"),
            Self::StaleHandle => write!(f, "stale or revoked capability handle"),
            Self::InsufficientRights => write!(f, "insufficient capability rights"),
            Self::TableFull => write!(f, "capability table full"),
        }
    }
}

impl std::error::Error for CapError {}

/// Errors returned by bounded channel operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelError {
    Empty,
    Full,
    Closed,
    MessageTooLarge,
    /// Queued message length exceeds the caller's receive buffer capacity.
    /// Carries the exact required byte length; the message remains queued.
    BufferTooSmall(usize),
}

/// Callback invoked by a channel to wake a parked domain onto the SMP scheduler.
pub type WakeFn = Arc<dyn Fn(DomainId) + Send + Sync>;

struct ChannelInner {
    queue: VecDeque<Vec<u8>>,
    queued_bytes: usize,
    max_messages: usize,
    max_bytes: usize,
    open_senders: usize,
    open_receivers: usize,
    waiting_senders: VecDeque<(DomainId, WakeFn)>,
    waiting_receivers: VecDeque<(DomainId, WakeFn)>,
}

/// In-process bounded message channel with backpressure and waiter wakeup.
pub struct InProcessChannel {
    inner: Mutex<ChannelInner>,
}

impl InProcessChannel {
    fn new(max_messages: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ChannelInner {
                queue: VecDeque::new(),
                queued_bytes: 0,
                max_messages: max_messages.max(1),
                max_bytes: max_bytes.max(1),
                open_senders: 1,
                open_receivers: 1,
                waiting_senders: VecDeque::new(),
                waiting_receivers: VecDeque::new(),
            }),
        })
    }

    /// Maximum total buffered bytes (and maximum single-message size) for this channel.
    pub fn max_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_bytes
    }

    /// Attempts to enqueue `msg` without blocking.
    ///
    /// If the queue is full and `waiter` is `Some`, registers the waiter while
    /// holding the channel lock so no wakeup can be lost before the caller parks.
    pub fn try_send(
        &self,
        msg: Vec<u8>,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<(), (ChannelError, Vec<u8>)> {
        let wake_targets: Vec<(DomainId, WakeFn)> = {
            let mut inner = self.inner.lock().unwrap();
            if inner.open_receivers == 0 {
                return Err((ChannelError::Closed, msg));
            }
            if msg.len() > inner.max_bytes {
                return Err((ChannelError::MessageTooLarge, msg));
            }
            if inner.queue.len() >= inner.max_messages
                || inner.queued_bytes + msg.len() > inner.max_bytes
            {
                if let Some((dom, wake)) = waiter {
                    if let Some(existing) =
                        inner.waiting_senders.iter_mut().find(|(id, _)| *id == dom)
                    {
                        existing.1 = wake;
                    } else {
                        inner.waiting_senders.push_back((dom, wake));
                    }
                }
                return Err((ChannelError::Full, msg));
            }
            inner.queued_bytes += msg.len();
            inner.queue.push_back(msg);
            // Wake all waiting receivers so a running/short-buffer waiter never
            // starves a sibling receiver sharing the channel.
            inner.waiting_receivers.drain(..).collect()
        };
        for (dom, wake) in wake_targets {
            wake(dom);
        }
        Ok(())
    }

    /// Attempts to dequeue one message without blocking.
    ///
    /// If the queue is empty and `waiter` is `Some`, registers the waiter under
    /// the channel lock so no wakeup can be lost before the caller parks.
    pub fn try_recv(&self, waiter: Option<(DomainId, WakeFn)>) -> Result<Vec<u8>, ChannelError> {
        self.try_recv_bounded(usize::MAX, waiter)
    }

    /// Attempts to dequeue one message whose byte length fits in `max_len`.
    ///
    /// If the head message exceeds `max_len`, leaves it untouched at the front
    /// of the queue and returns `Err(ChannelError::BufferTooSmall(actual_len))`
    /// without waking senders or registering `waiter`.
    pub fn try_recv_bounded(
        &self,
        max_len: usize,
        waiter: Option<(DomainId, WakeFn)>,
    ) -> Result<Vec<u8>, ChannelError> {
        let (msg, wake_targets) = {
            let mut inner = self.inner.lock().unwrap();
            if let Some(front) = inner.queue.front() {
                if front.len() > max_len {
                    (Err(ChannelError::BufferTooSmall(front.len())), Vec::new())
                } else {
                    let msg = inner.queue.pop_front().expect("checked front");
                    inner.queued_bytes -= msg.len();
                    // Wake all waiting senders so freeing a large message unblocks
                    // multiple smaller blocked senders and prevents head-of-line deadlock.
                    let wakes: Vec<_> = inner.waiting_senders.drain(..).collect();
                    (Ok(msg), wakes)
                }
            } else if inner.open_senders == 0 {
                (Err(ChannelError::Closed), Vec::new())
            } else {
                if let Some((dom, wake)) = waiter {
                    if let Some(existing) = inner
                        .waiting_receivers
                        .iter_mut()
                        .find(|(id, _)| *id == dom)
                    {
                        existing.1 = wake;
                    } else {
                        inner.waiting_receivers.push_back((dom, wake));
                    }
                }
                (Err(ChannelError::Empty), Vec::new())
            }
        };
        for (dom, wake) in wake_targets {
            wake(dom);
        }
        msg
    }

    /// Removes any waiting sender or receiver entries belonging to `dom_id`.
    pub fn remove_waiter(&self, dom_id: DomainId) {
        let mut inner = self.inner.lock().unwrap();
        inner.waiting_senders.retain(|(id, _)| *id != dom_id);
        inner.waiting_receivers.retain(|(id, _)| *id != dom_id);
    }

    fn clone_endpoint_counts(&self, rights: Rights) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if rights.contains(Rights::SEND) && inner.open_senders == 0 {
            return false;
        }
        if rights.contains(Rights::RECV) && inner.open_receivers == 0 {
            return false;
        }
        if rights.contains(Rights::SEND) {
            inner.open_senders += 1;
        }
        if rights.contains(Rights::RECV) {
            inner.open_receivers += 1;
        }
        true
    }

    fn close_sender(&self) {
        let wakes: Vec<(DomainId, WakeFn)> = {
            let mut inner = self.inner.lock().unwrap();
            inner.open_senders = inner.open_senders.saturating_sub(1);
            if inner.open_senders == 0 {
                inner.waiting_receivers.drain(..).collect()
            } else {
                Vec::new()
            }
        };
        for (dom, wake) in wakes {
            wake(dom);
        }
    }

    fn close_receiver(&self) {
        let wakes: Vec<(DomainId, WakeFn)> = {
            let mut inner = self.inner.lock().unwrap();
            inner.open_receivers = inner.open_receivers.saturating_sub(1);
            if inner.open_receivers == 0 {
                inner.waiting_senders.drain(..).collect()
            } else {
                Vec::new()
            }
        };
        for (dom, wake) in wakes {
            wake(dom);
        }
    }
}

/// Transport backing a capability-addressed IPC channel behind `sho.ring_enter`.
#[derive(Clone)]
pub enum ChannelTransport {
    InProcess(Arc<InProcessChannel>),
}

/// Directional endpoint for a bounded IPC channel.
pub struct ChannelEndpoint {
    transport: ChannelTransport,
    rights: Rights,
    closed: bool,
}

impl ChannelEndpoint {
    /// Creates a connected `(sender, receiver)` pair with bounded capacity.
    pub fn pair(max_messages: usize, max_bytes: usize) -> (Self, Self) {
        let ch = InProcessChannel::new(max_messages, max_bytes);
        let tx = Self {
            transport: ChannelTransport::InProcess(Arc::clone(&ch)),
            rights: Rights::SEND,
            closed: false,
        };
        let rx = Self {
            transport: ChannelTransport::InProcess(ch),
            rights: Rights::RECV,
            closed: false,
        };
        (tx, rx)
    }

    #[inline]
    pub const fn rights(&self) -> Rights {
        self.rights
    }

    #[inline]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    #[inline]
    pub fn transport(&self) -> &ChannelTransport {
        &self.transport
    }

    /// Clones this endpoint (incrementing the underlying open sender/receiver
    /// reference count) if it has not been closed yet.
    pub fn try_clone(&self) -> Option<Self> {
        if self.closed {
            return None;
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => {
                if !ch.clone_endpoint_counts(self.rights) {
                    return None;
                }
            }
        }
        Some(Self {
            transport: self.transport.clone(),
            rights: self.rights,
            closed: false,
        })
    }

    /// Sends a message directly from host code (non-blocking).
    pub fn send_host(&self, msg: Vec<u8>) -> Result<(), ChannelError> {
        if self.closed || !self.rights.contains(Rights::SEND) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => ch.try_send(msg, None).map_err(|(e, _)| e),
        }
    }

    /// Sends a message from host code, blocking until queue space is available
    /// or the peer closes.
    pub fn send_blocking(&self, mut msg: Vec<u8>) -> Result<(), ChannelError> {
        if self.closed || !self.rights.contains(Rights::SEND) {
            return Err(ChannelError::Closed);
        }
        let ChannelTransport::InProcess(ch) = &self.transport;
        let waiter_id = alloc_host_waiter_id();
        let notify = Arc::new((Mutex::new(false), Condvar::new()));
        let notify_wake = Arc::clone(&notify);
        let wake: WakeFn = Arc::new(move |_| {
            let (lock, cv) = &*notify_wake;
            *lock.lock().unwrap() = true;
            cv.notify_one();
        });
        loop {
            *notify.0.lock().unwrap() = false;
            match ch.try_send(msg, Some((waiter_id, Arc::clone(&wake)))) {
                Ok(()) => return Ok(()),
                Err((ChannelError::Full, returned)) => {
                    msg = returned;
                    let (lock, cv) = &*notify;
                    let mut ready = lock.lock().unwrap();
                    while !*ready {
                        ready = cv.wait(ready).unwrap();
                    }
                }
                Err((err, _)) => return Err(err),
            }
        }
    }

    /// Receives a message directly from host code (non-blocking).
    pub fn recv_host(&self) -> Result<Vec<u8>, ChannelError> {
        if self.closed || !self.rights.contains(Rights::RECV) {
            return Err(ChannelError::Closed);
        }
        match &self.transport {
            ChannelTransport::InProcess(ch) => ch.try_recv(None),
        }
    }

    /// Receives a message from host code, blocking until a message arrives or
    /// all senders close.
    pub fn recv_blocking(&self) -> Result<Vec<u8>, ChannelError> {
        if self.closed || !self.rights.contains(Rights::RECV) {
            return Err(ChannelError::Closed);
        }
        let ChannelTransport::InProcess(ch) = &self.transport;
        let waiter_id = alloc_host_waiter_id();
        let notify = Arc::new((Mutex::new(false), Condvar::new()));
        let notify_wake = Arc::clone(&notify);
        let wake: WakeFn = Arc::new(move |_| {
            let (lock, cv) = &*notify_wake;
            *lock.lock().unwrap() = true;
            cv.notify_one();
        });
        loop {
            *notify.0.lock().unwrap() = false;
            match ch.try_recv(Some((waiter_id, Arc::clone(&wake)))) {
                Ok(msg) => return Ok(msg),
                Err(ChannelError::Empty) => {
                    let (lock, cv) = &*notify;
                    let mut ready = lock.lock().unwrap();
                    while !*ready {
                        ready = cv.wait(ready).unwrap();
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Explicitly closes this endpoint, waking any peer blocked on the channel.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        match &self.transport {
            ChannelTransport::InProcess(ch) => {
                if self.rights.contains(Rights::SEND) {
                    ch.close_sender();
                }
                if self.rights.contains(Rights::RECV) {
                    ch.close_receiver();
                }
            }
        }
    }
}

impl Drop for ChannelEndpoint {
    fn drop(&mut self) {
        self.close();
    }
}

struct CapSlot {
    generation: u16,
    retired: bool,
    rights: Rights,
    endpoint: Option<ChannelEndpoint>,
}

/// Per-domain capability table mapping [`CapHandle`]s to bounded IPC endpoints.
#[derive(Default)]
pub struct CapTable {
    slots: Vec<CapSlot>,
    /// O(1) free-list of vacated, non-retired slot indices ready for reuse.
    free_slots: Vec<u16>,
    allow_log: bool,
    allow_code_load: bool,
}

impl CapTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Grants or revokes permission for the domain to emit `OP_LOG` via `sho.ring_enter`.
    pub fn set_allow_log(&mut self, allow: bool) {
        self.allow_log = allow;
    }

    #[inline]
    pub fn allows_log(&self) -> bool {
        self.allow_log
    }

    /// Grants or revokes permission for the domain to dynamically compile,
    /// instantiate, and unload WebAssembly modules via `sho.ring_enter`.
    pub fn set_allow_code_load(&mut self, allow: bool) {
        self.allow_code_load = allow;
    }

    #[inline]
    pub fn allows_code_load(&self) -> bool {
        self.allow_code_load
    }

    /// Inserts `endpoint` into the table in O(1) amortized time and returns its
    /// unforgeable [`CapHandle`].
    pub fn insert(&mut self, endpoint: ChannelEndpoint) -> Result<CapHandle, CapError> {
        let rights = endpoint.rights();
        while let Some(idx) = self.free_slots.pop() {
            let slot = &mut self.slots[idx as usize];
            if slot.endpoint.is_none() && !slot.retired {
                slot.rights = rights;
                slot.endpoint = Some(endpoint);
                return Ok(CapHandle::from_parts(idx, slot.generation));
            }
        }
        if self.slots.len() >= u16::MAX as usize {
            return Err(CapError::TableFull);
        }
        let idx = self.slots.len() as u16;
        let generation = 1u16;
        self.slots.push(CapSlot {
            generation,
            retired: false,
            rights,
            endpoint: Some(endpoint),
        });
        Ok(CapHandle::from_parts(idx, generation))
    }

    /// Validates `handle` against raw bit layout, slot bounds, generation, and `required` rights.
    pub fn get(&self, handle: CapHandle, required: Rights) -> Result<&ChannelEndpoint, CapError> {
        // Reject handles with bit 31 set or generation 0 so raw handles cannot alias.
        if (handle.raw() & 0x8000_0000) != 0 || handle.generation() == 0 {
            return Err(CapError::InvalidHandle);
        }
        let slot = self
            .slots
            .get(handle.slot())
            .ok_or(CapError::InvalidHandle)?;
        if slot.retired || slot.generation != handle.generation() || slot.endpoint.is_none() {
            return Err(CapError::StaleHandle);
        }
        if !slot.rights.contains(required) {
            return Err(CapError::InsufficientRights);
        }
        Ok(slot.endpoint.as_ref().expect("checked present"))
    }

    /// Revokes `handle`, closing its endpoint and advancing the slot generation
    /// (retiring the slot permanently when its 15-bit generation is exhausted).
    pub fn revoke(&mut self, handle: CapHandle) -> Result<(), CapError> {
        if (handle.raw() & 0x8000_0000) != 0 || handle.generation() == 0 {
            return Err(CapError::InvalidHandle);
        }
        let slot_idx = handle.slot();
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(CapError::InvalidHandle)?;
        if slot.retired || slot.generation != handle.generation() || slot.endpoint.is_none() {
            return Err(CapError::StaleHandle);
        }
        slot.endpoint = None;
        slot.rights = Rights::NONE;
        if slot.generation >= 0x7fff {
            slot.retired = true;
        } else {
            slot.generation += 1;
            self.free_slots.push(slot_idx as u16);
        }
        Ok(())
    }

    /// Closes all owned endpoints (invoked on domain exit or trap).
    pub fn close_all(&mut self) {
        self.free_slots.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.retired {
                continue;
            }
            if let Some(mut ep) = slot.endpoint.take() {
                ep.close();
                slot.rights = Rights::NONE;
                if slot.generation >= 0x7fff {
                    slot.retired = true;
                    continue;
                }
                slot.generation += 1;
            }
            self.free_slots.push(idx as u16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_table_enforces_rights_and_stale_generation_revocation() {
        let (tx, rx) = ChannelEndpoint::pair(4, 1024);
        let mut table = CapTable::new();
        let h_tx = table.insert(tx).unwrap();
        let h_rx = table.insert(rx).unwrap();

        assert!(table.get(h_tx, Rights::SEND).is_ok());
        assert_eq!(
            table.get(h_tx, Rights::RECV).err(),
            Some(CapError::InsufficientRights)
        );
        assert!(table.get(h_rx, Rights::RECV).is_ok());

        table.revoke(h_tx).unwrap();
        assert_eq!(
            table.get(h_tx, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );

        // Reusing the vacated slot must yield a new generation so old handle stays invalid.
        let (tx2, _rx2) = ChannelEndpoint::pair(4, 1024);
        let h_tx2 = table.insert(tx2).unwrap();
        assert_eq!(h_tx2.slot(), h_tx.slot());
        assert_ne!(h_tx2.generation(), h_tx.generation());
        assert_eq!(
            table.get(h_tx, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
        assert!(table.get(h_tx2, Rights::SEND).is_ok());
    }

    #[test]
    fn channel_backpressure_and_peer_close_semantics() {
        let (mut tx, rx) = ChannelEndpoint::pair(2, 16);
        tx.send_host(b"hello".to_vec()).unwrap();
        tx.send_host(b"world".to_vec()).unwrap();
        // Queue full (2 messages max).
        assert_eq!(tx.send_host(b"!".to_vec()), Err(ChannelError::Full));
        assert_eq!(rx.recv_host().unwrap(), b"hello");
        // Oversized single message rejected.
        assert_eq!(
            tx.send_host(vec![0u8; 32]),
            Err(ChannelError::MessageTooLarge)
        );
        tx.close();
        assert_eq!(rx.recv_host().unwrap(), b"world");
        assert_eq!(rx.recv_host(), Err(ChannelError::Closed));
    }

    #[test]
    fn cap_table_rejects_bit31_and_retires_exhausted_generation_without_aliasing() {
        let mut table = CapTable::new();
        let (tx0, _rx0) = ChannelEndpoint::pair(1, 16);
        let original = table.insert(tx0).unwrap();

        // Bit 31 set on a valid handle must be rejected as InvalidHandle.
        let forged_bit31 = CapHandle::from_raw(original.raw() | 0x8000_0000);
        assert_eq!(
            table.get(forged_bit31, Rights::SEND).err(),
            Some(CapError::InvalidHandle)
        );
        assert_eq!(table.revoke(forged_bit31), Err(CapError::InvalidHandle));
        // Generation 0 must also be rejected.
        assert_eq!(
            table.get(CapHandle::from_raw(0), Rights::SEND).err(),
            Some(CapError::InvalidHandle)
        );

        // Exhaust all 32,767 generations on slot 0.
        table.revoke(original).unwrap();
        for _ in 2..=0x7fffu16 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            let h = table.insert(tx).unwrap();
            assert_eq!(h.slot(), 0);
            table.revoke(h).unwrap();
        }
        // Slot 0 is now permanently retired; next insert must allocate slot 1,
        // and the original handle must NEVER alias again.
        let (tx_after, _rx_after) = ChannelEndpoint::pair(1, 16);
        let next = table.insert(tx_after).unwrap();
        assert_eq!(next.slot(), 1);
        assert_eq!(
            table.get(original, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
    }

    #[test]
    fn try_recv_bounded_preserves_message_on_short_buffer() {
        let (mut tx, rx) = ChannelEndpoint::pair(2, 64);
        tx.send_host(b"0123456789".to_vec()).unwrap();
        tx.close();
        let ChannelTransport::InProcess(ch) = rx.transport();
        assert_eq!(
            ch.try_recv_bounded(4, None),
            Err(ChannelError::BufferTooSmall(10))
        );
        // Message must remain queued even though sender already closed.
        assert_eq!(ch.try_recv_bounded(10, None).unwrap(), b"0123456789");
        assert_eq!(ch.try_recv_bounded(10, None), Err(ChannelError::Closed));
    }

    #[test]
    fn cap_table_free_list_reuses_slots_across_revoke_and_close_all() {
        let mut table = CapTable::new();
        let mut handles = Vec::new();
        for _ in 0..8 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            handles.push(table.insert(tx).unwrap());
        }
        table.revoke(handles[3]).unwrap();
        table.revoke(handles[5]).unwrap();
        let (tx_a, _rx_a) = ChannelEndpoint::pair(1, 16);
        let (tx_b, _rx_b) = ChannelEndpoint::pair(1, 16);
        let h_a = table.insert(tx_a).unwrap();
        let h_b = table.insert(tx_b).unwrap();
        assert_eq!(h_a.slot(), 5);
        assert_eq!(h_b.slot(), 3);
        assert_eq!(table.slots.len(), 8);

        table.close_all();
        assert_eq!(
            table.get(h_a, Rights::SEND).err(),
            Some(CapError::StaleHandle)
        );
        // After close_all, all 8 non-retired slots are immediately reusable without growing `slots`.
        for _ in 0..8 {
            let (tx, _rx) = ChannelEndpoint::pair(1, 16);
            let h = table.insert(tx).unwrap();
            assert!(h.slot() < 8);
            assert!(table.get(h, Rights::SEND).is_ok());
        }
        assert_eq!(table.slots.len(), 8);

        // Repeated close_all on already-empty slots must not burn generations or prematurely retire.
        let mut t2 = CapTable::new();
        let (tx, _rx) = ChannelEndpoint::pair(1, 16);
        let h = t2.insert(tx).unwrap();
        t2.revoke(h).unwrap();
        let gen_after_revoke = t2.slots[0].generation;
        for _ in 0..5 {
            t2.close_all();
        }
        assert_eq!(t2.slots[0].generation, gen_after_revoke);
        assert!(!t2.slots[0].retired);

        // Vacated slot at final generation 0x7fff must remain usable once after close_all.
        t2.slots[0].generation = 0x7fff;
        t2.close_all();
        assert!(!t2.slots[0].retired);
        let (tx_final, _rx_final) = ChannelEndpoint::pair(1, 16);
        let h_final = t2.insert(tx_final).unwrap();
        assert_eq!(h_final.slot(), 0);
        assert_eq!(h_final.generation(), 0x7fff);
        t2.close_all();
        assert!(t2.slots[0].retired);
    }

    #[test]
    fn byte_bounded_multiple_blocked_senders_all_wake_on_large_dequeue() {
        let (tx, rx) = ChannelEndpoint::pair(4, 100);
        tx.send_host(vec![0u8; 100]).unwrap();

        let tx1 = tx.try_clone().unwrap();
        let tx2 = tx.try_clone().unwrap();
        let h1 = std::thread::spawn(move || tx1.send_blocking(vec![1u8; 10]).unwrap());
        let h2 = std::thread::spawn(move || tx2.send_blocking(vec![2u8; 10]).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(5));

        // Single dequeue frees 100 bytes; BOTH blocked 10-byte senders must wake and finish.
        assert_eq!(rx.recv_host().unwrap().len(), 100);
        h1.join().unwrap();
        h2.join().unwrap();
        let m1 = rx.recv_host().unwrap();
        let m2 = rx.recv_host().unwrap();
        assert_eq!(m1.len() + m2.len(), 20);
    }
}
