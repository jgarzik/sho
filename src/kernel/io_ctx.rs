use super::*;

// ---------------------------------------------------------------------------
// Persistent per-domain guest ring state
// ---------------------------------------------------------------------------

pub(super) enum PendingGuestSqe {
    IpcSend {
        user_data: u64,
        handle: CapHandle,
        channel: Arc<InProcessChannel>,
        payload: Vec<u8>,
    },
    IpcRecv {
        user_data: u64,
        handle: CapHandle,
        channel: Arc<InProcessChannel>,
        ptr: u32,
        cap: u32,
    },
    Timeout {
        user_data: u64,
        deadline: Instant,
        armed_in_kernel: bool,
    },
    AsyncIo {
        user_data: u64,
        io_id: u64,
        owner_worker: usize,
        target_handle: Option<CapHandle>,
        cancelled: Arc<AtomicBool>,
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

/// Completed kernel-side async I/O result waiting for guest memory copy inside `ring_enter`.
pub(super) enum CompletedIo {
    /// Ready CQE requiring no guest memory writes.
    Cqe(GuestCqe),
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
                PendingGuestSqe::IpcSend { channel, .. }
                | PendingGuestSqe::IpcRecv { channel, .. } => {
                    channel.remove_waiter(dom_id);
                }
                PendingGuestSqe::Timeout { .. } => {}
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
    },
    Read {
        _fd: Arc<TrackedFd>,
        buf: Box<[u8]>,
        dst_ptr: u32,
    },
    Write {
        _fd: Arc<TrackedFd>,
        _buf: Box<[u8]>,
    },
    Statx {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _path: CString,
        statx: Box<libc::statx>,
        dst_ptr: u32,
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
    Close {
        raw_fd: RawFd,
        _fd_guard: FdQuotaGuard,
    },
    Socket {
        domain: i32,
        sock_type: i32,
        rights: Rights,
    },
    Accept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
        addr: Box<libc::sockaddr_storage>,
        addr_len: Box<libc::socklen_t>,
        dst_addr_ptr: u32,
        dst_addr_cap: u32,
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
        _buf: Box<[u8]>,
    },
    Recv {
        _fd: Arc<TrackedFd>,
        buf: Box<[u8]>,
        dst_ptr: u32,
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
}

pub(super) struct InFlightIo {
    pub(super) domain_slot: Weak<DomainSlot>,
    pub(super) ring_state: Arc<Mutex<DomainRingState>>,
    pub(super) caps: Arc<Mutex<CapTable>>,
    pub(super) user_data: u64,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) buf_guard: Option<IoBufQuotaGuard>,
    pub(super) resources: IoOpResources,
}

/// Worker-thread-exclusive `io_uring` submission and completion context.
///
/// Always lives on the owning worker OS thread stack inside `worker_loop`,
/// upholding `IORING_SETUP_SINGLE_ISSUER`.
pub(super) struct WorkerIoCtx {
    pub(super) worker_id: usize,
    pub(super) ring: IoUring,
    pub(super) in_flight: HashMap<u64, InFlightIo>,
}

impl WorkerIoCtx {
    pub(super) fn new(worker_id: usize, ring: IoUring) -> Self {
        Self {
            worker_id,
            ring,
            in_flight: HashMap::new(),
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
            if self.in_flight.contains_key(&io_id) {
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

    pub(super) fn submit_and_poll(&mut self, shared: &KernelShared) {
        let _ = self.ring.submit();
        let _ = self.ring.flush_deferred();
        self.drain_cqes(shared);
    }

    pub(super) fn drain_cqes(&mut self, shared: &KernelShared) {
        let mut cqes = Vec::new();
        self.ring.drain_cqes(|cqe| cqes.push(cqe));
        for cqe in cqes {
            self.handle_cqe(shared, cqe);
        }
    }

    pub(super) fn handle_cqe(&mut self, shared: &KernelShared, cqe: IoUringCqe) {
        if (cqe.user_data & WORKER_IO_TAG_MASK) != WORKER_IO_TAG_BASE {
            return;
        }
        let io_id = cqe.user_data;
        let more = (cqe.flags & IORING_CQE_F_MORE) != 0;

        // Multishot accept with `IORING_CQE_F_MORE` keeps the entry in `in_flight`
        // and keeps the pending SQE armed in `ring_state.pending`.
        if more {
            let Some(entry) = self.in_flight.get(&io_id) else {
                return;
            };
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
                if rs.completed_io.len().saturating_add(rs.ready_cqes.len()) >= MAX_READY_GUEST_CQES
                {
                    entry.cancelled.store(true, Ordering::SeqCst);
                    if let Some(pos) = rs.pending.iter().position(
                        |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                    ) {
                        rs.pending.remove(pos);
                    }
                    // Deliver a terminal RING_ELIMIT CQE so the guest always observes
                    // that the multishot listener terminated instead of hanging silently.
                    rs.completed_io.push_back(CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_ELIMIT,
                        aux: 0,
                    }));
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
                let wake_slot = if should_wake {
                    entry.domain_slot.upgrade()
                } else {
                    None
                };
                self.cancel_in_flight(shared, io_id);
                if let Some(slot) = wake_slot {
                    shared.wake_domain(&slot);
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
                        CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: RING_MORE,
                            aux: h.raw(),
                        }),
                        Some(h),
                        false,
                    ),
                    Err(e) => (
                        // Terminate the multishot accept on fd-limit error so every
                        // negative CQE status on `OP_NET_ACCEPT` is strictly terminal.
                        CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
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
                        if let Some(pos) = rs.pending.iter().position(
                            |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                        ) {
                            rs.pending.remove(pos);
                        }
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
            let wake_slot = entry.domain_slot.upgrade();
            if terminate_multishot {
                self.cancel_in_flight(shared, io_id);
            }
            if let Some(slot) = wake_slot {
                shared.wake_domain(&slot);
            }
            return;
        }

        let Some(entry) = self.in_flight.remove(&io_id) else {
            return;
        };
        if entry.cancelled.load(Ordering::SeqCst) {
            // Drop any newly-created fd cleanly if OPENAT2/SOCKET/ACCEPT raced with cancellation,
            // and reclaim raw_fd if IORING_OP_CLOSE was cancelled before closing it.
            match entry.resources {
                IoOpResources::OpenAt2 { .. }
                | IoOpResources::Socket { .. }
                | IoOpResources::Accept { .. }
                | IoOpResources::MultishotAccept { .. }
                    if cqe.res >= 0 =>
                {
                    // SAFETY: Kernel returned a fresh valid fd; close it immediately.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                IoOpResources::Close { raw_fd, .. } if cqe.res == -libc::ECANCELED => {
                    // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                    let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                }
                _ => {}
            }
            return;
        }
        let mut created_handle: Option<CapHandle> = None;
        let completed = match entry.resources {
            IoOpResources::OpenAt2 {
                child_rights,
                is_dir,
                ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: `IORING_OP_OPENAT2` succeeded and returned a fresh fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let mut table = lock_unpoisoned(&entry.caps);
                    let res = if is_dir {
                        table.insert_dir_fd(owned, child_rights)
                    } else {
                        table.insert_file_fd(owned, child_rights)
                    };
                    match res {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::Read { buf, dst_ptr, .. } | IoOpResources::Recv { buf, dst_ptr, .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let n = cqe.res as usize;
                    let mut data = Vec::from(buf);
                    data.truncate(n);
                    CompletedIo::CopyBytes {
                        user_data: entry.user_data,
                        dst_ptr,
                        data,
                        status: cqe.res,
                        aux: cqe.res as u32,
                        _buf_guard: entry.buf_guard,
                    }
                }
            }
            IoOpResources::Write { .. }
            | IoOpResources::Send { .. }
            | IoOpResources::SendMsg { .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: cqe.res,
                        aux: cqe.res as u32,
                    })
                }
            }
            IoOpResources::Statx { statx, dst_ptr, .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let encoded = encode_statx_record(&statx);
                    CompletedIo::CopyBytes {
                        user_data: entry.user_data,
                        dst_ptr,
                        data: encoded.to_vec(),
                        status: RING_OK,
                        aux: FS_STAT_RECORD_SIZE as u32,
                        _buf_guard: None,
                    }
                }
            }
            IoOpResources::Socket {
                domain,
                sock_type,
                rights,
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: `IORING_OP_SOCKET` succeeded and returned a fresh socket fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    match entry
                        .caps
                        .lock()
                        .unwrap()
                        .insert_socket_fd(owned, domain, sock_type, rights)
                    {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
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
                ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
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
                        Ok(h) => {
                            created_handle = Some(h);
                            if dst_addr_cap > 0 {
                                let mut wire = encode_sockaddr_wire(&addr, *addr_len);
                                wire.truncate(dst_addr_cap as usize);
                                CompletedIo::CopyBytes {
                                    user_data: entry.user_data,
                                    dst_ptr: dst_addr_ptr,
                                    data: wire,
                                    status: RING_OK,
                                    aux: h.raw(),
                                    _buf_guard: None,
                                }
                            } else {
                                CompletedIo::Cqe(GuestCqe {
                                    user_data: entry.user_data,
                                    status: RING_OK,
                                    aux: h.raw(),
                                })
                            }
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::MultishotAccept {
                domain, sock_type, ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: Final CQE of multishot accept returned a valid client fd.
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
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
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
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let n = cqe.res as usize;
                    let mut data = Vec::from(buf);
                    data.truncate(n);
                    let mut wire = encode_sockaddr_wire(&addr, msg.msg_namelen);
                    wire.truncate(dst_addr_cap as usize);
                    let wire_len = wire.len() as u32;
                    CompletedIo::CopyTwo {
                        user_data: entry.user_data,
                        first_ptr: dst_addr_ptr,
                        first: wire,
                        second_ptr: dst_data_ptr,
                        second: data,
                        status: cqe.res,
                        aux: wire_len,
                        _buf_guard: entry.buf_guard,
                    }
                }
            }
            IoOpResources::ProcWait { pidfd, reaped } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    match reap_pidfd_nonblocking(pidfd.as_raw_fd()) {
                        Ok(Some(wait_status)) => {
                            reaped.store(true, Ordering::SeqCst);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: wait_status as u32,
                            })
                        }
                        Ok(None) => {
                            CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, libc::EAGAIN))
                        }
                        Err(errno) => CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, errno)),
                    }
                }
            }
            IoOpResources::Close { raw_fd, .. } => {
                if cqe.res == -libc::ECANCELED {
                    // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                    let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, libc::ECANCELED))
                } else if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_OK,
                        aux: 0,
                    })
                }
            }
            IoOpResources::MkdirAt { .. }
            | IoOpResources::RenameAt { .. }
            | IoOpResources::UnlinkAt { .. }
            | IoOpResources::Fsync { .. }
            | IoOpResources::Connect { .. }
            | IoOpResources::Shutdown { .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_OK,
                        aux: 0,
                    })
                }
            }
        };

        let raced_cancel = {
            let mut rs = lock_unpoisoned(&entry.ring_state);
            if entry.cancelled.load(Ordering::SeqCst) {
                true
            } else {
                if let Some(pos) = rs.pending.iter().position(
                    |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                ) {
                    rs.pending.remove(pos);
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
        if let Some(slot) = entry.domain_slot.upgrade() {
            shared.wake_domain(&slot);
        }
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
            std::mem::forget(std::mem::take(&mut self.in_flight));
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

#[derive(Clone, Copy)]
pub(super) enum BlockingPoolKind {
    Fs,
    Dns,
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
