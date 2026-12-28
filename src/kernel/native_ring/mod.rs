//! Native 64-bit single-issuer `io_uring` + [`CapTable`] ring driver for
//! in-process native runtimes (`shojs`) reusing `shoken`'s OS/capability engine
//! with zero WASM linear memory copies, zero fiber switching, and direct
//! in-process [`crate::ServiceHandler`] calls.

mod fs;
mod net_proc;

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::{
    GuestCqe, LogSink, OP_CANCEL, OP_CLOCK_NOW, OP_DNS_RESOLVE, OP_FS_CHMOD, OP_FS_FSYNC,
    OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME,
    OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE, OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE,
    OP_IO_CLOSE, OP_IO_POLL, OP_IPC_CALL, OP_IPC_RECV, OP_IPC_SEND, OP_LOG, OP_NET_ACCEPT,
    OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN,
    OP_NET_SOCKET, OP_NET_SOCKOPT, OP_PROC_INFO, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT,
    OP_RANDOM_BYTES, OP_TIMEOUT, RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT,
    RING_EINVAL, RING_ELIMIT, RING_EPERM, RING_MORE, RING_OK,
};
use crate::io::{encode_sockaddr_wire, reap_pidfd_nonblocking};
use crate::ipc::{
    CapHandle, CapTable, ChannelError, ChannelTransport, DomainId, FdQuotaGuard, Rights, TrackedFd,
    WakeFn, alloc_host_waiter_id, lock_unpoisoned,
};
use crate::uring::{
    IORING_CQE_F_MORE, IoUring, IoUringCqe, IoUringFd, KernelTimespec, send_msg_ring_wakeup,
};

pub(super) const NATIVE_WAKE_TAG: u64 = u64::MAX;
pub(super) const NATIVE_CANCEL_TAG: u64 = u64::MAX - 1;

/// Thread-safe cancellation handle for waking and stopping a blocked
/// [`NativeRing`] from another thread (e.g., `worker.terminate()`).
#[derive(Clone)]
pub struct NativeRingCancelHandle {
    ring_fd: Arc<IoUringFd>,
    cancelled: Arc<AtomicBool>,
}

impl NativeRingCancelHandle {
    /// Signals cancellation and wakes the target ring via `IORING_OP_MSG_RING`.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let _ = send_msg_ring_wakeup(self.ring_fd.as_raw_fd(), 0, NATIVE_WAKE_TAG);
    }

    /// Returns `true` once [`Self::cancel`] has been invoked.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Returns the shared cancellation flag checked by JS runtimes.
    #[inline]
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

/// 64-bit native-pointer submission queue entry for [`NativeRing`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeSqe {
    pub opcode: u16,
    pub flags: u16,
    pub handle: u32,
    pub ptr: usize,
    pub len: u32,
    pub arg: u64,
    pub user_data: u64,
}

pub(super) enum NativePendingIoKind {
    Read {
        _fd: Arc<TrackedFd>,
    },
    Write {
        _fd: Arc<TrackedFd>,
    },
    Recv {
        _fd: Arc<TrackedFd>,
    },
    Send {
        _fd: Arc<TrackedFd>,
    },
    RecvMsg {
        _fd: Arc<TrackedFd>,
        addr: Box<libc::sockaddr_storage>,
        buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        msg: Box<libc::msghdr>,
        dst_addr_ptr: usize,
        dst_addr_cap: usize,
        dst_data_ptr: usize,
    },
    SendMsg {
        _fd: Arc<TrackedFd>,
        _unix_parent: Option<OwnedFd>,
        _addr: Box<libc::sockaddr_storage>,
        _buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        _msg: Box<libc::msghdr>,
    },
    Accept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
        addr: Box<libc::sockaddr_storage>,
        addr_len: Box<libc::socklen_t>,
        dst_addr_ptr: usize,
        dst_addr_cap: usize,
        fd_guard: Option<FdQuotaGuard>,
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
    Shutdown {
        _fd: Arc<TrackedFd>,
    },
    Poll {
        _fd: Arc<TrackedFd>,
    },
    ProcWait {
        proc_handle: CapHandle,
        fd: Arc<TrackedFd>,
        reaped: Arc<AtomicBool>,
    },
    Timeout {
        _ts: Box<KernelTimespec>,
    },
    Fsync {
        _fd: Arc<TrackedFd>,
    },
    Close {
        _fd_guard: FdQuotaGuard,
    },
    OsChannelWake {
        channel: Arc<crate::os_ipc::OsProcessChannel>,
        is_send: bool,
        is_liveness: bool,
    },
}

pub(super) struct NativePendingIo {
    pub(super) user_data: u64,
    pub(super) target_handle: Option<CapHandle>,
    pub(super) uses_caller_dma: bool,
    pub(super) is_net_send: bool,
    pub(super) is_net_recv: bool,
    pub(super) cancelled: bool,
    pub(super) kind: NativePendingIoKind,
}

pub(super) enum NativePendingIpc {
    Send {
        user_data: u64,
        channel: ChannelTransport,
        payload: Vec<u8>,
    },
    Recv {
        user_data: u64,
        channel: ChannelTransport,
        dst_ptr: usize,
        cap: usize,
    },
}

pub(super) struct NativeBlockingDone {
    pub(super) user_data: u64,
    pub(super) dst_ptr: usize,
    pub(super) data: Vec<u8>,
    pub(super) status: i32,
    pub(super) aux: u32,
}

/// Dedicated single-issuer Linux 6.6+ `io_uring` + [`CapTable`] ring for native
/// x86-64 hosts (`shojs`).
pub struct NativeRing {
    pub(super) ring: IoUring,
    pub(super) caps: Arc<Mutex<CapTable>>,
    pub(super) waiter_id: DomainId,
    pub(super) wake_fn: WakeFn,
    pub(super) log_sink: Option<LogSink>,
    pub(super) cancelled: Arc<AtomicBool>,
    next_io_id: u64,
    pub(super) pending_io: HashMap<u64, NativePendingIo>,
    pub(super) pending_ipc: Vec<NativePendingIpc>,
    pub(super) blocking_done: Arc<Mutex<VecDeque<NativeBlockingDone>>>,
    pub(super) blocking_in_flight: usize,
    pub(super) cancelled_blocking: HashSet<u64>,
    pub(super) ready: VecDeque<GuestCqe>,
    pub(super) inflight_net_sends: usize,
    pub(super) inflight_net_recvs: usize,
}

impl NativeRing {
    /// Creates a new dedicated single-issuer `io_uring` ring bound to `caps`.
    pub fn new(caps: CapTable, log_sink: Option<LogSink>) -> io::Result<Self> {
        Self::new_with_cancel(caps, log_sink, Arc::new(AtomicBool::new(false)))
    }

    /// Creates a new dedicated single-issuer `io_uring` ring sharing a
    /// pre-allocated cancellation flag.
    pub fn new_with_cancel(
        caps: CapTable,
        log_sink: Option<LogSink>,
        cancelled: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        let ring = IoUring::new(256)?;
        let fd = ring.fd_handle();
        let wake_fn: WakeFn = Arc::new(move |_| {
            let _ = send_msg_ring_wakeup(fd.as_raw_fd(), 0, NATIVE_WAKE_TAG);
        });
        Ok(Self {
            ring,
            caps: Arc::new(Mutex::new(caps)),
            waiter_id: alloc_host_waiter_id(),
            wake_fn,
            log_sink,
            cancelled,
            next_io_id: 1,
            pending_io: HashMap::new(),
            pending_ipc: Vec::new(),
            blocking_done: Arc::new(Mutex::new(VecDeque::new())),
            blocking_in_flight: 0,
            cancelled_blocking: HashSet::new(),
            ready: VecDeque::new(),
            inflight_net_sends: 0,
            inflight_net_recvs: 0,
        })
    }

    /// Returns a thread-safe handle that can wake and cancel this ring.
    pub fn cancel_handle(&self) -> NativeRingCancelHandle {
        NativeRingCancelHandle {
            ring_fd: self.ring.fd_handle(),
            cancelled: Arc::clone(&self.cancelled),
        }
    }

    /// Returns the shared capability table owned by this ring.
    #[inline]
    pub fn caps(&self) -> &Arc<Mutex<CapTable>> {
        &self.caps
    }

    pub(super) fn alloc_io_id(&mut self) -> u64 {
        loop {
            let id = self.next_io_id;
            self.next_io_id = self.next_io_id.wrapping_add(1);
            if id != 0
                && id != NATIVE_WAKE_TAG
                && id != NATIVE_CANCEL_TAG
                && !self.pending_io.contains_key(&id)
            {
                return id;
            }
        }
    }

    pub(super) fn has_pending_net_send(&self, handle: CapHandle) -> bool {
        self.inflight_net_sends > 0
            && self
                .pending_io
                .values()
                .any(|p| p.is_net_send && p.target_handle == Some(handle))
    }

    pub(super) fn has_pending_net_recv(&self, handle: CapHandle) -> bool {
        self.inflight_net_recvs > 0
            && self
                .pending_io
                .values()
                .any(|p| p.is_net_recv && p.target_handle == Some(handle))
    }

    /// Executes a synchronous request-reply call directly against a registered
    /// [`crate::ServiceHandler`] capability (zero ring/channel overhead).
    pub fn ipc_call(&mut self, handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
        let ep = match lock_unpoisoned(&self.caps).get_service(CapHandle::from_raw(handle)) {
            Ok(ep) => ep,
            Err(e) => return cap_err_to_status(e),
        };
        let mut ep_guard = lock_unpoisoned(&ep);
        if req.len() > ep_guard.max_req_bytes {
            return RING_ELIMIT;
        }
        resp.clear();
        ep_guard.handler.call(req, resp);
        if resp.len() > ep_guard.max_resp_bytes {
            resp.clear();
            return RING_ELIMIT;
        }
        resp.len() as i32
    }

    /// Sends one message on a channel capability, blocking via `io_uring` if full.
    pub fn ipc_send(&mut self, handle: u32, data: &[u8]) -> i32 {
        let sqe = NativeSqe {
            opcode: OP_IPC_SEND,
            handle,
            ptr: data.as_ptr() as usize,
            len: data.len() as u32,
            user_data: 1,
            ..NativeSqe::default()
        };
        let mut cqe = [GuestCqe::default(); 1];
        let n = self.ring_enter(&[sqe], &mut cqe, 1);
        if n == 1 { cqe[0].status } else { RING_ECLOSED }
    }

    /// Receives one message from a channel capability into `buf`, resizing on demand.
    pub fn ipc_recv(&mut self, handle: u32, buf: &mut Vec<u8>) -> i32 {
        const MAX_MSG: usize = 16 * 1024 * 1024;
        if buf.is_empty() {
            buf.resize(4096, 0);
        }
        loop {
            let sqe = NativeSqe {
                opcode: OP_IPC_RECV,
                handle,
                ptr: buf.as_mut_ptr() as usize,
                len: buf.len() as u32,
                user_data: 1,
                ..NativeSqe::default()
            };
            let mut cqe = [GuestCqe::default(); 1];
            let n = self.ring_enter(&[sqe], &mut cqe, 1);
            if n != 1 {
                return RING_ECLOSED;
            }
            if cqe[0].status == RING_EBUFFER_TOO_SMALL {
                let need = cqe[0].aux as usize;
                if need <= buf.len() || need > MAX_MSG {
                    return RING_EBUFFER_TOO_SMALL;
                }
                buf.resize(need, 0);
                continue;
            }
            return cqe[0].status;
        }
    }

    /// Emits a log line through the configured `LogSink` (if logging is allowed).
    pub fn log(&self, msg: &str) {
        if !lock_unpoisoned(&self.caps).allows_log() {
            return;
        }
        if let Some(sink) = &self.log_sink {
            sink(msg);
        }
    }

    /// Fills `dst` with cryptographic entropy via Linux `getrandom(2)`.
    pub fn random_bytes(&self, dst: &mut [u8]) -> i32 {
        if !lock_unpoisoned(&self.caps).allows_random() {
            return RING_EPERM;
        }
        let mut off = 0usize;
        while off < dst.len() {
            // SAFETY: `dst[off..]` is a valid writable slice.
            let rc = unsafe {
                libc::getrandom(
                    dst[off..].as_mut_ptr().cast::<libc::c_void>(),
                    dst.len() - off,
                    0,
                )
            };
            if rc < 0 {
                let errno = crate::io::last_errno();
                if errno == libc::EINTR {
                    continue;
                }
                return os_errno_to_cqe(0, errno).status;
            }
            off += rc as usize;
        }
        RING_OK
    }

    /// Submits `sqes` and reaps up to `cqes.len()` completions, blocking in
    /// Linux `io_uring` until at least `min_complete` CQEs are ready (or no
    /// pending operations remain).
    pub fn ring_enter(
        &mut self,
        sqes: &[NativeSqe],
        cqes: &mut [GuestCqe],
        min_complete: usize,
    ) -> i32 {
        self.drain_blocking_done();
        let sync_single = sqes.len() == 1 && min_complete == 1;
        for sqe in sqes {
            self.dispatch_sqe(sqe, sync_single);
        }

        let target = min_complete.min(cqes.len());
        loop {
            self.drain_blocking_done();
            self.reap_uring_cqes();
            self.poll_pending_ipc();
            self.drain_blocking_done();

            if self.ready.len() >= target || !self.has_any_pending() {
                let _ = self.ring.submit();
                self.reap_uring_cqes();
                break;
            }
            if target == 0 {
                let _ = self.ring.submit();
                self.reap_uring_cqes();
                self.poll_pending_ipc();
                break;
            }
            if self.cancelled.load(Ordering::Acquire) {
                for op in self.pending_ipc.drain(..) {
                    let (ch, ud) = match op {
                        NativePendingIpc::Send {
                            user_data, channel, ..
                        }
                        | NativePendingIpc::Recv {
                            user_data, channel, ..
                        } => (channel, user_data),
                    };
                    ch.remove_waiter(self.waiter_id);
                    self.ready.push_back(GuestCqe::err(ud, RING_ECANCELED));
                }
                // Cancel and reap all in-flight kernel `io_uring` ops (especially
                // caller-DMA reads/writes/sends/recvs) BEFORE returning to the
                // caller so synchronous callers cannot drop DMA buffers while the
                // kernel still references them.
                self.cancel_and_reap_pending_io();
                break;
            }
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINTR) => continue,
                Err(_) => break,
            }
        }

        let count = self.ready.len().min(cqes.len());
        for slot in &mut cqes[..count] {
            *slot = self.ready.pop_front().expect("ready len checked");
        }
        count as i32
    }

    fn has_any_pending(&self) -> bool {
        let has_user_io = self
            .pending_io
            .values()
            .any(|op| !matches!(op.kind, NativePendingIoKind::OsChannelWake { .. }));
        has_user_io || !self.pending_ipc.is_empty() || self.blocking_in_flight > 0
    }

    /// Asynchronously cancels internal `OsChannelWake` `POLL_ADD` entries that
    /// no longer have any matching `pending_ipc` op waiting on them.
    fn prune_unused_os_ipc_polls(&mut self) {
        let mut to_cancel = Vec::new();
        for (&io_id, op) in &mut self.pending_io {
            if op.cancelled {
                continue;
            }
            if let NativePendingIoKind::OsChannelWake {
                channel, is_send, ..
            } = &op.kind
            {
                let still_needed = self.pending_ipc.iter().any(|ipc| match ipc {
                    NativePendingIpc::Send { channel: c, .. } if *is_send => {
                        c.os_channel().is_some_and(|oc| Arc::ptr_eq(oc, channel))
                    }
                    NativePendingIpc::Recv { channel: c, .. } if !*is_send => {
                        c.os_channel().is_some_and(|oc| Arc::ptr_eq(oc, channel))
                    }
                    _ => false,
                });
                if !still_needed {
                    op.cancelled = true;
                    to_cancel.push(io_id);
                }
            }
        }
        for io_id in to_cancel {
            let _ = self.ring.push_async_cancel(io_id, NATIVE_CANCEL_TAG);
        }
    }

    fn dispatch_sqe(&mut self, sqe: &NativeSqe, sync_single: bool) {
        match sqe.opcode {
            OP_FS_OPENAT => self.op_fs_openat(sqe),
            OP_FS_READ => self.op_fs_read(sqe, sync_single),
            OP_FS_WRITE => self.op_fs_write(sqe, sync_single),
            OP_FS_STAT => self.op_fs_stat(sqe),
            OP_FS_READDIR => self.op_fs_readdir(sqe),
            OP_FS_MKDIR => self.op_fs_mkdir(sqe),
            OP_FS_UNLINK => self.op_fs_unlink(sqe),
            OP_FS_RENAME => self.op_fs_rename(sqe),
            OP_FS_CHMOD => self.op_fs_chmod(sqe),
            OP_FS_TRUNCATE => self.op_fs_truncate(sqe),
            OP_FS_FSYNC => self.op_fs_fsync(sqe),
            OP_FS_SYMLINK => self.op_fs_symlink(sqe),
            OP_FS_LINK => self.op_fs_link(sqe),
            OP_FS_READLINK => self.op_fs_readlink(sqe),
            OP_FS_UTIMENS => self.op_fs_utimens(sqe),
            OP_IO_CLOSE => self.op_io_close(sqe, sync_single),
            OP_IO_POLL => self.op_io_poll(sqe),
            OP_NET_SOCKET => self.op_net_socket(sqe),
            OP_NET_BIND => self.op_net_bind(sqe),
            OP_NET_LISTEN => self.op_net_listen(sqe),
            OP_NET_ACCEPT => self.op_net_accept(sqe),
            OP_NET_CONNECT => self.op_net_connect(sqe),
            OP_NET_SEND => self.op_net_send(sqe),
            OP_NET_RECV => self.op_net_recv(sqe),
            OP_NET_SHUTDOWN => self.op_net_shutdown(sqe),
            OP_NET_SOCKOPT => self.op_net_sockopt(sqe),
            OP_DNS_RESOLVE => self.op_dns_resolve(sqe),
            OP_PROC_INFO => self.op_proc_info(sqe),
            OP_PROC_SPAWN => self.op_proc_spawn(sqe),
            OP_PROC_WAIT => self.op_proc_wait(sqe),
            OP_PROC_KILL => self.op_proc_kill(sqe),
            OP_IPC_SEND => self.op_ipc_send(sqe),
            OP_IPC_RECV => self.op_ipc_recv(sqe),
            OP_IPC_CALL => self.op_ipc_call_sqe(sqe),
            OP_TIMEOUT => self.op_timeout(sqe),
            OP_CANCEL => self.op_cancel(sqe),
            OP_CLOCK_NOW => self.op_clock_now(sqe),
            OP_RANDOM_BYTES => self.op_random_bytes(sqe),
            OP_LOG => self.op_log(sqe),
            _ => self
                .ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL)),
        }
    }

    fn op_timeout(&mut self, sqe: &NativeSqe) {
        if sqe.arg == 0 {
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
            return;
        }
        let ts = Box::new(KernelTimespec::from_duration(Duration::from_nanos(sqe.arg)));
        let ts_ptr = &raw const *ts;
        let io_id = self.alloc_io_id();
        // SAFETY: `ts` stays heap-pinned inside `pending_io` until the kernel CQE returns.
        if unsafe { self.ring.push_timeout(ts_ptr, 0, 0, io_id) }.is_err() {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs; `ts` remains pinned.
            if unsafe { self.ring.push_timeout(ts_ptr, 0, 0, io_id) }.is_err() {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: None,
                uses_caller_dma: false,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::Timeout { _ts: ts },
            },
        );
    }

    fn op_cancel(&mut self, sqe: &NativeSqe) {
        let target_ud = sqe.arg;
        if target_ud == 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let mut found = false;

        // 1. Cancel matching pending IPC ops.
        let mut i = 0;
        while i < self.pending_ipc.len() {
            let matches = match &self.pending_ipc[i] {
                NativePendingIpc::Send { user_data, .. }
                | NativePendingIpc::Recv { user_data, .. } => *user_data == target_ud,
            };
            if matches {
                let op = self.pending_ipc.remove(i);
                let ch = match &op {
                    NativePendingIpc::Send { channel, .. }
                    | NativePendingIpc::Recv { channel, .. } => channel,
                };
                ch.remove_waiter(self.waiter_id);
                self.ready
                    .push_back(GuestCqe::err(target_ud, RING_ECANCELED));
                found = true;
            } else {
                i += 1;
            }
        }
        if found {
            self.prune_unused_os_ipc_polls();
        }

        // 2. Cancel matching pending `io_uring` ops.
        let mut to_cancel: Vec<(u64, bool)> = Vec::new();
        for (&io_id, op) in &mut self.pending_io {
            if op.user_data == target_ud && !op.cancelled {
                op.cancelled = true;
                to_cancel.push((io_id, op.uses_caller_dma));
                found = true;
            }
        }
        for (io_id, uses_dma) in to_cancel {
            let _ = self.ring.push_async_cancel(io_id, NATIVE_CANCEL_TAG);
            if !uses_dma {
                self.ready
                    .push_back(GuestCqe::err(target_ud, RING_ECANCELED));
            }
        }

        // 3. Cancel matching blocking ops (e.g. DNS).
        if !found && self.blocking_in_flight > 0 {
            self.cancelled_blocking.insert(target_ud);
            self.ready
                .push_back(GuestCqe::err(target_ud, RING_ECANCELED));
            found = true;
        }

        self.ready
            .push_back(GuestCqe::ok(sqe.user_data, u32::from(found)));
    }

    fn op_ipc_send(&mut self, sqe: &NativeSqe) {
        let Some(slice) = read_native_slice(sqe.ptr, sqe.len as usize) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let ch = {
            let table = lock_unpoisoned(&self.caps);
            let ep = match table.get(CapHandle::from_raw(sqe.handle), Rights::SEND) {
                Ok(ep) => ep,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            ep.transport().clone()
        };
        let payload = slice.to_vec();
        match ch.try_send(payload, Some((self.waiter_id, Arc::clone(&self.wake_fn)))) {
            Ok(()) => self.ready.push_back(GuestCqe::ok(sqe.user_data, 0)),
            Err((ChannelError::Full, mut returned)) => {
                if let Some(os_ch) = ch.os_channel() {
                    os_ch.arm_send_wait();
                    match ch.try_send(returned, None) {
                        Ok(()) => {
                            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
                            return;
                        }
                        Err((ChannelError::Full, ret)) => {
                            returned = ret;
                            self.arm_os_ipc_poll(Arc::clone(os_ch), true);
                        }
                        Err((ChannelError::MessageTooLarge, _)) => {
                            self.ready
                                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                            return;
                        }
                        Err(_) => {
                            self.ready
                                .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
                            return;
                        }
                    }
                }
                self.pending_ipc.push(NativePendingIpc::Send {
                    user_data: sqe.user_data,
                    channel: ch,
                    payload: returned,
                });
            }
            Err((ChannelError::MessageTooLarge, _)) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            }
            Err((
                ChannelError::Closed | ChannelError::Empty | ChannelError::BufferTooSmall(_),
                _,
            )) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
            }
        }
    }

    fn op_ipc_recv(&mut self, sqe: &NativeSqe) {
        let cap = sqe.len as usize;
        if cap > 0 && sqe.ptr == 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        }
        let ch = {
            let table = lock_unpoisoned(&self.caps);
            let ep = match table.get(CapHandle::from_raw(sqe.handle), Rights::RECV) {
                Ok(ep) => ep,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            ep.transport().clone()
        };
        match ch.try_recv_bounded(cap, Some((self.waiter_id, Arc::clone(&self.wake_fn)))) {
            Ok(msg) => {
                if let Some(dst) = read_native_slice_mut(sqe.ptr, msg.len()) {
                    dst.copy_from_slice(&msg);
                    self.ready
                        .push_back(GuestCqe::new(sqe.user_data, msg.len() as i32, 0));
                } else {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                }
            }
            Err(ChannelError::BufferTooSmall(needed)) => {
                self.ready.push_back(GuestCqe::new(
                    sqe.user_data,
                    RING_EBUFFER_TOO_SMALL,
                    needed as u32,
                ));
            }
            Err(ChannelError::Empty | ChannelError::Full) => {
                if let Some(os_ch) = ch.os_channel() {
                    os_ch.arm_recv_wait();
                    match ch.try_recv_bounded(cap, None) {
                        Ok(msg) => {
                            if let Some(dst) = read_native_slice_mut(sqe.ptr, msg.len()) {
                                dst.copy_from_slice(&msg);
                                self.ready.push_back(GuestCqe::new(
                                    sqe.user_data,
                                    msg.len() as i32,
                                    0,
                                ));
                            } else {
                                self.ready
                                    .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                            }
                            return;
                        }
                        Err(ChannelError::BufferTooSmall(needed)) => {
                            self.ready.push_back(GuestCqe::new(
                                sqe.user_data,
                                RING_EBUFFER_TOO_SMALL,
                                needed as u32,
                            ));
                            return;
                        }
                        Err(ChannelError::Empty | ChannelError::Full) => {
                            self.arm_os_ipc_poll(Arc::clone(os_ch), false);
                        }
                        Err(ChannelError::Closed) => {
                            self.ready
                                .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
                            return;
                        }
                        Err(ChannelError::MessageTooLarge) => {
                            self.ready
                                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                            return;
                        }
                    }
                }
                self.pending_ipc.push(NativePendingIpc::Recv {
                    user_data: sqe.user_data,
                    channel: ch,
                    dst_ptr: sqe.ptr,
                    cap,
                });
            }
            Err(ChannelError::Closed) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
            }
            Err(ChannelError::MessageTooLarge) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            }
        }
    }

    fn op_ipc_call_sqe(&mut self, sqe: &NativeSqe) {
        let req_len = sqe.arg as usize;
        let buf_len = sqe.len as usize;
        if req_len > buf_len {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some(req) = read_native_slice(sqe.ptr, req_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let req_owned = req.to_vec();
        let mut resp = Vec::new();
        let rc = self.ipc_call(sqe.handle, &req_owned, &mut resp);
        if rc < 0 {
            self.ready.push_back(GuestCqe::err(sqe.user_data, rc));
            return;
        }
        if resp.len() > buf_len {
            self.ready.push_back(GuestCqe::new(
                sqe.user_data,
                RING_EBUFFER_TOO_SMALL,
                resp.len() as u32,
            ));
            return;
        }
        if let Some(dst) = read_native_slice_mut(sqe.ptr, resp.len()) {
            dst.copy_from_slice(&resp);
            self.ready
                .push_back(GuestCqe::new(sqe.user_data, resp.len() as i32, 0));
        } else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }

    fn arm_one_os_ipc_poll(
        &mut self,
        channel: Arc<crate::os_ipc::OsProcessChannel>,
        is_send: bool,
        is_liveness: bool,
        fd: std::os::fd::RawFd,
        mask: u32,
    ) {
        let already_armed = self.pending_io.values().any(|op| {
            matches!(
                &op.kind,
                NativePendingIoKind::OsChannelWake {
                    channel: c,
                    is_send: s,
                    is_liveness: l,
                } if *s == is_send && *l == is_liveness && Arc::ptr_eq(c, &channel)
            )
        });
        if already_armed {
            return;
        }
        let io_id = self.alloc_io_id();
        if self.ring.push_poll_add(fd, mask, io_id).is_err() {
            let _ = self.ring.submit();
            if self.ring.push_poll_add(fd, mask, io_id).is_err() {
                return;
            }
        }
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: 0,
                target_handle: None,
                uses_caller_dma: false,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::OsChannelWake {
                    channel,
                    is_send,
                    is_liveness,
                },
            },
        );
    }

    fn arm_os_ipc_poll(&mut self, channel: Arc<crate::os_ipc::OsProcessChannel>, is_send: bool) {
        let efd = if is_send {
            channel.space_eventfd()
        } else {
            channel.data_eventfd()
        };
        let liveness = channel.peer_liveness_poll();
        self.arm_one_os_ipc_poll(
            Arc::clone(&channel),
            is_send,
            false,
            efd,
            libc::POLLIN as u32,
        );
        if let Some((lfd, lmask)) = liveness {
            self.arm_one_os_ipc_poll(channel, is_send, true, lfd, lmask);
        }
    }

    fn poll_pending_ipc(&mut self) {
        let mut to_arm: Vec<(Arc<crate::os_ipc::OsProcessChannel>, bool)> = Vec::new();
        let mut i = 0;
        while i < self.pending_ipc.len() {
            let done = match &mut self.pending_ipc[i] {
                NativePendingIpc::Send {
                    user_data,
                    channel,
                    payload,
                } => {
                    let data = std::mem::take(payload);
                    match channel.try_send(data, Some((self.waiter_id, Arc::clone(&self.wake_fn))))
                    {
                        Ok(()) => {
                            self.ready.push_back(GuestCqe::ok(*user_data, 0));
                            true
                        }
                        Err((ChannelError::Full, mut ret)) => {
                            if let Some(os_ch) = channel.os_channel() {
                                os_ch.arm_send_wait();
                                match channel.try_send(ret, None) {
                                    Ok(()) => {
                                        self.ready.push_back(GuestCqe::ok(*user_data, 0));
                                        true
                                    }
                                    Err((ChannelError::Full, r2)) => {
                                        ret = r2;
                                        *payload = ret;
                                        to_arm.push((Arc::clone(os_ch), true));
                                        false
                                    }
                                    Err((ChannelError::MessageTooLarge, _)) => {
                                        self.ready
                                            .push_back(GuestCqe::err(*user_data, RING_ELIMIT));
                                        true
                                    }
                                    Err(_) => {
                                        self.ready
                                            .push_back(GuestCqe::err(*user_data, RING_ECLOSED));
                                        true
                                    }
                                }
                            } else {
                                *payload = ret;
                                false
                            }
                        }
                        Err((ChannelError::MessageTooLarge, _)) => {
                            self.ready.push_back(GuestCqe::err(*user_data, RING_ELIMIT));
                            true
                        }
                        Err((
                            ChannelError::Closed
                            | ChannelError::Empty
                            | ChannelError::BufferTooSmall(_),
                            _,
                        )) => {
                            self.ready
                                .push_back(GuestCqe::err(*user_data, RING_ECLOSED));
                            true
                        }
                    }
                }
                NativePendingIpc::Recv {
                    user_data,
                    channel,
                    dst_ptr,
                    cap,
                } => match channel
                    .try_recv_bounded(*cap, Some((self.waiter_id, Arc::clone(&self.wake_fn))))
                {
                    Ok(msg) => {
                        if let Some(dst) = read_native_slice_mut(*dst_ptr, msg.len()) {
                            dst.copy_from_slice(&msg);
                            self.ready
                                .push_back(GuestCqe::new(*user_data, msg.len() as i32, 0));
                        } else {
                            self.ready.push_back(GuestCqe::err(*user_data, RING_EFAULT));
                        }
                        true
                    }
                    Err(ChannelError::BufferTooSmall(needed)) => {
                        self.ready.push_back(GuestCqe::new(
                            *user_data,
                            RING_EBUFFER_TOO_SMALL,
                            needed as u32,
                        ));
                        true
                    }
                    Err(ChannelError::Empty | ChannelError::Full) => {
                        if let Some(os_ch) = channel.os_channel() {
                            os_ch.arm_recv_wait();
                            match channel.try_recv_bounded(*cap, None) {
                                Ok(msg) => {
                                    if let Some(dst) = read_native_slice_mut(*dst_ptr, msg.len()) {
                                        dst.copy_from_slice(&msg);
                                        self.ready.push_back(GuestCqe::new(
                                            *user_data,
                                            msg.len() as i32,
                                            0,
                                        ));
                                    } else {
                                        self.ready
                                            .push_back(GuestCqe::err(*user_data, RING_EFAULT));
                                    }
                                    true
                                }
                                Err(ChannelError::BufferTooSmall(needed)) => {
                                    self.ready.push_back(GuestCqe::new(
                                        *user_data,
                                        RING_EBUFFER_TOO_SMALL,
                                        needed as u32,
                                    ));
                                    true
                                }
                                Err(ChannelError::Empty | ChannelError::Full) => {
                                    to_arm.push((Arc::clone(os_ch), false));
                                    false
                                }
                                Err(ChannelError::Closed) => {
                                    self.ready
                                        .push_back(GuestCqe::err(*user_data, RING_ECLOSED));
                                    true
                                }
                                Err(ChannelError::MessageTooLarge) => {
                                    self.ready.push_back(GuestCqe::err(*user_data, RING_ELIMIT));
                                    true
                                }
                            }
                        } else {
                            false
                        }
                    }
                    Err(ChannelError::Closed) => {
                        self.ready
                            .push_back(GuestCqe::err(*user_data, RING_ECLOSED));
                        true
                    }
                    Err(ChannelError::MessageTooLarge) => {
                        self.ready.push_back(GuestCqe::err(*user_data, RING_ELIMIT));
                        true
                    }
                },
            };
            if done {
                self.pending_ipc.remove(i);
            } else {
                i += 1;
            }
        }
        for (ch, is_send) in to_arm {
            self.arm_os_ipc_poll(ch, is_send);
        }
        self.prune_unused_os_ipc_polls();
    }

    fn drain_blocking_done(&mut self) {
        let items: Vec<NativeBlockingDone> = {
            let mut q = lock_unpoisoned(&self.blocking_done);
            q.drain(..).collect()
        };
        for item in items {
            self.blocking_in_flight = self.blocking_in_flight.saturating_sub(1);
            if self.cancelled_blocking.remove(&item.user_data) {
                continue;
            }
            if !item.data.is_empty() {
                if let Some(dst) = read_native_slice_mut(item.dst_ptr, item.data.len()) {
                    dst.copy_from_slice(&item.data);
                } else {
                    self.ready
                        .push_back(GuestCqe::err(item.user_data, RING_EFAULT));
                    continue;
                }
            }
            self.ready
                .push_back(GuestCqe::new(item.user_data, item.status, item.aux));
        }
    }

    fn reap_uring_cqes(&mut self) {
        let mut raw_cqes = Vec::new();
        self.ring.drain_cqes(|cqe| raw_cqes.push(cqe));
        for cqe in raw_cqes {
            self.handle_uring_cqe(cqe);
        }
    }

    fn handle_uring_cqe(&mut self, cqe: IoUringCqe) {
        if cqe.user_data == NATIVE_WAKE_TAG || cqe.user_data == NATIVE_CANCEL_TAG {
            return;
        }
        let has_more = (cqe.flags & IORING_CQE_F_MORE) != 0;
        let is_multishot = matches!(
            self.pending_io.get(&cqe.user_data).map(|p| &p.kind),
            Some(NativePendingIoKind::MultishotAccept { .. })
        );
        if is_multishot && has_more {
            let Some(op) = self.pending_io.get(&cqe.user_data) else {
                return;
            };
            if op.cancelled {
                if cqe.res >= 0 {
                    // SAFETY: Newly accepted fd from a cancelled multishot accept; close immediately.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                return;
            }
            let NativePendingIoKind::MultishotAccept {
                domain, sock_type, ..
            } = op.kind
            else {
                unreachable!()
            };
            let ud = op.user_data;
            if cqe.res < 0 {
                let mut gcqe = os_errno_to_cqe(ud, -cqe.res);
                if gcqe.status == RING_OK {
                    gcqe.status = RING_MORE;
                }
                self.ready.push_back(gcqe);
            } else {
                // SAFETY: `cqe.res` is a fresh accepted `SOCK_CLOEXEC` socket fd.
                let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                let ins = lock_unpoisoned(&self.caps).insert_socket_fd(
                    owned,
                    domain,
                    sock_type,
                    Rights::NET_ALL,
                );
                match ins {
                    Ok(h) => self.ready.push_back(GuestCqe::new(ud, RING_MORE, h.raw())),
                    Err(e) => self
                        .ready
                        .push_back(GuestCqe::err(ud, cap_err_to_status(e))),
                }
            }
            return;
        }

        let Some(mut op) = self.pending_io.remove(&cqe.user_data) else {
            return;
        };
        if op.is_net_send {
            self.inflight_net_sends = self.inflight_net_sends.saturating_sub(1);
        }
        if op.is_net_recv {
            self.inflight_net_recvs = self.inflight_net_recvs.saturating_sub(1);
        }
        if op.cancelled {
            if matches!(
                op.kind,
                NativePendingIoKind::Accept { .. } | NativePendingIoKind::MultishotAccept { .. }
            ) && cqe.res >= 0
            {
                // SAFETY: Freshly accepted fd for an already-cancelled op; close immediately.
                let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
            }
            if op.uses_caller_dma {
                self.ready
                    .push_back(GuestCqe::err(op.user_data, RING_ECANCELED));
            }
            return;
        }

        let ud = op.user_data;
        let out = match &mut op.kind {
            NativePendingIoKind::Read { .. }
            | NativePendingIoKind::Write { .. }
            | NativePendingIoKind::Recv { .. }
            | NativePendingIoKind::Send { .. }
            | NativePendingIoKind::SendMsg { .. } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    GuestCqe::new(ud, cqe.res, 0)
                }
            }
            NativePendingIoKind::RecvMsg {
                addr,
                buf,
                msg,
                dst_addr_ptr,
                dst_addr_cap,
                dst_data_ptr,
                ..
            } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    let n = (cqe.res as usize).min(buf.len());
                    let wire = encode_sockaddr_wire(addr, msg.msg_namelen);
                    let w_addr = wire.len().min(*dst_addr_cap);
                    let ok_data = read_native_slice_mut(*dst_data_ptr, n)
                        .map(|d| d.copy_from_slice(&buf[..n]))
                        .is_some();
                    let ok_addr = read_native_slice_mut(*dst_addr_ptr, w_addr)
                        .map(|d| d.copy_from_slice(&wire[..w_addr]))
                        .is_some();
                    if ok_data && ok_addr {
                        GuestCqe::new(ud, n as i32, wire.len() as u32)
                    } else {
                        GuestCqe::err(ud, RING_EFAULT)
                    }
                }
            }
            NativePendingIoKind::Accept {
                domain,
                sock_type,
                addr,
                addr_len,
                dst_addr_ptr,
                dst_addr_cap,
                fd_guard,
                ..
            } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    // SAFETY: `cqe.res` is a fresh accepted `SOCK_CLOEXEC` socket fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let guard = fd_guard.take().expect("fd_guard reserved");
                    let ins = lock_unpoisoned(&self.caps).insert_socket_fd_reserved(
                        owned,
                        *domain,
                        *sock_type,
                        Rights::NET_ALL,
                        guard,
                    );
                    match ins {
                        Ok(h) => {
                            if *dst_addr_cap > 0 {
                                let wire = encode_sockaddr_wire(addr, **addr_len);
                                let w = wire.len().min(*dst_addr_cap);
                                if let Some(dst) = read_native_slice_mut(*dst_addr_ptr, w) {
                                    dst.copy_from_slice(&wire[..w]);
                                }
                            }
                            GuestCqe::ok(ud, h.raw())
                        }
                        Err(e) => GuestCqe::err(ud, cap_err_to_status(e)),
                    }
                }
            }
            NativePendingIoKind::MultishotAccept {
                domain, sock_type, ..
            } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    // SAFETY: Final CQE of a multishot accept carrying a fresh fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let ins = lock_unpoisoned(&self.caps).insert_socket_fd(
                        owned,
                        *domain,
                        *sock_type,
                        Rights::NET_ALL,
                    );
                    match ins {
                        Ok(h) => GuestCqe::ok(ud, h.raw()),
                        Err(e) => GuestCqe::err(ud, cap_err_to_status(e)),
                    }
                }
            }
            NativePendingIoKind::Connect { .. }
            | NativePendingIoKind::Shutdown { .. }
            | NativePendingIoKind::Fsync { .. }
            | NativePendingIoKind::Close { .. } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    GuestCqe::ok(ud, 0)
                }
            }
            NativePendingIoKind::OsChannelWake {
                channel,
                is_send,
                is_liveness,
            } => {
                if !*is_liveness {
                    if *is_send {
                        channel.drain_space_efd();
                    } else {
                        channel.drain_data_efd();
                    }
                }
                return;
            }
            NativePendingIoKind::Poll { .. } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    GuestCqe::ok(ud, cqe.res as u32)
                }
            }
            NativePendingIoKind::Timeout { .. } => {
                if cqe.res == -libc::ETIME || cqe.res >= 0 {
                    GuestCqe::ok(ud, 0)
                } else {
                    os_errno_to_cqe(ud, -cqe.res)
                }
            }
            NativePendingIoKind::ProcWait {
                proc_handle,
                fd,
                reaped,
            } => {
                if cqe.res < 0 {
                    os_errno_to_cqe(ud, -cqe.res)
                } else {
                    match reap_pidfd_nonblocking(fd.as_raw_fd()) {
                        Ok(Some(raw_status)) => {
                            reaped.store(true, Ordering::Release);
                            let _ = lock_unpoisoned(&self.caps).revoke(*proc_handle);
                            GuestCqe::ok(ud, raw_status as u32)
                        }
                        Ok(None) => {
                            // Spurious poll wakeup before child exited; re-arm poll.
                            let raw_fd = fd.as_raw_fd();
                            let io_id = self.alloc_io_id();
                            if self
                                .ring
                                .push_poll_add(raw_fd, libc::POLLIN as u32, io_id)
                                .is_ok()
                            {
                                self.pending_io.insert(io_id, op);
                                return;
                            }
                            GuestCqe::err(ud, RING_ELIMIT)
                        }
                        Err(errno) => os_errno_to_cqe(ud, errno),
                    }
                }
            }
        };
        self.ready.push_back(out);
    }
    /// Cancels all in-flight `io_uring` operations and drains completions until
    /// every `uses_caller_dma` op (and any other quickly-cancelling op) has been
    /// reaped by the kernel, preventing DMA use-after-free on cancellation/drop.
    fn cancel_and_reap_pending_io(&mut self) {
        if self.pending_io.is_empty() {
            return;
        }
        let _ = self.ring.push_async_cancel_all(NATIVE_CANCEL_TAG);
        let _ = self.ring.submit();
        let mut non_dma_spins = 0usize;
        while !self.pending_io.is_empty() {
            self.reap_uring_cqes();
            if self.pending_io.is_empty() {
                break;
            }
            let has_dma = self.pending_io.values().any(|op| op.uses_caller_dma);
            if !has_dma {
                non_dma_spins += 1;
                if non_dma_spins > 64 {
                    break;
                }
            }
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINTR) => continue,
                Err(_) => break,
            }
            self.reap_uring_cqes();
        }
    }
}

impl Drop for NativeRing {
    fn drop(&mut self) {
        for op in self.pending_ipc.drain(..) {
            let ch = match &op {
                NativePendingIpc::Send { channel, .. } | NativePendingIpc::Recv { channel, .. } => {
                    channel
                }
            };
            ch.remove_waiter(self.waiter_id);
        }
        self.cancel_and_reap_pending_io();
    }
}

#[inline]
pub(super) fn read_native_slice<'a>(ptr: usize, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller passes a valid native slice `[ptr, ptr + len)` owned by the same process.
    Some(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
}

#[inline]
pub(super) fn read_native_slice_mut<'a>(ptr: usize, len: usize) -> Option<&'a mut [u8]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller passes a valid writable native slice `[ptr, ptr + len)` owned by the same process.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) })
}

#[inline]
pub(super) fn read_desc4(ptr: usize, len: u32) -> Option<[usize; 4]> {
    const W: usize = std::mem::size_of::<usize>();
    if len as usize != 4 * W {
        return None;
    }
    let bytes = read_native_slice(ptr, 4 * W)?;
    let mut out = [0usize; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = usize::from_ne_bytes(bytes[i * W..(i + 1) * W].try_into().ok()?);
    }
    Some(out)
}

#[inline]
pub(super) fn read_desc10(ptr: usize, len: u32) -> Option<[usize; 10]> {
    const W: usize = std::mem::size_of::<usize>();
    if len as usize != 10 * W {
        return None;
    }
    let bytes = read_native_slice(ptr, 10 * W)?;
    let mut out = [0usize; 10];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = usize::from_ne_bytes(bytes[i * W..(i + 1) * W].try_into().ok()?);
    }
    Some(out)
}
