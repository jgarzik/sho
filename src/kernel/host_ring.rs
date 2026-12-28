use super::abi::{HOST_CANCEL_TAG, HOST_TIMER_TAG_BASE, HOST_WAKE_TAG};
use super::{DomainHandle, DomainOutcome};
use crate::ipc::{
    ChannelEndpoint, ChannelError, DomainId, Rights, WakeFn, alloc_host_waiter_id, lock_unpoisoned,
};
use crate::uring::{IoUring, KernelTimespec, send_msg_ring_wakeup};
use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, RawFd};
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Host `CompletionRing` API (`io_uring`-backed)
// ---------------------------------------------------------------------------

/// Error returned when submitting to a host [`CompletionRing`].
#[derive(Debug)]
pub enum RingError {
    /// Underlying Linux `io_uring` submission or setup failed.
    Io(io::Error),
    /// Too many operations are simultaneously in flight on this ring.
    QueueFull,
}

impl fmt::Display for RingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io_uring error: {e}"),
            Self::QueueFull => write!(f, "completion ring submission queue is full"),
        }
    }
}

impl std::error::Error for RingError {}

/// Host submission queue entry for [`CompletionRing`].
///
/// Uses owned buffers (`Vec<u8>`) so host embedders never manage raw pointers
/// or pinned borrows across asynchronous completions.
pub enum Sqe {
    /// Sends `data` asynchronously on `endpoint`.
    SendChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
        data: Vec<u8>,
    },
    /// Receives one message asynchronously from `endpoint`.
    RecvChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
    },
    /// Awaits completion of a spawned domain asynchronously.
    JoinDomain {
        user_data: u64,
        handle: DomainHandle,
    },
    /// Arms a monotonic Linux `io_uring` timer (`IORING_OP_TIMEOUT`).
    Timeout { user_data: u64, duration: Duration },
    /// Cancels an in-flight operation matching `target_user_data`.
    Cancel {
        user_data: u64,
        target_user_data: u64,
    },
}

/// Host completion queue entry reaped from [`CompletionRing`].
#[derive(Debug)]
pub struct Cqe {
    pub user_data: u64,
    pub result: CqeResult,
}

/// Typed outcome carried by a host [`Cqe`].
#[derive(Debug)]
pub enum CqeResult {
    Sent(Result<(), ChannelError>),
    Received(Result<Vec<u8>, ChannelError>),
    DomainJoined(DomainOutcome),
    Timeout,
    Canceled,
    CancelResult(bool),
}

/// Distinct `io_uring` `user_data` tag prefix for host `OsProcessChannel` eventfd polls.
const HOST_OS_IPC_TAG_BASE: u64 = 1u64 << 61;

pub(super) enum HostPendingOp {
    SendChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
        data: Vec<u8>,
        os_poll_tags: Option<(u64, Option<u64>)>,
    },
    RecvChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
        os_poll_tags: Option<(u64, Option<u64>)>,
    },
    JoinDomain {
        user_data: u64,
        handle: DomainHandle,
    },
    Timeout {
        user_data: u64,
        ring_tag: u64,
        // Keeps the `KernelTimespec` pinned until the kernel timer CQE returns.
        _ts: Box<KernelTimespec>,
    },
}

impl HostPendingOp {
    pub(super) const fn user_data(&self) -> u64 {
        match self {
            Self::SendChannel { user_data, .. }
            | Self::RecvChannel { user_data, .. }
            | Self::JoinDomain { user_data, .. }
            | Self::Timeout { user_data, .. } => *user_data,
        }
    }
}

/// Embedder-facing `io_uring`-backed completion ring multiplexing channels,
/// domain completions, timers, and cancellations on a single pollable Linux fd.
pub struct CompletionRing {
    pub(super) ring: IoUring,
    pub(super) waiter_id: DomainId,
    pub(super) pending: Vec<HostPendingOp>,
    pub(super) ready: VecDeque<Cqe>,
    pub(super) next_timer_seq: u64,
}

impl CompletionRing {
    /// Creates a new Linux 6.6+ `io_uring`-backed host completion ring.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            ring: IoUring::new(64)?,
            waiter_id: alloc_host_waiter_id(),
            pending: Vec::new(),
            ready: VecDeque::new(),
            next_timer_seq: 1,
        })
    }

    /// Returns the raw Linux `io_uring` file descriptor for external event-loop
    /// integration (`epoll`, `poll`, GTK, `winit`).
    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.ring.as_raw_fd()
    }

    /// Returns a borrowed handle to the underlying Linux `io_uring` file descriptor.
    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.ring.as_fd()
    }

    fn push_one_os_poll(&mut self, fd: RawFd, mask: u32) -> Option<u64> {
        let tag = HOST_OS_IPC_TAG_BASE | self.next_timer_seq;
        self.next_timer_seq = self.next_timer_seq.wrapping_add(1);
        if self.ring.push_poll_add(fd, mask, tag).is_err() {
            let _ = self.ring.submit();
            self.ring.push_poll_add(fd, mask, tag).ok()?;
        }
        Some(tag)
    }

    fn arm_os_poll(
        &mut self,
        endpoint: &ChannelEndpoint,
        is_send: bool,
    ) -> Option<(u64, Option<u64>)> {
        let os_ch = endpoint.transport().os_channel()?;
        let efd = if is_send {
            os_ch.space_eventfd()
        } else {
            os_ch.data_eventfd()
        };
        let doorbell_tag = self.push_one_os_poll(efd, libc::POLLIN as u32)?;
        let liveness_tag = os_ch
            .peer_liveness_poll()
            .and_then(|(lfd, lmask)| self.push_one_os_poll(lfd, lmask));
        let _ = self.ring.submit();
        Some((doorbell_tag, liveness_tag))
    }

    fn cancel_os_polls(&mut self, tags: Option<(u64, Option<u64>)>) {
        if let Some((tag, ltag)) = tags {
            let _ = self.ring.push_async_cancel(tag, HOST_CANCEL_TAG);
            if let Some(lt) = ltag {
                let _ = self.ring.push_async_cancel(lt, HOST_CANCEL_TAG);
            }
            let _ = self.ring.submit();
        }
    }

    pub(super) fn make_wake_fn(&self) -> WakeFn {
        let fd = self.ring.fd_handle();
        Arc::new(move |_| {
            let _ = send_msg_ring_wakeup(fd.as_raw_fd(), 0, HOST_WAKE_TAG);
        })
    }

    /// Submits an operation to the ring. Ready operations complete immediately;
    /// unfinished operations remain armed until completion or [`Sqe::Cancel`].
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingError> {
        match sqe {
            Sqe::SendChannel {
                user_data,
                endpoint,
                data,
            } => {
                if endpoint.is_closed() || !endpoint.rights().contains(Rights::SEND) {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Err(ChannelError::Closed)),
                    });
                    return Ok(());
                }
                let wake = self.make_wake_fn();
                match endpoint
                    .transport()
                    .try_send(data, Some((self.waiter_id, wake)))
                {
                    Ok(()) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Ok(())),
                    }),
                    Err((ChannelError::Full, mut data)) => {
                        let mut os_poll_tags = None;
                        if let Some(os_ch) = endpoint.transport().os_channel() {
                            os_ch.arm_send_wait();
                            match endpoint.transport().try_send(data, None) {
                                Ok(()) => {
                                    self.ready.push_back(Cqe {
                                        user_data,
                                        result: CqeResult::Sent(Ok(())),
                                    });
                                    return Ok(());
                                }
                                Err((ChannelError::Full, ret)) => {
                                    data = ret;
                                    os_poll_tags = self.arm_os_poll(&endpoint, true);
                                }
                                Err((err, _)) => {
                                    self.ready.push_back(Cqe {
                                        user_data,
                                        result: CqeResult::Sent(Err(err)),
                                    });
                                    return Ok(());
                                }
                            }
                        }
                        self.pending.push(HostPendingOp::SendChannel {
                            user_data,
                            endpoint,
                            data,
                            os_poll_tags,
                        });
                    }
                    Err((err, _)) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Err(err)),
                    }),
                }
                Ok(())
            }
            Sqe::RecvChannel {
                user_data,
                endpoint,
            } => {
                if endpoint.is_closed() || !endpoint.rights().contains(Rights::RECV) {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Err(ChannelError::Closed)),
                    });
                    return Ok(());
                }
                let wake = self.make_wake_fn();
                match endpoint.transport().try_recv(Some((self.waiter_id, wake))) {
                    Ok(msg) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Ok(msg)),
                    }),
                    Err(ChannelError::Empty) => {
                        let mut os_poll_tags = None;
                        if let Some(os_ch) = endpoint.transport().os_channel() {
                            os_ch.arm_recv_wait();
                            match endpoint.transport().try_recv(None) {
                                Ok(msg) => {
                                    self.ready.push_back(Cqe {
                                        user_data,
                                        result: CqeResult::Received(Ok(msg)),
                                    });
                                    return Ok(());
                                }
                                Err(ChannelError::Empty) => {
                                    os_poll_tags = self.arm_os_poll(&endpoint, false);
                                }
                                Err(err) => {
                                    self.ready.push_back(Cqe {
                                        user_data,
                                        result: CqeResult::Received(Err(err)),
                                    });
                                    return Ok(());
                                }
                            }
                        }
                        self.pending.push(HostPendingOp::RecvChannel {
                            user_data,
                            endpoint,
                            os_poll_tags,
                        });
                    }
                    Err(err) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Err(err)),
                    }),
                }
                Ok(())
            }
            Sqe::JoinDomain { user_data, handle } => {
                let immediate = {
                    let mut comp = lock_unpoisoned(&handle.completion.0);
                    if let Some(outcome) = comp.outcome.take() {
                        Some(outcome)
                    } else {
                        comp.ring_waiters.push((
                            self.waiter_id,
                            HOST_WAKE_TAG,
                            self.ring.fd_handle(),
                        ));
                        None
                    }
                };
                if let Some(outcome) = immediate {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::DomainJoined(outcome),
                    });
                } else {
                    self.pending
                        .push(HostPendingOp::JoinDomain { user_data, handle });
                }
                Ok(())
            }
            Sqe::Timeout {
                user_data,
                duration,
            } => {
                if duration.is_zero() {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Timeout,
                    });
                    return Ok(());
                }
                let ts = Box::new(KernelTimespec::from_duration(duration));
                let ring_tag = HOST_TIMER_TAG_BASE | self.next_timer_seq;
                self.next_timer_seq = self.next_timer_seq.wrapping_add(1);
                // SAFETY: `ts` is heap-pinned inside `HostPendingOp::Timeout` until CQE completes;
                // on submission error we discard the unsubmitted SQE before dropping `ts`.
                unsafe {
                    self.ring
                        .push_timeout(&*ts, 0, 0, ring_tag)
                        .map_err(|_| RingError::QueueFull)?;
                }
                if let Err(err) = self.ring.submit() {
                    self.ring.discard_unsubmitted();
                    return Err(RingError::Io(err));
                }
                self.pending.push(HostPendingOp::Timeout {
                    user_data,
                    ring_tag,
                    _ts: ts,
                });
                Ok(())
            }
            Sqe::Cancel {
                user_data,
                target_user_data,
            } => {
                if let Some(pos) = self
                    .pending
                    .iter()
                    .position(|p| p.user_data() == target_user_data)
                {
                    let op = self.pending.remove(pos);
                    match op {
                        HostPendingOp::SendChannel {
                            endpoint,
                            os_poll_tags,
                            ..
                        }
                        | HostPendingOp::RecvChannel {
                            endpoint,
                            os_poll_tags,
                            ..
                        } => {
                            self.cancel_os_polls(os_poll_tags);
                            let ch = endpoint.transport();
                            let still_shared = self.pending.iter().any(|other| match other {
                                HostPendingOp::SendChannel { endpoint: ep, .. }
                                | HostPendingOp::RecvChannel { endpoint: ep, .. } => {
                                    ch.ptr_eq(ep.transport())
                                }
                                _ => false,
                            });
                            if !still_shared {
                                ch.remove_waiter(self.waiter_id);
                            }
                        }
                        HostPendingOp::JoinDomain { handle, .. } => {
                            lock_unpoisoned(&handle.completion.0)
                                .ring_waiters
                                .retain(|(wid, _, _)| *wid != self.waiter_id);
                        }
                        HostPendingOp::Timeout { ring_tag, .. } => {
                            if self
                                .ring
                                .push_async_cancel(ring_tag, HOST_CANCEL_TAG)
                                .is_ok()
                            {
                                let _ = self.ring.submit();
                            }
                        }
                    }
                    self.ready.push_back(Cqe {
                        user_data: target_user_data,
                        result: CqeResult::Canceled,
                    });
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::CancelResult(true),
                    });
                } else {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::CancelResult(false),
                    });
                }
                Ok(())
            }
        }
    }

    pub(super) fn poll_pending(&mut self) {
        // 1. Flush deferred `DEFER_TASKRUN` completions (e.g. expired timers after `poll()`),
        //    then drain Linux `io_uring` CQEs.
        let _ = self.ring.flush_deferred();
        let mut fired_timers = Vec::new();
        let mut fired_os_polls = Vec::new();
        self.ring.drain_cqes(|cqe| {
            if cqe.user_data >= HOST_TIMER_TAG_BASE && cqe.res != -libc::ECANCELED {
                fired_timers.push(cqe.user_data);
            } else if cqe.user_data >= HOST_OS_IPC_TAG_BASE && cqe.user_data < HOST_TIMER_TAG_BASE {
                fired_os_polls.push(cqe.user_data);
            }
        });

        // 2. Advance pending ops.
        let wake = self.make_wake_fn();
        let pending = std::mem::take(&mut self.pending);
        let mut still_pending = Vec::with_capacity(pending.len());
        for op in pending {
            match op {
                HostPendingOp::SendChannel {
                    user_data,
                    endpoint,
                    data,
                    mut os_poll_tags,
                } => {
                    if let Some((tag, ltag)) = os_poll_tags {
                        let db_fired = fired_os_polls.contains(&tag);
                        let live_fired = ltag.is_some_and(|lt| fired_os_polls.contains(&lt));
                        if db_fired || live_fired {
                            if db_fired && let Some(os_ch) = endpoint.transport().os_channel() {
                                os_ch.drain_space_efd();
                            }
                            if !db_fired {
                                let _ = self.ring.push_async_cancel(tag, HOST_CANCEL_TAG);
                            }
                            if let Some(lt) = ltag
                                && !live_fired
                            {
                                let _ = self.ring.push_async_cancel(lt, HOST_CANCEL_TAG);
                            }
                            os_poll_tags = None;
                        }
                    }
                    match endpoint
                        .transport()
                        .try_send(data, Some((self.waiter_id, Arc::clone(&wake))))
                    {
                        Ok(()) => {
                            self.cancel_os_polls(os_poll_tags);
                            self.ready.push_back(Cqe {
                                user_data,
                                result: CqeResult::Sent(Ok(())),
                            });
                        }
                        Err((ChannelError::Full, mut data)) => {
                            if os_poll_tags.is_none()
                                && let Some(os_ch) = endpoint.transport().os_channel()
                            {
                                os_ch.arm_send_wait();
                                match endpoint.transport().try_send(data, None) {
                                    Ok(()) => {
                                        self.ready.push_back(Cqe {
                                            user_data,
                                            result: CqeResult::Sent(Ok(())),
                                        });
                                        continue;
                                    }
                                    Err((ChannelError::Full, ret)) => {
                                        data = ret;
                                        os_poll_tags = self.arm_os_poll(&endpoint, true);
                                    }
                                    Err((err, _)) => {
                                        self.ready.push_back(Cqe {
                                            user_data,
                                            result: CqeResult::Sent(Err(err)),
                                        });
                                        continue;
                                    }
                                }
                            }
                            still_pending.push(HostPendingOp::SendChannel {
                                user_data,
                                endpoint,
                                data,
                                os_poll_tags,
                            });
                        }
                        Err((err, _)) => {
                            self.cancel_os_polls(os_poll_tags);
                            self.ready.push_back(Cqe {
                                user_data,
                                result: CqeResult::Sent(Err(err)),
                            });
                        }
                    }
                }
                HostPendingOp::RecvChannel {
                    user_data,
                    endpoint,
                    mut os_poll_tags,
                } => {
                    if let Some((tag, ltag)) = os_poll_tags {
                        let db_fired = fired_os_polls.contains(&tag);
                        let live_fired = ltag.is_some_and(|lt| fired_os_polls.contains(&lt));
                        if db_fired || live_fired {
                            if db_fired && let Some(os_ch) = endpoint.transport().os_channel() {
                                os_ch.drain_data_efd();
                            }
                            if !db_fired {
                                let _ = self.ring.push_async_cancel(tag, HOST_CANCEL_TAG);
                            }
                            if let Some(lt) = ltag
                                && !live_fired
                            {
                                let _ = self.ring.push_async_cancel(lt, HOST_CANCEL_TAG);
                            }
                            os_poll_tags = None;
                        }
                    }
                    match endpoint
                        .transport()
                        .try_recv(Some((self.waiter_id, Arc::clone(&wake))))
                    {
                        Ok(msg) => {
                            self.cancel_os_polls(os_poll_tags);
                            self.ready.push_back(Cqe {
                                user_data,
                                result: CqeResult::Received(Ok(msg)),
                            });
                        }
                        Err(ChannelError::Empty) => {
                            if os_poll_tags.is_none()
                                && let Some(os_ch) = endpoint.transport().os_channel()
                            {
                                os_ch.arm_recv_wait();
                                match endpoint.transport().try_recv(None) {
                                    Ok(msg) => {
                                        self.ready.push_back(Cqe {
                                            user_data,
                                            result: CqeResult::Received(Ok(msg)),
                                        });
                                        continue;
                                    }
                                    Err(ChannelError::Empty) => {
                                        os_poll_tags = self.arm_os_poll(&endpoint, false);
                                    }
                                    Err(err) => {
                                        self.ready.push_back(Cqe {
                                            user_data,
                                            result: CqeResult::Received(Err(err)),
                                        });
                                        continue;
                                    }
                                }
                            }
                            still_pending.push(HostPendingOp::RecvChannel {
                                user_data,
                                endpoint,
                                os_poll_tags,
                            });
                        }
                        Err(err) => {
                            self.cancel_os_polls(os_poll_tags);
                            self.ready.push_back(Cqe {
                                user_data,
                                result: CqeResult::Received(Err(err)),
                            });
                        }
                    }
                }
                HostPendingOp::JoinDomain { user_data, handle } => {
                    let done = lock_unpoisoned(&handle.completion.0).outcome.take();
                    if let Some(outcome) = done {
                        self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::DomainJoined(outcome),
                        });
                    } else {
                        still_pending.push(HostPendingOp::JoinDomain { user_data, handle });
                    }
                }
                HostPendingOp::Timeout {
                    user_data,
                    ring_tag,
                    _ts,
                } => {
                    if fired_timers.contains(&ring_tag) {
                        self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Timeout,
                        });
                    } else {
                        still_pending.push(HostPendingOp::Timeout {
                            user_data,
                            ring_tag,
                            _ts,
                        });
                    }
                }
            }
        }
        self.pending = still_pending;
    }

    /// Reaps one ready completion without blocking.
    pub fn try_reap(&mut self) -> Option<Cqe> {
        self.poll_pending();
        self.ready.pop_front()
    }

    /// Submits any staged kernel events and blocks until at least `min_complete`
    /// completions are ready (or no pending operations remain), returning all
    /// ready completions.
    pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<Vec<Cqe>> {
        self.poll_pending();
        while self.ready.len() < min_complete && !self.pending.is_empty() {
            self.ring.submit_and_wait(1)?;
            self.poll_pending();
        }
        Ok(self.ready.drain(..).collect())
    }
}

impl AsRawFd for CompletionRing {
    #[inline]
    fn as_raw_fd(&self) -> RawFd {
        self.ring.as_raw_fd()
    }
}

impl AsFd for CompletionRing {
    #[inline]
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.ring.as_fd()
    }
}

impl Drop for CompletionRing {
    fn drop(&mut self) {
        for op in self.pending.drain(..) {
            match op {
                HostPendingOp::SendChannel { endpoint, .. }
                | HostPendingOp::RecvChannel { endpoint, .. } => {
                    endpoint.transport().remove_waiter(self.waiter_id);
                }
                HostPendingOp::JoinDomain { handle, .. } => {
                    lock_unpoisoned(&handle.completion.0)
                        .ring_waiters
                        .retain(|(wid, _, _)| *wid != self.waiter_id);
                }
                HostPendingOp::Timeout { .. } => {}
            }
        }
    }
}
