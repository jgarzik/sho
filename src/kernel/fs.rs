use super::*;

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
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    }
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return Err(GuestCqe {
                user_data,
                status: RING_ECLOSED,
                aux: 0,
            });
        };
        let io_id = ctx.shared.alloc_io_id();
        let cancelled = Arc::new(AtomicBool::new(false));
        let entry = InFlightIo {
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
        io_ctx.in_flight.insert(io_id, entry);
        let stored = io_ctx.in_flight.get_mut(&io_id).expect("just inserted");
        let pushed = if push_fn(&mut io_ctx.ring, &mut stored.resources, io_id).is_ok() {
            true
        } else {
            let _ = io_ctx.ring.submit();
            let stored2 = io_ctx.in_flight.get_mut(&io_id).expect("still present");
            push_fn(&mut io_ctx.ring, &mut stored2.resources, io_id).is_ok()
        };
        if !pushed {
            let _ = io_ctx.in_flight.remove(&io_id);
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        lock_unpoisoned(ring_state)
            .pending
            .push(PendingGuestSqe::AsyncIo {
                user_data,
                io_id,
                owner_worker: worker_id,
                target_handle,
                cancelled,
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
        io_ctx.submit_and_poll(&ctx.shared);
    });
}

/// Fast-path direct `io_uring_enter(to_submit, 1, GETEVENTS)` without fiber
/// yield/resume when the current worker has no other runnable domains, no
/// pending kernel timers, no pending cancels, and all of this domain's pending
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
                && !rs.pending.is_empty()
                && rs.pending.iter().all(|op| {
                    matches!(op, PendingGuestSqe::AsyncIo { owner_worker, .. } if *owner_worker == worker_id)
                })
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
            io_ctx.drain_cqes(&ctx.shared);
            return true;
        }
        let _ = io_ctx.ring.submit_and_wait(1);
        drop(sleep_guard);
        io_ctx.drain_cqes(&ctx.shared);
        true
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
            if io_ctx.in_flight.contains_key(&io_id) {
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

/// Submits a non-`io_uring` blocking libc/NSS operation to the dedicated lazy
/// bounded helper pool (`Fs` for `getdents64`, `Dns` for `getaddrinfo`), enforcing
/// a per-domain in-flight cap so one domain cannot stall peer domains.
pub(super) fn submit_blocking_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    kind: BlockingPoolKind,
    user_data: u64,
    target_handle: Option<CapHandle>,
    work: F,
) -> Result<(), GuestCqe>
where
    F: FnOnce() -> CompletedIo + Send + 'static,
{
    let blocking_guard = {
        let rs = lock_unpoisoned(ring_state);
        if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let Some(guard) = rs.reserve_blocking_op() else {
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        };
        guard
    };
    let (slot, shared) = ACTIVE_FIBER
        .with(|cell| {
            let borrow = cell.borrow();
            let ctx = borrow.as_ref()?;
            Some((Arc::clone(&ctx.slot), Arc::clone(&ctx.shared)))
        })
        .ok_or(GuestCqe {
            user_data,
            status: RING_ECLOSED,
            aux: 0,
        })?;

    let cancelled = Arc::new(AtomicBool::new(false));
    {
        let mut rs = lock_unpoisoned(ring_state);
        rs.pending.push(PendingGuestSqe::BlockingIo {
            user_data,
            target_handle,
            cancelled: Arc::clone(&cancelled),
        });
    }
    let rs_clone = Arc::clone(ring_state);
    let slot_weak = Arc::downgrade(&slot);
    let shared_clone = Arc::clone(&shared);
    let cancel_clone = Arc::clone(&cancelled);
    let submitted = shared.blocking_pool(kind).submit(Box::new(move || {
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
                    rs.pending.remove(pos);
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
            rs.pending.remove(pos);
        }
        return Err(GuestCqe {
            user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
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

pub(super) fn handle_guest_io_close(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let CloseFdOutcome {
        handle: fd_handle,
        is_socket,
    } = match lock_unpoisoned(caps).take_os_fd_for_close(handle) {
        Ok(outcome) => outcome,
        Err(e) => return Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };

    // Cancel all in-flight async/blocking operations targeting `handle` so pending
    // `recv`/`accept`/`read` ops complete immediately with `RING_ECANCELED` and drop
    // their `Arc<TrackedFd>` references (closing the OS fd and freeing the fd quota).
    let mut to_cancel_io: Vec<(usize, u64)> = Vec::new();
    {
        let mut rs = lock_unpoisoned(ring_state);
        let pending = std::mem::take(&mut rs.pending);
        let mut keep = Vec::with_capacity(pending.len());
        for op in pending {
            match op {
                PendingGuestSqe::AsyncIo {
                    user_data,
                    io_id,
                    owner_worker,
                    target_handle: Some(h),
                    cancelled,
                } if h == handle => {
                    cancelled.store(true, Ordering::SeqCst);
                    to_cancel_io.push((owner_worker, io_id));
                    rs.ready_cqes
                        .push_back(GuestCqe::err(user_data, RING_ECANCELED));
                }
                PendingGuestSqe::BlockingIo {
                    user_data,
                    target_handle: Some(h),
                    cancelled,
                } if h == handle => {
                    cancelled.store(true, Ordering::SeqCst);
                    rs.ready_cqes
                        .push_back(GuestCqe::err(user_data, RING_ECANCELED));
                }
                other => keep.push(other),
            }
        }
        rs.pending = keep;
    }

    if is_socket {
        // Send FIN/unblock peer immediately while `fd_handle` guarantees the OS
        // descriptor stays open and cannot be reused by a concurrent worker.
        // SAFETY: `fd_handle` owns either the exclusive `TrackedFd` or a live `Arc<TrackedFd>`.
        let _ = unsafe { libc::shutdown(fd_handle.as_raw_fd(), libc::SHUT_RDWR) };
    }
    for (owner_worker, io_id) in to_cancel_io {
        cancel_worker_io(owner_worker, io_id);
    }

    let tracked_fd = match fd_handle {
        CloseFdHandle::Exclusive(tracked) => tracked,
        CloseFdHandle::Shared(shared_fd) => {
            // In-flight ops held `Arc<TrackedFd>` clones; drop our reference now
            // that `shutdown` and cancellations have been issued so the OS fd and
            // quota slot close once the last in-flight op finishes.
            drop(shared_fd);
            return Some(GuestCqe::ok(sqe.user_data, 0));
        }
    };
    if sync_direct {
        drop(tracked_fd);
        return Some(GuestCqe::ok(sqe.user_data, 0));
    }
    let (close_raw_fd, fd_guard) = tracked_fd.into_raw_fd_with_guard();
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        None,
        None,
        IoOpResources::Close {
            raw_fd: close_raw_fd,
            _fd_guard: fd_guard,
        },
        |ring, _, io_id| ring.push_close(close_raw_fd, io_id),
    ) {
        Ok(()) => None,
        Err(cqe) => {
            // Re-wrap and drop synchronously so the fd never leaks on ring full.
            // SAFETY: `close_raw_fd` was just extracted and never submitted; `_fd_guard`
            // already dropped inside `submit_worker_io` on error.
            let _ = unsafe { OwnedFd::from_raw_fd(close_raw_fd) };
            Some(cqe)
        }
    }
}

pub(super) fn handle_guest_fs_openat(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    let flags = sqe.flags;
    let want_read = (flags & FS_OPEN_READ) != 0;
    let want_write = (flags & FS_OPEN_WRITE) != 0;
    let want_create = (flags & FS_OPEN_CREATE) != 0;
    let want_trunc = (flags & FS_OPEN_TRUNC) != 0;
    let want_append = (flags & FS_OPEN_APPEND) != 0;
    let want_excl = (flags & FS_OPEN_EXCL) != 0;
    let want_dir = (flags & FS_OPEN_DIRECTORY) != 0;
    let want_nofollow = (flags & FS_OPEN_NOFOLLOW) != 0;

    if (!want_read && !want_write && !want_dir)
        || (want_dir && (want_write || want_create || want_trunc || want_append))
        || (want_excl && !want_create)
        || ((want_trunc || want_append) && !want_write)
    {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }

    let mut required = Rights::FS_OPEN;
    if want_read {
        required = required.union(Rights::FS_READ);
    }
    if want_write || want_trunc || want_append {
        required = required.union(Rights::FS_WRITE);
    }
    if want_create {
        required = required.union(Rights::FS_CREATE);
    }
    let dir_handle = CapHandle::from_raw(sqe.handle);
    let (dir_fd, parent_rights, is_host_root) =
        match lock_unpoisoned(caps).get_dir_fd(dir_handle, required) {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };

    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let cpath = match validate_guest_rel_path(&path_bytes) {
        Ok(p) => p,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };

    let mut os_flags = libc::O_CLOEXEC;
    os_flags |= match (want_read, want_write) {
        (true, true) => libc::O_RDWR,
        (false, true) => libc::O_WRONLY,
        _ => libc::O_RDONLY,
    };
    if want_create {
        os_flags |= libc::O_CREAT;
    }
    if want_trunc {
        os_flags |= libc::O_TRUNC;
    }
    if want_append {
        os_flags |= libc::O_APPEND;
    }
    if want_excl {
        os_flags |= libc::O_EXCL;
    }
    if want_dir {
        os_flags |= libc::O_DIRECTORY;
    }
    if want_nofollow {
        os_flags |= libc::O_NOFOLLOW;
    }
    let mode = if want_create {
        let m = (sqe.arg as u32) & 0o777;
        u64::from(if m == 0 { 0o644 } else { m })
    } else {
        0
    };
    let mut resolve = dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS;
    if want_nofollow {
        resolve |= RESOLVE_NO_SYMLINKS;
    }
    let how_val = OpenHow {
        flags: os_flags as u64,
        mode,
        resolve,
    };

    let child_rights = if want_dir {
        parent_rights
    } else {
        let mut r = Rights::NONE;
        if want_read {
            r = r.union(Rights::FS_READ);
        }
        if want_write || want_trunc || want_append {
            r = r.union(Rights::FS_WRITE);
        }
        if parent_rights.contains(Rights::FS_STAT) {
            r = r.union(Rights::FS_STAT);
        }
        r.intersection(parent_rights)
    };

    let raw_dir_fd = dir_fd.as_raw_fd();
    let mut force_async_wq = false;
    if sync_direct {
        // Probe with `O_NONBLOCK` so opening a named FIFO never blocks the worker
        // OS thread. Write-only FIFOs without a reader return `ENXIO` and read-only
        // FIFOs report `FdKind::Fifo`; both fall back transparently to cancellable
        // async `io_uring` `push_openat2(..., async_wq = true)` preserving exact
        // POSIX blocking-open semantics off the worker thread.
        let mut nb_how = how_val;
        nb_how.flags |= libc::O_NONBLOCK as u64;
        match crate::io::openat2_raw(raw_dir_fd, &cpath, &nb_how) {
            Ok(owned) => {
                if want_dir {
                    let mut table = lock_unpoisoned(caps);
                    return Ok(Some(match table.insert_dir_fd(owned, child_rights) {
                        Ok(h) => GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_OK,
                            aux: h.raw(),
                        },
                        Err(e) => GuestCqe {
                            user_data: sqe.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        },
                    }));
                }
                match crate::io::fd_kind(owned.as_raw_fd()) {
                    crate::io::FdKind::Fifo => {
                        // Drop the nonblocking FIFO fd and re-open via `io-wq` so
                        // POSIX read-open blocking semantics remain intact and cancellable.
                        drop(owned);
                        force_async_wq = true;
                    }
                    kind => {
                        let is_reg = kind == crate::io::FdKind::Regular;
                        if !is_reg {
                            crate::io::clear_nonblock(owned.as_raw_fd());
                        }
                        let mut table = lock_unpoisoned(caps);
                        return Ok(Some(
                            match table.insert_file_fd_with_reg(owned, child_rights, is_reg) {
                                Ok(h) => GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: h.raw(),
                                },
                                Err(e) => GuestCqe {
                                    user_data: sqe.user_data,
                                    status: cap_err_to_status(e),
                                    aux: 0,
                                },
                            },
                        ));
                    }
                }
            }
            Err(libc::ENXIO) if !want_dir => {
                // Write-only FIFO with no reader: fall through to `io-wq` `openat2`.
                force_async_wq = true;
            }
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        }
    }

    let how = Box::new(how_val);
    let resources = IoOpResources::OpenAt2 {
        _dir_fd: dir_fd,
        _path: cpath,
        _how: how,
        child_rights,
        is_dir: want_dir,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(dir_handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::OpenAt2 { _path, _how, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_path`, `_how`, and `_dir_fd` stay pinned in `in_flight` until CQE.
            unsafe {
                ring.push_openat2(
                    raw_dir_fd,
                    _path.as_ptr(),
                    &raw const **_how,
                    force_async_wq,
                    io_id,
                )
            }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

pub(super) fn handle_guest_fs_read(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, is_regular_file) = match lock_unpoisoned(caps).get_stream_fd(handle, Rights::FS_READ) {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    }
    if len == 0 {
        if !validate_guest_range(caller, sqe.ptr, 0) {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            }));
        }
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: 0,
            aux: 0,
        }));
    }
    let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let raw_fd = fd.as_raw_fd();
    let offset = sqe.arg;
    if sync_direct && is_regular_file {
        if offset != u64::MAX && offset > i64::MAX as u64 {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
        }
        let n = loop {
            // SAFETY: `mem_pin` (`Arc<MmapRegion>`) pins `[guest_ptr, guest_ptr + len)`
            // within committed guest linear memory for the duration of this syscall.
            let rc = unsafe {
                if offset == u64::MAX {
                    libc::read(raw_fd, guest_ptr.cast::<libc::c_void>(), len)
                } else {
                    libc::pread(
                        raw_fd,
                        guest_ptr.cast::<libc::c_void>(),
                        len,
                        offset as libc::off_t,
                    )
                }
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if err == libc::EINTR {
                    continue;
                }
                return Ok(Some(os_errno_to_cqe(sqe.user_data, err)));
            }
            break rc as usize;
        };
        drop(mem_pin);
        if n > 0 {
            caller.consume_fuel(n.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        }
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: n as i32,
            aux: n as u32,
        }));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    };
    let resources = IoOpResources::Read {
        _fd: fd,
        _mem: mem_pin,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, _res, io_id| {
            // SAFETY: `_mem` (`Arc<MmapRegion>`) and `_fd` remain pinned in
            // `in_flight` until the kernel CQE is reaped, and `[guest_ptr, guest_ptr + len)`
            // was bounds-checked against committed linear memory.
            unsafe { ring.push_read(raw_fd, guest_ptr, len as u32, offset, io_id) }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

pub(super) fn handle_guest_fs_write(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, is_regular_file) = match lock_unpoisoned(caps).get_stream_fd(handle, Rights::FS_WRITE)
    {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    }
    let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    if len == 0 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: 0,
            aux: 0,
        }));
    }
    let raw_fd = fd.as_raw_fd();
    let offset = sqe.arg;
    if sync_direct && is_regular_file {
        if offset != u64::MAX && offset > i64::MAX as u64 {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
        }
        let n = loop {
            // SAFETY: `mem_pin` pins `[guest_ptr, guest_ptr + len)` in committed guest memory.
            let rc = unsafe {
                if offset == u64::MAX {
                    libc::write(raw_fd, guest_ptr.cast::<libc::c_void>(), len)
                } else {
                    libc::pwrite(
                        raw_fd,
                        guest_ptr.cast::<libc::c_void>(),
                        len,
                        offset as libc::off_t,
                    )
                }
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if err == libc::EINTR {
                    continue;
                }
                return Ok(Some(os_errno_to_cqe(sqe.user_data, err)));
            }
            break rc as usize;
        };
        drop(mem_pin);
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: n as i32,
            aux: n as u32,
        }));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    };
    let resources = IoOpResources::Write {
        _fd: fd,
        _mem: mem_pin,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, _res, io_id| {
            // SAFETY: `_mem` (`Arc<MmapRegion>`) and `_fd` remain pinned in
            // `in_flight` until CQE, and `[guest_ptr, guest_ptr + len)` is committed.
            unsafe { ring.push_write(raw_fd, guest_ptr.cast_const(), len as u32, offset, io_id) }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

pub(super) fn handle_guest_fs_stat(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    let mut desc = [0u8; 16];
    if caller.read_bytes_into(sqe.ptr, &mut desc).is_err() {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }
    let path_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let path_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if out_len < FS_STAT_RECORD_SIZE {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: FS_STAT_RECORD_SIZE as u32,
        }));
    }
    if !validate_guest_range(caller, out_ptr, FS_STAT_RECORD_SIZE) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }

    let base_handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, is_dir, is_host_root) =
        match lock_unpoisoned(caps).get_fs_fd(base_handle, Rights::FS_STAT) {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };

    let stx_res = if path_len == 0 {
        crate::io::statx_raw(base_fd.as_raw_fd(), c"", libc::AT_EMPTY_PATH)
    } else {
        if !is_dir {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
        }
        if path_len > MAX_FS_PATH_BYTES {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG)));
        }
        caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        let Some(path_bytes) = read_guest_bytes_checked(caller, path_ptr, path_len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        };
        if (sqe.flags & FS_STAT_NOFOLLOW) != 0 {
            let (pfd, leaf) =
                match resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, &path_bytes) {
                    Ok(v) => v,
                    Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
                };
            let target_fd = pfd.as_ref().map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
            crate::io::statx_raw(target_fd, &leaf, libc::AT_SYMLINK_NOFOLLOW)
        } else {
            // Fast path for a single-component relative name (no `/`, not `..`):
            // `statx(AT_SYMLINK_NOFOLLOW)` is strictly confined to `base_fd`; if the
            // entry is not a symlink (the common case), `lstat == stat` in 1 syscall!
            let full_cpath = match validate_guest_rel_path(&path_bytes) {
                Ok(p) => p,
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
            let is_single_safe =
                !path_bytes.contains(&b'/') && path_bytes != b".." && path_bytes != b".";
            let single_try = if is_single_safe {
                match crate::io::statx_raw(
                    base_fd.as_raw_fd(),
                    &full_cpath,
                    libc::AT_SYMLINK_NOFOLLOW,
                ) {
                    Ok(stx) if (u32::from(stx.stx_mode) & libc::S_IFMT) != libc::S_IFLNK => {
                        Some(Ok(stx))
                    }
                    Ok(_) => None, // Symlink: resolve safely beneath `base_fd` via `openat2`.
                    Err(e) => Some(Err(e)),
                }
            } else {
                None
            };
            if let Some(res) = single_try {
                res
            } else {
                // Validate confinement directly from `base_fd` via
                // `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | O_PATH)` so valid
                // intra-jail symlinks resolve cleanly while escaping symlinks fail `EXDEV`.
                let how = OpenHow {
                    flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
                    mode: 0,
                    resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
                };
                match crate::io::openat2_raw(base_fd.as_raw_fd(), &full_cpath, &how) {
                    Ok(resolved) => {
                        crate::io::statx_raw(resolved.as_raw_fd(), c"", libc::AT_EMPTY_PATH)
                    }
                    Err(errno) => Err(errno),
                }
            }
        }
    };

    match stx_res {
        Ok(stx) => {
            let encoded = encode_statx_record(&stx);
            if caller.write_bytes(out_ptr, &encoded).is_err() {
                Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)))
            } else {
                Ok(Some(GuestCqe::new(
                    sqe.user_data,
                    RING_OK,
                    FS_STAT_RECORD_SIZE as u32,
                )))
            }
        }
        Err(errno) => Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    }
}

pub(super) fn handle_guest_fs_readdir(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let dir_handle = CapHandle::from_raw(sqe.handle);
    let (dir_fd, _, _) = match lock_unpoisoned(caps).get_dir_fd(dir_handle, Rights::FS_READ) {
        Ok(v) => v,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    let len = sqe.len as usize;
    if len == 0 || len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe::err(
            sqe.user_data,
            if len == 0 { RING_EINVAL } else { RING_ELIMIT },
        )));
    }
    if !validate_guest_range(caller, sqe.ptr, len) {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    }
    match read_dir_entries(dir_fd.as_raw_fd(), sqe.arg, len) {
        Ok((data, count)) => {
            let fuel_units = data.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
            caller.consume_fuel(fuel_units)?;
            let n = data.len() as i32;
            if caller.write_bytes(sqe.ptr, &data).is_err() {
                Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)))
            } else {
                Ok(Some(GuestCqe::new(sqe.user_data, n, count)))
            }
        }
        Err(BlockingReadError::BufferTooSmall(needed)) => Ok(Some(GuestCqe::new(
            sqe.user_data,
            RING_EBUFFER_TOO_SMALL,
            needed.min(u32::MAX as usize) as u32,
        ))),
        Err(BlockingReadError::Errno(errno)) => Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    }
}

pub(super) fn handle_guest_fs_mkdir(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let (base_fd, _, is_host_root) = match lock_unpoisoned(caps)
        .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_CREATE)
    {
        Ok(v) => v,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let (parent_fd, leaf) =
        match resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, &path_bytes) {
            Ok(v) => v,
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        };
    let target_fd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    let m = (sqe.arg as u32) & 0o777;
    let mode = if m == 0 { 0o755 } else { m };
    let resources = IoOpResources::MkdirAt {
        _base_fd: base_fd,
        _parent_fd: parent_fd,
        _leaf: leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::MkdirAt { _leaf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_leaf` and directory fds stay pinned in `in_flight` until CQE.
            unsafe { ring.push_mkdirat(target_fd, _leaf.as_ptr(), mode, io_id) }
        },
    )
    .err())
}

pub(super) fn handle_guest_fs_rename(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 || sqe.arg > u64::from(u32::MAX) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let old_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let old_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let new_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let new_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if old_len == 0 || old_len > MAX_FS_PATH_BYTES || new_len == 0 || new_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if old_len == 0 || new_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }

    let ((old_base, old_is_root), (new_base, new_is_root)) = {
        let table = lock_unpoisoned(caps);
        let old_dir = match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE) {
            Ok((fd, _, is_root)) => (fd, is_root),
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };
        let new_dir = match table.get_dir_fd(
            CapHandle::from_raw(sqe.arg as u32),
            Rights::FS_CREATE.union(Rights::FS_DELETE),
        ) {
            Ok((fd, _, is_root)) => (fd, is_root),
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };
        (old_dir, new_dir)
    };
    caller.consume_fuel(
        old_len
            .saturating_add(new_len)
            .div_ceil(FUEL_BYTES_PER_UNIT)
            .max(1) as u64,
    )?;
    let (Some(old_bytes), Some(new_bytes)) = (
        read_guest_bytes_checked(caller, old_ptr, old_len),
        read_guest_bytes_checked(caller, new_ptr, new_len),
    ) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let (old_parent, old_leaf) =
        match resolve_parent_beneath(old_base.as_raw_fd(), old_is_root, &old_bytes) {
            Ok(v) => v,
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        };
    let (new_parent, new_leaf) =
        match resolve_parent_beneath(new_base.as_raw_fd(), new_is_root, &new_bytes) {
            Ok(v) => v,
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        };
    let old_dfd = old_parent
        .as_ref()
        .map_or(old_base.as_raw_fd(), |f| f.as_raw_fd());
    let new_dfd = new_parent
        .as_ref()
        .map_or(new_base.as_raw_fd(), |f| f.as_raw_fd());
    let resources = IoOpResources::RenameAt {
        _old_base: old_base,
        _old_parent: old_parent,
        _old_leaf: old_leaf,
        _new_base: new_base,
        _new_parent: new_parent,
        _new_leaf: new_leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::RenameAt {
                _old_leaf,
                _new_leaf,
                ..
            } = res
            else {
                unreachable!()
            };
            // SAFETY: Both leaf CStrings and dir fds stay pinned in `in_flight` until CQE.
            unsafe {
                ring.push_renameat(
                    old_dfd,
                    _old_leaf.as_ptr(),
                    new_dfd,
                    _new_leaf.as_ptr(),
                    0,
                    io_id,
                )
            }
        },
    )
    .err())
}

pub(super) fn handle_guest_fs_unlink(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    let (base_fd, _, is_host_root) = match lock_unpoisoned(caps)
        .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE)
    {
        Ok(v) => v,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let (parent_fd, leaf) =
        match resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, &path_bytes) {
            Ok(v) => v,
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        };
    let target_fd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    let unlink_flags = if (sqe.flags & FS_UNLINK_DIR) != 0 {
        libc::AT_REMOVEDIR as u32
    } else {
        0
    };
    if sync_direct {
        // SAFETY: `leaf` is a validated NUL-terminated CString relative to `target_fd`.
        let rc = unsafe { libc::unlinkat(target_fd, leaf.as_ptr(), unlink_flags as libc::c_int) };
        return Ok(Some(if rc < 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            os_errno_to_cqe(sqe.user_data, err)
        } else {
            GuestCqe::ok(sqe.user_data, 0)
        }));
    }
    let resources = IoOpResources::UnlinkAt {
        _base_fd: base_fd,
        _parent_fd: parent_fd,
        _leaf: leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::UnlinkAt { _leaf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_leaf` and directory fds stay pinned in `in_flight` until CQE.
            unsafe { ring.push_unlinkat(target_fd, _leaf.as_ptr(), unlink_flags, io_id) }
        },
    )
    .err())
}

pub(super) fn handle_guest_fs_fsync(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _, _) = match lock_unpoisoned(caps).get_fs_fd(handle, Rights::FS_WRITE) {
        Ok(v) => v,
        Err(e) => return Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };
    let raw_fd = fd.as_raw_fd();
    let sync_flags = if (sqe.flags & FS_FSYNC_DATA) != 0 {
        IORING_FSYNC_DATASYNC
    } else {
        0
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::Fsync { _fd: fd },
        |ring, _, io_id| ring.push_fsync(raw_fd, sync_flags, io_id),
    )
    .err()
}
