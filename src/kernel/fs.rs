use super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::io_ctx::{
    CompletedIo, DomainRingState, IoOpResources, PendingGuestSqe, cancel_worker_io,
    read_guest_bytes_checked, read_guest_u32s, submit_blocking_fs_io, submit_worker_io,
};
use super::ring::validate_guest_range;
use super::{
    FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL,
    FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW,
    FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, FS_UTIME_NOW, FS_UTIME_OMIT, FS_WRITE_ALL_FLAGS,
    FS_WRITE_APPEND, FS_WRITE_NONBLOCK, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN,
    IO_POLL_OUT, IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, RING_EBUFFER_TOO_SMALL, RING_ECANCELED,
    RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_EPERM, RING_OK,
};
use crate::io::{
    BlockingReadError, MAX_FS_PATH_BYTES, OpenHow, RESOLVE_NO_MAGICLINKS, dir_resolve_flag_for,
    encode_statx_record, read_dir_entries, resolve_parent_beneath, validate_guest_rel_path,
};
use crate::ipc::{
    CapHandle, CapTable, CloseFdHandle, CloseFdOutcome, Rights, TrackedFd, lock_unpoisoned,
};
use crate::runtime::{FUEL_BYTES_PER_UNIT, HostCaller};
use crate::trap::Trap;
use crate::uring::IORING_FSYNC_DATASYNC;
use sho_abi::ring::IO_POLL_ALL_FLAGS;
use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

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
    // `recv`/`accept`/`read` ops cancel and drop their `Arc<TrackedFd>` references
    // (closing the OS fd and freeing the fd quota). For zero-copy guest-DMA ops,
    // defer `RING_ECANCELED` until the real `io_uring` CQE is reaped so the guest
    // cannot reuse its buffer while the kernel is still accessing it.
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
                    uses_guest_dma,
                    is_net_send,
                    is_net_recv,
                } if h == handle => {
                    let already = cancelled.swap(true, Ordering::SeqCst);
                    if !already {
                        to_cancel_io.push((owner_worker, io_id));
                    }
                    if uses_guest_dma {
                        keep.push(PendingGuestSqe::AsyncIo {
                            user_data,
                            io_id,
                            owner_worker,
                            target_handle: Some(h),
                            cancelled,
                            uses_guest_dma,
                            is_net_send,
                            is_net_recv,
                        });
                    } else {
                        if is_net_send {
                            rs.inflight_net_sends = rs.inflight_net_sends.saturating_sub(1);
                        }
                        if is_net_recv {
                            rs.inflight_net_recvs = rs.inflight_net_recvs.saturating_sub(1);
                        }
                        if !already {
                            rs.ready_cqes
                                .push_back(GuestCqe::err(user_data, RING_ECANCELED));
                        }
                    }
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
        rs.rebuild_pending_counts();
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
        Err(_) => {
            // Re-wrap and drop synchronously so the fd closes cleanly on ring full;
            // the capability was already revoked and the OS descriptor is now closed.
            // SAFETY: `close_raw_fd` was just extracted and never submitted; `_fd_guard`
            // already dropped inside `submit_worker_io` on error.
            let _ = unsafe { OwnedFd::from_raw_fd(close_raw_fd) };
            Some(GuestCqe::ok(sqe.user_data, 0))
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
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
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
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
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
    let resolve = dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS;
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
    // Fast inline `openat2` is 100% race-free for directories (`O_DIRECTORY`
    // rejects FIFOs with `ENOTDIR`), `O_RDWR` (POSIX never blocks on FIFOs),
    // and `O_WRONLY | O_NONBLOCK` (returns `ENXIO` without waking any peer when
    // no reader exists, or connects directly when a reader is present).
    // Read-only opens (`O_RDONLY`) go directly through cancellable `io_uring`
    // `openat2` so we never probe-open a FIFO with `O_NONBLOCK` (which would
    // prematurely wake a waiting writer like `echo hi > fifo`).
    if sync_direct && (want_dir || want_write) {
        let mut nb_how = how_val;
        nb_how.flags |= libc::O_NONBLOCK as u64;
        match crate::io::openat2_raw(raw_dir_fd, &cpath, &nb_how) {
            Ok(owned) => {
                if want_dir {
                    let mut table = lock_unpoisoned(caps);
                    return Ok(Some(match table.insert_dir_fd(owned, child_rights) {
                        Ok(h) => GuestCqe::ok(sqe.user_data, h.raw()),
                        Err(e) => GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0),
                    }));
                }
                let is_reg = crate::io::fd_kind(owned.as_raw_fd()) == crate::io::FdKind::Regular;
                if !is_reg {
                    crate::io::clear_nonblock(owned.as_raw_fd());
                }
                let mut table = lock_unpoisoned(caps);
                return Ok(Some(
                    match table.insert_file_fd_with_reg(owned, child_rights, is_reg) {
                        Ok(h) => GuestCqe::ok(sqe.user_data, h.raw()),
                        Err(e) => GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0),
                    },
                ));
            }
            Err(libc::ENXIO) if !want_dir => {
                // Write-only FIFO with no reader: fall through to `io-wq` `openat2`.
                force_async_wq = true;
            }
            Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
        }
    }

    let fd_guard = match lock_unpoisoned(caps).reserve_fd_quota() {
        Ok(g) => g,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    let how = Box::new(how_val);
    let resources = IoOpResources::OpenAt2 {
        _dir_fd: dir_fd,
        _path: cpath,
        _how: how,
        child_rights,
        is_dir: want_dir,
        fd_guard,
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
            return Ok(Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0)));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    }
    if len == 0 {
        if !validate_guest_range(caller, sqe.ptr, 0) {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        }
        return Ok(Some(GuestCqe::new(sqe.user_data, 0, 0)));
    }
    let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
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
                let err = crate::io::last_errno();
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
        return Ok(Some(GuestCqe::new(sqe.user_data, n as i32, n as u32)));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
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
    if (sqe.flags & !FS_WRITE_ALL_FLAGS) != 0 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let append = (sqe.flags & FS_WRITE_APPEND) != 0;
    let nonblock = (sqe.flags & FS_WRITE_NONBLOCK) != 0;
    if (append || nonblock) && sqe.arg != u64::MAX {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    if append && nonblock {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let (fd, is_regular_file) = match lock_unpoisoned(caps).get_stream_fd(handle, Rights::FS_WRITE)
    {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0)));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    }
    let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    if len == 0 {
        return Ok(Some(GuestCqe::new(sqe.user_data, 0, 0)));
    }
    let raw_fd = fd.as_raw_fd();
    if nonblock {
        // Non-blocking write fast path for stream sockets (e.g. AF_UNIX IPC
        // channels): returns bytes written immediately or `EAGAIN` without
        // blocking or allocating `io_uring` state.
        // SAFETY: `mem_pin` pins `[guest_ptr, guest_ptr + len)` in committed guest memory.
        let rc = unsafe {
            libc::send(
                raw_fd,
                guest_ptr.cast::<libc::c_void>(),
                len,
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
            )
        };
        drop(mem_pin);
        if rc >= 0 {
            return Ok(Some(GuestCqe::new(sqe.user_data, rc as i32, rc as u32)));
        }
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            crate::io::last_errno(),
        )));
    }
    let offset = sqe.arg;
    if sync_direct && is_regular_file {
        if offset != u64::MAX && offset > i64::MAX as u64 {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
        }
        let n = loop {
            // SAFETY: `mem_pin` pins `[guest_ptr, guest_ptr + len)` in committed guest memory.
            let rc = unsafe {
                if append {
                    let iov = libc::iovec {
                        iov_base: guest_ptr.cast::<libc::c_void>(),
                        iov_len: len,
                    };
                    libc::pwritev2(raw_fd, &iov, 1, -1, libc::RWF_APPEND)
                } else if offset == u64::MAX {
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
                let err = crate::io::last_errno();
                if err == libc::EINTR {
                    continue;
                }
                return Ok(Some(os_errno_to_cqe(sqe.user_data, err)));
            }
            break rc as usize;
        };
        drop(mem_pin);
        return Ok(Some(GuestCqe::new(sqe.user_data, n as i32, n as u32)));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    };
    let resources = IoOpResources::Write {
        _fd: fd,
        _mem: mem_pin,
    };
    let rw_flags = if append && is_regular_file {
        libc::RWF_APPEND as u32
    } else {
        0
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
            unsafe {
                ring.push_write(
                    raw_fd,
                    guest_ptr.cast_const(),
                    len as u32,
                    offset,
                    rw_flags,
                    io_id,
                )
            }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

fn is_dot_only_path(path: &[u8]) -> bool {
    if path.is_empty() || path[0] == b'/' || path.contains(&0) {
        return false;
    }
    let mut saw_dot = false;
    for seg in path.split(|&b| b == b'/') {
        if seg.is_empty() {
            continue;
        }
        if seg != b"." {
            return false;
        }
        saw_dot = true;
    }
    saw_dot
}

fn execute_statx_op(
    base_fd: &Arc<TrackedFd>,
    is_host_root: bool,
    path_bytes: Option<&[u8]>,
    nofollow: bool,
) -> Result<libc::statx, i32> {
    let Some(path_bytes) = path_bytes else {
        return crate::io::statx_raw(base_fd.as_raw_fd(), c"", libc::AT_EMPTY_PATH);
    };
    if nofollow {
        if is_dot_only_path(path_bytes) {
            return crate::io::statx_raw(base_fd.as_raw_fd(), c"", libc::AT_EMPTY_PATH);
        }
        let (pfd, leaf) = resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, path_bytes)?;
        let target_fd = pfd.as_ref().map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
        return crate::io::statx_raw(target_fd, &leaf, libc::AT_SYMLINK_NOFOLLOW);
    }
    // Fast path for a single-component relative name (no `/`, not `..`):
    // `statx(AT_SYMLINK_NOFOLLOW)` is strictly confined to `base_fd`; if the
    // entry is not a symlink (the common case), `lstat == stat` in 1 syscall!
    let full_cpath = validate_guest_rel_path(path_bytes)?;
    let is_single_safe = !path_bytes.contains(&b'/') && path_bytes != b".." && path_bytes != b".";
    if is_single_safe {
        match crate::io::statx_raw(base_fd.as_raw_fd(), &full_cpath, libc::AT_SYMLINK_NOFOLLOW) {
            Ok(stx) if (u32::from(stx.stx_mode) & libc::S_IFMT) != libc::S_IFLNK => {
                return Ok(stx);
            }
            Ok(_) => {} // Symlink: resolve safely beneath `base_fd` via `openat2`.
            Err(e) => return Err(e),
        }
    }
    // Validate confinement directly from `base_fd` via
    // `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | O_PATH)` so valid
    // intra-jail symlinks resolve cleanly while escaping symlinks fail `EXDEV`.
    let how = OpenHow {
        flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
    };
    let resolved = crate::io::openat2_raw(base_fd.as_raw_fd(), &full_cpath, &how)?;
    crate::io::statx_raw(resolved.as_raw_fd(), c"", libc::AT_EMPTY_PATH)
}

/// Runs a blocking filesystem status operation either inline (when `sync_direct`
/// is set) or on the shared blocking-FS worker pool, returning `Some(cqe)` on
/// immediate completion or `None` when queued asynchronously.
fn run_blocking_fs_status(
    ring_state: &Arc<Mutex<DomainRingState>>,
    user_data: u64,
    cap_handle: CapHandle,
    sync_direct: bool,
    op: impl FnOnce() -> Result<(), i32> + Send + 'static,
) -> Option<GuestCqe> {
    if sync_direct {
        return Some(match op() {
            Ok(()) => GuestCqe::ok(user_data, 0),
            Err(err) => os_errno_to_cqe(user_data, err),
        });
    }
    submit_blocking_fs_io(ring_state, user_data, Some(cap_handle), move || {
        match op() {
            Ok(()) => CompletedIo::Cqe(GuestCqe::ok(user_data, 0)),
            Err(err) => CompletedIo::Cqe(os_errno_to_cqe(user_data, err)),
        }
    })
    .err()
}

/// Runs a blocking filesystem operation that yields `(bytes, status, aux)` to
/// copy into guest linear memory at `dst_ptr`, either inline or via the
/// blocking-FS worker pool.
fn run_blocking_fs_copy(
    caller: &mut HostCaller<'_>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    user_data: u64,
    cap_handle: CapHandle,
    dst_ptr: u32,
    sync_direct: bool,
    op: impl FnOnce() -> Result<(Vec<u8>, i32, u32), i32> + Send + 'static,
) -> Option<GuestCqe> {
    if sync_direct {
        return Some(match op() {
            Ok((data, status, aux)) => {
                if !data.is_empty() && caller.write_bytes(dst_ptr, &data).is_err() {
                    GuestCqe::err(user_data, RING_EFAULT)
                } else {
                    GuestCqe::new(user_data, status, aux)
                }
            }
            Err(err) => os_errno_to_cqe(user_data, err),
        });
    }
    submit_blocking_fs_io(ring_state, user_data, Some(cap_handle), move || {
        match op() {
            Ok((data, status, aux)) => CompletedIo::CopyBytes {
                user_data,
                dst_ptr,
                data,
                status,
                aux,
                _buf_guard: None,
            },
            Err(err) => CompletedIo::Cqe(os_errno_to_cqe(user_data, err)),
        }
    })
    .err()
}

pub(super) fn handle_guest_fs_stat(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let Some([path_ptr, path_len_u32, out_ptr, out_len_u32]) =
        read_guest_u32s::<4>(caller, sqe.ptr)
    else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let path_len = path_len_u32 as usize;
    let out_len = out_len_u32 as usize;
    if out_len < FS_STAT_RECORD_SIZE {
        return Ok(Some(GuestCqe::new(
            sqe.user_data,
            RING_EBUFFER_TOO_SMALL,
            FS_STAT_RECORD_SIZE as u32,
        )));
    }
    if !validate_guest_range(caller, out_ptr, FS_STAT_RECORD_SIZE) {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    }

    let base_handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, is_dir, is_host_root) =
        match lock_unpoisoned(caps).get_fs_fd(base_handle, Rights::FS_STAT) {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };

    let path_bytes = if path_len == 0 {
        None
    } else {
        if !is_dir {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
        }
        if path_len > MAX_FS_PATH_BYTES {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG)));
        }
        caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        let Some(bytes) = read_guest_bytes_checked(caller, path_ptr, path_len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        };
        Some(bytes)
    };
    let nofollow = (sqe.flags & FS_STAT_NOFOLLOW) != 0;

    Ok(run_blocking_fs_copy(
        caller,
        ring_state,
        sqe.user_data,
        base_handle,
        out_ptr,
        sync_direct,
        move || {
            let stx = execute_statx_op(&base_fd, is_host_root, path_bytes.as_deref(), nofollow)?;
            Ok((
                encode_statx_record(&stx).to_vec(),
                RING_OK,
                FS_STAT_RECORD_SIZE as u32,
            ))
        },
    ))
}

pub(super) fn handle_guest_fs_readdir(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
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
    // Charge baseline fuel before scanning the directory so a 0-fuel domain
    // cannot invoke `getdents64`, then charge proportional bytes afterward.
    caller.consume_fuel(1)?;
    if sync_direct {
        return match read_dir_entries(dir_fd.as_raw_fd(), sqe.arg, len) {
            Ok((data, count)) => {
                let extra_fuel = data.len().div_ceil(FUEL_BYTES_PER_UNIT).saturating_sub(1) as u64;
                if extra_fuel > 0 {
                    caller.consume_fuel(extra_fuel)?;
                }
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
        };
    }

    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    };
    let user_data = sqe.user_data;
    let dst_ptr = sqe.ptr;
    let cookie = sqe.arg;
    match submit_blocking_fs_io(ring_state, user_data, Some(dir_handle), move || {
        match read_dir_entries(dir_fd.as_raw_fd(), cookie, len) {
            Ok((data, count)) => {
                let n = data.len() as i32;
                CompletedIo::CopyBytes {
                    user_data,
                    dst_ptr,
                    data,
                    status: n,
                    aux: count,
                    _buf_guard: Some(buf_guard),
                }
            }
            Err(BlockingReadError::BufferTooSmall(needed)) => CompletedIo::Cqe(GuestCqe::new(
                user_data,
                RING_EBUFFER_TOO_SMALL,
                needed.min(u32::MAX as usize) as u32,
            )),
            Err(BlockingReadError::Errno(errno)) => {
                CompletedIo::Cqe(os_errno_to_cqe(user_data, errno))
            }
        }
    }) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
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
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let Some([old_ptr, old_len_u32, new_ptr, new_len_u32]) = read_guest_u32s::<4>(caller, sqe.ptr)
    else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let old_len = old_len_u32 as usize;
    let new_len = new_len_u32 as usize;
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
            os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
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

pub(super) fn handle_guest_io_poll(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    if sqe.flags == 0 || (sqe.flags & !IO_POLL_ALL_FLAGS) != 0 {
        return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let want_in = (sqe.flags & IO_POLL_IN) != 0;
    let want_out = (sqe.flags & IO_POLL_OUT) != 0;
    let handle = CapHandle::from_raw(sqe.handle);
    let fd = match lock_unpoisoned(caps).get_poll_fd(handle, want_in, want_out) {
        Ok(fd) => fd,
        Err(e) => return Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };
    let mut mask: u32 = 0;
    if want_in {
        mask |= libc::POLLIN as u32;
    }
    if want_out {
        mask |= libc::POLLOUT as u32;
    }
    if (sqe.flags & IO_POLL_ERR) != 0 {
        mask |= libc::POLLERR as u32;
    }
    if (sqe.flags & IO_POLL_HUP) != 0 {
        mask |= libc::POLLHUP as u32;
    }
    if (sqe.flags & IO_POLL_RDHUP) != 0 {
        mask |= libc::POLLRDHUP as u32;
    }
    let raw_fd = fd.as_raw_fd();
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::PollFd { _fd: fd },
        |ring, _, io_id| ring.push_poll_add(raw_fd, mask, io_id),
    )
    .err()
}

fn execute_truncate_op(fd: &Arc<TrackedFd>, size: libc::off_t) -> Result<(), i32> {
    loop {
        // SAFETY: `fd` is an open owned file descriptor validated above.
        let rc = unsafe { libc::ftruncate(fd.as_raw_fd(), size) };
        if rc == 0 {
            return Ok(());
        }
        let err = crate::io::last_errno();
        if err == libc::EINTR {
            continue;
        }
        return Err(err);
    }
}

pub(super) fn handle_guest_fs_truncate(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 0 || sqe.arg > i64::MAX as u64 {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
    }
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, is_reg) = match lock_unpoisoned(caps).get_file_fd(handle, Rights::FS_WRITE) {
        Ok(v) => v,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    if !is_reg {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
    }
    caller.consume_fuel(1)?;
    let size = sqe.arg as libc::off_t;
    Ok(run_blocking_fs_status(
        ring_state,
        sqe.user_data,
        handle,
        sync_direct,
        move || execute_truncate_op(&fd, size),
    ))
}

fn decode_utime_spec(sec: i64, nsec: i64) -> Result<libc::timespec, i32> {
    let tv_nsec = match nsec {
        FS_UTIME_NOW => libc::UTIME_NOW,
        FS_UTIME_OMIT => libc::UTIME_OMIT,
        0..=999_999_999 => nsec,
        _ => return Err(libc::EINVAL),
    };
    Ok(libc::timespec {
        tv_sec: sec,
        tv_nsec,
    })
}

fn execute_utimens_op(
    base_fd: &Arc<TrackedFd>,
    is_host_root: bool,
    path_bytes: Option<&[u8]>,
    times: [libc::timespec; 2],
    nofollow: bool,
) -> Result<(), i32> {
    let Some(path_bytes) = path_bytes else {
        // SAFETY: `base_fd` is a valid open descriptor and `times` is a valid 2-element timespec array.
        let rc = unsafe { libc::futimens(base_fd.as_raw_fd(), times.as_ptr()) };
        return if rc == 0 {
            Ok(())
        } else {
            Err(crate::io::last_errno())
        };
    };
    if nofollow {
        if is_dot_only_path(path_bytes) {
            // SAFETY: `base_fd` is a valid open directory fd and `times` is a valid 2-element timespec array.
            let rc = unsafe { libc::futimens(base_fd.as_raw_fd(), times.as_ptr()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(crate::io::last_errno())
            };
        }
        let (parent_fd, leaf) =
            resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, path_bytes)?;
        let target_dfd = parent_fd
            .as_ref()
            .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
        // SAFETY: `target_dfd`, `leaf`, and `times` are all valid for the duration of the syscall.
        let rc = unsafe {
            libc::utimensat(
                target_dfd,
                leaf.as_ptr(),
                times.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        return if rc == 0 {
            Ok(())
        } else {
            Err(crate::io::last_errno())
        };
    }
    // Resolve the full path (including any symlinks in the leaf) confined beneath
    // `base_fd` via `openat2(O_PATH | RESOLVE_BENEATH)` so symlinks cannot escape.
    let cpath = validate_guest_rel_path(path_bytes)?;
    let how = OpenHow {
        flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
    };
    let target_fd = crate::io::openat2_raw(base_fd.as_raw_fd(), &cpath, &how)?;
    let proc_path =
        CString::new(format!("/proc/self/fd/{}", target_fd.as_raw_fd())).expect("numeric fd");
    // SAFETY: `target_fd` stays open across `utimensat`; `/proc/self/fd/<fd>` targets its inode.
    let rc = unsafe { libc::utimensat(libc::AT_FDCWD, proc_path.as_ptr(), times.as_ptr(), 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::io::last_errno())
    }
}

pub(super) fn handle_guest_fs_utimens(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if (sqe.flags & !FS_STAT_NOFOLLOW) != 0 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let total_len = sqe.len as usize;
    if total_len < 32 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let path_len = total_len - 32;
    if path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG)));
    }
    let nofollow = (sqe.flags & FS_STAT_NOFOLLOW) != 0;
    if path_len == 0 && nofollow {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }

    let handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, is_host_root) = if path_len == 0 {
        match lock_unpoisoned(caps).get_fs_fd(handle, Rights::FS_WRITE) {
            Ok((fd, _, is_root)) => (fd, is_root),
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        }
    } else {
        match lock_unpoisoned(caps).get_dir_fd(handle, Rights::FS_WRITE) {
            Ok((fd, _, is_root)) => (fd, is_root),
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        }
    };
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(raw) = read_guest_bytes_checked(caller, sqe.ptr, total_len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let atime_sec = i64::from_le_bytes(raw[0..8].try_into().expect("8B"));
    let atime_nsec = i64::from_le_bytes(raw[8..16].try_into().expect("8B"));
    let mtime_sec = i64::from_le_bytes(raw[16..24].try_into().expect("8B"));
    let mtime_nsec = i64::from_le_bytes(raw[24..32].try_into().expect("8B"));
    let times = match (
        decode_utime_spec(atime_sec, atime_nsec),
        decode_utime_spec(mtime_sec, mtime_nsec),
    ) {
        (Ok(a), Ok(m)) => [a, m],
        (Err(e), _) | (_, Err(e)) => return Ok(Some(os_errno_to_cqe(sqe.user_data, e))),
    };
    let path_bytes = (path_len > 0).then(|| raw[32..].to_vec());

    Ok(run_blocking_fs_status(
        ring_state,
        sqe.user_data,
        handle,
        sync_direct,
        move || {
            execute_utimens_op(
                &base_fd,
                is_host_root,
                path_bytes.as_deref(),
                times,
                nofollow,
            )
        },
    ))
}

fn execute_link_op(
    old_base: &Arc<TrackedFd>,
    old_is_root: bool,
    old_bytes: &[u8],
    new_base: &Arc<TrackedFd>,
    new_is_root: bool,
    new_bytes: &[u8],
    follow: bool,
) -> Result<(), i32> {
    let (new_parent, new_leaf) =
        resolve_parent_beneath(new_base.as_raw_fd(), new_is_root, new_bytes)?;
    let new_dfd = new_parent
        .as_ref()
        .map_or(new_base.as_raw_fd(), |f| f.as_raw_fd());
    let rc = if follow {
        let old_cpath = validate_guest_rel_path(old_bytes)?;
        let how = OpenHow {
            flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
            mode: 0,
            resolve: dir_resolve_flag_for(old_is_root) | RESOLVE_NO_MAGICLINKS,
        };
        let target_fd = crate::io::openat2_raw(old_base.as_raw_fd(), &old_cpath, &how)?;
        let proc_path =
            CString::new(format!("/proc/self/fd/{}", target_fd.as_raw_fd())).expect("numeric fd");
        // SAFETY: `target_fd` stays open across `linkat`; `/proc/self/fd/<fd>` resolves to its inode.
        unsafe {
            libc::linkat(
                libc::AT_FDCWD,
                proc_path.as_ptr(),
                new_dfd,
                new_leaf.as_ptr(),
                libc::AT_SYMLINK_FOLLOW,
            )
        }
    } else {
        let (old_parent, old_leaf) =
            resolve_parent_beneath(old_base.as_raw_fd(), old_is_root, old_bytes)?;
        let old_dfd = old_parent
            .as_ref()
            .map_or(old_base.as_raw_fd(), |f| f.as_raw_fd());
        // SAFETY: Both directory fds and leaf CStrings are valid and pinned for the syscall.
        unsafe { libc::linkat(old_dfd, old_leaf.as_ptr(), new_dfd, new_leaf.as_ptr(), 0) }
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::io::last_errno())
    }
}

pub(super) fn handle_guest_fs_link(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 || sqe.arg > u64::from(u32::MAX) || (sqe.flags & !FS_LINK_FOLLOW) != 0 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let old_handle = CapHandle::from_raw(sqe.handle);
    let ((old_base, old_is_root), (new_base, new_is_root)) = {
        let table = lock_unpoisoned(caps);
        let (old_fd, old_rights, old_is_root) = match table.get_dir_fd(old_handle, Rights::FS_OPEN)
        {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };
        let (new_fd, new_rights, new_is_root) =
            match table.get_dir_fd(CapHandle::from_raw(sqe.arg as u32), Rights::FS_CREATE) {
                Ok(v) => v,
                Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
            };
        // Prevent escalating access rights by hard-linking an inode from a more
        // restricted directory (e.g. read-only) into a more permissive directory.
        let dest_access = new_rights.intersection(Rights::FS_READ.union(Rights::FS_WRITE));
        if !old_rights.contains(dest_access) {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EPERM)));
        }
        ((old_fd, old_is_root), (new_fd, new_is_root))
    };
    caller.consume_fuel(1)?;
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let old_ptr = u32::from_le_bytes(desc[0..4].try_into().expect("4B"));
    let old_len = u32::from_le_bytes(desc[4..8].try_into().expect("4B")) as usize;
    let new_ptr = u32::from_le_bytes(desc[8..12].try_into().expect("4B"));
    let new_len = u32::from_le_bytes(desc[12..16].try_into().expect("4B")) as usize;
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
    let follow = (sqe.flags & FS_LINK_FOLLOW) != 0;
    Ok(run_blocking_fs_status(
        ring_state,
        sqe.user_data,
        old_handle,
        sync_direct,
        move || {
            execute_link_op(
                &old_base,
                old_is_root,
                &old_bytes,
                &new_base,
                new_is_root,
                &new_bytes,
                follow,
            )
        },
    ))
}

fn execute_symlink_op(
    base_fd: &Arc<TrackedFd>,
    is_host_root: bool,
    target_cstr: &CString,
    link_bytes: &[u8],
) -> Result<(), i32> {
    let (parent_fd, leaf) = resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, link_bytes)?;
    let link_dfd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    // SAFETY: `target_cstr`, `link_dfd`, and `leaf` are valid for the duration of the syscall.
    let rc = unsafe { libc::symlinkat(target_cstr.as_ptr(), link_dfd, leaf.as_ptr()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::io::last_errno())
    }
}

pub(super) fn handle_guest_fs_symlink(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, _, is_host_root) =
        match lock_unpoisoned(caps).get_dir_fd(handle, Rights::FS_CREATE) {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };
    caller.consume_fuel(1)?;
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let target_ptr = u32::from_le_bytes(desc[0..4].try_into().expect("4B"));
    let target_len = u32::from_le_bytes(desc[4..8].try_into().expect("4B")) as usize;
    let link_ptr = u32::from_le_bytes(desc[8..12].try_into().expect("4B"));
    let link_len = u32::from_le_bytes(desc[12..16].try_into().expect("4B")) as usize;
    if target_len == 0
        || target_len > MAX_FS_PATH_BYTES
        || link_len == 0
        || link_len > MAX_FS_PATH_BYTES
    {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if target_len == 0 || link_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(
        target_len
            .saturating_add(link_len)
            .div_ceil(FUEL_BYTES_PER_UNIT)
            .max(1) as u64,
    )?;
    let (Some(target_bytes), Some(link_bytes)) = (
        read_guest_bytes_checked(caller, target_ptr, target_len),
        read_guest_bytes_checked(caller, link_ptr, link_len),
    ) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    // Confined directory capabilities cannot plant symlinks with absolute targets
    // (which could trick privileged host tools that later traverse the directory).
    if !is_host_root && target_bytes.starts_with(b"/") {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EPERM)));
    }
    let Ok(target_cstr) = CString::new(target_bytes) else {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EINVAL)));
    };
    Ok(run_blocking_fs_status(
        ring_state,
        sqe.user_data,
        handle,
        sync_direct,
        move || execute_symlink_op(&base_fd, is_host_root, &target_cstr, &link_bytes),
    ))
}

fn execute_readlink_op(
    base_fd: &Arc<TrackedFd>,
    is_host_root: bool,
    path_bytes: &[u8],
    read_cap: usize,
) -> Result<Vec<u8>, i32> {
    let (parent_fd, leaf) = resolve_parent_beneath(base_fd.as_raw_fd(), is_host_root, path_bytes)?;
    let target_dfd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    let mut buf = vec![0u8; read_cap.max(1)];
    // SAFETY: `target_dfd`, `leaf`, and `buf[..read_cap]` are valid for the syscall.
    let n = unsafe {
        libc::readlinkat(
            target_dfd,
            leaf.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_char>(),
            read_cap,
        )
    };
    if n < 0 {
        return Err(crate::io::last_errno());
    }
    buf.truncate(n as usize);
    Ok(buf)
}

pub(super) fn handle_guest_fs_readlink(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, _, is_host_root) = match lock_unpoisoned(caps).get_dir_fd(handle, Rights::FS_READ)
    {
        Ok(v) => v,
        Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
    };
    caller.consume_fuel(1)?;
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let path_ptr = u32::from_le_bytes(desc[0..4].try_into().expect("4B"));
    let path_len = u32::from_le_bytes(desc[4..8].try_into().expect("4B")) as usize;
    let out_ptr = u32::from_le_bytes(desc[8..12].try_into().expect("4B"));
    let out_cap = u32::from_le_bytes(desc[12..16].try_into().expect("4B")) as usize;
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
    if !validate_guest_range(caller, out_ptr, out_cap) {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    }
    let read_cap = out_cap.min(MAX_FS_PATH_BYTES);
    caller.consume_fuel(
        path_len
            .saturating_add(read_cap)
            .div_ceil(FUEL_BYTES_PER_UNIT)
            .max(1) as u64,
    )?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, path_ptr, path_len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    Ok(run_blocking_fs_copy(
        caller,
        ring_state,
        sqe.user_data,
        handle,
        out_ptr,
        sync_direct,
        move || {
            let data = execute_readlink_op(&base_fd, is_host_root, &path_bytes, read_cap)?;
            let n = data.len();
            Ok((data, n as i32, n as u32))
        },
    ))
}

fn execute_chmod_op(
    base_fd: &Arc<TrackedFd>,
    is_host_root: bool,
    path_bytes: Option<&[u8]>,
    mode: libc::mode_t,
) -> Result<(), i32> {
    let Some(path_bytes) = path_bytes else {
        // SAFETY: `base_fd` is a valid open file or directory descriptor.
        let rc = unsafe { libc::fchmod(base_fd.as_raw_fd(), mode) };
        return if rc == 0 {
            Ok(())
        } else {
            Err(crate::io::last_errno())
        };
    };
    if is_dot_only_path(path_bytes) {
        // SAFETY: `base_fd` is a valid open directory descriptor.
        let rc = unsafe { libc::fchmod(base_fd.as_raw_fd(), mode) };
        return if rc == 0 {
            Ok(())
        } else {
            Err(crate::io::last_errno())
        };
    }
    // Resolve the target confined beneath `base_fd` via `openat2(O_PATH)` so
    // symlinks cannot escape the directory capability, then apply `chmod` on
    // `/proc/self/fd/<fd>` (Linux rejects direct `fchmod` on `O_PATH` fds).
    let cpath = validate_guest_rel_path(path_bytes)?;
    let how = OpenHow {
        flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
    };
    let target_fd = crate::io::openat2_raw(base_fd.as_raw_fd(), &cpath, &how)?;
    let proc_path =
        CString::new(format!("/proc/self/fd/{}", target_fd.as_raw_fd())).expect("numeric fd");
    // SAFETY: `target_fd` stays open across `chmod` so `/proc/self/fd/<fd>` targets its inode.
    let rc = unsafe { libc::chmod(proc_path.as_ptr(), mode) };
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::io::last_errno())
    }
}

pub(super) fn handle_guest_fs_chmod(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, is_dir, is_host_root) =
        match lock_unpoisoned(caps).get_fs_fd(handle, Rights::FS_WRITE) {
            Ok(v) => v,
            Err(e) => return Ok(Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e)))),
        };
    let path_len = sqe.len as usize;
    let path_bytes = if path_len == 0 {
        caller.consume_fuel(1)?;
        None
    } else {
        if !is_dir {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
        }
        if path_len > MAX_FS_PATH_BYTES {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG)));
        }
        caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        };
        Some(bytes)
    };
    // Permit standard rwx + sticky bit (`0o1777`); reject SUID (`0o4000`) and
    // SGID (`0o2000`) explicitly instead of silently stripping them.
    let mode = (sqe.arg as libc::mode_t) & 0o7777;
    if (mode & 0o6000) != 0 {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EPERM)));
    }
    Ok(run_blocking_fs_status(
        ring_state,
        sqe.user_data,
        handle,
        sync_direct,
        move || execute_chmod_op(&base_fd, is_host_root, path_bytes.as_deref(), mode),
    ))
}
