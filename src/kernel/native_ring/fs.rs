//! Filesystem and descriptor operations (`OP_FS_*`, `OP_IO_CLOSE`, `OP_IO_POLL`)
//! for [`super::NativeRing`].

use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use super::super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::super::fs::{
    decode_utime_spec, execute_chmod_op, execute_link_op, execute_readlink_op, execute_statx_op,
    execute_symlink_op, execute_truncate_op, execute_utimens_op,
};
use super::super::{
    FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL,
    FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW,
    FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, FS_WRITE_ALL_FLAGS, FS_WRITE_APPEND, FS_WRITE_NONBLOCK,
    GuestCqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES,
    RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_EPERM,
};
use super::{
    NATIVE_CANCEL_TAG, NativePendingIo, NativePendingIoKind, NativeRing, NativeSqe, read_desc4,
    read_native_slice, read_native_slice_mut,
};
use crate::io::{
    BlockingReadError, MAX_FS_PATH_BYTES, OpenHow, RESOLVE_NO_MAGICLINKS, dir_resolve_flag_for,
    encode_statx_record, read_dir_entries, resolve_parent_beneath, validate_guest_rel_path,
};
use crate::ipc::{CapHandle, CloseFdHandle, CloseFdOutcome, Rights, lock_unpoisoned};
use crate::uring::IORING_FSYNC_DATASYNC;
use sho_abi::ring::IO_POLL_ALL_FLAGS;

impl NativeRing {
    pub(super) fn op_io_close(&mut self, sqe: &NativeSqe, sync_direct: bool) {
        let handle = CapHandle::from_raw(sqe.handle);
        let CloseFdOutcome {
            handle: fd_handle,
            is_socket,
        } = match lock_unpoisoned(&self.caps).take_os_fd_for_close(handle) {
            Ok(outcome) => outcome,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };

        let mut to_cancel: Vec<(u64, u64, bool)> = Vec::new();
        for (&io_id, op) in &mut self.pending_io {
            if op.target_handle == Some(handle) && !op.cancelled {
                op.cancelled = true;
                to_cancel.push((io_id, op.user_data, op.uses_caller_dma));
            }
        }
        if is_socket {
            // SAFETY: `fd_handle` holds a live owned or shared OS descriptor.
            let _ = unsafe { libc::shutdown(fd_handle.as_raw_fd(), libc::SHUT_RDWR) };
        }
        for (io_id, ud, uses_dma) in to_cancel {
            let _ = self.ring.push_async_cancel(io_id, NATIVE_CANCEL_TAG);
            if !uses_dma {
                self.ready.push_back(GuestCqe::err(ud, RING_ECANCELED));
            }
        }

        let tracked = match fd_handle {
            CloseFdHandle::Exclusive(t) => t,
            CloseFdHandle::Shared(s) => {
                drop(s);
                self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
                return;
            }
        };
        if sync_direct {
            drop(tracked);
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
            return;
        }
        let (raw_fd, fd_guard) = tracked.into_raw_fd_with_guard();
        let io_id = self.alloc_io_id();
        if self.ring.push_close(raw_fd, io_id).is_ok() {
            self.pending_io.insert(
                io_id,
                NativePendingIo {
                    user_data: sqe.user_data,
                    target_handle: None,
                    uses_caller_dma: false,
                    is_net_send: false,
                    is_net_recv: false,
                    cancelled: false,
                    kind: NativePendingIoKind::Close {
                        _fd_guard: fd_guard,
                    },
                },
            );
        } else {
            // SAFETY: `raw_fd` was extracted and never submitted; close synchronously.
            let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            drop(fd_guard);
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
        }
    }

    pub(super) fn op_fs_openat(&mut self, sqe: &NativeSqe) {
        const KNOWN_OPEN_FLAGS: u16 = FS_OPEN_READ
            | FS_OPEN_WRITE
            | FS_OPEN_CREATE
            | FS_OPEN_TRUNC
            | FS_OPEN_APPEND
            | FS_OPEN_EXCL
            | FS_OPEN_DIRECTORY
            | FS_OPEN_NOFOLLOW;
        let flags = sqe.flags;
        if (flags & !KNOWN_OPEN_FLAGS) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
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
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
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
            match lock_unpoisoned(&self.caps).get_dir_fd(dir_handle, required) {
                Ok(v) => v,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };

        let path_len = sqe.len as usize;
        if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
            self.ready.push_back(os_errno_to_cqe(
                sqe.user_data,
                if path_len == 0 {
                    libc::EINVAL
                } else {
                    libc::ENAMETOOLONG
                },
            ));
            return;
        }
        let Some(path_bytes) = read_native_slice(sqe.ptr, path_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let cpath = match validate_guest_rel_path(path_bytes) {
            Ok(p) => p,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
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
        let how = OpenHow {
            flags: os_flags as u64,
            mode,
            resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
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

        let owned = match crate::io::openat2_raw(dir_fd.as_raw_fd(), &cpath, &how) {
            Ok(f) => f,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
        };
        let mut table = lock_unpoisoned(&self.caps);
        let cqe = if want_dir {
            match table.insert_dir_fd(owned, child_rights) {
                Ok(h) => GuestCqe::ok(sqe.user_data, h.raw()),
                Err(e) => GuestCqe::err(sqe.user_data, cap_err_to_status(e)),
            }
        } else {
            let is_reg = crate::io::fd_kind(owned.as_raw_fd()) == crate::io::FdKind::Regular;
            match table.insert_file_fd_with_reg(owned, child_rights, is_reg) {
                Ok(h) => GuestCqe::ok(sqe.user_data, h.raw()),
                Err(e) => GuestCqe::err(sqe.user_data, cap_err_to_status(e)),
            }
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_read(&mut self, sqe: &NativeSqe, sync_direct: bool) {
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            return;
        }
        if len > 0 && sqe.ptr == 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, is_reg) = match lock_unpoisoned(&self.caps).get_stream_fd(handle, Rights::FS_READ)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let raw_fd = fd.as_raw_fd();
        if sync_direct && is_reg {
            // Fast path for synchronous regular-file reads: direct `pread`/`read`.
            let rc = if sqe.arg == u64::MAX {
                // SAFETY: Valid fd and writable native slice `[sqe.ptr, sqe.ptr + len)`.
                unsafe { libc::read(raw_fd, sqe.ptr as *mut libc::c_void, len) }
            } else {
                // SAFETY: Valid fd and writable native slice `[sqe.ptr, sqe.ptr + len)`.
                unsafe {
                    libc::pread(
                        raw_fd,
                        sqe.ptr as *mut libc::c_void,
                        len,
                        sqe.arg as libc::off_t,
                    )
                }
            };
            let cqe = if rc < 0 {
                os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
            } else {
                GuestCqe::new(sqe.user_data, rc as i32, 0)
            };
            self.ready.push_back(cqe);
            return;
        }

        let offset = if is_reg { sqe.arg } else { u64::MAX };
        let io_id = self.alloc_io_id();
        // SAFETY: Caller keeps `[sqe.ptr, sqe.ptr + len)` pinned until CQE returns; `fd` stays in `pending_io`.
        if unsafe {
            self.ring
                .push_read(raw_fd, sqe.ptr as *mut u8, len as u32, offset, io_id)
        }
        .is_err()
        {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe {
                self.ring
                    .push_read(raw_fd, sqe.ptr as *mut u8, len as u32, offset, io_id)
            }
            .is_err()
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: Some(handle),
                uses_caller_dma: true,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::Read { _fd: fd },
            },
        );
    }

    pub(super) fn op_fs_write(&mut self, sqe: &NativeSqe, sync_direct: bool) {
        if (sqe.flags & !FS_WRITE_ALL_FLAGS) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            return;
        }
        if len > 0 && sqe.ptr == 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, is_reg) = match lock_unpoisoned(&self.caps).get_stream_fd(handle, Rights::FS_WRITE)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let raw_fd = fd.as_raw_fd();
        let append = (sqe.flags & FS_WRITE_APPEND) != 0;
        let nonblock = (sqe.flags & FS_WRITE_NONBLOCK) != 0;
        let offset = if !is_reg || append { u64::MAX } else { sqe.arg };

        if (sync_direct && is_reg) || nonblock {
            let mut write_len = len;
            if nonblock && !is_reg {
                // SAFETY: Valid stream fd; probe writable without blocking via `poll`.
                let mut pfd = libc::pollfd {
                    fd: raw_fd,
                    events: libc::POLLOUT,
                    revents: 0,
                };
                // SAFETY: Valid `pollfd` on stack.
                let prc = unsafe { libc::poll(&raw mut pfd, 1, 0) };
                if prc == 0 {
                    self.ready
                        .push_back(os_errno_to_cqe(sqe.user_data, libc::EAGAIN));
                    return;
                }
                // Cap single non-blocking stream/pipe write to `PIPE_BUF` (4096)
                // so a blocking fd cannot stall after `POLLOUT` readiness.
                write_len = write_len.min(4096);
            }
            let rc = if offset == u64::MAX {
                // SAFETY: Valid fd and readable native slice `[sqe.ptr, sqe.ptr + write_len)`.
                unsafe { libc::write(raw_fd, sqe.ptr as *const libc::c_void, write_len) }
            } else {
                // SAFETY: Valid fd and readable native slice `[sqe.ptr, sqe.ptr + write_len)`.
                unsafe {
                    libc::pwrite(
                        raw_fd,
                        sqe.ptr as *const libc::c_void,
                        write_len,
                        offset as libc::off_t,
                    )
                }
            };
            let cqe = if rc < 0 {
                os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
            } else {
                GuestCqe::new(sqe.user_data, rc as i32, 0)
            };
            self.ready.push_back(cqe);
            return;
        }

        let rw_flags = if append { libc::RWF_APPEND as u32 } else { 0 };
        let io_id = self.alloc_io_id();
        // SAFETY: Caller keeps `[sqe.ptr, sqe.ptr + len)` pinned until CQE returns; `fd` stays in `pending_io`.
        if unsafe {
            self.ring.push_write(
                raw_fd,
                sqe.ptr as *const u8,
                len as u32,
                offset,
                rw_flags,
                io_id,
            )
        }
        .is_err()
        {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe {
                self.ring.push_write(
                    raw_fd,
                    sqe.ptr as *const u8,
                    len as u32,
                    offset,
                    rw_flags,
                    io_id,
                )
            }
            .is_err()
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: Some(handle),
                uses_caller_dma: true,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::Write { _fd: fd },
            },
        );
    }

    pub(super) fn op_fs_stat(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !FS_STAT_NOFOLLOW) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some([path_ptr, path_len, out_ptr, out_len]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if out_len < FS_STAT_RECORD_SIZE {
            self.ready.push_back(GuestCqe::new(
                sqe.user_data,
                RING_EBUFFER_TOO_SMALL,
                FS_STAT_RECORD_SIZE as u32,
            ));
            return;
        }
        if path_len > MAX_FS_PATH_BYTES {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (base_fd, is_host_root) = if path_len == 0 {
            match lock_unpoisoned(&self.caps).get_fs_fd(handle, Rights::FS_STAT) {
                Ok((fd, _, is_root)) => (fd, is_root),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        } else {
            match lock_unpoisoned(&self.caps).get_dir_fd(handle, Rights::FS_STAT) {
                Ok((fd, _, is_root)) => (fd, is_root),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        };
        let path_bytes = if path_len > 0 {
            let Some(b) = read_native_slice(path_ptr, path_len) else {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                return;
            };
            Some(b)
        } else {
            None
        };
        let nofollow = (sqe.flags & FS_STAT_NOFOLLOW) != 0;
        let cqe = match execute_statx_op(&base_fd, is_host_root, path_bytes, nofollow) {
            Ok(stx) => {
                let rec = encode_statx_record(&stx);
                if let Some(dst) = read_native_slice_mut(out_ptr, rec.len()) {
                    dst.copy_from_slice(&rec);
                    GuestCqe::ok(sqe.user_data, rec.len() as u32)
                } else {
                    GuestCqe::err(sqe.user_data, RING_EFAULT)
                }
            }
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_readdir(&mut self, sqe: &NativeSqe) {
        let cap = (sqe.len as usize).min(MAX_IO_CHUNK_BYTES);
        let (dir_fd, _, _) = match lock_unpoisoned(&self.caps)
            .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_READ)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let cqe = match read_dir_entries(dir_fd.as_raw_fd(), sqe.arg, cap) {
            Ok((data, count)) => {
                if let Some(dst) = read_native_slice_mut(sqe.ptr, data.len()) {
                    dst.copy_from_slice(&data);
                    GuestCqe::new(sqe.user_data, data.len() as i32, count)
                } else {
                    GuestCqe::err(sqe.user_data, RING_EFAULT)
                }
            }
            Err(BlockingReadError::Errno(errno)) => os_errno_to_cqe(sqe.user_data, errno),
            Err(BlockingReadError::BufferTooSmall(need)) => {
                GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, need as u32)
            }
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_mkdir(&mut self, sqe: &NativeSqe) {
        let (dir_fd, _, is_host_root) = match lock_unpoisoned(&self.caps)
            .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_CREATE)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let path_len = sqe.len as usize;
        if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
            self.ready.push_back(os_errno_to_cqe(
                sqe.user_data,
                if path_len == 0 {
                    libc::EINVAL
                } else {
                    libc::ENAMETOOLONG
                },
            ));
            return;
        }
        let Some(path_bytes) = read_native_slice(sqe.ptr, path_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let mode = {
            let m = (sqe.arg as u32) & 0o777;
            if m == 0 { 0o755 } else { m }
        };
        let cqe = match resolve_parent_beneath(dir_fd.as_raw_fd(), is_host_root, path_bytes) {
            Ok((pfd, leaf)) => {
                let dfd = pfd.as_ref().map_or(dir_fd.as_raw_fd(), |f| f.as_raw_fd());
                // SAFETY: `dfd` and `leaf` are valid for the duration of `mkdirat`.
                let rc = unsafe { libc::mkdirat(dfd, leaf.as_ptr(), mode) };
                if rc == 0 {
                    GuestCqe::ok(sqe.user_data, 0)
                } else {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                }
            }
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_unlink(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !FS_UNLINK_DIR) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let (dir_fd, _, is_host_root) = match lock_unpoisoned(&self.caps)
            .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let path_len = sqe.len as usize;
        if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
            self.ready.push_back(os_errno_to_cqe(
                sqe.user_data,
                if path_len == 0 {
                    libc::EINVAL
                } else {
                    libc::ENAMETOOLONG
                },
            ));
            return;
        }
        let Some(path_bytes) = read_native_slice(sqe.ptr, path_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let at_flags = if (sqe.flags & FS_UNLINK_DIR) != 0 {
            libc::AT_REMOVEDIR
        } else {
            0
        };
        let cqe = match resolve_parent_beneath(dir_fd.as_raw_fd(), is_host_root, path_bytes) {
            Ok((pfd, leaf)) => {
                let dfd = pfd.as_ref().map_or(dir_fd.as_raw_fd(), |f| f.as_raw_fd());
                // SAFETY: `dfd` and `leaf` are valid for `unlinkat`.
                let rc = unsafe { libc::unlinkat(dfd, leaf.as_ptr(), at_flags) };
                if rc == 0 {
                    GuestCqe::ok(sqe.user_data, 0)
                } else {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                }
            }
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_rename(&mut self, sqe: &NativeSqe) {
        let Some([old_ptr, old_len, new_ptr, new_len]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if old_len == 0
            || old_len > MAX_FS_PATH_BYTES
            || new_len == 0
            || new_len > MAX_FS_PATH_BYTES
            || sqe.arg > u64::from(u32::MAX)
        {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let ((old_fd, old_root), (new_fd, new_root)) = {
            let table = lock_unpoisoned(&self.caps);
            let old = match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            let new = match table.get_dir_fd(
                CapHandle::from_raw(sqe.arg as u32),
                Rights::FS_CREATE.union(Rights::FS_DELETE),
            ) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            (old, new)
        };
        let (Some(old_b), Some(new_b)) = (
            read_native_slice(old_ptr, old_len),
            read_native_slice(new_ptr, new_len),
        ) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let cqe = match (
            resolve_parent_beneath(old_fd.as_raw_fd(), old_root, old_b),
            resolve_parent_beneath(new_fd.as_raw_fd(), new_root, new_b),
        ) {
            (Ok((op, ol)), Ok((np, nl))) => {
                let odfd = op.as_ref().map_or(old_fd.as_raw_fd(), |f| f.as_raw_fd());
                let ndfd = np.as_ref().map_or(new_fd.as_raw_fd(), |f| f.as_raw_fd());
                // SAFETY: Directory fds and leaf CStrings are valid for `renameat`.
                let rc = unsafe { libc::renameat(odfd, ol.as_ptr(), ndfd, nl.as_ptr()) };
                if rc == 0 {
                    GuestCqe::ok(sqe.user_data, 0)
                } else {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                }
            }
            (Err(e), _) | (_, Err(e)) => os_errno_to_cqe(sqe.user_data, e),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_chmod(&mut self, sqe: &NativeSqe) {
        let path_len = sqe.len as usize;
        if path_len > MAX_FS_PATH_BYTES {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (base_fd, is_root) = if path_len == 0 {
            match lock_unpoisoned(&self.caps).get_fs_fd(handle, Rights::FS_WRITE) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        } else {
            match lock_unpoisoned(&self.caps).get_dir_fd(handle, Rights::FS_WRITE) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        };
        let path_bytes = if path_len > 0 {
            let Some(b) = read_native_slice(sqe.ptr, path_len) else {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                return;
            };
            Some(b)
        } else {
            None
        };
        let mode = (sqe.arg as libc::mode_t) & 0o7777;
        if (mode & 0o6000) != 0 {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::EPERM));
            return;
        }
        let cqe = match execute_chmod_op(&base_fd, is_root, path_bytes, mode) {
            Ok(()) => GuestCqe::ok(sqe.user_data, 0),
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_truncate(&mut self, sqe: &NativeSqe) {
        let (fd, _, _) = match lock_unpoisoned(&self.caps)
            .get_fs_fd(CapHandle::from_raw(sqe.handle), Rights::FS_WRITE)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let cqe = match execute_truncate_op(&fd, sqe.arg as libc::off_t) {
            Ok(()) => GuestCqe::ok(sqe.user_data, 0),
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_fsync(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !FS_FSYNC_DATA) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, _, _) = match lock_unpoisoned(&self.caps).get_fs_fd(handle, Rights::FS_WRITE) {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let fsync_flags = if (sqe.flags & FS_FSYNC_DATA) != 0 {
            IORING_FSYNC_DATASYNC
        } else {
            0
        };
        let io_id = self.alloc_io_id();
        if self
            .ring
            .push_fsync(fd.as_raw_fd(), fsync_flags, io_id)
            .is_ok()
        {
            self.pending_io.insert(
                io_id,
                NativePendingIo {
                    user_data: sqe.user_data,
                    target_handle: Some(handle),
                    uses_caller_dma: false,
                    is_net_send: false,
                    is_net_recv: false,
                    cancelled: false,
                    kind: NativePendingIoKind::Fsync { _fd: fd },
                },
            );
        } else {
            // SAFETY: Valid owned fd.
            let rc = unsafe {
                if fsync_flags != 0 {
                    libc::fdatasync(fd.as_raw_fd())
                } else {
                    libc::fsync(fd.as_raw_fd())
                }
            };
            self.ready.push_back(if rc == 0 {
                GuestCqe::ok(sqe.user_data, 0)
            } else {
                os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
            });
        }
    }

    pub(super) fn op_fs_symlink(&mut self, sqe: &NativeSqe) {
        let Some([target_ptr, target_len, link_ptr, link_len]) = read_desc4(sqe.ptr, sqe.len)
        else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if target_len == 0
            || target_len > MAX_FS_PATH_BYTES
            || link_len == 0
            || link_len > MAX_FS_PATH_BYTES
        {
            self.ready.push_back(os_errno_to_cqe(
                sqe.user_data,
                if target_len == 0 || link_len == 0 {
                    libc::EINVAL
                } else {
                    libc::ENAMETOOLONG
                },
            ));
            return;
        }
        let (base_fd, _, is_root) = match lock_unpoisoned(&self.caps)
            .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_CREATE)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let (Some(target_b), Some(link_b)) = (
            read_native_slice(target_ptr, target_len),
            read_native_slice(link_ptr, link_len),
        ) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        if !is_root && target_b.starts_with(b"/") {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
            return;
        }
        let Ok(target_cstr) = CString::new(target_b) else {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::EINVAL));
            return;
        };
        let cqe = match execute_symlink_op(&base_fd, is_root, &target_cstr, link_b) {
            Ok(()) => GuestCqe::ok(sqe.user_data, 0),
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_link(&mut self, sqe: &NativeSqe) {
        if sqe.arg > u64::from(u32::MAX) || (sqe.flags & !FS_LINK_FOLLOW) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some([old_ptr, old_len, new_ptr, new_len]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if old_len == 0
            || old_len > MAX_FS_PATH_BYTES
            || new_len == 0
            || new_len > MAX_FS_PATH_BYTES
        {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::EINVAL));
            return;
        }
        let ((old_base, old_root), (new_base, new_root)) = {
            let table = lock_unpoisoned(&self.caps);
            let (old_fd, old_rights, old_root) =
                match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_OPEN) {
                    Ok(v) => v,
                    Err(e) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                        return;
                    }
                };
            let (new_fd, new_rights, new_root) =
                match table.get_dir_fd(CapHandle::from_raw(sqe.arg as u32), Rights::FS_CREATE) {
                    Ok(v) => v,
                    Err(e) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                        return;
                    }
                };
            let dest_access = new_rights.intersection(Rights::FS_READ.union(Rights::FS_WRITE));
            if !old_rights.contains(dest_access) {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                return;
            }
            ((old_fd, old_root), (new_fd, new_root))
        };
        let (Some(old_b), Some(new_b)) = (
            read_native_slice(old_ptr, old_len),
            read_native_slice(new_ptr, new_len),
        ) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let follow = (sqe.flags & FS_LINK_FOLLOW) != 0;
        let cqe = match execute_link_op(
            &old_base, old_root, old_b, &new_base, new_root, new_b, follow,
        ) {
            Ok(()) => GuestCqe::ok(sqe.user_data, 0),
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_readlink(&mut self, sqe: &NativeSqe) {
        let Some([path_ptr, path_len, out_ptr, out_cap]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::EINVAL));
            return;
        }
        let (base_fd, _, is_root) = match lock_unpoisoned(&self.caps)
            .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_STAT)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let Some(path_b) = read_native_slice(path_ptr, path_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let read_cap = out_cap.min(MAX_FS_PATH_BYTES);
        let cqe = match execute_readlink_op(&base_fd, is_root, path_b, read_cap) {
            Ok(bytes) => {
                let n = bytes.len().min(out_cap);
                if let Some(dst) = read_native_slice_mut(out_ptr, n) {
                    dst.copy_from_slice(&bytes[..n]);
                    GuestCqe::new(sqe.user_data, n as i32, bytes.len() as u32)
                } else {
                    GuestCqe::err(sqe.user_data, RING_EFAULT)
                }
            }
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_fs_utimens(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !FS_STAT_NOFOLLOW) != 0 || (sqe.len as usize) < 32 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let total_len = sqe.len as usize;
        let path_len = total_len - 32;
        if path_len > MAX_FS_PATH_BYTES {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG));
            return;
        }
        let nofollow = (sqe.flags & FS_STAT_NOFOLLOW) != 0;
        let handle = CapHandle::from_raw(sqe.handle);
        let (base_fd, is_root) = if path_len == 0 {
            match lock_unpoisoned(&self.caps).get_fs_fd(handle, Rights::FS_WRITE) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        } else {
            match lock_unpoisoned(&self.caps).get_dir_fd(handle, Rights::FS_WRITE) {
                Ok((fd, _, r)) => (fd, r),
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            }
        };
        let Some(raw) = read_native_slice(sqe.ptr, total_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let a_sec = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let a_ns = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let m_sec = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        let m_ns = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        let times = match (
            decode_utime_spec(a_sec, a_ns),
            decode_utime_spec(m_sec, m_ns),
        ) {
            (Ok(a), Ok(m)) => [a, m],
            (Err(e), _) | (_, Err(e)) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, e));
                return;
            }
        };
        let path_bytes = (path_len > 0).then_some(&raw[32..]);
        let cqe = match execute_utimens_op(&base_fd, is_root, path_bytes, times, nofollow) {
            Ok(()) => GuestCqe::ok(sqe.user_data, 0),
            Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_io_poll(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !IO_POLL_ALL_FLAGS) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let want_in = (sqe.flags & IO_POLL_IN) != 0;
        let want_out = (sqe.flags & IO_POLL_OUT) != 0;
        let handle = CapHandle::from_raw(sqe.handle);
        let fd = match lock_unpoisoned(&self.caps).get_poll_fd(handle, want_in, want_out) {
            Ok(fd) => fd,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let mut mask = 0u32;
        if (sqe.flags & IO_POLL_IN) != 0 {
            mask |= libc::POLLIN as u32;
        }
        if (sqe.flags & IO_POLL_OUT) != 0 {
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
        let io_id = self.alloc_io_id();
        if self
            .ring
            .push_poll_add(fd.as_raw_fd(), mask, io_id)
            .is_err()
        {
            let _ = self.ring.submit();
            if self
                .ring
                .push_poll_add(fd.as_raw_fd(), mask, io_id)
                .is_err()
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: Some(handle),
                uses_caller_dma: false,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::Poll { _fd: fd },
            },
        );
    }
}
