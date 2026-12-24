//! Networking (`OP_NET_*`, `OP_DNS_RESOLVE`), subprocess (`OP_PROC_*`), clock,
//! random, and log operations for [`super::NativeRing`].

use std::ffi::CString;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use super::super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::super::net::{check_multicast_policy, ensure_udp_bound_within_policy, map_net_sockopt};
use super::super::proc::parse_nul_cstrings;
use super::super::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, GuestCqe,
    MAX_IO_CHUNK_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_INET6, NET_AF_UNIX, NET_MSG_ADDR,
    NET_OPT_IP_ADD_MEMBERSHIP, NET_OPT_IP_DROP_MEMBERSHIP, NET_OPT_IP_MULTICAST_IF,
    NET_OPT_IPV6_ADD_MEMBERSHIP, NET_OPT_IPV6_DROP_MEMBERSHIP, NET_OPT_SO_ERROR, NET_RECV_NONBLOCK,
    NET_SEND_NONBLOCK, NET_SHUT_RD, NET_SHUT_RDWR, NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM,
    NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET,
    PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO, PROC_SPAWN_INHERIT_ENV,
    PROC_SPAWN_INHERIT_STDERR, PROC_SPAWN_INHERIT_STDIN, PROC_SPAWN_INHERIT_STDOUT,
    PROC_SPAWN_IPC_CHANNEL, PROC_SPAWN_PIPE_STDERR, PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT,
    RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_EPERM,
};
use super::{
    NATIVE_WAKE_TAG, NativeBlockingDone, NativePendingIo, NativePendingIoKind, NativeRing,
    NativeSqe, read_desc4, read_desc10, read_native_slice, read_native_slice_mut,
};
use crate::io::{
    BlockingReadError, StdioMode, decode_sockaddr_wire, encode_sockaddr_wire, kill_and_reap_pidfd,
    pidfd_send_signal, reap_pidfd_nonblocking, resolve_dns_blocking, spawn_child_with_pidfd,
};
use crate::ipc::{CapError, CapHandle, Rights, lock_unpoisoned};
use crate::uring::send_msg_ring_wakeup;

const MAX_SOCKADDR_WIRE_BYTES: usize = 256;

impl NativeRing {
    pub(super) fn op_net_socket(&mut self, sqe: &NativeSqe) {
        let domain = match sqe.flags & 0xff {
            NET_AF_INET => libc::AF_INET,
            NET_AF_INET6 => libc::AF_INET6,
            NET_AF_UNIX => libc::AF_UNIX,
            _ => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
        };
        let sock_type = match sqe.flags & 0xff00 {
            NET_SOCK_STREAM => libc::SOCK_STREAM,
            NET_SOCK_DGRAM => libc::SOCK_DGRAM,
            _ => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
        };
        let protocol = match (domain, sock_type, sqe.arg) {
            (_, _, 0) => 0,
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM, p)
                if p == libc::IPPROTO_TCP as u64 =>
            {
                libc::IPPROTO_TCP
            }
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM, p)
                if p == libc::IPPROTO_UDP as u64 =>
            {
                libc::IPPROTO_UDP
            }
            _ => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
        };
        let rights = {
            let table = lock_unpoisoned(&self.caps);
            let policy = table.net_policy();
            if !policy.allows_socket(domain, sock_type) {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                return;
            }
            let mut r = Rights::NET_SEND
                .union(Rights::NET_RECV)
                .union(Rights::NET_CTL);
            match (domain, sock_type) {
                (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM) => {
                    if policy.allow_tcp_listen {
                        r = r.union(Rights::NET_BIND).union(Rights::NET_ACCEPT);
                    }
                    if policy.allow_tcp_connect {
                        r = r.union(Rights::NET_CONNECT);
                    }
                }
                (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM) => {
                    r = r.union(Rights::NET_BIND).union(Rights::NET_CONNECT);
                }
                (libc::AF_UNIX, _) => {
                    r = r
                        .union(Rights::NET_BIND)
                        .union(Rights::NET_ACCEPT)
                        .union(Rights::NET_CONNECT);
                }
                _ => {}
            }
            r
        };
        // SAFETY: Validated POSIX socket domain/type/protocol with `SOCK_CLOEXEC`.
        let raw_fd = unsafe { libc::socket(domain, sock_type | libc::SOCK_CLOEXEC, protocol) };
        if raw_fd < 0 {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, crate::io::last_errno()));
            return;
        }
        // SAFETY: `raw_fd` is a freshly created `SOCK_CLOEXEC` socket descriptor.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let cqe =
            match lock_unpoisoned(&self.caps).insert_socket_fd(owned, domain, sock_type, rights) {
                Ok(h) => GuestCqe::ok(sqe.user_data, h.raw()),
                Err(e) => GuestCqe::err(sqe.user_data, cap_err_to_status(e)),
            };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_net_bind(&mut self, sqe: &NativeSqe) {
        let addr_len = sqe.len as usize;
        if addr_len == 0 || addr_len > MAX_SOCKADDR_WIRE_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some(addr_bytes) = read_native_slice(sqe.ptr, addr_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let mut decoded = match decode_sockaddr_wire(addr_bytes) {
            Ok(d) => d,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
        };
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, _unix_parent) = {
            let table = lock_unpoisoned(&self.caps);
            let (fd, _, sock_type, _) = match table.get_socket(handle, Rights::NET_BIND) {
                Ok(v) => v,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            let parent =
                match decoded.check_bind(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                    Ok(p) => p,
                    Err(libc::EPERM | libc::EACCES | libc::ELOOP) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                        return;
                    }
                    Err(errno) => {
                        self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                        return;
                    }
                };
            (fd, parent)
        };
        // SAFETY: Valid owned socket fd and initialized `sockaddr_storage`.
        let rc = unsafe {
            libc::bind(
                fd.as_raw_fd(),
                (&raw const decoded.storage).cast::<libc::sockaddr>(),
                decoded.len,
            )
        };
        if rc < 0 {
            self.ready
                .push_back(os_errno_to_cqe(sqe.user_data, crate::io::last_errno()));
        } else {
            lock_unpoisoned(&self.caps).mark_socket_bound(handle);
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
        }
    }

    pub(super) fn op_net_listen(&mut self, sqe: &NativeSqe) {
        let (fd, bound) = match lock_unpoisoned(&self.caps)
            .get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_ACCEPT)
        {
            Ok((fd, _, _, bound)) => (fd, bound),
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        if !bound {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
            return;
        }
        let backlog = if sqe.arg == 0 {
            128
        } else {
            sqe.arg.min(4096) as i32
        };
        // SAFETY: Valid owned socket fd.
        let rc = unsafe { libc::listen(fd.as_raw_fd(), backlog) };
        self.ready.push_back(if rc < 0 {
            os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
        } else {
            GuestCqe::ok(sqe.user_data, 0)
        });
    }

    pub(super) fn op_net_accept(&mut self, sqe: &NativeSqe) {
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, domain, sock_type, _) =
            match lock_unpoisoned(&self.caps).get_socket(handle, Rights::NET_ACCEPT) {
                Ok(v) => v,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
        let raw_fd = fd.as_raw_fd();
        let accept_flags = libc::SOCK_CLOEXEC as u32;
        let multishot = (sqe.flags & NET_ACCEPT_MULTISHOT) != 0;
        let io_id = self.alloc_io_id();

        if multishot {
            // SAFETY: Multishot accept passes null addr/addrlen; `fd` stays pinned in `pending_io`.
            if unsafe {
                self.ring.push_accept(
                    raw_fd,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    accept_flags,
                    true,
                    io_id,
                )
            }
            .is_err()
            {
                let _ = self.ring.submit();
                // SAFETY: Retry after flushing SQEs.
                if unsafe {
                    self.ring.push_accept(
                        raw_fd,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        accept_flags,
                        true,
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
                    uses_caller_dma: false,
                    is_net_send: false,
                    is_net_recv: false,
                    cancelled: false,
                    kind: NativePendingIoKind::MultishotAccept {
                        _fd: fd,
                        domain,
                        sock_type,
                    },
                },
            );
            return;
        }

        let fd_guard = match lock_unpoisoned(&self.caps).reserve_fd_quota() {
            Ok(g) => g,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        // SAFETY: `sockaddr_storage` is POD.
        let mut addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
        let mut addr_len =
            Box::new(std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t);
        let addr_ptr = (&raw mut *addr).cast::<libc::sockaddr>();
        let len_ptr = &raw mut *addr_len;
        // SAFETY: `addr`, `addr_len`, and `fd` stay pinned inside `pending_io` until CQE.
        if unsafe {
            self.ring
                .push_accept(raw_fd, addr_ptr, len_ptr, accept_flags, false, io_id)
        }
        .is_err()
        {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe {
                self.ring
                    .push_accept(raw_fd, addr_ptr, len_ptr, accept_flags, false, io_id)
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
                uses_caller_dma: false,
                is_net_send: false,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::Accept {
                    _fd: fd,
                    domain,
                    sock_type,
                    addr,
                    addr_len,
                    dst_addr_ptr: sqe.ptr,
                    dst_addr_cap: sqe.len as usize,
                    fd_guard: Some(fd_guard),
                },
            },
        );
    }

    pub(super) fn op_net_connect(&mut self, sqe: &NativeSqe) {
        let addr_len = sqe.len as usize;
        let handle = CapHandle::from_raw(sqe.handle);
        if addr_len == 0 {
            let (fd, sock_type) =
                match lock_unpoisoned(&self.caps).get_socket(handle, Rights::NET_CONNECT) {
                    Ok((fd, _, st, _)) => (fd, st),
                    Err(e) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                        return;
                    }
                };
            if sock_type != libc::SOCK_DGRAM {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
            // SAFETY: `sockaddr` is POD; `AF_UNSPEC` disconnects a datagram socket peer.
            let mut unspec: libc::sockaddr = unsafe { std::mem::zeroed() };
            unspec.sa_family = libc::AF_UNSPEC as libc::sa_family_t;
            // SAFETY: Valid UDP socket fd and initialized `sockaddr`.
            let rc = unsafe {
                libc::connect(
                    fd.as_raw_fd(),
                    (&raw const unspec).cast::<libc::sockaddr>(),
                    std::mem::size_of::<libc::sockaddr>() as libc::socklen_t,
                )
            };
            if rc < 0 {
                let errno = crate::io::last_errno();
                if errno != libc::EAFNOSUPPORT {
                    self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                    return;
                }
            }
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
            return;
        }
        if addr_len > MAX_SOCKADDR_WIRE_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some(addr_bytes) = read_native_slice(sqe.ptr, addr_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let mut decoded = match decode_sockaddr_wire(addr_bytes) {
            Ok(d) => d,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
        };
        let (fd, domain, sock_type, bound, unix_parent) = {
            let table = lock_unpoisoned(&self.caps);
            let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_CONNECT)
            {
                Ok(v) => v,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            let parent =
                match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                    Ok(p) => p,
                    Err(libc::EPERM | libc::EACCES | libc::ELOOP) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                        return;
                    }
                    Err(errno) => {
                        self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                        return;
                    }
                };
            (fd, domain, sock_type, bound, parent)
        };
        let raw_fd = fd.as_raw_fd();
        if let Err(errno) =
            ensure_udp_bound_within_policy(&self.caps, handle, raw_fd, domain, sock_type, bound)
        {
            self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
            return;
        }
        let addr_box = Box::new(decoded.storage);
        let addr_ptr = (&raw const *addr_box).cast::<libc::sockaddr>();
        let io_id = self.alloc_io_id();
        // SAFETY: `addr_box`, `unix_parent`, and `fd` stay pinned in `pending_io` until CQE.
        if unsafe { self.ring.push_connect(raw_fd, addr_ptr, decoded.len, io_id) }.is_err() {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe { self.ring.push_connect(raw_fd, addr_ptr, decoded.len, io_id) }.is_err() {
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
                kind: NativePendingIoKind::Connect {
                    _fd: fd,
                    _unix_parent: unix_parent,
                    _addr: addr_box,
                },
            },
        );
    }

    pub(super) fn op_net_send(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !(NET_MSG_ADDR | NET_SEND_NONBLOCK)) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
        let nonblock = (sqe.flags & NET_SEND_NONBLOCK) != 0;
        if !with_addr {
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
            let (fd, _, _, _) =
                match lock_unpoisoned(&self.caps).get_socket(handle, Rights::NET_SEND) {
                    Ok(v) => v,
                    Err(e) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                        return;
                    }
                };
            let raw_fd = fd.as_raw_fd();
            if nonblock {
                if self.has_pending_net_send(handle) {
                    self.ready
                        .push_back(os_errno_to_cqe(sqe.user_data, libc::EAGAIN));
                    return;
                }
                // SAFETY: Valid socket fd and readable native slice `[sqe.ptr, sqe.ptr + len)`.
                let n = unsafe {
                    libc::send(
                        raw_fd,
                        sqe.ptr as *const libc::c_void,
                        len,
                        libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                    )
                };
                if n >= 0 {
                    self.ready
                        .push_back(GuestCqe::new(sqe.user_data, n as i32, 0));
                } else {
                    let e = crate::io::last_errno();
                    let mapped = if e == libc::EWOULDBLOCK || e == libc::EINTR {
                        libc::EAGAIN
                    } else {
                        e
                    };
                    self.ready.push_back(os_errno_to_cqe(sqe.user_data, mapped));
                }
                return;
            }
            let io_id = self.alloc_io_id();
            // SAFETY: Caller keeps `[sqe.ptr, sqe.ptr + len)` pinned until CQE; `fd` stays in `pending_io`.
            if unsafe {
                self.ring.push_send(
                    raw_fd,
                    sqe.ptr as *const u8,
                    len as u32,
                    libc::MSG_NOSIGNAL as u32,
                    io_id,
                )
            }
            .is_err()
            {
                let _ = self.ring.submit();
                // SAFETY: Retry after flushing SQEs.
                if unsafe {
                    self.ring.push_send(
                        raw_fd,
                        sqe.ptr as *const u8,
                        len as u32,
                        libc::MSG_NOSIGNAL as u32,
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
            self.inflight_net_sends += 1;
            self.pending_io.insert(
                io_id,
                NativePendingIo {
                    user_data: sqe.user_data,
                    target_handle: Some(handle),
                    uses_caller_dma: true,
                    is_net_send: true,
                    is_net_recv: false,
                    cancelled: false,
                    kind: NativePendingIoKind::Send { _fd: fd },
                },
            );
            return;
        }

        let Some([addr_ptr, addr_len, data_ptr, data_len]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if addr_len == 0 || addr_len > MAX_SOCKADDR_WIRE_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        if data_len > MAX_IO_CHUNK_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            return;
        }
        let (Some(addr_bytes), Some(data_bytes)) = (
            read_native_slice(addr_ptr, addr_len),
            read_native_slice(data_ptr, data_len),
        ) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let mut decoded = match decode_sockaddr_wire(addr_bytes) {
            Ok(d) => d,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
        };
        let (fd, domain, sock_type, bound, unix_parent) = {
            let table = lock_unpoisoned(&self.caps);
            let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_SEND) {
                Ok(v) => v,
                Err(e) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
            let parent =
                match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                    Ok(p) => p,
                    Err(libc::EPERM | libc::EACCES | libc::ELOOP) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                        return;
                    }
                    Err(errno) => {
                        self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                        return;
                    }
                };
            (fd, domain, sock_type, bound, parent)
        };
        let raw_fd = fd.as_raw_fd();
        if let Err(errno) =
            ensure_udp_bound_within_policy(&self.caps, handle, raw_fd, domain, sock_type, bound)
        {
            self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
            return;
        }
        let mut addr = Box::new(decoded.storage);
        let mut buf = data_bytes.to_vec().into_boxed_slice();
        let mut iov = Box::new(libc::iovec {
            iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buf.len(),
        });
        // SAFETY: `libc::msghdr` is POD.
        let mut msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
        msg.msg_name = (&raw mut *addr).cast::<libc::c_void>();
        msg.msg_namelen = decoded.len;
        msg.msg_iov = &raw mut *iov;
        msg.msg_iovlen = 1;
        let msg_ptr = &raw const *msg;
        let io_id = self.alloc_io_id();
        // SAFETY: `addr`, `buf`, `iov`, `msg`, `unix_parent`, and `fd` stay pinned in `pending_io`.
        if unsafe {
            self.ring
                .push_sendmsg(raw_fd, msg_ptr, libc::MSG_NOSIGNAL as u32, io_id)
        }
        .is_err()
        {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe {
                self.ring
                    .push_sendmsg(raw_fd, msg_ptr, libc::MSG_NOSIGNAL as u32, io_id)
            }
            .is_err()
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.inflight_net_sends += 1;
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: Some(handle),
                uses_caller_dma: false,
                is_net_send: true,
                is_net_recv: false,
                cancelled: false,
                kind: NativePendingIoKind::SendMsg {
                    _fd: fd,
                    _unix_parent: unix_parent,
                    _addr: addr,
                    _buf: buf,
                    _iov: iov,
                    _msg: msg,
                },
            },
        );
    }

    pub(super) fn op_net_recv(&mut self, sqe: &NativeSqe) {
        if (sqe.flags & !(NET_MSG_ADDR | NET_RECV_NONBLOCK)) != 0 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, _, _, _) = match lock_unpoisoned(&self.caps).get_socket(handle, Rights::NET_RECV) {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let raw_fd = fd.as_raw_fd();
        let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
        let nonblock = (sqe.flags & NET_RECV_NONBLOCK) != 0;
        if !with_addr {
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
            if nonblock {
                if self.has_pending_net_recv(handle) {
                    self.ready
                        .push_back(os_errno_to_cqe(sqe.user_data, libc::EAGAIN));
                    return;
                }
                // SAFETY: Valid socket fd and writable native slice `[sqe.ptr, sqe.ptr + len)`.
                let n = unsafe {
                    libc::recv(
                        raw_fd,
                        sqe.ptr as *mut libc::c_void,
                        len,
                        libc::MSG_DONTWAIT,
                    )
                };
                if n >= 0 {
                    self.ready
                        .push_back(GuestCqe::new(sqe.user_data, n as i32, 0));
                } else {
                    let e = crate::io::last_errno();
                    let mapped = if e == libc::EWOULDBLOCK || e == libc::EINTR {
                        libc::EAGAIN
                    } else {
                        e
                    };
                    self.ready.push_back(os_errno_to_cqe(sqe.user_data, mapped));
                }
                return;
            }
            let io_id = self.alloc_io_id();
            // SAFETY: Caller keeps `[sqe.ptr, sqe.ptr + len)` pinned until CQE; `fd` stays in `pending_io`.
            if unsafe {
                self.ring
                    .push_recv(raw_fd, sqe.ptr as *mut u8, len as u32, 0, io_id)
            }
            .is_err()
            {
                let _ = self.ring.submit();
                // SAFETY: Retry after flushing SQEs.
                if unsafe {
                    self.ring
                        .push_recv(raw_fd, sqe.ptr as *mut u8, len as u32, 0, io_id)
                }
                .is_err()
                {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                    return;
                }
            }
            self.inflight_net_recvs += 1;
            self.pending_io.insert(
                io_id,
                NativePendingIo {
                    user_data: sqe.user_data,
                    target_handle: Some(handle),
                    uses_caller_dma: true,
                    is_net_send: false,
                    is_net_recv: true,
                    cancelled: false,
                    kind: NativePendingIoKind::Recv { _fd: fd },
                },
            );
            return;
        }

        let Some([addr_ptr, addr_cap, data_ptr, data_cap]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if data_cap > MAX_IO_CHUNK_BYTES {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            return;
        }
        if nonblock {
            if self.has_pending_net_recv(handle) {
                self.ready
                    .push_back(os_errno_to_cqe(sqe.user_data, libc::EAGAIN));
                return;
            }
            // SAFETY: `sockaddr_storage` and `msghdr` are POD.
            let mut addr: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
            let mut buf = vec![0u8; data_cap];
            let mut iov = libc::iovec {
                iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buf.len(),
            };
            // SAFETY: `libc::msghdr` is POD.
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_name = (&raw mut addr).cast::<libc::c_void>();
            msg.msg_namelen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            msg.msg_iov = &raw mut iov;
            msg.msg_iovlen = 1;
            // SAFETY: Buffers live on stack for the duration of `recvmsg`.
            let n = unsafe { libc::recvmsg(raw_fd, &raw mut msg, libc::MSG_DONTWAIT) };
            if n < 0 {
                let e = crate::io::last_errno();
                let mapped = if e == libc::EWOULDBLOCK || e == libc::EINTR {
                    libc::EAGAIN
                } else {
                    e
                };
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, mapped));
                return;
            }
            let n_bytes = (n as usize).min(buf.len());
            let wire = encode_sockaddr_wire(&addr, msg.msg_namelen);
            let w_addr = wire.len().min(addr_cap);
            let ok = read_native_slice_mut(data_ptr, n_bytes)
                .map(|d| d.copy_from_slice(&buf[..n_bytes]))
                .is_some()
                && read_native_slice_mut(addr_ptr, w_addr)
                    .map(|d| d.copy_from_slice(&wire[..w_addr]))
                    .is_some();
            self.ready.push_back(if ok {
                GuestCqe::new(sqe.user_data, n_bytes as i32, wire.len() as u32)
            } else {
                GuestCqe::err(sqe.user_data, RING_EFAULT)
            });
            return;
        }

        // SAFETY: `sockaddr_storage` and `msghdr` are POD.
        let mut addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
        let mut buf = vec![0u8; data_cap].into_boxed_slice();
        let mut iov = Box::new(libc::iovec {
            iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buf.len(),
        });
        // SAFETY: `libc::msghdr` is POD.
        let mut msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
        msg.msg_name = (&raw mut *addr).cast::<libc::c_void>();
        msg.msg_namelen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        msg.msg_iov = &raw mut *iov;
        msg.msg_iovlen = 1;
        let msg_ptr = &raw mut *msg;
        let io_id = self.alloc_io_id();
        // SAFETY: `addr`, `buf`, `iov`, `msg`, and `fd` stay pinned inside `pending_io`.
        if unsafe { self.ring.push_recvmsg(raw_fd, msg_ptr, 0, io_id) }.is_err() {
            let _ = self.ring.submit();
            // SAFETY: Retry after flushing SQEs.
            if unsafe { self.ring.push_recvmsg(raw_fd, msg_ptr, 0, io_id) }.is_err() {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
        }
        self.inflight_net_recvs += 1;
        self.pending_io.insert(
            io_id,
            NativePendingIo {
                user_data: sqe.user_data,
                target_handle: Some(handle),
                uses_caller_dma: false,
                is_net_send: false,
                is_net_recv: true,
                cancelled: false,
                kind: NativePendingIoKind::RecvMsg {
                    _fd: fd,
                    addr,
                    buf,
                    _iov: iov,
                    msg,
                    dst_addr_ptr: addr_ptr,
                    dst_addr_cap: addr_cap,
                    dst_data_ptr: data_ptr,
                },
            },
        );
    }

    pub(super) fn op_net_shutdown(&mut self, sqe: &NativeSqe) {
        let how = match sqe.flags {
            NET_SHUT_RD => libc::SHUT_RD,
            NET_SHUT_WR => libc::SHUT_WR,
            NET_SHUT_RDWR => libc::SHUT_RDWR,
            _ => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
        };
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, _, _, _) = match lock_unpoisoned(&self.caps).get_socket(handle, Rights::NET_CTL) {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let io_id = self.alloc_io_id();
        if self.ring.push_shutdown(fd.as_raw_fd(), how, io_id).is_ok() {
            self.pending_io.insert(
                io_id,
                NativePendingIo {
                    user_data: sqe.user_data,
                    target_handle: Some(handle),
                    uses_caller_dma: false,
                    is_net_send: false,
                    is_net_recv: false,
                    cancelled: false,
                    kind: NativePendingIoKind::Shutdown { _fd: fd },
                },
            );
        } else {
            // SAFETY: Valid owned socket fd.
            let rc = unsafe { libc::shutdown(fd.as_raw_fd(), how) };
            self.ready.push_back(if rc < 0 {
                os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
            } else {
                GuestCqe::ok(sqe.user_data, 0)
            });
        }
    }

    pub(super) fn op_net_sockopt(&mut self, sqe: &NativeSqe) {
        let (fd, _, _, _) = match lock_unpoisoned(&self.caps)
            .get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_CTL)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        let raw_fd = fd.as_raw_fd();
        let cqe = match sqe.flags {
            NET_SOCKOPT_SET => {
                if sqe.arg == NET_OPT_SO_ERROR {
                    GuestCqe::err(sqe.user_data, RING_EINVAL)
                } else if let Some(c) = self.op_net_multicast_set(raw_fd, sqe) {
                    c
                } else if let Some((level, optname)) = map_net_sockopt(sqe.arg) {
                    if sqe.len != 4 {
                        GuestCqe::err(sqe.user_data, RING_EINVAL)
                    } else if let Some(bytes) = read_native_slice(sqe.ptr, 4) {
                        let val = i32::from_le_bytes(bytes.try_into().unwrap());
                        // SAFETY: Valid socket fd and 4-byte `i32` option value.
                        let rc = unsafe {
                            libc::setsockopt(
                                raw_fd,
                                level,
                                optname,
                                (&raw const val).cast::<libc::c_void>(),
                                std::mem::size_of::<i32>() as libc::socklen_t,
                            )
                        };
                        if rc < 0 {
                            os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                        } else {
                            GuestCqe::ok(sqe.user_data, 0)
                        }
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                } else {
                    GuestCqe::err(sqe.user_data, RING_EINVAL)
                }
            }
            NET_SOCKOPT_GET => {
                if sqe.len != 4 {
                    GuestCqe::err(sqe.user_data, RING_EINVAL)
                } else if let Some((level, optname)) = map_net_sockopt(sqe.arg) {
                    let mut val: i32 = 0;
                    let mut optlen = std::mem::size_of::<i32>() as libc::socklen_t;
                    // SAFETY: Valid socket fd and writable `i32` buffer.
                    let rc = unsafe {
                        libc::getsockopt(
                            raw_fd,
                            level,
                            optname,
                            (&raw mut val).cast::<libc::c_void>(),
                            &raw mut optlen,
                        )
                    };
                    if rc < 0 {
                        os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                    } else if let Some(dst) = read_native_slice_mut(sqe.ptr, 4) {
                        dst.copy_from_slice(&val.to_le_bytes());
                        GuestCqe::ok(sqe.user_data, 4)
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                } else {
                    GuestCqe::err(sqe.user_data, RING_EINVAL)
                }
            }
            NET_SOCKOPT_LOCAL_ADDR | NET_SOCKOPT_PEER_ADDR => {
                // SAFETY: `sockaddr_storage` is POD.
                let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
                let mut slen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
                let rc = if sqe.flags == NET_SOCKOPT_LOCAL_ADDR {
                    // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                    unsafe {
                        libc::getsockname(
                            raw_fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut slen,
                        )
                    }
                } else {
                    // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                    unsafe {
                        libc::getpeername(
                            raw_fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut slen,
                        )
                    }
                };
                if rc < 0 {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                } else {
                    let wire = encode_sockaddr_wire(&storage, slen);
                    if wire.len() > sqe.len as usize {
                        GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, wire.len() as u32)
                    } else if let Some(dst) = read_native_slice_mut(sqe.ptr, wire.len()) {
                        dst.copy_from_slice(&wire);
                        GuestCqe::ok(sqe.user_data, wire.len() as u32)
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                }
            }
            _ => GuestCqe::err(sqe.user_data, RING_EINVAL),
        };
        self.ready.push_back(cqe);
    }

    fn op_net_multicast_set(&self, raw_fd: i32, sqe: &NativeSqe) -> Option<GuestCqe> {
        match sqe.arg {
            NET_OPT_IP_MULTICAST_IF => {
                if sqe.len != 4 {
                    return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
                }
                let Some(bytes) = read_native_slice(sqe.ptr, 4) else {
                    return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
                };
                let addr = libc::in_addr {
                    s_addr: u32::from_ne_bytes(bytes.try_into().unwrap()),
                };
                // SAFETY: Valid socket fd and initialized `in_addr`.
                let rc = unsafe {
                    libc::setsockopt(
                        raw_fd,
                        libc::IPPROTO_IP,
                        libc::IP_MULTICAST_IF,
                        (&raw const addr).cast::<libc::c_void>(),
                        std::mem::size_of::<libc::in_addr>() as libc::socklen_t,
                    )
                };
                Some(if rc < 0 {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                } else {
                    GuestCqe::ok(sqe.user_data, 0)
                })
            }
            NET_OPT_IP_ADD_MEMBERSHIP | NET_OPT_IP_DROP_MEMBERSHIP => {
                if sqe.len != 8 {
                    return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
                }
                let Some(bytes) = read_native_slice(sqe.ptr, 8) else {
                    return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
                };
                let mcast = Ipv4Addr::new(bytes[0], bytes[1], bytes[2], bytes[3]);
                if sqe.arg == NET_OPT_IP_ADD_MEMBERSHIP
                    && !check_multicast_policy(
                        lock_unpoisoned(&self.caps).net_policy(),
                        IpAddr::V4(mcast),
                    )
                {
                    return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
                }
                let mreq = libc::ip_mreq {
                    imr_multiaddr: libc::in_addr {
                        s_addr: u32::from_ne_bytes(bytes[0..4].try_into().unwrap()),
                    },
                    imr_interface: libc::in_addr {
                        s_addr: u32::from_ne_bytes(bytes[4..8].try_into().unwrap()),
                    },
                };
                let opt = if sqe.arg == NET_OPT_IP_ADD_MEMBERSHIP {
                    libc::IP_ADD_MEMBERSHIP
                } else {
                    libc::IP_DROP_MEMBERSHIP
                };
                // SAFETY: Valid socket fd and initialized `ip_mreq`.
                let rc = unsafe {
                    libc::setsockopt(
                        raw_fd,
                        libc::IPPROTO_IP,
                        opt,
                        (&raw const mreq).cast::<libc::c_void>(),
                        std::mem::size_of::<libc::ip_mreq>() as libc::socklen_t,
                    )
                };
                Some(if rc < 0 {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                } else {
                    GuestCqe::ok(sqe.user_data, 0)
                })
            }
            NET_OPT_IPV6_ADD_MEMBERSHIP | NET_OPT_IPV6_DROP_MEMBERSHIP => {
                if sqe.len != 20 {
                    return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
                }
                let Some(bytes) = read_native_slice(sqe.ptr, 20) else {
                    return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
                };
                let octets: [u8; 16] = bytes[0..16].try_into().unwrap();
                let mcast = Ipv6Addr::from(octets);
                if sqe.arg == NET_OPT_IPV6_ADD_MEMBERSHIP
                    && !check_multicast_policy(
                        lock_unpoisoned(&self.caps).net_policy(),
                        IpAddr::V6(mcast),
                    )
                {
                    return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
                }
                let mreq = libc::ipv6_mreq {
                    ipv6mr_multiaddr: libc::in6_addr { s6_addr: octets },
                    ipv6mr_interface: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
                };
                let opt = if sqe.arg == NET_OPT_IPV6_ADD_MEMBERSHIP {
                    libc::IPV6_ADD_MEMBERSHIP
                } else {
                    libc::IPV6_DROP_MEMBERSHIP
                };
                // SAFETY: Valid socket fd and initialized `ipv6_mreq`.
                let rc = unsafe {
                    libc::setsockopt(
                        raw_fd,
                        libc::IPPROTO_IPV6,
                        opt,
                        (&raw const mreq).cast::<libc::c_void>(),
                        std::mem::size_of::<libc::ipv6_mreq>() as libc::socklen_t,
                    )
                };
                Some(if rc < 0 {
                    os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
                } else {
                    GuestCqe::ok(sqe.user_data, 0)
                })
            }
            _ => None,
        }
    }

    pub(super) fn op_dns_resolve(&mut self, sqe: &NativeSqe) {
        if !lock_unpoisoned(&self.caps).net_policy().allow_dns {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
            return;
        }
        let Some([host_ptr, host_len, out_ptr, out_cap]) = read_desc4(sqe.ptr, sqe.len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        if host_len == 0 || host_len > 255 || sqe.arg > u64::from(u16::MAX) {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let Some(host_bytes) = read_native_slice(host_ptr, host_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let Ok(host_str) = std::str::from_utf8(host_bytes) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        const MAX_CONCURRENT_BLOCKING_OPS: usize = 16;
        if self.blocking_in_flight >= MAX_CONCURRENT_BLOCKING_OPS {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            return;
        }
        let host = host_str.to_owned();
        let port = sqe.arg as u16;
        let family = sqe.flags;
        let ud = sqe.user_data;
        let done_q = Arc::clone(&self.blocking_done);
        let ring_fd = self.ring.fd_handle();
        let spawn_res = std::thread::Builder::new()
            .name("sho-dns".to_owned())
            .spawn(move || {
                let item = match resolve_dns_blocking(&host, port, family, out_cap) {
                    Ok((data, count)) => NativeBlockingDone {
                        user_data: ud,
                        dst_ptr: out_ptr,
                        status: data.len() as i32,
                        aux: count,
                        data,
                    },
                    Err(BlockingReadError::Errno(errno)) => {
                        let cqe = os_errno_to_cqe(ud, errno);
                        NativeBlockingDone {
                            user_data: ud,
                            dst_ptr: out_ptr,
                            data: Vec::new(),
                            status: cqe.status,
                            aux: cqe.aux,
                        }
                    }
                    Err(BlockingReadError::BufferTooSmall(need)) => NativeBlockingDone {
                        user_data: ud,
                        dst_ptr: out_ptr,
                        data: Vec::new(),
                        status: RING_EBUFFER_TOO_SMALL,
                        aux: need as u32,
                    },
                };
                lock_unpoisoned(&done_q).push_back(item);
                let _ = send_msg_ring_wakeup(ring_fd.as_raw_fd(), 0, NATIVE_WAKE_TAG);
            });
        match spawn_res {
            Ok(_) => {
                self.blocking_in_flight += 1;
            }
            Err(_) => {
                self.ready.push_back(GuestCqe::err(ud, RING_ELIMIT));
            }
        }
    }

    pub(super) fn op_proc_info(&mut self, sqe: &NativeSqe) {
        let table = lock_unpoisoned(&self.caps);
        let cqe = match sqe.flags {
            PROC_INFO_ARGV => {
                if let Some(argv) = table.argv() {
                    let mut buf = Vec::new();
                    for a in argv {
                        buf.extend_from_slice(a.as_bytes());
                        buf.push(0);
                    }
                    let count = argv.len() as u32;
                    if buf.len() > sqe.len as usize {
                        GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, buf.len() as u32)
                    } else if let Some(dst) = read_native_slice_mut(sqe.ptr, buf.len()) {
                        dst.copy_from_slice(&buf);
                        GuestCqe::new(sqe.user_data, buf.len() as i32, count)
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                } else {
                    GuestCqe::err(sqe.user_data, RING_EPERM)
                }
            }
            PROC_INFO_ENV => {
                if let Some(env) = table.env() {
                    let mut buf = Vec::new();
                    for (k, v) in env {
                        buf.extend_from_slice(k.as_bytes());
                        buf.push(b'=');
                        buf.extend_from_slice(v.as_bytes());
                        buf.push(0);
                    }
                    let count = env.len() as u32;
                    if buf.len() > sqe.len as usize {
                        GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, buf.len() as u32)
                    } else if let Some(dst) = read_native_slice_mut(sqe.ptr, buf.len()) {
                        dst.copy_from_slice(&buf);
                        GuestCqe::new(sqe.user_data, buf.len() as i32, count)
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                } else {
                    GuestCqe::err(sqe.user_data, RING_EPERM)
                }
            }
            PROC_INFO_CWD => {
                if let Some(cwd) = table.cwd() {
                    let bytes = cwd.as_bytes();
                    if bytes.len() > sqe.len as usize {
                        GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, bytes.len() as u32)
                    } else if let Some(dst) = read_native_slice_mut(sqe.ptr, bytes.len()) {
                        dst.copy_from_slice(bytes);
                        GuestCqe::new(sqe.user_data, bytes.len() as i32, bytes.len() as u32)
                    } else {
                        GuestCqe::err(sqe.user_data, RING_EFAULT)
                    }
                } else {
                    GuestCqe::err(sqe.user_data, RING_EPERM)
                }
            }
            PROC_INFO_STDIO => {
                let mut out = [0u8; 12];
                out[0..4].copy_from_slice(
                    &table
                        .stdin_handle()
                        .map_or(0u32, CapHandle::raw)
                        .to_le_bytes(),
                );
                out[4..8].copy_from_slice(
                    &table
                        .stdout_handle()
                        .map_or(0u32, CapHandle::raw)
                        .to_le_bytes(),
                );
                out[8..12].copy_from_slice(
                    &table
                        .stderr_handle()
                        .map_or(0u32, CapHandle::raw)
                        .to_le_bytes(),
                );
                if sqe.len < 12 {
                    GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, 12)
                } else if let Some(dst) = read_native_slice_mut(sqe.ptr, 12) {
                    dst.copy_from_slice(&out);
                    GuestCqe::ok(sqe.user_data, 12)
                } else {
                    GuestCqe::err(sqe.user_data, RING_EFAULT)
                }
            }
            _ => GuestCqe::err(sqe.user_data, RING_EINVAL),
        };
        self.ready.push_back(cqe);
    }

    pub(super) fn op_proc_spawn(&mut self, sqe: &NativeSqe) {
        let Some(
            [
                prog_ptr,
                prog_len,
                argv_ptr,
                argv_len,
                env_ptr,
                env_len,
                _cwd_ptr,
                cwd_len,
                out_ptr,
                out_len,
            ],
        ) = read_desc10(sqe.ptr, sqe.len)
        else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };

        let pipe_stdin = (sqe.flags & PROC_SPAWN_PIPE_STDIN) != 0;
        let pipe_stdout = (sqe.flags & PROC_SPAWN_PIPE_STDOUT) != 0;
        let pipe_stderr = (sqe.flags & PROC_SPAWN_PIPE_STDERR) != 0;
        let inherit_stdin = (sqe.flags & PROC_SPAWN_INHERIT_STDIN) != 0;
        let inherit_stdout = (sqe.flags & PROC_SPAWN_INHERIT_STDOUT) != 0;
        let inherit_stderr = (sqe.flags & PROC_SPAWN_INHERIT_STDERR) != 0;
        if (pipe_stdin && inherit_stdin)
            || (pipe_stdout && inherit_stdout)
            || (pipe_stderr && inherit_stderr)
        {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let inherit_env = (sqe.flags & PROC_SPAWN_INHERIT_ENV) != 0;
        let ipc_channel = (sqe.flags & PROC_SPAWN_IPC_CHANNEL) != 0;
        let required_out = if ipc_channel { 24 } else { 20 };

        if prog_len == 0 || prog_len > 4096 || argv_len > 65_536 || env_len > 65_536 || cwd_len != 0
        {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        if out_len < required_out {
            self.ready.push_back(GuestCqe::new(
                sqe.user_data,
                RING_EBUFFER_TOO_SMALL,
                required_out as u32,
            ));
            return;
        }
        let Some(prog_bytes) = read_native_slice(prog_ptr, prog_len) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let Ok(prog_str) = std::str::from_utf8(prog_bytes) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };
        let Ok(prog_cstr) = CString::new(prog_bytes) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        };

        let needed_fds = 1
            + usize::from(pipe_stdin)
            + usize::from(pipe_stdout)
            + usize::from(pipe_stderr)
            + usize::from(ipc_channel);
        let (cwd_fd, domain_env, inh_in, inh_out, inh_err) = {
            let table = lock_unpoisoned(&self.caps);
            if !table
                .proc_policy()
                .allows_program(std::path::Path::new(prog_str))
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                return;
            }
            if table.active_child_count() >= table.proc_policy().max_children
                || table.open_fd_count().saturating_add(needed_fds) > table.max_open_fds()
            {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                return;
            }
            let cwd_fd = if sqe.handle != 0 {
                match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_OPEN) {
                    Ok((fd, _, _)) => Some(fd),
                    Err(e) => {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                        return;
                    }
                }
            } else {
                None
            };
            let dom_env = if env_len == 0 && inherit_env {
                table.env().map(|s| s.to_vec())
            } else {
                None
            };
            let inh_in = if inherit_stdin {
                table
                    .stdin_handle()
                    .and_then(|h| table.get_stream_fd(h, Rights::FS_READ).ok())
                    .map(|(fd, _)| fd)
            } else {
                None
            };
            let inh_out = if inherit_stdout {
                table
                    .stdout_handle()
                    .and_then(|h| table.get_stream_fd(h, Rights::FS_WRITE).ok())
                    .map(|(fd, _)| fd)
            } else {
                None
            };
            let inh_err = if inherit_stderr {
                table
                    .stderr_handle()
                    .and_then(|h| table.get_stream_fd(h, Rights::FS_WRITE).ok())
                    .map(|(fd, _)| fd)
            } else {
                None
            };
            (cwd_fd, dom_env, inh_in, inh_out, inh_err)
        };

        let args = if argv_len > 0 {
            let Some(ab) = read_native_slice(argv_ptr, argv_len) else {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                return;
            };
            match parse_nul_cstrings(ab, 256) {
                Ok(v) => v,
                Err(()) => {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                    return;
                }
            }
        } else {
            Vec::new()
        };

        let mut env = if env_len > 0 {
            let Some(eb) = read_native_slice(env_ptr, env_len) else {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
                return;
            };
            let Ok(parsed) = parse_nul_cstrings(eb, 256) else {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            };
            let table = lock_unpoisoned(&self.caps);
            for entry in &parsed {
                let Ok(s) = entry.to_str() else {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                    return;
                };
                let Some((k, v)) = s.split_once('=') else {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                    return;
                };
                if k.is_empty() {
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                    return;
                }
                if !table.proc_policy().allows_env_key(k) {
                    let inherited_exact = table
                        .env()
                        .is_some_and(|list| list.iter().any(|(ek, ev)| ek == k && ev == v));
                    if !inherited_exact {
                        self.ready
                            .push_back(GuestCqe::err(sqe.user_data, RING_EPERM));
                        return;
                    }
                }
            }
            parsed
        } else if let Some(dom_env) = domain_env {
            let mut out = Vec::with_capacity(dom_env.len());
            for (k, v) in dom_env {
                if let Ok(c) = CString::new(format!("{k}={v}")) {
                    out.push(c);
                }
            }
            out
        } else {
            Vec::new()
        };

        if ipc_channel {
            env.retain(|e| !e.as_bytes().starts_with(b"NODE_CHANNEL_FD="));
            env.push(CString::new("NODE_CHANNEL_FD=3").expect("valid CString"));
        }

        let stdin_mode = if pipe_stdin {
            StdioMode::Pipe
        } else if let Some(ref f) = inh_in {
            StdioMode::Inherit(f.as_raw_fd())
        } else {
            StdioMode::Null
        };
        let stdout_mode = if pipe_stdout {
            StdioMode::Pipe
        } else if let Some(ref f) = inh_out {
            StdioMode::Inherit(f.as_raw_fd())
        } else {
            StdioMode::Null
        };
        let stderr_mode = if pipe_stderr {
            StdioMode::Pipe
        } else if let Some(ref f) = inh_err {
            StdioMode::Inherit(f.as_raw_fd())
        } else {
            StdioMode::Null
        };

        let spawned = match spawn_child_with_pidfd(
            &prog_cstr,
            &args,
            &env,
            cwd_fd.as_ref().map(|f| f.as_raw_fd()),
            stdin_mode,
            stdout_mode,
            stderr_mode,
            ipc_channel,
        ) {
            Ok(s) => s,
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
        };

        let mut inserted: Vec<CapHandle> = Vec::with_capacity(5);
        let mut table = lock_unpoisoned(&self.caps);
        let proc_h =
            match table.insert_process_fd_or_return(spawned.pidfd, spawned.pid, Rights::PROC_ALL) {
                Ok(h) => h,
                Err((e, pidfd)) => {
                    drop(table);
                    kill_and_reap_pidfd(pidfd.as_raw_fd());
                    self.ready
                        .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                    return;
                }
            };
        inserted.push(proc_h);
        let mut insert_pipe = |opt_fd: Option<OwnedFd>, rights: Rights| -> Result<u32, CapError> {
            match opt_fd {
                Some(f) => {
                    let h = table.insert_pipe_fd(f, rights)?;
                    inserted.push(h);
                    Ok(h.raw())
                }
                None => Ok(0),
            }
        };
        let pipes = (|| -> Result<(u32, u32, u32, u32), CapError> {
            let i = insert_pipe(spawned.stdin_pipe, Rights::FS_WRITE)?;
            let o = insert_pipe(spawned.stdout_pipe, Rights::FS_READ)?;
            let e = insert_pipe(spawned.stderr_pipe, Rights::FS_READ)?;
            let ipc = insert_pipe(spawned.ipc_pipe, Rights::FS_READ.union(Rights::FS_WRITE))?;
            Ok((i, o, e, ipc))
        })();
        let (stdin_h, stdout_h, stderr_h, ipc_h) = match pipes {
            Ok(v) => v,
            Err(e) => {
                for h in inserted.into_iter().rev() {
                    let _ = table.revoke(h);
                }
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        drop(table);

        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&proc_h.raw().to_le_bytes());
        out[4..8].copy_from_slice(&(spawned.pid as u32).to_le_bytes());
        out[8..12].copy_from_slice(&stdin_h.to_le_bytes());
        out[12..16].copy_from_slice(&stdout_h.to_le_bytes());
        out[16..20].copy_from_slice(&stderr_h.to_le_bytes());
        out[20..24].copy_from_slice(&ipc_h.to_le_bytes());
        if let Some(dst) = read_native_slice_mut(out_ptr, required_out) {
            dst.copy_from_slice(&out[..required_out]);
            self.ready
                .push_back(GuestCqe::ok(sqe.user_data, proc_h.raw()));
        } else {
            let mut table = lock_unpoisoned(&self.caps);
            for h in inserted.into_iter().rev() {
                let _ = table.revoke(h);
            }
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }

    pub(super) fn op_proc_wait(&mut self, sqe: &NativeSqe) {
        let handle = CapHandle::from_raw(sqe.handle);
        let (fd, reaped) = match lock_unpoisoned(&self.caps).get_process(handle, Rights::PROC_WAIT)
        {
            Ok((fd, _, reaped)) => (fd, reaped),
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        match reap_pidfd_nonblocking(fd.as_raw_fd()) {
            Ok(Some(raw_status)) => {
                reaped.store(true, Ordering::Release);
                let _ = lock_unpoisoned(&self.caps).revoke(handle);
                self.ready
                    .push_back(GuestCqe::ok(sqe.user_data, raw_status as u32));
                return;
            }
            Err(errno) => {
                self.ready.push_back(os_errno_to_cqe(sqe.user_data, errno));
                return;
            }
            Ok(None) => {}
        }
        let io_id = self.alloc_io_id();
        if self
            .ring
            .push_poll_add(fd.as_raw_fd(), libc::POLLIN as u32, io_id)
            .is_err()
        {
            let _ = self.ring.submit();
            if self
                .ring
                .push_poll_add(fd.as_raw_fd(), libc::POLLIN as u32, io_id)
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
                kind: NativePendingIoKind::ProcWait {
                    proc_handle: handle,
                    fd,
                    reaped,
                },
            },
        );
    }

    pub(super) fn op_proc_kill(&mut self, sqe: &NativeSqe) {
        if sqe.arg > 64 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let sig = sqe.arg as i32;
        let (fd, _, _) = match lock_unpoisoned(&self.caps)
            .get_process(CapHandle::from_raw(sqe.handle), Rights::PROC_KILL)
        {
            Ok(v) => v,
            Err(e) => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                return;
            }
        };
        self.ready
            .push_back(match pidfd_send_signal(fd.as_raw_fd(), sig) {
                Ok(()) => GuestCqe::ok(sqe.user_data, 0),
                Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
            });
    }

    pub(super) fn op_clock_now(&mut self, sqe: &NativeSqe) {
        if sqe.len < 8 {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
            return;
        }
        let bytes: [u8; 8] = match sqe.flags {
            0 => {
                let ms = match SystemTime::now().duration_since(UNIX_EPOCH) {
                    Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
                    Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
                };
                ms.to_le_bytes()
            }
            CLOCK_REALTIME_NS => {
                let ns = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0u64, |d| d.as_nanos().min(u64::MAX as u128) as u64);
                ns.to_le_bytes()
            }
            CLOCK_MONOTONIC_NS => {
                let mut ts = libc::timespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                };
                // SAFETY: Valid `timespec` pointer for `clock_gettime`.
                unsafe {
                    libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts);
                }
                let ns = (ts.tv_sec.max(0) as u64)
                    .saturating_mul(1_000_000_000)
                    .saturating_add(ts.tv_nsec.max(0) as u64);
                ns.to_le_bytes()
            }
            CLOCK_REALTIME_RES | CLOCK_MONOTONIC_RES => 1u64.to_le_bytes(),
            _ => {
                self.ready
                    .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
                return;
            }
        };
        if let Some(dst) = read_native_slice_mut(sqe.ptr, 8) {
            dst.copy_from_slice(&bytes);
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 8));
        } else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }

    pub(super) fn op_random_bytes(&mut self, sqe: &NativeSqe) {
        let Some(dst) = read_native_slice_mut(sqe.ptr, sqe.len as usize) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        let st = self.random_bytes(dst);
        self.ready.push_back(GuestCqe::new(sqe.user_data, st, 0));
    }

    pub(super) fn op_log(&mut self, sqe: &NativeSqe) {
        let Some(bytes) = read_native_slice(sqe.ptr, sqe.len as usize) else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
            return;
        };
        if let Ok(s) = std::str::from_utf8(bytes) {
            self.log(s);
            self.ready.push_back(GuestCqe::ok(sqe.user_data, 0));
        } else {
            self.ready
                .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    }
}
