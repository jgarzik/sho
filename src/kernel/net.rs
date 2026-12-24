use super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::io_ctx::{
    CompletedIo, DomainRingState, IoOpResources, read_guest_bytes_checked, submit_blocking_dns_io,
    submit_worker_io,
};
use super::ring::validate_guest_range;
use super::{
    GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_INET6,
    NET_AF_UNIX, NET_MSG_ADDR, NET_OPT_BROADCAST, NET_OPT_IP_ADD_MEMBERSHIP,
    NET_OPT_IP_DROP_MEMBERSHIP, NET_OPT_IP_MULTICAST_IF, NET_OPT_IP_MULTICAST_LOOP,
    NET_OPT_IP_MULTICAST_TTL, NET_OPT_IP_TTL, NET_OPT_IPV6_ADD_MEMBERSHIP,
    NET_OPT_IPV6_DROP_MEMBERSHIP, NET_OPT_IPV6_MULTICAST_HOPS, NET_OPT_IPV6_MULTICAST_IF,
    NET_OPT_IPV6_MULTICAST_LOOP, NET_OPT_IPV6_UNICAST_HOPS, NET_OPT_IPV6_V6ONLY, NET_OPT_KEEPALIVE,
    NET_OPT_NODELAY, NET_OPT_RCVBUF, NET_OPT_REUSEADDR, NET_OPT_REUSEPORT, NET_OPT_SNDBUF,
    NET_OPT_SO_ERROR, NET_OPT_TCP_KEEPCNT, NET_OPT_TCP_KEEPIDLE, NET_OPT_TCP_KEEPINTVL,
    NET_RECV_NONBLOCK, NET_SEND_NONBLOCK, NET_SHUT_RD, NET_SHUT_RDWR, NET_SHUT_WR, NET_SOCK_DGRAM,
    NET_SOCK_STREAM, NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR,
    NET_SOCKOPT_SET, RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_EPERM,
};
use crate::io::{
    BlockingReadError, MAX_SOCKADDR_WIRE_BYTES, decode_sockaddr_wire, encode_sockaddr_wire,
    resolve_dns_blocking,
};
use crate::ipc::{CapHandle, CapTable, NetPolicy, Rights, lock_unpoisoned};
use crate::runtime::{FUEL_BYTES_PER_UNIT, HostCaller};
use crate::trap::Trap;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::{Arc, Mutex};

pub(super) fn handle_guest_net_socket(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let family_code = sqe.flags & 0xff;
    let type_code = sqe.flags & 0xff00;
    let domain = match family_code {
        NET_AF_INET => libc::AF_INET,
        NET_AF_INET6 => libc::AF_INET6,
        NET_AF_UNIX => libc::AF_UNIX,
        _ => {
            return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };
    let sock_type = match type_code {
        NET_SOCK_STREAM => libc::SOCK_STREAM,
        NET_SOCK_DGRAM => libc::SOCK_DGRAM,
        _ => {
            return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };
    let rights = {
        let table = lock_unpoisoned(caps);
        let policy = table.net_policy();
        if !policy.allows_socket(domain, sock_type) {
            return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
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
    let protocol = match (domain, sock_type, sqe.arg) {
        (_, _, 0) => 0,
        (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM, p) if p == libc::IPPROTO_TCP as u64 => {
            libc::IPPROTO_TCP
        }
        (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM, p) if p == libc::IPPROTO_UDP as u64 => {
            libc::IPPROTO_UDP
        }
        _ => {
            return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };
    let fd_guard = match lock_unpoisoned(caps).reserve_fd_quota() {
        Ok(g) => g,
        Err(e) => return Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };
    // Keep sockets blocking (`SOCK_CLOEXEC` only, no `SOCK_NONBLOCK`) so Linux
    // `io_uring` internally arms poll and completes `CONNECT`/`ACCEPT`/`SEND`/`RECV`
    // asynchronously instead of immediately returning `-EAGAIN`/`-EINPROGRESS`.
    let os_type = sock_type | libc::SOCK_CLOEXEC;
    let resources = IoOpResources::Socket {
        domain,
        sock_type,
        rights,
        fd_guard,
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        None,
        None,
        resources,
        |ring, _, io_id| ring.push_socket(domain, os_type, protocol, io_id),
    )
    .err()
}

/// Ensures an unbound IPv4/IPv6 UDP (`SOCK_DGRAM`) socket cannot silently auto-bind
/// to `0.0.0.0:ephemeral` / `[::]:ephemeral` in violation of `NetPolicy::allows_ip_bind`.
pub(super) fn ensure_udp_bound_within_policy(
    caps: &Arc<Mutex<CapTable>>,
    handle: CapHandle,
    raw_fd: RawFd,
    domain: i32,
    sock_type: i32,
    bound: bool,
) -> Result<(), i32> {
    if bound
        || sock_type != libc::SOCK_DGRAM
        || (domain != libc::AF_INET && domain != libc::AF_INET6)
    {
        return Ok(());
    }
    let (unspec_ip, loopback_ip) = if domain == libc::AF_INET {
        (
            std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        )
    } else {
        (
            std::net::IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED),
            std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
        )
    };
    let (allows_unspec, allows_loopback) = {
        let table = lock_unpoisoned(caps);
        let pol = table.net_policy();
        (
            pol.allows_ip_bind(false, unspec_ip, 0),
            pol.allows_ip_bind(false, loopback_ip, 0),
        )
    };
    if allows_unspec {
        lock_unpoisoned(caps).mark_socket_bound(handle);
        return Ok(());
    }
    if !allows_loopback {
        return Err(libc::EPERM);
    }
    // Explicitly bind to loopback:0 so Linux cannot auto-bind to wildcard `0.0.0.0` / `::`.
    let rc = if domain == libc::AF_INET {
        let sa = libc::sockaddr_in {
            sin_family: libc::AF_INET as libc::sa_family_t,
            sin_port: 0,
            sin_addr: libc::in_addr {
                s_addr: u32::from_ne_bytes([127, 0, 0, 1]),
            },
            sin_zero: [0; 8],
        };
        // SAFETY: Valid IPv4 socket fd and initialized `sockaddr_in`.
        unsafe {
            libc::bind(
                raw_fd,
                (&raw const sa).cast::<libc::sockaddr>(),
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        }
    } else {
        let sa = libc::sockaddr_in6 {
            sin6_family: libc::AF_INET6 as libc::sa_family_t,
            sin6_port: 0,
            sin6_flowinfo: 0,
            sin6_addr: libc::in6_addr {
                s6_addr: std::net::Ipv6Addr::LOCALHOST.octets(),
            },
            sin6_scope_id: 0,
        };
        // SAFETY: Valid IPv6 socket fd and initialized `sockaddr_in6`.
        unsafe {
            libc::bind(
                raw_fd,
                (&raw const sa).cast::<libc::sockaddr>(),
                std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
            )
        }
    };
    if rc < 0 {
        return Err(crate::io::last_errno());
    }
    lock_unpoisoned(caps).mark_socket_bound(handle);
    Ok(())
}

pub(super) fn handle_guest_net_bind(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> GuestCqe {
    let addr_len = sqe.len as usize;
    if addr_len == 0 || addr_len > MAX_SOCKADDR_WIRE_BYTES {
        return GuestCqe::err(sqe.user_data, RING_EINVAL);
    }
    let Some(addr_bytes) = read_guest_bytes_checked(caller, sqe.ptr, addr_len) else {
        return GuestCqe::err(sqe.user_data, RING_EFAULT);
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return os_errno_to_cqe(sqe.user_data, errno),
    };
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _unix_parent) = {
        let table = lock_unpoisoned(caps);
        let (fd, _domain, sock_type, _bound) = match table.get_socket(handle, Rights::NET_BIND) {
            Ok(v) => v,
            Err(e) => {
                return GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0);
            }
        };
        let unix_parent =
            match decoded.check_bind(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return GuestCqe::err(sqe.user_data, RING_EPERM);
                }
                Err(errno) => return os_errno_to_cqe(sqe.user_data, errno),
            };
        (fd, unix_parent)
    };
    // SAFETY: Valid owned socket fd, pinned `_unix_parent` (if prefix-confined AF_UNIX),
    // and initialized `sockaddr_storage` of length `decoded.len`.
    let rc = unsafe {
        libc::bind(
            fd.as_raw_fd(),
            (&raw const decoded.storage).cast::<libc::sockaddr>(),
            decoded.len,
        )
    };
    if rc < 0 {
        os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
    } else {
        lock_unpoisoned(caps).mark_socket_bound(handle);
        GuestCqe::ok(sqe.user_data, 0)
    }
}

pub(super) fn handle_guest_net_listen(caps: &Arc<Mutex<CapTable>>, sqe: &GuestSqe) -> GuestCqe {
    let (fd, bound) = match lock_unpoisoned(caps)
        .get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_ACCEPT)
    {
        Ok((fd, _, _, bound)) => (fd, bound),
        Err(e) => {
            return GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0);
        }
    };
    if !bound {
        return GuestCqe::err(sqe.user_data, RING_EPERM);
    }
    let backlog = if sqe.arg == 0 {
        128
    } else {
        (sqe.arg.min(4096)) as i32
    };
    // SAFETY: Valid owned socket fd.
    let rc = unsafe { libc::listen(fd.as_raw_fd(), backlog) };
    if rc < 0 {
        os_errno_to_cqe(sqe.user_data, crate::io::last_errno())
    } else {
        GuestCqe::ok(sqe.user_data, 0)
    }
}

pub(super) fn handle_guest_net_accept(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, domain, sock_type, _bound) =
        match lock_unpoisoned(caps).get_socket(handle, Rights::NET_ACCEPT) {
            Ok(v) => v,
            Err(e) => {
                return Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0));
            }
        };
    let raw_fd = fd.as_raw_fd();
    let accept_flags = libc::SOCK_CLOEXEC as u32;
    let multishot = (sqe.flags & NET_ACCEPT_MULTISHOT) != 0;
    if multishot {
        let resources = IoOpResources::MultishotAccept {
            _fd: fd,
            domain,
            sock_type,
        };
        return submit_worker_io(
            ring_state,
            caps,
            sqe.user_data,
            Some(handle),
            None,
            resources,
            |ring, _, io_id| {
                // SAFETY: Multishot accept passes null addr/addrlen and `_fd` stays pinned.
                unsafe {
                    ring.push_accept(
                        raw_fd,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        accept_flags,
                        true,
                        io_id,
                    )
                }
            },
        )
        .err();
    }
    if sqe.len > 0 && !validate_guest_range(caller, sqe.ptr, sqe.len as usize) {
        return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    let fd_guard = match lock_unpoisoned(caps).reserve_fd_quota() {
        Ok(g) => g,
        Err(e) => return Some(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };
    // SAFETY: `sockaddr_storage` is POD.
    let addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
    let addr_len = Box::new(std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t);
    let resources = IoOpResources::Accept {
        _fd: fd,
        domain,
        sock_type,
        addr,
        addr_len,
        dst_addr_ptr: sqe.ptr,
        dst_addr_cap: sqe.len,
        fd_guard,
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::Accept { addr, addr_len, .. } = res else {
                unreachable!()
            };
            // SAFETY: `addr`, `addr_len`, and `_fd` remain pinned in `in_flight` until CQE.
            unsafe {
                ring.push_accept(
                    raw_fd,
                    (&raw mut **addr).cast::<libc::sockaddr>(),
                    &raw mut **addr_len,
                    accept_flags,
                    false,
                    io_id,
                )
            }
        },
    )
    .err()
}

pub(super) fn handle_guest_net_connect(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let addr_len = sqe.len as usize;
    let handle = CapHandle::from_raw(sqe.handle);
    if addr_len == 0 {
        // `len == 0` on a `SOCK_DGRAM` socket disconnects its peer via `AF_UNSPEC`.
        let (fd, sock_type) = {
            let table = lock_unpoisoned(caps);
            match table.get_socket(handle, Rights::NET_CONNECT) {
                Ok((fd, _, sock_type, _)) => (fd, sock_type),
                Err(e) => {
                    return Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0));
                }
            }
        };
        if sock_type != libc::SOCK_DGRAM {
            return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
        // SAFETY: `sockaddr` is POD; `AF_UNSPEC` disconnects a datagram socket peer.
        let mut unspec: libc::sockaddr = unsafe { std::mem::zeroed() };
        unspec.sa_family = libc::AF_UNSPEC as libc::sa_family_t;
        // SAFETY: Valid UDP socket fd and initialized `sockaddr` with `AF_UNSPEC`.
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
                return Some(os_errno_to_cqe(sqe.user_data, errno));
            }
        }
        return Some(GuestCqe::ok(sqe.user_data, 0));
    }
    if addr_len > MAX_SOCKADDR_WIRE_BYTES {
        return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let Some(addr_bytes) = read_guest_bytes_checked(caller, sqe.ptr, addr_len) else {
        return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
    };
    let (fd, domain, sock_type, bound, unix_parent) = {
        let table = lock_unpoisoned(caps);
        let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_CONNECT) {
            Ok(v) => v,
            Err(e) => {
                return Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0));
            }
        };
        let unix_parent =
            match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
                }
                Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
            };
        (fd, domain, sock_type, bound, unix_parent)
    };
    let raw_fd = fd.as_raw_fd();
    if let Err(errno) =
        ensure_udp_bound_within_policy(caps, handle, raw_fd, domain, sock_type, bound)
    {
        return Some(os_errno_to_cqe(sqe.user_data, errno));
    }
    let addr_len = decoded.len;
    let resources = IoOpResources::Connect {
        _fd: fd,
        _unix_parent: unix_parent,
        _addr: Box::new(decoded.storage),
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::Connect { _addr, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_addr`, `_unix_parent`, and `_fd` remain pinned in `in_flight` until CQE.
            unsafe {
                ring.push_connect(
                    raw_fd,
                    (&raw const **_addr).cast::<libc::sockaddr>(),
                    addr_len,
                    io_id,
                )
            }
        },
    )
    .err()
}

pub(super) fn handle_guest_net_send(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
    let nonblock_only = (sqe.flags & NET_SEND_NONBLOCK) != 0;
    if !with_addr {
        let (fd, _, _, _) = match lock_unpoisoned(caps).get_socket(handle, Rights::NET_SEND) {
            Ok(v) => v,
            Err(e) => {
                return Ok(Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0)));
            }
        };
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
        }
        let raw_fd = fd.as_raw_fd();

        // Fast path: when no earlier async send is pending on this socket, try
        // a direct non-blocking `send(MSG_DONTWAIT | MSG_NOSIGNAL)` straight
        // from guest memory before allocating `io_uring` state.
        let mut fuel_charged = false;
        if !lock_unpoisoned(ring_state).has_pending_net_send(handle) {
            if !validate_guest_range(caller, sqe.ptr, len) {
                return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
            }
            // Charge fuel BEFORE transmitting bytes on the wire so an
            // out-of-fuel domain traps without performing network side effects.
            caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            fuel_charged = true;
            let Ok(ptr) = caller.guest_ptr(sqe.ptr, len) else {
                return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
            };
            // SAFETY: `ptr` points to `[sqe.ptr, sqe.ptr + len)` in committed
            // linear memory and the guest fiber is paused inside `ring_enter`.
            let n = unsafe {
                libc::send(
                    raw_fd,
                    ptr.cast::<libc::c_void>(),
                    len,
                    libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                )
            };
            if n >= 0 {
                return Ok(Some(GuestCqe::new(sqe.user_data, n as i32, 0)));
            }
            let errno = crate::io::last_errno();
            if errno == libc::EAGAIN || errno == libc::EWOULDBLOCK || errno == libc::EINTR {
                if nonblock_only {
                    return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EAGAIN)));
                }
            } else {
                return Ok(Some(os_errno_to_cqe(sqe.user_data, errno)));
            }
        } else if nonblock_only {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EAGAIN)));
        }

        let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        };
        let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
        };
        if !fuel_charged {
            caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        }
        let resources = IoOpResources::Send {
            _fd: fd,
            _mem: mem_pin,
        };
        return Ok(submit_worker_io(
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
                    ring.push_send(
                        raw_fd,
                        guest_ptr.cast_const(),
                        len as u32,
                        libc::MSG_NOSIGNAL as u32,
                        io_id,
                    )
                }
            },
        )
        .err());
    }

    // Unconnected `sendto` via 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor.
    if sqe.len != 16 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let addr_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let addr_len_b = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let data_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let data_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if addr_len_b == 0 || addr_len_b > MAX_SOCKADDR_WIRE_BYTES {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    if data_len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    }
    if !validate_guest_range(caller, addr_ptr, addr_len_b)
        || !validate_guest_range(caller, data_ptr, data_len)
    {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(data_len) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    };
    caller.consume_fuel(data_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let (Some(addr_bytes), Some(data_bytes)) = (
        read_guest_bytes_checked(caller, addr_ptr, addr_len_b),
        read_guest_bytes_checked(caller, data_ptr, data_len),
    ) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let (fd, domain, sock_type, bound, unix_parent) = {
        let table = lock_unpoisoned(caps);
        let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_SEND) {
            Ok(v) => v,
            Err(e) => {
                return Ok(Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0)));
            }
        };
        let unix_parent =
            match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return Ok(Some(GuestCqe::err(sqe.user_data, RING_EPERM)));
                }
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
        (fd, domain, sock_type, bound, unix_parent)
    };
    let raw_fd = fd.as_raw_fd();
    if let Err(errno) =
        ensure_udp_bound_within_policy(caps, handle, raw_fd, domain, sock_type, bound)
    {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, errno)));
    }
    let sa_len = decoded.len;
    // SAFETY: `iovec` and `msghdr` are POD and wired to stable heap allocations in `push_fn`.
    let iov = Box::new(unsafe { std::mem::zeroed::<libc::iovec>() });
    // SAFETY: `libc::msghdr` is a plain C struct valid when zero-initialized.
    let msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
    let resources = IoOpResources::SendMsg {
        _fd: fd,
        _unix_parent: unix_parent,
        _addr: Box::new(decoded.storage),
        _buf: data_bytes.into_boxed_slice(),
        _iov: iov,
        _msg: msg,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::SendMsg {
                _addr,
                _buf,
                _iov,
                _msg,
                ..
            } = res
            else {
                unreachable!()
            };
            _iov.iov_base = _buf.as_mut_ptr().cast::<libc::c_void>();
            _iov.iov_len = _buf.len();
            _msg.msg_name = (&raw mut **_addr).cast::<libc::c_void>();
            _msg.msg_namelen = sa_len;
            _msg.msg_iov = &raw mut **_iov;
            _msg.msg_iovlen = 1;
            // SAFETY: All inner allocations are heap-pinned in `in_flight` until CQE.
            unsafe {
                ring.push_sendmsg(raw_fd, &raw const **_msg, libc::MSG_NOSIGNAL as u32, io_id)
            }
        },
    )
    .err())
}

pub(super) fn handle_guest_net_recv(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    if (sqe.flags & !(NET_MSG_ADDR | NET_RECV_NONBLOCK)) != 0 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _, _, _) = match lock_unpoisoned(caps).get_socket(handle, Rights::NET_RECV) {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0)));
        }
    };
    let raw_fd = fd.as_raw_fd();
    let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
    let nonblock = (sqe.flags & NET_RECV_NONBLOCK) != 0;
    if !with_addr {
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
        }
        if nonblock {
            if !validate_guest_range(caller, sqe.ptr, len) {
                return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
            }
            if lock_unpoisoned(ring_state).has_pending_net_recv(handle) {
                return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EAGAIN)));
            }
            caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            let Ok(ptr) = caller.guest_ptr_mut(sqe.ptr, len) else {
                return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
            };
            // SAFETY: `ptr` points to `[sqe.ptr, sqe.ptr + len)` in committed
            // linear memory and the guest fiber is paused inside `ring_enter`.
            let n =
                unsafe { libc::recv(raw_fd, ptr.cast::<libc::c_void>(), len, libc::MSG_DONTWAIT) };
            if n >= 0 {
                return Ok(Some(GuestCqe::new(sqe.user_data, n as i32, 0)));
            }
            let errno = crate::io::last_errno();
            let mapped = if errno == libc::EWOULDBLOCK || errno == libc::EINTR {
                libc::EAGAIN
            } else {
                errno
            };
            return Ok(Some(os_errno_to_cqe(sqe.user_data, mapped)));
        }
        let Some((mem_pin, guest_ptr)) = caller.pin_guest_range(sqe.ptr, len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        };
        let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(len) else {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
        };
        let resources = IoOpResources::Recv {
            _fd: fd,
            _mem: mem_pin,
        };
        return Ok(submit_worker_io(
            ring_state,
            caps,
            sqe.user_data,
            Some(handle),
            Some(buf_guard),
            resources,
            |ring, _res, io_id| {
                // SAFETY: `_mem` (`Arc<MmapRegion>`) and `_fd` remain pinned in
                // `in_flight` until CQE, and `[guest_ptr, guest_ptr + len)` is committed.
                unsafe { ring.push_recv(raw_fd, guest_ptr, len as u32, 0, io_id) }
            },
        )
        .err());
    }

    if sqe.len != 16 {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EINVAL)));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    };
    let addr_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let addr_cap = u32::from_le_bytes(desc[4..8].try_into().unwrap());
    let data_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let data_cap = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if data_cap > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    }
    if !validate_guest_range(caller, addr_ptr, addr_cap as usize)
        || !validate_guest_range(caller, data_ptr, data_cap)
    {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
    }
    if nonblock {
        if lock_unpoisoned(ring_state).has_pending_net_recv(handle) {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::EAGAIN)));
        }
        caller.consume_fuel(data_cap.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        // SAFETY: `sockaddr_storage`, `iovec`, `msghdr` are POD.
        let mut addr: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut buf = vec![0u8; data_cap];
        let mut iov = libc::iovec {
            iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buf.len(),
        };
        // SAFETY: `libc::msghdr` is a plain C struct valid when zero-initialized before populating fields.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_name = (&raw mut addr).cast::<libc::c_void>();
        msg.msg_namelen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        msg.msg_iov = &raw mut iov;
        msg.msg_iovlen = 1;
        // SAFETY: All buffers live on this stack frame for the duration of `recvmsg`.
        let n = unsafe { libc::recvmsg(raw_fd, &raw mut msg, libc::MSG_DONTWAIT) };
        if n < 0 {
            let errno = crate::io::last_errno();
            let mapped = if errno == libc::EWOULDBLOCK || errno == libc::EINTR {
                libc::EAGAIN
            } else {
                errno
            };
            return Ok(Some(os_errno_to_cqe(sqe.user_data, mapped)));
        }
        let n_bytes = (n as usize).min(buf.len());
        let wire = encode_sockaddr_wire(&addr, msg.msg_namelen);
        let written_addr = wire.len().min(addr_cap as usize);
        if caller.write_bytes(data_ptr, &buf[..n_bytes]).is_err()
            || caller.write_bytes(addr_ptr, &wire[..written_addr]).is_err()
        {
            return Ok(Some(GuestCqe::err(sqe.user_data, RING_EFAULT)));
        }
        return Ok(Some(GuestCqe::new(
            sqe.user_data,
            n_bytes as i32,
            wire.len() as u32,
        )));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(data_cap) else {
        return Ok(Some(GuestCqe::err(sqe.user_data, RING_ELIMIT)));
    };
    // SAFETY: `sockaddr_storage`, `iovec`, `msghdr` are POD.
    let addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
    // SAFETY: `libc::iovec` is a plain C struct valid when zero-initialized.
    let iov = Box::new(unsafe { std::mem::zeroed::<libc::iovec>() });
    // SAFETY: `libc::msghdr` is a plain C struct valid when zero-initialized.
    let msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
    let buf = vec![0u8; data_cap].into_boxed_slice();
    let resources = IoOpResources::RecvMsg {
        _fd: fd,
        addr,
        buf,
        _iov: iov,
        msg,
        dst_addr_ptr: addr_ptr,
        dst_addr_cap: addr_cap,
        dst_data_ptr: data_ptr,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::RecvMsg {
                addr,
                buf,
                _iov,
                msg,
                ..
            } = res
            else {
                unreachable!()
            };
            _iov.iov_base = buf.as_mut_ptr().cast::<libc::c_void>();
            _iov.iov_len = buf.len();
            msg.msg_name = (&raw mut **addr).cast::<libc::c_void>();
            msg.msg_namelen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            msg.msg_iov = &raw mut **_iov;
            msg.msg_iovlen = 1;
            // SAFETY: All buffers remain heap-pinned in `in_flight` until CQE.
            unsafe { ring.push_recvmsg(raw_fd, &raw mut **msg, 0, io_id) }
        },
    )
    .err())
}

pub(super) fn handle_guest_net_shutdown(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let how = match sqe.flags {
        NET_SHUT_RD => libc::SHUT_RD,
        NET_SHUT_WR => libc::SHUT_WR,
        NET_SHUT_RDWR => libc::SHUT_RDWR,
        _ => {
            return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _, _, _) = match lock_unpoisoned(caps).get_socket(handle, Rights::NET_CTL) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0));
        }
    };
    let raw_fd = fd.as_raw_fd();
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::Shutdown { _fd: fd },
        |ring, _, io_id| ring.push_shutdown(raw_fd, how, io_id),
    )
    .err()
}

pub(super) fn map_net_sockopt(opt_id: u64) -> Option<(i32, i32)> {
    match opt_id {
        NET_OPT_REUSEADDR => Some((libc::SOL_SOCKET, libc::SO_REUSEADDR)),
        NET_OPT_NODELAY => Some((libc::IPPROTO_TCP, libc::TCP_NODELAY)),
        NET_OPT_KEEPALIVE => Some((libc::SOL_SOCKET, libc::SO_KEEPALIVE)),
        NET_OPT_REUSEPORT => Some((libc::SOL_SOCKET, libc::SO_REUSEPORT)),
        NET_OPT_RCVBUF => Some((libc::SOL_SOCKET, libc::SO_RCVBUF)),
        NET_OPT_SNDBUF => Some((libc::SOL_SOCKET, libc::SO_SNDBUF)),
        NET_OPT_IPV6_V6ONLY => Some((libc::IPPROTO_IPV6, libc::IPV6_V6ONLY)),
        NET_OPT_BROADCAST => Some((libc::SOL_SOCKET, libc::SO_BROADCAST)),
        NET_OPT_IP_TTL => Some((libc::IPPROTO_IP, libc::IP_TTL)),
        NET_OPT_IPV6_UNICAST_HOPS => Some((libc::IPPROTO_IPV6, libc::IPV6_UNICAST_HOPS)),
        NET_OPT_TCP_KEEPIDLE => Some((libc::IPPROTO_TCP, libc::TCP_KEEPIDLE)),
        NET_OPT_TCP_KEEPINTVL => Some((libc::IPPROTO_TCP, libc::TCP_KEEPINTVL)),
        NET_OPT_TCP_KEEPCNT => Some((libc::IPPROTO_TCP, libc::TCP_KEEPCNT)),
        NET_OPT_SO_ERROR => Some((libc::SOL_SOCKET, libc::SO_ERROR)),
        NET_OPT_IP_MULTICAST_TTL => Some((libc::IPPROTO_IP, libc::IP_MULTICAST_TTL)),
        NET_OPT_IP_MULTICAST_LOOP => Some((libc::IPPROTO_IP, libc::IP_MULTICAST_LOOP)),
        NET_OPT_IPV6_MULTICAST_HOPS => Some((libc::IPPROTO_IPV6, libc::IPV6_MULTICAST_HOPS)),
        NET_OPT_IPV6_MULTICAST_LOOP => Some((libc::IPPROTO_IPV6, libc::IPV6_MULTICAST_LOOP)),
        NET_OPT_IPV6_MULTICAST_IF => Some((libc::IPPROTO_IPV6, libc::IPV6_MULTICAST_IF)),
        _ => None,
    }
}

pub(super) fn check_multicast_policy(policy: &NetPolicy, mcast_ip: IpAddr) -> bool {
    if !policy.allow_udp {
        return false;
    }
    if !policy.allowed_connect_addrs.is_empty()
        && !policy
            .allowed_connect_addrs
            .iter()
            .any(|rule| rule.matches_ip(mcast_ip))
    {
        return false;
    }
    true
}

fn handle_guest_multicast_set(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    raw_fd: RawFd,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    match sqe.arg {
        NET_OPT_IP_MULTICAST_IF => {
            if sqe.len != 4 {
                return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
            }
            let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, 4) else {
                return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
            };
            let addr = libc::in_addr {
                s_addr: u32::from_ne_bytes(bytes.try_into().unwrap()),
            };
            // SAFETY: Valid socket fd and 4-byte `libc::in_addr`.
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
            let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, 8) else {
                return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
            };
            let mcast = Ipv4Addr::new(bytes[0], bytes[1], bytes[2], bytes[3]);
            if sqe.arg == NET_OPT_IP_ADD_MEMBERSHIP
                && !check_multicast_policy(lock_unpoisoned(caps).net_policy(), IpAddr::V4(mcast))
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
            let optname = if sqe.arg == NET_OPT_IP_ADD_MEMBERSHIP {
                libc::IP_ADD_MEMBERSHIP
            } else {
                libc::IP_DROP_MEMBERSHIP
            };
            // SAFETY: Valid socket fd and initialized `libc::ip_mreq`.
            let rc = unsafe {
                libc::setsockopt(
                    raw_fd,
                    libc::IPPROTO_IP,
                    optname,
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
            let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, 20) else {
                return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
            };
            let mcast_octets: [u8; 16] = bytes[0..16].try_into().unwrap();
            let mcast = Ipv6Addr::from(mcast_octets);
            if sqe.arg == NET_OPT_IPV6_ADD_MEMBERSHIP
                && !check_multicast_policy(lock_unpoisoned(caps).net_policy(), IpAddr::V6(mcast))
            {
                return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
            }
            let ifindex = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
            let mreq = libc::ipv6_mreq {
                ipv6mr_multiaddr: libc::in6_addr {
                    s6_addr: mcast_octets,
                },
                ipv6mr_interface: ifindex,
            };
            let optname = if sqe.arg == NET_OPT_IPV6_ADD_MEMBERSHIP {
                libc::IPV6_ADD_MEMBERSHIP
            } else {
                libc::IPV6_DROP_MEMBERSHIP
            };
            // SAFETY: Valid socket fd and initialized `libc::ipv6_mreq`.
            let rc = unsafe {
                libc::setsockopt(
                    raw_fd,
                    libc::IPPROTO_IPV6,
                    optname,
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

pub(super) fn handle_guest_net_sockopt(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> GuestCqe {
    let (fd, _, _, _) =
        match lock_unpoisoned(caps).get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_CTL) {
            Ok(v) => v,
            Err(e) => {
                return GuestCqe::new(sqe.user_data, cap_err_to_status(e), 0);
            }
        };
    match sqe.flags {
        NET_SOCKOPT_SET => {
            if sqe.arg == NET_OPT_SO_ERROR {
                return GuestCqe::err(sqe.user_data, RING_EINVAL);
            }
            if let Some(cqe) = handle_guest_multicast_set(caller, caps, fd.as_raw_fd(), sqe) {
                return cqe;
            }
            let Some((level, optname)) = map_net_sockopt(sqe.arg) else {
                return GuestCqe::err(sqe.user_data, RING_EINVAL);
            };
            if sqe.len != 4 {
                return GuestCqe::err(sqe.user_data, RING_EINVAL);
            }
            let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, 4) else {
                return GuestCqe::err(sqe.user_data, RING_EFAULT);
            };
            let val = i32::from_le_bytes(bytes.try_into().unwrap());
            // SAFETY: Valid socket fd and 4-byte `i32` option value.
            let rc = unsafe {
                libc::setsockopt(
                    fd.as_raw_fd(),
                    level,
                    optname,
                    (&raw const val).cast::<libc::c_void>(),
                    std::mem::size_of::<i32>() as libc::socklen_t,
                )
            };
            if rc < 0 {
                os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                )
            } else {
                GuestCqe::ok(sqe.user_data, 0)
            }
        }
        NET_SOCKOPT_GET => {
            let Some((level, optname)) = map_net_sockopt(sqe.arg) else {
                return GuestCqe::err(sqe.user_data, RING_EINVAL);
            };
            if sqe.len != 4 {
                return GuestCqe::err(sqe.user_data, RING_EINVAL);
            }
            if !validate_guest_range(caller, sqe.ptr, 4) {
                return GuestCqe::err(sqe.user_data, RING_EFAULT);
            }
            let mut val: i32 = 0;
            let mut optlen = std::mem::size_of::<i32>() as libc::socklen_t;
            // SAFETY: Valid socket fd and writable `i32` buffer.
            let rc = unsafe {
                libc::getsockopt(
                    fd.as_raw_fd(),
                    level,
                    optname,
                    (&raw mut val).cast::<libc::c_void>(),
                    &raw mut optlen,
                )
            };
            if rc < 0 {
                os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                )
            } else if caller.write_bytes(sqe.ptr, &val.to_le_bytes()).is_err() {
                GuestCqe::err(sqe.user_data, RING_EFAULT)
            } else {
                GuestCqe::ok(sqe.user_data, 4)
            }
        }
        NET_SOCKOPT_LOCAL_ADDR | NET_SOCKOPT_PEER_ADDR => {
            if !validate_guest_range(caller, sqe.ptr, sqe.len as usize) {
                return GuestCqe::err(sqe.user_data, RING_EFAULT);
            }
            // SAFETY: `sockaddr_storage` is POD.
            let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
            let mut slen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            let rc = if sqe.flags == NET_SOCKOPT_LOCAL_ADDR {
                // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                unsafe {
                    libc::getsockname(
                        fd.as_raw_fd(),
                        (&raw mut storage).cast::<libc::sockaddr>(),
                        &raw mut slen,
                    )
                }
            } else {
                // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                unsafe {
                    libc::getpeername(
                        fd.as_raw_fd(),
                        (&raw mut storage).cast::<libc::sockaddr>(),
                        &raw mut slen,
                    )
                }
            };
            if rc < 0 {
                return os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                );
            }
            let wire = encode_sockaddr_wire(&storage, slen);
            if wire.len() > sqe.len as usize {
                return GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, wire.len() as u32);
            }
            if caller.write_bytes(sqe.ptr, &wire).is_err() {
                return GuestCqe::err(sqe.user_data, RING_EFAULT);
            }
            GuestCqe::ok(sqe.user_data, wire.len() as u32)
        }
        _ => GuestCqe::err(sqe.user_data, RING_EINVAL),
    }
}

pub(super) fn handle_guest_dns_resolve(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    if !lock_unpoisoned(caps).net_policy().allow_dns {
        return Some(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    if sqe.len != 16 || sqe.arg > u64::from(u16::MAX) {
        return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };
    let host_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let host_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if host_len == 0 || host_len > 255 || out_len == 0 || out_len > 65_536 {
        return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let Some(host_bytes) = read_guest_bytes_checked(caller, host_ptr, host_len) else {
        return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };
    let Ok(host_str) = String::from_utf8(host_bytes) else {
        return Some(GuestCqe::err(sqe.user_data, RING_EINVAL));
    };
    if !validate_guest_range(caller, out_ptr, out_len) {
        return Some(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    let Some(buf_guard) = lock_unpoisoned(ring_state).reserve_io_buf(out_len) else {
        return Some(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    };
    let user_data = sqe.user_data;
    let port = sqe.arg as u16;
    let family_hint = sqe.flags;
    submit_blocking_dns_io(
        ring_state,
        user_data,
        None,
        move || match resolve_dns_blocking(&host_str, port, family_hint, out_len) {
            Ok((data, count)) => CompletedIo::CopyBytes {
                user_data,
                dst_ptr: out_ptr,
                status: data.len() as i32,
                data,
                aux: count,
                _buf_guard: Some(buf_guard),
            },
            Err(BlockingReadError::BufferTooSmall(needed)) => CompletedIo::Cqe(GuestCqe::new(
                user_data,
                RING_EBUFFER_TOO_SMALL,
                needed.min(u32::MAX as usize) as u32,
            )),
            Err(BlockingReadError::Errno(errno)) => {
                CompletedIo::Cqe(os_errno_to_cqe(user_data, errno))
            }
        },
    )
    .err()
}
