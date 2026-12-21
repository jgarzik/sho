//! WASI 0.2 `wasi:sockets/*` host interfaces (`network`, `instance-network`,
//! `ip-name-lookup`, `tcp`, `tcp-create-socket`, `udp`, `udp-create-socket`)
//! layered directly over `shoken`'s capability-gated `OP_NET_*` and
//! `OP_DNS_RESOLVE` ring operations.

use crate::canon::read_cabi_string;
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CoreVal, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, NET_AF_INET,
    NET_AF_INET6, NET_MSG_ADDR, NET_OPT_IP_TTL, NET_OPT_IPV6_UNICAST_HOPS, NET_OPT_IPV6_V6ONLY,
    NET_OPT_KEEPALIVE, NET_OPT_RCVBUF, NET_OPT_REUSEADDR, NET_OPT_SNDBUF, NET_OPT_TCP_KEEPCNT,
    NET_OPT_TCP_KEEPIDLE, NET_OPT_TCP_KEEPINTVL, NET_RECV_NONBLOCK, NET_SHUT_RD, NET_SHUT_RDWR,
    NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM, NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR,
    NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_DNS_RESOLVE, OP_IO_CLOSE, OP_NET_ACCEPT,
    OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN,
    OP_NET_SOCKET, OP_NET_SOCKOPT, RING_EFAULT, RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT,
    RING_EPERM, guest_mem_read, ring_submit_one,
};
use crate::host_abi::{HostInterface, req_u32, req_u64};
use crate::plan::StringEncoding;
use crate::resources::{
    HostResource, InputStreamKind, OutputStreamKind, PollableKind, TcpState, UdpState,
};
use crate::wasi_core::{fd_poll_ready_now, write_retptr};

// `wasi:sockets/network::error-code` discriminants (WASI 0.2.x).
pub const SOCK_ERR_UNKNOWN: u8 = 0;
pub const SOCK_ERR_ACCESS_DENIED: u8 = 1;
pub const SOCK_ERR_NOT_SUPPORTED: u8 = 2;
pub const SOCK_ERR_INVALID_ARGUMENT: u8 = 3;
pub const SOCK_ERR_OUT_OF_MEMORY: u8 = 4;
pub const SOCK_ERR_TIMEOUT: u8 = 5;
pub const SOCK_ERR_CONCURRENCY_CONFLICT: u8 = 6;
pub const SOCK_ERR_NOT_IN_PROGRESS: u8 = 7;
pub const SOCK_ERR_WOULD_BLOCK: u8 = 8;
pub const SOCK_ERR_INVALID_STATE: u8 = 9;
pub const SOCK_ERR_NEW_SOCKET_LIMIT: u8 = 10;
pub const SOCK_ERR_ADDRESS_NOT_BINDABLE: u8 = 11;
pub const SOCK_ERR_ADDRESS_IN_USE: u8 = 12;
pub const SOCK_ERR_REMOTE_UNREACHABLE: u8 = 13;
pub const SOCK_ERR_CONNECTION_REFUSED: u8 = 14;
pub const SOCK_ERR_CONNECTION_RESET: u8 = 15;
pub const SOCK_ERR_CONNECTION_ABORTED: u8 = 16;
pub const SOCK_ERR_DATAGRAM_TOO_LARGE: u8 = 17;
pub const SOCK_ERR_NAME_UNRESOLVABLE: u8 = 18;
pub const SOCK_ERR_TEMPORARY_RESOLVER_FAILURE: u8 = 19;
pub const SOCK_ERR_PERMANENT_RESOLVER_FAILURE: u8 = 20;

const FAMILY_IPV4: u8 = 0;
const FAMILY_IPV6: u8 = 1;
const MAX_DATAGRAM_BYTES: usize = 65_507;
const MAX_DATAGRAM_BATCH: usize = 64;

pub fn linux_errno_to_sock_error(errno: u32) -> u8 {
    match errno {
        1 | 13 => SOCK_ERR_ACCESS_DENIED,   // EPERM / EACCES
        11 => SOCK_ERR_WOULD_BLOCK,         // EAGAIN
        12 | 105 => SOCK_ERR_OUT_OF_MEMORY, // ENOMEM / ENOBUFS
        22 | 88 | 89 => SOCK_ERR_INVALID_ARGUMENT,
        23 | 24 => SOCK_ERR_NEW_SOCKET_LIMIT, // ENFILE / EMFILE
        38 | 92 | 93 | 94 | 95 | 96 | 97 => SOCK_ERR_NOT_SUPPORTED,
        90 => SOCK_ERR_DATAGRAM_TOO_LARGE,   // EMSGSIZE
        98 => SOCK_ERR_ADDRESS_IN_USE,       // EADDRINUSE
        99 => SOCK_ERR_ADDRESS_NOT_BINDABLE, // EADDRNOTAVAIL
        100 | 101 | 112 | 113 => SOCK_ERR_REMOTE_UNREACHABLE,
        103 => SOCK_ERR_CONNECTION_ABORTED,    // ECONNABORTED
        104 | 32 => SOCK_ERR_CONNECTION_RESET, // ECONNRESET / EPIPE
        106 | 107 => SOCK_ERR_INVALID_STATE,   // EISCONN / ENOTCONN
        110 => SOCK_ERR_TIMEOUT,               // ETIMEDOUT
        111 => SOCK_ERR_CONNECTION_REFUSED,    // ECONNREFUSED
        114 | 115 => SOCK_ERR_CONCURRENCY_CONFLICT,
        _ => SOCK_ERR_UNKNOWN,
    }
}

pub fn cqe_to_sock_error(cqe: GuestCqe) -> u8 {
    match cqe.status {
        RING_EPERM => SOCK_ERR_ACCESS_DENIED,
        RING_EINVAL | RING_EFAULT => SOCK_ERR_INVALID_ARGUMENT,
        RING_ELIMIT => SOCK_ERR_NEW_SOCKET_LIMIT,
        RING_ENOENT => SOCK_ERR_NAME_UNRESOLVABLE,
        RING_EIO => linux_errno_to_sock_error(cqe.aux),
        _ => SOCK_ERR_UNKNOWN,
    }
}

pub fn close_dropped_socket(res: &HostResource) {
    let cap = match *res {
        HostResource::TcpSocket { cap_handle, .. } | HostResource::UdpSocket { cap_handle, .. } => {
            Some(cap_handle)
        }
        _ => None,
    };
    if let Some(h) = cap
        && h != 0
    {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: h,
            ..GuestSqe::default()
        });
    }
}

pub fn dispatch_wasi_sockets(
    rt: &mut ComponentRuntime,
    iface: HostInterface,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match (iface, name) {
        (HostInterface::SocketsInstanceNetwork, "instance-network") => {
            let h = rt.resources.insert(HostResource::Network)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        (HostInterface::SocketsNetwork, "[resource-drop]network") => {
            let h = req_u32(args, 0)?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::Network))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::SocketsIpNameLookup, _) => dispatch_dns(rt, name, mem_id, encoding, args),
        (HostInterface::SocketsTcpCreateSocket, "create-tcp-socket") => {
            create_socket(rt, true, req_u32(args, 0)? as u8, mem_id, req_u32(args, 1)?)
        }
        (HostInterface::SocketsUdpCreateSocket, "create-udp-socket") => create_socket(
            rt,
            false,
            req_u32(args, 0)? as u8,
            mem_id,
            req_u32(args, 1)?,
        ),
        (HostInterface::SocketsTcp, _) => dispatch_tcp(rt, name, mem_id, args),
        (HostInterface::SocketsUdp, _) => dispatch_udp(rt, name, mem_id, realloc, args),
        _ => Err(format!(
            "unsupported WASI sockets interface `{iface:?}::{name}`"
        )),
    }
}

pub(crate) fn create_socket(
    rt: &mut ComponentRuntime,
    is_tcp: bool,
    family: u8,
    mem_id: Option<u32>,
    retptr: u32,
) -> Result<DispatchStep, String> {
    let af = match family {
        FAMILY_IPV4 => NET_AF_INET,
        FAMILY_IPV6 => NET_AF_INET6,
        _ => return write_res_err_u32(mem_id, retptr, SOCK_ERR_NOT_SUPPORTED),
    };
    let stype = if is_tcp {
        NET_SOCK_STREAM
    } else {
        NET_SOCK_DGRAM
    };
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: af | stype,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return write_res_err_u32(mem_id, retptr, cqe_to_sock_error(cqe));
    }
    let cap_handle = cqe.aux;
    if family == FAMILY_IPV6 {
        let _ = set_sockopt_i32(cap_handle, NET_OPT_IPV6_V6ONLY, 1);
    }
    let res = if is_tcp {
        HostResource::TcpSocket {
            cap_handle,
            family,
            state: TcpState::Unbound,
            backlog: 128,
        }
    } else {
        HostResource::UdpSocket {
            cap_handle,
            family,
            state: UdpState::Unbound,
            remote_addr: None,
        }
    };
    match rt.resources.insert(res) {
        Ok(h) => write_res_ok_u32(mem_id, retptr, h),
        Err(e) => {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: cap_handle,
                ..GuestSqe::default()
            });
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// `wasi:sockets/ip-name-lookup`
// ---------------------------------------------------------------------------

fn dispatch_dns(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "resolve-addresses" => {
            let net_h = req_u32(args, 0)?;
            let host_ptr = req_u32(args, 1)?;
            let host_len = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            if !matches!(rt.resources.get(net_h), Some(HostResource::Network)) {
                return Err(format!("invalid network handle {net_h}"));
            }
            let m = mem_id.ok_or_else(|| "missing memory for resolve-addresses".to_owned())?;
            let host = read_cabi_string(m, encoding, host_ptr, host_len)?;
            if host.is_empty() || host.len() > 255 || host.contains('\0') {
                return write_res_err_u32(mem_id, retptr, SOCK_ERR_INVALID_ARGUMENT);
            }
            let (addrs, err) = resolve_host_to_wasi_ips(&host);
            if err == Some(SOCK_ERR_ACCESS_DENIED) {
                return write_res_err_u32(mem_id, retptr, SOCK_ERR_ACCESS_DENIED);
            }
            let h =
                rt.resources
                    .insert(HostResource::ResolveAddressStream { addrs, pos: 0, err })?;
            write_res_ok_u32(mem_id, retptr, h)
        }
        "[method]resolve-address-stream.resolve-next-address" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let mut ret = [0u8; 22];
            let Some(HostResource::ResolveAddressStream { addrs, pos, err }) =
                rt.resources.get_mut(h)
            else {
                return Err(format!("invalid resolve-address-stream handle {h}"));
            };
            if let Some(e) = err.take() {
                ret[0] = 1; // Err
                ret[2] = e;
            } else if *pos < addrs.len() {
                let ip = addrs[*pos];
                *pos += 1;
                ret[0] = 0; // Ok
                ret[2] = 1; // Some
                ret[4..22].copy_from_slice(&ip);
            } else {
                ret[0] = 0; // Ok(None)
                ret[2] = 0;
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]resolve-address-stream.subscribe" => {
            let h = req_u32(args, 0)?;
            if !matches!(
                rt.resources.get(h),
                Some(HostResource::ResolveAddressStream { .. })
            ) {
                return Err(format!("invalid resolve-address-stream handle {h}"));
            }
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::AlwaysReady))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[resource-drop]resolve-address-stream" => {
            let h = req_u32(args, 0)?;
            let _ = rt.resources.drop_resource_matching(h, |r| {
                matches!(r, HostResource::ResolveAddressStream { .. })
            })?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        _ => Err(format!(
            "unsupported WASI sockets interface `wasi:sockets/ip-name-lookup::{name}`"
        )),
    }
}

pub fn resolve_host_to_wire_addrs(host: &str, port: u16) -> Result<Vec<Vec<u8>>, u8> {
    let mut out = vec![0u8; 4096];
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(host.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(host.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_DNS_RESOLVE,
        flags: 0,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(port),
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        let err = match cqe.status {
            RING_EPERM => SOCK_ERR_ACCESS_DENIED,
            RING_ENOENT => SOCK_ERR_NAME_UNRESOLVABLE,
            RING_EIO if cqe.aux == 11 => SOCK_ERR_TEMPORARY_RESOLVER_FAILURE,
            RING_EIO if cqe.aux == 2 => SOCK_ERR_NAME_UNRESOLVABLE,
            _ => SOCK_ERR_PERMANENT_RESOLVER_FAILURE,
        };
        return Err(err);
    }
    let n = (cqe.status as usize).min(out.len());
    let mut res = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= n {
        match out[pos] {
            1 if pos + 8 <= n => {
                res.push(out[pos..pos + 8].to_vec());
                pos += 8;
            }
            2 if pos + 28 <= n => {
                res.push(out[pos..pos + 28].to_vec());
                pos += 28;
            }
            _ => break,
        }
    }
    if res.is_empty() {
        Err(SOCK_ERR_NAME_UNRESOLVABLE)
    } else {
        Ok(res)
    }
}

pub(crate) fn resolve_host_to_wasi_ips(host: &str) -> (Vec<[u8; 18]>, Option<u8>) {
    match resolve_host_to_wire_addrs(host, 0) {
        Ok(wires) => {
            let mut ips = Vec::with_capacity(wires.len());
            for w in wires {
                if let Some(ip) = wire_to_wasi_ip(&w) {
                    ips.push(ip);
                }
            }
            (ips, None)
        }
        Err(e) => (Vec::new(), Some(e)),
    }
}

// ---------------------------------------------------------------------------
// `wasi:sockets/tcp`
// ---------------------------------------------------------------------------

fn dispatch_tcp(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "[resource-drop]tcp-socket" => {
            let h = req_u32(args, 0)?;
            if let Some(res) = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::TcpSocket { .. }))?
            {
                close_dropped_socket(&res);
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]tcp-socket.start-bind" => {
            let h = req_u32(args, 0)?;
            let net_h = req_u32(args, 1)?;
            let retptr = req_u32(args, 14)?;
            if !matches!(rt.resources.get(net_h), Some(HostResource::Network)) {
                return Err(format!("invalid network handle {net_h}"));
            }
            let (cap_handle, family, state) = get_tcp(rt, h)?;
            if state != TcpState::Unbound {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(args, 2, family) {
                Ok(w) => w,
                Err(e) => return write_res_unit(mem_id, retptr, Err(e)),
            };
            let _ = set_sockopt_i32(cap_handle, NET_OPT_REUSEADDR, 1);
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_BIND,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            let pending_err = if cqe.status < 0 {
                Some(cqe_to_sock_error(cqe))
            } else {
                None
            };
            if let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) {
                *state = TcpState::BindPending(pending_err);
            }
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]tcp-socket.finish-bind" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) else {
                return Err(format!("invalid tcp-socket handle {h}"));
            };
            match *state {
                TcpState::BindPending(None) => {
                    *state = TcpState::Bound;
                    write_res_unit(mem_id, retptr, Ok(()))
                }
                TcpState::BindPending(Some(e)) => {
                    *state = TcpState::Unbound;
                    write_res_unit(mem_id, retptr, Err(e))
                }
                _ => write_res_unit(mem_id, retptr, Err(SOCK_ERR_NOT_IN_PROGRESS)),
            }
        }
        "[method]tcp-socket.start-listen" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, state, backlog) = get_tcp_full(rt, h)?;
            if state != TcpState::Bound {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_LISTEN,
                handle: cap_handle,
                arg: backlog,
                ..GuestSqe::default()
            });
            let pending_err = if cqe.status < 0 {
                Some(cqe_to_sock_error(cqe))
            } else {
                None
            };
            if let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) {
                *state = TcpState::ListenPending(pending_err);
            }
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]tcp-socket.finish-listen" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) else {
                return Err(format!("invalid tcp-socket handle {h}"));
            };
            match *state {
                TcpState::ListenPending(None) => {
                    *state = TcpState::Listening;
                    write_res_unit(mem_id, retptr, Ok(()))
                }
                TcpState::ListenPending(Some(e)) => {
                    *state = TcpState::Bound;
                    write_res_unit(mem_id, retptr, Err(e))
                }
                _ => write_res_unit(mem_id, retptr, Err(SOCK_ERR_NOT_IN_PROGRESS)),
            }
        }
        "[method]tcp-socket.start-connect" => {
            let h = req_u32(args, 0)?;
            let net_h = req_u32(args, 1)?;
            let retptr = req_u32(args, 14)?;
            if !matches!(rt.resources.get(net_h), Some(HostResource::Network)) {
                return Err(format!("invalid network handle {net_h}"));
            }
            let (cap_handle, family, state) = get_tcp(rt, h)?;
            if !matches!(state, TcpState::Unbound | TcpState::Bound) {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(args, 2, family) {
                Ok(w) => w,
                Err(e) => return write_res_unit(mem_id, retptr, Err(e)),
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_CONNECT,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            let pending_err = if cqe.status < 0 {
                Some(cqe_to_sock_error(cqe))
            } else {
                None
            };
            if let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) {
                *state = TcpState::ConnectPending(pending_err);
            }
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]tcp-socket.finish-connect" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, state) = match rt.resources.get(h) {
                Some(HostResource::TcpSocket {
                    cap_handle, state, ..
                }) => (*cap_handle, *state),
                _ => return Err(format!("invalid tcp-socket handle {h}")),
            };
            let mut ret = [0u8; 12];
            match state {
                TcpState::ConnectPending(None) => {
                    let in_h = rt.resources.insert(HostResource::InputStream {
                        kind: InputStreamKind::Socket { cap_handle },
                        closed: false,
                    })?;
                    let out_h = match rt.resources.insert(HostResource::OutputStream {
                        kind: OutputStreamKind::Socket { cap_handle },
                        closed: false,
                    }) {
                        Ok(id) => id,
                        Err(e) => {
                            let _ = rt.resources.drop_handle(in_h);
                            return Err(e);
                        }
                    };
                    if let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) {
                        *state = TcpState::Connected;
                    }
                    ret[0] = 0;
                    ret[4..8].copy_from_slice(&in_h.to_le_bytes());
                    ret[8..12].copy_from_slice(&out_h.to_le_bytes());
                }
                TcpState::ConnectPending(Some(e)) => {
                    if let Some(HostResource::TcpSocket { state, .. }) = rt.resources.get_mut(h) {
                        *state = TcpState::Closed;
                    }
                    ret[0] = 1;
                    ret[4] = e;
                }
                _ => {
                    ret[0] = 1;
                    ret[4] = SOCK_ERR_NOT_IN_PROGRESS;
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]tcp-socket.accept" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, family, state) = get_tcp(rt, h)?;
            let mut ret = [0u8; 16];
            if state != TcpState::Listening {
                ret[0] = 1;
                ret[4] = SOCK_ERR_INVALID_STATE;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if !fd_poll_ready_now(cap_handle, IO_POLL_IN | IO_POLL_ERR | IO_POLL_HUP) {
                ret[0] = 1;
                ret[4] = SOCK_ERR_WOULD_BLOCK;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_ACCEPT,
                handle: cap_handle,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                ret[0] = 1;
                ret[4] = cqe_to_sock_error(cqe);
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let client_cap = cqe.aux;
            let close_client = || {
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: client_cap,
                    ..GuestSqe::default()
                });
            };
            let sock_h = match rt.resources.insert(HostResource::TcpSocket {
                cap_handle: client_cap,
                family,
                state: TcpState::Connected,
                backlog: 128,
            }) {
                Ok(h) => h,
                Err(e) => {
                    close_client();
                    return Err(e);
                }
            };
            let in_h = match rt.resources.insert(HostResource::InputStream {
                kind: InputStreamKind::Socket {
                    cap_handle: client_cap,
                },
                closed: false,
            }) {
                Ok(h) => h,
                Err(e) => {
                    let _ = rt.resources.drop_handle(sock_h);
                    close_client();
                    return Err(e);
                }
            };
            let out_h = match rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Socket {
                    cap_handle: client_cap,
                },
                closed: false,
            }) {
                Ok(h) => h,
                Err(e) => {
                    let _ = rt.resources.drop_handle(in_h);
                    let _ = rt.resources.drop_handle(sock_h);
                    close_client();
                    return Err(e);
                }
            };
            ret[0] = 0;
            ret[4..8].copy_from_slice(&sock_h.to_le_bytes());
            ret[8..12].copy_from_slice(&in_h.to_le_bytes());
            ret[12..16].copy_from_slice(&out_h.to_le_bytes());
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]tcp-socket.local-address" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, state) = get_tcp(rt, h)?;
            if !matches!(
                state,
                TcpState::Bound
                    | TcpState::ListenPending(_)
                    | TcpState::Listening
                    | TcpState::Connected
            ) {
                return write_sockaddr_res(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            write_sockaddr_res(
                mem_id,
                retptr,
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR),
            )
        }
        "[method]tcp-socket.remote-address" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, state) = get_tcp(rt, h)?;
            if state != TcpState::Connected {
                return write_sockaddr_res(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            write_sockaddr_res(
                mem_id,
                retptr,
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_PEER_ADDR),
            )
        }
        "[method]tcp-socket.is-listening" => {
            let h = req_u32(args, 0)?;
            let (_, _, state) = get_tcp(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(
                state == TcpState::Listening,
            ))]))
        }
        "[method]tcp-socket.address-family" => {
            let h = req_u32(args, 0)?;
            let (_, family, _) = get_tcp(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(family))]))
        }
        "[method]tcp-socket.set-listen-backlog-size" => {
            let h = req_u32(args, 0)?;
            let val = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let Some(HostResource::TcpSocket { backlog, .. }) = rt.resources.get_mut(h) else {
                return Err(format!("invalid tcp-socket handle {h}"));
            };
            *backlog = val;
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]tcp-socket.keep-alive-enabled" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            match get_sockopt_i32(cap_handle, NET_OPT_KEEPALIVE) {
                Ok(v) => write_retptr(mem_id, retptr, &[0u8, u8::from(v != 0)])
                    .map(|()| DispatchStep::Done(Vec::new())),
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e]).map(|()| DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]tcp-socket.set-keep-alive-enabled" => {
            let h = req_u32(args, 0)?;
            let en = req_u32(args, 1)? != 0;
            let retptr = req_u32(args, 2)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_KEEPALIVE, i32::from(en)),
            )
        }
        "[method]tcp-socket.keep-alive-idle-time" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_TCP_KEEPIDLE)
                    .map(|s| (s.max(0) as u64).saturating_mul(1_000_000_000)),
            )
        }
        "[method]tcp-socket.set-keep-alive-idle-time" => {
            let h = req_u32(args, 0)?;
            let ns = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if ns == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            let secs = (ns.div_ceil(1_000_000_000)).clamp(1, i32::MAX as u64) as i32;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_TCP_KEEPIDLE, secs),
            )
        }
        "[method]tcp-socket.keep-alive-interval" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_TCP_KEEPINTVL)
                    .map(|s| (s.max(0) as u64).saturating_mul(1_000_000_000)),
            )
        }
        "[method]tcp-socket.set-keep-alive-interval" => {
            let h = req_u32(args, 0)?;
            let ns = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if ns == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            let secs = (ns.div_ceil(1_000_000_000)).clamp(1, i32::MAX as u64) as i32;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_TCP_KEEPINTVL, secs),
            )
        }
        "[method]tcp-socket.keep-alive-count" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            match get_sockopt_i32(cap_handle, NET_OPT_TCP_KEEPCNT) {
                Ok(v) => write_res_ok_u32(mem_id, retptr, v.max(0) as u32),
                Err(e) => write_res_err_u32(mem_id, retptr, e),
            }
        }
        "[method]tcp-socket.set-keep-alive-count" => {
            let h = req_u32(args, 0)?;
            let cnt = req_u32(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if cnt == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(
                    cap_handle,
                    NET_OPT_TCP_KEEPCNT,
                    cnt.min(i32::MAX as u32) as i32,
                ),
            )
        }
        "[method]tcp-socket.hop-limit" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, family, _) = get_tcp(rt, h)?;
            let opt = hop_limit_opt(family);
            match get_sockopt_i32(cap_handle, opt) {
                Ok(v) => write_retptr(mem_id, retptr, &[0u8, v.clamp(1, 255) as u8])
                    .map(|()| DispatchStep::Done(Vec::new())),
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e]).map(|()| DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]tcp-socket.set-hop-limit" => {
            let h = req_u32(args, 0)?;
            let val = req_u32(args, 1)? as u8;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, family, _) = get_tcp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, hop_limit_opt(family), i32::from(val)),
            )
        }
        "[method]tcp-socket.receive-buffer-size" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_RCVBUF).map(|v| v.max(0) as u64),
            )
        }
        "[method]tcp-socket.set-receive-buffer-size" => {
            let h = req_u32(args, 0)?;
            let val = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_RCVBUF, val.min(i32::MAX as u64) as i32),
            )
        }
        "[method]tcp-socket.send-buffer-size" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_SNDBUF).map(|v| v.max(0) as u64),
            )
        }
        "[method]tcp-socket.set-send-buffer-size" => {
            let h = req_u32(args, 0)?;
            let val = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_tcp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_SNDBUF, val.min(i32::MAX as u64) as i32),
            )
        }
        "[method]tcp-socket.subscribe" => {
            let h = req_u32(args, 0)?;
            let (cap_handle, _, state) = get_tcp(rt, h)?;
            let kind = match state {
                TcpState::Listening => PollableKind::FdReady {
                    cap_handle,
                    mask: IO_POLL_IN | IO_POLL_ERR | IO_POLL_HUP,
                },
                _ => PollableKind::AlwaysReady,
            };
            let ph = rt.resources.insert(HostResource::Pollable(kind))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]tcp-socket.shutdown" => {
            let h = req_u32(args, 0)?;
            let how = match req_u32(args, 1)? {
                0 => NET_SHUT_RD,
                1 => NET_SHUT_WR,
                2 => NET_SHUT_RDWR,
                _ => {
                    return write_res_unit(
                        mem_id,
                        req_u32(args, 2)?,
                        Err(SOCK_ERR_INVALID_ARGUMENT),
                    );
                }
            };
            let retptr = req_u32(args, 2)?;
            let (cap_handle, _, state) = get_tcp(rt, h)?;
            if state != TcpState::Connected {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_SHUTDOWN,
                flags: how,
                handle: cap_handle,
                ..GuestSqe::default()
            });
            write_res_unit(
                mem_id,
                retptr,
                if cqe.status < 0 {
                    Err(cqe_to_sock_error(cqe))
                } else {
                    Ok(())
                },
            )
        }
        _ => Err(format!(
            "unsupported WASI sockets interface `wasi:sockets/tcp::{name}`"
        )),
    }
}

// ---------------------------------------------------------------------------
// `wasi:sockets/udp`
// ---------------------------------------------------------------------------

fn dispatch_udp(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "[resource-drop]udp-socket" => {
            let h = req_u32(args, 0)?;
            if let Some(res) = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::UdpSocket { .. }))?
            {
                close_dropped_socket(&res);
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]incoming-datagram-stream" => {
            let h = req_u32(args, 0)?;
            let _ = rt.resources.drop_resource_matching(h, |r| {
                matches!(r, HostResource::IncomingDatagramStream { .. })
            })?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]outgoing-datagram-stream" => {
            let h = req_u32(args, 0)?;
            let _ = rt.resources.drop_resource_matching(h, |r| {
                matches!(r, HostResource::OutgoingDatagramStream { .. })
            })?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]udp-socket.start-bind" => {
            let h = req_u32(args, 0)?;
            let net_h = req_u32(args, 1)?;
            let retptr = req_u32(args, 14)?;
            if !matches!(rt.resources.get(net_h), Some(HostResource::Network)) {
                return Err(format!("invalid network handle {net_h}"));
            }
            let (cap_handle, family, state) = get_udp(rt, h)?;
            if state != UdpState::Unbound {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(args, 2, family) {
                Ok(w) => w,
                Err(e) => return write_res_unit(mem_id, retptr, Err(e)),
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_BIND,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            let pending_err = if cqe.status < 0 {
                Some(cqe_to_sock_error(cqe))
            } else {
                None
            };
            if let Some(HostResource::UdpSocket { state, .. }) = rt.resources.get_mut(h) {
                *state = UdpState::BindPending(pending_err);
            }
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]udp-socket.finish-bind" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::UdpSocket { state, .. }) = rt.resources.get_mut(h) else {
                return Err(format!("invalid udp-socket handle {h}"));
            };
            match *state {
                UdpState::BindPending(None) => {
                    *state = UdpState::Bound;
                    write_res_unit(mem_id, retptr, Ok(()))
                }
                UdpState::BindPending(Some(e)) => {
                    *state = UdpState::Unbound;
                    write_res_unit(mem_id, retptr, Err(e))
                }
                _ => write_res_unit(mem_id, retptr, Err(SOCK_ERR_NOT_IN_PROGRESS)),
            }
        }
        "[method]udp-socket.stream" => {
            let h = req_u32(args, 0)?;
            let has_remote = req_u32(args, 1)? != 0;
            let retptr = req_u32(args, 14)?;
            let (cap_handle, family, state) = get_udp(rt, h)?;
            let mut ret = [0u8; 12];
            if !matches!(state, UdpState::Bound | UdpState::Connected) {
                ret[0] = 1;
                ret[4] = SOCK_ERR_INVALID_STATE;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if !has_remote && state == UdpState::Connected {
                // Linux UDP disconnect requires `connect(AF_UNSPEC)`, which is
                // not exposed by OP_NET_CONNECT; fail explicitly rather than
                // desynchronizing guest state from the connected OS socket.
                ret[0] = 1;
                ret[4] = SOCK_ERR_NOT_SUPPORTED;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let mut connected = false;
            let mut remote_wasi = None;
            if has_remote {
                let wire = match decode_flat_sockaddr(args, 2, family) {
                    Ok(w) => w,
                    Err(e) => {
                        ret[0] = 1;
                        ret[4] = e;
                        write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                };
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_NET_CONNECT,
                    handle: cap_handle,
                    ptr: wire.as_ptr() as u32,
                    len: wire.len() as u32,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    ret[0] = 1;
                    ret[4] = cqe_to_sock_error(cqe);
                    write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                connected = true;
                remote_wasi = wire_to_wasi_sockaddr(&wire);
            }
            let in_h = rt
                .resources
                .insert(HostResource::IncomingDatagramStream { cap_handle, family })?;
            let out_h = match rt.resources.insert(HostResource::OutgoingDatagramStream {
                cap_handle,
                family,
                remote_addr: remote_wasi,
            }) {
                Ok(id) => id,
                Err(e) => {
                    let _ = rt.resources.drop_handle(in_h);
                    return Err(e);
                }
            };
            if let Some(HostResource::UdpSocket {
                state, remote_addr, ..
            }) = rt.resources.get_mut(h)
            {
                *state = if connected {
                    UdpState::Connected
                } else {
                    UdpState::Bound
                };
                *remote_addr = remote_wasi;
            }
            ret[0] = 0;
            ret[4..8].copy_from_slice(&in_h.to_le_bytes());
            ret[8..12].copy_from_slice(&out_h.to_le_bytes());
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]udp-socket.local-address" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, state) = get_udp(rt, h)?;
            if !matches!(state, UdpState::Bound | UdpState::Connected) {
                return write_sockaddr_res(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            write_sockaddr_res(
                mem_id,
                retptr,
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR),
            )
        }
        "[method]udp-socket.remote-address" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::UdpSocket {
                state, remote_addr, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid udp-socket handle {h}"));
            };
            if *state != UdpState::Connected {
                return write_sockaddr_res(mem_id, retptr, Err(SOCK_ERR_INVALID_STATE));
            }
            let res = remote_addr.ok_or(SOCK_ERR_INVALID_STATE);
            write_sockaddr_res(mem_id, retptr, res)
        }
        "[method]udp-socket.address-family" => {
            let h = req_u32(args, 0)?;
            let (_, family, _) = get_udp(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(family))]))
        }
        "[method]udp-socket.unicast-hop-limit" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, family, _) = get_udp(rt, h)?;
            match get_sockopt_i32(cap_handle, hop_limit_opt(family)) {
                Ok(v) => write_retptr(mem_id, retptr, &[0u8, v.clamp(1, 255) as u8])
                    .map(|()| DispatchStep::Done(Vec::new())),
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e]).map(|()| DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]udp-socket.set-unicast-hop-limit" => {
            let h = req_u32(args, 0)?;
            let val = req_u32(args, 1)? as u8;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, family, _) = get_udp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, hop_limit_opt(family), i32::from(val)),
            )
        }
        "[method]udp-socket.receive-buffer-size" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_udp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_RCVBUF).map(|v| v.max(0) as u64),
            )
        }
        "[method]udp-socket.set-receive-buffer-size" => {
            let h = req_u32(args, 0)?;
            let val = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_udp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_RCVBUF, val.min(i32::MAX as u64) as i32),
            )
        }
        "[method]udp-socket.send-buffer-size" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (cap_handle, _, _) = get_udp(rt, h)?;
            write_res_u64(
                mem_id,
                retptr,
                get_sockopt_i32(cap_handle, NET_OPT_SNDBUF).map(|v| v.max(0) as u64),
            )
        }
        "[method]udp-socket.set-send-buffer-size" => {
            let h = req_u32(args, 0)?;
            let val = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            if val == 0 {
                return write_res_unit(mem_id, retptr, Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let (cap_handle, _, _) = get_udp(rt, h)?;
            write_res_unit(
                mem_id,
                retptr,
                set_sockopt_i32(cap_handle, NET_OPT_SNDBUF, val.min(i32::MAX as u64) as i32),
            )
        }
        "[method]udp-socket.subscribe" => {
            let h = req_u32(args, 0)?;
            let _ = get_udp(rt, h)?;
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::AlwaysReady))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]incoming-datagram-stream.receive" => {
            let m = mem_id.ok_or_else(|| "missing memory for udp receive".to_owned())?;
            let h = req_u32(args, 0)?;
            let max_results = req_u64(args, 1)?.min(MAX_DATAGRAM_BATCH as u64) as usize;
            let retptr = req_u32(args, 2)?;
            let cap_handle = match rt.resources.get(h) {
                Some(HostResource::IncomingDatagramStream { cap_handle, .. }) => *cap_handle,
                _ => return Err(format!("invalid incoming-datagram-stream handle {h}")),
            };
            let mut datagrams = Vec::new();
            let mut addr_buf = [0u8; 32];
            let mut data_buf = vec![0u8; MAX_DATAGRAM_BYTES];
            for _ in 0..max_results {
                let mut desc = [0u8; 16];
                desc[0..4].copy_from_slice(&(addr_buf.as_mut_ptr() as u32).to_le_bytes());
                desc[4..8].copy_from_slice(&(addr_buf.len() as u32).to_le_bytes());
                desc[8..12].copy_from_slice(&(data_buf.as_mut_ptr() as u32).to_le_bytes());
                desc[12..16].copy_from_slice(&(data_buf.len() as u32).to_le_bytes());
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_NET_RECV,
                    flags: NET_MSG_ADDR | NET_RECV_NONBLOCK,
                    handle: cap_handle,
                    ptr: desc.as_ptr() as u32,
                    len: 16,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    if cqe.status == RING_EIO && cqe.aux == 11 {
                        break; // EAGAIN: no more queued datagrams
                    }
                    if datagrams.is_empty() {
                        let mut ret = [0u8; 12];
                        ret[0] = 1;
                        ret[4] = cqe_to_sock_error(cqe);
                        write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    break;
                }
                let n = (cqe.status as usize).min(data_buf.len());
                let addr_len = (cqe.aux as usize).min(addr_buf.len());
                let wasi_addr = wire_to_wasi_sockaddr(&addr_buf[..addr_len]).unwrap_or([0u8; 32]);
                datagrams.push((data_buf[..n].to_vec(), wasi_addr));
            }
            let dg_ty = crate::canon::ResolvedType::Record(vec![
                crate::canon::ty_bytes(),
                crate::canon::ty_ip_socket_address(),
            ]);
            let ty = crate::canon::ty_result(
                Some(crate::canon::ty_list(dg_ty)),
                Some(crate::canon::ResolvedType::Enum(21)),
            );
            let vals: Vec<crate::canon::CanonVal> = datagrams
                .into_iter()
                .map(|(data, addr)| {
                    crate::canon::CanonVal::Record(vec![
                        crate::canon::CanonVal::Bytes(data),
                        crate::canon::ip_socket_address_bytes_to_canon(&addr),
                    ])
                })
                .collect();
            let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                crate::canon::CanonVal::List(vals),
            ))));
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                StringEncoding::Utf8,
                retptr,
                ty,
                val,
            ))
        }
        "[method]incoming-datagram-stream.subscribe" => {
            let h = req_u32(args, 0)?;
            let cap_handle = match rt.resources.get(h) {
                Some(HostResource::IncomingDatagramStream { cap_handle, .. }) => *cap_handle,
                _ => return Err(format!("invalid incoming-datagram-stream handle {h}")),
            };
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::FdReady {
                    cap_handle,
                    mask: IO_POLL_IN | IO_POLL_ERR | IO_POLL_HUP,
                }))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]outgoing-datagram-stream.check-send" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            if !matches!(
                rt.resources.get(h),
                Some(HostResource::OutgoingDatagramStream { .. })
            ) {
                return Err(format!("invalid outgoing-datagram-stream handle {h}"));
            }
            write_res_u64(mem_id, retptr, Ok(MAX_DATAGRAM_BATCH as u64))
        }
        "[method]outgoing-datagram-stream.send" => {
            let m = mem_id.ok_or_else(|| "missing memory for udp send".to_owned())?;
            let h = req_u32(args, 0)?;
            let list_ptr = req_u32(args, 1)?;
            let list_len = req_u32(args, 2)? as usize;
            let retptr = req_u32(args, 3)?;
            let (cap_handle, family, remote_addr) = match rt.resources.get(h) {
                Some(HostResource::OutgoingDatagramStream {
                    cap_handle,
                    family,
                    remote_addr,
                }) => (*cap_handle, *family, *remote_addr),
                _ => return Err(format!("invalid outgoing-datagram-stream handle {h}")),
            };
            let count = list_len.min(MAX_DATAGRAM_BATCH);
            let mut sent = 0u64;
            for i in 0..count {
                let mut rec = [0u8; 44];
                let off = list_ptr
                    .checked_add((i * 44) as u32)
                    .ok_or("outgoing datagram list ptr overflow")?;
                if !guest_mem_read(m, off, &mut rec) {
                    return Err("guest memory read fault in udp send".to_owned());
                }
                let data_ptr = u32::from_le_bytes(rec[0..4].try_into().unwrap());
                let data_len = u32::from_le_bytes(rec[4..8].try_into().unwrap()) as usize;
                let has_addr = rec[8] != 0;
                if data_len > MAX_DATAGRAM_BYTES {
                    if sent == 0 {
                        return write_res_u64(mem_id, retptr, Err(SOCK_ERR_DATAGRAM_TOO_LARGE));
                    }
                    break;
                }
                let mut payload = vec![0u8; data_len];
                if data_len > 0 && !guest_mem_read(m, data_ptr, &mut payload) {
                    return Err("guest memory read fault in udp payload".to_owned());
                }
                let cqe = if has_addr {
                    let wire = match decode_mem_sockaddr(&rec[12..44], family) {
                        Ok(w) => w,
                        Err(e) => {
                            return write_res_u64(
                                mem_id,
                                retptr,
                                if sent > 0 { Ok(sent) } else { Err(e) },
                            );
                        }
                    };
                    if let Some(expected_peer) = remote_addr {
                        if wire_to_wasi_sockaddr(&wire) != Some(expected_peer) {
                            return write_res_u64(
                                mem_id,
                                retptr,
                                if sent > 0 {
                                    Ok(sent)
                                } else {
                                    Err(SOCK_ERR_INVALID_ARGUMENT)
                                },
                            );
                        }
                        ring_submit_one(GuestSqe {
                            opcode: OP_NET_SEND,
                            handle: cap_handle,
                            ptr: payload.as_ptr() as u32,
                            len: payload.len() as u32,
                            ..GuestSqe::default()
                        })
                    } else {
                        let mut desc = [0u8; 16];
                        desc[0..4].copy_from_slice(&(wire.as_ptr() as u32).to_le_bytes());
                        desc[4..8].copy_from_slice(&(wire.len() as u32).to_le_bytes());
                        desc[8..12].copy_from_slice(&(payload.as_ptr() as u32).to_le_bytes());
                        desc[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
                        ring_submit_one(GuestSqe {
                            opcode: OP_NET_SEND,
                            flags: NET_MSG_ADDR,
                            handle: cap_handle,
                            ptr: desc.as_ptr() as u32,
                            len: 16,
                            ..GuestSqe::default()
                        })
                    }
                } else if remote_addr.is_some() {
                    ring_submit_one(GuestSqe {
                        opcode: OP_NET_SEND,
                        handle: cap_handle,
                        ptr: payload.as_ptr() as u32,
                        len: payload.len() as u32,
                        ..GuestSqe::default()
                    })
                } else {
                    return write_res_u64(
                        mem_id,
                        retptr,
                        if sent > 0 {
                            Ok(sent)
                        } else {
                            Err(SOCK_ERR_INVALID_ARGUMENT)
                        },
                    );
                };
                if cqe.status < 0 {
                    if sent == 0 {
                        return write_res_u64(mem_id, retptr, Err(cqe_to_sock_error(cqe)));
                    }
                    break;
                }
                sent += 1;
            }
            write_res_u64(mem_id, retptr, Ok(sent))
        }
        "[method]outgoing-datagram-stream.subscribe" => {
            let h = req_u32(args, 0)?;
            let cap_handle = match rt.resources.get(h) {
                Some(HostResource::OutgoingDatagramStream { cap_handle, .. }) => *cap_handle,
                _ => return Err(format!("invalid outgoing-datagram-stream handle {h}")),
            };
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::FdReady {
                    cap_handle,
                    mask: IO_POLL_OUT | IO_POLL_ERR | IO_POLL_HUP,
                }))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        _ => Err(format!(
            "unsupported WASI sockets interface `wasi:sockets/udp::{name}`"
        )),
    }
}

// ---------------------------------------------------------------------------
// Helpers: sockopts & address codecs
// ---------------------------------------------------------------------------

pub(crate) fn get_tcp(rt: &ComponentRuntime, h: u32) -> Result<(u32, u8, TcpState), String> {
    match rt.resources.get(h) {
        Some(HostResource::TcpSocket {
            cap_handle,
            family,
            state,
            ..
        }) => Ok((*cap_handle, *family, *state)),
        _ => Err(format!("invalid tcp-socket handle {h}")),
    }
}

fn get_tcp_full(rt: &ComponentRuntime, h: u32) -> Result<(u32, u8, TcpState, u64), String> {
    match rt.resources.get(h) {
        Some(HostResource::TcpSocket {
            cap_handle,
            family,
            state,
            backlog,
        }) => Ok((*cap_handle, *family, *state, *backlog)),
        _ => Err(format!("invalid tcp-socket handle {h}")),
    }
}

pub(crate) fn get_udp(rt: &ComponentRuntime, h: u32) -> Result<(u32, u8, UdpState), String> {
    match rt.resources.get(h) {
        Some(HostResource::UdpSocket {
            cap_handle,
            family,
            state,
            ..
        }) => Ok((*cap_handle, *family, *state)),
        _ => Err(format!("invalid udp-socket handle {h}")),
    }
}

fn hop_limit_opt(family: u8) -> u64 {
    if family == FAMILY_IPV6 {
        NET_OPT_IPV6_UNICAST_HOPS
    } else {
        NET_OPT_IP_TTL
    }
}

pub fn set_sockopt_i32(cap_handle: u32, opt_id: u64, val: i32) -> Result<(), u8> {
    let raw = val.to_le_bytes();
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: NET_SOCKOPT_SET,
        handle: cap_handle,
        ptr: raw.as_ptr() as u32,
        len: 4,
        arg: opt_id,
        user_data: 0,
    });
    if cqe.status < 0 {
        Err(cqe_to_sock_error(cqe))
    } else {
        Ok(())
    }
}

fn get_sockopt_i32(cap_handle: u32, opt_id: u64) -> Result<i32, u8> {
    let mut raw = [0u8; 4];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: NET_SOCKOPT_GET,
        handle: cap_handle,
        ptr: raw.as_mut_ptr() as u32,
        len: 4,
        arg: opt_id,
        user_data: 0,
    });
    if cqe.status < 0 {
        Err(cqe_to_sock_error(cqe))
    } else {
        Ok(i32::from_le_bytes(raw))
    }
}

pub(crate) fn get_sockaddr_wasi(cap_handle: u32, sub_op: u16) -> Result<[u8; 32], u8> {
    let mut wire = [0u8; 32];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: sub_op,
        handle: cap_handle,
        ptr: wire.as_mut_ptr() as u32,
        len: wire.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Err(cqe_to_sock_error(cqe));
    }
    let n = (cqe.aux as usize).min(wire.len());
    wire_to_wasi_sockaddr(&wire[..n]).ok_or(SOCK_ERR_NOT_SUPPORTED)
}

/// Decodes flat `ip-socket-address` args starting at `base` into `shoken` `SockAddrWire`.
pub(crate) fn decode_flat_sockaddr(
    args: &[CoreVal],
    base: usize,
    expected_family: u8,
) -> Result<Vec<u8>, u8> {
    let disc = req_u32(args, base).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)? as u8;
    if disc != expected_family {
        return Err(SOCK_ERR_INVALID_ARGUMENT);
    }
    match disc {
        FAMILY_IPV4 => {
            let port = req_u32(args, base + 1).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)? as u16;
            let mut out = Vec::with_capacity(8);
            out.push(1);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            for i in 0..4 {
                out.push(req_u32(args, base + 2 + i).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)? as u8);
            }
            Ok(out)
        }
        FAMILY_IPV6 => {
            let port = req_u32(args, base + 1).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)? as u16;
            let flow = req_u32(args, base + 2).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)?;
            let mut out = Vec::with_capacity(28);
            out.push(2);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            for i in 0..8 {
                let seg =
                    req_u32(args, base + 3 + i).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)? as u16;
                out.extend_from_slice(&seg.to_be_bytes());
            }
            let scope = req_u32(args, base + 11).map_err(|_| SOCK_ERR_INVALID_ARGUMENT)?;
            out.extend_from_slice(&flow.to_le_bytes());
            out.extend_from_slice(&scope.to_le_bytes());
            Ok(out)
        }
        _ => Err(SOCK_ERR_INVALID_ARGUMENT),
    }
}

/// Decodes a 32-byte Canonical ABI `ip-socket-address` into `shoken` `SockAddrWire`.
fn decode_mem_sockaddr(buf: &[u8], expected_family: u8) -> Result<Vec<u8>, u8> {
    if buf.len() < 32 {
        return Err(SOCK_ERR_INVALID_ARGUMENT);
    }
    let disc = buf[0];
    if disc != expected_family {
        return Err(SOCK_ERR_INVALID_ARGUMENT);
    }
    match disc {
        FAMILY_IPV4 => {
            let port = u16::from_le_bytes([buf[4], buf[5]]);
            let mut out = Vec::with_capacity(8);
            out.push(1);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&buf[6..10]);
            Ok(out)
        }
        FAMILY_IPV6 => {
            let port = u16::from_le_bytes([buf[4], buf[5]]);
            let flow = u32::from_le_bytes(buf[8..12].try_into().unwrap());
            let scope = u32::from_le_bytes(buf[28..32].try_into().unwrap());
            let mut out = Vec::with_capacity(28);
            out.push(2);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            for i in 0..8 {
                let seg = u16::from_le_bytes([buf[12 + i * 2], buf[13 + i * 2]]);
                out.extend_from_slice(&seg.to_be_bytes());
            }
            out.extend_from_slice(&flow.to_le_bytes());
            out.extend_from_slice(&scope.to_le_bytes());
            Ok(out)
        }
        _ => Err(SOCK_ERR_INVALID_ARGUMENT),
    }
}

/// Encodes `shoken` `SockAddrWire` into 32-byte Canonical ABI `ip-socket-address`.
pub fn wire_to_wasi_sockaddr(wire: &[u8]) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    match *wire.first()? {
        1 if wire.len() >= 8 => {
            out[0] = FAMILY_IPV4;
            out[4..6].copy_from_slice(&wire[2..4]); // port
            out[6..10].copy_from_slice(&wire[4..8]); // ipv4 octets
            Some(out)
        }
        2 if wire.len() >= 20 => {
            out[0] = FAMILY_IPV6;
            out[4..6].copy_from_slice(&wire[2..4]); // port
            if wire.len() >= 28 {
                out[8..12].copy_from_slice(&wire[20..24]); // flow-info
                out[28..32].copy_from_slice(&wire[24..28]); // scope-id
            }
            for i in 0..8 {
                let seg = u16::from_be_bytes([wire[4 + i * 2], wire[5 + i * 2]]);
                out[12 + i * 2..14 + i * 2].copy_from_slice(&seg.to_le_bytes());
            }
            Some(out)
        }
        _ => None,
    }
}

/// Encodes `shoken` `SockAddrWire` into 18-byte Canonical ABI `ip-address`.
pub fn wire_to_wasi_ip(wire: &[u8]) -> Option<[u8; 18]> {
    let mut out = [0u8; 18];
    match *wire.first()? {
        1 if wire.len() >= 8 => {
            out[0] = FAMILY_IPV4;
            out[2..6].copy_from_slice(&wire[4..8]);
            Some(out)
        }
        2 if wire.len() >= 20 => {
            out[0] = FAMILY_IPV6;
            for i in 0..8 {
                let seg = u16::from_be_bytes([wire[4 + i * 2], wire[5 + i * 2]]);
                out[2 + i * 2..4 + i * 2].copy_from_slice(&seg.to_le_bytes());
            }
            Some(out)
        }
        _ => None,
    }
}

fn write_res_unit(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<(), u8>,
) -> Result<DispatchStep, String> {
    let bytes = match res {
        Ok(()) => [0u8, 0u8],
        Err(e) => [1u8, e],
    };
    write_retptr(mem_id, retptr, &bytes)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_ok_u32(mem_id: Option<u32>, retptr: u32, val: u32) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 0;
    ret[4..8].copy_from_slice(&val.to_le_bytes());
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_err_u32(mem_id: Option<u32>, retptr: u32, err: u8) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 1;
    ret[4] = err;
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_u64(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<u64, u8>,
) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 16];
    match res {
        Ok(v) => {
            ret[0] = 0;
            ret[8..16].copy_from_slice(&v.to_le_bytes());
        }
        Err(e) => {
            ret[0] = 1;
            ret[8] = e;
        }
    }
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_sockaddr_res(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<[u8; 32], u8>,
) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 36];
    match res {
        Ok(addr) => {
            ret[0] = 0;
            ret[4..36].copy_from_slice(&addr);
        }
        Err(e) => {
            ret[0] = 1;
            ret[4] = e;
        }
    }
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}
