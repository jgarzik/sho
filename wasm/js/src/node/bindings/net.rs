//! Networking (`OP_NET_*`), DNS (`OP_DNS_RESOLVE`), and sockaddr wire codec bindings.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::host::{
    GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_INET6,
    NET_MSG_ADDR, NET_OPT_BROADCAST, NET_OPT_IP_ADD_MEMBERSHIP, NET_OPT_IP_DROP_MEMBERSHIP,
    NET_OPT_IP_MULTICAST_IF, NET_OPT_IP_MULTICAST_LOOP, NET_OPT_IP_MULTICAST_TTL, NET_OPT_IP_TTL,
    NET_OPT_IPV6_ADD_MEMBERSHIP, NET_OPT_IPV6_DROP_MEMBERSHIP, NET_OPT_IPV6_MULTICAST_HOPS,
    NET_OPT_IPV6_MULTICAST_IF, NET_OPT_IPV6_MULTICAST_LOOP, NET_OPT_IPV6_UNICAST_HOPS,
    NET_OPT_IPV6_V6ONLY, NET_OPT_KEEPALIVE, NET_OPT_NODELAY, NET_OPT_RCVBUF, NET_OPT_REUSEADDR,
    NET_OPT_SNDBUF, NET_SHUT_RD, NET_SHUT_RDWR, NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM,
    NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL,
    OP_DNS_RESOLVE, OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV,
    OP_NET_SEND, OP_NET_SHUTDOWN, OP_NET_SOCKET, OP_NET_SOCKOPT, RING_OK, host_ring_submit_one,
};
use crate::node::{
    PendingAsyncOp, RingFd, SVC_NET_IF_RESOLVE, queue_fire_and_forget_sqe, submit_async_op,
};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    alloc_buffer, arg_bool, arg_f64, arg_str, arg_u32, borrow_js_bytes, cqe_err, extract_bytes,
    invoke_js_cb, js_buf_slice, on_async_accept_cb, on_async_dns_cb, on_async_read_cb,
    on_async_status_cb, set_prop, throw_msg_error, throw_sys_error,
};

// ---------------------------------------------------------------------------
// Sockaddr wire helpers matching `src/io.rs`
// ---------------------------------------------------------------------------

fn resolve_ipv6_scope_to_index(rt: &Runtime, scope: &str) -> Result<u32, String> {
    if scope.is_empty() {
        return Err("empty IPv6 scope identifier".to_owned());
    }
    if let Ok(idx) = scope.parse::<u32>() {
        return Ok(idx);
    }
    let mut body = Vec::with_capacity(1 + scope.len());
    body.push(0u8);
    body.extend_from_slice(scope.as_bytes());
    let bytes = crate::node::node_state(rt)
        .ok_or_else(|| format!("invalid IPv6 interface scope: {scope}"))?
        .service_call(SVC_NET_IF_RESOLVE, &body)
        .map_err(|_| format!("invalid IPv6 interface scope: {scope}"))?;
    if bytes.len() < 4 {
        return Err(format!("invalid IPv6 interface scope: {scope}"));
    }
    let idx = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if idx == 0 {
        return Err(format!("unknown IPv6 interface scope: {scope}"));
    }
    Ok(idx)
}

fn resolve_ipv6_index_to_scope(rt: &Runtime, scope_id: u32) -> String {
    let mut body = [0u8; 5];
    body[0] = 1u8;
    body[1..5].copy_from_slice(&scope_id.to_le_bytes());
    if let Some(bytes) = crate::node::node_state(rt)
        .and_then(|n| n.service_call(SVC_NET_IF_RESOLVE, &body).ok())
        && !bytes.is_empty()
    {
        return String::from_utf8_lossy(&bytes).into_owned();
    }
    scope_id.to_string()
}

pub(super) fn format_decoded_addr(rt: &Runtime, addr: String, fam: &str, scope_id: u32) -> String {
    if fam == "IPv6" && scope_id != 0 {
        format!("{addr}%{}", resolve_ipv6_index_to_scope(rt, scope_id))
    } else {
        addr
    }
}

fn parse_ipv6_multicast_ifindex(rt: &Runtime, iface: &str) -> Result<u32, String> {
    if iface.is_empty() || iface == "::" {
        return Ok(0);
    }
    if let Some((ip_part, scope)) = iface.split_once('%') {
        if !ip_part.is_empty() && ip_part.parse::<Ipv6Addr>().is_err() {
            return Err(format!("invalid IPv6 multicast interface: {iface}"));
        }
        return resolve_ipv6_scope_to_index(rt, scope);
    }
    if let Ok(idx) = iface.parse::<u32>() {
        return Ok(idx);
    }
    resolve_ipv6_scope_to_index(rt, iface)
}

fn encode_sockaddr_wire(rt: &Runtime, kind: u8, host: &str, port: u16) -> Result<Vec<u8>, String> {
    match kind {
        1 => {
            let ip: Ipv4Addr = if host.is_empty() || host == "0.0.0.0" {
                Ipv4Addr::UNSPECIFIED
            } else if host == "localhost" {
                Ipv4Addr::LOCALHOST
            } else {
                host.parse::<Ipv4Addr>()
                    .map_err(|_| format!("invalid IPv4 address: {host}"))?
            };
            let mut out = Vec::with_capacity(8);
            out.push(1);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&ip.octets());
            Ok(out)
        }
        2 => {
            let (addr_part, scope_opt) = match host.split_once('%') {
                Some((a, s)) => (a, Some(s)),
                None => (host, None),
            };
            let ip: Ipv6Addr = if addr_part.is_empty() || addr_part == "::" {
                Ipv6Addr::UNSPECIFIED
            } else if addr_part == "localhost" {
                Ipv6Addr::LOCALHOST
            } else {
                addr_part
                    .parse::<Ipv6Addr>()
                    .map_err(|_| format!("invalid IPv6 address: {host}"))?
            };
            let scope_id = match scope_opt {
                Some(scope) => resolve_ipv6_scope_to_index(rt, scope)?,
                None => 0,
            };
            let mut out = Vec::with_capacity(if scope_id != 0 { 28 } else { 20 });
            out.push(2);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&ip.octets());
            if scope_id != 0 {
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&scope_id.to_le_bytes());
            }
            Ok(out)
        }
        3 => {
            let pb = host.as_bytes();
            if pb.is_empty() || pb.len() > 107 {
                return Err("invalid Unix socket path length".to_owned());
            }
            let mut out = Vec::with_capacity(4 + pb.len());
            out.push(3);
            out.push(0);
            out.extend_from_slice(&(pb.len() as u16).to_le_bytes());
            out.extend_from_slice(pb);
            Ok(out)
        }
        _ => Err("unknown socket family".to_owned()),
    }
}

pub(super) fn decode_sockaddr_wire_one(
    buf: &[u8],
) -> Option<(String, u16, &'static str, u32, usize)> {
    if buf.len() < 4 {
        return None;
    }
    match buf[0] {
        1 if buf.len() >= 8 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let ip = Ipv4Addr::new(buf[4], buf[5], buf[6], buf[7]);
            Some((ip.to_string(), port, "IPv4", 0, 8))
        }
        2 if buf.len() >= 20 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let octets: [u8; 16] = buf[4..20].try_into().ok()?;
            let ip = Ipv6Addr::from(octets);
            let (scope_id, step) = if buf.len() >= 28 {
                (u32::from_le_bytes(buf[24..28].try_into().ok()?), 28)
            } else {
                (0, 20)
            };
            Some((ip.to_string(), port, "IPv6", scope_id, step))
        }
        3 => {
            let plen = u16::from_le_bytes([buf[2], buf[3]]) as usize;
            if buf.len() < 4 + plen {
                return None;
            }
            let s = String::from_utf8_lossy(&buf[4..4 + plen]).into_owned();
            Some((s, 0, "Unix", 0, 4 + plen))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Networking & DNS Bindings (`OP_NET_*`, `OP_DNS_RESOLVE`)
// ---------------------------------------------------------------------------

fn arg_port(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<u16> {
    let Some(v) = args.get(idx).copied() else {
        return Ok(0);
    };
    if v.is_undefined() || v.is_null() {
        return Ok(0);
    }
    let n = rt.to_number(v)?;
    if !n.is_finite() || n < 0.0 || n > 65535.0 || n.fract() != 0.0 {
        let err = rt.alloc_error(
            rt.intrinsics.range_error_proto,
            "RangeError",
            &format!("Port should be >= 0 and < 65536. Received {n}."),
        );
        if let Some(r) = err.as_object_ref() {
            let mut rt = rt.shadow_scope();
            rt.root_push(err)?;
            let code = rt.alloc_string("ERR_SOCKET_BAD_PORT".to_owned());
            set_prop(&mut rt, r, "code", code);
        }
        rt.pending_exception = err;
        return Err(JsThrow);
    }
    Ok(n as u16)
}

pub(super) fn b_net_listen(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let family = arg_u32(rt, args, 0, 1)? as u16; // 1=IPv4, 2=IPv6, 3=Unix
    let host = arg_str(rt, args, 1)?;
    let port = if family == 3 {
        0
    } else {
        arg_port(rt, args, 2)?
    };
    let backlog = u64::from(arg_u32(rt, args, 3, 511)?);

    // Encode address BEFORE creating the socket fd so invalid addresses cannot leak an fd.
    let addr_wire = encode_sockaddr_wire(rt, family as u8, &host, port)
        .map_err(|e| throw_msg_error(rt, &e))?;

    let sock_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: family | NET_SOCK_STREAM,
        ..GuestSqe::default()
    });
    if sock_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(sock_cqe), "socket", None));
    }
    let fd = RingFd::new(sock_cqe.aux);

    // Enable SO_REUSEADDR on TCP listeners.
    if family == NET_AF_INET || family == NET_AF_INET6 {
        let one = 1i32.to_le_bytes();
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_NET_SOCKOPT,
            flags: NET_SOCKOPT_SET,
            handle: fd.raw(),
            ptr: one.as_ptr() as u32,
            len: 4,
            arg: NET_OPT_REUSEADDR,
            ..GuestSqe::default()
        });
    }

    let bind_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_BIND,
        handle: fd.raw(),
        ptr: addr_wire.as_ptr() as u32,
        len: addr_wire.len() as u32,
        ..GuestSqe::default()
    });
    if bind_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(bind_cqe), "bind", None));
    }

    let listen_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_LISTEN,
        handle: fd.raw(),
        arg: backlog,
        ..GuestSqe::default()
    });
    if listen_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(listen_cqe), "listen", None));
    }
    Ok(JsValue::from_number(f64::from(fd.into_raw())))
}

pub(super) fn b_net_addr(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let peer = arg_bool(rt, args, 1);
    let mut buf = [0u8; 128];
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: if peer {
            NET_SOCKOPT_PEER_ADDR
        } else {
            NET_SOCKOPT_LOCAL_ADDR
        },
        handle: fd,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Ok(JsValue::NULL);
    }
    let n = (cqe.aux as usize).min(buf.len());
    let Some((addr, port, fam, scope_id, _)) = decode_sockaddr_wire_one(&buf[..n]) else {
        return Ok(JsValue::NULL);
    };
    let formatted_addr = format_decoded_addr(rt, addr, fam, scope_id);
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    if rt.try_root_push(obj).is_none() {
        return Ok(JsValue::NULL);
    }
    let s_addr = rt.alloc_string(formatted_addr);
    set_prop(rt, r, "address", s_addr);
    let s_fam = rt.alloc_string(fam.to_owned());
    set_prop(rt, r, "family", s_fam);
    set_prop(rt, r, "port", JsValue::from_i32(i32::from(port)));
    Ok(obj)
}

pub(super) fn b_net_accept_start(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let listen_fd = arg_u32(rt, args, 0, 0)?;
    let cb = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(2)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_ACCEPT,
            flags: NET_ACCEPT_MULTISHOT,
            handle: listen_fd,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: true,
            buf: Vec::new(),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(listen_fd),
            on_complete: on_async_accept_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_net_connect(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let family = arg_u32(rt, args, 0, 1)? as u16;
    let host = arg_str(rt, args, 1)?;
    let port = if family == 3 {
        0
    } else {
        arg_port(rt, args, 2)?
    };
    let cb = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);

    // Encode address BEFORE creating the socket fd so invalid addresses cannot leak an fd.
    let addr_wire = encode_sockaddr_wire(rt, family as u8, &host, port)
        .map_err(|e| throw_msg_error(rt, &e))?;

    let sock_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: family | NET_SOCK_STREAM,
        ..GuestSqe::default()
    });
    if sock_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(sock_cqe), "socket", None));
    }
    let fd = sock_cqe.aux;
    let buf = addr_wire;
    let ptr = buf.as_ptr() as u32;
    let len = buf.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_CONNECT,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    set_prop(rt, r, "fd", JsValue::from_number(f64::from(fd)));
    set_prop(rt, r, "ud", JsValue::from_number(ud as f64));
    Ok(obj)
}

pub(super) fn b_net_recv(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let max_len = (arg_u32(rt, args, 1, 65536)? as usize).clamp(1, MAX_IO_CHUNK_BYTES);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(3)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let mut buf = crate::node::node_state_mut(&mut *rt)
        .map_or_else(|| vec![0u8; max_len], |n| n.take_read_buf(max_len));
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_RECV,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_read_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_net_send(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let buf_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let buf = if let Some((bref, base, base_end)) = borrow_js_bytes(rt, buf_val) {
        let needed = base_end - base;
        let mut pooled = crate::node::node_state_mut(&mut *rt)
            .map_or_else(|| Vec::with_capacity(needed), |n| n.take_send_buf(needed));
        pooled.extend_from_slice(js_buf_slice(rt, bref, base, base_end));
        pooled
    } else {
        extract_bytes(rt, buf_val)?
    };
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let ptr = buf.as_ptr() as u32;
    let len = buf.len().min(MAX_IO_CHUNK_BYTES) as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_SEND,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_net_shutdown(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let how = match arg_u32(rt, args, 1, 1)? {
        0 => NET_SHUT_RD,
        2 => NET_SHUT_RDWR,
        _ => NET_SHUT_WR,
    };
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_SHUTDOWN,
            flags: how,
            handle: fd,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: false,
            multishot: false,
            buf: Vec::new(),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_net_set_opt(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let opt = match arg_str(rt, args, 1)?.as_str() {
        "nodelay" => NET_OPT_NODELAY,
        "keepalive" => NET_OPT_KEEPALIVE,
        "reuseaddr" => NET_OPT_REUSEADDR,
        _ => return Ok(JsValue::UNDEFINED),
    };
    let val = if arg_bool(rt, args, 2) { 1i32 } else { 0i32 }.to_le_bytes();
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: NET_SOCKOPT_SET,
        handle: fd,
        ptr: val.as_ptr() as u32,
        len: 4,
        arg: opt,
        ..GuestSqe::default()
    });
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_io_cancel(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let ud = arg_f64(rt, args, 0, 0.0)? as u64;
    if ud == 0 {
        return Ok(JsValue::UNDEFINED);
    }
    if crate::node::node_state_mut(rt).is_some_and(|n| n.cancel_async_op(ud)) {
        return Ok(JsValue::UNDEFINED);
    }
    queue_fire_and_forget_sqe(
        rt,
        GuestSqe {
            opcode: OP_CANCEL,
            arg: ud,
            ..GuestSqe::default()
        },
    );
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_io_set_ref(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let ud = arg_f64(rt, args, 0, 0.0)? as u64;
    let refed = arg_bool(rt, args, 1);
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_async_op_ref(ud, refed);
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_dns_resolve(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let host = arg_str(rt, args, 0)?;
    let family = arg_u32(rt, args, 1, 0)? as u16; // 0=any, 1=IPv4, 2=IPv6
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let host_box = host.into_bytes().into_boxed_slice();
    let mut out = vec![0u8; 4096];
    let mut desc = vec![0u8; 16].into_boxed_slice();
    desc[0..4].copy_from_slice(&(host_box.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(host_box.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let desc_ptr = desc.as_ptr() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_DNS_RESOLVE,
            flags: family,
            ptr: desc_ptr,
            len: 16,
            arg: 0,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: out,
            aux_buf: host_box,
            desc,
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: 0,
            on_complete: on_async_dns_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

// ---------------------------------------------------------------------------
// UDP Datagram Bindings (`node:dgram` over `OP_NET_*` `SOCK_DGRAM`)
// ---------------------------------------------------------------------------

fn on_async_dgram_recv_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status < 0 {
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[
                JsValue::from_i32(cqe.status),
                JsValue::NULL,
                JsValue::NULL,
                JsValue::from_i32(cqe_err(cqe)),
            ],
        );
    }
    let n = (cqe.status as usize).min(op.buf.len());
    let data = op.buf[..n].to_vec();
    let addr_len = (cqe.aux as usize).min(op.aux_buf.len());
    let decoded = decode_sockaddr_wire_one(&op.aux_buf[..addr_len]);

    let mut rt = rt.shadow_scope();
    let msg_val = alloc_buffer(&mut rt, data)?;
    rt.root(msg_val)?;
    let rinfo = rt.alloc_ordinary_object();
    rt.root(rinfo)?;
    let r = rinfo.as_object_ref().unwrap();
    if let Some((addr, port, fam, scope_id, _)) = decoded {
        let formatted_addr = format_decoded_addr(&rt, addr, fam, scope_id);
        let s_addr = rt.alloc_string(formatted_addr);
        set_prop(&mut rt, r, "address", s_addr);
        let s_fam = rt.alloc_string(fam.to_owned());
        set_prop(&mut rt, r, "family", s_fam);
        set_prop(&mut rt, r, "port", JsValue::from_i32(i32::from(port)));
    } else {
        let s_addr = rt.alloc_string(String::new());
        set_prop(&mut rt, r, "address", s_addr);
        let s_fam = rt.alloc_string("IPv4".to_owned());
        set_prop(&mut rt, r, "family", s_fam);
        set_prop(&mut rt, r, "port", JsValue::from_i32(0));
    }
    set_prop(&mut rt, r, "size", JsValue::from_number(n as f64));
    invoke_js_cb(
        &mut rt,
        op.js_cb,
        &[JsValue::from_i32(n as i32), msg_val, rinfo],
    )
}

pub(super) fn b_dgram_socket(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let family = arg_u32(rt, args, 0, 1)? as u16; // 1=IPv4, 2=IPv6
    let reuse_addr = arg_bool(rt, args, 1);
    let ipv6_only = arg_bool(rt, args, 2);
    let rcv_buf = arg_u32(rt, args, 3, 0)?;
    let snd_buf = arg_u32(rt, args, 4, 0)?;

    let sock_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: family | NET_SOCK_DGRAM,
        ..GuestSqe::default()
    });
    if sock_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(sock_cqe), "socket", None));
    }
    let fd = RingFd::new(sock_cqe.aux);
    let set_i32 = |opt: u64, v: i32| {
        let bytes = v.to_le_bytes();
        host_ring_submit_one(GuestSqe {
            opcode: OP_NET_SOCKOPT,
            flags: NET_SOCKOPT_SET,
            handle: fd.raw(),
            ptr: bytes.as_ptr() as u32,
            len: 4,
            arg: opt,
            ..GuestSqe::default()
        })
    };
    if reuse_addr {
        let _ = set_i32(NET_OPT_REUSEADDR, 1);
    }
    if family == NET_AF_INET6 && ipv6_only {
        let _ = set_i32(NET_OPT_IPV6_V6ONLY, 1);
    }
    if rcv_buf > 0 {
        let _ = set_i32(NET_OPT_RCVBUF, rcv_buf as i32);
    }
    if snd_buf > 0 {
        let _ = set_i32(NET_OPT_SNDBUF, snd_buf as i32);
    }
    Ok(JsValue::from_number(f64::from(fd.into_raw())))
}

pub(super) fn b_dgram_bind(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let family = arg_u32(rt, args, 1, 1)? as u8;
    let host = arg_str(rt, args, 2)?;
    let port = arg_port(rt, args, 3)?;
    let addr_wire =
        encode_sockaddr_wire(rt, family, &host, port).map_err(|e| throw_msg_error(rt, &e))?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_BIND,
        handle: fd,
        ptr: addr_wire.as_ptr() as u32,
        len: addr_wire.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "bind", None));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_dgram_connect(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let family = arg_u32(rt, args, 1, 0)? as u8;
    if family == 0 {
        // Disconnect UDP socket peer via `OP_NET_CONNECT` with `len == 0`.
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_NET_CONNECT,
            handle: fd,
            ptr: 0,
            len: 0,
            ..GuestSqe::default()
        });
        if cqe.status != RING_OK {
            return Err(throw_sys_error(rt, cqe_err(cqe), "connect", None));
        }
        return Ok(JsValue::UNDEFINED);
    }
    let host = arg_str(rt, args, 2)?;
    let port = arg_port(rt, args, 3)?;
    let addr_wire =
        encode_sockaddr_wire(rt, family, &host, port).map_err(|e| throw_msg_error(rt, &e))?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_CONNECT,
        handle: fd,
        ptr: addr_wire.as_ptr() as u32,
        len: addr_wire.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "connect", None));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_dgram_send(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let buf_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let data = if let Some((bref, base, base_end)) = borrow_js_bytes(rt, buf_val) {
        js_buf_slice(rt, bref, base, base_end).to_vec()
    } else {
        extract_bytes(rt, buf_val)?
    };
    let family = arg_u32(rt, args, 2, 0)? as u8;
    let cb = args.get(5).copied().unwrap_or(JsValue::UNDEFINED);

    if family == 0 {
        // Connected UDP socket send.
        let ptr = data.as_ptr() as u32;
        let len = data.len().min(MAX_IO_CHUNK_BYTES) as u32;
        let ud = submit_async_op(
            rt,
            GuestSqe {
                opcode: OP_NET_SEND,
                handle: fd,
                ptr,
                len,
                ..GuestSqe::default()
            },
            PendingAsyncOp {
                user_data: 0,
                refed: true,
                multishot: false,
                buf: data,
                aux_buf: Box::new([]),
                desc: Box::new([]),
                js_cb: cb,
                js_aux: JsValue::UNDEFINED,
                js_extra: JsValue::UNDEFINED,
                tag: u64::from(fd),
                on_complete: on_async_status_cb,
            },
        );
        return Ok(JsValue::from_number(ud as f64));
    }

    let host = arg_str(rt, args, 3)?;
    let port = arg_port(rt, args, 4)?;
    let addr_box = encode_sockaddr_wire(rt, family, &host, port)
        .map_err(|e| throw_msg_error(rt, &e))?
        .into_boxed_slice();
    let mut desc = vec![0u8; 16].into_boxed_slice();
    desc[0..4].copy_from_slice(&(addr_box.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(addr_box.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(data.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(data.len().min(MAX_IO_CHUNK_BYTES) as u32).to_le_bytes());
    let desc_ptr = desc.as_ptr() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_SEND,
            flags: NET_MSG_ADDR,
            handle: fd,
            ptr: desc_ptr,
            len: 16,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: data,
            aux_buf: addr_box,
            desc,
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_dgram_recv(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let max_len = (arg_u32(rt, args, 1, 65536)? as usize).clamp(1, MAX_IO_CHUNK_BYTES);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(3)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let mut data = vec![0u8; max_len];
    let mut addr_buf = vec![0u8; 128].into_boxed_slice();
    let mut desc = vec![0u8; 16].into_boxed_slice();
    desc[0..4].copy_from_slice(&(addr_buf.as_mut_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(addr_buf.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(data.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(data.len() as u32).to_le_bytes());
    let desc_ptr = desc.as_ptr() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_RECV,
            flags: NET_MSG_ADDR,
            handle: fd,
            ptr: desc_ptr,
            len: 16,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: false,
            buf: data,
            aux_buf: addr_buf,
            desc,
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_dgram_recv_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_dgram_sockopt(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let op_name = arg_str(rt, args, 1)?;
    let family = arg_u32(rt, args, 2, 1)?;
    let is_v6 = family == 2;

    let submit_set = |opt: u64, bytes: &[u8]| {
        host_ring_submit_one(GuestSqe {
            opcode: OP_NET_SOCKOPT,
            flags: NET_SOCKOPT_SET,
            handle: fd,
            ptr: bytes.as_ptr() as u32,
            len: bytes.len() as u32,
            arg: opt,
            ..GuestSqe::default()
        })
    };

    match op_name.as_str() {
        "broadcast" => {
            let v = if arg_bool(rt, args, 3) { 1i32 } else { 0i32 };
            let cqe = submit_set(NET_OPT_BROADCAST, &v.to_le_bytes());
            if cqe.status != RING_OK {
                return Err(throw_sys_error(rt, cqe_err(cqe), "setBroadcast", None));
            }
            Ok(JsValue::UNDEFINED)
        }
        "ttl" => {
            let v = arg_u32(rt, args, 3, 64)? as i32;
            let opt = if is_v6 {
                NET_OPT_IPV6_UNICAST_HOPS
            } else {
                NET_OPT_IP_TTL
            };
            let cqe = submit_set(opt, &v.to_le_bytes());
            if cqe.status != RING_OK {
                return Err(throw_sys_error(rt, cqe_err(cqe), "setTTL", None));
            }
            Ok(JsValue::from_i32(v))
        }
        "multicastTtl" => {
            let v = arg_u32(rt, args, 3, 1)? as i32;
            let opt = if is_v6 {
                NET_OPT_IPV6_MULTICAST_HOPS
            } else {
                NET_OPT_IP_MULTICAST_TTL
            };
            let cqe = submit_set(opt, &v.to_le_bytes());
            if cqe.status != RING_OK {
                return Err(throw_sys_error(rt, cqe_err(cqe), "setMulticastTTL", None));
            }
            Ok(JsValue::from_i32(v))
        }
        "multicastLoop" => {
            let v = if arg_bool(rt, args, 3) { 1i32 } else { 0i32 };
            let opt = if is_v6 {
                NET_OPT_IPV6_MULTICAST_LOOP
            } else {
                NET_OPT_IP_MULTICAST_LOOP
            };
            let cqe = submit_set(opt, &v.to_le_bytes());
            if cqe.status != RING_OK {
                return Err(throw_sys_error(
                    rt,
                    cqe_err(cqe),
                    "setMulticastLoopback",
                    None,
                ));
            }
            Ok(JsValue::from_bool(v != 0))
        }
        "multicastIf" => {
            let iface = arg_str(rt, args, 3)?;
            if is_v6 {
                let idx = parse_ipv6_multicast_ifindex(rt, &iface)
                    .map_err(|e| throw_msg_error(rt, &e))?;
                let cqe = submit_set(NET_OPT_IPV6_MULTICAST_IF, &idx.to_le_bytes());
                if cqe.status != RING_OK {
                    return Err(throw_sys_error(
                        rt,
                        cqe_err(cqe),
                        "setMulticastInterface",
                        None,
                    ));
                }
            } else {
                let ip: Ipv4Addr = if iface.is_empty() || iface == "0.0.0.0" {
                    Ipv4Addr::UNSPECIFIED
                } else {
                    iface
                        .parse()
                        .map_err(|_| throw_msg_error(rt, &format!("invalid IPv4: {iface}")))?
                };
                let cqe = submit_set(NET_OPT_IP_MULTICAST_IF, &ip.octets());
                if cqe.status != RING_OK {
                    return Err(throw_sys_error(
                        rt,
                        cqe_err(cqe),
                        "setMulticastInterface",
                        None,
                    ));
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        "addMembership" | "dropMembership" => {
            let is_add = op_name == "addMembership";
            let mcast_str = arg_str(rt, args, 3)?;
            let iface_str = args
                .get(4)
                .copied()
                .filter(|v| !v.is_undefined() && !v.is_null())
                .map(|v| rt.to_string_rust(v))
                .transpose()?
                .unwrap_or_default();
            if is_v6 {
                let mcast: Ipv6Addr = mcast_str.parse().map_err(|_| {
                    throw_msg_error(rt, &format!("invalid IPv6 multicast address: {mcast_str}"))
                })?;
                let ifindex = parse_ipv6_multicast_ifindex(rt, &iface_str)
                    .map_err(|e| throw_msg_error(rt, &e))?;
                let mut payload = [0u8; 20];
                payload[0..16].copy_from_slice(&mcast.octets());
                payload[16..20].copy_from_slice(&ifindex.to_le_bytes());
                let opt = if is_add {
                    NET_OPT_IPV6_ADD_MEMBERSHIP
                } else {
                    NET_OPT_IPV6_DROP_MEMBERSHIP
                };
                let cqe = submit_set(opt, &payload);
                if cqe.status != RING_OK {
                    return Err(throw_sys_error(rt, cqe_err(cqe), &op_name, None));
                }
            } else {
                let mcast: Ipv4Addr = mcast_str.parse().map_err(|_| {
                    throw_msg_error(rt, &format!("invalid IPv4 multicast address: {mcast_str}"))
                })?;
                let iface: Ipv4Addr = if iface_str.is_empty() || iface_str == "0.0.0.0" {
                    Ipv4Addr::UNSPECIFIED
                } else {
                    iface_str.parse().map_err(|_| {
                        throw_msg_error(rt, &format!("invalid IPv4 interface: {iface_str}"))
                    })?
                };
                let mut payload = [0u8; 8];
                payload[0..4].copy_from_slice(&mcast.octets());
                payload[4..8].copy_from_slice(&iface.octets());
                let opt = if is_add {
                    NET_OPT_IP_ADD_MEMBERSHIP
                } else {
                    NET_OPT_IP_DROP_MEMBERSHIP
                };
                let cqe = submit_set(opt, &payload);
                if cqe.status != RING_OK {
                    return Err(throw_sys_error(rt, cqe_err(cqe), &op_name, None));
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        "setRcvBuf" | "setSndBuf" => {
            let v = arg_u32(rt, args, 3, 0)? as i32;
            let opt = if op_name == "setRcvBuf" {
                NET_OPT_RCVBUF
            } else {
                NET_OPT_SNDBUF
            };
            let cqe = submit_set(opt, &v.to_le_bytes());
            if cqe.status != RING_OK {
                return Err(throw_sys_error(rt, cqe_err(cqe), &op_name, None));
            }
            Ok(JsValue::UNDEFINED)
        }
        "getRcvBuf" | "getSndBuf" => {
            let opt = if op_name == "getRcvBuf" {
                NET_OPT_RCVBUF
            } else {
                NET_OPT_SNDBUF
            };
            let mut out = [0u8; 4];
            let cqe = host_ring_submit_one(GuestSqe {
                opcode: OP_NET_SOCKOPT,
                flags: NET_SOCKOPT_GET,
                handle: fd,
                ptr: out.as_mut_ptr() as u32,
                len: 4,
                arg: opt,
                ..GuestSqe::default()
            });
            if cqe.status != RING_OK {
                return Err(throw_sys_error(rt, cqe_err(cqe), &op_name, None));
            }
            Ok(JsValue::from_i32(i32::from_le_bytes(out)))
        }
        _ => Err(throw_msg_error(
            rt,
            &format!("unknown dgram option: {op_name}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_sockaddr_wire_one, encode_sockaddr_wire, format_decoded_addr};
    use crate::runtime::Runtime;

    #[test]
    fn ipv6_scoped_sockaddr_wire_roundtrips_scope_id() {
        let rt = Runtime::new();
        let wire = encode_sockaddr_wire(&rt, 2, "fe80::1%7", 5353).expect("encode scoped ipv6");
        assert_eq!(wire.len(), 28);
        let (addr, port, fam, scope_id, step) =
            decode_sockaddr_wire_one(&wire).expect("decode scoped ipv6");
        assert_eq!(addr, "fe80::1");
        assert_eq!(port, 5353);
        assert_eq!(fam, "IPv6");
        assert_eq!(scope_id, 7);
        assert_eq!(step, 28);
        assert_eq!(format_decoded_addr(&rt, addr, fam, scope_id), "fe80::1%7");
    }
}
