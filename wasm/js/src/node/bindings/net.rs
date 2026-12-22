//! Networking (`OP_NET_*`), DNS (`OP_DNS_RESOLVE`), and sockaddr wire codec bindings.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::host::{
    GuestSqe, MAX_IO_CHUNK_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_INET6,
    NET_OPT_KEEPALIVE, NET_OPT_NODELAY, NET_OPT_REUSEADDR, NET_SHUT_RD, NET_SHUT_RDWR, NET_SHUT_WR,
    NET_SOCK_STREAM, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL,
    OP_DNS_RESOLVE, OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV,
    OP_NET_SEND, OP_NET_SHUTDOWN, OP_NET_SOCKET, OP_NET_SOCKOPT, RING_OK, host_ring_submit_one,
};
use crate::node::{PendingAsyncOp, RingFd, queue_fire_and_forget_sqe, submit_async_op};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    arg_bool, arg_f64, arg_str, arg_u32, borrow_js_bytes, cqe_err, extract_bytes, js_buf_slice,
    on_async_accept_cb, on_async_dns_cb, on_async_read_cb, on_async_status_cb, set_prop,
    throw_msg_error, throw_sys_error,
};

// ---------------------------------------------------------------------------
// Sockaddr wire helpers matching `src/io.rs`
// ---------------------------------------------------------------------------

fn encode_sockaddr_wire(kind: u8, host: &str, port: u16) -> Result<Vec<u8>, String> {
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
            let ip: Ipv6Addr = if host.is_empty() || host == "::" {
                Ipv6Addr::UNSPECIFIED
            } else if host == "localhost" {
                Ipv6Addr::LOCALHOST
            } else {
                host.parse::<Ipv6Addr>()
                    .map_err(|_| format!("invalid IPv6 address: {host}"))?
            };
            let mut out = Vec::with_capacity(20);
            out.push(2);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&ip.octets());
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

pub(super) fn decode_sockaddr_wire_one(buf: &[u8]) -> Option<(String, u16, &'static str, usize)> {
    if buf.len() < 4 {
        return None;
    }
    match buf[0] {
        1 if buf.len() >= 8 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let ip = Ipv4Addr::new(buf[4], buf[5], buf[6], buf[7]);
            Some((ip.to_string(), port, "IPv4", 8))
        }
        2 if buf.len() >= 20 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let octets: [u8; 16] = buf[4..20].try_into().ok()?;
            let ip = Ipv6Addr::from(octets);
            let step = if buf.len() >= 28 { 28 } else { 20 };
            Some((ip.to_string(), port, "IPv6", step))
        }
        3 => {
            let plen = u16::from_le_bytes([buf[2], buf[3]]) as usize;
            if buf.len() < 4 + plen {
                return None;
            }
            let s = String::from_utf8_lossy(&buf[4..4 + plen]).into_owned();
            Some((s, 0, "Unix", 4 + plen))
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
    let addr_wire =
        encode_sockaddr_wire(family as u8, &host, port).map_err(|e| throw_msg_error(rt, &e))?;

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
    let Some((addr, port, fam, _)) = decode_sockaddr_wire_one(&buf[..n]) else {
        return Ok(JsValue::NULL);
    };
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.try_root_push(obj).is_none() {
        return Ok(JsValue::NULL);
    }
    let s_addr = rt.alloc_string(addr);
    set_prop(rt, r, "address", s_addr);
    let s_fam = rt.alloc_string(fam.to_owned());
    set_prop(rt, r, "family", s_fam);
    set_prop(rt, r, "port", JsValue::from_i32(i32::from(port)));
    rt.shadow.pop_to(saved);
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
    let addr_wire =
        encode_sockaddr_wire(family as u8, &host, port).map_err(|e| throw_msg_error(rt, &e))?;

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
    if let Some(node) = crate::node::node_state_mut(&mut *rt) {
        // Fast path: if the SQE is still queued and has not been submitted to
        // the host yet, drop it locally with zero ring syscall.
        if let Some(pos) = node.queued_sqes.iter().position(|s| s.user_data == ud) {
            node.queued_sqes.remove(pos);
            if let Some(op) = node.async_ops.remove(&ud) {
                node.recycle_read_buf(op.buf);
            }
            return Ok(JsValue::UNDEFINED);
        }
        // Already submitted to host: disarm the JS callback and unref the op
        // WITHOUT dropping `op.buf` yet so any in-flight kernel `io_uring`
        // completion cannot write into freed linear memory; `dispatch_async_cqe`
        // reclaims `op` once the terminal CQE arrives.
        if let Some(op) = node.async_ops.get_mut(&ud) {
            op.refed = false;
            op.multishot = false;
            op.js_cb = JsValue::UNDEFINED;
            op.js_aux = JsValue::UNDEFINED;
            op.js_extra = JsValue::UNDEFINED;
        }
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
    if let Some(node) = crate::node::node_state_mut(&mut *rt)
        && let Some(op) = node.async_ops.get_mut(&ud)
    {
        op.refed = refed;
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
