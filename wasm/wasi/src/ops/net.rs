//! Shared capability-gated `OP_NET_*` and `OP_DNS_RESOLVE` ring primitives for
//! WASI 0.1 (`preview1`), WASI 0.2 (`sockets`, `http`), and WASI 0.3 (`wasi03`).

use crate::host::{
    GuestCqe, GuestSqe, NET_MSG_ADDR, NET_SOCKOPT_GET, NET_SOCKOPT_SET, OP_DNS_RESOLVE,
    OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND,
    OP_NET_SHUTDOWN, OP_NET_SOCKET, OP_NET_SOCKOPT, ring_submit_one,
};

/// Encodes the 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor
/// expected by `shoken` for `OP_NET_SEND | NET_MSG_ADDR` and
/// `OP_NET_RECV | NET_MSG_ADDR`.
pub fn encode_msg_addr_desc(
    addr_ptr: u32,
    addr_len: u32,
    data_ptr: u32,
    data_len: u32,
) -> [u8; 16] {
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&addr_ptr.to_le_bytes());
    desc[4..8].copy_from_slice(&addr_len.to_le_bytes());
    desc[8..12].copy_from_slice(&data_ptr.to_le_bytes());
    desc[12..16].copy_from_slice(&data_len.to_le_bytes());
    desc
}

pub fn socket_open(flags: u16) -> Result<u32, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.aux)
    }
}

pub fn socket_bind(cap_handle: u32, wire_addr: &[u8]) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_BIND,
        handle: cap_handle,
        ptr: wire_addr.as_ptr() as u32,
        len: wire_addr.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn socket_listen(cap_handle: u32, backlog: u64) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_LISTEN,
        handle: cap_handle,
        arg: backlog,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn socket_accept(cap_handle: u32) -> Result<u32, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_ACCEPT,
        handle: cap_handle,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.aux)
    }
}

pub fn socket_connect(cap_handle: u32, wire_addr: &[u8]) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_CONNECT,
        handle: cap_handle,
        ptr: wire_addr.as_ptr() as u32,
        len: wire_addr.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn socket_shutdown(cap_handle: u32, flags: u16) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SHUTDOWN,
        flags,
        handle: cap_handle,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn socket_send(cap_handle: u32, data: &[u8], flags: u16) -> Result<usize, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SEND,
        flags,
        handle: cap_handle,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.status as usize)
    }
}

pub fn socket_recv(cap_handle: u32, dst: &mut [u8], flags: u16) -> Result<usize, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_RECV,
        flags,
        handle: cap_handle,
        ptr: dst.as_mut_ptr() as u32,
        len: dst.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok((cqe.status as usize).min(dst.len()))
    }
}

/// Sends a datagram to `wire_addr` using `OP_NET_SEND | NET_MSG_ADDR` with the
/// kernel's 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor.
pub fn socket_sendto(
    cap_handle: u32,
    wire_addr: &[u8],
    data: &[u8],
    extra_flags: u16,
) -> Result<usize, GuestCqe> {
    let desc = encode_msg_addr_desc(
        wire_addr.as_ptr() as u32,
        wire_addr.len() as u32,
        data.as_ptr() as u32,
        data.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SEND,
        flags: NET_MSG_ADDR | extra_flags,
        handle: cap_handle,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.status as usize)
    }
}

/// Receives a datagram and its sender `SockAddrWire` via `OP_NET_RECV | NET_MSG_ADDR`,
/// returning `(data_len, addr_len)`.
pub fn socket_recvfrom(
    cap_handle: u32,
    addr_buf: &mut [u8],
    data_buf: &mut [u8],
    extra_flags: u16,
) -> Result<(usize, usize), GuestCqe> {
    let desc = encode_msg_addr_desc(
        addr_buf.as_mut_ptr() as u32,
        addr_buf.len() as u32,
        data_buf.as_mut_ptr() as u32,
        data_buf.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_RECV,
        flags: NET_MSG_ADDR | extra_flags,
        handle: cap_handle,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        let data_len = (cqe.status as usize).min(data_buf.len());
        let addr_len = (cqe.aux as usize).min(addr_buf.len());
        Ok((data_len, addr_len))
    }
}

pub fn socket_get_addr(cap_handle: u32, sub_op: u16) -> Result<([u8; 32], usize), GuestCqe> {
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
        Err(cqe)
    } else {
        Ok((wire, (cqe.aux as usize).min(wire.len())))
    }
}

pub fn socket_get_opt_i32(cap_handle: u32, opt_id: u64) -> Result<i32, GuestCqe> {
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
        Err(cqe)
    } else {
        Ok(i32::from_le_bytes(raw))
    }
}

pub fn socket_set_opt_i32(cap_handle: u32, opt_id: u64, val: i32) -> Result<(), GuestCqe> {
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
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

/// Resolves `host` via `OP_DNS_RESOLVE`, returning decoded `SockAddrWire` entries
/// stamped with `port`.
pub fn dns_resolve_wire_addrs(host: &str, port: u16) -> Result<Vec<Vec<u8>>, GuestCqe> {
    let mut out = vec![0u8; 4096];
    let desc = encode_msg_addr_desc(
        host.as_ptr() as u32,
        host.len() as u32,
        out.as_mut_ptr() as u32,
        out.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_DNS_RESOLVE,
        flags: 0,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(port),
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Err(cqe);
    }
    let n = (cqe.status as usize).min(out.len());
    Ok(parse_dns_wire_addrs(&out[..n]))
}

/// Parses concatenated IPv4 (8B) and IPv6 (28B) `SockAddrWire` records from an
/// `OP_DNS_RESOLVE` reply buffer.
pub fn parse_dns_wire_addrs(raw: &[u8]) -> Vec<Vec<u8>> {
    let mut res = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= raw.len() {
        match raw[pos] {
            1 if pos + 8 <= raw.len() => {
                res.push(raw[pos..pos + 8].to_vec());
                pos += 8;
            }
            2 if pos + 28 <= raw.len() => {
                res.push(raw[pos..pos + 28].to_vec());
                pos += 28;
            }
            _ => break,
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::{encode_msg_addr_desc, parse_dns_wire_addrs};

    #[test]
    fn msg_addr_desc_encodes_four_le_u32_fields() {
        let d = encode_msg_addr_desc(0x1000, 8, 0x2000, 512);
        assert_eq!(u32::from_le_bytes(d[0..4].try_into().unwrap()), 0x1000);
        assert_eq!(u32::from_le_bytes(d[4..8].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(d[8..12].try_into().unwrap()), 0x2000);
        assert_eq!(u32::from_le_bytes(d[12..16].try_into().unwrap()), 512);
    }

    #[test]
    fn parse_dns_wire_addrs_splits_v4_and_v6_records() {
        let mut raw = vec![1, 0, 80, 0, 127, 0, 0, 1];
        let mut v6 = vec![0u8; 28];
        v6[0] = 2;
        v6[2] = 80;
        v6[19] = 1;
        raw.extend_from_slice(&v6);
        let parsed = parse_dns_wire_addrs(&raw);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], vec![1, 0, 80, 0, 127, 0, 0, 1]);
        assert_eq!(parsed[1], v6);
    }
}
