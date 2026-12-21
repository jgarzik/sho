//! Unified host stream I/O primitives shared by WASI 0.2 (`wasi:io/streams`)
//! and WASI 0.3 (`HostStreamSource` / `HostStreamConsumer`) over `sho.ring_enter`.
//!
//! Keeping socket/fd chunk reads, positioned/append chunk writes, overflow
//! guards, and non-blocking readiness polling in one module eliminates
//! behavioral drift between WASI 0.2 and WASI 0.3 streams.

use crate::host::{
    FS_WRITE_APPEND, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, NET_RECV_NONBLOCK, OP_CANCEL, OP_FS_READ, OP_FS_WRITE, OP_IO_POLL,
    OP_NET_RECV, OP_NET_SEND, OP_TIMEOUT, RING_EIO, ring_enter, ring_submit_one,
};

/// Result of a single bounded host stream read (fd or socket).
#[derive(Debug)]
pub enum IoReadOutcome {
    /// Bytes read (`1..=max_len`).
    Data(Vec<u8>),
    /// Non-blocking stream has no data ready right now (`EAGAIN` / `EINTR` or
    /// `OP_IO_POLL` not ready).
    WouldBlock,
    /// Clean EOF (`status == 0` or zero cap handle).
    Eof,
    /// Positioned read offset exceeds `i64::MAX`.
    InvalidOffset,
    /// Kernel ring error CQE.
    Err(GuestCqe),
}

/// Result of a chunked write of an entire byte slice to a host fd or socket.
#[derive(Debug)]
pub enum IoWriteOutcome {
    /// All bytes written.
    Ok,
    /// Peer/fd closed (`status == 0`).
    Closed,
    /// Positioned write offset exceeds `i64::MAX` before writing.
    InvalidOffset,
    /// Positioned write offset overflowed `i64::MAX` mid-write.
    OffsetOverflow,
    /// Kernel ring error CQE.
    Err(GuestCqe),
}

/// Non-blocking one-shot readiness check for `cap_handle` against `mask`
/// (`IO_POLL_*`), racing `OP_IO_POLL` against a zero-duration `OP_TIMEOUT`
/// and stashing any unrelated async CQEs safely.
pub fn fd_poll_ready_now(cap_handle: u32, mask: u16) -> bool {
    let sqes = [
        GuestSqe {
            opcode: OP_IO_POLL,
            flags: mask,
            handle: cap_handle,
            user_data: 1,
            ..GuestSqe::default()
        },
        GuestSqe {
            opcode: OP_TIMEOUT,
            arg: 0,
            user_data: 2,
            ..GuestSqe::default()
        },
    ];
    let mut cqes = [GuestCqe::default(); 8];
    let mut fd_ready = false;
    let mut got1 = false;
    let mut got2 = false;
    let mut submitted = false;
    while !got1 && !got2 {
        let n = if !submitted {
            submitted = true;
            ring_enter(&sqes, &mut cqes, 1)
        } else {
            ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            return false;
        }
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data == 1 {
                got1 = true;
                fd_ready = c.status >= 0;
            } else if c.user_data == 2 {
                got2 = true;
            } else {
                crate::host::stash_async_cqe(*c);
            }
        }
    }
    let mut cancels = Vec::with_capacity(2);
    let mut need_c1 = false;
    let mut need_c2 = false;
    if !got1 {
        need_c1 = true;
        cancels.push(GuestSqe {
            opcode: OP_CANCEL,
            arg: 1,
            user_data: 99,
            ..GuestSqe::default()
        });
    }
    if !got2 {
        need_c2 = true;
        cancels.push(GuestSqe {
            opcode: OP_CANCEL,
            arg: 2,
            user_data: 98,
            ..GuestSqe::default()
        });
    }
    if !cancels.is_empty() {
        let mut drain = [GuestCqe::default(); 8];
        let mut got_c1 = !need_c1;
        let mut got_c2 = !need_c2;
        let k = ring_enter(&cancels, &mut drain, cancels.len() as u32);
        if k > 0 {
            for c in &drain[..(k as usize).min(drain.len())] {
                match c.user_data {
                    1 => {
                        got1 = true;
                        if c.status >= 0 {
                            fd_ready = true;
                        }
                    }
                    2 => got2 = true,
                    99 => got_c1 = true,
                    98 => got_c2 = true,
                    _ => crate::host::stash_async_cqe(*c),
                }
            }
        }
        while !(got1 && got2 && got_c1 && got_c2) {
            let k2 = ring_enter(&[], &mut drain, 1);
            if k2 <= 0 {
                break;
            }
            for c in &drain[..(k2 as usize).min(drain.len())] {
                match c.user_data {
                    1 => {
                        got1 = true;
                        if c.status >= 0 {
                            fd_ready = true;
                        }
                    }
                    2 => got2 = true,
                    99 => got_c1 = true,
                    98 => got_c2 = true,
                    _ => crate::host::stash_async_cqe(*c),
                }
            }
        }
    }
    fd_ready
}

/// Reads up to `max_len` (clamped to `MAX_IO_CHUNK_BYTES`) from a socket capability.
pub fn read_socket_chunk(cap_handle: u32, max_len: usize, blocking: bool) -> IoReadOutcome {
    if cap_handle == 0 {
        return IoReadOutcome::Eof;
    }
    let want = max_len.clamp(1, MAX_IO_CHUNK_BYTES);
    let mut buf = vec![0u8; want];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_RECV,
        flags: if blocking { 0 } else { NET_RECV_NONBLOCK },
        handle: cap_handle,
        ptr: buf.as_mut_ptr() as u32,
        len: want as u32,
        ..GuestSqe::default()
    });
    if cqe.status > 0 {
        buf.truncate(cqe.status as usize);
        IoReadOutcome::Data(buf)
    } else if cqe.status == 0 {
        IoReadOutcome::Eof
    } else if !blocking && cqe.status == RING_EIO && (cqe.aux == 11 || cqe.aux == 4) {
        IoReadOutcome::WouldBlock
    } else {
        IoReadOutcome::Err(cqe)
    }
}

/// Reads up to `max_len` (clamped to `MAX_IO_CHUNK_BYTES`) from a file/stdio
/// capability, advancing `*file_offset` when positioned.
pub fn read_fd_chunk(
    cap_handle: u32,
    file_offset: &mut Option<u64>,
    max_len: usize,
    blocking: bool,
    check_stream_poll: bool,
) -> IoReadOutcome {
    if cap_handle == 0 {
        return IoReadOutcome::Eof;
    }
    if let Some(off) = *file_offset
        && off > i64::MAX as u64
    {
        return IoReadOutcome::InvalidOffset;
    }
    if !blocking
        && check_stream_poll
        && !fd_poll_ready_now(
            cap_handle,
            IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
        )
    {
        return IoReadOutcome::WouldBlock;
    }
    let want = max_len.clamp(1, MAX_IO_CHUNK_BYTES);
    let mut buf = vec![0u8; want];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_READ,
        handle: cap_handle,
        ptr: buf.as_mut_ptr() as u32,
        len: want as u32,
        arg: file_offset.unwrap_or(u64::MAX),
        ..GuestSqe::default()
    });
    if cqe.status > 0 {
        let n = cqe.status as usize;
        if let Some(off) = file_offset.as_mut() {
            *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
        }
        buf.truncate(n);
        IoReadOutcome::Data(buf)
    } else if cqe.status == 0 {
        IoReadOutcome::Eof
    } else if !blocking
        && check_stream_poll
        && cqe.status == RING_EIO
        && (cqe.aux == 11 || cqe.aux == 4)
    {
        IoReadOutcome::WouldBlock
    } else {
        IoReadOutcome::Err(cqe)
    }
}

/// Writes `bytes` in bounded `MAX_IO_CHUNK_BYTES` chunks to a socket capability.
pub fn write_socket_all(cap_handle: u32, bytes: &[u8]) -> IoWriteOutcome {
    if cap_handle == 0 {
        return IoWriteOutcome::Ok;
    }
    let mut written = 0usize;
    while written < bytes.len() {
        let chunk = (bytes.len() - written).min(MAX_IO_CHUNK_BYTES);
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_SEND,
            handle: cap_handle,
            ptr: bytes[written..].as_ptr() as u32,
            len: chunk as u32,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return IoWriteOutcome::Err(cqe);
        }
        if cqe.status == 0 {
            return IoWriteOutcome::Closed;
        }
        written += cqe.status as usize;
    }
    IoWriteOutcome::Ok
}

/// Writes `bytes` in bounded `MAX_IO_CHUNK_BYTES` chunks to a file/stdio
/// capability, advancing `*file_offset` when positioned and enforcing `i64::MAX`.
pub fn write_fd_all(
    cap_handle: u32,
    file_offset: &mut Option<u64>,
    append: bool,
    bytes: &[u8],
) -> IoWriteOutcome {
    if cap_handle == 0 {
        return IoWriteOutcome::Ok;
    }
    if !append
        && let Some(off) = *file_offset
        && off > i64::MAX as u64
    {
        return IoWriteOutcome::InvalidOffset;
    }
    let mut written = 0usize;
    while written < bytes.len() {
        if !append
            && let Some(off) = *file_offset
            && off > i64::MAX as u64
        {
            return IoWriteOutcome::OffsetOverflow;
        }
        let chunk = (bytes.len() - written).min(MAX_IO_CHUNK_BYTES);
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_WRITE,
            flags: if append { FS_WRITE_APPEND } else { 0 },
            handle: cap_handle,
            ptr: bytes[written..].as_ptr() as u32,
            len: chunk as u32,
            arg: if append {
                u64::MAX
            } else {
                file_offset.unwrap_or(u64::MAX)
            },
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return IoWriteOutcome::Err(cqe);
        }
        if cqe.status == 0 {
            return IoWriteOutcome::Closed;
        }
        let n = cqe.status as usize;
        if let Some(off) = file_offset.as_mut() {
            *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
        }
        written += n;
    }
    IoWriteOutcome::Ok
}
