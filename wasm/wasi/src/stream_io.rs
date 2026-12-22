//! Unified host stream I/O primitives shared by WASI 0.2 (`wasi:io/streams`)
//! and WASI 0.3 (`HostStreamSource` / `HostStreamConsumer`) over `sho.ring_enter`.
//!
//! Keeping socket/fd chunk reads, positioned/append chunk writes, overflow
//! guards, and non-blocking readiness polling in one module eliminates
//! behavioral drift between WASI 0.2 and WASI 0.3 streams.

use crate::host::{
    FS_WRITE_APPEND, GuestCqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, NET_RECV_NONBLOCK, RING_EIO,
};
pub use crate::ops::fd_poll_ready_now;
use crate::ops::fs as ops_fs;
use crate::ops::net as ops_net;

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

/// Reads up to `max_len` (clamped to `MAX_IO_CHUNK_BYTES`) from a socket capability.
pub fn read_socket_chunk(cap_handle: u32, max_len: usize, blocking: bool) -> IoReadOutcome {
    if cap_handle == 0 {
        return IoReadOutcome::Eof;
    }
    let want = max_len.clamp(1, MAX_IO_CHUNK_BYTES);
    let mut buf = vec![0u8; want];
    let flags = if blocking { 0 } else { NET_RECV_NONBLOCK };
    match ops_net::socket_recv(cap_handle, &mut buf, flags) {
        Ok(0) => IoReadOutcome::Eof,
        Ok(n) => {
            buf.truncate(n);
            IoReadOutcome::Data(buf)
        }
        Err(cqe) if !blocking && cqe.status == RING_EIO && (cqe.aux == 11 || cqe.aux == 4) => {
            IoReadOutcome::WouldBlock
        }
        Err(cqe) => IoReadOutcome::Err(cqe),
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
    match ops_fs::read(cap_handle, &mut buf, file_offset.unwrap_or(u64::MAX)) {
        Ok(0) => IoReadOutcome::Eof,
        Ok(n) => {
            if let Some(off) = file_offset.as_mut() {
                *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
            }
            buf.truncate(n);
            IoReadOutcome::Data(buf)
        }
        Err(cqe)
            if !blocking
                && check_stream_poll
                && cqe.status == RING_EIO
                && (cqe.aux == 11 || cqe.aux == 4) =>
        {
            IoReadOutcome::WouldBlock
        }
        Err(cqe) => IoReadOutcome::Err(cqe),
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
        match ops_net::socket_send(cap_handle, &bytes[written..written + chunk], 0) {
            Ok(0) => return IoWriteOutcome::Closed,
            Ok(n) => written += n,
            Err(cqe) => return IoWriteOutcome::Err(cqe),
        }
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
        let flags = if append { FS_WRITE_APPEND } else { 0 };
        let offset = if append {
            u64::MAX
        } else {
            file_offset.unwrap_or(u64::MAX)
        };
        match ops_fs::write(cap_handle, &bytes[written..written + chunk], offset, flags) {
            Ok(0) => return IoWriteOutcome::Closed,
            Ok(n) => {
                if let Some(off) = file_offset.as_mut() {
                    *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
                }
                written += n;
            }
            Err(cqe) => return IoWriteOutcome::Err(cqe),
        }
    }
    IoWriteOutcome::Ok
}
