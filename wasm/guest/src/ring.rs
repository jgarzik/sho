//! Shared `sho.ring_enter` guest client, synchronous submission with CQE
//! stashing, and common kernel-ring protocol helpers (IPC, clock, proc-info,
//! guest linear memory).

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;

pub use sho_abi::ring::{
    GuestCqe, GuestSqe, IPC_CALL_DRAIN_REPLY, OP_CLOCK_NOW, OP_IPC_CALL, OP_IPC_RECV, OP_IPC_SEND,
    OP_PROC_INFO, OP_WASM_CTL, PROC_INFO_STDIO, RING_EBUFFER_TOO_SMALL, RING_ECLOSED, RING_EIO,
    RING_ELIMIT, RING_OK, WASM_CTL_MEM_READ, WASM_CTL_MEM_WRITE,
};

/// High-bit tag separating synchronous `ring_submit_one` user-data IDs from
/// caller-assigned asynchronous operation IDs.
pub const SYNC_USER_DATA_BIT: u64 = 1u64 << 63;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "sho")]
unsafe extern "C" {
    #[link_name = "ring_enter"]
    fn sho_ring_enter(sq_ptr: u32, sq_len: u32, cq_ptr: u32, cq_cap: u32, min_complete: u32)
    -> i32;
}

/// Submits `sqes` and harvests completions into `cqes`, waiting for at least
/// `min_complete` entries. Passes `0` for empty slice pointers so dangling
/// Rust empty-slice pointers never cross the WASM boundary.
#[inline]
pub fn ring_enter(sqes: &[GuestSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32 {
    #[cfg(target_arch = "wasm32")]
    {
        let sq_ptr = if sqes.is_empty() {
            0
        } else {
            sqes.as_ptr() as usize as u32
        };
        let cq_ptr = if cqes.is_empty() {
            0
        } else {
            cqes.as_mut_ptr() as usize as u32
        };
        // SAFETY: `sqes` and `cqes` are valid aligned buffers in guest linear
        // memory for their declared lengths, or `0` when length is `0`.
        unsafe {
            sho_ring_enter(
                sq_ptr,
                sqes.len() as u32,
                cq_ptr,
                cqes.len() as u32,
                min_complete as u32,
            )
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (sqes, cqes, min_complete);
        RING_ECLOSED
    }
}

thread_local! {
    static NEXT_SYNC_UD: Cell<u64> = const { Cell::new(1) };
    static STASHED_CQES: RefCell<VecDeque<GuestCqe>> = const { RefCell::new(VecDeque::new()) };
}

/// Allocates a unique synchronous `user_data` token with `SYNC_USER_DATA_BIT` set.
#[inline]
pub fn next_sync_ud() -> u64 {
    NEXT_SYNC_UD.with(|cell| {
        let mut id = cell.get();
        if id == 0 {
            id = 1;
        }
        let next = id.wrapping_add(1) & !SYNC_USER_DATA_BIT;
        cell.set(if next == 0 { 1 } else { next });
        SYNC_USER_DATA_BIT | id
    })
}

/// Appends async CQEs harvested opportunistically to the tail of the stash queue.
#[inline]
pub fn stash_cqes(cqes: &[GuestCqe]) {
    if cqes.is_empty() {
        return;
    }
    STASHED_CQES.with(|q| q.borrow_mut().extend(cqes.iter().copied()));
}

/// Appends a single async CQE to the tail of the stash queue.
#[inline]
pub fn stash_cqe(cqe: GuestCqe) {
    STASHED_CQES.with(|q| q.borrow_mut().push_back(cqe));
}

/// Re-inserts unconsumed CQEs at the front of the stash queue while preserving
/// their relative FIFO order ahead of newer completions.
#[inline]
pub fn unstash_cqes_front(cqes: &[GuestCqe]) {
    if cqes.is_empty() {
        return;
    }
    STASHED_CQES.with(|q| {
        let mut dq = q.borrow_mut();
        for &cqe in cqes.iter().rev() {
            dq.push_front(cqe);
        }
    });
}

/// Drains all stashed CQEs into `out` in FIFO order.
#[inline]
pub fn drain_stashed_cqes(out: &mut Vec<GuestCqe>) {
    STASHED_CQES.with(|q| {
        let mut dq = q.borrow_mut();
        out.extend(dq.drain(..));
    });
}

/// Drains all stashed CQEs into a fresh `Vec`.
#[inline]
pub fn drain_stashed_cqes_vec() -> Vec<GuestCqe> {
    let mut out = Vec::new();
    drain_stashed_cqes(&mut out);
    out
}

/// Submits a single synchronous SQE and waits for its matching CQE.
///
/// If `sqe.user_data == 0`, assigns a fresh [`next_sync_ud`] token; otherwise
/// preserves the caller-supplied `user_data`. Any unrelated asynchronous CQEs
/// harvested while waiting are stashed in FIFO order for the guest event loop.
pub fn ring_submit_one(mut sqe: GuestSqe) -> GuestCqe {
    let ud = if sqe.user_data == 0 {
        let id = next_sync_ud();
        sqe.user_data = id;
        id
    } else {
        sqe.user_data
    };

    let mut cqes = [GuestCqe::default(); 16];
    let mut rc = ring_enter(&[sqe], &mut cqes, 1);
    loop {
        if rc < 0 {
            return GuestCqe {
                user_data: ud,
                status: rc,
                aux: 0,
            };
        }
        let n = (rc as usize).min(cqes.len());
        let mut matched: Option<GuestCqe> = None;
        STASHED_CQES.with(|q| {
            let mut dq = q.borrow_mut();
            for &c in &cqes[..n] {
                if matched.is_none() && c.user_data == ud {
                    matched = Some(c);
                } else {
                    dq.push_back(c);
                }
            }
        });
        if let Some(cqe) = matched {
            return cqe;
        }
        if n == 0 {
            return GuestCqe {
                user_data: ud,
                status: RING_ECLOSED,
                aux: 0,
            };
        }
        rc = ring_enter(&[], &mut cqes, 1);
    }
}

/// Like [`ring_submit_one`], but always overwrites `sqe.user_data` with a fresh
/// tagged [`next_sync_ud`] so legacy hardcoded sync tags can never collide with
/// async event-loop IDs.
#[inline]
pub fn ring_submit_one_sync(mut sqe: GuestSqe) -> GuestCqe {
    sqe.user_data = next_sync_ud();
    ring_submit_one(sqe)
}

/// Sends `payload` over IPC channel `handle`.
pub fn ipc_send(handle: u32, payload: &[u8]) -> i32 {
    ring_submit_one_sync(GuestSqe {
        opcode: OP_IPC_SEND,
        handle,
        ptr: payload.as_ptr() as usize as u32,
        len: payload.len() as u32,
        ..GuestSqe::default()
    })
    .status
}

/// Performs a synchronous request-reply `OP_IPC_CALL` on `handle`, growing
/// `out` automatically on `RING_EBUFFER_TOO_SMALL` up to `max_reply` bytes and
/// draining any oversized kernel reply with `IPC_CALL_DRAIN_REPLY`.
pub fn ipc_call(handle: u32, req: &[u8], out: &mut Vec<u8>, max_reply: usize) -> i32 {
    if out.len() < 64 * 1024 {
        out.resize(64 * 1024, 0);
    }
    let resp_arg = ((out.len() as u64) << 32) | (out.as_mut_ptr() as usize as u32 as u64);
    let mut cqe = ring_submit_one_sync(GuestSqe {
        opcode: OP_IPC_CALL,
        flags: 0,
        handle,
        ptr: req.as_ptr() as usize as u32,
        len: req.len() as u32,
        arg: resp_arg,
        user_data: 0,
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed == 0 || needed > max_reply {
            let _ = ring_submit_one_sync(GuestSqe {
                opcode: OP_IPC_CALL,
                flags: IPC_CALL_DRAIN_REPLY,
                handle,
                ptr: 0,
                len: 0,
                arg: 0,
                user_data: 0,
            });
            return RING_ELIMIT;
        }
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let drain_arg = ((out.len() as u64) << 32) | (out.as_mut_ptr() as usize as u32 as u64);
        cqe = ring_submit_one_sync(GuestSqe {
            opcode: OP_IPC_CALL,
            flags: IPC_CALL_DRAIN_REPLY,
            handle,
            ptr: 0,
            len: 0,
            arg: drain_arg,
            user_data: 0,
        });
    }
    if cqe.status >= 0 {
        out.truncate(cqe.status as usize);
    }
    cqe.status
}

/// Receives one complete IPC message from `handle` into `out`, resizing on
/// `RING_EBUFFER_TOO_SMALL` up to `max_msg` bytes.
pub fn ipc_recv(handle: u32, out: &mut Vec<u8>, max_msg: usize) -> i32 {
    if out.is_empty() {
        out.resize(4096.min(max_msg), 0);
    }
    loop {
        let cqe = ring_submit_one_sync(GuestSqe {
            opcode: OP_IPC_RECV,
            handle,
            ptr: out.as_mut_ptr() as usize as u32,
            len: out.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > max_msg || needed <= out.len() {
                return RING_ELIMIT;
            }
            out.resize(needed, 0);
            continue;
        }
        if cqe.status >= 0 {
            out.truncate(cqe.status as usize);
        }
        return cqe.status;
    }
}

/// Reads an 8-byte `u64` clock value via `OP_CLOCK_NOW`.
pub fn clock_read_u64(clock_flags: u16) -> Result<u64, GuestCqe> {
    let mut out = [0u8; 8];
    let cqe = ring_submit_one_sync(GuestSqe {
        opcode: OP_CLOCK_NOW,
        flags: clock_flags,
        ptr: out.as_mut_ptr() as usize as u32,
        len: 8,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(u64::from_le_bytes(out))
    }
}

/// Queries variable-length `OP_PROC_INFO` payload bytes and `cqe.aux`, resizing
/// automatically on `RING_EBUFFER_TOO_SMALL` up to `max_bytes`.
pub fn proc_info_bytes(flags: u16, max_bytes: usize) -> Result<(Vec<u8>, u32), GuestCqe> {
    let mut buf = vec![0u8; 4096.min(max_bytes)];
    loop {
        let cqe = ring_submit_one_sync(GuestSqe {
            opcode: OP_PROC_INFO,
            flags,
            ptr: buf.as_mut_ptr() as usize as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > max_bytes {
                return Err(cqe);
            }
            buf.resize(needed, 0);
            continue;
        }
        if cqe.status < 0 {
            return Err(cqe);
        }
        buf.truncate(cqe.status as usize);
        return Ok((buf, cqe.aux));
    }
}

/// Reads the `[stdin, stdout, stderr]` kernel channel handles via `PROC_INFO_STDIO`.
pub fn proc_stdio_handles() -> [u32; 3] {
    let mut out = [0u8; 12];
    let cqe = ring_submit_one_sync(GuestSqe {
        opcode: OP_PROC_INFO,
        flags: PROC_INFO_STDIO,
        ptr: out.as_mut_ptr() as usize as u32,
        len: 12,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        [0, 0, 0]
    } else {
        [
            u32::from_le_bytes([out[0], out[1], out[2], out[3]]),
            u32::from_le_bytes([out[4], out[5], out[6], out[7]]),
            u32::from_le_bytes([out[8], out[9], out[10], out[11]]),
        ]
    }
}

/// Reads `dst.len()` bytes from dynamic memory `mem_id` at `offset`.
pub fn guest_mem_read(mem_id: u32, offset: u32, dst: &mut [u8]) -> i32 {
    if dst.is_empty() {
        return RING_OK;
    }
    ring_submit_one_sync(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_READ,
        handle: mem_id,
        ptr: dst.as_mut_ptr() as usize as u32,
        len: dst.len() as u32,
        arg: u64::from(offset),
        user_data: 0,
    })
    .status
}

/// Writes `src` into dynamic memory `mem_id` at `offset`.
pub fn guest_mem_write(mem_id: u32, offset: u32, src: &[u8]) -> i32 {
    if src.is_empty() {
        return RING_OK;
    }
    ring_submit_one_sync(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_WRITE,
        handle: mem_id,
        ptr: src.as_ptr() as usize as u32,
        len: src.len() as u32,
        arg: u64::from(offset),
        user_data: 0,
    })
    .status
}

#[cfg(test)]
mod tests {
    use super::{
        GuestCqe, SYNC_USER_DATA_BIT, drain_stashed_cqes, next_sync_ud, stash_cqes,
        unstash_cqes_front,
    };

    #[test]
    fn unstash_cqes_front_preserves_fifo_order_ahead_of_newer_completions() {
        let mut sink = Vec::new();
        drain_stashed_cqes(&mut sink);
        sink.clear();

        let newer = [
            GuestCqe {
                user_data: 30,
                status: 3,
                aux: 0,
            },
            GuestCqe {
                user_data: 40,
                status: 4,
                aux: 0,
            },
        ];
        let unconsumed = [
            GuestCqe {
                user_data: 10,
                status: 1,
                aux: 0,
            },
            GuestCqe {
                user_data: 20,
                status: 2,
                aux: 0,
            },
        ];
        stash_cqes(&newer);
        unstash_cqes_front(&unconsumed);
        drain_stashed_cqes(&mut sink);

        let ids: Vec<u64> = sink.iter().map(|c| c.user_data).collect();
        assert_eq!(ids, vec![10, 20, 30, 40]);
    }

    #[test]
    fn next_sync_ud_sets_high_bit_and_is_monotonic() {
        let a = next_sync_ud();
        let b = next_sync_ud();
        assert_ne!(a & SYNC_USER_DATA_BIT, 0);
        assert_ne!(b & SYNC_USER_DATA_BIT, 0);
        assert_ne!(a, b);
    }
}
