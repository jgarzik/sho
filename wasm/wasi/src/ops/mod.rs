//! Shared low-level kernel capability primitives for `shomado-wasi`.
//!
//! Unifies `sho.ring_enter` submission, timeout racing, batched poll+cancel
//! draining, clocks/randomness, filesystem, sockets/DNS, and HTTP/1.1+TLS wire
//! transport across WASI 0.1 (`preview1`), WASI 0.2 (`wasi_core`, `fs`,
//! `sockets`, `http`), and WASI 0.3 (`wasi03`, `http03`, `async_abi`, `serve`).

pub mod clock;
pub mod fs;
pub mod http;
pub mod net;

use crate::host::{
    GuestCqe, GuestSqe, OP_CANCEL, OP_IO_CLOSE, OP_IO_POLL, OP_TIMEOUT, ring_enter,
    ring_submit_one, stash_async_cqe,
};

const MAX_BATCH_SQES: usize = 256;
const CANCEL_UD_BASE: u64 = 0x8000_0000;

/// Closes kernel capability handle `handle`, returning any ring error CQE.
pub fn close_cap(handle: u32) -> Result<(), GuestCqe> {
    if handle == 0 {
        return Ok(());
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

/// Best-effort close of kernel capability handle `handle` (ignores errors).
pub fn close_cap_quiet(handle: u32) {
    let _ = close_cap(handle);
}

/// Races `primary` (`user_data = 1`) against a relative `OP_TIMEOUT(timeout_ns)`
/// (`user_data = 2`), stashing unrelated async CQEs and cancelling/reaping the
/// losing SQE and all cancel CQEs before returning.
///
/// Returns `Some(cqe)` if `primary` completed before the timeout (or succeeded
/// concurrently while being cancelled), or `None` on timeout or ring error.
pub fn ring_race_with_timeout(primary: GuestSqe, timeout_ns: u64) -> Option<GuestCqe> {
    let mut sqe1 = primary;
    sqe1.user_data = 1;
    let sqes = [
        sqe1,
        GuestSqe {
            opcode: OP_TIMEOUT,
            arg: timeout_ns,
            user_data: 2,
            ..GuestSqe::default()
        },
    ];
    let mut cqes = [GuestCqe::default(); 8];
    let mut got1: Option<GuestCqe> = None;
    let mut got2 = false;
    let mut submitted = false;
    while got1.is_none() && !got2 {
        let n = if !submitted {
            submitted = true;
            ring_enter(&sqes, &mut cqes, 1)
        } else {
            ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            return None;
        }
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data == 1 {
                got1 = Some(*c);
            } else if c.user_data == 2 {
                got2 = true;
            } else {
                stash_async_cqe(*c);
            }
        }
    }
    let mut cancels = Vec::with_capacity(2);
    let mut need_c1 = false;
    let mut need_c2 = false;
    if got1.is_none() {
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
        let record = |batch: &[GuestCqe],
                      got1: &mut Option<GuestCqe>,
                      got2: &mut bool,
                      got_c1: &mut bool,
                      got_c2: &mut bool| {
            for c in batch {
                match c.user_data {
                    1 => {
                        if got1.is_none() {
                            *got1 = Some(*c);
                        }
                    }
                    2 => *got2 = true,
                    99 => *got_c1 = true,
                    98 => *got_c2 = true,
                    _ => stash_async_cqe(*c),
                }
            }
        };
        let k = ring_enter(&cancels, &mut drain, cancels.len() as u32);
        if k > 0 {
            record(
                &drain[..(k as usize).min(drain.len())],
                &mut got1,
                &mut got2,
                &mut got_c1,
                &mut got_c2,
            );
        }
        while !(got1.is_some() && got2 && got_c1 && got_c2) {
            let k2 = ring_enter(&[], &mut drain, 1);
            if k2 <= 0 {
                break;
            }
            record(
                &drain[..(k2 as usize).min(drain.len())],
                &mut got1,
                &mut got2,
                &mut got_c1,
                &mut got_c2,
            );
        }
    }
    match got1 {
        Some(c) if !need_c1 || c.status >= 0 => Some(c),
        _ => None,
    }
}

/// Non-blocking one-shot readiness check for `cap_handle` against `mask`
/// (`IO_POLL_*`), racing `OP_IO_POLL` against a zero-duration `OP_TIMEOUT`
/// and stashing any unrelated async CQEs safely.
pub fn fd_poll_ready_now(cap_handle: u32, mask: u16) -> bool {
    ring_race_with_timeout(
        GuestSqe {
            opcode: OP_IO_POLL,
            flags: mask,
            handle: cap_handle,
            ..GuestSqe::default()
        },
        0,
    )
    .is_some_and(|c| c.status >= 0)
}

/// Submits a set of poll/timeout SQEs in kernel-sized batches, waits until at
/// least one completes, cancels and reaps all remaining in-flight SQEs and
/// cancel CQEs (stashing unrelated async CQEs), and returns `(slot_idx, cqe)`
/// for every SQE that completed prior to cancellation.
pub fn ring_poll_any(raw_sqes: &[GuestSqe]) -> Result<Vec<(usize, GuestCqe)>, i32> {
    if raw_sqes.is_empty() {
        return Ok(Vec::new());
    }
    let mut sqes: Vec<GuestSqe> = raw_sqes.to_vec();
    for (i, sqe) in sqes.iter_mut().enumerate() {
        sqe.user_data = (i + 1) as u64;
    }

    let mut ready = Vec::new();
    let mut done = vec![false; sqes.len()];
    let mut cqes = vec![GuestCqe::default(); MAX_BATCH_SQES];
    let mut submitted = 0usize;

    while submitted < sqes.len() {
        let end = (submitted + MAX_BATCH_SQES).min(sqes.len());
        let is_last = end == sqes.len();
        let min_complete = u32::from(is_last && ready.is_empty());
        let n = ring_enter(&sqes[submitted..end], &mut cqes, min_complete);
        if n < 0 {
            if submitted > 0 {
                let _ = cancel_and_drain_slots(&mut done[..submitted]);
            }
            return Err(n);
        }
        submitted = end;
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data >= 1 && (c.user_data as usize) <= submitted {
                let s = (c.user_data - 1) as usize;
                if !done[s] {
                    done[s] = true;
                    ready.push((s, *c));
                }
            } else {
                stash_async_cqe(*c);
            }
        }
        if !ready.is_empty() {
            break;
        }
        if is_last {
            while ready.is_empty() {
                let k = ring_enter(&[], &mut cqes, 1);
                if k <= 0 {
                    let _ = cancel_and_drain_slots(&mut done[..submitted]);
                    return Err(k);
                }
                for c in &cqes[..(k as usize).min(cqes.len())] {
                    if c.user_data >= 1 && (c.user_data as usize) <= submitted {
                        let s = (c.user_data - 1) as usize;
                        if !done[s] {
                            done[s] = true;
                            ready.push((s, *c));
                        }
                    } else {
                        stash_async_cqe(*c);
                    }
                }
            }
            break;
        }
    }

    cancel_and_drain_slots(&mut done[..submitted])?;
    Ok(ready)
}

fn cancel_and_drain_slots(done: &mut [bool]) -> Result<(), i32> {
    let mut cancels = Vec::new();
    for (s, &d) in done.iter().enumerate() {
        if !d {
            cancels.push(GuestSqe {
                opcode: OP_CANCEL,
                arg: (s + 1) as u64,
                user_data: CANCEL_UD_BASE + s as u64,
                ..GuestSqe::default()
            });
        }
    }
    if cancels.is_empty() {
        return Ok(());
    }
    let mut cancel_done = vec![true; done.len()];
    for c in &cancels {
        let s = (c.user_data - CANCEL_UD_BASE) as usize;
        cancel_done[s] = false;
    }
    let mut rem_targets = done.iter().filter(|&&d| !d).count();
    let mut rem_cancels = cancels.len();
    let mut drain = vec![GuestCqe::default(); MAX_BATCH_SQES * 2];
    let record_batch = |batch: &[GuestCqe],
                        done: &mut [bool],
                        cancel_done: &mut [bool],
                        rem_targets: &mut usize,
                        rem_cancels: &mut usize| {
        for c in batch {
            if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                let s = (c.user_data - 1) as usize;
                if !done[s] {
                    done[s] = true;
                    *rem_targets = rem_targets.saturating_sub(1);
                }
            } else if c.user_data >= CANCEL_UD_BASE
                && ((c.user_data - CANCEL_UD_BASE) as usize) < cancel_done.len()
            {
                let s = (c.user_data - CANCEL_UD_BASE) as usize;
                if !cancel_done[s] {
                    cancel_done[s] = true;
                    *rem_cancels = rem_cancels.saturating_sub(1);
                }
            } else {
                stash_async_cqe(*c);
            }
        }
    };
    for chunk in cancels.chunks(MAX_BATCH_SQES) {
        let k = ring_enter(chunk, &mut drain, chunk.len() as u32);
        if k < 0 {
            return Err(k);
        }
        record_batch(
            &drain[..(k as usize).min(drain.len())],
            done,
            &mut cancel_done,
            &mut rem_targets,
            &mut rem_cancels,
        );
    }
    while rem_targets > 0 || rem_cancels > 0 {
        let k2 = ring_enter(&[], &mut drain, 1);
        if k2 <= 0 {
            break;
        }
        record_batch(
            &drain[..(k2 as usize).min(drain.len())],
            done,
            &mut cancel_done,
            &mut rem_targets,
            &mut rem_cancels,
        );
    }
    Ok(())
}
