//! Shared clock, timer, and CSPRNG ring primitives for WASI 0.1/0.2/0.3.

use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, GuestCqe,
    GuestSqe, MAX_RANDOM_BYTES, OP_RANDOM_BYTES, OP_TIMEOUT, clock_read_u64, ring_submit_one,
};

pub fn monotonic_now_ns() -> Result<u64, GuestCqe> {
    clock_read_u64(CLOCK_MONOTONIC_NS)
}

pub fn monotonic_res_ns() -> Result<u64, GuestCqe> {
    clock_read_u64(CLOCK_MONOTONIC_RES)
}

pub fn wall_now_ns() -> Result<u64, GuestCqe> {
    clock_read_u64(CLOCK_REALTIME_NS)
}

pub fn wall_res_ns() -> Result<u64, GuestCqe> {
    clock_read_u64(CLOCK_REALTIME_RES)
}

pub fn split_ns_secs_nsecs(ns: u64) -> (u64, u32) {
    (ns / 1_000_000_000, (ns % 1_000_000_000) as u32)
}

pub fn sleep_ns(dur_ns: u64) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_TIMEOUT,
        arg: dur_ns,
        ..GuestSqe::default()
    });
}

/// Fills `dst` with kernel CSPRNG bytes in bounded `MAX_RANDOM_BYTES` chunks.
pub fn random_fill(dst: &mut [u8]) -> Result<(), GuestCqe> {
    let mut done = 0usize;
    while done < dst.len() {
        let chunk = (dst.len() - done).min(MAX_RANDOM_BYTES);
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_RANDOM_BYTES,
            ptr: dst[done..].as_mut_ptr() as u32,
            len: chunk as u32,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return Err(cqe);
        }
        done += chunk;
    }
    Ok(())
}

pub fn random_u64() -> Result<u64, GuestCqe> {
    let mut buf = [0u8; 8];
    random_fill(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

pub fn random_16() -> Result<[u8; 16], GuestCqe> {
    let mut buf = [0u8; 16];
    random_fill(&mut buf)?;
    Ok(buf)
}
