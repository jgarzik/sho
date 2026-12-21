//! `sho.ring_enter` kernel capability ABI bindings for `shomado-wasi`.
//!
//! All host I/O, clocks, randomness, process metadata, and dynamic guest
//! instantiation flow exclusively through the single `sho.ring_enter` import.

pub use sho_abi::ring::*;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "sho")]
unsafe extern "C" {
    #[link_name = "ring_enter"]
    fn sho_ring_enter(sq_ptr: u32, sq_len: u32, cq_ptr: u32, cq_cap: u32, min_complete: u32)
    -> i32;
}

#[cfg(target_arch = "wasm32")]
pub fn ring_enter(sqes: &[GuestSqe], cqes: &mut [GuestCqe], min_complete: u32) -> i32 {
    // SAFETY: `sqes` and `cqes` are valid slices in guest linear memory for the
    // duration of the `sho.ring_enter` host import, which reads `sqes.len()`
    // SQEs and writes at most `cqes.len()` CQEs.
    unsafe {
        sho_ring_enter(
            sqes.as_ptr() as u32,
            sqes.len() as u32,
            cqes.as_mut_ptr() as u32,
            cqes.len() as u32,
            min_complete,
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn ring_enter(_sqes: &[GuestSqe], _cqes: &mut [GuestCqe], _min_complete: u32) -> i32 {
    RING_ECLOSED
}

use core::cell::{Cell, RefCell};
use std::collections::VecDeque;

thread_local! {
    static NEXT_SYNC_UD: Cell<u64> = const { Cell::new(0x1000_0000_0000_0001) };
    static STASHED_ASYNC_CQES: RefCell<VecDeque<GuestCqe>> = const { RefCell::new(VecDeque::new()) };
}

fn alloc_sync_ud() -> u64 {
    NEXT_SYNC_UD.with(|c| {
        let id = c.get();
        let next = if id >= 0x4FFF_FFFF_FFFF_FFFE {
            0x1000_0000_0000_0001
        } else {
            id + 1
        };
        c.set(next);
        id
    })
}

/// Stashes an out-of-order asynchronous `sho.ring_enter` CQE received during a
/// synchronous `ring_submit_one` / `race_with_timeout` / `fd_poll_ready_now`
/// call so `AsyncState::poll_ring` never misses a completion.
pub fn stash_async_cqe(cqe: GuestCqe) {
    STASHED_ASYNC_CQES.with(|q| q.borrow_mut().push_back(cqe));
}

/// Drains all stashed asynchronous CQEs in FIFO order.
pub fn drain_stashed_cqes() -> Vec<GuestCqe> {
    STASHED_ASYNC_CQES.with(|q| q.borrow_mut().drain(..).collect())
}

pub fn ring_submit_one(mut sqe: GuestSqe) -> GuestCqe {
    let target_ud = if sqe.user_data == 0 {
        let ud = alloc_sync_ud();
        sqe.user_data = ud;
        ud
    } else {
        sqe.user_data
    };
    let mut cqes = [GuestCqe::default(); 8];
    let mut submitted = false;
    loop {
        let n = if !submitted {
            submitted = true;
            ring_enter(&[sqe], &mut cqes, 1)
        } else {
            ring_enter(&[], &mut cqes, 1)
        };
        if n < 0 {
            return GuestCqe {
                user_data: target_ud,
                status: n,
                aux: 0,
            };
        }
        let count = (n as usize).min(cqes.len());
        let mut matched: Option<GuestCqe> = None;
        for c in &cqes[..count] {
            if c.user_data == target_ud && matched.is_none() {
                matched = Some(*c);
            } else {
                stash_async_cqe(*c);
            }
        }
        if let Some(c) = matched {
            return c;
        }
        if count == 0 {
            return GuestCqe {
                user_data: target_ud,
                status: RING_EIO,
                aux: 0,
            };
        }
    }
}

pub fn ipc_recv_all(handle: u32) -> Result<Vec<u8>, i32> {
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_IPC_RECV,
            handle,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > 64 * 1024 * 1024 {
                return Err(RING_ELIMIT);
            }
            buf.resize(needed, 0);
            continue;
        }
        if cqe.status < 0 {
            return Err(cqe.status);
        }
        buf.truncate(cqe.status as usize);
        return Ok(buf);
    }
}

pub fn ipc_send(handle: u32, data: &[u8]) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_IPC_SEND,
        handle,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        ..GuestSqe::default()
    })
    .status
}

/// Synchronous inline `OP_IPC_CALL` against a host [`ServiceHandler`] capability.
pub fn ipc_call(handle: u32, req: &[u8]) -> Result<Vec<u8>, i32> {
    let mut reply = vec![0u8; 64 * 1024];
    let resp_arg = u64::from(reply.as_mut_ptr() as u32) | (u64::from(reply.len() as u32) << 32);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_IPC_CALL,
        flags: 0,
        handle,
        ptr: req.as_ptr() as u32,
        len: req.len() as u32,
        arg: resp_arg,
        user_data: 0,
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed == 0 || needed > 16 * 1024 * 1024 {
            // Explicitly discard any stashed overflow reply so the service
            // endpoint is never left wedged on future calls.
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IPC_CALL,
                flags: IPC_CALL_DRAIN_REPLY,
                handle,
                ptr: 0,
                len: 0,
                arg: 0,
                user_data: 0,
            });
            return Err(RING_ELIMIT);
        }
        reply.resize(needed, 0);
        let drain_arg =
            u64::from(reply.as_mut_ptr() as u32) | (u64::from(reply.len() as u32) << 32);
        let drain = ring_submit_one(GuestSqe {
            opcode: OP_IPC_CALL,
            flags: IPC_CALL_DRAIN_REPLY,
            handle,
            ptr: 0,
            len: 0,
            arg: drain_arg,
            user_data: 0,
        });
        if drain.status < 0 {
            return Err(drain.status);
        }
        reply.truncate(drain.status as usize);
        return Ok(reply);
    }
    if cqe.status < 0 {
        return Err(cqe.status);
    }
    reply.truncate(cqe.status as usize);
    Ok(reply)
}

pub fn clock_read_u64(flag: u16) -> Result<u64, GuestCqe> {
    let mut out = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_CLOCK_NOW,
        flags: flag,
        ptr: out.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(u64::from_le_bytes(out))
    }
}

pub fn proc_info_bytes(flag: u16) -> Result<(Vec<u8>, u32), GuestCqe> {
    let mut buf = vec![0u8; 4096];
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_PROC_INFO,
            flags: flag,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > 4 * 1024 * 1024 {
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

pub fn proc_stdio_handles() -> [u32; 3] {
    let mut out = [0u8; 12];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_PROC_INFO,
        flags: PROC_INFO_STDIO,
        ptr: out.as_mut_ptr() as u32,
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

pub fn guest_mem_read(mem_id: u32, offset: u32, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_READ,
        handle: mem_id,
        ptr: dst.as_mut_ptr() as u32,
        len: dst.len() as u32,
        arg: u64::from(offset),
        user_data: 0,
    });
    cqe.status == RING_OK
}

pub fn guest_mem_write(mem_id: u32, offset: u32, src: &[u8]) -> bool {
    if src.is_empty() {
        return true;
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_WRITE,
        handle: mem_id,
        ptr: src.as_ptr() as u32,
        len: src.len() as u32,
        arg: u64::from(offset),
        user_data: 0,
    });
    cqe.status == RING_OK
}

pub fn module_compile(wasm: &[u8], optimize: bool) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_COMPILE,
        flags: if optimize { MODULE_COMPILE_OPTIMIZE } else { 0 },
        ptr: wasm.as_ptr() as u32,
        len: wasm.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_OK {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

pub fn module_unload(mod_id: u32) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_UNLOAD,
        handle: mod_id,
        ..GuestSqe::default()
    });
}

/// Instantiates compiled module `mod_id` via `WASM_CTL_INSTANTIATE` using the
/// encoded import request `req`, returning the raw `(kind, id)` export pairs.
pub fn wasm_ctl_instantiate(mod_id: u32, req: &[u8]) -> Result<Vec<(u8, u32)>, GuestCqe> {
    let mut cap = req.len().max(256);
    loop {
        let mut buf = vec![0u8; cap];
        buf[..req.len()].copy_from_slice(req);
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_INSTANTIATE,
            handle: mod_id,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            arg: req.len() as u64,
            user_data: 0,
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            cap = (cqe.aux as usize).max(req.len());
            continue;
        }
        if cqe.status != RING_OK {
            return Err(cqe);
        }
        let n_exports = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let mut out = Vec::with_capacity(n_exports);
        for i in 0..n_exports {
            let off = 4 + i * 8;
            let kind = buf[off];
            let id = u32::from_le_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]);
            out.push((kind, id));
        }
        return Ok(out);
    }
}

/// Wire scalar value used for `OP_MODULE_CALL` and `__sho_wasm_js_import`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoreVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl CoreVal {
    pub fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            Self::I64(v) => v as i32,
            Self::F32(v) => v.to_bits() as i32,
            Self::F64(v) => v.to_bits() as i32,
        }
    }

    pub fn as_i64(self) -> i64 {
        match self {
            Self::I64(v) => v,
            Self::I32(v) => i64::from(v as u32),
            Self::F32(v) => i64::from(v.to_bits()),
            Self::F64(v) => v.to_bits() as i64,
        }
    }

    pub fn encode_slot(self, dst: &mut [u8]) {
        dst[..16].fill(0);
        match self {
            Self::I32(v) => {
                dst[0] = MODULE_CALL_TAG_I32;
                dst[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
            }
            Self::I64(v) => {
                dst[0] = MODULE_CALL_TAG_I64;
                dst[8..16].copy_from_slice(&(v as u64).to_le_bytes());
            }
            Self::F32(v) => {
                dst[0] = MODULE_CALL_TAG_F32;
                dst[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
            }
            Self::F64(v) => {
                dst[0] = MODULE_CALL_TAG_F64;
                dst[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }

    pub fn decode_slot(src: &[u8]) -> Option<Self> {
        let payload = u64::from_le_bytes(src.get(8..16)?.try_into().ok()?);
        match *src.first()? {
            MODULE_CALL_TAG_I32 => Some(Self::I32(payload as u32 as i32)),
            MODULE_CALL_TAG_I64 => Some(Self::I64(payload as i64)),
            MODULE_CALL_TAG_F32 => Some(Self::F32(f32::from_bits(payload as u32))),
            MODULE_CALL_TAG_F64 => Some(Self::F64(f64::from_bits(payload))),
            _ => None,
        }
    }
}

/// Calls a dynamic function registered in `__indirect_function_table` slot `slot`.
pub fn module_call(slot: u32, args: &[CoreVal]) -> Result<Vec<CoreVal>, GuestCqe> {
    let mut cap = 8 + args.len().max(4) * 16;
    loop {
        let mut buf = vec![0u8; cap];
        buf[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
        for (i, &val) in args.iter().enumerate() {
            val.encode_slot(&mut buf[8 + i * 16..8 + (i + 1) * 16]);
        }
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_MODULE_CALL,
            handle: slot,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            cap = (cqe.aux as usize).max(8 + args.len() * 16);
            continue;
        }
        if cqe.status != RING_OK {
            return Err(cqe);
        }
        let n_res = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let mut out = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let off = 8 + i * 16;
            if let Some(v) = CoreVal::decode_slot(&buf[off..off + 16]) {
                out.push(v);
            }
        }
        return Ok(out);
    }
}

/// Outcome of resuming a cooperative sub-fiber via `WASM_CTL_FIBER_RESUME`.
#[derive(Debug)]
pub enum FiberStep {
    Yielded([u32; 4]),
    Finished(Vec<CoreVal>),
}

/// Spawns a bounded cooperative sub-fiber invoking table `slot` with `args`
/// and optional 16-byte-aligned linear-memory `shadow_sp_top` for the
/// trampoline's WASM shadow stack.
pub fn fiber_spawn(slot: u32, args: &[CoreVal], shadow_sp_top: u32) -> Result<u32, GuestCqe> {
    if args.is_empty() {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_FIBER_SPAWN,
            handle: slot,
            arg: u64::from(shadow_sp_top),
            ..GuestSqe::default()
        });
        return if cqe.status == RING_OK {
            Ok(cqe.aux)
        } else {
            Err(cqe)
        };
    }
    let mut buf = vec![0u8; 8 + args.len() * 16];
    buf[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
    for (i, &val) in args.iter().enumerate() {
        val.encode_slot(&mut buf[8 + i * 16..8 + (i + 1) * 16]);
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FIBER_SPAWN,
        handle: slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        arg: u64::from(shadow_sp_top),
        ..GuestSqe::default()
    });
    if cqe.status == RING_OK {
        Ok(cqe.aux)
    } else {
        Err(cqe)
    }
}

/// Resumes cooperative sub-fiber `fiber_id` with a 16-byte resume payload.
pub fn fiber_resume(
    fiber_id: u32,
    resume_payload: [u32; 4],
    ret_count: usize,
) -> Result<FiberStep, GuestCqe> {
    let cap = 16usize.max(8 + ret_count * 16);
    let mut buf = vec![0u8; cap];
    for (i, w) in resume_payload.iter().enumerate() {
        buf[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FIBER_RESUME,
        handle: fiber_id,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(cqe);
    }
    if cqe.aux == FIBER_STATUS_YIELDED {
        let mut out = [0u32; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        Ok(FiberStep::Yielded(out))
    } else {
        let n_res = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let mut out = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let off = 8 + i * 16;
            if let Some(v) = CoreVal::decode_slot(&buf[off..off + 16]) {
                out.push(v);
            }
        }
        Ok(FiberStep::Finished(out))
    }
}

/// Yields from the currently active cooperative sub-fiber to its parent.
pub fn fiber_yield(yield_payload: [u32; 4]) -> Result<[u32; 4], GuestCqe> {
    let mut buf = [0u8; 16];
    for (i, w) in yield_payload.iter().enumerate() {
        buf[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FIBER_YIELD,
        ptr: buf.as_mut_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(cqe);
    }
    let mut out = [0u32; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    Ok(out)
}

/// Drops cooperative sub-fiber `fiber_id` (unwinding it first if suspended).
pub fn fiber_drop(fiber_id: u32) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FIBER_DROP,
        handle: fiber_id,
        ..GuestSqe::default()
    });
}
