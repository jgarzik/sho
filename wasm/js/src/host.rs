//! Guest-side `sho.ring_enter` completion-ring bindings for `shomado_js.wasm`.
//!
//! All kernel interactions (logging, bounded IPC, and capability-gated dynamic
//! WebAssembly loading) flow through the single `sho.ring_enter` import.

pub const OP_LOG: u16 = 1;
pub const OP_IPC_SEND: u16 = 2;
pub const OP_IPC_RECV: u16 = 3;
pub const OP_TIMEOUT: u16 = 4;
pub const OP_CANCEL: u16 = 5;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_COMPILE: u16 = 6;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_INSTANTIATE: u16 = 7;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_UNLOAD: u16 = 8;
pub const OP_CLOCK_NOW: u16 = 9;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_CALL: u16 = 10;
#[cfg(target_arch = "wasm32")]
const OP_WASM_CTL: u16 = 11;
pub const OP_RANDOM_BYTES: u16 = 12;
pub const OP_IO_CLOSE: u16 = 13;
pub const OP_FS_OPENAT: u16 = 14;
pub const OP_FS_READ: u16 = 15;
pub const OP_FS_WRITE: u16 = 16;
pub const OP_FS_STAT: u16 = 17;
pub const OP_FS_READDIR: u16 = 18;
pub const OP_FS_MKDIR: u16 = 19;
pub const OP_FS_RENAME: u16 = 20;
pub const OP_FS_UNLINK: u16 = 21;
pub const OP_FS_FSYNC: u16 = 22;
pub const OP_NET_SOCKET: u16 = 23;
pub const OP_NET_BIND: u16 = 24;
pub const OP_NET_LISTEN: u16 = 25;
pub const OP_NET_ACCEPT: u16 = 26;
pub const OP_NET_CONNECT: u16 = 27;
pub const OP_NET_SEND: u16 = 28;
pub const OP_NET_RECV: u16 = 29;
pub const OP_NET_SHUTDOWN: u16 = 30;
pub const OP_NET_SOCKOPT: u16 = 31;
pub const OP_DNS_RESOLVE: u16 = 32;
pub const OP_PROC_INFO: u16 = 33;
pub const OP_PROC_SPAWN: u16 = 34;
pub const OP_PROC_WAIT: u16 = 35;
pub const OP_PROC_KILL: u16 = 36;
pub const OP_IPC_CALL: u16 = 37;
pub const OP_IO_POLL: u16 = 38;
pub const OP_FS_TRUNCATE: u16 = 39;
pub const OP_FS_UTIMENS: u16 = 40;
pub const OP_FS_LINK: u16 = 41;
pub const OP_FS_SYMLINK: u16 = 42;
pub const OP_FS_READLINK: u16 = 43;

pub const CLOCK_REALTIME_NS: u16 = 1;
pub const CLOCK_MONOTONIC_NS: u16 = 2;
pub const CLOCK_REALTIME_RES: u16 = 3;
pub const CLOCK_MONOTONIC_RES: u16 = 4;

pub const IO_POLL_IN: u16 = 1 << 0;
pub const IO_POLL_OUT: u16 = 1 << 1;
pub const IO_POLL_ERR: u16 = 1 << 2;
pub const IO_POLL_HUP: u16 = 1 << 3;
pub const IO_POLL_RDHUP: u16 = 1 << 4;

pub const IPC_CALL_DRAIN_REPLY: u16 = 1 << 0;

pub const RING_OK: i32 = 0;
pub const RING_MORE: i32 = 1;
pub const RING_EPERM: i32 = -1;
pub const RING_ECLOSED: i32 = -2;
pub const RING_EFAULT: i32 = -3;
pub const RING_ELIMIT: i32 = -4;
pub const RING_EBUFFER_TOO_SMALL: i32 = -5;
pub const RING_EINVAL: i32 = -6;
pub const RING_ECANCELED: i32 = -7;
pub const RING_ENOENT: i32 = -8;
#[cfg(target_arch = "wasm32")]
const RING_ETRAP: i32 = -9;
pub const RING_EIO: i32 = -10;

pub const FS_OPEN_READ: u16 = 1 << 0;
pub const FS_OPEN_WRITE: u16 = 1 << 1;
pub const FS_OPEN_CREATE: u16 = 1 << 2;
pub const FS_OPEN_TRUNC: u16 = 1 << 3;
pub const FS_OPEN_APPEND: u16 = 1 << 4;
pub const FS_OPEN_EXCL: u16 = 1 << 5;
pub const FS_OPEN_DIRECTORY: u16 = 1 << 6;
pub const FS_OPEN_NOFOLLOW: u16 = 1 << 7;
pub const FS_STAT_NOFOLLOW: u16 = 1 << 0;
pub const FS_UNLINK_DIR: u16 = 1 << 0;
pub const FS_FSYNC_DATA: u16 = 1 << 0;
pub const FS_LINK_FOLLOW: u16 = 1 << 0;
pub const FS_UTIME_NOW: i64 = 0x3fff_ffff;
pub const FS_UTIME_OMIT: i64 = 0x3fff_fffe;
pub const FS_STAT_RECORD_SIZE: usize = 88;
pub const MAX_IO_CHUNK_BYTES: usize = 1024 * 1024;
pub const MAX_RANDOM_BYTES: usize = 64 * 1024;

pub const NET_AF_INET: u16 = 1;
pub const NET_AF_INET6: u16 = 2;
pub const NET_AF_UNIX: u16 = 3;
pub const NET_SOCK_STREAM: u16 = 1 << 8;
pub const NET_SOCK_DGRAM: u16 = 2 << 8;
pub const NET_ACCEPT_MULTISHOT: u16 = 1 << 0;
pub const NET_MSG_ADDR: u16 = 1 << 0;
pub const NET_SEND_NONBLOCK: u16 = 1 << 1;
pub const NET_SHUT_RD: u16 = 0;
pub const NET_SHUT_WR: u16 = 1;
pub const NET_SHUT_RDWR: u16 = 2;
pub const NET_SOCKOPT_SET: u16 = 1;
pub const NET_SOCKOPT_GET: u16 = 2;
pub const NET_SOCKOPT_LOCAL_ADDR: u16 = 3;
pub const NET_SOCKOPT_PEER_ADDR: u16 = 4;
pub const NET_OPT_REUSEADDR: u64 = 1;
pub const NET_OPT_NODELAY: u64 = 2;
pub const NET_OPT_KEEPALIVE: u64 = 3;
pub const NET_OPT_REUSEPORT: u64 = 4;
pub const NET_OPT_RCVBUF: u64 = 5;
pub const NET_OPT_SNDBUF: u64 = 6;
pub const NET_OPT_IPV6_V6ONLY: u64 = 7;
pub const NET_OPT_BROADCAST: u64 = 8;

pub const PROC_INFO_ARGV: u16 = 1;
pub const PROC_INFO_ENV: u16 = 2;
pub const PROC_INFO_CWD: u16 = 3;
pub const PROC_INFO_STDIO: u16 = 4;
pub const PROC_SPAWN_PIPE_STDIN: u16 = 1 << 0;
pub const PROC_SPAWN_PIPE_STDOUT: u16 = 1 << 1;
pub const PROC_SPAWN_PIPE_STDERR: u16 = 1 << 2;
pub const PROC_SPAWN_INHERIT_ENV: u16 = 1 << 3;

#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_NEW: u16 = 1;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_GROW: u16 = 2;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_READ: u16 = 3;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_WRITE: u16 = 4;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_SIZE: u16 = 5;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_NEW: u16 = 6;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_GET: u16 = 7;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_SET: u16 = 8;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_GROW: u16 = 9;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_SIZE: u16 = 10;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_NEW: u16 = 11;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_GET: u16 = 12;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_SET: u16 = 13;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_FUNC_SIG: u16 = 14;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_EXTERNREF_LIVE_IDS: u16 = 15;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_INSTANTIATE: u16 = 16;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_RES_FREE: u16 = 17;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_LOAD_PRECOMPILED: u16 = 19;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_OPTIMIZE_MODULE_ASYNC: u16 = 20;

const MODULE_CALL_TAG_I32: u8 = 0;
const MODULE_CALL_TAG_I64: u8 = 1;
const MODULE_CALL_TAG_F32: u8 = 2;
const MODULE_CALL_TAG_F64: u8 = 3;
const MODULE_CALL_TAG_EXTERNREF: u8 = 4;
const MODULE_CALL_TAG_FUNCREF: u8 = 5;

/// Dynamically typed WebAssembly value exchanged across [`host_module_call`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostModuleVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    ExternRef(Option<u64>),
    FuncRef(Option<u32>),
}

/// Failure returned by [`host_module_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostModuleCallError {
    /// Callee trapped during execution (`TrapCode` in payload).
    Trap(u32),
    /// Kernel ring error status (e.g. `RING_ENOENT`, `RING_EINVAL`, `RING_EPERM`).
    Ring(i32),
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GuestSqe {
    pub opcode: u16,
    pub flags: u16,
    pub handle: u32,
    pub ptr: u32,
    pub len: u32,
    pub arg: u64,
    pub user_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GuestCqe {
    pub user_data: u64,
    pub status: i32,
    pub aux: u32,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "sho")]
unsafe extern "C" {
    fn ring_enter(sq_ptr: i32, sq_len: i32, cq_ptr: i32, cq_cap: i32, min_complete: i32) -> i32;
}

/// Submits a batch of `sqes` and reaps up to `cqes.len()` completions (blocking
/// until at least `min_complete` CQEs are ready or no pending SQEs remain).
#[cfg(target_arch = "wasm32")]
pub fn host_ring_enter(sqes: &[GuestSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32 {
    let sq_ptr = if sqes.is_empty() {
        0
    } else {
        sqes.as_ptr() as i32
    };
    let cq_ptr = if cqes.is_empty() {
        0
    } else {
        cqes.as_mut_ptr() as i32
    };
    unsafe {
        ring_enter(
            sq_ptr,
            sqes.len() as i32,
            cq_ptr,
            cqes.len() as i32,
            min_complete as i32,
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ring_enter(_sqes: &[GuestSqe], _cqes: &mut [GuestCqe], _min_complete: usize) -> i32 {
    RING_ECLOSED
}

/// Tag bit distinguishing synchronous one-shot `host_ring_submit_one` SQEs
/// from async event-loop `user_data` IDs (`1..`).
const SYNC_USER_DATA_BIT: u64 = 1u64 << 63;

thread_local! {
    static NEXT_SYNC_UD: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
    static STASHED_CQES: std::cell::RefCell<std::collections::VecDeque<GuestCqe>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Stashes async event-loop CQEs so they are dispatched cleanly on the next
/// event-loop turn instead of re-entering JS callbacks synchronously.
pub fn host_stash_cqes(cqes: &[GuestCqe]) {
    if cqes.is_empty() {
        return;
    }
    STASHED_CQES.with(|q| {
        q.borrow_mut().extend(cqes.iter().copied());
    });
}

/// Pushes undispatched async CQEs back onto the front of the stash queue in
/// their original FIFO order so they are delivered before any newer CQEs
/// stashed during an earlier callback.
pub fn host_unstash_cqes_front(cqes: &[GuestCqe]) {
    if cqes.is_empty() {
        return;
    }
    STASHED_CQES.with(|q| {
        let mut q = q.borrow_mut();
        for &cqe in cqes.iter().rev() {
            q.push_front(cqe);
        }
    });
}

/// Drains any async event-loop CQEs stashed while synchronous ring calls were
/// waiting for their own completions.
pub fn host_drain_stashed_cqes(out: &mut Vec<GuestCqe>) {
    STASHED_CQES.with(|q| {
        let mut q = q.borrow_mut();
        while let Some(cqe) = q.pop_front() {
            out.push(cqe);
        }
    });
}

/// Allocates a unique synchronous `user_data` tag (with `SYNC_USER_DATA_BIT` set)
/// guaranteed not to collide with async event-loop `user_data` IDs.
pub fn host_next_sync_ud() -> u64 {
    NEXT_SYNC_UD.with(|c| {
        let n = c.get();
        c.set(n.wrapping_add(1).max(1));
        SYNC_USER_DATA_BIT | n
    })
}

/// Synchronously submits a batch of `OP_TIMEOUT` / `OP_IO_POLL` SQEs, waits for
/// at least one of them to complete while stashing any unrelated async CQEs,
/// cancels and reaps the remaining submitted SQEs, and returns `(slot_idx, cqe)`.
pub fn host_poll_sync(sqes_in: &[GuestSqe]) -> Vec<(usize, GuestCqe)> {
    if sqes_in.is_empty() {
        return Vec::new();
    }
    let mut sqes = Vec::with_capacity(sqes_in.len());
    let mut uds = Vec::with_capacity(sqes_in.len());
    for &s in sqes_in {
        let ud = host_next_sync_ud();
        uds.push(ud);
        let mut sq = s;
        sq.user_data = ud;
        sqes.push(sq);
    }
    let mut done = vec![false; sqes.len()];
    let mut ready = Vec::new();
    let mut cqes = vec![GuestCqe::default(); (sqes.len() + 8).max(16)];
    let mut first = true;
    while ready.is_empty() {
        let n = if first {
            first = false;
            host_ring_enter(&sqes, &mut cqes, 1)
        } else {
            host_ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            break;
        }
        let mut unrelated = Vec::new();
        for &c in &cqes[..n as usize] {
            if let Some(pos) = uds.iter().position(|&u| u == c.user_data) {
                if !done[pos] {
                    done[pos] = true;
                    ready.push((pos, c));
                }
            } else {
                unrelated.push(c);
            }
        }
        host_stash_cqes(&unrelated);
    }
    let mut cancels = Vec::new();
    let mut cancel_uds = Vec::new();
    for (slot, &d) in done.iter().enumerate() {
        if !d {
            let cud = host_next_sync_ud();
            cancel_uds.push(cud);
            cancels.push(GuestSqe {
                opcode: OP_CANCEL,
                arg: uds[slot],
                user_data: cud,
                ..GuestSqe::default()
            });
        }
    }
    if !cancels.is_empty() {
        let mut rem_ops = done.iter().filter(|&&d| !d).count();
        let mut rem_cancels = cancels.len();
        let mut drain = vec![GuestCqe::default(); (cancels.len() * 2 + 8).max(16)];
        let mut sent = false;
        while rem_ops > 0 || rem_cancels > 0 {
            let k = if !sent {
                sent = true;
                host_ring_enter(&cancels, &mut drain, 1)
            } else {
                host_ring_enter(&[], &mut drain, 1)
            };
            if k <= 0 {
                break;
            }
            let mut unrelated = Vec::new();
            for &c in &drain[..k as usize] {
                if let Some(pos) = uds.iter().position(|&u| u == c.user_data) {
                    if !done[pos] {
                        done[pos] = true;
                        rem_ops = rem_ops.saturating_sub(1);
                    }
                } else if cancel_uds.contains(&c.user_data) {
                    rem_cancels = rem_cancels.saturating_sub(1);
                } else {
                    unrelated.push(c);
                }
            }
            host_stash_cqes(&unrelated);
        }
    }
    ready
}

/// Submits a single synchronous `GuestSqe` with a unique tagged `user_data`
/// and waits until its matching CQE arrives, stashing any unrelated async CQEs
/// for the event loop so concurrent sockets/timers/FS ops never lose events.
pub fn host_ring_submit_one(mut sqe: GuestSqe) -> GuestCqe {
    let ud = host_next_sync_ud();
    sqe.user_data = ud;
    let mut cqes = [GuestCqe::default(); 16];
    let mut submitted = false;
    loop {
        let rc = if !submitted {
            submitted = true;
            host_ring_enter(&[sqe], &mut cqes, 1)
        } else {
            host_ring_enter(&[], &mut cqes, 1)
        };
        if rc < 0 {
            return GuestCqe {
                user_data: ud,
                status: rc,
                aux: 0,
            };
        }
        let n = (rc as usize).min(cqes.len());
        if n == 0 {
            return GuestCqe {
                user_data: ud,
                status: RING_ECLOSED,
                aux: 0,
            };
        }
        let mut matched: Option<GuestCqe> = None;
        STASHED_CQES.with(|q| {
            let mut q = q.borrow_mut();
            for &cqe in &cqes[..n] {
                if matched.is_none() && cqe.user_data == ud {
                    matched = Some(cqe);
                } else {
                    q.push_back(cqe);
                }
            }
        });
        if let Some(cqe) = matched {
            return cqe;
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn ring_submit_one(sqe: GuestSqe) -> GuestCqe {
    host_ring_submit_one(sqe)
}

/// Fills `buf` with cryptographically secure random bytes via `OP_RANDOM_BYTES`
/// (chunking at `MAX_RANDOM_BYTES` = 64 KiB).
pub fn host_random_bytes(buf: &mut [u8]) -> Result<(), i32> {
    #[cfg(target_arch = "wasm32")]
    {
        let mut off = 0usize;
        while off < buf.len() {
            let chunk = (buf.len() - off).min(MAX_RANDOM_BYTES);
            let cqe = host_ring_submit_one(GuestSqe {
                opcode: OP_RANDOM_BYTES,
                ptr: buf[off..].as_mut_ptr() as u32,
                len: chunk as u32,
                ..GuestSqe::default()
            });
            if cqe.status != RING_OK {
                return Err(cqe.status);
            }
            off += chunk;
        }
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut x = host_random_u64();
        for chunk in buf.chunks_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let bytes = x.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
pub fn host_log(msg: &str) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_LOG,
        ptr: msg.as_ptr() as u32,
        len: msg.len() as u32,
        ..GuestSqe::default()
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_log(_msg: &str) {}

#[cfg(target_arch = "wasm32")]
pub fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_IPC_SEND,
        handle: handle as u32,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_send(_handle: i32, _data: &[u8]) -> i32 {
    -1
}

/// Executes a synchronous request-reply `OP_IPC_CALL` on a host service
/// capability `handle`, transparently growing `resp` and issuing
/// `IPC_CALL_DRAIN_REPLY` on `RING_EBUFFER_TOO_SMALL` (`-5`).
#[cfg(target_arch = "wasm32")]
pub fn host_ipc_call(handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
    const MAX_SVC_GROW_BYTES: usize = 16 * 1024 * 1024;
    if resp.len() < 64 * 1024 {
        resp.resize(64 * 1024, 0);
    }
    let arg = ((resp.len() as u64) << 32) | (resp.as_mut_ptr() as u32 as u64);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_IPC_CALL,
        flags: 0,
        handle,
        ptr: req.as_ptr() as u32,
        len: req.len() as u32,
        arg,
        user_data: 0,
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed == 0 || needed > MAX_SVC_GROW_BYTES {
            // Explicitly discard the oversized buffered reply (`resp_cap == 0`)
            // so the service endpoint never remains wedged.
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IPC_CALL,
                flags: IPC_CALL_DRAIN_REPLY,
                handle,
                ptr: 0,
                len: 0,
                arg: 0,
                user_data: 0,
            });
            return RING_EBUFFER_TOO_SMALL;
        }
        if resp.len() < needed {
            resp.resize(needed, 0);
        }
        let drain_arg = ((resp.len() as u64) << 32) | (resp.as_mut_ptr() as u32 as u64);
        return ring_submit_one(GuestSqe {
            opcode: OP_IPC_CALL,
            flags: IPC_CALL_DRAIN_REPLY,
            handle,
            ptr: 0,
            len: 0,
            arg: drain_arg,
            user_data: 0,
        })
        .status;
    }
    cqe.status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_call(_handle: u32, _req: &[u8], _resp: &mut Vec<u8>) -> i32 {
    RING_ECLOSED
}

/// Receives one complete IPC message into `buf`, transparently growing `buf`
/// on `RING_EBUFFER_TOO_SMALL` (`-5`) using the exact required length reported in `cqe.aux`.
#[cfg(target_arch = "wasm32")]
pub fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    const MAX_RECV_GROW_BYTES: usize = 16 * 1024 * 1024;
    if buf.is_empty() {
        buf.resize(4096, 0);
    }
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_IPC_RECV,
            handle: handle as u32,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == -5 {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > MAX_RECV_GROW_BYTES || needed <= buf.len() {
                return -5;
            }
            buf.resize(needed, 0);
            continue;
        }
        return cqe.status;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_recv(_handle: i32, _buf: &mut Vec<u8>) -> i32 {
    -1
}

/// Compiles a generated WebAssembly binary via `sho.ring_enter` (`OP_MODULE_COMPILE`),
/// returning its opaque module handle on success.
#[cfg(target_arch = "wasm32")]
pub fn host_module_compile(wasm: &[u8]) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_COMPILE,
        ptr: wasm.as_ptr() as u32,
        len: wasm.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_compile(_wasm: &[u8]) -> Result<u32, i32> {
    Err(-1)
}

/// Enqueues a non-blocking background Cranelift Tier-2 compilation for `mod_id`
/// via `WASM_CTL_OPTIMIZE_MODULE_ASYNC`.
///
/// Returns `Ok(1)` if already optimized, `Ok(2)` if queued/in-flight,
/// `Ok(3)` if backpressured (caller may retry later), or `Ok(0)` if ineligible.
#[cfg(target_arch = "wasm32")]
pub fn host_module_optimize_async(mod_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_OPTIMIZE_MODULE_ASYNC,
        handle: mod_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_optimize_async(_mod_id: u32) -> Result<u32, i32> {
    Ok(0)
}

/// Loads a host-provided precompiled AOT bundle (`bundle_id`) via
/// `WASM_CTL_LOAD_PRECOMPILED`, returning `(mod_id, metadata_bytes)` if present
/// or `None` if the host did not attach a precompiled bundle for this ID.
#[cfg(target_arch = "wasm32")]
pub fn host_load_precompiled(bundle_id: u32) -> Option<(u32, Vec<u8>)> {
    const MAX_META_BYTES: usize = 8 * 1024 * 1024;
    let mut buf = vec![0u8; 32 * 1024];
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_LOAD_PRECOMPILED,
            handle: bundle_id,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let need = cqe.aux as usize;
            if need == 0 || need > MAX_META_BYTES || need <= buf.len() {
                return None;
            }
            buf.resize(need, 0);
            continue;
        }
        if cqe.status == RING_OK {
            return Some((cqe.aux, buf));
        }
        return None;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_load_precompiled(_bundle_id: u32) -> Option<(u32, Vec<u8>)> {
    None
}

/// Instantiates a compiled module into this domain's `Store` linked against
/// `"env"` (this module's exports), registering all exported functions into
/// `__indirect_function_table` and writing their table slot indices into `out_slots`.
#[cfg(target_arch = "wasm32")]
pub fn host_module_instantiate(mod_id: u32, out_slots: &mut [u32]) -> Result<usize, i32> {
    let byte_len = out_slots.len() * 4;
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_INSTANTIATE,
        handle: mod_id,
        ptr: out_slots.as_mut_ptr() as u32,
        len: byte_len as u32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        if out_slots.is_empty() {
            Ok(0)
        } else {
            Ok(cqe.aux as usize)
        }
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_instantiate(_mod_id: u32, _out_slots: &mut [u32]) -> Result<usize, i32> {
    Err(-1)
}

/// Unloads a dynamically compiled module, nulling its table slots so stale calls trap.
#[cfg(target_arch = "wasm32")]
pub fn host_module_unload(mod_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_UNLOAD,
        handle: mod_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_unload(_mod_id: u32) -> Result<(), i32> {
    Err(-1)
}

/// Invokes a live `funcref` slot in `__indirect_function_table` via
/// `sho.ring_enter` (`OP_MODULE_CALL`), supporting arbitrary signatures,
/// `externref`, `funcref`, multi-value results, and catchable traps.
#[cfg(target_arch = "wasm32")]
pub fn host_module_call(
    table_slot: u32,
    args: &[HostModuleVal],
    expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    let slot_cap = args.len().max(expected_results);
    let mut buf = vec![0u8; 8 + slot_cap * 16];
    let encode_args = |b: &mut [u8]| {
        b[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
        b[4..8].copy_from_slice(&0u32.to_le_bytes());
        for (i, &arg) in args.iter().enumerate() {
            let off = 8 + i * 16;
            b[off..off + 16].copy_from_slice(&encode_host_module_val(arg));
        }
    };
    encode_args(&mut buf);
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_CALL,
        handle: table_slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 8 + 4096 * 16 {
            return Err(HostModuleCallError::Ring(RING_EBUFFER_TOO_SMALL));
        }
        buf.resize(needed, 0);
        encode_args(&mut buf);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_MODULE_CALL,
            handle: table_slot,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status == RING_ETRAP {
        return Err(HostModuleCallError::Trap(cqe.aux));
    }
    if cqe.status != 0 {
        return Err(HostModuleCallError::Ring(cqe.status));
    }
    let ret_count = cqe.aux as usize;
    let Some(end_off) = ret_count.checked_mul(16).and_then(|n| n.checked_add(8)) else {
        return Err(HostModuleCallError::Ring(RING_EIO));
    };
    if end_off > buf.len() {
        return Err(HostModuleCallError::Ring(RING_EIO));
    }
    let mut results = Vec::with_capacity(ret_count);
    for i in 0..ret_count {
        let off = 8 + i * 16;
        let val = decode_host_module_val(&buf[off..off + 16])
            .ok_or(HostModuleCallError::Ring(RING_EINVAL))?;
        results.push(val);
    }
    Ok(results)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_call(
    _table_slot: u32,
    _args: &[HostModuleVal],
    _expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    Err(HostModuleCallError::Ring(-1))
}

// ---------------------------------------------------------------------------
// `OP_WASM_CTL` host resource & dynamic importObject bridge
// ---------------------------------------------------------------------------

/// Import binding passed to `WASM_CTL_INSTANTIATE`.
#[derive(Clone, Debug)]
pub enum HostWasmImportKind {
    FuncSlot(u32),
    JsCallback(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
}

#[derive(Clone, Debug)]
pub struct HostWasmImport {
    pub module: String,
    pub name: String,
    pub kind: HostWasmImportKind,
}

/// Export descriptor returned by `WASM_CTL_INSTANTIATE` in module export order.
#[derive(Clone, Copy, Debug)]
pub enum HostWasmExport {
    FuncSlot(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
    Unsupported,
}

pub fn encode_host_module_val(val: HostModuleVal) -> [u8; 16] {
    let mut b = [0u8; 16];
    match val {
        HostModuleVal::I32(v) => {
            b[0] = MODULE_CALL_TAG_I32;
            b[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
        }
        HostModuleVal::I64(v) => {
            b[0] = MODULE_CALL_TAG_I64;
            b[8..16].copy_from_slice(&(v as u64).to_le_bytes());
        }
        HostModuleVal::F32(v) => {
            b[0] = MODULE_CALL_TAG_F32;
            b[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
        }
        HostModuleVal::F64(v) => {
            b[0] = MODULE_CALL_TAG_F64;
            b[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        HostModuleVal::ExternRef(None) => {
            b[0] = MODULE_CALL_TAG_EXTERNREF;
        }
        HostModuleVal::ExternRef(Some(v)) => {
            b[0] = MODULE_CALL_TAG_EXTERNREF;
            b[1] = 1;
            b[8..16].copy_from_slice(&v.to_le_bytes());
        }
        HostModuleVal::FuncRef(None) => {
            b[0] = MODULE_CALL_TAG_FUNCREF;
        }
        HostModuleVal::FuncRef(Some(slot)) => {
            b[0] = MODULE_CALL_TAG_FUNCREF;
            b[1] = 1;
            b[8..16].copy_from_slice(&u64::from(slot).to_le_bytes());
        }
    }
    b
}

pub fn decode_host_module_val(slot: &[u8]) -> Option<HostModuleVal> {
    if slot.len() < 16 {
        return None;
    }
    let tag = slot[0];
    let flags = slot[1];
    let payload = u64::from_le_bytes(slot[8..16].try_into().ok()?);
    match tag {
        MODULE_CALL_TAG_I32 => Some(HostModuleVal::I32(payload as u32 as i32)),
        MODULE_CALL_TAG_I64 => Some(HostModuleVal::I64(payload as i64)),
        MODULE_CALL_TAG_F32 => Some(HostModuleVal::F32(f32::from_bits(payload as u32))),
        MODULE_CALL_TAG_F64 => Some(HostModuleVal::F64(f64::from_bits(payload))),
        MODULE_CALL_TAG_EXTERNREF => Some(HostModuleVal::ExternRef(if flags == 0 {
            None
        } else {
            Some(payload)
        })),
        MODULE_CALL_TAG_FUNCREF => Some(HostModuleVal::FuncRef(if flags == 0 {
            None
        } else {
            Some(payload as u32)
        })),
        _ => None,
    }
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_new(initial: u32, max: Option<u32>) -> Result<u32, i32> {
    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(&initial.to_le_bytes());
    buf[4..8].copy_from_slice(&u32::from(max.is_some()).to_le_bytes());
    buf[8..12].copy_from_slice(&max.unwrap_or(0).to_le_bytes());
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_NEW,
        ptr: buf.as_ptr() as u32,
        len: 12,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_new(_initial: u32, _max: Option<u32>) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_grow(mem_id: u32, delta: u32) -> Result<u32, i32> {
    let buf = delta.to_le_bytes();
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_GROW,
        handle: mem_id,
        ptr: buf.as_ptr() as u32,
        len: 4,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_grow(_mem_id: u32, _delta: u32) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_size(mem_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_SIZE,
        handle: mem_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_size(_mem_id: u32) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_read(mem_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_READ,
        handle: mem_id,
        ptr: dst.as_mut_ptr() as u32,
        len: dst.len() as u32,
        arg: offset as u64,
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_read(_mem_id: u32, _offset: usize, _dst: &mut [u8]) -> Result<(), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_write(mem_id: u32, offset: usize, src: &[u8]) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_WRITE,
        handle: mem_id,
        ptr: src.as_ptr() as u32,
        len: src.len() as u32,
        arg: offset as u64,
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_write(_mem_id: u32, _offset: usize, _src: &[u8]) -> Result<(), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_new(
    elem_tag: u8,
    initial: u32,
    max: Option<u32>,
    init: HostModuleVal,
) -> Result<u32, i32> {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&u32::from(elem_tag).to_le_bytes());
    buf[4..8].copy_from_slice(&initial.to_le_bytes());
    buf[8..12].copy_from_slice(&u32::from(max.is_some()).to_le_bytes());
    buf[12..16].copy_from_slice(&max.unwrap_or(0).to_le_bytes());
    buf[16..32].copy_from_slice(&encode_host_module_val(init));
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_NEW,
        ptr: buf.as_ptr() as u32,
        len: 32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_new(
    _elem_tag: u8,
    _initial: u32,
    _max: Option<u32>,
    _init: HostModuleVal,
) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_get(table_id: u32, index: u32) -> Result<HostModuleVal, i32> {
    let mut buf = [0u8; 16];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_GET,
        handle: table_id,
        ptr: buf.as_mut_ptr() as u32,
        len: 16,
        arg: u64::from(index),
        user_data: 11,
    });
    if cqe.status == 0 {
        decode_host_module_val(&buf).ok_or(-6)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_get(_table_id: u32, _index: u32) -> Result<HostModuleVal, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_set(table_id: u32, index: u32, val: HostModuleVal) -> Result<(), i32> {
    let buf = encode_host_module_val(val);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_SET,
        handle: table_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        arg: u64::from(index),
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_set(_table_id: u32, _index: u32, _val: HostModuleVal) -> Result<(), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_grow(table_id: u32, delta: u32, init: HostModuleVal) -> Result<u32, i32> {
    let buf = encode_host_module_val(init);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_GROW,
        handle: table_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        arg: u64::from(delta),
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_grow(_table_id: u32, _delta: u32, _init: HostModuleVal) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_size(table_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_SIZE,
        handle: table_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_size(_table_id: u32) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_new(val_tag: u8, mutable: bool, init: HostModuleVal) -> Result<u32, i32> {
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&u32::from(val_tag).to_le_bytes());
    buf[4..8].copy_from_slice(&u32::from(mutable).to_le_bytes());
    buf[8..24].copy_from_slice(&encode_host_module_val(init));
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_NEW,
        ptr: buf.as_ptr() as u32,
        len: 24,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_new(
    _val_tag: u8,
    _mutable: bool,
    _init: HostModuleVal,
) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_get(global_id: u32) -> Result<HostModuleVal, i32> {
    let mut buf = [0u8; 16];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_GET,
        handle: global_id,
        ptr: buf.as_mut_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        decode_host_module_val(&buf).ok_or(-6)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_get(_global_id: u32) -> Result<HostModuleVal, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_set(global_id: u32, val: HostModuleVal) -> Result<(), i32> {
    let buf = encode_host_module_val(val);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_SET,
        handle: global_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_set(_global_id: u32, _val: HostModuleVal) -> Result<(), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_func_sig(table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    let mut buf = vec![0u8; 64];
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FUNC_SIG,
        handle: table_slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 65536 {
            return Err(RING_EBUFFER_TOO_SMALL);
        }
        buf.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_FUNC_SIG,
            handle: table_slot,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status != 0 {
        return Err(cqe.status);
    }
    let np = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let nr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let owning_mod_id = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if 12 + np + nr > buf.len() {
        return Err(-6);
    }
    Ok((
        owning_mod_id,
        buf[12..12 + np].to_vec(),
        buf[12 + np..12 + np + nr].to_vec(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_func_sig(_table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    let mut buf = vec![0u8; 8 + 256 * 8];
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_EXTERNREF_LIVE_IDS,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 8 + 131_072 * 8 {
            return Err(RING_EBUFFER_TOO_SMALL);
        }
        buf.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_EXTERNREF_LIVE_IDS,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status != 0 {
        return Err(cqe.status);
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let off = 8 + i * 8;
        if off + 8 > buf.len() {
            break;
        }
        ids.push(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
    }
    Ok(ids)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_res_free(kind: u64, res_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_RES_FREE,
        handle: res_id,
        arg: kind,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_res_free(_kind: u64, _res_id: u32) -> Result<(), i32> {
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_instantiate(
    mod_id: u32,
    imports: &[HostWasmImport],
    expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
    let mut req = Vec::new();
    req.extend_from_slice(&(imports.len() as u32).to_le_bytes());
    for imp in imports {
        let mb = imp.module.as_bytes();
        let nb = imp.name.as_bytes();
        req.extend_from_slice(&(mb.len() as u32).to_le_bytes());
        req.extend_from_slice(mb);
        req.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        req.extend_from_slice(nb);
        let (kind_b, val_u32) = match imp.kind {
            HostWasmImportKind::FuncSlot(s) => (0u8, s),
            HostWasmImportKind::JsCallback(id) => (1u8, id),
            HostWasmImportKind::Memory(id) => (2u8, id),
            HostWasmImportKind::Table(id) => (3u8, id),
            HostWasmImportKind::Global(id) => (4u8, id),
        };
        req.extend_from_slice(&[kind_b, 0, 0, 0]);
        req.extend_from_slice(&val_u32.to_le_bytes());
    }
    let req_len = req.len();
    let out_min = 4 + expected_exports * 8;
    if req.len() < out_min {
        req.resize(out_min, 0);
    }
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_INSTANTIATE,
        handle: mod_id,
        ptr: req.as_mut_ptr() as u32,
        len: req.len() as u32,
        arg: req_len as u64,
        user_data: 11,
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= req.len() || needed > 4 * 1024 * 1024 {
            return Err(HostModuleCallError::Ring(RING_EBUFFER_TOO_SMALL));
        }
        req.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_INSTANTIATE,
            handle: mod_id,
            ptr: req.as_mut_ptr() as u32,
            len: req.len() as u32,
            arg: req_len as u64,
            user_data: 11,
        });
    }
    if cqe.status == RING_ETRAP {
        return Err(HostModuleCallError::Trap(cqe.aux));
    }
    if cqe.status != 0 {
        return Err(HostModuleCallError::Ring(cqe.status));
    }
    let count = u32::from_le_bytes(req[0..4].try_into().unwrap()) as usize;
    let mut exports = Vec::with_capacity(count);
    for i in 0..count {
        let off = 4 + i * 8;
        if off + 8 > req.len() {
            return Err(HostModuleCallError::Ring(-6));
        }
        let kind = req[off];
        let val = u32::from_le_bytes(req[off + 4..off + 8].try_into().unwrap());
        exports.push(match kind {
            0 => HostWasmExport::FuncSlot(val),
            1 => HostWasmExport::Memory(val),
            2 => HostWasmExport::Table(val),
            3 => HostWasmExport::Global(val),
            _ => HostWasmExport::Unsupported,
        });
    }
    Ok(exports)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_instantiate(
    _mod_id: u32,
    _imports: &[HostWasmImport],
    _expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
    Err(HostModuleCallError::Ring(-1))
}

/// Reads current UTC wall-clock epoch milliseconds via `sho.ring_enter` (`OP_CLOCK_NOW`).
#[cfg(target_arch = "wasm32")]
pub fn host_clock_now_ms() -> i64 {
    let mut buf = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_CLOCK_NOW,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        i64::from_le_bytes(buf)
    } else {
        0
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_clock_now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
        Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
    }
}

/// Reads a nanosecond wall-clock or monotonic clock / resolution via `OP_CLOCK_NOW`.
#[cfg(target_arch = "wasm32")]
pub fn host_clock_read_u64(flags: u16) -> Option<u64> {
    let mut buf = [0u8; 8];
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_CLOCK_NOW,
        flags,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    (cqe.status == RING_OK).then(|| u64::from_le_bytes(buf))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_clock_read_u64(flags: u16) -> Option<u64> {
    use std::sync::OnceLock;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    match flags {
        CLOCK_REALTIME_NS => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| d.as_nanos().min(u64::MAX as u128) as u64),
        CLOCK_MONOTONIC_NS => {
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let start = EPOCH.get_or_init(Instant::now);
            Some(start.elapsed().as_nanos().min(u64::MAX as u128) as u64)
        }
        CLOCK_REALTIME_RES | CLOCK_MONOTONIC_RES => Some(1),
        _ => None,
    }
}

/// Reads a 64-bit entropy seed from the host kernel (`OP_RANDOM_BYTES`),
/// falling back to a monotonic counter mixed with wall-clock time if unavailable.
#[cfg(target_arch = "wasm32")]
pub fn host_random_u64() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut buf = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_RANDOM_BYTES,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    let mut x = if cqe.status == 0 {
        u64::from_le_bytes(buf) ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    } else {
        (host_clock_now_ms() as u64).wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    };
    // SplitMix64 finalizer guarantees high-entropy non-zero xorshift64* state.
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    if x == 0 { 0x9e37_79b9_7f4a_7c15 } else { x }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_random_u64() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(seq);
    h.write_i64(host_clock_now_ms());
    let x = h.finish();
    if x == 0 { 0x9e37_79b9_7f4a_7c15 } else { x }
}

/// Parks the domain fiber for `ns` nanoseconds via `sho.ring_enter` (`OP_TIMEOUT`).
#[cfg(target_arch = "wasm32")]
pub fn host_timeout_ns(ns: u64) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_TIMEOUT,
        arg: ns,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_timeout_ns(_ns: u64) -> i32 {
    0
}

/// Uniform 5-parameter register-only native ABI signature for every JS-to-WASM
/// compiled function:
/// `(rt_ptr, ret_this, args_base, argc, env_ref) -> status (0 = ok, 1 = throw)`
/// where `ret_this = (ret_slot as u64) | ((this_slot as u64) << 32)`.
///
/// Keeping the parameter count at 5 avoids x86-64 `CallConv::Tail` stack spills
/// and microcoded callee-pop `ret` instructions on every JS function call.
pub type CompiledJsFn = extern "C" fn(u32, u64, u32, u32, u32) -> i32;

/// Invokes a dynamically loaded JS-to-WASM function registered in
/// `__indirect_function_table` at `table_slot` via a single `call_indirect`.
///
/// # Safety
/// - `rt_ptr` must be the valid linear-memory address of the active `Runtime`
///   whose outer Rust borrow is dormant for the duration of this call.
/// - `table_slot` must reference a validated compiled JS function with
///   signature [`CompiledJsFn`] (or `0`, which returns `1` without calling).
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub unsafe fn call_compiled_js(
    table_slot: u32,
    rt_ptr: u32,
    ret_slot: u32,
    this_slot: u32,
    args_base: u32,
    argc: u32,
    env_ref: u32,
) -> i32 {
    // SAFETY: Transmuting to `Option<CompiledJsFn>` respects the non-null niche
    // validity invariant (`0` -> `None`), and any non-zero index dispatches
    // through `__indirect_function_table` with WASM signature verification.
    let Some(f): Option<CompiledJsFn> = (unsafe { std::mem::transmute(table_slot as usize) })
    else {
        return 1;
    };
    let ret_this = u64::from(ret_slot) | (u64::from(this_slot) << 32);
    f(rt_ptr, ret_this, args_base, argc, env_ref)
}

/// Host-target stub for [`call_compiled_js`].
///
/// # Safety
/// Matches the `wasm32` signature; never invokes indirect code on host targets.
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn call_compiled_js(
    _table_slot: u32,
    _rt_ptr: u32,
    _ret_slot: u32,
    _this_slot: u32,
    _args_base: u32,
    _argc: u32,
    _env_ref: u32,
) -> i32 {
    1
}

#[cfg(target_arch = "wasm32")]
type CompiledJsFast0 = extern "C" fn(u32, u32, u64) -> u64;
#[cfg(target_arch = "wasm32")]
type CompiledJsFast1 = extern "C" fn(u32, u32, u64, u64) -> u64;
#[cfg(target_arch = "wasm32")]
type CompiledJsFast2 = extern "C" fn(u32, u32, u64, u64, u64) -> u64;
#[cfg(target_arch = "wasm32")]
type CompiledJsFast3 = extern "C" fn(u32, u32, u64, u64, u64, u64) -> u64;

/// Invokes a register-ABI compiled JS function (`fast_arity` in `0..=3`) directly
/// through `__indirect_function_table` without `ShadowStack` argument/return marshaling.
///
/// # Safety
/// - `rt_ptr` must be the valid linear-memory address of the active `Runtime`.
/// - `fast_table_slot` must reference a validated compiled JS fast entry point matching `arity`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn call_compiled_fast(
    fast_table_slot: u32,
    arity: u8,
    rt_ptr: u32,
    env_ref: u32,
    this_bits: u64,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    match arity {
        0 => {
            let Some(f): Option<CompiledJsFast0> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits)
        }
        1 => {
            let Some(f): Option<CompiledJsFast1> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0)
        }
        2 => {
            let Some(f): Option<CompiledJsFast2> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0, a1)
        }
        3 => {
            let Some(f): Option<CompiledJsFast3> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0, a1, a2)
        }
        _ => crate::value::V_EMPTY,
    }
}

/// Host-target stub for [`call_compiled_fast`].
///
/// # Safety
/// Matches the `wasm32` signature; never invokes indirect code on host targets.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn call_compiled_fast(
    _fast_table_slot: u32,
    _arity: u8,
    _rt_ptr: u32,
    _env_ref: u32,
    _this_bits: u64,
    _a0: u64,
    _a1: u64,
    _a2: u64,
) -> u64 {
    crate::value::V_EMPTY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unstash_cqes_front_preserves_fifo_order_ahead_of_newer_completions() {
        let mut drained = Vec::new();
        host_drain_stashed_cqes(&mut drained);
        drained.clear();

        // Newer completion C stashed during callback A.
        host_stash_cqes(&[GuestCqe {
            user_data: 3,
            status: 30,
            aux: 0,
        }]);
        // Undispatched remainder [B1, B2] re-stashed at front on early exit.
        host_unstash_cqes_front(&[
            GuestCqe {
                user_data: 1,
                status: 10,
                aux: 0,
            },
            GuestCqe {
                user_data: 2,
                status: 20,
                aux: 0,
            },
        ]);

        host_drain_stashed_cqes(&mut drained);
        let ids: Vec<u64> = drained.iter().map(|c| c.user_data).collect();
        assert_eq!(ids, vec![1, 2, 3]);
    }
}
