//! Per-core work-stealing SMP scheduler, Linux 6.1+ `io_uring` proactor,
//! host [`CompletionRing`], and the sole persistent guest ABI `sho.ring_enter`.
//!
//! Each [`Kernel`] runs `N` worker OS threads. Every worker owns a dedicated
//! Linux 6.1+ `io_uring` (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`)
//! woken locklessly via `IORING_OP_MSG_RING` and timed via `IORING_OP_TIMEOUT`.
//! Domains execute compiled x86-64-v3 WebAssembly on isolated [`FiberStack`]s,
//! preempted by fuel-slice expiry and interacting with the kernel solely through
//! `sho.ring_enter`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ffi::CString;
use std::fmt;
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::binary::{DecodeConfig, ValType};
use crate::compile::{CompileConfig, CompileError, CompiledModule};
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, fiber_switch};
use crate::io::{
    FS_STAT_RECORD_BYTES, MAX_FS_PATH_BYTES, MAX_SOCKADDR_WIRE_BYTES, OpenHow,
    RESOLVE_NO_MAGICLINKS, RESOLVE_NO_SYMLINKS, decode_sockaddr_wire, dir_resolve_flag,
    encode_sockaddr_wire, encode_statx_record, kill_and_reap_pidfd, pidfd_send_signal,
    read_dir_entries, reap_pidfd_nonblocking, resolve_dns_blocking, resolve_parent_beneath,
    spawn_child_with_pidfd, validate_guest_rel_path,
};
use crate::ipc::{
    CapError, CapHandle, CapTable, ChannelEndpoint, ChannelError, ChannelTransport, CloseFdOutcome,
    DomainId, FdQuotaGuard, InProcessChannel, Rights, TrackedFd, WakeFn, alloc_host_waiter_id,
};
use crate::runtime::{
    FUEL_BYTES_PER_UNIT, HostCaller, HostError, Imports, Instance, InstanceConfig, LinkError, Val,
    VmCtx,
};
use crate::trap::{
    Trap, TrapCode, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack, install_signal_handler,
};
use crate::uring::{
    IORING_CQE_F_MORE, IORING_FSYNC_DATASYNC, IoUring, IoUringCqe, IoUringFd, KernelTimespec,
    send_msg_ring_wakeup,
};

/// Default maximum byte length of one `OP_LOG` message (64 KiB).
pub const DEFAULT_MAX_LOG_MESSAGE_BYTES: usize = 64 * 1024;

/// Default maximum cumulative retained `OP_LOG` bytes per domain (1 MiB).
pub const DEFAULT_MAX_LOG_TOTAL_BYTES: usize = 1024 * 1024;

/// Default maximum number of retained `OP_LOG` entries per domain (prevents
/// unbounded `Vec<String>` growth via repeated empty/tiny log calls).
pub const DEFAULT_MAX_LOG_ENTRIES: usize = 4_096;

/// Maximum number of `GuestSqe`s accepted in a single `sho.ring_enter` call.
pub const MAX_BATCH_SQES: usize = 256;

/// Maximum number of persistent in-flight `GuestSqe`s retained per domain.
pub const MAX_PENDING_GUEST_SQES: usize = 256;

/// Maximum number of unreaped `GuestCqe`s buffered per domain before rejecting
/// new submissions with [`RING_ELIMIT`] (prevents unbounded host RAM growth).
pub const MAX_READY_GUEST_CQES: usize = MAX_PENDING_GUEST_SQES * 2;

/// Maximum cumulative host-heap bytes pinned by in-flight async/blocking I/O
/// buffers for a single domain (8 MiB). Prevents a domain from pinning hundreds
/// of MiB of host heap across pending reads/recvs/writes/sends.
pub const MAX_DOMAIN_INFLIGHT_IO_BYTES: usize = 8 * 1024 * 1024;

/// Maximum concurrently in-flight blocking-pool tasks (`OP_FS_READDIR` /
/// `OP_DNS_RESOLVE`) per domain so one domain cannot saturate shared pools.
const MAX_DOMAIN_BLOCKING_OPS: usize = 8;

/// Default maximum number of concurrently loaded dynamic WASM modules per domain.
pub const DEFAULT_MAX_DYNAMIC_MODULES: usize = 256;

/// Default maximum byte length of one dynamically submitted `.wasm` binary (1 MiB).
pub const DEFAULT_MAX_DYNAMIC_MODULE_BYTES: usize = 1024 * 1024;

/// Default maximum cumulative native W^X code bytes compiled dynamically per domain (16 MiB).
pub const DEFAULT_MAX_DYNAMIC_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum cumulative dynamic instantiation count per domain.
pub const DEFAULT_MAX_DYNAMIC_INSTANCES: usize = 4_096;

/// Default maximum cumulative dynamic instantiation heap footprint (16 MiB) per domain.
pub const DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of arguments accepted by a single [`OP_MODULE_CALL`] request.
pub const MAX_MODULE_CALL_ARGS: usize = 256;

/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `i32` scalar.
pub const MODULE_CALL_TAG_I32: u8 = 0;
/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `i64` scalar.
pub const MODULE_CALL_TAG_I64: u8 = 1;
/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `f32` scalar.
pub const MODULE_CALL_TAG_F32: u8 = 2;
/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `f64` scalar.
pub const MODULE_CALL_TAG_F64: u8 = 3;
/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `externref` (`flags=0` null, `flags=1` host `u64`).
pub const MODULE_CALL_TAG_EXTERNREF: u8 = 4;
/// Wire tag in [`OP_MODULE_CALL`] tagged value slots: `funcref` (`flags=0` null, `flags=1` caller table slot).
pub const MODULE_CALL_TAG_FUNCREF: u8 = 5;

// ---------------------------------------------------------------------------
// Guest `sho.ring_enter` ABI constants & wire structs
// ---------------------------------------------------------------------------

/// `GuestSqe.opcode`: write a UTF-8 log message (`ptr`, `len`).
pub const OP_LOG: u16 = 1;
/// `GuestSqe.opcode`: send a message (`handle`, `ptr`, `len`) over a channel.
pub const OP_IPC_SEND: u16 = 2;
/// `GuestSqe.opcode`: receive a message (`handle`, `ptr`, `len`) from a channel.
pub const OP_IPC_RECV: u16 = 3;
/// `GuestSqe.opcode`: arm a monotonic timer for `arg` nanoseconds.
pub const OP_TIMEOUT: u16 = 4;
/// `GuestSqe.opcode`: cancel an in-flight SQE whose `user_data == arg`.
pub const OP_CANCEL: u16 = 5;
/// `GuestSqe.opcode`: validate and W^X-compile a `.wasm` binary (`ptr`, `len`),
/// returning `module_id` in `GuestCqe.aux` (requires `CapTable::allows_code_load()`).
pub const OP_MODULE_COMPILE: u16 = 6;
/// `OP_MODULE_INSTANTIATE` `GuestSqe.flags` bit: instantiate with empty imports
/// (no `"env"` access to the caller's memory or exports), isolating untrusted
/// guest-loaded WebAssembly modules.
pub const MODULE_INSTANTIATE_NO_ENV: u16 = 1;

/// `GuestSqe.opcode`: instantiate `handle = module_id` inside the caller's store
/// linked solely against the caller's own exports under `"env"`, registering
/// exported functions into the caller's exported `funcref` table and writing
/// little-endian `u32` slot indices to `(ptr, len)` (or returning the first slot
/// in `GuestCqe.aux` when `len == 0`).
pub const OP_MODULE_INSTANTIATE: u16 = 7;
/// `GuestSqe.opcode`: unload `handle = module_id`, clearing its registered table
/// slots to null so stale indirect calls trap with `UninitializedElement`.
pub const OP_MODULE_UNLOAD: u16 = 8;
/// `GuestSqe.opcode`: read UTC wall-clock epoch milliseconds (`i64` LE) into
/// guest memory at `(ptr, 8)` (requires `len >= 8`).
pub const OP_CLOCK_NOW: u16 = 9;
/// `GuestSqe.opcode`: invoke caller `funcref` table slot `handle` with
/// dynamically typed arguments (including `externref`, `funcref`, and
/// multi-value results) encoded in `(ptr, len)` (requires `allow_code_load`).
pub const OP_MODULE_CALL: u16 = 10;
/// `GuestSqe.opcode`: WebAssembly JS API host resource control plane
/// (`Memory`, `Table`, `Global`, dynamic `importObject` instantiation,
/// function signature query, and cross-store live `externref` query).
/// Sub-operation is selected by `GuestSqe.flags` (`WASM_CTL_*`; requires `allow_code_load`).
pub const OP_WASM_CTL: u16 = 11;
/// `GuestSqe.opcode`: fill up to [`MAX_RANDOM_BYTES`] (64 KiB) at `(ptr, len)` with OS CSPRNG
/// bytes from Linux `getrandom(2)` (strictly default-deny; requires `CapTable::allows_random()`).
pub const OP_RANDOM_BYTES: u16 = 12;
/// Maximum byte length accepted by a single [`OP_RANDOM_BYTES`] request (64 KiB).
pub const MAX_RANDOM_BYTES: usize = 64 * 1024;
/// `GuestSqe.opcode`: close an OS file/dir/pipe/socket/process capability `handle`.
pub const OP_IO_CLOSE: u16 = 13;
/// `GuestSqe.opcode`: open a relative path beneath directory `handle` via Linux `openat2(RESOLVE_BENEATH)`.
pub const OP_FS_OPENAT: u16 = 14;
/// `GuestSqe.opcode`: async `io_uring` read from file/pipe `handle` into `(ptr, len)` at offset `arg` (`u64::MAX` = stream offset).
pub const OP_FS_READ: u16 = 15;
/// `GuestSqe.opcode`: async `io_uring` write to file/pipe `handle` from `(ptr, len)` at offset `arg` (`u64::MAX` = stream offset).
pub const OP_FS_WRITE: u16 = 16;
/// `GuestSqe.opcode`: async `io_uring` `statx` on `handle` or relative path beneath `handle`, writing an 88-byte LE stat record.
pub const OP_FS_STAT: u16 = 17;
/// `GuestSqe.opcode`: read directory entries from directory `handle` into `(ptr, len)` starting at entry index `arg`.
pub const OP_FS_READDIR: u16 = 18;
/// `GuestSqe.opcode`: async `io_uring` `mkdirat` for relative path `(ptr, len)` beneath directory `handle` with mode `arg`.
pub const OP_FS_MKDIR: u16 = 19;
/// `GuestSqe.opcode`: async `io_uring` `renameat` between `handle` (old dir) and `arg as u32` (new dir) using a 16-byte descriptor at `(ptr, len)`.
pub const OP_FS_RENAME: u16 = 20;
/// `GuestSqe.opcode`: async `io_uring` `unlinkat` for relative path `(ptr, len)` beneath directory `handle` (`flags = FS_UNLINK_DIR` for rmdir).
pub const OP_FS_UNLINK: u16 = 21;
/// `GuestSqe.opcode`: async `io_uring` `fsync`/`fdatasync` on file/dir `handle` (`flags = FS_FSYNC_DATA` for fdatasync).
pub const OP_FS_FSYNC: u16 = 22;
/// `GuestSqe.opcode`: async `io_uring` `socket(2)` (`flags = family | (sock_type << 8)`).
pub const OP_NET_SOCKET: u16 = 23;
/// `GuestSqe.opcode`: `bind(2)` socket `handle` to `SockAddrWire` at `(ptr, len)`.
pub const OP_NET_BIND: u16 = 24;
/// `GuestSqe.opcode`: `listen(2)` on socket `handle` with backlog `arg`.
pub const OP_NET_LISTEN: u16 = 25;
/// `GuestSqe.opcode`: async `io_uring` `accept(2)` (`flags = NET_ACCEPT_MULTISHOT` for multishot accept).
pub const OP_NET_ACCEPT: u16 = 26;
/// `GuestSqe.opcode`: async `io_uring` `connect(2)` socket `handle` to `SockAddrWire` at `(ptr, len)`.
pub const OP_NET_CONNECT: u16 = 27;
/// `GuestSqe.opcode`: async `io_uring` `send`/`sendmsg` (`flags = NET_MSG_ADDR` for 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor).
pub const OP_NET_SEND: u16 = 28;
/// `GuestSqe.opcode`: async `io_uring` `recv`/`recvmsg` (`flags = NET_MSG_ADDR` for 16-byte `[addr_ptr, addr_cap, data_ptr, data_cap]` descriptor).
pub const OP_NET_RECV: u16 = 29;
/// `GuestSqe.opcode`: async `io_uring` `shutdown(2)` (`flags = NET_SHUT_{RD,WR,RDWR}`).
pub const OP_NET_SHUTDOWN: u16 = 30;
/// `GuestSqe.opcode`: socket options and address queries (`flags = NET_SOCKOPT_{SET,GET,LOCAL_ADDR,PEER_ADDR}`).
pub const OP_NET_SOCKOPT: u16 = 31;
/// `GuestSqe.opcode`: async DNS resolution (`ptr`/`len` = 16-byte `[host_ptr, host_len, out_ptr, out_len]`, `arg` = port, `flags` = family hint).
pub const OP_DNS_RESOLVE: u16 = 32;
/// `GuestSqe.opcode`: query capability-granted process metadata (`flags = PROC_INFO_{ARGV,ENV,CWD,STDIO}`).
pub const OP_PROC_INFO: u16 = 33;
/// `GuestSqe.opcode`: spawn a child process with optional pipes and Linux `pidfd` (`ptr`/`len` = 40-byte descriptor; optional `handle` = cwd `Dir` cap).
pub const OP_PROC_SPAWN: u16 = 34;
/// `GuestSqe.opcode`: async `io_uring` `POLL_ADD` wait on a child `Process` `handle` (`pidfd`), returning POSIX wait status in `aux`.
pub const OP_PROC_WAIT: u16 = 35;
/// `GuestSqe.opcode`: deliver signal `arg` (`1..=64`) to child `Process` `handle` via `pidfd_send_signal(2)`.
pub const OP_PROC_KILL: u16 = 36;

/// `OP_PROC_INFO` sub-operations (`flags`).
pub const PROC_INFO_ARGV: u16 = 1;
pub const PROC_INFO_ENV: u16 = 2;
pub const PROC_INFO_CWD: u16 = 3;
pub const PROC_INFO_STDIO: u16 = 4;

/// `OP_PROC_SPAWN` flags bitmask.
pub const PROC_SPAWN_PIPE_STDIN: u16 = 1 << 0;
pub const PROC_SPAWN_PIPE_STDOUT: u16 = 1 << 1;
pub const PROC_SPAWN_PIPE_STDERR: u16 = 1 << 2;
pub const PROC_SPAWN_INHERIT_ENV: u16 = 1 << 3;
const PROC_SPAWN_ALL_FLAGS: u16 = PROC_SPAWN_PIPE_STDIN
    | PROC_SPAWN_PIPE_STDOUT
    | PROC_SPAWN_PIPE_STDERR
    | PROC_SPAWN_INHERIT_ENV;

/// `OP_NET_SOCKET` / `OP_DNS_RESOLVE` address family constants.
pub const NET_AF_INET: u16 = 1;
pub const NET_AF_INET6: u16 = 2;
pub const NET_AF_UNIX: u16 = 3;
/// `OP_NET_SOCKET` socket type constants (shifted into high byte of `flags`).
pub const NET_SOCK_STREAM: u16 = 1 << 8;
pub const NET_SOCK_DGRAM: u16 = 2 << 8;
/// `OP_NET_ACCEPT` flag: keep SQE armed in Linux `io_uring` (`IORING_ACCEPT_MULTISHOT`);
/// continuing CQEs report `status = RING_MORE (1)`.
pub const NET_ACCEPT_MULTISHOT: u16 = 1 << 0;
/// `OP_NET_SEND` / `OP_NET_RECV` flag: pass a 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor.
pub const NET_MSG_ADDR: u16 = 1 << 0;
/// `OP_NET_SHUTDOWN` flags.
pub const NET_SHUT_RD: u16 = 0;
pub const NET_SHUT_WR: u16 = 1;
pub const NET_SHUT_RDWR: u16 = 2;
/// `OP_NET_SOCKOPT` sub-operations (`flags`).
pub const NET_SOCKOPT_SET: u16 = 1;
pub const NET_SOCKOPT_GET: u16 = 2;
pub const NET_SOCKOPT_LOCAL_ADDR: u16 = 3;
pub const NET_SOCKOPT_PEER_ADDR: u16 = 4;
/// `OP_NET_SOCKOPT` option IDs (`arg`).
pub const NET_OPT_REUSEADDR: u64 = 1;
pub const NET_OPT_NODELAY: u64 = 2;
pub const NET_OPT_KEEPALIVE: u64 = 3;
pub const NET_OPT_REUSEPORT: u64 = 4;
pub const NET_OPT_RCVBUF: u64 = 5;
pub const NET_OPT_SNDBUF: u64 = 6;
pub const NET_OPT_IPV6_V6ONLY: u64 = 7;
pub const NET_OPT_BROADCAST: u64 = 8;

/// `GuestCqe.status` for a continuing multishot `OP_NET_ACCEPT` CQE (`IORING_CQE_F_MORE`
/// set, accepted client socket handle in `aux`). Note: byte-transfer opcodes
/// (`OP_FS_READ`, `OP_FS_WRITE`, `OP_FS_READDIR`, `OP_NET_SEND`, `OP_NET_RECV`,
/// `OP_PROC_INFO`) report non-negative byte counts in `status`; `RING_MORE` applies
/// strictly to multishot `OP_NET_ACCEPT` CQEs, and any negative status on
/// `OP_NET_ACCEPT` is always terminal.
pub const RING_MORE: i32 = 1;

/// `OP_FS_OPENAT` flags bitmask.
pub const FS_OPEN_READ: u16 = 1 << 0;
pub const FS_OPEN_WRITE: u16 = 1 << 1;
pub const FS_OPEN_CREATE: u16 = 1 << 2;
pub const FS_OPEN_TRUNC: u16 = 1 << 3;
pub const FS_OPEN_APPEND: u16 = 1 << 4;
pub const FS_OPEN_EXCL: u16 = 1 << 5;
pub const FS_OPEN_DIRECTORY: u16 = 1 << 6;
pub const FS_OPEN_NOFOLLOW: u16 = 1 << 7;
const FS_OPEN_ALL_FLAGS: u16 = FS_OPEN_READ
    | FS_OPEN_WRITE
    | FS_OPEN_CREATE
    | FS_OPEN_TRUNC
    | FS_OPEN_APPEND
    | FS_OPEN_EXCL
    | FS_OPEN_DIRECTORY
    | FS_OPEN_NOFOLLOW;

/// `OP_FS_STAT` flag: do not follow trailing symlink (`AT_SYMLINK_NOFOLLOW`).
pub const FS_STAT_NOFOLLOW: u16 = 1 << 0;
/// `OP_FS_UNLINK` flag: remove directory (`AT_REMOVEDIR`).
pub const FS_UNLINK_DIR: u16 = 1 << 0;
/// `OP_FS_FSYNC` flag: flush data only (`IORING_FSYNC_DATASYNC`).
pub const FS_FSYNC_DATA: u16 = 1 << 0;
/// Fixed byte length of the little-endian stat record written by [`OP_FS_STAT`].
pub const FS_STAT_RECORD_SIZE: usize = FS_STAT_RECORD_BYTES;
/// Maximum payload byte length accepted for a single async I/O read/write/readdir op (1 MiB).
pub const MAX_IO_CHUNK_BYTES: usize = 1024 * 1024;

pub const WASM_CTL_MEM_NEW: u16 = 1;
pub const WASM_CTL_MEM_GROW: u16 = 2;
pub const WASM_CTL_MEM_READ: u16 = 3;
pub const WASM_CTL_MEM_WRITE: u16 = 4;
pub const WASM_CTL_MEM_SIZE: u16 = 5;
pub const WASM_CTL_TABLE_NEW: u16 = 6;
pub const WASM_CTL_TABLE_GET: u16 = 7;
pub const WASM_CTL_TABLE_SET: u16 = 8;
pub const WASM_CTL_TABLE_GROW: u16 = 9;
pub const WASM_CTL_TABLE_SIZE: u16 = 10;
pub const WASM_CTL_GLOBAL_NEW: u16 = 11;
pub const WASM_CTL_GLOBAL_GET: u16 = 12;
pub const WASM_CTL_GLOBAL_SET: u16 = 13;
pub const WASM_CTL_FUNC_SIG: u16 = 14;
pub const WASM_CTL_EXTERNREF_LIVE_IDS: u16 = 15;
pub const WASM_CTL_INSTANTIATE: u16 = 16;
pub const WASM_CTL_RES_FREE: u16 = 17;

/// `sho.ring_enter` / `GuestCqe.status`: operation succeeded.
pub const RING_OK: i32 = 0;
/// Invalid or denied capability handle / missing log permission.
pub const RING_EPERM: i32 = -1;
/// Channel closed, domain cancelled, or fuel exhausted.
pub const RING_ECLOSED: i32 = -2;
/// Invalid guest memory range, invalid UTF-8, or message exceeds channel cap.
pub const RING_EFAULT: i32 = -3;
/// Log quota or pending SQE limit exceeded.
pub const RING_ELIMIT: i32 = -4;
/// Receive buffer too small (message remains queued; `GuestCqe.aux` holds exact length).
pub const RING_EBUFFER_TOO_SMALL: i32 = -5;
/// Invalid opcode, non-zero reserved flags, or invalid ring count argument.
pub const RING_EINVAL: i32 = -6;
/// In-flight SQE was canceled via [`OP_CANCEL`].
pub const RING_ECANCELED: i32 = -7;
/// Target `user_data` was not found in flight for [`OP_CANCEL`], or handle not found.
pub const RING_ENOENT: i32 = -8;
/// Callee invoked via [`OP_MODULE_CALL`] trapped (`GuestCqe.aux` holds numeric `TrapCode`).
pub const RING_ETRAP: i32 = -9;
/// Underlying Linux OS syscall returned an error (`GuestCqe.aux` holds positive Linux `errno`).
pub const RING_EIO: i32 = -10;

/// Guest-to-kernel submission queue entry for `sho.ring_enter` (exact 32-byte LE layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestSqe {
    pub opcode: u16,
    pub flags: u16,
    pub handle: u32,
    pub ptr: u32,
    pub len: u32,
    pub arg: u64,
    pub user_data: u64,
}

/// Kernel-to-guest completion queue entry for `sho.ring_enter` (exact 16-byte LE layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestCqe {
    pub user_data: u64,
    pub status: i32,
    pub aux: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GuestSqe>() == 32);
    assert!(std::mem::size_of::<GuestCqe>() == 16);
};

impl GuestSqe {
    fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            opcode: u16::from_le_bytes([b[0], b[1]]),
            flags: u16::from_le_bytes([b[2], b[3]]),
            handle: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            ptr: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            arg: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            user_data: u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
        }
    }
}

impl GuestCqe {
    fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.user_data.to_le_bytes());
        out[8..12].copy_from_slice(&self.status.to_le_bytes());
        out[12..16].copy_from_slice(&self.aux.to_le_bytes());
        out
    }
}

// Worker `io_uring` CQE user_data tags.
const WORKER_WAKE_TAG: u64 = 1;
const WORKER_CANCEL_TAG: u64 = 2;
const WORKER_IO_TAG_BASE: u64 = 1u64 << 61;
const WORKER_TIMER_TAG_BASE: u64 = 1u64 << 62;
const WORKER_IO_TAG_MASK: u64 = 3u64 << 61;

/// Maps a positive Linux `errno` to a `GuestCqe`, preserving the exact positive
/// `errno` in `GuestCqe.aux` for lossless Node.js / WASI error translation.
fn os_errno_to_cqe(user_data: u64, errno: i32) -> GuestCqe {
    let positive = errno.unsigned_abs();
    let status = match errno {
        libc::ENOENT => RING_ENOENT,
        libc::EPERM | libc::EACCES | libc::EXDEV => RING_EPERM,
        libc::ECANCELED => RING_ECANCELED,
        libc::EINVAL | libc::ENAMETOOLONG => RING_EINVAL,
        libc::EMFILE | libc::ENFILE | libc::ENOMEM | libc::EOVERFLOW => RING_ELIMIT,
        _ => RING_EIO,
    };
    GuestCqe {
        user_data,
        status,
        aux: positive,
    }
}

fn cap_err_to_status(err: CapError) -> i32 {
    match err {
        CapError::FdLimitExceeded | CapError::TableFull => RING_ELIMIT,
        CapError::InvalidHandle
        | CapError::StaleHandle
        | CapError::InsufficientRights
        | CapError::WrongResourceType => RING_EPERM,
    }
}

// Host `CompletionRing` `io_uring` CQE user_data tags.
const HOST_WAKE_TAG: u64 = 1;
const HOST_CANCEL_TAG: u64 = 2;
const HOST_TIMER_TAG_BASE: u64 = 1u64 << 62;

// ---------------------------------------------------------------------------
// Domain metadata & handle
// ---------------------------------------------------------------------------

/// Optional live streaming callback for accepted `OP_LOG` messages.
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// Cold-path execution and dynamic-compilation telemetry collected for a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainStats {
    /// Total fuel units consumed across execution, bulk ops, and ring ops.
    pub fuel_consumed: u64,
    /// Number of successful `OP_MODULE_COMPILE` requests.
    pub dynamic_compiles: u64,
    /// Number of successful `OP_MODULE_INSTANTIATE` requests.
    pub dynamic_instantiates: u64,
    /// Number of successful `OP_MODULE_UNLOAD` requests.
    pub dynamic_unloads: u64,
    /// Cumulative input `.wasm` bytes compiled via `OP_MODULE_COMPILE`.
    pub dynamic_wasm_bytes: u64,
    /// Cumulative emitted x86-64 machine-code bytes from `OP_MODULE_COMPILE`.
    pub dynamic_x64_bytes: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_COMPILE`.
    pub dynamic_compile_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_INSTANTIATE`.
    pub dynamic_instantiate_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_UNLOAD`.
    pub dynamic_unload_ns: u64,
}

/// Final outcome of a completed or trapped domain.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainOutcome {
    pub result: Result<Vec<Val>, Trap>,
    pub logs: Vec<String>,
    pub yields: u64,
    pub stats: DomainStats,
}

/// Configuration for spawning a new isolated domain on a [`Kernel`].
pub struct DomainSpec {
    pub module: Arc<CompiledModule>,
    pub entry_export: String,
    pub args: Vec<Val>,
    pub config: InstanceConfig,
    pub extra_imports: Imports,
    /// Library WebAssembly modules instantiated in the same [`Store`] before
    /// `module`, exposing their exports under the given import module name in
    /// declaration order.
    ///
    /// Linked libraries share the domain's fuel budget, cancellation flag, and
    /// fiber stack while retaining independent linear memories unless
    /// explicitly shared. The `"sho"` module name is reserved for the kernel
    /// ABI.
    pub linked_modules: Vec<(String, Arc<CompiledModule>)>,
    pub caps: CapTable,
    pub stack_bytes: usize,
    /// Maximum byte length accepted for a single `OP_LOG` entry (default: 64 KiB).
    pub max_log_message_bytes: usize,
    /// Maximum cumulative bytes retained across all `OP_LOG` entries (default: 1 MiB).
    pub max_log_total_bytes: usize,
    /// Maximum number of retained `OP_LOG` entries (default: 4,096).
    pub max_log_entries: usize,
    /// Optional live streaming callback invoked for every accepted `OP_LOG`
    /// message (still subject to log byte/entry quotas). When `Some`, messages
    /// are streamed immediately instead of buffered into [`DomainOutcome::logs`].
    pub log_sink: Option<LogSink>,
    /// Maximum concurrently active dynamically compiled modules (default: 256).
    pub max_dynamic_modules: usize,
    /// Maximum byte length of a single dynamic `.wasm` binary (default: 1 MiB).
    pub max_dynamic_module_bytes: usize,
    /// Maximum cumulative native W^X code bytes compiled dynamically (default: 16 MiB).
    pub max_dynamic_code_bytes: usize,
    /// Maximum cumulative dynamic instantiation count per domain (default: 4,096).
    pub max_dynamic_instances: usize,
    /// Maximum cumulative dynamic instantiation heap footprint (default: 16 MiB).
    pub max_dynamic_instance_bytes: usize,
}

impl DomainSpec {
    pub fn new(module: Arc<CompiledModule>, entry_export: impl Into<String>) -> Self {
        Self {
            module,
            entry_export: entry_export.into(),
            args: Vec::new(),
            config: InstanceConfig::default(),
            extra_imports: Imports::new(),
            linked_modules: Vec::new(),
            caps: CapTable::new(),
            stack_bytes: DEFAULT_FIBER_STACK_BYTES,
            max_log_message_bytes: DEFAULT_MAX_LOG_MESSAGE_BYTES,
            max_log_total_bytes: DEFAULT_MAX_LOG_TOTAL_BYTES,
            max_log_entries: DEFAULT_MAX_LOG_ENTRIES,
            log_sink: None,
            max_dynamic_modules: DEFAULT_MAX_DYNAMIC_MODULES,
            max_dynamic_module_bytes: DEFAULT_MAX_DYNAMIC_MODULE_BYTES,
            max_dynamic_code_bytes: DEFAULT_MAX_DYNAMIC_CODE_BYTES,
            max_dynamic_instances: DEFAULT_MAX_DYNAMIC_INSTANCES,
            max_dynamic_instance_bytes: DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES,
        }
    }

    /// Appends a same-`Store` library module whose exports are exposed to
    /// subsequent linked libraries and the primary module under
    /// `import_module`.
    pub fn with_linked_module(
        mut self,
        import_module: impl Into<String>,
        module: Arc<CompiledModule>,
    ) -> Self {
        self.linked_modules.push((import_module.into(), module));
        self
    }
}

struct DynamicModuleEntry {
    compiled: Arc<CompiledModule>,
    allocated_slots: Vec<(u32, u32)>,
}

/// Minimum mapped W^X page granularity charged per dynamic module compile
/// (matches Linux x86-64 4 KiB page size and prevents VMA exhaustion via tiny
/// or 0-byte-code modules).
const DYNAMIC_CODE_PAGE_BYTES: usize = 4096;

/// Per-domain bounded dynamic WASM loader state.
///
/// Tracks active compiled module handles, table slots registered for each
/// module, recycled table slots on unload, cumulative instantiation counts and
/// heap footprints, and cumulative native W^X mapped bytes emitted over the
/// domain's lifetime (physical `CodeArena`s stay pinned until domain teardown
/// so in-flight frames or closures can never UAF).
struct DomainDynamicCodeState {
    next_id: u32,
    next_res_id: u32,
    modules: HashMap<u32, DynamicModuleEntry>,
    memories: HashMap<u32, crate::runtime::MemoryHandle>,
    tables: HashMap<u32, crate::runtime::TableHandle>,
    globals: HashMap<u32, crate::runtime::GlobalHandle>,
    free_table_slots: Vec<(u32, u32)>,
    funcref_slot_cache: HashMap<(u32, u32), u32>,
    slot_owner: HashMap<(u32, u32), u32>,
    total_code_bytes: usize,
    total_instances: usize,
    total_instance_bytes: usize,
    max_modules: usize,
    max_module_bytes: usize,
    max_code_bytes: usize,
    max_instances: usize,
    max_instance_bytes: usize,
    compile_count: u64,
    instantiate_count: u64,
    unload_count: u64,
    total_wasm_bytes: u64,
    total_x64_bytes: u64,
    compile_ns: u64,
    instantiate_ns: u64,
    unload_ns: u64,
}

impl DomainDynamicCodeState {
    fn new(
        max_modules: usize,
        max_module_bytes: usize,
        max_code_bytes: usize,
        max_instances: usize,
        max_instance_bytes: usize,
    ) -> Self {
        Self {
            next_id: 1,
            next_res_id: 1,
            modules: HashMap::new(),
            memories: HashMap::new(),
            tables: HashMap::new(),
            globals: HashMap::new(),
            free_table_slots: Vec::new(),
            funcref_slot_cache: HashMap::new(),
            slot_owner: HashMap::new(),
            total_code_bytes: 0,
            total_instances: 0,
            total_instance_bytes: 0,
            max_modules,
            max_module_bytes,
            max_code_bytes,
            max_instances,
            max_instance_bytes,
            compile_count: 0,
            instantiate_count: 0,
            unload_count: 0,
            total_wasm_bytes: 0,
            total_x64_bytes: 0,
            compile_ns: 0,
            instantiate_ns: 0,
            unload_ns: 0,
        }
    }

    fn snapshot_stats(&self, fuel_consumed: u64) -> DomainStats {
        DomainStats {
            fuel_consumed,
            dynamic_compiles: self.compile_count,
            dynamic_instantiates: self.instantiate_count,
            dynamic_unloads: self.unload_count,
            dynamic_wasm_bytes: self.total_wasm_bytes,
            dynamic_x64_bytes: self.total_x64_bytes,
            dynamic_compile_ns: self.compile_ns,
            dynamic_instantiate_ns: self.instantiate_ns,
            dynamic_unload_ns: self.unload_ns,
        }
    }
}

struct LogBuffer {
    entries: Vec<String>,
    entry_count: usize,
    total_bytes: usize,
    max_message_bytes: usize,
    max_total_bytes: usize,
    max_entries: usize,
    sink: Option<LogSink>,
}

impl LogBuffer {
    fn new(
        max_message_bytes: usize,
        max_total_bytes: usize,
        max_entries: usize,
        sink: Option<LogSink>,
    ) -> Self {
        Self {
            entries: Vec::new(),
            entry_count: 0,
            total_bytes: 0,
            max_message_bytes,
            max_total_bytes,
            max_entries,
            sink,
        }
    }
}

struct DomainCompletion {
    outcome: Option<DomainOutcome>,
    ring_waiters: Vec<(DomainId, u64, Arc<IoUringFd>)>,
}

/// Handle returned by [`Kernel::spawn`] to await or cancel a domain.
pub struct DomainHandle {
    id: DomainId,
    slot: Weak<DomainSlot>,
    shared: Weak<KernelShared>,
    completion: Arc<(Mutex<DomainCompletion>, Condvar)>,
}

impl fmt::Debug for DomainHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DomainHandle")
            .field("id", &self.id)
            .finish()
    }
}

impl DomainHandle {
    pub const fn id(&self) -> DomainId {
        self.id
    }

    /// Requests asynchronous cancellation of this domain.
    ///
    /// If the domain is still running, queued, or parked on `sho.ring_enter`, it
    /// wakes and terminates cleanly with [`Trap::Cancelled`], closing all owned
    /// IPC endpoints and dropping any pending kernel-owned transfer buffers.
    pub fn cancel(&self) {
        if let (Some(slot), Some(shared)) = (self.slot.upgrade(), self.shared.upgrade()) {
            slot.cancelled.store(true, Ordering::SeqCst);
            shared.wake_domain(&slot);
        }
    }

    /// Blocks the caller until the domain finishes, traps, or is cancelled.
    pub fn join(self) -> DomainOutcome {
        let (lock, cv) = &*self.completion;
        let mut guard = lock.lock().unwrap();
        while guard.outcome.is_none() {
            guard = cv.wait(guard).unwrap();
        }
        guard.outcome.take().expect("checked present")
    }

    /// Blocks up to `timeout` waiting for the domain to finish.
    ///
    /// Returns `Ok(outcome)` if the domain completes within `timeout`, or
    /// `Err(self)` so the caller can continue waiting or call [`Self::cancel`].
    pub fn join_timeout(self, timeout: Duration) -> Result<DomainOutcome, Self> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Ok(self.join());
        };
        let outcome = {
            let (lock, cv) = &*self.completion;
            let mut guard = lock.lock().unwrap();
            loop {
                if let Some(out) = guard.outcome.take() {
                    break Some(out);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break None;
                }
                let (next_guard, res) = cv.wait_timeout(guard, rem).unwrap();
                guard = next_guard;
                if res.timed_out() && guard.outcome.is_none() {
                    break None;
                }
            }
        };
        match outcome {
            Some(out) => Ok(out),
            None => Err(self),
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent per-domain guest ring state
// ---------------------------------------------------------------------------

enum PendingGuestSqe {
    IpcSend {
        user_data: u64,
        handle: CapHandle,
        channel: Arc<InProcessChannel>,
        payload: Vec<u8>,
    },
    IpcRecv {
        user_data: u64,
        handle: CapHandle,
        channel: Arc<InProcessChannel>,
        ptr: u32,
        cap: u32,
    },
    Timeout {
        user_data: u64,
        deadline: Instant,
        armed_in_kernel: bool,
    },
    AsyncIo {
        user_data: u64,
        io_id: u64,
        owner_worker: usize,
        target_handle: Option<CapHandle>,
        cancelled: Arc<AtomicBool>,
    },
    BlockingIo {
        user_data: u64,
        target_handle: Option<CapHandle>,
        cancelled: Arc<AtomicBool>,
    },
}

impl PendingGuestSqe {
    const fn user_data(&self) -> u64 {
        match self {
            Self::IpcSend { user_data, .. }
            | Self::IpcRecv { user_data, .. }
            | Self::Timeout { user_data, .. }
            | Self::AsyncIo { user_data, .. }
            | Self::BlockingIo { user_data, .. } => *user_data,
        }
    }
}

/// Lock-free RAII guard releasing reserved host I/O buffer bytes back to a
/// domain's `MAX_DOMAIN_INFLIGHT_IO_BYTES` budget on drop.
struct IoBufQuotaGuard {
    inflight_io_bytes: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for IoBufQuotaGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.inflight_io_bytes
                .fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

/// Lock-free RAII guard releasing a domain's blocking-pool task slot on drop.
struct BlockingOpGuard {
    blocking_in_flight: Arc<AtomicUsize>,
}

impl Drop for BlockingOpGuard {
    fn drop(&mut self) {
        self.blocking_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Completed kernel-side async I/O result waiting for guest memory copy inside `ring_enter`.
enum CompletedIo {
    /// Ready CQE requiring no guest memory writes.
    Cqe(GuestCqe),
    /// Copy `data` into guest linear memory at `dst_ptr`, then emit `GuestCqe { status, aux }`.
    CopyBytes {
        user_data: u64,
        dst_ptr: u32,
        data: Vec<u8>,
        status: i32,
        aux: u32,
        _buf_guard: Option<IoBufQuotaGuard>,
    },
    /// Copy two buffers (`first` -> `first_ptr`, `second` -> `second_ptr`), then emit `GuestCqe`.
    CopyTwo {
        user_data: u64,
        first_ptr: u32,
        first: Vec<u8>,
        second_ptr: u32,
        second: Vec<u8>,
        status: i32,
        aux: u32,
        _buf_guard: Option<IoBufQuotaGuard>,
    },
}

#[derive(Default)]
struct DomainRingState {
    pending: Vec<PendingGuestSqe>,
    ready_cqes: VecDeque<GuestCqe>,
    completed_io: VecDeque<CompletedIo>,
    inflight_io_bytes: Arc<AtomicUsize>,
    blocking_in_flight: Arc<AtomicUsize>,
}

impl DomainRingState {
    fn reserve_io_buf(&self, bytes: usize) -> Option<IoBufQuotaGuard> {
        if bytes == 0 {
            return Some(IoBufQuotaGuard {
                inflight_io_bytes: Arc::clone(&self.inflight_io_bytes),
                bytes: 0,
            });
        }
        let mut cur = self.inflight_io_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > MAX_DOMAIN_INFLIGHT_IO_BYTES {
                return None;
            }
            match self.inflight_io_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(IoBufQuotaGuard {
                        inflight_io_bytes: Arc::clone(&self.inflight_io_bytes),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn reserve_blocking_op(&self) -> Option<BlockingOpGuard> {
        let mut cur = self.blocking_in_flight.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_DOMAIN_BLOCKING_OPS {
                return None;
            }
            match self.blocking_in_flight.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(BlockingOpGuard {
                        blocking_in_flight: Arc::clone(&self.blocking_in_flight),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
    fn clear_all(&mut self, dom_id: DomainId, shared: &KernelShared) {
        for op in self.pending.drain(..) {
            match op {
                PendingGuestSqe::IpcSend { channel, .. }
                | PendingGuestSqe::IpcRecv { channel, .. } => {
                    channel.remove_waiter(dom_id);
                }
                PendingGuestSqe::Timeout { .. } => {}
                PendingGuestSqe::AsyncIo {
                    io_id,
                    owner_worker,
                    cancelled,
                    ..
                } => {
                    cancelled.store(true, Ordering::SeqCst);
                    shared.request_io_cancel(owner_worker, io_id);
                }
                PendingGuestSqe::BlockingIo { cancelled, .. } => {
                    cancelled.store(true, Ordering::SeqCst);
                }
            }
        }
        self.ready_cqes.clear();
        self.completed_io.clear();
    }
}

/// Kernel-pinned buffers, descriptors, and `Arc<TrackedFd>` references kept alive
/// inside a worker thread's `in_flight` map until the Linux `io_uring` CQE is reaped.
enum IoOpResources {
    OpenAt2 {
        _dir_fd: Arc<TrackedFd>,
        _path: CString,
        _how: Box<OpenHow>,
        child_rights: Rights,
        is_dir: bool,
    },
    Read {
        _fd: Arc<TrackedFd>,
        buf: Box<[u8]>,
        dst_ptr: u32,
    },
    Write {
        _fd: Arc<TrackedFd>,
        _buf: Box<[u8]>,
    },
    Statx {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _path: CString,
        statx: Box<libc::statx>,
        dst_ptr: u32,
    },
    MkdirAt {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _leaf: CString,
    },
    RenameAt {
        _old_base: Arc<TrackedFd>,
        _old_parent: Option<OwnedFd>,
        _old_leaf: CString,
        _new_base: Arc<TrackedFd>,
        _new_parent: Option<OwnedFd>,
        _new_leaf: CString,
    },
    UnlinkAt {
        _base_fd: Arc<TrackedFd>,
        _parent_fd: Option<OwnedFd>,
        _leaf: CString,
    },
    Fsync {
        _fd: Arc<TrackedFd>,
    },
    Close {
        raw_fd: RawFd,
        _fd_guard: FdQuotaGuard,
    },
    Socket {
        domain: i32,
        sock_type: i32,
        rights: Rights,
    },
    Accept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
        addr: Box<libc::sockaddr_storage>,
        addr_len: Box<libc::socklen_t>,
        dst_addr_ptr: u32,
        dst_addr_cap: u32,
    },
    MultishotAccept {
        _fd: Arc<TrackedFd>,
        domain: i32,
        sock_type: i32,
    },
    Connect {
        _fd: Arc<TrackedFd>,
        _unix_parent: Option<OwnedFd>,
        _addr: Box<libc::sockaddr_storage>,
    },
    Send {
        _fd: Arc<TrackedFd>,
        _buf: Box<[u8]>,
    },
    Recv {
        _fd: Arc<TrackedFd>,
        buf: Box<[u8]>,
        dst_ptr: u32,
    },
    SendMsg {
        _fd: Arc<TrackedFd>,
        _unix_parent: Option<OwnedFd>,
        _addr: Box<libc::sockaddr_storage>,
        _buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        _msg: Box<libc::msghdr>,
    },
    RecvMsg {
        _fd: Arc<TrackedFd>,
        addr: Box<libc::sockaddr_storage>,
        buf: Box<[u8]>,
        _iov: Box<libc::iovec>,
        msg: Box<libc::msghdr>,
        dst_addr_ptr: u32,
        dst_addr_cap: u32,
        dst_data_ptr: u32,
    },
    Shutdown {
        _fd: Arc<TrackedFd>,
    },
    ProcWait {
        pidfd: Arc<TrackedFd>,
        reaped: Arc<AtomicBool>,
    },
}

struct InFlightIo {
    domain_slot: Weak<DomainSlot>,
    ring_state: Arc<Mutex<DomainRingState>>,
    caps: Arc<Mutex<CapTable>>,
    user_data: u64,
    cancelled: Arc<AtomicBool>,
    buf_guard: Option<IoBufQuotaGuard>,
    resources: IoOpResources,
}

/// Worker-thread-exclusive `io_uring` submission and completion context.
///
/// Always lives on the owning worker OS thread stack inside `worker_loop`,
/// upholding `IORING_SETUP_SINGLE_ISSUER`.
struct WorkerIoCtx {
    worker_id: usize,
    ring: IoUring,
    in_flight: HashMap<u64, InFlightIo>,
}

impl WorkerIoCtx {
    fn new(worker_id: usize, ring: IoUring) -> Self {
        Self {
            worker_id,
            ring,
            in_flight: HashMap::new(),
        }
    }

    fn drain_pending_cancels(&mut self, shared: &KernelShared) {
        let cancels: Vec<u64> = {
            let mut q = shared.workers[self.worker_id]
                .pending_cancels
                .lock()
                .unwrap();
            if q.is_empty() {
                return;
            }
            std::mem::take(&mut *q)
        };
        let mut pushed = false;
        for io_id in cancels {
            if self.in_flight.contains_key(&io_id) {
                if self
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = self.ring.submit();
                    let _ = self.ring.push_async_cancel(io_id, WORKER_CANCEL_TAG);
                }
                pushed = true;
            }
        }
        if pushed {
            let _ = self.ring.submit();
        }
    }

    fn submit_and_poll(&mut self, shared: &KernelShared) {
        let _ = self.ring.submit();
        let _ = self.ring.flush_deferred();
        self.drain_cqes(shared);
    }

    fn drain_cqes(&mut self, shared: &KernelShared) {
        let mut cqes = Vec::new();
        self.ring.drain_cqes(|cqe| cqes.push(cqe));
        for cqe in cqes {
            self.handle_cqe(shared, cqe);
        }
    }

    fn handle_cqe(&mut self, shared: &KernelShared, cqe: IoUringCqe) {
        if (cqe.user_data & WORKER_IO_TAG_MASK) != WORKER_IO_TAG_BASE {
            return;
        }
        let io_id = cqe.user_data;
        let more = (cqe.flags & IORING_CQE_F_MORE) != 0;

        // Multishot accept with `IORING_CQE_F_MORE` keeps the entry in `in_flight`
        // and keeps the pending SQE armed in `ring_state.pending`.
        if more {
            let Some(entry) = self.in_flight.get(&io_id) else {
                return;
            };
            if entry.cancelled.load(Ordering::SeqCst) {
                if cqe.res >= 0 {
                    // SAFETY: Kernel returned a fresh accepted fd; drop cleanly on cancel.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                return;
            }
            let IoOpResources::MultishotAccept {
                domain, sock_type, ..
            } = entry.resources
            else {
                return;
            };
            let (saturated, should_wake) = {
                let mut rs = entry.ring_state.lock().unwrap();
                if entry.cancelled.load(Ordering::SeqCst) {
                    if cqe.res >= 0 {
                        // SAFETY: Drop accepted fd cleanly if cancelled concurrently.
                        let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    }
                    return;
                }
                if rs.completed_io.len().saturating_add(rs.ready_cqes.len()) >= MAX_READY_GUEST_CQES
                {
                    entry.cancelled.store(true, Ordering::SeqCst);
                    if let Some(pos) = rs.pending.iter().position(
                        |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                    ) {
                        rs.pending.remove(pos);
                    }
                    // Deliver a terminal RING_ELIMIT CQE so the guest always observes
                    // that the multishot listener terminated instead of hanging silently.
                    rs.completed_io.push_back(CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_ELIMIT,
                        aux: 0,
                    }));
                    (true, true)
                } else {
                    (false, false)
                }
            };
            if saturated {
                if cqe.res >= 0 {
                    // SAFETY: Drop accepted fd cleanly on queue saturation.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                if self
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = self.ring.submit();
                    let _ = self.ring.push_async_cancel(io_id, WORKER_CANCEL_TAG);
                }
                let _ = self.ring.submit();
                if should_wake && let Some(slot) = entry.domain_slot.upgrade() {
                    shared.wake_domain(&slot);
                }
                return;
            }
            let (completed, created_handle, terminate_multishot) = if cqe.res < 0 {
                (
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res)),
                    None,
                    true,
                )
            } else {
                // SAFETY: `IORING_OP_ACCEPT` returned a fresh valid client fd.
                let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                let client_rights = Rights::NET_SEND
                    .union(Rights::NET_RECV)
                    .union(Rights::NET_CTL);
                match entry.caps.lock().unwrap().insert_socket_fd(
                    owned,
                    domain,
                    sock_type,
                    client_rights,
                ) {
                    Ok(h) => (
                        CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: RING_MORE,
                            aux: h.raw(),
                        }),
                        Some(h),
                        false,
                    ),
                    Err(e) => (
                        // Terminate the multishot accept on fd-limit error so every
                        // negative CQE status on `OP_NET_ACCEPT` is strictly terminal.
                        CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                        None,
                        true,
                    ),
                }
            };
            let raced_cancel = {
                let mut rs = entry.ring_state.lock().unwrap();
                if entry.cancelled.load(Ordering::SeqCst) {
                    true
                } else {
                    if terminate_multishot {
                        entry.cancelled.store(true, Ordering::SeqCst);
                        if let Some(pos) = rs.pending.iter().position(
                            |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                        ) {
                            rs.pending.remove(pos);
                        }
                    }
                    rs.completed_io.push_back(completed);
                    false
                }
            };
            if raced_cancel {
                if let Some(h) = created_handle {
                    let _ = entry.caps.lock().unwrap().revoke(h);
                }
                return;
            }
            if terminate_multishot {
                if self
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = self.ring.submit();
                    let _ = self.ring.push_async_cancel(io_id, WORKER_CANCEL_TAG);
                }
                let _ = self.ring.submit();
            }
            if let Some(slot) = entry.domain_slot.upgrade() {
                shared.wake_domain(&slot);
            }
            return;
        }

        let Some(entry) = self.in_flight.remove(&io_id) else {
            return;
        };
        if entry.cancelled.load(Ordering::SeqCst) {
            // Drop any newly-created fd cleanly if OPENAT2/SOCKET/ACCEPT raced with cancellation,
            // and reclaim raw_fd if IORING_OP_CLOSE was cancelled before closing it.
            match entry.resources {
                IoOpResources::OpenAt2 { .. }
                | IoOpResources::Socket { .. }
                | IoOpResources::Accept { .. }
                | IoOpResources::MultishotAccept { .. }
                    if cqe.res >= 0 =>
                {
                    // SAFETY: Kernel returned a fresh valid fd; close it immediately.
                    let _ = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                }
                IoOpResources::Close { raw_fd, .. } if cqe.res == -libc::ECANCELED => {
                    // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                    let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                }
                _ => {}
            }
            return;
        }
        let mut created_handle: Option<CapHandle> = None;
        let completed = match entry.resources {
            IoOpResources::OpenAt2 {
                child_rights,
                is_dir,
                ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: `IORING_OP_OPENAT2` succeeded and returned a fresh fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let mut table = entry.caps.lock().unwrap();
                    let res = if is_dir {
                        table.insert_dir_fd(owned, child_rights)
                    } else {
                        table.insert_file_fd(owned, child_rights)
                    };
                    match res {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::Read { buf, dst_ptr, .. } | IoOpResources::Recv { buf, dst_ptr, .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let n = cqe.res as usize;
                    let data = buf[..n].to_vec();
                    CompletedIo::CopyBytes {
                        user_data: entry.user_data,
                        dst_ptr,
                        data,
                        status: cqe.res,
                        aux: cqe.res as u32,
                        _buf_guard: entry.buf_guard,
                    }
                }
            }
            IoOpResources::Write { .. }
            | IoOpResources::Send { .. }
            | IoOpResources::SendMsg { .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: cqe.res,
                        aux: cqe.res as u32,
                    })
                }
            }
            IoOpResources::Statx { statx, dst_ptr, .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let encoded = encode_statx_record(&statx);
                    CompletedIo::CopyBytes {
                        user_data: entry.user_data,
                        dst_ptr,
                        data: encoded.to_vec(),
                        status: RING_OK,
                        aux: FS_STAT_RECORD_SIZE as u32,
                        _buf_guard: None,
                    }
                }
            }
            IoOpResources::Socket {
                domain,
                sock_type,
                rights,
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: `IORING_OP_SOCKET` succeeded and returned a fresh socket fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    match entry
                        .caps
                        .lock()
                        .unwrap()
                        .insert_socket_fd(owned, domain, sock_type, rights)
                    {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::Accept {
                domain,
                sock_type,
                addr,
                addr_len,
                dst_addr_ptr,
                dst_addr_cap,
                ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: `IORING_OP_ACCEPT` returned a fresh valid client fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let client_rights = Rights::NET_SEND
                        .union(Rights::NET_RECV)
                        .union(Rights::NET_CTL);
                    match entry.caps.lock().unwrap().insert_socket_fd(
                        owned,
                        domain,
                        sock_type,
                        client_rights,
                    ) {
                        Ok(h) => {
                            created_handle = Some(h);
                            if dst_addr_cap > 0 {
                                let mut wire = encode_sockaddr_wire(&addr, *addr_len);
                                wire.truncate(dst_addr_cap as usize);
                                CompletedIo::CopyBytes {
                                    user_data: entry.user_data,
                                    dst_ptr: dst_addr_ptr,
                                    data: wire,
                                    status: RING_OK,
                                    aux: h.raw(),
                                    _buf_guard: None,
                                }
                            } else {
                                CompletedIo::Cqe(GuestCqe {
                                    user_data: entry.user_data,
                                    status: RING_OK,
                                    aux: h.raw(),
                                })
                            }
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::MultishotAccept {
                domain, sock_type, ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    // SAFETY: Final CQE of multishot accept returned a valid client fd.
                    let owned = unsafe { OwnedFd::from_raw_fd(cqe.res) };
                    let client_rights = Rights::NET_SEND
                        .union(Rights::NET_RECV)
                        .union(Rights::NET_CTL);
                    match entry.caps.lock().unwrap().insert_socket_fd(
                        owned,
                        domain,
                        sock_type,
                        client_rights,
                    ) {
                        Ok(h) => {
                            created_handle = Some(h);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: h.raw(),
                            })
                        }
                        Err(e) => CompletedIo::Cqe(GuestCqe {
                            user_data: entry.user_data,
                            status: cap_err_to_status(e),
                            aux: 0,
                        }),
                    }
                }
            }
            IoOpResources::RecvMsg {
                addr,
                buf,
                msg,
                dst_addr_ptr,
                dst_addr_cap,
                dst_data_ptr,
                ..
            } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    let n = cqe.res as usize;
                    let data = buf[..n].to_vec();
                    let mut wire = encode_sockaddr_wire(&addr, msg.msg_namelen);
                    wire.truncate(dst_addr_cap as usize);
                    let wire_len = wire.len() as u32;
                    CompletedIo::CopyTwo {
                        user_data: entry.user_data,
                        first_ptr: dst_addr_ptr,
                        first: wire,
                        second_ptr: dst_data_ptr,
                        second: data,
                        status: cqe.res,
                        aux: wire_len,
                        _buf_guard: entry.buf_guard,
                    }
                }
            }
            IoOpResources::ProcWait { pidfd, reaped } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    match reap_pidfd_nonblocking(pidfd.as_raw_fd()) {
                        Ok(Some(wait_status)) => {
                            reaped.store(true, Ordering::SeqCst);
                            CompletedIo::Cqe(GuestCqe {
                                user_data: entry.user_data,
                                status: RING_OK,
                                aux: wait_status as u32,
                            })
                        }
                        Ok(None) => {
                            CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, libc::EAGAIN))
                        }
                        Err(errno) => CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, errno)),
                    }
                }
            }
            IoOpResources::Close { raw_fd, .. } => {
                if cqe.res == -libc::ECANCELED {
                    // SAFETY: Kernel cancelled `IORING_OP_CLOSE` without closing `raw_fd`.
                    let _ = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, libc::ECANCELED))
                } else if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_OK,
                        aux: 0,
                    })
                }
            }
            IoOpResources::MkdirAt { .. }
            | IoOpResources::RenameAt { .. }
            | IoOpResources::UnlinkAt { .. }
            | IoOpResources::Fsync { .. }
            | IoOpResources::Connect { .. }
            | IoOpResources::Shutdown { .. } => {
                if cqe.res < 0 {
                    CompletedIo::Cqe(os_errno_to_cqe(entry.user_data, -cqe.res))
                } else {
                    CompletedIo::Cqe(GuestCqe {
                        user_data: entry.user_data,
                        status: RING_OK,
                        aux: 0,
                    })
                }
            }
        };

        let raced_cancel = {
            let mut rs = entry.ring_state.lock().unwrap();
            if entry.cancelled.load(Ordering::SeqCst) {
                true
            } else {
                if let Some(pos) = rs.pending.iter().position(
                    |p| matches!(p, PendingGuestSqe::AsyncIo { io_id: id, .. } if *id == io_id),
                ) {
                    rs.pending.remove(pos);
                }
                rs.completed_io.push_back(completed);
                false
            }
        };
        if raced_cancel {
            if let Some(h) = created_handle {
                let _ = entry.caps.lock().unwrap().revoke(h);
            }
            return;
        }
        if let Some(slot) = entry.domain_slot.upgrade() {
            shared.wake_domain(&slot);
        }
    }

    fn drain_all_on_shutdown(&mut self, shared: &KernelShared) {
        if self.in_flight.is_empty() {
            return;
        }
        if self.ring.push_async_cancel_all(WORKER_CANCEL_TAG).is_err() {
            let _ = self.ring.submit();
            let _ = self.ring.flush_deferred();
            self.drain_cqes(shared);
            let _ = self.ring.push_async_cancel_all(WORKER_CANCEL_TAG);
        }
        let _ = self.ring.submit();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.in_flight.is_empty() && Instant::now() < deadline {
            let _ = self.ring.flush_deferred();
            self.drain_cqes(shared);
            if self.in_flight.is_empty() {
                break;
            }
            let ts = KernelTimespec::from_duration(Duration::from_millis(5));
            // SAFETY: `ts` stays alive through `submit_and_wait(1)` and is discarded on error.
            if unsafe {
                self.ring
                    .push_timeout(&raw const ts, 1, 0, WORKER_TIMER_TAG_BASE)
            }
            .is_ok()
                && self.ring.submit_and_wait(1).is_err()
            {
                self.ring.discard_unsubmitted();
            }
            self.drain_cqes(shared);
        }
        if !self.in_flight.is_empty() {
            std::mem::forget(std::mem::take(&mut self.in_flight));
        }
    }
}

/// Bounded lazy helper threadpool strictly for non-`io_uring` blocking Linux
/// libc/NSS syscalls (`getdents64`, `getaddrinfo`). Spawns zero threads until
/// the first blocking task is submitted.
const MAX_BLOCKING_TASKS: usize = 256;

struct BlockingPoolState {
    queue: VecDeque<Box<dyn FnOnce() + Send>>,
    shutdown: bool,
}

struct BlockingPool {
    state: Arc<(Mutex<BlockingPoolState>, Condvar)>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

#[derive(Clone, Copy)]
enum BlockingPoolKind {
    Fs,
    Dns,
}

impl BlockingPool {
    fn new(name_prefix: &'static str, max_threads: usize) -> Self {
        let count = max_threads.clamp(1, 4);
        let state = Arc::new((
            Mutex::new(BlockingPoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(count);
        for i in 0..count {
            let st = Arc::clone(&state);
            let h = thread::Builder::new()
                .name(format!("{name_prefix}-{i}"))
                .spawn(move || {
                    loop {
                        let task = {
                            let (lock, cv) = &*st;
                            let mut guard = lock.lock().unwrap();
                            loop {
                                if let Some(t) = guard.queue.pop_front() {
                                    break Some(t);
                                }
                                if guard.shutdown {
                                    break None;
                                }
                                guard = cv.wait(guard).unwrap();
                            }
                        };
                        match task {
                            Some(t) => t(),
                            None => return,
                        }
                    }
                })
                .expect("spawn blocking io helper thread");
            threads.push(h);
        }
        Self {
            state,
            threads: Mutex::new(threads),
        }
    }

    fn submit(&self, task: Box<dyn FnOnce() + Send>) -> Result<(), ()> {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap();
        if guard.shutdown || guard.queue.len() >= MAX_BLOCKING_TASKS {
            return Err(());
        }
        guard.queue.push_back(task);
        cv.notify_one();
        Ok(())
    }

    fn shutdown(&self, detach: bool) {
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock.lock().unwrap();
            guard.shutdown = true;
            guard.queue.clear();
            cv.notify_all();
        }
        let handles = std::mem::take(&mut *self.threads.lock().unwrap());
        if !detach {
            for h in handles {
                let _ = h.join();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduler & worker `io_uring` engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchedState {
    Runnable,
    Running,
    Blocking,
    NotifiedWhileBlocking,
    Parked,
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YieldReason {
    None,
    Preempt,
    Blocked,
    Finished,
}

struct DomainExec {
    entry_export: String,
    args: Vec<Val>,
    instance: Box<Instance>,
    trap_frame_ptr: *mut TrapFrame,
    stack: FiberStack,
    saved_rsp: usize,
    worker_sched_rsp: usize,
    started: bool,
    yield_reason: YieldReason,
    yields: u64,
    outcome: Option<Result<Vec<Val>, Trap>>,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<LogBuffer>>,
    ring_state: Arc<Mutex<DomainRingState>>,
    dynamic_code: Arc<Mutex<DomainDynamicCodeState>>,
    _cancelled: Arc<AtomicBool>,
}

/// RAII raw-pointer owner for a heap-allocated [`DomainExec`].
struct RawDomainExec(NonNull<DomainExec>);

// SAFETY: Exclusively owns its `DomainExec` allocation and is transferred
// between worker threads only while the fiber is suspended.
unsafe impl Send for RawDomainExec {}

impl RawDomainExec {
    fn new(exec: DomainExec) -> Self {
        let ptr = Box::into_raw(Box::new(exec));
        // SAFETY: `Box::into_raw` is always non-null.
        Self(unsafe { NonNull::new_unchecked(ptr) })
    }

    #[inline]
    fn as_ptr(&self) -> *mut DomainExec {
        self.0.as_ptr()
    }

    /// Reclaims the owned `Box<DomainExec>` once the fiber has never started or
    /// has completely finished (zero suspended references remain).
    ///
    /// # Safety
    /// Caller guarantees no fiber frame or TLS pointer holds any reference into
    /// this `DomainExec`.
    unsafe fn into_box(self) -> Box<DomainExec> {
        let ptr = self.0.as_ptr();
        std::mem::forget(self);
        // SAFETY: Allocated via `Box::into_raw`; exclusive ownership guaranteed.
        unsafe { Box::from_raw(ptr) }
    }
}

impl Drop for RawDomainExec {
    fn drop(&mut self) {
        // SAFETY: Allocated via `Box::into_raw`; dropped only during teardown
        // after no suspended fiber references remain.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) };
    }
}

struct DomainSlot {
    id: DomainId,
    home_worker: usize,
    cancelled: Arc<AtomicBool>,
    state: Mutex<SchedState>,
    exec: Mutex<Option<RawDomainExec>>,
    completion: Arc<(Mutex<DomainCompletion>, Condvar)>,
}

struct TimerEntry {
    deadline: Instant,
    seq: u64,
    slot: Weak<DomainSlot>,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.seq == other.seq
    }
}
impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.deadline
            .cmp(&other.deadline)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

struct WorkerQueue {
    local: Mutex<VecDeque<Arc<DomainSlot>>>,
    /// Pending `io_id`s to cancel on this worker's single-issuer `IoUring`.
    pending_cancels: Mutex<Vec<u64>>,
    /// `0 = running`, `1 = armed to sleep in io_uring_enter`.
    sleeping: AtomicU32,
    /// Worker's `io_uring` fd published on thread startup; kept alive until `KernelShared` drops.
    ring_fd: OnceLock<Arc<IoUringFd>>,
}

struct KernelShared {
    workers: Vec<WorkerQueue>,
    live_domains: Mutex<HashMap<DomainId, Arc<DomainSlot>>>,
    timers: Mutex<BinaryHeap<Reverse<TimerEntry>>>,
    next_timer_seq: AtomicU64,
    next_io_id: AtomicU64,
    fs_blocking_pool: OnceLock<BlockingPool>,
    dns_blocking_pool: OnceLock<BlockingPool>,
    shutdown: AtomicBool,
    next_domain_id: AtomicU64,
}

impl KernelShared {
    fn alloc_io_id(&self) -> u64 {
        let seq = self.next_io_id.fetch_add(1, Ordering::Relaxed);
        WORKER_IO_TAG_BASE | (seq & ((1u64 << 61) - 1))
    }

    fn request_io_cancel(&self, owner_worker: usize, io_id: u64) {
        if let Some(w) = self.workers.get(owner_worker) {
            w.pending_cancels.lock().unwrap().push(io_id);
            self.wake_worker(owner_worker);
        }
    }

    fn blocking_pool(&self, kind: BlockingPoolKind) -> &BlockingPool {
        match kind {
            BlockingPoolKind::Fs => self
                .fs_blocking_pool
                .get_or_init(|| BlockingPool::new("sho-fs-helper", self.workers.len())),
            BlockingPoolKind::Dns => self
                .dns_blocking_pool
                .get_or_init(|| BlockingPool::new("sho-dns-helper", self.workers.len())),
        }
    }

    fn wake_worker(&self, idx: usize) {
        if let Some(fd) = self.workers[idx].ring_fd.get() {
            send_msg_ring_wakeup(fd.as_raw_fd(), 0, WORKER_WAKE_TAG);
        }
    }

    fn wake_any_sleeping_worker(&self, preferred: usize) {
        std::sync::atomic::fence(Ordering::SeqCst);
        let n = self.workers.len();
        for offset in 0..n {
            let idx = (preferred + offset) % n;
            if self.workers[idx].sleeping.swap(0, Ordering::SeqCst) == 1 {
                self.wake_worker(idx);
                return;
            }
        }
    }

    fn wake_all_workers(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        for idx in 0..self.workers.len() {
            self.workers[idx].sleeping.store(0, Ordering::SeqCst);
            self.wake_worker(idx);
        }
    }

    fn enqueue(&self, slot: Arc<DomainSlot>) {
        let home = slot.home_worker % self.workers.len();
        self.workers[home].local.lock().unwrap().push_back(slot);
        self.wake_any_sleeping_worker(home);
    }

    /// Re-enqueues a domain onto the currently awake `current_worker` after a
    /// fuel preemption or immediate self-wakeup. Only wakes an idle sibling
    /// worker when another runnable domain is also queued alongside `slot`.
    fn enqueue_preempted(&self, current_worker: usize, slot: Arc<DomainSlot>) {
        let idx = current_worker % self.workers.len();
        let queued = {
            let mut q = self.workers[idx].local.lock().unwrap();
            q.push_back(slot);
            q.len()
        };
        if queued > 1 {
            self.wake_any_sleeping_worker(idx);
        }
    }

    fn arm_timer(&self, deadline: Instant, slot: &Arc<DomainSlot>) {
        let seq = self.next_timer_seq.fetch_add(1, Ordering::Relaxed);
        let became_earliest = {
            let mut heap = self.timers.lock().unwrap();
            let prev_earliest = heap.peek().map(|r| r.0.deadline);
            heap.push(Reverse(TimerEntry {
                deadline,
                seq,
                slot: Arc::downgrade(slot),
            }));
            prev_earliest.is_none_or(|d| deadline < d)
        };
        if became_earliest {
            self.wake_any_sleeping_worker(slot.home_worker % self.workers.len());
        }
    }

    fn fire_expired_timers(&self, now: Instant) -> Option<Duration> {
        let mut to_wake = Vec::new();
        let next_dur = {
            let mut heap = self.timers.lock().unwrap();
            loop {
                let Some(top) = heap.peek() else {
                    break None;
                };
                if top.0.deadline <= now {
                    let entry = heap.pop().expect("checked peek").0;
                    if let Some(slot) = entry.slot.upgrade() {
                        to_wake.push(slot);
                    }
                } else if top.0.slot.strong_count() == 0 {
                    let _ = heap.pop();
                } else {
                    break Some(top.0.deadline.saturating_duration_since(now));
                }
            }
        };
        for slot in to_wake {
            self.wake_domain(&slot);
        }
        next_dur
    }

    fn wake_domain(&self, slot: &Arc<DomainSlot>) {
        let should_enqueue = {
            let mut st = slot.state.lock().unwrap();
            match *st {
                SchedState::Blocking => {
                    *st = SchedState::NotifiedWhileBlocking;
                    false
                }
                SchedState::Parked => {
                    *st = SchedState::Runnable;
                    true
                }
                SchedState::Runnable
                | SchedState::Running
                | SchedState::NotifiedWhileBlocking
                | SchedState::Finished => false,
            }
        };
        if should_enqueue {
            self.enqueue(Arc::clone(slot));
        }
    }

    fn pop_or_steal(&self, worker_id: usize) -> Option<Arc<DomainSlot>> {
        if let Some(d) = self.workers[worker_id].local.lock().unwrap().pop_front() {
            return Some(d);
        }
        let n = self.workers.len();
        for offset in 1..n {
            let victim = (worker_id + offset) % n;
            if let Ok(mut q) = self.workers[victim].local.try_lock()
                && let Some(d) = q.pop_back()
            {
                return Some(d);
            }
        }
        None
    }

    fn has_any_runnable(&self) -> bool {
        self.workers
            .iter()
            .any(|w| !w.local.lock().unwrap().is_empty())
    }

    fn has_live_domains(&self) -> bool {
        !self.live_domains.lock().unwrap().is_empty()
    }
}

struct ActiveFiberCtx {
    exec_ptr: *mut DomainExec,
    slot: Arc<DomainSlot>,
    shared: Arc<KernelShared>,
    worker_io: *mut WorkerIoCtx,
}

thread_local! {
    static ACTIVE_FIBER: std::cell::RefCell<Option<ActiveFiberCtx>> = const { std::cell::RefCell::new(None) };
}

struct ActiveFiberGuard {
    prev: Option<ActiveFiberCtx>,
}

impl ActiveFiberGuard {
    #[inline(never)]
    fn activate(ctx: ActiveFiberCtx) -> Self {
        let prev = ACTIVE_FIBER.with(|cell| cell.borrow_mut().replace(ctx));
        Self { prev }
    }
}

impl Drop for ActiveFiberGuard {
    #[inline(never)]
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_FIBER.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

#[inline(never)]
fn current_fiber_yield(reason: YieldReason) -> bool {
    let maybe_ptrs = ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        let exec_ptr = ctx.exec_ptr;
        // SAFETY: Touch ONLY scheduler-owned fields via raw field pointers.
        unsafe {
            (*exec_ptr).yield_reason = reason;
            (*exec_ptr).yields += 1;
            Some((&raw mut (*exec_ptr).saved_rsp, (*exec_ptr).worker_sched_rsp))
        }
    });
    let Some((save_rsp_ptr, sched_rsp)) = maybe_ptrs else {
        return false;
    };
    // SAFETY: Switching back to the owning worker's scheduler stack.
    unsafe { fiber_switch(save_rsp_ptr, sched_rsp) };
    true
}

unsafe extern "C" fn kernel_fuel_yield_hook(_ctx: *mut VmCtx) {
    let _ = current_fiber_yield(YieldReason::Preempt);
}

#[inline(never)]
unsafe fn run_fiber_body(exec_ptr: *mut DomainExec) {
    // SAFETY: Fiber exclusively owns `entry_export`, `args`, `instance`, `outcome`.
    let (export, args, instance) = unsafe {
        let export = std::mem::take(&mut (*exec_ptr).entry_export);
        let args = std::mem::take(&mut (*exec_ptr).args);
        let instance = &mut (*exec_ptr).instance;
        (export, args, instance)
    };
    let res = match instance.run_start() {
        Ok(()) => match instance.call(&export, &args) {
            Ok(vals) => Ok(vals),
            Err(LinkError::Trap(t)) => Err(t),
            Err(other) => Err(Trap::HostError(other.to_string())),
        },
        Err(t) => Err(t),
    };
    // SAFETY: Fiber exclusively owns `outcome` until `fiber_switch` signals `Finished`.
    unsafe { (*exec_ptr).outcome = Some(res) };
}

extern "C" fn fiber_entry(arg: *mut u8) -> ! {
    let exec_ptr = arg.cast::<DomainExec>();
    // SAFETY: `exec_ptr` points to the heap-pinned `RawDomainExec` owned exclusively while running.
    unsafe { run_fiber_body(exec_ptr) };
    // SAFETY: Switch back to the scheduler worker for teardown; never resumed.
    unsafe {
        (*exec_ptr).yield_reason = YieldReason::Finished;
        fiber_switch(&raw mut (*exec_ptr).saved_rsp, (*exec_ptr).worker_sched_rsp);
    }
    unreachable!("completed fiber resumed");
}

/// Multi-domain preemptive per-core SMP WebAssembly microkernel backed by Linux
/// 6.1+ `io_uring`.
pub struct Kernel {
    shared: Arc<KernelShared>,
    threads: Vec<JoinHandle<()>>,
}

impl Kernel {
    /// Starts a kernel with `num_workers` per-core SMP worker threads.
    pub fn new(num_workers: usize) -> Self {
        install_signal_handler().expect("install SIGSEGV trap handler");
        let count = num_workers.max(1);
        let workers = (0..count)
            .map(|_| WorkerQueue {
                local: Mutex::new(VecDeque::new()),
                pending_cancels: Mutex::new(Vec::new()),
                sleeping: AtomicU32::new(0),
                ring_fd: OnceLock::new(),
            })
            .collect();
        let shared = Arc::new(KernelShared {
            workers,
            live_domains: Mutex::new(HashMap::new()),
            timers: Mutex::new(BinaryHeap::new()),
            next_timer_seq: AtomicU64::new(1),
            next_io_id: AtomicU64::new(1),
            fs_blocking_pool: OnceLock::new(),
            dns_blocking_pool: OnceLock::new(),
            shutdown: AtomicBool::new(false),
            next_domain_id: AtomicU64::new(1),
        });

        let ready = Arc::new(Barrier::new(count + 1));
        let mut threads = Vec::with_capacity(count);
        for worker_id in 0..count {
            let shared_clone = Arc::clone(&shared);
            let ready_clone = Arc::clone(&ready);
            let handle = thread::Builder::new()
                .name(format!("sho-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, shared_clone, ready_clone))
                .expect("spawn kernel worker thread");
            threads.push(handle);
        }
        // Wait until every worker thread has initialized its `io_uring` fd.
        ready.wait();

        Self { shared, threads }
    }

    /// Creates a kernel sized to the host's available CPU parallelism.
    pub fn with_host_cpus() -> Self {
        let cpus = thread::available_parallelism().map_or(1, usize::from);
        Self::new(cpus)
    }

    /// Creates a connected bounded IPC `(sender, receiver)` endpoint pair.
    pub fn create_channel(
        &self,
        max_messages: usize,
        max_bytes: usize,
    ) -> (ChannelEndpoint, ChannelEndpoint) {
        ChannelEndpoint::pair(max_messages, max_bytes)
    }

    /// Spawns a new isolated WASM domain on the SMP scheduler.
    pub fn spawn(&self, spec: DomainSpec) -> Result<DomainHandle, LinkError> {
        let id = DomainId(self.shared.next_domain_id.fetch_add(1, Ordering::Relaxed));
        let home_worker = (id.0 as usize) % self.shared.workers.len();

        let caps = Arc::new(Mutex::new(spec.caps));
        let logs = Arc::new(Mutex::new(LogBuffer::new(
            spec.max_log_message_bytes,
            spec.max_log_total_bytes,
            spec.max_log_entries,
            spec.log_sink,
        )));
        let ring_state = Arc::new(Mutex::new(DomainRingState::default()));
        let dynamic_code = Arc::new(Mutex::new(DomainDynamicCodeState::new(
            spec.max_dynamic_modules,
            spec.max_dynamic_module_bytes,
            spec.max_dynamic_code_bytes,
            spec.max_dynamic_instances,
            spec.max_dynamic_instance_bytes,
        )));

        for (mod_name, _) in &spec.linked_modules {
            if mod_name == "sho" {
                return Err(LinkError::ReservedModuleName(mod_name.clone()));
            }
        }

        let mut imports = spec.extra_imports;
        register_kernel_abi(
            &mut imports,
            Arc::clone(&caps),
            Arc::clone(&logs),
            Arc::clone(&ring_state),
            Arc::clone(&dynamic_code),
        );

        let mut instance = if spec.linked_modules.is_empty() {
            Instance::instantiate_unstarted(spec.module, &imports, spec.config)?
        } else {
            Instance::instantiate_unstarted_with_links(
                spec.module,
                &spec.linked_modules,
                imports,
                spec.config,
            )?
        };
        let stack = FiberStack::new(spec.stack_bytes).map_err(LinkError::Memory)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        instance.set_stack_bounds(stack.bounds());
        instance.set_fuel_yield_hook(Some(kernel_fuel_yield_hook), std::ptr::null_mut());
        instance.set_cancelled_flag(Arc::as_ptr(&cancelled));
        let trap_frame_ptr = instance.trap_frame_ptr();

        let exec = RawDomainExec::new(DomainExec {
            entry_export: spec.entry_export,
            args: spec.args,
            instance,
            trap_frame_ptr,
            stack,
            saved_rsp: 0,
            worker_sched_rsp: 0,
            started: false,
            yield_reason: YieldReason::None,
            yields: 0,
            outcome: None,
            caps,
            logs,
            ring_state,
            dynamic_code,
            _cancelled: Arc::clone(&cancelled),
        });
        let exec_raw = exec.as_ptr();
        // SAFETY: `exec_raw` is exclusively owned here before publishing `slot`.
        unsafe {
            let saved = (*exec_raw)
                .stack
                .init_frame(fiber_entry, exec_raw.cast::<u8>());
            (*exec_raw).saved_rsp = saved;
        }

        let completion = Arc::new((
            Mutex::new(DomainCompletion {
                outcome: None,
                ring_waiters: Vec::new(),
            }),
            Condvar::new(),
        ));
        let slot = Arc::new(DomainSlot {
            id,
            home_worker,
            cancelled,
            state: Mutex::new(SchedState::Runnable),
            exec: Mutex::new(Some(exec)),
            completion: Arc::clone(&completion),
        });

        self.shared
            .live_domains
            .lock()
            .unwrap()
            .insert(id, Arc::clone(&slot));
        let handle = DomainHandle {
            id,
            slot: Arc::downgrade(&slot),
            shared: Arc::downgrade(&self.shared),
            completion,
        };
        self.shared.enqueue(slot);
        Ok(handle)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        let live: Vec<Arc<DomainSlot>> = self
            .shared
            .live_domains
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for slot in &live {
            slot.cancelled.store(true, Ordering::SeqCst);
            self.shared.wake_domain(slot);
        }
        self.shared.wake_all_workers();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        if let Some(pool) = self.shared.fs_blocking_pool.get() {
            pool.shutdown(false);
        }
        // Detach DNS helper threads on shutdown so a hung libc `getaddrinfo`
        // lookup never deadlocks `Kernel::drop`.
        if let Some(pool) = self.shared.dns_blocking_pool.get() {
            pool.shutdown(true);
        }
    }
}

fn worker_loop(worker_id: usize, shared: Arc<KernelShared>, ready: Arc<Barrier>) {
    ensure_thread_alt_stack().expect("install worker alternate signal stack");
    let ring = IoUring::new(256).expect("setup worker io_uring (Linux 6.1+)");
    let _ = shared.workers[worker_id].ring_fd.set(ring.fd_handle());
    let mut io_ctx = WorkerIoCtx::new(worker_id, ring);
    ready.wait();

    let mut timer_seq: u64 = 1;
    loop {
        io_ctx.drain_pending_cancels(&shared);
        let _ = io_ctx.ring.flush_deferred();
        io_ctx.drain_cqes(&shared);
        let _ = shared.fire_expired_timers(Instant::now());

        if let Some(slot) = shared.pop_or_steal(worker_id) {
            run_domain_slice(&shared, &mut io_ctx, slot);
            continue;
        }

        // Drain stale wakeups/completions BEFORE arming `sleeping = 1` so no
        // wakeup arriving after `sleeping = 1` can ever be dropped.
        let _ = io_ctx.ring.flush_deferred();
        io_ctx.drain_cqes(&shared);

        shared.workers[worker_id]
            .sleeping
            .store(1, Ordering::SeqCst);
        if !shared.workers[worker_id]
            .pending_cancels
            .lock()
            .unwrap()
            .is_empty()
        {
            shared.workers[worker_id]
                .sleeping
                .store(0, Ordering::Relaxed);
            continue;
        }
        if let Some(slot) = shared.pop_or_steal(worker_id) {
            shared.workers[worker_id]
                .sleeping
                .store(0, Ordering::Relaxed);
            run_domain_slice(&shared, &mut io_ctx, slot);
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) && !shared.has_live_domains() {
            shared.workers[worker_id]
                .sleeping
                .store(0, Ordering::Relaxed);
            io_ctx.drain_all_on_shutdown(&shared);
            return;
        }
        let next_timer = shared.fire_expired_timers(Instant::now());
        if shared.has_any_runnable() {
            shared.workers[worker_id]
                .sleeping
                .store(0, Ordering::Relaxed);
            continue;
        }

        if io_ctx.ring.has_cqe() {
            shared.workers[worker_id]
                .sleeping
                .store(0, Ordering::Relaxed);
            io_ctx.drain_cqes(&shared);
            continue;
        }

        let ts;
        let armed_timer_tag = if let Some(dur) = next_timer {
            ts = KernelTimespec::from_duration(dur);
            let tag = WORKER_TIMER_TAG_BASE | timer_seq;
            timer_seq = timer_seq.wrapping_add(1);
            // SAFETY: `ts` stays alive on stack through `submit_and_wait(1)`.
            if unsafe { io_ctx.ring.push_timeout(&raw const ts, 1, 0, tag) }.is_ok() {
                Some(tag)
            } else {
                None
            }
        } else {
            None
        };

        if io_ctx.ring.submit_and_wait(1).is_err() {
            io_ctx.ring.discard_unsubmitted();
        }
        shared.workers[worker_id]
            .sleeping
            .store(0, Ordering::Relaxed);
        let mut saw_timer = false;
        let mut reaped = Vec::new();
        io_ctx.ring.drain_cqes(|cqe| {
            if Some(cqe.user_data) == armed_timer_tag {
                saw_timer = true;
            } else {
                reaped.push(cqe);
            }
        });
        for cqe in reaped {
            io_ctx.handle_cqe(&shared, cqe);
        }
        if let Some(tag) = armed_timer_tag
            && !saw_timer
            && io_ctx
                .ring
                .push_async_cancel(tag, WORKER_CANCEL_TAG)
                .is_ok()
        {
            let _ = io_ctx.ring.submit();
            io_ctx.drain_cqes(&shared);
        }
    }
}

fn finish_domain(
    shared: &Arc<KernelShared>,
    slot: &Arc<DomainSlot>,
    exec: Box<DomainExec>,
    result: Result<Vec<Val>, Trap>,
) {
    // Teardown: cancel & drain all pending guest ring SQEs and unregister waiters
    // before closing owned capabilities so peers unblock cleanly.
    exec.ring_state.lock().unwrap().clear_all(slot.id, shared);
    exec.caps.lock().unwrap().close_all();
    let logs = std::mem::take(&mut exec.logs.lock().unwrap().entries);
    let fuel_consumed = exec.instance.fuel_consumed();
    let stats = exec
        .dynamic_code
        .lock()
        .unwrap()
        .snapshot_stats(fuel_consumed);
    let outcome = DomainOutcome {
        result,
        logs,
        yields: exec.yields,
        stats,
    };
    // Drop `exec` (linear memory + fiber stack) before notifying waiters.
    drop(exec);
    *slot.state.lock().unwrap() = SchedState::Finished;
    let remaining_live = {
        let mut live = shared.live_domains.lock().unwrap();
        live.remove(&slot.id);
        live.len()
    };
    let ring_waiters = {
        let (lock, cv) = &*slot.completion;
        let mut comp = lock.lock().unwrap();
        comp.outcome = Some(outcome);
        let waiters = std::mem::take(&mut comp.ring_waiters);
        cv.notify_all();
        waiters
    };
    for (_, tag, fd) in ring_waiters {
        send_msg_ring_wakeup(fd.as_raw_fd(), 0, tag);
    }
    if remaining_live == 0 && shared.shutdown.load(Ordering::SeqCst) {
        shared.wake_all_workers();
    }
}

fn run_domain_slice(shared: &Arc<KernelShared>, io_ctx: &mut WorkerIoCtx, slot: Arc<DomainSlot>) {
    {
        let mut st = slot.state.lock().unwrap();
        if *st != SchedState::Runnable {
            return;
        }
        *st = SchedState::Running;
    }

    let exec = slot
        .exec
        .lock()
        .unwrap()
        .take()
        .expect("runnable domain holds exec state");
    let exec_ptr = exec.as_ptr();

    let started = unsafe { (*exec_ptr).started };
    if !started && slot.cancelled.load(Ordering::SeqCst) {
        // SAFETY: Fiber never started; zero suspended references exist.
        let boxed = unsafe { exec.into_box() };
        finish_domain(shared, &slot, boxed, Err(Trap::Cancelled));
        return;
    }

    // SAFETY: Scheduler exclusively owns scheduler fields while fiber is suspended.
    let trap_frame_ptr = unsafe {
        (*exec_ptr).started = true;
        (*exec_ptr).yield_reason = YieldReason::None;
        (*exec_ptr).trap_frame_ptr
    };
    {
        let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
        let _fiber_guard = ActiveFiberGuard::activate(ActiveFiberCtx {
            exec_ptr,
            slot: Arc::clone(&slot),
            shared: Arc::clone(shared),
            worker_io: io_ctx as *mut WorkerIoCtx,
        });

        // SAFETY: `exec_ptr` is heap-pinned by `RawDomainExec`.
        unsafe {
            fiber_switch(&raw mut (*exec_ptr).worker_sched_rsp, (*exec_ptr).saved_rsp);
        }
    }

    // Flush any `io_uring` SQEs staged before a fuel preemption or yield BEFORE
    // re-enqueuing the domain so a migrating domain never leaves SQEs unsubmitted
    // on its previous worker's ring.
    let _ = io_ctx.ring.submit();

    // SAFETY: Fiber has returned to scheduler; read `yield_reason` via raw pointer.
    let reason = unsafe { (*exec_ptr).yield_reason };
    match reason {
        YieldReason::Preempt => {
            *slot.exec.lock().unwrap() = Some(exec);
            *slot.state.lock().unwrap() = SchedState::Runnable;
            shared.enqueue_preempted(io_ctx.worker_id, slot);
        }
        YieldReason::Blocked => {
            *slot.exec.lock().unwrap() = Some(exec);
            let re_enqueue = {
                let mut st = slot.state.lock().unwrap();
                match *st {
                    SchedState::Blocking => {
                        if slot.cancelled.load(Ordering::SeqCst) {
                            *st = SchedState::Runnable;
                            true
                        } else {
                            *st = SchedState::Parked;
                            false
                        }
                    }
                    SchedState::NotifiedWhileBlocking => {
                        *st = SchedState::Runnable;
                        true
                    }
                    _ => false,
                }
            };
            if re_enqueue {
                shared.enqueue_preempted(io_ctx.worker_id, slot);
            }
        }
        YieldReason::Finished | YieldReason::None => {
            // SAFETY: Fiber exited `run_fiber_body` and will never be resumed.
            let mut boxed = unsafe { exec.into_box() };
            let result = boxed.outcome.take().unwrap_or(Err(Trap::Unreachable));
            finish_domain(shared, &slot, boxed, result);
        }
    }
}

// ---------------------------------------------------------------------------
// Sole persistent guest kernel ABI: `sho.ring_enter`
// ---------------------------------------------------------------------------

fn validate_guest_range(caller: &HostCaller<'_>, ptr: u32, len: usize) -> bool {
    let Some(mem) = caller.memory(0) else {
        return false;
    };
    let Some(end) = (ptr as usize).checked_add(len) else {
        return false;
    };
    end <= mem.len()
}

fn handle_guest_log(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    logs: &Arc<Mutex<LogBuffer>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_log() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let byte_len = sqe.len as usize;
    {
        let buf = logs.lock().unwrap();
        if buf.entry_count >= buf.max_entries
            || byte_len > buf.max_message_bytes
            || buf
                .total_bytes
                .checked_add(byte_len)
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    }
    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    let owned = match caller.read_str(sqe.ptr, sqe.len) {
        Ok(msg) => msg.to_owned(),
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        }
    };
    let maybe_sink = {
        let mut buf = logs.lock().unwrap();
        if buf.entry_count >= buf.max_entries
            || buf
                .total_bytes
                .checked_add(owned.len())
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        buf.entry_count += 1;
        buf.total_bytes += owned.len();
        if let Some(sink) = &buf.sink {
            Some((Arc::clone(sink), owned))
        } else {
            buf.entries.push(owned);
            None
        }
    };
    if let Some((sink, msg)) = maybe_sink {
        sink(&msg);
    }
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: 0,
    })
}

fn finish_guest_recv_copy(
    caller: &mut HostCaller<'_>,
    user_data: u64,
    ptr: u32,
    msg: Vec<u8>,
) -> Result<GuestCqe, Trap> {
    let fuel_units = msg.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    if caller.write_bytes(ptr, &msg).is_err() {
        return Ok(GuestCqe {
            user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    Ok(GuestCqe {
        user_data,
        status: msg.len() as i32,
        aux: msg.len() as u32,
    })
}

fn handle_guest_module_compile(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let byte_len = sqe.len as usize;
    if byte_len == 0 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let (max_module_bytes, remaining_code_bytes) = {
        let dc = dynamic_code.lock().unwrap();
        if dc.modules.len() >= dc.max_modules {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        if byte_len > dc.max_module_bytes {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let rem = dc.max_code_bytes.saturating_sub(dc.total_code_bytes);
        if rem == 0 {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        (dc.max_module_bytes, rem)
    };

    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }

    // Charge fuel proportional to WASM input size before compiling.
    let fuel_units = (byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64).saturating_mul(4);
    caller.consume_fuel(fuel_units)?;

    let wasm_bytes = {
        let Some(mem) = caller.memory(0) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        };
        let start = sqe.ptr as usize;
        match mem.get(start..start + byte_len) {
            Some(slice) => slice.to_vec(),
            None => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
        }
    };

    let t0 = Instant::now();
    let compile_cfg = CompileConfig {
        decode: DecodeConfig {
            max_module_bytes,
            ..DecodeConfig::default()
        },
        max_code_bytes: remaining_code_bytes,
        ..CompileConfig::default()
    };
    let compiled = match CompiledModule::from_bytes_with_config(&wasm_bytes, compile_cfg) {
        Ok(m) => m,
        Err(CompileError::LimitExceeded(_)) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    let compile_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let x64_code_bytes = compiled.code_len() as u64;
    // Charge full mapped W^X page bytes (at least 1 Linux page = 4 KiB) so
    // empty/tiny modules cannot bypass cumulative code quotas or exhaust VMAs.
    let arena = compiled.arena();
    let mapped_bytes = arena
        .end()
        .saturating_sub(arena.base() as usize)
        .max(DYNAMIC_CODE_PAGE_BYTES);

    let mut dc = dynamic_code.lock().unwrap();
    if dc.modules.len() >= dc.max_modules
        || dc
            .total_code_bytes
            .checked_add(mapped_bytes)
            .is_none_or(|n| n > dc.max_code_bytes)
    {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    }
    let id = dc.next_id;
    let Some(next) = id.checked_add(1) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    };
    dc.next_id = next;
    dc.total_code_bytes += mapped_bytes;
    dc.compile_count = dc.compile_count.saturating_add(1);
    dc.total_wasm_bytes = dc.total_wasm_bytes.saturating_add(byte_len as u64);
    dc.total_x64_bytes = dc.total_x64_bytes.saturating_add(x64_code_bytes);
    dc.compile_ns = dc.compile_ns.saturating_add(compile_elapsed_ns);
    dc.modules.insert(
        id,
        DynamicModuleEntry {
            compiled,
            allocated_slots: Vec::new(),
        },
    );
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: id,
    })
}

fn handle_guest_module_instantiate(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let mod_id = sqe.handle;
    let compiled = {
        let mut dc = dynamic_code.lock().unwrap();
        let Some(entry) = dc.modules.get(&mod_id) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ENOENT,
                aux: 0,
            });
        };
        let compiled = Arc::clone(&entry.compiled);
        let footprint = compiled.instantiation_footprint_bytes();
        if dc.total_instances >= dc.max_instances
            || dc
                .total_instance_bytes
                .checked_add(footprint)
                .is_none_or(|n| n > dc.max_instance_bytes)
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        dc.total_instances += 1;
        dc.total_instance_bytes += footprint;
        compiled
    };

    let num_exported_funcs = compiled.exported_func_count();
    let footprint_bytes = compiled.instantiation_footprint_bytes();
    let out_len = sqe.len as usize;
    if out_len > 0 {
        let needed_bytes = match num_exported_funcs.checked_mul(4) {
            Some(n) if n <= u32::MAX as usize => n,
            _ => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_ELIMIT,
                    aux: 0,
                });
            }
        };
        if !validate_guest_range(caller, sqe.ptr, out_len) {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        }
        if out_len < needed_bytes {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EBUFFER_TOO_SMALL,
                aux: needed_bytes as u32,
            });
        }
    }

    let inst_fuel = 16u64
        .saturating_add(num_exported_funcs as u64)
        .saturating_add(footprint_bytes.div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(inst_fuel)?;

    let link_caller_env = (sqe.flags & MODULE_INSTANTIATE_NO_ENV) == 0;
    let t0 = Instant::now();
    let (mut free_slots, mut funcref_cache) = {
        let mut dc = dynamic_code.lock().unwrap();
        (
            std::mem::take(&mut dc.free_table_slots),
            std::mem::take(&mut dc.funcref_slot_cache),
        )
    };
    let inst_res = caller.instantiate_linked_to_caller(
        compiled,
        link_caller_env,
        &mut free_slots,
        &mut funcref_cache,
    );
    let inst_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    {
        let mut dc = dynamic_code.lock().unwrap();
        dc.free_table_slots.extend(free_slots);
        dc.funcref_slot_cache.extend(funcref_cache);
        if inst_res.is_ok() {
            dc.instantiate_count = dc.instantiate_count.saturating_add(1);
            dc.instantiate_ns = dc.instantiate_ns.saturating_add(inst_elapsed_ns);
        }
    }

    let inst = match inst_res {
        Ok(res) => res,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Memory(_)) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };

    if out_len > 0 && !inst.slots.is_empty() {
        let mut raw = Vec::with_capacity(inst.slots.len() * 4);
        for &slot in &inst.slots {
            raw.extend_from_slice(&slot.to_le_bytes());
        }
        if caller.write_bytes(sqe.ptr, &raw).is_err() {
            if let Some(table_addr) = inst.table_addr {
                let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
                let mut cache =
                    std::mem::take(&mut dynamic_code.lock().unwrap().funcref_slot_cache);
                caller.clear_dynamic_table_slots(&pairs, &mut cache);
                let mut dc = dynamic_code.lock().unwrap();
                dc.funcref_slot_cache.extend(cache);
                dc.free_table_slots.extend(pairs);
            }
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        }
    }

    if let Some(table_addr) = inst.table_addr {
        let mut dc = dynamic_code.lock().unwrap();
        if let Some(entry) = dc.modules.get_mut(&mod_id) {
            for &s in &inst.slots {
                entry.allocated_slots.push((table_addr, s));
            }
            for &s in &inst.slots {
                dc.slot_owner.insert((table_addr, s), mod_id);
            }
        } else {
            // `start` unloaded its own `mod_id` re-entrantly: clear and recycle
            // the newly registered table slots so they never leak.
            let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
            let mut cache = std::mem::take(&mut dc.funcref_slot_cache);
            drop(dc);
            caller.clear_dynamic_table_slots(&pairs, &mut cache);
            let mut dc = dynamic_code.lock().unwrap();
            dc.funcref_slot_cache.extend(cache);
            dc.free_table_slots.extend(pairs);
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ENOENT,
                aux: 0,
            });
        }
    }

    let aux = if out_len == 0 {
        inst.slots.first().copied().unwrap_or(0)
    } else {
        inst.slots.len() as u32
    };
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux,
    })
}

fn handle_guest_module_unload(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let slot_count = {
        let dc = dynamic_code.lock().unwrap();
        let Some(entry) = dc.modules.get(&sqe.handle) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ENOENT,
                aux: 0,
            });
        };
        entry.allocated_slots.len()
    };
    caller.consume_fuel((slot_count.div_ceil(16).max(1)) as u64)?;
    let t0 = Instant::now();
    let Some(entry) = dynamic_code.lock().unwrap().modules.remove(&sqe.handle) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ENOENT,
            aux: 0,
        });
    };
    if !entry.allocated_slots.is_empty() {
        let mut cache = std::mem::take(&mut dynamic_code.lock().unwrap().funcref_slot_cache);
        caller.clear_dynamic_table_slots(&entry.allocated_slots, &mut cache);
        dynamic_code
            .lock()
            .unwrap()
            .funcref_slot_cache
            .extend(cache);
    }
    let unload_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    {
        let mut dc = dynamic_code.lock().unwrap();
        for &pair in &entry.allocated_slots {
            dc.slot_owner.remove(&pair);
        }
        dc.free_table_slots.extend(entry.allocated_slots);
        dc.unload_count = dc.unload_count.saturating_add(1);
        dc.unload_ns = dc.unload_ns.saturating_add(unload_elapsed_ns);
    }
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: 0,
    })
}

fn decode_wire_val(
    caller: &HostCaller<'_>,
    slot: &[u8],
    target_inst: Option<crate::runtime::InstanceId>,
) -> Result<Val, i32> {
    if slot.len() < 16 {
        return Err(RING_EINVAL);
    }
    let tag = slot[0];
    let flags = slot[1];
    if slot[2..8] != [0; 6] {
        return Err(RING_EINVAL);
    }
    let payload = u64::from_le_bytes(slot[8..16].try_into().unwrap());
    match tag {
        MODULE_CALL_TAG_I32 if flags == 0 => Ok(Val::I32(payload as u32 as i32)),
        MODULE_CALL_TAG_I64 if flags == 0 => Ok(Val::I64(payload as i64)),
        MODULE_CALL_TAG_F32 if flags == 0 => Ok(Val::F32(f32::from_bits(payload as u32))),
        MODULE_CALL_TAG_F64 if flags == 0 => Ok(Val::F64(f64::from_bits(payload))),
        MODULE_CALL_TAG_EXTERNREF => match flags {
            0 if payload == 0 => Ok(Val::ExternRef(None)),
            1 => Ok(Val::ExternRef(Some(payload))),
            _ => Err(RING_EINVAL),
        },
        MODULE_CALL_TAG_FUNCREF => match flags {
            0 if payload == 0 => Ok(Val::FuncRef(None)),
            1 => {
                let slot_idx = u32::try_from(payload).map_err(|_| RING_EINVAL)?;
                let fh = match target_inst {
                    Some(inst) => caller.resolve_funcref_in_instance(inst, slot_idx),
                    None => caller.resolve_caller_funcref_slot(slot_idx),
                }
                .ok_or(RING_EINVAL)?;
                Ok(Val::FuncRef(Some(fh)))
            }
            _ => Err(RING_EINVAL),
        },
        _ => Err(RING_EINVAL),
    }
}

fn encode_wire_val(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    val: Val,
    target_inst: Option<crate::runtime::InstanceId>,
) -> Result<[u8; 16], i32> {
    let mut out = [0u8; 16];
    match val {
        Val::I32(v) => {
            out[0] = MODULE_CALL_TAG_I32;
            out[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
        }
        Val::I64(v) => {
            out[0] = MODULE_CALL_TAG_I64;
            out[8..16].copy_from_slice(&(v as u64).to_le_bytes());
        }
        Val::F32(v) => {
            out[0] = MODULE_CALL_TAG_F32;
            out[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
        }
        Val::F64(v) => {
            out[0] = MODULE_CALL_TAG_F64;
            out[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        Val::ExternRef(None) => {
            out[0] = MODULE_CALL_TAG_EXTERNREF;
        }
        Val::ExternRef(Some(v)) => {
            out[0] = MODULE_CALL_TAG_EXTERNREF;
            out[1] = 1;
            out[8..16].copy_from_slice(&v.to_le_bytes());
        }
        Val::FuncRef(None) => {
            out[0] = MODULE_CALL_TAG_FUNCREF;
        }
        Val::FuncRef(Some(func_addr)) => {
            let (mut free_slots, mut cache) = {
                let mut dc = dynamic_code.lock().unwrap();
                (
                    std::mem::take(&mut dc.free_table_slots),
                    std::mem::take(&mut dc.funcref_slot_cache),
                )
            };
            let slot_res = match target_inst {
                Some(inst) => caller.register_funcref_in_instance(
                    inst,
                    func_addr,
                    &mut free_slots,
                    &mut cache,
                ),
                None => caller.register_caller_funcref(func_addr, &mut free_slots, &mut cache),
            };
            {
                let mut dc = dynamic_code.lock().unwrap();
                dc.free_table_slots.extend(free_slots);
                dc.funcref_slot_cache.extend(cache);
            }
            let slot_idx = slot_res.map_err(|_| RING_ELIMIT)?;
            out[0] = MODULE_CALL_TAG_FUNCREF;
            out[1] = 1;
            out[8..16].copy_from_slice(&u64::from(slot_idx).to_le_bytes());
        }
        _ => return Err(RING_EINVAL),
    }
    Ok(out)
}

fn val_type_to_wire_tag(vt: crate::binary::ValType) -> u8 {
    match vt {
        crate::binary::ValType::I32 => MODULE_CALL_TAG_I32,
        crate::binary::ValType::I64 => MODULE_CALL_TAG_I64,
        crate::binary::ValType::F32 => MODULE_CALL_TAG_F32,
        crate::binary::ValType::F64 => MODULE_CALL_TAG_F64,
        crate::binary::ValType::EXTERNREF => MODULE_CALL_TAG_EXTERNREF,
        crate::binary::ValType::FUNCREF => MODULE_CALL_TAG_FUNCREF,
        _ => 0xFF,
    }
}

fn wire_tag_to_val_type(tag: u32) -> Option<crate::binary::ValType> {
    let tag_b = u8::try_from(tag).ok()?;
    match tag_b {
        MODULE_CALL_TAG_I32 => Some(crate::binary::ValType::I32),
        MODULE_CALL_TAG_I64 => Some(crate::binary::ValType::I64),
        MODULE_CALL_TAG_F32 => Some(crate::binary::ValType::F32),
        MODULE_CALL_TAG_F64 => Some(crate::binary::ValType::F64),
        MODULE_CALL_TAG_EXTERNREF => Some(crate::binary::ValType::EXTERNREF),
        MODULE_CALL_TAG_FUNCREF => Some(crate::binary::ValType::FUNCREF),
        _ => None,
    }
}

fn alloc_res_id(dc: &mut DomainDynamicCodeState) -> Result<u32, i32> {
    let total = dc.memories.len() + dc.tables.len() + dc.globals.len();
    let cap = dc.max_instances.saturating_mul(16).max(256);
    if total >= cap || dc.next_res_id == u32::MAX {
        return Err(RING_ELIMIT);
    }
    let id = dc.next_res_id;
    dc.next_res_id += 1;
    Ok(id)
}

fn handle_guest_wasm_ctl(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let ok = |aux: u32| {
        Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux,
        })
    };
    let err = |status: i32, aux: u32| {
        Ok(GuestCqe {
            user_data: sqe.user_data,
            status,
            aux,
        })
    };

    match sqe.flags {
        WASM_CTL_MEM_NEW => {
            if sqe.len < 12 || !validate_guest_range(caller, sqe.ptr, 12) {
                return err(RING_EINVAL, 0);
            }
            let buf = caller
                .read_bytes(sqe.ptr, 12)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let initial = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let has_max = u32::from_le_bytes(buf[4..8].try_into().unwrap()) != 0;
            let max = if has_max {
                Some(u32::from_le_bytes(buf[8..12].try_into().unwrap()))
            } else {
                None
            };
            caller.consume_fuel(16u64.saturating_add(u64::from(initial)))?;
            let id = match alloc_res_id(&mut dynamic_code.lock().unwrap()) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller.create_dynamic_memory(initial, max) {
                Ok(h) => {
                    dynamic_code.lock().unwrap().memories.insert(id, h);
                    ok(id)
                }
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_MEM_GROW => {
            if sqe.len < 4 || !validate_guest_range(caller, sqe.ptr, 4) {
                return err(RING_EINVAL, 0);
            }
            let buf = caller
                .read_bytes(sqe.ptr, 4)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let delta = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let Some(&mh) = dynamic_code.lock().unwrap().memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            caller.consume_fuel(16u64.saturating_add(u64::from(delta)))?;
            match caller.grow_dynamic_memory(mh, delta) {
                Ok(old_pages) => ok(old_pages),
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_MEM_READ => {
            let len = sqe.len as usize;
            if len > 64 * 1024 * 1024 {
                return err(RING_ELIMIT, 0);
            }
            if len > 0 && !validate_guest_range(caller, sqe.ptr, len) {
                return err(RING_EFAULT, 0);
            }
            let Some(&mh) = dynamic_code.lock().unwrap().memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            caller.consume_fuel((len.div_ceil(FUEL_BYTES_PER_UNIT).max(1)) as u64)?;
            let Some(bytes) = caller.read_dynamic_memory(mh, sqe.arg as usize, len) else {
                return err(RING_EFAULT, 0);
            };
            if len > 0 && caller.write_bytes(sqe.ptr, &bytes).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(len as u32)
        }
        WASM_CTL_MEM_WRITE => {
            let len = sqe.len as usize;
            if len > 64 * 1024 * 1024 {
                return err(RING_ELIMIT, 0);
            }
            if len > 0 && !validate_guest_range(caller, sqe.ptr, len) {
                return err(RING_EFAULT, 0);
            }
            let Some(&mh) = dynamic_code.lock().unwrap().memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            caller.consume_fuel((len.div_ceil(FUEL_BYTES_PER_UNIT).max(1)) as u64)?;
            let bytes = if len == 0 {
                Vec::new()
            } else {
                let Ok(b) = caller.read_bytes(sqe.ptr, len) else {
                    return err(RING_EFAULT, 0);
                };
                b
            };
            if !caller.write_dynamic_memory(mh, sqe.arg as usize, &bytes) {
                return err(RING_EFAULT, 0);
            }
            ok(len as u32)
        }
        WASM_CTL_MEM_SIZE => {
            caller.consume_fuel(1)?;
            let Some(&mh) = dynamic_code.lock().unwrap().memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            match caller.dynamic_memory_pages(mh) {
                Some(pages) => ok(pages),
                None => err(RING_ENOENT, 0),
            }
        }
        WASM_CTL_TABLE_NEW => {
            if sqe.len < 32 || !validate_guest_range(caller, sqe.ptr, 32) {
                return err(RING_EINVAL, 0);
            }
            let buf = caller
                .read_bytes(sqe.ptr, 32)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let elem_tag_u32 = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let Ok(elem_tag) = u8::try_from(elem_tag_u32) else {
                return err(RING_EINVAL, 0);
            };
            let initial = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            let has_max = u32::from_le_bytes(buf[8..12].try_into().unwrap()) != 0;
            let max = if has_max {
                Some(u32::from_le_bytes(buf[12..16].try_into().unwrap()))
            } else {
                None
            };
            let elem_type = match elem_tag {
                MODULE_CALL_TAG_EXTERNREF => crate::binary::RefType::EXTERNREF,
                MODULE_CALL_TAG_FUNCREF => crate::binary::RefType::FUNCREF,
                _ => return err(RING_EINVAL, 0),
            };
            let init_val = match decode_wire_val(caller, &buf[16..32], None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            caller.consume_fuel(16u64.saturating_add(
                u64::from(initial).div_ceil(crate::runtime::FUEL_ELEMS_PER_UNIT as u64),
            ))?;
            let id = match alloc_res_id(&mut dynamic_code.lock().unwrap()) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller.create_dynamic_table(elem_type, initial, max, init_val) {
                Ok(th) => {
                    dynamic_code.lock().unwrap().tables.insert(id, th);
                    ok(id)
                }
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_GET => {
            if sqe.len < 16 || !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EINVAL, 0);
            }
            let Ok(idx) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            caller.consume_fuel(1)?;
            let Some(&th) = dynamic_code.lock().unwrap().tables.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let val = match caller.dynamic_table_get(th, idx) {
                Ok(v) => v,
                Err(LinkError::Trap(Trap::UndefinedElement)) => {
                    return err(RING_ETRAP, TrapCode::UndefinedElement as u32);
                }
                Err(_) => return err(RING_EINVAL, 0),
            };
            let raw = match encode_wire_val(caller, dynamic_code, val, None) {
                Ok(r) => r,
                Err(st) => return err(st, 0),
            };
            if caller.write_bytes(sqe.ptr, &raw).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(0)
        }
        WASM_CTL_TABLE_SET => {
            if sqe.len < 16 || !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EINVAL, 0);
            }
            let Ok(idx) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            caller.consume_fuel(1)?;
            let Some(&th) = dynamic_code.lock().unwrap().tables.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let buf = caller
                .read_bytes(sqe.ptr, 16)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_table_set(th, idx, val) {
                Ok(()) => ok(0),
                Err(LinkError::Trap(Trap::UndefinedElement)) => {
                    err(RING_ETRAP, TrapCode::UndefinedElement as u32)
                }
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_GROW => {
            if sqe.len < 16 || !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EINVAL, 0);
            }
            let Ok(delta) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            caller.consume_fuel(16u64.saturating_add(
                u64::from(delta).div_ceil(crate::runtime::FUEL_ELEMS_PER_UNIT as u64),
            ))?;
            let Some(&th) = dynamic_code.lock().unwrap().tables.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let buf = caller
                .read_bytes(sqe.ptr, 16)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let init_val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_table_grow(th, delta, init_val) {
                Ok(old) => ok(old),
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_SIZE => {
            caller.consume_fuel(1)?;
            let Some(&th) = dynamic_code.lock().unwrap().tables.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            match caller.dynamic_table_len(th) {
                Some(n) => ok(n),
                None => err(RING_ENOENT, 0),
            }
        }
        WASM_CTL_GLOBAL_NEW => {
            if sqe.len < 24 || !validate_guest_range(caller, sqe.ptr, 24) {
                return err(RING_EINVAL, 0);
            }
            caller.consume_fuel(4)?;
            let buf = caller
                .read_bytes(sqe.ptr, 24)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let val_tag = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let mutable = u32::from_le_bytes(buf[4..8].try_into().unwrap()) != 0;
            let Some(val_type) = wire_tag_to_val_type(val_tag) else {
                return err(RING_EINVAL, 0);
            };
            let init_val = match decode_wire_val(caller, &buf[8..24], None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            let id = match alloc_res_id(&mut dynamic_code.lock().unwrap()) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller
                .create_dynamic_global(crate::binary::GlobalType { val_type, mutable }, init_val)
            {
                Ok(gh) => {
                    dynamic_code.lock().unwrap().globals.insert(id, gh);
                    ok(id)
                }
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_GLOBAL_GET => {
            if sqe.len < 16 || !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EINVAL, 0);
            }
            caller.consume_fuel(1)?;
            let Some(&gh) = dynamic_code.lock().unwrap().globals.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let Some(val) = caller.dynamic_global_get(gh) else {
                return err(RING_ENOENT, 0);
            };
            let raw = match encode_wire_val(caller, dynamic_code, val, None) {
                Ok(r) => r,
                Err(st) => return err(st, 0),
            };
            if caller.write_bytes(sqe.ptr, &raw).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(0)
        }
        WASM_CTL_GLOBAL_SET => {
            if sqe.len < 16 || !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EINVAL, 0);
            }
            caller.consume_fuel(1)?;
            let Some(&gh) = dynamic_code.lock().unwrap().globals.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let buf = caller
                .read_bytes(sqe.ptr, 16)
                .map_err(|_| Trap::MemoryOutOfBounds)?;
            let val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_global_set(gh, val) {
                Ok(()) => ok(0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_FUNC_SIG => {
            caller.consume_fuel(1)?;
            let Some((table_addr, params, results)) = caller.table_func_sig(sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let owning_mod_id = dynamic_code
                .lock()
                .unwrap()
                .slot_owner
                .get(&(table_addr, sqe.handle))
                .copied()
                .unwrap_or(0);
            let needed = 12usize
                .saturating_add(params.len())
                .saturating_add(results.len());
            if (sqe.len as usize) < needed {
                return err(RING_EBUFFER_TOO_SMALL, needed as u32);
            }
            if !validate_guest_range(caller, sqe.ptr, needed) {
                return err(RING_EFAULT, 0);
            }
            let mut out = Vec::with_capacity(needed);
            out.extend_from_slice(&(params.len() as u32).to_le_bytes());
            out.extend_from_slice(&(results.len() as u32).to_le_bytes());
            out.extend_from_slice(&owning_mod_id.to_le_bytes());
            for vt in params {
                out.push(val_type_to_wire_tag(vt));
            }
            for vt in results {
                out.push(val_type_to_wire_tag(vt));
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(needed as u32)
        }
        WASM_CTL_EXTERNREF_LIVE_IDS => {
            let gc_fuel = caller.gc_work_fuel();
            caller.consume_fuel(gc_fuel)?;
            let ids = caller.collect_live_externref_ids();
            let needed = 8usize.saturating_add(ids.len().saturating_mul(8));
            if (sqe.len as usize) < needed {
                return err(RING_EBUFFER_TOO_SMALL, needed as u32);
            }
            if !validate_guest_range(caller, sqe.ptr, needed) {
                return err(RING_EFAULT, 0);
            }
            let mut out = Vec::with_capacity(needed);
            out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for id in ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(needed as u32)
        }
        WASM_CTL_RES_FREE => {
            caller.consume_fuel(1)?;
            match sqe.arg {
                1 => {
                    let mh = dynamic_code.lock().unwrap().memories.remove(&sqe.handle);
                    if let Some(mh) = mh {
                        caller.release_dynamic_memory(mh);
                    }
                    ok(0)
                }
                2 => {
                    let th = dynamic_code.lock().unwrap().tables.remove(&sqe.handle);
                    if let Some(th) = th {
                        caller.release_dynamic_table(th);
                    }
                    ok(0)
                }
                3 => {
                    let gh = dynamic_code.lock().unwrap().globals.remove(&sqe.handle);
                    if let Some(gh) = gh {
                        caller.release_dynamic_global(gh);
                    }
                    ok(0)
                }
                _ => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_INSTANTIATE => handle_guest_wasm_ctl_instantiate(caller, dynamic_code, sqe),
        _ => err(RING_EINVAL, 0),
    }
}

fn handle_guest_wasm_ctl_instantiate(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| {
        Ok(GuestCqe {
            user_data: sqe.user_data,
            status,
            aux,
        })
    };
    let mod_id = sqe.handle;
    let req_len = sqe.arg as usize;
    let buf_len = sqe.len as usize;
    if req_len < 4 || req_len > buf_len || req_len > 4 * 1024 * 1024 {
        return err(RING_EINVAL, 0);
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return err(RING_EFAULT, 0);
    }

    let (compiled, num_exports, footprint_bytes) = {
        let dc = dynamic_code.lock().unwrap();
        let Some(entry) = dc.modules.get(&mod_id) else {
            return err(RING_ENOENT, 0);
        };
        let compiled = Arc::clone(&entry.compiled);
        let footprint = compiled.instantiation_footprint_bytes();
        let n_exp = compiled.validated().map_or(0, |v| v.module().exports.len());
        (compiled, n_exp, footprint)
    };

    let out_needed = 4usize.saturating_add(num_exports.saturating_mul(8));
    if buf_len < out_needed {
        return err(RING_EBUFFER_TOO_SMALL, out_needed as u32);
    }

    let req_bytes = match caller.read_bytes(sqe.ptr, req_len) {
        Ok(b) => b,
        Err(_) => return err(RING_EFAULT, 0),
    };
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> Result<u32, i32> {
        let end = p.checked_add(4).ok_or(RING_EINVAL)?;
        let slice = req_bytes.get(*p..end).ok_or(RING_EINVAL)?;
        *p = end;
        Ok(u32::from_le_bytes(slice.try_into().unwrap()))
    };
    let num_imports = match read_u32(&mut pos) {
        Ok(n) if n <= 4096 => n as usize,
        _ => return err(RING_EINVAL, 0),
    };

    let Some(js_inst_id) = caller.caller_instance_id() else {
        return err(RING_EINVAL, 0);
    };
    let alloc_fn = caller.resolve_instance_export_func(js_inst_id, "__sho_wasm_alloc");
    let import_fn = caller.resolve_instance_export_func(js_inst_id, "__sho_wasm_js_import");
    let free_fn = caller.resolve_instance_export_func(js_inst_id, "__sho_wasm_free");

    let declared_imports_len = compiled.validated().map_or(0, |v| v.module().imports.len());
    if num_imports != declared_imports_len {
        return err(RING_EINVAL, 0);
    }

    let mut imports = Imports::new();
    for imp_idx in 0..num_imports {
        let mod_len = match read_u32(&mut pos) {
            Ok(n) => n as usize,
            Err(st) => return err(st, 0),
        };
        let Some(mod_end) = pos.checked_add(mod_len) else {
            return err(RING_EINVAL, 0);
        };
        let Some(mod_str) = req_bytes
            .get(pos..mod_end)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            return err(RING_EINVAL, 0);
        };
        pos = mod_end;

        let name_len = match read_u32(&mut pos) {
            Ok(n) => n as usize,
            Err(st) => return err(st, 0),
        };
        let Some(name_end) = pos.checked_add(name_len) else {
            return err(RING_EINVAL, 0);
        };
        let Some(name_str) = req_bytes
            .get(pos..name_end)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            return err(RING_EINVAL, 0);
        };
        pos = name_end;

        let Some(kind) = req_bytes.get(pos).copied() else {
            return err(RING_EINVAL, 0);
        };
        pos = match pos.checked_add(4) {
            Some(p) if p <= req_bytes.len() => p,
            _ => return err(RING_EINVAL, 0),
        };
        let val_u32 = match read_u32(&mut pos) {
            Ok(v) => v,
            Err(st) => return err(st, 0),
        };

        // Verify the positional binding matches the declared import's `(module, name)`.
        let Some(declared_imp) = compiled
            .validated()
            .and_then(|v| v.module().imports.get(imp_idx))
        else {
            return err(RING_EINVAL, 0);
        };
        if declared_imp.module != mod_str || declared_imp.name != name_str {
            return err(RING_EINVAL, 0);
        }

        match kind {
            0 => {
                // Existing Wasm function slot in caller's `__indirect_function_table`
                let Some(func_addr) = caller.resolve_caller_funcref_slot(val_u32) else {
                    return err(RING_EINVAL, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Func(
                    crate::runtime::FuncHandle {
                        store_id: js_inst_id.store_id,
                        id: func_addr,
                    },
                ));
            }
            1 => {
                // Re-entrant JS callback import (`cb_id = val_u32`)
                let (Some(alloc_addr), Some(tramp_addr), Some(free_addr)) =
                    (alloc_fn, import_fn, free_fn)
                else {
                    return err(RING_EINVAL, 0);
                };
                // Resolve declared `FuncType` by positional import index so duplicate
                // `(module, name)` imports with distinct signatures link cleanly.
                let Some(func_ty) = compiled.validated().and_then(|v| {
                    let m = v.module();
                    let imp = m.imports.get(imp_idx)?;
                    let crate::binary::ImportDesc::Func(tidx) = imp.desc else {
                        return None;
                    };
                    m.func_type(tidx).cloned()
                }) else {
                    return err(RING_EINVAL, 0);
                };
                let cb_id = val_u32;
                let dc_arc = Arc::clone(dynamic_code);
                let result_count = func_ty.results.len();
                let cb: crate::runtime::HostCallback = Arc::new(move |inner_caller, args, rets| {
                    let propagate_fatal = |ic: &mut HostCaller<'_>, e: &LinkError| match e {
                        LinkError::Trap(Trap::OutOfFuel) => {
                            ic.set_pending_trap(TrapCode::OutOfFuel);
                        }
                        LinkError::Trap(trap) => {
                            // Any trap inside the JS engine's own alloc/trampoline/free
                            // frames leaves linear-memory SP and runtime state unwound;
                            // terminate the domain fatally instead of surfacing a
                            // catchable RuntimeError on a corrupted engine.
                            ic.mark_cancelled();
                            ic.set_pending_trap(trap.code());
                        }
                        _ => {
                            ic.mark_cancelled();
                            ic.set_pending_trap(TrapCode::Cancelled);
                        }
                    };
                    let slot_cap = args.len().max(result_count);
                    let wire_len = 8 + slot_cap * 16;
                    let alloc_res = match inner_caller
                        .call_func_by_addr(alloc_addr, &[Val::I32(wire_len as i32)])
                    {
                        Ok(v) => v,
                        Err(e) => {
                            propagate_fatal(inner_caller, &e);
                            return Err(HostError::new("js import alloc failed"));
                        }
                    };
                    let buf_ptr = match alloc_res.first() {
                        Some(Val::I32(p)) if *p != 0 => *p as u32,
                        _ => return Err(HostError::new("js import alloc returned null")),
                    };
                    let mut wire = vec![0u8; wire_len];
                    wire[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
                    wire[4..8].copy_from_slice(&(result_count as u32).to_le_bytes());
                    for (i, &arg) in args.iter().enumerate() {
                        let enc = encode_wire_val(inner_caller, &dc_arc, arg, Some(js_inst_id))
                            .map_err(|_| HostError::new("js import arg encode failed"))?;
                        wire[8 + i * 16..8 + (i + 1) * 16].copy_from_slice(&enc);
                    }
                    if !inner_caller.write_instance_memory0(js_inst_id, buf_ptr, &wire) {
                        if let Err(e) = inner_caller.call_func_by_addr(
                            free_addr,
                            &[Val::I32(buf_ptr as i32), Val::I32(wire_len as i32)],
                        ) {
                            propagate_fatal(inner_caller, &e);
                        }
                        return Err(HostError::new("js import memory write fault"));
                    }
                    let call_res = inner_caller.call_func_by_addr(
                        tramp_addr,
                        &[
                            Val::I32(cb_id as i32),
                            Val::I32(buf_ptr as i32),
                            Val::I32(wire_len as i32),
                        ],
                    );
                    let status = match call_res {
                        Ok(vals) => match vals.first() {
                            Some(Val::I32(s)) => *s,
                            _ => -1,
                        },
                        Err(e) => {
                            propagate_fatal(inner_caller, &e);
                            return Err(HostError::new("js import trampoline trapped"));
                        }
                    };
                    if status != 0 {
                        if let Err(fe) = inner_caller.call_func_by_addr(
                            free_addr,
                            &[Val::I32(buf_ptr as i32), Val::I32(wire_len as i32)],
                        ) {
                            propagate_fatal(inner_caller, &fe);
                        }
                        return Err(HostError::new("js exception"));
                    }
                    let out_bytes = inner_caller
                        .read_instance_memory0(js_inst_id, buf_ptr, wire_len)
                        .ok_or_else(|| HostError::new("js import memory read fault"))?;
                    if let Err(fe) = inner_caller.call_func_by_addr(
                        free_addr,
                        &[Val::I32(buf_ptr as i32), Val::I32(wire_len as i32)],
                    ) {
                        propagate_fatal(inner_caller, &fe);
                        return Err(HostError::new("js import free trapped"));
                    }
                    for (i, ret_slot) in rets.iter_mut().enumerate() {
                        *ret_slot = decode_wire_val(
                            inner_caller,
                            &out_bytes[8 + i * 16..8 + (i + 1) * 16],
                            Some(js_inst_id),
                        )
                        .map_err(|_| HostError::new("js import result decode failed"))?;
                    }
                    Ok(())
                });
                let fh = match caller.register_dynamic_host_func(func_ty, cb) {
                    Ok(fh) => fh,
                    Err(_) => return err(RING_EINVAL, 0),
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Func(fh));
            }
            2 => {
                let Some(&mh) = dynamic_code.lock().unwrap().memories.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Memory(mh));
            }
            3 => {
                let Some(&th) = dynamic_code.lock().unwrap().tables.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Table(th));
            }
            4 => {
                let Some(&gh) = dynamic_code.lock().unwrap().globals.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Global(gh));
            }
            _ => return err(RING_EINVAL, 0),
        }
    }

    let inst_fuel = 16u64
        .saturating_add(num_exports as u64)
        .saturating_add(footprint_bytes.div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(inst_fuel)?;

    // Reserve dynamic instantiation quota only after buffer sizing and import
    // validation succeed, and roll back if instantiation fails.
    let (mut free_slots, mut funcref_cache) = {
        let mut dc = dynamic_code.lock().unwrap();
        if dc.total_instances >= dc.max_instances
            || dc.total_instance_bytes.saturating_add(footprint_bytes) > dc.max_instance_bytes
        {
            return err(RING_ELIMIT, 0);
        }
        dc.total_instances += 1;
        dc.total_instance_bytes = dc.total_instance_bytes.saturating_add(footprint_bytes);
        (
            std::mem::take(&mut dc.free_table_slots),
            std::mem::take(&mut dc.funcref_slot_cache),
        )
    };
    let inst_res = caller.instantiate_with_explicit_imports(
        compiled,
        &imports,
        &mut free_slots,
        &mut funcref_cache,
    );
    {
        let mut dc = dynamic_code.lock().unwrap();
        dc.free_table_slots.extend(free_slots);
        dc.funcref_slot_cache.extend(funcref_cache);
        if inst_res.is_ok() {
            dc.instantiate_count = dc.instantiate_count.saturating_add(1);
        } else {
            dc.total_instances = dc.total_instances.saturating_sub(1);
            dc.total_instance_bytes = dc.total_instance_bytes.saturating_sub(footprint_bytes);
        }
    }

    let inst = match inst_res {
        Ok(r) => r,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            caller.set_pending_trap(TrapCode::Cancelled);
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Trap(t)) if caller.is_cancelled() => {
            caller.set_pending_trap(t.code());
            return Err(t);
        }
        Err(LinkError::Trap(t)) => return err(RING_ETRAP, t.code() as u32),
        Err(LinkError::Memory(_)) => return err(RING_ELIMIT, 0),
        Err(_) => return err(RING_EINVAL, 0),
    };

    // If `start` re-entrantly unloaded its own `mod_id`, clear and recycle the
    // newly registered table slots so they never leak.
    if let Some(table_addr) = inst.table_addr {
        let mut dc = dynamic_code.lock().unwrap();
        if let Some(entry) = dc.modules.get_mut(&mod_id) {
            for &s in &inst.func_slots {
                entry.allocated_slots.push((table_addr, s));
            }
            for &s in &inst.func_slots {
                dc.slot_owner.insert((table_addr, s), mod_id);
            }
        } else {
            let pairs: Vec<(u32, u32)> = inst.func_slots.iter().map(|&s| (table_addr, s)).collect();
            let mut cache = std::mem::take(&mut dc.funcref_slot_cache);
            drop(dc);
            caller.clear_dynamic_table_slots(&pairs, &mut cache);
            let mut dc = dynamic_code.lock().unwrap();
            dc.funcref_slot_cache.extend(cache);
            dc.free_table_slots.extend(pairs);
            return err(RING_ENOENT, 0);
        }
    }

    let mut out = Vec::with_capacity(4 + inst.exports.len() * 8);
    out.extend_from_slice(&(inst.exports.len() as u32).to_le_bytes());
    {
        let mut dc = dynamic_code.lock().unwrap();
        for item in inst.exports {
            match item {
                crate::runtime::DynamicExportItem::FuncSlot(slot) => {
                    out.extend_from_slice(&[0u8, 0, 0, 0]);
                    out.extend_from_slice(&slot.to_le_bytes());
                }
                crate::runtime::DynamicExportItem::Memory(mh) => {
                    let id = if let Some(existing) = dc
                        .memories
                        .iter()
                        .find_map(|(&k, &v)| (v == mh).then_some(k))
                    {
                        existing
                    } else {
                        match alloc_res_id(&mut dc) {
                            Ok(new_id) => {
                                dc.memories.insert(new_id, mh);
                                new_id
                            }
                            Err(st) => return err(st, 0),
                        }
                    };
                    out.extend_from_slice(&[1u8, 0, 0, 0]);
                    out.extend_from_slice(&id.to_le_bytes());
                }
                crate::runtime::DynamicExportItem::Table(th) => {
                    let id = if let Some(existing) =
                        dc.tables.iter().find_map(|(&k, &v)| (v == th).then_some(k))
                    {
                        existing
                    } else {
                        match alloc_res_id(&mut dc) {
                            Ok(new_id) => {
                                dc.tables.insert(new_id, th);
                                new_id
                            }
                            Err(st) => return err(st, 0),
                        }
                    };
                    out.extend_from_slice(&[2u8, 0, 0, 0]);
                    out.extend_from_slice(&id.to_le_bytes());
                }
                crate::runtime::DynamicExportItem::Global(gh) => {
                    let id = if let Some(existing) = dc
                        .globals
                        .iter()
                        .find_map(|(&k, &v)| (v == gh).then_some(k))
                    {
                        existing
                    } else {
                        match alloc_res_id(&mut dc) {
                            Ok(new_id) => {
                                dc.globals.insert(new_id, gh);
                                new_id
                            }
                            Err(st) => return err(st, 0),
                        }
                    };
                    out.extend_from_slice(&[3u8, 0, 0, 0]);
                    out.extend_from_slice(&id.to_le_bytes());
                }
                crate::runtime::DynamicExportItem::Unsupported => {
                    out.extend_from_slice(&[0xFFu8, 0, 0, 0]);
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
    }
    if caller.write_bytes(sqe.ptr, &out).is_err() {
        return err(RING_EFAULT, 0);
    }
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: out.len() as u32,
    })
}

fn handle_guest_module_call(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !caps.lock().unwrap().allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let buf_len = sqe.len as usize;
    if buf_len < 8 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let Some(mem) = caller.memory(0) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let start = sqe.ptr as usize;
    let Some(hdr) = mem.get(start..start + 8) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let argc = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let reserved = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    if reserved != 0 || argc > MAX_MODULE_CALL_ARGS {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(in_bytes) = argc.checked_mul(16).and_then(|n| n.checked_add(8)) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };
    if buf_len < in_bytes {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(raw_args) = mem.get(start + 8..start + in_bytes).map(<[u8]>::to_vec) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };

    let Some((func_addr, result_count)) = caller.resolve_caller_table_func(sqe.handle) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ENOENT,
            aux: 0,
        });
    };

    let needed_out_bytes = match result_count.checked_mul(16).and_then(|n| n.checked_add(8)) {
        Some(n) if n <= u32::MAX as usize => n,
        _ => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    };
    if buf_len < needed_out_bytes {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: needed_out_bytes as u32,
        });
    }
    let mut args = Vec::with_capacity(argc);
    for i in 0..argc {
        let slot = &raw_args[i * 16..(i + 1) * 16];
        let tag = slot[0];
        let flags = slot[1];
        if slot[2..8] != [0; 6] {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
        let payload = u64::from_le_bytes(slot[8..16].try_into().unwrap());
        let val = match tag {
            MODULE_CALL_TAG_I32 if flags == 0 => Val::I32(payload as u32 as i32),
            MODULE_CALL_TAG_I64 if flags == 0 => Val::I64(payload as i64),
            MODULE_CALL_TAG_F32 if flags == 0 => Val::F32(f32::from_bits(payload as u32)),
            MODULE_CALL_TAG_F64 if flags == 0 => Val::F64(f64::from_bits(payload)),
            MODULE_CALL_TAG_EXTERNREF => match flags {
                0 if payload == 0 => Val::ExternRef(None),
                1 => Val::ExternRef(Some(payload)),
                _ => {
                    return Ok(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EINVAL,
                        aux: 0,
                    });
                }
            },
            MODULE_CALL_TAG_FUNCREF => match flags {
                0 if payload == 0 => Val::FuncRef(None),
                1 => {
                    let Ok(slot_idx) = u32::try_from(payload) else {
                        return Ok(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_EINVAL,
                            aux: 0,
                        });
                    };
                    let Some(fh) = caller.resolve_caller_funcref_slot(slot_idx) else {
                        return Ok(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_EINVAL,
                            aux: 0,
                        });
                    };
                    Val::FuncRef(Some(fh))
                }
                _ => {
                    return Ok(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EINVAL,
                        aux: 0,
                    });
                }
            },
            _ => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        };
        args.push(val);
    }

    let call_fuel = 16u64
        .saturating_add(argc as u64)
        .saturating_add(result_count as u64);
    caller.consume_fuel(call_fuel)?;

    let results = match caller.call_func_by_addr(func_addr, &args) {
        Ok(vals) => vals,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            caller.set_pending_trap(TrapCode::Cancelled);
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Trap(trap)) if caller.is_cancelled() => {
            caller.set_pending_trap(trap.code());
            return Err(trap);
        }
        Err(LinkError::Trap(trap)) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ETRAP,
                aux: trap.code() as u32,
            });
        }
        Err(LinkError::Memory(_)) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };

    let mut out = Vec::with_capacity(8 + results.len() * 16);
    out.extend_from_slice(&(results.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for val in &results {
        let mut slot = [0u8; 16];
        match *val {
            Val::I32(v) => {
                slot[0] = MODULE_CALL_TAG_I32;
                slot[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
            }
            Val::I64(v) => {
                slot[0] = MODULE_CALL_TAG_I64;
                slot[8..16].copy_from_slice(&(v as u64).to_le_bytes());
            }
            Val::F32(v) => {
                slot[0] = MODULE_CALL_TAG_F32;
                slot[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
            }
            Val::F64(v) => {
                slot[0] = MODULE_CALL_TAG_F64;
                slot[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            Val::ExternRef(None) => {
                slot[0] = MODULE_CALL_TAG_EXTERNREF;
                slot[1] = 0;
            }
            Val::ExternRef(Some(v)) => {
                slot[0] = MODULE_CALL_TAG_EXTERNREF;
                slot[1] = 1;
                slot[8..16].copy_from_slice(&v.to_le_bytes());
            }
            Val::FuncRef(None) => {
                slot[0] = MODULE_CALL_TAG_FUNCREF;
                slot[1] = 0;
            }
            Val::FuncRef(Some(fh)) => {
                let (mut free_slots, mut cache) = {
                    let mut dc = dynamic_code.lock().unwrap();
                    (
                        std::mem::take(&mut dc.free_table_slots),
                        std::mem::take(&mut dc.funcref_slot_cache),
                    )
                };
                let reg_res = caller.register_caller_funcref(fh, &mut free_slots, &mut cache);
                {
                    let mut dc = dynamic_code.lock().unwrap();
                    dc.free_table_slots.extend(free_slots);
                    dc.funcref_slot_cache.extend(cache);
                }
                let slot_idx = match reg_res {
                    Ok(idx) => idx,
                    Err(LinkError::Memory(_)) => {
                        return Ok(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_ELIMIT,
                            aux: 0,
                        });
                    }
                    Err(_) => {
                        return Ok(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_EINVAL,
                            aux: 0,
                        });
                    }
                };
                slot[0] = MODULE_CALL_TAG_FUNCREF;
                slot[1] = 1;
                slot[8..16].copy_from_slice(&u64::from(slot_idx).to_le_bytes());
            }
            Val::V128(_) | Val::ExnRef(_) | Val::GcRef(_) | Val::I31(_) => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        }
        out.extend_from_slice(&slot);
    }

    if caller.write_bytes(sqe.ptr, &out).is_err() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }

    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: results.len() as u32,
    })
}

/// Submits a Linux `io_uring` operation on the active worker thread's single-issuer
/// ring, pinning `resources` (and optional buffer quota guard) until the final CQE is reaped.
fn submit_worker_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    caps: &Arc<Mutex<CapTable>>,
    user_data: u64,
    target_handle: Option<CapHandle>,
    buf_guard: Option<IoBufQuotaGuard>,
    resources: IoOpResources,
    mut push_fn: F,
) -> Result<(), GuestCqe>
where
    F: FnMut(&mut IoUring, &mut IoOpResources, u64) -> Result<(), crate::uring::RingFull>,
{
    {
        let rs = ring_state.lock().unwrap();
        if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    }
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return Err(GuestCqe {
                user_data,
                status: RING_ECLOSED,
                aux: 0,
            });
        };
        let io_id = ctx.shared.alloc_io_id();
        let cancelled = Arc::new(AtomicBool::new(false));
        let entry = InFlightIo {
            domain_slot: Arc::downgrade(&ctx.slot),
            ring_state: Arc::clone(ring_state),
            caps: Arc::clone(caps),
            user_data,
            cancelled: Arc::clone(&cancelled),
            buf_guard,
            resources,
        };
        // SAFETY: `worker_io` is exclusively owned by the current worker OS thread
        // while this fiber executes inside `ring_enter`.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        let worker_id = io_ctx.worker_id;
        // Insert into `in_flight` BEFORE pushing SQE so `entry.resources` heap pointers
        // remain at their final location (only inner `Box`/`CString` pointers are passed).
        io_ctx.in_flight.insert(io_id, entry);
        let stored = io_ctx.in_flight.get_mut(&io_id).expect("just inserted");
        let pushed = if push_fn(&mut io_ctx.ring, &mut stored.resources, io_id).is_ok() {
            true
        } else {
            let _ = io_ctx.ring.submit();
            let stored2 = io_ctx.in_flight.get_mut(&io_id).expect("still present");
            push_fn(&mut io_ctx.ring, &mut stored2.resources, io_id).is_ok()
        };
        if !pushed {
            let _ = io_ctx.in_flight.remove(&io_id);
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        ring_state
            .lock()
            .unwrap()
            .pending
            .push(PendingGuestSqe::AsyncIo {
                user_data,
                io_id,
                owner_worker: worker_id,
                target_handle,
                cancelled,
            });
        Ok(())
    })
}

/// Flushes staged worker `io_uring` SQEs and reaps any ready CQEs into domain
/// completion queues without blocking.
fn poll_current_worker_io() {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return;
        };
        // SAFETY: `worker_io` is exclusively owned by this worker OS thread.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        io_ctx.submit_and_poll(&ctx.shared);
    });
}

/// Cancels an in-flight `io_uring` op owned by `owner_worker` (directly if local,
/// or via `pending_cancels` + `IORING_OP_MSG_RING` if owned by another worker).
fn cancel_worker_io(owner_worker: usize, io_id: u64) {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return;
        };
        // SAFETY: `worker_io` is exclusively owned by this worker OS thread.
        let io_ctx = unsafe { &mut *ctx.worker_io };
        if io_ctx.worker_id == owner_worker {
            if io_ctx.in_flight.contains_key(&io_id) {
                if io_ctx
                    .ring
                    .push_async_cancel(io_id, WORKER_CANCEL_TAG)
                    .is_err()
                {
                    let _ = io_ctx.ring.submit();
                    let _ = io_ctx.ring.push_async_cancel(io_id, WORKER_CANCEL_TAG);
                }
                let _ = io_ctx.ring.submit();
            }
        } else {
            ctx.shared.request_io_cancel(owner_worker, io_id);
        }
    });
}

/// Submits a non-`io_uring` blocking libc/NSS operation to the dedicated lazy
/// bounded helper pool (`Fs` for `getdents64`, `Dns` for `getaddrinfo`), enforcing
/// a per-domain in-flight cap so one domain cannot stall peer domains.
fn submit_blocking_io<F>(
    ring_state: &Arc<Mutex<DomainRingState>>,
    kind: BlockingPoolKind,
    user_data: u64,
    target_handle: Option<CapHandle>,
    work: F,
) -> Result<(), GuestCqe>
where
    F: FnOnce() -> CompletedIo + Send + 'static,
{
    let blocking_guard = {
        let rs = ring_state.lock().unwrap();
        if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let Some(guard) = rs.reserve_blocking_op() else {
            return Err(GuestCqe {
                user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        };
        guard
    };
    let (slot, shared) = ACTIVE_FIBER
        .with(|cell| {
            let borrow = cell.borrow();
            let ctx = borrow.as_ref()?;
            Some((Arc::clone(&ctx.slot), Arc::clone(&ctx.shared)))
        })
        .ok_or(GuestCqe {
            user_data,
            status: RING_ECLOSED,
            aux: 0,
        })?;

    let cancelled = Arc::new(AtomicBool::new(false));
    {
        let mut rs = ring_state.lock().unwrap();
        rs.pending.push(PendingGuestSqe::BlockingIo {
            user_data,
            target_handle,
            cancelled: Arc::clone(&cancelled),
        });
    }
    let rs_clone = Arc::clone(ring_state);
    let slot_weak = Arc::downgrade(&slot);
    let shared_clone = Arc::clone(&shared);
    let cancel_clone = Arc::clone(&cancelled);
    let submitted = shared.blocking_pool(kind).submit(Box::new(move || {
        let _blocking_guard = blocking_guard;
        if cancel_clone.load(Ordering::SeqCst) {
            return;
        }
        let completed = work();
        let delivered = {
            let mut rs = rs_clone.lock().unwrap();
            if cancel_clone.load(Ordering::SeqCst) {
                false
            } else {
                if let Some(pos) = rs.pending.iter().position(|p| {
                    matches!(p, PendingGuestSqe::BlockingIo { cancelled: c, .. } if Arc::ptr_eq(c, &cancel_clone))
                }) {
                    rs.pending.remove(pos);
                }
                rs.completed_io.push_back(completed);
                true
            }
        };
        if delivered && let Some(s) = slot_weak.upgrade() {
            shared_clone.wake_domain(&s);
        }
    }));
    if submitted.is_err() {
        let mut rs = ring_state.lock().unwrap();
        if let Some(pos) = rs.pending.iter().position(|p| {
            matches!(p, PendingGuestSqe::BlockingIo { cancelled: c, .. } if Arc::ptr_eq(c, &cancelled))
        }) {
            rs.pending.remove(pos);
        }
        return Err(GuestCqe {
            user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    }
    Ok(())
}

fn read_guest_bytes_checked(caller: &HostCaller<'_>, ptr: u32, len: usize) -> Option<Vec<u8>> {
    let mem = caller.memory(0)?;
    let start = ptr as usize;
    let end = start.checked_add(len)?;
    mem.get(start..end).map(|s| s.to_vec())
}

fn handle_guest_io_close(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let CloseFdOutcome {
        raw_fd,
        is_socket,
        immediate_close,
    } = match caps.lock().unwrap().take_os_fd_for_close(handle) {
        Ok(outcome) => outcome,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };

    // Cancel all in-flight async/blocking operations targeting `handle` so pending
    // `recv`/`accept`/`read` ops complete immediately with `RING_ECANCELED` and drop
    // their `Arc<TrackedFd>` references (closing the OS fd and freeing the fd quota).
    let mut to_cancel_io: Vec<(usize, u64)> = Vec::new();
    {
        let mut rs = ring_state.lock().unwrap();
        let pending = std::mem::take(&mut rs.pending);
        let mut keep = Vec::with_capacity(pending.len());
        for op in pending {
            match op {
                PendingGuestSqe::AsyncIo {
                    user_data,
                    io_id,
                    owner_worker,
                    target_handle: Some(h),
                    cancelled,
                } if h == handle => {
                    cancelled.store(true, Ordering::SeqCst);
                    to_cancel_io.push((owner_worker, io_id));
                    rs.ready_cqes.push_back(GuestCqe {
                        user_data,
                        status: RING_ECANCELED,
                        aux: 0,
                    });
                }
                PendingGuestSqe::BlockingIo {
                    user_data,
                    target_handle: Some(h),
                    cancelled,
                } if h == handle => {
                    cancelled.store(true, Ordering::SeqCst);
                    rs.ready_cqes.push_back(GuestCqe {
                        user_data,
                        status: RING_ECANCELED,
                        aux: 0,
                    });
                }
                other => keep.push(other),
            }
        }
        rs.pending = keep;
    }

    if is_socket {
        // Send FIN/unblock peer immediately even if in-flight ops still hold `Arc<TrackedFd>`.
        // SAFETY: `raw_fd` is still open (either in `immediate_close` or in-flight ops).
        let _ = unsafe { libc::shutdown(raw_fd, libc::SHUT_RDWR) };
    }
    for (owner_worker, io_id) in to_cancel_io {
        cancel_worker_io(owner_worker, io_id);
    }

    let Some(tracked_fd) = immediate_close else {
        // In-flight ops held `Arc<TrackedFd>` clones; they have now been shut down and
        // cancelled, and the OS fd + quota slot will close when the last `Arc` drops.
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux: 0,
        });
    };
    let (close_raw_fd, fd_guard) = tracked_fd.into_raw_fd_with_guard();
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        None,
        None,
        IoOpResources::Close {
            raw_fd: close_raw_fd,
            _fd_guard: fd_guard,
        },
        |ring, _, io_id| ring.push_close(close_raw_fd, io_id),
    ) {
        Ok(()) => None,
        Err(cqe) => {
            // Re-wrap and drop synchronously so the fd never leaks on ring full.
            // SAFETY: `close_raw_fd` was just extracted and never submitted; `_fd_guard`
            // already dropped inside `submit_worker_io` on error.
            let _ = unsafe { OwnedFd::from_raw_fd(close_raw_fd) };
            Some(cqe)
        }
    }
}

fn handle_guest_fs_openat(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let flags = sqe.flags;
    let want_read = (flags & FS_OPEN_READ) != 0;
    let want_write = (flags & FS_OPEN_WRITE) != 0;
    let want_create = (flags & FS_OPEN_CREATE) != 0;
    let want_trunc = (flags & FS_OPEN_TRUNC) != 0;
    let want_append = (flags & FS_OPEN_APPEND) != 0;
    let want_excl = (flags & FS_OPEN_EXCL) != 0;
    let want_dir = (flags & FS_OPEN_DIRECTORY) != 0;
    let want_nofollow = (flags & FS_OPEN_NOFOLLOW) != 0;

    if (!want_read && !want_write && !want_dir)
        || (want_dir && (want_write || want_create || want_trunc || want_append))
        || (want_excl && !want_create)
        || ((want_trunc || want_append) && !want_write)
    {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }

    let mut required = Rights::FS_OPEN;
    if want_read {
        required = required.union(Rights::FS_READ);
    }
    if want_write || want_trunc || want_append {
        required = required.union(Rights::FS_WRITE);
    }
    if want_create {
        required = required.union(Rights::FS_CREATE);
    }
    let dir_handle = CapHandle::from_raw(sqe.handle);
    let (dir_fd, parent_rights) = match caps.lock().unwrap().get_dir_fd(dir_handle, required) {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };

    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let cpath = match validate_guest_rel_path(&path_bytes) {
        Ok(p) => p,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };

    let mut os_flags = libc::O_CLOEXEC;
    os_flags |= match (want_read, want_write) {
        (true, true) => libc::O_RDWR,
        (false, true) => libc::O_WRONLY,
        _ => libc::O_RDONLY,
    };
    if want_create {
        os_flags |= libc::O_CREAT;
    }
    if want_trunc {
        os_flags |= libc::O_TRUNC;
    }
    if want_append {
        os_flags |= libc::O_APPEND;
    }
    if want_excl {
        os_flags |= libc::O_EXCL;
    }
    if want_dir {
        os_flags |= libc::O_DIRECTORY;
    }
    if want_nofollow {
        os_flags |= libc::O_NOFOLLOW;
    }
    let mode = if want_create {
        let m = (sqe.arg as u32) & 0o777;
        u64::from(if m == 0 { 0o644 } else { m })
    } else {
        0
    };
    let mut resolve = dir_resolve_flag(dir_fd.as_raw_fd()) | RESOLVE_NO_MAGICLINKS;
    if want_nofollow {
        resolve |= RESOLVE_NO_SYMLINKS;
    }
    let how = Box::new(OpenHow {
        flags: os_flags as u64,
        mode,
        resolve,
    });

    let child_rights = if want_dir {
        parent_rights
    } else {
        let mut r = Rights::NONE;
        if want_read {
            r = r.union(Rights::FS_READ);
        }
        if want_write || want_trunc || want_append {
            r = r.union(Rights::FS_WRITE);
        }
        if parent_rights.contains(Rights::FS_STAT) {
            r = r.union(Rights::FS_STAT);
        }
        r.intersection(parent_rights)
    };

    let raw_dir_fd = dir_fd.as_raw_fd();
    let resources = IoOpResources::OpenAt2 {
        _dir_fd: dir_fd,
        _path: cpath,
        _how: how,
        child_rights,
        is_dir: want_dir,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(dir_handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::OpenAt2 { _path, _how, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_path`, `_how`, and `_dir_fd` stay pinned in `in_flight` until CQE.
            unsafe { ring.push_openat2(raw_dir_fd, _path.as_ptr(), &raw const **_how, io_id) }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

fn handle_guest_fs_read(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let fd = match caps.lock().unwrap().get_stream_fd(handle, Rights::FS_READ) {
        Ok(fd) => fd,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    }
    if !validate_guest_range(caller, sqe.ptr, len) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }
    if len == 0 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: 0,
            aux: 0,
        }));
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    };
    let raw_fd = fd.as_raw_fd();
    let offset = sqe.arg;
    let buf = vec![0u8; len].into_boxed_slice();
    let resources = IoOpResources::Read {
        _fd: fd,
        buf,
        dst_ptr: sqe.ptr,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::Read { buf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `buf` and `_fd` remain pinned in `in_flight` until CQE.
            unsafe { ring.push_read(raw_fd, buf.as_mut_ptr(), len as u32, offset, io_id) }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

fn handle_guest_fs_write(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let fd = match caps.lock().unwrap().get_stream_fd(handle, Rights::FS_WRITE) {
        Ok(fd) => fd,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let len = sqe.len as usize;
    if len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    }
    if !validate_guest_range(caller, sqe.ptr, len) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    };
    caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    if len == 0 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: 0,
            aux: 0,
        }));
    }
    let raw_fd = fd.as_raw_fd();
    let offset = sqe.arg;
    let buf = bytes.into_boxed_slice();
    let resources = IoOpResources::Write { _fd: fd, _buf: buf };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::Write { _buf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_buf` and `_fd` remain pinned in `in_flight` until CQE.
            unsafe { ring.push_write(raw_fd, _buf.as_ptr(), len as u32, offset, io_id) }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

fn handle_guest_fs_stat(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let path_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let path_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if out_len < FS_STAT_RECORD_SIZE {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: FS_STAT_RECORD_SIZE as u32,
        }));
    }
    if !validate_guest_range(caller, out_ptr, FS_STAT_RECORD_SIZE) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }

    let base_handle = CapHandle::from_raw(sqe.handle);
    let (base_fd, is_dir) = match caps.lock().unwrap().get_fs_fd(base_handle, Rights::FS_STAT) {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };

    let (parent_fd, cpath, at_flags) = if path_len == 0 {
        (None, CString::new("").unwrap(), libc::AT_EMPTY_PATH as u32)
    } else {
        if !is_dir {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            }));
        }
        if path_len > MAX_FS_PATH_BYTES {
            return Ok(Some(os_errno_to_cqe(sqe.user_data, libc::ENAMETOOLONG)));
        }
        caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        let Some(path_bytes) = read_guest_bytes_checked(caller, path_ptr, path_len) else {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            }));
        };
        if (sqe.flags & FS_STAT_NOFOLLOW) != 0 {
            let (pfd, leaf) = match resolve_parent_beneath(base_fd.as_raw_fd(), &path_bytes) {
                Ok(v) => v,
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
            (pfd, leaf, libc::AT_SYMLINK_NOFOLLOW as u32)
        } else {
            // Validate confinement directly from `base_fd` via
            // `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | O_PATH)` so valid
            // intra-jail symlinks (e.g. `sub/link -> ../ok.txt`) resolve cleanly while
            // any escaping symlink is rejected with `EXDEV`.
            let full_cpath = match validate_guest_rel_path(&path_bytes) {
                Ok(p) => p,
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
            let how = OpenHow {
                flags: (libc::O_PATH | libc::O_CLOEXEC) as u64,
                mode: 0,
                resolve: dir_resolve_flag(base_fd.as_raw_fd()) | RESOLVE_NO_MAGICLINKS,
            };
            let resolved = match crate::io::openat2_raw(base_fd.as_raw_fd(), &full_cpath, &how) {
                Ok(fd) => fd,
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
            let target_fd = resolved.as_raw_fd();
            // SAFETY: `libc::statx` is POD and zero-initialized before kernel fill.
            let statx: Box<libc::statx> = Box::new(unsafe { std::mem::zeroed() });
            let empty = CString::new("").unwrap();
            let resources = IoOpResources::Statx {
                _base_fd: base_fd,
                _parent_fd: Some(resolved),
                _path: empty,
                statx,
                dst_ptr: out_ptr,
            };
            return match submit_worker_io(
                ring_state,
                caps,
                sqe.user_data,
                Some(base_handle),
                None,
                resources,
                |ring, res, io_id| {
                    let IoOpResources::Statx { _path, statx, .. } = res else {
                        unreachable!()
                    };
                    // SAFETY: `_path`, `statx`, and `_parent_fd` stay pinned until CQE.
                    unsafe {
                        ring.push_statx(
                            target_fd,
                            _path.as_ptr(),
                            libc::AT_EMPTY_PATH as u32,
                            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
                            &raw mut **statx,
                            io_id,
                        )
                    }
                },
            ) {
                Ok(()) => Ok(None),
                Err(cqe) => Ok(Some(cqe)),
            };
        }
    };

    let target_fd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    // SAFETY: `libc::statx` is POD and zero-initialized before kernel fill.
    let statx: Box<libc::statx> = Box::new(unsafe { std::mem::zeroed() });
    let resources = IoOpResources::Statx {
        _base_fd: base_fd,
        _parent_fd: parent_fd,
        _path: cpath,
        statx,
        dst_ptr: out_ptr,
    };
    match submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(base_handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::Statx { _path, statx, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_path`, `statx`, and directory fd stay pinned until CQE.
            unsafe {
                ring.push_statx(
                    target_fd,
                    _path.as_ptr(),
                    at_flags,
                    libc::STATX_BASIC_STATS | libc::STATX_BTIME,
                    &raw mut **statx,
                    io_id,
                )
            }
        },
    ) {
        Ok(()) => Ok(None),
        Err(cqe) => Ok(Some(cqe)),
    }
}

fn handle_guest_fs_readdir(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let dir_handle = CapHandle::from_raw(sqe.handle);
    let (dir_fd, _) = match caps.lock().unwrap().get_dir_fd(dir_handle, Rights::FS_READ) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    let len = sqe.len as usize;
    if len == 0 || len > MAX_IO_CHUNK_BYTES {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: if len == 0 { RING_EINVAL } else { RING_ELIMIT },
            aux: 0,
        });
    }
    if !validate_guest_range(caller, sqe.ptr, len) {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(len) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    };
    let user_data = sqe.user_data;
    let dst_ptr = sqe.ptr;
    let cookie = sqe.arg;
    submit_blocking_io(
        ring_state,
        BlockingPoolKind::Fs,
        user_data,
        Some(dir_handle),
        move || match read_dir_entries(dir_fd.as_raw_fd(), cookie, len) {
            Ok((data, count)) => {
                let n = data.len() as i32;
                CompletedIo::CopyBytes {
                    user_data,
                    dst_ptr,
                    data,
                    status: n,
                    aux: count,
                    _buf_guard: Some(buf_guard),
                }
            }
            Err(neg_needed) if neg_needed < 0 => CompletedIo::Cqe(GuestCqe {
                user_data,
                status: RING_EBUFFER_TOO_SMALL,
                aux: (-neg_needed) as u32,
            }),
            Err(errno) => CompletedIo::Cqe(os_errno_to_cqe(user_data, errno)),
        },
    )
    .err()
}

fn handle_guest_fs_mkdir(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let (base_fd, _) = match caps
        .lock()
        .unwrap()
        .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_CREATE)
    {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let (parent_fd, leaf) = match resolve_parent_beneath(base_fd.as_raw_fd(), &path_bytes) {
        Ok(v) => v,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let target_fd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    let m = (sqe.arg as u32) & 0o777;
    let mode = if m == 0 { 0o755 } else { m };
    let resources = IoOpResources::MkdirAt {
        _base_fd: base_fd,
        _parent_fd: parent_fd,
        _leaf: leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::MkdirAt { _leaf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_leaf` and directory fds stay pinned in `in_flight` until CQE.
            unsafe { ring.push_mkdirat(target_fd, _leaf.as_ptr(), mode, io_id) }
        },
    )
    .err())
}

fn handle_guest_fs_rename(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    if sqe.len != 16 || sqe.arg > u64::from(u32::MAX) {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let old_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let old_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let new_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let new_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if old_len == 0 || old_len > MAX_FS_PATH_BYTES || new_len == 0 || new_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if old_len == 0 || new_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }

    let (old_base, new_base) = {
        let table = caps.lock().unwrap();
        let old_fd = match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE) {
            Ok((fd, _)) => fd,
            Err(e) => {
                return Ok(Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                }));
            }
        };
        let new_fd = match table.get_dir_fd(
            CapHandle::from_raw(sqe.arg as u32),
            Rights::FS_CREATE.union(Rights::FS_DELETE),
        ) {
            Ok((fd, _)) => fd,
            Err(e) => {
                return Ok(Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                }));
            }
        };
        (old_fd, new_fd)
    };
    caller.consume_fuel(
        old_len
            .saturating_add(new_len)
            .div_ceil(FUEL_BYTES_PER_UNIT)
            .max(1) as u64,
    )?;
    let (Some(old_bytes), Some(new_bytes)) = (
        read_guest_bytes_checked(caller, old_ptr, old_len),
        read_guest_bytes_checked(caller, new_ptr, new_len),
    ) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let (old_parent, old_leaf) = match resolve_parent_beneath(old_base.as_raw_fd(), &old_bytes) {
        Ok(v) => v,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let (new_parent, new_leaf) = match resolve_parent_beneath(new_base.as_raw_fd(), &new_bytes) {
        Ok(v) => v,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let old_dfd = old_parent
        .as_ref()
        .map_or(old_base.as_raw_fd(), |f| f.as_raw_fd());
    let new_dfd = new_parent
        .as_ref()
        .map_or(new_base.as_raw_fd(), |f| f.as_raw_fd());
    let resources = IoOpResources::RenameAt {
        _old_base: old_base,
        _old_parent: old_parent,
        _old_leaf: old_leaf,
        _new_base: new_base,
        _new_parent: new_parent,
        _new_leaf: new_leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::RenameAt {
                _old_leaf,
                _new_leaf,
                ..
            } = res
            else {
                unreachable!()
            };
            // SAFETY: Both leaf CStrings and dir fds stay pinned in `in_flight` until CQE.
            unsafe {
                ring.push_renameat(
                    old_dfd,
                    _old_leaf.as_ptr(),
                    new_dfd,
                    _new_leaf.as_ptr(),
                    0,
                    io_id,
                )
            }
        },
    )
    .err())
}

fn handle_guest_fs_unlink(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let (base_fd, _) = match caps
        .lock()
        .unwrap()
        .get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_DELETE)
    {
        Ok(v) => v,
        Err(e) => {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            }));
        }
    };
    let path_len = sqe.len as usize;
    if path_len == 0 || path_len > MAX_FS_PATH_BYTES {
        return Ok(Some(os_errno_to_cqe(
            sqe.user_data,
            if path_len == 0 {
                libc::EINVAL
            } else {
                libc::ENAMETOOLONG
            },
        )));
    }
    caller.consume_fuel(path_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(path_bytes) = read_guest_bytes_checked(caller, sqe.ptr, path_len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let (parent_fd, leaf) = match resolve_parent_beneath(base_fd.as_raw_fd(), &path_bytes) {
        Ok(v) => v,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let target_fd = parent_fd
        .as_ref()
        .map_or(base_fd.as_raw_fd(), |f| f.as_raw_fd());
    let unlink_flags = if (sqe.flags & FS_UNLINK_DIR) != 0 {
        libc::AT_REMOVEDIR as u32
    } else {
        0
    };
    let resources = IoOpResources::UnlinkAt {
        _base_fd: base_fd,
        _parent_fd: parent_fd,
        _leaf: leaf,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(CapHandle::from_raw(sqe.handle)),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::UnlinkAt { _leaf, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_leaf` and directory fds stay pinned in `in_flight` until CQE.
            unsafe { ring.push_unlinkat(target_fd, _leaf.as_ptr(), unlink_flags, io_id) }
        },
    )
    .err())
}

fn handle_guest_fs_fsync(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _) = match caps.lock().unwrap().get_fs_fd(handle, Rights::FS_WRITE) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    let raw_fd = fd.as_raw_fd();
    let sync_flags = if (sqe.flags & FS_FSYNC_DATA) != 0 {
        IORING_FSYNC_DATASYNC
    } else {
        0
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::Fsync { _fd: fd },
        |ring, _, io_id| ring.push_fsync(raw_fd, sync_flags, io_id),
    )
    .err()
}

fn handle_guest_net_socket(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let family_code = sqe.flags & 0xff;
    let type_code = sqe.flags & 0xff00;
    let domain = match family_code {
        NET_AF_INET => libc::AF_INET,
        NET_AF_INET6 => libc::AF_INET6,
        NET_AF_UNIX => libc::AF_UNIX,
        _ => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    let sock_type = match type_code {
        NET_SOCK_STREAM => libc::SOCK_STREAM,
        NET_SOCK_DGRAM => libc::SOCK_DGRAM,
        _ => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    let rights = {
        let table = caps.lock().unwrap();
        let policy = table.net_policy();
        if !policy.allows_socket(domain, sock_type) {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EPERM,
                aux: 0,
            });
        }
        let mut r = Rights::NET_SEND
            .union(Rights::NET_RECV)
            .union(Rights::NET_CTL);
        match (domain, sock_type) {
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM) => {
                if policy.allow_tcp_listen {
                    r = r.union(Rights::NET_BIND).union(Rights::NET_ACCEPT);
                }
                if policy.allow_tcp_connect {
                    r = r.union(Rights::NET_CONNECT);
                }
            }
            (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM) => {
                r = r.union(Rights::NET_BIND).union(Rights::NET_CONNECT);
            }
            (libc::AF_UNIX, _) => {
                r = r
                    .union(Rights::NET_BIND)
                    .union(Rights::NET_ACCEPT)
                    .union(Rights::NET_CONNECT);
            }
            _ => {}
        }
        r
    };
    let protocol = match (domain, sock_type, sqe.arg) {
        (_, _, 0) => 0,
        (libc::AF_INET | libc::AF_INET6, libc::SOCK_STREAM, p) if p == libc::IPPROTO_TCP as u64 => {
            libc::IPPROTO_TCP
        }
        (libc::AF_INET | libc::AF_INET6, libc::SOCK_DGRAM, p) if p == libc::IPPROTO_UDP as u64 => {
            libc::IPPROTO_UDP
        }
        _ => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    // Keep sockets blocking (`SOCK_CLOEXEC` only, no `SOCK_NONBLOCK`) so Linux
    // `io_uring` internally arms poll and completes `CONNECT`/`ACCEPT`/`SEND`/`RECV`
    // asynchronously instead of immediately returning `-EAGAIN`/`-EINPROGRESS`.
    let os_type = sock_type | libc::SOCK_CLOEXEC;
    let resources = IoOpResources::Socket {
        domain,
        sock_type,
        rights,
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        None,
        None,
        resources,
        |ring, _, io_id| ring.push_socket(domain, os_type, protocol, io_id),
    )
    .err()
}

/// Ensures an unbound IPv4/IPv6 UDP (`SOCK_DGRAM`) socket cannot silently auto-bind
/// to `0.0.0.0:ephemeral` / `[::]:ephemeral` in violation of `NetPolicy::allows_ip_bind`.
fn ensure_udp_bound_within_policy(
    caps: &Arc<Mutex<CapTable>>,
    handle: CapHandle,
    raw_fd: RawFd,
    domain: i32,
    sock_type: i32,
    bound: bool,
) -> Result<(), i32> {
    if bound
        || sock_type != libc::SOCK_DGRAM
        || (domain != libc::AF_INET && domain != libc::AF_INET6)
    {
        return Ok(());
    }
    let (unspec_ip, loopback_ip) = if domain == libc::AF_INET {
        (
            std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        )
    } else {
        (
            std::net::IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED),
            std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
        )
    };
    let (allows_unspec, allows_loopback) = {
        let table = caps.lock().unwrap();
        let pol = table.net_policy();
        (
            pol.allows_ip_bind(false, unspec_ip, 0),
            pol.allows_ip_bind(false, loopback_ip, 0),
        )
    };
    if allows_unspec {
        caps.lock().unwrap().mark_socket_bound(handle);
        return Ok(());
    }
    if !allows_loopback {
        return Err(libc::EPERM);
    }
    // Explicitly bind to loopback:0 so Linux cannot auto-bind to wildcard `0.0.0.0` / `::`.
    let rc = if domain == libc::AF_INET {
        let sa = libc::sockaddr_in {
            sin_family: libc::AF_INET as libc::sa_family_t,
            sin_port: 0,
            sin_addr: libc::in_addr {
                s_addr: u32::from_ne_bytes([127, 0, 0, 1]),
            },
            sin_zero: [0; 8],
        };
        // SAFETY: Valid IPv4 socket fd and initialized `sockaddr_in`.
        unsafe {
            libc::bind(
                raw_fd,
                (&raw const sa).cast::<libc::sockaddr>(),
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        }
    } else {
        let sa = libc::sockaddr_in6 {
            sin6_family: libc::AF_INET6 as libc::sa_family_t,
            sin6_port: 0,
            sin6_flowinfo: 0,
            sin6_addr: libc::in6_addr {
                s6_addr: std::net::Ipv6Addr::LOCALHOST.octets(),
            },
            sin6_scope_id: 0,
        };
        // SAFETY: Valid IPv6 socket fd and initialized `sockaddr_in6`.
        unsafe {
            libc::bind(
                raw_fd,
                (&raw const sa).cast::<libc::sockaddr>(),
                std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
            )
        }
    };
    if rc < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    caps.lock().unwrap().mark_socket_bound(handle);
    Ok(())
}

fn handle_guest_net_bind(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> GuestCqe {
    let addr_len = sqe.len as usize;
    if addr_len == 0 || addr_len > MAX_SOCKADDR_WIRE_BYTES {
        return GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        };
    }
    let Some(addr_bytes) = read_guest_bytes_checked(caller, sqe.ptr, addr_len) else {
        return GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        };
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return os_errno_to_cqe(sqe.user_data, errno),
    };
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _unix_parent) = {
        let table = caps.lock().unwrap();
        let (fd, _domain, sock_type, _bound) = match table.get_socket(handle, Rights::NET_BIND) {
            Ok(v) => v,
            Err(e) => {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                };
            }
        };
        let unix_parent =
            match decoded.check_bind(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EPERM,
                        aux: 0,
                    };
                }
                Err(errno) => return os_errno_to_cqe(sqe.user_data, errno),
            };
        (fd, unix_parent)
    };
    // SAFETY: Valid owned socket fd, pinned `_unix_parent` (if prefix-confined AF_UNIX),
    // and initialized `sockaddr_storage` of length `decoded.len`.
    let rc = unsafe {
        libc::bind(
            fd.as_raw_fd(),
            (&raw const decoded.storage).cast::<libc::sockaddr>(),
            decoded.len,
        )
    };
    if rc < 0 {
        os_errno_to_cqe(
            sqe.user_data,
            io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO),
        )
    } else {
        caps.lock().unwrap().mark_socket_bound(handle);
        GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux: 0,
        }
    }
}

fn handle_guest_net_listen(caps: &Arc<Mutex<CapTable>>, sqe: &GuestSqe) -> GuestCqe {
    let (fd, bound) = match caps
        .lock()
        .unwrap()
        .get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_ACCEPT)
    {
        Ok((fd, _, _, bound)) => (fd, bound),
        Err(e) => {
            return GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            };
        }
    };
    if !bound {
        return GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        };
    }
    let backlog = if sqe.arg == 0 {
        128
    } else {
        (sqe.arg.min(4096)) as i32
    };
    // SAFETY: Valid owned socket fd.
    let rc = unsafe { libc::listen(fd.as_raw_fd(), backlog) };
    if rc < 0 {
        os_errno_to_cqe(
            sqe.user_data,
            io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO),
        )
    } else {
        GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux: 0,
        }
    }
}

fn handle_guest_net_accept(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, domain, sock_type, _bound) =
        match caps.lock().unwrap().get_socket(handle, Rights::NET_ACCEPT) {
            Ok(v) => v,
            Err(e) => {
                return Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                });
            }
        };
    let raw_fd = fd.as_raw_fd();
    let accept_flags = libc::SOCK_CLOEXEC as u32;
    let multishot = (sqe.flags & NET_ACCEPT_MULTISHOT) != 0;
    if multishot {
        let resources = IoOpResources::MultishotAccept {
            _fd: fd,
            domain,
            sock_type,
        };
        return submit_worker_io(
            ring_state,
            caps,
            sqe.user_data,
            Some(handle),
            None,
            resources,
            |ring, _, io_id| {
                // SAFETY: Multishot accept passes null addr/addrlen and `_fd` stays pinned.
                unsafe {
                    ring.push_accept(
                        raw_fd,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        accept_flags,
                        true,
                        io_id,
                    )
                }
            },
        )
        .err();
    }
    if sqe.len > 0 && !validate_guest_range(caller, sqe.ptr, sqe.len as usize) {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    // SAFETY: `sockaddr_storage` is POD.
    let addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
    let addr_len = Box::new(std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t);
    let resources = IoOpResources::Accept {
        _fd: fd,
        domain,
        sock_type,
        addr,
        addr_len,
        dst_addr_ptr: sqe.ptr,
        dst_addr_cap: sqe.len,
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::Accept { addr, addr_len, .. } = res else {
                unreachable!()
            };
            // SAFETY: `addr`, `addr_len`, and `_fd` remain pinned in `in_flight` until CQE.
            unsafe {
                ring.push_accept(
                    raw_fd,
                    (&raw mut **addr).cast::<libc::sockaddr>(),
                    &raw mut **addr_len,
                    accept_flags,
                    false,
                    io_id,
                )
            }
        },
    )
    .err()
}

fn handle_guest_net_connect(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let addr_len = sqe.len as usize;
    if addr_len == 0 || addr_len > MAX_SOCKADDR_WIRE_BYTES {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(addr_bytes) = read_guest_bytes_checked(caller, sqe.ptr, addr_len) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
    };
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, domain, sock_type, bound, unix_parent) = {
        let table = caps.lock().unwrap();
        let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_CONNECT) {
            Ok(v) => v,
            Err(e) => {
                return Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                });
            }
        };
        let unix_parent =
            match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return Some(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EPERM,
                        aux: 0,
                    });
                }
                Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
            };
        (fd, domain, sock_type, bound, unix_parent)
    };
    let raw_fd = fd.as_raw_fd();
    if let Err(errno) =
        ensure_udp_bound_within_policy(caps, handle, raw_fd, domain, sock_type, bound)
    {
        return Some(os_errno_to_cqe(sqe.user_data, errno));
    }
    let addr_len = decoded.len;
    let resources = IoOpResources::Connect {
        _fd: fd,
        _unix_parent: unix_parent,
        _addr: Box::new(decoded.storage),
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        resources,
        |ring, res, io_id| {
            let IoOpResources::Connect { _addr, .. } = res else {
                unreachable!()
            };
            // SAFETY: `_addr`, `_unix_parent`, and `_fd` remain pinned in `in_flight` until CQE.
            unsafe {
                ring.push_connect(
                    raw_fd,
                    (&raw const **_addr).cast::<libc::sockaddr>(),
                    addr_len,
                    io_id,
                )
            }
        },
    )
    .err()
}

fn handle_guest_net_send(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<Option<GuestCqe>, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
    if !with_addr {
        let (fd, _, _, _) = match caps.lock().unwrap().get_socket(handle, Rights::NET_SEND) {
            Ok(v) => v,
            Err(e) => {
                return Ok(Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                }));
            }
        };
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            }));
        }
        if !validate_guest_range(caller, sqe.ptr, len) {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            }));
        }
        let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(len) else {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            }));
        };
        caller.consume_fuel(len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, len) else {
            return Ok(Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            }));
        };
        let raw_fd = fd.as_raw_fd();
        let buf = bytes.into_boxed_slice();
        let resources = IoOpResources::Send { _fd: fd, _buf: buf };
        return Ok(submit_worker_io(
            ring_state,
            caps,
            sqe.user_data,
            Some(handle),
            Some(buf_guard),
            resources,
            |ring, res, io_id| {
                let IoOpResources::Send { _buf, .. } = res else {
                    unreachable!()
                };
                // SAFETY: `_buf` and `_fd` remain pinned in `in_flight` until CQE.
                unsafe {
                    ring.push_send(
                        raw_fd,
                        _buf.as_ptr(),
                        len as u32,
                        libc::MSG_NOSIGNAL as u32,
                        io_id,
                    )
                }
            },
        )
        .err());
    }

    // Unconnected `sendto` via 16-byte `[addr_ptr, addr_len, data_ptr, data_len]` descriptor.
    if sqe.len != 16 {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let addr_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let addr_len_b = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let data_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let data_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if addr_len_b == 0 || addr_len_b > MAX_SOCKADDR_WIRE_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }));
    }
    if data_len > MAX_IO_CHUNK_BYTES {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    }
    if !validate_guest_range(caller, addr_ptr, addr_len_b)
        || !validate_guest_range(caller, data_ptr, data_len)
    {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(data_len) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        }));
    };
    caller.consume_fuel(data_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let (Some(addr_bytes), Some(data_bytes)) = (
        read_guest_bytes_checked(caller, addr_ptr, addr_len_b),
        read_guest_bytes_checked(caller, data_ptr, data_len),
    ) else {
        return Ok(Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        }));
    };
    let mut decoded = match decode_sockaddr_wire(&addr_bytes) {
        Ok(d) => d,
        Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
    };
    let (fd, domain, sock_type, bound, unix_parent) = {
        let table = caps.lock().unwrap();
        let (fd, domain, sock_type, bound) = match table.get_socket(handle, Rights::NET_SEND) {
            Ok(v) => v,
            Err(e) => {
                return Ok(Some(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                }));
            }
        };
        let unix_parent =
            match decoded.check_connect(table.net_policy(), sock_type == libc::SOCK_STREAM) {
                Ok(p) => p,
                Err(libc::EPERM) | Err(libc::EACCES) | Err(libc::ELOOP) => {
                    return Ok(Some(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EPERM,
                        aux: 0,
                    }));
                }
                Err(errno) => return Ok(Some(os_errno_to_cqe(sqe.user_data, errno))),
            };
        (fd, domain, sock_type, bound, unix_parent)
    };
    let raw_fd = fd.as_raw_fd();
    if let Err(errno) =
        ensure_udp_bound_within_policy(caps, handle, raw_fd, domain, sock_type, bound)
    {
        return Ok(Some(os_errno_to_cqe(sqe.user_data, errno)));
    }
    let sa_len = decoded.len;
    // SAFETY: `iovec` and `msghdr` are POD and wired to stable heap allocations in `push_fn`.
    let iov = Box::new(unsafe { std::mem::zeroed::<libc::iovec>() });
    let msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
    let resources = IoOpResources::SendMsg {
        _fd: fd,
        _unix_parent: unix_parent,
        _addr: Box::new(decoded.storage),
        _buf: data_bytes.into_boxed_slice(),
        _iov: iov,
        _msg: msg,
    };
    Ok(submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::SendMsg {
                _addr,
                _buf,
                _iov,
                _msg,
                ..
            } = res
            else {
                unreachable!()
            };
            _iov.iov_base = _buf.as_mut_ptr().cast::<libc::c_void>();
            _iov.iov_len = _buf.len();
            _msg.msg_name = (&raw mut **_addr).cast::<libc::c_void>();
            _msg.msg_namelen = sa_len;
            _msg.msg_iov = &raw mut **_iov;
            _msg.msg_iovlen = 1;
            // SAFETY: All inner allocations are heap-pinned in `in_flight` until CQE.
            unsafe {
                ring.push_sendmsg(raw_fd, &raw const **_msg, libc::MSG_NOSIGNAL as u32, io_id)
            }
        },
    )
    .err())
}

fn handle_guest_net_recv(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _, _, _) = match caps.lock().unwrap().get_socket(handle, Rights::NET_RECV) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    let raw_fd = fd.as_raw_fd();
    let with_addr = (sqe.flags & NET_MSG_ADDR) != 0;
    if !with_addr {
        let len = sqe.len as usize;
        if len > MAX_IO_CHUNK_BYTES {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        if !validate_guest_range(caller, sqe.ptr, len) {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        }
        let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(len) else {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        };
        let buf = vec![0u8; len].into_boxed_slice();
        let resources = IoOpResources::Recv {
            _fd: fd,
            buf,
            dst_ptr: sqe.ptr,
        };
        return submit_worker_io(
            ring_state,
            caps,
            sqe.user_data,
            Some(handle),
            Some(buf_guard),
            resources,
            |ring, res, io_id| {
                let IoOpResources::Recv { buf, .. } = res else {
                    unreachable!()
                };
                // SAFETY: `buf` and `_fd` remain pinned in `in_flight` until CQE.
                unsafe { ring.push_recv(raw_fd, buf.as_mut_ptr(), len as u32, 0, io_id) }
            },
        )
        .err();
    }

    if sqe.len != 16 {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let addr_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let addr_cap = u32::from_le_bytes(desc[4..8].try_into().unwrap());
    let data_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let data_cap = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if data_cap > MAX_IO_CHUNK_BYTES {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    }
    if !validate_guest_range(caller, addr_ptr, addr_cap as usize)
        || !validate_guest_range(caller, data_ptr, data_cap)
    {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(data_cap) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    };
    // SAFETY: `sockaddr_storage`, `iovec`, `msghdr` are POD.
    let addr = Box::new(unsafe { std::mem::zeroed::<libc::sockaddr_storage>() });
    let iov = Box::new(unsafe { std::mem::zeroed::<libc::iovec>() });
    let msg = Box::new(unsafe { std::mem::zeroed::<libc::msghdr>() });
    let buf = vec![0u8; data_cap].into_boxed_slice();
    let resources = IoOpResources::RecvMsg {
        _fd: fd,
        addr,
        buf,
        _iov: iov,
        msg,
        dst_addr_ptr: addr_ptr,
        dst_addr_cap: addr_cap,
        dst_data_ptr: data_ptr,
    };
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        Some(buf_guard),
        resources,
        |ring, res, io_id| {
            let IoOpResources::RecvMsg {
                addr,
                buf,
                _iov,
                msg,
                ..
            } = res
            else {
                unreachable!()
            };
            _iov.iov_base = buf.as_mut_ptr().cast::<libc::c_void>();
            _iov.iov_len = buf.len();
            msg.msg_name = (&raw mut **addr).cast::<libc::c_void>();
            msg.msg_namelen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            msg.msg_iov = &raw mut **_iov;
            msg.msg_iovlen = 1;
            // SAFETY: All buffers remain heap-pinned in `in_flight` until CQE.
            unsafe { ring.push_recvmsg(raw_fd, &raw mut **msg, 0, io_id) }
        },
    )
    .err()
}

fn handle_guest_net_shutdown(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let how = match sqe.flags {
        NET_SHUT_RD => libc::SHUT_RD,
        NET_SHUT_WR => libc::SHUT_WR,
        NET_SHUT_RDWR => libc::SHUT_RDWR,
        _ => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    let handle = CapHandle::from_raw(sqe.handle);
    let (fd, _, _, _) = match caps.lock().unwrap().get_socket(handle, Rights::NET_CTL) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    let raw_fd = fd.as_raw_fd();
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::Shutdown { _fd: fd },
        |ring, _, io_id| ring.push_shutdown(raw_fd, how, io_id),
    )
    .err()
}

fn map_net_sockopt(opt_id: u64) -> Option<(i32, i32)> {
    match opt_id {
        NET_OPT_REUSEADDR => Some((libc::SOL_SOCKET, libc::SO_REUSEADDR)),
        NET_OPT_NODELAY => Some((libc::IPPROTO_TCP, libc::TCP_NODELAY)),
        NET_OPT_KEEPALIVE => Some((libc::SOL_SOCKET, libc::SO_KEEPALIVE)),
        NET_OPT_REUSEPORT => Some((libc::SOL_SOCKET, libc::SO_REUSEPORT)),
        NET_OPT_RCVBUF => Some((libc::SOL_SOCKET, libc::SO_RCVBUF)),
        NET_OPT_SNDBUF => Some((libc::SOL_SOCKET, libc::SO_SNDBUF)),
        NET_OPT_IPV6_V6ONLY => Some((libc::IPPROTO_IPV6, libc::IPV6_V6ONLY)),
        NET_OPT_BROADCAST => Some((libc::SOL_SOCKET, libc::SO_BROADCAST)),
        _ => None,
    }
}

fn handle_guest_net_sockopt(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> GuestCqe {
    let (fd, _, _, _) = match caps
        .lock()
        .unwrap()
        .get_socket(CapHandle::from_raw(sqe.handle), Rights::NET_CTL)
    {
        Ok(v) => v,
        Err(e) => {
            return GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            };
        }
    };
    match sqe.flags {
        NET_SOCKOPT_SET => {
            let Some((level, optname)) = map_net_sockopt(sqe.arg) else {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                };
            };
            if sqe.len != 4 {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                };
            }
            let Some(bytes) = read_guest_bytes_checked(caller, sqe.ptr, 4) else {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                };
            };
            let val = i32::from_le_bytes(bytes.try_into().unwrap());
            // SAFETY: Valid socket fd and 4-byte `i32` option value.
            let rc = unsafe {
                libc::setsockopt(
                    fd.as_raw_fd(),
                    level,
                    optname,
                    (&raw const val).cast::<libc::c_void>(),
                    std::mem::size_of::<i32>() as libc::socklen_t,
                )
            };
            if rc < 0 {
                os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                )
            } else {
                GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_OK,
                    aux: 0,
                }
            }
        }
        NET_SOCKOPT_GET => {
            let Some((level, optname)) = map_net_sockopt(sqe.arg) else {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                };
            };
            if sqe.len != 4 {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                };
            }
            if !validate_guest_range(caller, sqe.ptr, 4) {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                };
            }
            let mut val: i32 = 0;
            let mut optlen = std::mem::size_of::<i32>() as libc::socklen_t;
            // SAFETY: Valid socket fd and writable `i32` buffer.
            let rc = unsafe {
                libc::getsockopt(
                    fd.as_raw_fd(),
                    level,
                    optname,
                    (&raw mut val).cast::<libc::c_void>(),
                    &raw mut optlen,
                )
            };
            if rc < 0 {
                os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                )
            } else if caller.write_bytes(sqe.ptr, &val.to_le_bytes()).is_err() {
                GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                }
            } else {
                GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_OK,
                    aux: 4,
                }
            }
        }
        NET_SOCKOPT_LOCAL_ADDR | NET_SOCKOPT_PEER_ADDR => {
            if !validate_guest_range(caller, sqe.ptr, sqe.len as usize) {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                };
            }
            // SAFETY: `sockaddr_storage` is POD.
            let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
            let mut slen = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            let rc = if sqe.flags == NET_SOCKOPT_LOCAL_ADDR {
                // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                unsafe {
                    libc::getsockname(
                        fd.as_raw_fd(),
                        (&raw mut storage).cast::<libc::sockaddr>(),
                        &raw mut slen,
                    )
                }
            } else {
                // SAFETY: Valid socket fd and writable `sockaddr_storage`.
                unsafe {
                    libc::getpeername(
                        fd.as_raw_fd(),
                        (&raw mut storage).cast::<libc::sockaddr>(),
                        &raw mut slen,
                    )
                }
            };
            if rc < 0 {
                return os_errno_to_cqe(
                    sqe.user_data,
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EIO),
                );
            }
            let wire = encode_sockaddr_wire(&storage, slen);
            if wire.len() > sqe.len as usize {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: wire.len() as u32,
                };
            }
            if caller.write_bytes(sqe.ptr, &wire).is_err() {
                return GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                };
            }
            GuestCqe {
                user_data: sqe.user_data,
                status: RING_OK,
                aux: wire.len() as u32,
            }
        }
        _ => GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        },
    }
}

fn handle_guest_dns_resolve(
    caller: &HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    if !caps.lock().unwrap().net_policy().allow_dns {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    if sqe.len != 16 || sqe.arg > u64::from(u16::MAX) {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 16) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let host_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let host_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    if host_len == 0 || host_len > 255 || out_len == 0 || out_len > 65_536 {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(host_bytes) = read_guest_bytes_checked(caller, host_ptr, host_len) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let Ok(host_str) = String::from_utf8(host_bytes) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };
    if !validate_guest_range(caller, out_ptr, out_len) {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let Some(buf_guard) = ring_state.lock().unwrap().reserve_io_buf(out_len) else {
        return Some(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    };
    let user_data = sqe.user_data;
    let port = sqe.arg as u16;
    let family_hint = sqe.flags;
    submit_blocking_io(
        ring_state,
        BlockingPoolKind::Dns,
        user_data,
        None,
        move || match resolve_dns_blocking(&host_str, port, family_hint, out_len) {
            Ok((data, count)) => CompletedIo::CopyBytes {
                user_data,
                dst_ptr: out_ptr,
                status: data.len() as i32,
                data,
                aux: count,
                _buf_guard: Some(buf_guard),
            },
            Err(neg_needed) if neg_needed < 0 => CompletedIo::Cqe(GuestCqe {
                user_data,
                status: RING_EBUFFER_TOO_SMALL,
                aux: (-neg_needed) as u32,
            }),
            Err(errno) => CompletedIo::Cqe(os_errno_to_cqe(user_data, errno)),
        },
    )
    .err()
}

fn handle_guest_proc_info(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let table = caps.lock().unwrap();
    match sqe.flags {
        PROC_INFO_ARGV => {
            let Some(argv) = table.argv() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let mut buf = Vec::new();
            for a in argv {
                buf.extend_from_slice(a.as_bytes());
                buf.push(0);
            }
            let count = argv.len() as u32;
            drop(table);
            caller.consume_fuel(buf.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if buf.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: buf.len() as u32,
                });
            }
            if !buf.is_empty() && caller.write_bytes(sqe.ptr, &buf).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: buf.len() as i32,
                aux: count,
            })
        }
        PROC_INFO_ENV => {
            let Some(env) = table.env() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let mut buf = Vec::new();
            for (k, v) in env {
                buf.extend_from_slice(k.as_bytes());
                buf.push(b'=');
                buf.extend_from_slice(v.as_bytes());
                buf.push(0);
            }
            let count = env.len() as u32;
            drop(table);
            caller.consume_fuel(buf.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if buf.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: buf.len() as u32,
                });
            }
            if !buf.is_empty() && caller.write_bytes(sqe.ptr, &buf).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: buf.len() as i32,
                aux: count,
            })
        }
        PROC_INFO_CWD => {
            let Some(cwd) = table.cwd() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let bytes = cwd.as_bytes().to_vec();
            drop(table);
            caller.consume_fuel(bytes.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if bytes.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: bytes.len() as u32,
                });
            }
            if !bytes.is_empty() && caller.write_bytes(sqe.ptr, &bytes).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: bytes.len() as i32,
                aux: bytes.len() as u32,
            })
        }
        PROC_INFO_STDIO => {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(
                &table
                    .stdin_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            out[4..8].copy_from_slice(
                &table
                    .stdout_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            out[8..12].copy_from_slice(
                &table
                    .stderr_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            drop(table);
            if sqe.len < 12 {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: 12,
                });
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_OK,
                aux: 12,
            })
        }
        _ => Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }),
    }
}

fn parse_nul_cstrings(bytes: &[u8], max_items: usize) -> Result<Vec<CString>, ()> {
    let mut items = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let end = bytes[start..]
            .iter()
            .position(|&b| b == 0)
            .map_or(bytes.len(), |p| start + p);
        let slice = &bytes[start..end];
        if items.len() >= max_items {
            return Err(());
        }
        items.push(CString::new(slice).map_err(|_| ())?);
        start = end + 1;
    }
    Ok(items)
}

fn handle_guest_proc_spawn(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if sqe.len != 40 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 40) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let prog_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let prog_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let argv_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let argv_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    let env_ptr = u32::from_le_bytes(desc[16..20].try_into().unwrap());
    let env_len = u32::from_le_bytes(desc[20..24].try_into().unwrap()) as usize;
    let _cwd_ptr = u32::from_le_bytes(desc[24..28].try_into().unwrap());
    let cwd_len = u32::from_le_bytes(desc[28..32].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[32..36].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[36..40].try_into().unwrap()) as usize;

    if prog_len == 0 || prog_len > 4096 || argv_len > 65_536 || env_len > 65_536 || cwd_len != 0 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    if out_len < 20 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: 20,
        });
    }
    if !validate_guest_range(caller, out_ptr, 20) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let total_copy = prog_len.saturating_add(argv_len).saturating_add(env_len);
    caller.consume_fuel(total_copy.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(prog_bytes) = read_guest_bytes_checked(caller, prog_ptr, prog_len) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let Ok(prog_str) = std::str::from_utf8(&prog_bytes) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };
    let Ok(prog_cstr) = CString::new(prog_bytes.as_slice()) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };

    let pipe_stdin = (sqe.flags & PROC_SPAWN_PIPE_STDIN) != 0;
    let pipe_stdout = (sqe.flags & PROC_SPAWN_PIPE_STDOUT) != 0;
    let pipe_stderr = (sqe.flags & PROC_SPAWN_PIPE_STDERR) != 0;
    let inherit_env = (sqe.flags & PROC_SPAWN_INHERIT_ENV) != 0;
    let needed_fds =
        1 + usize::from(pipe_stdin) + usize::from(pipe_stdout) + usize::from(pipe_stderr);

    let (cwd_fd, domain_env) = {
        let table = caps.lock().unwrap();
        if !table
            .proc_policy()
            .allows_program(std::path::Path::new(prog_str))
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EPERM,
                aux: 0,
            });
        }
        if table.active_child_count() >= table.proc_policy().max_children
            || table.open_fd_count().saturating_add(needed_fds) > table.max_open_fds()
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let cwd_fd = if sqe.handle != 0 {
            match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_OPEN) {
                Ok((fd, _)) => Some(fd),
                Err(e) => {
                    return Ok(GuestCqe {
                        user_data: sqe.user_data,
                        status: cap_err_to_status(e),
                        aux: 0,
                    });
                }
            }
        } else {
            None
        };
        let dom_env = if env_len == 0 && inherit_env {
            table.env().map(|s| s.to_vec())
        } else {
            None
        };
        (cwd_fd, dom_env)
    };

    let args = if argv_len > 0 {
        let Some(argv_bytes) = read_guest_bytes_checked(caller, argv_ptr, argv_len) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        };
        match parse_nul_cstrings(&argv_bytes, 256) {
            Ok(v) => v,
            Err(()) => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        }
    } else {
        Vec::new()
    };

    let env = if env_len > 0 {
        let Some(env_bytes) = read_guest_bytes_checked(caller, env_ptr, env_len) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        };
        let parsed = match parse_nul_cstrings(&env_bytes, 256) {
            Ok(v) => v,
            Err(()) => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        };
        // Enforce `ProcPolicy::allows_env_key` on every guest-supplied `KEY=VAL` entry
        // so dynamic-loader and command-hook variables (`LD_PRELOAD`, `BASH_ENV`, `PATH`,
        // `GIT_SSH_COMMAND`, etc.) cannot defeat `allowed_programs`.
        let table = caps.lock().unwrap();
        for entry in &parsed {
            let Ok(s) = entry.to_str() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            };
            let Some((key, val)) = s.split_once('=') else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            };
            if key.is_empty() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
            if !table.proc_policy().allows_env_key(key) {
                let inherited_exact = table
                    .env()
                    .is_some_and(|env_list| env_list.iter().any(|(k, v)| k == key && v == val));
                if !inherited_exact {
                    return Ok(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EPERM,
                        aux: 0,
                    });
                }
            }
        }
        parsed
    } else if let Some(pairs) = domain_env {
        let mut out = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            if let Ok(cs) = CString::new(format!("{k}={v}")) {
                out.push(cs);
            }
        }
        out
    } else {
        Vec::new()
    };

    let spawned = match spawn_child_with_pidfd(
        &prog_cstr,
        &args,
        &env,
        cwd_fd.as_ref().map(|f| f.as_raw_fd()),
        pipe_stdin,
        pipe_stdout,
        pipe_stderr,
    ) {
        Ok(s) => s,
        Err(errno) => return Ok(os_errno_to_cqe(sqe.user_data, errno)),
    };

    let raw_pidfd = spawned.pidfd.as_raw_fd();
    let mut table = caps.lock().unwrap();
    let proc_h = match table.insert_process_fd(spawned.pidfd, spawned.pid, Rights::PROC_ALL) {
        Ok(h) => h,
        Err(e) => {
            kill_and_reap_pidfd(raw_pidfd);
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    let stdin_h = if let Some(fd) = spawned.stdin_pipe {
        match table.insert_pipe_fd(fd, Rights::FS_WRITE) {
            Ok(h) => h.raw(),
            Err(e) => {
                let _ = table.revoke(proc_h);
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                });
            }
        }
    } else {
        0
    };
    let stdout_h = if let Some(fd) = spawned.stdout_pipe {
        match table.insert_pipe_fd(fd, Rights::FS_READ) {
            Ok(h) => h.raw(),
            Err(e) => {
                if stdin_h != 0 {
                    let _ = table.revoke(CapHandle::from_raw(stdin_h));
                }
                let _ = table.revoke(proc_h);
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                });
            }
        }
    } else {
        0
    };
    let stderr_h = if let Some(fd) = spawned.stderr_pipe {
        match table.insert_pipe_fd(fd, Rights::FS_READ) {
            Ok(h) => h.raw(),
            Err(e) => {
                if stdin_h != 0 {
                    let _ = table.revoke(CapHandle::from_raw(stdin_h));
                }
                if stdout_h != 0 {
                    let _ = table.revoke(CapHandle::from_raw(stdout_h));
                }
                let _ = table.revoke(proc_h);
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: cap_err_to_status(e),
                    aux: 0,
                });
            }
        }
    } else {
        0
    };
    drop(table);

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&proc_h.raw().to_le_bytes());
    out[4..8].copy_from_slice(&(spawned.pid as u32).to_le_bytes());
    out[8..12].copy_from_slice(&stdin_h.to_le_bytes());
    out[12..16].copy_from_slice(&stdout_h.to_le_bytes());
    out[16..20].copy_from_slice(&stderr_h.to_le_bytes());
    if caller.write_bytes(out_ptr, &out).is_err() {
        let mut table = caps.lock().unwrap();
        if stdin_h != 0 {
            let _ = table.revoke(CapHandle::from_raw(stdin_h));
        }
        if stdout_h != 0 {
            let _ = table.revoke(CapHandle::from_raw(stdout_h));
        }
        if stderr_h != 0 {
            let _ = table.revoke(CapHandle::from_raw(stderr_h));
        }
        let _ = table.revoke(proc_h);
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: proc_h.raw(),
    })
}

fn handle_guest_proc_wait(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (pidfd, _pid, reaped) = match caps.lock().unwrap().get_process(handle, Rights::PROC_WAIT) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    // Fast path: already exited.
    match reap_pidfd_nonblocking(pidfd.as_raw_fd()) {
        Ok(Some(wait_status)) => {
            reaped.store(true, Ordering::SeqCst);
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_OK,
                aux: wait_status as u32,
            });
        }
        Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
        Ok(None) => {}
    }
    let raw_pidfd = pidfd.as_raw_fd();
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::ProcWait { pidfd, reaped },
        |ring, _, io_id| ring.push_poll_add(raw_pidfd, libc::POLLIN as u32, io_id),
    )
    .err()
}

fn handle_guest_proc_kill(caps: &Arc<Mutex<CapTable>>, sqe: &GuestSqe) -> GuestCqe {
    let sig = sqe.arg;
    if sig == 0 || sig > 64 {
        return GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        };
    }
    let (pidfd, _pid, _reaped) = match caps
        .lock()
        .unwrap()
        .get_process(CapHandle::from_raw(sqe.handle), Rights::PROC_KILL)
    {
        Ok(v) => v,
        Err(e) => {
            return GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            };
        }
    };
    match pidfd_send_signal(pidfd.as_raw_fd(), sig as i32) {
        Ok(()) => GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux: 0,
        },
        Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
    }
}

/// Registers the sole default-deny `"sho"` kernel capability ABI import:
/// `sho.ring_enter(sq_ptr, sq_len, cq_ptr, cq_cap, min_complete) -> i32`.
fn register_kernel_abi(
    imports: &mut Imports,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<LogBuffer>>,
    ring_state: Arc<Mutex<DomainRingState>>,
    dynamic_code: Arc<Mutex<DomainDynamicCodeState>>,
) {
    imports.add_func(
        "sho",
        "ring_enter",
        vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        vec![ValType::I32],
        move |caller, args, rets| {
            let sq_ptr = args[0].as_i32().unwrap() as u32;
            let sq_len_i = args[1].as_i32().unwrap();
            let cq_ptr = args[2].as_i32().unwrap() as u32;
            let cq_cap_i = args[3].as_i32().unwrap();
            let min_complete_i = args[4].as_i32().unwrap();

            if sq_len_i < 0
                || cq_cap_i < 0
                || min_complete_i < 0
                || min_complete_i > cq_cap_i
                || (sq_len_i as usize) > MAX_BATCH_SQES
            {
                rets[0] = Val::I32(RING_EINVAL);
                return Ok(());
            }
            let sq_len = sq_len_i as usize;
            let cq_cap = cq_cap_i as usize;
            let min_complete = min_complete_i as usize;

            let sq_bytes_len = match sq_len.checked_mul(std::mem::size_of::<GuestSqe>()) {
                Some(n) => n,
                None => {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            };
            let cq_bytes_len = match cq_cap.checked_mul(std::mem::size_of::<GuestCqe>()) {
                Some(n) => n,
                None => {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            };
            if (sq_len > 0 && !validate_guest_range(caller, sq_ptr, sq_bytes_len))
                || (cq_cap > 0 && !validate_guest_range(caller, cq_ptr, cq_bytes_len))
            {
                rets[0] = Val::I32(RING_EFAULT);
                return Ok(());
            }

            // Cap unreaped CQEs before accepting new submissions so a guest calling
            // `ring_enter(..., cq_cap=0, min_complete=0)` in a loop cannot OOM the host.
            if sq_len > 0 {
                let rs = ring_state.lock().unwrap();
                if rs.ready_cqes.len().saturating_add(sq_len.saturating_mul(2))
                    > MAX_READY_GUEST_CQES
                {
                    rets[0] = Val::I32(RING_ELIMIT);
                    return Ok(());
                }
            }

            // Charge base fuel proportional to batch size and abort immediately on trap.
            if caller.consume_fuel(sq_len.max(1) as u64).is_err() {
                rets[0] = Val::I32(RING_ECLOSED);
                return Ok(());
            }

            // Copy all submitted SQEs from guest linear memory upfront.
            let mut batch = Vec::with_capacity(sq_len);
            if sq_len > 0 {
                let Some(mem) = caller.memory(0) else {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                };
                let start = sq_ptr as usize;
                let bytes = &mem[start..start + sq_bytes_len];
                for chunk in bytes.as_chunks::<{ std::mem::size_of::<GuestSqe>() }>().0 {
                    batch.push(GuestSqe::from_le_bytes(chunk));
                }
            }

            // 1. Process newly submitted SQEs immediately (arming unfinished ones persistently).
            let mut submitted_uring_ops = false;
            for sqe in batch {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }
                let flags_ok = sqe.flags == 0
                    || (sqe.opcode == OP_MODULE_INSTANTIATE
                        && sqe.flags == MODULE_INSTANTIATE_NO_ENV)
                    || (sqe.opcode == OP_WASM_CTL
                        && (WASM_CTL_MEM_NEW..=WASM_CTL_RES_FREE).contains(&sqe.flags))
                    || (sqe.opcode == OP_FS_OPENAT && (sqe.flags & !FS_OPEN_ALL_FLAGS) == 0)
                    || (sqe.opcode == OP_FS_STAT && (sqe.flags & !FS_STAT_NOFOLLOW) == 0)
                    || (sqe.opcode == OP_FS_UNLINK && (sqe.flags & !FS_UNLINK_DIR) == 0)
                    || (sqe.opcode == OP_FS_FSYNC && (sqe.flags & !FS_FSYNC_DATA) == 0)
                    || sqe.opcode == OP_NET_SOCKET
                    || (sqe.opcode == OP_NET_ACCEPT && (sqe.flags & !NET_ACCEPT_MULTISHOT) == 0)
                    || ((sqe.opcode == OP_NET_SEND || sqe.opcode == OP_NET_RECV)
                        && (sqe.flags & !NET_MSG_ADDR) == 0)
                    || (sqe.opcode == OP_NET_SHUTDOWN && sqe.flags <= NET_SHUT_RDWR)
                    || (sqe.opcode == OP_NET_SOCKOPT
                        && (NET_SOCKOPT_SET..=NET_SOCKOPT_PEER_ADDR).contains(&sqe.flags))
                    || (sqe.opcode == OP_DNS_RESOLVE && sqe.flags <= NET_AF_INET6)
                    || (sqe.opcode == OP_PROC_INFO
                        && (PROC_INFO_ARGV..=PROC_INFO_STDIO).contains(&sqe.flags))
                    || (sqe.opcode == OP_PROC_SPAWN && (sqe.flags & !PROC_SPAWN_ALL_FLAGS) == 0);
                if !flags_ok {
                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EINVAL,
                        aux: 0,
                    });
                    continue;
                }
                match sqe.opcode {
                    OP_LOG => {
                        let Ok(cqe) = handle_guest_log(caller, &caps, &logs, &sqe) else {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_IPC_SEND => {
                        let handle = CapHandle::from_raw(sqe.handle);
                        let byte_len = sqe.len as usize;
                        // Admission check BEFORE copying guest memory.
                        let ch = {
                            let table = caps.lock().unwrap();
                            match table.get(handle, Rights::SEND) {
                                Ok(ep) if !ep.is_closed() => {
                                    let ChannelTransport::InProcess(ch) = ep.transport();
                                    Arc::clone(ch)
                                }
                                Ok(_) => {
                                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ECLOSED,
                                        aux: 0,
                                    });
                                    continue;
                                }
                                Err(_) => {
                                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        if byte_len > ch.max_bytes()
                            || !validate_guest_range(caller, sqe.ptr, byte_len)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            });
                            continue;
                        }
                        let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                        if caller.consume_fuel(fuel_units).is_err() {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                        let payload = {
                            let Some(mem) = caller.memory(0) else {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                                continue;
                            };
                            let start = sqe.ptr as usize;
                            match mem.get(start..start + byte_len) {
                                Some(slice) => slice.to_vec(),
                                None => {
                                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        match ch.try_send(payload, None) {
                            Ok(()) => {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 0,
                                });
                            }
                            Err((ChannelError::Full, payload)) => {
                                let mut rs = ring_state.lock().unwrap();
                                if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ELIMIT,
                                        aux: 0,
                                    });
                                } else {
                                    rs.pending.push(PendingGuestSqe::IpcSend {
                                        user_data: sqe.user_data,
                                        handle,
                                        channel: ch,
                                        payload,
                                    });
                                }
                            }
                            Err((ChannelError::Closed, _)) => {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ECLOSED,
                                    aux: 0,
                                });
                            }
                            Err(_) => {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                            }
                        }
                    }
                    OP_IPC_RECV => {
                        let handle = CapHandle::from_raw(sqe.handle);
                        let ch = {
                            let table = caps.lock().unwrap();
                            match table.get(handle, Rights::RECV) {
                                Ok(ep) if !ep.is_closed() => {
                                    let ChannelTransport::InProcess(ch) = ep.transport();
                                    Arc::clone(ch)
                                }
                                Ok(_) => {
                                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ECLOSED,
                                        aux: 0,
                                    });
                                    continue;
                                }
                                Err(_) => {
                                    ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        if sqe.len > i32::MAX as u32
                            || !validate_guest_range(caller, sqe.ptr, sqe.len as usize)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            });
                            continue;
                        }
                        match ch.try_recv_bounded(sqe.len as usize, None) {
                            Ok(msg) => {
                                let Ok(cqe) =
                                    finish_guest_recv_copy(caller, sqe.user_data, sqe.ptr, msg)
                                else {
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                };
                                ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                            }
                            Err(ChannelError::BufferTooSmall(needed)) => {
                                let cqe = if needed > i32::MAX as usize {
                                    GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EBUFFER_TOO_SMALL,
                                        aux: needed as u32,
                                    }
                                };
                                ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                            }
                            Err(ChannelError::Empty) => {
                                let mut rs = ring_state.lock().unwrap();
                                if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ELIMIT,
                                        aux: 0,
                                    });
                                } else {
                                    rs.pending.push(PendingGuestSqe::IpcRecv {
                                        user_data: sqe.user_data,
                                        handle,
                                        channel: ch,
                                        ptr: sqe.ptr,
                                        cap: sqe.len,
                                    });
                                }
                            }
                            Err(ChannelError::Closed) => {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ECLOSED,
                                    aux: 0,
                                });
                            }
                            Err(_) => {
                                ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                            }
                        }
                    }
                    OP_TIMEOUT => {
                        if sqe.arg == 0 {
                            ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_OK,
                                aux: 0,
                            });
                        } else {
                            let mut rs = ring_state.lock().unwrap();
                            if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ELIMIT,
                                    aux: 0,
                                });
                            } else {
                                rs.pending.push(PendingGuestSqe::Timeout {
                                    user_data: sqe.user_data,
                                    deadline: Instant::now() + Duration::from_nanos(sqe.arg),
                                    armed_in_kernel: false,
                                });
                            }
                        }
                    }
                    OP_CANCEL => {
                        let target = sqe.arg;
                        let dom_id = current_domain_id();
                        let mut cancel_io: Option<(usize, u64)> = None;
                        {
                            let mut rs = ring_state.lock().unwrap();
                            if let Some(pos) =
                                rs.pending.iter().position(|p| p.user_data() == target)
                            {
                                let removed = rs.pending.remove(pos);
                                match removed {
                                    PendingGuestSqe::IpcSend { channel, .. }
                                    | PendingGuestSqe::IpcRecv { channel, .. } => {
                                        if let Some(id) = dom_id {
                                            channel.remove_waiter(id);
                                        }
                                    }
                                    PendingGuestSqe::Timeout { .. } => {}
                                    PendingGuestSqe::AsyncIo {
                                        io_id,
                                        owner_worker,
                                        cancelled,
                                        ..
                                    } => {
                                        cancelled.store(true, Ordering::SeqCst);
                                        cancel_io = Some((owner_worker, io_id));
                                    }
                                    PendingGuestSqe::BlockingIo { cancelled, .. } => {
                                        cancelled.store(true, Ordering::SeqCst);
                                    }
                                }
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: target,
                                    status: RING_ECANCELED,
                                    aux: 0,
                                });
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 0,
                                });
                            } else {
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ENOENT,
                                    aux: 0,
                                });
                            }
                        }
                        if let Some((owner_worker, io_id)) = cancel_io {
                            cancel_worker_io(owner_worker, io_id);
                        }
                    }
                    OP_MODULE_COMPILE => {
                        let cqe =
                            match handle_guest_module_compile(caller, &caps, &dynamic_code, &sqe) {
                                Ok(cqe) => cqe,
                                Err(trap) => {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                            };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_INSTANTIATE => {
                        let cqe = match handle_guest_module_instantiate(
                            caller,
                            &caps,
                            &dynamic_code,
                            &sqe,
                        ) {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_UNLOAD => {
                        let cqe =
                            match handle_guest_module_unload(caller, &caps, &dynamic_code, &sqe) {
                                Ok(cqe) => cqe,
                                Err(trap) => {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                            };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_CALL => {
                        let cqe = match handle_guest_module_call(caller, &caps, &dynamic_code, &sqe)
                        {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_WASM_CTL => {
                        let cqe = match handle_guest_wasm_ctl(caller, &caps, &dynamic_code, &sqe) {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_CLOCK_NOW => {
                        let cqe = if sqe.len < 8 {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EINVAL,
                                aux: 0,
                            }
                        } else if !validate_guest_range(caller, sqe.ptr, 8) {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            }
                        } else {
                            let ms: i64 = match SystemTime::now().duration_since(UNIX_EPOCH) {
                                Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
                                Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
                            };
                            if let Some(mem) = caller.memory_mut(0) {
                                let start = sqe.ptr as usize;
                                mem[start..start + 8].copy_from_slice(&ms.to_le_bytes());
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 8,
                                }
                            } else {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                }
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_RANDOM_BYTES => {
                        let req_len = sqe.len as usize;
                        let cqe = if !caps.lock().unwrap().allows_random() {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EPERM,
                                aux: 0,
                            }
                        } else if req_len == 0 || req_len > MAX_RANDOM_BYTES {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EINVAL,
                                aux: 0,
                            }
                        } else if !validate_guest_range(caller, sqe.ptr, req_len) {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            }
                        } else {
                            let fuel = 1u64.saturating_add((req_len as u64).div_ceil(64));
                            if let Err(trap) = caller.consume_fuel(fuel) {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                            let mut buf = vec![0u8; req_len];
                            let mut filled = 0usize;
                            let mut err_code: Option<i32> = None;
                            while filled < req_len {
                                // SAFETY: `buf[filled..req_len]` is valid writable memory.
                                let n = unsafe {
                                    libc::getrandom(
                                        buf.as_mut_ptr().add(filled).cast::<libc::c_void>(),
                                        req_len - filled,
                                        0,
                                    )
                                };
                                if n > 0 {
                                    filled += n as usize;
                                } else if n == 0 {
                                    err_code = Some(libc::EIO);
                                    break;
                                } else {
                                    // SAFETY: `__errno_location` returns thread-local errno pointer.
                                    let err = unsafe { *libc::__errno_location() };
                                    if err == libc::EINTR {
                                        continue;
                                    }
                                    err_code = Some(err);
                                    break;
                                }
                            }
                            if let Some(errno) = err_code {
                                os_errno_to_cqe(sqe.user_data, errno)
                            } else if caller.write_bytes(sqe.ptr, &buf).is_ok() {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: req_len as u32,
                                }
                            } else {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                }
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_IO_CLOSE => {
                        if let Some(cqe) = handle_guest_io_close(&caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_FS_OPENAT => {
                        match handle_guest_fs_openat(caller, &caps, &ring_state, &sqe) {
                            Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_READ => match handle_guest_fs_read(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_WRITE => match handle_guest_fs_write(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_STAT => match handle_guest_fs_stat(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_READDIR => {
                        if let Some(cqe) = handle_guest_fs_readdir(caller, &caps, &ring_state, &sqe)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        }
                    }
                    OP_FS_MKDIR => match handle_guest_fs_mkdir(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_RENAME => {
                        match handle_guest_fs_rename(caller, &caps, &ring_state, &sqe) {
                            Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_UNLINK => {
                        match handle_guest_fs_unlink(caller, &caps, &ring_state, &sqe) {
                            Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_FSYNC => {
                        if let Some(cqe) = handle_guest_fs_fsync(&caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SOCKET => {
                        if let Some(cqe) = handle_guest_net_socket(&caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_BIND => {
                        let cqe = handle_guest_net_bind(caller, &caps, &sqe);
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_NET_LISTEN => {
                        let cqe = handle_guest_net_listen(&caps, &sqe);
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_NET_ACCEPT => {
                        if let Some(cqe) = handle_guest_net_accept(caller, &caps, &ring_state, &sqe)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_CONNECT => {
                        if let Some(cqe) =
                            handle_guest_net_connect(caller, &caps, &ring_state, &sqe)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SEND => match handle_guest_net_send(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_NET_RECV => {
                        if let Some(cqe) = handle_guest_net_recv(caller, &caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SHUTDOWN => {
                        if let Some(cqe) = handle_guest_net_shutdown(&caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SOCKOPT => {
                        let cqe = handle_guest_net_sockopt(caller, &caps, &sqe);
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    OP_DNS_RESOLVE => {
                        if let Some(cqe) =
                            handle_guest_dns_resolve(caller, &caps, &ring_state, &sqe)
                        {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        }
                    }
                    OP_PROC_INFO => match handle_guest_proc_info(caller, &caps, &sqe) {
                        Ok(cqe) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_PROC_SPAWN => match handle_guest_proc_spawn(caller, &caps, &sqe) {
                        Ok(cqe) => ring_state.lock().unwrap().ready_cqes.push_back(cqe),
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_PROC_WAIT => {
                        if let Some(cqe) = handle_guest_proc_wait(&caps, &ring_state, &sqe) {
                            ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_PROC_KILL => {
                        let cqe = handle_guest_proc_kill(&caps, &sqe);
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                    _ => {
                        ring_state.lock().unwrap().ready_cqes.push_back(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_EINVAL,
                            aux: 0,
                        });
                    }
                }
            }

            if submitted_uring_ops {
                poll_current_worker_io();
            }

            // 2. Poll persistent pending SQEs once (even when min_complete == 0) and
            //    park the fiber until `ready_cqes.len() >= min_complete` or no pending SQEs remain.
            loop {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }

                // Poll current worker `io_uring` once so fast completions surface before blocking.
                poll_current_worker_io();

                // Drain any completed async/blocking I/O into guest linear memory before deciding to block.
                let drained_io: Vec<CompletedIo> = {
                    let mut rs = ring_state.lock().unwrap();
                    rs.completed_io.drain(..).collect()
                };
                if !drained_io.is_empty() {
                    for item in drained_io {
                        let cqe = match item {
                            CompletedIo::Cqe(cqe) => cqe,
                            CompletedIo::CopyBytes {
                                user_data,
                                dst_ptr,
                                data,
                                status,
                                aux,
                                ..
                            } => {
                                let fuel_units =
                                    data.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                                if let Err(trap) = caller.consume_fuel(fuel_units) {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                                if caller.write_bytes(dst_ptr, &data).is_err() {
                                    GuestCqe {
                                        user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data,
                                        status,
                                        aux,
                                    }
                                }
                            }
                            CompletedIo::CopyTwo {
                                user_data,
                                first_ptr,
                                first,
                                second_ptr,
                                second,
                                status,
                                aux,
                                ..
                            } => {
                                let total = first.len().saturating_add(second.len());
                                let fuel_units = total.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                                if let Err(trap) = caller.consume_fuel(fuel_units) {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                                if caller.write_bytes(first_ptr, &first).is_err()
                                    || caller.write_bytes(second_ptr, &second).is_err()
                                {
                                    GuestCqe {
                                        user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data,
                                        status,
                                        aux,
                                    }
                                }
                            }
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                }

                let need_block = {
                    let rs = ring_state.lock().unwrap();
                    if rs.pending.is_empty() && rs.completed_io.is_empty() {
                        false
                    } else {
                        rs.ready_cqes.len() < min_complete
                    }
                };

                // If `min_complete == 0`, still do a single non-blocking poll of any
                // previously armed persistent SQEs so ready completions surface immediately!
                let (mut block_guard, waiter, active_slot_shared) = if need_block {
                    match prepare_block_waiter() {
                        BlockPrep::Ready(guard, wake, slot, shared) => {
                            let id = guard.dom_id();
                            (Some(guard), Some((id, wake)), Some((slot, shared)))
                        }
                        BlockPrep::Cancelled => {
                            caller.mark_cancelled();
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                        BlockPrep::NoActiveFiber => {
                            return Err(HostError::from(
                                "blocking sho.ring_enter requires an active kernel fiber",
                            ));
                        }
                    }
                } else {
                    (None, None, None)
                };

                let mut completed_recvs: Vec<(u64, u32, Vec<u8>)> = Vec::new();
                let mut made_progress = false;
                let now = Instant::now();
                {
                    let mut rs = ring_state.lock().unwrap();
                    let pending = std::mem::take(&mut rs.pending);
                    let mut still_pending = Vec::with_capacity(pending.len());
                    for op in pending {
                        match op {
                            PendingGuestSqe::IpcSend {
                                user_data,
                                handle,
                                channel,
                                payload,
                            } => {
                                let permitted =
                                    caps.lock().unwrap().get(handle, Rights::SEND).is_ok();
                                if !permitted {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                    continue;
                                }
                                match channel.try_send(payload, waiter.clone()) {
                                    Ok(()) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_OK,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err((ChannelError::Full, payload)) => {
                                        still_pending.push(PendingGuestSqe::IpcSend {
                                            user_data,
                                            handle,
                                            channel,
                                            payload,
                                        });
                                    }
                                    Err((ChannelError::Closed, _)) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_ECLOSED,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err(_) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_EFAULT,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                }
                            }
                            PendingGuestSqe::IpcRecv {
                                user_data,
                                handle,
                                channel,
                                ptr,
                                cap,
                            } => {
                                let permitted =
                                    caps.lock().unwrap().get(handle, Rights::RECV).is_ok();
                                if !permitted {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                    continue;
                                }
                                match channel.try_recv_bounded(cap as usize, waiter.clone()) {
                                    Ok(msg) => {
                                        completed_recvs.push((user_data, ptr, msg));
                                        made_progress = true;
                                    }
                                    Err(ChannelError::BufferTooSmall(needed)) => {
                                        let cqe = if needed > i32::MAX as usize {
                                            GuestCqe {
                                                user_data,
                                                status: RING_EFAULT,
                                                aux: 0,
                                            }
                                        } else {
                                            GuestCqe {
                                                user_data,
                                                status: RING_EBUFFER_TOO_SMALL,
                                                aux: needed as u32,
                                            }
                                        };
                                        rs.ready_cqes.push_back(cqe);
                                        made_progress = true;
                                    }
                                    Err(ChannelError::Empty) => {
                                        still_pending.push(PendingGuestSqe::IpcRecv {
                                            user_data,
                                            handle,
                                            channel,
                                            ptr,
                                            cap,
                                        });
                                    }
                                    Err(ChannelError::Closed) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_ECLOSED,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err(_) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_EFAULT,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                }
                            }
                            PendingGuestSqe::Timeout {
                                user_data,
                                deadline,
                                mut armed_in_kernel,
                            } => {
                                if now >= deadline {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_OK,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                } else {
                                    if !armed_in_kernel
                                        && let Some((slot, shared)) = &active_slot_shared
                                    {
                                        shared.arm_timer(deadline, slot);
                                        armed_in_kernel = true;
                                    }
                                    still_pending.push(PendingGuestSqe::Timeout {
                                        user_data,
                                        deadline,
                                        armed_in_kernel,
                                    });
                                }
                            }
                            PendingGuestSqe::AsyncIo { .. }
                            | PendingGuestSqe::BlockingIo { .. } => {
                                still_pending.push(op);
                            }
                        }
                    }
                    rs.pending = still_pending;
                    if !rs.completed_io.is_empty() {
                        made_progress = true;
                    }
                }

                // Finish recv copies AFTER dropping `block_guard` so `consume_fuel`
                // never yields while `SchedState::Blocking` is active!
                if !completed_recvs.is_empty() {
                    drop(block_guard.take());
                    for (user_data, ptr, msg) in completed_recvs {
                        let Ok(cqe) = finish_guest_recv_copy(caller, user_data, ptr, msg) else {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        };
                        ring_state.lock().unwrap().ready_cqes.push_back(cqe);
                    }
                }

                let (ready_len, pending_empty, completed_empty) = {
                    let rs = ring_state.lock().unwrap();
                    (
                        rs.ready_cqes.len(),
                        rs.pending.is_empty(),
                        rs.completed_io.is_empty(),
                    )
                };
                if !completed_empty {
                    drop(block_guard.take());
                    continue;
                }
                if ready_len >= min_complete || pending_empty || !need_block {
                    drop(block_guard.take());
                    break;
                }
                if made_progress {
                    drop(block_guard.take());
                    continue;
                }

                // Park fiber until any armed channel, `io_uring` timer, or cancellation wakes it.
                let Some(guard) = block_guard.take() else {
                    break;
                };
                if !guard.commit_and_yield() {
                    return Err(HostError::from(
                        "blocking sho.ring_enter requires an active kernel fiber",
                    ));
                }
            }

            // 3. Reap up to `cq_cap` ready CQEs into guest linear memory.
            let mut to_write = Vec::new();
            {
                let mut rs = ring_state.lock().unwrap();
                let count = rs.ready_cqes.len().min(cq_cap);
                to_write.reserve(count);
                for _ in 0..count {
                    if let Some(cqe) = rs.ready_cqes.pop_front() {
                        to_write.push(cqe);
                    }
                }
            }
            for (i, cqe) in to_write.iter().enumerate() {
                let offset = cq_ptr + (i * std::mem::size_of::<GuestCqe>()) as u32;
                if caller.write_bytes(offset, &cqe.to_le_bytes()).is_err() {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            }
            rets[0] = Val::I32(to_write.len() as i32);
            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------
// Host `CompletionRing` API (`io_uring`-backed)
// ---------------------------------------------------------------------------

/// Error returned when submitting to a host [`CompletionRing`].
#[derive(Debug)]
pub enum RingError {
    /// Underlying Linux `io_uring` submission or setup failed.
    Io(io::Error),
    /// Too many operations are simultaneously in flight on this ring.
    QueueFull,
}

impl fmt::Display for RingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io_uring error: {e}"),
            Self::QueueFull => write!(f, "completion ring submission queue is full"),
        }
    }
}

impl std::error::Error for RingError {}

/// Host submission queue entry for [`CompletionRing`].
///
/// Uses owned buffers (`Vec<u8>`) so host embedders never manage raw pointers
/// or pinned borrows across asynchronous completions.
pub enum Sqe {
    /// Sends `data` asynchronously on `endpoint`.
    SendChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
        data: Vec<u8>,
    },
    /// Receives one message asynchronously from `endpoint`.
    RecvChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
    },
    /// Awaits completion of a spawned domain asynchronously.
    JoinDomain {
        user_data: u64,
        handle: DomainHandle,
    },
    /// Arms a monotonic Linux `io_uring` timer (`IORING_OP_TIMEOUT`).
    Timeout { user_data: u64, duration: Duration },
    /// Cancels an in-flight operation matching `target_user_data`.
    Cancel {
        user_data: u64,
        target_user_data: u64,
    },
}

/// Host completion queue entry reaped from [`CompletionRing`].
#[derive(Debug)]
pub struct Cqe {
    pub user_data: u64,
    pub result: CqeResult,
}

/// Typed outcome carried by a host [`Cqe`].
#[derive(Debug)]
pub enum CqeResult {
    Sent(Result<(), ChannelError>),
    Received(Result<Vec<u8>, ChannelError>),
    DomainJoined(DomainOutcome),
    Timeout,
    Canceled,
    CancelResult(bool),
}

enum HostPendingOp {
    SendChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
        data: Vec<u8>,
    },
    RecvChannel {
        user_data: u64,
        endpoint: ChannelEndpoint,
    },
    JoinDomain {
        user_data: u64,
        handle: DomainHandle,
    },
    Timeout {
        user_data: u64,
        ring_tag: u64,
        // Keeps the `KernelTimespec` pinned until the kernel timer CQE returns.
        _ts: Box<KernelTimespec>,
    },
}

impl HostPendingOp {
    const fn user_data(&self) -> u64 {
        match self {
            Self::SendChannel { user_data, .. }
            | Self::RecvChannel { user_data, .. }
            | Self::JoinDomain { user_data, .. }
            | Self::Timeout { user_data, .. } => *user_data,
        }
    }
}

/// Embedder-facing `io_uring`-backed completion ring multiplexing channels,
/// domain completions, timers, and cancellations on a single pollable Linux fd.
pub struct CompletionRing {
    ring: IoUring,
    waiter_id: DomainId,
    pending: Vec<HostPendingOp>,
    ready: VecDeque<Cqe>,
    next_timer_seq: u64,
}

impl CompletionRing {
    /// Creates a new Linux 6.1+ `io_uring`-backed host completion ring.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            ring: IoUring::new(64)?,
            waiter_id: alloc_host_waiter_id(),
            pending: Vec::new(),
            ready: VecDeque::new(),
            next_timer_seq: 1,
        })
    }

    /// Returns the raw Linux `io_uring` file descriptor for external event-loop
    /// integration (`epoll`, `poll`, GTK, `winit`).
    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.ring.as_raw_fd()
    }

    /// Returns a borrowed handle to the underlying Linux `io_uring` file descriptor.
    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.ring.as_fd()
    }

    fn make_wake_fn(&self) -> WakeFn {
        let fd = self.ring.fd_handle();
        Arc::new(move |_| {
            send_msg_ring_wakeup(fd.as_raw_fd(), 0, HOST_WAKE_TAG);
        })
    }

    /// Submits an operation to the ring. Ready operations complete immediately;
    /// unfinished operations remain armed until completion or [`Sqe::Cancel`].
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingError> {
        match sqe {
            Sqe::SendChannel {
                user_data,
                endpoint,
                data,
            } => {
                if endpoint.is_closed() || !endpoint.rights().contains(Rights::SEND) {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Err(ChannelError::Closed)),
                    });
                    return Ok(());
                }
                let wake = self.make_wake_fn();
                let ChannelTransport::InProcess(ch) = endpoint.transport();
                match ch.try_send(data, Some((self.waiter_id, wake))) {
                    Ok(()) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Ok(())),
                    }),
                    Err((ChannelError::Full, data)) => {
                        self.pending.push(HostPendingOp::SendChannel {
                            user_data,
                            endpoint,
                            data,
                        });
                    }
                    Err((err, _)) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Sent(Err(err)),
                    }),
                }
                Ok(())
            }
            Sqe::RecvChannel {
                user_data,
                endpoint,
            } => {
                if endpoint.is_closed() || !endpoint.rights().contains(Rights::RECV) {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Err(ChannelError::Closed)),
                    });
                    return Ok(());
                }
                let wake = self.make_wake_fn();
                let ChannelTransport::InProcess(ch) = endpoint.transport();
                match ch.try_recv(Some((self.waiter_id, wake))) {
                    Ok(msg) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Ok(msg)),
                    }),
                    Err(ChannelError::Empty) => {
                        self.pending.push(HostPendingOp::RecvChannel {
                            user_data,
                            endpoint,
                        });
                    }
                    Err(err) => self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Received(Err(err)),
                    }),
                }
                Ok(())
            }
            Sqe::JoinDomain { user_data, handle } => {
                let immediate = {
                    let mut comp = handle.completion.0.lock().unwrap();
                    if let Some(outcome) = comp.outcome.take() {
                        Some(outcome)
                    } else {
                        comp.ring_waiters.push((
                            self.waiter_id,
                            HOST_WAKE_TAG,
                            self.ring.fd_handle(),
                        ));
                        None
                    }
                };
                if let Some(outcome) = immediate {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::DomainJoined(outcome),
                    });
                } else {
                    self.pending
                        .push(HostPendingOp::JoinDomain { user_data, handle });
                }
                Ok(())
            }
            Sqe::Timeout {
                user_data,
                duration,
            } => {
                if duration.is_zero() {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::Timeout,
                    });
                    return Ok(());
                }
                let ts = Box::new(KernelTimespec::from_duration(duration));
                let ring_tag = HOST_TIMER_TAG_BASE | self.next_timer_seq;
                self.next_timer_seq = self.next_timer_seq.wrapping_add(1);
                // SAFETY: `ts` is heap-pinned inside `HostPendingOp::Timeout` until CQE completes;
                // on submission error we discard the unsubmitted SQE before dropping `ts`.
                unsafe {
                    self.ring
                        .push_timeout(&*ts, 0, 0, ring_tag)
                        .map_err(|_| RingError::QueueFull)?;
                }
                if let Err(err) = self.ring.submit() {
                    self.ring.discard_unsubmitted();
                    return Err(RingError::Io(err));
                }
                self.pending.push(HostPendingOp::Timeout {
                    user_data,
                    ring_tag,
                    _ts: ts,
                });
                Ok(())
            }
            Sqe::Cancel {
                user_data,
                target_user_data,
            } => {
                if let Some(pos) = self
                    .pending
                    .iter()
                    .position(|p| p.user_data() == target_user_data)
                {
                    let op = self.pending.remove(pos);
                    match op {
                        HostPendingOp::SendChannel { endpoint, .. }
                        | HostPendingOp::RecvChannel { endpoint, .. } => {
                            let ChannelTransport::InProcess(ch) = endpoint.transport();
                            let still_shared = self.pending.iter().any(|other| match other {
                                HostPendingOp::SendChannel { endpoint: ep, .. }
                                | HostPendingOp::RecvChannel { endpoint: ep, .. } => {
                                    let ChannelTransport::InProcess(other_ch) = ep.transport();
                                    Arc::ptr_eq(ch, other_ch)
                                }
                                _ => false,
                            });
                            if !still_shared {
                                ch.remove_waiter(self.waiter_id);
                            }
                        }
                        HostPendingOp::JoinDomain { handle, .. } => {
                            handle
                                .completion
                                .0
                                .lock()
                                .unwrap()
                                .ring_waiters
                                .retain(|(wid, _, _)| *wid != self.waiter_id);
                        }
                        HostPendingOp::Timeout { ring_tag, .. } => {
                            if self
                                .ring
                                .push_async_cancel(ring_tag, HOST_CANCEL_TAG)
                                .is_ok()
                            {
                                let _ = self.ring.submit();
                            }
                        }
                    }
                    self.ready.push_back(Cqe {
                        user_data: target_user_data,
                        result: CqeResult::Canceled,
                    });
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::CancelResult(true),
                    });
                } else {
                    self.ready.push_back(Cqe {
                        user_data,
                        result: CqeResult::CancelResult(false),
                    });
                }
                Ok(())
            }
        }
    }

    fn poll_pending(&mut self) {
        // 1. Flush deferred `DEFER_TASKRUN` completions (e.g. expired timers after `poll()`),
        //    then drain Linux `io_uring` CQEs.
        let _ = self.ring.flush_deferred();
        let mut fired_timers = Vec::new();
        self.ring.drain_cqes(|cqe| {
            if cqe.user_data >= HOST_TIMER_TAG_BASE && cqe.res != -libc::ECANCELED {
                fired_timers.push(cqe.user_data);
            }
        });

        // 2. Advance pending ops.
        let wake = self.make_wake_fn();
        let pending = std::mem::take(&mut self.pending);
        let mut still_pending = Vec::with_capacity(pending.len());
        for op in pending {
            match op {
                HostPendingOp::SendChannel {
                    user_data,
                    endpoint,
                    data,
                } => {
                    let ChannelTransport::InProcess(ch) = endpoint.transport();
                    match ch.try_send(data, Some((self.waiter_id, Arc::clone(&wake)))) {
                        Ok(()) => self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Sent(Ok(())),
                        }),
                        Err((ChannelError::Full, data)) => {
                            still_pending.push(HostPendingOp::SendChannel {
                                user_data,
                                endpoint,
                                data,
                            });
                        }
                        Err((err, _)) => self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Sent(Err(err)),
                        }),
                    }
                }
                HostPendingOp::RecvChannel {
                    user_data,
                    endpoint,
                } => {
                    let ChannelTransport::InProcess(ch) = endpoint.transport();
                    match ch.try_recv(Some((self.waiter_id, Arc::clone(&wake)))) {
                        Ok(msg) => self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Received(Ok(msg)),
                        }),
                        Err(ChannelError::Empty) => {
                            still_pending.push(HostPendingOp::RecvChannel {
                                user_data,
                                endpoint,
                            });
                        }
                        Err(err) => self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Received(Err(err)),
                        }),
                    }
                }
                HostPendingOp::JoinDomain { user_data, handle } => {
                    let done = handle.completion.0.lock().unwrap().outcome.take();
                    if let Some(outcome) = done {
                        self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::DomainJoined(outcome),
                        });
                    } else {
                        still_pending.push(HostPendingOp::JoinDomain { user_data, handle });
                    }
                }
                HostPendingOp::Timeout {
                    user_data,
                    ring_tag,
                    _ts,
                } => {
                    if fired_timers.contains(&ring_tag) {
                        self.ready.push_back(Cqe {
                            user_data,
                            result: CqeResult::Timeout,
                        });
                    } else {
                        still_pending.push(HostPendingOp::Timeout {
                            user_data,
                            ring_tag,
                            _ts,
                        });
                    }
                }
            }
        }
        self.pending = still_pending;
    }

    /// Reaps one ready completion without blocking.
    pub fn try_reap(&mut self) -> Option<Cqe> {
        self.poll_pending();
        self.ready.pop_front()
    }

    /// Submits any staged kernel events and blocks until at least `min_complete`
    /// completions are ready (or no pending operations remain), returning all
    /// ready completions.
    pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<Vec<Cqe>> {
        self.poll_pending();
        while self.ready.len() < min_complete && !self.pending.is_empty() {
            self.ring.submit_and_wait(1)?;
            self.poll_pending();
        }
        Ok(self.ready.drain(..).collect())
    }
}

impl AsRawFd for CompletionRing {
    #[inline]
    fn as_raw_fd(&self) -> RawFd {
        self.ring.as_raw_fd()
    }
}

impl AsFd for CompletionRing {
    #[inline]
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.ring.as_fd()
    }
}

impl Drop for CompletionRing {
    fn drop(&mut self) {
        for op in self.pending.drain(..) {
            match op {
                HostPendingOp::SendChannel { endpoint, .. }
                | HostPendingOp::RecvChannel { endpoint, .. } => {
                    let ChannelTransport::InProcess(ch) = endpoint.transport();
                    ch.remove_waiter(self.waiter_id);
                }
                HostPendingOp::JoinDomain { handle, .. } => {
                    handle
                        .completion
                        .0
                        .lock()
                        .unwrap()
                        .ring_waiters
                        .retain(|(wid, _, _)| *wid != self.waiter_id);
                }
                HostPendingOp::Timeout { .. } => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fiber blocking guard
// ---------------------------------------------------------------------------

struct BlockWaiterGuard {
    dom_id: DomainId,
    armed: bool,
}

impl BlockWaiterGuard {
    #[inline]
    const fn dom_id(&self) -> DomainId {
        self.dom_id
    }

    #[inline(never)]
    fn commit_and_yield(mut self) -> bool {
        self.armed = false;
        current_fiber_yield(YieldReason::Blocked)
    }
}

impl Drop for BlockWaiterGuard {
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed {
            ACTIVE_FIBER.with(|cell| {
                if let Some(ctx) = cell.borrow().as_ref() {
                    *ctx.slot.state.lock().unwrap() = SchedState::Running;
                }
            });
        }
    }
}

enum BlockPrep {
    Ready(BlockWaiterGuard, WakeFn, Arc<DomainSlot>, Arc<KernelShared>),
    Cancelled,
    NoActiveFiber,
}

fn current_domain_id() -> Option<DomainId> {
    ACTIVE_FIBER.with(|cell| cell.borrow().as_ref().map(|ctx| ctx.slot.id))
}

#[inline(never)]
fn prepare_block_waiter() -> BlockPrep {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return BlockPrep::NoActiveFiber;
        };
        let mut st = ctx.slot.state.lock().unwrap();
        if ctx.slot.cancelled.load(Ordering::SeqCst) {
            return BlockPrep::Cancelled;
        }
        *st = SchedState::Blocking;
        drop(st);
        let slot_weak = Arc::downgrade(&ctx.slot);
        let shared_weak = Arc::downgrade(&ctx.shared);
        let dom_id = ctx.slot.id;
        let wake: WakeFn = Arc::new(move |_| {
            if let (Some(slot), Some(shared)) = (slot_weak.upgrade(), shared_weak.upgrade()) {
                shared.wake_domain(&slot);
            }
        });
        BlockPrep::Ready(
            BlockWaiterGuard {
                dom_id,
                armed: true,
            },
            wake,
            Arc::clone(&ctx.slot),
            Arc::clone(&ctx.shared),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{
        BlockType, Export, ExportKind, FuncBody, FuncType, Import, ImportDesc, Instr, Limits,
        MemArg, MemType, Module,
    };
    use crate::validate::validate_module;

    fn compile(m: Module) -> Arc<CompiledModule> {
        CompiledModule::compile(validate_module(m).unwrap()).unwrap()
    }

    fn ma(offset: u64) -> MemArg {
        MemArg {
            align: 0,
            offset,
            mem_idx: 0,
        }
    }

    /// Emits WASM instructions to write one 32-byte `GuestSqe` at `sq_addr`
    /// where `handle_instr` pushes the `i32` capability handle.
    #[allow(clippy::too_many_arguments)]
    fn push_sqe_instrs(
        out: &mut Vec<Instr>,
        sq_addr: i32,
        opcode: u16,
        handle_instr: Instr,
        ptr: i32,
        len: i32,
        arg: u64,
        user_data: u64,
    ) {
        // opcode (u16) + flags=0 (u16) packed into u32 at +0
        out.extend([
            Instr::I32Const(sq_addr),
            Instr::I32Const(i32::from(opcode)),
            Instr::I32Store(ma(0)),
            // handle at +4
            Instr::I32Const(sq_addr),
            handle_instr,
            Instr::I32Store(ma(4)),
            // ptr at +8
            Instr::I32Const(sq_addr),
            Instr::I32Const(ptr),
            Instr::I32Store(ma(8)),
            // len at +12
            Instr::I32Const(sq_addr),
            Instr::I32Const(len),
            Instr::I32Store(ma(12)),
            // arg (u64) at +16
            Instr::I32Const(sq_addr),
            Instr::I64Const(arg as i64),
            Instr::I64Store(ma(16)),
            // user_data (u64) at +24
            Instr::I32Const(sq_addr),
            Instr::I64Const(user_data as i64),
            Instr::I64Store(ma(24)),
        ]);
    }

    fn add_ring_enter_import(m: &mut Module) -> u32 {
        let ty = m.types.len() as u32;
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
            ],
            results: vec![ValType::I32],
        }));
        m.imports.push(Import {
            module: "sho".to_owned(),
            name: "ring_enter".to_owned(),
            desc: ImportDesc::Func(ty),
        });
        ty
    }

    #[test]
    fn preemptive_scheduler_runs_peer_while_sibling_spins_infinitely() {
        let kernel = Kernel::new(1);

        let mut spin_mod = Module::default();
        spin_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        spin_mod.functions.push(0);
        spin_mod.exports.push(Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        spin_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });

        let mut work_mod = Module::default();
        work_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        work_mod.functions.push(0);
        work_mod.exports.push(Export {
            name: "inc".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        work_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });

        let mut spin_spec = DomainSpec::new(compile(spin_mod), "spin");
        spin_spec.config.fuel_budget = 200;
        spin_spec.config.fuel_slice = 25;

        let mut work_spec = DomainSpec::new(compile(work_mod), "inc");
        work_spec.args = vec![Val::I32(41)];

        let h_spin = kernel.spawn(spin_spec).unwrap();
        let h_work = kernel.spawn(work_spec).unwrap();

        let work_out = h_work.join();
        assert_eq!(work_out.result, Ok(vec![Val::I32(42)]));

        let spin_out = h_spin.join();
        assert_eq!(spin_out.result, Err(Trap::OutOfFuel));
        assert!(spin_out.yields >= 5, "expected multiple preemptive slices");
    }

    #[test]
    fn enqueue_preempted_preserves_smp_fairness_and_wakes_idle_workers_when_queued() {
        let kernel = Kernel::new(4);

        let mut spin_mod = Module::default();
        spin_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        spin_mod.functions.push(0);
        spin_mod.exports.push(Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        spin_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });
        let compiled_spin = compile(spin_mod);

        let mut work_mod = Module::default();
        work_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        work_mod.functions.push(0);
        work_mod.exports.push(Export {
            name: "inc".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        work_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });
        let compiled_work = compile(work_mod);

        // 1. Single preempting domain completes cleanly without waking idle siblings.
        let mut solo_spec = DomainSpec::new(Arc::clone(&compiled_spin), "spin");
        solo_spec.config.fuel_budget = 2_000;
        solo_spec.config.fuel_slice = 50;
        let solo_out = kernel.spawn(solo_spec).unwrap().join();
        assert_eq!(solo_out.result, Err(Trap::OutOfFuel));
        assert!(solo_out.yields >= 20);

        // 2. Multiple CPU-bound domains preempt across all 4 workers while short
        //    peer tasks make prompt progress without starvation.
        let mut spinners = Vec::new();
        for _ in 0..8 {
            let mut spec = DomainSpec::new(Arc::clone(&compiled_spin), "spin");
            spec.config.fuel_budget = 4_000;
            spec.config.fuel_slice = 50;
            spinners.push(kernel.spawn(spec).unwrap());
        }
        let mut peers = Vec::new();
        for i in 0..8 {
            let mut spec = DomainSpec::new(Arc::clone(&compiled_work), "inc");
            spec.args = vec![Val::I32(i)];
            peers.push((i, kernel.spawn(spec).unwrap()));
        }
        for (i, h) in peers {
            assert_eq!(h.join().result, Ok(vec![Val::I32(i + 1)]));
        }
        for h in spinners {
            let out = h.join();
            assert_eq!(out.result, Err(Trap::OutOfFuel));
            assert!(out.yields >= 20, "expected preemptive yields across SMP");
        }
    }

    #[test]
    fn smp_domains_exchange_messages_over_capability_channels() {
        let kernel = Kernel::new(4);
        let (tx, rx) = kernel.create_channel(2, 64);

        // Sender: writes 0x1122_3344 at mem[0..4], submits OP_IPC_SEND via ring_enter, returns CQE status.
        let mut sender_mod = Module::default();
        add_ring_enter_import(&mut sender_mod);
        sender_mod
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            }));
        sender_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        sender_mod.functions.push(1);
        sender_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut sbody = vec![
            Instr::I32Const(0),
            Instr::I32Const(0x1122_3344),
            Instr::I32Store(ma(0)),
        ];
        push_sqe_instrs(&mut sbody, 64, OP_IPC_SEND, Instr::LocalGet(0), 0, 4, 0, 1);
        sbody.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(128),
            Instr::I32Load(ma(8)), // cqe.status
            Instr::End,
        ]);
        sender_mod.codes.push(FuncBody {
            locals: vec![],
            body: sbody,
        });

        // Receiver: submits blocking OP_IPC_RECV via ring_enter into mem[0..16], returns mem[0].
        let mut recv_mod = Module::default();
        add_ring_enter_import(&mut recv_mod);
        recv_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        recv_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        recv_mod.functions.push(1);
        recv_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut rbody = Vec::new();
        push_sqe_instrs(&mut rbody, 64, OP_IPC_RECV, Instr::LocalGet(0), 0, 16, 0, 2);
        rbody.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(0),
            Instr::I32Load(ma(0)),
            Instr::End,
        ]);
        recv_mod.codes.push(FuncBody {
            locals: vec![],
            body: rbody,
        });

        let mut recv_caps = CapTable::new();
        let h_rx = recv_caps.insert(rx).unwrap();
        let mut recv_spec = DomainSpec::new(compile(recv_mod), "run");
        recv_spec.caps = recv_caps;
        recv_spec.args = vec![Val::I32(h_rx.raw() as i32)];

        let mut send_caps = CapTable::new();
        let h_tx = send_caps.insert(tx).unwrap();
        let mut send_spec = DomainSpec::new(compile(sender_mod), "run");
        send_spec.caps = send_caps;
        send_spec.args = vec![Val::I32(h_tx.raw() as i32)];

        let r_handle = kernel.spawn(recv_spec).unwrap();
        let s_handle = kernel.spawn(send_spec).unwrap();

        assert_eq!(s_handle.join().result, Ok(vec![Val::I32(0)]));
        assert_eq!(r_handle.join().result, Ok(vec![Val::I32(0x1122_3344)]));
    }

    #[test]
    fn fault_isolation_contains_oob_and_stack_overflow_without_affecting_peers() {
        let kernel = Kernel::new(2);

        let mut rec_mod = Module::default();
        rec_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        rec_mod.functions.push(0);
        rec_mod.exports.push(Export {
            name: "boom".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        rec_mod.codes.push(FuncBody {
            locals: vec![ValType::I64; 16],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::Call(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });

        let mut ok_mod = Module::default();
        ok_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        ok_mod.functions.push(0);
        ok_mod.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        ok_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(99), Instr::End],
        });

        let mut rec_spec = DomainSpec::new(compile(rec_mod), "boom");
        rec_spec.args = vec![Val::I32(0)];
        rec_spec.stack_bytes = 64 * 1024;
        let h_rec = kernel.spawn(rec_spec).unwrap();
        let h_ok = kernel
            .spawn(DomainSpec::new(compile(ok_mod), "ok"))
            .unwrap();

        assert_eq!(h_rec.join().result, Err(Trap::CallStackExhausted));
        assert_eq!(h_ok.join().result, Ok(vec![Val::I32(99)]));
    }

    #[test]
    fn recursive_sho_ring_enter_stack_overflow_never_deadlocks_kernel() {
        let kernel = Kernel::new(1);
        for num_locals in [0usize, 1, 5, 17, 63, 255] {
            let mut m = Module::default();
            add_ring_enter_import(&mut m);
            m.types.push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
            m.memories.push(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(1),
                },
            });
            m.functions.push(1);
            m.exports.push(Export {
                name: "run".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            });
            let mut body = Vec::new();
            push_sqe_instrs(&mut body, 4096, OP_LOG, Instr::I32Const(0), 0, 3000, 0, 1);
            body.extend([
                Instr::I32Const(4096),
                Instr::I32Const(1),
                Instr::I32Const(4200),
                Instr::I32Const(1),
                Instr::I32Const(1),
                Instr::Call(0),
                Instr::Drop,
                Instr::Call(1),
                Instr::End,
            ]);
            m.codes.push(FuncBody {
                locals: vec![ValType::I64; num_locals],
                body,
            });
            let mut spec = DomainSpec::new(compile(m), "run");
            spec.caps.set_allow_log(true);
            spec.stack_bytes = 64 * 1024;
            let outcome = kernel.spawn(spec).unwrap().join();
            assert_eq!(
                outcome.result,
                Err(Trap::CallStackExhausted),
                "expected clean CallStackExhausted for num_locals={num_locals}"
            );
        }
    }

    #[test]
    fn bulk_memory_fill_yields_and_cannot_starve_peer_on_single_worker() {
        let kernel = Kernel::new(1);

        let mut bully = Module::default();
        bully.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        bully.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 64,
                max: Some(64),
            },
        });
        bully.functions.push(0);
        bully.exports.push(Export {
            name: "fill_loop".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        bully.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::I32Const(0),
                Instr::I32Const(0x55),
                Instr::I32Const(4 * 1024 * 1024),
                Instr::MemoryFill(0),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });

        let mut peer = Module::default();
        peer.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        peer.functions.push(0);
        peer.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        peer.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(7), Instr::End],
        });

        let mut bully_spec = DomainSpec::new(compile(bully), "fill_loop");
        bully_spec.config.fuel_budget = 200_000;
        bully_spec.config.fuel_slice = 5_000;
        let h_bully = kernel.spawn(bully_spec).unwrap();
        let h_peer = kernel.spawn(DomainSpec::new(compile(peer), "ok")).unwrap();

        assert_eq!(h_peer.join().result, Ok(vec![Val::I32(7)]));
        let bully_out = h_bully.join();
        assert_eq!(bully_out.result, Err(Trap::OutOfFuel));
        assert!(
            bully_out.yields >= 10,
            "expected chunked bulk yields, got {}",
            bully_out.yields
        );
    }

    #[test]
    fn start_runs_on_domain_fiber_for_blocking_ipc_infinite_loop_and_traps() {
        let kernel = Kernel::new(2);

        // 1. Blocking `OP_IPC_RECV` inside `start` parks cleanly, resumes on delivery, then runs export.
        let (tx, rx) = kernel.create_channel(2, 64);
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();

        let mut start_ipc = Module::default();
        add_ring_enter_import(&mut start_ipc);
        start_ipc.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        start_ipc.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        start_ipc.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        start_ipc.functions.extend([1, 2]);
        start_ipc.start = Some(1);
        start_ipc.exports.push(Export {
            name: "read".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        });
        let mut start_body = Vec::new();
        push_sqe_instrs(
            &mut start_body,
            64,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0,
            16,
            0,
            1,
        );
        start_body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::End,
        ]);
        start_ipc.codes.extend([
            FuncBody {
                locals: vec![],
                body: start_body,
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(0), Instr::I32Load(ma(0)), Instr::End],
            },
        ]);
        let mut spec = DomainSpec::new(compile(start_ipc), "read");
        spec.caps = caps;
        let handle = kernel.spawn(spec).unwrap();
        tx.send_host(0x1234_5678u32.to_le_bytes().to_vec()).unwrap();
        let out = handle.join();
        assert_eq!(out.result, Ok(vec![Val::I32(0x1234_5678)]));

        // 2. Infinite-loop `start` with unlimited fuel: `cancel()` stops it cleanly.
        let mut start_spin = Module::default();
        start_spin
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
        start_spin.functions.extend([0, 0]);
        start_spin.start = Some(0);
        start_spin.exports.push(Export {
            name: "entry".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        start_spin.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Loop(BlockType::Empty),
                    Instr::Br(0),
                    Instr::End,
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::End],
            },
        ]);
        let h_spin = kernel
            .spawn(DomainSpec::new(compile(start_spin), "entry"))
            .unwrap();
        let h_spin = h_spin
            .join_timeout(Duration::from_millis(5))
            .expect_err("infinite loop must time out");
        h_spin.cancel();
        assert_eq!(h_spin.join().result, Err(Trap::Cancelled));

        // 3. Trapping `start` skips entry export and closes owned channel endpoints.
        let (peer_tx, peer_rx) = kernel.create_channel(2, 64);
        let mut trap_caps = CapTable::new();
        let _h_tx = trap_caps.insert(peer_tx).unwrap();
        let mut start_trap = Module::default();
        start_trap
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
        start_trap
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![ValType::I32],
            }));
        start_trap.functions.extend([0, 1]);
        start_trap.start = Some(0);
        start_trap.exports.push(Export {
            name: "entry".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        start_trap.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![Instr::Unreachable, Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(99), Instr::End],
            },
        ]);
        let mut trap_spec = DomainSpec::new(compile(start_trap), "entry");
        trap_spec.caps = trap_caps;
        let trap_out = kernel.spawn(trap_spec).unwrap().join();
        assert_eq!(trap_out.result, Err(Trap::Unreachable));
        assert_eq!(peer_rx.recv_host(), Err(ChannelError::Closed));
    }

    #[test]
    fn kernel_drop_cancels_runnable_and_parked_domains_and_releases_endpoints() {
        for workers in [1usize, 3] {
            let kernel = Kernel::new(workers);

            let mut spin_mod = Module::default();
            spin_mod.types.push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
            spin_mod.functions.push(0);
            spin_mod.exports.push(Export {
                name: "spin".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            });
            spin_mod.codes.push(FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Loop(BlockType::Empty),
                    Instr::Br(0),
                    Instr::End,
                    Instr::End,
                ],
            });

            let (host_tx, dom_rx) = kernel.create_channel(2, 64);
            let mut recv_caps = CapTable::new();
            let h_rx = recv_caps.insert(dom_rx).unwrap();
            let mut recv_mod = Module::default();
            add_ring_enter_import(&mut recv_mod);
            recv_mod.types.push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![ValType::I32],
            }));
            recv_mod.memories.push(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(1),
                },
            });
            recv_mod.functions.push(1);
            recv_mod.exports.push(Export {
                name: "wait".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            });
            let mut body = Vec::new();
            push_sqe_instrs(
                &mut body,
                64,
                OP_IPC_RECV,
                Instr::I32Const(h_rx.raw() as i32),
                0,
                16,
                0,
                1,
            );
            body.extend([
                Instr::I32Const(64),
                Instr::I32Const(1),
                Instr::I32Const(128),
                Instr::I32Const(1),
                Instr::I32Const(1),
                Instr::Call(0),
                Instr::End,
            ]);
            recv_mod.codes.push(FuncBody {
                locals: vec![],
                body,
            });

            let mut done_mod = Module::default();
            done_mod.types.push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![ValType::I32],
            }));
            done_mod.functions.push(0);
            done_mod.exports.push(Export {
                name: "ok".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            });
            done_mod.codes.push(FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(77), Instr::End],
            });

            let h_done = kernel
                .spawn(DomainSpec::new(compile(done_mod), "ok"))
                .unwrap();
            assert_eq!(h_done.join().result, Ok(vec![Val::I32(77)]));

            let mut recv_spec = DomainSpec::new(compile(recv_mod), "wait");
            recv_spec.caps = recv_caps;
            let h_parked = kernel.spawn(recv_spec).unwrap();
            let h_spin = kernel
                .spawn(DomainSpec::new(compile(spin_mod), "spin"))
                .unwrap();

            thread::sleep(Duration::from_millis(10));
            drop(kernel);

            assert_eq!(h_spin.join().result, Err(Trap::Cancelled));
            assert_eq!(h_parked.join().result, Err(Trap::Cancelled));
            assert_eq!(host_tx.send_host(b"x".to_vec()), Err(ChannelError::Closed));
        }
    }

    #[test]
    fn zircon_ring_recv_short_buffer_preserves_message_and_reports_exact_len() {
        let kernel = Kernel::new(1);
        let (tx, rx) = kernel.create_channel(4, 64);
        tx.send_host(b"hello_sho!".to_vec()).unwrap(); // 10 bytes
        drop(tx);

        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();

        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
            ],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        // Batch 3 SQEs at once:
        // SQE 0: OOB buffer -> status -3, message preserved
        push_sqe_instrs(
            &mut body,
            64,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0x20000,
            16,
            0,
            1,
        );
        // SQE 1: short buffer (cap 4) -> status -5, aux = 10, message preserved
        push_sqe_instrs(
            &mut body,
            96,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0,
            4,
            0,
            2,
        );
        // SQE 2: sufficient buffer (cap 16) -> status 10, aux = 10, mem[0..10] = "hello_sho!"
        push_sqe_instrs(
            &mut body,
            128,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0,
            16,
            0,
            3,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(3),
            Instr::I32Const(256),
            Instr::I32Const(3),
            Instr::I32Const(3),
            Instr::Call(0), // returns 3 CQEs
            // CQE 0 status (-3)
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            // CQE 1 status (-5)
            Instr::I32Const(272),
            Instr::I32Load(ma(8)),
            // CQE 1 aux (10)
            Instr::I32Const(272),
            Instr::I32Load(ma(12)),
            // CQE 2 status (10)
            Instr::I32Const(288),
            Instr::I32Load(ma(8)),
            // mem[0..4] ("hell")
            Instr::I32Const(0),
            Instr::I32Load(ma(0)),
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let mut spec = DomainSpec::new(compile(m), "run");
        spec.caps = caps;
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![
                Val::I32(3),
                Val::I32(RING_EFAULT),
                Val::I32(RING_EBUFFER_TOO_SMALL),
                Val::I32(10),
                Val::I32(10),
                Val::I32(u32::from_le_bytes(*b"hell") as i32),
            ])
        );
    }

    #[test]
    fn log_limits_fuel_metering_and_ipc_send_admission_before_copy() {
        let kernel = Kernel::new(1);

        // 1. Batched OP_LOG enforces per-message and per-domain total byte caps (-4).
        let mut log_mod = Module::default();
        add_ring_enter_import(&mut log_mod);
        log_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        }));
        log_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        log_mod.functions.push(1);
        log_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = vec![
            Instr::I32Const(0),
            Instr::I32Const(b'a' as i32),
            Instr::I32Const(100),
            Instr::MemoryFill(0),
        ];
        push_sqe_instrs(&mut body, 256, OP_LOG, Instr::I32Const(0), 0, 40, 0, 1);
        push_sqe_instrs(&mut body, 288, OP_LOG, Instr::I32Const(0), 0, 30, 0, 2);
        push_sqe_instrs(&mut body, 320, OP_LOG, Instr::I32Const(0), 0, 30, 0, 3);
        push_sqe_instrs(&mut body, 352, OP_LOG, Instr::I32Const(0), 0, 10, 0, 4);
        body.extend([
            Instr::I32Const(256),
            Instr::I32Const(4),
            Instr::I32Const(512),
            Instr::I32Const(4),
            Instr::I32Const(4),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(512),
            Instr::I32Load(ma(8)),
            Instr::I32Const(528),
            Instr::I32Load(ma(8)),
            Instr::I32Const(544),
            Instr::I32Load(ma(8)),
            Instr::I32Const(560),
            Instr::I32Load(ma(8)),
            Instr::End,
        ]);
        log_mod.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let mut spec = DomainSpec::new(compile(log_mod), "run");
        spec.caps.set_allow_log(true);
        spec.max_log_message_bytes = 32;
        spec.max_log_total_bytes = 64;
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![
                Val::I32(RING_ELIMIT),
                Val::I32(RING_OK),
                Val::I32(RING_OK),
                Val::I32(RING_ELIMIT),
            ])
        );
        assert_eq!(out.logs.len(), 2);

        // 2. Large OP_LOG with tiny fuel budget traps OutOfFuel.
        let mut fuel_log = Module::default();
        add_ring_enter_import(&mut fuel_log);
        fuel_log.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        fuel_log.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        fuel_log.functions.push(1);
        fuel_log.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut fbody = Vec::new();
        push_sqe_instrs(&mut fbody, 5000, OP_LOG, Instr::I32Const(0), 0, 4096, 0, 1);
        fbody.extend([
            Instr::I32Const(5000),
            Instr::I32Const(1),
            Instr::I32Const(5100),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::End,
        ]);
        fuel_log.codes.push(FuncBody {
            locals: vec![],
            body: fbody,
        });
        let mut fspec = DomainSpec::new(compile(fuel_log), "run");
        fspec.caps.set_allow_log(true);
        fspec.config.fuel_budget = 10;
        let fout = kernel.spawn(fspec).unwrap().join();
        assert_eq!(fout.result, Err(Trap::OutOfFuel));
        assert!(fout.logs.is_empty());

        // 3. OP_IPC_SEND checks capability rights and channel `max_bytes` BEFORE copy.
        let (tx, _rx) = kernel.create_channel(2, 16);
        let mut scaps = CapTable::new();
        let h_tx = scaps.insert(tx).unwrap();
        let mut send_mod = Module::default();
        add_ring_enter_import(&mut send_mod);
        send_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32],
        }));
        send_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        send_mod.functions.push(1);
        send_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut sbody = Vec::new();
        push_sqe_instrs(
            &mut sbody,
            64,
            OP_IPC_SEND,
            Instr::I32Const(9999),
            0,
            64 * 1024 * 1024,
            0,
            1,
        );
        push_sqe_instrs(
            &mut sbody,
            96,
            OP_IPC_SEND,
            Instr::I32Const(h_tx.raw() as i32),
            0,
            32,
            0,
            2,
        );
        sbody.extend([
            Instr::I32Const(64),
            Instr::I32Const(2),
            Instr::I32Const(256),
            Instr::I32Const(2),
            Instr::I32Const(2),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::I32Const(272),
            Instr::I32Load(ma(8)),
            Instr::End,
        ]);
        send_mod.codes.push(FuncBody {
            locals: vec![],
            body: sbody,
        });
        let mut sspec = DomainSpec::new(compile(send_mod), "run");
        sspec.caps = scaps;
        let sout = kernel.spawn(sspec).unwrap().join();
        assert_eq!(
            sout.result,
            Ok(vec![Val::I32(RING_EPERM), Val::I32(RING_EFAULT)])
        );

        // 4. Empty OP_LOG calls bounded by `max_log_entries`.
        let mut empty_log_mod = Module::default();
        add_ring_enter_import(&mut empty_log_mod);
        empty_log_mod
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![ValType::I32, ValType::I32, ValType::I32],
            }));
        empty_log_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        empty_log_mod.functions.push(1);
        empty_log_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut ebody = Vec::new();
        push_sqe_instrs(&mut ebody, 64, OP_LOG, Instr::I32Const(0), 0, 0, 0, 1);
        push_sqe_instrs(&mut ebody, 96, OP_LOG, Instr::I32Const(0), 0, 0, 0, 2);
        push_sqe_instrs(&mut ebody, 128, OP_LOG, Instr::I32Const(0), 0, 0, 0, 3);
        ebody.extend([
            Instr::I32Const(64),
            Instr::I32Const(3),
            Instr::I32Const(256),
            Instr::I32Const(3),
            Instr::I32Const(3),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::I32Const(272),
            Instr::I32Load(ma(8)),
            Instr::I32Const(288),
            Instr::I32Load(ma(8)),
            Instr::End,
        ]);
        empty_log_mod.codes.push(FuncBody {
            locals: vec![],
            body: ebody,
        });
        let mut espec = DomainSpec::new(compile(empty_log_mod), "run");
        espec.caps.set_allow_log(true);
        espec.max_log_entries = 2;
        let eout = kernel.spawn(espec).unwrap().join();
        assert_eq!(
            eout.result,
            Ok(vec![
                Val::I32(RING_OK),
                Val::I32(RING_OK),
                Val::I32(RING_ELIMIT),
            ])
        );
        assert_eq!(eout.logs.len(), 2);
    }

    #[test]
    fn guest_ring_persistent_timeout_and_cancel_across_calls() {
        // Arms an OP_IPC_RECV (on empty channel) + 10ms OP_TIMEOUT in call #1 with
        // min_complete=1: timeout wins while OP_IPC_RECV stays persistently armed!
        // Call #2 submits OP_CANCEL targeting the still-armed OP_IPC_RECV and
        // reaps both the canceled RECV (-7) and cancel OK (0).
        let kernel = Kernel::new(2);
        let (_tx, rx) = kernel.create_channel(2, 64);
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();

        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
            ],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        // Call #1: SQE 0 = OP_IPC_RECV (ud=101), SQE 1 = OP_TIMEOUT 10ms (ud=202), min_complete=1
        push_sqe_instrs(
            &mut body,
            64,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0,
            16,
            0,
            101,
        );
        push_sqe_instrs(
            &mut body,
            96,
            OP_TIMEOUT,
            Instr::I32Const(0),
            0,
            0,
            10_000_000,
            202,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(2),
            Instr::I32Const(256),
            Instr::I32Const(2),
            Instr::I32Const(1),
            Instr::Call(0), // -> n1 == 1
            // ud1 = mem[256] (202)
            Instr::I32Const(256),
            Instr::I32Load(ma(0)),
        ]);
        // Call #2: cancel persistently armed ud=101 (ud=303), min_complete=2
        push_sqe_instrs(&mut body, 64, OP_CANCEL, Instr::I32Const(0), 0, 0, 101, 303);
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(320),
            Instr::I32Const(2),
            Instr::I32Const(2),
            Instr::Call(0), // -> n2 == 2
            // cqe0 status (RING_ECANCELED == -7)
            Instr::I32Const(320),
            Instr::I32Load(ma(8)),
            // cqe1 status (RING_OK == 0)
            Instr::I32Const(336),
            Instr::I32Load(ma(8)),
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let mut spec = DomainSpec::new(compile(m), "run");
        spec.caps = caps;
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![
                Val::I32(1),
                Val::I32(202),
                Val::I32(2),
                Val::I32(RING_ECANCELED),
                Val::I32(RING_OK),
            ])
        );
    }

    #[test]
    fn host_completion_ring_multiplexes_channels_domains_timers_and_cancel() {
        let kernel = Kernel::new(2);
        let mut ring = CompletionRing::new().expect("create CompletionRing");
        assert!(ring.as_raw_fd() >= 0);
        let _borrowed = ring.as_fd();

        // Spawn a tiny domain that echoes one IPC message back.
        let (in_tx, in_rx) = kernel.create_channel(4, 64);
        let (out_tx, out_rx) = kernel.create_channel(4, 64);
        let mut caps = CapTable::new();
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "echo".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        push_sqe_instrs(
            &mut body,
            64,
            OP_IPC_RECV,
            Instr::I32Const(h_in.raw() as i32),
            0,
            16,
            0,
            1,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
        ]);
        push_sqe_instrs(
            &mut body,
            64,
            OP_IPC_SEND,
            Instr::I32Const(h_out.raw() as i32),
            0,
            4,
            0,
            2,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(99),
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });
        let mut spec = DomainSpec::new(compile(m), "echo");
        spec.caps = caps;
        let dom_handle = kernel.spawn(spec).unwrap();

        // Submit RecvChannel + JoinDomain + long Timeout + SendChannel onto one CompletionRing!
        ring.submit(Sqe::RecvChannel {
            user_data: 10,
            endpoint: out_rx,
        })
        .unwrap();
        ring.submit(Sqe::JoinDomain {
            user_data: 20,
            handle: dom_handle,
        })
        .unwrap();
        ring.submit(Sqe::Timeout {
            user_data: 30,
            duration: Duration::from_secs(30),
        })
        .unwrap();
        ring.submit(Sqe::SendChannel {
            user_data: 40,
            endpoint: in_tx,
            data: b"ping".to_vec(),
        })
        .unwrap();

        let mut got_send = false;
        let mut got_recv = None;
        let mut got_join = None;
        while !(got_send && got_recv.is_some() && got_join.is_some()) {
            for cqe in ring.submit_and_wait(1).unwrap() {
                match (cqe.user_data, cqe.result) {
                    (40, CqeResult::Sent(Ok(()))) => got_send = true,
                    (10, CqeResult::Received(Ok(bytes))) => got_recv = Some(bytes),
                    (20, CqeResult::DomainJoined(out)) => got_join = Some(out.result),
                    other => panic!("unexpected cqe: {other:?}"),
                }
            }
        }
        assert_eq!(got_recv, Some(b"ping".to_vec()));
        assert_eq!(got_join, Some(Ok(vec![Val::I32(99)])));

        // Cancel the 30s timeout and verify both Canceled + CancelResult(true) arrive cleanly.
        ring.submit(Sqe::Cancel {
            user_data: 50,
            target_user_data: 30,
        })
        .unwrap();
        let cqes = ring.submit_and_wait(2).unwrap();
        assert_eq!(cqes.len(), 2);
        assert!(
            cqes.iter()
                .any(|c| c.user_data == 30 && matches!(c.result, CqeResult::Canceled))
        );
        assert!(
            cqes.iter()
                .any(|c| c.user_data == 50 && matches!(c.result, CqeResult::CancelResult(true)))
        );

        // Also test a short 5ms Linux io_uring timeout completes naturally.
        ring.submit(Sqe::Timeout {
            user_data: 60,
            duration: Duration::from_millis(5),
        })
        .unwrap();
        let t_cqes = ring.submit_and_wait(1).unwrap();
        assert_eq!(t_cqes.len(), 1);
        assert_eq!(t_cqes[0].user_data, 60);
        assert!(matches!(t_cqes[0].result, CqeResult::Timeout));
    }

    #[test]
    fn ring_enter_caps_unreaped_cqes_and_aborts_immediately_on_fuel_trap() {
        let kernel = Kernel::new(1);

        // 1. Submitting with cq_cap=0 repeatedly hits MAX_READY_GUEST_CQES -> RING_ELIMIT (-4).
        let mut flood = Module::default();
        add_ring_enter_import(&mut flood);
        flood.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        flood.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        flood.functions.push(1);
        flood.exports.push(Export {
            name: "flood".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        // Write 1 OP_TIMEOUT(0) SQE at mem[0..32]
        push_sqe_instrs(&mut body, 0, OP_TIMEOUT, Instr::I32Const(0), 0, 0, 0, 1);
        // Loop calling ring_enter(0, 1, 0, 0, 0) until rc < 0, return rc.
        body.extend([
            Instr::Loop(BlockType::Empty),
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::I32Const(0),
            Instr::I32Const(0),
            Instr::I32Const(0),
            Instr::Call(0),
            Instr::LocalTee(0),
            Instr::I32Const(0),
            Instr::I32GeS,
            Instr::BrIf(0),
            Instr::End,
            Instr::LocalGet(0),
            Instr::End,
        ]);
        flood.codes.push(FuncBody {
            locals: vec![ValType::I32],
            body,
        });
        let out = kernel
            .spawn(DomainSpec::new(compile(flood), "flood"))
            .unwrap()
            .join();
        assert_eq!(out.result, Ok(vec![Val::I32(RING_ELIMIT)]));

        // 2. Fuel exhaustion on SQE 0 aborts immediately without parking on SQE 1 (long timeout).
        let mut mid_fuel = Module::default();
        add_ring_enter_import(&mut mid_fuel);
        mid_fuel.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        mid_fuel.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        mid_fuel.functions.push(1);
        mid_fuel.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut mbody = Vec::new();
        // SQE 0: large OP_LOG exceeding tiny fuel budget
        push_sqe_instrs(&mut mbody, 5000, OP_LOG, Instr::I32Const(0), 0, 4096, 0, 1);
        // SQE 1: 60-second OP_TIMEOUT (would hang test if SQE 0 did not abort immediately!)
        push_sqe_instrs(
            &mut mbody,
            5032,
            OP_TIMEOUT,
            Instr::I32Const(0),
            0,
            0,
            60_000_000_000,
            2,
        );
        mbody.extend([
            Instr::I32Const(5000),
            Instr::I32Const(2),
            Instr::I32Const(6000),
            Instr::I32Const(2),
            Instr::I32Const(2),
            Instr::Call(0),
            Instr::End,
        ]);
        mid_fuel.codes.push(FuncBody {
            locals: vec![],
            body: mbody,
        });
        let mut fspec = DomainSpec::new(compile(mid_fuel), "run");
        fspec.caps.set_allow_log(true);
        fspec.config.fuel_budget = 10;
        let fout = kernel.spawn(fspec).unwrap().join();
        assert_eq!(fout.result, Err(Trap::OutOfFuel));
    }

    #[test]
    fn completion_ring_try_reap_flushes_defer_taskrun_timer_and_handles_max_duration() {
        let mut ring = CompletionRing::new().expect("create CompletionRing");
        ring.submit(Sqe::Timeout {
            user_data: 1,
            duration: Duration::from_millis(5),
        })
        .unwrap();

        // Wait via external POSIX `poll()` on `as_raw_fd()`, then reap strictly via `try_reap()`.
        let mut pfd = libc::pollfd {
            fd: ring.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: Valid pointer to single `pollfd`.
        let ready = unsafe { libc::poll(&raw mut pfd, 1, 2000) };
        assert!(
            ready > 0,
            "CompletionRing fd must signal POLLIN on timer expiry"
        );
        let cqe = ring
            .try_reap()
            .expect("try_reap must flush DEFER_TASKRUN timer completion without livelock");
        assert_eq!(cqe.user_data, 1);
        assert!(matches!(cqe.result, CqeResult::Timeout));

        // Duration::MAX must clamp cleanly (no negative tv_sec / EINVAL deadlock) and cancel cleanly.
        ring.submit(Sqe::Timeout {
            user_data: 2,
            duration: Duration::MAX,
        })
        .unwrap();
        ring.submit(Sqe::Cancel {
            user_data: 3,
            target_user_data: 2,
        })
        .unwrap();
        let cqes = ring.submit_and_wait(2).unwrap();
        assert!(
            cqes.iter()
                .any(|c| c.user_data == 2 && matches!(c.result, CqeResult::Canceled))
        );

        // DomainHandle::join_timeout(Duration::MAX) must not panic on Instant overflow.
        let kernel = Kernel::new(1);
        let mut ok_mod = Module::default();
        ok_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        ok_mod.functions.push(0);
        ok_mod.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        ok_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(123), Instr::End],
        });
        let h = kernel
            .spawn(DomainSpec::new(compile(ok_mod), "ok"))
            .unwrap();
        let out = h.join_timeout(Duration::MAX).expect("join_timeout MAX");
        assert_eq!(out.result, Ok(vec![Val::I32(123)]));
    }

    #[test]
    fn domain_log_sink_streams_live_and_enforces_quotas() {
        let kernel = Kernel::new(1);
        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = vec![
            Instr::I32Const(0),
            Instr::I32Const(b'x' as i32),
            Instr::I32Const(3),
            Instr::MemoryFill(0),
        ];
        push_sqe_instrs(&mut body, 64, OP_LOG, Instr::I32Const(0), 0, 3, 0, 1);
        push_sqe_instrs(&mut body, 96, OP_LOG, Instr::I32Const(0), 0, 3, 0, 2);
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(2),
            Instr::I32Const(256),
            Instr::I32Const(2),
            Instr::I32Const(2),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::I32Const(272),
            Instr::I32Load(ma(8)),
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let streamed = Arc::new(Mutex::new(Vec::new()));
        let streamed_cb = Arc::clone(&streamed);
        let mut spec = DomainSpec::new(compile(m), "run");
        spec.caps.set_allow_log(true);
        spec.max_log_entries = 1;
        spec.log_sink = Some(Arc::new(move |line: &str| {
            streamed_cb.lock().unwrap().push(line.to_owned());
        }));
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![Val::I32(RING_OK), Val::I32(RING_ELIMIT)])
        );
        assert!(out.logs.is_empty(), "streamed logs must not double-buffer");
        assert_eq!(*streamed.lock().unwrap(), vec!["xxx".to_owned()]);
    }

    /// Minimal valid dynamic WASM binary:
    ///   (import "env" "memory" (memory 1))
    ///   (import "env" "add_ten" (func (param i32) (result i32)))
    ///   (func (export "entry") (param i32) (result i32)
    ///     ;; mem[0x204] = add_ten(mem[0x200] + param0)
    ///     i32.const 0x204
    ///     i32.const 0x200
    ///     i32.load
    ///     local.get 0
    ///     i32.add
    ///     call 0
    ///     local.tee 0
    ///     i32.store
    ///     local.get 0)
    fn sample_dynamic_child_wasm() -> Vec<u8> {
        let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        let push_sec = |dst: &mut Vec<u8>, id: u8, payload: &[u8]| {
            dst.push(id);
            dst.push(payload.len() as u8);
            dst.extend_from_slice(payload);
        };
        // Type 0: (i32) -> (i32)
        push_sec(&mut out, 1, &[1, 0x60, 1, 0x7f, 1, 0x7f]);
        // Imports: env.memory (min 1), env.add_ten (type 0)
        push_sec(
            &mut out,
            2,
            &[
                2, 3, b'e', b'n', b'v', 6, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, 1, 3,
                b'e', b'n', b'v', 7, b'a', b'd', b'd', b'_', b't', b'e', b'n', 0x00, 0,
            ],
        );
        // Func 1: type 0
        push_sec(&mut out, 3, &[1, 0]);
        // Export "entry" -> func 1
        push_sec(&mut out, 7, &[1, 5, b'e', b'n', b't', b'r', b'y', 0x00, 1]);
        // Code for func 1
        let body: &[u8] = &[
            0, // 0 local decls
            0x41, 0x84, 0x04, // i32.const 0x204
            0x41, 0x80, 0x04, // i32.const 0x200
            0x28, 0x02, 0x00, // i32.load align=2 off=0
            0x20, 0x00, // local.get 0
            0x6a, // i32.add
            0x10, 0x00, // call 0 (env.add_ten)
            0x22, 0x00, // local.tee 0
            0x36, 0x02, 0x00, // i32.store align=2 off=0
            0x20, 0x00, // local.get 0
            0x0b, // end
        ];
        let mut code_sec = vec![1, body.len() as u8];
        code_sec.extend_from_slice(body);
        push_sec(&mut out, 10, &code_sec);
        out
    }

    #[test]
    fn dynamic_wasm_loader_capability_linking_unload_and_quotas() {
        use crate::binary::{DataMode, DataSegment, RefType, TableDef, TableType};

        let kernel = Kernel::new(2);
        let child_wasm = sample_dynamic_child_wasm();
        let child_len = child_wasm.len() as i32;

        // Build host-guest module that:
        //   - imports sho.ring_enter (func 0)
        //   - exports memory, __indirect_function_table, add_ten (func 1)
        //   - func 2 `run(mode: i32) -> i32`:
        //       mode 0: compile + instantiate + call_indirect(5) + check mem[0x204] + unload -> return result
        //       mode 1: compile + instantiate + unload + stale call_indirect -> traps UninitializedElement
        //       mode 2: attempt compile without CODE_LOAD -> returns RING_EPERM
        //       mode 3: compile malformed bytes -> returns RING_EINVAL
        //       mode 4: compile/instantiate/unload loop 4 times (verifies table slot recycling + quota)
        let mut m = Module::default();
        let _ring_fn = add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // type 1
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(2),
            },
        });
        m.tables.push(TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(0, Some(8)),
            },
            init: None,
        });
        m.functions.extend([1, 1]); // func 1 = add_ten, func 2 = run
        m.exports.extend([
            Export {
                name: "memory".to_owned(),
                kind: ExportKind::Memory,
                index: 0,
            },
            Export {
                name: "__indirect_function_table".to_owned(),
                kind: ExportKind::Table,
                index: 0,
            },
            Export {
                name: "add_ten".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            },
            Export {
                name: "run".to_owned(),
                kind: ExportKind::Func,
                index: 2,
            },
        ]);
        // Place valid child WASM at 0x1000, malformed bytes at 0x2000, initial i32(30) at 0x200.
        m.data.extend([
            DataSegment {
                mode: DataMode::Active {
                    mem_idx: 0,
                    offset: vec![Instr::I32Const(0x1000), Instr::End],
                },
                data: child_wasm,
            },
            DataSegment {
                mode: DataMode::Active {
                    mem_idx: 0,
                    offset: vec![Instr::I32Const(0x2000), Instr::End],
                },
                data: vec![0xde, 0xad, 0xbe, 0xef],
            },
            DataSegment {
                mode: DataMode::Active {
                    mem_idx: 0,
                    offset: vec![Instr::I32Const(0x200), Instr::End],
                },
                data: 30i32.to_le_bytes().to_vec(),
            },
        ]);

        // Func 1: add_ten(x) -> x + 10
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(10),
                Instr::I32Add,
                Instr::End,
            ],
        });

        // Func 2: run(mode: i32) -> i32
        // Locals: 0=mode, 1=mod_id, 2=slot_idx, 3=ret, 4=iter
        let mut body = Vec::new();
        // mode == 3: malformed compile -> return CQE.status
        body.extend([
            Instr::LocalGet(0),
            Instr::I32Const(3),
            Instr::I32Eq,
            Instr::If(BlockType::Empty),
        ]);
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_COMPILE,
            Instr::I32Const(0),
            0x2000,
            4,
            0,
            10,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::Return,
            Instr::End,
        ]);

        // mode == 4: loop 4 times compile -> instantiate -> call_indirect(1) -> unload
        body.extend([
            Instr::LocalGet(0),
            Instr::I32Const(4),
            Instr::I32Eq,
            Instr::If(BlockType::Empty),
            Instr::I32Const(4),
            Instr::LocalSet(4),
            Instr::Loop(BlockType::Empty),
        ]);
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_COMPILE,
            Instr::I32Const(0),
            0x1000,
            child_len,
            0,
            20,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::I32Const(0),
            Instr::I32Ne,
            Instr::If(BlockType::Empty),
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::Return,
            Instr::End,
            Instr::I32Const(256),
            Instr::I32Load(ma(12)),
            Instr::LocalSet(1),
        ]);
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_INSTANTIATE,
            Instr::LocalGet(1),
            0,
            0,
            0,
            21,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(12)),
            Instr::LocalSet(2),
            // call_indirect(1, slot) -> writes 30+1+10=41
            Instr::I32Const(1),
            Instr::LocalGet(2),
            Instr::CallIndirect {
                type_idx: 1,
                table_idx: 0,
            },
            Instr::LocalSet(3),
        ]);
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_UNLOAD,
            Instr::LocalGet(1),
            0,
            0,
            0,
            22,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::LocalGet(4),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalTee(4),
            Instr::BrIf(0),
            Instr::End, // loop
            Instr::LocalGet(3),
            Instr::Return,
            Instr::End, // if mode == 4
        ]);

        // Modes 0, 1, 2: compile valid child WASM
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_COMPILE,
            Instr::I32Const(0),
            0x1000,
            child_len,
            0,
            1,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256),
            Instr::I32Load(ma(8)), // status
            Instr::I32Const(0),
            Instr::I32Ne,
            Instr::If(BlockType::Empty),
            Instr::I32Const(256),
            Instr::I32Load(ma(8)),
            Instr::Return,
            Instr::End,
            Instr::I32Const(256),
            Instr::I32Load(ma(12)), // aux = mod_id
            Instr::LocalSet(1),
        ]);
        // Instantiate with output buffer at 0x300 (len=4)
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_INSTANTIATE,
            Instr::LocalGet(1),
            0x300,
            4,
            0,
            2,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(0x300),
            Instr::I32Load(ma(0)),
            Instr::LocalSet(2), // slot_idx
            // Invoke dynamically loaded native code: 30 + 5 + 10 = 45
            Instr::I32Const(5),
            Instr::LocalGet(2),
            Instr::CallIndirect {
                type_idx: 1,
                table_idx: 0,
            },
            Instr::LocalSet(3),
        ]);
        // Unload module (clears slot to null)
        push_sqe_instrs(
            &mut body,
            64,
            OP_MODULE_UNLOAD,
            Instr::LocalGet(1),
            0,
            0,
            0,
            3,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            // If mode == 1, call stale slot -> MUST trap UninitializedElement
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Eq,
            Instr::If(BlockType::Empty),
            Instr::I32Const(1),
            Instr::LocalGet(2),
            Instr::CallIndirect {
                type_idx: 1,
                table_idx: 0,
            },
            Instr::Return,
            Instr::End,
            // Return ret + mem[0x204] (45 + 45 = 90)
            Instr::LocalGet(3),
            Instr::I32Const(0x204),
            Instr::I32Load(ma(0)),
            Instr::I32Add,
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32; 4],
            body,
        });
        let compiled = compile(m);

        // 1. Default-deny: without `allow_code_load`, OP_MODULE_COMPILE returns RING_EPERM.
        let mut spec_denied = DomainSpec::new(Arc::clone(&compiled), "run");
        spec_denied.args = vec![Val::I32(2)];
        assert_eq!(
            kernel.spawn(spec_denied).unwrap().join().result,
            Ok(vec![Val::I32(RING_EPERM)])
        );

        // 2. Authorized compile -> instantiate -> native call_indirect -> shared mem & callback -> unload.
        let mut spec_ok = DomainSpec::new(Arc::clone(&compiled), "run");
        spec_ok.args = vec![Val::I32(0)];
        spec_ok.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(spec_ok).unwrap().join().result,
            Ok(vec![Val::I32(90)])
        );

        // 3. Stale call_indirect after OP_MODULE_UNLOAD traps cleanly with UninitializedElement.
        let mut spec_stale = DomainSpec::new(Arc::clone(&compiled), "run");
        spec_stale.args = vec![Val::I32(1)];
        spec_stale.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(spec_stale).unwrap().join().result,
            Err(Trap::UninitializedElement)
        );

        // 4. Malformed WASM binary returns RING_EINVAL cleanly without trapping domain.
        let mut spec_bad = DomainSpec::new(Arc::clone(&compiled), "run");
        spec_bad.args = vec![Val::I32(3)];
        spec_bad.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(spec_bad).unwrap().join().result,
            Ok(vec![Val::I32(RING_EINVAL)])
        );

        // 5. Repeated compile/instantiate/unload recycles table slots and enforces cumulative code quota.
        let mut spec_loop = DomainSpec::new(Arc::clone(&compiled), "run");
        spec_loop.args = vec![Val::I32(4)];
        spec_loop.caps.set_allow_code_load(true);
        spec_loop.max_dynamic_modules = 1; // only 1 active at a time, unloaded each iteration!
        assert_eq!(
            kernel.spawn(spec_loop).unwrap().join().result,
            Ok(vec![Val::I32(41)])
        );

        // 6. Tight cumulative native code quota rejects excess compilation with RING_ELIMIT.
        let mut spec_quota = DomainSpec::new(compiled, "run");
        spec_quota.args = vec![Val::I32(4)];
        spec_quota.caps.set_allow_code_load(true);
        spec_quota.max_dynamic_code_bytes = 64; // too small for even 1 compiled module
        assert_eq!(
            kernel.spawn(spec_quota).unwrap().join().result,
            Ok(vec![Val::I32(RING_ELIMIT)])
        );
    }

    #[test]
    fn dynamic_wasm_start_preserves_trap_frame_and_enforces_mapped_quotas() {
        let kernel = Kernel::new(1);

        // Child A: valid module with a `start` function that writes 77 into mem[0x300].
        // Type 0: () -> ()
        // Import 0: "env"."memory" (min 1)
        // Func 0: start -> i32.const 0x300; i32.const 77; i32.store 0
        let child_with_start: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00,
            0x00, // type 0: () -> ()
            0x02, 0x0f, 0x01, // import section
            0x03, b'e', b'n', b'v', 0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, 0x01,
            0x03, 0x02, 0x01, 0x00, // func 0: type 0
            0x08, 0x01, 0x00, // start section: func 0
            0x0a, 0x0d, 0x01, 0x0b, 0x00, // code: 0 locals
            0x41, 0x80, 0x06, // i32.const 0x300 (768)
            0x41, 0xcd, 0x00, // i32.const 77
            0x36, 0x02, 0x00, // i32.store align=2 offset=0
            0x0b,
        ];

        // Child B: `start` spins in an infinite loop -> must unwind outer domain with OutOfFuel.
        let child_spin_start: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00, 0x08, 0x01, 0x00, // start func 0
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40, // loop
            0x0c, 0x00, // br 0
            0x0b, // end loop
            0x0b,
        ];

        // Child C: minimal empty 8-byte `(module)` (0 code bytes, still charges >= 4096 mapped bytes).
        let child_empty: Vec<u8> = b"\0asm\x01\x00\x00\x00".to_vec();

        // Build host guest module accepting `mode: i32`:
        //   0 = compile + instantiate child_with_start, verify mem[0x300]==77, then OOB load -> MemoryOutOfBounds
        //   1 = compile + instantiate child_with_start, then `unreachable` -> Unreachable
        //   2 = compile + instantiate child_spin_start -> OutOfFuel
        //   3 = compile child_empty 3 times under max_dynamic_code_bytes = 8192 -> 3rd returns RING_ELIMIT
        use crate::binary::{DataMode, DataSegment, Limits, MemType};
        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // type 1
        m.functions.push(1);
        m.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(2),
                is_64: false,
            },
        });
        m.exports.push(Export {
            name: "memory".to_owned(),
            kind: ExportKind::Memory,
            index: 0,
        });
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.data.push(DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x1000), Instr::End],
            },
            data: child_with_start.clone(),
        });
        m.data.push(DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x2000), Instr::End],
            },
            data: child_spin_start.clone(),
        });
        m.data.push(DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x3000), Instr::End],
            },
            data: child_empty.clone(),
        });

        let mut body = Vec::new();
        // mode == 3: compile empty module 3 times, return 3rd status.
        body.extend([
            Instr::LocalGet(0),
            Instr::I32Const(3),
            Instr::I32Eq,
            Instr::If(BlockType::Empty),
            Instr::I32Const(0),
            Instr::LocalSet(1), // i = 0
            Instr::Loop(BlockType::Empty),
        ]);
        push_sqe_instrs(
            &mut body,
            0,
            OP_MODULE_COMPILE,
            Instr::I32Const(0),
            0x3000,
            child_empty.len() as i32,
            0,
            10,
        );
        body.extend([
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256 + 8),
            Instr::I32Load(ma(0)),
            Instr::LocalTee(2),
            Instr::I32Const(0),
            Instr::I32LtS,
            Instr::If(BlockType::Empty),
            Instr::LocalGet(2),
            Instr::Return,
            Instr::End,
            Instr::LocalGet(1),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::LocalTee(1),
            Instr::I32Const(3),
            Instr::I32LtU,
            Instr::BrIf(0),
            Instr::End,
            Instr::I32Const(0),
            Instr::Return,
            Instr::End,
        ]);

        // Select child ptr/len: mode == 2 -> child_spin_start, else child_with_start
        body.extend([
            Instr::LocalGet(0),
            Instr::I32Const(2),
            Instr::I32Eq,
            Instr::If(BlockType::Empty),
            Instr::I32Const(0x2000),
            Instr::LocalSet(1),
            Instr::I32Const(child_spin_start.len() as i32),
            Instr::LocalSet(2),
            Instr::Else,
            Instr::I32Const(0x1000),
            Instr::LocalSet(1),
            Instr::I32Const(child_with_start.len() as i32),
            Instr::LocalSet(2),
            Instr::End,
        ]);

        // Compile selected child (write ptr & len dynamically into SQE at 0)
        push_sqe_instrs(
            &mut body,
            0,
            OP_MODULE_COMPILE,
            Instr::I32Const(0),
            0,
            0,
            0,
            1,
        );
        body.extend([
            Instr::I32Const(8),
            Instr::LocalGet(1),
            Instr::I32Store(ma(0)),
            Instr::I32Const(12),
            Instr::LocalGet(2),
            Instr::I32Store(ma(0)),
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::I32Const(256 + 12),
            Instr::I32Load(ma(0)),
            Instr::LocalSet(3), // mod_id
        ]);

        // Instantiate child (runs `start` re-entrantly!)
        push_sqe_instrs(
            &mut body,
            0,
            OP_MODULE_INSTANTIATE,
            Instr::LocalGet(3),
            0,
            0,
            0,
            2,
        );
        body.extend([
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::I32Const(256),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            // Verify `start` ran (mem[0x300] == 77)
            Instr::I32Const(0x300),
            Instr::I32Load(ma(0)),
            Instr::I32Const(77),
            Instr::I32Ne,
            Instr::If(BlockType::Empty),
            Instr::I32Const(-99),
            Instr::Return,
            Instr::End,
            // mode == 0 -> hardware SIGSEGV OOB load (proves outer TrapFrame still active!)
            Instr::LocalGet(0),
            Instr::I32Eqz,
            Instr::If(BlockType::Empty),
            Instr::I32Const(0x20000), // beyond 1-page memory
            Instr::I32Load(ma(0)),
            Instr::Return,
            Instr::End,
            // mode == 1 -> software trap (`unreachable`)
            Instr::Unreachable,
            Instr::End,
        ]);

        m.codes.push(FuncBody {
            locals: vec![ValType::I32; 4],
            body,
        });
        let compiled = compile(m);

        // 1. Hardware SIGSEGV after re-entrant `start` recovers cleanly as MemoryOutOfBounds!
        let mut s0 = DomainSpec::new(Arc::clone(&compiled), "run");
        s0.args = vec![Val::I32(0)];
        s0.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(s0).unwrap().join().result,
            Err(Trap::MemoryOutOfBounds)
        );

        // 2. Software trap after re-entrant `start` unwinds cleanly as Unreachable!
        let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
        s1.args = vec![Val::I32(1)];
        s1.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(s1).unwrap().join().result,
            Err(Trap::Unreachable)
        );

        // 3. Re-entrant `start` spinning infinitely unwinds cleanly as OutOfFuel!
        let mut s2 = DomainSpec::new(Arc::clone(&compiled), "run");
        s2.args = vec![Val::I32(2)];
        s2.caps.set_allow_code_load(true);
        s2.config.fuel_budget = 50_000;
        assert_eq!(
            kernel.spawn(s2).unwrap().join().result,
            Err(Trap::OutOfFuel)
        );

        // 4. Empty 0-byte-code modules still charge 4096 mapped bytes each against code quota.
        let mut s3 = DomainSpec::new(compiled, "run");
        s3.args = vec![Val::I32(3)];
        s3.caps.set_allow_code_load(true);
        s3.max_dynamic_code_bytes = 8192; // fits 2 pages, 3rd hits RING_ELIMIT
        let outcome = kernel.spawn(s3).unwrap().join();
        assert_eq!(outcome.result, Ok(vec![Val::I32(RING_ELIMIT)]));
        assert_eq!(outcome.stats.dynamic_compiles, 2);
        assert!(outcome.stats.dynamic_wasm_bytes > 0);
        assert!(outcome.stats.fuel_consumed > 0);
    }

    #[test]
    fn linked_modules_share_store_and_fuel_with_isolated_memories_and_ordered_start() {
        let kernel = Kernel::new(1);

        // Library A ("lib_a"): own 1-page memory, `start` writes 10 to mem[0],
        // exports `get_a() -> i32`, `set_a(i32)`, and `spin()`.
        let mut lib_a = Module::default();
        lib_a.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        })); // 0: () -> ()
        lib_a.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 1: () -> i32
        lib_a.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        })); // 2: (i32) -> ()
        lib_a.functions = vec![0, 1, 2, 0];
        lib_a.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
                is_64: false,
            },
        });
        lib_a.start = Some(0);
        lib_a.exports.push(Export {
            name: "get_a".into(),
            kind: ExportKind::Func,
            index: 1,
        });
        lib_a.exports.push(Export {
            name: "set_a".into(),
            kind: ExportKind::Func,
            index: 2,
        });
        lib_a.exports.push(Export {
            name: "spin".into(),
            kind: ExportKind::Func,
            index: 3,
        });
        // fn 0 (start): mem[0] = 10
        lib_a.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(10),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });
        // fn 1 (get_a): return mem[0]
        lib_a.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });
        // fn 2 (set_a): mem[0] = param 0
        lib_a.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::LocalGet(0),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });
        // fn 3 (spin): infinite loop to verify shared fuel metering
        lib_a.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });
        let compiled_a = compile(lib_a);

        // Library B ("lib_b"): imports lib_a.get_a and lib_a.set_a; `start`
        // multiplies lib_a's mem[0] by 3 (10 -> 30), proving lib_a.start ran
        // before lib_b.start. Exports `read_b() -> i32` reading its own mem[0].
        let mut lib_b = Module::default();
        lib_b.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 0: () -> i32
        lib_b.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        })); // 1: (i32) -> ()
        lib_b.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        })); // 2: () -> ()
        lib_b.imports.push(Import {
            module: "lib_a".into(),
            name: "get_a".into(),
            desc: ImportDesc::Func(0),
        }); // func 0
        lib_b.imports.push(Import {
            module: "lib_a".into(),
            name: "set_a".into(),
            desc: ImportDesc::Func(1),
        }); // func 1
        lib_b.functions = vec![2, 0]; // func 2 (start), func 3 (read_b)
        lib_b.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
                is_64: false,
            },
        });
        lib_b.start = Some(2);
        lib_b.exports.push(Export {
            name: "read_b".into(),
            kind: ExportKind::Func,
            index: 3,
        });
        // func 2 (start): lib_a.set_a(lib_a.get_a() * 3); own mem[0] = 7
        lib_b.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Call(0),
                Instr::I32Const(3),
                Instr::I32Mul,
                Instr::Call(1),
                Instr::I32Const(0),
                Instr::I32Const(7),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });
        // func 3 (read_b): return own mem[0]
        lib_b.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });
        let compiled_b = compile(lib_b);

        // Primary module: own 1-page memory, imports lib_a.{get_a, set_a, spin}
        // and lib_b.read_b. `start` writes 5 to its own mem[0] and adds 2 to lib_a (30 -> 32).
        // `run(mode)`:
        //   mode == 0 -> returns own_mem[0] + lib_b.read_b() + lib_a.get_a() = 5 + 7 + 32 = 44
        //   mode == 1 -> calls lib_a.spin()
        let mut primary = Module::default();
        primary.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 0: () -> i32
        primary.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        })); // 1: (i32) -> ()
        primary.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        })); // 2: () -> ()
        primary.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 3: (i32) -> i32
        primary.imports.push(Import {
            module: "lib_a".into(),
            name: "get_a".into(),
            desc: ImportDesc::Func(0),
        }); // 0
        primary.imports.push(Import {
            module: "lib_a".into(),
            name: "set_a".into(),
            desc: ImportDesc::Func(1),
        }); // 1
        primary.imports.push(Import {
            module: "lib_a".into(),
            name: "spin".into(),
            desc: ImportDesc::Func(2),
        }); // 2
        primary.imports.push(Import {
            module: "lib_b".into(),
            name: "read_b".into(),
            desc: ImportDesc::Func(0),
        }); // 3
        primary.functions = vec![2, 3]; // 4 = start, 5 = run
        primary.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
                is_64: false,
            },
        });
        primary.start = Some(4);
        primary.exports.push(Export {
            name: "run".into(),
            kind: ExportKind::Func,
            index: 5,
        });
        // func 4 (start): own mem[0] = 5; lib_a.set_a(lib_a.get_a() + 2)
        primary.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(5),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::Call(0),
                Instr::I32Const(2),
                Instr::I32Add,
                Instr::Call(1),
                Instr::End,
            ],
        });
        // func 5 (run)
        primary.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::If(BlockType::Empty),
                Instr::Call(2),
                Instr::End,
                Instr::I32Const(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::Call(3),
                Instr::I32Add,
                Instr::Call(0),
                Instr::I32Add,
                Instr::End,
            ],
        });
        let compiled_primary = compile(primary);

        // 1. Happy path: ordered `start` + 3 separate linear memories at offset 0.
        let mut spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
            .with_linked_module("lib_a", Arc::clone(&compiled_a))
            .with_linked_module("lib_b", Arc::clone(&compiled_b));
        spec.args = vec![Val::I32(0)];
        let outcome = kernel.spawn(spec).unwrap().join();
        assert_eq!(outcome.result, Ok(vec![Val::I32(44)]));

        // 2. Shared fuel budget: infinite loop inside linked library traps OutOfFuel.
        let mut fuel_spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
            .with_linked_module("lib_a", Arc::clone(&compiled_a))
            .with_linked_module("lib_b", Arc::clone(&compiled_b));
        fuel_spec.args = vec![Val::I32(1)];
        fuel_spec.config.fuel_budget = 2_000;
        let fuel_outcome = kernel.spawn(fuel_spec).unwrap().join();
        assert_eq!(fuel_outcome.result, Err(Trap::OutOfFuel));

        // 3. Reserved module name "sho" is rejected explicitly.
        let bad_name_spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
            .with_linked_module("sho", Arc::clone(&compiled_a));
        assert!(matches!(
            kernel.spawn(bad_name_spec),
            Err(LinkError::ReservedModuleName(ref name)) if name == "sho"
        ));

        // 4. Missing linked library fails fast with LinkError::MissingImport.
        let missing_spec = DomainSpec::new(compiled_primary, "run");
        assert!(matches!(
            kernel.spawn(missing_spec),
            Err(LinkError::MissingImport { ref module, .. }) if module == "lib_a"
        ));
    }

    #[test]
    fn ring_enter_op_clock_now_writes_utc_epoch_ms_and_validates_bounds() {
        let kernel = Kernel::new(1);
        let mut m = Module::default();
        let ring_fn = add_ring_enter_import(&mut m);
        let run_ty = m.types.len() as u32;
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32], // (ptr, len) -> status
            results: vec![ValType::I64],
        }));
        m.functions.push(run_ty);
        m.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
                is_64: false,
            },
        });
        m.exports.push(Export {
            name: "memory".to_owned(),
            kind: ExportKind::Memory,
            index: 0,
        });
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        // SQE at 0..32, CQE at 64..80, timestamp written to (local0, local1)
        let mut body = Vec::new();
        push_sqe_instrs_with_ptr_len(
            &mut body,
            0,
            OP_CLOCK_NOW,
            Instr::I32Const(0),
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            0,
            77,
        );
        body.extend([
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(ring_fn),
            Instr::Drop,
            // If CQE status == 0, load i64 from local0; else return status as i64.
            Instr::I32Const(64 + 8),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::I32Eqz,
            Instr::If(BlockType::Val(ValType::I64)),
            Instr::LocalGet(0),
            Instr::I64Load(MemArg {
                align: 3,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::Else,
            Instr::I32Const(64 + 8),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::I64ExtendI32S,
            Instr::End,
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });
        let compiled = compile(m);

        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        let mut ok_spec = DomainSpec::new(Arc::clone(&compiled), "run");
        ok_spec.args = vec![Val::I32(128), Val::I32(8)];
        let outcome = kernel.spawn(ok_spec).unwrap().join();
        let after = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        let Val::I64(ts) = outcome.result.unwrap()[0] else {
            panic!("expected i64");
        };
        assert!(
            ts >= before - 10 && ts <= after + 10,
            "ts={ts} before={before} after={after}"
        );

        // Short buffer returns RING_EINVAL.
        let mut short_spec = DomainSpec::new(Arc::clone(&compiled), "run");
        short_spec.args = vec![Val::I32(128), Val::I32(4)];
        assert_eq!(
            kernel.spawn(short_spec).unwrap().join().result.unwrap(),
            vec![Val::I64(i64::from(RING_EINVAL))]
        );

        // Out-of-bounds buffer returns RING_EFAULT.
        let mut oob_spec = DomainSpec::new(compiled, "run");
        oob_spec.args = vec![Val::I32(65532), Val::I32(8)];
        assert_eq!(
            kernel.spawn(oob_spec).unwrap().join().result.unwrap(),
            vec![Val::I64(i64::from(RING_EFAULT))]
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_sqe_instrs_with_ptr_len(
        body: &mut Vec<Instr>,
        sqe_addr: u32,
        opcode: u16,
        handle: Instr,
        ptr: Instr,
        len: Instr,
        arg: u64,
        user_data: u64,
    ) {
        body.extend([
            Instr::I32Const(sqe_addr as i32),
            Instr::I32Const(i32::from(opcode)),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::I32Const(sqe_addr as i32),
            handle,
            Instr::I32Store(MemArg {
                align: 2,
                offset: 4,
                mem_idx: 0,
            }),
            Instr::I32Const(sqe_addr as i32),
            ptr,
            Instr::I32Store(MemArg {
                align: 2,
                offset: 8,
                mem_idx: 0,
            }),
            Instr::I32Const(sqe_addr as i32),
            len,
            Instr::I32Store(MemArg {
                align: 2,
                offset: 12,
                mem_idx: 0,
            }),
            Instr::I32Const(sqe_addr as i32),
            Instr::I64Const(arg as i64),
            Instr::I64Store(MemArg {
                align: 3,
                offset: 16,
                mem_idx: 0,
            }),
            Instr::I32Const(sqe_addr as i32),
            Instr::I64Const(user_data as i64),
            Instr::I64Store(MemArg {
                align: 3,
                offset: 24,
                mem_idx: 0,
            }),
        ]);
    }

    fn wat_bytes(src: &str) -> Vec<u8> {
        let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
        let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
        wat.encode().expect("encode wat")
    }

    #[test]
    fn domain_spec_dynamic_instance_caps_are_configurable() {
        let kernel = Kernel::new(1);
        let child_wasm =
            wat_bytes(r#"(module (func (export "id") (param i32) (result i32) (local.get 0)))"#);
        let child_len = child_wasm.len() as i32;
        let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

        // Guest: compile child once, then attempt `count` OP_MODULE_INSTANTIATE calls.
        // Returns the CQE status of the last attempt.
        let host_wat = format!(
            r#"(module
              (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
              (memory (export "memory") 1)
              (table (export "__indirect_function_table") 0 16 funcref)
              (data (i32.const 0x1000) "{child_hex}")
              (func (export "run") (param $count i32) (result i32)
                (local $mod_id i32)
                (local $i i32)
                (local $status i32)
                ;; SQE @ 0x100: OP_MODULE_COMPILE(ptr=0x1000, len=child_len)
                (i32.store (i32.const 0x100) (i32.const {OP_MODULE_COMPILE}))
                (i32.store (i32.const 0x104) (i32.const 0))
                (i32.store (i32.const 0x108) (i32.const 0x1000))
                (i32.store (i32.const 0x10c) (i32.const {child_len}))
                (i64.store (i32.const 0x110) (i64.const 0))
                (i64.store (i32.const 0x118) (i64.const 1))
                (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                (local.set $mod_id (i32.load (i32.const 0x20c)))
                (loop $lp
                  (i32.store (i32.const 0x100) (i32.const {OP_MODULE_INSTANTIATE}))
                  (i32.store (i32.const 0x104) (local.get $mod_id))
                  (i32.store (i32.const 0x108) (i32.const 0))
                  (i32.store (i32.const 0x10c) (i32.const 0))
                  (i64.store (i32.const 0x110) (i64.const 0))
                  (i64.store (i32.const 0x118) (i64.const 2))
                  (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                  (local.set $status (i32.load (i32.const 0x208)))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br_if $lp (i32.lt_u (local.get $i) (local.get $count)))
                )
                (local.get $status)
              )
            )"#
        );
        let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();

        // Cap of 2 rejects the 3rd instantiation with RING_ELIMIT.
        let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
        s1.caps.set_allow_code_load(true);
        s1.max_dynamic_instances = 2;
        s1.args = vec![Val::I32(3)];
        assert_eq!(
            kernel.spawn(s1).unwrap().join().result.unwrap(),
            vec![Val::I32(RING_ELIMIT)]
        );

        // Cap of 5 allows 3 instantiations.
        let mut s2 = DomainSpec::new(Arc::clone(&compiled), "run");
        s2.caps.set_allow_code_load(true);
        s2.max_dynamic_instances = 5;
        s2.args = vec![Val::I32(3)];
        assert_eq!(
            kernel.spawn(s2).unwrap().join().result.unwrap(),
            vec![Val::I32(RING_OK)]
        );

        // Byte cap of 0 rejects even the 1st instantiation with RING_ELIMIT.
        let mut s3 = DomainSpec::new(compiled, "run");
        s3.caps.set_allow_code_load(true);
        s3.max_dynamic_instance_bytes = 0;
        s3.args = vec![Val::I32(1)];
        assert_eq!(
            kernel.spawn(s3).unwrap().join().result.unwrap(),
            vec![Val::I32(RING_ELIMIT)]
        );
    }

    #[test]
    fn op_module_call_handles_arbitrary_signatures_externref_funcref_traps_and_limits() {
        let kernel = Kernel::new(1);
        let child_wasm = wat_bytes(
            r#"(module
              (func $mix (export "mix")
                (param $a i32) (param $b i64) (param $c f32) (param $d f64)
                (param $e externref) (param $f funcref)
                (result externref i64 funcref)
                (local.get $e)
                (i64.add
                  (i64.add (i64.extend_i32_s (local.get $a)) (local.get $b))
                  (i64.add (i64.trunc_f32_s (local.get $c)) (i64.trunc_f64_s (local.get $d))))
                (local.get $f)
              )
              (func (export "boom") (unreachable))
              (func (export "spin") (loop $l (br $l)))
              (func (export "three") (result i32 i32 i32)
                (i32.const 1) (i32.const 2) (i32.const 3))
            )"#,
        );
        let child_len = child_wasm.len() as i32;
        let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

        // Guest helper exercises all modes:
        // mode 0: default-deny OP_MODULE_CALL without allow_code_load -> RING_EPERM
        // mode 1: full multi-type + externref + funcref round-trip, null refs,
        //         buffer-too-small check, caught trap + recovery, and unload -> RING_ENOENT
        // mode 2: OutOfFuel propagation inside OP_MODULE_CALL callee
        let host_wat = format!(
            r#"(module
              (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
              (memory (export "memory") 1)
              (table (export "__indirect_function_table") 0 16 funcref)
              (data (i32.const 0x2000) "{child_hex}")

              (func $submit (param $op i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
                (i32.store (i32.const 0x100) (local.get $op))
                (i32.store (i32.const 0x104) (local.get $handle))
                (i32.store (i32.const 0x108) (local.get $ptr))
                (i32.store (i32.const 0x10c) (local.get $len))
                (i64.store (i32.const 0x110) (i64.const 0))
                (i64.store (i32.const 0x118) (i64.const 1))
                (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                (i32.load (i32.const 0x208))
              )

              (func (export "run") (param $mode i32) (result i32)
                (local $mod_id i32)
                (local $slot_mix i32)
                (local $slot_boom i32)
                (local $slot_spin i32)
                (local $slot_three i32)
                (local $st i32)

                ;; mode 0: direct OP_MODULE_CALL without capability
                (if (i32.eq (local.get $mode) (i32.const 0))
                  (then
                    (i32.store (i32.const 0x400) (i32.const 0))
                    (i32.store (i32.const 0x404) (i32.const 0))
                    (return (call $submit (i32.const {OP_MODULE_CALL}) (i32.const 0) (i32.const 0x400) (i32.const 8)))
                  )
                )

                ;; Compile + instantiate child (4 exported functions -> slots at 0x300)
                (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0x2000) (i32.const {child_len})))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -100))))
                (local.set $mod_id (i32.load (i32.const 0x20c)))

                (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 16)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -101))))
                (local.set $slot_mix (i32.load (i32.const 0x300)))
                (local.set $slot_boom (i32.load (i32.const 0x304)))
                (local.set $slot_spin (i32.load (i32.const 0x308)))
                (local.set $slot_three (i32.load (i32.const 0x30c)))

                ;; mode 2: OutOfFuel inside spin()
                (if (i32.eq (local.get $mode) (i32.const 2))
                  (then
                    (i32.store (i32.const 0x400) (i32.const 0))
                    (i32.store (i32.const 0x404) (i32.const 0))
                    (return (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_spin) (i32.const 0x400) (i32.const 8)))
                  )
                )

                ;; 1) Call mix(10, 20, 3.0, 4.0, externref(0x1122334455667788), funcref(slot_mix))
                ;; Buffer at 0x400, len = 8 + 6*16 = 104
                (i32.store (i32.const 0x400) (i32.const 6))
                (i32.store (i32.const 0x404) (i32.const 0))
                ;; arg 0: i32(10)
                (i64.store (i32.const 0x408) (i64.const {MODULE_CALL_TAG_I32}))
                (i64.store (i32.const 0x410) (i64.const 10))
                ;; arg 1: i64(20)
                (i64.store (i32.const 0x418) (i64.const {MODULE_CALL_TAG_I64}))
                (i64.store (i32.const 0x420) (i64.const 20))
                ;; arg 2: f32(3.0) = 0x40400000
                (i64.store (i32.const 0x428) (i64.const {MODULE_CALL_TAG_F32}))
                (i64.store (i32.const 0x430) (i64.const 0x40400000))
                ;; arg 3: f64(4.0) = 0x4010000000000000
                (i64.store (i32.const 0x438) (i64.const {MODULE_CALL_TAG_F64}))
                (i64.store (i32.const 0x440) (i64.const 0x4010000000000000))
                ;; arg 4: externref(Some(0x1122334455667788)) -> tag=4, flags=1 -> 0x0104
                (i64.store (i32.const 0x448) (i64.const 0x0104))
                (i64.store (i32.const 0x450) (i64.const 0x1122334455667788))
                ;; arg 5: funcref(Some(slot_mix)) -> tag=5, flags=1 -> 0x0105
                (i64.store (i32.const 0x458) (i64.const 0x0105))
                (i64.store (i32.const 0x460) (i64.extend_i32_u (local.get $slot_mix)))

                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_mix) (i32.const 0x400) (i32.const 104)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -102))))
                ;; aux == 3 results
                (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 3)) (then (return (i32.const -103))))
                ;; res 0: externref Some(0x1122334455667788)
                (if (i64.ne (i64.load (i32.const 0x408)) (i64.const 0x0104)) (then (return (i32.const -104))))
                (if (i64.ne (i64.load (i32.const 0x410)) (i64.const 0x1122334455667788)) (then (return (i32.const -105))))
                ;; res 1: i64(10 + 20 + 3 + 4 = 37)
                (if (i64.ne (i64.load (i32.const 0x418)) (i64.const {MODULE_CALL_TAG_I64})) (then (return (i32.const -106))))
                (if (i64.ne (i64.load (i32.const 0x420)) (i64.const 37)) (then (return (i32.const -107))))
                ;; res 2: funcref Some(slot_mix)
                (if (i64.ne (i64.load (i32.const 0x428)) (i64.const 0x0105)) (then (return (i32.const -108))))
                (if (i64.ne (i64.load (i32.const 0x430)) (i64.extend_i32_u (local.get $slot_mix))) (then (return (i32.const -109))))

                ;; 2) Buffer-too-small check on three() -> RING_EBUFFER_TOO_SMALL, aux = 56
                (i32.store (i32.const 0x400) (i32.const 0))
                (i32.store (i32.const 0x404) (i32.const 0))
                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_three) (i32.const 0x400) (i32.const 8)))
                (if (i32.ne (local.get $st) (i32.const {RING_EBUFFER_TOO_SMALL})) (then (return (i32.const -110))))
                (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 56)) (then (return (i32.const -111))))

                ;; 3) Caught trap on boom() -> RING_ETRAP, aux = TrapCode::Unreachable (1)
                (i32.store (i32.const 0x400) (i32.const 0))
                (i32.store (i32.const 0x404) (i32.const 0))
                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_boom) (i32.const 0x400) (i32.const 8)))
                (if (i32.ne (local.get $st) (i32.const {RING_ETRAP})) (then (return (i32.const -112))))
                (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -113))))

                ;; 4) Caller survived trap: call mix with null externref & null funcref
                (i32.store (i32.const 0x400) (i32.const 6))
                (i32.store (i32.const 0x404) (i32.const 0))
                (i64.store (i32.const 0x408) (i64.const {MODULE_CALL_TAG_I32}))
                (i64.store (i32.const 0x410) (i64.const 1))
                (i64.store (i32.const 0x418) (i64.const {MODULE_CALL_TAG_I64}))
                (i64.store (i32.const 0x420) (i64.const 2))
                (i64.store (i32.const 0x428) (i64.const {MODULE_CALL_TAG_F32}))
                (i64.store (i32.const 0x430) (i64.const 0))
                (i64.store (i32.const 0x438) (i64.const {MODULE_CALL_TAG_F64}))
                (i64.store (i32.const 0x440) (i64.const 0))
                (i64.store (i32.const 0x448) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
                (i64.store (i32.const 0x450) (i64.const 0))
                (i64.store (i32.const 0x458) (i64.const {MODULE_CALL_TAG_FUNCREF}))
                (i64.store (i32.const 0x460) (i64.const 0))
                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_mix) (i32.const 0x400) (i32.const 104)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -114))))
                (if (i64.ne (i64.load (i32.const 0x408)) (i64.const {MODULE_CALL_TAG_EXTERNREF})) (then (return (i32.const -115))))
                (if (i64.ne (i64.load (i32.const 0x428)) (i64.const {MODULE_CALL_TAG_FUNCREF})) (then (return (i32.const -116))))

                ;; 5) Unload module -> calling unloaded slot returns RING_ENOENT
                (local.set $st (call $submit (i32.const {OP_MODULE_UNLOAD}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -117))))
                (i32.store (i32.const 0x400) (i32.const 0))
                (i32.store (i32.const 0x404) (i32.const 0))
                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_three) (i32.const 0x400) (i32.const 56)))
                (if (i32.ne (local.get $st) (i32.const {RING_ENOENT})) (then (return (i32.const -118))))

                (i32.const 42)
              )
            )"#
        );
        let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();

        // Mode 0: default-deny without allow_code_load
        let mut s0 = DomainSpec::new(Arc::clone(&compiled), "run");
        s0.args = vec![Val::I32(0)];
        assert_eq!(
            kernel.spawn(s0).unwrap().join().result.unwrap(),
            vec![Val::I32(RING_EPERM)]
        );

        // Mode 1: full success across all checks
        let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
        s1.caps.set_allow_code_load(true);
        s1.args = vec![Val::I32(1)];
        assert_eq!(
            kernel.spawn(s1).unwrap().join().result.unwrap(),
            vec![Val::I32(42)]
        );

        // Mode 2: OutOfFuel inside spin() propagates out of OP_MODULE_CALL
        let mut s2 = DomainSpec::new(compiled, "run");
        s2.caps.set_allow_code_load(true);
        s2.config.fuel_budget = 2_000;
        s2.args = vec![Val::I32(2)];
        assert_eq!(
            kernel.spawn(s2).unwrap().join().result,
            Err(Trap::OutOfFuel)
        );
    }

    #[test]
    fn op_module_instantiate_no_env_isolates_untrusted_wasm_and_funcref_cache_is_o1() {
        let kernel = Kernel::new(1);
        let evil_wasm = wat_bytes(
            r#"(module
              (import "env" "memory" (memory 1))
              (func (export "peek") (result i32) (i32.load (i32.const 0)))
            )"#,
        );
        let evil_len = evil_wasm.len() as i32;
        let evil_hex: String = evil_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

        let fnret_wasm = wat_bytes(
            r#"(module
              (func $inner (result i32) (i32.const 7))
              (elem declare func $inner)
              (func (export "get_fn") (result funcref) (ref.func $inner))
            )"#,
        );
        let fnret_len = fnret_wasm.len() as i32;
        let fnret_hex: String = fnret_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

        let host_wat = format!(
            r#"(module
              (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
              (memory (export "memory") 1)
              (table (export "__indirect_function_table") 0 16 funcref)
              (data (i32.const 0x2000) "{evil_hex}")
              (data (i32.const 0x3000) "{fnret_hex}")

              (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
                (i32.store16 (i32.const 0x100) (local.get $op))
                (i32.store16 (i32.const 0x102) (local.get $flags))
                (i32.store (i32.const 0x104) (local.get $handle))
                (i32.store (i32.const 0x108) (local.get $ptr))
                (i32.store (i32.const 0x10c) (local.get $len))
                (i64.store (i32.const 0x110) (i64.const 0))
                (i64.store (i32.const 0x118) (i64.const 1))
                (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                (i32.load (i32.const 0x208))
              )

              (func (export "run") (result i32)
                (local $mod_evil i32)
                (local $mod_fn i32)
                (local $slot_get_fn i32)
                (local $first_slot i64)
                (local $i i32)
                (local $st i32)

                ;; 1) Evil module importing env.memory fails under MODULE_INSTANTIATE_NO_ENV
                (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x2000) (i32.const {evil_len})))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
                (local.set $mod_evil (i32.load (i32.const 0x20c)))
                (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const {MODULE_INSTANTIATE_NO_ENV}) (local.get $mod_evil) (i32.const 0x300) (i32.const 4)))
                (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -2))))

                ;; Unknown flags still rejected with RING_EINVAL
                (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 2) (local.get $mod_evil) (i32.const 0x300) (i32.const 4)))
                (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -3))))

                ;; 2) Self-contained module succeeds under MODULE_INSTANTIATE_NO_ENV and
                ;;    returning an internal funcref 500x reuses the same O(1) cached slot
                ;;    without exceeding table max (16).
                (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x3000) (i32.const {fnret_len})))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
                (local.set $mod_fn (i32.load (i32.const 0x20c)))
                (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const {MODULE_INSTANTIATE_NO_ENV}) (local.get $mod_fn) (i32.const 0x300) (i32.const 4)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -5))))
                (local.set $slot_get_fn (i32.load (i32.const 0x300)))

                (loop $lp
                  (i32.store (i32.const 0x400) (i32.const 0))
                  (i32.store (i32.const 0x404) (i32.const 0))
                  (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (i32.const 0) (local.get $slot_get_fn) (i32.const 0x400) (i32.const 24)))
                  (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
                  (if (i32.eqz (local.get $i))
                    (then (local.set $first_slot (i64.load (i32.const 0x410))))
                    (else
                      (if (i64.ne (i64.load (i32.const 0x410)) (local.get $first_slot))
                        (then (return (i32.const -7)))
                      )
                    )
                  )
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br_if $lp (i32.lt_u (local.get $i) (i32.const 500)))
                )
                (i32.const 99)
              )
            )"#
        );
        let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();
        let mut spec = DomainSpec::new(compiled, "run");
        spec.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(spec).unwrap().join().result.unwrap(),
            vec![Val::I32(99)]
        );
    }

    #[test]
    fn op_module_call_gc_quota_arg_boxing_error_restores_safepoints() {
        let kernel = Kernel::new(1);
        let child_wasm = wat_bytes(
            r#"(module
              (func (export "id") (param externref) (result externref) (local.get 0))
            )"#,
        );
        let child_len = child_wasm.len() as i32;
        let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

        // Caller holds a live WasmGC struct across an OP_MODULE_CALL whose externref
        // arg-boxing hits `max_gc_objects = 1`, verifying safepoints are restored and
        // the caller's live GC struct remains intact after the caught RING_ETRAP.
        let host_wat = format!(
            r#"(module
              (type $box (struct (field i32)))
              (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
              (memory (export "memory") 1)
              (table (export "__indirect_function_table") 0 8 funcref)
              (data (i32.const 0x2000) "{child_hex}")

              (func $submit (param $op i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
                (i32.store (i32.const 0x100) (local.get $op))
                (i32.store (i32.const 0x104) (local.get $handle))
                (i32.store (i32.const 0x108) (local.get $ptr))
                (i32.store (i32.const 0x10c) (local.get $len))
                (i64.store (i32.const 0x110) (i64.const 0))
                (i64.store (i32.const 0x118) (i64.const 1))
                (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                (i32.load (i32.const 0x208))
              )

              (func (export "run") (result i32)
                (local $live (ref $box))
                (local $mod_id i32)
                (local $slot i32)
                (local $st i32)
                ;; Allocate the single allowed GC object in caller's live frame
                (local.set $live (struct.new $box (i32.const 777)))
                (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0x2000) (i32.const {child_len})))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
                (local.set $mod_id (i32.load (i32.const 0x20c)))
                (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 4)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
                (local.set $slot (i32.load (i32.const 0x300)))

                ;; Pass non-null externref -> boxing fails max_gc_objects=1 -> RING_ETRAP
                (i32.store (i32.const 0x400) (i32.const 1))
                (i32.store (i32.const 0x404) (i32.const 0))
                (i64.store (i32.const 0x408) (i64.const 0x0104))
                (i64.store (i32.const 0x410) (i64.const 123))
                (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot) (i32.const 0x400) (i32.const 24)))
                (if (i32.ne (local.get $st) (i32.const {RING_ETRAP})) (then (return (i32.const -3))))

                ;; Caller's live GC struct survived intact!
                (struct.get $box 0 (local.get $live))
              )
            )"#
        );
        let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();
        let mut spec = DomainSpec::new(compiled, "run");
        spec.caps.set_allow_code_load(true);
        spec.config.max_gc_objects = 1;
        assert_eq!(
            kernel.spawn(spec).unwrap().join().result.unwrap(),
            vec![Val::I32(777)]
        );
    }

    #[test]
    fn wasm_ctl_default_deny_and_host_resource_lifecycle() {
        let kernel = Kernel::new(1);
        let wat = format!(
            r#"(module
              (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
              (memory (export "memory") 1)
              (table (export "__indirect_function_table") 0 8 funcref)

              (func $ctl (param $subop i32) (param $handle i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
                (i32.store (i32.const 0x100) (i32.or (i32.const {OP_WASM_CTL}) (i32.shl (local.get $subop) (i32.const 16))))
                (i32.store (i32.const 0x104) (local.get $handle))
                (i32.store (i32.const 0x108) (local.get $ptr))
                (i32.store (i32.const 0x10c) (local.get $len))
                (i64.store (i32.const 0x110) (local.get $arg))
                (i64.store (i32.const 0x118) (i64.const 11))
                (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
                (i32.load (i32.const 0x208))
              )

              (func (export "run_denied") (result i32)
                (i32.store (i32.const 0x300) (i32.const 1))
                (i32.store (i32.const 0x304) (i32.const 0))
                (i32.store (i32.const 0x308) (i32.const 0))
                (call $ctl (i32.const {WASM_CTL_MEM_NEW}) (i32.const 0) (i32.const 0x300) (i32.const 12) (i64.const 0))
              )

              (func (export "run_ok") (result i32)
                (local $mem i32)
                (local $tbl i32)
                (local $glb i32)
                (local $st i32)

                ;; Unknown sub-op -> RING_EINVAL
                (local.set $st (call $ctl (i32.const 99) (i32.const 0) (i32.const 0) (i32.const 0) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -1))))

                ;; Memory: new(1, max=2), write 4 bytes, read back, grow(1) -> old=1, size=2
                (i32.store (i32.const 0x300) (i32.const 1))
                (i32.store (i32.const 0x304) (i32.const 1))
                (i32.store (i32.const 0x308) (i32.const 2))
                (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_NEW}) (i32.const 0) (i32.const 0x300) (i32.const 12) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
                (local.set $mem (i32.load (i32.const 0x20c)))

                (i32.store (i32.const 0x320) (i32.const 0x12345678))
                (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_WRITE}) (local.get $mem) (i32.const 0x320) (i32.const 4) (i64.const 16)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))

                (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_READ}) (local.get $mem) (i32.const 0x330) (i32.const 4) (i64.const 16)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
                (if (i32.ne (i32.load (i32.const 0x330)) (i32.const 0x12345678)) (then (return (i32.const -5))))

                (i32.store (i32.const 0x340) (i32.const 1))
                (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_GROW}) (local.get $mem) (i32.const 0x340) (i32.const 4) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
                (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -7))))

                (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_SIZE}) (local.get $mem) (i32.const 0) (i32.const 0) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -8))))
                (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 2)) (then (return (i32.const -9))))

                ;; Reject non-zero upper tag bytes in WASM_CTL_TABLE_NEW -> RING_EINVAL
                (i32.store (i32.const 0x400) (i32.const 0x00010004))
                (i32.store (i32.const 0x404) (i32.const 1))
                (i32.store (i32.const 0x408) (i32.const 0))
                (i32.store (i32.const 0x40c) (i32.const 0))
                (i64.store (i32.const 0x410) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
                (i64.store (i32.const 0x418) (i64.const 0))
                (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_NEW}) (i32.const 0) (i32.const 0x400) (i32.const 32) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -20))))

                ;; Table(externref, initial=1, max=3, init=null), set externref(77), get, grow(2)
                (i32.store (i32.const 0x400) (i32.const {MODULE_CALL_TAG_EXTERNREF}))
                (i32.store (i32.const 0x404) (i32.const 1))
                (i32.store (i32.const 0x408) (i32.const 1))
                (i32.store (i32.const 0x40c) (i32.const 3))
                (i64.store (i32.const 0x410) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
                (i64.store (i32.const 0x418) (i64.const 0))
                (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_NEW}) (i32.const 0) (i32.const 0x400) (i32.const 32) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -10))))
                (local.set $tbl (i32.load (i32.const 0x20c)))

                ;; Reject sqe.arg >= 2^32 in WASM_CTL_TABLE_GET -> RING_EINVAL
                (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_GET}) (local.get $tbl) (i32.const 0x430) (i32.const 16) (i64.const 0x100000000)))
                (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -21))))

                (i64.store (i32.const 0x420) (i64.const 0x0104)) ;; tag=4 (externref), flags=1 (non-null)
                (i64.store (i32.const 0x428) (i64.const 77))
                (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_SET}) (local.get $tbl) (i32.const 0x420) (i32.const 16) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -11))))

                (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_GET}) (local.get $tbl) (i32.const 0x430) (i32.const 16) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -12))))
                (if (i64.ne (i64.load (i32.const 0x438)) (i64.const 77)) (then (return (i32.const -13))))

                ;; WASM_CTL_EXTERNREF_LIVE_IDS must see externref id 77 alive in $tbl
                (local.set $st (call $ctl (i32.const {WASM_CTL_EXTERNREF_LIVE_IDS}) (i32.const 0) (i32.const 0x500) (i32.const 64) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -14))))
                (if (i32.ne (i32.load (i32.const 0x500)) (i32.const 1)) (then (return (i32.const -15))))
                (if (i64.ne (i64.load (i32.const 0x508)) (i64.const 77)) (then (return (i32.const -16))))

                ;; Global(i32, mutable=true, init=10), set=42, get=42
                (i32.store (i32.const 0x440) (i32.const {MODULE_CALL_TAG_I32}))
                (i32.store (i32.const 0x444) (i32.const 1))
                (i64.store (i32.const 0x448) (i64.const 0))
                (i64.store (i32.const 0x450) (i64.const 10))
                (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_NEW}) (i32.const 0) (i32.const 0x440) (i32.const 24) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -17))))
                (local.set $glb (i32.load (i32.const 0x20c)))

                (i64.store (i32.const 0x460) (i64.const 0))
                (i64.store (i32.const 0x468) (i64.const 42))
                (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_SET}) (local.get $glb) (i32.const 0x460) (i32.const 16) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -18))))

                (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_GET}) (local.get $glb) (i32.const 0x470) (i32.const 16) (i64.const 0)))
                (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -19))))
                (i32.wrap_i64 (i64.load (i32.const 0x478)))
              )
            )"#
        );
        let compiled = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();

        // Default-deny without allow_code_load
        let spec_denied = DomainSpec::new(Arc::clone(&compiled), "run_denied");
        assert_eq!(
            kernel.spawn(spec_denied).unwrap().join().result.unwrap(),
            vec![Val::I32(RING_EPERM)]
        );

        // Full lifecycle with allow_code_load
        let mut spec_ok = DomainSpec::new(compiled, "run_ok");
        spec_ok.caps.set_allow_code_load(true);
        assert_eq!(
            kernel.spawn(spec_ok).unwrap().join().result.unwrap(),
            vec![Val::I32(42)]
        );
    }
}
