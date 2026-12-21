use super::*;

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
pub const MAX_PENDING_GUEST_SQES: usize = 4_096;

/// Maximum number of unreaped `GuestCqe`s buffered per domain before rejecting
/// new submissions with [`RING_ELIMIT`] (prevents unbounded host RAM growth).
pub const MAX_READY_GUEST_CQES: usize = MAX_PENDING_GUEST_SQES * 2;

/// Maximum cumulative host-heap bytes pinned by in-flight async/blocking I/O
/// buffers for a single domain (8 MiB). Prevents a domain from pinning hundreds
/// of MiB of host heap across pending reads/recvs/writes/sends.
pub const MAX_DOMAIN_INFLIGHT_IO_BYTES: usize = 8 * 1024 * 1024;

/// Maximum concurrently in-flight blocking-pool tasks (`OP_FS_READDIR` /
/// `OP_DNS_RESOLVE`) per domain so one domain cannot saturate shared pools.
pub(super) const MAX_DOMAIN_BLOCKING_OPS: usize = 8;

/// Default maximum number of concurrently loaded dynamic WASM modules per domain.
pub const DEFAULT_MAX_DYNAMIC_MODULES: usize = 256;

/// Default maximum byte length of one dynamically submitted `.wasm` binary (8 MiB).
pub const DEFAULT_MAX_DYNAMIC_MODULE_BYTES: usize = 8 * 1024 * 1024;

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
/// `OP_MODULE_COMPILE` `GuestSqe.flags` bit: compile directly with Cranelift
/// (`opt_level=speed`, x86-64-v3) when eligible, falling back to baseline T1.
pub const MODULE_COMPILE_OPTIMIZE: u16 = 1 << 0;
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
/// `GuestSqe.opcode`: read UTC wall-clock or monotonic clock into guest memory
/// at `(ptr, 8)` (requires `len >= 8`). `flags = 0` writes UTC epoch ms (`i64`);
/// `CLOCK_*_NS`/`CLOCK_*_RES` write nanosecond `u64` timestamps or resolutions.
pub const OP_CLOCK_NOW: u16 = 9;
/// `OP_CLOCK_NOW` flag: UTC wall-clock epoch nanoseconds (`u64` LE, `CLOCK_REALTIME`).
pub const CLOCK_REALTIME_NS: u16 = 1;
/// `OP_CLOCK_NOW` flag: monotonic clock nanoseconds (`u64` LE, `CLOCK_MONOTONIC`).
pub const CLOCK_MONOTONIC_NS: u16 = 2;
/// `OP_CLOCK_NOW` flag: `CLOCK_REALTIME` resolution in nanoseconds (`u64` LE).
pub const CLOCK_REALTIME_RES: u16 = 3;
/// `OP_CLOCK_NOW` flag: `CLOCK_MONOTONIC` resolution in nanoseconds (`u64` LE).
pub const CLOCK_MONOTONIC_RES: u16 = 4;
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
/// `GuestSqe.opcode`: read directory entries from directory `handle` into `(ptr, len)` resuming at kernel `d_off` cookie `arg` (`0` = start).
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
/// `GuestSqe.opcode`: synchronous request-reply call on a host [`crate::ServiceHandler`]
/// capability `handle`. `(ptr, len)` holds the request bytes; `arg` packs
/// `(resp_cap << 32) | resp_ptr`. On overflow, returns `RING_EBUFFER_TOO_SMALL`
/// with required byte length in `aux`, stashing the reply for a follow-up call
/// with `flags = IPC_CALL_DRAIN_REPLY`.
pub const OP_IPC_CALL: u16 = 37;

/// `OP_IPC_CALL` flag: copy a previously stashed overflow reply into `(resp_ptr, resp_cap)`
/// without re-invoking the service handler (`len` must be `0`).
pub const IPC_CALL_DRAIN_REPLY: u16 = 1 << 0;
/// `GuestSqe.opcode`: async `io_uring` `POLL_ADD` readiness wait on a file, pipe,
/// or socket capability `handle` (`flags` = `IO_POLL_*` bitmask; ready bits
/// returned in `GuestCqe.aux`).
pub const OP_IO_POLL: u16 = 38;
/// `GuestSqe.opcode`: truncate regular file capability `handle` to `arg` bytes (`ftruncate`).
pub const OP_FS_TRUNCATE: u16 = 39;
/// `GuestSqe.opcode`: update atime/mtime on open handle (`len == 32`) or relative
/// path beneath directory `handle` (`len > 32`: 32-byte LE `[atime_sec, atime_nsec,
/// mtime_sec, mtime_nsec]` followed by UTF-8 path bytes).
pub const OP_FS_UTIMENS: u16 = 40;
/// `GuestSqe.opcode`: create a hard link (`linkat`) between old dir `handle` and
/// new dir `arg as u32` using a 16-byte `[old_ptr, old_len, new_ptr, new_len]` descriptor.
pub const OP_FS_LINK: u16 = 41;
/// `GuestSqe.opcode`: create a symbolic link (`symlinkat`) beneath directory `handle`
/// using a 16-byte `[target_ptr, target_len, linkpath_ptr, linkpath_len]` descriptor.
pub const OP_FS_SYMLINK: u16 = 42;
/// `GuestSqe.opcode`: read a symbolic link target (`readlinkat`) beneath directory
/// `handle` using a 16-byte `[path_ptr, path_len, out_ptr, out_cap]` descriptor.
pub const OP_FS_READLINK: u16 = 43;

/// `OP_IO_POLL` readiness event bitmask (`flags` and `GuestCqe.aux`).
pub const IO_POLL_IN: u16 = 1 << 0;
pub const IO_POLL_OUT: u16 = 1 << 1;
pub const IO_POLL_ERR: u16 = 1 << 2;
pub const IO_POLL_HUP: u16 = 1 << 3;
pub const IO_POLL_RDHUP: u16 = 1 << 4;
pub(super) const IO_POLL_ALL_FLAGS: u16 =
    IO_POLL_IN | IO_POLL_OUT | IO_POLL_ERR | IO_POLL_HUP | IO_POLL_RDHUP;

/// `OP_FS_UTIMENS` `tv_nsec` sentinel: set timestamp to current host time (`UTIME_NOW`).
pub const FS_UTIME_NOW: i64 = 0x3fff_ffff;
/// `OP_FS_UTIMENS` `tv_nsec` sentinel: leave timestamp unchanged (`UTIME_OMIT`).
pub const FS_UTIME_OMIT: i64 = 0x3fff_fffe;
/// `OP_FS_LINK` flag: follow symlinks on the source path (`AT_SYMLINK_FOLLOW`).
pub const FS_LINK_FOLLOW: u16 = 1 << 0;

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
pub(super) const PROC_SPAWN_ALL_FLAGS: u16 = PROC_SPAWN_PIPE_STDIN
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
/// `OP_NET_SEND` flag (connected sockets only): perform a non-blocking
/// `send(MSG_DONTWAIT | MSG_NOSIGNAL)` and return immediately (`EAGAIN` in
/// `aux` with `RING_EIO` status when the kernel send buffer is full or another
/// async send is already in flight on this socket) without submitting to `io_uring`.
pub const NET_SEND_NONBLOCK: u16 = 1 << 1;
/// `OP_NET_RECV` flag: perform a non-blocking `recv`/`recvmsg` (`MSG_DONTWAIT`)
/// and return immediately (`EAGAIN` in `aux` with `RING_EIO` status when no
/// data is queued) without submitting to `io_uring`.
pub const NET_RECV_NONBLOCK: u16 = 1 << 1;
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
pub const NET_OPT_IP_TTL: u64 = 9;
pub const NET_OPT_IPV6_UNICAST_HOPS: u64 = 10;
pub const NET_OPT_TCP_KEEPIDLE: u64 = 11;
pub const NET_OPT_TCP_KEEPINTVL: u64 = 12;
pub const NET_OPT_TCP_KEEPCNT: u64 = 13;
pub const NET_OPT_SO_ERROR: u64 = 14;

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
pub(super) const FS_OPEN_ALL_FLAGS: u16 = FS_OPEN_READ
    | FS_OPEN_WRITE
    | FS_OPEN_CREATE
    | FS_OPEN_TRUNC
    | FS_OPEN_APPEND
    | FS_OPEN_EXCL
    | FS_OPEN_DIRECTORY
    | FS_OPEN_NOFOLLOW;

/// `OP_FS_STAT` flag: do not follow trailing symlink (`AT_SYMLINK_NOFOLLOW`).
pub const FS_STAT_NOFOLLOW: u16 = 1 << 0;
/// `OP_FS_WRITE` flag: atomically append at EOF (`RWF_APPEND`; requires `arg == u64::MAX`).
pub const FS_WRITE_APPEND: u16 = 1 << 0;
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
/// `OP_WASM_CTL` sub-op: recompile an existing dynamic module (`handle = mod_id`)
/// with Cranelift (`opt_level=speed`, x86-64-v3) and upgrade all of its live
/// instances in place (`aux = 1` if upgraded/already optimized, `0` if ineligible).
pub const WASM_CTL_OPTIMIZE_MODULE: u16 = 18;
/// `OP_WASM_CTL` sub-op: register a host-provided precompiled AOT module
/// (`handle = bundle_id`) into the domain's dynamic module table, copying its
/// companion metadata blob into guest `(ptr, len)` and returning `mod_id` in
/// `aux` (`RING_ENOENT` if absent, `RING_EBUFFER_TOO_SMALL` with exact length
/// in `aux` if the buffer is too small).
pub const WASM_CTL_LOAD_PRECOMPILED: u16 = 19;
/// `OP_WASM_CTL` sub-op: enqueue a non-blocking background Cranelift Tier-2
/// compilation for an existing dynamic module (`handle = mod_id`).
///
/// Returns immediately with `RING_OK` and `aux = 1` if already optimized,
/// `aux = 2` if queued or already compiling in the background, `aux = 3` if
/// backpressured (caller may retry later), or `aux = 0` if ineligible.
/// Completed modules install automatically into live instances at the next
/// domain safepoint (fuel refill or `sho.ring_enter`).
pub const WASM_CTL_OPTIMIZE_MODULE_ASYNC: u16 = 20;

/// `OP_WASM_CTL` sub-op: spawn a bounded cooperative sub-fiber (`handle =
/// table_slot`, optional `[argc, retc, args...]` in `(ptr, len)`), returning
/// a non-zero `fiber_id` in `aux`.
pub const WASM_CTL_FIBER_SPAWN: u16 = 21;
/// `OP_WASM_CTL` sub-op: resume cooperative sub-fiber `handle = fiber_id` with
/// a 16-byte resume payload in `ptr[0..16]`. Returns `aux = FIBER_STATUS_YIELDED`
/// (16-byte yield payload written to `ptr[0..16]`) or `aux = FIBER_STATUS_FINISHED`
/// (`[retc, 0, vals...]` written to `ptr`), or `RING_ETRAP` on guest trap.
pub const WASM_CTL_FIBER_RESUME: u16 = 22;
/// `OP_WASM_CTL` sub-op: cooperatively yield from the currently active
/// sub-fiber back to its parent, delivering 16 bytes from `ptr[0..16]` and
/// receiving the parent's 16-byte resume payload back into `ptr[0..16]`.
pub const WASM_CTL_FIBER_YIELD: u16 = 23;
/// `OP_WASM_CTL` sub-op: drop sub-fiber `handle = fiber_id` (cleanly unwinding
/// it with `Trap::Cancelled` first if currently suspended).
pub const WASM_CTL_FIBER_DROP: u16 = 24;

/// `WASM_CTL_FIBER_RESUME` `GuestCqe.aux`: sub-fiber returned normally.
pub const FIBER_STATUS_FINISHED: u32 = 0;
/// `WASM_CTL_FIBER_RESUME` `GuestCqe.aux`: sub-fiber suspended via `WASM_CTL_FIBER_YIELD`.
pub const FIBER_STATUS_YIELDED: u32 = 1;

/// Default maximum concurrent cooperative sub-fibers per domain.
pub const DEFAULT_MAX_SUB_FIBERS: usize = 64;
/// Default stack size per cooperative sub-fiber (256 KiB).
pub const DEFAULT_SUB_FIBER_STACK_BYTES: usize = DEFAULT_FIBER_STACK_BYTES;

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
    pub(super) fn from_le_bytes(b: &[u8]) -> Self {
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
    #[inline]
    pub const fn new(user_data: u64, status: i32, aux: u32) -> Self {
        Self {
            user_data,
            status,
            aux,
        }
    }

    #[inline]
    pub const fn ok(user_data: u64, aux: u32) -> Self {
        Self::new(user_data, RING_OK, aux)
    }

    #[inline]
    pub const fn err(user_data: u64, status: i32) -> Self {
        Self::new(user_data, status, 0)
    }

    pub(super) fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.user_data.to_le_bytes());
        out[8..12].copy_from_slice(&self.status.to_le_bytes());
        out[12..16].copy_from_slice(&self.aux.to_le_bytes());
        out
    }
}

// Worker `io_uring` CQE user_data tags.
pub(super) const WORKER_WAKE_TAG: u64 = 1;
pub(super) const WORKER_CANCEL_TAG: u64 = 2;
pub(super) const WORKER_IO_TAG_BASE: u64 = 1u64 << 61;
pub(super) const WORKER_TIMER_TAG_BASE: u64 = 1u64 << 62;
pub(super) const WORKER_IO_TAG_MASK: u64 = 3u64 << 61;

/// Maps a positive Linux `errno` to a `GuestCqe`, preserving the exact positive
/// `errno` in `GuestCqe.aux` for lossless Node.js / WASI error translation.
pub(super) fn os_errno_to_cqe(user_data: u64, errno: i32) -> GuestCqe {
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

pub(super) fn cap_err_to_status(err: CapError) -> i32 {
    match err {
        CapError::FdLimitExceeded | CapError::TableFull => RING_ELIMIT,
        CapError::InvalidHandle
        | CapError::StaleHandle
        | CapError::InsufficientRights
        | CapError::WrongResourceType => RING_EPERM,
    }
}

// Host `CompletionRing` `io_uring` CQE user_data tags.
pub(super) const HOST_WAKE_TAG: u64 = 1;
pub(super) const HOST_CANCEL_TAG: u64 = 2;
pub(super) const HOST_TIMER_TAG_BASE: u64 = 1u64 << 62;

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
    /// Number of dynamic modules promoted via background Cranelift compilation.
    pub dynamic_bg_compiles: u64,
    /// Number of mid-loop On-Stack Replacement (OSR) transitions into Cranelift.
    pub osr_entries: u64,
}

/// Final outcome of a completed or trapped domain.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainOutcome {
    pub result: Result<Vec<Val>, Trap>,
    pub logs: Vec<String>,
    pub yields: u64,
    pub stats: DomainStats,
}

/// Source of a host-provided precompiled AOT module attached to a [`DomainSpec`].
#[derive(Clone)]
pub enum PrecompiledModule {
    /// Already-constructed `Arc<CompiledModule>`.
    Ready(Arc<CompiledModule>),
    /// Lazy constructor invoked only when the guest calls `WASM_CTL_LOAD_PRECOMPILED`
    /// for this bundle ID, avoiding touching unused ELF `.data.rel.ro` pages on cold startup.
    Lazy(fn() -> Arc<CompiledModule>),
}

impl PrecompiledModule {
    #[inline]
    pub(super) fn resolve(&self) -> Arc<CompiledModule> {
        match self {
            Self::Ready(m) => Arc::clone(m),
            Self::Lazy(f) => f(),
        }
    }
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
    /// Host-provided precompiled AOT modules (`(bundle_id, module, metadata)`)
    /// loadable on demand by the guest via `WASM_CTL_LOAD_PRECOMPILED` without
    /// runtime decode, validation, or JIT compilation.
    pub precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>,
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
    /// Maximum byte length of a single dynamic `.wasm` binary (default: 8 MiB).
    pub max_dynamic_module_bytes: usize,
    /// Maximum cumulative native W^X code bytes compiled dynamically (default: 16 MiB).
    pub max_dynamic_code_bytes: usize,
    /// Maximum cumulative dynamic instantiation count per domain (default: 4,096).
    pub max_dynamic_instances: usize,
    /// Maximum cumulative dynamic instantiation heap footprint (default: 16 MiB).
    pub max_dynamic_instance_bytes: usize,
    /// Maximum concurrently live cooperative sub-fibers per domain (default: 64).
    pub max_sub_fibers: usize,
    /// Guarded usable stack size per cooperative sub-fiber (default: 256 KiB).
    pub sub_fiber_stack_bytes: usize,
    /// Optional authenticated code cache used for dynamic Cranelift Tier-2
    /// compilation (`MODULE_COMPILE_OPTIMIZE` and `WASM_CTL_OPTIMIZE_MODULE`).
    pub code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
}

impl DomainSpec {
    pub fn new(module: Arc<CompiledModule>, entry_export: impl Into<String>) -> Self {
        let config = InstanceConfig {
            background_osr: true,
            ..InstanceConfig::default()
        };
        Self {
            module,
            entry_export: entry_export.into(),
            args: Vec::new(),
            config,
            extra_imports: Imports::new(),
            linked_modules: Vec::new(),
            precompiled_modules: Vec::new(),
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
            max_sub_fibers: DEFAULT_MAX_SUB_FIBERS,
            sub_fiber_stack_bytes: DEFAULT_SUB_FIBER_STACK_BYTES,
            code_cache: None,
        }
    }

    /// Configures the maximum number of concurrently live cooperative sub-fibers.
    pub fn with_max_sub_fibers(mut self, limit: usize) -> Self {
        self.max_sub_fibers = limit;
        self
    }

    /// Configures the guarded usable stack size for each cooperative sub-fiber.
    pub fn with_sub_fiber_stack_bytes(mut self, bytes: usize) -> Self {
        self.sub_fiber_stack_bytes = bytes;
        self
    }

    /// Attaches an authenticated [`crate::cache::CodeCache`] used for dynamic
    /// Cranelift Tier-2 compilations inside this domain.
    pub fn with_code_cache(mut self, cache: Arc<dyn crate::cache::CodeCache>) -> Self {
        self.code_cache = Some(cache);
        self
    }

    /// Enables or disables automatic background Cranelift OSR on hot baseline
    /// T1 loops inside this domain (enabled by default).
    pub fn with_background_osr(mut self, enabled: bool) -> Self {
        self.config.background_osr = enabled;
        self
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

    /// Registers a precompiled AOT module and its companion metadata blob under
    /// `bundle_id`, making it loadable via `WASM_CTL_LOAD_PRECOMPILED`.
    pub fn with_precompiled_module(
        mut self,
        bundle_id: u32,
        module: Arc<CompiledModule>,
        metadata: &'static [u8],
    ) -> Self {
        self.precompiled_modules
            .push((bundle_id, PrecompiledModule::Ready(module), metadata));
        self
    }

    /// Registers a lazily resolved precompiled AOT module constructor and its
    /// companion metadata blob under `bundle_id`, deferring `CompiledModule`
    /// initialization until the guest explicitly loads `bundle_id`.
    pub fn with_lazy_precompiled_module(
        mut self,
        bundle_id: u32,
        loader: fn() -> Arc<CompiledModule>,
        metadata: &'static [u8],
    ) -> Self {
        self.precompiled_modules
            .push((bundle_id, PrecompiledModule::Lazy(loader), metadata));
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DynamicOptState {
    Unoptimized,
    Optimizing,
    Optimized,
    Ineligible,
}

/// Maximum concurrent background Tier-2 compilations allowed per domain.
pub(super) const MAX_DOMAIN_INFLIGHT_BG_COMPILES: usize = 4;

pub(super) enum BgTierUpOutcome {
    Compiled {
        module: Arc<CompiledModule>,
        elapsed_ns: u64,
        x64_code_bytes: u64,
        mapped_bytes: usize,
    },
    Ineligible,
    Failed,
}

pub(super) struct BgTierUpResult {
    pub(super) mod_id: u32,
    pub(super) outcome: BgTierUpOutcome,
}

#[derive(Default)]
pub(super) struct BgMailboxInner {
    pub(super) ready: VecDeque<BgTierUpResult>,
    pub(super) in_flight: usize,
}

/// Per-domain lock-free-polled completion mailbox for background Cranelift
/// Tier-2 compilation jobs.
pub(super) struct BgTierUpMailbox {
    /// Set to `true` by background worker threads when `ready` is non-empty.
    pub(super) has_ready: AtomicBool,
    /// Set to `true` when the owning domain is cancelled or torn down.
    pub(super) cancelled: AtomicBool,
    pub(super) inner: Mutex<BgMailboxInner>,
}

impl BgTierUpMailbox {
    pub(super) fn new() -> Self {
        Self {
            has_ready: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            inner: Mutex::new(BgMailboxInner::default()),
        }
    }

    #[inline]
    pub(super) fn ready_flag_ptr(&self) -> *const AtomicBool {
        &raw const self.has_ready
    }

    /// Attempts to reserve one per-domain background compile slot.
    pub(super) fn try_reserve_slot(&self) -> bool {
        let mut guard = lock_unpoisoned(&self.inner);
        if guard.in_flight >= MAX_DOMAIN_INFLIGHT_BG_COMPILES {
            return false;
        }
        guard.in_flight += 1;
        true
    }

    /// Publishes a completed background compilation result.
    pub(super) fn push_result(&self, result: BgTierUpResult) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.in_flight = guard.in_flight.saturating_sub(1);
        if !self.cancelled.load(Ordering::Acquire) {
            guard.ready.push_back(result);
            self.has_ready.store(true, Ordering::Release);
        }
    }

    /// Releases a reserved slot without pushing a result (e.g. cancelled before start).
    pub(super) fn cancel_slot(&self) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.in_flight = guard.in_flight.saturating_sub(1);
    }

    /// Drains all currently ready results, resetting `has_ready` atomically
    /// under the lock so concurrent worker completions are never missed.
    pub(super) fn take_ready(&self) -> Vec<BgTierUpResult> {
        let mut guard = lock_unpoisoned(&self.inner);
        let drained: Vec<BgTierUpResult> = guard.ready.drain(..).collect();
        self.has_ready.store(false, Ordering::Release);
        drained
    }
}

pub(super) struct DynamicModuleEntry {
    pub(super) compiled: Arc<CompiledModule>,
    pub(super) allocated_slots: Vec<(u32, u32)>,
    pub(super) instances: Vec<crate::runtime::InstanceId>,
    pub(super) opt_state: DynamicOptState,
    /// Optional cryptographic hash of the original dynamic `.wasm` bytes used
    /// to key Cranelift Tier-2 code-cache lookups on `WASM_CTL_OPTIMIZE_MODULE`.
    pub(super) wasm_hash: Option<[u8; 32]>,
}

/// Minimum mapped W^X page granularity charged per dynamic module compile
/// (matches Linux x86-64 4 KiB page size and prevents VMA exhaustion via tiny
/// or 0-byte-code modules).
pub(super) const DYNAMIC_CODE_PAGE_BYTES: usize = 4096;

/// Per-domain bounded dynamic WASM loader state.
///
/// Tracks active compiled module handles, table slots registered for each
/// module, recycled table slots on unload, cumulative instantiation counts and
/// heap footprints, and cumulative native W^X mapped bytes emitted over the
/// domain's lifetime (physical `CodeArena`s stay pinned until domain teardown
/// so in-flight frames or closures can never UAF).
pub(super) struct DomainDynamicCodeState {
    pub(super) next_id: u32,
    pub(super) next_res_id: u32,
    pub(super) next_fiber_id: u32,
    pub(super) modules: HashMap<u32, DynamicModuleEntry>,
    pub(super) precompiled: HashMap<u32, (PrecompiledModule, &'static [u8])>,
    pub(super) memories: HashMap<u32, crate::runtime::MemoryHandle>,
    pub(super) tables: HashMap<u32, crate::runtime::TableHandle>,
    pub(super) globals: HashMap<u32, crate::runtime::GlobalHandle>,
    pub(super) sub_fibers: HashMap<u32, Box<SubFiberExec>>,
    pub(super) active_sub_fibers: Vec<u32>,
    pub(super) free_table_slots: Vec<(u32, u32)>,
    pub(super) funcref_slot_cache: HashMap<(u32, u32), u32>,
    pub(super) slot_owner: HashMap<(u32, u32), u32>,
    /// Monotonically incremented whenever table slots are cleared/recycled so
    /// re-entrant unloads during dynamic `start` invalidate any in-flight
    /// taken `funcref_slot_cache` snapshot.
    pub(super) unload_epoch: u64,
    /// Shared cumulative W^X mapped bytes across dynamic compiles, Tier-2
    /// upgrades, and store OSR / auto-upgrade arenas.
    pub(super) total_code_bytes: Arc<AtomicUsize>,
    pub(super) total_instances: usize,
    pub(super) total_instance_bytes: usize,
    pub(super) max_modules: usize,
    pub(super) max_module_bytes: usize,
    pub(super) max_code_bytes: usize,
    pub(super) max_instances: usize,
    pub(super) max_instance_bytes: usize,
    pub(super) max_sub_fibers: usize,
    pub(super) sub_fiber_stack_bytes: usize,
    pub(super) compile_count: u64,
    pub(super) instantiate_count: u64,
    pub(super) unload_count: u64,
    pub(super) total_wasm_bytes: u64,
    pub(super) total_x64_bytes: u64,
    pub(super) compile_ns: u64,
    pub(super) instantiate_ns: u64,
    pub(super) unload_ns: u64,
    pub(super) bg_compiles: u64,
    pub(super) bg_mailbox: Arc<BgTierUpMailbox>,
    pub(super) code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
}

impl Drop for DomainDynamicCodeState {
    fn drop(&mut self) {
        self.bg_mailbox.cancelled.store(true, Ordering::Release);
    }
}

impl DomainDynamicCodeState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        max_modules: usize,
        max_module_bytes: usize,
        max_code_bytes: usize,
        max_instances: usize,
        max_instance_bytes: usize,
        max_sub_fibers: usize,
        sub_fiber_stack_bytes: usize,
        precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>,
        code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
    ) -> Self {
        let mut precompiled = HashMap::with_capacity(precompiled_modules.len());
        for (id, m, meta) in precompiled_modules {
            precompiled.insert(id, (m, meta));
        }
        Self {
            next_id: 1,
            next_res_id: 1,
            next_fiber_id: 1,
            modules: HashMap::new(),
            precompiled,
            memories: HashMap::new(),
            tables: HashMap::new(),
            globals: HashMap::new(),
            sub_fibers: HashMap::new(),
            active_sub_fibers: Vec::new(),
            free_table_slots: Vec::new(),
            funcref_slot_cache: HashMap::new(),
            slot_owner: HashMap::new(),
            unload_epoch: 0,
            total_code_bytes: Arc::new(AtomicUsize::new(0)),
            total_instances: 0,
            total_instance_bytes: 0,
            max_modules,
            max_module_bytes,
            max_code_bytes,
            max_instances,
            max_instance_bytes,
            max_sub_fibers,
            sub_fiber_stack_bytes,
            compile_count: 0,
            instantiate_count: 0,
            unload_count: 0,
            total_wasm_bytes: 0,
            total_x64_bytes: 0,
            compile_ns: 0,
            instantiate_ns: 0,
            unload_ns: 0,
            bg_compiles: 0,
            bg_mailbox: Arc::new(BgTierUpMailbox::new()),
            code_cache,
        }
    }

    pub(super) fn snapshot_stats(&self, fuel_consumed: u64, osr_entries: u64) -> DomainStats {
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
            dynamic_bg_compiles: self.bg_compiles,
            osr_entries,
        }
    }
}

pub(super) struct LogBuffer {
    pub(super) entries: Vec<String>,
    pub(super) entry_count: usize,
    pub(super) total_bytes: usize,
    pub(super) max_message_bytes: usize,
    pub(super) max_total_bytes: usize,
    pub(super) max_entries: usize,
    pub(super) sink: Option<LogSink>,
}

impl LogBuffer {
    pub(super) fn new(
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

pub(super) struct DomainCompletion {
    pub(super) outcome: Option<DomainOutcome>,
    pub(super) ring_waiters: Vec<(DomainId, u64, Arc<IoUringFd>)>,
}

/// Handle returned by [`Kernel::spawn`] to await or cancel a domain.
pub struct DomainHandle {
    pub(super) id: DomainId,
    pub(super) slot: Weak<DomainSlot>,
    pub(super) shared: Weak<KernelShared>,
    pub(super) completion: Arc<(Mutex<DomainCompletion>, Condvar)>,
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
            // Also wake any worker sleeping in `try_solo_wait_current_worker_io`
            // (where `slot` remains in `SchedState::Running`).
            shared.wake_all_workers();
        }
    }

    /// Blocks the caller until the domain finishes, traps, or is cancelled.
    pub fn join(self) -> DomainOutcome {
        let (lock, cv) = &*self.completion;
        let mut guard = lock_unpoisoned(lock);
        while guard.outcome.is_none() {
            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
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
            let mut guard = lock_unpoisoned(lock);
            loop {
                if let Some(out) = guard.outcome.take() {
                    break Some(out);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break None;
                }
                let (next_guard, res) = cv
                    .wait_timeout(guard, rem)
                    .unwrap_or_else(|p| p.into_inner());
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
