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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::binary::{DecodeConfig, ValType};
use crate::compile::{CompileConfig, CompileError, CompiledModule};
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, fiber_switch};
use crate::io::{
    BlockingReadError, FS_STAT_RECORD_BYTES, MAX_FS_PATH_BYTES, MAX_SOCKADDR_WIRE_BYTES, OpenHow,
    RESOLVE_NO_MAGICLINKS, decode_sockaddr_wire, dir_resolve_flag_for, encode_sockaddr_wire,
    encode_statx_record, kill_and_reap_pidfd, pidfd_send_signal, read_dir_entries,
    reap_pidfd_nonblocking, resolve_dns_blocking, resolve_parent_beneath, spawn_child_with_pidfd,
    validate_guest_rel_path,
};
use crate::ipc::{
    CapError, CapHandle, CapTable, ChannelEndpoint, ChannelError, ChannelTransport, CloseFdHandle,
    CloseFdOutcome, DomainId, FdQuotaGuard, InProcessChannel, Rights, ServiceEndpoint, TrackedFd,
    WakeFn, alloc_host_waiter_id, lock_unpoisoned,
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

mod abi;
mod dynamic;
mod fs;
mod host_ring;
mod io_ctx;
mod net;
mod proc;
mod ring;
mod sched;
mod subfiber;
#[cfg(test)]
mod tests;

use self::abi::*;
pub use self::abi::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES,
    DEFAULT_MAX_DYNAMIC_CODE_BYTES, DEFAULT_MAX_DYNAMIC_INSTANCES,
    DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES, DEFAULT_MAX_DYNAMIC_MODULE_BYTES,
    DEFAULT_MAX_DYNAMIC_MODULES, DEFAULT_MAX_SUB_FIBERS, DEFAULT_SUB_FIBER_STACK_BYTES,
    DomainHandle, DomainOutcome, DomainSpec, DomainStats, FIBER_STATUS_FINISHED,
    FIBER_STATUS_YIELDED, FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE,
    FS_OPEN_DIRECTORY, FS_OPEN_EXCL, FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE,
    FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, FS_UTIME_NOW, FS_UTIME_OMIT,
    FS_WRITE_APPEND, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT,
    IO_POLL_RDHUP, IPC_CALL_DRAIN_REPLY, LogSink, MAX_BATCH_SQES, MAX_DOMAIN_INFLIGHT_IO_BYTES,
    MAX_IO_CHUNK_BYTES, MAX_MODULE_CALL_ARGS, MAX_PENDING_GUEST_SQES, MAX_RANDOM_BYTES,
    MAX_READY_GUEST_CQES, MODULE_CALL_TAG_EXTERNREF, MODULE_CALL_TAG_F32, MODULE_CALL_TAG_F64,
    MODULE_CALL_TAG_FUNCREF, MODULE_CALL_TAG_I32, MODULE_CALL_TAG_I64, MODULE_COMPILE_OPTIMIZE,
    MODULE_INSTANTIATE_NO_ENV, NET_ACCEPT_MULTISHOT, NET_AF_INET, NET_AF_INET6, NET_AF_UNIX,
    NET_MSG_ADDR, NET_OPT_BROADCAST, NET_OPT_IP_TTL, NET_OPT_IPV6_UNICAST_HOPS,
    NET_OPT_IPV6_V6ONLY, NET_OPT_KEEPALIVE, NET_OPT_NODELAY, NET_OPT_RCVBUF, NET_OPT_REUSEADDR,
    NET_OPT_REUSEPORT, NET_OPT_SNDBUF, NET_OPT_SO_ERROR, NET_OPT_TCP_KEEPCNT, NET_OPT_TCP_KEEPIDLE,
    NET_OPT_TCP_KEEPINTVL, NET_RECV_NONBLOCK, NET_SEND_NONBLOCK, NET_SHUT_RD, NET_SHUT_RDWR,
    NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM, NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR,
    NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL, OP_CLOCK_NOW, OP_DNS_RESOLVE, OP_FS_FSYNC,
    OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME,
    OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE, OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE,
    OP_IO_CLOSE, OP_IO_POLL, OP_IPC_CALL, OP_IPC_RECV, OP_IPC_SEND, OP_LOG, OP_MODULE_CALL,
    OP_MODULE_COMPILE, OP_MODULE_INSTANTIATE, OP_MODULE_UNLOAD, OP_NET_ACCEPT, OP_NET_BIND,
    OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN, OP_NET_SOCKET,
    OP_NET_SOCKOPT, OP_PROC_INFO, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT, OP_RANDOM_BYTES,
    OP_TIMEOUT, OP_WASM_CTL, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO,
    PROC_SPAWN_INHERIT_ENV, PROC_SPAWN_PIPE_STDERR, PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT,
    PrecompiledModule, RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT,
    RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_ETRAP, RING_MORE, RING_OK,
    WASM_CTL_EXTERNREF_LIVE_IDS, WASM_CTL_FIBER_DROP, WASM_CTL_FIBER_RESUME, WASM_CTL_FIBER_SPAWN,
    WASM_CTL_FIBER_YIELD, WASM_CTL_FUNC_SIG, WASM_CTL_GLOBAL_GET, WASM_CTL_GLOBAL_NEW,
    WASM_CTL_GLOBAL_SET, WASM_CTL_INSTANTIATE, WASM_CTL_LOAD_PRECOMPILED, WASM_CTL_MEM_GROW,
    WASM_CTL_MEM_NEW, WASM_CTL_MEM_READ, WASM_CTL_MEM_SIZE, WASM_CTL_MEM_WRITE,
    WASM_CTL_OPTIMIZE_MODULE, WASM_CTL_OPTIMIZE_MODULE_ASYNC, WASM_CTL_RES_FREE,
    WASM_CTL_TABLE_GET, WASM_CTL_TABLE_GROW, WASM_CTL_TABLE_NEW, WASM_CTL_TABLE_SET,
    WASM_CTL_TABLE_SIZE,
};
use self::dynamic::*;
use self::fs::*;
pub use self::host_ring::{CompletionRing, Cqe, CqeResult, RingError, Sqe};
use self::io_ctx::*;
use self::net::*;
use self::proc::*;
use self::ring::*;
pub use self::sched::Kernel;
use self::sched::*;
use self::subfiber::*;
