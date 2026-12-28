use super::abi::{LogBuffer, cap_err_to_status, os_errno_to_cqe};
use super::dynamic::{
    DomainDynamicCodeState, handle_guest_module_call, handle_guest_module_compile,
    handle_guest_module_instantiate, handle_guest_module_unload, handle_guest_wasm_ctl,
};
use super::fs::{
    handle_guest_fs_chmod, handle_guest_fs_fsync, handle_guest_fs_link, handle_guest_fs_mkdir,
    handle_guest_fs_openat, handle_guest_fs_read, handle_guest_fs_readdir,
    handle_guest_fs_readlink, handle_guest_fs_rename, handle_guest_fs_stat,
    handle_guest_fs_symlink, handle_guest_fs_truncate, handle_guest_fs_unlink,
    handle_guest_fs_utimens, handle_guest_fs_write, handle_guest_io_close, handle_guest_io_poll,
};
use super::io_ctx::{
    CompletedIo, DomainRingState, PendingGuestSqe, arm_current_worker_os_channel_wake,
    cancel_current_kernel_timer, cancel_os_wake, cancel_worker_io, current_kernel_has_runnable,
    poll_current_worker_io, try_solo_wait_current_worker_io,
};
use super::net::{
    handle_guest_dns_resolve, handle_guest_net_accept, handle_guest_net_bind,
    handle_guest_net_connect, handle_guest_net_listen, handle_guest_net_recv,
    handle_guest_net_send, handle_guest_net_shutdown, handle_guest_net_socket,
    handle_guest_net_sockopt,
};
use super::proc::{
    handle_guest_proc_info, handle_guest_proc_kill, handle_guest_proc_spawn, handle_guest_proc_wait,
};
use super::sched::{BlockPrep, DomainSlot, KernelShared, current_domain_id, prepare_block_waiter};
use super::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, FS_FSYNC_DATA,
    FS_LINK_FOLLOW, FS_STAT_NOFOLLOW, FS_UNLINK_DIR, FS_WRITE_ALL_FLAGS, GuestCqe, GuestSqe,
    IPC_CALL_DRAIN_REPLY, MAX_BATCH_SQES, MAX_PENDING_GUEST_SQES, MAX_RANDOM_BYTES,
    MAX_READY_GUEST_CQES, MODULE_COMPILE_OPTIMIZE, MODULE_INSTANTIATE_NO_ENV, NET_ACCEPT_MULTISHOT,
    NET_AF_INET6, NET_MSG_ADDR, NET_RECV_NONBLOCK, NET_SEND_NONBLOCK, NET_SHUT_RDWR,
    NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL, OP_CLOCK_NOW, OP_DNS_RESOLVE, OP_FS_CHMOD,
    OP_FS_FSYNC, OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_READLINK,
    OP_FS_RENAME, OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE, OP_FS_UNLINK, OP_FS_UTIMENS,
    OP_FS_WRITE, OP_IO_CLOSE, OP_IO_POLL, OP_IPC_CALL, OP_IPC_RECV, OP_IPC_SEND, OP_LOG,
    OP_MODULE_CALL, OP_MODULE_COMPILE, OP_MODULE_INSTANTIATE, OP_MODULE_UNLOAD, OP_NET_ACCEPT,
    OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN,
    OP_NET_SOCKET, OP_NET_SOCKOPT, OP_PROC_INFO, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT,
    OP_RANDOM_BYTES, OP_TIMEOUT, OP_WASM_CTL, PROC_INFO_ARGV, PROC_INFO_STDIO,
    RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT, RING_EINVAL, RING_ELIMIT,
    RING_ENOENT, RING_EPERM, WASM_CTL_FIBER_DROP, WASM_CTL_MEM_NEW,
};
use crate::binary::ValType;
use crate::ipc::{
    CapHandle, CapTable, ChannelError, ChannelTransport, DomainId, Rights, ServiceEndpoint, WakeFn,
    lock_unpoisoned,
};
use crate::runtime::{FUEL_BYTES_PER_UNIT, HostCaller, HostError, Imports, Val};
use crate::trap::Trap;
use sho_abi::ring::{FS_OPEN_ALL_FLAGS, IO_POLL_ALL_FLAGS, PROC_SPAWN_ALL_FLAGS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Sole persistent guest kernel ABI: `sho.ring_enter`
// ---------------------------------------------------------------------------

pub(super) fn validate_guest_range(caller: &HostCaller<'_>, ptr: u32, len: usize) -> bool {
    let Some(mem_len) = caller.memory_byte_len() else {
        return false;
    };
    let Some(end) = (ptr as usize).checked_add(len) else {
        return false;
    };
    end <= mem_len
}

pub(super) fn handle_guest_log(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    logs: &Arc<Mutex<LogBuffer>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_log() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let byte_len = sqe.len as usize;
    {
        let buf = lock_unpoisoned(logs);
        if buf.entry_count >= buf.max_entries
            || byte_len > buf.max_message_bytes
            || buf
                .total_bytes
                .checked_add(byte_len)
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
    }
    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    let Some(owned) = caller
        .read_bytes(sqe.ptr, byte_len)
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
    else {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };
    let maybe_sink = {
        let mut buf = lock_unpoisoned(logs);
        if buf.entry_count >= buf.max_entries
            || buf
                .total_bytes
                .checked_add(owned.len())
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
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
    Ok(GuestCqe::ok(sqe.user_data, 0))
}

pub(super) fn finish_guest_recv_copy(
    caller: &mut HostCaller<'_>,
    user_data: u64,
    ptr: u32,
    msg: Vec<u8>,
) -> Result<GuestCqe, Trap> {
    let fuel_units = msg.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    if caller.write_bytes(ptr, &msg).is_err() {
        return Ok(GuestCqe::err(user_data, RING_EFAULT));
    }
    Ok(GuestCqe::new(user_data, msg.len() as i32, msg.len() as u32))
}

/// Allowed `GuestSqe::flags` contract for a single guest ring opcode.
#[derive(Clone, Copy, Debug)]
enum FlagRule {
    ZeroOnly,
    Bitmask(u16),
    NonZeroBitmask(u16),
    RangeInclusive(u16, u16),
    OneOf(&'static [u16]),
    Any,
}

impl FlagRule {
    #[inline]
    fn accepts(self, flags: u16) -> bool {
        match self {
            Self::ZeroOnly => flags == 0,
            Self::Bitmask(mask) => (flags & !mask) == 0,
            Self::NonZeroBitmask(mask) => flags != 0 && (flags & !mask) == 0,
            Self::RangeInclusive(lo, hi) => (lo..=hi).contains(&flags),
            Self::OneOf(vals) => flags == 0 || vals.contains(&flags),
            Self::Any => true,
        }
    }
}

/// Unified context passed to every `sho.ring_enter` operation handler.
pub(super) struct OpCtx<'a, 'c> {
    pub(super) caller: &'a mut HostCaller<'c>,
    pub(super) caps: &'a Arc<Mutex<CapTable>>,
    pub(super) logs: &'a Arc<Mutex<LogBuffer>>,
    pub(super) ring_state: &'a Arc<Mutex<DomainRingState>>,
    pub(super) dynamic_code: &'a Arc<Mutex<DomainDynamicCodeState>>,
    pub(super) sqe: &'a GuestSqe,
    pub(super) sync_direct: bool,
}

/// Uniform outcome returned by every `sho.ring_enter` operation handler.
#[derive(Debug)]
pub(super) enum OpOutcome {
    /// Completed synchronously; append `GuestCqe` to `ready_cqes`.
    Ready(GuestCqe),
    /// Staged an async SQE on the worker's `io_uring` ring (`need_io_poll = true`).
    PendingUring,
    /// Queued on a non-`io_uring` wait (IPC, timer, or blocking worker pool).
    PendingOther,
}

impl OpOutcome {
    #[inline]
    fn from_opt_uring(cqe: Option<GuestCqe>) -> Self {
        match cqe {
            Some(c) => Self::Ready(c),
            None => Self::PendingUring,
        }
    }

    #[inline]
    fn from_opt_blocking(cqe: Option<GuestCqe>) -> Self {
        match cqe {
            Some(c) => Self::Ready(c),
            None => Self::PendingOther,
        }
    }
}

type OpHandler = fn(&mut OpCtx<'_, '_>) -> Result<OpOutcome, Trap>;

/// Declarative per-opcode specification pairing flag validation with its
/// handler entry point for `sho.ring_enter`.
#[derive(Clone, Copy)]
struct GuestOpSpec {
    opcode: u16,
    flags: FlagRule,
    handler: OpHandler,
}

const GUEST_OP_SPECS: &[GuestOpSpec] = &[
    GuestOpSpec {
        opcode: OP_LOG,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_log(
                ctx.caller, ctx.caps, ctx.logs, ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_IPC_SEND,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            handle_guest_ipc_send(ctx.caller, ctx.caps, ctx.ring_state, ctx.sqe)?;
            Ok(OpOutcome::PendingOther)
        },
    },
    GuestOpSpec {
        opcode: OP_IPC_RECV,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            handle_guest_ipc_recv(ctx.caller, ctx.caps, ctx.ring_state, ctx.sqe)?;
            Ok(OpOutcome::PendingOther)
        },
    },
    GuestOpSpec {
        opcode: OP_IPC_CALL,
        flags: FlagRule::Bitmask(IPC_CALL_DRAIN_REPLY),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_ipc_call(
                ctx.caller, ctx.caps, ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_TIMEOUT,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            handle_guest_timeout(ctx.ring_state, ctx.sqe);
            Ok(OpOutcome::PendingOther)
        },
    },
    GuestOpSpec {
        opcode: OP_CANCEL,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            handle_guest_cancel(ctx.ring_state, ctx.sqe);
            Ok(OpOutcome::PendingOther)
        },
    },
    GuestOpSpec {
        opcode: OP_MODULE_COMPILE,
        flags: FlagRule::Bitmask(MODULE_COMPILE_OPTIMIZE),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_module_compile(
                ctx.caller,
                ctx.caps,
                ctx.dynamic_code,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_MODULE_INSTANTIATE,
        flags: FlagRule::Bitmask(MODULE_INSTANTIATE_NO_ENV),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_module_instantiate(
                ctx.caller,
                ctx.caps,
                ctx.dynamic_code,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_MODULE_CALL,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_module_call(
                ctx.caller,
                ctx.caps,
                ctx.dynamic_code,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_MODULE_UNLOAD,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_module_unload(
                ctx.caller,
                ctx.caps,
                ctx.dynamic_code,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_WASM_CTL,
        flags: FlagRule::RangeInclusive(WASM_CTL_MEM_NEW, WASM_CTL_FIBER_DROP),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_wasm_ctl(
                ctx.caller,
                ctx.caps,
                ctx.dynamic_code,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_CLOCK_NOW,
        flags: FlagRule::RangeInclusive(0, CLOCK_MONOTONIC_RES),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_clock_now(
                ctx.caller, ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_RANDOM_BYTES,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_random_bytes(
                ctx.caller, ctx.caps, ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_OPENAT,
        flags: FlagRule::Bitmask(FS_OPEN_ALL_FLAGS),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_openat(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_READ,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_read(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_WRITE,
        flags: FlagRule::Bitmask(FS_WRITE_ALL_FLAGS),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_write(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_STAT,
        flags: FlagRule::Bitmask(FS_STAT_NOFOLLOW),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_stat(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_READDIR,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_readdir(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_MKDIR,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_mkdir(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_UNLINK,
        flags: FlagRule::Bitmask(FS_UNLINK_DIR),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_unlink(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_RENAME,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_rename(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_TRUNCATE,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_truncate(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_FSYNC,
        flags: FlagRule::Bitmask(FS_FSYNC_DATA),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_fs_fsync(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_UTIMENS,
        flags: FlagRule::Bitmask(FS_STAT_NOFOLLOW),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_utimens(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_LINK,
        flags: FlagRule::Bitmask(FS_LINK_FOLLOW),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_link(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_SYMLINK,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_symlink(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_READLINK,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_readlink(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_FS_CHMOD,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_fs_chmod(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_IO_CLOSE,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_io_close(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
                ctx.sync_direct,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_IO_POLL,
        flags: FlagRule::NonZeroBitmask(IO_POLL_ALL_FLAGS),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_io_poll(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_SOCKET,
        flags: FlagRule::Any,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_socket(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_BIND,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_net_bind(
                ctx.caller, ctx.caps, ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_LISTEN,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| Ok(OpOutcome::Ready(handle_guest_net_listen(ctx.caps, ctx.sqe))),
    },
    GuestOpSpec {
        opcode: OP_NET_ACCEPT,
        flags: FlagRule::Bitmask(NET_ACCEPT_MULTISHOT),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_accept(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_CONNECT,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_connect(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_SEND,
        flags: FlagRule::OneOf(&[NET_MSG_ADDR, NET_SEND_NONBLOCK]),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_send(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_RECV,
        flags: FlagRule::Bitmask(NET_MSG_ADDR | NET_RECV_NONBLOCK),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_recv(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_SHUTDOWN,
        flags: FlagRule::RangeInclusive(0, NET_SHUT_RDWR),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_net_shutdown(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_NET_SOCKOPT,
        flags: FlagRule::RangeInclusive(NET_SOCKOPT_SET, NET_SOCKOPT_PEER_ADDR),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_net_sockopt(
                ctx.caller, ctx.caps, ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_DNS_RESOLVE,
        flags: FlagRule::RangeInclusive(0, NET_AF_INET6),
        handler: |ctx| {
            Ok(OpOutcome::from_opt_blocking(handle_guest_dns_resolve(
                ctx.caller,
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_PROC_INFO,
        flags: FlagRule::RangeInclusive(PROC_INFO_ARGV, PROC_INFO_STDIO),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_proc_info(
                ctx.caller, ctx.caps, ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_PROC_SPAWN,
        flags: FlagRule::Bitmask(PROC_SPAWN_ALL_FLAGS),
        handler: |ctx| {
            Ok(OpOutcome::Ready(handle_guest_proc_spawn(
                ctx.caller, ctx.caps, ctx.sqe,
            )?))
        },
    },
    GuestOpSpec {
        opcode: OP_PROC_WAIT,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| {
            Ok(OpOutcome::from_opt_uring(handle_guest_proc_wait(
                ctx.caps,
                ctx.ring_state,
                ctx.sqe,
            )))
        },
    },
    GuestOpSpec {
        opcode: OP_PROC_KILL,
        flags: FlagRule::ZeroOnly,
        handler: |ctx| Ok(OpOutcome::Ready(handle_guest_proc_kill(ctx.caps, ctx.sqe))),
    },
];

const MAX_GUEST_OPCODE: usize = OP_FS_CHMOD as usize;
const UNMAPPED_OP_INDEX: u8 = u8::MAX;

/// Compile-time O(1) dispatch index mapping opcode `u16` -> `GUEST_OP_SPECS` slot.
const GUEST_OP_INDEX: [u8; MAX_GUEST_OPCODE + 1] = {
    let mut tbl = [UNMAPPED_OP_INDEX; MAX_GUEST_OPCODE + 1];
    let mut i = 0;
    while i < GUEST_OP_SPECS.len() {
        let op = GUEST_OP_SPECS[i].opcode as usize;
        assert!(op <= MAX_GUEST_OPCODE);
        assert!(tbl[op] == UNMAPPED_OP_INDEX);
        tbl[op] = i as u8;
        i += 1;
    }
    tbl
};

#[inline]
fn lookup_op_spec(opcode: u16) -> Option<&'static GuestOpSpec> {
    let idx = *GUEST_OP_INDEX.get(opcode as usize)?;
    if idx == UNMAPPED_OP_INDEX {
        None
    } else {
        Some(&GUEST_OP_SPECS[idx as usize])
    }
}

#[cfg(test)]
fn sqe_flags_valid(sqe: &GuestSqe) -> bool {
    lookup_op_spec(sqe.opcode).is_some_and(|spec| spec.flags.accepts(sqe.flags))
}

fn lookup_channel(
    caps: &Arc<Mutex<CapTable>>,
    handle: CapHandle,
    right: Rights,
) -> Result<ChannelTransport, i32> {
    let table = lock_unpoisoned(caps);
    match table.get(handle, right) {
        Ok(ep) if !ep.is_closed() => Ok(ep.transport().clone()),
        Ok(_) => Err(RING_ECLOSED),
        Err(_) => Err(RING_EPERM),
    }
}

fn handle_guest_ipc_send(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<(), Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let byte_len = sqe.len as usize;
    let ch = match lookup_channel(caps, handle, Rights::SEND) {
        Ok(ch) => ch,
        Err(status) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, status));
            return Ok(());
        }
    };
    if byte_len > ch.max_bytes() || !validate_guest_range(caller, sqe.ptr, byte_len) {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        return Ok(());
    }
    let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    let Ok(payload) = caller.read_bytes(sqe.ptr, byte_len) else {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        return Ok(());
    };
    match ch.try_send(payload, None) {
        Ok(()) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::ok(sqe.user_data, 0));
        }
        Err((ChannelError::Full, payload)) => {
            let mut rs = lock_unpoisoned(ring_state);
            if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                rs.ready_cqes
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            } else {
                rs.push_pending(PendingGuestSqe::IpcSend {
                    user_data: sqe.user_data,
                    handle,
                    channel: ch,
                    payload,
                    os_wake: None,
                });
            }
        }
        Err((ChannelError::Closed, _)) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
        }
        Err(_) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }
    Ok(())
}

fn handle_guest_ipc_recv(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Result<(), Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let ch = match lookup_channel(caps, handle, Rights::RECV) {
        Ok(ch) => ch,
        Err(status) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, status));
            return Ok(());
        }
    };
    if sqe.len > i32::MAX as u32 || !validate_guest_range(caller, sqe.ptr, sqe.len as usize) {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        return Ok(());
    }
    match ch.try_recv_bounded(sqe.len as usize, None) {
        Ok(msg) => {
            let cqe = finish_guest_recv_copy(caller, sqe.user_data, sqe.ptr, msg)?;
            lock_unpoisoned(ring_state).ready_cqes.push_back(cqe);
        }
        Err(ChannelError::BufferTooSmall(needed)) => {
            let cqe = if needed > i32::MAX as usize {
                GuestCqe::err(sqe.user_data, RING_EFAULT)
            } else {
                GuestCqe::new(sqe.user_data, RING_EBUFFER_TOO_SMALL, needed as u32)
            };
            lock_unpoisoned(ring_state).ready_cqes.push_back(cqe);
        }
        Err(ChannelError::Empty) => {
            let mut rs = lock_unpoisoned(ring_state);
            if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                rs.ready_cqes
                    .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            } else {
                rs.push_pending(PendingGuestSqe::IpcRecv {
                    user_data: sqe.user_data,
                    handle,
                    channel: ch,
                    ptr: sqe.ptr,
                    cap: sqe.len,
                    os_wake: None,
                });
            }
        }
        Err(ChannelError::Closed) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, RING_ECLOSED));
        }
        Err(_) => {
            lock_unpoisoned(ring_state)
                .ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }
    Ok(())
}

fn handle_guest_timeout(ring_state: &Arc<Mutex<DomainRingState>>, sqe: &GuestSqe) {
    if sqe.arg == 0 {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::ok(sqe.user_data, 0));
        return;
    }
    let Some(deadline) = Instant::now().checked_add(Duration::from_nanos(sqe.arg)) else {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
        return;
    };
    let mut rs = lock_unpoisoned(ring_state);
    if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
        rs.ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    } else {
        rs.push_pending(PendingGuestSqe::Timeout {
            user_data: sqe.user_data,
            deadline,
            armed_cancel: None,
        });
    }
}

fn handle_guest_cancel(ring_state: &Arc<Mutex<DomainRingState>>, sqe: &GuestSqe) {
    let target = sqe.arg;
    let dom_id = current_domain_id();
    let mut cancel_io: Option<(usize, u64)> = None;
    let mut cancel_timer: Option<Arc<AtomicBool>> = None;
    {
        let mut rs = lock_unpoisoned(ring_state);
        if let Some(pos) = rs.pending.iter().position(|p| {
            p.user_data() == target
                && !matches!(
                    p,
                    PendingGuestSqe::AsyncIo { cancelled, .. }
                        if cancelled.load(Ordering::SeqCst)
                )
        }) {
            // For zero-copy guest-DMA ops (`Read`/`Write`/`Recv`/`Send`), leave
            // the entry in `rs.pending` and defer `RING_ECANCELED` until the
            // real `io_uring` CQE is reaped so the guest cannot reuse its
            // buffer while the kernel is still accessing it.
            if let PendingGuestSqe::AsyncIo {
                io_id,
                owner_worker,
                cancelled,
                uses_guest_dma: true,
                ..
            } = &rs.pending[pos]
            {
                if cancelled.swap(true, Ordering::SeqCst) {
                    rs.ready_cqes
                        .push_back(GuestCqe::err(sqe.user_data, RING_ENOENT));
                } else {
                    cancel_io = Some((*owner_worker, *io_id));
                    rs.ready_cqes.push_back(GuestCqe::ok(sqe.user_data, 0));
                }
            } else {
                let removed = rs.remove_pending_at(pos);
                match removed {
                    PendingGuestSqe::IpcSend {
                        channel, os_wake, ..
                    }
                    | PendingGuestSqe::IpcRecv {
                        channel, os_wake, ..
                    } => {
                        if let Some(id) = dom_id {
                            channel.remove_waiter(id);
                        }
                        if let Some(w) = os_wake
                            && w.active.swap(false, Ordering::AcqRel)
                        {
                            cancel_io = Some((w.owner_worker, w.io_id));
                        }
                    }
                    PendingGuestSqe::Timeout { armed_cancel, .. } => {
                        cancel_timer = armed_cancel;
                    }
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
                rs.ready_cqes
                    .push_back(GuestCqe::err(target, RING_ECANCELED));
                rs.ready_cqes.push_back(GuestCqe::ok(sqe.user_data, 0));
            }
        } else {
            rs.ready_cqes
                .push_back(GuestCqe::err(sqe.user_data, RING_ENOENT));
        }
    }
    if let Some(cancel) = cancel_timer {
        cancel_current_kernel_timer(&cancel);
    }
    if let Some((owner_worker, io_id)) = cancel_io {
        cancel_worker_io(owner_worker, io_id);
    }
}

fn handle_guest_clock_now(caller: &mut HostCaller<'_>, sqe: &GuestSqe) -> GuestCqe {
    if sqe.len < 8 {
        return GuestCqe::err(sqe.user_data, RING_EINVAL);
    }
    if !validate_guest_range(caller, sqe.ptr, 8) {
        return GuestCqe::err(sqe.user_data, RING_EFAULT);
    }
    let bytes: [u8; 8] = match sqe.flags {
        0 => {
            let ms: i64 = match SystemTime::now().duration_since(UNIX_EPOCH) {
                Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
                Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
            };
            ms.to_le_bytes()
        }
        CLOCK_REALTIME_NS | CLOCK_MONOTONIC_NS => {
            let clk = if sqe.flags == CLOCK_REALTIME_NS {
                libc::CLOCK_REALTIME
            } else {
                libc::CLOCK_MONOTONIC
            };
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `ts` is a valid writable `timespec`.
            if unsafe { libc::clock_gettime(clk, &raw mut ts) } != 0 {
                return os_errno_to_cqe(sqe.user_data, crate::io::last_errno());
            }
            let ns = (ts.tv_sec.max(0) as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec.max(0) as u64);
            ns.to_le_bytes()
        }
        CLOCK_REALTIME_RES | CLOCK_MONOTONIC_RES => {
            let clk = if sqe.flags == CLOCK_REALTIME_RES {
                libc::CLOCK_REALTIME
            } else {
                libc::CLOCK_MONOTONIC
            };
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `ts` is a valid writable `timespec`.
            if unsafe { libc::clock_getres(clk, &raw mut ts) } != 0 {
                return os_errno_to_cqe(sqe.user_data, crate::io::last_errno());
            }
            let ns = (ts.tv_sec.max(0) as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec.max(0) as u64)
                .max(1);
            ns.to_le_bytes()
        }
        _ => return GuestCqe::err(sqe.user_data, RING_EINVAL),
    };
    if caller.write_bytes(sqe.ptr, &bytes).is_ok() {
        GuestCqe::ok(sqe.user_data, 8)
    } else {
        GuestCqe::err(sqe.user_data, RING_EFAULT)
    }
}

fn handle_guest_random_bytes(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let req_len = sqe.len as usize;
    if !lock_unpoisoned(caps).allows_random() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    if req_len == 0 || req_len > MAX_RANDOM_BYTES {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    if !validate_guest_range(caller, sqe.ptr, req_len) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    let fuel = 1u64.saturating_add((req_len as u64).div_ceil(FUEL_BYTES_PER_UNIT as u64));
    caller.consume_fuel(fuel)?;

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
            let err = crate::io::last_errno();
            if err == libc::EINTR {
                continue;
            }
            err_code = Some(err);
            break;
        }
    }
    if let Some(errno) = err_code {
        Ok(os_errno_to_cqe(sqe.user_data, errno))
    } else if caller.write_bytes(sqe.ptr, &buf).is_ok() {
        Ok(GuestCqe::ok(sqe.user_data, req_len as u32))
    } else {
        Ok(GuestCqe::err(sqe.user_data, RING_EFAULT))
    }
}

/// Cap retained capacity of `ServiceEndpoint::reply_scratch` after huge calls.
const MAX_RETAINED_SVC_SCRATCH: usize = 256 * 1024;

fn handle_guest_ipc_call(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let handle = CapHandle::from_raw(sqe.handle);
    let ep_arc: Arc<Mutex<ServiceEndpoint>> = match lock_unpoisoned(caps).get_service(handle) {
        Ok(ep) => ep,
        Err(e) => return Ok(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
    };
    let resp_ptr = sqe.arg as u32;
    let resp_cap = (sqe.arg >> 32) as u32 as usize;
    if !validate_guest_range(caller, resp_ptr, resp_cap) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }

    if (sqe.flags & IPC_CALL_DRAIN_REPLY) != 0 {
        if sqe.len != 0 {
            return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
        let drained = {
            let mut ep = lock_unpoisoned(&ep_arc);
            if resp_cap == 0 {
                // `resp_cap == 0` explicitly discards any buffered overflow
                // reply so a guest that declines to grow its buffer cannot
                // permanently wedge the service endpoint.
                ep.pending_reply = None;
                return Ok(GuestCqe::ok(sqe.user_data, 0));
            }
            let Some(pending) = ep.pending_reply.as_ref() else {
                return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
            };
            if pending.len() > resp_cap {
                return Ok(GuestCqe::new(
                    sqe.user_data,
                    RING_EBUFFER_TOO_SMALL,
                    pending.len() as u32,
                ));
            }
            ep.pending_reply.take().expect("checked present")
        };
        let n = drained.len();
        caller.consume_fuel(n.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
        if caller.write_bytes(resp_ptr, &drained).is_err() {
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
        return Ok(GuestCqe::new(sqe.user_data, n as i32, n as u32));
    }

    let req_len = sqe.len as usize;
    if !validate_guest_range(caller, sqe.ptr, req_len) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    // Charge request fuel BEFORE mutating host service state so an out-of-fuel
    // domain cannot execute a host service operation.
    caller.consume_fuel(req_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;

    let reply_len = {
        let mut ep = lock_unpoisoned(&ep_arc);
        if req_len > ep.max_req_bytes {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        if ep.pending_reply.is_some() {
            return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
        let ep_mut = &mut *ep;
        ep_mut.req_scratch.clear();
        if req_len > 0 {
            if ep_mut.req_scratch.try_reserve(req_len).is_err() {
                return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
            }
            ep_mut.req_scratch.resize(req_len, 0);
            if caller
                .read_bytes_into(sqe.ptr, &mut ep_mut.req_scratch)
                .is_err()
            {
                ep_mut.req_scratch.clear();
                return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
            }
        }
        ep_mut.reply_scratch.clear();
        ep_mut
            .handler
            .call(&ep_mut.req_scratch, &mut ep_mut.reply_scratch);
        ep_mut.req_scratch.clear();
        if ep_mut.req_scratch.capacity() > MAX_RETAINED_SVC_SCRATCH {
            ep_mut.req_scratch.shrink_to(64 * 1024);
        }
        let rlen = ep_mut.reply_scratch.len();
        if rlen > ep_mut.max_resp_bytes {
            ep_mut.reply_scratch.clear();
            if ep_mut.reply_scratch.capacity() > MAX_RETAINED_SVC_SCRATCH {
                ep_mut.reply_scratch.shrink_to(64 * 1024);
            }
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        if rlen > resp_cap {
            ep_mut.pending_reply = Some(std::mem::take(&mut ep_mut.reply_scratch));
            return Ok(GuestCqe::new(
                sqe.user_data,
                RING_EBUFFER_TOO_SMALL,
                rlen as u32,
            ));
        }
        let write_ok = caller.write_bytes(resp_ptr, &ep_mut.reply_scratch).is_ok();
        ep_mut.reply_scratch.clear();
        if ep_mut.reply_scratch.capacity() > MAX_RETAINED_SVC_SCRATCH {
            ep_mut.reply_scratch.shrink_to(64 * 1024);
        }
        if !write_ok {
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
        rlen
    };
    if reply_len > 0 {
        caller.consume_fuel(reply_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    }
    Ok(GuestCqe::new(
        sqe.user_data,
        reply_len as i32,
        reply_len as u32,
    ))
}

/// Dispatches one guest SQE via [`GUEST_OP_SPECS`], returning `Ok(true)` iff
/// an async `io_uring` SQE was staged on the worker ring.
fn dispatch_guest_sqe(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    logs: &Arc<Mutex<LogBuffer>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
    sync_direct: bool,
) -> Result<bool, Trap> {
    let Some(spec) = lookup_op_spec(sqe.opcode) else {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
        return Ok(false);
    };
    if !spec.flags.accepts(sqe.flags) {
        lock_unpoisoned(ring_state)
            .ready_cqes
            .push_back(GuestCqe::err(sqe.user_data, RING_EINVAL));
        return Ok(false);
    }

    let mut ctx = OpCtx {
        caller,
        caps,
        logs,
        ring_state,
        dynamic_code,
        sqe,
        sync_direct,
    };
    match (spec.handler)(&mut ctx)? {
        OpOutcome::Ready(cqe) => {
            lock_unpoisoned(ring_state).ready_cqes.push_back(cqe);
            Ok(false)
        }
        OpOutcome::PendingUring => Ok(true),
        OpOutcome::PendingOther => Ok(false),
    }
}

/// Drains completed async/blocking I/O items into guest linear memory and
/// appends their final CQEs to `ring_state.ready_cqes` without heap allocation
/// for the common `<= 32` completion batch.
fn drain_completed_io(
    caller: &mut HostCaller<'_>,
    ring_state: &Arc<Mutex<DomainRingState>>,
) -> Result<(), Trap> {
    let mut stack_items: [Option<CompletedIo>; 32];
    let mut stack_len = 0usize;
    let mut heap_items: Vec<CompletedIo> = Vec::new();
    {
        let mut rs = lock_unpoisoned(ring_state);
        if rs.completed_io.is_empty() {
            return Ok(());
        }
        stack_items = [const { None }; 32];
        while let Some(item) = rs.completed_io.pop_front() {
            if stack_len < stack_items.len() {
                stack_items[stack_len] = Some(item);
                stack_len += 1;
            } else {
                heap_items.push(item);
            }
        }
    }

    let mut new_cqes_stack = [GuestCqe::default(); 32];
    let mut new_cqes_len = 0usize;
    let mut new_cqes_heap: Vec<GuestCqe> = Vec::new();
    for item in stack_items[..stack_len]
        .iter_mut()
        .filter_map(Option::take)
        .chain(heap_items)
    {
        let cqe = match item {
            CompletedIo::Cqe(cqe) => cqe,
            CompletedIo::DirectCqe { cqe, fuel_bytes } => {
                if fuel_bytes > 0 {
                    let fuel_units = fuel_bytes.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                    caller.consume_fuel(fuel_units)?;
                }
                cqe
            }
            CompletedIo::CopyBytes {
                user_data,
                dst_ptr,
                data,
                status,
                aux,
                ..
            } => {
                let fuel_units = data.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                caller.consume_fuel(fuel_units)?;
                if caller.write_bytes(dst_ptr, &data).is_err() {
                    GuestCqe::err(user_data, RING_EFAULT)
                } else {
                    GuestCqe::new(user_data, status, aux)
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
                caller.consume_fuel(fuel_units)?;
                if caller.write_bytes(first_ptr, &first).is_err()
                    || caller.write_bytes(second_ptr, &second).is_err()
                {
                    GuestCqe::err(user_data, RING_EFAULT)
                } else {
                    GuestCqe::new(user_data, status, aux)
                }
            }
        };
        if new_cqes_len < new_cqes_stack.len() {
            new_cqes_stack[new_cqes_len] = cqe;
            new_cqes_len += 1;
        } else {
            new_cqes_heap.push(cqe);
        }
    }
    let mut rs = lock_unpoisoned(ring_state);
    rs.ready_cqes
        .extend(new_cqes_stack[..new_cqes_len].iter().copied());
    if !new_cqes_heap.is_empty() {
        rs.ready_cqes.extend(new_cqes_heap);
    }
    Ok(())
}

/// Polls pending IPC and Timer SQEs without holding `ring_state` across `caps`,
/// channel locks, or kernel timer arming (preventing AB-BA lock inversions and
/// syscalls under mutex).
fn poll_pending_non_io(
    ring_state: &Arc<Mutex<DomainRingState>>,
    caps: &Arc<Mutex<CapTable>>,
    waiter: Option<(DomainId, WakeFn)>,
    active_slot_shared: Option<&(Arc<DomainSlot>, Arc<KernelShared>)>,
) -> (Vec<(u64, u32, Vec<u8>)>, bool) {
    // Extract ONLY non-I/O entries (`IpcSend`, `IpcRecv`, `Timeout`) while
    // leaving `AsyncIo` and `BlockingIo` untouched inside `rs.pending` so
    // concurrent `io_uring` workers and `sho-dns-helper` threads always find
    // and remove their completing entries cleanly without racing.
    let non_io_pending = {
        let mut rs = lock_unpoisoned(ring_state);
        if rs.non_io_pending == 0 {
            Vec::new()
        } else {
            let mut extracted = Vec::with_capacity(rs.non_io_pending);
            let mut i = 0;
            while i < rs.pending.len() {
                let is_io = matches!(
                    rs.pending[i],
                    PendingGuestSqe::AsyncIo { .. } | PendingGuestSqe::BlockingIo { .. }
                );
                if is_io {
                    i += 1;
                } else {
                    extracted.push(rs.remove_pending_at(i));
                }
            }
            extracted
        }
    };
    let mut still_pending = Vec::with_capacity(non_io_pending.len());
    let mut newly_ready = Vec::new();
    let mut completed_recvs: Vec<(u64, u32, Vec<u8>)> = Vec::new();
    let mut made_progress = false;
    let now = Instant::now();

    for op in non_io_pending {
        match op {
            PendingGuestSqe::IpcSend {
                user_data,
                handle,
                channel,
                payload,
                mut os_wake,
            } => {
                let permitted = lock_unpoisoned(caps).get(handle, Rights::SEND).is_ok();
                if !permitted {
                    cancel_os_wake(os_wake);
                    newly_ready.push(GuestCqe::err(user_data, RING_EPERM));
                    made_progress = true;
                    continue;
                }
                match channel.try_send(payload, waiter.clone()) {
                    Ok(()) => {
                        cancel_os_wake(os_wake);
                        newly_ready.push(GuestCqe::ok(user_data, 0));
                        made_progress = true;
                    }
                    Err((ChannelError::Full, mut payload)) => {
                        if active_slot_shared.is_some()
                            && let Some(os_ch) = channel.os_channel()
                        {
                            os_ch.arm_send_wait();
                            match channel.try_send(payload, None) {
                                Ok(()) => {
                                    cancel_os_wake(os_wake);
                                    newly_ready.push(GuestCqe::ok(user_data, 0));
                                    made_progress = true;
                                    continue;
                                }
                                Err((ChannelError::Full, ret)) => {
                                    payload = ret;
                                    arm_current_worker_os_channel_wake(
                                        &mut os_wake,
                                        Arc::clone(os_ch),
                                        true,
                                        ring_state,
                                        caps,
                                    );
                                }
                                Err((ChannelError::Closed, _)) => {
                                    cancel_os_wake(os_wake);
                                    newly_ready.push(GuestCqe::err(user_data, RING_ECLOSED));
                                    made_progress = true;
                                    continue;
                                }
                                Err(_) => {
                                    cancel_os_wake(os_wake);
                                    newly_ready.push(GuestCqe::err(user_data, RING_EFAULT));
                                    made_progress = true;
                                    continue;
                                }
                            }
                        }
                        still_pending.push(PendingGuestSqe::IpcSend {
                            user_data,
                            handle,
                            channel,
                            payload,
                            os_wake,
                        });
                    }
                    Err((ChannelError::Closed, _)) => {
                        cancel_os_wake(os_wake);
                        newly_ready.push(GuestCqe::err(user_data, RING_ECLOSED));
                        made_progress = true;
                    }
                    Err(_) => {
                        cancel_os_wake(os_wake);
                        newly_ready.push(GuestCqe::err(user_data, RING_EFAULT));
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
                mut os_wake,
            } => {
                let permitted = lock_unpoisoned(caps).get(handle, Rights::RECV).is_ok();
                if !permitted {
                    cancel_os_wake(os_wake);
                    newly_ready.push(GuestCqe::err(user_data, RING_EPERM));
                    made_progress = true;
                    continue;
                }
                match channel.try_recv_bounded(cap as usize, waiter.clone()) {
                    Ok(msg) => {
                        cancel_os_wake(os_wake);
                        completed_recvs.push((user_data, ptr, msg));
                        made_progress = true;
                    }
                    Err(ChannelError::BufferTooSmall(needed)) => {
                        cancel_os_wake(os_wake);
                        let cqe = if needed > i32::MAX as usize {
                            GuestCqe::err(user_data, RING_EFAULT)
                        } else {
                            GuestCqe::new(user_data, RING_EBUFFER_TOO_SMALL, needed as u32)
                        };
                        newly_ready.push(cqe);
                        made_progress = true;
                    }
                    Err(ChannelError::Empty) => {
                        if active_slot_shared.is_some()
                            && let Some(os_ch) = channel.os_channel()
                        {
                            os_ch.arm_recv_wait();
                            match channel.try_recv_bounded(cap as usize, None) {
                                Ok(msg) => {
                                    cancel_os_wake(os_wake);
                                    completed_recvs.push((user_data, ptr, msg));
                                    made_progress = true;
                                    continue;
                                }
                                Err(ChannelError::BufferTooSmall(needed)) => {
                                    cancel_os_wake(os_wake);
                                    let cqe = if needed > i32::MAX as usize {
                                        GuestCqe::err(user_data, RING_EFAULT)
                                    } else {
                                        GuestCqe::new(
                                            user_data,
                                            RING_EBUFFER_TOO_SMALL,
                                            needed as u32,
                                        )
                                    };
                                    newly_ready.push(cqe);
                                    made_progress = true;
                                    continue;
                                }
                                Err(ChannelError::Empty) => {
                                    arm_current_worker_os_channel_wake(
                                        &mut os_wake,
                                        Arc::clone(os_ch),
                                        false,
                                        ring_state,
                                        caps,
                                    );
                                }
                                Err(ChannelError::Closed) => {
                                    cancel_os_wake(os_wake);
                                    newly_ready.push(GuestCqe::err(user_data, RING_ECLOSED));
                                    made_progress = true;
                                    continue;
                                }
                                Err(_) => {
                                    cancel_os_wake(os_wake);
                                    newly_ready.push(GuestCqe::err(user_data, RING_EFAULT));
                                    made_progress = true;
                                    continue;
                                }
                            }
                        }
                        still_pending.push(PendingGuestSqe::IpcRecv {
                            user_data,
                            handle,
                            channel,
                            ptr,
                            cap,
                            os_wake,
                        });
                    }
                    Err(ChannelError::Closed) => {
                        cancel_os_wake(os_wake);
                        newly_ready.push(GuestCqe::err(user_data, RING_ECLOSED));
                        made_progress = true;
                    }
                    Err(_) => {
                        cancel_os_wake(os_wake);
                        newly_ready.push(GuestCqe::err(user_data, RING_EFAULT));
                        made_progress = true;
                    }
                }
            }
            PendingGuestSqe::Timeout {
                user_data,
                deadline,
                mut armed_cancel,
            } => {
                if now >= deadline {
                    if let Some(cancel) = armed_cancel.take() {
                        cancel_current_kernel_timer(&cancel);
                    }
                    newly_ready.push(GuestCqe::ok(user_data, 0));
                    made_progress = true;
                } else {
                    if armed_cancel.is_none()
                        && let Some((slot, shared)) = active_slot_shared
                    {
                        armed_cancel = Some(shared.arm_timer(deadline, slot));
                    }
                    still_pending.push(PendingGuestSqe::Timeout {
                        user_data,
                        deadline,
                        armed_cancel,
                    });
                }
            }
            PendingGuestSqe::AsyncIo { .. } | PendingGuestSqe::BlockingIo { .. } => {
                still_pending.push(op);
            }
        }
    }

    let mut rs = lock_unpoisoned(ring_state);
    for op in still_pending {
        rs.push_pending(op);
    }
    rs.ready_cqes.extend(newly_ready);
    if !rs.completed_io.is_empty() {
        made_progress = true;
    }
    (completed_recvs, made_progress)
}

/// Reaps up to `cq_cap` ready CQEs into guest linear memory without heap
/// allocation for the common `<= 64` completion batch.
fn reap_ready_cqes(
    caller: &mut HostCaller<'_>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    cq_ptr: u32,
    cq_cap: usize,
) -> Result<usize, ()> {
    let mut stack_cqes = [0u8; 64 * std::mem::size_of::<GuestCqe>()];
    let mut heap_cqes: Vec<u8> = Vec::new();
    let count = {
        let mut rs = lock_unpoisoned(ring_state);
        let count = rs.ready_cqes.len().min(cq_cap);
        if count <= 64 {
            for i in 0..count {
                let cqe = rs.ready_cqes.pop_front().expect("checked len");
                let off = i * std::mem::size_of::<GuestCqe>();
                stack_cqes[off..off + std::mem::size_of::<GuestCqe>()]
                    .copy_from_slice(&cqe.to_le_bytes());
            }
        } else {
            heap_cqes.reserve(count * std::mem::size_of::<GuestCqe>());
            for _ in 0..count {
                let cqe = rs.ready_cqes.pop_front().expect("checked len");
                heap_cqes.extend_from_slice(&cqe.to_le_bytes());
            }
        }
        count
    };
    if count > 0 {
        let bytes = if count <= 64 {
            &stack_cqes[..count * std::mem::size_of::<GuestCqe>()]
        } else {
            &heap_cqes
        };
        if caller.write_bytes(cq_ptr, bytes).is_err() {
            return Err(());
        }
    }
    Ok(count)
}

/// Registers the sole default-deny `"sho"` kernel capability ABI import:
/// `sho.ring_enter(sq_ptr, sq_len, cq_ptr, cq_cap, min_complete) -> i32`.
pub(super) fn register_kernel_abi(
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
            caller.drain_tier_mailbox();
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

            let Some(sq_bytes_len) = sq_len.checked_mul(std::mem::size_of::<GuestSqe>()) else {
                rets[0] = Val::I32(RING_EFAULT);
                return Ok(());
            };
            let Some(cq_bytes_len) = cq_cap.checked_mul(std::mem::size_of::<GuestCqe>()) else {
                rets[0] = Val::I32(RING_EFAULT);
                return Ok(());
            };
            if (sq_len > 0 && !validate_guest_range(caller, sq_ptr, sq_bytes_len))
                || (cq_cap > 0 && !validate_guest_range(caller, cq_ptr, cq_bytes_len))
            {
                rets[0] = Val::I32(RING_EFAULT);
                return Ok(());
            }

            // Cap unreaped CQEs (including in-flight completed I/O) before accepting
            // new submissions so a guest calling `ring_enter(..., cq_cap=0)` cannot OOM the host.
            if sq_len > 0 {
                let rs = lock_unpoisoned(&ring_state);
                let queued = rs.ready_cqes.len().saturating_add(rs.completed_io.len());
                if queued.saturating_add(sq_len.saturating_mul(2)) > MAX_READY_GUEST_CQES {
                    rets[0] = Val::I32(RING_ELIMIT);
                    return Ok(());
                }
            }

            // Charge base fuel proportional to batch size and abort immediately on trap.
            if caller.consume_fuel(sq_len.max(1) as u64).is_err() {
                rets[0] = Val::I32(RING_ECLOSED);
                return Ok(());
            }

            // Copy all submitted SQEs from guest linear memory upfront without
            // heap allocation for the common `<= 32` batch size.
            let mut stack_batch = [GuestSqe::default(); 32];
            let mut heap_batch: Vec<GuestSqe> = Vec::new();
            if sq_len > 0 {
                let mut raw_buf_stack = [0u8; 32 * std::mem::size_of::<GuestSqe>()];
                if sq_len <= stack_batch.len() {
                    if caller
                        .read_bytes_into(sq_ptr, &mut raw_buf_stack[..sq_bytes_len])
                        .is_err()
                    {
                        rets[0] = Val::I32(RING_EFAULT);
                        return Ok(());
                    }
                    for (dst, chunk) in stack_batch[..sq_len].iter_mut().zip(
                        raw_buf_stack[..sq_bytes_len]
                            .as_chunks::<{ std::mem::size_of::<GuestSqe>() }>()
                            .0,
                    ) {
                        *dst = GuestSqe::from_le_bytes(chunk);
                    }
                } else {
                    let Ok(bytes) = caller.read_bytes(sq_ptr, sq_bytes_len) else {
                        rets[0] = Val::I32(RING_EFAULT);
                        return Ok(());
                    };
                    heap_batch.reserve(sq_len);
                    for chunk in bytes.as_chunks::<{ std::mem::size_of::<GuestSqe>() }>().0 {
                        heap_batch.push(GuestSqe::from_le_bytes(chunk));
                    }
                }
            }
            let batch_slice: &[GuestSqe] = if sq_len <= stack_batch.len() {
                &stack_batch[..sq_len]
            } else {
                &heap_batch
            };

            // 1. Process newly submitted SQEs immediately (arming unfinished ones persistently).
            // Gate synchronous regular-file fast paths on no peer runnable domains so a
            // blocking filesystem call never starves sibling domains.
            let sync_direct = sq_len == 1 && min_complete >= 1 && !current_kernel_has_runnable();
            let mut submitted_uring_ops = false;
            for sqe in batch_slice {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }
                match dispatch_guest_sqe(
                    caller,
                    &caps,
                    &logs,
                    &ring_state,
                    &dynamic_code,
                    sqe,
                    sync_direct,
                ) {
                    Ok(submitted) => submitted_uring_ops |= submitted,
                    Err(trap) => {
                        caller.set_pending_trap(trap.code());
                        rets[0] = Val::I32(RING_ECLOSED);
                        return Ok(());
                    }
                }
            }

            // 2. Poll persistent pending SQEs once (even when min_complete == 0) and
            //    wait until `ready_cqes.len() >= min_complete` or no pending SQEs remain.
            let mut need_io_poll = submitted_uring_ops;
            loop {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }

                // Fast path: when blocking (`min_complete > 0`) and we already
                // satisfied `min_complete` from synchronous SQEs without staging
                // new `io_uring` work, return immediately without paying an
                // extra `io_uring_enter` poll syscall.
                let already_ready = !need_io_poll
                    && min_complete > 0
                    && lock_unpoisoned(&ring_state).ready_cqes.len() >= min_complete;

                // Fast path: when blocking (`min_complete > 0`) on a solo worker with
                // only worker-local `AsyncIo` pending, submit staged SQEs AND wait in a
                // single `io_uring_enter(to_submit, 1, GETEVENTS)` with zero fiber switches.
                let solo_waited = if !already_ready
                    && min_complete > 0
                    && try_solo_wait_current_worker_io(&ring_state, min_complete)
                {
                    need_io_poll = false;
                    true
                } else {
                    false
                };

                if !already_ready
                    && !solo_waited
                    && (need_io_poll || !lock_unpoisoned(&ring_state).pending.is_empty())
                {
                    poll_current_worker_io();
                    need_io_poll = false;
                }

                if let Err(trap) = drain_completed_io(caller, &ring_state) {
                    caller.set_pending_trap(trap.code());
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }

                let (need_block, has_non_io_pending, ready_ok_or_done) = {
                    let rs = lock_unpoisoned(&ring_state);
                    let non_io = rs.non_io_pending > 0;
                    let done = (rs.pending.is_empty() && rs.completed_io.is_empty())
                        || rs.ready_cqes.len() >= min_complete;
                    let nb = if rs.pending.is_empty() && rs.completed_io.is_empty() {
                        false
                    } else {
                        rs.ready_cqes.len() < min_complete
                    };
                    (nb, non_io, done)
                };

                if !has_non_io_pending && (!need_block || ready_ok_or_done) {
                    break;
                }
                if !has_non_io_pending && solo_waited {
                    continue;
                }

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

                let (completed_recvs, made_progress) =
                    poll_pending_non_io(&ring_state, &caps, waiter, active_slot_shared.as_ref());

                // Finish recv copies AFTER dropping `block_guard` so `consume_fuel`
                // never yields while `SchedState::Blocking` is active.
                if !completed_recvs.is_empty() {
                    drop(block_guard.take());
                    for (user_data, ptr, msg) in completed_recvs {
                        let Ok(cqe) = finish_guest_recv_copy(caller, user_data, ptr, msg) else {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                }

                let (ready_len, pending_empty, completed_empty) = {
                    let rs = lock_unpoisoned(&ring_state);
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
            match reap_ready_cqes(caller, &ring_state, cq_ptr, cq_cap) {
                Ok(count) => rets[0] = Val::I32(count as i32),
                Err(()) => rets[0] = Val::I32(RING_EFAULT),
            }
            Ok(())
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use sho_abi::ring::IO_POLL_IN;

    #[test]
    fn guest_op_specs_have_unique_opcodes_and_validate_flags() {
        let mut seen = std::collections::HashSet::new();
        for spec in GUEST_OP_SPECS {
            assert!(
                seen.insert(spec.opcode),
                "duplicate opcode {} in GUEST_OP_SPECS",
                spec.opcode
            );
        }
        let mk = |opcode: u16, flags: u16| GuestSqe {
            opcode,
            flags,
            handle: 0,
            ptr: 0,
            len: 0,
            arg: 0,
            user_data: 0,
        };
        assert!(sqe_flags_valid(&mk(OP_LOG, 0)));
        assert!(!sqe_flags_valid(&mk(OP_LOG, 1)));
        // Opcodes requiring a non-zero sub-op or poll mask reject `flags == 0` upfront.
        assert!(!sqe_flags_valid(&mk(OP_IO_POLL, 0)));
        assert!(sqe_flags_valid(&mk(OP_IO_POLL, IO_POLL_IN)));
        assert!(!sqe_flags_valid(&mk(OP_WASM_CTL, 0)));
        assert!(sqe_flags_valid(&mk(OP_WASM_CTL, WASM_CTL_MEM_NEW)));
        assert!(sqe_flags_valid(&mk(OP_WASM_CTL, WASM_CTL_FIBER_DROP)));
        assert!(!sqe_flags_valid(&mk(OP_WASM_CTL, WASM_CTL_FIBER_DROP + 1)));
        assert!(!sqe_flags_valid(&mk(OP_PROC_INFO, 0)));
        assert!(sqe_flags_valid(&mk(OP_PROC_INFO, PROC_INFO_ARGV)));
        assert!(sqe_flags_valid(&mk(OP_PROC_INFO, PROC_INFO_STDIO)));
        assert!(!sqe_flags_valid(&mk(OP_PROC_INFO, PROC_INFO_STDIO + 1)));
        assert!(!sqe_flags_valid(&mk(OP_NET_SOCKOPT, 0)));
        assert!(sqe_flags_valid(&mk(OP_NET_SOCKOPT, NET_SOCKOPT_SET)));
        assert!(sqe_flags_valid(&mk(OP_NET_SOCKOPT, NET_SOCKOPT_PEER_ADDR)));
        assert!(!sqe_flags_valid(&mk(
            OP_NET_SOCKOPT,
            NET_SOCKOPT_PEER_ADDR + 1
        )));
        assert!(sqe_flags_valid(&mk(OP_NET_SEND, 0)));
        assert!(sqe_flags_valid(&mk(OP_NET_SEND, NET_MSG_ADDR)));
        assert!(sqe_flags_valid(&mk(OP_NET_SEND, NET_SEND_NONBLOCK)));
        assert!(!sqe_flags_valid(&mk(
            OP_NET_SEND,
            NET_MSG_ADDR | NET_SEND_NONBLOCK
        )));
        assert!(sqe_flags_valid(&mk(OP_FS_CHMOD, 0)));
        assert!(!sqe_flags_valid(&mk(OP_FS_CHMOD, 1)));
        assert!(sqe_flags_valid(&mk(
            OP_FS_WRITE,
            super::super::FS_WRITE_APPEND
        )));
        assert!(sqe_flags_valid(&mk(
            OP_FS_WRITE,
            super::super::FS_WRITE_NONBLOCK
        )));
        assert!(!sqe_flags_valid(&mk(OP_FS_WRITE, FS_WRITE_ALL_FLAGS + 1)));
        assert!(sqe_flags_valid(&mk(OP_PROC_SPAWN, PROC_SPAWN_ALL_FLAGS)));
        assert!(!sqe_flags_valid(&mk(
            OP_PROC_SPAWN,
            PROC_SPAWN_ALL_FLAGS + 1
        )));
        assert!(!sqe_flags_valid(&mk(0, 0)));
        assert!(!sqe_flags_valid(&mk(999, 0)));
    }
}
