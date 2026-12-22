//! `sho.ring_enter` completion-ring ABI constants and wire structs.
//!
//! This is the sole persistent ABI between the `shoken` kernel and all
//! `shomado` guest WebAssembly components.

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
// Guest `sho.ring_enter` opcodes (`GuestSqe.opcode`)
// ---------------------------------------------------------------------------

pub const OP_LOG: u16 = 1;
pub const OP_IPC_SEND: u16 = 2;
pub const OP_IPC_RECV: u16 = 3;
pub const OP_TIMEOUT: u16 = 4;
pub const OP_CANCEL: u16 = 5;
pub const OP_MODULE_COMPILE: u16 = 6;
pub const OP_MODULE_INSTANTIATE: u16 = 7;
pub const OP_MODULE_UNLOAD: u16 = 8;
pub const OP_CLOCK_NOW: u16 = 9;
pub const OP_MODULE_CALL: u16 = 10;
pub const OP_WASM_CTL: u16 = 11;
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
pub const OP_FS_CHMOD: u16 = 44;

// ---------------------------------------------------------------------------
// Flags & sub-opcodes
// ---------------------------------------------------------------------------

pub const MODULE_COMPILE_OPTIMIZE: u16 = 1 << 0;
pub const MODULE_INSTANTIATE_NO_ENV: u16 = 1;

pub const CLOCK_REALTIME_NS: u16 = 1;
pub const CLOCK_MONOTONIC_NS: u16 = 2;
pub const CLOCK_REALTIME_RES: u16 = 3;
pub const CLOCK_MONOTONIC_RES: u16 = 4;

pub const MAX_RANDOM_BYTES: usize = 64 * 1024;
pub const MAX_IO_CHUNK_BYTES: usize = 1024 * 1024;
pub const FS_STAT_RECORD_SIZE: usize = 88;

pub const IPC_CALL_DRAIN_REPLY: u16 = 1 << 0;

pub const IO_POLL_IN: u16 = 1 << 0;
pub const IO_POLL_OUT: u16 = 1 << 1;
pub const IO_POLL_ERR: u16 = 1 << 2;
pub const IO_POLL_HUP: u16 = 1 << 3;
pub const IO_POLL_RDHUP: u16 = 1 << 4;
pub const IO_POLL_ALL_FLAGS: u16 =
    IO_POLL_IN | IO_POLL_OUT | IO_POLL_ERR | IO_POLL_HUP | IO_POLL_RDHUP;

pub const FS_OPEN_READ: u16 = 1 << 0;
pub const FS_OPEN_WRITE: u16 = 1 << 1;
pub const FS_OPEN_CREATE: u16 = 1 << 2;
pub const FS_OPEN_TRUNC: u16 = 1 << 3;
pub const FS_OPEN_APPEND: u16 = 1 << 4;
pub const FS_OPEN_EXCL: u16 = 1 << 5;
pub const FS_OPEN_DIRECTORY: u16 = 1 << 6;
pub const FS_OPEN_NOFOLLOW: u16 = 1 << 7;
pub const FS_OPEN_ALL_FLAGS: u16 = FS_OPEN_READ
    | FS_OPEN_WRITE
    | FS_OPEN_CREATE
    | FS_OPEN_TRUNC
    | FS_OPEN_APPEND
    | FS_OPEN_EXCL
    | FS_OPEN_DIRECTORY
    | FS_OPEN_NOFOLLOW;

pub const FS_STAT_NOFOLLOW: u16 = 1 << 0;
pub const FS_WRITE_APPEND: u16 = 1 << 0;
pub const FS_WRITE_NONBLOCK: u16 = 1 << 1;
pub const FS_WRITE_ALL_FLAGS: u16 = FS_WRITE_APPEND | FS_WRITE_NONBLOCK;
pub const FS_UNLINK_DIR: u16 = 1 << 0;
pub const FS_FSYNC_DATA: u16 = 1 << 0;
pub const FS_LINK_FOLLOW: u16 = 1 << 0;
pub const FS_UTIME_NOW: i64 = 0x3fff_ffff;
pub const FS_UTIME_OMIT: i64 = 0x3fff_fffe;

pub const PROC_INFO_ARGV: u16 = 1;
pub const PROC_INFO_ENV: u16 = 2;
pub const PROC_INFO_CWD: u16 = 3;
pub const PROC_INFO_STDIO: u16 = 4;

pub const PROC_SPAWN_PIPE_STDIN: u16 = 1 << 0;
pub const PROC_SPAWN_PIPE_STDOUT: u16 = 1 << 1;
pub const PROC_SPAWN_PIPE_STDERR: u16 = 1 << 2;
pub const PROC_SPAWN_INHERIT_ENV: u16 = 1 << 3;
pub const PROC_SPAWN_IPC_CHANNEL: u16 = 1 << 4;
pub const PROC_SPAWN_INHERIT_STDIN: u16 = 1 << 5;
pub const PROC_SPAWN_INHERIT_STDOUT: u16 = 1 << 6;
pub const PROC_SPAWN_INHERIT_STDERR: u16 = 1 << 7;
pub const PROC_SPAWN_ALL_FLAGS: u16 = PROC_SPAWN_PIPE_STDIN
    | PROC_SPAWN_PIPE_STDOUT
    | PROC_SPAWN_PIPE_STDERR
    | PROC_SPAWN_INHERIT_ENV
    | PROC_SPAWN_IPC_CHANNEL
    | PROC_SPAWN_INHERIT_STDIN
    | PROC_SPAWN_INHERIT_STDOUT
    | PROC_SPAWN_INHERIT_STDERR;

pub const NET_AF_INET: u16 = 1;
pub const NET_AF_INET6: u16 = 2;
pub const NET_AF_UNIX: u16 = 3;
pub const NET_SOCK_STREAM: u16 = 1 << 8;
pub const NET_SOCK_DGRAM: u16 = 2 << 8;
pub const NET_ACCEPT_MULTISHOT: u16 = 1 << 0;
pub const NET_MSG_ADDR: u16 = 1 << 0;
pub const NET_SEND_NONBLOCK: u16 = 1 << 1;
pub const NET_RECV_NONBLOCK: u16 = 1 << 1;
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
pub const NET_OPT_IP_TTL: u64 = 9;
pub const NET_OPT_IPV6_UNICAST_HOPS: u64 = 10;
pub const NET_OPT_TCP_KEEPIDLE: u64 = 11;
pub const NET_OPT_TCP_KEEPINTVL: u64 = 12;
pub const NET_OPT_TCP_KEEPCNT: u64 = 13;
pub const NET_OPT_SO_ERROR: u64 = 14;
pub const NET_OPT_IP_MULTICAST_TTL: u64 = 15;
pub const NET_OPT_IP_MULTICAST_LOOP: u64 = 16;
pub const NET_OPT_IP_MULTICAST_IF: u64 = 17;
pub const NET_OPT_IP_ADD_MEMBERSHIP: u64 = 18;
pub const NET_OPT_IP_DROP_MEMBERSHIP: u64 = 19;
pub const NET_OPT_IPV6_MULTICAST_HOPS: u64 = 20;
pub const NET_OPT_IPV6_MULTICAST_LOOP: u64 = 21;
pub const NET_OPT_IPV6_MULTICAST_IF: u64 = 22;
pub const NET_OPT_IPV6_ADD_MEMBERSHIP: u64 = 23;
pub const NET_OPT_IPV6_DROP_MEMBERSHIP: u64 = 24;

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
pub const WASM_CTL_OPTIMIZE_MODULE: u16 = 18;
pub const WASM_CTL_LOAD_PRECOMPILED: u16 = 19;
pub const WASM_CTL_OPTIMIZE_MODULE_ASYNC: u16 = 20;
pub const WASM_CTL_FIBER_SPAWN: u16 = 21;
pub const WASM_CTL_FIBER_RESUME: u16 = 22;
pub const WASM_CTL_FIBER_YIELD: u16 = 23;
pub const WASM_CTL_FIBER_DROP: u16 = 24;

pub const FIBER_STATUS_FINISHED: u32 = 0;
pub const FIBER_STATUS_YIELDED: u32 = 1;

// ---------------------------------------------------------------------------
// Ring status codes (`GuestCqe.status`)
// ---------------------------------------------------------------------------

pub const RING_MORE: i32 = 1;
pub const RING_OK: i32 = 0;
pub const RING_EPERM: i32 = -1;
pub const RING_ECLOSED: i32 = -2;
pub const RING_EFAULT: i32 = -3;
pub const RING_ELIMIT: i32 = -4;
pub const RING_EBUFFER_TOO_SMALL: i32 = -5;
pub const RING_EINVAL: i32 = -6;
pub const RING_ECANCELED: i32 = -7;
pub const RING_ENOENT: i32 = -8;
pub const RING_ETRAP: i32 = -9;
pub const RING_EIO: i32 = -10;

// ---------------------------------------------------------------------------
// Wire structs (exact little-endian ABI layout)
// ---------------------------------------------------------------------------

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
    assert!(core::mem::size_of::<GuestSqe>() == 32);
    assert!(core::mem::size_of::<GuestCqe>() == 16);
    assert!(core::mem::offset_of!(GuestSqe, opcode) == 0);
    assert!(core::mem::offset_of!(GuestSqe, flags) == 2);
    assert!(core::mem::offset_of!(GuestSqe, handle) == 4);
    assert!(core::mem::offset_of!(GuestSqe, ptr) == 8);
    assert!(core::mem::offset_of!(GuestSqe, len) == 12);
    assert!(core::mem::offset_of!(GuestSqe, arg) == 16);
    assert!(core::mem::offset_of!(GuestSqe, user_data) == 24);
    assert!(core::mem::offset_of!(GuestCqe, user_data) == 0);
    assert!(core::mem::offset_of!(GuestCqe, status) == 8);
    assert!(core::mem::offset_of!(GuestCqe, aux) == 12);
};

impl GuestSqe {
    /// Decodes a 32-byte little-endian submission queue entry.
    #[inline]
    pub const fn from_le_bytes(b: &[u8; 32]) -> Self {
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

    /// Encodes this entry into a 32-byte little-endian buffer.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 32] {
        let op = self.opcode.to_le_bytes();
        let fl = self.flags.to_le_bytes();
        let h = self.handle.to_le_bytes();
        let p = self.ptr.to_le_bytes();
        let l = self.len.to_le_bytes();
        let a = self.arg.to_le_bytes();
        let u = self.user_data.to_le_bytes();
        [
            op[0], op[1], fl[0], fl[1], h[0], h[1], h[2], h[3], p[0], p[1], p[2], p[3], l[0], l[1],
            l[2], l[3], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], u[0], u[1], u[2], u[3],
            u[4], u[5], u[6], u[7],
        ]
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

    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        let u = self.user_data.to_le_bytes();
        let s = self.status.to_le_bytes();
        let a = self.aux.to_le_bytes();
        [
            u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], s[0], s[1], s[2], s[3], a[0], a[1],
            a[2], a[3],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_sqe_and_cqe_wire_roundtrip() {
        let sqe = GuestSqe {
            opcode: OP_FS_READLINK,
            flags: FS_OPEN_NOFOLLOW,
            handle: 0x1122_3344,
            ptr: 0x5566_7788,
            len: 4096,
            arg: 0x0102_0304_0506_0708,
            user_data: 0xfedc_ba98_7654_3210,
        };
        let raw = sqe.to_le_bytes();
        assert_eq!(GuestSqe::from_le_bytes(&raw), sqe);

        let cqe = GuestCqe::new(0xdead_beef_cafe_babe, RING_EBUFFER_TOO_SMALL, 99);
        let raw_cqe = cqe.to_le_bytes();
        assert_eq!(
            u64::from_le_bytes(raw_cqe[0..8].try_into().unwrap()),
            cqe.user_data
        );
        assert_eq!(
            i32::from_le_bytes(raw_cqe[8..12].try_into().unwrap()),
            cqe.status
        );
        assert_eq!(
            u32::from_le_bytes(raw_cqe[12..16].try_into().unwrap()),
            cqe.aux
        );
    }
}
