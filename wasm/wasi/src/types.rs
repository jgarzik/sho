//! WASI `wasi_snapshot_preview1` constants, errno translation, and struct wire formats.

use crate::host::{
    GuestCqe, RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT, RING_EINVAL,
    RING_EIO, RING_ELIMIT, RING_ENOENT, RING_EPERM,
};

// WASI Preview 1 error numbers (`errno`, u16).
pub const ERRNO_SUCCESS: u16 = 0;
pub const ERRNO_ACCES: u16 = 2;
pub const ERRNO_AGAIN: u16 = 6;
pub const ERRNO_BADF: u16 = 8;
pub const ERRNO_BUSY: u16 = 10;
pub const ERRNO_EXIST: u16 = 20;
pub const ERRNO_FAULT: u16 = 21;
pub const ERRNO_FBIG: u16 = 22;
pub const ERRNO_INVAL: u16 = 28;
pub const ERRNO_IO: u16 = 29;
pub const ERRNO_ISDIR: u16 = 31;
pub const ERRNO_LOOP: u16 = 32;
pub const ERRNO_MFILE: u16 = 33;
pub const ERRNO_MLINK: u16 = 34;
pub const ERRNO_NAMETOOLONG: u16 = 37;
pub const ERRNO_NOENT: u16 = 44;
pub const ERRNO_NOMEM: u16 = 48;
pub const ERRNO_NOSPC: u16 = 51;
pub const ERRNO_NOSYS: u16 = 52;
pub const ERRNO_NOTCONN: u16 = 53;
pub const ERRNO_NOTDIR: u16 = 54;
pub const ERRNO_NOTEMPTY: u16 = 55;
pub const ERRNO_NOTSOCK: u16 = 57;
pub const ERRNO_NOTSUP: u16 = 58;
pub const ERRNO_PERM: u16 = 63;
pub const ERRNO_PIPE: u16 = 64;
pub const ERRNO_ROFS: u16 = 69;
pub const ERRNO_SPIPE: u16 = 70;
pub const ERRNO_XDEV: u16 = 75;
pub const ERRNO_NOTCAPABLE: u16 = 76;

// WASI Preview 1 file types (`filetype`, u8).
pub const FILETYPE_UNKNOWN: u8 = 0;
pub const FILETYPE_BLOCK_DEVICE: u8 = 1;
pub const FILETYPE_CHARACTER_DEVICE: u8 = 2;
pub const FILETYPE_DIRECTORY: u8 = 3;
pub const FILETYPE_REGULAR_FILE: u8 = 4;
pub const FILETYPE_SOCKET_DGRAM: u8 = 5;
pub const FILETYPE_SOCKET_STREAM: u8 = 6;
pub const FILETYPE_SYMBOLIC_LINK: u8 = 7;

// WASI Preview 1 clock IDs.
pub const CLOCKID_REALTIME: u32 = 0;
pub const CLOCKID_MONOTONIC: u32 = 1;
pub const CLOCKID_PROCESS_CPUTIME_ID: u32 = 2;
pub const CLOCKID_THREAD_CPUTIME_ID: u32 = 3;

// WASI Preview 1 `fdflags` (u16).
pub const FDFLAGS_APPEND: u16 = 1 << 0;
pub const FDFLAGS_DSYNC: u16 = 1 << 1;
pub const FDFLAGS_NONBLOCK: u16 = 1 << 2;
pub const FDFLAGS_RSYNC: u16 = 1 << 3;
pub const FDFLAGS_SYNC: u16 = 1 << 4;

// WASI Preview 1 `oflags` (u16).
pub const OFLAGS_CREAT: u16 = 1 << 0;
pub const OFLAGS_DIRECTORY: u16 = 1 << 1;
pub const OFLAGS_EXCL: u16 = 1 << 2;
pub const OFLAGS_TRUNC: u16 = 1 << 3;

// WASI Preview 1 `lookupflags` (u32).
pub const LOOKUPFLAGS_SYMLINK_FOLLOW: u32 = 1 << 0;

// WASI Preview 1 `fstflags` (u16).
pub const FSTFLAGS_ATIM: u16 = 1 << 0;
pub const FSTFLAGS_ATIM_NOW: u16 = 1 << 1;
pub const FSTFLAGS_MTIM: u16 = 1 << 2;
pub const FSTFLAGS_MTIM_NOW: u16 = 1 << 3;

// WASI Preview 1 `whence` (u8).
pub const WHENCE_SET: u8 = 0;
pub const WHENCE_CUR: u8 = 1;
pub const WHENCE_END: u8 = 2;

// WASI Preview 1 `eventtype` (u8).
pub const EVENTTYPE_CLOCK: u8 = 0;
pub const EVENTTYPE_FD_READ: u8 = 1;
pub const EVENTTYPE_FD_WRITE: u8 = 2;

// WASI Preview 1 `subclockflags` (u16).
pub const SUBCLOCKFLAGS_ABSTIME: u16 = 1 << 0;

// WASI Preview 1 `eventrwflags` (u16).
pub const EVENTRWFLAGS_FD_READWRITE_HANGUP: u16 = 1 << 0;

// WASI Preview 1 `sdflags` (u8).
pub const SDFLAGS_RD: u8 = 1 << 0;
pub const SDFLAGS_WR: u8 = 1 << 1;

// WASI Preview 1 `preopentype` (u8).
pub const PREOPENTYPE_DIR: u8 = 0;

// WASI Preview 1 rights bitmask (`rights`, u64).
pub const RIGHT_FD_DATASYNC: u64 = 1 << 0;
pub const RIGHT_FD_READ: u64 = 1 << 1;
pub const RIGHT_FD_SEEK: u64 = 1 << 2;
pub const RIGHT_FD_FDSTAT_SET_FLAGS: u64 = 1 << 3;
pub const RIGHT_FD_SYNC: u64 = 1 << 4;
pub const RIGHT_FD_TELL: u64 = 1 << 5;
pub const RIGHT_FD_WRITE: u64 = 1 << 6;
pub const RIGHT_FD_ADVISE: u64 = 1 << 7;
pub const RIGHT_FD_ALLOCATE: u64 = 1 << 8;
pub const RIGHT_PATH_CREATE_DIRECTORY: u64 = 1 << 9;
pub const RIGHT_PATH_CREATE_FILE: u64 = 1 << 10;
pub const RIGHT_PATH_LINK_SOURCE: u64 = 1 << 11;
pub const RIGHT_PATH_LINK_TARGET: u64 = 1 << 12;
pub const RIGHT_PATH_OPEN: u64 = 1 << 13;
pub const RIGHT_FD_READDIR: u64 = 1 << 14;
pub const RIGHT_PATH_READLINK: u64 = 1 << 15;
pub const RIGHT_PATH_RENAME_SOURCE: u64 = 1 << 16;
pub const RIGHT_PATH_RENAME_TARGET: u64 = 1 << 17;
pub const RIGHT_PATH_FILESTAT_GET: u64 = 1 << 18;
pub const RIGHT_PATH_FILESTAT_SET_SIZE: u64 = 1 << 19;
pub const RIGHT_PATH_FILESTAT_SET_TIMES: u64 = 1 << 20;
pub const RIGHT_FD_FILESTAT_GET: u64 = 1 << 21;
pub const RIGHT_FD_FILESTAT_SET_SIZE: u64 = 1 << 22;
pub const RIGHT_FD_FILESTAT_SET_TIMES: u64 = 1 << 23;
pub const RIGHT_PATH_SYMLINK: u64 = 1 << 24;
pub const RIGHT_PATH_REMOVE_DIRECTORY: u64 = 1 << 25;
pub const RIGHT_PATH_UNLINK_FILE: u64 = 1 << 26;
pub const RIGHT_POLL_FD_READWRITE: u64 = 1 << 27;
pub const RIGHT_SOCK_SHUTDOWN: u64 = 1 << 28;
pub const RIGHT_SOCK_ACCEPT: u64 = 1 << 29;

pub const RIGHTS_ALL: u64 = (1 << 30) - 1;
pub const RIGHTS_DIR_READONLY: u64 = RIGHT_PATH_OPEN
    | RIGHT_FD_READDIR
    | RIGHT_PATH_READLINK
    | RIGHT_PATH_FILESTAT_GET
    | RIGHT_FD_FILESTAT_GET
    | RIGHT_FD_READ
    | RIGHT_FD_SEEK
    | RIGHT_FD_TELL
    | RIGHT_FD_ADVISE
    | RIGHT_POLL_FD_READWRITE;

pub const RIGHTS_STDIN: u64 = RIGHT_FD_READ | RIGHT_FD_FILESTAT_GET | RIGHT_POLL_FD_READWRITE;
pub const RIGHTS_STDOUT: u64 = RIGHT_FD_WRITE | RIGHT_FD_FILESTAT_GET | RIGHT_POLL_FD_READWRITE;

/// Translates a Linux x86-64 `errno` integer into a WASI Preview 1 `errno`.
pub const fn linux_errno_to_wasi(e: u32) -> u16 {
    match e {
        1 => ERRNO_PERM,         // EPERM
        2 => ERRNO_NOENT,        // ENOENT
        5 => ERRNO_IO,           // EIO
        9 => ERRNO_BADF,         // EBADF
        11 => ERRNO_AGAIN,       // EAGAIN / EWOULDBLOCK
        12 => ERRNO_NOMEM,       // ENOMEM
        13 => ERRNO_ACCES,       // EACCES
        14 => ERRNO_FAULT,       // EFAULT
        16 => ERRNO_BUSY,        // EBUSY
        17 => ERRNO_EXIST,       // EEXIST
        18 => ERRNO_XDEV,        // EXDEV
        20 => ERRNO_NOTDIR,      // ENOTDIR
        21 => ERRNO_ISDIR,       // EISDIR
        22 => ERRNO_INVAL,       // EINVAL
        24 => ERRNO_MFILE,       // EMFILE
        27 => ERRNO_FBIG,        // EFBIG
        28 => ERRNO_NOSPC,       // ENOSPC
        29 => ERRNO_SPIPE,       // ESPIPE
        30 => ERRNO_ROFS,        // EROFS
        31 => ERRNO_MLINK,       // EMLINK
        32 => ERRNO_PIPE,        // EPIPE
        36 => ERRNO_NAMETOOLONG, // ENAMETOOLONG
        38 => ERRNO_NOSYS,       // ENOSYS
        39 => ERRNO_NOTEMPTY,    // ENOTEMPTY
        40 => ERRNO_LOOP,        // ELOOP
        88 => ERRNO_NOTSOCK,     // ENOTSOCK
        95 => ERRNO_NOTSUP,      // EOPNOTSUPP
        107 => ERRNO_NOTCONN,    // ENOTCONN
        125 => ERRNO_INVAL,      // ECANCELED
        _ => ERRNO_IO,
    }
}

/// Translates a `sho.ring_enter` `GuestCqe` error into a WASI Preview 1 `errno`.
pub const fn cqe_to_wasi_errno(cqe: GuestCqe) -> u16 {
    if cqe.status >= 0 {
        return ERRNO_SUCCESS;
    }
    if cqe.aux != 0
        && matches!(
            cqe.status,
            RING_EIO
                | RING_EPERM
                | RING_EINVAL
                | RING_ELIMIT
                | RING_ENOENT
                | RING_ECLOSED
                | RING_ECANCELED
        )
    {
        return linux_errno_to_wasi(cqe.aux);
    }
    match cqe.status {
        RING_EPERM => ERRNO_NOTCAPABLE,
        RING_ECLOSED => ERRNO_BADF,
        RING_EFAULT => ERRNO_FAULT,
        RING_ELIMIT => ERRNO_MFILE,
        RING_EBUFFER_TOO_SMALL => ERRNO_INVAL,
        RING_EINVAL => ERRNO_INVAL,
        RING_ECANCELED => ERRNO_AGAIN,
        RING_ENOENT => ERRNO_NOENT,
        _ => ERRNO_IO,
    }
}

/// Converts a POSIX `st_mode` file type nibble (`mode & 0o170000`) to WASI `filetype`.
pub const fn mode_to_wasi_filetype(mode: u32) -> u8 {
    match mode & 0o170000 {
        0o010000 => FILETYPE_UNKNOWN, // FIFO/pipe (not a character device/TTY)
        0o020000 => FILETYPE_CHARACTER_DEVICE,
        0o040000 => FILETYPE_DIRECTORY,
        0o060000 => FILETYPE_BLOCK_DEVICE,
        0o100000 => FILETYPE_REGULAR_FILE,
        0o120000 => FILETYPE_SYMBOLIC_LINK,
        0o140000 => FILETYPE_SOCKET_STREAM,
        _ => FILETYPE_UNKNOWN,
    }
}

/// Converts a Linux `d_type` byte to WASI `filetype`.
pub const fn dtype_to_wasi_filetype(d_type: u8) -> u8 {
    match d_type {
        1 => FILETYPE_UNKNOWN,          // DT_FIFO
        2 => FILETYPE_CHARACTER_DEVICE, // DT_CHR
        4 => FILETYPE_DIRECTORY,        // DT_DIR
        6 => FILETYPE_BLOCK_DEVICE,     // DT_BLK
        8 => FILETYPE_REGULAR_FILE,     // DT_REG
        10 => FILETYPE_SYMBOLIC_LINK,   // DT_LNK
        12 => FILETYPE_SOCKET_STREAM,   // DT_SOCK
        _ => FILETYPE_UNKNOWN,
    }
}

/// Translates `shoken`'s 88-byte `OP_FS_STAT` record (`encode_statx_record`)
/// into WASI Preview 1's 64-byte `filestat`.
pub fn stat88_to_wasi_filestat(s: &[u8; 88]) -> [u8; 64] {
    let size = u64::from_le_bytes(s[0..8].try_into().unwrap());
    let ino = u64::from_le_bytes(s[8..16].try_into().unwrap());
    let dev = u64::from_le_bytes(s[16..24].try_into().unwrap());
    let nlink = u64::from(u32::from_le_bytes(s[24..28].try_into().unwrap()));
    let mode = u32::from_le_bytes(s[28..32].try_into().unwrap());
    let mtime_s = i64::from_le_bytes(s[52..60].try_into().unwrap()).max(0) as u64;
    let mtime_ns = u64::from(u32::from_le_bytes(s[60..64].try_into().unwrap()));
    let atime_s = i64::from_le_bytes(s[64..72].try_into().unwrap()).max(0) as u64;
    let atime_ns = u64::from(u32::from_le_bytes(s[72..76].try_into().unwrap()));
    let btime_s = i64::from_le_bytes(s[76..84].try_into().unwrap()).max(0) as u64;
    let btime_ns = u64::from(u32::from_le_bytes(s[84..88].try_into().unwrap()));

    let atim = atime_s
        .saturating_mul(1_000_000_000)
        .saturating_add(atime_ns);
    let mtim = mtime_s
        .saturating_mul(1_000_000_000)
        .saturating_add(mtime_ns);
    let ctim = btime_s
        .saturating_mul(1_000_000_000)
        .saturating_add(btime_ns);

    let mut out = [0u8; 64];
    out[0..8].copy_from_slice(&dev.to_le_bytes());
    out[8..16].copy_from_slice(&ino.to_le_bytes());
    out[16] = mode_to_wasi_filetype(mode);
    out[24..32].copy_from_slice(&nlink.to_le_bytes());
    out[32..40].copy_from_slice(&size.to_le_bytes());
    out[40..48].copy_from_slice(&atim.to_le_bytes());
    out[48..56].copy_from_slice(&mtim.to_le_bytes());
    out[56..64].copy_from_slice(&ctim.to_le_bytes());
    out
}
