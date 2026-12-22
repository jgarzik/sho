//! Synchronous ring filesystem, stdio, broker IPC, and POSIX path helpers for
//! the Node.js host layer.

use std::borrow::Cow;

use sho_abi::broker::SVC_REALPATH;

use crate::host::{
    FS_OPEN_READ, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES,
    OP_FS_OPENAT, OP_FS_READ, OP_FS_STAT, OP_FS_WRITE, OP_IO_CLOSE, RING_ECANCELED, RING_ECLOSED,
    RING_EFAULT, RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_OK,
    host_ipc_call, host_log, host_ring_submit_one,
};
use crate::node::state::{NodeState, node_state};
use crate::runtime::Runtime;

/// Decoded `statx` 88-byte record from `OP_FS_STAT`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StatRecord {
    pub size: u64,
    pub ino: u64,
    pub dev: u64,
    pub nlink: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub blksize: u32,
    pub blocks: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub atime_sec: i64,
    pub atime_nsec: u32,
    pub btime_sec: i64,
    pub btime_nsec: u32,
}

impl StatRecord {
    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < FS_STAT_RECORD_SIZE {
            return None;
        }
        Some(Self {
            size: u64::from_le_bytes(b[0..8].try_into().ok()?),
            ino: u64::from_le_bytes(b[8..16].try_into().ok()?),
            dev: u64::from_le_bytes(b[16..24].try_into().ok()?),
            nlink: u32::from_le_bytes(b[24..28].try_into().ok()?),
            mode: u32::from_le_bytes(b[28..32].try_into().ok()?),
            uid: u32::from_le_bytes(b[32..36].try_into().ok()?),
            gid: u32::from_le_bytes(b[36..40].try_into().ok()?),
            blksize: u32::from_le_bytes(b[40..44].try_into().ok()?),
            blocks: u64::from_le_bytes(b[44..52].try_into().ok()?),
            mtime_sec: i64::from_le_bytes(b[52..60].try_into().ok()?),
            mtime_nsec: u32::from_le_bytes(b[60..64].try_into().ok()?),
            atime_sec: i64::from_le_bytes(b[64..72].try_into().ok()?),
            atime_nsec: u32::from_le_bytes(b[72..76].try_into().ok()?),
            btime_sec: i64::from_le_bytes(b[76..84].try_into().ok()?),
            btime_nsec: u32::from_le_bytes(b[84..88].try_into().ok()?),
        })
    }

    pub fn is_file(&self) -> bool {
        (self.mode & 0o170000) == 0o100000
    }

    pub fn is_dir(&self) -> bool {
        (self.mode & 0o170000) == 0o040000
    }
}

/// RAII guard for a host ring capability descriptor (`fd`, socket, or process
/// handle) that automatically issues `OP_IO_CLOSE` on drop unless disarmed via
/// [`RingFd::into_raw`].
pub struct RingFd(u32);

impl RingFd {
    #[inline]
    pub const fn new(handle: u32) -> Self {
        Self(handle)
    }

    #[inline]
    pub const fn raw(&self) -> u32 {
        self.0
    }

    #[inline]
    pub fn into_raw(mut self) -> u32 {
        let h = self.0;
        self.0 = 0;
        h
    }
}

impl Drop for RingFd {
    fn drop(&mut self) {
        if self.0 != 0 {
            let h = self.0;
            self.0 = 0;
            let _ = host_ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: h,
                ..GuestSqe::default()
            });
        }
    }
}

impl NodeState {
    /// Invokes the `shojs` pure-Rust host service broker inline via
    /// `OP_IPC_CALL`, reusing thread-local request/response scratch buffers
    /// to avoid per-call heap allocations and `resp.remove(0)` memmoves.
    pub fn service_call_with<R>(
        &self,
        op: u16,
        fill_body: impl FnOnce(&mut Vec<u8>),
        parse_ok: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, String> {
        const MAX_RETAINED_SCRATCH: usize = 256 * 1024;
        thread_local! {
            static SVC_REQ_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static SVC_RESP_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let svc_call = self.boot().svc_call;
        if svc_call == 0 {
            return Err("host service channel unavailable".to_owned());
        }
        SVC_REQ_SCRATCH.with(|req_cell| {
            SVC_RESP_SCRATCH.with(|resp_cell| {
                let mut req = req_cell.borrow_mut();
                req.clear();
                req.extend_from_slice(&op.to_le_bytes());
                fill_body(&mut req);
                let mut resp = resp_cell.borrow_mut();
                let n = host_ipc_call(svc_call, &req, &mut resp);
                if req.capacity() > MAX_RETAINED_SCRATCH {
                    req.clear();
                    req.shrink_to(64 * 1024);
                }
                let out = if n <= 0 || (n as usize) > resp.len() {
                    Err(format!("service call failed (ring status {n})"))
                } else {
                    let slice = &resp[..n as usize];
                    if slice[0] == 0 {
                        Ok(parse_ok(&slice[1..]))
                    } else {
                        Err(String::from_utf8_lossy(&slice[1..]).into_owned())
                    }
                };
                if resp.len() > MAX_RETAINED_SCRATCH {
                    resp.truncate(64 * 1024);
                    resp.shrink_to(64 * 1024);
                }
                out
            })
        })
    }

    /// Calls the `shojs` pure-Rust host service broker over `OP_IPC_CALL`.
    pub fn service_call(&self, op: u16, body: &[u8]) -> Result<Vec<u8>, String> {
        self.service_call_with(
            op,
            |buf| buf.extend_from_slice(body),
            |ok_payload| ok_payload.to_vec(),
        )
    }

    /// Resolves a POSIX path (relative to `cwd` or absolute) against the
    /// longest matching preopened directory capability, returning `(dir_handle, rel_path)`.
    /// Returns `Err(libc::EPERM = 1)` if no granted directory covers the path.
    pub fn resolve_dir_cap(&self, raw_path: &str) -> Result<(u32, String), i32> {
        let cwd = self.cwd();
        let abs_cow: Cow<'_, str> = if raw_path.starts_with('/') {
            normalize_posix_path_cow(raw_path)
        } else if cwd == "/" {
            Cow::Owned(normalize_posix_path(&format!("/{raw_path}")))
        } else {
            Cow::Owned(normalize_posix_path(&format!("{cwd}/{raw_path}")))
        };
        let abs = abs_cow.as_ref();
        for (handle, mount) in &self.boot().dirs {
            if mount == "/" {
                let rel = abs.trim_start_matches('/');
                return Ok((
                    *handle,
                    if rel.is_empty() {
                        ".".to_owned()
                    } else {
                        rel.to_owned()
                    },
                ));
            }
            if abs == mount.as_str() {
                return Ok((*handle, ".".to_owned()));
            }
            if let Some(rest) = abs.strip_prefix(mount.as_str())
                && let Some(sub) = rest.strip_prefix('/')
            {
                return Ok((
                    *handle,
                    if sub.is_empty() {
                        ".".to_owned()
                    } else {
                        sub.to_owned()
                    },
                ));
            }
        }
        Err(1) // EPERM
    }

    /// Synchronously reads an entire file via `OP_FS_OPENAT` + `OP_FS_READ` + `OP_IO_CLOSE`.
    pub fn fs_read_file_sync(&self, path: &str) -> Result<Vec<u8>, i32> {
        let (dir_h, rel) = self.resolve_dir_cap(path)?;
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_OPENAT,
            flags: FS_OPEN_READ,
            handle: dir_h,
            ptr: rel.as_ptr() as u32,
            len: rel.len() as u32,
            arg: 0,
            user_data: 0,
        });
        if cqe.status != RING_OK {
            return Err(cqe_to_errno(cqe));
        }
        let fd = RingFd::new(cqe.aux);
        // Read directly into `out` (zero intermediate copy for small files <= 16 KiB).
        let mut out = vec![0u8; 16 * 1024];
        let mut off = 0usize;
        loop {
            if off == out.len() {
                let grow = (out.len()).clamp(64 * 1024, MAX_IO_CHUNK_BYTES);
                out.resize(off + grow, 0);
            }
            let cap = (out.len() - off).min(MAX_IO_CHUNK_BYTES);
            let rcqe = host_ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                flags: 0,
                handle: fd.raw(),
                ptr: out[off..].as_mut_ptr() as u32,
                len: cap as u32,
                arg: off as u64,
                user_data: 0,
            });
            if rcqe.status < 0 {
                return Err(cqe_to_errno(rcqe));
            }
            let n = rcqe.status as usize;
            if n == 0 {
                break;
            }
            off += n;
        }
        out.truncate(off);
        Ok(out)
    }

    /// Synchronously stats a path via `OP_FS_STAT`.
    pub fn fs_stat_sync(&self, path: &str, nofollow: bool) -> Result<StatRecord, i32> {
        let (dir_h, rel) = self.resolve_dir_cap(path)?;
        let mut out = [0u8; FS_STAT_RECORD_SIZE];
        let mut desc = [0u8; 16];
        let is_dot = rel == ".";
        if is_dot {
            desc[0..4].copy_from_slice(&0u32.to_le_bytes());
            desc[4..8].copy_from_slice(&0u32.to_le_bytes());
        } else {
            desc[0..4].copy_from_slice(&(rel.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(rel.len() as u32).to_le_bytes());
        }
        desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(FS_STAT_RECORD_SIZE as u32).to_le_bytes());
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_STAT,
            flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
            handle: dir_h,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: 0,
            user_data: 0,
        });
        if cqe.status != RING_OK {
            return Err(cqe_to_errno(cqe));
        }
        StatRecord::from_le_bytes(&out).ok_or(5) // EIO
    }

    /// Writes bytes directly to stdout/stderr capability handle (falls back to `OP_LOG`).
    pub fn write_stdio(&self, is_stderr: bool, data: &[u8]) {
        let (_, stdout_handle, stderr_handle) = self.stdio_handles();
        let handle = if is_stderr {
            stderr_handle
        } else {
            stdout_handle
        };
        if handle == 0 {
            if let Ok(s) = std::str::from_utf8(data) {
                host_log(s.trim_end_matches('\n'));
            }
            return;
        }
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(MAX_IO_CHUNK_BYTES);
            let cqe = host_ring_submit_one(GuestSqe {
                opcode: OP_FS_WRITE,
                flags: 0,
                handle,
                ptr: data[off..].as_ptr() as u32,
                len: chunk as u32,
                arg: u64::MAX, // append / stream fd (current offset)
                user_data: 0,
            });
            if cqe.status <= 0 {
                break;
            }
            off += cqe.status as usize;
        }
    }
}

/// Returns `true` if `path` is already a canonical normalized absolute POSIX path
/// (starts with `/`, no `//`, no `.` or `..` segments, no trailing `/` unless `"/"`).
#[inline]
fn is_clean_abs_posix_path(path: &str) -> bool {
    let b = path.as_bytes();
    if b.is_empty() || b[0] != b'/' {
        return false;
    }
    if b.len() == 1 {
        return true;
    }
    if b[b.len() - 1] == b'/' {
        return false;
    }
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' {
            let next = i + 1;
            if next < b.len() {
                if b[next] == b'/' {
                    return false;
                }
                if b[next] == b'.' {
                    if next + 1 == b.len() || b[next + 1] == b'/' {
                        return false;
                    }
                    if b[next + 1] == b'.' && (next + 2 == b.len() || b[next + 2] == b'/') {
                        return false;
                    }
                }
            }
        }
        i += 1;
    }
    true
}

/// Zero-allocation fast path for `normalize_posix_path` on already-clean absolute paths.
pub fn normalize_posix_path_cow(path: &str) -> Cow<'_, str> {
    if is_clean_abs_posix_path(path) {
        Cow::Borrowed(path)
    } else {
        Cow::Owned(normalize_posix_path(path))
    }
}

/// Normalizes a POSIX path lexically (collapsing `//`, `.`, and `..`).
pub fn normalize_posix_path(path: &str) -> String {
    if is_clean_abs_posix_path(path) {
        return path.to_owned();
    }
    let is_abs = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if !parts.is_empty() && *parts.last().unwrap() != ".." {
                    parts.pop();
                } else if !is_abs {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if is_abs {
        format!("/{}", parts.join("/"))
    } else if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

/// Maps a `GuestCqe` failure status into a positive Linux `errno`.
pub fn cqe_to_errno(cqe: GuestCqe) -> i32 {
    if cqe.aux > 0
        && matches!(
            cqe.status,
            RING_EIO | RING_EPERM | RING_ECLOSED | RING_EINVAL | RING_ECANCELED | RING_ENOENT
        )
    {
        return cqe.aux as i32;
    }
    match cqe.status {
        RING_EPERM => 1,       // EPERM
        RING_ECLOSED => 9,     // EBADF
        RING_EFAULT => 14,     // EFAULT
        RING_ELIMIT => 24,     // EMFILE
        RING_EINVAL => 22,     // EINVAL
        RING_ECANCELED => 125, // ECANCELED
        RING_ENOENT => 2,      // ENOENT
        _ => 5,                // EIO
    }
}

/// Strips a leading Unix shebang (`#!...`) line from a JS script or module.
pub fn strip_shebang(src: &str) -> &str {
    if src.starts_with("#!") {
        match src.find('\n') {
            Some(pos) => &src[pos..],
            None => "",
        }
    } else {
        src
    }
}

/// Resolves symlinks for `abs_path` via the host broker's `SVC_REALPATH`
/// (confined to allowed read roots). Returns `None` if unavailable or denied.
pub fn realpath_via_service(rt: &Runtime, abs_path: &str) -> Option<String> {
    let node = node_state(rt)?;
    let bytes = node.service_call(SVC_REALPATH, abs_path.as_bytes()).ok()?;
    String::from_utf8(bytes).ok()
}
