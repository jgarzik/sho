//! Pure-Rust Linux 6.6+ OS I/O primitives (`openat2`, `pidfd`, path confinement)
//! built strictly over `libc`.

use std::ffi::{CStr, CString};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::ipc::NetPolicy;

/// Linux x86-64 `openat2(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_OPENAT2: libc::c_long = 437;
/// Linux x86-64 `pidfd_send_signal(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_PIDFD_SEND_SIGNAL: libc::c_long = 424;
/// Linux x86-64 `pidfd_open(2)` syscall number (`asm/unistd_64.h`).
const SYS_PIDFD_OPEN: libc::c_long = 434;
/// Linux x86-64 `getdents64(2)` syscall number (`asm/unistd_64.h`).
const SYS_GETDENTS64: libc::c_long = 217;

/// `open_how.resolve`: block `..`, absolute paths, and symlink escapes outside `dirfd`.
pub(crate) const RESOLVE_BENEATH: u64 = 0x08;
/// `open_how.resolve`: treat `dirfd` as root for absolute symlinks (used strictly
/// when `dirfd` is the host root `/`).
pub(crate) const RESOLVE_IN_ROOT: u64 = 0x10;
/// `open_how.resolve`: block traversal through `/proc`-style magic links.
pub(crate) const RESOLVE_NO_MAGICLINKS: u64 = 0x02;

/// Returns the current thread's OS `errno` (falling back to `EIO`).
#[inline]
pub(crate) fn last_errno() -> i32 {
    io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

/// Returns `true` when `dir_fd` refers to the host root `/` (matching device
/// and inode of `/`). Computed once on directory capability insertion so
/// `OP_FS_*` avoids a per-op `libc::fstat` syscall.
pub(crate) fn is_host_root_fd(dir_fd: RawFd) -> bool {
    static ROOT_ID: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let &(root_dev, root_ino) = ROOT_ID.get_or_init(|| {
        // SAFETY: `libc::stat` is a plain C POD struct valid when zero-initialized.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: Valid NUL-terminated path and writable `stat` buffer.
        if unsafe { libc::stat(c"/".as_ptr(), &raw mut st) } == 0 {
            (st.st_dev, st.st_ino)
        } else {
            (u64::MAX, u64::MAX)
        }
    });
    // SAFETY: `libc::stat` is a plain C POD struct valid when zero-initialized.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is a live directory descriptor.
    unsafe {
        libc::fstat(dir_fd, &raw mut st) == 0 && st.st_dev == root_dev && st.st_ino == root_ino
    }
}

/// Returns `RESOLVE_IN_ROOT` when `is_host_root` is true (allowing absolute
/// symlinks beneath `/` while staying strictly rooted at `/`), and
/// `RESOLVE_BENEATH` for all subdirectory capabilities so absolute symlinks
/// inside a jail cannot escape confinement.
#[inline]
pub(crate) fn dir_resolve_flag_for(is_host_root: bool) -> u64 {
    if is_host_root {
        RESOLVE_IN_ROOT
    } else {
        RESOLVE_BENEATH
    }
}

/// Maximum UTF-8 path byte length accepted on `OP_FS_*` descriptors.
pub(crate) const MAX_FS_PATH_BYTES: usize = 4096;
/// Maximum byte length of a `SockAddrWire` payload (`4 + 107` for `AF_UNIX`).
pub(crate) const MAX_SOCKADDR_WIRE_BYTES: usize = 111;
/// Compact little-endian `OP_FS_STAT` output record size in bytes.
pub(crate) const FS_STAT_RECORD_BYTES: usize = 88;

/// Linux `struct open_how` (exact 24-byte ABI layout from `linux/openat2.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenHow {
    pub flags: u64,
    pub mode: u64,
    pub resolve: u64,
}

const _: () = assert!(std::mem::size_of::<OpenHow>() == 24);

/// Opens an existing host directory with `O_RDONLY | O_DIRECTORY | O_CLOEXEC`
/// via `openat2(2)` to serve as a capability-scoped root handle in [`crate::CapTable`].
pub(crate) fn open_dir_fd(path: &Path) -> io::Result<OwnedFd> {
    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::from_raw_os_error(libc::EINVAL))?;
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: 0,
    };
    openat2_raw(libc::AT_FDCWD, &cpath, &how).map_err(io::Error::from_raw_os_error)
}

/// Opens an existing subdirectory strictly beneath `dir_fd` using Linux
/// `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`.
pub(crate) fn open_subdir_beneath(dir_fd: RawFd, rel_path: &Path) -> Result<OwnedFd, i32> {
    let cpath = CString::new(rel_path.as_os_str().as_bytes()).map_err(|_| libc::EINVAL)?;
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
    };
    openat2_raw(dir_fd, &cpath, &how)
}

/// Duplicates a host file descriptor with `F_DUPFD_CLOEXEC` so the capability
/// table owns an independent close-on-exec descriptor.
pub(crate) fn dup_cloexec(fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` returns a new valid fd or -1.
    let new_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if new_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `new_fd` is a freshly duplicated file descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(new_fd) })
}

/// Sends `sig` to the process referenced by Linux `pidfd` via `pidfd_send_signal(2)`.
pub(crate) fn pidfd_send_signal(pidfd: RawFd, sig: i32) -> Result<(), i32> {
    // SAFETY: Valid syscall with null `siginfo_t` and flags == 0.
    let ret = unsafe {
        libc::syscall(
            SYS_PIDFD_SEND_SIGNAL,
            pidfd as libc::c_int,
            sig as libc::c_int,
            std::ptr::null::<libc::siginfo_t>(),
            0 as libc::c_uint,
        )
    };
    if ret < 0 {
        Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO))
    } else {
        Ok(())
    }
}

fn decode_waitid_status(info: &libc::siginfo_t) -> i32 {
    // SAFETY: `si_status` and `si_code` are populated when `si_pid != 0`.
    let status = unsafe { info.si_status() };
    match info.si_code {
        libc::CLD_EXITED => (status & 0xff) << 8,
        libc::CLD_KILLED => status & 0x7f,
        libc::CLD_DUMPED => (status & 0x7f) | 0x80,
        _ => status,
    }
}

/// Reaps a `pidfd` child without blocking (returns `Ok(Some(wait_status))` if
/// exited, `Ok(None)` if still running).
pub(crate) fn reap_pidfd_nonblocking(pidfd: RawFd) -> Result<Option<i32>, i32> {
    // `P_PIDFD = 3` on Linux (`linux/wait.h`).
    const P_PIDFD: libc::idtype_t = 3;
    // SAFETY: `siginfo_t` is POD and zero-initialized before `waitid`.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: Valid `waitid(P_PIDFD, pidfd, &mut info, WEXITED | WNOHANG)`.
    let ret = unsafe {
        libc::waitid(
            P_PIDFD,
            pidfd as libc::id_t,
            &raw mut info,
            libc::WEXITED | libc::WNOHANG,
        )
    };
    if ret < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    // SAFETY: `si_pid` is valid on Linux `siginfo_t` after `waitid`; 0 means WNOHANG still running.
    let si_pid = unsafe { info.si_pid() };
    if si_pid == 0 {
        return Ok(None);
    }
    Ok(Some(decode_waitid_status(&info)))
}

/// Kills and synchronously reaps an unreaped `pidfd` child so no zombie can leak
/// and child-process quotas cannot be bypassed by closing handles early.
pub(crate) fn kill_and_reap_pidfd(pidfd: RawFd) {
    const P_PIDFD: libc::idtype_t = 3;
    let _ = pidfd_send_signal(pidfd, libc::SIGKILL);
    loop {
        // SAFETY: `siginfo_t` is POD and zero-initialized before `waitid`.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: Blocking `waitid(P_PIDFD, pidfd, &mut info, WEXITED)` after SIGKILL.
        let ret =
            unsafe { libc::waitid(P_PIDFD, pidfd as libc::id_t, &raw mut info, libc::WEXITED) };
        if ret == 0 {
            return;
        }
        let err = io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err == libc::EINTR {
            continue;
        }
        return;
    }
}

/// Executes `openat2(2)` with `how` and returns the fresh `OwnedFd` or positive Linux errno.
pub(crate) fn openat2_raw(dir_fd: RawFd, path: &CStr, how: &OpenHow) -> Result<OwnedFd, i32> {
    retry_open(how, || {
        // SAFETY: `path` is NUL-terminated and `how` has exact `struct open_how` layout.
        let fd = unsafe {
            libc::syscall(
                SYS_OPENAT2,
                dir_fd as libc::c_int,
                path.as_ptr(),
                (how as *const OpenHow).cast::<libc::c_void>(),
                std::mem::size_of::<OpenHow>(),
            )
        };
        if fd < 0 {
            return Err(last_errno());
        }
        // SAFETY: `openat2` returned a valid owned file descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
    })
}

fn retry_open<T>(how: &OpenHow, mut open: impl FnMut() -> Result<T, i32>) -> Result<T, i32> {
    // A concurrent rename can prevent Linux from verifying confinement.
    // Retry with identical resolution flags, never relax the boundary.
    let scoped = how.resolve & (RESOLVE_BENEATH | RESOLVE_IN_ROOT) != 0;
    let blocking = how.flags & libc::O_NONBLOCK as u64 == 0;
    let mut retries = if scoped && blocking { 3 } else { 0 };
    loop {
        match open() {
            Err(libc::EINTR) => continue,
            Err(libc::EAGAIN) if retries > 0 => retries -= 1,
            result => return result,
        }
    }
}

/// Classification of an open file descriptor from `fstat(2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FdKind {
    Regular,
    Fifo,
    Other,
}

/// Classifies `fd` via `fstat(2)` (`S_IFREG`, `S_IFIFO`, or other).
#[inline]
pub(crate) fn fd_kind(fd: RawFd) -> FdKind {
    // SAFETY: `libc::stat` is a plain C struct valid when zero-initialized before `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `st` is valid writable storage for `fstat`.
    if unsafe { libc::fstat(fd, &raw mut st) } != 0 {
        return FdKind::Other;
    }
    match st.st_mode & libc::S_IFMT {
        libc::S_IFREG => FdKind::Regular,
        libc::S_IFIFO => FdKind::Fifo,
        _ => FdKind::Other,
    }
}

/// Returns `true` iff `fd` refers to a regular file (`S_ISREG`).
#[inline]
pub(crate) fn fd_is_regular_file(fd: RawFd) -> bool {
    fd_kind(fd) == FdKind::Regular
}

/// Clears `O_NONBLOCK` from an open descriptor's status flags.
pub(crate) fn clear_nonblock(fd: RawFd) {
    // SAFETY: `fcntl(F_GETFL/F_SETFL)` on a valid open descriptor.
    unsafe {
        let fl = libc::fcntl(fd, libc::F_GETFL);
        if fl >= 0 && (fl & libc::O_NONBLOCK) != 0 {
            let _ = libc::fcntl(fd, libc::F_SETFL, fl & !libc::O_NONBLOCK);
        }
    }
}

/// Executes Linux `statx(2)` directly into a stack `libc::statx` struct.
pub(crate) fn statx_raw(
    dir_fd: RawFd,
    path: &CStr,
    flags: libc::c_int,
) -> Result<libc::statx, i32> {
    // SAFETY: `libc::statx` is POD and zero-initialized before kernel fill.
    let mut stx: libc::statx = unsafe { std::mem::zeroed() };
    // SAFETY: Valid `dir_fd`, NUL-terminated `path`, and writable `stx` pointer.
    let rc = unsafe {
        libc::statx(
            dir_fd,
            path.as_ptr(),
            flags,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            &raw mut stx,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO))
    } else {
        Ok(stx)
    }
}

/// Validates a relative guest path (no NUL, non-empty, `<= MAX_FS_PATH_BYTES`,
/// no leading `/`) and returns a `CString`.
pub(crate) fn validate_guest_rel_path(path: &[u8]) -> Result<CString, i32> {
    if path.is_empty() || path.len() > MAX_FS_PATH_BYTES {
        return Err(libc::EINVAL);
    }
    if path[0] == b'/' {
        return Err(libc::EXDEV);
    }
    CString::new(path).map_err(|_| libc::EINVAL)
}

/// Error returned by blocking read helpers (`read_dir_entries`, `resolve_dns_blocking`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockingReadError {
    /// Positive POSIX errno (`libc::EINVAL`, `libc::ENOENT`, ...).
    Errno(i32),
    /// First record alone exceeded `max_bytes`; carries the minimum required byte count.
    BufferTooSmall(usize),
}

/// Resolves the parent directory of `rel_path` strictly beneath `dir_fd` via
/// Linux `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | O_PATH | O_DIRECTORY)`
/// (or `RESOLVE_IN_ROOT` when `is_host_root` is true), returning
/// `(optional_parent_fd, leaf_basename)`.
///
/// Guarantees that symlinks, `..`, or absolute prefixes cannot escape `dir_fd`
/// even for syscalls (`mkdirat`, `unlinkat`, `renameat`, `statx`) that lack a
/// native `RESOLVE_BENEATH` flag.
pub(crate) fn resolve_parent_beneath(
    dir_fd: RawFd,
    is_host_root: bool,
    rel_path: &[u8],
) -> Result<(Option<OwnedFd>, CString), i32> {
    let mut end = rel_path.len();
    while end > 0 && rel_path[end - 1] == b'/' {
        end -= 1;
    }
    let trimmed = &rel_path[..end];
    if trimmed.is_empty() || trimmed.len() > MAX_FS_PATH_BYTES {
        return Err(libc::EINVAL);
    }
    if trimmed[0] == b'/' {
        return Err(libc::EXDEV);
    }
    if trimmed.contains(&0) {
        return Err(libc::EINVAL);
    }
    let (parent_bytes, leaf_bytes) = match trimmed.iter().rposition(|&b| b == b'/') {
        Some(pos) => (&trimmed[..pos], &trimmed[pos + 1..]),
        None => (&[][..], trimmed),
    };
    if leaf_bytes.is_empty() || leaf_bytes == b"." || leaf_bytes == b".." {
        return Err(libc::EXDEV);
    }
    let leaf = CString::new(leaf_bytes).map_err(|_| libc::EINVAL)?;
    if parent_bytes.is_empty() {
        return Ok((None, leaf));
    }
    let parent_c = CString::new(parent_bytes).map_err(|_| libc::EINVAL)?;
    let how = OpenHow {
        flags: (libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: dir_resolve_flag_for(is_host_root) | RESOLVE_NO_MAGICLINKS,
    };
    let parent_fd = openat2_raw(dir_fd, &parent_c, &how)?;
    Ok((Some(parent_fd), leaf))
}

/// Encodes a Linux `libc::statx` into `shoken`'s fixed 88-byte little-endian record:
/// `size(u64), ino(u64), dev(u64), nlink(u32), mode(u32), uid(u32), gid(u32),
/// blksize(u32), blocks(u64), mtime_sec(i64), mtime_nsec(u32),
/// atime_sec(i64), atime_nsec(u32), btime_sec(i64), btime_nsec(u32)`.
pub(crate) fn encode_statx_record(stx: &libc::statx) -> [u8; FS_STAT_RECORD_BYTES] {
    let mut out = [0u8; FS_STAT_RECORD_BYTES];
    let dev = ((u64::from(stx.stx_dev_major)) << 32) | u64::from(stx.stx_dev_minor);
    out[0..8].copy_from_slice(&stx.stx_size.to_le_bytes());
    out[8..16].copy_from_slice(&stx.stx_ino.to_le_bytes());
    out[16..24].copy_from_slice(&dev.to_le_bytes());
    out[24..28].copy_from_slice(&stx.stx_nlink.to_le_bytes());
    out[28..32].copy_from_slice(&u32::from(stx.stx_mode).to_le_bytes());
    out[32..36].copy_from_slice(&stx.stx_uid.to_le_bytes());
    out[36..40].copy_from_slice(&stx.stx_gid.to_le_bytes());
    out[40..44].copy_from_slice(&stx.stx_blksize.to_le_bytes());
    out[44..52].copy_from_slice(&stx.stx_blocks.to_le_bytes());
    out[52..60].copy_from_slice(&stx.stx_mtime.tv_sec.to_le_bytes());
    out[60..64].copy_from_slice(&stx.stx_mtime.tv_nsec.to_le_bytes());
    out[64..72].copy_from_slice(&stx.stx_atime.tv_sec.to_le_bytes());
    out[72..76].copy_from_slice(&stx.stx_atime.tv_nsec.to_le_bytes());
    out[76..84].copy_from_slice(&stx.stx_btime.tv_sec.to_le_bytes());
    out[84..88].copy_from_slice(&stx.stx_btime.tv_nsec.to_le_bytes());
    out
}

/// Reads directory entries from `dir_fd` using Linux `getdents64(2)` (skipping `.`
/// and `..`), resuming at kernel `d_off` cookie `cookie` (`0` = start of directory),
/// and encodes them as compact little-endian records
/// `[u8 d_type, u8 pad, u16 name_len, u64 ino, u64 next_cookie, name_bytes...]`
/// (20-byte header + name) up to `max_bytes`.
pub(crate) fn read_dir_entries(
    dir_fd: RawFd,
    cookie: u64,
    max_bytes: usize,
) -> Result<(Vec<u8>, u32), BlockingReadError> {
    // Open an independent directory descriptor via `openat2(dir_fd, ".", O_RDONLY|O_DIRECTORY)`
    // so concurrent `readdir` calls never clobber a shared dirfd offset.
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
    };
    let iter_fd = openat2_raw(dir_fd, c".", &how).map_err(BlockingReadError::Errno)?;
    if cookie != 0 {
        // Seek directly to the kernel `d_off` cookie returned by the previous batch so
        // concurrent inserts/unlinks between pages never shift or skip remaining entries.
        // SAFETY: Valid directory fd returned by `openat2_raw`.
        let rc = unsafe { libc::lseek(iter_fd.as_raw_fd(), cookie as libc::off_t, libc::SEEK_SET) };
        if rc < 0 {
            return Err(BlockingReadError::Errno(
                io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EINVAL),
            ));
        }
    }
    let mut raw_buf = [0u8; 8192];
    let mut out = Vec::with_capacity(max_bytes.min(4096));
    let mut count: u32 = 0;

    loop {
        // SAFETY: Valid `getdents64(2)` call into `raw_buf`.
        let n = unsafe {
            libc::syscall(
                SYS_GETDENTS64,
                iter_fd.as_raw_fd() as libc::c_uint,
                raw_buf.as_mut_ptr().cast::<libc::c_void>(),
                raw_buf.len() as libc::c_uint,
            )
        };
        if n < 0 {
            return Err(BlockingReadError::Errno(
                io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO),
            ));
        }
        if n == 0 {
            break;
        }
        let n = n as usize;
        let mut pos = 0usize;
        while pos + 19 <= n {
            let d_ino = u64::from_ne_bytes(raw_buf[pos..pos + 8].try_into().unwrap());
            let d_off = u64::from_ne_bytes(raw_buf[pos + 8..pos + 16].try_into().unwrap());
            let d_reclen =
                u16::from_ne_bytes(raw_buf[pos + 16..pos + 18].try_into().unwrap()) as usize;
            let d_type = raw_buf[pos + 18];
            if d_reclen < 19 || pos + d_reclen > n {
                break;
            }
            let name_area = &raw_buf[pos + 19..pos + d_reclen];
            let name_len = name_area
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_area.len());
            let name = &name_area[..name_len];
            pos += d_reclen;
            if name == b"." || name == b".." {
                continue;
            }
            let rec_len = 20usize.saturating_add(name.len());
            if name.len() > u16::MAX as usize {
                continue;
            }
            if out.len().saturating_add(rec_len) > max_bytes {
                if count == 0 {
                    return Err(BlockingReadError::BufferTooSmall(rec_len));
                }
                return Ok((out, count));
            }
            out.push(d_type);
            out.push(0u8);
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&d_ino.to_le_bytes());
            out.extend_from_slice(&d_off.to_le_bytes());
            out.extend_from_slice(name);
            count = count.saturating_add(1);
        }
    }
    Ok((out, count))
}

/// Resolves a Unix socket `path` strictly beneath an openable `prefix` directory
/// via Linux `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`, rejects symlink
/// leaves via `fstatat(AT_SYMLINK_NOFOLLOW)`, and constructs a race-free
/// `sockaddr_storage` targeting `/proc/self/fd/<parent_fd>/<leaf>` pinned by the
/// returned parent directory `OwnedFd`.
pub(crate) fn resolve_unix_path_beneath(
    prefix: &Path,
    path: &Path,
) -> Result<(OwnedFd, libc::sockaddr_storage, libc::socklen_t), i32> {
    let rel = path.strip_prefix(prefix).map_err(|_| libc::EACCES)?;
    if rel.as_os_str().is_empty() {
        return Err(libc::EINVAL);
    }
    let prefix_fd = open_dir_fd(prefix).map_err(|e| e.raw_os_error().unwrap_or(libc::EACCES))?;
    let rel_bytes = std::os::unix::ffi::OsStrExt::as_bytes(rel.as_os_str());
    let (parent_opt, leaf) = resolve_parent_beneath(
        prefix_fd.as_raw_fd(),
        is_host_root_fd(prefix_fd.as_raw_fd()),
        rel_bytes,
    )?;
    let parent_fd = parent_opt.unwrap_or(prefix_fd);

    // Reject a symlink leaf so `bind`/`connect` can never follow a symlink outside `prefix`.
    // SAFETY: `libc::stat` is a plain C POD struct valid when zero-initialized.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `parent_fd`, `leaf` (NUL-terminated `CString`), and `st` are valid for `fstatat`.
    let rc = unsafe {
        libc::fstatat(
            parent_fd.as_raw_fd(),
            leaf.as_ptr(),
            &raw mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc == 0 {
        if (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
            return Err(libc::ELOOP);
        }
    } else {
        let errno = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if errno != libc::ENOENT {
            return Err(errno);
        }
    }

    // Build `/proc/self/fd/<parent_fd>/<leaf>` so `bind`/`connect` resolve inside the
    // exact pinned directory inode without path-re-resolution TOCTOU races.
    let fd_prefix = format!("/proc/self/fd/{}/", parent_fd.as_raw_fd());
    let leaf_bytes = leaf.as_bytes();
    let total_len = fd_prefix.len().saturating_add(leaf_bytes.len());
    if total_len > 107 {
        return Err(libc::ENAMETOOLONG);
    }
    // SAFETY: `sockaddr_storage` and `sockaddr_un` are POD.
    let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    // SAFETY: `libc::sockaddr_un` is a plain C struct valid when zero-initialized.
    let mut sa: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    sa.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (i, &b) in fd_prefix
        .as_bytes()
        .iter()
        .chain(leaf_bytes.iter())
        .enumerate()
    {
        sa.sun_path[i] = b as libc::c_char;
    }
    let len =
        (std::mem::offset_of!(libc::sockaddr_un, sun_path) + total_len + 1) as libc::socklen_t;
    // SAFETY: `sockaddr_un` fits inside `sockaddr_storage`.
    unsafe {
        (&raw mut storage).cast::<libc::sockaddr_un>().write(sa);
    }
    Ok((parent_fd, storage, len))
}

/// Decoded OS socket address with policy metadata.
pub(crate) struct DecodedSockAddr {
    pub storage: libc::sockaddr_storage,
    pub len: libc::socklen_t,
    pub target: SockTarget,
}

pub(crate) enum SockTarget {
    Ip(IpAddr, u16),
    Unix(PathBuf),
}

impl DecodedSockAddr {
    /// Checks outbound connect/sendto policy; for prefix-confined Unix sockets, rewrites
    /// `self.storage`/`self.len` to `/proc/self/fd/<parent_fd>/<leaf>` and returns the
    /// pinned parent `OwnedFd` to hold across the syscall.
    pub fn check_connect(
        &mut self,
        policy: &NetPolicy,
        is_tcp: bool,
    ) -> Result<Option<OwnedFd>, i32> {
        match &self.target {
            SockTarget::Ip(ip, port) => {
                if policy.allows_ip_connect(is_tcp, *ip, *port) {
                    Ok(None)
                } else {
                    Err(libc::EPERM)
                }
            }
            SockTarget::Unix(path) => match policy.resolve_unix_path(path)? {
                Some((parent_fd, storage, len)) => {
                    self.storage = storage;
                    self.len = len;
                    Ok(Some(parent_fd))
                }
                None => Ok(None),
            },
        }
    }

    /// Checks bind policy; for prefix-confined Unix sockets, rewrites `self.storage`/`self.len`
    /// to `/proc/self/fd/<parent_fd>/<leaf>` and returns the pinned parent `OwnedFd`.
    pub fn check_bind(&mut self, policy: &NetPolicy, is_tcp: bool) -> Result<Option<OwnedFd>, i32> {
        match &self.target {
            SockTarget::Ip(ip, port) => {
                if policy.allows_ip_bind(is_tcp, *ip, *port) {
                    Ok(None)
                } else {
                    Err(libc::EPERM)
                }
            }
            SockTarget::Unix(path) => match policy.resolve_unix_path(path)? {
                Some((parent_fd, storage, len)) => {
                    self.storage = storage;
                    self.len = len;
                    Ok(Some(parent_fd))
                }
                None => Ok(None),
            },
        }
    }
}

/// Decodes `shoken`'s compact little-endian `SockAddrWire`:
/// - `family = 1` (IPv4): `[1, 0, port_u16_le, ip0, ip1, ip2, ip3]` (8 bytes)
/// - `family = 2` (IPv6): `[2, 0, port_u16_le, ip[16], (optional flowinfo_u32_le, scope_id_u32_le)]` (20 or 28 bytes)
/// - `family = 3` (Unix): `[3, 0, path_len_u16_le, path_bytes...]` (4 + `path_len`, `1..=107` bytes, no NUL)
pub(crate) fn decode_sockaddr_wire(bytes: &[u8]) -> Result<DecodedSockAddr, i32> {
    if bytes.len() < 4 {
        return Err(libc::EINVAL);
    }
    // SAFETY: `sockaddr_storage` is POD.
    let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    match bytes[0] {
        1 => {
            if bytes.len() != 8 {
                return Err(libc::EINVAL);
            }
            let port = u16::from_le_bytes([bytes[2], bytes[3]]);
            let octets = [bytes[4], bytes[5], bytes[6], bytes[7]];
            let sa = libc::sockaddr_in {
                sin_family: libc::AF_INET as libc::sa_family_t,
                sin_port: port.to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(octets),
                },
                sin_zero: [0; 8],
            };
            // SAFETY: `sockaddr_in` fits inside `sockaddr_storage`.
            unsafe {
                (&raw mut storage).cast::<libc::sockaddr_in>().write(sa);
            }
            Ok(DecodedSockAddr {
                storage,
                len: std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                target: SockTarget::Ip(IpAddr::V4(Ipv4Addr::from(octets)), port),
            })
        }
        2 => {
            if bytes.len() != 20 && bytes.len() != 28 {
                return Err(libc::EINVAL);
            }
            let port = u16::from_le_bytes([bytes[2], bytes[3]]);
            let ip_bytes: [u8; 16] = bytes[4..20].try_into().unwrap();
            let (flowinfo, scope_id) = if bytes.len() == 28 {
                (
                    u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
                    u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
                )
            } else {
                (0, 0)
            };
            let sa = libc::sockaddr_in6 {
                sin6_family: libc::AF_INET6 as libc::sa_family_t,
                sin6_port: port.to_be(),
                sin6_flowinfo: flowinfo.to_be(),
                sin6_addr: libc::in6_addr { s6_addr: ip_bytes },
                sin6_scope_id: scope_id,
            };
            // SAFETY: `sockaddr_in6` fits inside `sockaddr_storage`.
            unsafe {
                (&raw mut storage).cast::<libc::sockaddr_in6>().write(sa);
            }
            Ok(DecodedSockAddr {
                storage,
                len: std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
                target: SockTarget::Ip(IpAddr::V6(Ipv6Addr::from(ip_bytes)), port),
            })
        }
        3 => {
            let path_len = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
            if path_len == 0 || path_len > 107 || bytes.len() != 4 + path_len {
                return Err(libc::EINVAL);
            }
            let path_bytes = &bytes[4..4 + path_len];
            if path_bytes.contains(&0) {
                return Err(libc::EINVAL);
            }
            let path_str = std::str::from_utf8(path_bytes).map_err(|_| libc::EINVAL)?;
            // SAFETY: `sockaddr_un` is POD.
            let mut sa: libc::sockaddr_un = unsafe { std::mem::zeroed() };
            sa.sun_family = libc::AF_UNIX as libc::sa_family_t;
            for (i, &b) in path_bytes.iter().enumerate() {
                sa.sun_path[i] = b as libc::c_char;
            }
            let len = (std::mem::offset_of!(libc::sockaddr_un, sun_path) + path_len + 1)
                as libc::socklen_t;
            // SAFETY: `sockaddr_un` fits inside `sockaddr_storage`.
            unsafe {
                (&raw mut storage).cast::<libc::sockaddr_un>().write(sa);
            }
            Ok(DecodedSockAddr {
                storage,
                len,
                target: SockTarget::Unix(PathBuf::from(path_str)),
            })
        }
        _ => Err(libc::EAFNOSUPPORT),
    }
}

/// Encodes a Linux `sockaddr_storage` into `shoken`'s compact little-endian `SockAddrWire`.
pub(crate) fn encode_sockaddr_wire(
    storage: &libc::sockaddr_storage,
    len: libc::socklen_t,
) -> Vec<u8> {
    match i32::from(storage.ss_family) {
        libc::AF_INET if (len as usize) >= std::mem::size_of::<libc::sockaddr_in>() => {
            // SAFETY: Verified `ss_family == AF_INET` and `len >= sizeof(sockaddr_in)`.
            let sa =
                unsafe { *(storage as *const libc::sockaddr_storage).cast::<libc::sockaddr_in>() };
            let port = u16::from_be(sa.sin_port);
            let octets = sa.sin_addr.s_addr.to_ne_bytes();
            let mut out = Vec::with_capacity(8);
            out.push(1u8);
            out.push(0u8);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&octets);
            out
        }
        libc::AF_INET6 if (len as usize) >= std::mem::size_of::<libc::sockaddr_in6>() => {
            // SAFETY: Verified `ss_family == AF_INET6` and `len >= sizeof(sockaddr_in6)`.
            let sa =
                unsafe { *(storage as *const libc::sockaddr_storage).cast::<libc::sockaddr_in6>() };
            let port = u16::from_be(sa.sin6_port);
            let mut out = Vec::with_capacity(28);
            out.push(2u8);
            out.push(0u8);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&sa.sin6_addr.s6_addr);
            out.extend_from_slice(&u32::from_be(sa.sin6_flowinfo).to_le_bytes());
            out.extend_from_slice(&sa.sin6_scope_id.to_le_bytes());
            out
        }
        libc::AF_UNIX => {
            let sun_off = std::mem::offset_of!(libc::sockaddr_un, sun_path);
            let raw_len = (len as usize).saturating_sub(sun_off);
            // SAFETY: Verified `ss_family == AF_UNIX`.
            let sa =
                unsafe { *(storage as *const libc::sockaddr_storage).cast::<libc::sockaddr_un>() };
            let max_scan = raw_len.min(sa.sun_path.len());
            let mut bytes = Vec::with_capacity(max_scan);
            for &c in &sa.sun_path[..max_scan] {
                if c == 0 {
                    break;
                }
                bytes.push(c as u8);
            }
            let mut out = Vec::with_capacity(4 + bytes.len());
            out.push(3u8);
            out.push(0u8);
            out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&bytes);
            out
        }
        _ => Vec::new(),
    }
}

/// Resolves `host` via `libc::getaddrinfo(3)` (honoring `/etc/nsswitch.conf`,
/// `/etc/hosts`, `systemd-resolved`, and RFC 6724 ordering), encoding resolved
/// addresses as concatenated `SockAddrWire` records up to `max_bytes`.
pub(crate) fn resolve_dns_blocking(
    host: &str,
    port: u16,
    family_hint: u16,
    max_bytes: usize,
) -> Result<(Vec<u8>, u32), BlockingReadError> {
    let chost = CString::new(host).map_err(|_| BlockingReadError::Errno(libc::EINVAL))?;
    // SAFETY: `addrinfo` is POD.
    let mut hints: libc::addrinfo = unsafe { std::mem::zeroed() };
    hints.ai_family = match family_hint {
        1 => libc::AF_INET,
        2 => libc::AF_INET6,
        _ => libc::AF_UNSPEC,
    };
    hints.ai_socktype = libc::SOCK_STREAM;
    let mut res: *mut libc::addrinfo = std::ptr::null_mut();
    // SAFETY: Valid NUL-terminated `chost`, `hints`, and output pointer `res`.
    let rc = unsafe { libc::getaddrinfo(chost.as_ptr(), std::ptr::null(), &hints, &mut res) };
    if rc != 0 {
        let errno = match rc {
            libc::EAI_AGAIN => libc::EAGAIN,
            libc::EAI_MEMORY => libc::ENOMEM,
            libc::EAI_FAMILY => libc::EAFNOSUPPORT,
            libc::EAI_NONAME | libc::EAI_NODATA => libc::ENOENT,
            libc::EAI_SYSTEM => io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO),
            _ => libc::EIO,
        };
        return Err(BlockingReadError::Errno(errno));
    }
    struct AddrInfoGuard(*mut libc::addrinfo);
    impl Drop for AddrInfoGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Pointer returned by `getaddrinfo`.
                unsafe { libc::freeaddrinfo(self.0) };
            }
        }
    }
    let _guard = AddrInfoGuard(res);
    let mut out = Vec::new();
    let mut count = 0u32;
    let mut cur = res;
    while !cur.is_null() {
        // SAFETY: Linked list returned by `getaddrinfo`.
        let ai = unsafe { &*cur };
        if !ai.ai_addr.is_null() {
            // SAFETY: Copy `ai_addrlen` bytes into zeroed `sockaddr_storage`.
            let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
            let copy_len =
                (ai.ai_addrlen as usize).min(std::mem::size_of::<libc::sockaddr_storage>());
            // SAFETY: `ai.ai_addr` holds `ai.ai_addrlen` bytes from `getaddrinfo`; `len <= size_of::<sockaddr_storage>()`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ai.ai_addr.cast::<u8>(),
                    (&raw mut storage).cast::<u8>(),
                    copy_len,
                );
            }
            // Stamp requested port into encoded record.
            let mut enc = encode_sockaddr_wire(&storage, ai.ai_addrlen);
            if enc.len() >= 4 {
                enc[2..4].copy_from_slice(&port.to_le_bytes());
                if out.len().saturating_add(enc.len()) > max_bytes {
                    if count == 0 {
                        return Err(BlockingReadError::BufferTooSmall(enc.len()));
                    }
                    break;
                }
                out.extend_from_slice(&enc);
                count = count.saturating_add(1);
            }
        }
        cur = ai.ai_next;
    }
    Ok((out, count))
}

/// Spawned child process handles returned by [`spawn_child_with_pidfd`].
pub(crate) struct SpawnedChild {
    pub pidfd: OwnedFd,
    pub pid: i32,
    pub stdin_pipe: Option<OwnedFd>,
    pub stdout_pipe: Option<OwnedFd>,
    pub stderr_pipe: Option<OwnedFd>,
    pub ipc_pipe: Option<OwnedFd>,
}

fn relocate_above_min(fd: OwnedFd, min_fd: RawFd) -> Result<OwnedFd, i32> {
    if fd.as_raw_fd() >= min_fd {
        return Ok(fd);
    }
    // SAFETY: `F_DUPFD_CLOEXEC` with `min_fd` ensures `dup2(..., 0..min_fd)` in
    // the forked child can never clobber another child fd or retain `FD_CLOEXEC`.
    let new_fd = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, min_fd) };
    if new_fd < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    // SAFETY: `new_fd` is a fresh close-on-exec fd >= `min_fd`.
    Ok(unsafe { OwnedFd::from_raw_fd(new_fd) })
}

fn make_cloexec_pipe(min_fd: RawFd) -> Result<(OwnedFd, OwnedFd), i32> {
    let mut fds = [0i32; 2];
    // SAFETY: Valid 2-element fd array for `pipe2`.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    // SAFETY: Kernel returned two open close-on-exec descriptors.
    let (r, w) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    Ok((
        relocate_above_min(r, min_fd)?,
        relocate_above_min(w, min_fd)?,
    ))
}

fn make_cloexec_ipc_socketpair(min_fd: RawFd) -> Result<(OwnedFd, OwnedFd), i32> {
    let mut fds = [0i32; 2];
    // SAFETY: Valid 2-element fd array for `socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC)`.
    if unsafe {
        libc::socketpair(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
            0,
            fds.as_mut_ptr(),
        )
    } < 0
    {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    // SAFETY: Kernel returned two open close-on-exec AF_UNIX stream descriptors.
    let (parent, child) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    // Relocate the child end >= `min_fd` (4) so `dup2(child_ipc_fd, 3)` is
    // guaranteed not to be a no-op that leaves `FD_CLOEXEC` set.
    Ok((parent, relocate_above_min(child, min_fd)?))
}

/// Child stdio descriptor configuration for [`spawn_child_with_pidfd`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum StdioMode {
    /// Redirect child fd to `/dev/null`.
    Null,
    /// Create a fresh pipe and return the parent endpoint.
    Pipe,
    /// Inherit an existing capability-owned host descriptor (duplicated >= `min_fd`).
    Inherit(RawFd),
}

fn dup_above_min(raw_fd: RawFd, min_fd: RawFd) -> Result<OwnedFd, i32> {
    // SAFETY: `F_DUPFD_CLOEXEC` duplicates an open borrowed descriptor >= `min_fd`
    // so `dup2(..., 0..min_fd)` in the child never clobbers target fds and always
    // clears `FD_CLOEXEC`.
    let new_fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, min_fd) };
    if new_fd < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    // SAFETY: `new_fd` is a fresh owned close-on-exec descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(new_fd) })
}

/// Spawns `program` with explicit `args`, `env`, optional `cwd_fd`, per-fd
/// [`StdioMode`] (`Null`, `Pipe`, or `Inherit` from the domain's capability
/// table), and an optional bidirectional `AF_UNIX` IPC socketpair inherited on
/// child fd 3 (`NODE_CHANNEL_FD=3`), returning a race-free Linux `pidfd`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_child_with_pidfd(
    program: &CString,
    args: &[CString],
    env: &[CString],
    cwd_fd: Option<RawFd>,
    stdin_mode: StdioMode,
    stdout_mode: StdioMode,
    stderr_mode: StdioMode,
    ipc_channel: bool,
) -> Result<SpawnedChild, i32> {
    let min_fd: RawFd = if ipc_channel { 4 } else { 3 };
    let mut argv_ptrs: Vec<*const libc::c_char> = Vec::with_capacity(args.len() + 2);
    argv_ptrs.push(program.as_ptr());
    for a in args {
        argv_ptrs.push(a.as_ptr());
    }
    argv_ptrs.push(std::ptr::null());

    let mut envp_ptrs: Vec<*const libc::c_char> = Vec::with_capacity(env.len() + 1);
    for e in env {
        envp_ptrs.push(e.as_ptr());
    }
    envp_ptrs.push(std::ptr::null());

    let (stdin_child, stdin_parent) = match stdin_mode {
        StdioMode::Pipe => {
            let (r, w) = make_cloexec_pipe(min_fd)?;
            (Some(r), Some(w))
        }
        StdioMode::Inherit(fd) => (Some(dup_above_min(fd, min_fd)?), None),
        StdioMode::Null => (None, None),
    };
    let (stdout_child, stdout_parent) = match stdout_mode {
        StdioMode::Pipe => {
            let (r, w) = make_cloexec_pipe(min_fd)?;
            (Some(w), Some(r))
        }
        StdioMode::Inherit(fd) => (Some(dup_above_min(fd, min_fd)?), None),
        StdioMode::Null => (None, None),
    };
    let (stderr_child, stderr_parent) = match stderr_mode {
        StdioMode::Pipe => {
            let (r, w) = make_cloexec_pipe(min_fd)?;
            (Some(w), Some(r))
        }
        StdioMode::Inherit(fd) => (Some(dup_above_min(fd, min_fd)?), None),
        StdioMode::Null => (None, None),
    };
    let (ipc_parent, ipc_child) = if ipc_channel {
        let (p, c) = make_cloexec_ipc_socketpair(min_fd)?;
        (Some(p), Some(c))
    } else {
        (None, None)
    };
    let devnull = if stdin_child.is_none() || stdout_child.is_none() || stderr_child.is_none() {
        let p = CString::new("/dev/null").unwrap();
        // SAFETY: Valid NUL-terminated path with O_CLOEXEC.
        let fd = unsafe { libc::open(p.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO));
        }
        // SAFETY: Fresh valid fd returned by `open`.
        Some(relocate_above_min(
            unsafe { OwnedFd::from_raw_fd(fd) },
            min_fd,
        )?)
    } else {
        None
    };

    // Relocate optional `cwd_fd` above `0..min_fd` so `dup2` cannot clobber it.
    let relocated_cwd = match cwd_fd {
        Some(fd) if fd < min_fd => Some(dup_above_min(fd, min_fd)?),
        _ => None,
    };
    let effective_cwd_fd = relocated_cwd.as_ref().map(|f| f.as_raw_fd()).or(cwd_fd);

    // Error-reporting pipe (O_CLOEXEC): if `execve` succeeds, pipe closes cleanly
    // with 0 bytes; if `execve` fails, child writes its 4-byte `errno` before `_exit`.
    let (err_r, err_w) = make_cloexec_pipe(min_fd)?;

    let child_stdin_fd = stdin_child
        .as_ref()
        .or(devnull.as_ref())
        .expect("stdin fd")
        .as_raw_fd();
    let child_stdout_fd = stdout_child
        .as_ref()
        .or(devnull.as_ref())
        .expect("stdout fd")
        .as_raw_fd();
    let child_stderr_fd = stderr_child
        .as_ref()
        .or(devnull.as_ref())
        .expect("stderr fd")
        .as_raw_fd();
    let child_ipc_fd = ipc_child.as_ref().map(AsRawFd::as_raw_fd);
    let err_w_fd = err_w.as_raw_fd();

    // SAFETY: Between `fork()` and `execve()`, child executes strictly async-signal-safe
    // libc syscalls (`dup2`, `fchdir`, `execve`, `write`, `_exit`) with zero heap allocation.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO));
    }
    if pid == 0 {
        // Child process: reset signal mask and dispositions (notably `SIGPIPE`, which
        // the Rust runtime sets to `SIG_IGN` and would otherwise survive `execve`),
        // wire fds 0, 1, 2 (dup2 clears O_CLOEXEC on target fd), then `execve`.
        // SAFETY: Runs in the post-`fork` child process using only async-signal-safe POSIX syscalls.
        unsafe {
            let mut empty_set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut empty_set);
            libc::sigprocmask(
                libc::SIG_SETMASK,
                &raw const empty_set,
                std::ptr::null_mut(),
            );
            let mut dfl: libc::sigaction = std::mem::zeroed();
            dfl.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&raw mut dfl.sa_mask);
            for sig in [
                libc::SIGPIPE,
                libc::SIGHUP,
                libc::SIGINT,
                libc::SIGQUIT,
                libc::SIGTERM,
                libc::SIGCHLD,
                libc::SIGTSTP,
                libc::SIGTTIN,
                libc::SIGTTOU,
            ] {
                libc::sigaction(sig, &raw const dfl, std::ptr::null_mut());
            }
            if child_stdin_fd != 0 && libc::dup2(child_stdin_fd, 0) < 0 {
                let err = *libc::__errno_location();
                let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
                libc::_exit(127);
            }
            if child_stdout_fd != 1 && libc::dup2(child_stdout_fd, 1) < 0 {
                let err = *libc::__errno_location();
                let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
                libc::_exit(127);
            }
            if child_stderr_fd != 2 && libc::dup2(child_stderr_fd, 2) < 0 {
                let err = *libc::__errno_location();
                let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
                libc::_exit(127);
            }
            if let Some(ipc_fd) = child_ipc_fd
                && libc::dup2(ipc_fd, 3) < 0
            {
                let err = *libc::__errno_location();
                let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
                libc::_exit(127);
            }
            if let Some(dfd) = effective_cwd_fd
                && libc::fchdir(dfd) < 0
            {
                let err = *libc::__errno_location();
                let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
                libc::_exit(127);
            }
            libc::execve(program.as_ptr(), argv_ptrs.as_ptr(), envp_ptrs.as_ptr());
            let err = *libc::__errno_location();
            let _ = libc::write(err_w_fd, (&raw const err).cast(), 4);
            libc::_exit(127);
        }
    }

    // Parent process: close child-side pipe/dup ends immediately.
    drop(stdin_child);
    drop(stdout_child);
    drop(stderr_child);
    drop(ipc_child);
    drop(devnull);
    drop(err_w);

    // Obtain `pidfd` BEFORE reaping so the PID cannot be recycled.
    // SAFETY: `pid` is our unreaped child process.
    let raw_pidfd = unsafe { libc::syscall(SYS_PIDFD_OPEN, pid as libc::pid_t, 0 as libc::c_uint) };
    if raw_pidfd < 0 {
        let errno = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        // SAFETY: Kill and reap child to prevent zombie leak (retrying on EINTR).
        unsafe {
            libc::kill(pid, libc::SIGKILL);
            let mut status = 0i32;
            while libc::waitpid(pid, &raw mut status, 0) < 0
                && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
            {}
        }
        return Err(errno);
    }
    // SAFETY: `pidfd_open` returned a valid close-on-exec pidfd.
    let pidfd = unsafe { OwnedFd::from_raw_fd(raw_pidfd as RawFd) };

    // Read exec error pipe: 0 bytes = execve succeeded; 4 bytes = child execve errno.
    let mut err_buf = [0u8; 4];
    let mut got = 0usize;
    loop {
        // SAFETY: Reading from our owned `err_r` pipe end.
        let n = unsafe {
            libc::read(
                err_r.as_raw_fd(),
                err_buf.as_mut_ptr().add(got).cast::<libc::c_void>(),
                4 - got,
            )
        };
        if n > 0 {
            got += n as usize;
            if got == 4 {
                break;
            }
        } else if n == 0 {
            break;
        } else {
            let e = io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if e == libc::EINTR {
                continue;
            }
            break;
        }
    }
    if got == 4 {
        let child_errno = i32::from_ne_bytes(err_buf);
        // Reap failed child before returning error (retrying on EINTR).
        let mut status = 0i32;
        // SAFETY: Child already called `_exit(127)`.
        unsafe {
            while libc::waitpid(pid, &raw mut status, 0) < 0
                && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
            {}
        }
        return Err(if child_errno > 0 {
            child_errno
        } else {
            libc::ENOENT
        });
    }

    Ok(SpawnedChild {
        pidfd,
        pid,
        stdin_pipe: stdin_parent,
        stdout_pipe: stdout_parent,
        stderr_pipe: stderr_parent,
        ipc_pipe: ipc_parent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::symlink;

    #[test]
    fn scoped_open_retries_transient_lookup_races_only() {
        let mut how = OpenHow::default();
        for resolve in [RESOLVE_IN_ROOT, RESOLVE_BENEATH] {
            how.resolve = resolve;
            let mut results = [Err(libc::EINTR), Err(libc::EAGAIN), Ok(7)].into_iter();
            assert_eq!(retry_open(&how, || results.next().unwrap()), Ok(7));
            let mut attempts = 0;
            let result: Result<(), _> = retry_open(&how, || {
                attempts += 1;
                assert!(attempts <= 4);
                Err(libc::EAGAIN)
            });
            assert_eq!(result, Err(libc::EAGAIN));
            assert_eq!(attempts, 4);
        }
        how.flags = libc::O_NONBLOCK as u64;
        let mut results = [Err(libc::EAGAIN), Ok(7)].into_iter();
        assert_eq!(
            retry_open(&how, || results.next().unwrap()),
            Err(libc::EAGAIN)
        );
    }

    #[test]
    fn openat2_resolve_beneath_blocks_dotdot_absolute_and_symlink_escapes() {
        let base = std::env::temp_dir().join(format!("shoken-io-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let jail = base.join("jail");
        let outside = base.join("outside.txt");
        fs::create_dir_all(&jail).unwrap();
        fs::write(&outside, b"secret").unwrap();
        fs::write(jail.join("ok.txt"), b"hello").unwrap();
        symlink(&outside, jail.join("escape_link")).unwrap();

        let dir_fd = open_dir_fd(&jail).expect("open jail dir");
        let how = OpenHow {
            flags: (libc::O_RDONLY | libc::O_CLOEXEC) as u64,
            mode: 0,
            resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
        };

        // Valid relative file inside jail succeeds.
        let ok = CString::new("ok.txt").unwrap();
        assert!(openat2_raw(dir_fd.as_raw_fd(), &ok, &how).is_ok());

        // `..` escape fails with EXDEV.
        let dotdot = CString::new("../outside.txt").unwrap();
        assert_eq!(
            openat2_raw(dir_fd.as_raw_fd(), &dotdot, &how).unwrap_err(),
            libc::EXDEV
        );

        // Absolute path escape fails with EXDEV.
        let abs = CString::new(outside.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            openat2_raw(dir_fd.as_raw_fd(), &abs, &how).unwrap_err(),
            libc::EXDEV
        );

        // Symlink pointing outside jail fails with EXDEV.
        let sym = CString::new("escape_link").unwrap();
        assert_eq!(
            openat2_raw(dir_fd.as_raw_fd(), &sym, &how).unwrap_err(),
            libc::EXDEV
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn dir_resolve_flag_allows_absolute_symlinks_only_for_host_root() {
        let base = std::env::temp_dir().join(format!("shoken-root-flag-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let sub = base.join("sub");
        let target = base.join("target.txt");
        fs::create_dir_all(&sub).unwrap();
        fs::write(&target, b"root-link-ok").unwrap();
        let abs_target = fs::canonicalize(&target).unwrap();
        let link_in_sub = sub.join("abs_link");
        symlink(&abs_target, &link_in_sub).unwrap();

        // Host root `/` gets `RESOLVE_IN_ROOT`, allowing traversal through an
        // absolute symlink target when combined with `RESOLVE_NO_MAGICLINKS`.
        let root_fd = open_dir_fd(Path::new("/")).expect("open /");
        let root_flag = dir_resolve_flag_for(is_host_root_fd(root_fd.as_raw_fd()));
        assert_eq!(root_flag, RESOLVE_IN_ROOT);
        let rel_from_root = link_in_sub.to_str().unwrap().trim_start_matches('/');
        let rel_c = CString::new(rel_from_root).unwrap();
        let root_how = OpenHow {
            flags: (libc::O_RDONLY | libc::O_CLOEXEC) as u64,
            mode: 0,
            resolve: root_flag | RESOLVE_NO_MAGICLINKS,
        };
        assert!(openat2_raw(root_fd.as_raw_fd(), &rel_c, &root_how).is_ok());

        // Subdirectory capability keeps strict `RESOLVE_BENEATH` and still
        // rejects absolute symlinks with EXDEV.
        let sub_fd = open_dir_fd(&sub).expect("open sub");
        let sub_flag = dir_resolve_flag_for(is_host_root_fd(sub_fd.as_raw_fd()));
        assert_eq!(sub_flag, RESOLVE_BENEATH);
        let link_c = CString::new("abs_link").unwrap();
        let sub_how = OpenHow {
            flags: (libc::O_RDONLY | libc::O_CLOEXEC) as u64,
            mode: 0,
            resolve: sub_flag | RESOLVE_NO_MAGICLINKS,
        };
        assert_eq!(
            openat2_raw(sub_fd.as_raw_fd(), &link_c, &sub_how).unwrap_err(),
            libc::EXDEV
        );

        let _ = fs::remove_dir_all(&base);
    }
}
