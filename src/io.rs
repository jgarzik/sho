//! Pure-Rust Linux 6.1+ OS I/O primitives (`openat2`, `pidfd`, path confinement)
//! built strictly over `libc`.

use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Linux x86-64 `openat2(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_OPENAT2: libc::c_long = 437;
/// Linux x86-64 `pidfd_send_signal(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_PIDFD_SEND_SIGNAL: libc::c_long = 424;
/// Linux x86-64 `getdents64(2)` syscall number (`asm/unistd_64.h`).
const SYS_GETDENTS64: libc::c_long = 217;

/// `open_how.resolve`: block `..`, absolute paths, and symlink escapes outside `dirfd`.
pub(crate) const RESOLVE_BENEATH: u64 = 0x08;
/// `open_how.resolve`: block traversal through `/proc`-style magic links.
pub(crate) const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
/// `open_how.resolve`: block traversal through any symlink.
pub(crate) const RESOLVE_NO_SYMLINKS: u64 = 0x04;

/// Maximum UTF-8 path byte length accepted on `OP_FS_*` descriptors.
pub(crate) const MAX_FS_PATH_BYTES: usize = 4096;
/// Compact little-endian `OP_FS_STAT` output record size in bytes.
pub(crate) const FS_STAT_RECORD_BYTES: usize = 88;

/// Linux `struct open_how` (exact 24-byte ABI layout from `linux/openat2.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpenHow {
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
    // SAFETY: `si_status` and `si_code` are populated when `si_pid != 0`.
    let status = unsafe { info.si_status() };
    let encoded = match info.si_code {
        libc::CLD_EXITED => (status & 0xff) << 8,
        libc::CLD_KILLED | libc::CLD_DUMPED => status & 0x7f,
        _ => status,
    };
    Ok(Some(encoded))
}

/// Executes `openat2(2)` with `how` and returns the fresh `OwnedFd` or positive Linux errno.
pub(crate) fn openat2_raw(dir_fd: RawFd, path: &CString, how: &OpenHow) -> Result<OwnedFd, i32> {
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
        Err(io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO))
    } else {
        // SAFETY: `openat2` returned a valid owned file descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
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

/// Resolves the parent directory of `rel_path` strictly beneath `dir_fd` via
/// Linux `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | O_PATH | O_DIRECTORY)`,
/// returning `(optional_parent_fd, leaf_basename)`.
///
/// Guarantees that symlinks, `..`, or absolute prefixes cannot escape `dir_fd`
/// even for syscalls (`mkdirat`, `unlinkat`, `renameat`, `statx`) that lack a
/// native `RESOLVE_BENEATH` flag.
pub(crate) fn resolve_parent_beneath(
    dir_fd: RawFd,
    rel_path: &[u8],
) -> Result<(Option<OwnedFd>, CString), i32> {
    let trimmed = rel_path.strip_suffix(b"/").unwrap_or(rel_path);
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
        resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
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
/// and `..`, starting at entry index `start_index`) and encodes them as compact
/// little-endian records `[u8 d_type, u8 pad, u16 name_len, u64 ino, name_bytes...]`
/// up to `max_bytes`. Returns `(encoded_bytes, entry_count)` or `Err(errno)`.
pub(crate) fn read_dir_entries(
    dir_fd: RawFd,
    start_index: u64,
    max_bytes: usize,
) -> Result<(Vec<u8>, u32), i32> {
    // Open an independent directory descriptor via `openat2(dir_fd, ".", O_RDONLY|O_DIRECTORY)`
    // so concurrent `readdir` calls never clobber the shared dirfd offset!
    let dot = CString::new(".").unwrap();
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
    };
    let iter_fd = openat2_raw(dir_fd, &dot, &how)?;
    let mut raw_buf = vec![0u8; 8192];
    let mut out = Vec::new();
    let mut seen: u64 = 0;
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
            return Err(io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO));
        }
        if n == 0 {
            break;
        }
        let n = n as usize;
        let mut pos = 0usize;
        while pos + 19 <= n {
            let d_ino = u64::from_ne_bytes(raw_buf[pos..pos + 8].try_into().unwrap());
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
            if seen < start_index {
                seen += 1;
                continue;
            }
            let rec_len = 12usize.saturating_add(name.len());
            if name.len() > u16::MAX as usize {
                continue;
            }
            if out.len().saturating_add(rec_len) > max_bytes {
                if count == 0 {
                    return Err(-((rec_len.min(i32::MAX as usize)) as i32));
                }
                return Ok((out, count));
            }
            out.push(d_type);
            out.push(0u8);
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&d_ino.to_le_bytes());
            out.extend_from_slice(name);
            seen += 1;
            count = count.saturating_add(1);
        }
    }
    Ok((out, count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::symlink;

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
}
