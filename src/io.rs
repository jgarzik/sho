//! Pure-Rust Linux 6.1+ OS I/O primitives (`openat2`, `pidfd`, path confinement)
//! built strictly over `libc`.

use std::ffi::CString;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Linux x86-64 `openat2(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_OPENAT2: libc::c_long = 437;
/// Linux x86-64 `pidfd_send_signal(2)` syscall number (`asm/unistd_64.h`).
pub(crate) const SYS_PIDFD_SEND_SIGNAL: libc::c_long = 424;

/// `open_how.resolve`: block `..`, absolute paths, and symlink escapes outside `dirfd`.
pub(crate) const RESOLVE_BENEATH: u64 = 0x08;
/// `open_how.resolve`: block traversal through `/proc`-style magic links.
pub(crate) const RESOLVE_NO_MAGICLINKS: u64 = 0x02;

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
