//! Host OS info, sandboxed `chdir`, and sandboxed `realpath` service handlers.

use std::cell::UnsafeCell;
use std::fmt::Write as _;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::thread::JoinHandle;

use crate::sandbox::{SandboxPolicy, normalize_lexical_path};

use super::{EVT_TTY_RESIZE, HostServiceBroker, ServiceError};

struct SyncCell<T>(UnsafeCell<T>);
// SAFETY: Writes are serialized under `RAW_TERMIOS_LOCK` while `RAW_MODE_ACTIVE`
// is false; signal handlers only read after acquiring `RAW_MODE_ACTIVE == true`.
unsafe impl<T> Sync for SyncCell<T> {}

const RAW_RESTORE_SIGNALS: [libc::c_int; 3] = [libc::SIGTERM, libc::SIGINT, libc::SIGHUP];
static RAW_TERMIOS_LOCK: Mutex<()> = Mutex::new(());
static RAW_MODE_ACTIVE: AtomicBool = AtomicBool::new(false);
static SAVED_RAW_TERMIOS: SyncCell<MaybeUninit<libc::termios>> =
    SyncCell(UnsafeCell::new(MaybeUninit::uninit()));
static PREV_RAW_SIGACTIONS: SyncCell<[MaybeUninit<libc::sigaction>; 3]> =
    SyncCell(UnsafeCell::new([
        MaybeUninit::uninit(),
        MaybeUninit::uninit(),
        MaybeUninit::uninit(),
    ]));
static RAW_SIGACTIONS_INSTALLED: SyncCell<[bool; 3]> = SyncCell(UnsafeCell::new([false; 3]));

/// Async-signal-safe handler that restores saved stdin `termios` before
/// re-raising `SIGTERM` / `SIGINT` / `SIGHUP` with default disposition.
extern "C" fn raw_mode_signal_handler(sig: libc::c_int) {
    if RAW_MODE_ACTIVE.swap(false, Ordering::AcqRel) {
        // SAFETY: `RAW_MODE_ACTIVE` was published with `Release` after writing
        // `SAVED_RAW_TERMIOS`, and `tcsetattr` is async-signal-safe per POSIX.
        unsafe {
            let orig_ptr = (*SAVED_RAW_TERMIOS.0.get()).as_ptr();
            let _ = libc::tcsetattr(0, libc::TCSANOW, orig_ptr);
        }
    }
    // SAFETY: Resetting signal disposition to `SIG_DFL` and calling `raise`
    // are strictly async-signal-safe POSIX operations.
    unsafe {
        let mut dfl: libc::sigaction = std::mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&raw mut dfl.sa_mask);
        let _ = libc::sigaction(sig, &raw const dfl, std::ptr::null_mut());
        let _ = libc::raise(sig);
    }
}

fn install_raw_mode_signal_restore(orig: libc::termios) {
    let _guard = RAW_TERMIOS_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: Serialized by `RAW_TERMIOS_LOCK`; `RAW_MODE_ACTIVE` is set with
    // `Release` only after `SAVED_RAW_TERMIOS` is fully initialized.
    unsafe {
        (*SAVED_RAW_TERMIOS.0.get()).write(orig);
        let installed = &mut *RAW_SIGACTIONS_INSTALLED.0.get();
        let prevs = &mut *PREV_RAW_SIGACTIONS.0.get();
        for (i, &sig) in RAW_RESTORE_SIGNALS.iter().enumerate() {
            let mut cur_act: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, std::ptr::null(), &raw mut cur_act) == 0
                && cur_act.sa_sigaction == libc::SIG_IGN
            {
                installed[i] = false;
                continue;
            }
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = raw_mode_signal_handler as *const () as usize;
            libc::sigemptyset(&raw mut sa.sa_mask);
            sa.sa_flags = 0;
            let mut prev: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, &raw const sa, &raw mut prev) == 0 {
                prevs[i].write(prev);
                installed[i] = true;
            } else {
                installed[i] = false;
            }
        }
    }
    RAW_MODE_ACTIVE.store(true, Ordering::Release);
}

fn uninstall_raw_mode_signal_restore() {
    let _guard = RAW_TERMIOS_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    RAW_MODE_ACTIVE.store(false, Ordering::Release);
    // SAFETY: Serialized by `RAW_TERMIOS_LOCK`; restores only signal slots
    // previously populated by `install_raw_mode_signal_restore`.
    unsafe {
        let installed = &mut *RAW_SIGACTIONS_INSTALLED.0.get();
        let prevs = &*PREV_RAW_SIGACTIONS.0.get();
        for (i, &sig) in RAW_RESTORE_SIGNALS.iter().enumerate() {
            if installed[i] {
                let _ = libc::sigaction(sig, prevs[i].as_ptr(), std::ptr::null_mut());
                installed[i] = false;
            }
        }
    }
}

static SIGWINCH_LOCK: Mutex<()> = Mutex::new(());
static SIGWINCH_PIPE_FD: AtomicI32 = AtomicI32::new(-1);

/// Async-signal-safe `SIGWINCH` handler writing a single wakeup byte to the
/// non-blocking self-pipe monitored by [`SigwinchWatcher`].
extern "C" fn sigwinch_signal_handler(_sig: libc::c_int) {
    let fd = SIGWINCH_PIPE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let byte: u8 = b'W';
        // SAFETY: `libc::write` on a non-blocking self-pipe fd is async-signal-safe.
        let _ = unsafe { libc::write(fd, (&raw const byte).cast::<libc::c_void>(), 1) };
    }
}

/// Owned `SIGWINCH` self-pipe watcher forwarding terminal resize signals onto
/// the guest domain's `evt_tx` channel as `EVT_TTY_RESIZE`.
pub(super) struct SigwinchWatcher {
    stop_w: Option<OwnedFd>,
    _sig_w: OwnedFd,
    prev_action: libc::sigaction,
    thread: Option<JoinHandle<()>>,
}

impl SigwinchWatcher {
    fn stop(mut self) {
        {
            let _guard = SIGWINCH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            SIGWINCH_PIPE_FD.store(-1, Ordering::Release);
            // SAFETY: Restoring previous `SIGWINCH` disposition saved at install time.
            unsafe {
                let _ = libc::sigaction(
                    libc::SIGWINCH,
                    &raw const self.prev_action,
                    std::ptr::null_mut(),
                );
            }
        }
        // Closing `stop_w` wakes `poll` immediately so the watcher exits cleanly.
        self.stop_w.take();
        if let Some(th) = self.thread.take() {
            let _ = th.join();
        }
    }
}

/// Validates an absolute guest directory path against `policy` without leaking
/// host existence or file-vs-directory metadata outside allowed read roots.
pub(super) fn validate_sandbox_dir(
    policy: &SandboxPolicy,
    target: &str,
) -> Result<String, ServiceError> {
    if policy.deny_fs {
        return Err(ServiceError::new(
            "EPERM: filesystem access denied by sandbox policy",
        ));
    }
    let p = Path::new(target);
    if !p.is_absolute() {
        return Err(ServiceError::new("EINVAL: chdir path must be absolute"));
    }
    if !policy.allows_read_lexical(&normalize_lexical_path(p)) {
        return Err(ServiceError::new(
            "EPERM: directory outside allowed read roots",
        ));
    }
    let canon = std::fs::canonicalize(p)
        .map_err(|e| ServiceError::new(format!("ENOENT: chdir failed: {e}")))?;
    // Check policy BEFORE `is_dir()` so symlinks targeting files outside
    // `--allow-read` cannot distinguish file vs directory via `ENOTDIR`.
    if !policy.allows_read(&canon) {
        return Err(ServiceError::new(
            "EPERM: directory outside allowed read roots",
        ));
    }
    if !canon.is_dir() {
        return Err(ServiceError::new("ENOTDIR: not a directory"));
    }
    Ok(canon.to_string_lossy().into_owned())
}

impl HostServiceBroker {
    pub(super) fn handle_os_info(&self, out: &mut Vec<u8>) {
        let pid = std::process::id();
        // SAFETY: `getppid`, `getuid`, `getgid` are trivial read-only Linux syscalls.
        let (ppid, uid, gid) = unsafe { (libc::getppid() as u32, libc::getuid(), libc::getgid()) };
        let hostname = read_hostname();
        let homedir = if self.policy.allows_env("HOME") {
            std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned())
        } else {
            String::new()
        };
        let tmpdir = if self.policy.allows_env("TMPDIR") {
            std::env::temp_dir().to_string_lossy().into_owned()
        } else {
            "/tmp".to_owned()
        };
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);
        let (totalmem, freemem, sys_uptime_sec) = read_sysinfo();
        let rss_bytes = read_proc_rss_bytes();
        let hrtime_ns = self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        let json = format!(
            "{{\"pid\":{pid},\"ppid\":{ppid},\"uid\":{uid},\"gid\":{gid},\"cpus\":{cpus},\"totalmem\":{totalmem},\"freemem\":{freemem},\"uptime\":{sys_uptime_sec},\"rss\":{rss_bytes},\"hrtimeNs\":{hrtime_ns},\"hostname\":{},\"homedir\":{},\"tmpdir\":{}}}",
            json_escape_str(&hostname),
            json_escape_str(&homedir),
            json_escape_str(&tmpdir),
        );
        out.extend_from_slice(json.as_bytes());
    }

    pub(super) fn handle_chdir(&self, body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
        let target =
            std::str::from_utf8(body).map_err(|_| ServiceError::new("invalid UTF-8 chdir path"))?;
        let canon = validate_sandbox_dir(&self.policy, target)?;
        out.extend_from_slice(canon.as_bytes());
        Ok(())
    }

    pub(super) fn handle_realpath(
        &self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        if self.policy.deny_fs {
            return Err(ServiceError::new(
                "EACCES: filesystem access denied by sandbox policy",
            ));
        }
        let target = std::str::from_utf8(body)
            .map_err(|_| ServiceError::new("invalid UTF-8 realpath target"))?;
        let p = Path::new(target);
        if !p.is_absolute() {
            return Err(ServiceError::new(
                "EINVAL: realpath target must be absolute",
            ));
        }
        if !self.policy.allows_read_lexical(&normalize_lexical_path(p)) {
            return Err(ServiceError::new("EACCES: path outside allowed read roots"));
        }
        let canon = std::fs::canonicalize(p)
            .map_err(|e| ServiceError::new(format!("ENOENT: realpath failed: {e}")))?;
        if !self.policy.allows_read(&canon) {
            return Err(ServiceError::new(
                "EACCES: resolved symlink escapes allowed read roots",
            ));
        }
        out.extend_from_slice(canon.to_string_lossy().as_bytes());
        Ok(())
    }

    pub(super) fn handle_tty_info(
        &self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        if body.len() < 4 {
            return Err(ServiceError::new("EINVAL: tty info requires 4-byte fd"));
        }
        let fd = u32::from_le_bytes(body[0..4].try_into().unwrap());
        // Only expose TTY metadata for stdio descriptors (0, 1, 2) when this
        // domain actually owns the host process's stdio (never for `--test`
        // captured pipes, `--check`, or detached domains).
        if !self.has_host_stdio || fd > 2 {
            out.extend_from_slice(&[0u8; 5]);
            return Ok(());
        }
        // SAFETY: `isatty` is a read-only POSIX query on stdio fd `0..=2`.
        let is_tty = unsafe { libc::isatty(fd as libc::c_int) } == 1;
        let (cols, rows) = if is_tty {
            // SAFETY: `libc::winsize` is POD and zero-initialized before `TIOCGWINSZ`.
            let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
            // SAFETY: Valid stdio TTY fd and writable `libc::winsize` pointer.
            let rc = unsafe { libc::ioctl(fd as libc::c_int, libc::TIOCGWINSZ, &raw mut ws) };
            if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
                (ws.ws_col, ws.ws_row)
            } else {
                (80u16, 24u16)
            }
        } else {
            (0u16, 0u16)
        };
        out.push(u8::from(is_tty));
        out.extend_from_slice(&cols.to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
        Ok(())
    }

    pub(super) fn handle_tty_set_raw(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        if body.len() < 5 {
            return Err(ServiceError::new(
                "EINVAL: tty setRawMode requires [fd:u32, enable:u8]",
            ));
        }
        let fd = u32::from_le_bytes(body[0..4].try_into().unwrap());
        let enable = body[4] != 0;
        if !self.has_host_stdio || fd != 0 {
            return Err(ServiceError::new(
                "ENOTTY: setRawMode is only supported on stdin (fd 0)",
            ));
        }
        // SAFETY: `isatty` is a read-only query on stdin (fd 0).
        if unsafe { libc::isatty(0) } != 1 {
            return Err(ServiceError::new("ENOTTY: stdin is not a TTY"));
        }
        if enable {
            // SAFETY: `libc::termios` is POD and populated by `tcgetattr`.
            let mut cur: libc::termios = unsafe { std::mem::zeroed() };
            // SAFETY: Valid stdin TTY fd and writable `termios` pointer.
            if unsafe { libc::tcgetattr(0, &raw mut cur) } != 0 {
                return Err(ServiceError::new("EIO: tcgetattr failed"));
            }
            let first_enable = self.saved_termios.is_none();
            if first_enable {
                self.saved_termios = Some(cur);
                install_raw_mode_signal_restore(cur);
            }
            let mut raw = cur;
            // Match libuv/Node.js `uv_tty_set_mode(UV_TTY_MODE_RAW)`: disable
            // canonical input, echo, signals, and input translation while
            // keeping output post-processing (`OPOST`) intact.
            raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
            raw.c_cflag |= libc::CS8;
            raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
            raw.c_cc[libc::VMIN] = 1;
            raw.c_cc[libc::VTIME] = 0;
            // SAFETY: Valid stdin TTY fd and initialized `termios` struct.
            if unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &raw const raw) } != 0 {
                if first_enable {
                    self.saved_termios = None;
                    uninstall_raw_mode_signal_restore();
                }
                return Err(ServiceError::new("EIO: tcsetattr failed"));
            }
        } else {
            self.restore_tty_raw_mode();
        }
        out.push(u8::from(enable));
        Ok(())
    }

    pub(super) fn restore_tty_raw_mode(&mut self) {
        if let Some(orig) = self.saved_termios.take() {
            uninstall_raw_mode_signal_restore();
            // SAFETY: Restoring saved `termios` on stdin (fd 0).
            let _ = unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &raw const orig) };
        }
    }

    pub(super) fn handle_tty_watch_resize(&mut self) -> Result<(), ServiceError> {
        if !self.has_host_stdio || self.sigwinch_watcher.is_some() {
            return Ok(());
        }
        let Some(evt_tx) = self.parent_evt_tx.as_ref().and_then(|ep| ep.try_clone()) else {
            return Ok(());
        };
        let mut sig_fds = [0i32; 2];
        // SAFETY: Valid 2-element array passed to Linux `pipe2`.
        if unsafe { libc::pipe2(sig_fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) } != 0 {
            return Err(ServiceError::new("EIO: failed to create SIGWINCH pipe"));
        }
        // SAFETY: Freshly opened owned pipe descriptors from `pipe2`.
        let (sig_r, sig_w) = unsafe {
            (
                OwnedFd::from_raw_fd(sig_fds[0]),
                OwnedFd::from_raw_fd(sig_fds[1]),
            )
        };
        let mut stop_fds = [0i32; 2];
        // SAFETY: Valid 2-element array passed to Linux `pipe2`.
        if unsafe { libc::pipe2(stop_fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(ServiceError::new("EIO: failed to create stop pipe"));
        }
        // SAFETY: Freshly opened owned pipe descriptors from `pipe2`.
        let (stop_r, stop_w) = unsafe {
            (
                OwnedFd::from_raw_fd(stop_fds[0]),
                OwnedFd::from_raw_fd(stop_fds[1]),
            )
        };
        let prev_action = {
            let _guard = SIGWINCH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            SIGWINCH_PIPE_FD.store(sig_w.as_raw_fd(), Ordering::Release);
            // SAFETY: `sigaction` struct is POD and initialized before installing `SIGWINCH`.
            let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
            sa.sa_sigaction = sigwinch_signal_handler as *const () as usize;
            sa.sa_flags = libc::SA_RESTART;
            // SAFETY: Valid `sigset_t` pointer.
            unsafe { libc::sigemptyset(&raw mut sa.sa_mask) };
            // SAFETY: `sigaction` struct is POD.
            let mut prev: libc::sigaction = unsafe { std::mem::zeroed() };
            // SAFETY: Installing async-signal-safe `SIGWINCH` handler.
            if unsafe { libc::sigaction(libc::SIGWINCH, &raw const sa, &raw mut prev) } != 0 {
                SIGWINCH_PIPE_FD.store(-1, Ordering::Release);
                return Err(ServiceError::new("EIO: failed to install SIGWINCH handler"));
            }
            prev
        };
        let thread = match std::thread::Builder::new()
            .name("shojs-sigwinch".to_owned())
            .spawn(move || {
                let mut fds = [
                    libc::pollfd {
                        fd: sig_r.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: stop_r.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let mut drain = [0u8; 64];
                loop {
                    // SAFETY: Valid 2-element `pollfd` array with open fds.
                    let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
                    if rc < 0 {
                        if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        break;
                    }
                    if (fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                        break;
                    }
                    if (fds[0].revents & libc::POLLIN) != 0 {
                        loop {
                            // SAFETY: Reading from non-blocking owned `sig_r` pipe.
                            let n = unsafe {
                                libc::read(
                                    sig_r.as_raw_fd(),
                                    drain.as_mut_ptr().cast::<libc::c_void>(),
                                    drain.len(),
                                )
                            };
                            if n <= 0 {
                                break;
                            }
                        }
                        let _ = evt_tx.send_host(vec![EVT_TTY_RESIZE, 0, 0, 0, 0]);
                    }
                }
            }) {
            Ok(th) => th,
            Err(e) => {
                let _guard = SIGWINCH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
                SIGWINCH_PIPE_FD.store(-1, Ordering::Release);
                // SAFETY: Restoring previous `SIGWINCH` disposition after spawn error.
                unsafe {
                    let _ = libc::sigaction(
                        libc::SIGWINCH,
                        &raw const prev_action,
                        std::ptr::null_mut(),
                    );
                }
                return Err(ServiceError::new(format!(
                    "EIO: failed to spawn SIGWINCH watcher: {e}"
                )));
            }
        };
        self.sigwinch_watcher = Some(SigwinchWatcher {
            stop_w: Some(stop_w),
            _sig_w: sig_w,
            prev_action,
            thread: Some(thread),
        });
        Ok(())
    }

    pub(super) fn stop_sigwinch_watcher(&mut self) {
        if let Some(w) = self.sigwinch_watcher.take() {
            w.stop();
        }
    }

    /// Resolves network interface names <-> numeric `ifindex` for IPv6 scope
    /// IDs and multicast interface selectors, respecting `--deny-net`.
    pub(super) fn handle_net_if_resolve(
        &self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        if self.policy.deny_net {
            return Err(ServiceError::new(
                "EPERM: network interface resolution denied by sandbox policy",
            ));
        }
        let (&dir, payload) = body
            .split_first()
            .ok_or_else(|| ServiceError::new("EINVAL: net_if_resolve requires direction byte"))?;
        match dir {
            0 => {
                // name -> u32 ifindex
                if payload.is_empty() || payload.len() >= libc::IF_NAMESIZE {
                    return Err(ServiceError::new("EINVAL: invalid network interface name"));
                }
                let cname = std::ffi::CString::new(payload)
                    .map_err(|_| ServiceError::new("EINVAL: NUL in interface name"))?;
                // SAFETY: Valid NUL-terminated C string passed to POSIX `if_nametoindex`.
                let idx = unsafe { libc::if_nametoindex(cname.as_ptr()) };
                if idx == 0 {
                    return Err(ServiceError::new("ENODEV: unknown network interface"));
                }
                out.extend_from_slice(&idx.to_le_bytes());
                Ok(())
            }
            1 => {
                // u32 ifindex -> name
                if payload.len() < 4 {
                    return Err(ServiceError::new(
                        "EINVAL: net_if_resolve index requires 4 bytes",
                    ));
                }
                let idx = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                if idx == 0 {
                    return Err(ServiceError::new("EINVAL: interface index 0 has no name"));
                }
                let mut buf = [0 as libc::c_char; libc::IF_NAMESIZE];
                // SAFETY: `buf` has size `IF_NAMESIZE` as required by POSIX `if_indextoname`.
                let ptr = unsafe { libc::if_indextoname(idx, buf.as_mut_ptr()) };
                if ptr.is_null() {
                    return Err(ServiceError::new("ENODEV: unknown network interface index"));
                }
                // SAFETY: `if_indextoname` wrote a NUL-terminated ASCII name into `buf`.
                let cname = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
                out.extend_from_slice(cname.to_bytes());
                Ok(())
            }
            _ => Err(ServiceError::new(
                "EINVAL: unknown net_if_resolve direction",
            )),
        }
    }
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: Valid writable stack buffer for `gethostname`.
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) } == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    } else {
        "localhost".to_owned()
    }
}

fn read_sysinfo() -> (u64, u64, u64) {
    let mut info = MaybeUninit::<libc::sysinfo>::uninit();
    // SAFETY: `libc::sysinfo` writes the entire `libc::sysinfo` struct on success (`== 0`).
    if unsafe { libc::sysinfo(info.as_mut_ptr()) } == 0 {
        // SAFETY: `libc::sysinfo` returned 0, guaranteeing `info` is initialized.
        let info = unsafe { info.assume_init() };
        let unit = u64::from(info.mem_unit.max(1));
        let total = info.totalram.saturating_mul(unit);
        let free = info.freeram.saturating_mul(unit);
        let uptime = info.uptime.max(0) as u64;
        (total, free, uptime)
    } else {
        (0, 0, 0)
    }
}

fn read_proc_rss_bytes() -> u64 {
    if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
        && let Some(rss_pages) = statm.split_whitespace().nth(1)
        && let Ok(pages) = rss_pages.parse::<u64>()
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
        return pages.saturating_mul(page_size);
    }
    0
}
