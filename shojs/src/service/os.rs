//! Host OS info, sandboxed `chdir`, and sandboxed `realpath` service handlers.

use std::fmt::Write as _;
use std::mem::MaybeUninit;
use std::path::Path;

use crate::sandbox::{SandboxPolicy, normalize_lexical_path};

use super::{HostServiceBroker, ServiceError};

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
        // Only expose TTY metadata for stdio descriptors (0, 1, 2) so guests
        // cannot probe arbitrary host process file descriptors.
        if fd > 2 {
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
        if fd != 0 {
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
            if self.saved_termios.is_none() {
                self.saved_termios = Some(cur);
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
            // SAFETY: Restoring saved `termios` on stdin (fd 0).
            let _ = unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &raw const orig) };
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
