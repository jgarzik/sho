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
