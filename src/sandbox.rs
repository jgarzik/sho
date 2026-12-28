//! Reusable Linux OS-process confinement primitives (`PR_SET_DUMPABLE`, safe
//! `prlimit`, opportunistic Linux namespaces, `PR_SET_NO_NEW_PRIVS`, and
//! delegated cgroup v2 attachment).
//!
//! Designed for two-tier OS-process isolation (such as `websho`'s per-site
//! `execve` renderer children) following Chromium/Firefox SOTA on Linux 6.6+:
//!
//! - **Always-on unprivileged core:** `PR_SET_DUMPABLE(0)`, safe resource
//!   limits (`RLIMIT_CORE = 0`, `RLIMIT_FSIZE = 0`, bounded `RLIMIT_NOFILE`,
//!   optional `RLIMIT_CPU`), and `PR_SET_NO_NEW_PRIVS` (before `seccomp-bpf`).
//!   We intentionally NEVER set a low `RLIMIT_AS` (which breaks 8 GiB
//!   `PROT_NONE` WASM guard slabs) and NEVER set a low `RLIMIT_NPROC` (which is
//!   counted per-UID across all user processes).
//! - **Opportunistic namespaces & cgroups:** Attempts
//!   `unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC)` (must
//!   be invoked while the child is strictly single-threaded, before spawning
//!   worker threads) and optional delegated cgroup v2 (`memory.max`,
//!   `pids.max`). On Ubuntu 24.04+ hosts where
//!   `kernel.apparmor_restrict_unprivileged_userns = 1` blocks unprivileged
//!   `CLONE_NEWUSER` with `EPERM`, [`SandboxMode::BestEffort`] records the
//!   restriction in [`SandboxReport`] and proceeds with the always-on core +
//!   `seccomp-bpf`, while [`SandboxMode::Strict`] fails closed.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Failure policy when optional kernel confinement layers (namespaces or
/// delegated cgroup v2) are blocked by host policy (e.g. AppArmor `userns`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SandboxMode {
    /// Enforce always-on confinement (`PR_SET_DUMPABLE(0)`, safe `prlimit`,
    /// `PR_SET_NO_NEW_PRIVS`, `seccomp-bpf`) and opportunistically activate
    /// namespaces and delegated cgroups, reporting active layers in
    /// [`SandboxReport`].
    #[default]
    BestEffort,
    /// Fail closed if Linux namespace isolation (or a configured cgroup v2
    /// attachment) cannot be established.
    Strict,
}

/// Configuration for OS-process confinement applied to an untrusted child.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    pub mode: SandboxMode,
    /// Attempt `unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC)`.
    pub enable_namespaces: bool,
    /// Hard/soft `RLIMIT_CORE` cap in bytes (`Some(0)` disables core dumps).
    pub rlimit_core_bytes: Option<u64>,
    /// Hard/soft `RLIMIT_FSIZE` cap in bytes (`Some(0)` blocks file writes).
    pub rlimit_fsize_bytes: Option<u64>,
    /// Hard/soft `RLIMIT_NOFILE` cap (prevents fd exhaustion while leaving room
    /// for std fds, control socket, sealed memfd rings, eventfds, and shared code).
    pub rlimit_nofile: Option<u64>,
    /// Optional `RLIMIT_CPU` cap in seconds (applied immediately if set).
    pub rlimit_cpu_secs: Option<u64>,
    /// Optional parent-delegated cgroup v2 directory (e.g. from `WEBSHO_CGROUP_DIR`)
    /// under which per-child `<dir>/sho-<pid>` sub-cgroups are created.
    pub cgroup_dir: Option<PathBuf>,
    /// `memory.max` cap in bytes written to the child cgroup when attached.
    pub cgroup_memory_max_bytes: Option<u64>,
    /// `pids.max` cap written to the child cgroup when attached.
    pub cgroup_pids_max: Option<u32>,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            mode: SandboxMode::BestEffort,
            enable_namespaces: true,
            rlimit_core_bytes: Some(0),
            rlimit_fsize_bytes: Some(0),
            rlimit_nofile: Some(128),
            rlimit_cpu_secs: None,
            cgroup_dir: None,
            cgroup_memory_max_bytes: Some(1024 * 1024 * 1024),
            cgroup_pids_max: Some(64),
        }
    }
}

/// Introspection report describing which Linux confinement layers are active
/// inside the child process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SandboxReport {
    pub dumpable_disabled: bool,
    pub no_new_privs: bool,
    pub rlimits_applied: bool,
    pub user_ns: bool,
    pub net_ns: bool,
    pub mount_ns: bool,
    pub ipc_ns: bool,
    pub cgroup_attached: bool,
    pub seccomp_active: bool,
    pub namespace_error: Option<String>,
    pub cgroup_error: Option<String>,
}

/// Sanitizes diagnostic strings for comma-separated `key=val` reports.
fn sanitize_kv_val(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            ',' | '\n' | '\r' => ' ',
            _ => c,
        })
        .collect()
}

impl SandboxReport {
    /// Formats active layers (and any BestEffort error diagnostics) as a
    /// compact comma-separated `key=val` summary suitable for IPC probes.
    pub fn format_kv(&self) -> String {
        let b = |v: bool| u8::from(v);
        let mut out = format!(
            "dumpable_disabled={},nnp={},rlimits={},user_ns={},net_ns={},mount_ns={},ipc_ns={},cgroup={},seccomp={}",
            b(self.dumpable_disabled),
            b(self.no_new_privs),
            b(self.rlimits_applied),
            b(self.user_ns),
            b(self.net_ns),
            b(self.mount_ns),
            b(self.ipc_ns),
            b(self.cgroup_attached),
            b(self.seccomp_active),
        );
        if let Some(ref err) = self.namespace_error {
            out.push_str(",ns_err=");
            out.push_str(&sanitize_kv_val(err));
        }
        if let Some(ref err) = self.cgroup_error {
            out.push_str(",cgroup_err=");
            out.push_str(&sanitize_kv_val(err));
        }
        out
    }
}

/// RAII guard removing a per-child cgroup v2 directory `<cgroup_dir>/sho-<pid>`
/// once the child process has been reaped.
pub struct ChildCgroupGuard {
    path: PathBuf,
}

impl ChildCgroupGuard {
    /// Returns the filesystem path of the created child cgroup directory.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ChildCgroupGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.path);
    }
}

/// Lowers `resource` to `min(desired, current_hard)` so unprivileged children
/// never fail with `EPERM` when an outer container already set a tighter limit.
fn lower_rlimit(resource: libc::__rlimit_resource_t, desired: u64) -> io::Result<()> {
    let mut cur = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `cur` is a valid writable `libc::rlimit`.
    if unsafe { libc::getrlimit(resource, &raw mut cur) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let clamped = desired.min(cur.rlim_max);
    let next = libc::rlimit {
        rlim_cur: clamped.min(cur.rlim_cur),
        rlim_max: clamped,
    };
    // SAFETY: `next` is a valid `libc::rlimit` with `rlim_cur <= rlim_max <= cur.rlim_max`.
    if unsafe { libc::setrlimit(resource, &raw const next) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Drops all Linux capabilities (bounding, ambient, effective, permitted,
/// inheritable) for the calling thread after entering a user namespace so the
/// child holds zero privileges inside its namespace even without seccomp.
fn drop_all_capabilities() -> Result<(), String> {
    #[repr(C)]
    struct CapUserHeader {
        version: u32,
        pid: i32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CapUserData {
        effective: u32,
        permitted: u32,
        inheritable: u32,
    }
    const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;
    const PR_CAPBSET_DROP: libc::c_int = 24;
    const PR_CAP_AMBIENT: libc::c_int = 47;
    const PR_CAP_AMBIENT_CLEAR_ALL: libc::c_ulong = 4;

    for cap in 0..64usize {
        // SAFETY: `PR_CAPBSET_DROP` takes only scalar arguments.
        let rc = unsafe { libc::prctl(PR_CAPBSET_DROP, cap, 0, 0, 0) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINVAL) {
                break;
            }
        }
    }
    // SAFETY: `PR_CAP_AMBIENT_CLEAR_ALL` takes only scalar arguments.
    let _ = unsafe { libc::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) };

    let mut hdr = CapUserHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let mut data = [CapUserData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    // SAFETY: `hdr` and `data` match Linux's `_LINUX_CAPABILITY_VERSION_3` ABI
    // (`__user_cap_header_struct` and 2x `__user_cap_data_struct`).
    if unsafe { libc::syscall(libc::SYS_capset, &raw mut hdr, data.as_mut_ptr()) } != 0 {
        return Err(format!("capset(0) failed: {}", io::Error::last_os_error()));
    }
    Ok(())
}

/// Attempts unprivileged namespace isolation (`user + net + mount + ipc`) for
/// the calling single-threaded process, followed by best-effort 1:1 unprivileged
/// `<uid> <uid> 1` UID/GID mapping and dropping all capabilities inside the new
/// user namespace.
///
/// Must run BEFORE `prctl(PR_SET_DUMPABLE, 0)` and `RLIMIT_FSIZE = 0`, because
/// Linux marks `/proc/self/*` root-owned once `PR_SET_DUMPABLE` is cleared.
///
/// Note on Ubuntu 24.04+ (`kernel.apparmor_restrict_unprivileged_userns = 1`):
/// `unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC)` still
/// succeeds and genuinely isolates all four namespaces, while AppArmor attaches
/// its `unprivileged_userns` profile which denies writing `/proc/self/setgroups`
/// and `/proc/self/uid_map` (`EACCES`/`EPERM`), leaving the renderer running
/// unprivileged as unmapped `overflowuid` (`65534`). Capabilities are still
/// explicitly cleared in both cases.
fn try_enter_namespaces() -> Result<(), String> {
    // SAFETY: `geteuid` and `getegid` are thread-safe scalar queries.
    let (uid, gid) = unsafe { (libc::geteuid(), libc::getegid()) };

    let flags = libc::CLONE_NEWUSER | libc::CLONE_NEWNET | libc::CLONE_NEWNS | libc::CLONE_NEWIPC;
    // SAFETY: `unshare` takes only bitmask flags; caller must be single-threaded
    // before invoking `CLONE_NEWUSER`.
    if unsafe { libc::unshare(flags) } != 0 {
        return Err(format!(
            "unshare(USER|NET|NS|IPC) failed: {}",
            io::Error::last_os_error()
        ));
    }

    // Best-effort 1:1 unprivileged UID/GID map (`<uid> <uid> 1`, never fake root).
    let _ = fs::write("/proc/self/setgroups", b"deny\n");
    let _ = fs::write("/proc/self/uid_map", format!("{uid} {uid} 1\n"));
    let _ = fs::write("/proc/self/gid_map", format!("{gid} {gid} 1\n"));

    // Clear all capabilities gained on `CLONE_NEWUSER` before returning.
    drop_all_capabilities()?;

    Ok(())
}

/// Applies all pre-`seccomp-bpf` OS confinement layers to the current (child)
/// process:
///
/// 1. Optional Linux namespaces (`user`, `net`, `mount`, `ipc`) — runs BEFORE
///    `PR_SET_DUMPABLE(0)` and `RLIMIT_FSIZE=0` so `/proc/self/*` uid/gid map
///    writes succeed whenever permitted; fails closed in [`SandboxMode::Strict`]
///    and records diagnostics in [`SandboxMode::BestEffort`] if `unshare` itself
///    is denied by host policy.
/// 2. `prctl(PR_SET_DUMPABLE, 0)` (blocks `ptrace` & `/proc/self/mem` snooping).
/// 3. Safe `rlimit` caps (`CORE`, `FSIZE`, `NOFILE`, optional `CPU`).
/// 4. `prctl(PR_SET_NO_NEW_PRIVS, 1)` (mandatory prerequisite for `seccomp-bpf`).
///
/// Must be called in the child process while single-threaded, BEFORE spawning
/// worker threads or reading any untrusted input.
pub fn apply_pre_seccomp_confinement(policy: &SandboxPolicy) -> Result<SandboxReport, String> {
    let mut report = SandboxReport::default();

    // 1. Opportunistic or strict Linux namespaces (before dumpable=0 / fsize=0).
    if policy.enable_namespaces {
        match try_enter_namespaces() {
            Ok(()) => {
                report.user_ns = true;
                report.net_ns = true;
                report.mount_ns = true;
                report.ipc_ns = true;
            }
            Err(err) => {
                if policy.mode == SandboxMode::Strict {
                    return Err(format!("strict sandbox requires namespaces: {err}"));
                }
                report.namespace_error = Some(err);
            }
        }
    }

    // 2. Disable dumpable flag (`PR_SET_DUMPABLE = 0`).
    // SAFETY: `PR_SET_DUMPABLE` takes only scalar arguments.
    if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
        return Err(format!(
            "prctl(PR_SET_DUMPABLE, 0) failed: {}",
            io::Error::last_os_error()
        ));
    }
    report.dumpable_disabled = true;

    // 3. Apply safe resource limits (never low RLIMIT_AS or per-UID RLIMIT_NPROC).
    if let Some(core) = policy.rlimit_core_bytes {
        lower_rlimit(libc::RLIMIT_CORE, core)
            .map_err(|e| format!("setrlimit(RLIMIT_CORE) failed: {e}"))?;
    }
    if let Some(fsize) = policy.rlimit_fsize_bytes {
        lower_rlimit(libc::RLIMIT_FSIZE, fsize)
            .map_err(|e| format!("setrlimit(RLIMIT_FSIZE) failed: {e}"))?;
    }
    if let Some(nofile) = policy.rlimit_nofile {
        lower_rlimit(libc::RLIMIT_NOFILE, nofile)
            .map_err(|e| format!("setrlimit(RLIMIT_NOFILE) failed: {e}"))?;
    }
    if let Some(cpu) = policy.rlimit_cpu_secs {
        lower_rlimit(libc::RLIMIT_CPU, cpu)
            .map_err(|e| format!("setrlimit(RLIMIT_CPU) failed: {e}"))?;
    }
    report.rlimits_applied = true;

    // 4. Permanently prevent privilege gain via `execve` and enable unprivileged `seccomp`.
    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes only scalar arguments.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(format!(
            "prctl(PR_SET_NO_NEW_PRIVS) failed: {}",
            io::Error::last_os_error()
        ));
    }
    report.no_new_privs = true;

    Ok(report)
}

/// Parent-side helper that attaches child `pid` to a dedicated sub-cgroup
/// `<cgroup_dir>/sho-<pid>` when `policy.cgroup_dir` is configured.
///
/// Writes `memory.max` and `pids.max` (when configured) and moves `pid` into
/// `cgroup.procs`. Returns `(Some(guard), None)` on success, `(None, Some(err))`
/// in [`SandboxMode::BestEffort`] on host permission/layout failure, or
/// `Err(err)` in [`SandboxMode::Strict`].
pub fn attach_child_cgroup(
    pid: u32,
    policy: &SandboxPolicy,
) -> Result<(Option<ChildCgroupGuard>, Option<String>), String> {
    let Some(base_dir) = &policy.cgroup_dir else {
        return Ok((None, None));
    };

    let res = (|| -> Result<ChildCgroupGuard, String> {
        let procs_parent = base_dir.join("cgroup.procs");
        if !procs_parent.exists() {
            return Err(format!(
                "cgroup_dir `{}` is not a cgroup v2 directory (missing cgroup.procs)",
                base_dir.display()
            ));
        }

        // Attempt to enable configured controllers in parent `cgroup.subtree_control`
        // before creating the child directory (succeeds when the parent cgroup has
        // no direct processes and delegates the required controllers).
        let mut need_ctrls = Vec::new();
        if policy.cgroup_memory_max_bytes.is_some() {
            need_ctrls.push("memory");
        }
        if policy.cgroup_pids_max.is_some() {
            need_ctrls.push("pids");
        }
        if !need_ctrls.is_empty() {
            let subtree_ctrl = base_dir.join("cgroup.subtree_control");
            let current = fs::read_to_string(&subtree_ctrl).unwrap_or_default();
            let missing: Vec<String> = need_ctrls
                .iter()
                .filter(|c| !current.split_ascii_whitespace().any(|tok| tok == **c))
                .map(|c| format!("+{c}"))
                .collect();
            if !missing.is_empty() {
                let _ = fs::write(&subtree_ctrl, format!("{}\n", missing.join(" ")));
            }
        }

        let child_dir = base_dir.join(format!("sho-{pid}"));
        fs::create_dir(&child_dir)
            .map_err(|e| format!("create child cgroup `{}` failed: {e}", child_dir.display()))?;
        let guard = ChildCgroupGuard {
            path: child_dir.clone(),
        };

        if let Some(mem_max) = policy.cgroup_memory_max_bytes {
            let mem_file = child_dir.join("memory.max");
            if !mem_file.exists() {
                return Err(format!(
                    "child cgroup `{}` missing memory.max (enable +memory in parent cgroup.subtree_control)",
                    child_dir.display()
                ));
            }
            fs::write(&mem_file, format!("{mem_max}\n"))
                .map_err(|e| format!("write memory.max failed: {e}"))?;
        }
        if let Some(pids_max) = policy.cgroup_pids_max {
            let pids_file = child_dir.join("pids.max");
            if !pids_file.exists() {
                return Err(format!(
                    "child cgroup `{}` missing pids.max (enable +pids in parent cgroup.subtree_control)",
                    child_dir.display()
                ));
            }
            fs::write(&pids_file, format!("{pids_max}\n"))
                .map_err(|e| format!("write pids.max failed: {e}"))?;
        }
        fs::write(child_dir.join("cgroup.procs"), format!("{pid}\n"))
            .map_err(|e| format!("write cgroup.procs failed: {e}"))?;
        Ok(guard)
    })();

    match res {
        Ok(guard) => Ok((Some(guard), None)),
        Err(err) => {
            if policy.mode == SandboxMode::Strict {
                Err(format!("strict sandbox cgroup attach failed: {err}"))
            } else {
                Ok((None, Some(err)))
            }
        }
    }
}

/// Queries `(prctl(PR_GET_DUMPABLE), RLIMIT_CORE.rlim_cur, RLIMIT_FSIZE.rlim_cur)`
/// for the calling process (useful for sandbox probe diagnostics).
pub fn query_current_confinement() -> (i32, u64, u64) {
    // SAFETY: `PR_GET_DUMPABLE` takes no pointers.
    let dumpable = unsafe { libc::prctl(libc::PR_GET_DUMPABLE, 0, 0, 0, 0) };
    let read_lim = |res: libc::__rlimit_resource_t| -> u64 {
        let mut lim = libc::rlimit {
            rlim_cur: u64::MAX,
            rlim_max: u64::MAX,
        };
        // SAFETY: `lim` is valid writable storage for `getrlimit`.
        if unsafe { libc::getrlimit(res, &raw mut lim) } == 0 {
            lim.rlim_cur
        } else {
            u64::MAX
        }
    };
    (
        dumpable,
        read_lim(libc::RLIMIT_CORE),
        read_lim(libc::RLIMIT_FSIZE),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_policy_defaults_and_report_format() {
        let p = SandboxPolicy::default();
        assert_eq!(p.mode, SandboxMode::BestEffort);
        assert!(p.enable_namespaces);
        assert_eq!(p.rlimit_core_bytes, Some(0));
        assert_eq!(p.rlimit_fsize_bytes, Some(0));
        assert_eq!(p.rlimit_nofile, Some(128));
        assert!(p.rlimit_cpu_secs.is_none());

        let rep = SandboxReport {
            dumpable_disabled: true,
            no_new_privs: true,
            rlimits_applied: true,
            seccomp_active: true,
            ..SandboxReport::default()
        };
        assert_eq!(
            rep.format_kv(),
            "dumpable_disabled=1,nnp=1,rlimits=1,user_ns=0,net_ns=0,mount_ns=0,ipc_ns=0,cgroup=0,seccomp=1"
        );

        let rep_err = SandboxReport {
            namespace_error: Some("eperm, blocked\nline2".to_owned()),
            cgroup_error: Some("missing memory.max".to_owned()),
            ..rep
        };
        assert!(rep_err.format_kv().contains(",ns_err=eperm  blocked line2"));
        assert!(
            rep_err
                .format_kv()
                .contains(",cgroup_err=missing memory.max")
        );
    }

    #[test]
    fn cgroup_attach_rejects_missing_controllers_in_strict_and_reports_in_best_effort() {
        let tmp =
            std::env::temp_dir().join(format!("shoken-sandbox-cgroup-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir tmp");

        // 1. Non-cgroup directory (missing cgroup.procs).
        let best_effort = SandboxPolicy {
            mode: SandboxMode::BestEffort,
            cgroup_dir: Some(tmp.clone()),
            ..SandboxPolicy::default()
        };
        let (guard, err) = attach_child_cgroup(std::process::id(), &best_effort)
            .expect("BestEffort must not hard-fail on non-cgroup dir");
        assert!(guard.is_none());
        assert!(err.is_some());

        let strict = SandboxPolicy {
            mode: SandboxMode::Strict,
            cgroup_dir: Some(tmp.clone()),
            ..SandboxPolicy::default()
        };
        assert!(
            attach_child_cgroup(std::process::id(), &strict).is_err(),
            "Strict mode must fail closed on invalid cgroup dir"
        );

        // 2. Directory with `cgroup.procs` present, but controllers NOT enabled
        //    so child `sho-<pid>` lacks `memory.max` / `pids.max`: MUST fail
        //    closed in Strict and report `cgroup_error` (cleaning up `sho-<pid>`)
        //    in BestEffort instead of silently skipping caps.
        fs::write(tmp.join("cgroup.procs"), b"").expect("create mock cgroup.procs");
        let child_path = tmp.join(format!("sho-{}", std::process::id()));

        let (guard2, err2) = attach_child_cgroup(std::process::id(), &best_effort)
            .expect("BestEffort returns error diagnostic");
        assert!(guard2.is_none());
        let msg = err2.expect("expected missing memory.max diagnostic");
        assert!(msg.contains("memory.max"), "unexpected error: {msg}");
        assert!(
            !child_path.exists(),
            "partial child cgroup directory must be cleaned up on failure"
        );

        let strict_res = attach_child_cgroup(std::process::id(), &strict);
        assert!(
            strict_res.is_err(),
            "Strict mode must fail closed when memory.max/pids.max are absent"
        );
        assert!(!child_path.exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
