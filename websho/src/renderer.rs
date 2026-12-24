//! Per-site `execve` child renderer process with Linux x86-64 `seccomp-bpf`
//! syscall allowlist for `websho`.
//!
//! Each top-level page navigation spawns a fresh `websho --internal-renderer-fd 3`
//! process with fresh ASLR, an empty environment (`env_clear()`), all file
//! descriptors `>= 4` closed via `close_range`, and a strict `seccomp-bpf`
//! filter installed BEFORE reading a single byte of untrusted HTML/CSS/JS.
//! All network, cookie, storage, console, font, image, and paint requests are
//! forwarded over the inherited `AF_UNIX` `SOCK_STREAM` socketpair (`fd 3`) to
//! the unsandboxed parent [`BrowserServiceBroker`].

use std::env;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use sho_abi::ring::{GuestCqe, RING_ECLOSED, RING_EPERM};
use sho_js::abi::{runtime_direct_eval_hook, runtime_eval_hook};
use sho_js::browser::boot_browser_host;
use sho_js::compiler::eval_script_source;
use sho_js::host::{HostIo, HostSqe, enter_host_io};
use sho_js::runtime::Runtime;
use sho_js::value::{JsThrow, JsValue};
use shoken::ServiceHandler;

const INTERNAL_FD_FLAG: &str = "--internal-renderer-fd";
const INTERNAL_FUEL_FLAG: &str = "--internal-renderer-fuel";

/// Maximum single IPC frame payload (64 MiB).
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

// Parent -> Child frame tags.
const TAG_BOOT: u8 = 1;
const TAG_EVAL: u8 = 2;
const TAG_SVC_REPLY: u8 = 3;
const TAG_PROBE_SANDBOX: u8 = 4;

// Child -> Parent frame tags.
const TAG_REPLY_VALUE: u8 = 10;
const TAG_REPLY_ERROR: u8 = 11;
const TAG_SVC_CALL: u8 = 12;

// Linux x86-64 seccomp-bpf constants.
const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
const SECCOMP_SET_MODE_FILTER: libc::c_ulong = 1;
const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
const SECCOMP_RET_ALLOW: u32 = 0x7FFF_0000;

const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_JSET: u16 = 0x40;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

const SECCOMP_DATA_NR_OFF: u32 = 0;
const SECCOMP_DATA_ARCH_OFF: u32 = 4;
const SECCOMP_DATA_ARG0_LO_OFF: u32 = 16;

/// Parses hidden internal renderer CLI flags (`--internal-renderer-fd <fd>`)
/// before `clap` runs. Returns `Some((fd, fuel_budget))` inside renderer children.
pub fn parse_internal_renderer_args() -> Option<(RawFd, u64)> {
    let args: Vec<String> = env::args().collect();
    let mut fd: Option<RawFd> = None;
    let mut fuel_budget: u64 = 0;
    let mut i = 1;
    while i < args.len() {
        if args[i] == INTERNAL_FD_FLAG {
            if let Some(val) = args.get(i + 1)
                && let Ok(parsed) = val.parse::<RawFd>()
            {
                fd = Some(parsed);
            }
            i += 2;
        } else if args[i] == INTERNAL_FUEL_FLAG {
            if let Some(val) = args.get(i + 1)
                && let Ok(parsed) = val.parse::<u64>()
            {
                fuel_budget = parsed;
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    fd.map(|f| (f, fuel_budget))
}

fn resolve_renderer_exe() -> Result<PathBuf, String> {
    if let Some(p) = env::var_os("WEBSHO_RENDERER_EXE").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    if let Some(p) = env::var_os("CARGO_BIN_EXE_websho").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    let cur = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    if cur.file_stem().and_then(|s| s.to_str()) == Some("websho") {
        return Ok(cur);
    }
    // Fallback for `cargo test --lib` where `current_exe()` is inside `target/<profile>/deps`
    // or `target/<profile>/build/.../out`.
    let mut dir = cur.parent();
    for _ in 0..5 {
        let Some(d) = dir else { break };
        let cand = d.join("websho");
        if cand.is_file() {
            return Ok(cand);
        }
        dir = d.parent();
    }
    Err(format!(
        "could not locate `websho` executable for renderer child (current_exe={})",
        cur.display()
    ))
}

fn poll_fd_event(fd: RawFd, events: libc::c_short, deadline: Option<Instant>) -> io::Result<bool> {
    loop {
        let timeout_ms: libc::c_int = match deadline {
            None => -1,
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return Ok(false);
                }
                let rem = dl.duration_since(now).as_millis();
                rem.clamp(1, i32::MAX as u128) as libc::c_int
            }
        };
        let mut pfd = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: `pfd` points to 1 initialized `pollfd` struct.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        return Ok(rc > 0);
    }
}

fn send_all_nosig(fd: RawFd, mut buf: &[u8], deadline: Option<Instant>) -> io::Result<()> {
    let flags = if deadline.is_some() {
        libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT
    } else {
        libc::MSG_NOSIGNAL
    };
    while !buf.is_empty() {
        // SAFETY: `fd` is a valid open `AF_UNIX` stream socket and `buf` is valid for reads.
        let rc = unsafe { libc::send(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len(), flags) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if deadline.is_some() && err.kind() == io::ErrorKind::WouldBlock {
                if !poll_fd_event(fd, libc::POLLOUT, deadline)? {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "renderer IPC send timed out",
                    ));
                }
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "renderer IPC socket closed",
            ));
        }
        buf = &buf[rc as usize..];
    }
    Ok(())
}

fn write_frame(fd: RawFd, tag: u8, payload: &[u8]) -> io::Result<()> {
    write_frame_deadline(fd, tag, payload, None)
}

fn write_frame_deadline(
    fd: RawFd,
    tag: u8,
    payload: &[u8],
    deadline: Option<Instant>,
) -> io::Result<()> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "IPC frame exceeds maximum size",
        ));
    }
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    send_all_nosig(fd, &hdr, deadline)?;
    send_all_nosig(fd, payload, deadline)
}

fn poll_readable(fd: RawFd, deadline: Option<Instant>) -> io::Result<bool> {
    poll_fd_event(fd, libc::POLLIN, deadline)
}

fn read_exact_deadline(fd: RawFd, mut dst: &mut [u8], deadline: Option<Instant>) -> io::Result<()> {
    while !dst.is_empty() {
        if deadline.is_some() && !poll_readable(fd, deadline)? {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "renderer IPC timed out",
            ));
        }
        // SAFETY: `fd` is a valid open stream socket and `dst` is writable.
        let rc = unsafe { libc::read(fd, dst.as_mut_ptr().cast::<libc::c_void>(), dst.len()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "renderer IPC closed",
            ));
        }
        dst = &mut dst[rc as usize..];
    }
    Ok(())
}

fn read_frame(fd: RawFd, deadline: Option<Instant>) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    read_exact_deadline(fd, &mut hdr, deadline)?;
    let tag = hdr[0];
    let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("renderer IPC frame too large ({len} bytes)"),
        ));
    }
    let mut payload = vec![0u8; len];
    read_exact_deadline(fd, &mut payload, deadline)?;
    Ok((tag, payload))
}

/// Parent-side handle to one jailed `websho` renderer child process.
pub struct RendererProcess {
    child: Child,
    sock: OwnedFd,
    fuel: Option<u64>,
}

impl RendererProcess {
    /// Spawns a fresh `execve` renderer child over a private `AF_UNIX`
    /// socketpair with empty environment and zero leaked parent fds.
    pub fn spawn(fuel: Option<u64>) -> Result<Self, String> {
        let exe = resolve_renderer_exe()?;

        let mut fds = [-1 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-element `c_int` array for `socketpair`.
        let rc = unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
                0,
                fds.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("socketpair failed: {}", io::Error::last_os_error()));
        }
        // SAFETY: `socketpair` succeeded and returned two owned fds.
        let parent_sock = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        // SAFETY: `socketpair` succeeded and returned two owned fds.
        let mut child_sock = unsafe { OwnedFd::from_raw_fd(fds[1]) };
        // Ensure `child_sock` is >= 3 so `Command`'s `Stdio::null()` dup2 onto
        // fds 0..=2 cannot clobber it before `pre_exec` runs.
        if child_sock.as_raw_fd() < 3 {
            // SAFETY: `child_sock` is a valid open fd; `F_DUPFD_CLOEXEC` returns a new fd >= 3.
            let dup = unsafe { libc::fcntl(child_sock.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
            if dup < 0 {
                return Err(format!(
                    "fcntl(F_DUPFD_CLOEXEC) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            // SAFETY: `dup` is a freshly duplicated owned fd >= 3.
            child_sock = unsafe { OwnedFd::from_raw_fd(dup) };
        }
        let child_raw = child_sock.as_raw_fd();

        let mut cmd = Command::new(&exe);
        cmd.env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .arg(INTERNAL_FD_FLAG)
            .arg("3");
        if let Some(budget) = fuel {
            cmd.arg(INTERNAL_FUEL_FLAG).arg(budget.max(1).to_string());
        }

        // SAFETY: `pre_exec` runs only async-signal-safe syscalls (`dup2`,
        // `fcntl`, `close_range`/`close`) to expose `child_raw` solely on fd 3
        // and strip every other inherited descriptor before `execve`.
        unsafe {
            cmd.pre_exec(move || {
                if child_raw != 3 {
                    if libc::dup2(child_raw, 3) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                } else if libc::fcntl(3, libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
                let cr = libc::syscall(
                    libc::SYS_close_range,
                    4usize,
                    libc::c_uint::MAX as usize,
                    0usize,
                );
                if cr < 0 {
                    for fd in 4..1024 {
                        libc::close(fd);
                    }
                }
                Ok(())
            });
        }

        let child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn renderer `{}`: {e}", exe.display()))?;
        drop(child_sock);

        Ok(Self {
            child,
            sock: parent_sock,
            fuel,
        })
    }

    /// Sends the framed browser boot configuration (`REQ_BROWSER_HOST` KV body).
    pub fn boot(
        &mut self,
        boot_kv_payload: &[u8],
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<(), String> {
        let boot_started = Instant::now();
        let reply = self.exchange(TAG_BOOT, boot_kv_payload, broker, timeout)?;
        if reply != "ok" {
            return Err(format!("browser boot failed: {reply}"));
        }
        // Apply the hard kernel `RLIMIT_CPU` backstop from the trusted parent
        // AFTER trusted platform boot completes so slow debug/overflow Cranelift
        // boot never trips `SIGXCPU` before page JS executes.
        if let Some(budget) = self.fuel {
            let fuel_secs = (budget / 100_000_000).clamp(1, 3600);
            let used_secs = read_proc_cpu_secs(self.child.id())
                .unwrap_or_else(|| boot_started.elapsed().as_secs().saturating_add(1));
            let cur = used_secs.saturating_add(fuel_secs).saturating_add(1);
            let lim = libc::rlimit {
                rlim_cur: cur,
                rlim_max: cur.saturating_add(1),
            };
            // SAFETY: `self.child` is a live child process owned by this parent and
            // `lim` is a valid `libc::rlimit` struct for `RLIMIT_CPU`.
            let rc = unsafe {
                libc::prlimit(
                    self.child.id() as libc::pid_t,
                    libc::RLIMIT_CPU,
                    &raw const lim,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                self.kill_and_reap();
                return Err(format!(
                    "prlimit(RLIMIT_CPU) on renderer failed: {}",
                    io::Error::last_os_error()
                ));
            }
        }
        Ok(())
    }

    /// Evaluates UTF-8 JS `script` inside the jailed renderer child, servicing
    /// any synchronous `SVC_BROWSER_*` broker calls along the way.
    pub fn eval(
        &mut self,
        script: &str,
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        self.exchange(TAG_EVAL, script.as_bytes(), broker, timeout)
    }

    /// Probes the jailed child's `seccomp-bpf` filter (`openat`, `socket`,
    /// `fork`, env count) for end-to-end containment verification.
    pub fn probe_sandbox(
        &mut self,
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        self.exchange(TAG_PROBE_SANDBOX, &[], broker, timeout)
    }

    fn exchange(
        &mut self,
        tag: u8,
        payload: &[u8],
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        let fd = self.sock.as_raw_fd();
        if let Err(e) = write_frame_deadline(fd, tag, payload, Some(deadline)) {
            if e.kind() == io::ErrorKind::TimedOut {
                self.kill_and_reap();
                return Err(format!(
                    "browser script timed out after {} ms",
                    timeout.as_millis()
                ));
            }
            return Err(self.format_termination(&format!("send failed: {e}")));
        }

        let mut svc_resp = Vec::new();
        loop {
            match read_frame(fd, Some(deadline)) {
                Ok((TAG_SVC_CALL, req)) => {
                    svc_resp.clear();
                    broker.call(&req, &mut svc_resp);
                    if let Err(e) =
                        write_frame_deadline(fd, TAG_SVC_REPLY, &svc_resp, Some(deadline))
                    {
                        if e.kind() == io::ErrorKind::TimedOut {
                            self.kill_and_reap();
                            return Err(format!(
                                "browser script timed out after {} ms",
                                timeout.as_millis()
                            ));
                        }
                        return Err(self.format_termination(&format!("broker reply failed: {e}")));
                    }
                }
                Ok((TAG_REPLY_VALUE, body)) => {
                    return Ok(String::from_utf8_lossy(&body).into_owned());
                }
                Ok((TAG_REPLY_ERROR, body)) => {
                    return Err(String::from_utf8_lossy(&body).into_owned());
                }
                Ok((other, _)) => {
                    self.kill_and_reap();
                    return Err(format!("unexpected renderer IPC tag {other}"));
                }
                Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                    self.kill_and_reap();
                    return Err(format!(
                        "browser script timed out after {} ms",
                        timeout.as_millis()
                    ));
                }
                Err(e) => {
                    return Err(self.format_termination(&e.to_string()));
                }
            }
        }
    }

    fn format_termination(&mut self, cause: &str) -> String {
        // Check whether the child has already exited (e.g. `SIGXCPU` or crash)
        // before sending `SIGKILL` so we preserve its true termination signal
        // while guaranteeing `wait()` never deadlocks on a live/malicious child.
        let status = match self.child.try_wait() {
            Ok(Some(st)) => Ok(st),
            _ => {
                let _ = self.child.kill();
                self.child.wait()
            }
        };
        let status_desc = match status {
            Ok(st) => {
                if st.signal() == Some(libc::SIGXCPU) {
                    "OutOfFuel (SIGXCPU)".to_owned()
                } else {
                    format!("{st}")
                }
            }
            Err(_) => "unknown status".to_owned(),
        };
        format!("browser renderer terminated ({cause}): {status_desc}")
    }

    /// Terminates and reaps the child renderer process immediately.
    pub fn kill_and_reap(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for RendererProcess {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

// ---------------------------------------------------------------------------
// Child renderer process (runs strictly after seccomp-bpf installation)
// ---------------------------------------------------------------------------

struct RendererHostIo {
    ipc_fd: RawFd,
}

impl HostIo for RendererHostIo {
    fn ring_enter(
        &mut self,
        _sqes: &[HostSqe],
        _cqes: &mut [GuestCqe],
        _min_complete: usize,
    ) -> i32 {
        RING_EPERM
    }

    fn ipc_call(&mut self, _handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
        if write_frame(self.ipc_fd, TAG_SVC_CALL, req).is_err() {
            return RING_ECLOSED;
        }
        match read_frame(self.ipc_fd, None) {
            Ok((TAG_SVC_REPLY, body)) => {
                resp.clear();
                resp.extend_from_slice(&body);
                resp.len() as i32
            }
            _ => RING_ECLOSED,
        }
    }

    fn ipc_send(&mut self, _handle: u32, _data: &[u8]) -> i32 {
        RING_EPERM
    }

    fn ipc_recv(&mut self, _handle: u32, _buf: &mut Vec<u8>) -> i32 {
        RING_EPERM
    }

    fn log(&mut self, _msg: &str) {}

    fn random_bytes(&mut self, dst: &mut [u8]) -> Result<(), i32> {
        let mut off = 0usize;
        while off < dst.len() {
            // SAFETY: `dst[off..]` is a valid writable byte slice.
            let rc = unsafe {
                libc::getrandom(
                    dst[off..].as_mut_ptr().cast::<libc::c_void>(),
                    dst.len() - off,
                    0,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(RING_EPERM);
            }
            off += rc as usize;
        }
        Ok(())
    }
}

const fn bpf_stmt(code: u16, k: u32) -> libc::sock_filter {
    libc::sock_filter {
        code,
        jt: 0,
        jf: 0,
        k,
    }
}

const fn bpf_jump(code: u16, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter { code, jt, jf, k }
}

/// Reads cumulative CPU seconds (`utime + stime`, rounded up) for `pid` from
/// Linux `/proc/<pid>/stat` so post-boot `RLIMIT_CPU` accounts for trusted boot.
fn read_proc_cpu_secs(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = stat.rsplit_once(')')?.1;
    let mut fields = after_comm.split_ascii_whitespace();
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    // SAFETY: `sysconf(_SC_CLK_TCK)` is a thread-safe query with no pointers.
    let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let ticks_per_sec = u64::try_from(clk_tck).ok().filter(|&v| v > 0)?;
    Some(utime.saturating_add(stime).div_ceil(ticks_per_sec))
}

/// Installs `PR_SET_NO_NEW_PRIVS` + strict Linux x86-64 `seccomp-bpf` syscall
/// allowlist blocking filesystem open/stat, sockets, `execve`, `fork`, `prctl`,
/// `io_uring`, and `ptrace` with `EPERM`.
fn install_renderer_seccomp() -> Result<(), String> {
    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes only scalar arguments.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(format!(
            "prctl(PR_SET_NO_NEW_PRIVS) failed: {}",
            io::Error::last_os_error()
        ));
    }

    const ALLOWED_SYSCALLS: &[libc::c_long] = &[
        // IPC & I/O on already-open fds only (no open/openat/socket/connect).
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_close,
        libc::SYS_fstat,
        libc::SYS_poll,
        libc::SYS_ppoll,
        libc::SYS_readv,
        libc::SYS_writev,
        libc::SYS_sendto,
        libc::SYS_recvfrom,
        libc::SYS_sendmsg,
        libc::SYS_recvmsg,
        libc::SYS_shutdown,
        // Memory & W^X JIT (CodeArena + VirtualSlab + Rust allocator).
        libc::SYS_mmap,
        libc::SYS_mprotect,
        libc::SYS_munmap,
        libc::SYS_brk,
        libc::SYS_mremap,
        libc::SYS_madvise,
        // Threads & synchronization (Cranelift background Tier-2 pool).
        libc::SYS_futex,
        libc::SYS_sched_yield,
        libc::SYS_sched_getaffinity,
        libc::SYS_getpid,
        libc::SYS_gettid,
        libc::SYS_set_robust_list,
        libc::SYS_rseq,
        // Signals & stack overflow guard.
        libc::SYS_rt_sigaction,
        libc::SYS_rt_sigprocmask,
        libc::SYS_rt_sigreturn,
        libc::SYS_sigaltstack,
        libc::SYS_tgkill,
        // Clocks & CSPRNG (`Date.now`, `performance.now`, `crypto.getRandomValues`).
        libc::SYS_clock_gettime,
        libc::SYS_clock_getres,
        libc::SYS_gettimeofday,
        libc::SYS_clock_nanosleep,
        libc::SYS_nanosleep,
        libc::SYS_getrandom,
        // Clean process/thread termination.
        libc::SYS_exit,
        libc::SYS_exit_group,
        libc::SYS_restart_syscall,
    ];

    let mut prog: Vec<libc::sock_filter> = Vec::with_capacity(ALLOWED_SYSCALLS.len() + 16);

    // 1. Verify architecture == AUDIT_ARCH_X86_64 (kill on mismatch).
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_ARCH_OFF));
    prog.push(bpf_jump(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0));
    prog.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));

    // 2. Load syscall number.
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_NR_OFF));

    // 3. Return ENOSYS for `clone3` so glibc falls back to `clone`, where we
    //    can enforce `CLONE_THREAD` (allowing threads while blocking `fork`).
    prog.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_clone3 as u32,
        0,
        1,
    ));
    prog.push(bpf_stmt(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | (libc::ENOSYS as u32),
    ));

    // 4. For `clone`, allow ONLY if `flags & CLONE_THREAD != 0`, else EPERM.
    let clone_check_idx = prog.len();
    prog.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_clone as u32,
        0,
        0, // patched below to jump past the clone check block
    ));
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_ARG0_LO_OFF));
    prog.push(bpf_jump(
        BPF_JMP | BPF_JSET | BPF_K,
        libc::CLONE_THREAD as u32,
        0,
        1,
    ));
    prog.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    prog.push(bpf_stmt(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    ));
    prog[clone_check_idx].jf = (prog.len() - clone_check_idx - 1) as u8;

    // 5. Unconditional allowlist checks.
    for (idx, &nr) in ALLOWED_SYSCALLS.iter().enumerate() {
        let remaining = (ALLOWED_SYSCALLS.len() - 1 - idx) as u8;
        // On match: jump to the shared `RET_ALLOW` right after the default `RET_ERRNO`.
        // Instructions after current: `remaining` JEQs + 1 default RET_ERRNO -> jt = remaining + 1.
        prog.push(bpf_jump(
            BPF_JMP | BPF_JEQ | BPF_K,
            nr as u32,
            remaining + 1,
            0,
        ));
    }

    // 6. Default deny with EPERM; shared ALLOW right after.
    prog.push(bpf_stmt(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    ));
    prog.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

    let fprog = libc::sock_fprog {
        len: u16::try_from(prog.len()).map_err(|_| "BPF program too long".to_owned())?,
        filter: prog.as_mut_ptr(),
    };
    // SAFETY: `fprog` points to a valid `sock_filter` array of length `fprog.len`
    // and `PR_SET_NO_NEW_PRIVS` was enabled above.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_seccomp,
            SECCOMP_SET_MODE_FILTER,
            0usize,
            &raw const fprog,
        )
    };
    if rc != 0 {
        return Err(format!(
            "seccomp(SECCOMP_SET_MODE_FILTER) failed: {}",
            io::Error::last_os_error()
        ));
    }
    Ok(())
}

fn run_sandbox_probe() -> String {
    // SAFETY: Probing forbidden `openat("/etc/passwd")` under seccomp; NUL-terminated path.
    let open_rc = unsafe { libc::openat(libc::AT_FDCWD, c"/etc/passwd".as_ptr(), libc::O_RDONLY) };
    let open_errno = if open_rc < 0 {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    } else {
        // SAFETY: Close unexpected fd if sandbox were broken.
        unsafe { libc::close(open_rc) };
        0
    };

    // SAFETY: Probing forbidden `socket(AF_INET, SOCK_STREAM, 0)` under seccomp.
    let sock_rc = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    let sock_errno = if sock_rc < 0 {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    } else {
        // SAFETY: Close unexpected fd if sandbox were broken.
        unsafe { libc::close(sock_rc) };
        0
    };

    // SAFETY: Probing forbidden `clone(SIGCHLD)` (non-CLONE_THREAD fork) under seccomp.
    let fork_rc = unsafe {
        libc::syscall(
            libc::SYS_clone,
            libc::SIGCHLD as usize,
            0usize,
            0usize,
            0usize,
            0usize,
        )
    };
    let fork_errno = if fork_rc < 0 {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    } else {
        if fork_rc == 0 {
            // SAFETY: Immediately exit unexpected child if fork were not blocked.
            unsafe { libc::_exit(0) };
        }
        0
    };

    let env_count = env::vars_os().count();
    let fmt_errno = |e: i32| -> &'static str {
        match e {
            libc::EPERM => "EPERM",
            0 => "ALLOWED",
            _ => "OTHER",
        }
    };
    format!(
        "openat={},socket={},fork={},env={env_count}",
        fmt_errno(open_errno),
        fmt_errno(sock_errno),
        fmt_errno(fork_errno)
    )
}

fn format_js_exception(rt: &mut Runtime) -> String {
    let exc = rt.pending_exception;
    rt.pending_exception = JsValue::UNDEFINED;
    let saved_sp = rt.shadow.sp();
    let pushed = rt.try_root_push(exc).is_some();
    let msg = format!("Error: {}", rt.format_display(exc));
    if pushed {
        rt.shadow.pop_to(saved_sp);
    }
    msg
}

/// Entrypoint for the jailed `websho --internal-renderer-fd <fd>` child process.
///
/// Installs `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` BEFORE reading any IPC frames
/// or initializing page state, then runs the native `shomado-js` browser loop.
pub fn run_renderer_child(ipc_fd: RawFd, fuel_budget: u64) -> ExitCode {
    if install_renderer_seccomp().is_err() {
        return ExitCode::FAILURE;
    }

    let _io = enter_host_io(Box::new(RendererHostIo { ipc_fd }));
    let mut rt = Box::new(Runtime::new());
    rt.eval_compiler = Some(runtime_eval_hook);
    rt.direct_eval_compiler = Some(runtime_direct_eval_hook);

    loop {
        let Ok((tag, payload)) = read_frame(ipc_fd, None) else {
            return ExitCode::SUCCESS;
        };
        match tag {
            TAG_BOOT => match boot_browser_host(&mut rt, &payload) {
                Ok(()) => {
                    if fuel_budget > 0 && rt.fuel_remaining == u64::MAX {
                        rt.fuel_remaining = fuel_budget;
                    }
                    if write_frame(ipc_fd, TAG_REPLY_VALUE, b"ok").is_err() {
                        return ExitCode::SUCCESS;
                    }
                }
                Err(JsThrow) => {
                    let msg = format_js_exception(&mut rt);
                    let _ = write_frame(ipc_fd, TAG_REPLY_ERROR, msg.as_bytes());
                }
            },
            TAG_EVAL => {
                let Ok(script) = std::str::from_utf8(&payload) else {
                    let _ = write_frame(ipc_fd, TAG_REPLY_ERROR, b"Error: invalid UTF-8 script");
                    continue;
                };
                match eval_script_source(&mut rt, script, false) {
                    Ok(val) => {
                        let saved_sp = rt.shadow.sp();
                        let pushed = rt.try_root_push(val).is_some();
                        let reply = match rt.run_event_loop() {
                            Ok(()) => Ok(rt.format_display(val)),
                            Err(JsThrow) => Err(format_js_exception(&mut rt)),
                        };
                        if pushed {
                            rt.shadow.pop_to(saved_sp);
                        }
                        match reply {
                            Ok(s) => {
                                if write_frame(ipc_fd, TAG_REPLY_VALUE, s.as_bytes()).is_err() {
                                    return ExitCode::SUCCESS;
                                }
                            }
                            Err(e) => {
                                if write_frame(ipc_fd, TAG_REPLY_ERROR, e.as_bytes()).is_err() {
                                    return ExitCode::SUCCESS;
                                }
                            }
                        }
                    }
                    Err(JsThrow) => {
                        let msg = format_js_exception(&mut rt);
                        let _ = rt.run_event_loop();
                        rt.pending_exception = JsValue::UNDEFINED;
                        if write_frame(ipc_fd, TAG_REPLY_ERROR, msg.as_bytes()).is_err() {
                            return ExitCode::SUCCESS;
                        }
                    }
                }
            }
            TAG_PROBE_SANDBOX => {
                let report = run_sandbox_probe();
                if write_frame(ipc_fd, TAG_REPLY_VALUE, report.as_bytes()).is_err() {
                    return ExitCode::SUCCESS;
                }
            }
            _ => {
                let _ = write_frame(ipc_fd, TAG_REPLY_ERROR, b"Error: unknown renderer IPC tag");
            }
        }
    }
}
