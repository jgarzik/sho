//! Per-site `execve` child renderer process with sealed `memfd` SPSC ring IPC,
//! `SCM_RIGHTS` brokered read-only [`SharedCodeMemfd`] sharing, holistic Linux
//! OS confinement (`shoken::sandbox`), and x86-64 `seccomp-bpf` syscall allowlist.
//!
//! Each top-level page navigation spawns a fresh `websho --internal-renderer-fd 3`
//! process with fresh ASLR, an empty environment (`env_clear()`), all file
//! descriptors `>= 4` closed via `close_range`, sealed `memfd` SPSC IPC rings
//! transferred via `SCM_RIGHTS`, `PR_SET_DUMPABLE(0)`, safe `setrlimit` caps,
//! opportunistic (or `--strict-sandbox` mandatory) Linux namespaces and
//! delegated cgroup v2 attachment, and a strict `seccomp-bpf` filter installed
//! BEFORE reading a single byte of untrusted HTML/CSS/JS.

use std::collections::HashMap;
use std::env;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use sho_abi::ring::{GuestCqe, RING_ECLOSED, RING_EPERM};
use sho_js::abi::{runtime_direct_eval_hook, runtime_eval_hook};
use sho_js::browser::boot_browser_host;
use sho_js::compiler::eval_script_source;
use sho_js::host::{HostIo, HostSqe, enter_host_io};
use sho_js::runtime::Runtime;
use sho_js::value::{JsThrow, JsValue};
use shoken::sandbox::{
    ChildCgroupGuard, SandboxMode, SandboxPolicy, SandboxReport, apply_pre_seccomp_confinement,
    attach_child_cgroup, query_current_confinement,
};
use shoken::{
    ChannelError, CodeCache, CodeCacheKey, Engine, Imports, Instance, InstanceConfig,
    OsProcessChannel, ServiceHandler, SharedCodeMemfd, Val, split_cached_pic_for_shared_memfd,
};

const INTERNAL_FD_FLAG: &str = "--internal-renderer-fd";
const INTERNAL_FUEL_FLAG: &str = "--internal-renderer-fuel";
const INTERNAL_STRICT_FLAG: &str = "--internal-renderer-strict";

/// Maximum single IPC frame payload (64 MiB).
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
/// Sealed `memfd` SPSC ring buffer capacity per direction (256 KiB).
const RING_CAPACITY_BYTES: usize = 256 * 1024;
/// Maximum single ring chunk (64 KiB); larger frames stream automatically.
const RING_MAX_CHUNK_BYTES: usize = 64 * 1024;

// Parent -> Child frame tags.
const TAG_BOOT: u8 = 1;
const TAG_EVAL: u8 = 2;
const TAG_SVC_REPLY: u8 = 3;
const TAG_PROBE_SANDBOX: u8 = 4;
const TAG_CODE_CACHE_HIT: u8 = 5;
const TAG_CODE_CACHE_MISS: u8 = 6;
const TAG_PROBE_SHARED_CODE: u8 = 7;

// Child -> Parent frame tags.
const TAG_READY: u8 = 9;
const TAG_REPLY_VALUE: u8 = 10;
const TAG_REPLY_ERROR: u8 = 11;
const TAG_SVC_CALL: u8 = 12;
const TAG_CODE_CACHE_GET_SHARED: u8 = 13;
const TAG_CODE_CACHE_GET_RAW: u8 = 14;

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
const SECCOMP_DATA_ARG1_LO_OFF: u32 = 24;
const SECCOMP_DATA_ARG1_HI_OFF: u32 = 28;

/// Internal CLI arguments parsed inside jailed renderer child processes.
#[derive(Clone, Copy, Debug)]
pub struct InternalRendererArgs {
    pub control_fd: RawFd,
    pub fuel_budget: u64,
    pub strict_sandbox: bool,
}

/// Parses hidden internal renderer CLI flags (`--internal-renderer-fd <fd>`)
/// before `clap` runs. Returns `Some(...)` inside renderer children.
pub fn parse_internal_renderer_args() -> Option<InternalRendererArgs> {
    let args: Vec<String> = env::args().collect();
    let mut fd: Option<RawFd> = None;
    let mut fuel_budget: u64 = 0;
    let mut strict_sandbox = false;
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
        } else if args[i] == INTERNAL_STRICT_FLAG {
            strict_sandbox = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    fd.map(|control_fd| InternalRendererArgs {
        control_fd,
        fuel_budget,
        strict_sandbox,
    })
}

/// Broker-owned read-only shared native code cache.
///
/// Untrusted renderer children NEVER write executable artifacts into this
/// cache. Only the trusted parent browser process compiles and seals verified
/// PIC artifacts into immutable [`SharedCodeMemfd`]s (`F_SEAL_WRITE |
/// F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`) and hands duplicated fds to
/// renderers over `SCM_RIGHTS` for zero-copy RX page sharing across processes.
type SharedPicMap = HashMap<[u8; 65], (SharedCodeMemfd, Vec<u8>)>;

#[derive(Default)]
pub struct BrokerCodeCache {
    shared_pics: Mutex<SharedPicMap>,
    raw_artifacts: Mutex<HashMap<[u8; 65], Vec<u8>>>,
}

impl BrokerCodeCache {
    /// Compiles and verifies `wasm_bytes` in the trusted parent broker, seals
    /// its PIC machine code into an immutable [`SharedCodeMemfd`], and caches
    /// it for read-only sharing across all renderer child processes.
    pub fn precompile_wasm(&self, wasm_bytes: &[u8]) -> Result<(), String> {
        struct CaptureCache {
            captured: Mutex<Option<([u8; 65], Vec<u8>)>>,
        }
        impl CodeCache for CaptureCache {
            fn hash_wasm(&self, bytes: &[u8]) -> [u8; 32] {
                let d = Sha256::digest(bytes);
                let mut out = [0u8; 32];
                out.copy_from_slice(&d);
                out
            }
            fn load(&self, _key: &CodeCacheKey) -> Option<Vec<u8>> {
                None
            }
            fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
                *self.captured.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some((key.to_key_bytes(), artifact.to_vec()));
            }
        }

        let capture = Arc::new(CaptureCache {
            captured: Mutex::new(None),
        });
        let engine = Engine::new().with_code_cache(capture.clone());
        let _ = engine
            .compile_optimized(wasm_bytes)
            .map_err(|e| format!("broker precompile_wasm failed: {e}"))?;
        let Some((key_bytes, raw)) = capture
            .captured
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        else {
            return Err("module did not emit a cacheable Cranelift PIC artifact".to_owned());
        };
        let Some((memfd, meta)) = split_cached_pic_for_shared_memfd(&raw) else {
            return Err("failed to seal PIC artifact into SharedCodeMemfd".to_owned());
        };
        self.shared_pics
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key_bytes, (memfd, meta));
        Ok(())
    }

    /// Inserts a trusted read-only raw artifact (e.g. `SNAT`/`SJSS` JS code).
    pub fn insert_raw_artifact(&self, key: &CodeCacheKey, artifact: Vec<u8>) {
        self.raw_artifacts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key.to_key_bytes(), artifact);
    }

    fn get_shared_pic(&self, key_bytes: &[u8; 65]) -> Option<(SharedCodeMemfd, Vec<u8>)> {
        let guard = self.shared_pics.lock().unwrap_or_else(|p| p.into_inner());
        let (memfd, meta) = guard.get(key_bytes)?;
        let dup = memfd.duplicate().ok()?;
        Some((dup, meta.clone()))
    }

    fn get_raw_artifact(&self, key_bytes: &[u8; 65]) -> Option<Vec<u8>> {
        self.raw_artifacts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key_bytes)
            .cloned()
    }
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

fn poll_fd_or_peer_hup(
    fd: RawFd,
    events: libc::c_short,
    peer_sock: Option<RawFd>,
    deadline: Option<Instant>,
) -> io::Result<bool> {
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
        let mut pfds = [
            libc::pollfd {
                fd,
                events,
                revents: 0,
            },
            libc::pollfd {
                fd: peer_sock.unwrap_or(-1),
                events: 0,
                revents: 0,
            },
        ];
        let nfds = if peer_sock.is_some() { 2 } else { 1 };
        // SAFETY: `pfds` points to `nfds` initialized `pollfd` structs.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Ok(false);
        }
        if pfds[0].revents != 0 {
            return Ok(true);
        }
        if peer_sock.is_some()
            && (pfds[1].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "renderer peer socket closed unexpectedly",
            ));
        }
    }
}

fn ring_send_chunk(
    tx: &OsProcessChannel,
    mut msg: Vec<u8>,
    peer_sock: Option<RawFd>,
    deadline: Option<Instant>,
) -> io::Result<()> {
    loop {
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "renderer memfd ring send timed out",
            ));
        }
        match tx.try_send(msg) {
            Ok(()) => return Ok(()),
            Err((ChannelError::Full, returned)) => {
                tx.arm_send_wait();
                match tx.try_send(returned) {
                    Ok(()) => return Ok(()),
                    Err((ChannelError::Full, r2)) => {
                        msg = r2;
                        if !poll_fd_or_peer_hup(
                            tx.space_eventfd(),
                            libc::POLLIN,
                            peer_sock,
                            deadline,
                        )? {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "renderer memfd ring send timed out",
                            ));
                        }
                        tx.drain_space_efd();
                    }
                    Err((ChannelError::Closed, _)) => {
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "renderer memfd ring closed",
                        ));
                    }
                    Err((err, _)) => return Err(io::Error::other(format!("{err:?}"))),
                }
            }
            Err((ChannelError::Closed, _)) => {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "renderer memfd ring closed",
                ));
            }
            Err((err, _)) => return Err(io::Error::other(format!("{err:?}"))),
        }
    }
}

fn ring_recv_chunk(
    rx: &OsProcessChannel,
    peer_sock: Option<RawFd>,
    deadline: Option<Instant>,
) -> io::Result<Vec<u8>> {
    loop {
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "renderer memfd ring recv timed out",
            ));
        }
        match rx.try_recv_bounded(RING_MAX_CHUNK_BYTES) {
            Ok(msg) => return Ok(msg),
            Err(ChannelError::Empty) => {
                rx.arm_recv_wait();
                match rx.try_recv_bounded(RING_MAX_CHUNK_BYTES) {
                    Ok(msg) => return Ok(msg),
                    Err(ChannelError::Empty) => {
                        if !poll_fd_or_peer_hup(
                            rx.data_eventfd(),
                            libc::POLLIN,
                            peer_sock,
                            deadline,
                        )? {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "renderer memfd ring recv timed out",
                            ));
                        }
                        rx.drain_data_efd();
                    }
                    Err(ChannelError::Closed) => {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "renderer memfd ring closed",
                        ));
                    }
                    Err(err) => return Err(io::Error::other(format!("{err:?}"))),
                }
            }
            Err(ChannelError::Closed) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "renderer memfd ring closed",
                ));
            }
            Err(err) => return Err(io::Error::other(format!("{err:?}"))),
        }
    }
}

fn write_ring_frame(
    tx: &OsProcessChannel,
    tag: u8,
    payload: &[u8],
    peer_sock: Option<RawFd>,
    deadline: Option<Instant>,
) -> io::Result<()> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "IPC frame exceeds maximum size",
        ));
    }
    let first_data_len = payload.len().min(RING_MAX_CHUNK_BYTES - 5);
    let mut first = Vec::with_capacity(5 + first_data_len);
    first.push(tag);
    first.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    first.extend_from_slice(&payload[..first_data_len]);
    ring_send_chunk(tx, first, peer_sock, deadline)?;

    let mut off = first_data_len;
    while off < payload.len() {
        let end = (off + RING_MAX_CHUNK_BYTES).min(payload.len());
        ring_send_chunk(tx, payload[off..end].to_vec(), peer_sock, deadline)?;
        off = end;
    }
    Ok(())
}

fn read_ring_frame(
    rx: &OsProcessChannel,
    peer_sock: Option<RawFd>,
    deadline: Option<Instant>,
) -> io::Result<(u8, Vec<u8>)> {
    let first = ring_recv_chunk(rx, peer_sock, deadline)?;
    if first.len() < 5 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "short renderer ring frame header",
        ));
    }
    let tag = first[0];
    let total_len = u32::from_le_bytes([first[1], first[2], first[3], first[4]]) as usize;
    if total_len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("renderer IPC frame too large ({total_len} bytes)"),
        ));
    }
    let initial_data = &first[5..];
    if initial_data.len() > total_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "renderer ring frame initial chunk exceeds declared length",
        ));
    }
    if initial_data.len() == total_len {
        return Ok((tag, initial_data.to_vec()));
    }
    let mut payload = Vec::with_capacity(total_len);
    payload.extend_from_slice(initial_data);
    while payload.len() < total_len {
        let chunk = ring_recv_chunk(rx, peer_sock, deadline)?;
        if chunk.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty renderer ring continuation chunk",
            ));
        }
        let rem = total_len - payload.len();
        if chunk.len() > rem {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "renderer ring continuation chunk overflow",
            ));
        }
        payload.extend_from_slice(&chunk);
    }
    Ok((tag, payload))
}

/// Parent-side handle to one jailed `websho` renderer child process.
pub struct RendererProcess {
    child: Child,
    control_sock: OwnedFd,
    p2c_ring: OsProcessChannel,
    c2p_ring: OsProcessChannel,
    code_cache: Arc<BrokerCodeCache>,
    fuel: Option<u64>,
    sandbox_report: String,
    cgroup_guard: Option<ChildCgroupGuard>,
}

impl RendererProcess {
    /// Spawns a fresh `execve` renderer child over a private `AF_UNIX`
    /// `SCM_RIGHTS` control socket + pair of sealed `memfd` SPSC rings,
    /// enforcing layered Linux confinement before returning.
    pub fn spawn(
        fuel: Option<u64>,
        strict_sandbox: bool,
        cgroup_dir: Option<PathBuf>,
        code_cache: Arc<BrokerCodeCache>,
    ) -> Result<Self, String> {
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

        let p2c_ring = OsProcessChannel::create(RING_CAPACITY_BYTES, RING_MAX_CHUNK_BYTES)
            .map_err(|e| format!("create p2c memfd ring failed: {e}"))?;
        let c2p_ring = OsProcessChannel::create(RING_CAPACITY_BYTES, RING_MAX_CHUNK_BYTES)
            .map_err(|e| format!("create c2p memfd ring failed: {e}"))?;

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
        if strict_sandbox {
            cmd.arg(INTERNAL_STRICT_FLAG);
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

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn renderer `{}`: {e}", exe.display()))?;
        drop(child_sock);

        // Optionally attach the child PID to a parent-delegated cgroup v2 directory.
        let policy = SandboxPolicy {
            mode: if strict_sandbox {
                SandboxMode::Strict
            } else {
                SandboxMode::BestEffort
            },
            cgroup_dir,
            ..SandboxPolicy::default()
        };
        let cgroup_guard = match attach_child_cgroup(child.id(), &policy) {
            Ok((guard, _err)) => guard,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };

        // Transfer both sealed `memfd` rings + `eventfd` doorbells via `SCM_RIGHTS`.
        if let Err(e) = p2c_ring
            .send_to_peer(parent_sock.as_raw_fd())
            .and_then(|()| c2p_ring.send_to_peer(parent_sock.as_raw_fd()))
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("SCM_RIGHTS ring handoff failed: {e}"));
        }

        // Wait for child to finish applying pre-seccomp confinement + seccomp-bpf.
        let startup_deadline = Some(Instant::now() + Duration::from_secs(10));
        let peer_fd = Some(parent_sock.as_raw_fd());
        let sandbox_report = match read_ring_frame(&c2p_ring, peer_fd, startup_deadline) {
            Ok((TAG_READY, body)) => {
                let mut rep = String::from_utf8_lossy(&body).into_owned();
                if cgroup_guard.is_some() {
                    rep = rep.replace("cgroup=0", "cgroup=1");
                }
                rep
            }
            Ok((TAG_REPLY_ERROR, body)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(String::from_utf8_lossy(&body).into_owned());
            }
            Ok((other, _)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("unexpected renderer startup tag {other}"));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("renderer confinement handshake failed: {e}"));
            }
        };

        Ok(Self {
            child,
            control_sock: parent_sock,
            p2c_ring,
            c2p_ring,
            code_cache,
            fuel,
            sandbox_report,
            cgroup_guard,
        })
    }

    /// Returns the child's startup confinement report (`key=val` summary).
    #[inline]
    pub fn sandbox_report(&self) -> &str {
        &self.sandbox_report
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
    /// any synchronous `SVC_BROWSER_*` broker calls and read-only `SharedCodeMemfd`
    /// lookups along the way.
    pub fn eval(
        &mut self,
        script: &str,
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        self.exchange(TAG_EVAL, script.as_bytes(), broker, timeout)
    }

    /// Probes the jailed child's `seccomp-bpf` filter, `PR_SET_DUMPABLE`,
    /// `rlimit`s, namespaces, and sealed `memfd` ring IPC.
    pub fn probe_sandbox(
        &mut self,
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        self.exchange(TAG_PROBE_SANDBOX, &[], broker, timeout)
    }

    /// Compiles and executes `wasm` inside the jailed renderer via its
    /// read-only broker `CodeCache` (`SharedCodeMemfd` over `SCM_RIGHTS`) and
    /// verifies seal immutability (`write`/`ftruncate`/`mprotect(RW)` denied).
    pub fn probe_shared_code_cache(
        &mut self,
        wasm: &[u8],
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        self.exchange(TAG_PROBE_SHARED_CODE, wasm, broker, timeout)
    }

    fn exchange(
        &mut self,
        tag: u8,
        payload: &[u8],
        broker: &mut dyn ServiceHandler,
        timeout: Duration,
    ) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        let peer_fd = Some(self.control_sock.as_raw_fd());
        if let Err(e) = write_ring_frame(&self.p2c_ring, tag, payload, peer_fd, Some(deadline)) {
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
            if Instant::now() >= deadline {
                self.kill_and_reap();
                return Err(format!(
                    "browser script timed out after {} ms",
                    timeout.as_millis()
                ));
            }
            match read_ring_frame(&self.c2p_ring, peer_fd, Some(deadline)) {
                Ok((TAG_SVC_CALL, req)) => {
                    svc_resp.clear();
                    broker.call(&req, &mut svc_resp);
                    if let Err(e) = write_ring_frame(
                        &self.p2c_ring,
                        TAG_SVC_REPLY,
                        &svc_resp,
                        peer_fd,
                        Some(deadline),
                    ) {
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
                Ok((TAG_CODE_CACHE_GET_SHARED, key_slice)) => {
                    let hit = <[u8; 65]>::try_from(key_slice.as_slice())
                        .ok()
                        .and_then(|k| self.code_cache.get_shared_pic(&k));
                    let send_res = match hit {
                        Some((memfd, meta)) => write_ring_frame(
                            &self.p2c_ring,
                            TAG_CODE_CACHE_HIT,
                            &meta,
                            peer_fd,
                            Some(deadline),
                        )
                        .and_then(|()| {
                            if !poll_fd_or_peer_hup(
                                self.control_sock.as_raw_fd(),
                                libc::POLLOUT,
                                None,
                                Some(deadline),
                            )? {
                                return Err(io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "control socket SCM_RIGHTS send timed out",
                                ));
                            }
                            memfd.send_to_peer(self.control_sock.as_raw_fd())
                        }),
                        None => write_ring_frame(
                            &self.p2c_ring,
                            TAG_CODE_CACHE_MISS,
                            &[],
                            peer_fd,
                            Some(deadline),
                        ),
                    };
                    if let Err(e) = send_res {
                        if e.kind() == io::ErrorKind::TimedOut {
                            self.kill_and_reap();
                            return Err(format!(
                                "browser script timed out after {} ms",
                                timeout.as_millis()
                            ));
                        }
                        return Err(self.format_termination(&format!(
                            "broker shared code cache reply failed: {e}"
                        )));
                    }
                }
                Ok((TAG_CODE_CACHE_GET_RAW, key_slice)) => {
                    let hit = <[u8; 65]>::try_from(key_slice.as_slice())
                        .ok()
                        .and_then(|k| self.code_cache.get_raw_artifact(&k));
                    let send_res = match hit {
                        Some(bytes) => write_ring_frame(
                            &self.p2c_ring,
                            TAG_CODE_CACHE_HIT,
                            &bytes,
                            peer_fd,
                            Some(deadline),
                        ),
                        None => write_ring_frame(
                            &self.p2c_ring,
                            TAG_CODE_CACHE_MISS,
                            &[],
                            peer_fd,
                            Some(deadline),
                        ),
                    };
                    if let Err(e) = send_res {
                        return Err(self.format_termination(&format!(
                            "broker raw code cache reply failed: {e}"
                        )));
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
        self.p2c_ring.close_sender();
        self.c2p_ring.close_receiver();
        let _ = self.child.kill();
        let _ = self.child.wait();
        // Drop cgroup guard only after the child has been reaped so `rmdir` succeeds.
        self.cgroup_guard = None;
    }
}

impl Drop for RendererProcess {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

// ---------------------------------------------------------------------------
// Child renderer process (runs strictly after confinement + seccomp-bpf)
// ---------------------------------------------------------------------------

struct ChildIpcClient {
    control_fd: RawFd,
    p2c_ring: OsProcessChannel,
    c2p_ring: OsProcessChannel,
}

impl ChildIpcClient {
    fn svc_call(&self, req: &[u8], resp: &mut Vec<u8>) -> i32 {
        let peer = Some(self.control_fd);
        if write_ring_frame(&self.c2p_ring, TAG_SVC_CALL, req, peer, None).is_err() {
            return RING_ECLOSED;
        }
        match read_ring_frame(&self.p2c_ring, peer, None) {
            Ok((TAG_SVC_REPLY, body)) => {
                resp.clear();
                resp.extend_from_slice(&body);
                resp.len() as i32
            }
            _ => RING_ECLOSED,
        }
    }

    fn fetch_shared_code(&self, key: &CodeCacheKey) -> Option<(SharedCodeMemfd, Vec<u8>)> {
        let peer = Some(self.control_fd);
        write_ring_frame(
            &self.c2p_ring,
            TAG_CODE_CACHE_GET_SHARED,
            &key.to_key_bytes(),
            peer,
            None,
        )
        .ok()?;
        match read_ring_frame(&self.p2c_ring, peer, None).ok()? {
            (TAG_CODE_CACHE_HIT, meta) => {
                let memfd = SharedCodeMemfd::recv_from_peer(self.control_fd).ok()?;
                Some((memfd, meta))
            }
            _ => None,
        }
    }

    fn fetch_raw_code(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
        let peer = Some(self.control_fd);
        write_ring_frame(
            &self.c2p_ring,
            TAG_CODE_CACHE_GET_RAW,
            &key.to_key_bytes(),
            peer,
            None,
        )
        .ok()?;
        match read_ring_frame(&self.p2c_ring, peer, None).ok()? {
            (TAG_CODE_CACHE_HIT, bytes) => Some(bytes),
            _ => None,
        }
    }
}

struct RendererHostIo {
    ipc: Arc<Mutex<ChildIpcClient>>,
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
        let guard = self.ipc.lock().unwrap_or_else(|p| p.into_inner());
        guard.svc_call(req, resp)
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

/// Strictly read-only child-side [`shoken::CodeCache`] backed by the parent
/// broker's sealed [`SharedCodeMemfd`] pool over `SCM_RIGHTS`.
///
/// `store()` is intentionally a no-op: untrusted renderers can never write
/// executable artifacts to disk or poison the shared code cache.
struct RendererBrokerCodeCache {
    ipc: Arc<Mutex<ChildIpcClient>>,
    main_thread: std::thread::ThreadId,
}

impl CodeCache for RendererBrokerCodeCache {
    fn hash_wasm(&self, wasm_bytes: &[u8]) -> [u8; 32] {
        let digest = Sha256::digest(wasm_bytes);
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
        // Only issue synchronous broker RPCs from the main renderer thread
        // (while the parent is guaranteed to be inside `exchange()`), preventing
        // background Tier-2 compiler threads from racing with parent commands
        // on the SPSC `p2c_ring`.
        if std::thread::current().id() != self.main_thread {
            return None;
        }
        let guard = self.ipc.lock().unwrap_or_else(|p| p.into_inner());
        guard.fetch_raw_code(key)
    }

    fn store(&self, _key: &CodeCacheKey, _artifact: &[u8]) {
        // Trust boundary: untrusted renderer never writes to shared cache.
    }

    fn load_shared_memfd(&self, key: &CodeCacheKey) -> Option<(SharedCodeMemfd, Vec<u8>)> {
        if std::thread::current().id() != self.main_thread {
            return None;
        }
        let guard = self.ipc.lock().unwrap_or_else(|p| p.into_inner());
        guard.fetch_shared_code(key)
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

/// Installs strict Linux x86-64 `seccomp-bpf` syscall allowlist blocking
/// filesystem open/stat, sockets, `execve`, `fork`, `prctl`, `io_uring`,
/// `ptrace`, and broad `fcntl` (allowing only read-only `fcntl(F_GET_SEALS)`
/// for verifying brokered `SharedCodeMemfd` seals) with `EPERM`.
fn install_renderer_seccomp() -> Result<(), String> {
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
        libc::SYS_preadv2,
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

    let mut prog: Vec<libc::sock_filter> = Vec::with_capacity(ALLOWED_SYSCALLS.len() + 24);

    // 1. Verify architecture == AUDIT_ARCH_X86_64 (kill on mismatch).
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_ARCH_OFF));
    prog.push(bpf_jump(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0));
    prog.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));

    // 2. Load syscall number.
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_NR_OFF));

    // 3. Return ENOSYS for `clone3` so glibc falls back to `clone`, where we
    //    enforce `CLONE_THREAD` (allowing threads while blocking `fork`).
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
        0,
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

    // 5. For `fcntl`, allow ONLY read-only `F_GET_SEALS` (arg1 == F_GET_SEALS,
    //    upper 32 bits == 0) so `SharedCodeMemfd::from_fd` / `CodeArena::from_shared_memfd`
    //    can verify kernel seals on broker-transferred fds; all other `fcntl` ops fail EPERM.
    let fcntl_check_idx = prog.len();
    prog.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::SYS_fcntl as u32,
        0,
        0,
    ));
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_ARG1_HI_OFF));
    prog.push(bpf_jump(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 3));
    prog.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, SECCOMP_DATA_ARG1_LO_OFF));
    prog.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        libc::F_GET_SEALS as u32,
        0,
        1,
    ));
    prog.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    prog.push(bpf_stmt(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    ));
    prog[fcntl_check_idx].jf = (prog.len() - fcntl_check_idx - 1) as u8;

    // 6. Unconditional allowlist checks.
    for (idx, &nr) in ALLOWED_SYSCALLS.iter().enumerate() {
        let remaining = (ALLOWED_SYSCALLS.len() - 1 - idx) as u8;
        prog.push(bpf_jump(
            BPF_JMP | BPF_JEQ | BPF_K,
            nr as u32,
            remaining + 1,
            0,
        ));
    }

    // 7. Default deny with EPERM; shared ALLOW right after.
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
    // and `PR_SET_NO_NEW_PRIVS` was enabled by `apply_pre_seccomp_confinement`.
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

fn run_sandbox_probe(report: &SandboxReport, pre_seccomp_limits: (i32, u64, u64)) -> String {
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

    // SAFETY: Probing forbidden `fcntl(3, F_DUPFD_CLOEXEC, 0)` under seccomp
    // (only `F_GET_SEALS` is permitted).
    let fcntl_rc = unsafe { libc::fcntl(3, libc::F_DUPFD_CLOEXEC, 0) };
    let fcntl_errno = if fcntl_rc < 0 {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    } else {
        // SAFETY: Close unexpected duplicated fd if sandbox were broken.
        unsafe { libc::close(fcntl_rc) };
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
    let (dumpable, rlim_core, rlim_fsize) = pre_seccomp_limits;
    format!(
        "openat={},socket={},fork={},fcntl_dup={},env={env_count},dumpable={dumpable},rlimit_core={rlim_core},rlimit_fsize={rlim_fsize},ipc=memfd_ring,{}",
        fmt_errno(open_errno),
        fmt_errno(sock_errno),
        fmt_errno(fork_errno),
        fmt_errno(fcntl_errno),
        report.format_kv(),
    )
}

fn run_shared_code_probe(
    wasm: &[u8],
    code_cache: Arc<RendererBrokerCodeCache>,
) -> Result<String, String> {
    // 1. Directly fetch the sealed `SharedCodeMemfd` via `CodeCache::load_shared_memfd`
    //    and verify kernel seals block `write`, `ftruncate`, and `mprotect(RW)`.
    let key =
        CodeCacheKey::for_cranelift(code_cache.hash_wasm(wasm), shoken::CompileConfig::default());
    let Some((memfd, _meta)) = code_cache.load_shared_memfd(&key) else {
        return Err("shared code cache miss".to_owned());
    };
    let one = [0x90u8; 1];
    // SAFETY: Adversarial probe verifying `write` fails on sealed `SharedCodeMemfd`
    // (denied by `F_SEAL_WRITE` -> `EPERM` or `RLIMIT_FSIZE=0` -> `EFBIG`).
    let w_rc = unsafe { libc::write(memfd.as_raw_fd(), one.as_ptr().cast(), 1) };
    let w_err = io::Error::last_os_error().raw_os_error();
    let w_ok = w_rc == -1 && matches!(w_err, Some(libc::EPERM | libc::EFBIG));
    // SAFETY: Adversarial probe verifying `mmap(PROT_READ | PROT_WRITE, MAP_SHARED)`
    // fails strictly with `EPERM` due to `F_SEAL_WRITE`.
    let rw_map = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            memfd.as_raw_fd(),
            0,
        )
    };
    let rw_map_denied = rw_map == libc::MAP_FAILED
        && io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    if rw_map != libc::MAP_FAILED {
        // SAFETY: Unmap unexpected writable mapping if kernel seal check were broken.
        unsafe {
            libc::munmap(rw_map, 4096);
        }
    }
    let arena = memfd
        .to_code_arena()
        .map_err(|e| format!("to_code_arena failed: {e}"))?;
    // SAFETY: Adversarial probe verifying `mprotect(RW)` fails on sealed `MAP_SHARED` RX mapping.
    let mp_rc = unsafe {
        libc::mprotect(
            arena.base() as *mut libc::c_void,
            4096,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    };
    let mp_denied = mp_rc == -1 && rw_map_denied;
    drop(arena);
    drop(memfd);

    // 2. Compile via `shoken::Engine::compile_optimized` backed by `code_cache`
    //    (maps sealed `SharedCodeMemfd` RX + runs `verify_x64_v3` fail-closed!)
    //    and execute exported `add(19, 23)`.
    let engine = Engine::new().with_code_cache(code_cache);
    let module = engine
        .compile_optimized(wasm)
        .map_err(|e| format!("compile_optimized failed: {e}"))?;
    let mut inst = Instance::instantiate(module, &Imports::new(), InstanceConfig::default())
        .map_err(|e| format!("instantiate failed: {e}"))?;
    let res = inst
        .call("add", &[Val::I32(19), Val::I32(23)])
        .map_err(|e| format!("call add failed: {e}"))?;
    let sum = match res.as_slice() {
        [Val::I32(v)] => *v,
        other => return Err(format!("unexpected add result: {other:?}")),
    };
    Ok(format!(
        "shared_hit=1,write_denied={},mprotect_rw_denied={},sum={sum}",
        u8::from(w_ok),
        u8::from(mp_denied),
    ))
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
/// Receives the sealed `memfd` SPSC IPC rings via `SCM_RIGHTS`, applies
/// pre-seccomp OS confinement (`PR_SET_DUMPABLE(0)`, safe `rlimit`s,
/// opportunistic/strict namespaces, `PR_SET_NO_NEW_PRIVS`) while single-threaded,
/// installs `seccomp-bpf` BEFORE reading any untrusted page input, and enters
/// the native `shomado-js` browser loop.
pub fn run_renderer_child(args: InternalRendererArgs) -> ExitCode {
    let Ok(p2c_ring) = OsProcessChannel::recv_from_peer(args.control_fd) else {
        return ExitCode::FAILURE;
    };
    let Ok(c2p_ring) = OsProcessChannel::recv_from_peer(args.control_fd) else {
        return ExitCode::FAILURE;
    };

    let policy = SandboxPolicy {
        mode: if args.strict_sandbox {
            SandboxMode::Strict
        } else {
            SandboxMode::BestEffort
        },
        ..SandboxPolicy::default()
    };
    // Ignore `SIGXFSZ` so `RLIMIT_FSIZE = 0` returns `EFBIG` instead of
    // terminating the process on any disallowed file-size-extending write.
    // SAFETY: Setting `SIG_IGN` disposition for `SIGXFSZ` takes only scalars.
    unsafe {
        libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
    }

    let peer_fd = Some(args.control_fd);
    let mut report = match apply_pre_seccomp_confinement(&policy) {
        Ok(r) => r,
        Err(err) => {
            let _ = write_ring_frame(&c2p_ring, TAG_REPLY_ERROR, err.as_bytes(), peer_fd, None);
            return ExitCode::FAILURE;
        }
    };
    // Snapshot live kernel dumpable & rlimit values BEFORE seccomp blocks `prctl`/`getrlimit`.
    let pre_seccomp_limits = query_current_confinement();

    if let Err(err) = install_renderer_seccomp() {
        let _ = write_ring_frame(&c2p_ring, TAG_REPLY_ERROR, err.as_bytes(), peer_fd, None);
        return ExitCode::FAILURE;
    }
    report.seccomp_active = true;

    if write_ring_frame(
        &c2p_ring,
        TAG_READY,
        report.format_kv().as_bytes(),
        peer_fd,
        None,
    )
    .is_err()
    {
        return ExitCode::FAILURE;
    }

    let ipc = Arc::new(Mutex::new(ChildIpcClient {
        control_fd: args.control_fd,
        p2c_ring,
        c2p_ring,
    }));
    let code_cache = Arc::new(RendererBrokerCodeCache {
        ipc: Arc::clone(&ipc),
        main_thread: std::thread::current().id(),
    });

    let _io = enter_host_io(Box::new(RendererHostIo {
        ipc: Arc::clone(&ipc),
    }));
    let mut rt = Box::new(Runtime::new());
    rt.eval_compiler = Some(runtime_eval_hook);
    rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
    rt.code_cache = Some(code_cache.clone());

    loop {
        let frame = {
            let guard = ipc.lock().unwrap_or_else(|p| p.into_inner());
            read_ring_frame(&guard.p2c_ring, peer_fd, None)
        };
        let Ok((tag, payload)) = frame else {
            return ExitCode::SUCCESS;
        };
        let send_reply = |rtag: u8, body: &[u8]| -> bool {
            let guard = ipc.lock().unwrap_or_else(|p| p.into_inner());
            write_ring_frame(&guard.c2p_ring, rtag, body, peer_fd, None).is_ok()
        };

        match tag {
            TAG_BOOT => match boot_browser_host(&mut rt, &payload) {
                Ok(()) => {
                    if args.fuel_budget > 0 && rt.fuel_remaining == u64::MAX {
                        rt.fuel_remaining = args.fuel_budget;
                    }
                    if !send_reply(TAG_REPLY_VALUE, b"ok") {
                        return ExitCode::SUCCESS;
                    }
                }
                Err(JsThrow) => {
                    let msg = format_js_exception(&mut rt);
                    let _ = send_reply(TAG_REPLY_ERROR, msg.as_bytes());
                }
            },
            TAG_EVAL => {
                let Ok(script) = std::str::from_utf8(&payload) else {
                    let _ = send_reply(TAG_REPLY_ERROR, b"Error: invalid UTF-8 script");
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
                                if !send_reply(TAG_REPLY_VALUE, s.as_bytes()) {
                                    return ExitCode::SUCCESS;
                                }
                            }
                            Err(e) => {
                                if !send_reply(TAG_REPLY_ERROR, e.as_bytes()) {
                                    return ExitCode::SUCCESS;
                                }
                            }
                        }
                    }
                    Err(JsThrow) => {
                        let msg = format_js_exception(&mut rt);
                        let _ = rt.run_event_loop();
                        rt.pending_exception = JsValue::UNDEFINED;
                        if !send_reply(TAG_REPLY_ERROR, msg.as_bytes()) {
                            return ExitCode::SUCCESS;
                        }
                    }
                }
            }
            TAG_PROBE_SANDBOX => {
                let summary = run_sandbox_probe(&report, pre_seccomp_limits);
                if !send_reply(TAG_REPLY_VALUE, summary.as_bytes()) {
                    return ExitCode::SUCCESS;
                }
            }
            TAG_PROBE_SHARED_CODE => {
                match run_shared_code_probe(&payload, Arc::clone(&code_cache)) {
                    Ok(summary) => {
                        if !send_reply(TAG_REPLY_VALUE, summary.as_bytes()) {
                            return ExitCode::SUCCESS;
                        }
                    }
                    Err(e) => {
                        if !send_reply(TAG_REPLY_ERROR, e.as_bytes()) {
                            return ExitCode::SUCCESS;
                        }
                    }
                }
            }
            _ => {
                let _ = send_reply(TAG_REPLY_ERROR, b"Error: unknown renderer IPC tag");
            }
        }
    }
}
