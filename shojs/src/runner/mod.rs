//! Domain lifecycle, unified RAII `NodeDomain` launcher, and top-level
//! execution dispatch for `shojs`.

mod esm_repl;
mod test_runner;
mod wasi;
mod workers;

use std::io::{self, Write};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use shoken::{
    CapTable, ChannelEndpoint, DomainHandle, DomainOutcome, DomainSpec, InstanceConfig, Kernel,
    Rights, Val,
};

use crate::cli::{BuiltinRegistry, CliError, InputType, JsModules, WasiDirMap, detect_input_type};
use crate::sandbox::SandboxPolicy;
use crate::service::{HostServiceBroker, SharedServiceBroker, WorkerSpawnCtx};

pub(crate) use self::esm_repl::collect_relative_esm_graph;
#[cfg(test)]
pub(crate) use self::esm_repl::{extract_relative_esm_specifiers, run_repl_io};
pub(crate) use self::esm_repl::{run_js_module, run_repl};
pub(crate) use self::test_runner::{check_js_syntax, run_test_suite};
pub(crate) use self::wasi::serve_wasi_http;
pub(crate) use self::workers::{WorkerSpawnRequest, spawn_worker_domain};

use self::wasi::{run_wasi_bytes, run_wasm_bytes};

/// Shared execution options for CLI script, module, WASM, and REPL entrypoints.
pub(crate) struct RunOptions<'a> {
    pub(crate) fuel: u64,
    pub(crate) max_memory_pages: u32,
    pub(crate) workers: usize,
    pub(crate) policy: &'a SandboxPolicy,
    pub(crate) argv: Vec<String>,
    pub(crate) exec_argv: &'a [String],
    pub(crate) conditions: &'a [String],
    pub(crate) preloads: &'a [String],
    pub(crate) code_cache: Option<Arc<dyn shoken::CodeCache>>,
    pub(crate) no_osr: bool,
    pub(crate) no_strip_types: bool,
    pub(crate) test_name_pattern: Option<&'a str>,
    pub(crate) wasi_dirs: &'a [WasiDirMap],
}

/// Writes a single line to stdout, ignoring `EPIPE` so closing a downstream
/// pipe (`shojs ... | head -n1`) terminates cleanly without panicking.
pub(crate) fn write_stdout_line(line: &str) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    if let Err(e) = writeln!(handle, "{line}")
        && e.kind() != io::ErrorKind::BrokenPipe
    {
        let _ = writeln!(io::stderr(), "stdout write error: {e}");
    }
}

pub(super) fn default_log_sink() -> Arc<dyn Fn(&str) + Send + Sync> {
    Arc::new(|line: &str| write_stdout_line(line))
}

/// Unified parsed guest reply over the `eval_ipc` output channel.
pub(super) enum GuestReply {
    Exit { code: i32, body: String },
    Error(String),
    Value(String),
}

pub(super) fn parse_guest_reply(reply: &[u8]) -> GuestReply {
    match sho_abi::session::decode_reply(reply) {
        Some(sho_abi::session::SessionReply::Exit { code, body }) => GuestReply::Exit {
            code,
            body: body.to_owned(),
        },
        Some(sho_abi::session::SessionReply::Error(err)) => GuestReply::Error(err.to_owned()),
        Some(sho_abi::session::SessionReply::Value(val)) => GuestReply::Value(val.to_owned()),
        None => GuestReply::Error(format!(
            "Error: malformed guest session reply ({} bytes)",
            reply.len()
        )),
    }
}

pub(super) fn encode_register_module_frame(spec: &str, source: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + spec.len() + source.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_REGISTER_MODULE,
    ));
    out.extend_from_slice(&(spec.len() as u32).to_le_bytes());
    out.extend_from_slice(spec.as_bytes());
    out.extend_from_slice(source.as_bytes());
    out
}

pub(super) fn encode_run_module_frame(spec: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + spec.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_RUN_MODULE,
    ));
    out.extend_from_slice(spec.as_bytes());
    out
}

pub(super) fn encode_eval_script_frame(script: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + script.len());
    out.extend_from_slice(&sho_abi::session::frame_header(
        sho_abi::session::REQ_EVAL_SCRIPT,
    ));
    out.extend_from_slice(script.as_bytes());
    out
}

pub(super) fn decode_guest_reply(reply: &[u8], print_result: bool) -> Result<u8, CliError> {
    match parse_guest_reply(reply) {
        GuestReply::Exit { code, body } => {
            if print_result && !body.is_empty() {
                write_stdout_line(&body);
            }
            Ok((code & 0xff) as u8)
        }
        GuestReply::Error(err) => Err(CliError::Guest(err)),
        GuestReply::Value(val) => {
            if print_result {
                write_stdout_line(&val);
            }
            Ok(0)
        }
    }
}

pub(super) fn validate_module_spec(spec: &str) -> Result<(), CliError> {
    if spec.contains(['\n', '\r', '\0']) {
        return Err(CliError::Config(format!(
            "module specifier contains disallowed control character: `{spec:?}`"
        )));
    }
    Ok(())
}

/// Configuration for launching a Node-compatible `shomado_js` guest domain.
pub(super) struct NodeDomainConfig<'a> {
    pub(super) kernel: Arc<Kernel>,
    pub(super) modules: JsModules,
    pub(super) policy: &'a SandboxPolicy,
    pub(super) fuel: u64,
    pub(super) max_memory_pages: u32,
    pub(super) argv: Vec<String>,
    pub(super) exec_argv: Vec<String>,
    pub(super) cwd_override: Option<String>,
    pub(super) attach_stdio: bool,
    pub(super) stdio_override: Option<(RawFd, RawFd)>,
    pub(super) in_slots: usize,
    pub(super) in_max_msg: usize,
    pub(super) out_slots: usize,
    pub(super) log_sink: Arc<dyn Fn(&str) + Send + Sync>,
    pub(super) unlimited_logs: bool,
    pub(super) conditions: Vec<String>,
    pub(super) active_workers: Arc<AtomicUsize>,
    pub(super) worker_parent_channels: Option<(ChannelEndpoint, ChannelEndpoint)>,
    pub(super) code_cache: Option<Arc<dyn shoken::CodeCache>>,
    pub(super) no_osr: bool,
    pub(super) no_strip_types: bool,
    pub(super) test_name_pattern: Option<String>,
}

pub(super) enum BootOutcome {
    Ready,
    EarlyExit(Result<u8, CliError>),
    ChannelClosed,
}

/// Claims an inherited `NODE_CHANNEL_FD` `AF_UNIX` `SOCK_STREAM` IPC socketpair
/// descriptor (once per process for the main domain), validates its socket type
/// so spoofed env vars cannot steal unrelated fds, and duplicates it with
/// `O_CLOEXEC` while closing the raw inherited descriptor.
fn claim_inherited_ipc_channel() -> Option<(OwnedFd, String)> {
    static CLAIMED: AtomicBool = AtomicBool::new(false);
    let fd_str = std::env::var("NODE_CHANNEL_FD").ok()?;
    let raw_fd: RawFd = fd_str.trim().parse().ok()?;
    if raw_fd < 3 {
        return None;
    }
    if CLAIMED.swap(true, Ordering::AcqRel) {
        return None;
    }
    // Validate that `raw_fd` is an actual open `AF_UNIX` `SOCK_STREAM` socket.
    let mut domain: libc::c_int = 0;
    let mut dom_len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: Read-only `getsockopt(SO_DOMAIN)` probe on candidate inherited fd.
    let rc_dom = unsafe {
        libc::getsockopt(
            raw_fd,
            libc::SOL_SOCKET,
            libc::SO_DOMAIN,
            (&raw mut domain).cast::<libc::c_void>(),
            &raw mut dom_len,
        )
    };
    let mut sock_type: libc::c_int = 0;
    let mut type_len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: Read-only `getsockopt(SO_TYPE)` probe on candidate inherited fd.
    let rc_type = unsafe {
        libc::getsockopt(
            raw_fd,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            (&raw mut sock_type).cast::<libc::c_void>(),
            &raw mut type_len,
        )
    };
    if rc_dom != 0 || rc_type != 0 || domain != libc::AF_UNIX || sock_type != libc::SOCK_STREAM {
        return None;
    }
    // Duplicate with `O_CLOEXEC` and close the raw inherited fd so grandchildren
    // never accidentally inherit the parent's IPC socket.
    // SAFETY: `F_DUPFD_CLOEXEC` on validated open socket fd `raw_fd`.
    let dup_fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 3) };
    if dup_fd < 0 {
        return None;
    }
    // SAFETY: Closing the original inherited fd after successful duplication.
    unsafe {
        libc::close(raw_fd);
    }
    // SAFETY: `dup_fd` is a fresh owned close-on-exec socket descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(dup_fd) };
    let mode = match std::env::var("NODE_CHANNEL_SERIALIZATION_MODE").as_deref() {
        Ok("advanced") => "advanced".to_owned(),
        _ => "json".to_owned(),
    };
    Some((owned, mode))
}

/// RAII wrapper around a running Node-compatible `shomado_js` guest domain and
/// its paired inline [`SharedServiceBroker`].
///
/// Dropping a `NodeDomain` without calling [`Self::finish`] (or
/// [`Self::into_parts`]) closes its input channel, cancels and joins the guest
/// domain (bounded), and shuts down the host service broker on the host thread
/// so early-return error paths never leak child workers or live domains.
pub(super) struct NodeDomain {
    in_tx: Option<ChannelEndpoint>,
    out_rx: Option<ChannelEndpoint>,
    domain: Option<DomainHandle>,
    broker: Option<SharedServiceBroker>,
    h_svc: u32,
    h_evt_rx: u32,
    h_parent_rx: u32,
    h_parent_tx: u32,
    h_ipc_fd: u32,
    ipc_serialization: String,
    exec_argv: Vec<String>,
    sandbox_argv: Vec<String>,
    dirs: Vec<(u32, String, bool)>,
    no_strip_types: bool,
    test_name_pattern: Option<String>,
}

pub(super) struct BootParams<'a> {
    pub(super) worker_id: u32,
    pub(super) worker_data: Option<&'a str>,
    pub(super) conditions: &'a [String],
    pub(super) preloads: &'a [String],
    pub(super) entry_path: Option<&'a str>,
    pub(super) mode: &'a str,
    pub(super) print_result: bool,
}

impl NodeDomain {
    pub(super) fn spawn(cfg: NodeDomainConfig<'_>) -> Result<Self, CliError> {
        let (in_tx, in_rx) = cfg.kernel.create_channel(cfg.in_slots, cfg.in_max_msg);
        let (out_tx, out_rx) = cfg.kernel.create_channel(cfg.out_slots, 4 * 1024 * 1024);
        let (evt_tx, evt_rx) = cfg.kernel.create_channel(64, 16 * 1024 * 1024);

        let mut caps = CapTable::new();
        caps.set_max_open_fds(4_096);
        let attach_host_stdio = cfg.attach_stdio && cfg.stdio_override.is_none();
        let dirs = cfg
            .policy
            .apply_to_caps(&mut caps, cfg.argv, attach_host_stdio)
            .map_err(CliError::Config)?;
        if let Some((out_fd, err_fd)) = cfg.stdio_override {
            let _ = caps.set_stdout_fd(out_fd);
            let _ = caps.set_stderr_fd(err_fd);
        }
        if let Some(cwd) = cfg.cwd_override {
            caps.set_cwd(cwd);
        }
        let h_in = caps
            .insert(in_rx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        let h_out = caps
            .insert(out_tx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        let h_evt_rx = caps
            .insert(evt_rx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;

        let is_worker = cfg.worker_parent_channels.is_some();
        let (h_parent_rx, h_parent_tx) = if let Some((prx, ptx)) = cfg.worker_parent_channels {
            let hr = caps
                .insert(prx)
                .map_err(|e| CliError::Runtime(e.to_string()))?
                .raw();
            let ht = caps
                .insert(ptx)
                .map_err(|e| CliError::Runtime(e.to_string()))?
                .raw();
            (hr, ht)
        } else {
            (0, 0)
        };

        let (h_ipc_fd, ipc_serialization) = if !is_worker
            && cfg.attach_stdio
            && let Some((ipc_fd, mode)) = claim_inherited_ipc_channel()
        {
            let h = caps
                .insert_pipe_fd(ipc_fd, Rights::FS_READ.union(Rights::FS_WRITE))
                .map_err(|e| CliError::Runtime(e.to_string()))?
                .raw();
            (h, mode)
        } else {
            (0, String::new())
        };

        let spawn_ctx = WorkerSpawnCtx {
            kernel: Arc::clone(&cfg.kernel),
            modules: cfg.modules.clone(),
            policy: cfg.policy.clone(),
            fuel: cfg.fuel,
            max_memory_pages: cfg.max_memory_pages,
            exec_argv: cfg.exec_argv.clone(),
            conditions: cfg.conditions,
            active_workers: cfg.active_workers,
            code_cache: cfg.code_cache.clone(),
            no_osr: cfg.no_osr,
            no_strip_types: cfg.no_strip_types,
        };
        let broker = SharedServiceBroker::new(
            HostServiceBroker::new(
                Instant::now(),
                cfg.policy.clone(),
                Some(spawn_ctx),
                Some(evt_tx),
            )
            .with_host_stdio(attach_host_stdio),
        );
        let h_svc = caps
            .insert_service(broker.clone(), 16 * 1024 * 1024, 16 * 1024 * 1024)
            .map_err(|e| CliError::Runtime(e.to_string()))?;

        let mut spec = DomainSpec::new(cfg.modules.js, "eval_ipc")
            .with_linked_module("unicode", cfg.modules.unicode)
            .with_linked_module("regexp", cfg.modules.regexp);
        for (bundle_id, loader, meta) in cfg.modules.node_bundles {
            spec = spec.with_lazy_precompiled_module(bundle_id, loader, meta);
        }
        if let Some(cache) = cfg.code_cache {
            spec = spec.with_code_cache(cache);
        }
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.log_sink = Some(cfg.log_sink);
        // Node.js-style CLI sessions routinely compile large user JS files (e.g.
        // WPT `testharness.js` or bundled libraries) whose inline-IC WASM output
        // exceeds the conservative micro-domain kernel defaults.
        spec.max_dynamic_modules = 4096;
        spec.max_dynamic_module_bytes = 16 * 1024 * 1024;
        spec.max_dynamic_code_bytes = 64 * 1024 * 1024;
        if cfg.unlimited_logs {
            spec.max_log_total_bytes = usize::MAX;
            spec.max_log_entries = usize::MAX;
        }
        spec.config = InstanceConfig {
            fuel_budget: cfg.fuel,
            background_osr: !cfg.no_osr,
            // Node.js apps and wasm2js bundles (e.g. libsodium-sumo) routinely
            // allocate >64 MiB buffers; pages are demand-allocated on Linux and
            // bounded by `--max-memory-mb` (default 1024 MiB = 16384 pages).
            max_memory_pages: cfg.max_memory_pages,
            ..spec.config
        };

        let domain = match cfg.kernel.spawn(spec) {
            Ok(h) => h,
            Err(e) => {
                broker.shutdown();
                return Err(CliError::Runtime(e.to_string()));
            }
        };

        Ok(Self {
            in_tx: Some(in_tx),
            out_rx: Some(out_rx),
            domain: Some(domain),
            broker: Some(broker),
            h_svc: h_svc.raw(),
            h_evt_rx: h_evt_rx.raw(),
            h_parent_rx,
            h_parent_tx,
            h_ipc_fd,
            ipc_serialization,
            exec_argv: cfg.exec_argv,
            sandbox_argv: cfg.policy.to_cli_args(),
            dirs,
            no_strip_types: cfg.no_strip_types,
            test_name_pattern: cfg.test_name_pattern,
        })
    }

    pub(super) fn boot_envelope(&self, params: &BootParams<'_>) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&sho_abi::session::frame_header(
            sho_abi::session::REQ_NODE_HOST,
        ));
        push_boot_kv(&mut out, "svc_call", &self.h_svc.to_string());
        push_boot_kv(&mut out, "evt_rx", &self.h_evt_rx.to_string());
        push_boot_kv(&mut out, "parent_rx", &self.h_parent_rx.to_string());
        push_boot_kv(&mut out, "parent_tx", &self.h_parent_tx.to_string());
        if self.h_ipc_fd != 0 {
            push_boot_kv(&mut out, "ipc_fd", &self.h_ipc_fd.to_string());
            push_boot_kv(&mut out, "ipc_serialization", &self.ipc_serialization);
        }
        push_boot_kv(&mut out, "worker_id", &params.worker_id.to_string());
        if let Some(wd) = params.worker_data {
            push_boot_kv(&mut out, "worker_data", wd);
        }
        for (h, path, writable) in &self.dirs {
            push_boot_kv(&mut out, "dir", &format!("{h}:{path}"));
            if !writable {
                push_boot_kv(&mut out, "ro_dir", &h.to_string());
            }
        }
        for c in params.conditions {
            push_boot_kv(&mut out, "cond", c);
        }
        for r in params.preloads {
            push_boot_kv(&mut out, "require", r);
        }
        for ea in &self.exec_argv {
            push_boot_kv(&mut out, "exec_arg", ea);
        }
        for sa in &self.sandbox_argv {
            push_boot_kv(&mut out, "sandbox_arg", sa);
        }
        if let Some(ep) = params.entry_path {
            push_boot_kv(&mut out, "entry", ep);
        }
        push_boot_kv(&mut out, "mode", params.mode);
        push_boot_kv(
            &mut out,
            "print",
            if params.print_result { "1" } else { "0" },
        );
        if self.no_strip_types {
            push_boot_kv(&mut out, "strip_types", "0");
        }
        if let Some(pat) = self.test_name_pattern.as_deref() {
            push_boot_kv(&mut out, "test_name_pattern", pat);
        }
        out
    }

    pub(super) fn send(&self, msg: Vec<u8>) -> Result<(), CliError> {
        self.in_tx
            .as_ref()
            .ok_or_else(|| CliError::Runtime("domain input channel already closed".to_owned()))?
            .send_blocking(msg)
            .map_err(|e| CliError::Runtime(format!("failed to send to guest domain: {e:?}")))
    }

    pub(super) fn recv(&self) -> Result<Vec<u8>, CliError> {
        self.out_rx
            .as_ref()
            .ok_or_else(|| CliError::Runtime("domain output channel already closed".to_owned()))?
            .recv_blocking()
            .map_err(|e| CliError::Runtime(format!("failed to receive from guest domain: {e:?}")))
    }

    pub(super) fn boot(
        &self,
        conditions: &[String],
        preloads: &[String],
        entry_path: Option<&str>,
        mode: &str,
        print_result: bool,
    ) -> Result<BootOutcome, CliError> {
        let env = self.boot_envelope(&BootParams {
            worker_id: 0,
            worker_data: None,
            conditions,
            preloads,
            entry_path,
            mode,
            print_result,
        });
        self.send(env)?;
        match self.recv() {
            Ok(boot_reply) => match parse_guest_reply(&boot_reply) {
                GuestReply::Exit { code, .. } => {
                    Ok(BootOutcome::EarlyExit(Ok((code & 0xff) as u8)))
                }
                GuestReply::Error(err) => Ok(BootOutcome::EarlyExit(Err(CliError::Guest(err)))),
                GuestReply::Value(_) => Ok(BootOutcome::Ready),
            },
            Err(_) => Ok(BootOutcome::ChannelClosed),
        }
    }

    /// Gracefully shuts down the domain by closing its input channel, joining
    /// the domain to completion, and shutting down the host service broker.
    pub(super) fn finish(mut self) -> (DomainOutcome, ChannelEndpoint) {
        self.in_tx.take();
        let outcome = self.domain.take().expect("domain present").join();
        if let Some(broker) = self.broker.take() {
            broker.shutdown();
        }
        let out_rx = self.out_rx.take().expect("out_rx present");
        (outcome, out_rx)
    }

    /// Finishes the domain and maps any trap into `CliError::Runtime`, or
    /// returns `on_ok` when the domain exited without trapping.
    pub(super) fn finish_with_trap_check(
        self,
        on_ok: Result<u8, CliError>,
    ) -> Result<u8, CliError> {
        let (outcome, _) = self.finish();
        match outcome.result {
            Ok(_) => on_ok,
            Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
        }
    }

    /// Splits a freshly spawned `NodeDomain` into its owned pieces for
    /// asynchronous worker management.
    pub(super) fn into_parts(
        mut self,
    ) -> (
        ChannelEndpoint,
        ChannelEndpoint,
        DomainHandle,
        SharedServiceBroker,
    ) {
        let in_tx = self.in_tx.take().expect("in_tx present");
        let out_rx = self.out_rx.take().expect("out_rx present");
        let domain = self.domain.take().expect("domain present");
        let broker = self.broker.take().expect("broker present");
        (in_tx, out_rx, domain, broker)
    }
}

impl Drop for NodeDomain {
    fn drop(&mut self) {
        self.in_tx.take();
        let exited = match self.domain.take() {
            Some(domain) => {
                domain.cancel();
                domain.join_timeout(Duration::from_secs(2)).is_ok()
            }
            None => true,
        };
        if let Some(broker) = self.broker.take()
            && exited
        {
            broker.shutdown();
        }
    }
}

fn push_boot_kv(out: &mut Vec<u8>, key: &str, val: &str) {
    out.extend_from_slice(&(key.len() as u32).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&(val.len() as u32).to_le_bytes());
    out.extend_from_slice(val.as_bytes());
}

pub(crate) fn run_bytes(
    builtins: &BuiltinRegistry,
    explicit_type: Option<InputType>,
    path: Option<&Path>,
    bytes: &[u8],
    wasm_func: &str,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    match detect_input_type(explicit_type, path, bytes) {
        InputType::Wasm => {
            if shoken::component::is_component_binary(bytes) {
                let comp = shoken::component::decode_component(bytes)
                    .map_err(|e| CliError::Runtime(e.to_string()))?;
                let plan = comp
                    .encode_plan()
                    .map_err(|e| CliError::Runtime(e.to_string()))?;
                let wasi_mod = builtins.resolve("wasi")?;
                let export = if wasm_func == "_start" { "" } else { wasm_func };
                return run_wasi_bytes(wasi_mod, 1, export, &plan, opts);
            }
            if shoken::component::is_core_wasi_preview1(bytes) {
                let wasi_mod = builtins.resolve("wasi")?;
                return run_wasi_bytes(wasi_mod, 0, wasm_func, bytes, opts);
            }
            if !opts.wasi_dirs.is_empty() {
                return Err(CliError::Config(
                    "--dir is only supported when running WASI or Component Model .wasm binaries"
                        .to_owned(),
                ));
            }
            run_wasm_bytes(bytes, wasm_func, opts.fuel, opts.workers, opts.code_cache)?;
            Ok(0)
        }
        InputType::Js | InputType::Commonjs => {
            if !opts.wasi_dirs.is_empty() {
                return Err(CliError::Config(
                    "--dir is only supported when running WASI or Component Model .wasm binaries"
                        .to_owned(),
                ));
            }
            let script = std::str::from_utf8(bytes)
                .map_err(|e| CliError::Io(format!("script is not valid UTF-8: {e}")))?;
            let modules = builtins.resolve_js_modules()?;
            run_js_script(modules, path, script, false, opts)
        }
        InputType::Module => {
            if !opts.wasi_dirs.is_empty() {
                return Err(CliError::Config(
                    "--dir is only supported when running WASI or Component Model .wasm binaries"
                        .to_owned(),
                ));
            }
            let script = std::str::from_utf8(bytes)
                .map_err(|e| CliError::Io(format!("module is not valid UTF-8: {e}")))?;
            let modules = builtins.resolve_js_modules()?;
            run_js_module(modules, path, script, opts)
        }
    }
}

pub(crate) struct BrokerShutdownGuard(pub(super) Option<SharedServiceBroker>);
impl Drop for BrokerShutdownGuard {
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            b.shutdown();
        }
    }
}

pub(crate) fn run_js_script(
    modules: JsModules,
    entry_path: Option<&Path>,
    script: &str,
    print_result: bool,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let script_frame = encode_eval_script_frame(script);
    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        max_memory_pages: opts.max_memory_pages,
        argv: opts.argv,
        exec_argv: opts.exec_argv.to_vec(),
        cwd_override: None,
        attach_stdio: true,
        stdio_override: None,
        in_slots: 8,
        in_max_msg: script_frame.len().max(128 * 1024),
        out_slots: 8,
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
        no_strip_types: opts.no_strip_types,
        test_name_pattern: opts.test_name_pattern.map(str::to_owned),
    })?;

    let entry_str = entry_path.map(|p| p.to_string_lossy().into_owned());
    let mode = if entry_path.is_some() {
        "commonjs"
    } else {
        "script"
    };
    match domain.boot(
        opts.conditions,
        opts.preloads,
        entry_str.as_deref(),
        mode,
        print_result,
    )? {
        BootOutcome::Ready => {}
        BootOutcome::EarlyExit(early) => return domain.finish_with_trap_check(early),
        BootOutcome::ChannelClosed => {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain exited unexpectedly during bootstrap".to_owned(),
            )));
        }
    }

    domain.send(script_frame)?;
    let (outcome, out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                decode_guest_reply(&reply, print_result)
            } else {
                Ok(0)
            }
        }
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}
