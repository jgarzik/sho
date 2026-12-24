//! Native in-process `shomado-js` session lifecycle (`NativeNodeSession`) and
//! top-level execution dispatch for `shojs`.

mod esm_repl;
mod test_runner;
mod wasi;
mod workers;

use std::io::{self, Write};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use sho_js::abi::{runtime_direct_eval_hook, runtime_eval_hook};
use sho_js::host::{HostIoGuard, enter_host_io};
use sho_js::modules::evaluate_module_entry;
use sho_js::node::{
    NodeBootConfig, check_syntax_request, eval_node_script_entry, install_node_host,
};
use sho_js::runtime::Runtime;
use sho_js::value::{JsThrow, JsValue};
use shoken::{CapTable, ChannelEndpoint, NativeRing, NativeRingCancelHandle, Rights};

use crate::cli::{BuiltinRegistry, CliError, InputType, WasiDirMap, detect_input_type};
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

/// Result of a native JavaScript session evaluation or bootstrap step.
pub(super) enum SessionOutcome {
    Exit { code: i32, body: String },
    Error(String),
    Value(String),
}

pub(super) fn outcome_to_exit_code(
    outcome: SessionOutcome,
    print_result: bool,
) -> Result<u8, CliError> {
    match outcome {
        SessionOutcome::Exit { code, body } => {
            if print_result && !body.is_empty() {
                write_stdout_line(&body);
            }
            Ok((code & 0xff) as u8)
        }
        SessionOutcome::Error(err) => Err(CliError::Guest(err)),
        SessionOutcome::Value(val) => {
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

/// Configuration for creating a native in-process Node.js session.
pub(super) struct NativeSessionConfig<'a> {
    pub(super) policy: &'a SandboxPolicy,
    pub(super) fuel: u64,
    pub(super) max_memory_pages: u32,
    pub(super) argv: Vec<String>,
    pub(super) exec_argv: Vec<String>,
    pub(super) cwd_override: Option<String>,
    pub(super) attach_stdio: bool,
    pub(super) stdio_override: Option<(RawFd, RawFd)>,
    pub(super) log_sink: Arc<dyn Fn(&str) + Send + Sync>,
    pub(super) conditions: Vec<String>,
    pub(super) active_workers: Arc<AtomicUsize>,
    pub(super) worker_parent_channels: Option<(ChannelEndpoint, ChannelEndpoint)>,
    pub(super) code_cache: Option<Arc<dyn shoken::CodeCache>>,
    pub(super) no_osr: bool,
    pub(super) no_strip_types: bool,
    pub(super) test_name_pattern: Option<String>,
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

/// Claims an inherited `NODE_CHANNEL_FD` `AF_UNIX` `SOCK_STREAM` IPC socketpair
/// descriptor (once per process for the main session), validates its socket type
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

fn format_exception_or_exit(rt: &mut Runtime, drain_loop_on_error: bool) -> SessionOutcome {
    if rt.is_exiting() {
        let code = rt.host_exit_code().unwrap_or(0);
        rt.pending_exception = JsValue::UNDEFINED;
        return SessionOutcome::Exit {
            code,
            body: "undefined".to_owned(),
        };
    }
    let exc = rt.pending_exception;
    rt.pending_exception = JsValue::UNDEFINED;
    let saved_sp = rt.shadow.sp();
    let pushed = rt.try_root_push(exc).is_some();
    if drain_loop_on_error {
        let _ = rt.run_event_loop();
        rt.pending_exception = JsValue::UNDEFINED;
    }
    let msg = format!("Error: {}", rt.format_display(exc));
    if pushed {
        rt.shadow.pop_to(saved_sp);
    }
    SessionOutcome::Error(msg)
}

/// Native in-process Node.js session owning a single-issuer [`NativeRing`],
/// [`Runtime`], and paired [`SharedServiceBroker`].
///
/// Must be constructed and driven on the same OS thread because `NativeRing`
/// uses `IORING_SETUP_SINGLE_ISSUER`.
pub(super) struct NativeNodeSession {
    rt: Option<Box<Runtime>>,
    io_guard: Option<HostIoGuard>,
    cancel_handle: NativeRingCancelHandle,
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

impl NativeNodeSession {
    pub(super) fn new(cfg: NativeSessionConfig<'_>) -> Result<Self, CliError> {
        let (evt_tx, evt_rx) = ChannelEndpoint::pair(64, 16 * 1024 * 1024);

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

        let ring = match NativeRing::new(caps, Some(cfg.log_sink)) {
            Ok(r) => r,
            Err(e) => {
                broker.shutdown();
                return Err(CliError::Runtime(format!(
                    "failed to initialize io_uring: {e}"
                )));
            }
        };

        let cancel_handle = ring.cancel_handle();
        let cancel_flag = cancel_handle.cancel_flag();
        let io_guard = enter_host_io(Box::new(ring));
        let mut rt = Box::new(Runtime::new());
        rt.eval_compiler = Some(runtime_eval_hook);
        rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
        rt.max_memory_bytes = (cfg.max_memory_pages as usize).saturating_mul(65_536);
        rt.fuel_remaining = cfg.fuel;
        rt.code_cache = cfg.code_cache;
        rt.external_cancel = Some(cancel_flag);

        Ok(Self {
            rt: Some(rt),
            io_guard: Some(io_guard),
            cancel_handle,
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

    pub(super) fn cancel_handle(&self) -> NativeRingCancelHandle {
        self.cancel_handle.clone()
    }

    fn build_boot_config(&self, params: &BootParams<'_>) -> NodeBootConfig {
        let mut dirs = Vec::with_capacity(self.dirs.len());
        let mut ro_dirs = Vec::new();
        for (h, path, writable) in &self.dirs {
            dirs.push((*h, path.clone()));
            if !writable {
                ro_dirs.push(*h);
            }
        }
        NodeBootConfig {
            svc_call: self.h_svc,
            evt_rx: self.h_evt_rx,
            parent_rx: self.h_parent_rx,
            parent_tx: self.h_parent_tx,
            ipc_fd: self.h_ipc_fd,
            ipc_serialization: self.ipc_serialization.clone(),
            worker_id: params.worker_id,
            worker_data_json: params.worker_data.map(str::to_owned),
            dirs,
            ro_dirs,
            conditions: params.conditions.to_vec(),
            preloads: params.preloads.to_vec(),
            exec_argv: self.exec_argv.clone(),
            sandbox_argv: self.sandbox_argv.clone(),
            entry_path: params.entry_path.map(str::to_owned),
            mode: params.mode.to_owned(),
            print_result: params.print_result,
            no_strip_types: self.no_strip_types,
            test_name_pattern: self.test_name_pattern.clone(),
        }
    }

    /// Installs the Node.js host bindings and runs any `--require` preloads.
    /// Returns `None` when ready to execute user code, or `Some(outcome)` on
    /// early exit or bootstrap error.
    pub(super) fn boot(&mut self, params: &BootParams<'_>) -> Option<SessionOutcome> {
        let cfg = self.build_boot_config(params);
        let rt = self.rt.as_mut().expect("runtime active");
        match install_node_host(rt, cfg) {
            Ok(()) => None,
            Err(JsThrow) if rt.is_exiting() => Some(SessionOutcome::Exit {
                code: rt.host_exit_code().unwrap_or(0),
                body: String::new(),
            }),
            Err(JsThrow) => Some(format_exception_or_exit(rt, false)),
        }
    }

    pub(super) fn check_syntax(
        &mut self,
        is_module: bool,
        path: &str,
        source: &str,
    ) -> Result<(), String> {
        let rt = self.rt.as_mut().expect("runtime active");
        check_syntax_request(rt, is_module, path, source)
    }

    pub(super) fn register_module(&mut self, spec: &str, source: &str) {
        let rt = self.rt.as_mut().expect("runtime active");
        let clean = rt.preprocess_source(source).to_owned();
        rt.module_sources.insert(spec.to_owned(), clean);
    }

    pub(super) fn run_module(&mut self, entry_spec: &str) -> SessionOutcome {
        let rt = self.rt.as_mut().expect("runtime active");
        match evaluate_module_entry(rt, entry_spec.trim()).and_then(|_| rt.run_event_loop()) {
            Ok(()) => match rt.host_exit_code() {
                Some(code) => SessionOutcome::Exit {
                    code,
                    body: "undefined".to_owned(),
                },
                None => SessionOutcome::Value("undefined".to_owned()),
            },
            Err(JsThrow) => format_exception_or_exit(rt, true),
        }
    }

    pub(super) fn eval_script(&mut self, script: &str) -> SessionOutcome {
        let rt = self.rt.as_mut().expect("runtime active");
        match eval_node_script_entry(rt, script) {
            Ok(val) => {
                let saved_sp = rt.shadow.sp();
                let pushed = rt.try_root_push(val).is_some();
                let outcome = match rt.run_event_loop() {
                    Ok(()) => {
                        let formatted = rt.format_display(val);
                        if let Some(code) = rt.host_exit_code() {
                            SessionOutcome::Exit {
                                code,
                                body: formatted,
                            }
                        } else {
                            SessionOutcome::Value(formatted)
                        }
                    }
                    Err(JsThrow) => format_exception_or_exit(rt, false),
                };
                if pushed {
                    rt.shadow.pop_to(saved_sp);
                }
                outcome
            }
            Err(JsThrow) => format_exception_or_exit(rt, true),
        }
    }
}

impl Drop for NativeNodeSession {
    fn drop(&mut self) {
        // 1. Drop `io_guard` (`NativeRing`) FIRST so all in-flight kernel
        //    `io_uring` DMA SQEs are cancelled and reaped BEFORE `Runtime`
        //    frees `NodeState`'s `PendingAsyncOp.buf` heap buffers.
        // 2. Drop `rt` (`Runtime`) next so all JS IPC handles are released.
        // 3. Shut down `broker` last so child worker threads unblock immediately.
        self.io_guard.take();
        self.rt.take();
        if let Some(broker) = self.broker.take() {
            broker.shutdown();
        }
    }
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
            run_js_script(path, script, false, opts)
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
            run_js_module(path, script, opts)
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
    entry_path: Option<&Path>,
    script: &str,
    print_result: bool,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let mut session = NativeNodeSession::new(NativeSessionConfig {
        policy: opts.policy,
        fuel: opts.fuel,
        max_memory_pages: opts.max_memory_pages,
        argv: opts.argv,
        exec_argv: opts.exec_argv.to_vec(),
        cwd_override: None,
        attach_stdio: true,
        stdio_override: None,
        log_sink: default_log_sink(),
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
    if let Some(early) = session.boot(&BootParams {
        worker_id: 0,
        worker_data: None,
        conditions: opts.conditions,
        preloads: opts.preloads,
        entry_path: entry_str.as_deref(),
        mode,
        print_result,
    }) {
        return outcome_to_exit_code(early, print_result);
    }

    let outcome = session.eval_script(script);
    outcome_to_exit_code(outcome, print_result)
}
