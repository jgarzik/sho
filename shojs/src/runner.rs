//! Domain lifecycle, unified RAII `NodeDomain` launcher, ESM graph bundler,
//! REPL loop, and `node:worker_threads` domain spawner for `shojs`.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use shoken::{
    CapTable, ChannelEndpoint, DomainHandle, DomainOutcome, DomainSpec, Engine, InstanceConfig,
    Kernel, Val,
};

use crate::cli::{
    BuiltinRegistry, CliError, InputType, JsModules, WasiDirMap, build_node_argv, detect_input_type,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};
use crate::service::{
    ActiveWorkerLease, EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, HostServiceBroker,
    SharedServiceBroker, WorkerSpawnCtx,
};

/// Shared execution options for CLI script, module, WASM, and REPL entrypoints.
pub(crate) struct RunOptions<'a> {
    pub(crate) fuel: u64,
    pub(crate) workers: usize,
    pub(crate) policy: &'a SandboxPolicy,
    pub(crate) argv: Vec<String>,
    pub(crate) conditions: &'a [String],
    pub(crate) preloads: &'a [String],
    pub(crate) code_cache: Option<Arc<dyn shoken::CodeCache>>,
    pub(crate) no_osr: bool,
    pub(crate) wasi_dirs: &'a [WasiDirMap],
}

/// Parameters for launching a child `node:worker_threads` guest domain.
pub(crate) struct WorkerSpawnRequest {
    pub(crate) ctx: WorkerSpawnCtx,
    pub(crate) worker_id: u32,
    pub(crate) is_eval: bool,
    pub(crate) code_or_path: String,
    pub(crate) worker_data_json: String,
    pub(crate) worker_cwd: Option<String>,
    pub(crate) from_parent_rx: ChannelEndpoint,
    pub(crate) from_worker_tx: ChannelEndpoint,
    pub(crate) from_worker_rx: ChannelEndpoint,
    pub(crate) parent_evt_tx: ChannelEndpoint,
    pub(crate) lease: ActiveWorkerLease,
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

fn default_log_sink() -> Arc<dyn Fn(&str) + Send + Sync> {
    Arc::new(|line: &str| write_stdout_line(line))
}

/// Unified parsed guest reply over the `eval_ipc` output channel.
enum GuestReply {
    Exit { code: i32, body: String },
    Error(String),
    Value(String),
}

fn parse_guest_reply(reply: &[u8]) -> GuestReply {
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let (code_str, body) = rest.split_once('\n').unwrap_or((rest, ""));
        let code = code_str.trim().parse::<i32>().unwrap_or(0);
        GuestReply::Exit {
            code,
            body: body.to_owned(),
        }
    } else if s.starts_with("Error: ") {
        GuestReply::Error(s.into_owned())
    } else {
        GuestReply::Value(s.into_owned())
    }
}

fn decode_guest_reply(reply: &[u8], print_result: bool) -> Result<u8, CliError> {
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

fn validate_module_spec(spec: &str) -> Result<(), CliError> {
    if spec.contains(['\n', '\r', '\0']) {
        return Err(CliError::Config(format!(
            "module specifier contains disallowed control character: `{spec:?}`"
        )));
    }
    Ok(())
}

/// Configuration for launching a Node-compatible `shomado_js` guest domain.
struct NodeDomainConfig<'a> {
    kernel: Arc<Kernel>,
    modules: JsModules,
    policy: &'a SandboxPolicy,
    fuel: u64,
    argv: Vec<String>,
    cwd_override: Option<String>,
    attach_stdio: bool,
    in_slots: usize,
    in_max_msg: usize,
    out_slots: usize,
    log_sink: Arc<dyn Fn(&str) + Send + Sync>,
    unlimited_logs: bool,
    conditions: Vec<String>,
    active_workers: Arc<AtomicUsize>,
    worker_parent_channels: Option<(ChannelEndpoint, ChannelEndpoint)>,
    code_cache: Option<Arc<dyn shoken::CodeCache>>,
    no_osr: bool,
}

enum BootOutcome {
    Ready,
    EarlyExit(Result<u8, CliError>),
    ChannelClosed,
}

/// RAII wrapper around a running Node-compatible `shomado_js` guest domain and
/// its paired inline [`SharedServiceBroker`].
///
/// Dropping a `NodeDomain` without calling [`Self::finish`] (or
/// [`Self::into_parts`]) closes its input channel, cancels and joins the guest
/// domain (bounded), and shuts down the host service broker on the host thread
/// so early-return error paths never leak child workers or live domains.
struct NodeDomain {
    in_tx: Option<ChannelEndpoint>,
    out_rx: Option<ChannelEndpoint>,
    domain: Option<DomainHandle>,
    broker: Option<SharedServiceBroker>,
    h_svc: u32,
    h_evt_rx: u32,
    h_parent_rx: u32,
    h_parent_tx: u32,
    dirs: Vec<(u32, String, bool)>,
}

struct BootParams<'a> {
    worker_id: u32,
    worker_data: Option<&'a str>,
    conditions: &'a [String],
    preloads: &'a [String],
    entry_path: Option<&'a str>,
    mode: &'a str,
    print_result: bool,
}

impl NodeDomain {
    fn spawn(cfg: NodeDomainConfig<'_>) -> Result<Self, CliError> {
        let (in_tx, in_rx) = cfg.kernel.create_channel(cfg.in_slots, cfg.in_max_msg);
        let (out_tx, out_rx) = cfg.kernel.create_channel(cfg.out_slots, 4 * 1024 * 1024);
        let (evt_tx, evt_rx) = cfg.kernel.create_channel(64, 16 * 1024 * 1024);

        let mut caps = CapTable::new();
        caps.set_max_open_fds(4_096);
        let dirs = cfg
            .policy
            .apply_to_caps(&mut caps, cfg.argv, cfg.attach_stdio)
            .map_err(CliError::Config)?;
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

        let spawn_ctx = WorkerSpawnCtx {
            kernel: Arc::clone(&cfg.kernel),
            modules: cfg.modules.clone(),
            policy: cfg.policy.clone(),
            fuel: cfg.fuel,
            conditions: cfg.conditions,
            active_workers: cfg.active_workers,
            code_cache: cfg.code_cache.clone(),
            no_osr: cfg.no_osr,
        };
        let broker = SharedServiceBroker::new(HostServiceBroker::new(
            Instant::now(),
            cfg.policy.clone(),
            Some(spawn_ctx),
            Some(evt_tx),
        ));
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
            dirs,
        })
    }

    fn boot_envelope(&self, params: &BootParams<'_>) -> Vec<u8> {
        format_node_boot_envelope(
            self.h_svc,
            self.h_evt_rx,
            self.h_parent_rx,
            self.h_parent_tx,
            &self.dirs,
            params,
        )
    }

    fn send(&self, msg: Vec<u8>) -> Result<(), CliError> {
        self.in_tx
            .as_ref()
            .ok_or_else(|| CliError::Runtime("domain input channel already closed".to_owned()))?
            .send_blocking(msg)
            .map_err(|e| CliError::Runtime(format!("failed to send to guest domain: {e:?}")))
    }

    fn recv(&self) -> Result<Vec<u8>, CliError> {
        self.out_rx
            .as_ref()
            .ok_or_else(|| CliError::Runtime("domain output channel already closed".to_owned()))?
            .recv_blocking()
            .map_err(|e| CliError::Runtime(format!("failed to receive from guest domain: {e:?}")))
    }

    fn boot(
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
    fn finish(mut self) -> (DomainOutcome, ChannelEndpoint) {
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
    fn finish_with_trap_check(self, on_ok: Result<u8, CliError>) -> Result<u8, CliError> {
        let (outcome, _) = self.finish();
        match outcome.result {
            Ok(_) => on_ok,
            Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
        }
    }

    /// Splits a freshly spawned `NodeDomain` into its owned pieces for
    /// asynchronous worker management.
    fn into_parts(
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

fn sanitize_boot_line_value(raw: &str) -> String {
    raw.replace('\r', "\\u000d").replace('\n', "\\u000a")
}

fn format_node_boot_envelope(
    svc_call: u32,
    evt_rx: u32,
    parent_rx: u32,
    parent_tx: u32,
    dirs: &[(u32, String, bool)],
    params: &BootParams<'_>,
) -> Vec<u8> {
    let mut s = String::from("\0NODE_HOST\n");
    s.push_str(&format!("svc_call={svc_call}\n"));
    s.push_str(&format!("evt_rx={evt_rx}\n"));
    s.push_str(&format!("parent_rx={parent_rx}\n"));
    s.push_str(&format!("parent_tx={parent_tx}\n"));
    s.push_str(&format!("worker_id={}\n", params.worker_id));
    if let Some(wd) = params.worker_data {
        let safe = sanitize_boot_line_value(wd);
        s.push_str(&format!("worker_data={safe}\n"));
    }
    for (h, path, writable) in dirs {
        let safe = sanitize_boot_line_value(path);
        s.push_str(&format!("dir={h}:{safe}\n"));
        if !writable {
            s.push_str(&format!("ro_dir={h}\n"));
        }
    }
    for c in params.conditions {
        let safe = sanitize_boot_line_value(c);
        s.push_str(&format!("cond={safe}\n"));
    }
    for r in params.preloads {
        let safe = sanitize_boot_line_value(r);
        s.push_str(&format!("require={safe}\n"));
    }
    if let Some(ep) = params.entry_path {
        let safe = sanitize_boot_line_value(ep);
        s.push_str(&format!("entry={safe}\n"));
    }
    s.push_str(&format!("mode={}\n", params.mode));
    s.push_str(&format!("print={}\n", u8::from(params.print_result)));
    s.into_bytes()
}

/// Owned handles returned to [`HostServiceBroker`] when spawning a child
/// `node:worker_threads` domain so every thread and domain is deterministically
/// joined on worker completion, termination, or parent shutdown.
pub(crate) struct WorkerLaunchHandles {
    pub(crate) domain: DomainHandle,
    pub(crate) driver_thread: JoinHandle<()>,
    pub(crate) finished: Arc<AtomicBool>,
}

/// RAII guard guaranteeing `finished` is set and the `ActiveWorkerLease` is
/// released when a worker driver exits (even on unwind).
struct WorkerDriverGuard {
    finished: Arc<AtomicBool>,
    _lease: ActiveWorkerLease,
}

impl Drop for WorkerDriverGuard {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Release);
    }
}

/// RAII cleanup guard used during `spawn_worker_domain` setup so spawning
/// `fwd_thread` or `driver_thread` never leaks a live domain or helper thread.
struct WorkerSpawnGuard {
    domain: Option<DomainHandle>,
    broker: Option<SharedServiceBroker>,
    fwd_thread: Option<JoinHandle<()>>,
}

impl WorkerSpawnGuard {
    fn disarm(mut self) -> (DomainHandle, SharedServiceBroker, JoinHandle<()>) {
        (
            self.domain.take().expect("domain present"),
            self.broker.take().expect("broker present"),
            self.fwd_thread.take().expect("fwd_thread present"),
        )
    }
}

impl Drop for WorkerSpawnGuard {
    fn drop(&mut self) {
        let exited = match self.domain.take() {
            Some(domain) => {
                domain.cancel();
                domain.join_timeout(Duration::from_secs(2)).is_ok()
            }
            None => true,
        };
        if exited {
            if let Some(broker) = self.broker.take() {
                broker.shutdown();
            }
            if let Some(th) = self.fwd_thread.take() {
                let _ = th.join();
            }
        }
    }
}

fn send_worker_exit(parent_evt: &ChannelEndpoint, worker_id: u32, code: i32) {
    let mut frame = Vec::with_capacity(9);
    frame.push(EVT_WORKER_EXIT);
    frame.extend_from_slice(&worker_id.to_le_bytes());
    frame.extend_from_slice(&code.to_le_bytes());
    let _ = parent_evt.send_blocking(frame);
}

fn send_worker_err(parent_evt: &ChannelEndpoint, worker_id: u32, err_msg: &str) {
    let mut frame = Vec::with_capacity(5 + err_msg.len());
    frame.push(EVT_WORKER_ERR);
    frame.extend_from_slice(&worker_id.to_le_bytes());
    frame.extend_from_slice(err_msg.as_bytes());
    let _ = parent_evt.send_blocking(frame);
}

fn parse_worker_reply(reply: &[u8]) -> (Option<String>, i32) {
    match parse_guest_reply(reply) {
        GuestReply::Exit { code, .. } => (None, code),
        GuestReply::Error(err) => (
            Some(err.strip_prefix("Error: ").unwrap_or(&err).to_owned()),
            1,
        ),
        GuestReply::Value(_) => (None, 0),
    }
}

fn resolve_worker_entrypoint(
    policy: &SandboxPolicy,
    is_eval: bool,
    code_or_path: &str,
    worker_cwd: Option<&str>,
) -> Result<(String, Option<String>, bool), String> {
    if is_eval {
        return Ok((code_or_path.to_owned(), None, false));
    }
    if policy.deny_fs {
        return Err("EACCES: filesystem access denied by sandbox policy".to_owned());
    }
    let raw_path = Path::new(code_or_path);
    let joined = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else if let Some(cwd) = worker_cwd {
        Path::new(cwd).join(raw_path)
    } else {
        raw_path.to_path_buf()
    };
    let lex = normalize_lexical_path(&joined);
    if !policy.allows_read_lexical(&lex) {
        return Err("EACCES: worker script outside allowed read roots".to_owned());
    }
    let canon = fs::canonicalize(&lex)
        .map_err(|e| format!("failed to resolve worker script `{code_or_path}`: {e}"))?;
    if !policy.allows_read(&canon) {
        return Err("EACCES: worker script outside allowed read roots".to_owned());
    }
    let body = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read worker script `{code_or_path}`: {e}"))?;
    let esm = matches!(
        detect_input_type(None, Some(&canon), body.as_bytes()),
        InputType::Module
    );
    let entry_str = canon.to_string_lossy().into_owned();
    if esm {
        validate_module_spec(&entry_str).map_err(|e| e.to_string())?;
    }
    Ok((body, Some(entry_str), esm))
}

/// Spawns a child `node:worker_threads` domain on the same `Kernel`.
///
/// The guest worker only receives `from_worker_tx` for user `postMessage`
/// payloads; lifecycle notifications (`EVT_WORKER_ERR`, `EVT_WORKER_EXIT`) are
/// emitted directly onto `parent_evt_tx` by the host driver thread after
/// `fwd_thread` has drained every queued guest message, making protocol
/// spoofing via `parentPort.postMessage` impossible.
pub(crate) fn spawn_worker_domain(req: WorkerSpawnRequest) -> Result<WorkerLaunchHandles, String> {
    let WorkerSpawnRequest {
        ctx,
        worker_id,
        is_eval,
        code_or_path,
        worker_data_json,
        worker_cwd,
        from_parent_rx,
        from_worker_tx,
        from_worker_rx,
        parent_evt_tx,
        lease,
    } = req;

    // Validate & read file-backed worker entrypoints BEFORE spawning any
    // domain or threads, strictly honoring `ctx.policy` FS confinement and
    // the parent domain's `process.chdir()` working directory.
    let (script_body, entry_path, is_esm) =
        resolve_worker_entrypoint(&ctx.policy, is_eval, &code_or_path, worker_cwd.as_deref())?;

    // Clone parent event channel BEFORE spawning the domain so failure here
    // cannot leak a running domain or service thread.
    let parent_evt_fwd = parent_evt_tx
        .try_clone()
        .ok_or_else(|| "parent worker event channel closed".to_owned())?;

    let argv = build_node_argv(
        if is_eval {
            "[worker eval]"
        } else {
            entry_path.as_deref().unwrap_or(&code_or_path)
        },
        &[],
    );
    let node_domain = NodeDomain::spawn(NodeDomainConfig {
        kernel: Arc::clone(&ctx.kernel),
        modules: ctx.modules.clone(),
        policy: &ctx.policy,
        fuel: ctx.fuel,
        argv,
        cwd_override: worker_cwd,
        attach_stdio: true,
        in_slots: 8,
        in_max_msg: 16 * 1024 * 1024,
        out_slots: 8,
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: ctx.conditions.clone(),
        active_workers: Arc::clone(&ctx.active_workers),
        worker_parent_channels: Some((from_parent_rx, from_worker_tx)),
        code_cache: ctx.code_cache.clone(),
        no_osr: ctx.no_osr,
    })
    .map_err(|e| e.to_string())?;

    let mode = if is_esm {
        "module"
    } else if entry_path.is_some() {
        "commonjs"
    } else {
        "script"
    };
    let boot = node_domain.boot_envelope(&BootParams {
        worker_id,
        worker_data: Some(&worker_data_json),
        conditions: &ctx.conditions,
        preloads: &[],
        entry_path: entry_path.as_deref(),
        mode,
        print_result: false,
    });
    let (in_tx, out_rx, domain_handle, broker) = node_domain.into_parts();
    let mut setup_guard = WorkerSpawnGuard {
        domain: Some(domain_handle),
        broker: Some(broker),
        fwd_thread: None,
    };

    // Forward worker->parent user messages unconditionally as `EVT_WORKER_MSG`.
    let fwd_thread = std::thread::Builder::new()
        .name(format!("shojs-worker-fwd-{worker_id}"))
        .spawn(move || {
            while let Ok(msg) = from_worker_rx.recv_blocking() {
                let mut frame = Vec::with_capacity(5 + msg.len());
                frame.push(EVT_WORKER_MSG);
                frame.extend_from_slice(&worker_id.to_le_bytes());
                frame.extend_from_slice(&msg);
                if parent_evt_fwd.send_blocking(frame).is_err() {
                    break;
                }
            }
        })
        .map_err(|e| format!("failed to spawn worker forwarder: {e}"))?;
    setup_guard.fwd_thread = Some(fwd_thread);

    let finished = Arc::new(AtomicBool::new(false));
    let finished_bg = Arc::clone(&finished);
    let worker_entry_spec = entry_path;
    // Hand off `(broker, fwd_thread)` via a 1-slot channel only AFTER
    // `driver_thread` spawns so `setup_guard` still owns & cleans them on error.
    let (handoff_tx, handoff_rx) = mpsc::sync_channel::<(SharedServiceBroker, JoinHandle<()>)>(1);

    let driver_thread = std::thread::Builder::new()
        .name(format!("shojs-worker-run-{worker_id}"))
        .spawn(move || {
            let _guard = WorkerDriverGuard {
                finished: finished_bg,
                _lease: lease,
            };
            let (err_opt, exit_code) = run_worker_session(
                in_tx,
                out_rx,
                boot,
                is_esm,
                worker_entry_spec.as_deref(),
                script_body,
            );
            // Wait for the guest's `from_worker_tx` to close as the domain
            // exits, ensuring every queued `EVT_WORKER_MSG` is delivered to
            // `parent_evt_tx` strictly before `EVT_WORKER_ERR`/`EXIT`, then
            // shut down any nested child workers owned by `broker`.
            if let Ok((worker_broker, fwd_th)) = handoff_rx.recv() {
                let _ = fwd_th.join();
                worker_broker.shutdown();
            }
            if let Some(err_msg) = err_opt {
                send_worker_err(&parent_evt_tx, worker_id, &err_msg);
            }
            send_worker_exit(&parent_evt_tx, worker_id, exit_code);
        })
        .map_err(|e| format!("failed to spawn worker driver: {e}"))?;

    let (domain, worker_broker, fwd_th) = setup_guard.disarm();
    let _ = handoff_tx.send((worker_broker, fwd_th));

    Ok(WorkerLaunchHandles {
        domain,
        driver_thread,
        finished,
    })
}

fn run_worker_session(
    in_tx: ChannelEndpoint,
    out_rx: ChannelEndpoint,
    boot: Vec<u8>,
    is_esm: bool,
    entry_spec: Option<&str>,
    script_body: String,
) -> (Option<String>, i32) {
    if in_tx.send_blocking(boot).is_err() {
        return (None, 1);
    }
    match out_rx.recv_blocking() {
        Ok(boot_reply) => match parse_guest_reply(&boot_reply) {
            GuestReply::Exit { code, .. } => return (None, code),
            GuestReply::Error(err) => {
                return (
                    Some(err.strip_prefix("Error: ").unwrap_or(&err).to_owned()),
                    1,
                );
            }
            GuestReply::Value(_) => {}
        },
        Err(_) => return (None, 1),
    }

    if is_esm && let Some(ep) = entry_spec {
        let mut reg = Vec::with_capacity(6 + ep.len() + script_body.len());
        reg.extend_from_slice(b"\0MOD\n");
        reg.extend_from_slice(ep.as_bytes());
        reg.push(b'\n');
        reg.extend_from_slice(script_body.as_bytes());
        if in_tx.send_blocking(reg).is_err() {
            return (None, 1);
        }
        match out_rx.recv_blocking() {
            Ok(reg_reply) => match parse_guest_reply(&reg_reply) {
                GuestReply::Exit { code, .. } => return (None, code),
                GuestReply::Error(err) => {
                    return (
                        Some(err.strip_prefix("Error: ").unwrap_or(&err).to_owned()),
                        1,
                    );
                }
                GuestReply::Value(_) => {}
            },
            Err(_) => return (None, 1),
        }
        if in_tx
            .send_blocking(format!("\0RUN_MOD\n{ep}").into_bytes())
            .is_err()
        {
            return (None, 1);
        }
    } else if in_tx.send_blocking(script_body.into_bytes()).is_err() {
        return (None, 1);
    }
    drop(in_tx);

    match out_rx.recv_blocking() {
        Ok(reply) => parse_worker_reply(&reply),
        Err(_) => (None, 1),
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

pub(crate) fn run_wasi_bytes(
    wasi_mod: Arc<shoken::Module>,
    mode: u8,
    export: &str,
    payload: &[u8],
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let kernel = Kernel::new(opts.workers);
    let (in_tx, in_rx) = kernel.create_channel(4, (payload.len() + 64 * 1024).max(1024 * 1024));
    let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);

    // Strip leading `shojs` binary name from `build_node_argv` so WASI guests
    // receive `[entry, ...args]` as standard POSIX/WASI `argv`.
    let wasi_argv = if opts.argv.len() > 1 {
        opts.argv[1..].to_vec()
    } else {
        opts.argv.clone()
    };

    let mut caps = CapTable::new();
    caps.set_max_open_fds(4_096);
    let policy_dirs = opts
        .policy
        .apply_to_caps(&mut caps, wasi_argv, true)
        .map_err(CliError::Config)?;
    caps.set_allow_code_load(true);

    let preopens: Vec<(u32, bool, String)> = if !opts.wasi_dirs.is_empty() {
        for (h, _, _) in policy_dirs {
            let _ = caps.revoke(shoken::CapHandle::from_raw(h));
        }
        if opts.policy.deny_fs {
            return Err(CliError::Config(
                "--dir denied by --deny-fs/--deny-all (pass --allow-read or --allow-write)"
                    .to_owned(),
            ));
        }
        let mut mapped = Vec::with_capacity(opts.wasi_dirs.len());
        for dir_map in opts.wasi_dirs {
            let canon = fs::canonicalize(&dir_map.host_dir).map_err(|e| {
                CliError::Config(format!(
                    "failed to open --dir `{}`: {e}",
                    dir_map.host_dir.display()
                ))
            })?;
            if !opts.policy.allows_read(&canon) {
                return Err(CliError::Config(format!(
                    "--dir `{}` is outside allowed filesystem roots",
                    dir_map.host_dir.display()
                )));
            }
            let readonly = !opts.policy.allow_read.is_empty()
                && !opts.policy.allow_write.iter().any(|w| canon.starts_with(w));
            let rights = if readonly {
                shoken::Rights::FS_READ_ONLY
            } else {
                shoken::Rights::FS_ALL
            };
            let h = caps
                .insert_dir(&canon, rights)
                .map_err(|e| {
                    CliError::Config(format!(
                        "failed to preopen --dir `{}`: {e}",
                        dir_map.host_dir.display()
                    ))
                })?
                .map_err(|e| CliError::Runtime(e.to_string()))?;
            mapped.push((h.raw(), readonly, dir_map.guest_path.clone()));
        }
        mapped
    } else {
        // Give any symlinked alias path its own kernel `CapHandle` so both the
        // canonical and user-typed paths are exposed as independent preopens
        // without sharing a single closeable handle.
        let mut seen_caps = std::collections::HashSet::with_capacity(policy_dirs.len());
        let mut mapped = Vec::with_capacity(policy_dirs.len());
        for (h, path, writable) in policy_dirs {
            let cap = if seen_caps.insert(h) {
                h
            } else {
                let rights = if writable {
                    shoken::Rights::FS_ALL
                } else {
                    shoken::Rights::FS_READ_ONLY
                };
                match caps.insert_dir(&path, rights) {
                    Ok(Ok(dup_h)) => dup_h.raw(),
                    _ => continue,
                }
            };
            mapped.push((cap, !writable, path));
        }
        mapped
    };

    let h_in = caps
        .insert(in_rx)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let h_out = caps
        .insert(out_tx)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let broker = SharedServiceBroker::new(HostServiceBroker::new(
        Instant::now(),
        opts.policy.clone(),
        None,
        None,
    ));
    let h_svc = caps
        .insert_service(broker.clone(), 16 * 1024 * 1024, 16 * 1024 * 1024)
        .map_err(|e| CliError::Runtime(e.to_string()))?;

    let mut boot = Vec::with_capacity(72 + payload.len());
    boot.push(mode);
    boot.extend_from_slice(&(export.len() as u32).to_le_bytes());
    boot.extend_from_slice(export.as_bytes());
    boot.extend_from_slice(&(preopens.len() as u32).to_le_bytes());
    for &(cap, ro, ref guest_path) in &preopens {
        boot.extend_from_slice(&cap.to_le_bytes());
        boot.push(u8::from(ro));
        boot.extend_from_slice(&(guest_path.len() as u32).to_le_bytes());
        boot.extend_from_slice(guest_path.as_bytes());
    }
    boot.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    boot.extend_from_slice(payload);
    boot.extend_from_slice(&h_svc.raw().to_le_bytes());
    in_tx
        .send_blocking(boot)
        .map_err(|e| CliError::Runtime(format!("failed to send WASI boot payload: {e:?}")))?;

    let mut spec = DomainSpec::new(wasi_mod, "wasi_run");
    if let Some(cache) = opts.code_cache {
        spec = spec.with_code_cache(cache);
    }
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.max_dynamic_modules = 512;
    spec.max_dynamic_module_bytes = 64 * 1024 * 1024;
    spec.max_dynamic_code_bytes = 128 * 1024 * 1024;
    spec.max_dynamic_instances = 512;
    spec.max_dynamic_instance_bytes = 256 * 1024 * 1024;
    spec.config = InstanceConfig {
        fuel_budget: opts.fuel,
        osr_fuel_threshold: if opts.no_osr {
            0
        } else {
            InstanceConfig::default().osr_fuel_threshold
        },
        ..InstanceConfig::default()
    };

    let dom = kernel
        .spawn(spec)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let reply = out_rx.recv_blocking();
    let outcome = dom.join();
    drop(in_tx);
    broker.shutdown();

    if let Err(trap) = outcome.result {
        return Err(CliError::Runtime(format!("error: {trap}")));
    }
    match reply {
        Ok(bytes) if bytes.len() >= 5 => {
            let code = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
            if bytes[0] == 0 {
                Ok((code & 0xff) as u8)
            } else {
                Err(CliError::Guest(
                    String::from_utf8_lossy(&bytes[5..]).into_owned(),
                ))
            }
        }
        Ok(_) => Err(CliError::Runtime("malformed WASI runtime reply".to_owned())),
        Err(_) => Err(CliError::Runtime(
            "WASI runtime exited without reply".to_owned(),
        )),
    }
}

pub(crate) fn serve_wasi_http(
    wasi_mod: Arc<shoken::Module>,
    bind_addr: &str,
    plan: &[u8],
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let parsed: std::net::SocketAddr = bind_addr.parse().map_err(|e| {
        CliError::Config(format!(
            "invalid --serve address `{bind_addr}` (expected IP:PORT): {e}"
        ))
    })?;
    let domain_count = if parsed.port() != 0 && opts.workers > 1 {
        opts.workers
    } else {
        1
    };
    let reuse_port = domain_count > 1;
    let kernel = Kernel::new(opts.workers);

    let mut domains = Vec::with_capacity(domain_count);
    let mut brokers = Vec::with_capacity(domain_count);
    let mut out_rxs = Vec::with_capacity(domain_count);
    let mut in_txs = Vec::with_capacity(domain_count);

    for _ in 0..domain_count {
        let (in_tx, in_rx) = kernel.create_channel(4, (plan.len() + 64 * 1024).max(1024 * 1024));
        let (out_tx, out_rx) = kernel.create_channel(4, 1024 * 1024);
        let wasi_argv = if opts.argv.len() > 1 {
            opts.argv[1..].to_vec()
        } else {
            opts.argv.clone()
        };
        let mut caps = CapTable::new();
        caps.set_max_open_fds(4_096);
        let policy_dirs = opts
            .policy
            .apply_to_caps(&mut caps, wasi_argv, true)
            .map_err(CliError::Config)?;
        caps.set_allow_code_load(true);

        let preopens: Vec<(u32, bool, String)> = if !opts.wasi_dirs.is_empty() {
            for (h, _, _) in policy_dirs {
                let _ = caps.revoke(shoken::CapHandle::from_raw(h));
            }
            if opts.policy.deny_fs {
                return Err(CliError::Config(
                    "--dir denied by --deny-fs/--deny-all".to_owned(),
                ));
            }
            let mut mapped = Vec::with_capacity(opts.wasi_dirs.len());
            for dir_map in opts.wasi_dirs {
                let canon = fs::canonicalize(&dir_map.host_dir).map_err(|e| {
                    CliError::Config(format!(
                        "failed to open --dir `{}`: {e}",
                        dir_map.host_dir.display()
                    ))
                })?;
                if !opts.policy.allows_read(&canon) {
                    return Err(CliError::Config(format!(
                        "--dir `{}` is outside allowed filesystem roots",
                        dir_map.host_dir.display()
                    )));
                }
                let readonly = !opts.policy.allow_read.is_empty()
                    && !opts.policy.allow_write.iter().any(|w| canon.starts_with(w));
                let rights = if readonly {
                    shoken::Rights::FS_READ_ONLY
                } else {
                    shoken::Rights::FS_ALL
                };
                let h = caps
                    .insert_dir(&canon, rights)
                    .map_err(|e| CliError::Config(e.to_string()))?
                    .map_err(|e| CliError::Runtime(e.to_string()))?;
                mapped.push((h.raw(), readonly, dir_map.guest_path.clone()));
            }
            mapped
        } else {
            policy_dirs
                .into_iter()
                .map(|(h, path, writable)| (h, !writable, path))
                .collect()
        };

        let h_in = caps
            .insert(in_rx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        let h_out = caps
            .insert(out_tx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        let broker = SharedServiceBroker::new(HostServiceBroker::new(
            Instant::now(),
            opts.policy.clone(),
            None,
            None,
        ));
        let h_svc = caps
            .insert_service(broker.clone(), 16 * 1024 * 1024, 16 * 1024 * 1024)
            .map_err(|e| CliError::Runtime(e.to_string()))?;

        let mut boot = Vec::with_capacity(80 + plan.len());
        boot.push(2u8); // BOOT_MODE_COMPONENT_SERVE
        boot.extend_from_slice(&(bind_addr.len() as u32).to_le_bytes());
        boot.extend_from_slice(bind_addr.as_bytes());
        boot.extend_from_slice(&(preopens.len() as u32).to_le_bytes());
        for &(cap, ro, ref guest_path) in &preopens {
            boot.extend_from_slice(&cap.to_le_bytes());
            boot.push(u8::from(ro));
            boot.extend_from_slice(&(guest_path.len() as u32).to_le_bytes());
            boot.extend_from_slice(guest_path.as_bytes());
        }
        boot.extend_from_slice(&(plan.len() as u32).to_le_bytes());
        boot.extend_from_slice(plan);
        boot.extend_from_slice(&h_svc.raw().to_le_bytes());
        boot.push(u8::from(reuse_port));
        boot.extend_from_slice(&0u32.to_le_bytes()); // unlimited requests

        in_tx
            .send_blocking(boot)
            .map_err(|e| CliError::Runtime(format!("failed to send WASI serve payload: {e:?}")))?;

        let mut spec = DomainSpec::new(Arc::clone(&wasi_mod), "wasi_run");
        if let Some(cache) = opts.code_cache.clone() {
            spec = spec.with_code_cache(cache);
        }
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.max_dynamic_modules = 512;
        spec.max_dynamic_module_bytes = 64 * 1024 * 1024;
        spec.max_dynamic_code_bytes = 128 * 1024 * 1024;
        spec.max_dynamic_instances = 512;
        spec.max_dynamic_instance_bytes = 256 * 1024 * 1024;
        spec.config = InstanceConfig {
            fuel_budget: opts.fuel,
            osr_fuel_threshold: if opts.no_osr {
                0
            } else {
                InstanceConfig::default().osr_fuel_threshold
            },
            ..InstanceConfig::default()
        };
        let dom = kernel
            .spawn(spec)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        domains.push(dom);
        brokers.push(broker);
        out_rxs.push(out_rx);
        in_txs.push(in_tx);
    }

    // Wait for listener readiness (status == 2) or startup error from each domain.
    let mut announced_port = None;
    for rx in &out_rxs {
        match rx.recv_blocking() {
            Ok(bytes) if bytes.len() >= 5 && bytes[0] == 2 => {
                let port = u16::from_le_bytes([bytes[1], bytes[2]]);
                if announced_port.is_none() {
                    announced_port = Some(port);
                    let host_disp = match parsed.ip() {
                        std::net::IpAddr::V4(v4) => v4.to_string(),
                        std::net::IpAddr::V6(v6) => format!("[{v6}]"),
                    };
                    eprintln!("listening on http://{host_disp}:{port}");
                }
            }
            Ok(bytes) if bytes.len() >= 5 && bytes[0] != 0 => {
                for d in &domains {
                    d.cancel();
                }
                for d in domains {
                    let _ = d.join();
                }
                for b in brokers {
                    b.shutdown();
                }
                return Err(CliError::Guest(
                    String::from_utf8_lossy(&bytes[5..]).into_owned(),
                ));
            }
            _ => {
                for d in &domains {
                    d.cancel();
                }
                for d in domains {
                    let _ = d.join();
                }
                for b in brokers {
                    b.shutdown();
                }
                return Err(CliError::Runtime(
                    "WASI HTTP server exited before listening".to_owned(),
                ));
            }
        }
    }

    // Wait for all serving domains to exit (e.g., on SIGINT/cancellation).
    let mut exit_err: Option<CliError> = None;
    for dom in domains {
        let outcome = dom.join();
        if let Err(trap) = outcome.result
            && exit_err.is_none()
        {
            exit_err = Some(CliError::Runtime(format!("error: {trap}")));
        }
    }
    drop(in_txs);
    for b in brokers {
        b.shutdown();
    }
    match exit_err {
        Some(e) => Err(e),
        None => Ok(0),
    }
}

pub(crate) fn run_wasm_bytes(
    bytes: &[u8],
    export: &str,
    fuel: u64,
    workers: usize,
    code_cache: Option<Arc<dyn shoken::CodeCache>>,
) -> Result<(), CliError> {
    let mut engine = Engine::new();
    if let Some(cache) = code_cache {
        engine = engine.with_code_cache(cache);
    }
    let compiled = engine
        .compile_optimized(bytes)
        .map_err(|e| CliError::Runtime(e.to_string()))?;
    let kernel = Kernel::new(workers);
    let mut spec = DomainSpec::new(compiled, export);
    spec.caps.set_allow_log(true);
    spec.log_sink = Some(default_log_sink());
    spec.config = InstanceConfig {
        fuel_budget: fuel,
        ..InstanceConfig::default()
    };

    let outcome = kernel
        .spawn(spec)
        .map_err(|e| CliError::Runtime(e.to_string()))?
        .join();
    match outcome.result {
        Ok(vals) => {
            if !vals.is_empty() {
                write_stdout_line(&format!("{vals:?}"));
            }
            Ok(())
        }
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}

pub(crate) fn run_js_script(
    modules: JsModules,
    entry_path: Option<&Path>,
    script: &str,
    print_result: bool,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        argv: opts.argv,
        cwd_override: None,
        attach_stdio: true,
        in_slots: 8,
        in_max_msg: script.len().max(128 * 1024),
        out_slots: 8,
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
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

    domain.send(script.as_bytes().to_vec())?;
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

fn is_js_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_js_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

fn read_js_quoted_string(bytes: &[u8], pos: &mut usize) -> Option<String> {
    let q = *bytes.get(*pos)?;
    if q != b'\'' && q != b'"' {
        return None;
    }
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'\\' {
            *pos = (*pos + 2).min(bytes.len());
            continue;
        }
        if b == q {
            let s = std::str::from_utf8(&bytes[start..*pos]).ok()?.to_owned();
            *pos += 1;
            return Some(s);
        }
        if b == b'\n' || b == b'\r' {
            return None;
        }
        *pos += 1;
    }
    None
}

fn skip_js_template_chunk(
    bytes: &[u8],
    pos: &mut usize,
    stack: &mut Vec<usize>,
    regex_allowed: &mut bool,
) {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'\\' {
            *pos = (*pos + 2).min(bytes.len());
            continue;
        }
        if b == b'`' {
            *pos += 1;
            *regex_allowed = false;
            return;
        }
        if b == b'$' && bytes.get(*pos + 1) == Some(&b'{') {
            *pos += 2;
            stack.push(0);
            *regex_allowed = true;
            return;
        }
        *pos += 1;
    }
}

fn skip_js_regex_literal(bytes: &[u8], pos: &mut usize) {
    *pos += 1;
    let mut in_class = false;
    while *pos < bytes.len() {
        let c = bytes[*pos];
        if c == b'\\' {
            *pos = (*pos + 2).min(bytes.len());
            continue;
        }
        if c == b'[' {
            in_class = true;
        } else if c == b']' {
            in_class = false;
        } else if c == b'/' && !in_class {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos].is_ascii_alphabetic() {
                *pos += 1;
            }
            break;
        } else if c == b'\n' || c == b'\r' {
            break;
        }
        *pos += 1;
    }
}

/// Scans static relative ESM specifiers (`./...`, `../...`) from `import` and
/// `export ... from` statements while properly skipping comments, string
/// literals, template literals (including nested `${...}` expressions), and
/// regular expression literals.
pub(crate) fn extract_relative_esm_specifiers(src: &str) -> Vec<String> {
    const REGEX_PRECEDING_KEYWORDS: &[&str] = &[
        "return",
        "throw",
        "case",
        "yield",
        "await",
        "typeof",
        "void",
        "delete",
        "in",
        "instanceof",
        "of",
        "new",
        "else",
        "do",
    ];

    let bytes = src.as_bytes();
    let mut specs = Vec::new();
    let mut i = 0usize;
    let mut regex_allowed = true;
    // Tracks active `${ ... }` interpolation brace depths inside template literals.
    let mut template_brace_stack: Vec<usize> = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // RegExp literal (only where a primary expression can start).
        if b == b'/' && regex_allowed {
            skip_js_regex_literal(bytes, &mut i);
            regex_allowed = false;
            continue;
        }
        // String literal.
        if b == b'\'' || b == b'"' {
            let _ = read_js_quoted_string(bytes, &mut i);
            regex_allowed = false;
            continue;
        }
        // Template literal start.
        if b == b'`' {
            i += 1;
            skip_js_template_chunk(bytes, &mut i, &mut template_brace_stack, &mut regex_allowed);
            continue;
        }
        // Track `{` / `}` for nested template literal `${ ... }` expressions.
        if b == b'{' {
            if let Some(depth) = template_brace_stack.last_mut() {
                *depth += 1;
            }
            regex_allowed = true;
            i += 1;
            continue;
        }
        if b == b'}' {
            if let Some(depth) = template_brace_stack.last_mut() {
                if *depth == 0 {
                    template_brace_stack.pop();
                    i += 1;
                    skip_js_template_chunk(
                        bytes,
                        &mut i,
                        &mut template_brace_stack,
                        &mut regex_allowed,
                    );
                    continue;
                }
                *depth -= 1;
            }
            regex_allowed = true;
            i += 1;
            continue;
        }
        // Identifiers & keywords (`from`, `import`, regex-allowing keywords).
        if is_js_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_js_ident(bytes[i]) {
                i += 1;
            }
            let ident = &bytes[start..i];
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            if !preceded_by_dot && (ident == b"from" || ident == b"import") {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if matches!(bytes.get(j), Some(b'\'' | b'"'))
                    && let Some(spec) = read_js_quoted_string(bytes, &mut j)
                {
                    if spec.starts_with("./") || spec.starts_with("../") {
                        specs.push(spec);
                    }
                    i = j;
                    regex_allowed = false;
                    continue;
                }
            }
            regex_allowed = !preceded_by_dot
                && std::str::from_utf8(ident)
                    .is_ok_and(|kw| REGEX_PRECEDING_KEYWORDS.contains(&kw));
            continue;
        }
        // Numeric literals.
        if b.is_ascii_digit() {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            regex_allowed = false;
            continue;
        }
        // Punctuators.
        regex_allowed = !matches!(b, b')' | b']');
        i += 1;
    }
    specs
}

fn is_allowed_esm_bundle_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("mjs")
                || ext.eq_ignore_ascii_case("js")
                || ext.eq_ignore_ascii_case("cjs")
        })
}

/// Bundles relative static ESM dependencies of `entry_path` on the host so
/// `--deny-fs` / `--deny-all` / narrow `--allow-read` can still load the
/// entry's own module graph without relaxing guest filesystem capabilities.
///
/// Security confinement:
/// - Every candidate is canonicalized and strictly confined to `entry_dir`
///   (blocks `../` traversal and symlink escapes outside `entry_dir`).
/// - Only `.mjs`, `.js`, and `.cjs` files are preloaded.
/// - When `policy` specifies `--allow-read` (i.e. `!policy.deny_fs`),
///   `policy.allows_read` is also enforced on the canonical path.
pub(crate) fn collect_relative_esm_graph(
    entry_path: &Path,
    entry_source: &str,
    policy: &SandboxPolicy,
    bundle: &mut Vec<(String, String)>,
) {
    const MAX_BUNDLED_MODULES: usize = 256;
    let entry_norm = normalize_lexical_path(entry_path);
    let Some(entry_dir) = entry_norm.parent() else {
        return;
    };
    let Ok(entry_dir_canon) = fs::canonicalize(entry_dir) else {
        return;
    };

    let mut visited = HashSet::new();
    visited.insert(entry_norm.to_string_lossy().into_owned());
    let mut queue = VecDeque::new();
    queue.push_back((entry_norm, entry_source.to_owned()));

    while let Some((cur_path, cur_src)) = queue.pop_front() {
        let Some(base_dir) = cur_path.parent() else {
            continue;
        };
        for spec in extract_relative_esm_specifiers(&cur_src) {
            if bundle.len() >= MAX_BUNDLED_MODULES {
                return;
            }
            let raw_target = normalize_lexical_path(&base_dir.join(&spec));
            let candidates = [
                raw_target.clone(),
                PathBuf::from(format!("{}.mjs", raw_target.display())),
                PathBuf::from(format!("{}.js", raw_target.display())),
            ];
            let Some(found) = candidates
                .into_iter()
                .find(|p| is_allowed_esm_bundle_extension(p) && p.is_file())
            else {
                continue;
            };
            let Ok(found_canon) = fs::canonicalize(&found) else {
                continue;
            };
            if !is_allowed_esm_bundle_extension(&found_canon)
                || !found_canon.starts_with(&entry_dir_canon)
            {
                continue;
            }
            if !policy.deny_fs && !policy.allows_read(&found_canon) {
                continue;
            }
            let key = found.to_string_lossy().into_owned();
            if validate_module_spec(&key).is_err() || !visited.insert(key.clone()) {
                continue;
            }
            if let Ok(src) = fs::read_to_string(&found_canon) {
                bundle.push((key, src.clone()));
                queue.push_back((found, src));
            }
        }
    }
}

pub(crate) fn run_js_module(
    modules: JsModules,
    entry_path: Option<&Path>,
    entry_source: &str,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let entry_spec = if let Some(path) = entry_path {
        normalize_lexical_path(path).to_string_lossy().into_owned()
    } else {
        "/stdin.mjs".to_owned()
    };
    validate_module_spec(&entry_spec)?;

    let mut bundle = vec![(entry_spec.clone(), entry_source.to_owned())];
    if let Some(path) = entry_path
        && (opts.policy.deny_fs || !opts.policy.allow_read.is_empty())
    {
        collect_relative_esm_graph(path, entry_source, opts.policy, &mut bundle);
    }

    let max_msg = bundle
        .iter()
        .map(|(k, v)| k.len() + v.len() + 16)
        .max()
        .unwrap_or(128 * 1024)
        .max(128 * 1024);
    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        argv: opts.argv,
        cwd_override: None,
        attach_stdio: true,
        in_slots: bundle.len() + 8,
        in_max_msg: max_msg,
        out_slots: bundle.len() + 8,
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
    })?;

    match domain.boot(
        opts.conditions,
        opts.preloads,
        Some(&entry_spec),
        "module",
        false,
    )? {
        BootOutcome::Ready => {}
        BootOutcome::EarlyExit(early) => return domain.finish_with_trap_check(early),
        BootOutcome::ChannelClosed => {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain exited unexpectedly during bootstrap".to_owned(),
            )));
        }
    }

    for (mod_spec, mod_src) in &bundle {
        let msg = format!("\0MOD\n{mod_spec}\n{mod_src}");
        if domain.send(msg.into_bytes()).is_err() {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain closed while registering ES module".to_owned(),
            )));
        }
        match domain.recv() {
            Ok(reply) => match parse_guest_reply(&reply) {
                GuestReply::Exit { code, .. } => {
                    return domain.finish_with_trap_check(Ok((code & 0xff) as u8));
                }
                GuestReply::Error(err) => {
                    return domain.finish_with_trap_check(Err(CliError::Guest(err)));
                }
                GuestReply::Value(_) => {}
            },
            Err(_) => {
                return domain.finish_with_trap_check(Err(CliError::Runtime(
                    "guest domain exited while registering ES module".to_owned(),
                )));
            }
        }
    }
    domain.send(format!("\0RUN_MOD\n{entry_spec}").into_bytes())?;

    let (outcome, out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => {
            if let Ok(reply) = out_rx.recv_host() {
                decode_guest_reply(&reply, false)
            } else {
                Ok(0)
            }
        }
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}

pub(crate) fn run_repl(modules: JsModules, opts: RunOptions<'_>) -> Result<u8, CliError> {
    let stdin = io::stdin();
    let out = Arc::new(Mutex::new(io::stdout()));
    let stderr = io::stderr();
    run_repl_io(modules, stdin.lock(), out, stderr, true, opts)
}

pub(crate) fn run_repl_io<R: BufRead, W: Write + Send + 'static, E: Write>(
    modules: JsModules,
    mut reader: R,
    out: Arc<Mutex<W>>,
    mut err: E,
    show_banner: bool,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let log_out = Arc::clone(&out);
    let log_sink: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |line: &str| {
        if let Ok(mut w) = log_out.lock() {
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    });

    let kernel = Arc::new(Kernel::new(opts.workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy: opts.policy,
        fuel: opts.fuel,
        argv: build_node_argv("", &[]),
        cwd_override: None,
        attach_stdio: false,
        in_slots: 8,
        in_max_msg: 256 * 1024,
        out_slots: 8,
        log_sink,
        unlimited_logs: true,
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
    })?;

    match domain.boot(opts.conditions, opts.preloads, None, "repl", false)? {
        BootOutcome::Ready => {}
        BootOutcome::EarlyExit(early) => return domain.finish_with_trap_check(early),
        BootOutcome::ChannelClosed => {
            return domain.finish_with_trap_check(Err(CliError::Runtime(
                "guest domain exited unexpectedly during REPL bootstrap".to_owned(),
            )));
        }
    }

    if show_banner && let Ok(mut w) = out.lock() {
        let _ = writeln!(
            w,
            "Welcome to shojs v{} (type `.exit` or Ctrl-D to quit)",
            shoken::version()
        );
    }

    let mut exit_code = 0u8;
    let mut line = String::new();
    loop {
        if show_banner && let Ok(mut w) = out.lock() {
            let _ = write!(w, "> ");
            let _ = w.flush();
        }
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| CliError::Io(format!("failed to read input: {e}")))?;
        if n == 0 {
            if show_banner && let Ok(mut w) = out.lock() {
                let _ = writeln!(w);
            }
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == ".exit" {
            break;
        }
        if domain.send(trimmed.as_bytes().to_vec()).is_err() {
            break;
        }
        match domain.recv() {
            Ok(reply) => match parse_guest_reply(&reply) {
                GuestReply::Exit { code, body } => {
                    if !body.is_empty()
                        && let Ok(mut w) = out.lock()
                    {
                        let _ = writeln!(w, "{body}");
                    }
                    exit_code = (code & 0xff) as u8;
                    break;
                }
                GuestReply::Error(msg) => {
                    let _ = writeln!(err, "{msg}");
                }
                GuestReply::Value(val) => {
                    if let Ok(mut w) = out.lock() {
                        let _ = writeln!(w, "{val}");
                    }
                }
            },
            Err(_) => break,
        }
    }

    let (outcome, _out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => Ok(exit_code),
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}
