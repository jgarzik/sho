//! Domain lifecycle, unified RAII `NodeDomain` launcher, ESM graph bundler,
//! REPL loop, and `node:worker_threads` domain spawner for `shojs`.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use shoken::{
    CapTable, ChannelEndpoint, DomainHandle, DomainOutcome, DomainSpec, Engine, InstanceConfig,
    Kernel, Val,
};

use crate::cli::{
    BuiltinRegistry, CliError, InputType, JsModules, build_node_argv, detect_input_type,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};
use crate::service::{
    ActiveWorkerLease, EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, HostServiceBroker,
    WorkerSpawnCtx,
};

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
    svc_thread_name: String,
    log_sink: Arc<dyn Fn(&str) + Send + Sync>,
    unlimited_logs: bool,
    conditions: Vec<String>,
    active_workers: Arc<AtomicUsize>,
    worker_parent_channels: Option<(ChannelEndpoint, ChannelEndpoint)>,
}

/// RAII wrapper around a running Node-compatible `shomado_js` guest domain and
/// its paired [`HostServiceBroker`] thread.
///
/// Dropping a `NodeDomain` without calling [`Self::finish`] (or
/// [`Self::into_parts`]) closes its input channel, cancels and joins the guest
/// domain, and joins the host service thread so early-return error paths never
/// leak background threads or live domains.
struct NodeDomain {
    in_tx: Option<ChannelEndpoint>,
    out_rx: ChannelEndpoint,
    domain: Option<DomainHandle>,
    svc_thread: Option<JoinHandle<()>>,
    h_svc_req: u32,
    h_svc_rep: u32,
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
        let (svc_req_tx, svc_req_rx) = cfg.kernel.create_channel(16, 16 * 1024 * 1024);
        let (svc_rep_tx, svc_rep_rx) = cfg.kernel.create_channel(16, 16 * 1024 * 1024);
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
        let h_svc_req = caps
            .insert(svc_req_tx)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
        let h_svc_rep = caps
            .insert(svc_rep_rx)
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
        };
        let broker = HostServiceBroker::new(
            Instant::now(),
            cfg.policy.clone(),
            Some(spawn_ctx),
            Some(evt_tx),
        );
        let svc_thread = std::thread::Builder::new()
            .name(cfg.svc_thread_name)
            .spawn(move || broker.run_loop(svc_req_rx, svc_rep_tx))
            .map_err(|e| CliError::Runtime(format!("failed to spawn host service thread: {e}")))?;

        let mut spec = DomainSpec::new(cfg.modules.js, "eval_ipc")
            .with_linked_module("unicode", cfg.modules.unicode)
            .with_linked_module("regexp", cfg.modules.regexp);
        for (bundle_id, loader, meta) in cfg.modules.node_bundles {
            spec = spec.with_lazy_precompiled_module(bundle_id, loader, meta);
        }
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.log_sink = Some(cfg.log_sink);
        // Node.js-style CLI sessions routinely compile large user JS files (e.g.
        // WPT `testharness.js` or bundled libraries) whose inline-IC WASM output
        // exceeds the conservative micro-domain kernel defaults.
        spec.max_dynamic_module_bytes = 16 * 1024 * 1024;
        spec.max_dynamic_code_bytes = 64 * 1024 * 1024;
        if cfg.unlimited_logs {
            spec.max_log_total_bytes = usize::MAX;
            spec.max_log_entries = usize::MAX;
        }
        spec.config = InstanceConfig {
            fuel_budget: cfg.fuel,
            ..InstanceConfig::default()
        };

        let domain = match cfg.kernel.spawn(spec) {
            Ok(h) => h,
            Err(e) => {
                // `spec` (and its `caps` holding `svc_req_tx`) has already been dropped,
                // so `svc_thread` will wake and exit immediately.
                let _ = svc_thread.join();
                return Err(CliError::Runtime(e.to_string()));
            }
        };

        Ok(Self {
            in_tx: Some(in_tx),
            out_rx,
            domain: Some(domain),
            svc_thread: Some(svc_thread),
            h_svc_req: h_svc_req.raw(),
            h_svc_rep: h_svc_rep.raw(),
            h_evt_rx: h_evt_rx.raw(),
            h_parent_rx,
            h_parent_tx,
            dirs,
        })
    }

    fn boot_envelope(&self, params: &BootParams<'_>) -> Vec<u8> {
        format_node_boot_envelope(
            self.h_svc_req,
            self.h_svc_rep,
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
    ) -> Result<Option<Result<u8, CliError>>, CliError> {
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
        if let Ok(boot_reply) = self.out_rx.recv_blocking()
            && let Some(early) = check_boot_reply(&boot_reply)
        {
            return Ok(Some(early));
        }
        Ok(None)
    }

    /// Gracefully shuts down the domain by closing its input channel, joining
    /// the domain to completion, and joining the host service thread.
    fn finish(mut self) -> (DomainOutcome, ChannelEndpoint) {
        self.in_tx.take();
        let outcome = self.domain.take().expect("domain present").join();
        if let Some(th) = self.svc_thread.take() {
            let _ = th.join();
        }
        // Replace `out_rx` via a clean extraction before `Drop` runs (Drop is a no-op
        // once `in_tx`, `domain`, and `svc_thread` are all `None`).
        let out_rx = self.out_rx.clone_placeholder_swap();
        (outcome, out_rx)
    }

    /// Splits a freshly spawned `NodeDomain` into its owned pieces for
    /// asynchronous worker management.
    fn into_parts(
        mut self,
    ) -> (
        ChannelEndpoint,
        ChannelEndpoint,
        DomainHandle,
        JoinHandle<()>,
    ) {
        let in_tx = self.in_tx.take().expect("in_tx present");
        let domain = self.domain.take().expect("domain present");
        let svc_thread = self.svc_thread.take().expect("svc_thread present");
        let out_rx = self.out_rx.clone_placeholder_swap();
        (in_tx, out_rx, domain, svc_thread)
    }
}

impl Drop for NodeDomain {
    fn drop(&mut self) {
        self.in_tx.take();
        if let Some(domain) = self.domain.take() {
            domain.cancel();
            let _ = domain.join_timeout(Duration::from_secs(2));
        }
        if let Some(th) = self.svc_thread.take() {
            let _ = th.join();
        }
    }
}

/// Extension trait to extract `out_rx` from `NodeDomain` without requiring
/// `Option<ChannelEndpoint>` overhead on every receive call.
trait EndpointSwap {
    fn clone_placeholder_swap(&mut self) -> ChannelEndpoint;
}

impl EndpointSwap for ChannelEndpoint {
    fn clone_placeholder_swap(&mut self) -> ChannelEndpoint {
        // `try_clone` on an active `ChannelEndpoint` always succeeds, and the
        // original `self` is immediately dropped by the caller's `Drop`.
        self.try_clone()
            .expect("live ChannelEndpoint clone succeeds")
    }
}

fn sanitize_boot_line_value(raw: &str) -> String {
    raw.replace('\r', "\\u000d").replace('\n', "\\u000a")
}

fn format_node_boot_envelope(
    svc_req: u32,
    svc_rep: u32,
    evt_rx: u32,
    parent_rx: u32,
    parent_tx: u32,
    dirs: &[(u32, String, bool)],
    params: &BootParams<'_>,
) -> Vec<u8> {
    let mut s = String::from("\0NODE_HOST\n");
    s.push_str(&format!("svc_req={svc_req}\n"));
    s.push_str(&format!("svc_rep={svc_rep}\n"));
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
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let code: i32 = rest
            .split('\n')
            .next()
            .unwrap_or("0")
            .trim()
            .parse()
            .unwrap_or(0);
        (None, code)
    } else if let Some(err_msg) = s.strip_prefix("Error: ") {
        (Some(err_msg.to_owned()), 1)
    } else {
        (None, 0)
    }
}

/// Spawns a child `node:worker_threads` domain on the same `Kernel`.
///
/// The guest worker only receives `from_worker_tx` for user `postMessage`
/// payloads; lifecycle notifications (`EVT_WORKER_ERR`, `EVT_WORKER_EXIT`) are
/// emitted directly onto `parent_evt_tx` by the host driver thread after
/// `fwd_thread` has drained every queued guest message, making protocol
/// spoofing via `parentPort.postMessage` impossible.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_worker_domain(
    ctx: WorkerSpawnCtx,
    worker_id: u32,
    is_eval: bool,
    code_or_path: String,
    worker_data_json: String,
    worker_cwd: Option<String>,
    from_parent_rx: ChannelEndpoint,
    from_worker_tx: ChannelEndpoint,
    from_worker_rx: ChannelEndpoint,
    parent_evt_tx: ChannelEndpoint,
    lease: ActiveWorkerLease,
) -> Result<WorkerLaunchHandles, String> {
    // Validate & read file-backed worker entrypoints BEFORE spawning any
    // domain or threads, strictly honoring `ctx.policy` FS confinement and
    // the parent domain's `process.chdir()` working directory.
    let (script_body, entry_path, is_esm) = if is_eval {
        (code_or_path.clone(), None, false)
    } else {
        if ctx.policy.deny_fs {
            return Err("EACCES: filesystem access denied by sandbox policy".to_owned());
        }
        let raw_path = Path::new(&code_or_path);
        let joined = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else if let Some(ref cwd) = worker_cwd {
            Path::new(cwd).join(raw_path)
        } else {
            raw_path.to_path_buf()
        };
        let lex = normalize_lexical_path(&joined);
        if !ctx.policy.allows_read_lexical(&lex) {
            return Err("EACCES: worker script outside allowed read roots".to_owned());
        }
        let canon = fs::canonicalize(&lex)
            .map_err(|e| format!("failed to resolve worker script `{code_or_path}`: {e}"))?;
        if !ctx.policy.allows_read(&canon) {
            return Err("EACCES: worker script outside allowed read roots".to_owned());
        }
        let body = fs::read_to_string(&canon)
            .map_err(|e| format!("failed to read worker script `{code_or_path}`: {e}"))?;
        let esm = matches!(
            detect_input_type(None, Some(&canon), body.as_bytes()),
            InputType::Module
        );
        (body, Some(canon.to_string_lossy().into_owned()), esm)
    };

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
        svc_thread_name: format!("shojs-worker-svc-{worker_id}"),
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: ctx.conditions.clone(),
        active_workers: Arc::clone(&ctx.active_workers),
        worker_parent_channels: Some((from_parent_rx, from_worker_tx)),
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
    let (in_tx, out_rx, domain_handle, svc_thread) = node_domain.into_parts();

    // Forward worker->parent user messages unconditionally as `EVT_WORKER_MSG`.
    let fwd_thread = match std::thread::Builder::new()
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
        }) {
        Ok(th) => th,
        Err(e) => {
            drop(in_tx);
            domain_handle.cancel();
            let _ = domain_handle.join_timeout(Duration::from_secs(2));
            let _ = svc_thread.join();
            return Err(format!("failed to spawn worker forwarder: {e}"));
        }
    };

    let finished = Arc::new(AtomicBool::new(false));
    let finished_bg = Arc::clone(&finished);
    let worker_entry_spec = entry_path;
    // Keep `svc_thread` and `fwd_thread` recoverable if spawning `driver_thread`
    // itself fails so no OS thread is ever detached on error.
    let helper_threads = Arc::new(Mutex::new(Some((svc_thread, fwd_thread))));
    let helper_threads_bg = Arc::clone(&helper_threads);

    let driver_thread = match std::thread::Builder::new()
        .name(format!("shojs-worker-run-{worker_id}"))
        .spawn(move || {
            let _guard = WorkerDriverGuard {
                finished: finished_bg,
                _lease: lease,
            };
            let (err_opt, exit_code) = (|| -> (Option<String>, i32) {
                if in_tx.send_blocking(boot).is_err() {
                    return (None, 1);
                }
                if let Ok(boot_reply) = out_rx.recv_blocking() {
                    let s = String::from_utf8_lossy(&boot_reply);
                    if s.starts_with("\0EXIT") || s.starts_with("Error: ") {
                        drop(in_tx);
                        return parse_worker_reply(&boot_reply);
                    }
                } else {
                    drop(in_tx);
                    return (None, 1);
                }

                if is_esm && let Some(ref ep) = worker_entry_spec {
                    let mut reg = Vec::with_capacity(6 + ep.len() + script_body.len());
                    reg.extend_from_slice(b"\0MOD\n");
                    reg.extend_from_slice(ep.as_bytes());
                    reg.push(b'\n');
                    reg.extend_from_slice(script_body.as_bytes());
                    let _ = in_tx.send_blocking(reg);
                    let _ = out_rx.recv_blocking();
                    let _ = in_tx.send_blocking(format!("\0RUN_MOD\n{ep}").into_bytes());
                } else {
                    let _ = in_tx.send_blocking(script_body.into_bytes());
                }
                drop(in_tx);

                match out_rx.recv_blocking() {
                    Ok(reply) => parse_worker_reply(&reply),
                    Err(_) => (None, 1),
                }
            })();

            // Wait for the guest's `from_worker_tx` and `svc_req_tx` to close
            // as the domain exits, ensuring every queued `EVT_WORKER_MSG` is
            // delivered to `parent_evt_tx` strictly before `EVT_WORKER_ERR`/`EXIT`.
            if let Ok(mut slot) = helper_threads_bg.lock()
                && let Some((svc_th, fwd_th)) = slot.take()
            {
                let _ = svc_th.join();
                let _ = fwd_th.join();
            }
            if let Some(err_msg) = err_opt {
                send_worker_err(&parent_evt_tx, worker_id, &err_msg);
            }
            send_worker_exit(&parent_evt_tx, worker_id, exit_code);
        }) {
        Ok(th) => th,
        Err(e) => {
            domain_handle.cancel();
            let _ = domain_handle.join_timeout(Duration::from_secs(2));
            if let Ok(mut slot) = helper_threads.lock()
                && let Some((svc_th, fwd_th)) = slot.take()
            {
                let _ = svc_th.join();
                let _ = fwd_th.join();
            }
            return Err(format!("failed to spawn worker driver: {e}"));
        }
    };

    Ok(WorkerLaunchHandles {
        domain: domain_handle,
        driver_thread,
        finished,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bytes(
    builtins: &BuiltinRegistry,
    explicit_type: Option<InputType>,
    path: Option<&Path>,
    bytes: &[u8],
    wasm_func: &str,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, CliError> {
    match detect_input_type(explicit_type, path, bytes) {
        InputType::Wasm => {
            run_wasm_bytes(bytes, wasm_func, fuel, workers)?;
            Ok(0)
        }
        InputType::Js | InputType::Commonjs => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| CliError::Io(format!("script is not valid UTF-8: {e}")))?;
            let modules = builtins.resolve_js_modules()?;
            run_js_script(
                modules, path, script, false, fuel, workers, policy, argv, conditions, preloads,
            )
        }
        InputType::Module => {
            let script = std::str::from_utf8(bytes)
                .map_err(|e| CliError::Io(format!("module is not valid UTF-8: {e}")))?;
            let modules = builtins.resolve_js_modules()?;
            run_js_module(
                modules, path, script, fuel, workers, policy, argv, conditions, preloads,
            )
        }
    }
}

pub(crate) fn run_wasm_bytes(
    bytes: &[u8],
    export: &str,
    fuel: u64,
    workers: usize,
) -> Result<(), CliError> {
    let compiled = Engine::new()
        .compile(bytes)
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

fn decode_guest_reply(reply: &[u8], print_result: bool) -> Result<u8, CliError> {
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let (code_str, body) = rest.split_once('\n').unwrap_or((rest, ""));
        let code_i32: i32 = code_str.trim().parse().unwrap_or(0);
        if print_result && !body.is_empty() {
            write_stdout_line(body);
        }
        return Ok((code_i32 & 0xff) as u8);
    }
    if s.starts_with("Error: ") {
        return Err(CliError::Guest(s.into_owned()));
    }
    if print_result {
        write_stdout_line(&s);
    }
    Ok(0)
}

/// Inspects the guest reply to `\0NODE_HOST\n` bootstrap + `-r` preloads.
/// Returns `Some(Result)` when bootstrap exited early (`process.exit`) or threw.
fn check_boot_reply(reply: &[u8]) -> Option<Result<u8, CliError>> {
    let s = String::from_utf8_lossy(reply);
    if let Some(rest) = s.strip_prefix("\0EXIT") {
        let code_str = rest.split('\n').next().unwrap_or("0").trim();
        let code = code_str.parse::<i32>().unwrap_or(0);
        return Some(Ok((code & 0xff) as u8));
    }
    if s.starts_with("Error: ") {
        return Some(Err(CliError::Guest(s.into_owned())));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_js_script(
    modules: JsModules,
    entry_path: Option<&Path>,
    script: &str,
    print_result: bool,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, CliError> {
    let kernel = Arc::new(Kernel::new(workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy,
        fuel,
        argv,
        cwd_override: None,
        attach_stdio: true,
        in_slots: 8,
        in_max_msg: script.len().max(128 * 1024),
        out_slots: 8,
        svc_thread_name: "shojs-host-svc".to_owned(),
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
    })?;

    let entry_str = entry_path.map(|p| p.to_string_lossy().into_owned());
    let mode = if entry_path.is_some() {
        "commonjs"
    } else {
        "script"
    };
    if let Some(early) = domain.boot(
        conditions,
        preloads,
        entry_str.as_deref(),
        mode,
        print_result,
    )? {
        let _ = domain.finish();
        return early;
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

    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80;
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80;

    let read_quoted = |bytes: &[u8], pos: &mut usize| -> Option<String> {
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
    };

    let skip_template_chunk =
        |bytes: &[u8], pos: &mut usize, stack: &mut Vec<usize>, regex_allowed: &mut bool| {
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
        };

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
            i += 1;
            let mut in_class = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if c == b'[' {
                    in_class = true;
                } else if c == b']' {
                    in_class = false;
                } else if c == b'/' && !in_class {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if c == b'\n' || c == b'\r' {
                    break;
                }
                i += 1;
            }
            regex_allowed = false;
            continue;
        }
        // String literal.
        if b == b'\'' || b == b'"' {
            let _ = read_quoted(bytes, &mut i);
            regex_allowed = false;
            continue;
        }
        // Template literal start.
        if b == b'`' {
            i += 1;
            skip_template_chunk(bytes, &mut i, &mut template_brace_stack, &mut regex_allowed);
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
                    skip_template_chunk(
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
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident(bytes[i]) {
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
                    && let Some(spec) = read_quoted(bytes, &mut j)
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
            if !visited.insert(key.clone()) {
                continue;
            }
            if let Ok(src) = fs::read_to_string(&found_canon) {
                bundle.push((key, src.clone()));
                queue.push_back((found, src));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_js_module(
    modules: JsModules,
    entry_path: Option<&Path>,
    entry_source: &str,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    argv: Vec<String>,
    conditions: &[String],
    preloads: &[String],
) -> Result<u8, CliError> {
    let entry_spec = if let Some(path) = entry_path {
        normalize_lexical_path(path).to_string_lossy().into_owned()
    } else {
        "/stdin.mjs".to_owned()
    };
    let mut bundle = vec![(entry_spec.clone(), entry_source.to_owned())];
    if let Some(path) = entry_path
        && (policy.deny_fs || !policy.allow_read.is_empty())
    {
        collect_relative_esm_graph(path, entry_source, policy, &mut bundle);
    }

    let max_msg = bundle
        .iter()
        .map(|(k, v)| k.len() + v.len() + 16)
        .max()
        .unwrap_or(128 * 1024)
        .max(128 * 1024);
    let kernel = Arc::new(Kernel::new(workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy,
        fuel,
        argv,
        cwd_override: None,
        attach_stdio: true,
        in_slots: bundle.len() + 8,
        in_max_msg: max_msg,
        out_slots: bundle.len() + 8,
        svc_thread_name: "shojs-host-svc".to_owned(),
        log_sink: default_log_sink(),
        unlimited_logs: false,
        conditions: conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
    })?;

    if let Some(early) = domain.boot(conditions, preloads, Some(&entry_spec), "module", false)? {
        let _ = domain.finish();
        return early;
    }

    for (mod_spec, mod_src) in &bundle {
        let msg = format!("\0MOD\n{mod_spec}\n{mod_src}");
        domain.send(msg.into_bytes())?;
        let _ = domain.recv();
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_repl(
    modules: JsModules,
    fuel: u64,
    workers: usize,
    policy: &SandboxPolicy,
    conditions: &[String],
    preloads: &[String],
) -> Result<(), CliError> {
    let stdin = io::stdin();
    let out = Arc::new(Mutex::new(io::stdout()));
    let stderr = io::stderr();
    run_repl_io(
        modules,
        fuel,
        workers,
        stdin.lock(),
        out,
        stderr,
        true,
        policy,
        conditions,
        preloads,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_repl_io<R: BufRead, W: Write + Send + 'static, E: Write>(
    modules: JsModules,
    fuel: u64,
    workers: usize,
    mut reader: R,
    out: Arc<Mutex<W>>,
    mut err: E,
    show_banner: bool,
    policy: &SandboxPolicy,
    conditions: &[String],
    preloads: &[String],
) -> Result<(), CliError> {
    let log_out = Arc::clone(&out);
    let log_sink: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |line: &str| {
        if let Ok(mut w) = log_out.lock() {
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    });

    let kernel = Arc::new(Kernel::new(workers));
    let domain = NodeDomain::spawn(NodeDomainConfig {
        kernel,
        modules,
        policy,
        fuel,
        argv: build_node_argv("", &[]),
        cwd_override: None,
        attach_stdio: false,
        in_slots: 8,
        in_max_msg: 256 * 1024,
        out_slots: 8,
        svc_thread_name: "shojs-repl-svc".to_owned(),
        log_sink,
        unlimited_logs: true,
        conditions: conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
    })?;

    if let Some(early) = domain.boot(conditions, preloads, None, "repl", false)? {
        let _ = domain.finish();
        return early.map(|_| ());
    }

    if show_banner && let Ok(mut w) = out.lock() {
        let _ = writeln!(
            w,
            "Welcome to shojs v{} (type `.exit` or Ctrl-D to quit)",
            shoken::version()
        );
    }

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
            Ok(reply) => {
                let s = String::from_utf8_lossy(&reply);
                if let Some(rest) = s.strip_prefix("\0EXIT") {
                    if let Some((_, body)) = rest.split_once('\n')
                        && !body.is_empty()
                        && let Ok(mut w) = out.lock()
                    {
                        let _ = writeln!(w, "{body}");
                    }
                    break;
                }
                if s.starts_with("Error: ") {
                    let _ = writeln!(err, "{s}");
                } else if let Ok(mut w) = out.lock() {
                    let _ = writeln!(w, "{s}");
                }
            }
            Err(_) => break,
        }
    }

    let (outcome, _out_rx) = domain.finish();
    match outcome.result {
        Ok(_) => Ok(()),
        Err(trap) => Err(CliError::Runtime(format!("error: {trap}"))),
    }
}
