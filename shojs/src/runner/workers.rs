//! Child `node:worker_threads` guest domain spawner and message forwarder.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use shoken::{ChannelEndpoint, DomainHandle};

use crate::cli::{InputType, build_node_argv, detect_input_type};
use crate::runner::{
    BootParams, GuestReply, NodeDomain, NodeDomainConfig, default_log_sink,
    encode_eval_script_frame, encode_register_module_frame, encode_run_module_frame,
    parse_guest_reply, validate_module_spec,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};
use crate::service::{
    ActiveWorkerLease, EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, SharedServiceBroker,
    WorkerSpawnCtx,
};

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
        max_memory_pages: ctx.max_memory_pages,
        argv,
        exec_argv: ctx.exec_argv.clone(),
        cwd_override: worker_cwd,
        attach_stdio: true,
        stdio_override: None,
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
        no_strip_types: ctx.no_strip_types,
        test_name_pattern: None,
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
        let reg = encode_register_module_frame(ep, &script_body);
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
        if in_tx.send_blocking(encode_run_module_frame(ep)).is_err() {
            return (None, 1);
        }
    } else if in_tx
        .send_blocking(encode_eval_script_frame(&script_body))
        .is_err()
    {
        return (None, 1);
    }
    drop(in_tx);

    match out_rx.recv_blocking() {
        Ok(reply) => parse_worker_reply(&reply),
        Err(_) => (None, 1),
    }
}
