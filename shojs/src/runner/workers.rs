//! Child `node:worker_threads` native OS-thread runner and message forwarder.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

use shoken::{ChannelEndpoint, NativeRingCancelHandle};

use crate::cli::{InputType, build_node_argv, detect_input_type};
use crate::runner::{
    BootParams, NativeNodeSession, NativeSessionConfig, SessionOutcome, default_log_sink,
    validate_module_spec,
};
use crate::sandbox::{SandboxPolicy, normalize_lexical_path};
use crate::service::{
    ActiveWorkerLease, EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, WorkerSpawnCtx,
};

/// Parameters for launching a child `node:worker_threads` OS thread.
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
/// `node:worker_threads` OS thread so every thread is deterministically
/// cancelled and joined on completion, `terminate()`, or parent shutdown.
pub(crate) struct WorkerLaunchHandles {
    pub(crate) cancel_handle: NativeRingCancelHandle,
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

fn outcome_to_worker_result(outcome: SessionOutcome) -> (Option<String>, i32) {
    match outcome {
        SessionOutcome::Exit { code, .. } => (None, code),
        SessionOutcome::Error(err) => (
            Some(err.strip_prefix("Error: ").unwrap_or(&err).to_owned()),
            1,
        ),
        SessionOutcome::Value(_) => (None, 0),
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

/// Spawns a child `node:worker_threads` native runtime on its own OS thread.
///
/// The worker only receives `from_worker_tx` for user `postMessage` payloads;
/// lifecycle notifications (`EVT_WORKER_ERR`, `EVT_WORKER_EXIT`) are emitted
/// directly onto `parent_evt_tx` by the driver thread after `fwd_thread` has
/// drained every queued message, making protocol spoofing via
/// `parentPort.postMessage` impossible.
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

    // Validate & read file-backed worker entrypoints BEFORE spawning any threads.
    let (script_body, entry_path, is_esm) =
        resolve_worker_entrypoint(&ctx.policy, is_eval, &code_or_path, worker_cwd.as_deref())?;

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

    let finished = Arc::new(AtomicBool::new(false));
    let finished_bg = Arc::clone(&finished);
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<NativeRingCancelHandle, String>>(1);

    let driver_thread = std::thread::Builder::new()
        .name(format!("shojs-worker-run-{worker_id}"))
        .spawn(move || {
            let _guard = WorkerDriverGuard {
                finished: finished_bg,
                _lease: lease,
            };

            let session_res = NativeNodeSession::new(NativeSessionConfig {
                policy: &ctx.policy,
                fuel: ctx.fuel,
                max_memory_pages: ctx.max_memory_pages,
                argv,
                exec_argv: ctx.exec_argv.clone(),
                cwd_override: worker_cwd,
                attach_stdio: true,
                stdio_override: None,
                log_sink: default_log_sink(),
                conditions: ctx.conditions.clone(),
                active_workers: Arc::clone(&ctx.active_workers),
                worker_parent_channels: Some((from_parent_rx, from_worker_tx)),
                code_cache: ctx.code_cache.clone(),
                no_osr: ctx.no_osr,
                no_strip_types: ctx.no_strip_types,
                test_name_pattern: None,
            });
            let mut session = match session_res {
                Ok(s) => s,
                Err(e) => {
                    let _ = init_tx.send(Err(e.to_string()));
                    return;
                }
            };

            // Spawn forwarder thread only after session initialization succeeds.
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
                    drop(session);
                    let _ = init_tx.send(Err(format!("failed to spawn worker forwarder: {e}")));
                    return;
                }
            };

            let _ = init_tx.send(Ok(session.cancel_handle()));

            let mode = if is_esm {
                "module"
            } else if entry_path.is_some() {
                "commonjs"
            } else {
                "script"
            };
            let (err_opt, exit_code) = if let Some(early) = session.boot(&BootParams {
                worker_id,
                worker_data: Some(&worker_data_json),
                conditions: &ctx.conditions,
                preloads: &[],
                entry_path: entry_path.as_deref(),
                mode,
                print_result: false,
            }) {
                outcome_to_worker_result(early)
            } else if is_esm && let Some(ep) = entry_path.as_deref() {
                session.register_module(ep, &script_body);
                outcome_to_worker_result(session.run_module(ep))
            } else {
                outcome_to_worker_result(session.eval_script(&script_body))
            };

            // Drop `session` BEFORE joining `fwd_thread` so `from_worker_tx`
            // closes and every queued `EVT_WORKER_MSG` flushes to `parent_evt_tx`
            // strictly before `EVT_WORKER_ERR` / `EVT_WORKER_EXIT`.
            drop(session);
            let _ = fwd_thread.join();

            if let Some(err_msg) = err_opt {
                send_worker_err(&parent_evt_tx, worker_id, &err_msg);
            }
            send_worker_exit(&parent_evt_tx, worker_id, exit_code);
        })
        .map_err(|e| format!("failed to spawn worker driver: {e}"))?;

    match init_rx.recv() {
        Ok(Ok(cancel_handle)) => Ok(WorkerLaunchHandles {
            cancel_handle,
            driver_thread,
            finished,
        }),
        Ok(Err(e)) => {
            let _ = driver_thread.join();
            Err(e)
        }
        Err(_) => {
            let _ = driver_thread.join();
            Err("worker driver exited before initialization completed".to_owned())
        }
    }
}
