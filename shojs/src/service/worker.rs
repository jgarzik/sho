//! `node:worker_threads` host-side worker lifecycle and message dispatch.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use shoken::{DomainHandle, Kernel};

use crate::cli::JsModules;
use crate::runner::WorkerSpawnRequest;
use crate::sandbox::SandboxPolicy;

use super::os::validate_sandbox_dir;
use super::{HostServiceBroker, ServiceError, SliceReader};

/// Maximum concurrent worker threads across the entire process tree.
const MAX_WORKERS: usize = 32;
/// Bounded per-worker outbound message queue depth.
const MAX_WORKER_OUTBOUND_QUEUE: usize = 1024;

/// RAII lease on the process-wide `active_workers` slot. Dropping the lease
/// always decrements `active_workers` exactly once.
pub(crate) struct ActiveWorkerLease {
    counter: Arc<AtomicUsize>,
}

impl ActiveWorkerLease {
    fn try_acquire(counter: &Arc<AtomicUsize>, max: usize) -> Option<Self> {
        let prev = counter.fetch_add(1, Ordering::AcqRel);
        if prev >= max {
            counter.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self {
            counter: Arc::clone(counter),
        })
    }
}

impl Drop for ActiveWorkerLease {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII handle owning a spawned `node:worker_threads` domain and all of its
/// host-side helper threads so every thread is deterministically joined on
/// worker completion, explicit `terminate()`, or parent domain shutdown.
pub(super) struct SpawnedWorker {
    to_worker_queue: Option<mpsc::SyncSender<Vec<u8>>>,
    domain: Option<DomainHandle>,
    domain_timed_out: bool,
    tx_thread: Option<JoinHandle<()>>,
    driver_thread: Option<JoinHandle<()>>,
    finished: Arc<AtomicBool>,
}

impl SpawnedWorker {
    /// Cancels/joins the guest domain and its outbound `tx_thread` without
    /// blocking on `driver_thread` (which may be waiting for the parent domain
    /// to drain `evt_rx`). Returns `true` if the guest domain exited cleanly
    /// within `domain_timeout`.
    fn stop_domain_and_tx(&mut self, cancel: bool, domain_timeout: Duration) -> bool {
        self.to_worker_queue.take();
        let exited = match self.domain.take() {
            Some(domain) => {
                if cancel {
                    domain.cancel();
                }
                let ok = domain.join_timeout(domain_timeout).is_ok();
                if !ok {
                    self.domain_timed_out = true;
                }
                ok
            }
            None => !self.domain_timed_out,
        };
        // Only join `tx_thread` when the worker domain has exited (guaranteeing
        // `from_parent_rx` closed so `send_blocking` cannot block forever).
        if let Some(th) = self.tx_thread.take()
            && exited
        {
            let _ = th.join();
        }
        exited
    }

    /// Non-blocking reap safe to invoke from an inline `OP_IPC_CALL` on a
    /// kernel worker thread (including `--workers 1`): only joins threads when
    /// both `finished` is set and the child domain has already completed.
    /// Returns `true` if fully reaped and safe to drop immediately.
    fn try_reap_nonblocking(&mut self) -> bool {
        if !self.finished.load(Ordering::Acquire) {
            return false;
        }
        if let Some(domain) = self.domain.take() {
            match domain.join_timeout(Duration::ZERO) {
                Ok(_) => {}
                Err(still_finishing) => {
                    self.domain = Some(still_finishing);
                    return false;
                }
            }
        }
        self.to_worker_queue.take();
        if let Some(th) = self.tx_thread.take() {
            let _ = th.join();
        }
        if let Some(th) = self.driver_thread.take() {
            let _ = th.join();
        }
        true
    }

    fn shutdown(&mut self, cancel: bool, domain_timeout: Duration) {
        let exited = self.stop_domain_and_tx(cancel, domain_timeout);
        if let Some(th) = self.driver_thread.take()
            && (exited || self.finished.load(Ordering::Acquire))
        {
            let _ = th.join();
        }
    }
}

impl Drop for SpawnedWorker {
    fn drop(&mut self) {
        let still_running = !self.finished.load(Ordering::Acquire);
        self.shutdown(still_running, Duration::from_secs(2));
    }
}

/// Shared launch context allowing a running domain to spawn `node:worker_threads`
/// peer domains on the same `shoken::Kernel`.
#[derive(Clone)]
pub(crate) struct WorkerSpawnCtx {
    pub(crate) kernel: Arc<Kernel>,
    pub(crate) modules: JsModules,
    pub(crate) policy: SandboxPolicy,
    pub(crate) fuel: u64,
    pub(crate) max_memory_pages: u32,
    pub(crate) exec_argv: Vec<String>,
    pub(crate) conditions: Vec<String>,
    /// Process-wide active worker counter shared across the entire worker tree.
    pub(crate) active_workers: Arc<AtomicUsize>,
    pub(crate) code_cache: Option<Arc<dyn shoken::CodeCache>>,
    pub(crate) no_osr: bool,
    pub(crate) no_strip_types: bool,
}

impl HostServiceBroker {
    pub(super) fn reap_finished_workers(&mut self) {
        let mut still_draining = Vec::new();
        for mut w in self.draining_workers.drain(..) {
            if !w.try_reap_nonblocking() {
                still_draining.push(w);
            }
        }
        self.draining_workers = still_draining;

        let done_ids: Vec<u32> = self
            .workers
            .iter()
            .filter_map(|(&id, w)| w.finished.load(Ordering::Acquire).then_some(id))
            .collect();
        for id in done_ids {
            if let Some(mut w) = self.workers.remove(&id)
                && !w.try_reap_nonblocking()
            {
                self.draining_workers.push(w);
            }
        }
    }

    pub(super) fn handle_worker_spawn(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        self.reap_finished_workers();
        let Some(ctx) = self.spawn_ctx.clone() else {
            return Err(ServiceError::new(
                "worker_threads not enabled in this domain",
            ));
        };
        if self.workers.len() >= MAX_WORKERS {
            return Err(ServiceError::new(
                "maximum concurrent worker_threads limit exceeded",
            ));
        }
        let lease = ActiveWorkerLease::try_acquire(&ctx.active_workers, MAX_WORKERS)
            .ok_or_else(|| ServiceError::new("maximum concurrent worker_threads limit exceeded"))?;
        let Some(parent_evt) = self.parent_evt_tx.as_ref().and_then(|ep| ep.try_clone()) else {
            return Err(ServiceError::new("parent worker event channel unavailable"));
        };
        let mut r = SliceReader::new(body);
        let is_eval = r.read_u8()? != 0;
        let code_or_path = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 worker entrypoint"))?
            .to_owned();
        let worker_data_json = std::str::from_utf8(r.read_len32_bytes()?)
            .map_err(|_| ServiceError::new("invalid UTF-8 workerData"))?
            .to_owned();
        let worker_cwd = if !r.is_empty() {
            let cwd_bytes = r.read_len32_bytes()?;
            if cwd_bytes.is_empty() {
                None
            } else {
                let raw_cwd = std::str::from_utf8(cwd_bytes)
                    .map_err(|_| ServiceError::new("invalid UTF-8 worker cwd"))?;
                if self.policy.deny_fs {
                    // Under `--deny-fs`, guests cannot change working directory
                    // to arbitrary host paths; inherit default `/` instead.
                    None
                } else {
                    Some(validate_sandbox_dir(&self.policy, raw_cwd)?)
                }
            }
        } else {
            None
        };

        let mut worker_id = self.next_worker_id;
        while worker_id == 0 || self.workers.contains_key(&worker_id) {
            worker_id = worker_id.wrapping_add(1);
        }
        self.next_worker_id = worker_id.wrapping_add(1).max(1);

        let (to_worker_tx, from_parent_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);
        let (from_worker_tx, from_worker_rx) = ctx.kernel.create_channel(64, 16 * 1024 * 1024);

        // Spawn bounded host-side outbound message pump BEFORE launching the
        // worker domain so any failure here drops `lease` cleanly with no
        // running domain to tear down.
        let (to_worker_queue, to_worker_rx) =
            mpsc::sync_channel::<Vec<u8>>(MAX_WORKER_OUTBOUND_QUEUE);
        let tx_thread = std::thread::Builder::new()
            .name(format!("shojs-worker-tx-{worker_id}"))
            .spawn(move || {
                while let Ok(msg) = to_worker_rx.recv() {
                    if to_worker_tx.send_blocking(msg).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| ServiceError::new(format!("failed to spawn worker sender: {e}")))?;

        let req = WorkerSpawnRequest {
            ctx,
            worker_id,
            is_eval,
            code_or_path,
            worker_data_json,
            worker_cwd,
            from_parent_rx,
            from_worker_tx,
            from_worker_rx,
            parent_evt_tx: parent_evt,
            lease,
        };
        let launched = match crate::runner::spawn_worker_domain(req) {
            Ok(h) => h,
            Err(e) => {
                drop(to_worker_queue);
                let _ = tx_thread.join();
                return Err(ServiceError::new(e));
            }
        };

        self.workers.insert(
            worker_id,
            SpawnedWorker {
                to_worker_queue: Some(to_worker_queue),
                domain: Some(launched.domain),
                domain_timed_out: false,
                tx_thread: Some(tx_thread),
                driver_thread: Some(launched.driver_thread),
                finished: launched.finished,
            },
        );
        out.extend_from_slice(&worker_id.to_le_bytes());
        Ok(())
    }

    pub(super) fn handle_worker_post(&mut self, body: &[u8]) -> Result<(), ServiceError> {
        self.reap_finished_workers();
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        let msg = r.read_rest();
        let w = self
            .workers
            .get(&worker_id)
            .ok_or_else(|| ServiceError::new(format!("unknown worker id {worker_id}")))?;
        let tx = w
            .to_worker_queue
            .as_ref()
            .ok_or_else(|| ServiceError::new("worker postMessage failed: worker channel closed"))?;
        tx.try_send(msg.to_vec()).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => {
                ServiceError::new("worker postMessage failed: outbound queue full")
            }
            mpsc::TrySendError::Disconnected(_) => {
                ServiceError::new("worker postMessage failed: worker channel closed")
            }
        })?;
        Ok(())
    }

    pub(super) fn handle_worker_terminate(&mut self, body: &[u8]) -> Result<(), ServiceError> {
        self.reap_finished_workers();
        let mut r = SliceReader::new(body);
        let worker_id = r.read_u32()?;
        if let Some(mut w) = self.workers.remove(&worker_id) {
            // Cancel non-blockingly so calling `terminate()` from an inline
            // `OP_IPC_CALL` on a single-worker kernel (`--workers 1`) never
            // blocks waiting for the cancelled child domain to be scheduled.
            w.to_worker_queue.take();
            if let Some(domain) = w.domain.as_ref() {
                domain.cancel();
            }
            if !w.try_reap_nonblocking() {
                self.draining_workers.push(w);
            }
        }
        Ok(())
    }
}
