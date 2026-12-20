//! Bounded lazy background Cranelift compilation worker pool.
//!
//! Runs Cranelift compilation off bounded guest `FiberStack`s on reusable
//! 8 MiB OS threads (`sho-cranelift-*`) so deep ISLE lowering frames never
//! touch a fiber stack guard page. Synchronous callers (`run_on_compiler_stack`)
//! always enqueue and await completion; asynchronous background tier-up/OSR
//! callers (`submit_bg_compile`) enforce a strict pending queue bound so
//! untrusted guests cannot flood memory or starve sync compiles.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};

use crate::compile::CompileError;

/// Maximum queued background async compilation jobs across the process.
const MAX_BG_ASYNC_QUEUE: usize = 64;
/// Stack size for each Cranelift worker thread (deep ISLE lowering headroom).
const COMPILER_STACK_BYTES: usize = 8 * 1024 * 1024;

type Job = Box<dyn FnOnce() + Send + 'static>;

struct PoolQueue {
    /// High-priority synchronous jobs (never rejected by async queue caps).
    sync_jobs: VecDeque<Job>,
    /// Bounded best-effort background Tier-2 / OSR jobs.
    bg_jobs: VecDeque<Job>,
}

struct CompilerPool {
    state: Mutex<PoolQueue>,
    cv: Condvar,
}

impl CompilerPool {
    fn global() -> Option<&'static Self> {
        static POOL: OnceLock<Option<&'static CompilerPool>> = OnceLock::new();
        *POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, 2);
            let pool: &'static CompilerPool = Box::leak(Box::new(CompilerPool {
                state: Mutex::new(PoolQueue {
                    sync_jobs: VecDeque::new(),
                    bg_jobs: VecDeque::new(),
                }),
                cv: Condvar::new(),
            }));
            let mut spawned = 0usize;
            for idx in 0..num_threads {
                let res = std::thread::Builder::new()
                    .name(format!("sho-cranelift-{idx}"))
                    .stack_size(COMPILER_STACK_BYTES)
                    .spawn(move || worker_main(pool));
                if res.is_ok() {
                    spawned += 1;
                }
            }
            if spawned == 0 { None } else { Some(pool) }
        })
    }
}

fn worker_main(pool: &'static CompilerPool) {
    loop {
        let job = {
            let mut q = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = q.sync_jobs.pop_front() {
                    break j;
                }
                if let Some(j) = q.bg_jobs.pop_front() {
                    break j;
                }
                q = pool.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}

/// Runs `f` synchronously on a Cranelift compiler worker thread with an 8 MiB
/// stack, returning its result.
pub(crate) fn run_on_compiler_stack<T, F>(f: F) -> Result<T, CompileError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, CompileError> + Send + 'static,
{
    let pool =
        CompilerPool::global().ok_or(CompileError::LimitExceeded("cranelift helper thread"))?;
    let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
    let job: Job = Box::new(move || {
        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            Ok(r) => r,
            Err(_) => Err(CompileError::LimitExceeded("cranelift compiler panicked")),
        };
        let _ = reply_tx.send(res);
    });
    {
        let mut q = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        q.sync_jobs.push_back(job);
    }
    pool.cv.notify_one();
    reply_rx
        .recv()
        .map_err(|_| CompileError::LimitExceeded("cranelift compiler panicked"))?
}

/// Submits a non-blocking background compilation job to the Cranelift worker
/// pool. Returns `false` if the bounded async queue is full or no worker
/// thread could be spawned.
pub(crate) fn submit_bg_compile<F>(f: F) -> bool
where
    F: FnOnce() + Send + 'static,
{
    let Some(pool) = CompilerPool::global() else {
        return false;
    };
    {
        let mut q = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if q.bg_jobs.len() >= MAX_BG_ASYNC_QUEUE {
            return false;
        }
        q.bg_jobs.push_back(Box::new(f));
    }
    pool.cv.notify_one();
    true
}
