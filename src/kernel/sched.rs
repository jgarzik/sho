use super::abi::{
    DomainCompletion, LogBuffer, WORKER_CANCEL_TAG, WORKER_IO_TAG_BASE, WORKER_TIMER_TAG_BASE,
    WORKER_WAKE_TAG,
};
use super::dynamic::DomainDynamicCodeState;
use super::io_ctx::{BlockingPool, DomainRingState, WorkerIoCtx};
use super::ring::register_kernel_abi;
use super::subfiber::abort_all_sub_fibers;
use super::{DomainHandle, DomainOutcome, DomainSpec};
use crate::fiber::{FiberStack, FiberStackPool, fiber_switch};
use crate::ipc::{CapTable, ChannelEndpoint, DomainId, WakeFn, lock_unpoisoned};
use crate::runtime::{EPOCH_CANCELLED, EPOCH_YIELD, Instance, LinkError, Val, VmCtx};
use crate::trap::{
    Trap, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack, install_signal_handler,
};
use crate::uring::{IoUring, IoUringFd, KernelTimespec, send_msg_ring_wakeup};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Scheduler & worker `io_uring` engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SchedState {
    Runnable,
    Running,
    Blocking,
    NotifiedWhileBlocking,
    Parked,
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum YieldReason {
    None,
    Preempt,
    Blocked,
    Finished,
}

pub(super) struct DomainExec {
    pub(super) entry_export: String,
    pub(super) args: Vec<Val>,
    pub(super) instance: Box<Instance>,
    pub(super) trap_frame_ptr: *mut TrapFrame,
    pub(super) stack: Option<FiberStack>,
    pub(super) saved_rsp: usize,
    pub(super) worker_sched_rsp: usize,
    pub(super) started: bool,
    pub(super) yield_reason: YieldReason,
    pub(super) yields: u64,
    pub(super) outcome: Option<Result<Vec<Val>, Trap>>,
    pub(super) caps: Arc<Mutex<CapTable>>,
    pub(super) logs: Arc<Mutex<LogBuffer>>,
    pub(super) ring_state: Arc<Mutex<DomainRingState>>,
    pub(super) dynamic_code: Arc<Mutex<DomainDynamicCodeState>>,
    /// Declared after `instance` so the `Arc<AtomicBool>` backing `instance`'s
    /// raw cancellation flag pointer outlives `instance` during drop.
    pub(super) _cancelled: Arc<AtomicBool>,
}

/// RAII raw-pointer owner for a heap-allocated [`DomainExec`].
pub(super) struct RawDomainExec(NonNull<DomainExec>);

// SAFETY: Exclusively owns its `DomainExec` allocation and is transferred
// between worker threads only while the fiber is suspended.
unsafe impl Send for RawDomainExec {}

impl RawDomainExec {
    pub(super) fn new(exec: DomainExec) -> Self {
        let ptr = Box::into_raw(Box::new(exec));
        // SAFETY: `Box::into_raw` is always non-null.
        Self(unsafe { NonNull::new_unchecked(ptr) })
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *mut DomainExec {
        self.0.as_ptr()
    }

    /// Reclaims the owned `Box<DomainExec>` once the fiber has never started or
    /// has completely finished (zero suspended references remain).
    ///
    /// # Safety
    /// Caller guarantees no fiber frame or TLS pointer holds any reference into
    /// this `DomainExec`.
    pub(super) unsafe fn into_box(self) -> Box<DomainExec> {
        let ptr = self.0.as_ptr();
        std::mem::forget(self);
        // SAFETY: Allocated via `Box::into_raw`; exclusive ownership guaranteed.
        unsafe { Box::from_raw(ptr) }
    }
}

impl Drop for RawDomainExec {
    fn drop(&mut self) {
        // SAFETY: Allocated via `Box::into_raw`; dropped only during teardown
        // after no suspended fiber references remain.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) };
    }
}

pub(super) struct DomainSlot {
    pub(super) id: DomainId,
    pub(super) home_worker: usize,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) epoch_interrupt: Arc<AtomicU64>,
    pub(super) state: Mutex<SchedState>,
    pub(super) exec: Mutex<Option<RawDomainExec>>,
    pub(super) completion: Arc<(Mutex<DomainCompletion>, Condvar)>,
}

pub(super) struct TimerEntry {
    pub(super) deadline: Instant,
    pub(super) seq: u64,
    pub(super) slot: Weak<DomainSlot>,
    pub(super) cancelled: Arc<AtomicBool>,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.seq == other.seq
    }
}
impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.deadline
            .cmp(&other.deadline)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

const SLEEP_ARMED: u64 = 1;
const SLEEP_CLAIMED: u64 = 1u64 << 63;

/// RAII guard advancing a worker's sleep epoch to an awake even state
/// whenever the worker leaves its sleep-preparation / wait block.
pub(super) struct SleepArmGuard<'a> {
    state: &'a AtomicU64,
    awake_val: u64,
}

impl Drop for SleepArmGuard<'_> {
    fn drop(&mut self) {
        self.state.store(self.awake_val, Ordering::SeqCst);
    }
}

pub(super) struct WorkerQueue {
    pub(super) local: Mutex<VecDeque<Arc<DomainSlot>>>,
    /// Pending `io_id`s to cancel on this worker's single-issuer `IoUring`.
    pub(super) pending_cancels: Mutex<Vec<u64>>,
    /// Epoch-tagged sleep state: bit 0 (`SLEEP_ARMED`) = parked/armed in
    /// `io_uring_enter`, bit 63 (`SLEEP_CLAIMED`) = wakeup claimed by a
    /// producer, bits 1..62 = monotonic sleep epoch preventing failed wakeups
    /// from overwriting an already-awake worker back to sleeping.
    pub(super) sleep_state: AtomicU64,
    /// Worker's `io_uring` fd published on thread startup; kept alive until `KernelShared` drops.
    pub(super) ring_fd: OnceLock<Arc<IoUringFd>>,
}

impl WorkerQueue {
    pub(super) fn arm_sleep(&self, sleep_epoch: &mut u64) -> SleepArmGuard<'_> {
        *sleep_epoch = sleep_epoch.wrapping_add(2) & !(SLEEP_ARMED | SLEEP_CLAIMED);
        let awake_val = sleep_epoch.wrapping_add(2) & !(SLEEP_ARMED | SLEEP_CLAIMED);
        self.sleep_state
            .store(*sleep_epoch | SLEEP_ARMED, Ordering::SeqCst);
        SleepArmGuard {
            state: &self.sleep_state,
            awake_val,
        }
    }

    /// Attempts to claim a wakeup token for this worker if it is armed and not
    /// already claimed. Returns `Some((armed_state, claimed_state))` on success.
    fn try_claim_sleep(&self) -> Option<(u64, u64)> {
        let s = self.sleep_state.load(Ordering::SeqCst);
        if (s & SLEEP_ARMED) != 0 && (s & SLEEP_CLAIMED) == 0 {
            let claimed = s | SLEEP_CLAIMED;
            if self
                .sleep_state
                .compare_exchange(s, claimed, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Some((s, claimed));
            }
        }
        None
    }

    /// Restores `armed_state` after a failed wakeup ONLY if the worker is still
    /// parked in the exact same sleep epoch (`claimed_state`). Returns `true`
    /// if restored, `false` if the worker had already woken and advanced epochs.
    fn restore_claimed_sleep(&self, armed_state: u64, claimed_state: u64) -> bool {
        self.sleep_state
            .compare_exchange(
                claimed_state,
                armed_state,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }
}

pub(super) struct EpochTickerState {
    pub(super) live_count: usize,
    pub(super) shutdown: bool,
}

pub(super) struct KernelShared {
    pub(super) workers: Vec<WorkerQueue>,
    pub(super) live_domains: Mutex<HashMap<DomainId, Arc<DomainSlot>>>,
    pub(super) timers: Mutex<BinaryHeap<Reverse<TimerEntry>>>,
    pub(super) active_timers: AtomicUsize,
    pub(super) next_timer_seq: AtomicU64,
    pub(super) next_io_id: AtomicU64,
    pub(super) dns_blocking_pool: OnceLock<BlockingPool>,
    pub(super) fs_blocking_pool: OnceLock<BlockingPool>,
    pub(super) stack_pool: Arc<FiberStackPool>,
    pub(super) epoch_state: (Mutex<EpochTickerState>, Condvar),
    pub(super) shutdown: AtomicBool,
    pub(super) next_domain_id: AtomicU64,
}

impl KernelShared {
    pub(super) fn alloc_io_id(&self) -> u64 {
        let seq = self.next_io_id.fetch_add(1, Ordering::Relaxed);
        WORKER_IO_TAG_BASE | (seq & ((1u64 << 61) - 1))
    }

    pub(super) fn request_io_cancel(&self, owner_worker: usize, io_id: u64) {
        if let Some(w) = self.workers.get(owner_worker) {
            lock_unpoisoned(&w.pending_cancels).push(io_id);
            let _ = self.wake_worker(owner_worker);
        }
    }

    pub(super) fn dns_blocking_pool(&self) -> &BlockingPool {
        self.dns_blocking_pool
            .get_or_init(|| BlockingPool::new("sho-dns-helper", self.workers.len()))
    }

    pub(super) fn fs_blocking_pool(&self) -> &BlockingPool {
        self.fs_blocking_pool
            .get_or_init(|| BlockingPool::new("sho-fs-helper", self.workers.len()))
    }

    pub(super) fn wake_worker(&self, idx: usize) -> bool {
        if let Some(fd) = self.workers[idx].ring_fd.get() {
            send_msg_ring_wakeup(fd.as_raw_fd(), 0, WORKER_WAKE_TAG)
        } else {
            false
        }
    }

    pub(super) fn wake_any_sleeping_worker(&self, preferred: usize) {
        std::sync::atomic::fence(Ordering::SeqCst);
        let n = self.workers.len();
        for offset in 0..n {
            let idx = (preferred + offset) % n;
            if let Some((armed, claimed)) = self.workers[idx].try_claim_sleep() {
                if self.wake_worker(idx) {
                    return;
                }
                // Restore only if the worker is still parked in this exact
                // sleep epoch; if it already woke on its own, its epoch has
                // advanced and this CAS fails cleanly.
                let _ = self.workers[idx].restore_claimed_sleep(armed, claimed);
            }
        }
    }

    pub(super) fn wake_all_workers(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        for idx in 0..self.workers.len() {
            let claim = self.workers[idx].try_claim_sleep();
            if !self.wake_worker(idx)
                && let Some((armed, claimed)) = claim
            {
                let _ = self.workers[idx].restore_claimed_sleep(armed, claimed);
            }
        }
    }

    pub(super) fn enqueue_on_worker(&self, worker_id: usize, slot: Arc<DomainSlot>) {
        let idx = worker_id % self.workers.len();
        lock_unpoisoned(&self.workers[idx].local).push_back(slot);
        self.wake_any_sleeping_worker(idx);
    }

    pub(super) fn enqueue(&self, slot: Arc<DomainSlot>) {
        let home = slot.home_worker % self.workers.len();
        self.enqueue_on_worker(home, slot);
    }

    /// Re-enqueues a domain onto the currently awake `current_worker` after a
    /// fuel preemption or immediate self-wakeup. Only wakes an idle sibling
    /// worker when another runnable domain is also queued alongside `slot`.
    pub(super) fn enqueue_preempted(&self, current_worker: usize, slot: Arc<DomainSlot>) {
        let idx = current_worker % self.workers.len();
        let queued = {
            let mut q = lock_unpoisoned(&self.workers[idx].local);
            q.push_back(slot);
            q.len()
        };
        if queued > 1 {
            self.wake_any_sleeping_worker(idx);
        }
    }

    pub(super) fn arm_timer(&self, deadline: Instant, slot: &Arc<DomainSlot>) -> Arc<AtomicBool> {
        let seq = self.next_timer_seq.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.active_timers.fetch_add(1, Ordering::AcqRel);
        let became_earliest = {
            let mut heap = lock_unpoisoned(&self.timers);
            let prev_earliest = heap.peek().map(|r| r.0.deadline);
            heap.push(Reverse(TimerEntry {
                deadline,
                seq,
                slot: Arc::downgrade(slot),
                cancelled: Arc::clone(&cancelled),
            }));
            prev_earliest.is_none_or(|d| deadline < d)
        };
        if became_earliest {
            self.wake_any_sleeping_worker(slot.home_worker % self.workers.len());
        }
        cancelled
    }

    /// Marks an armed timer cancelled and decrements `active_timers` at most
    /// once so cancelled timers immediately stop blocking solo-wait fast paths.
    pub(super) fn cancel_timer(&self, cancelled: &AtomicBool) {
        if !cancelled.swap(true, Ordering::AcqRel) {
            self.active_timers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    pub(super) fn fire_expired_timers(&self, now: Instant) -> Option<Duration> {
        let mut to_wake = Vec::new();
        let next_dur = {
            let mut heap = lock_unpoisoned(&self.timers);
            loop {
                let Some(top) = heap.peek() else {
                    break None;
                };
                if top.0.cancelled.load(Ordering::Acquire) || top.0.slot.strong_count() == 0 {
                    let entry = heap.pop().expect("checked peek").0;
                    self.cancel_timer(&entry.cancelled);
                } else if top.0.deadline <= now {
                    let entry = heap.pop().expect("checked peek").0;
                    let was_active = !entry.cancelled.swap(true, Ordering::AcqRel);
                    if was_active {
                        self.active_timers.fetch_sub(1, Ordering::AcqRel);
                        if let Some(slot) = entry.slot.upgrade() {
                            to_wake.push(slot);
                        }
                    }
                } else {
                    break Some(top.0.deadline.saturating_duration_since(now));
                }
            }
        };
        for slot in to_wake {
            self.wake_domain(&slot);
        }
        next_dur
    }

    pub(super) fn wake_domain(&self, slot: &Arc<DomainSlot>) {
        self.wake_domain_on_worker(slot, slot.home_worker);
    }

    /// Wakes `slot` onto `preferred_worker` (preserving `SINGLE_ISSUER | DEFER_TASKRUN`
    /// worker affinity when an I/O completion arrives on the worker that owns the ring).
    pub(super) fn wake_domain_on_worker(&self, slot: &Arc<DomainSlot>, preferred_worker: usize) {
        let should_enqueue = {
            let mut st = lock_unpoisoned(&slot.state);
            match *st {
                SchedState::Blocking => {
                    *st = SchedState::NotifiedWhileBlocking;
                    false
                }
                SchedState::Parked => {
                    *st = SchedState::Runnable;
                    true
                }
                SchedState::Runnable
                | SchedState::Running
                | SchedState::NotifiedWhileBlocking
                | SchedState::Finished => false,
            }
        };
        if should_enqueue {
            self.enqueue_on_worker(preferred_worker, Arc::clone(slot));
        }
    }

    pub(super) fn pop_or_steal(&self, worker_id: usize) -> Option<Arc<DomainSlot>> {
        if let Some(d) = lock_unpoisoned(&self.workers[worker_id].local).pop_front() {
            return Some(d);
        }
        let n = self.workers.len();
        for offset in 1..n {
            let victim = (worker_id + offset) % n;
            if let Ok(mut q) = self.workers[victim].local.try_lock()
                && let Some(d) = q.pop_back()
            {
                return Some(d);
            }
        }
        None
    }

    pub(super) fn has_any_runnable(&self) -> bool {
        self.workers
            .iter()
            .any(|w| !lock_unpoisoned(&w.local).is_empty())
    }

    pub(super) fn has_pending_timers(&self) -> bool {
        self.active_timers.load(Ordering::Acquire) > 0
    }

    pub(super) fn has_live_domains(&self) -> bool {
        !lock_unpoisoned(&self.live_domains).is_empty()
    }
}

pub(super) struct ActiveFiberCtx {
    pub(super) exec_ptr: *mut DomainExec,
    pub(super) slot: Arc<DomainSlot>,
    pub(super) shared: Arc<KernelShared>,
    pub(super) worker_io: *mut WorkerIoCtx,
}

thread_local! {
    pub(super) static ACTIVE_FIBER: std::cell::RefCell<Option<ActiveFiberCtx>> = const { std::cell::RefCell::new(None) };
}

pub(super) struct ActiveFiberGuard {
    pub(super) prev: Option<ActiveFiberCtx>,
}

impl ActiveFiberGuard {
    #[inline(never)]
    pub(super) fn activate(ctx: ActiveFiberCtx) -> Self {
        let prev = ACTIVE_FIBER.with(|cell| cell.borrow_mut().replace(ctx));
        Self { prev }
    }
}

impl Drop for ActiveFiberGuard {
    #[inline(never)]
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_FIBER.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

#[inline(never)]
pub(super) fn current_fiber_yield(reason: YieldReason) -> bool {
    let maybe_ptrs = ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        let exec_ptr = ctx.exec_ptr;
        // SAFETY: Touch ONLY scheduler-owned fields via raw field pointers.
        unsafe {
            (*exec_ptr).yield_reason = reason;
            (*exec_ptr).yields += 1;
            Some((&raw mut (*exec_ptr).saved_rsp, (*exec_ptr).worker_sched_rsp))
        }
    });
    let Some((save_rsp_ptr, sched_rsp)) = maybe_ptrs else {
        return false;
    };
    // SAFETY: Switching back to the owning worker's scheduler stack.
    unsafe { fiber_switch(save_rsp_ptr, sched_rsp) };
    true
}

unsafe extern "C" fn kernel_fuel_yield_hook(_ctx: *mut VmCtx) {
    let _ = current_fiber_yield(YieldReason::Preempt);
}

#[inline(never)]
pub(super) unsafe fn run_fiber_body(exec_ptr: *mut DomainExec) {
    // SAFETY: Fiber exclusively owns `entry_export`, `args`, `instance`, `outcome`.
    let (export, args, instance) = unsafe {
        let export = std::mem::take(&mut (*exec_ptr).entry_export);
        let args = std::mem::take(&mut (*exec_ptr).args);
        let instance = &mut (*exec_ptr).instance;
        (export, args, instance)
    };
    let res = match instance.run_start() {
        Ok(()) => match instance.call(&export, &args) {
            Ok(vals) => Ok(vals),
            Err(LinkError::Trap(t)) => Err(t),
            Err(other) => Err(Trap::HostError(other.to_string())),
        },
        Err(t) => Err(t),
    };
    // Unwind any suspended cooperative sub-fibers while `instance` and its
    // `Store` are still alive so zero Rust frames or allocations leak on drop.
    // SAFETY: Fiber exclusively owns `dynamic_code` on teardown.
    let dynamic_code = unsafe { Arc::clone(&(*exec_ptr).dynamic_code) };
    abort_all_sub_fibers(instance.store_mut(), &dynamic_code);
    // SAFETY: Fiber exclusively owns `outcome` until `fiber_switch` signals `Finished`.
    unsafe { (*exec_ptr).outcome = Some(res) };
}

extern "C" fn fiber_entry(arg: *mut u8) -> ! {
    let exec_ptr = arg.cast::<DomainExec>();
    // SAFETY: `exec_ptr` points to the heap-pinned `RawDomainExec` owned exclusively while running.
    unsafe { run_fiber_body(exec_ptr) };
    // SAFETY: Switch back to the scheduler worker for teardown; never resumed.
    unsafe {
        (*exec_ptr).yield_reason = YieldReason::Finished;
        fiber_switch(&raw mut (*exec_ptr).saved_rsp, (*exec_ptr).worker_sched_rsp);
    }
    unreachable!("completed fiber resumed");
}

/// Multi-domain preemptive per-core SMP WebAssembly microkernel backed by Linux
/// 6.6+ `io_uring`.
pub struct Kernel {
    pub(super) shared: Arc<KernelShared>,
    pub(super) threads: Vec<JoinHandle<()>>,
    epoch_ticker: Mutex<Option<JoinHandle<()>>>,
}

const EPOCH_PREEMPT_QUANTUM: Duration = Duration::from_millis(2);

fn epoch_ticker_loop(shared: Arc<KernelShared>) {
    let (lock, cv) = &shared.epoch_state;
    let mut st = lock_unpoisoned(lock);
    loop {
        if st.shutdown {
            return;
        }
        if st.live_count < 2 {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let (next_st, _) = cv
            .wait_timeout(st, EPOCH_PREEMPT_QUANTUM)
            .unwrap_or_else(|e| e.into_inner());
        st = next_st;
        if st.shutdown {
            return;
        }
        if st.live_count >= 2 {
            drop(st);
            let live = lock_unpoisoned(&shared.live_domains);
            for slot in live.values() {
                slot.epoch_interrupt
                    .fetch_or(EPOCH_YIELD, Ordering::Release);
            }
            drop(live);
            st = lock_unpoisoned(lock);
        }
    }
}

impl Kernel {
    fn ensure_epoch_ticker(&self) {
        let mut slot = lock_unpoisoned(&self.epoch_ticker);
        if slot.is_none() {
            let shared = Arc::clone(&self.shared);
            let handle = thread::Builder::new()
                .name("sho-epoch".to_owned())
                .spawn(move || epoch_ticker_loop(shared))
                .expect("spawn kernel epoch ticker thread");
            *slot = Some(handle);
        }
    }

    /// Starts a kernel with `num_workers` per-core SMP worker threads.
    pub fn new(num_workers: usize) -> Self {
        install_signal_handler().expect("install SIGSEGV trap handler");
        let count = num_workers.max(1);
        let workers = (0..count)
            .map(|_| WorkerQueue {
                local: Mutex::new(VecDeque::new()),
                pending_cancels: Mutex::new(Vec::new()),
                sleep_state: AtomicU64::new(0),
                ring_fd: OnceLock::new(),
            })
            .collect();
        let shared = Arc::new(KernelShared {
            workers,
            live_domains: Mutex::new(HashMap::new()),
            timers: Mutex::new(BinaryHeap::new()),
            active_timers: AtomicUsize::new(0),
            next_timer_seq: AtomicU64::new(1),
            next_io_id: AtomicU64::new(1),
            dns_blocking_pool: OnceLock::new(),
            fs_blocking_pool: OnceLock::new(),
            stack_pool: Arc::new(FiberStackPool::with_default_cap()),
            epoch_state: (
                Mutex::new(EpochTickerState {
                    live_count: 0,
                    shutdown: false,
                }),
                Condvar::new(),
            ),
            shutdown: AtomicBool::new(false),
            next_domain_id: AtomicU64::new(1),
        });

        let ready = Arc::new(Barrier::new(count + 1));
        let mut threads = Vec::with_capacity(count);
        for worker_id in 0..count {
            let shared_clone = Arc::clone(&shared);
            let ready_clone = Arc::clone(&ready);
            let handle = thread::Builder::new()
                .name(format!("sho-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, shared_clone, ready_clone))
                .expect("spawn kernel worker thread");
            threads.push(handle);
        }
        // Wait until every worker thread has initialized its `io_uring` fd.
        ready.wait();

        Self {
            shared,
            threads,
            epoch_ticker: Mutex::new(None),
        }
    }

    /// Creates a kernel sized to the host's available CPU parallelism.
    pub fn with_host_cpus() -> Self {
        let cpus = thread::available_parallelism().map_or(1, usize::from);
        Self::new(cpus)
    }

    /// Creates a connected bounded IPC `(sender, receiver)` endpoint pair.
    pub fn create_channel(
        &self,
        max_messages: usize,
        max_bytes: usize,
    ) -> (ChannelEndpoint, ChannelEndpoint) {
        ChannelEndpoint::pair(max_messages, max_bytes)
    }

    /// Spawns a new isolated WASM domain on the SMP scheduler.
    pub fn spawn(&self, spec: DomainSpec) -> Result<DomainHandle, LinkError> {
        let id = DomainId(self.shared.next_domain_id.fetch_add(1, Ordering::Relaxed));
        let home_worker = (id.0 as usize) % self.shared.workers.len();

        let caps = Arc::new(Mutex::new(spec.caps));
        let logs = Arc::new(Mutex::new(LogBuffer::new(
            spec.max_log_message_bytes,
            spec.max_log_total_bytes,
            spec.max_log_entries,
            spec.log_sink,
        )));
        let ring_state = Arc::new(Mutex::new(DomainRingState::default()));
        let dynamic_code = Arc::new(Mutex::new(DomainDynamicCodeState::new(
            spec.max_dynamic_modules,
            spec.max_dynamic_module_bytes,
            spec.max_dynamic_instances,
            spec.max_dynamic_instance_bytes,
            spec.max_sub_fibers,
            spec.sub_fiber_stack_bytes,
            spec.precompiled_modules,
            Arc::clone(&self.shared.stack_pool),
        )));

        for (mod_name, _) in &spec.linked_modules {
            if mod_name == "sho" {
                return Err(LinkError::ReservedModuleName(mod_name.clone()));
            }
        }

        let mut imports = spec.extra_imports;
        register_kernel_abi(
            &mut imports,
            Arc::clone(&caps),
            Arc::clone(&logs),
            Arc::clone(&ring_state),
            Arc::clone(&dynamic_code),
        );

        let mut instance = if spec.linked_modules.is_empty() {
            Instance::instantiate_unstarted(spec.module, &imports, spec.config)?
        } else {
            Instance::instantiate_unstarted_with_links(
                spec.module,
                &spec.linked_modules,
                imports,
                spec.config,
            )?
        };
        let stack = self
            .shared
            .stack_pool
            .acquire(spec.stack_bytes)
            .map_err(LinkError::Memory)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        instance.set_stack_bounds(stack.bounds());
        instance.set_fuel_yield_hook(Some(kernel_fuel_yield_hook), std::ptr::null_mut());
        instance.configure_tiering(
            spec.max_dynamic_module_bytes,
            spec.max_dynamic_code_bytes,
            spec.code_cache,
        );
        instance.set_cancelled_flag(Arc::as_ptr(&cancelled));
        let epoch_interrupt = instance.epoch_interrupt_handle();
        let trap_frame_ptr = instance.trap_frame_ptr();

        let exec = RawDomainExec::new(DomainExec {
            entry_export: spec.entry_export,
            args: spec.args,
            instance,
            trap_frame_ptr,
            stack: Some(stack),
            saved_rsp: 0,
            worker_sched_rsp: 0,
            started: false,
            yield_reason: YieldReason::None,
            yields: 0,
            outcome: None,
            caps,
            logs,
            ring_state,
            dynamic_code,
            _cancelled: Arc::clone(&cancelled),
        });
        let exec_raw = exec.as_ptr();
        // SAFETY: `exec_raw` is exclusively owned here before publishing `slot`.
        unsafe {
            let saved = (*exec_raw)
                .stack
                .as_mut()
                .expect("live domain fiber stack")
                .init_frame(fiber_entry, exec_raw.cast::<u8>());
            (*exec_raw).saved_rsp = saved;
        }

        let completion = Arc::new((
            Mutex::new(DomainCompletion {
                outcome: None,
                ring_waiters: Vec::new(),
            }),
            Condvar::new(),
        ));
        let slot = Arc::new(DomainSlot {
            id,
            home_worker,
            cancelled,
            epoch_interrupt,
            state: Mutex::new(SchedState::Runnable),
            exec: Mutex::new(Some(exec)),
            completion: Arc::clone(&completion),
        });

        lock_unpoisoned(&self.shared.live_domains).insert(id, Arc::clone(&slot));
        let need_ticker = {
            let (lock, cv) = &self.shared.epoch_state;
            let mut st = lock_unpoisoned(lock);
            st.live_count = st.live_count.saturating_add(1);
            if st.live_count >= 2 {
                cv.notify_one();
                true
            } else {
                false
            }
        };
        if need_ticker {
            self.ensure_epoch_ticker();
        }
        let handle = DomainHandle {
            id,
            slot: Arc::downgrade(&slot),
            shared: Arc::downgrade(&self.shared),
            completion,
        };
        self.shared.enqueue(slot);
        Ok(handle)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let (lock, cv) = &self.shared.epoch_state;
            let mut st = lock_unpoisoned(lock);
            st.shutdown = true;
            cv.notify_all();
        }
        let live: Vec<Arc<DomainSlot>> = lock_unpoisoned(&self.shared.live_domains)
            .values()
            .cloned()
            .collect();
        for slot in &live {
            slot.cancelled.store(true, Ordering::SeqCst);
            slot.epoch_interrupt
                .fetch_or(EPOCH_CANCELLED, Ordering::SeqCst);
            self.shared.wake_domain(slot);
        }
        self.shared.wake_all_workers();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        if let Some(handle) = lock_unpoisoned(&self.epoch_ticker).take() {
            let _ = handle.join();
        }
        // Detach blocking helper threads on shutdown so a hung libc `getaddrinfo`
        // or stalled NFS/FUSE syscall never deadlocks `Kernel::drop`.
        if let Some(pool) = self.shared.dns_blocking_pool.get() {
            pool.shutdown(true);
        }
        if let Some(pool) = self.shared.fs_blocking_pool.get() {
            pool.shutdown(true);
        }
    }
}

pub(super) fn worker_loop(worker_id: usize, shared: Arc<KernelShared>, ready: Arc<Barrier>) {
    ensure_thread_alt_stack().expect("install worker alternate signal stack");
    let ring = IoUring::new(1024).expect("setup worker io_uring (Linux 6.6+)");
    let _ = shared.workers[worker_id].ring_fd.set(ring.fd_handle());
    let mut io_ctx = WorkerIoCtx::new(worker_id, ring);
    ready.wait();

    let mut timer_seq: u64 = 1;
    loop {
        io_ctx.drain_pending_cancels(&shared);
        let _ = io_ctx.ring.flush_deferred();
        io_ctx.drain_cqes(&shared);
        let _ = shared.fire_expired_timers(Instant::now());

        if let Some(slot) = shared.pop_or_steal(worker_id) {
            run_domain_slice(&shared, &mut io_ctx, slot);
            continue;
        }

        // Drain stale wakeups/completions BEFORE arming `SLEEP_ARMED` so no
        // wakeup arriving after arming can ever be dropped.
        let _ = io_ctx.ring.flush_deferred();
        io_ctx.drain_cqes(&shared);

        let sleep_guard = shared.workers[worker_id].arm_sleep(&mut io_ctx.sleep_epoch);
        if !lock_unpoisoned(&shared.workers[worker_id].pending_cancels).is_empty() {
            continue;
        }
        if let Some(slot) = shared.pop_or_steal(worker_id) {
            drop(sleep_guard);
            run_domain_slice(&shared, &mut io_ctx, slot);
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) && !shared.has_live_domains() {
            drop(sleep_guard);
            io_ctx.drain_all_on_shutdown(&shared);
            return;
        }
        let next_timer = shared.fire_expired_timers(Instant::now());
        if shared.has_any_runnable() {
            continue;
        }

        if io_ctx.ring.has_cqe() {
            drop(sleep_guard);
            io_ctx.drain_cqes(&shared);
            continue;
        }

        // Flush any previously staged SQEs before pushing a stack-local timeout
        // so `discard_unsubmitted()` only ever rewinds `ts` and the SQ has space.
        let _ = io_ctx.ring.submit();

        let ts;
        let armed_timer_tag = if let Some(dur) = next_timer {
            ts = KernelTimespec::from_duration(dur);
            let tag = WORKER_TIMER_TAG_BASE | timer_seq;
            timer_seq = timer_seq.wrapping_add(1);
            // SAFETY: `ts` stays alive on stack through `submit_and_wait(1)`.
            if unsafe { io_ctx.ring.push_timeout(&raw const ts, 1, 0, tag) }.is_ok() {
                Some(tag)
            } else {
                // Never sleep indefinitely when a timer is pending and SQ is full:
                // flush/drain completions and retry on the next loop iteration.
                drop(sleep_guard);
                let _ = io_ctx.ring.submit();
                let _ = io_ctx.ring.flush_deferred();
                io_ctx.drain_cqes(&shared);
                continue;
            }
        } else {
            None
        };

        if io_ctx.ring.submit_and_wait(1).is_err() {
            io_ctx.ring.discard_unsubmitted();
        }
        drop(sleep_guard);
        let mut saw_timer = false;
        let mut reaped = Vec::new();
        io_ctx.ring.drain_cqes(|cqe| {
            if Some(cqe.user_data) == armed_timer_tag {
                saw_timer = true;
            } else {
                reaped.push(cqe);
            }
        });
        for cqe in reaped {
            io_ctx.handle_cqe(&shared, cqe);
        }
        if let Some(tag) = armed_timer_tag
            && !saw_timer
            && io_ctx
                .ring
                .push_async_cancel(tag, WORKER_CANCEL_TAG)
                .is_ok()
        {
            let _ = io_ctx.ring.submit();
            io_ctx.drain_cqes(&shared);
        }
    }
}

pub(super) fn finish_domain(
    shared: &Arc<KernelShared>,
    slot: &Arc<DomainSlot>,
    mut exec: Box<DomainExec>,
    result: Result<Vec<Val>, Trap>,
) {
    // Teardown: cancel & drain all pending guest ring SQEs and unregister waiters
    // before closing owned capabilities so peers unblock cleanly.
    lock_unpoisoned(&exec.ring_state).clear_all(slot.id, shared);
    lock_unpoisoned(&exec.caps).close_all();
    let logs = std::mem::take(&mut lock_unpoisoned(&exec.logs).entries);
    let fuel_consumed = exec.instance.fuel_consumed();
    let tier_stats = exec.instance.tier_stats();
    let stats = lock_unpoisoned(&exec.dynamic_code).snapshot_stats(fuel_consumed, tier_stats);
    let outcome = DomainOutcome {
        result,
        logs,
        yields: exec.yields,
        stats,
    };
    // Drop `exec` (linear memory + dynamic state) and return its scrubbed
    // `FiberStack` to the per-kernel pool before notifying waiters.
    let stack = exec.stack.take();
    drop(exec);
    if let Some(stack) = stack {
        shared.stack_pool.release(stack);
    }
    *lock_unpoisoned(&slot.state) = SchedState::Finished;
    let remaining_live = {
        let mut live = lock_unpoisoned(&shared.live_domains);
        live.remove(&slot.id);
        live.len()
    };
    {
        let (lock, _) = &shared.epoch_state;
        let mut st = lock_unpoisoned(lock);
        st.live_count = st.live_count.saturating_sub(1);
    }
    let ring_waiters = {
        let (lock, cv) = &*slot.completion;
        let mut comp = lock_unpoisoned(lock);
        comp.outcome = Some(outcome);
        let waiters = std::mem::take(&mut comp.ring_waiters);
        cv.notify_all();
        waiters
    };
    for (_, tag, fd) in ring_waiters {
        let _ = send_msg_ring_wakeup(fd.as_raw_fd(), 0, tag);
    }
    if remaining_live == 0 && shared.shutdown.load(Ordering::SeqCst) {
        shared.wake_all_workers();
    }
}

pub(super) fn run_domain_slice(
    shared: &Arc<KernelShared>,
    io_ctx: &mut WorkerIoCtx,
    slot: Arc<DomainSlot>,
) {
    {
        let mut st = lock_unpoisoned(&slot.state);
        if *st != SchedState::Runnable {
            return;
        }
        *st = SchedState::Running;
    }

    let exec = lock_unpoisoned(&slot.exec)
        .take()
        .expect("runnable domain holds exec state");
    let exec_ptr = exec.as_ptr();

    // SAFETY: Scheduler exclusively owns `started` while the fiber is suspended.
    let started = unsafe { (*exec_ptr).started };
    if !started && slot.cancelled.load(Ordering::SeqCst) {
        // SAFETY: Fiber never started; zero suspended references exist.
        let boxed = unsafe { exec.into_box() };
        finish_domain(shared, &slot, boxed, Err(Trap::Cancelled));
        return;
    }

    // SAFETY: Scheduler exclusively owns scheduler fields while fiber is suspended.
    let trap_frame_ptr = unsafe {
        (*exec_ptr).started = true;
        (*exec_ptr).yield_reason = YieldReason::None;
        (*exec_ptr).trap_frame_ptr
    };
    {
        let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
        let _fiber_guard = ActiveFiberGuard::activate(ActiveFiberCtx {
            exec_ptr,
            slot: Arc::clone(&slot),
            shared: Arc::clone(shared),
            worker_io: io_ctx as *mut WorkerIoCtx,
        });

        // SAFETY: `exec_ptr` is heap-pinned by `RawDomainExec`.
        unsafe {
            fiber_switch(&raw mut (*exec_ptr).worker_sched_rsp, (*exec_ptr).saved_rsp);
        }
    }

    // Flush any `io_uring` SQEs staged before a fuel preemption or yield BEFORE
    // re-enqueuing the domain so a migrating domain never leaves SQEs unsubmitted
    // on its previous worker's ring.
    let _ = io_ctx.ring.submit();

    // SAFETY: Fiber has returned to scheduler; read `yield_reason` via raw pointer.
    let reason = unsafe { (*exec_ptr).yield_reason };
    match reason {
        YieldReason::Preempt => {
            *lock_unpoisoned(&slot.exec) = Some(exec);
            *lock_unpoisoned(&slot.state) = SchedState::Runnable;
            shared.enqueue_preempted(io_ctx.worker_id, slot);
        }
        YieldReason::Blocked => {
            *lock_unpoisoned(&slot.exec) = Some(exec);
            let re_enqueue = {
                let mut st = lock_unpoisoned(&slot.state);
                match *st {
                    SchedState::Blocking => {
                        if slot.cancelled.load(Ordering::SeqCst) {
                            *st = SchedState::Runnable;
                            true
                        } else {
                            *st = SchedState::Parked;
                            false
                        }
                    }
                    SchedState::NotifiedWhileBlocking => {
                        *st = SchedState::Runnable;
                        true
                    }
                    _ => false,
                }
            };
            if re_enqueue {
                shared.enqueue_preempted(io_ctx.worker_id, slot);
            }
        }
        YieldReason::Finished | YieldReason::None => {
            // SAFETY: Fiber exited `run_fiber_body` and will never be resumed.
            let mut boxed = unsafe { exec.into_box() };
            let result = boxed.outcome.take().unwrap_or(Err(Trap::Unreachable));
            finish_domain(shared, &slot, boxed, result);
        }
    }
}

// ---------------------------------------------------------------------------
// Fiber blocking guard
// ---------------------------------------------------------------------------

pub(super) struct BlockWaiterGuard {
    pub(super) dom_id: DomainId,
    pub(super) armed: bool,
}

impl BlockWaiterGuard {
    #[inline]
    pub(super) const fn dom_id(&self) -> DomainId {
        self.dom_id
    }

    #[inline(never)]
    pub(super) fn commit_and_yield(mut self) -> bool {
        self.armed = false;
        current_fiber_yield(YieldReason::Blocked)
    }
}

impl Drop for BlockWaiterGuard {
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed {
            ACTIVE_FIBER.with(|cell| {
                if let Some(ctx) = cell.borrow().as_ref() {
                    *lock_unpoisoned(&ctx.slot.state) = SchedState::Running;
                }
            });
        }
    }
}

pub(super) enum BlockPrep {
    Ready(BlockWaiterGuard, WakeFn, Arc<DomainSlot>, Arc<KernelShared>),
    Cancelled,
    NoActiveFiber,
}

pub(super) fn current_domain_id() -> Option<DomainId> {
    ACTIVE_FIBER.with(|cell| cell.borrow().as_ref().map(|ctx| ctx.slot.id))
}

#[inline(never)]
pub(super) fn prepare_block_waiter() -> BlockPrep {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return BlockPrep::NoActiveFiber;
        };
        let mut st = lock_unpoisoned(&ctx.slot.state);
        if ctx.slot.cancelled.load(Ordering::SeqCst) {
            return BlockPrep::Cancelled;
        }
        *st = SchedState::Blocking;
        drop(st);
        let slot_weak = Arc::downgrade(&ctx.slot);
        let shared_weak = Arc::downgrade(&ctx.shared);
        let dom_id = ctx.slot.id;
        let wake: WakeFn = Arc::new(move |_| {
            if let (Some(slot), Some(shared)) = (slot_weak.upgrade(), shared_weak.upgrade()) {
                shared.wake_domain(&slot);
            }
        });
        BlockPrep::Ready(
            BlockWaiterGuard {
                dom_id,
                armed: true,
            },
            wake,
            Arc::clone(&ctx.slot),
            Arc::clone(&ctx.shared),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_worker_queue() -> WorkerQueue {
        WorkerQueue {
            local: Mutex::new(VecDeque::new()),
            pending_cancels: Mutex::new(Vec::new()),
            sleep_state: AtomicU64::new(0),
            ring_fd: OnceLock::new(),
        }
    }

    #[test]
    fn sleep_state_epoch_prevents_failed_wakeup_from_overwriting_awake_worker() {
        let q = test_worker_queue();
        let mut epoch = 0u64;

        // 1. Arming allows a single claim; restoring while still parked in the
        //    same epoch re-exposes `SLEEP_ARMED` for another producer.
        let guard = q.arm_sleep(&mut epoch);
        let (armed, claimed) = q.try_claim_sleep().expect("armed worker can be claimed");
        assert!(q.try_claim_sleep().is_none(), "double claim rejected");
        assert!(q.restore_claimed_sleep(armed, claimed));
        assert_eq!(q.sleep_state.load(Ordering::SeqCst), armed);

        // 2. If the worker wakes on its own (dropping `SleepArmGuard`) before a
        //    failed producer tries to restore `armed`, the epoch has advanced
        //    and `restore_claimed_sleep` must NOT overwrite the awake state.
        let (armed2, claimed2) = q.try_claim_sleep().expect("re-claimed after restore");
        drop(guard);
        let awake = q.sleep_state.load(Ordering::SeqCst);
        assert_eq!(awake & (SLEEP_ARMED | SLEEP_CLAIMED), 0);
        assert!(!q.restore_claimed_sleep(armed2, claimed2));
        assert_eq!(q.sleep_state.load(Ordering::SeqCst), awake);
        assert!(q.try_claim_sleep().is_none());
    }

    #[test]
    fn kernel_domain_spawn_reuses_pooled_fiber_stacks() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let compiled = crate::compile::CompiledModule::from_bytes(wasm).expect("compile");
        let kernel = Kernel::new(2);
        assert_eq!(kernel.shared.stack_pool.len(), 0);

        for i in 0..8 {
            let mut spec = DomainSpec::new(Arc::clone(&compiled), "add");
            spec.args = vec![Val::I32(i), Val::I32(10)];
            let h = kernel.spawn(spec).expect("spawn domain");
            let out = h.join();
            assert_eq!(out.result, Ok(vec![Val::I32(i + 10)]));
            // Completed domain returns its scrubbed stack before notifying waiters.
            assert_eq!(kernel.shared.stack_pool.len(), 1);
        }
    }
}
