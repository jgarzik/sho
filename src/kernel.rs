//! Per-core work-stealing SMP scheduler and shared-nothing WASM domains.
//!
//! Each [`Kernel`] runs `N` worker OS threads (each with its own local runqueue
//! and work-stealing from sibling queues). Domains execute compiled x86-64-v3
//! WebAssembly on isolated [`FiberStack`]s, preempted by fuel-slice expiry and
//! suspended cleanly on blocking capability-checked IPC.

use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use crate::binary::ValType;
use crate::compile::CompiledModule;
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, fiber_switch};
use crate::ipc::{
    CapHandle, CapTable, ChannelEndpoint, ChannelError, ChannelTransport, DomainId, Rights, WakeFn,
};
use crate::runtime::{
    FUEL_BYTES_PER_UNIT, HostCaller, HostError, Imports, Instance, InstanceConfig, LinkError, Val,
    VmCtx,
};
use crate::trap::{
    Trap, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack, install_signal_handler,
};

/// Default maximum byte length of one `sho.log` message (64 KiB).
pub const DEFAULT_MAX_LOG_MESSAGE_BYTES: usize = 64 * 1024;

/// Default maximum cumulative retained `sho.log` bytes per domain (1 MiB).
pub const DEFAULT_MAX_LOG_TOTAL_BYTES: usize = 1024 * 1024;

/// Default maximum number of retained `sho.log` entries per domain (prevents
/// unbounded `Vec<String>` growth via repeated empty/tiny log calls).
pub const DEFAULT_MAX_LOG_ENTRIES: usize = 4_096;

/// Final outcome of a completed or trapped domain.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainOutcome {
    pub result: Result<Vec<Val>, Trap>,
    pub logs: Vec<String>,
    pub yields: u64,
}

/// Configuration for spawning a new isolated domain on a [`Kernel`].
pub struct DomainSpec {
    pub module: Arc<CompiledModule>,
    pub entry_export: String,
    pub args: Vec<Val>,
    pub config: InstanceConfig,
    pub extra_imports: Imports,
    pub caps: CapTable,
    pub stack_bytes: usize,
    /// Maximum byte length accepted for a single `sho.log` call (default: 64 KiB).
    pub max_log_message_bytes: usize,
    /// Maximum cumulative bytes retained across all `sho.log` calls (default: 1 MiB).
    pub max_log_total_bytes: usize,
    /// Maximum number of retained `sho.log` entries (default: 4,096).
    pub max_log_entries: usize,
}

impl DomainSpec {
    pub fn new(module: Arc<CompiledModule>, entry_export: impl Into<String>) -> Self {
        Self {
            module,
            entry_export: entry_export.into(),
            args: Vec::new(),
            config: InstanceConfig::default(),
            extra_imports: Imports::new(),
            caps: CapTable::new(),
            stack_bytes: DEFAULT_FIBER_STACK_BYTES,
            max_log_message_bytes: DEFAULT_MAX_LOG_MESSAGE_BYTES,
            max_log_total_bytes: DEFAULT_MAX_LOG_TOTAL_BYTES,
            max_log_entries: DEFAULT_MAX_LOG_ENTRIES,
        }
    }
}

struct LogBuffer {
    entries: Vec<String>,
    total_bytes: usize,
    max_message_bytes: usize,
    max_total_bytes: usize,
    max_entries: usize,
}

impl LogBuffer {
    fn new(max_message_bytes: usize, max_total_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
            max_message_bytes,
            max_total_bytes,
            max_entries,
        }
    }
}

/// Handle returned by [`Kernel::spawn`] to await or cancel a domain.
pub struct DomainHandle {
    id: DomainId,
    slot: Weak<DomainSlot>,
    shared: Weak<KernelShared>,
    completion: Arc<(Mutex<Option<DomainOutcome>>, Condvar)>,
}

impl DomainHandle {
    pub const fn id(&self) -> DomainId {
        self.id
    }

    /// Requests asynchronous cancellation of this domain.
    ///
    /// If the domain is still running, queued, or parked on blocking IPC, it
    /// wakes and terminates cleanly with [`Trap::Cancelled`], closing all
    /// owned IPC endpoints. Calling `cancel` on an already-finished domain is
    /// a no-op.
    pub fn cancel(&self) {
        if let (Some(slot), Some(shared)) = (self.slot.upgrade(), self.shared.upgrade()) {
            slot.cancelled.store(true, Ordering::SeqCst);
            shared.wake_domain(&slot);
        }
    }

    /// Blocks the caller until the domain finishes, traps, or is cancelled.
    pub fn join(self) -> DomainOutcome {
        let (lock, cv) = &*self.completion;
        let mut guard = lock.lock().unwrap();
        while guard.is_none() {
            guard = cv.wait(guard).unwrap();
        }
        guard.take().expect("checked present")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchedState {
    Runnable,
    Running,
    Blocking,
    NotifiedWhileBlocking,
    Parked,
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YieldReason {
    None,
    Preempt,
    Blocked,
    Finished,
}

/// Per-domain mutable execution state split conceptually into fiber-owned fields
/// (`entry_export`, `args`, `instance`, `outcome`) and scheduler-owned fields
/// (`saved_rsp`, `worker_sched_rsp`, `started`, `yield_reason`, `yields`,
/// `trap_frame_ptr`). Accessed via raw field pointers across `fiber_switch` so
/// fiber-stack borrows and scheduler transitions never form overlapping `&mut`.
struct DomainExec {
    entry_export: String,
    args: Vec<Val>,
    instance: Box<Instance>,
    trap_frame_ptr: *mut TrapFrame,
    stack: FiberStack,
    saved_rsp: usize,
    worker_sched_rsp: usize,
    started: bool,
    yield_reason: YieldReason,
    yields: u64,
    outcome: Option<Result<Vec<Val>, Trap>>,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<LogBuffer>>,
    _cancelled: Arc<AtomicBool>,
}

/// RAII raw-pointer owner for a heap-allocated [`DomainExec`].
///
/// Moving `RawDomainExec` into and out of `DomainSlot::exec` never retags
/// `Box`'s `Unique` pointer while a suspended fiber stack holds live borrows
/// into fiber-owned fields (`instance`, etc.).
struct RawDomainExec(NonNull<DomainExec>);

// SAFETY: Exclusively owns its `DomainExec` allocation and is transferred
// between worker threads only while the fiber is suspended.
unsafe impl Send for RawDomainExec {}

impl RawDomainExec {
    fn new(exec: DomainExec) -> Self {
        let ptr = Box::into_raw(Box::new(exec));
        // SAFETY: `Box::into_raw` is always non-null.
        Self(unsafe { NonNull::new_unchecked(ptr) })
    }

    #[inline]
    fn as_ptr(&self) -> *mut DomainExec {
        self.0.as_ptr()
    }

    /// Reclaims the owned `Box<DomainExec>` once the fiber has never started or
    /// has completely finished (zero suspended references remain).
    ///
    /// # Safety
    /// Caller guarantees no fiber frame or TLS pointer holds any reference into
    /// this `DomainExec`.
    unsafe fn into_box(self) -> Box<DomainExec> {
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

/// Shared scheduler cell for one domain.
struct DomainSlot {
    id: DomainId,
    home_worker: usize,
    cancelled: Arc<AtomicBool>,
    state: Mutex<SchedState>,
    exec: Mutex<Option<RawDomainExec>>,
    completion: Arc<(Mutex<Option<DomainOutcome>>, Condvar)>,
}

struct WorkerQueue {
    local: Mutex<VecDeque<Arc<DomainSlot>>>,
}

struct KernelShared {
    workers: Vec<WorkerQueue>,
    live_domains: Mutex<HashMap<DomainId, Arc<DomainSlot>>>,
    shutdown: AtomicBool,
    next_domain_id: AtomicU64,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
}

impl KernelShared {
    fn enqueue(&self, slot: Arc<DomainSlot>) {
        let idx = slot.home_worker % self.workers.len();
        self.workers[idx].local.lock().unwrap().push_back(slot);
        let _g = self.wake_lock.lock().unwrap();
        self.wake_cv.notify_one();
    }

    fn wake_domain(&self, slot: &Arc<DomainSlot>) {
        let should_enqueue = {
            let mut st = slot.state.lock().unwrap();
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
            self.enqueue(Arc::clone(slot));
        }
    }

    fn pop_or_steal(&self, worker_id: usize) -> Option<Arc<DomainSlot>> {
        if let Some(d) = self.workers[worker_id].local.lock().unwrap().pop_front() {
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

    fn has_any_runnable(&self) -> bool {
        self.workers
            .iter()
            .any(|w| !w.local.lock().unwrap().is_empty())
    }

    fn has_live_domains(&self) -> bool {
        !self.live_domains.lock().unwrap().is_empty()
    }
}

/// Thread-local active domain pointer so host capability imports (`sho.ipc_*`)
/// can suspend the calling fiber on backpressure or empty queues.
struct ActiveFiberCtx {
    exec_ptr: *mut DomainExec,
    slot: Arc<DomainSlot>,
    shared: Arc<KernelShared>,
}

thread_local! {
    static ACTIVE_FIBER: std::cell::RefCell<Option<ActiveFiberCtx>> = const { std::cell::RefCell::new(None) };
}

/// RAII guard that binds an active [`ActiveFiberCtx`] to the calling worker
/// thread and restores any previous context on [`Drop`].
struct ActiveFiberGuard {
    prev: Option<ActiveFiberCtx>,
}

impl ActiveFiberGuard {
    #[inline(never)]
    fn activate(ctx: ActiveFiberCtx) -> Self {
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
fn current_fiber_yield(reason: YieldReason) -> bool {
    let maybe_ptrs = ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        let exec_ptr = ctx.exec_ptr;
        // SAFETY: Touch ONLY scheduler-owned fields via raw field pointers
        // (never forming `&mut DomainExec`) so fiber-owned borrows (`&mut Instance`)
        // remain disjoint and unaliased across the yield.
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

/// Runs `start` (if present) and the entry export inside a nested Rust frame so
/// all owned locals (`entry_export`, `args`, intermediate errors) are dropped
/// before `fiber_entry`'s final non-returning `fiber_switch`.
///
/// Only accesses the fiber-owned fields (`entry_export`, `args`, `instance`,
/// `outcome`) via raw field pointers so scheduler-owned fields remain disjoint.
#[inline(never)]
unsafe fn run_fiber_body(exec_ptr: *mut DomainExec) {
    // SAFETY: Fiber exclusively owns `entry_export`, `args`, `instance`, `outcome`;
    // field projections off `*mut DomainExec` never create `&mut DomainExec`.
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
    // SAFETY: Fiber exclusively owns `outcome` until `fiber_switch` signals `Finished`.
    unsafe { (*exec_ptr).outcome = Some(res) };
}

extern "C" fn fiber_entry(arg: *mut u8) -> ! {
    let exec_ptr = arg.cast::<DomainExec>();
    // SAFETY: `exec_ptr` points to the heap-pinned `RawDomainExec` owned exclusively while running.
    unsafe { run_fiber_body(exec_ptr) };
    // SAFETY: Switch back to the scheduler worker for teardown; never resumed.
    // All non-Copy locals and `&mut Instance` borrows were dropped when `run_fiber_body` returned.
    unsafe {
        (*exec_ptr).yield_reason = YieldReason::Finished;
        fiber_switch(&raw mut (*exec_ptr).saved_rsp, (*exec_ptr).worker_sched_rsp);
    }
    unreachable!("completed fiber resumed");
}

/// Multi-domain preemptive per-core SMP WebAssembly microkernel.
pub struct Kernel {
    shared: Arc<KernelShared>,
    threads: Vec<JoinHandle<()>>,
}

impl Kernel {
    /// Starts a kernel with `num_workers` per-core SMP worker threads.
    pub fn new(num_workers: usize) -> Self {
        install_signal_handler().expect("install SIGSEGV trap handler");
        let count = num_workers.max(1);
        let workers = (0..count)
            .map(|_| WorkerQueue {
                local: Mutex::new(VecDeque::new()),
            })
            .collect();
        let shared = Arc::new(KernelShared {
            workers,
            live_domains: Mutex::new(HashMap::new()),
            shutdown: AtomicBool::new(false),
            next_domain_id: AtomicU64::new(1),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
        });

        let mut threads = Vec::with_capacity(count);
        for worker_id in 0..count {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("sho-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, shared_clone))
                .expect("spawn kernel worker thread");
            threads.push(handle);
        }

        Self { shared, threads }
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
        )));

        let mut imports = spec.extra_imports;
        register_kernel_abi(&mut imports, Arc::clone(&caps), Arc::clone(&logs));

        let mut instance = Instance::instantiate_unstarted(spec.module, &imports, spec.config)?;
        let stack = FiberStack::new(spec.stack_bytes).map_err(LinkError::Memory)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        instance.set_stack_bounds(stack.bounds());
        instance.set_fuel_yield_hook(Some(kernel_fuel_yield_hook), std::ptr::null_mut());
        instance.set_cancelled_flag(Arc::as_ptr(&cancelled));
        let trap_frame_ptr = instance.trap_frame_ptr();

        let exec = RawDomainExec::new(DomainExec {
            entry_export: spec.entry_export,
            args: spec.args,
            instance,
            trap_frame_ptr,
            stack,
            saved_rsp: 0,
            worker_sched_rsp: 0,
            started: false,
            yield_reason: YieldReason::None,
            yields: 0,
            outcome: None,
            caps,
            logs,
            _cancelled: Arc::clone(&cancelled),
        });
        let exec_raw = exec.as_ptr();
        // SAFETY: `exec_raw` is exclusively owned here before publishing `slot`;
        // project `stack` and `saved_rsp` via raw field pointers.
        unsafe {
            let saved = (*exec_raw)
                .stack
                .init_frame(fiber_entry, exec_raw.cast::<u8>());
            (*exec_raw).saved_rsp = saved;
        }

        let completion = Arc::new((Mutex::new(None), Condvar::new()));
        let slot = Arc::new(DomainSlot {
            id,
            home_worker,
            cancelled,
            state: Mutex::new(SchedState::Runnable),
            exec: Mutex::new(Some(exec)),
            completion: Arc::clone(&completion),
        });

        self.shared
            .live_domains
            .lock()
            .unwrap()
            .insert(id, Arc::clone(&slot));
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
        let live: Vec<Arc<DomainSlot>> = self
            .shared
            .live_domains
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for slot in &live {
            slot.cancelled.store(true, Ordering::SeqCst);
            self.shared.wake_domain(slot);
        }
        {
            let _g = self.shared.wake_lock.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, shared: Arc<KernelShared>) {
    ensure_thread_alt_stack().expect("install worker alternate signal stack");
    loop {
        if let Some(slot) = shared.pop_or_steal(worker_id) {
            run_domain_slice(&shared, slot);
            continue;
        }
        let guard = shared.wake_lock.lock().unwrap();
        if shared.shutdown.load(Ordering::SeqCst) && !shared.has_live_domains() {
            return;
        }
        if !shared.has_any_runnable() {
            let _guard = shared.wake_cv.wait(guard).unwrap();
        }
    }
}

fn finish_domain(
    shared: &Arc<KernelShared>,
    slot: &Arc<DomainSlot>,
    exec: Box<DomainExec>,
    result: Result<Vec<Val>, Trap>,
) {
    // Teardown: close all owned IPC endpoints so peers unblock immediately.
    exec.caps.lock().unwrap().close_all();
    let logs = std::mem::take(&mut exec.logs.lock().unwrap().entries);
    let outcome = DomainOutcome {
        result,
        logs,
        yields: exec.yields,
    };
    // Drop `exec` (linear memory + fiber stack) before notifying waiter.
    drop(exec);
    *slot.state.lock().unwrap() = SchedState::Finished;
    let remaining_live = {
        let mut live = shared.live_domains.lock().unwrap();
        live.remove(&slot.id);
        live.len()
    };
    {
        let (lock, cv) = &*slot.completion;
        *lock.lock().unwrap() = Some(outcome);
        cv.notify_all();
    }
    if remaining_live == 0 && shared.shutdown.load(Ordering::SeqCst) {
        let _g = shared.wake_lock.lock().unwrap();
        shared.wake_cv.notify_all();
    }
}

fn run_domain_slice(shared: &Arc<KernelShared>, slot: Arc<DomainSlot>) {
    {
        let mut st = slot.state.lock().unwrap();
        if *st != SchedState::Runnable {
            return;
        }
        *st = SchedState::Running;
    }

    let exec = slot
        .exec
        .lock()
        .unwrap()
        .take()
        .expect("runnable domain holds exec state");
    let exec_ptr = exec.as_ptr();

    // If cancelled before ever starting its fiber, tear down immediately with zero
    // suspended Rust frames on the fiber stack.
    let started = unsafe { (*exec_ptr).started };
    if !started && slot.cancelled.load(Ordering::SeqCst) {
        // SAFETY: Fiber never started; zero suspended references exist.
        let boxed = unsafe { exec.into_box() };
        finish_domain(shared, &slot, boxed, Err(Trap::Cancelled));
        return;
    }

    // SAFETY: Scheduler exclusively owns scheduler fields (`started`, `yield_reason`,
    // `trap_frame_ptr`, `worker_sched_rsp`, `saved_rsp`) while fiber is suspended.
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
        });

        // SAFETY: `exec_ptr` is heap-pinned by `RawDomainExec` with no `Box`
        // retagging; switches into the fiber stack and returns when the fiber
        // yields, blocks, or finishes.
        unsafe {
            fiber_switch(&raw mut (*exec_ptr).worker_sched_rsp, (*exec_ptr).saved_rsp);
        }
    }

    // SAFETY: Fiber has returned to scheduler; read `yield_reason` via raw pointer.
    let reason = unsafe { (*exec_ptr).yield_reason };
    match reason {
        YieldReason::Preempt => {
            *slot.exec.lock().unwrap() = Some(exec);
            *slot.state.lock().unwrap() = SchedState::Runnable;
            shared.enqueue(slot);
        }
        YieldReason::Blocked => {
            *slot.exec.lock().unwrap() = Some(exec);
            let re_enqueue = {
                let mut st = slot.state.lock().unwrap();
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
                shared.enqueue(slot);
            }
        }
        YieldReason::Finished | YieldReason::None => {
            // SAFETY: Fiber exited `run_fiber_body` and will never be resumed;
            // zero references into `DomainExec` remain on its stack.
            let mut boxed = unsafe { exec.into_box() };
            let result = boxed.outcome.take().unwrap_or(Err(Trap::Unreachable));
            finish_domain(shared, &slot, boxed, result);
        }
    }
}

fn validate_guest_recv_buf(
    caller: &HostCaller<'_>,
    buf_ptr: u32,
    buf_cap: u32,
    out_len_ptr: u32,
) -> bool {
    // Reject capacities > i32::MAX so successful byte counts never wrap negative.
    if buf_cap > i32::MAX as u32 {
        return false;
    }
    let Some(mem) = caller.memory(0) else {
        return false;
    };
    let Some(buf_end) = (buf_ptr as usize).checked_add(buf_cap as usize) else {
        return false;
    };
    if buf_end > mem.len() {
        return false;
    }
    if out_len_ptr != 0 {
        let Some(len_end) = (out_len_ptr as usize).checked_add(4) else {
            return false;
        };
        if len_end > mem.len() {
            return false;
        }
    }
    true
}

/// Registers the default-deny `"sho"` kernel capability ABI imports.
fn register_kernel_abi(
    imports: &mut Imports,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<LogBuffer>>,
) {
    // sho.log(ptr: i32, len: i32) -> i32
    // Returns 0 ok, -1 denied, -3 bad memory/UTF-8, -4 log limit exceeded
    {
        let caps = Arc::clone(&caps);
        let logs = Arc::clone(&logs);
        imports.add_func(
            "sho",
            "log",
            vec![ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args, rets| {
                if !caps.lock().unwrap().allows_log() {
                    rets[0] = Val::I32(-1);
                    return Ok(());
                }
                let ptr = args[0].as_i32().unwrap() as u32;
                let len = args[1].as_i32().unwrap() as u32;
                let byte_len = len as usize;
                {
                    let buf = logs.lock().unwrap();
                    if buf.entries.len() >= buf.max_entries
                        || byte_len > buf.max_message_bytes
                        || buf
                            .total_bytes
                            .checked_add(byte_len)
                            .is_none_or(|t| t > buf.max_total_bytes)
                    {
                        rets[0] = Val::I32(-4);
                        return Ok(());
                    }
                }
                // Validate guest slice bounds before charging fuel.
                {
                    let Some(mem) = caller.memory(0) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    let Some(end) = (ptr as usize).checked_add(byte_len) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    if end > mem.len() {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    }
                }
                let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                if caller.consume_fuel(fuel_units).is_err() {
                    rets[0] = Val::I32(-4);
                    return Ok(());
                }
                let owned = match caller.read_str(ptr, len) {
                    Ok(msg) => msg.to_owned(),
                    Err(_) => {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    }
                };
                let mut buf = logs.lock().unwrap();
                if buf.entries.len() >= buf.max_entries
                    || buf
                        .total_bytes
                        .checked_add(owned.len())
                        .is_none_or(|t| t > buf.max_total_bytes)
                {
                    rets[0] = Val::I32(-4);
                    return Ok(());
                }
                buf.total_bytes += owned.len();
                buf.entries.push(owned);
                rets[0] = Val::I32(0);
                Ok(())
            },
        );
    }

    // sho.ipc_send(handle: i32, ptr: i32, len: i32) -> i32
    // Returns 0 ok, -1 invalid/denied cap, -2 closed, -3 bad mem/too large
    {
        let caps = Arc::clone(&caps);
        imports.add_func(
            "sho",
            "ipc_send",
            vec![ValType::I32, ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args, rets| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let ptr = args[1].as_i32().unwrap() as u32;
                let len = args[2].as_i32().unwrap() as u32;
                let byte_len = len as usize;

                // Check capability permission and channel size limit BEFORE copying guest memory.
                let initial_transport = {
                    let table = caps.lock().unwrap();
                    match table.get(handle, Rights::SEND) {
                        Ok(ep) => ep.transport().clone(),
                        Err(_) => {
                            rets[0] = Val::I32(-1);
                            return Ok(());
                        }
                    }
                };
                let ChannelTransport::InProcess(initial_ch) = initial_transport;
                if byte_len > initial_ch.max_bytes() {
                    rets[0] = Val::I32(-3);
                    return Ok(());
                }

                // Validate guest memory range before charging fuel or allocating.
                {
                    let Some(mem) = caller.memory(0) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    let Some(end) = (ptr as usize).checked_add(byte_len) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    if end > mem.len() {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    }
                }
                let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                if caller.consume_fuel(fuel_units).is_err() {
                    rets[0] = Val::I32(-2);
                    return Ok(());
                }

                let mut payload = {
                    let Some(mem) = caller.memory(0) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    let start = ptr as usize;
                    let Some(end) = start.checked_add(byte_len) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    let Some(slice) = mem.get(start..end) else {
                        rets[0] = Val::I32(-3);
                        return Ok(());
                    };
                    slice.to_vec()
                };

                loop {
                    if caller.is_cancelled() {
                        caller.mark_cancelled();
                        rets[0] = Val::I32(-2);
                        return Ok(());
                    }
                    let transport = {
                        let table = caps.lock().unwrap();
                        match table.get(handle, Rights::SEND) {
                            Ok(ep) => ep.transport().clone(),
                            Err(_) => {
                                rets[0] = Val::I32(-1);
                                return Ok(());
                            }
                        }
                    };
                    let (mut block_guard, waiter) = match prepare_block_waiter() {
                        BlockPrep::Ready(guard, wake) => {
                            let id = guard.dom_id();
                            (Some(guard), Some((id, wake)))
                        }
                        BlockPrep::Cancelled => {
                            caller.mark_cancelled();
                            rets[0] = Val::I32(-2);
                            return Ok(());
                        }
                        BlockPrep::NoActiveFiber => (None, None),
                    };
                    let ChannelTransport::InProcess(ch) = transport;
                    match ch.try_send(payload, waiter) {
                        Ok(()) => {
                            rets[0] = Val::I32(0);
                            return Ok(());
                        }
                        Err((ChannelError::Full, returned)) => {
                            payload = returned;
                            let Some(guard) = block_guard.take() else {
                                return Err(HostError::from(
                                    "blocking ipc_send requires an active kernel fiber",
                                ));
                            };
                            let id = guard.dom_id();
                            if !guard.commit_and_yield() {
                                ch.remove_waiter(id);
                                return Err(HostError::from(
                                    "blocking ipc_send requires an active kernel fiber",
                                ));
                            }
                            if caller.is_cancelled() {
                                ch.remove_waiter(id);
                                caller.mark_cancelled();
                                rets[0] = Val::I32(-2);
                                return Ok(());
                            }
                        }
                        Err((ChannelError::Closed, _)) => {
                            rets[0] = Val::I32(-2);
                            return Ok(());
                        }
                        Err((
                            ChannelError::MessageTooLarge
                            | ChannelError::Empty
                            | ChannelError::BufferTooSmall(_),
                            _,
                        )) => {
                            rets[0] = Val::I32(-3);
                            return Ok(());
                        }
                    }
                }
            },
        );
    }

    // sho.ipc_recv(handle: i32, buf_ptr: i32, buf_cap: i32, out_len_ptr: i32) -> i32
    // Zircon-style atomic receive:
    //   >= 0 : exact bytes written to `buf_ptr` (and written to `*out_len_ptr` if non-zero)
    //   -1   : invalid or denied capability handle
    //   -2   : channel closed (EOF)
    //   -3   : invalid guest memory range (`buf_ptr..buf_ptr+buf_cap` or `out_len_ptr`)
    //   -5   : buffer too small; message stays queued and exact required `u32` length
    //          is written to `*out_len_ptr` (if non-zero)
    {
        let caps = Arc::clone(&caps);
        imports.add_func(
            "sho",
            "ipc_recv",
            vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args, rets| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let buf_ptr = args[1].as_i32().unwrap() as u32;
                let buf_cap = args[2].as_i32().unwrap() as u32;
                let out_len_ptr = args[3].as_i32().unwrap() as u32;

                // Check capability permission BEFORE inspecting guest memory or channel queue.
                {
                    let table = caps.lock().unwrap();
                    if table.get(handle, Rights::RECV).is_err() {
                        rets[0] = Val::I32(-1);
                        return Ok(());
                    }
                }

                // Validate guest buffer and out_len_ptr bounds BEFORE touching channel queue.
                if !validate_guest_recv_buf(caller, buf_ptr, buf_cap, out_len_ptr) {
                    rets[0] = Val::I32(-3);
                    return Ok(());
                }

                loop {
                    if caller.is_cancelled() {
                        caller.mark_cancelled();
                        rets[0] = Val::I32(-2);
                        return Ok(());
                    }
                    let transport = {
                        let table = caps.lock().unwrap();
                        match table.get(handle, Rights::RECV) {
                            Ok(ep) => ep.transport().clone(),
                            Err(_) => {
                                rets[0] = Val::I32(-1);
                                return Ok(());
                            }
                        }
                    };
                    let (mut block_guard, waiter) = match prepare_block_waiter() {
                        BlockPrep::Ready(guard, wake) => {
                            let id = guard.dom_id();
                            (Some(guard), Some((id, wake)))
                        }
                        BlockPrep::Cancelled => {
                            caller.mark_cancelled();
                            rets[0] = Val::I32(-2);
                            return Ok(());
                        }
                        BlockPrep::NoActiveFiber => (None, None),
                    };
                    let ChannelTransport::InProcess(ch) = transport;
                    match ch.try_recv_bounded(buf_cap as usize, waiter) {
                        Ok(msg) => {
                            // Restore `SchedState::Running` before `consume_fuel` may yield.
                            drop(block_guard);
                            let fuel_units = msg.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                            if caller.consume_fuel(fuel_units).is_err() {
                                rets[0] = Val::I32(-2);
                                return Ok(());
                            }
                            if caller.write_bytes(buf_ptr, &msg).is_err() {
                                rets[0] = Val::I32(-3);
                                return Ok(());
                            }
                            if out_len_ptr != 0
                                && caller
                                    .write_bytes(out_len_ptr, &(msg.len() as u32).to_le_bytes())
                                    .is_err()
                            {
                                rets[0] = Val::I32(-3);
                                return Ok(());
                            }
                            rets[0] = Val::I32(msg.len() as i32);
                            return Ok(());
                        }
                        Err(ChannelError::BufferTooSmall(needed)) => {
                            drop(block_guard);
                            if needed > i32::MAX as usize {
                                rets[0] = Val::I32(-3);
                                return Ok(());
                            }
                            if out_len_ptr != 0
                                && caller
                                    .write_bytes(out_len_ptr, &(needed as u32).to_le_bytes())
                                    .is_err()
                            {
                                rets[0] = Val::I32(-3);
                                return Ok(());
                            }
                            rets[0] = Val::I32(-5);
                            return Ok(());
                        }
                        Err(ChannelError::Empty) => {
                            let Some(guard) = block_guard.take() else {
                                return Err(HostError::from(
                                    "blocking ipc_recv requires an active kernel fiber",
                                ));
                            };
                            let id = guard.dom_id();
                            if !guard.commit_and_yield() {
                                ch.remove_waiter(id);
                                return Err(HostError::from(
                                    "blocking ipc_recv requires an active kernel fiber",
                                ));
                            }
                            if caller.is_cancelled() {
                                ch.remove_waiter(id);
                                caller.mark_cancelled();
                                rets[0] = Val::I32(-2);
                                return Ok(());
                            }
                        }
                        Err(ChannelError::Closed) => {
                            rets[0] = Val::I32(-2);
                            return Ok(());
                        }
                        Err(_) => {
                            rets[0] = Val::I32(-3);
                            return Ok(());
                        }
                    }
                }
            },
        );
    }

    // sho.ipc_try_recv(handle: i32, buf_ptr: i32, buf_cap: i32, out_len_ptr: i32) -> i32
    // Returns >=0 bytes read, -1 invalid/denied, -2 closed, -3 bad buf, -4 empty, -5 buffer too small
    {
        imports.add_func(
            "sho",
            "ipc_try_recv",
            vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args, rets| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let buf_ptr = args[1].as_i32().unwrap() as u32;
                let buf_cap = args[2].as_i32().unwrap() as u32;
                let out_len_ptr = args[3].as_i32().unwrap() as u32;

                let transport = {
                    let table = caps.lock().unwrap();
                    match table.get(handle, Rights::RECV) {
                        Ok(ep) => ep.transport().clone(),
                        Err(_) => {
                            rets[0] = Val::I32(-1);
                            return Ok(());
                        }
                    }
                };

                if !validate_guest_recv_buf(caller, buf_ptr, buf_cap, out_len_ptr) {
                    rets[0] = Val::I32(-3);
                    return Ok(());
                }
                let ChannelTransport::InProcess(ch) = transport;
                let rc = match ch.try_recv_bounded(buf_cap as usize, None) {
                    Ok(msg) => {
                        let fuel_units = msg.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                        if caller.consume_fuel(fuel_units).is_err() {
                            -2
                        } else if caller.write_bytes(buf_ptr, &msg).is_err()
                            || (out_len_ptr != 0
                                && caller
                                    .write_bytes(out_len_ptr, &(msg.len() as u32).to_le_bytes())
                                    .is_err())
                        {
                            -3
                        } else {
                            msg.len() as i32
                        }
                    }
                    Err(ChannelError::BufferTooSmall(needed)) => {
                        if needed > i32::MAX as usize
                            || (out_len_ptr != 0
                                && caller
                                    .write_bytes(out_len_ptr, &(needed as u32).to_le_bytes())
                                    .is_err())
                        {
                            -3
                        } else {
                            -5
                        }
                    }
                    Err(ChannelError::Empty) => -4,
                    Err(ChannelError::Closed) => -2,
                    Err(_) => -3,
                };
                rets[0] = Val::I32(rc);
                Ok(())
            },
        );
    }
}

/// RAII guard for the `Running -> Blocking` transition around a channel wait.
///
/// Unless consumed via [`Self::commit_and_yield`], dropping this guard
/// unconditionally restores the active fiber's state to `SchedState::Running`.
struct BlockWaiterGuard {
    dom_id: DomainId,
    armed: bool,
}

impl BlockWaiterGuard {
    #[inline]
    const fn dom_id(&self) -> DomainId {
        self.dom_id
    }

    #[inline(never)]
    fn commit_and_yield(mut self) -> bool {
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
                    *ctx.slot.state.lock().unwrap() = SchedState::Running;
                }
            });
        }
    }
}

enum BlockPrep {
    Ready(BlockWaiterGuard, WakeFn),
    Cancelled,
    NoActiveFiber,
}

#[inline(never)]
fn prepare_block_waiter() -> BlockPrep {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return BlockPrep::NoActiveFiber;
        };
        let mut st = ctx.slot.state.lock().unwrap();
        if ctx.slot.cancelled.load(Ordering::SeqCst) {
            return BlockPrep::Cancelled;
        }
        *st = SchedState::Blocking;
        drop(st);
        let slot_weak = Arc::downgrade(&ctx.slot);
        let shared_weak = Arc::downgrade(&ctx.shared);
        let dom_id = ctx.slot.id;
        // Weak references break the DomainSlot -> CapTable -> Channel -> WakeFn -> DomainSlot cycle.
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
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{
        BlockType, Export, ExportKind, FuncBody, FuncType, Import, ImportDesc, Instr, Limits,
        MemArg, MemType, Module,
    };
    use crate::validate::validate_module;

    fn compile(m: Module) -> Arc<CompiledModule> {
        CompiledModule::compile(validate_module(m).unwrap()).unwrap()
    }

    #[test]
    fn preemptive_scheduler_runs_peer_while_sibling_spins_infinitely() {
        // Single-worker kernel proves fuel-slice fiber preemption genuinely
        // interrupts a tight guest infinite loop with zero host calls!
        let kernel = Kernel::new(1);

        let mut spin_mod = Module::default();
        spin_mod.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
        spin_mod.functions.push(0);
        spin_mod.exports.push(Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        spin_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });

        let mut work_mod = Module::default();
        work_mod.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        });
        work_mod.functions.push(0);
        work_mod.exports.push(Export {
            name: "inc".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        work_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });

        let mut spin_spec = DomainSpec::new(compile(spin_mod), "spin");
        spin_spec.config.fuel_budget = 200;
        spin_spec.config.fuel_slice = 25;

        let mut work_spec = DomainSpec::new(compile(work_mod), "inc");
        work_spec.args = vec![Val::I32(41)];

        let h_spin = kernel.spawn(spin_spec).unwrap();
        let h_work = kernel.spawn(work_spec).unwrap();

        let work_out = h_work.join();
        assert_eq!(work_out.result, Ok(vec![Val::I32(42)]));

        let spin_out = h_spin.join();
        assert_eq!(spin_out.result, Err(Trap::OutOfFuel));
        assert!(spin_out.yields >= 5, "expected multiple preemptive slices");
    }

    #[test]
    fn smp_domains_exchange_messages_over_capability_channels() {
        let kernel = Kernel::new(4);
        let (tx, rx) = kernel.create_channel(2, 64);

        // Sender module: writes 0xCAFE_BABE into mem[0..4] and calls sho.ipc_send(handle, 0, 4).
        let mut sender_mod = Module::default();
        sender_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        sender_mod.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        });
        sender_mod.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_send".to_owned(),
            desc: ImportDesc::Func(0),
        });
        sender_mod.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        sender_mod.functions.push(1);
        sender_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        sender_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(0x1122_3344),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::LocalGet(0),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::Call(0),
                Instr::End,
            ],
        });

        // Receiver module: calls sho.ipc_recv(handle, 0, 16, 0), then loads and returns i32 at mem[0].
        let mut recv_mod = Module::default();
        recv_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        recv_mod.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        });
        recv_mod.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_recv".to_owned(),
            desc: ImportDesc::Func(0),
        });
        recv_mod.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        recv_mod.functions.push(1);
        recv_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        recv_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(0),
                Instr::I32Const(16),
                Instr::I32Const(0),
                Instr::Call(0),
                Instr::Drop,
                Instr::I32Const(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });

        let mut recv_caps = CapTable::new();
        let h_rx = recv_caps.insert(rx).unwrap();
        let mut recv_spec = DomainSpec::new(compile(recv_mod), "run");
        recv_spec.caps = recv_caps;
        recv_spec.args = vec![Val::I32(h_rx.raw() as i32)];

        let mut send_caps = CapTable::new();
        let h_tx = send_caps.insert(tx).unwrap();
        let mut send_spec = DomainSpec::new(compile(sender_mod), "run");
        send_spec.caps = send_caps;
        send_spec.args = vec![Val::I32(h_tx.raw() as i32)];

        // Spawn receiver first so it exercises blocking wait + wakeup across SMP workers.
        let r_handle = kernel.spawn(recv_spec).unwrap();
        let s_handle = kernel.spawn(send_spec).unwrap();

        assert_eq!(s_handle.join().result, Ok(vec![Val::I32(0)]));
        assert_eq!(r_handle.join().result, Ok(vec![Val::I32(0x1122_3344)]));
    }

    #[test]
    fn fault_isolation_contains_oob_and_stack_overflow_without_affecting_peers() {
        let kernel = Kernel::new(2);

        // Domain 1: unbounded non-tail recursion hits fiber PROT_NONE stack guard page!
        let mut rec_mod = Module::default();
        rec_mod.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        });
        rec_mod.functions.push(0);
        rec_mod.exports.push(Export {
            name: "boom".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        rec_mod.codes.push(FuncBody {
            locals: vec![ValType::I64; 16],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::Call(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });

        // Domain 2: healthy sibling.
        let mut ok_mod = Module::default();
        ok_mod.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
        ok_mod.functions.push(0);
        ok_mod.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        ok_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(99), Instr::End],
        });

        let mut rec_spec = DomainSpec::new(compile(rec_mod), "boom");
        rec_spec.args = vec![Val::I32(0)];
        rec_spec.stack_bytes = 64 * 1024;
        let h_rec = kernel.spawn(rec_spec).unwrap();
        let h_ok = kernel
            .spawn(DomainSpec::new(compile(ok_mod), "ok"))
            .unwrap();

        assert_eq!(h_rec.join().result, Err(Trap::CallStackExhausted));
        assert_eq!(h_ok.join().result, Ok(vec![Val::I32(99)]));
    }

    #[test]
    fn recursive_sho_log_stack_overflow_never_deadlocks_kernel() {
        // Reproduces Review 1 #1: guest calls sho.log(0, 3000) recursively across
        // varied frame sizes; prologue stack_limit check must trap in JIT code
        // before entering Rust so no mutex guard or allocator lock is ever skipped.
        let kernel = Kernel::new(1);
        for num_locals in [0usize, 1, 5, 17, 63, 255] {
            let mut m = Module::default();
            m.types.push(FuncType {
                params: vec![ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            });
            m.types.push(FuncType {
                params: vec![],
                results: vec![],
            });
            m.imports.push(Import {
                module: "sho".to_owned(),
                name: "log".to_owned(),
                desc: ImportDesc::Func(0),
            });
            m.memories.push(MemType {
                limits: Limits {
                    min: 1,
                    max: Some(1),
                },
            });
            m.functions.push(1);
            m.exports.push(Export {
                name: "run".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            });
            m.codes.push(FuncBody {
                locals: vec![ValType::I64; num_locals],
                body: vec![
                    Instr::I32Const(0),
                    Instr::I32Const(3000),
                    Instr::Call(0),
                    Instr::Drop,
                    Instr::Call(1),
                    Instr::End,
                ],
            });
            let mut spec = DomainSpec::new(compile(m), "run");
            spec.caps.set_allow_log(true);
            spec.stack_bytes = 64 * 1024;
            let outcome = kernel.spawn(spec).unwrap().join();
            assert_eq!(
                outcome.result,
                Err(Trap::CallStackExhausted),
                "expected clean CallStackExhausted for num_locals={num_locals}"
            );
        }
    }

    #[test]
    fn bulk_memory_fill_yields_and_cannot_starve_peer_on_single_worker() {
        // Reproduces Review 1 #6: a domain repeatedly running large `memory.fill`
        // must consume proportional fuel and yield between chunks so a sibling
        // domain finishes promptly on a 1-worker kernel.
        let kernel = Kernel::new(1);

        let mut bully = Module::default();
        bully.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
        bully.memories.push(MemType {
            limits: Limits {
                min: 64, // 4 MiB
                max: Some(64),
            },
        });
        bully.functions.push(0);
        bully.exports.push(Export {
            name: "fill_loop".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        bully.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::I32Const(0),
                Instr::I32Const(0x55),
                Instr::I32Const(4 * 1024 * 1024),
                Instr::MemoryFill(0),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });

        let mut peer = Module::default();
        peer.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
        peer.functions.push(0);
        peer.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        peer.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(7), Instr::End],
        });

        let mut bully_spec = DomainSpec::new(compile(bully), "fill_loop");
        bully_spec.config.fuel_budget = 200_000;
        bully_spec.config.fuel_slice = 5_000;
        let h_bully = kernel.spawn(bully_spec).unwrap();
        let h_peer = kernel.spawn(DomainSpec::new(compile(peer), "ok")).unwrap();

        assert_eq!(h_peer.join().result, Ok(vec![Val::I32(7)]));
        let bully_out = h_bully.join();
        assert_eq!(bully_out.result, Err(Trap::OutOfFuel));
        assert!(
            bully_out.yields >= 10,
            "expected chunked bulk yields, got {}",
            bully_out.yields
        );
    }

    #[test]
    fn start_runs_on_domain_fiber_for_blocking_ipc_infinite_loop_and_traps() {
        let kernel = Kernel::new(2);

        // 1. Blocking `ipc_recv` inside `start` parks cleanly, resumes on delivery, then runs export.
        let (tx, rx) = kernel.create_channel(2, 64);
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();

        let mut start_ipc = Module::default();
        start_ipc.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        }); // 0: ipc_recv
        start_ipc.types.push(FuncType {
            params: vec![],
            results: vec![],
        }); // 1: start
        start_ipc.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }); // 2: read_byte
        start_ipc.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_recv".to_owned(),
            desc: ImportDesc::Func(0),
        });
        start_ipc.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        start_ipc.functions.extend([1, 2]);
        start_ipc.start = Some(1);
        start_ipc.exports.push(Export {
            name: "read".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        });
        start_ipc.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::I32Const(h_rx.raw() as i32),
                    Instr::I32Const(0),
                    Instr::I32Const(16),
                    Instr::I32Const(0),
                    Instr::Call(0),
                    Instr::Drop,
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::I32Const(0),
                    Instr::I32Load(MemArg {
                        align: 2,
                        offset: 0,
                        mem_idx: 0,
                    }),
                    Instr::End,
                ],
            },
        ]);
        let mut spec = DomainSpec::new(compile(start_ipc), "read");
        spec.caps = caps;
        // `spawn` must return immediately without blocking or aborting on empty channel.
        let handle = kernel.spawn(spec).unwrap();
        tx.send_host(0x1234_5678u32.to_le_bytes().to_vec()).unwrap();
        let out = handle.join();
        assert_eq!(out.result, Ok(vec![Val::I32(0x1234_5678)]));

        // 2. Infinite-loop `start` with unlimited fuel: `spawn` returns immediately and `cancel()` stops it.
        let mut start_spin = Module::default();
        start_spin.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
        start_spin.functions.extend([0, 0]);
        start_spin.start = Some(0);
        start_spin.exports.push(Export {
            name: "entry".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        start_spin.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Loop(BlockType::Empty),
                    Instr::Br(0),
                    Instr::End,
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::End],
            },
        ]);
        let h_spin = kernel
            .spawn(DomainSpec::new(compile(start_spin), "entry"))
            .unwrap();
        h_spin.cancel();
        assert_eq!(h_spin.join().result, Err(Trap::Cancelled));

        // 3. Trapping `start` skips entry export and closes owned channel endpoints.
        let (peer_tx, peer_rx) = kernel.create_channel(2, 64);
        let mut trap_caps = CapTable::new();
        let _h_tx = trap_caps.insert(peer_tx).unwrap();
        let mut start_trap = Module::default();
        start_trap.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
        start_trap.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
        start_trap.functions.extend([0, 1]);
        start_trap.start = Some(0);
        start_trap.exports.push(Export {
            name: "entry".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        start_trap.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![Instr::Unreachable, Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(99), Instr::End],
            },
        ]);
        let mut trap_spec = DomainSpec::new(compile(start_trap), "entry");
        trap_spec.caps = trap_caps;
        let trap_out = kernel.spawn(trap_spec).unwrap().join();
        assert_eq!(trap_out.result, Err(Trap::Unreachable));
        assert_eq!(peer_rx.recv_host(), Err(ChannelError::Closed));
    }

    #[test]
    fn kernel_drop_cancels_runnable_and_parked_domains_and_releases_endpoints() {
        for workers in [1usize, 3] {
            let kernel = Kernel::new(workers);

            // Domain A: infinite loop with unlimited fuel.
            let mut spin_mod = Module::default();
            spin_mod.types.push(FuncType {
                params: vec![],
                results: vec![],
            });
            spin_mod.functions.push(0);
            spin_mod.exports.push(Export {
                name: "spin".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            });
            spin_mod.codes.push(FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Loop(BlockType::Empty),
                    Instr::Br(0),
                    Instr::End,
                    Instr::End,
                ],
            });

            // Domain B: parked forever on empty ipc_recv.
            let (host_tx, dom_rx) = kernel.create_channel(2, 64);
            let mut recv_caps = CapTable::new();
            let h_rx = recv_caps.insert(dom_rx).unwrap();
            let mut recv_mod = Module::default();
            recv_mod.types.push(FuncType {
                params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            });
            recv_mod.types.push(FuncType {
                params: vec![],
                results: vec![ValType::I32],
            });
            recv_mod.imports.push(Import {
                module: "sho".to_owned(),
                name: "ipc_recv".to_owned(),
                desc: ImportDesc::Func(0),
            });
            recv_mod.memories.push(MemType {
                limits: Limits {
                    min: 1,
                    max: Some(1),
                },
            });
            recv_mod.functions.push(1);
            recv_mod.exports.push(Export {
                name: "wait".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            });
            recv_mod.codes.push(FuncBody {
                locals: vec![],
                body: vec![
                    Instr::I32Const(h_rx.raw() as i32),
                    Instr::I32Const(0),
                    Instr::I32Const(16),
                    Instr::I32Const(0),
                    Instr::Call(0),
                    Instr::End,
                ],
            });

            // Domain C: finishes immediately.
            let mut done_mod = Module::default();
            done_mod.types.push(FuncType {
                params: vec![],
                results: vec![ValType::I32],
            });
            done_mod.functions.push(0);
            done_mod.exports.push(Export {
                name: "ok".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            });
            done_mod.codes.push(FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(77), Instr::End],
            });

            let h_done = kernel
                .spawn(DomainSpec::new(compile(done_mod), "ok"))
                .unwrap();
            assert_eq!(h_done.join().result, Ok(vec![Val::I32(77)]));

            let mut recv_spec = DomainSpec::new(compile(recv_mod), "wait");
            recv_spec.caps = recv_caps;
            let h_parked = kernel.spawn(recv_spec).unwrap();
            let h_spin = kernel
                .spawn(DomainSpec::new(compile(spin_mod), "spin"))
                .unwrap();

            // Give workers a brief moment to start spinning and parking.
            std::thread::sleep(std::time::Duration::from_millis(10));

            // Dropping kernel must cancel both live domains and return promptly without hanging.
            drop(kernel);

            assert_eq!(h_spin.join().result, Err(Trap::Cancelled));
            assert_eq!(h_parked.join().result, Err(Trap::Cancelled));
            // Parked domain's receiver endpoint must have been dropped/closed (no Arc cycle!).
            assert_eq!(host_tx.send_host(b"x".to_vec()), Err(ChannelError::Closed));
        }
    }

    #[test]
    fn zircon_ipc_recv_short_buffer_preserves_message_and_reports_exact_len() {
        let kernel = Kernel::new(1);
        let (tx, rx) = kernel.create_channel(4, 64);
        tx.send_host(b"hello_sho!".to_vec()).unwrap(); // 10 bytes
        drop(tx);

        // Module:
        // 1. Calls ipc_recv(h, 0x20000, 16, 64) (OOB buf) -> -3 (message preserved)
        // 2. Calls ipc_try_recv(h, 0, 4, 64) (short buf) -> -5 and mem[64..68] == 10
        // 3. Calls ipc_recv(h, 0, 4, 68) (short buf) -> -5 and mem[68..72] == 10
        // 4. Calls ipc_recv(h, 0, 16, 72) (fits) -> 10 and mem[72..76] == 10
        // Returns (rc1, rc2, needed2, rc3, needed3, rc4, first4_bytes) packed check.
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();

        let mut m = Module::default();
        m.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        }); // 0: ipc_recv / ipc_try_recv
        m.types.push(FuncType {
            params: vec![],
            results: vec![
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
                ValType::I32,
            ],
        }); // 1: test
        m.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_recv".to_owned(),
            desc: ImportDesc::Func(0),
        });
        m.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_try_recv".to_owned(),
            desc: ImportDesc::Func(0),
        });
        m.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        });
        let load32 = |off: u64| {
            Instr::I32Load(MemArg {
                align: 2,
                offset: off,
                mem_idx: 0,
            })
        };
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                // rc1: OOB buffer -> -3
                Instr::I32Const(h_rx.raw() as i32),
                Instr::I32Const(0x20000),
                Instr::I32Const(16),
                Instr::I32Const(64),
                Instr::Call(0),
                // rc2: ipc_try_recv short -> -5, mem[64] = 10
                Instr::I32Const(h_rx.raw() as i32),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::I32Const(64),
                Instr::Call(1),
                // needed2 = mem[64]
                Instr::I32Const(0),
                load32(64),
                // rc3: ipc_recv short -> -5, mem[68] = 10
                Instr::I32Const(h_rx.raw() as i32),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::I32Const(68),
                Instr::Call(0),
                // rc4: ipc_recv full -> 10, mem[72] = 10
                Instr::I32Const(h_rx.raw() as i32),
                Instr::I32Const(0),
                Instr::I32Const(16),
                Instr::I32Const(72),
                Instr::Call(0),
                // first4 = mem[0] ("hell")
                Instr::I32Const(0),
                load32(0),
                Instr::End,
            ],
        });

        let mut spec = DomainSpec::new(compile(m), "run");
        spec.caps = caps;
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![
                Val::I32(-3),
                Val::I32(-5),
                Val::I32(10),
                Val::I32(-5),
                Val::I32(10),
                Val::I32(u32::from_le_bytes(*b"hell") as i32),
            ])
        );
    }

    #[test]
    fn log_limits_fuel_metering_and_ipc_send_admission_before_copy() {
        let kernel = Kernel::new(1);

        // 1. `sho.log` enforces per-message and per-domain total byte caps (returning -4)
        //    and charges proportional fuel.
        let mut log_mod = Module::default();
        log_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        log_mod.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        });
        log_mod.imports.push(Import {
            module: "sho".to_owned(),
            name: "log".to_owned(),
            desc: ImportDesc::Func(0),
        });
        log_mod.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        log_mod.functions.push(1);
        log_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        log_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                // Fill mem[0..100] with 'a'
                Instr::I32Const(0),
                Instr::I32Const(b'a' as i32),
                Instr::I32Const(100),
                Instr::MemoryFill(0),
                // 1) 40 bytes (> max_message 32) -> -4
                Instr::I32Const(0),
                Instr::I32Const(40),
                Instr::Call(0),
                // 2) 30 bytes (ok, total=30) -> 0
                Instr::I32Const(0),
                Instr::I32Const(30),
                Instr::Call(0),
                // 3) 30 bytes (ok, total=60) -> 0
                Instr::I32Const(0),
                Instr::I32Const(30),
                Instr::Call(0),
                // 4) 10 bytes (total 70 > max_total 64) -> -4
                Instr::I32Const(0),
                Instr::I32Const(10),
                Instr::Call(0),
                Instr::End,
            ],
        });
        let log_compiled = compile(log_mod);

        let mut spec = DomainSpec::new(Arc::clone(&log_compiled), "run");
        spec.caps.set_allow_log(true);
        spec.max_log_message_bytes = 32;
        spec.max_log_total_bytes = 64;
        let out = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            out.result,
            Ok(vec![Val::I32(-4), Val::I32(0), Val::I32(0), Val::I32(-4)])
        );
        assert_eq!(out.logs.len(), 2);
        assert_eq!(out.logs[0].len(), 30);

        // Large log call with tiny fuel budget traps OutOfFuel!
        let mut fuel_log = Module::default();
        fuel_log.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        fuel_log.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
        fuel_log.imports.push(Import {
            module: "sho".to_owned(),
            name: "log".to_owned(),
            desc: ImportDesc::Func(0),
        });
        fuel_log.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        fuel_log.functions.push(1);
        fuel_log.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        fuel_log.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(4096), // 64 fuel units > budget 10
                Instr::Call(0),
                Instr::End,
            ],
        });
        let mut fspec = DomainSpec::new(compile(fuel_log), "run");
        fspec.caps.set_allow_log(true);
        fspec.config.fuel_budget = 10;
        let fout = kernel.spawn(fspec).unwrap().join();
        assert_eq!(fout.result, Err(Trap::OutOfFuel));
        assert!(fout.logs.is_empty());

        // 2. `sho.ipc_send` checks capability rights and channel `max_bytes` BEFORE copying/OOB.
        let (tx, _rx) = kernel.create_channel(2, 16);
        let mut scaps = CapTable::new();
        let h_tx = scaps.insert(tx).unwrap();
        let mut send_mod = Module::default();
        send_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        send_mod.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32],
        });
        send_mod.imports.push(Import {
            module: "sho".to_owned(),
            name: "ipc_send".to_owned(),
            desc: ImportDesc::Func(0),
        });
        send_mod.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        send_mod.functions.push(1);
        send_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        send_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                // Invalid handle with huge 64 MiB OOB length -> -1 (permission checked BEFORE memory/copy!)
                Instr::I32Const(9999),
                Instr::I32Const(0),
                Instr::I32Const(64 * 1024 * 1024),
                Instr::Call(0),
                // Valid handle with length 32 > channel max_bytes 16 -> -3
                Instr::I32Const(h_tx.raw() as i32),
                Instr::I32Const(0),
                Instr::I32Const(32),
                Instr::Call(0),
                Instr::End,
            ],
        });
        let mut sspec = DomainSpec::new(compile(send_mod), "run");
        sspec.caps = scaps;
        let sout = kernel.spawn(sspec).unwrap().join();
        assert_eq!(sout.result, Ok(vec![Val::I32(-1), Val::I32(-3)]));

        // 3. Empty `sho.log(0, 0)` calls are bounded by `max_log_entries` (prevents OOM DoS).
        let mut empty_log_mod = Module::default();
        empty_log_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        });
        empty_log_mod.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32, ValType::I32],
        });
        empty_log_mod.imports.push(Import {
            module: "sho".to_owned(),
            name: "log".to_owned(),
            desc: ImportDesc::Func(0),
        });
        empty_log_mod.memories.push(MemType {
            limits: Limits {
                min: 1,
                max: Some(1),
            },
        });
        empty_log_mod.functions.push(1);
        empty_log_mod.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        empty_log_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::Call(0),
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::Call(0),
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::Call(0),
                Instr::End,
            ],
        });
        let mut espec = DomainSpec::new(compile(empty_log_mod), "run");
        espec.caps.set_allow_log(true);
        espec.max_log_entries = 2;
        let eout = kernel.spawn(espec).unwrap().join();
        assert_eq!(
            eout.result,
            Ok(vec![Val::I32(0), Val::I32(0), Val::I32(-4)])
        );
        assert_eq!(eout.logs.len(), 2);
    }
}
