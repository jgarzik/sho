//! Per-core work-stealing SMP scheduler and shared-nothing WASM domains.
//!
//! Each [`Kernel`] runs `N` worker OS threads (each with its own local runqueue
//! and work-stealing from sibling queues). Domains execute compiled x86-64-v3
//! WebAssembly on isolated [`FiberStack`]s, preempted by fuel-slice expiry and
//! suspended cleanly on blocking capability-checked IPC.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::binary::ValType;
use crate::compile::CompiledModule;
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, fiber_switch};
use crate::ipc::{
    CapHandle, CapTable, ChannelEndpoint, ChannelError, ChannelTransport, DomainId, Rights, WakeFn,
};
use crate::runtime::{Imports, Instance, InstanceConfig, LinkError, Val, VmCtx};
use crate::trap::{Trap, ensure_thread_alt_stack, install_signal_handler, swap_active_trap_frame};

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
        }
    }
}

/// Handle returned by [`Kernel::spawn`] to await a domain's completion.
pub struct DomainHandle {
    id: DomainId,
    completion: Arc<(Mutex<Option<DomainOutcome>>, Condvar)>,
}

impl DomainHandle {
    pub const fn id(&self) -> DomainId {
        self.id
    }

    /// Blocks the caller until the domain finishes or traps.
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

/// Per-domain mutable execution state accessed only by the worker currently running the fiber.
struct DomainExec {
    entry_export: String,
    args: Vec<Val>,
    instance: Box<Instance>,
    stack: FiberStack,
    saved_rsp: usize,
    worker_sched_rsp: usize,
    yield_reason: YieldReason,
    yields: u64,
    outcome: Option<Result<Vec<Val>, Trap>>,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<Vec<String>>>,
}

/// Shared scheduler cell for one domain.
struct DomainSlot {
    id: DomainId,
    home_worker: usize,
    state: Mutex<SchedState>,
    exec: Mutex<Option<Box<DomainExec>>>,
    completion: Arc<(Mutex<Option<DomainOutcome>>, Condvar)>,
}

struct WorkerQueue {
    local: Mutex<VecDeque<Arc<DomainSlot>>>,
}

struct KernelShared {
    workers: Vec<WorkerQueue>,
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

fn current_fiber_yield(reason: YieldReason) {
    let (save_rsp_ptr, sched_rsp) = ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref().expect("called inside active kernel fiber");
        let exec = unsafe { &mut *ctx.exec_ptr };
        exec.yield_reason = reason;
        exec.yields += 1;
        (&raw mut exec.saved_rsp, exec.worker_sched_rsp)
    });
    // SAFETY: Switching back to the owning worker's scheduler stack.
    unsafe { fiber_switch(save_rsp_ptr, sched_rsp) };
}

unsafe extern "C" fn kernel_fuel_yield_hook(_ctx: *mut VmCtx) {
    current_fiber_yield(YieldReason::Preempt);
}

extern "C" fn fiber_entry(arg: *mut u8) -> ! {
    // SAFETY: `arg` points to the active `DomainExec` owned exclusively while running.
    let exec = unsafe { &mut *arg.cast::<DomainExec>() };
    let export = exec.entry_export.clone();
    let args = exec.args.clone();
    let res = match exec.instance.call(&export, &args) {
        Ok(vals) => Ok(vals),
        Err(LinkError::Trap(t)) => Err(t),
        Err(other) => Err(Trap::HostError(other.to_string())),
    };
    exec.outcome = Some(res);
    exec.yield_reason = YieldReason::Finished;
    // SAFETY: Switch back to the scheduler worker for teardown; never resumed.
    unsafe { fiber_switch(&raw mut exec.saved_rsp, exec.worker_sched_rsp) };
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
        let logs = Arc::new(Mutex::new(Vec::new()));

        let mut imports = spec.extra_imports;
        register_kernel_abi(&mut imports, Arc::clone(&caps), Arc::clone(&logs));

        let mut instance = Instance::instantiate(spec.module, &imports, spec.config)?;
        let stack = FiberStack::new(spec.stack_bytes).map_err(LinkError::Memory)?;
        let (guard_start, guard_end) = stack.guard_range();
        instance.set_stack_guard(guard_start, guard_end, stack.host_stack_limit());
        instance.set_fuel_yield_hook(Some(kernel_fuel_yield_hook), std::ptr::null_mut());

        let mut exec = Box::new(DomainExec {
            entry_export: spec.entry_export,
            args: spec.args,
            instance,
            stack,
            saved_rsp: 0,
            worker_sched_rsp: 0,
            yield_reason: YieldReason::None,
            yields: 0,
            outcome: None,
            caps,
            logs,
        });
        let exec_raw: *mut DomainExec = &raw mut *exec;
        exec.saved_rsp = exec.stack.init_frame(fiber_entry, exec_raw.cast::<u8>());

        let completion = Arc::new((Mutex::new(None), Condvar::new()));
        let slot = Arc::new(DomainSlot {
            id,
            home_worker,
            state: Mutex::new(SchedState::Runnable),
            exec: Mutex::new(Some(exec)),
            completion: Arc::clone(&completion),
        });

        self.shared.enqueue(slot);
        Ok(DomainHandle { id, completion })
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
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
        let Some(slot) = shared.pop_or_steal(worker_id) else {
            if shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let guard = shared.wake_lock.lock().unwrap();
            if shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            if !shared.has_any_runnable() {
                let _guard = shared.wake_cv.wait(guard).unwrap();
            }
            continue;
        };

        run_domain_slice(&shared, slot);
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

    let mut exec = slot
        .exec
        .lock()
        .unwrap()
        .take()
        .expect("runnable domain holds exec state");
    exec.yield_reason = YieldReason::None;

    let exec_ptr: *mut DomainExec = &raw mut *exec;
    let trap_frame_ptr = exec.instance.trap_frame_ptr();
    let prev_trap = swap_active_trap_frame(trap_frame_ptr);

    ACTIVE_FIBER.with(|cell| {
        *cell.borrow_mut() = Some(ActiveFiberCtx {
            exec_ptr,
            slot: Arc::clone(&slot),
            shared: Arc::clone(shared),
        });
    });

    // SAFETY: `exec` is pinned in its `Box` for the entire slice; switches into the fiber
    // stack and returns when the fiber yields, blocks, or finishes.
    unsafe { fiber_switch(&raw mut exec.worker_sched_rsp, exec.saved_rsp) };

    ACTIVE_FIBER.with(|cell| {
        *cell.borrow_mut() = None;
    });
    swap_active_trap_frame(prev_trap);

    let reason = exec.yield_reason;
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
                        *st = SchedState::Parked;
                        false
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
            // Teardown: close all owned IPC endpoints so peers unblock immediately.
            exec.caps.lock().unwrap().close_all();
            let logs = std::mem::take(&mut *exec.logs.lock().unwrap());
            let result = exec.outcome.take().unwrap_or(Err(Trap::Unreachable));
            let outcome = DomainOutcome {
                result,
                logs,
                yields: exec.yields,
            };
            // Drop `exec` (linear memory + fiber stack) before notifying waiter.
            drop(exec);
            *slot.state.lock().unwrap() = SchedState::Finished;
            let (lock, cv) = &*slot.completion;
            *lock.lock().unwrap() = Some(outcome);
            cv.notify_all();
        }
    }
}

/// Registers the default-deny `"sho"` kernel capability ABI imports.
fn register_kernel_abi(
    imports: &mut Imports,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<Vec<String>>>,
) {
    // sho.log(ptr: i32, len: i32) -> i32  (0 ok, -1 denied, -3 bad memory)
    {
        let caps = Arc::clone(&caps);
        let logs = Arc::clone(&logs);
        imports.add_func(
            "sho",
            "log",
            vec![ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args| {
                if !caps.lock().unwrap().allows_log() {
                    return Ok(vec![Val::I32(-1)]);
                }
                let ptr = args[0].as_i32().unwrap() as u32;
                let len = args[1].as_i32().unwrap() as u32;
                match caller.read_str(ptr, len) {
                    Ok(msg) => {
                        logs.lock().unwrap().push(msg.to_owned());
                        Ok(vec![Val::I32(0)])
                    }
                    Err(_) => Ok(vec![Val::I32(-3)]),
                }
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
            move |caller, args| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let ptr = args[1].as_i32().unwrap() as u32;
                let len = args[2].as_i32().unwrap() as u32;
                let mut payload = {
                    let Some(mem) = caller.memory(0) else {
                        return Ok(vec![Val::I32(-3)]);
                    };
                    let start = ptr as usize;
                    let Some(end) = start.checked_add(len as usize) else {
                        return Ok(vec![Val::I32(-3)]);
                    };
                    let Some(slice) = mem.get(start..end) else {
                        return Ok(vec![Val::I32(-3)]);
                    };
                    slice.to_vec()
                };

                loop {
                    let transport = {
                        let table = caps.lock().unwrap();
                        match table.get(handle, Rights::SEND) {
                            Ok(ep) => ep.transport().clone(),
                            Err(_) => return Ok(vec![Val::I32(-1)]),
                        }
                    };
                    let waiter = prepare_block_waiter();
                    let ChannelTransport::InProcess(ch) = transport;
                    match ch.try_send(payload, waiter) {
                        Ok(()) => {
                            cancel_block_state();
                            return Ok(vec![Val::I32(0)]);
                        }
                        Err((ChannelError::Full, returned)) => {
                            payload = returned;
                            current_fiber_yield(YieldReason::Blocked);
                        }
                        Err((ChannelError::Closed, _)) => {
                            cancel_block_state();
                            return Ok(vec![Val::I32(-2)]);
                        }
                        Err((ChannelError::MessageTooLarge | ChannelError::Empty, _)) => {
                            cancel_block_state();
                            return Ok(vec![Val::I32(-3)]);
                        }
                    }
                }
            },
        );
    }

    // sho.ipc_recv(handle: i32, buf_ptr: i32, buf_cap: i32) -> i32
    // Returns >=0 bytes read, -1 invalid/denied cap, -2 closed, -3 buffer too small/OOB
    {
        let caps = Arc::clone(&caps);
        imports.add_func(
            "sho",
            "ipc_recv",
            vec![ValType::I32, ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let buf_ptr = args[1].as_i32().unwrap() as u32;
                let buf_cap = args[2].as_i32().unwrap() as u32;

                loop {
                    let transport = {
                        let table = caps.lock().unwrap();
                        match table.get(handle, Rights::RECV) {
                            Ok(ep) => ep.transport().clone(),
                            Err(_) => return Ok(vec![Val::I32(-1)]),
                        }
                    };
                    let waiter = prepare_block_waiter();
                    let ChannelTransport::InProcess(ch) = transport;
                    match ch.try_recv(waiter) {
                        Ok(msg) => {
                            cancel_block_state();
                            if msg.len() > buf_cap as usize {
                                return Ok(vec![Val::I32(-3)]);
                            }
                            if caller.write_bytes(buf_ptr, &msg).is_err() {
                                return Ok(vec![Val::I32(-3)]);
                            }
                            return Ok(vec![Val::I32(msg.len() as i32)]);
                        }
                        Err(ChannelError::Empty) => {
                            current_fiber_yield(YieldReason::Blocked);
                        }
                        Err(ChannelError::Closed) => {
                            cancel_block_state();
                            return Ok(vec![Val::I32(-2)]);
                        }
                        Err(_) => {
                            cancel_block_state();
                            return Ok(vec![Val::I32(-3)]);
                        }
                    }
                }
            },
        );
    }

    // sho.ipc_try_recv(handle: i32, buf_ptr: i32, buf_cap: i32) -> i32
    // Returns >=0 bytes read, -1 invalid/denied, -2 closed, -3 bad buf, -4 empty
    {
        imports.add_func(
            "sho",
            "ipc_try_recv",
            vec![ValType::I32, ValType::I32, ValType::I32],
            vec![ValType::I32],
            move |caller, args| {
                let handle = CapHandle::from_raw(args[0].as_i32().unwrap() as u32);
                let buf_ptr = args[1].as_i32().unwrap() as u32;
                let buf_cap = args[2].as_i32().unwrap() as u32;
                let transport = {
                    let table = caps.lock().unwrap();
                    match table.get(handle, Rights::RECV) {
                        Ok(ep) => ep.transport().clone(),
                        Err(_) => return Ok(vec![Val::I32(-1)]),
                    }
                };
                let ChannelTransport::InProcess(ch) = transport;
                match ch.try_recv(None) {
                    Ok(msg) => {
                        if msg.len() > buf_cap as usize {
                            return Ok(vec![Val::I32(-3)]);
                        }
                        if caller.write_bytes(buf_ptr, &msg).is_err() {
                            return Ok(vec![Val::I32(-3)]);
                        }
                        Ok(vec![Val::I32(msg.len() as i32)])
                    }
                    Err(ChannelError::Empty) => Ok(vec![Val::I32(-4)]),
                    Err(ChannelError::Closed) => Ok(vec![Val::I32(-2)]),
                    Err(_) => Ok(vec![Val::I32(-3)]),
                }
            },
        );
    }
}

fn prepare_block_waiter() -> Option<(DomainId, WakeFn)> {
    ACTIVE_FIBER.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        *ctx.slot.state.lock().unwrap() = SchedState::Blocking;
        let slot = Arc::clone(&ctx.slot);
        let shared = Arc::clone(&ctx.shared);
        let dom_id = slot.id;
        let wake: WakeFn = Arc::new(move |_| shared.wake_domain(&slot));
        Some((dom_id, wake))
    })
}

fn cancel_block_state() {
    ACTIVE_FIBER.with(|cell| {
        if let Some(ctx) = cell.borrow().as_ref() {
            *ctx.slot.state.lock().unwrap() = SchedState::Running;
        }
    });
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

        // Receiver module: calls sho.ipc_recv(handle, 0, 16), then loads and returns i32 at mem[0].
        let mut recv_mod = Module::default();
        recv_mod.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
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
}
