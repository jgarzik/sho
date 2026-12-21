use super::sched::{DomainSlot, KernelShared};
use super::subfiber::RawSubFiberExec;
use crate::compile::CompiledModule;
use crate::fiber::DEFAULT_FIBER_STACK_BYTES;
use crate::io::FS_STAT_RECORD_BYTES;
use crate::ipc::{CapError, CapTable, DomainId, lock_unpoisoned};
use crate::runtime::{Imports, InstanceConfig, Val};
use crate::trap::Trap;
use crate::uring::IoUringFd;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Default maximum byte length of one `OP_LOG` message (64 KiB).
pub const DEFAULT_MAX_LOG_MESSAGE_BYTES: usize = 64 * 1024;

/// Default maximum cumulative retained `OP_LOG` bytes per domain (1 MiB).
pub const DEFAULT_MAX_LOG_TOTAL_BYTES: usize = 1024 * 1024;

/// Default maximum number of retained `OP_LOG` entries per domain (prevents
/// unbounded `Vec<String>` growth via repeated empty/tiny log calls).
pub const DEFAULT_MAX_LOG_ENTRIES: usize = 4_096;

/// Maximum number of `GuestSqe`s accepted in a single `sho.ring_enter` call.
pub const MAX_BATCH_SQES: usize = 256;

/// Maximum number of persistent in-flight `GuestSqe`s retained per domain.
pub const MAX_PENDING_GUEST_SQES: usize = 4_096;

/// Maximum number of unreaped `GuestCqe`s buffered per domain before rejecting
/// new submissions with [`RING_ELIMIT`] (prevents unbounded host RAM growth).
pub const MAX_READY_GUEST_CQES: usize = MAX_PENDING_GUEST_SQES * 2;

/// Maximum cumulative host-heap bytes pinned by in-flight async/blocking I/O
/// buffers for a single domain (8 MiB). Prevents a domain from pinning hundreds
/// of MiB of host heap across pending reads/recvs/writes/sends.
pub const MAX_DOMAIN_INFLIGHT_IO_BYTES: usize = 8 * 1024 * 1024;

/// Maximum concurrently in-flight blocking-pool tasks (`OP_FS_READDIR` /
/// `OP_DNS_RESOLVE`) per domain so one domain cannot saturate shared pools.
pub(super) const MAX_DOMAIN_BLOCKING_OPS: usize = 8;

/// Default maximum number of concurrently loaded dynamic WASM modules per domain.
pub const DEFAULT_MAX_DYNAMIC_MODULES: usize = 256;

/// Default maximum byte length of one dynamically submitted `.wasm` binary (8 MiB).
pub const DEFAULT_MAX_DYNAMIC_MODULE_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum cumulative native W^X code bytes compiled dynamically per domain (16 MiB).
pub const DEFAULT_MAX_DYNAMIC_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum cumulative dynamic instantiation count per domain.
pub const DEFAULT_MAX_DYNAMIC_INSTANCES: usize = 4_096;

/// Default maximum cumulative dynamic instantiation heap footprint (16 MiB) per domain.
pub const DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum concurrent cooperative sub-fibers per domain.
pub const DEFAULT_MAX_SUB_FIBERS: usize = 64;
/// Default stack size per cooperative sub-fiber (256 KiB).
pub const DEFAULT_SUB_FIBER_STACK_BYTES: usize = DEFAULT_FIBER_STACK_BYTES;

// Re-export the single source of truth for `sho.ring_enter` ABI constants & wire structs.
pub use sho_abi::ring::*;

const _: () = {
    assert!(FS_STAT_RECORD_SIZE == FS_STAT_RECORD_BYTES);
};

// Worker `io_uring` CQE user_data tags.
pub(super) const WORKER_WAKE_TAG: u64 = 1;
pub(super) const WORKER_CANCEL_TAG: u64 = 2;
pub(super) const WORKER_IO_TAG_BASE: u64 = 1u64 << 61;
pub(super) const WORKER_TIMER_TAG_BASE: u64 = 1u64 << 62;
pub(super) const WORKER_IO_TAG_MASK: u64 = 3u64 << 61;

/// Maps a positive Linux `errno` to a `GuestCqe`, preserving the exact positive
/// `errno` in `GuestCqe.aux` for lossless Node.js / WASI error translation.
pub(super) fn os_errno_to_cqe(user_data: u64, errno: i32) -> GuestCqe {
    let positive = errno.unsigned_abs();
    let status = match errno {
        libc::ENOENT => RING_ENOENT,
        libc::EPERM | libc::EACCES | libc::EXDEV => RING_EPERM,
        libc::ECANCELED => RING_ECANCELED,
        libc::EINVAL | libc::ENAMETOOLONG => RING_EINVAL,
        libc::EMFILE | libc::ENFILE | libc::ENOMEM | libc::EOVERFLOW => RING_ELIMIT,
        _ => RING_EIO,
    };
    GuestCqe {
        user_data,
        status,
        aux: positive,
    }
}

pub(super) fn cap_err_to_status(err: CapError) -> i32 {
    match err {
        CapError::FdLimitExceeded | CapError::TableFull => RING_ELIMIT,
        CapError::InvalidHandle
        | CapError::StaleHandle
        | CapError::InsufficientRights
        | CapError::WrongResourceType => RING_EPERM,
    }
}

// Host `CompletionRing` `io_uring` CQE user_data tags.
pub(super) const HOST_WAKE_TAG: u64 = 1;
pub(super) const HOST_CANCEL_TAG: u64 = 2;
pub(super) const HOST_TIMER_TAG_BASE: u64 = 1u64 << 62;

// ---------------------------------------------------------------------------
// Domain metadata & handle
// ---------------------------------------------------------------------------

/// Optional live streaming callback for accepted `OP_LOG` messages.
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// Cold-path execution and dynamic-compilation telemetry collected for a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainStats {
    /// Total fuel units consumed across execution, bulk ops, and ring ops.
    pub fuel_consumed: u64,
    /// Number of successful `OP_MODULE_COMPILE` requests.
    pub dynamic_compiles: u64,
    /// Number of successful `OP_MODULE_INSTANTIATE` requests.
    pub dynamic_instantiates: u64,
    /// Number of successful `OP_MODULE_UNLOAD` requests.
    pub dynamic_unloads: u64,
    /// Cumulative input `.wasm` bytes compiled via `OP_MODULE_COMPILE`.
    pub dynamic_wasm_bytes: u64,
    /// Cumulative emitted x86-64 machine-code bytes from `OP_MODULE_COMPILE`.
    pub dynamic_x64_bytes: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_COMPILE`.
    pub dynamic_compile_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_INSTANTIATE`.
    pub dynamic_instantiate_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in `OP_MODULE_UNLOAD`.
    pub dynamic_unload_ns: u64,
    /// Number of dynamic modules promoted via background Cranelift compilation.
    pub dynamic_bg_compiles: u64,
    /// Number of mid-loop On-Stack Replacement (OSR) transitions into Cranelift.
    pub osr_entries: u64,
}

/// Final outcome of a completed or trapped domain.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainOutcome {
    pub result: Result<Vec<Val>, Trap>,
    pub logs: Vec<String>,
    pub yields: u64,
    pub stats: DomainStats,
}

/// Source of a host-provided precompiled AOT module attached to a [`DomainSpec`].
#[derive(Clone)]
pub enum PrecompiledModule {
    /// Already-constructed `Arc<CompiledModule>`.
    Ready(Arc<CompiledModule>),
    /// Lazy constructor invoked only when the guest calls `WASM_CTL_LOAD_PRECOMPILED`
    /// for this bundle ID, avoiding touching unused ELF `.data.rel.ro` pages on cold startup.
    Lazy(fn() -> Arc<CompiledModule>),
}

impl PrecompiledModule {
    #[inline]
    pub(super) fn resolve(&self) -> Arc<CompiledModule> {
        match self {
            Self::Ready(m) => Arc::clone(m),
            Self::Lazy(f) => f(),
        }
    }
}

/// Configuration for spawning a new isolated domain on a [`Kernel`].
pub struct DomainSpec {
    pub module: Arc<CompiledModule>,
    pub entry_export: String,
    pub args: Vec<Val>,
    pub config: InstanceConfig,
    pub extra_imports: Imports,
    /// Library WebAssembly modules instantiated in the same [`Store`] before
    /// `module`, exposing their exports under the given import module name in
    /// declaration order.
    ///
    /// Linked libraries share the domain's fuel budget, cancellation flag, and
    /// fiber stack while retaining independent linear memories unless
    /// explicitly shared. The `"sho"` module name is reserved for the kernel
    /// ABI.
    pub linked_modules: Vec<(String, Arc<CompiledModule>)>,
    /// Host-provided precompiled AOT modules (`(bundle_id, module, metadata)`)
    /// loadable on demand by the guest via `WASM_CTL_LOAD_PRECOMPILED` without
    /// runtime decode, validation, or JIT compilation.
    pub precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>,
    pub caps: CapTable,
    pub stack_bytes: usize,
    /// Maximum byte length accepted for a single `OP_LOG` entry (default: 64 KiB).
    pub max_log_message_bytes: usize,
    /// Maximum cumulative bytes retained across all `OP_LOG` entries (default: 1 MiB).
    pub max_log_total_bytes: usize,
    /// Maximum number of retained `OP_LOG` entries (default: 4,096).
    pub max_log_entries: usize,
    /// Optional live streaming callback invoked for every accepted `OP_LOG`
    /// message (still subject to log byte/entry quotas). When `Some`, messages
    /// are streamed immediately instead of buffered into [`DomainOutcome::logs`].
    pub log_sink: Option<LogSink>,
    /// Maximum concurrently active dynamically compiled modules (default: 256).
    pub max_dynamic_modules: usize,
    /// Maximum byte length of a single dynamic `.wasm` binary (default: 8 MiB).
    pub max_dynamic_module_bytes: usize,
    /// Maximum cumulative native W^X code bytes compiled dynamically (default: 16 MiB).
    pub max_dynamic_code_bytes: usize,
    /// Maximum cumulative dynamic instantiation count per domain (default: 4,096).
    pub max_dynamic_instances: usize,
    /// Maximum cumulative dynamic instantiation heap footprint (default: 16 MiB).
    pub max_dynamic_instance_bytes: usize,
    /// Maximum concurrently live cooperative sub-fibers per domain (default: 64).
    pub max_sub_fibers: usize,
    /// Guarded usable stack size per cooperative sub-fiber (default: 256 KiB).
    pub sub_fiber_stack_bytes: usize,
    /// Optional authenticated code cache used for dynamic Cranelift Tier-2
    /// compilation (`MODULE_COMPILE_OPTIMIZE` and `WASM_CTL_OPTIMIZE_MODULE`).
    pub code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
}

impl DomainSpec {
    pub fn new(module: Arc<CompiledModule>, entry_export: impl Into<String>) -> Self {
        let config = InstanceConfig {
            background_osr: true,
            ..InstanceConfig::default()
        };
        Self {
            module,
            entry_export: entry_export.into(),
            args: Vec::new(),
            config,
            extra_imports: Imports::new(),
            linked_modules: Vec::new(),
            precompiled_modules: Vec::new(),
            caps: CapTable::new(),
            stack_bytes: DEFAULT_FIBER_STACK_BYTES,
            max_log_message_bytes: DEFAULT_MAX_LOG_MESSAGE_BYTES,
            max_log_total_bytes: DEFAULT_MAX_LOG_TOTAL_BYTES,
            max_log_entries: DEFAULT_MAX_LOG_ENTRIES,
            log_sink: None,
            max_dynamic_modules: DEFAULT_MAX_DYNAMIC_MODULES,
            max_dynamic_module_bytes: DEFAULT_MAX_DYNAMIC_MODULE_BYTES,
            max_dynamic_code_bytes: DEFAULT_MAX_DYNAMIC_CODE_BYTES,
            max_dynamic_instances: DEFAULT_MAX_DYNAMIC_INSTANCES,
            max_dynamic_instance_bytes: DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES,
            max_sub_fibers: DEFAULT_MAX_SUB_FIBERS,
            sub_fiber_stack_bytes: DEFAULT_SUB_FIBER_STACK_BYTES,
            code_cache: None,
        }
    }

    /// Configures the maximum number of concurrently live cooperative sub-fibers.
    pub fn with_max_sub_fibers(mut self, limit: usize) -> Self {
        self.max_sub_fibers = limit;
        self
    }

    /// Configures the guarded usable stack size for each cooperative sub-fiber.
    pub fn with_sub_fiber_stack_bytes(mut self, bytes: usize) -> Self {
        self.sub_fiber_stack_bytes = bytes;
        self
    }

    /// Attaches an authenticated [`crate::cache::CodeCache`] used for dynamic
    /// Cranelift Tier-2 compilations inside this domain.
    pub fn with_code_cache(mut self, cache: Arc<dyn crate::cache::CodeCache>) -> Self {
        self.code_cache = Some(cache);
        self
    }

    /// Enables or disables automatic background Cranelift OSR on hot baseline
    /// T1 loops inside this domain (enabled by default).
    pub fn with_background_osr(mut self, enabled: bool) -> Self {
        self.config.background_osr = enabled;
        self
    }

    /// Appends a same-`Store` library module whose exports are exposed to
    /// subsequent linked libraries and the primary module under
    /// `import_module`.
    pub fn with_linked_module(
        mut self,
        import_module: impl Into<String>,
        module: Arc<CompiledModule>,
    ) -> Self {
        self.linked_modules.push((import_module.into(), module));
        self
    }

    /// Registers a precompiled AOT module and its companion metadata blob under
    /// `bundle_id`, making it loadable via `WASM_CTL_LOAD_PRECOMPILED`.
    pub fn with_precompiled_module(
        mut self,
        bundle_id: u32,
        module: Arc<CompiledModule>,
        metadata: &'static [u8],
    ) -> Self {
        self.precompiled_modules
            .push((bundle_id, PrecompiledModule::Ready(module), metadata));
        self
    }

    /// Registers a lazily resolved precompiled AOT module constructor and its
    /// companion metadata blob under `bundle_id`, deferring `CompiledModule`
    /// initialization until the guest explicitly loads `bundle_id`.
    pub fn with_lazy_precompiled_module(
        mut self,
        bundle_id: u32,
        loader: fn() -> Arc<CompiledModule>,
        metadata: &'static [u8],
    ) -> Self {
        self.precompiled_modules
            .push((bundle_id, PrecompiledModule::Lazy(loader), metadata));
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DynamicOptState {
    Unoptimized,
    Optimizing,
    Optimized,
    Ineligible,
}

/// Maximum concurrent background Tier-2 compilations allowed per domain.
pub(super) const MAX_DOMAIN_INFLIGHT_BG_COMPILES: usize = 4;

pub(super) enum BgTierUpOutcome {
    Compiled {
        module: Arc<CompiledModule>,
        elapsed_ns: u64,
        x64_code_bytes: u64,
        mapped_bytes: usize,
    },
    Ineligible,
    Failed,
}

pub(super) struct BgTierUpResult {
    pub(super) mod_id: u32,
    pub(super) outcome: BgTierUpOutcome,
}

#[derive(Default)]
pub(super) struct BgMailboxInner {
    pub(super) ready: VecDeque<BgTierUpResult>,
    pub(super) in_flight: usize,
}

/// Per-domain lock-free-polled completion mailbox for background Cranelift
/// Tier-2 compilation jobs.
pub(super) struct BgTierUpMailbox {
    /// Set to `true` by background worker threads when `ready` is non-empty.
    pub(super) has_ready: AtomicBool,
    /// Set to `true` when the owning domain is cancelled or torn down.
    pub(super) cancelled: AtomicBool,
    pub(super) inner: Mutex<BgMailboxInner>,
}

impl BgTierUpMailbox {
    pub(super) fn new() -> Self {
        Self {
            has_ready: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            inner: Mutex::new(BgMailboxInner::default()),
        }
    }

    #[inline]
    pub(super) fn ready_flag_ptr(&self) -> *const AtomicBool {
        &raw const self.has_ready
    }

    /// Attempts to reserve one per-domain background compile slot.
    pub(super) fn try_reserve_slot(&self) -> bool {
        let mut guard = lock_unpoisoned(&self.inner);
        if guard.in_flight >= MAX_DOMAIN_INFLIGHT_BG_COMPILES {
            return false;
        }
        guard.in_flight += 1;
        true
    }

    /// Publishes a completed background compilation result.
    pub(super) fn push_result(&self, result: BgTierUpResult) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.in_flight = guard.in_flight.saturating_sub(1);
        if !self.cancelled.load(Ordering::Acquire) {
            guard.ready.push_back(result);
            self.has_ready.store(true, Ordering::Release);
        }
    }

    /// Releases a reserved slot without pushing a result (e.g. cancelled before start).
    pub(super) fn cancel_slot(&self) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.in_flight = guard.in_flight.saturating_sub(1);
    }

    /// Drains all currently ready results, resetting `has_ready` atomically
    /// under the lock so concurrent worker completions are never missed.
    pub(super) fn take_ready(&self) -> Vec<BgTierUpResult> {
        let mut guard = lock_unpoisoned(&self.inner);
        let drained: Vec<BgTierUpResult> = guard.ready.drain(..).collect();
        self.has_ready.store(false, Ordering::Release);
        drained
    }
}

pub(super) struct DynamicModuleEntry {
    pub(super) compiled: Arc<CompiledModule>,
    pub(super) allocated_slots: Vec<(u32, u32)>,
    pub(super) instances: Vec<crate::runtime::InstanceId>,
    pub(super) opt_state: DynamicOptState,
    /// Optional cryptographic hash of the original dynamic `.wasm` bytes used
    /// to key Cranelift Tier-2 code-cache lookups on `WASM_CTL_OPTIMIZE_MODULE`.
    pub(super) wasm_hash: Option<[u8; 32]>,
}

/// Minimum mapped W^X page granularity charged per dynamic module compile
/// (matches Linux x86-64 4 KiB page size and prevents VMA exhaustion via tiny
/// or 0-byte-code modules).
pub(super) const DYNAMIC_CODE_PAGE_BYTES: usize = 4096;

/// Per-domain bounded dynamic WASM loader state.
///
/// Tracks active compiled module handles, table slots registered for each
/// module, recycled table slots on unload, cumulative instantiation counts and
/// heap footprints, and cumulative native W^X mapped bytes emitted over the
/// domain's lifetime (physical `CodeArena`s stay pinned until domain teardown
/// so in-flight frames or closures can never UAF).
pub(super) struct DomainDynamicCodeState {
    pub(super) next_id: u32,
    pub(super) next_res_id: u32,
    pub(super) next_fiber_id: u32,
    pub(super) modules: HashMap<u32, DynamicModuleEntry>,
    pub(super) precompiled: HashMap<u32, (PrecompiledModule, &'static [u8])>,
    pub(super) memories: HashMap<u32, crate::runtime::MemoryHandle>,
    pub(super) tables: HashMap<u32, crate::runtime::TableHandle>,
    pub(super) globals: HashMap<u32, crate::runtime::GlobalHandle>,
    pub(super) sub_fibers: HashMap<u32, RawSubFiberExec>,
    pub(super) active_sub_fibers: Vec<u32>,
    pub(super) free_table_slots: Vec<(u32, u32)>,
    pub(super) funcref_slot_cache: HashMap<(u32, u32), u32>,
    pub(super) slot_owner: HashMap<(u32, u32), u32>,
    /// Monotonically incremented whenever table slots are cleared/recycled so
    /// re-entrant unloads during dynamic `start` invalidate any in-flight
    /// taken `funcref_slot_cache` snapshot.
    pub(super) unload_epoch: u64,
    /// Shared cumulative W^X mapped bytes across dynamic compiles, Tier-2
    /// upgrades, and store OSR / auto-upgrade arenas.
    pub(super) total_code_bytes: Arc<AtomicUsize>,
    pub(super) total_instances: usize,
    pub(super) total_instance_bytes: usize,
    pub(super) max_modules: usize,
    pub(super) max_module_bytes: usize,
    pub(super) max_code_bytes: usize,
    pub(super) max_instances: usize,
    pub(super) max_instance_bytes: usize,
    pub(super) max_sub_fibers: usize,
    pub(super) sub_fiber_stack_bytes: usize,
    pub(super) compile_count: u64,
    pub(super) instantiate_count: u64,
    pub(super) unload_count: u64,
    pub(super) total_wasm_bytes: u64,
    pub(super) total_x64_bytes: u64,
    pub(super) compile_ns: u64,
    pub(super) instantiate_ns: u64,
    pub(super) unload_ns: u64,
    pub(super) bg_compiles: u64,
    pub(super) bg_mailbox: Arc<BgTierUpMailbox>,
    pub(super) code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
}

impl Drop for DomainDynamicCodeState {
    fn drop(&mut self) {
        self.bg_mailbox.cancelled.store(true, Ordering::Release);
    }
}

impl DomainDynamicCodeState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        max_modules: usize,
        max_module_bytes: usize,
        max_code_bytes: usize,
        max_instances: usize,
        max_instance_bytes: usize,
        max_sub_fibers: usize,
        sub_fiber_stack_bytes: usize,
        precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>,
        code_cache: Option<Arc<dyn crate::cache::CodeCache>>,
    ) -> Self {
        let mut precompiled = HashMap::with_capacity(precompiled_modules.len());
        for (id, m, meta) in precompiled_modules {
            precompiled.insert(id, (m, meta));
        }
        Self {
            next_id: 1,
            next_res_id: 1,
            next_fiber_id: 1,
            modules: HashMap::new(),
            precompiled,
            memories: HashMap::new(),
            tables: HashMap::new(),
            globals: HashMap::new(),
            sub_fibers: HashMap::new(),
            active_sub_fibers: Vec::new(),
            free_table_slots: Vec::new(),
            funcref_slot_cache: HashMap::new(),
            slot_owner: HashMap::new(),
            unload_epoch: 0,
            total_code_bytes: Arc::new(AtomicUsize::new(0)),
            total_instances: 0,
            total_instance_bytes: 0,
            max_modules,
            max_module_bytes,
            max_code_bytes,
            max_instances,
            max_instance_bytes,
            max_sub_fibers,
            sub_fiber_stack_bytes,
            compile_count: 0,
            instantiate_count: 0,
            unload_count: 0,
            total_wasm_bytes: 0,
            total_x64_bytes: 0,
            compile_ns: 0,
            instantiate_ns: 0,
            unload_ns: 0,
            bg_compiles: 0,
            bg_mailbox: Arc::new(BgTierUpMailbox::new()),
            code_cache,
        }
    }

    pub(super) fn snapshot_stats(&self, fuel_consumed: u64, osr_entries: u64) -> DomainStats {
        DomainStats {
            fuel_consumed,
            dynamic_compiles: self.compile_count,
            dynamic_instantiates: self.instantiate_count,
            dynamic_unloads: self.unload_count,
            dynamic_wasm_bytes: self.total_wasm_bytes,
            dynamic_x64_bytes: self.total_x64_bytes,
            dynamic_compile_ns: self.compile_ns,
            dynamic_instantiate_ns: self.instantiate_ns,
            dynamic_unload_ns: self.unload_ns,
            dynamic_bg_compiles: self.bg_compiles,
            osr_entries,
        }
    }
}

pub(super) struct LogBuffer {
    pub(super) entries: Vec<String>,
    pub(super) entry_count: usize,
    pub(super) total_bytes: usize,
    pub(super) max_message_bytes: usize,
    pub(super) max_total_bytes: usize,
    pub(super) max_entries: usize,
    pub(super) sink: Option<LogSink>,
}

impl LogBuffer {
    pub(super) fn new(
        max_message_bytes: usize,
        max_total_bytes: usize,
        max_entries: usize,
        sink: Option<LogSink>,
    ) -> Self {
        Self {
            entries: Vec::new(),
            entry_count: 0,
            total_bytes: 0,
            max_message_bytes,
            max_total_bytes,
            max_entries,
            sink,
        }
    }
}

pub(super) struct DomainCompletion {
    pub(super) outcome: Option<DomainOutcome>,
    pub(super) ring_waiters: Vec<(DomainId, u64, Arc<IoUringFd>)>,
}

/// Handle returned by [`Kernel::spawn`] to await or cancel a domain.
pub struct DomainHandle {
    pub(super) id: DomainId,
    pub(super) slot: Weak<DomainSlot>,
    pub(super) shared: Weak<KernelShared>,
    pub(super) completion: Arc<(Mutex<DomainCompletion>, Condvar)>,
}

impl fmt::Debug for DomainHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DomainHandle")
            .field("id", &self.id)
            .finish()
    }
}

impl DomainHandle {
    pub const fn id(&self) -> DomainId {
        self.id
    }

    /// Requests asynchronous cancellation of this domain.
    ///
    /// If the domain is still running, queued, or parked on `sho.ring_enter`, it
    /// wakes and terminates cleanly with [`Trap::Cancelled`], closing all owned
    /// IPC endpoints and dropping any pending kernel-owned transfer buffers.
    pub fn cancel(&self) {
        if let (Some(slot), Some(shared)) = (self.slot.upgrade(), self.shared.upgrade()) {
            slot.cancelled.store(true, Ordering::SeqCst);
            shared.wake_domain(&slot);
            // Also wake any worker sleeping in `try_solo_wait_current_worker_io`
            // (where `slot` remains in `SchedState::Running`).
            shared.wake_all_workers();
        }
    }

    /// Blocks the caller until the domain finishes, traps, or is cancelled.
    pub fn join(self) -> DomainOutcome {
        let (lock, cv) = &*self.completion;
        let mut guard = lock_unpoisoned(lock);
        while guard.outcome.is_none() {
            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
        guard.outcome.take().expect("checked present")
    }

    /// Blocks up to `timeout` waiting for the domain to finish.
    ///
    /// Returns `Ok(outcome)` if the domain completes within `timeout`, or
    /// `Err(self)` so the caller can continue waiting or call [`Self::cancel`].
    pub fn join_timeout(self, timeout: Duration) -> Result<DomainOutcome, Self> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Ok(self.join());
        };
        let outcome = {
            let (lock, cv) = &*self.completion;
            let mut guard = lock_unpoisoned(lock);
            loop {
                if let Some(out) = guard.outcome.take() {
                    break Some(out);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break None;
                }
                let (next_guard, res) = cv
                    .wait_timeout(guard, rem)
                    .unwrap_or_else(|p| p.into_inner());
                guard = next_guard;
                if res.timed_out() && guard.outcome.is_none() {
                    break None;
                }
            }
        };
        match outcome {
            Some(out) => Ok(out),
            None => Err(self),
        }
    }
}
