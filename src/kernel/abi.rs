use super::sched::{DomainSlot, KernelShared};
use crate::compile::CompiledModule;
use crate::fiber::DEFAULT_FIBER_STACK_BYTES;
use crate::io::FS_STAT_RECORD_BYTES;
use crate::ipc::{CapError, CapTable, DomainId, lock_unpoisoned};
use crate::runtime::{EPOCH_CANCELLED, Imports, InstanceConfig, Val};
use crate::trap::Trap;
use crate::uring::IoUringFd;
use std::fmt;
use std::sync::atomic::Ordering;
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
    GuestCqe::new(user_data, status, positive)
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
            slot.epoch_interrupt
                .fetch_or(EPOCH_CANCELLED, Ordering::SeqCst);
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
