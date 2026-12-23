//! Unified tiering manager (`TierManager`) coordinating baseline-to-Tier-2
//! synchronous optimization, background async compilation, and mid-loop OSR
//! (with chained module auto-upgrade) under one completion mailbox, one
//! compiled-module registry, and one cumulative W^X code-byte budget.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::abi::{EPOCH_TIER_READY, VmCtx};
use super::store::{Instance, Store};
use super::val::{DEFAULT_FUEL_SLICE, InstanceId};
use crate::binary::DecodeConfig;
use crate::cache::CodeCache;
use crate::compile::{CompileConfig, CompileError, CompiledModule, debug_tierup};
use crate::cranelift::{
    OsrEntry, can_compile_with_cranelift, compile_osr_entry, run_on_compiler_stack,
    submit_bg_compile_prioritized,
};
use crate::memory::CodeArena;
use crate::validate::ValidatedModule;

/// Minimum mapped W^X page granularity charged per compiled arena
/// (matches Linux x86-64 4 KiB page size and prevents VMA exhaustion via tiny
/// or 0-byte-code modules).
pub(crate) const CODE_PAGE_BYTES: usize = 4096;

/// Maximum concurrent background Tier-2 / OSR jobs per [`Store`].
pub(super) const MAX_INFLIGHT_BG_JOBS: usize = 8;

/// Default cumulative W^X code-byte limit for standalone [`Store`] OSR /
/// tier-up allocations (overridden by `Kernel::spawn` via
/// [`Store::configure_tiering`]).
pub(super) const DEFAULT_MAX_TIER_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Returns the mapped W^X page bytes occupied by `arena`, clamped to at least
/// one 4 KiB page.
#[inline]
pub(crate) fn mapped_code_bytes(arena: &CodeArena) -> usize {
    arena
        .end()
        .saturating_sub(arena.base() as usize)
        .max(CODE_PAGE_BYTES)
}

pub(super) enum OsrSiteState {
    Compiling,
    Ready(Arc<OsrEntry>),
    Ineligible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TierOptState {
    Unoptimized,
    /// Explicit module-level async Tier-2 compile is in flight.
    Optimizing,
    /// OSR-triggered compile is in flight and may abort before upgrading the module.
    OsrOptimizing,
    Optimized,
    Ineligible,
}

impl TierOptState {
    #[inline]
    const fn is_in_flight(self) -> bool {
        matches!(self, Self::Optimizing | Self::OsrOptimizing)
    }
}

/// Cumulative Tier-2 and OSR telemetry owned by [`TierManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TierStats {
    pub(crate) osr_entries: u64,
    pub(crate) bg_compiles: u64,
    pub(crate) tier2_x64_bytes: u64,
    pub(crate) tier2_compile_ns: u64,
}

/// Outcome of a synchronous `WASM_CTL_OPTIMIZE_MODULE` request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TierSyncOutcome {
    NotFound,
    Ineligible,
    Optimized,
    QuotaExceeded,
    Invalid,
}

/// Outcome of an asynchronous `WASM_CTL_OPTIMIZE_MODULE_ASYNC` request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TierAsyncOutcome {
    NotFound,
    Ineligible,
    Optimized,
    QueuedOrOptimizing,
    Busy,
    QuotaExceeded,
}

pub(crate) struct TierCompilePlan {
    mod_id: u32,
    validated: ValidatedModule,
    compile_cfg: CompileConfig,
    code_cache: Option<Arc<dyn CodeCache>>,
    wasm_hash: Option<[u8; 32]>,
    pub(crate) fuel_units: u64,
}

pub(crate) enum TierPrepare {
    NotFound,
    Ineligible,
    AlreadyOptimized,
    AlreadyOptimizing,
    Busy,
    QuotaExceeded,
    Ready(Box<TierCompilePlan>),
}

pub(super) struct TierModuleRecord {
    pub(super) compiled: Arc<CompiledModule>,
    pub(super) instances: Vec<InstanceId>,
    pub(super) opt_state: TierOptState,
    pub(super) wasm_hash: Option<[u8; 32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TierTarget {
    /// Dynamic module registered in `TierManager::modules` (upgrades all live
    /// instances and updates `record.compiled` + `record.opt_state`).
    Module(u32),
    /// Standalone / primary / linked instance not owned by a dynamic `mod_id`.
    Instance(usize),
}

pub(super) struct TierCompiledArtifact {
    pub(super) module: Arc<CompiledModule>,
    pub(super) elapsed_ns: u64,
    pub(super) x64_code_bytes: u64,
    pub(super) mapped_bytes: usize,
}

pub(super) enum TierCompileOutcome {
    Compiled(TierCompiledArtifact),
    Ineligible,
    Failed,
}

pub(super) enum TierJobResult {
    OsrEntry {
        inst_idx: usize,
        func_idx: u32,
        loop_pc: u32,
        entry: Option<Arc<OsrEntry>>,
        elapsed_ns: u64,
        mapped_bytes: usize,
        finished_job: bool,
        /// When OSR entry fails before a chained module upgrade runs for a
        /// dynamic `mod_id`, rolls `mod_id` back from `Optimizing` -> `Unoptimized`.
        aborted_mod_id: Option<u32>,
    },
    ModuleCompiled {
        target: TierTarget,
        /// Originating instance when chained from OSR so `inst.osr_in_flight`
        /// is always cleared upon delivery.
        origin_inst: Option<usize>,
        /// Whether this module compile came from an explicit async optimize
        /// request (counted in `stats.bg_compiles`) vs OSR auto-upgrade.
        count_bg_stat: bool,
        outcome: TierCompileOutcome,
    },
}

#[derive(Default)]
struct TierMailboxInner {
    ready: VecDeque<TierJobResult>,
    in_flight: usize,
}

pub(super) struct TierMailbox {
    has_ready: AtomicBool,
    cancelled: AtomicBool,
    epoch_interrupt: Arc<AtomicU64>,
    inner: Mutex<TierMailboxInner>,
}

impl TierMailbox {
    pub(super) fn new(epoch_interrupt: Arc<AtomicU64>) -> Self {
        Self {
            has_ready: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            epoch_interrupt,
            inner: Mutex::new(TierMailboxInner::default()),
        }
    }

    #[inline]
    pub(super) fn has_ready(&self) -> bool {
        self.has_ready.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(super) fn try_reserve_slot(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.in_flight >= MAX_INFLIGHT_BG_JOBS {
            return false;
        }
        g.in_flight += 1;
        true
    }

    pub(super) fn push_result(&self, res: TierJobResult, release_slot: bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if release_slot {
            g.in_flight = g.in_flight.saturating_sub(1);
        }
        if !self.cancelled.load(Ordering::Acquire) {
            g.ready.push_back(res);
            self.has_ready.store(true, Ordering::Release);
            self.epoch_interrupt
                .fetch_or(EPOCH_TIER_READY, Ordering::Release);
        }
    }

    pub(super) fn cancel_slot(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.in_flight = g.in_flight.saturating_sub(1);
    }

    pub(super) fn take_ready(&self) -> Vec<TierJobResult> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let drained: Vec<TierJobResult> = g.ready.drain(..).collect();
        self.has_ready.store(false, Ordering::Release);
        drained
    }
}

/// Store-owned tiering coordinator unifying OSR, sync Tier-2, and async Tier-2.
pub(super) struct TierManager {
    pub(super) osr_enabled: bool,
    pub(super) osr_fuel_threshold: u64,
    pub(super) mailbox: Arc<TierMailbox>,
    pub(super) osr_state_buf: Vec<u64>,
    pub(super) osr_code_arenas: Vec<Arc<OsrEntry>>,
    pub(super) modules: HashMap<u32, TierModuleRecord>,
    pub(super) used_code_bytes: usize,
    pub(super) max_code_bytes: usize,
    pub(super) max_module_bytes: usize,
    pub(super) code_cache: Option<Arc<dyn CodeCache>>,
    pub(super) stats: TierStats,
}

impl TierManager {
    pub(super) fn new(
        osr_enabled: bool,
        osr_fuel_threshold: u64,
        epoch_interrupt: Arc<AtomicU64>,
    ) -> Self {
        Self {
            osr_enabled,
            osr_fuel_threshold: osr_fuel_threshold.max(1),
            mailbox: Arc::new(TierMailbox::new(epoch_interrupt)),
            osr_state_buf: Vec::new(),
            osr_code_arenas: Vec::new(),
            modules: HashMap::new(),
            used_code_bytes: 0,
            max_code_bytes: DEFAULT_MAX_TIER_CODE_BYTES,
            max_module_bytes: DecodeConfig::default().max_module_bytes,
            code_cache: None,
            stats: TierStats::default(),
        }
    }

    #[inline]
    pub(super) fn cancel(&self) {
        self.mailbox.cancel();
    }

    #[inline]
    pub(super) fn remaining_code_bytes(&self) -> usize {
        self.max_code_bytes.saturating_sub(self.used_code_bytes)
    }

    #[inline]
    pub(super) fn can_fit_code_bytes(&self, bytes: usize) -> bool {
        self.used_code_bytes
            .checked_add(bytes)
            .is_some_and(|n| n <= self.max_code_bytes)
    }

    #[inline]
    pub(super) fn try_reserve_code_bytes(&mut self, bytes: usize) -> bool {
        let Some(next) = self.used_code_bytes.checked_add(bytes) else {
            return false;
        };
        if next > self.max_code_bytes {
            return false;
        }
        self.used_code_bytes = next;
        true
    }
}

/// Shared Cranelift Tier-2 compilation helper used by sync optimize, async
/// background optimize, and OSR chained module auto-upgrade.
fn compile_tier2_timed(
    validated: ValidatedModule,
    compile_cfg: CompileConfig,
    code_cache: Option<&dyn CodeCache>,
    wasm_hash: Option<[u8; 32]>,
) -> Result<Option<TierCompiledArtifact>, CompileError> {
    let t0 = Instant::now();
    let Some(module) = CompiledModule::compile_cranelift_only_with_cache(
        validated,
        compile_cfg,
        code_cache,
        wasm_hash,
    )?
    else {
        return Ok(None);
    };
    let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let x64_code_bytes = module.code_len() as u64;
    let mapped_bytes = mapped_code_bytes(module.arena());
    Ok(Some(TierCompiledArtifact {
        module,
        elapsed_ns,
        x64_code_bytes,
        mapped_bytes,
    }))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TierInstallResult {
    Installed,
    AlreadyOptimized,
    NotFound,
    QuotaExceeded,
    UpgradeFailed,
}

impl Store {
    /// Returns a cloned handle to this store's atomic epoch-interrupt word.
    pub(crate) fn epoch_interrupt_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.epoch_interrupt)
    }

    /// Configures cumulative code-byte quota, module decode cap, and optional
    /// persistent code cache for this store's [`TierManager`].
    pub(crate) fn configure_tiering(
        &mut self,
        max_module_bytes: usize,
        max_code_bytes: usize,
        code_cache: Option<Arc<dyn CodeCache>>,
    ) {
        self.tier.max_module_bytes = max_module_bytes;
        self.tier.max_code_bytes = max_code_bytes;
        self.tier.code_cache = code_cache;
    }

    /// Returns cumulative Tier-2 and OSR statistics for this store.
    #[inline]
    pub(crate) fn tier_stats(&self) -> TierStats {
        self.tier.stats
    }

    /// Returns remaining W^X code bytes available under the store's tiering budget.
    #[inline]
    pub(crate) fn tier_remaining_code_bytes(&self) -> usize {
        self.tier.remaining_code_bytes()
    }

    /// Reserves `bytes` against the store's cumulative W^X code budget.
    #[inline]
    pub(crate) fn tier_try_reserve_code_bytes(&mut self, bytes: usize) -> bool {
        self.tier.try_reserve_code_bytes(bytes)
    }

    /// Returns the store's configured code cache, if any.
    #[inline]
    pub(crate) fn tier_code_cache(&self) -> Option<Arc<dyn CodeCache>> {
        self.tier.code_cache.clone()
    }

    /// Registers a dynamically compiled or precompiled module under `mod_id`.
    pub(crate) fn tier_register_module(
        &mut self,
        mod_id: u32,
        compiled: Arc<CompiledModule>,
        wasm_hash: Option<[u8; 32]>,
        precompiled: bool,
    ) {
        let opt_state = if precompiled || !compiled.fuel_in_r13() {
            TierOptState::Optimized
        } else {
            TierOptState::Unoptimized
        };
        self.tier.modules.insert(
            mod_id,
            TierModuleRecord {
                compiled,
                instances: Vec::new(),
                opt_state,
                wasm_hash,
            },
        );
    }

    /// Returns the latest compiled artifact (baseline T1 or upgraded Tier-2)
    /// for registered dynamic module `mod_id`.
    #[inline]
    pub(crate) fn tier_module_compiled(&self, mod_id: u32) -> Option<Arc<CompiledModule>> {
        self.tier
            .modules
            .get(&mod_id)
            .map(|r| Arc::clone(&r.compiled))
    }

    /// Attaches a newly instantiated `inst_id` to dynamic module `mod_id`.
    /// If `mod_id` completed Tier-2 promotion while `start()` was running,
    /// immediately upgrades `inst_id` in place so no sibling lags on T1.
    pub(crate) fn tier_attach_instance(&mut self, mod_id: u32, inst_id: InstanceId) {
        if inst_id.store_id != self.id {
            return;
        }
        let idx = inst_id.id as usize;
        if let Some(st) = self.instances.get_mut(idx) {
            st.tier_module_id = Some(mod_id);
        }
        let upgrade_mod = if let Some(rec) = self.tier.modules.get_mut(&mod_id) {
            rec.instances.push(inst_id);
            let needs_upgrade = rec.opt_state == TierOptState::Optimized
                && self
                    .instances
                    .get(idx)
                    .is_some_and(|st| st.compiled.fuel_in_r13());
            needs_upgrade.then(|| Arc::clone(&rec.compiled))
        } else {
            None
        };
        if let Some(opt_mod) = upgrade_mod {
            let _ = self.upgrade_instance_code(inst_id, opt_mod);
        }
    }

    /// Unregisters dynamic module `mod_id` from future tier-up upgrades.
    pub(crate) fn tier_unregister_module(&mut self, mod_id: u32) {
        self.tier.modules.remove(&mod_id);
    }

    /// Fast lock-free safepoint check draining any completed OSR entries and
    /// background Tier-2 module compilations.
    #[inline]
    pub(crate) fn drain_tier_mailbox(&mut self) {
        if !self.tier.mailbox.has_ready() {
            return;
        }
        self.drain_tier_mailbox_slow();
    }

    #[cold]
    fn drain_tier_mailbox_slow(&mut self) {
        let items = self.tier.mailbox.take_ready();
        for item in items {
            match item {
                TierJobResult::OsrEntry {
                    inst_idx,
                    func_idx,
                    loop_pc,
                    entry,
                    elapsed_ns,
                    mapped_bytes,
                    finished_job,
                    aborted_mod_id,
                } => {
                    if finished_job {
                        if let Some(mod_id) = aborted_mod_id
                            && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                            && rec.opt_state == TierOptState::OsrOptimizing
                        {
                            rec.opt_state = TierOptState::Unoptimized;
                        }
                        if inst_idx < self.instances.len() {
                            self.instances[inst_idx].osr_in_flight = false;
                            if entry.is_none() && self.instances[inst_idx].compiled.fuel_in_r13() {
                                self.instances[inst_idx].osr_module_upgrade_requested = false;
                            }
                        }
                    }
                    if inst_idx >= self.instances.len() {
                        continue;
                    }
                    let Some(osr_entry) = entry else {
                        self.instances[inst_idx]
                            .osr_sites_state
                            .insert((func_idx, loop_pc), OsrSiteState::Ineligible);
                        continue;
                    };
                    if !self.tier.try_reserve_code_bytes(mapped_bytes) {
                        self.instances[inst_idx]
                            .osr_sites_state
                            .insert((func_idx, loop_pc), OsrSiteState::Ineligible);
                        continue;
                    }
                    self.register_osr_entry(&osr_entry);
                    if debug_tierup() {
                        eprintln!(
                            "shoken[tierup]: installed OSR entry inst={inst_idx} fn={func_idx} loop_pc={loop_pc} x64={}B time={:.2}ms",
                            osr_entry.code_len(),
                            elapsed_ns as f64 / 1e6
                        );
                    }
                    self.instances[inst_idx]
                        .osr_sites_state
                        .insert((func_idx, loop_pc), OsrSiteState::Ready(osr_entry));
                }
                TierJobResult::ModuleCompiled {
                    target,
                    origin_inst,
                    count_bg_stat,
                    outcome,
                } => {
                    if let Some(inst_idx) = origin_inst
                        && inst_idx < self.instances.len()
                    {
                        self.instances[inst_idx].osr_in_flight = false;
                    }
                    match outcome {
                        TierCompileOutcome::Compiled(artifact) => {
                            let _ =
                                self.install_tier2_artifact(target, artifact, true, count_bg_stat);
                        }
                        TierCompileOutcome::Ineligible => {
                            if let TierTarget::Module(mod_id) = target
                                && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                                && rec.opt_state.is_in_flight()
                            {
                                rec.opt_state = TierOptState::Ineligible;
                            }
                        }
                        TierCompileOutcome::Failed => {
                            if let TierTarget::Module(mod_id) = target
                                && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                                && rec.opt_state.is_in_flight()
                            {
                                rec.opt_state = TierOptState::Unoptimized;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Single shared installation pipeline for Tier-2 compiled modules (used by
    /// sync optimize, async background optimize, and OSR chained auto-upgrade).
    fn install_tier2_artifact(
        &mut self,
        target: TierTarget,
        artifact: TierCompiledArtifact,
        is_bg: bool,
        count_bg_stat: bool,
    ) -> TierInstallResult {
        let instances: Vec<InstanceId> = match target {
            TierTarget::Module(mod_id) => {
                let Some(rec) = self.tier.modules.get(&mod_id) else {
                    return TierInstallResult::NotFound;
                };
                if rec.opt_state == TierOptState::Optimized {
                    return TierInstallResult::AlreadyOptimized;
                }
                if is_bg && !rec.opt_state.is_in_flight() {
                    return TierInstallResult::NotFound;
                }
                if !self.tier.can_fit_code_bytes(artifact.mapped_bytes) {
                    if is_bg
                        && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                        && rec.opt_state.is_in_flight()
                    {
                        rec.opt_state = TierOptState::Unoptimized;
                    }
                    return TierInstallResult::QuotaExceeded;
                }
                rec.instances.clone()
            }
            TierTarget::Instance(inst_idx) => {
                let Some(st) = self.instances.get(inst_idx) else {
                    return TierInstallResult::NotFound;
                };
                if !st.compiled.fuel_in_r13() {
                    return TierInstallResult::AlreadyOptimized;
                }
                if !self.tier.can_fit_code_bytes(artifact.mapped_bytes) {
                    return TierInstallResult::QuotaExceeded;
                }
                vec![InstanceId {
                    store_id: self.id,
                    id: inst_idx as u32,
                }]
            }
        };

        for inst_id in instances {
            if self
                .upgrade_instance_code(inst_id, Arc::clone(&artifact.module))
                .is_err()
            {
                if is_bg
                    && let TierTarget::Module(mod_id) = target
                    && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                    && rec.opt_state.is_in_flight()
                {
                    rec.opt_state = TierOptState::Unoptimized;
                }
                return TierInstallResult::UpgradeFailed;
            }
        }

        if !self.tier.try_reserve_code_bytes(artifact.mapped_bytes) {
            if is_bg
                && let TierTarget::Module(mod_id) = target
                && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                && rec.opt_state.is_in_flight()
            {
                rec.opt_state = TierOptState::Unoptimized;
            }
            return TierInstallResult::QuotaExceeded;
        }

        match target {
            TierTarget::Module(mod_id) => {
                if let Some(rec) = self.tier.modules.get_mut(&mod_id) {
                    rec.compiled = artifact.module;
                    rec.opt_state = TierOptState::Optimized;
                }
                self.tier.stats.tier2_x64_bytes = self
                    .tier
                    .stats
                    .tier2_x64_bytes
                    .saturating_add(artifact.x64_code_bytes);
                self.tier.stats.tier2_compile_ns = self
                    .tier
                    .stats
                    .tier2_compile_ns
                    .saturating_add(artifact.elapsed_ns);
                if count_bg_stat {
                    self.tier.stats.bg_compiles = self.tier.stats.bg_compiles.saturating_add(1);
                }
                if debug_tierup() {
                    let kind = if is_bg { "bg" } else { "sync" };
                    eprintln!(
                        "shoken[tierup]: installed {kind} Tier-2 mod_id={mod_id} x64={}B time={:.2}ms",
                        artifact.x64_code_bytes,
                        artifact.elapsed_ns as f64 / 1e6
                    );
                }
            }
            TierTarget::Instance(inst_idx) => {
                if debug_tierup() {
                    eprintln!(
                        "shoken[tierup]: auto-upgraded hot T1 module inst={inst_idx} x64={}B time={:.2}ms",
                        artifact.x64_code_bytes,
                        artifact.elapsed_ns as f64 / 1e6
                    );
                }
            }
        }
        TierInstallResult::Installed
    }

    /// Shared preflight for sync and async `WASM_CTL_OPTIMIZE_MODULE*` requests.
    /// Drains any completed jobs, validates eligibility/quota, and computes fuel.
    pub(crate) fn prepare_module_tier2(&mut self, mod_id: u32, sync: bool) -> TierPrepare {
        self.drain_tier_mailbox();

        let (compiled, wasm_hash) = {
            let Some(rec) = self.tier.modules.get(&mod_id) else {
                return TierPrepare::NotFound;
            };
            match rec.opt_state {
                TierOptState::Optimized => return TierPrepare::AlreadyOptimized,
                TierOptState::Ineligible => return TierPrepare::Ineligible,
                TierOptState::Optimizing if !sync => return TierPrepare::AlreadyOptimizing,
                TierOptState::OsrOptimizing if !sync => return TierPrepare::Busy,
                TierOptState::Unoptimized
                | TierOptState::Optimizing
                | TierOptState::OsrOptimizing => (Arc::clone(&rec.compiled), rec.wasm_hash),
            }
        };

        let remaining_code_bytes = self.tier.remaining_code_bytes();
        if remaining_code_bytes == 0 {
            return TierPrepare::QuotaExceeded;
        }
        let Some(validated_ref) = compiled.validated() else {
            return TierPrepare::Ineligible;
        };
        if !can_compile_with_cranelift(validated_ref) {
            if let Some(rec) = self.tier.modules.get_mut(&mod_id)
                && rec.opt_state == TierOptState::Unoptimized
            {
                rec.opt_state = TierOptState::Ineligible;
            }
            return TierPrepare::Ineligible;
        }
        let fuel_units = (validated_ref.module().codes.len() as u64)
            .max(1)
            .saturating_mul(8);
        let use_epoch_preemption =
            self.store_rt.fuel_budget == u64::MAX && self.store_rt.fuel_slice == DEFAULT_FUEL_SLICE;
        let compile_cfg = CompileConfig {
            decode: DecodeConfig {
                max_module_bytes: self.tier.max_module_bytes,
                ..DecodeConfig::default()
            },
            max_code_bytes: remaining_code_bytes,
            epoch_preemption: use_epoch_preemption,
            ..CompileConfig::default()
        };
        TierPrepare::Ready(Box::new(TierCompilePlan {
            mod_id,
            validated: validated_ref.clone(),
            compile_cfg,
            code_cache: self.tier.code_cache.clone(),
            wasm_hash,
            fuel_units,
        }))
    }

    /// Executes a prepared synchronous Tier-2 module upgrade on the high-priority
    /// compiler stack and installs it across all live instances of `plan.mod_id`.
    pub(crate) fn tier_optimize_module_sync_with_plan(
        &mut self,
        plan: TierCompilePlan,
    ) -> TierSyncOutcome {
        let TierCompilePlan {
            mod_id,
            validated,
            compile_cfg,
            code_cache,
            wasm_hash,
            ..
        } = plan;
        let compile_res = run_on_compiler_stack(move || {
            compile_tier2_timed(validated, compile_cfg, code_cache.as_deref(), wasm_hash)
        });
        let artifact = match compile_res {
            Ok(Some(a)) => a,
            Ok(None) => {
                if let Some(rec) = self.tier.modules.get_mut(&mod_id) {
                    rec.opt_state = TierOptState::Ineligible;
                }
                return TierSyncOutcome::Ineligible;
            }
            Err(CompileError::LimitExceeded(_)) => return TierSyncOutcome::QuotaExceeded,
            Err(_) => return TierSyncOutcome::Invalid,
        };
        match self.install_tier2_artifact(TierTarget::Module(mod_id), artifact, false, false) {
            TierInstallResult::Installed | TierInstallResult::AlreadyOptimized => {
                TierSyncOutcome::Optimized
            }
            TierInstallResult::NotFound => TierSyncOutcome::NotFound,
            TierInstallResult::QuotaExceeded => TierSyncOutcome::QuotaExceeded,
            TierInstallResult::UpgradeFailed => TierSyncOutcome::Invalid,
        }
    }

    /// Enqueues a prepared background Tier-2 module upgrade on the low-priority
    /// compiler pool; results are installed at the next safepoint drain.
    pub(crate) fn tier_optimize_module_async_with_plan(
        &mut self,
        plan: TierCompilePlan,
    ) -> TierAsyncOutcome {
        let TierCompilePlan {
            mod_id,
            validated,
            compile_cfg,
            code_cache,
            wasm_hash,
            ..
        } = plan;
        let mailbox = Arc::clone(&self.tier.mailbox);
        if !mailbox.try_reserve_slot() {
            return TierAsyncOutcome::Busy;
        }
        match self.tier.modules.get_mut(&mod_id) {
            None => {
                mailbox.cancel_slot();
                return TierAsyncOutcome::NotFound;
            }
            Some(rec) => match rec.opt_state {
                TierOptState::Optimized => {
                    mailbox.cancel_slot();
                    return TierAsyncOutcome::Optimized;
                }
                TierOptState::Optimizing => {
                    mailbox.cancel_slot();
                    return TierAsyncOutcome::QueuedOrOptimizing;
                }
                TierOptState::OsrOptimizing => {
                    mailbox.cancel_slot();
                    return TierAsyncOutcome::Busy;
                }
                TierOptState::Ineligible => {
                    mailbox.cancel_slot();
                    return TierAsyncOutcome::Ineligible;
                }
                TierOptState::Unoptimized => {
                    rec.opt_state = TierOptState::Optimizing;
                }
            },
        }

        let cost_instrs: usize = validated.module().codes.iter().map(|b| b.body.len()).sum();
        let worker_mailbox = Arc::clone(&mailbox);
        let submitted = submit_bg_compile_prioritized(cost_instrs, move || {
            if worker_mailbox.is_cancelled() {
                worker_mailbox.cancel_slot();
                return;
            }
            let compile_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_tier2_timed(validated, compile_cfg, code_cache.as_deref(), wasm_hash)
            }));
            let outcome = match compile_res {
                Ok(Ok(Some(artifact))) => TierCompileOutcome::Compiled(artifact),
                Ok(Ok(None)) => TierCompileOutcome::Ineligible,
                Ok(Err(_)) | Err(_) => TierCompileOutcome::Failed,
            };
            worker_mailbox.push_result(
                TierJobResult::ModuleCompiled {
                    target: TierTarget::Module(mod_id),
                    origin_inst: None,
                    count_bg_stat: true,
                    outcome,
                },
                true,
            );
        });

        if !submitted {
            mailbox.cancel_slot();
            if let Some(rec) = self.tier.modules.get_mut(&mod_id)
                && rec.opt_state == TierOptState::Optimizing
            {
                rec.opt_state = TierOptState::Unoptimized;
            }
            return TierAsyncOutcome::Busy;
        }

        if debug_tierup() {
            eprintln!("shoken[tierup]: queued bg Tier-2 mod_id={mod_id}");
        }
        TierAsyncOutcome::QueuedOrOptimizing
    }

    /// Evaluates hot-loop OSR state at a T1 loop fuel refill.
    ///
    /// - If a compiled [`OsrEntry`] for `(inst_idx, func_idx, loop_pc)` is ready,
    ///   snapshots the T1 frame's locals and operand stack into `tier.osr_state_buf`
    ///   and returns `Some((bridge_fn, state_ptr))` for immediate transition.
    /// - Otherwise, accumulates fuel toward `osr_fuel_threshold` and enqueues a
    ///   targeted background OSR compile (plus optional chained module upgrade)
    ///   once reached.
    ///
    /// # Safety
    /// `frame_rbp` must be the active T1 frame pointer for `inst_idx` at `site_id`,
    /// with `live_r14` and `live_r15` holding any pinned locals.
    pub(super) unsafe fn prepare_osr_transition(
        &mut self,
        inst_idx: usize,
        site_id: u32,
        frame_rbp: u64,
        live_r14: u64,
        live_r15: u64,
        fuel_grant: u64,
    ) -> Option<(
        unsafe extern "C" fn(*mut VmCtx, *const u64) -> u64,
        *const u64,
    )> {
        self.drain_tier_mailbox();
        if !self.tier.osr_enabled {
            return None;
        }

        let inst = self.instances.get_mut(inst_idx)?;
        let site = *inst
            .t1_osr_module
            .as_ref()?
            .osr_sites()
            .get(site_id as usize)?;
        let key = (site.func_idx, site.loop_pc);

        if let Some(state) = inst.osr_sites_state.get(&key) {
            return match state {
                OsrSiteState::Ready(entry) => {
                    let bridge_fn = entry.bridge_fn();
                    let num_locals = site.num_locals as usize;
                    let stack_height = site.stack_height as usize;
                    let total_slots = num_locals + stack_height;
                    self.tier.osr_state_buf.clear();
                    self.tier.osr_state_buf.reserve(total_slots);
                    for i in 0..num_locals {
                        let val = if (i as u32) == site.pinned_r14 {
                            live_r14
                        } else if (i as u32) == site.pinned_r15 {
                            live_r15
                        } else {
                            let off = site.local_base_off - (i as i32) * 8;
                            // SAFETY: T1 prologue allocated 8-byte slot at `rbp + off`.
                            unsafe {
                                *(frame_rbp.wrapping_add_signed(i64::from(off)) as *const u64)
                            }
                        };
                        self.tier.osr_state_buf.push(val);
                    }
                    for s in 0..stack_height {
                        let off = site.local_base_off - ((num_locals + s) as i32) * 8;
                        // SAFETY: `flush_all()` spilled stack slot `s` to `rbp + off`.
                        let val = unsafe {
                            *(frame_rbp.wrapping_add_signed(i64::from(off)) as *const u64)
                        };
                        self.tier.osr_state_buf.push(val);
                    }
                    self.tier.stats.osr_entries = self.tier.stats.osr_entries.saturating_add(1);
                    if debug_tierup() {
                        eprintln!(
                            "shoken[tierup]: OSR enter inst={inst_idx} fn={} loop_pc={} locals={num_locals} stack={stack_height}",
                            site.func_idx, site.loop_pc
                        );
                    }
                    debug_assert_ne!(self.tier.osr_state_buf.as_ptr() as usize, 0);
                    Some((bridge_fn, self.tier.osr_state_buf.as_ptr()))
                }
                OsrSiteState::Compiling | OsrSiteState::Ineligible => None,
            };
        }

        inst.t1_loop_fuel = inst.t1_loop_fuel.saturating_add(fuel_grant);
        if inst.t1_loop_fuel < self.tier.osr_fuel_threshold || inst.osr_in_flight {
            return None;
        }
        let rem_bytes = self.tier.remaining_code_bytes();
        if rem_bytes < CODE_PAGE_BYTES {
            inst.osr_sites_state.insert(key, OsrSiteState::Ineligible);
            return None;
        }
        let Some(validated) = inst
            .t1_osr_module
            .as_ref()
            .and_then(|m| m.validated())
            .cloned()
        else {
            inst.osr_sites_state.insert(key, OsrSiteState::Ineligible);
            return None;
        };
        if !self.tier.mailbox.try_reserve_slot() {
            return None;
        }

        let tier_mod_id = inst.tier_module_id;
        let can_upgrade_base = inst.compiled.fuel_in_r13()
            && !inst.osr_module_upgrade_requested
            && validated.module().codes.len() > 1;
        let (upgrade_target, aborted_mod_id, wasm_hash) = if can_upgrade_base {
            if let Some(mod_id) = tier_mod_id {
                if let Some(rec) = self.tier.modules.get_mut(&mod_id)
                    && rec.opt_state == TierOptState::Unoptimized
                {
                    rec.opt_state = TierOptState::OsrOptimizing;
                    (
                        Some(TierTarget::Module(mod_id)),
                        Some(mod_id),
                        rec.wasm_hash,
                    )
                } else {
                    (None, None, None)
                }
            } else {
                (Some(TierTarget::Instance(inst_idx)), None, None)
            }
        } else {
            (None, None, None)
        };
        let want_module_upgrade = upgrade_target.is_some();
        if want_module_upgrade {
            inst.osr_module_upgrade_requested = true;
        }
        let func_idx = site.func_idx;
        let loop_pc = site.loop_pc;
        let num_imported = validated.num_imported_funcs();
        let hot_instrs = (func_idx as usize)
            .checked_sub(num_imported)
            .and_then(|li| validated.module().codes.get(li))
            .map_or(0, |b| b.body.len());
        let total_instrs: usize = validated.module().codes.iter().map(|b| b.body.len()).sum();
        // When a large monolithic function dominates its multi-function module,
        // promote the full module directly instead of compiling an OSR stub
        // first: repeated calls immediately run Tier-2 without duplicate
        // Cranelift work. If the initial T1 loop is still running after the
        // full-module install completes, leaving the site unrecorded lets the
        // next fuel refill fall back to compiling a targeted OSR entry.
        let skip_redundant_osr =
            should_skip_redundant_osr(want_module_upgrade, hot_instrs, total_instrs);
        inst.osr_in_flight = true;
        if !skip_redundant_osr {
            inst.osr_sites_state.insert(key, OsrSiteState::Compiling);
        }

        let mailbox = Arc::clone(&self.tier.mailbox);
        let code_cache = self.tier.code_cache.clone();
        let max_module_bytes = self.tier.max_module_bytes;
        let use_epoch_preemption =
            self.store_rt.fuel_budget == u64::MAX && self.store_rt.fuel_slice == DEFAULT_FUEL_SLICE;
        let job_cost = if skip_redundant_osr {
            total_instrs
        } else {
            hot_instrs
        };
        let submitted = submit_bg_compile_prioritized(job_cost, move || {
            if mailbox.is_cancelled() {
                mailbox.cancel_slot();
                return;
            }
            if skip_redundant_osr {
                if let Some(target) = upgrade_target {
                    let cfg = CompileConfig {
                        decode: DecodeConfig {
                            max_module_bytes,
                            ..DecodeConfig::default()
                        },
                        max_code_bytes: rem_bytes,
                        epoch_preemption: use_epoch_preemption,
                        ..CompileConfig::default()
                    };
                    let mod_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        compile_tier2_timed(validated, cfg, code_cache.as_deref(), wasm_hash)
                    }));
                    let outcome = match mod_res {
                        Ok(Ok(Some(artifact))) => TierCompileOutcome::Compiled(artifact),
                        Ok(Ok(None)) => TierCompileOutcome::Ineligible,
                        Ok(Err(_)) | Err(_) => TierCompileOutcome::Failed,
                    };
                    mailbox.push_result(
                        TierJobResult::ModuleCompiled {
                            target,
                            origin_inst: Some(inst_idx),
                            count_bg_stat: true,
                            outcome,
                        },
                        true,
                    );
                } else {
                    mailbox.cancel_slot();
                }
                return;
            }
            let t0 = Instant::now();
            let osr_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_osr_entry(&validated, func_idx, loop_pc, rem_bytes)
            }));
            let (entry, mapped_bytes) = match osr_res {
                Ok(Ok(Some(e))) => {
                    let mapped = mapped_code_bytes(e.arena());
                    (Some(e), mapped)
                }
                _ => (None, 0),
            };
            let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let do_mod_upgrade = upgrade_target.is_some()
                && entry.is_some()
                && !mailbox.is_cancelled()
                && rem_bytes > mapped_bytes;
            // Publish the targeted OSR entry FIRST so the hot loop promotes
            // immediately without waiting for cold sibling functions.
            mailbox.push_result(
                TierJobResult::OsrEntry {
                    inst_idx,
                    func_idx,
                    loop_pc,
                    entry,
                    elapsed_ns,
                    mapped_bytes,
                    finished_job: !do_mod_upgrade,
                    aborted_mod_id: (!do_mod_upgrade).then_some(aborted_mod_id).flatten(),
                },
                !do_mod_upgrade,
            );
            if let Some(target) = upgrade_target.filter(|_| do_mod_upgrade) {
                let mod_rem = rem_bytes.saturating_sub(mapped_bytes);
                let cfg = CompileConfig {
                    decode: DecodeConfig {
                        max_module_bytes,
                        ..DecodeConfig::default()
                    },
                    max_code_bytes: mod_rem,
                    epoch_preemption: use_epoch_preemption,
                    ..CompileConfig::default()
                };
                let mod_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    compile_tier2_timed(validated, cfg, code_cache.as_deref(), wasm_hash)
                }));
                let outcome = match mod_res {
                    Ok(Ok(Some(artifact))) => TierCompileOutcome::Compiled(artifact),
                    Ok(Ok(None)) => TierCompileOutcome::Ineligible,
                    Ok(Err(_)) | Err(_) => TierCompileOutcome::Failed,
                };
                mailbox.push_result(
                    TierJobResult::ModuleCompiled {
                        target,
                        origin_inst: Some(inst_idx),
                        count_bg_stat: false,
                        outcome,
                    },
                    true,
                );
            }
        });
        if !submitted {
            self.tier.mailbox.cancel_slot();
            if let Some(mod_id) = aborted_mod_id
                && let Some(rec) = self.tier.modules.get_mut(&mod_id)
                && rec.opt_state == TierOptState::OsrOptimizing
            {
                rec.opt_state = TierOptState::Unoptimized;
            }
            if let Some(inst) = self.instances.get_mut(inst_idx) {
                inst.osr_in_flight = false;
                inst.osr_sites_state.remove(&key);
                if want_module_upgrade {
                    inst.osr_module_upgrade_requested = false;
                }
            }
        } else if debug_tierup() {
            if skip_redundant_osr {
                eprintln!(
                    "shoken[tierup]: queued direct Tier-2 upgrade inst={inst_idx} fn={func_idx} hot_instrs={hot_instrs}/{total_instrs}"
                );
            } else {
                eprintln!(
                    "shoken[tierup]: queued OSR inst={inst_idx} fn={func_idx} loop_pc={loop_pc} mod_upgrade={want_module_upgrade}"
                );
            }
        }
        None
    }
}

/// Returns true when a hot OSR function is large enough and accounts for at
/// least half of its multi-function module's bytecode, so queuing the full-
/// module Tier-2 compile directly avoids compiling the same monolithic function
/// twice across repeated calls (while still permitting OSR fallback if the
/// initial T1 loop outlives the full-module compile).
const OSR_DIRECT_UPGRADE_MIN_INSTRS: usize = 1024;

#[inline]
fn should_skip_redundant_osr(
    want_module_upgrade: bool,
    hot_instrs: usize,
    total_instrs: usize,
) -> bool {
    want_module_upgrade
        && hot_instrs >= OSR_DIRECT_UPGRADE_MIN_INSTRS
        && hot_instrs.saturating_mul(2) >= total_instrs
}

impl Instance {
    /// Installs the kernel's atomic cancellation flag pointer on the store.
    pub(crate) fn set_cancelled_flag(&mut self, flag: *const AtomicBool) {
        self.store.store_rt.cancelled = flag;
    }

    /// Returns a cloned handle to this instance's atomic epoch-interrupt word so
    /// the kernel can wake epoch-preemption JIT code on cancellation or yield.
    pub(crate) fn epoch_interrupt_handle(&self) -> Arc<AtomicU64> {
        self.store.epoch_interrupt_handle()
    }

    /// Installs a fuel-slice preemption hook and opaque user data pointer (used by scheduler).
    pub(crate) fn set_fuel_yield_hook(
        &mut self,
        hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
        user_data: *mut u8,
    ) {
        self.store.store_rt.fuel_yield_hook = hook;
        self.store.store_rt.yield_user_data = user_data;
    }

    /// Configures cumulative W^X code quota, module size limit, and optional
    /// persistent code cache on this instance's store [`TierManager`].
    pub(crate) fn configure_tiering(
        &mut self,
        max_module_bytes: usize,
        max_code_bytes: usize,
        code_cache: Option<Arc<dyn CodeCache>>,
    ) {
        self.store
            .configure_tiering(max_module_bytes, max_code_bytes, code_cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::decode_module;
    use crate::runtime::{Imports, InstanceConfig, Store};
    use crate::validate::validate_module_with_config;

    /// Minimal valid WASM module: `(module (func (export "f") (param i32) (result i32) local.get 0))`.
    const SIMPLE_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f, // type: (i32) -> i32
        0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00, // export "f"
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x20, 0x00, 0x0b, // code: local.get 0
    ];

    fn store_with_t1_mod(mod_id: u32) -> Store {
        let mut store = Store::new(InstanceConfig::default());
        let decoded = decode_module(SIMPLE_WASM).expect("decode");
        let validated =
            validate_module_with_config(decoded, DecodeConfig::default()).expect("validate");
        let compiled = CompiledModule::compile(validated).expect("compile T1");
        let inst = store
            .instantiate(Arc::clone(&compiled), &Imports::new())
            .expect("instantiate");
        store.tier_register_module(mod_id, compiled, None, false);
        store.tier_attach_instance(mod_id, inst);
        store
    }

    #[test]
    fn osr_optimizing_returns_busy_and_rolls_back_on_abort() {
        let mut store = store_with_t1_mod(7);
        assert!(matches!(
            store.prepare_module_tier2(7, false),
            TierPrepare::Ready(_)
        ));

        // Simulate an in-flight OSR compile holding module 7.
        store.tier.modules.get_mut(&7).unwrap().opt_state = TierOptState::OsrOptimizing;
        assert!(matches!(
            store.prepare_module_tier2(7, false),
            TierPrepare::Busy
        ));

        // Simulate the OSR compile failing before chained module upgrade runs.
        assert!(store.tier.mailbox.try_reserve_slot());
        store.tier.mailbox.push_result(
            TierJobResult::OsrEntry {
                inst_idx: 0,
                func_idx: 0,
                loop_pc: 0,
                entry: None,
                elapsed_ns: 0,
                mapped_bytes: 0,
                finished_job: true,
                aborted_mod_id: Some(7),
            },
            true,
        );
        // Next prepare drains the mailbox, rolls back OsrOptimizing -> Unoptimized,
        // and returns Ready so an explicit async optimize is never dropped.
        assert!(matches!(
            store.prepare_module_tier2(7, false),
            TierPrepare::Ready(_)
        ));
    }

    #[test]
    fn explicit_optimizing_and_failed_compile_transitions() {
        let mut store = store_with_t1_mod(9);
        store.tier.modules.get_mut(&9).unwrap().opt_state = TierOptState::Optimizing;
        assert!(matches!(
            store.prepare_module_tier2(9, false),
            TierPrepare::AlreadyOptimizing
        ));
        // An unrelated aborted OSR entry must not clear explicit Optimizing.
        assert!(store.tier.mailbox.try_reserve_slot());
        store.tier.mailbox.push_result(
            TierJobResult::OsrEntry {
                inst_idx: 0,
                func_idx: 0,
                loop_pc: 0,
                entry: None,
                elapsed_ns: 0,
                mapped_bytes: 0,
                finished_job: true,
                aborted_mod_id: Some(9),
            },
            true,
        );
        assert!(matches!(
            store.prepare_module_tier2(9, false),
            TierPrepare::AlreadyOptimizing
        ));

        // A failed ModuleCompiled rolls back Optimizing -> Unoptimized.
        assert!(store.tier.mailbox.try_reserve_slot());
        store.tier.mailbox.push_result(
            TierJobResult::ModuleCompiled {
                target: TierTarget::Module(9),
                origin_inst: None,
                count_bg_stat: true,
                outcome: TierCompileOutcome::Failed,
            },
            true,
        );
        assert!(matches!(
            store.prepare_module_tier2(9, false),
            TierPrepare::Ready(_)
        ));

        // Sync optimize upgrades the module and marks it Optimized.
        let TierPrepare::Ready(plan) = store.prepare_module_tier2(9, true) else {
            panic!("expected Ready plan");
        };
        assert_eq!(
            store.tier_optimize_module_sync_with_plan(*plan),
            TierSyncOutcome::Optimized
        );
        assert!(matches!(
            store.prepare_module_tier2(9, false),
            TierPrepare::AlreadyOptimized
        ));
    }

    #[test]
    fn direct_module_upgrade_skips_redundant_osr_only_for_dominant_large_functions() {
        // Small hot loops always use OSR for low-latency mid-loop promotion.
        assert!(!should_skip_redundant_osr(true, 200, 300));
        assert!(!should_skip_redundant_osr(true, 1023, 1500));
        // Without a module upgrade target (e.g. single-function modules), keep OSR.
        assert!(!should_skip_redundant_osr(false, 2500, 2500));
        // Large function in a much larger library keeps targeted OSR so cold siblings don't block it.
        assert!(!should_skip_redundant_osr(true, 1500, 5000));
        // Large monolithic function dominating its module promotes the full module directly.
        assert!(should_skip_redundant_osr(true, 1024, 2048));
        assert!(should_skip_redundant_osr(true, 2400, 3000));
    }
}
