//! Strict single-mapping W^X 2 MiB slab allocator for dynamic x86-64-v3 code.
//!
//! Enforces strict single-mapping W^X at ordinary 4 KiB page granularity (no
//! `RWX` mappings, no dual writable+executable aliases, no huge-page
//! assumptions):
//!
//! - Pages live in 2 MiB anonymous slabs and follow the explicit lifecycle:
//!   `Free (RW) -> Writable (RW) -> Executable (RX) -> Retired (RX) -> Free (RW)`.
//! - Published `Executable` pages are strictly immutable; mutable runtime
//!   metadata, dispatch tables, and caches live in separate RW/NX memory.
//! - Related code units can be packed into a single publication span via
//!   [`WxArenaPool::publish_batch`], sharing one `mprotect(RX)` transition.
//! - Reclamation runs only after quiescence (all [`CodeArena`] references to a
//!   published slice dropped) and coalesces adjacent `Retired` pages into one
//!   `mprotect(RW)` transition.
//! - Excess completely-free slabs beyond `max_retained_free_slabs` are unmapped
//!   automatically; failed `mprotect` transitions fail closed by transitioning
//!   affected pages to `Quarantined` (`PROT_NONE` best-effort, never reused).

use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use crate::memory::{CodeArena, MapKind, MemoryError, MmapRegion, Prot, round_up_page};

/// Default slab size: 2 MiB virtual mapping with ordinary 4 KiB page granularity.
pub const WX_SLAB_BYTES: usize = 2 * 1024 * 1024;
/// Maximum single allocation eligible for slab pooling (larger allocations get
/// a dedicated `MmapRegion` so they never fragment slabs).
pub const WX_MAX_POOLED_BYTES: usize = 1024 * 1024;
/// Default cap on retained completely-free slabs before excess slabs are unmapped.
pub const WX_DEFAULT_MAX_RETAINED_FREE_SLABS: usize = 4;
/// Default retired-page batch threshold (64 * 4 KiB = 256 KiB) triggering
/// coalesced `Retired -> Free` reclamation on slice drop.
pub const WX_DEFAULT_RECLAIM_BATCH_PAGES: usize = 64;

/// Configuration for a [`WxArenaPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WxArenaConfig {
    /// Bytes per slab (rounded up to a non-zero multiple of host page size).
    pub slab_bytes: usize,
    /// Maximum code payload size served from slabs; larger payloads use dedicated mmaps.
    pub max_pooled_bytes: usize,
    /// Maximum completely-free slabs retained in the pool before excess slabs are unmapped.
    pub max_retained_free_slabs: usize,
    /// Retired page threshold in a slab that triggers automatic coalesced reclamation.
    pub reclaim_batch_pages: usize,
}

impl Default for WxArenaConfig {
    fn default() -> Self {
        Self {
            slab_bytes: WX_SLAB_BYTES,
            max_pooled_bytes: WX_MAX_POOLED_BYTES,
            max_retained_free_slabs: WX_DEFAULT_MAX_RETAINED_FREE_SLABS,
            reclaim_batch_pages: WX_DEFAULT_RECLAIM_BATCH_PAGES,
        }
    }
}

/// Explicit per-page W^X lifecycle state inside a 2 MiB slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WxPageState {
    /// Mapped `PROT_READ | PROT_WRITE`; available for reservation.
    Free,
    /// Mapped `PROT_READ | PROT_WRITE`; exclusively leased by an in-flight publisher.
    Writable,
    /// Mapped `PROT_READ | PROT_EXEC`; strictly immutable published machine code.
    Executable,
    /// Mapped `PROT_READ | PROT_EXEC`; quiescence proven (all live `CodeArena` refs
    /// dropped), awaiting coalesced `mprotect(RW)` transition back to `Free`.
    Retired,
    /// Exclusively leased by a coalesced reclaimer transitioning `RX -> RW`.
    Reclaiming,
    /// Fail-closed state entered if `mprotect` fails; never returned to `Free`.
    Quarantined,
}

#[cfg(test)]
impl WxPageState {
    #[inline]
    fn hw_prot_class(self) -> u8 {
        match self {
            Self::Free | Self::Writable => 0,                         // RW
            Self::Executable | Self::Retired | Self::Reclaiming => 1, // RX
            Self::Quarantined => 2,                                   // NONE / quarantined
        }
    }
}

/// Diagnostic snapshot of a [`WxArenaPool`] tracking fragmentation, VMA runs,
/// syscall counts, and fail-closed quarantines.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WxArenaStats {
    pub total_slabs: usize,
    pub free_slabs: usize,
    pub quarantined_slabs: usize,
    pub dedicated_allocs: u64,
    pub pages_free: usize,
    pub pages_writable: usize,
    pub pages_executable: usize,
    pub pages_retired: usize,
    pub pages_quarantined: usize,
    /// Live machine-code bytes published across active pooled slices.
    pub used_code_bytes: usize,
    /// Total executable page bytes (`pages_executable * page_size`);
    /// internal fragmentation is `executable_page_bytes - used_code_bytes`.
    pub executable_page_bytes: usize,
    /// Count of contiguous hardware protection-class runs across all slabs
    /// (tracks Linux kernel VMA proliferation).
    pub estimated_vma_runs: usize,
    pub slab_mmap_calls: u64,
    pub slab_munmap_calls: u64,
    pub mprotect_publish_calls: u64,
    pub mprotect_reclaim_calls: u64,
    pub mprotect_failures: u64,
    pub publish_batches: u64,
    pub publish_units: u64,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaultInject {
    None,
    FailNextPublish,
    FailNextReclaim,
}

/// Physical 2 MiB anonymous slab backing a pool entry.
///
/// Address-stable for its entire lifetime; unmapped automatically via `Drop`
/// only when all [`WxSlabSlice`]s and the pool entry have released it.
pub(crate) struct WxSlab {
    region: MmapRegion,
    page_size: usize,
}

// SAFETY: Disjoint page leases inside `region` are exclusively owned by at
// most one `WxSlabSlice` while writable/reclaiming (`WxPageState`) and shared
// only as immutable executable code once published W^X.
unsafe impl Send for WxSlab {}
// SAFETY: Page transitions (`Writable` -> `Executable` -> `Reclaiming`) are
// serialized by `WxArenaPool`'s mutex; executable pages are read-only once published.
unsafe impl Sync for WxSlab {}

impl WxSlab {
    fn new(slab_bytes: usize, page_size: usize) -> Result<Self, MemoryError> {
        let region = MmapRegion::new(slab_bytes, Prot::ReadWrite, MapKind::PrivateAnon)?;
        Ok(Self { region, page_size })
    }

    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        self.region.as_ptr()
    }

    #[inline]
    fn page_offset(&self, page_idx: usize) -> usize {
        page_idx * self.page_size
    }

    /// Transitions `[page_start .. page_start + page_count)` to `prot`.
    ///
    /// # Safety
    /// Caller must hold exclusive page-state ownership (`Writable` or `Reclaiming`)
    /// over `[page_start .. page_start + page_count)`.
    unsafe fn protect_pages(
        &self,
        page_start: usize,
        page_count: usize,
        prot: Prot,
    ) -> Result<(), MemoryError> {
        let off = page_start * self.page_size;
        let len = page_count * self.page_size;
        // SAFETY: Exclusive disjoint page range guaranteed by caller.
        unsafe { self.region.protect_disjoint(off, len, prot) }
    }
}

struct SlabMeta {
    id: u64,
    slab: Arc<WxSlab>,
    pages: Vec<WxPageState>,
    next_fit: usize,
    free_pages: usize,
    writable_pages: usize,
    executable_pages: usize,
    retired_pages: usize,
    reclaiming_pages: usize,
    quarantined_pages: usize,
}

impl SlabMeta {
    fn new(id: u64, slab: Arc<WxSlab>, slab_pages: usize) -> Self {
        Self {
            id,
            slab,
            pages: vec![WxPageState::Free; slab_pages],
            next_fit: 0,
            free_pages: slab_pages,
            writable_pages: 0,
            executable_pages: 0,
            retired_pages: 0,
            reclaiming_pages: 0,
            quarantined_pages: 0,
        }
    }

    #[inline]
    fn is_completely_free(&self) -> bool {
        self.free_pages == self.pages.len()
            && self.writable_pages == 0
            && self.executable_pages == 0
            && self.retired_pages == 0
            && self.reclaiming_pages == 0
            && self.quarantined_pages == 0
    }

    /// Finds `need` contiguous `Free` pages using next-fit so sequential
    /// allocations stay adjacent and coalesce into a single RX VMA in Linux.
    fn find_free_run(&self, need: usize) -> Option<usize> {
        if need == 0 || need > self.free_pages {
            return None;
        }
        let total = self.pages.len();
        if let Some(pos) = Self::scan_free_run(&self.pages, self.next_fit, total, need) {
            return Some(pos);
        }
        let wrap_end = (self.next_fit + need.saturating_sub(1)).min(total);
        Self::scan_free_run(&self.pages, 0, wrap_end, need)
    }

    fn scan_free_run(
        pages: &[WxPageState],
        start: usize,
        end: usize,
        need: usize,
    ) -> Option<usize> {
        let mut run_start = start;
        let mut run_len = 0usize;
        for (i, &st) in pages.iter().enumerate().take(end).skip(start) {
            if st == WxPageState::Free {
                if run_len == 0 {
                    run_start = i;
                }
                run_len += 1;
                if run_len == need {
                    return Some(run_start);
                }
            } else {
                run_len = 0;
            }
        }
        None
    }

    fn transition_range(&mut self, start: usize, count: usize, from: WxPageState, to: WxPageState) {
        debug_assert_ne!(from, to);
        for st in &mut self.pages[start..start + count] {
            debug_assert_eq!(
                *st, from,
                "invalid WxPageState transition {from:?} -> {to:?}"
            );
            *st = to;
        }
        *self.counter_mut(from) -= count;
        *self.counter_mut(to) += count;
    }

    #[inline]
    fn counter_mut(&mut self, st: WxPageState) -> &mut usize {
        match st {
            WxPageState::Free => &mut self.free_pages,
            WxPageState::Writable => &mut self.writable_pages,
            WxPageState::Executable => &mut self.executable_pages,
            WxPageState::Retired => &mut self.retired_pages,
            WxPageState::Reclaiming => &mut self.reclaiming_pages,
            WxPageState::Quarantined => &mut self.quarantined_pages,
        }
    }

    /// Collects all maximal contiguous runs of `Retired` pages and leases them
    /// in state `Reclaiming` for coalesced `mprotect(RW)` outside the lock.
    fn lease_retired_runs(&mut self) -> Vec<(usize, usize)> {
        if self.retired_pages == 0 {
            return Vec::new();
        }
        let mut runs = Vec::new();
        let mut i = 0usize;
        let n = self.pages.len();
        while i < n {
            if self.pages[i] == WxPageState::Retired {
                let start = i;
                while i < n && self.pages[i] == WxPageState::Retired {
                    i += 1;
                }
                let len = i - start;
                self.transition_range(start, len, WxPageState::Retired, WxPageState::Reclaiming);
                runs.push((start, len));
            } else {
                i += 1;
            }
        }
        runs
    }

    #[cfg(test)]
    fn vma_run_count(&self) -> usize {
        let mut runs = 0usize;
        let mut prev: Option<u8> = None;
        for &st in &self.pages {
            let cls = st.hw_prot_class();
            if prev != Some(cls) {
                runs += 1;
                prev = Some(cls);
            }
        }
        runs
    }
}

struct PoolState {
    next_slab_id: u64,
    slabs: Vec<SlabMeta>,
    dedicated_allocs: u64,
    used_code_bytes: usize,
    slab_mmap_calls: u64,
    slab_munmap_calls: u64,
    mprotect_publish_calls: u64,
    mprotect_reclaim_calls: u64,
    mprotect_failures: u64,
    publish_batches: u64,
    publish_units: u64,
    #[cfg(test)]
    fault_inject: FaultInject,
}

impl PoolState {
    fn new() -> Self {
        Self {
            next_slab_id: 1,
            slabs: Vec::new(),
            dedicated_allocs: 0,
            used_code_bytes: 0,
            slab_mmap_calls: 0,
            slab_munmap_calls: 0,
            mprotect_publish_calls: 0,
            mprotect_reclaim_calls: 0,
            mprotect_failures: 0,
            publish_batches: 0,
            publish_units: 0,
            #[cfg(test)]
            fault_inject: FaultInject::None,
        }
    }

    fn find_slab_mut(&mut self, slab_id: u64) -> Option<&mut SlabMeta> {
        self.slabs.iter_mut().find(|s| s.id == slab_id)
    }

    /// Removes excess completely-free slabs beyond `max_keep` and returns them
    /// so the caller drops (`munmap`s) them outside the pool mutex.
    fn take_excess_free_slabs(&mut self, max_keep: usize) -> Vec<Arc<WxSlab>> {
        let mut kept = 0usize;
        let mut dropped = Vec::new();
        let mut i = 0usize;
        while i < self.slabs.len() {
            if self.slabs[i].is_completely_free() {
                if kept < max_keep {
                    kept += 1;
                    i += 1;
                } else {
                    let removed = self.slabs.swap_remove(i);
                    self.slab_munmap_calls += 1;
                    dropped.push(removed.slab);
                }
            } else {
                i += 1;
            }
        }
        dropped
    }
}

struct ReclaimLease {
    slab_id: u64,
    slab: Arc<WxSlab>,
    runs: Vec<(usize, usize)>,
}

struct WxArenaPoolInner {
    config: WxArenaConfig,
    page_size: usize,
    slab_pages: usize,
    state: Mutex<PoolState>,
}

impl WxArenaPoolInner {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Executes leased coalesced `Reclaiming -> Free` (or fail-closed `Quarantined`)
    /// `mprotect` transitions outside the pool mutex, then trims excess free slabs.
    fn finish_reclaim_leases(&self, leases: Vec<ReclaimLease>) {
        if leases.is_empty() {
            return;
        }
        let mut outcomes: Vec<(u64, usize, usize, bool)> = Vec::new();
        for lease in leases {
            let ReclaimLease {
                slab_id,
                slab,
                runs,
            } = lease;
            for (start, len) in runs {
                #[cfg(test)]
                let injected_fail = {
                    let mut st = self.lock_state();
                    if st.fault_inject == FaultInject::FailNextReclaim {
                        st.fault_inject = FaultInject::None;
                        true
                    } else {
                        false
                    }
                };
                #[cfg(not(test))]
                let injected_fail = false;

                let res = if injected_fail {
                    Err(MemoryError::MprotectFailed(libc::ENOMEM))
                } else {
                    // SAFETY: `[start .. start + len)` is exclusively owned in `Reclaiming`.
                    unsafe { slab.protect_pages(start, len, Prot::ReadWrite) }
                };
                if res.is_err() {
                    // Fail closed: best-effort remove all permissions so pages can
                    // neither execute nor be written.
                    // SAFETY: `start..start+len` lies inside `slab` and holds retired pages being quarantined.
                    let _ = unsafe { slab.protect_pages(start, len, Prot::None) };
                    outcomes.push((slab_id, start, len, false));
                } else {
                    outcomes.push((slab_id, start, len, true));
                }
            }
        }

        let to_unmap = {
            let mut st = self.lock_state();
            for (slab_id, start, len, ok) in outcomes {
                if ok {
                    st.mprotect_reclaim_calls += 1;
                    if let Some(meta) = st.find_slab_mut(slab_id) {
                        meta.transition_range(
                            start,
                            len,
                            WxPageState::Reclaiming,
                            WxPageState::Free,
                        );
                        if meta.is_completely_free() {
                            meta.next_fit = 0;
                        }
                    }
                } else {
                    st.mprotect_failures += 1;
                    if let Some(meta) = st.find_slab_mut(slab_id) {
                        meta.transition_range(
                            start,
                            len,
                            WxPageState::Reclaiming,
                            WxPageState::Quarantined,
                        );
                    }
                }
            }
            st.take_excess_free_slabs(self.config.max_retained_free_slabs)
        };
        drop(to_unmap);
    }

    #[cfg(test)]
    fn reclaim_all_retired(&self) {
        let leases = {
            let mut st = self.lock_state();
            let mut out = Vec::new();
            for meta in &mut st.slabs {
                let runs = meta.lease_retired_runs();
                if !runs.is_empty() {
                    out.push(ReclaimLease {
                        slab_id: meta.id,
                        slab: Arc::clone(&meta.slab),
                        runs,
                    });
                }
            }
            out
        };
        self.finish_reclaim_leases(leases);
        // Also trim even if no slabs had retired runs.
        let to_unmap = {
            let mut st = self.lock_state();
            st.take_excess_free_slabs(self.config.max_retained_free_slabs)
        };
        drop(to_unmap);
    }

    /// Reserves `need_pages` contiguous pages in state `Writable` from an
    /// existing slab (reclaiming retired pages if helpful) or a fresh 2 MiB slab.
    fn reserve_writable(
        &self,
        need_pages: usize,
    ) -> Result<(u64, Arc<WxSlab>, usize), MemoryError> {
        for attempt in 0..2 {
            let reclaim_leases = {
                let mut st = self.lock_state();
                // 1. Prefer partially-used active slabs so idle slabs stay completely free.
                let mut chosen: Option<(usize, usize)> = None;
                for (idx, meta) in st.slabs.iter().enumerate() {
                    if !meta.is_completely_free()
                        && let Some(pos) = meta.find_free_run(need_pages)
                    {
                        chosen = Some((idx, pos));
                        break;
                    }
                }
                // 2. Fall back to completely-free retained slabs.
                if chosen.is_none() {
                    for (idx, meta) in st.slabs.iter().enumerate() {
                        if meta.is_completely_free()
                            && let Some(pos) = meta.find_free_run(need_pages)
                        {
                            chosen = Some((idx, pos));
                            break;
                        }
                    }
                }
                if let Some((idx, pos)) = chosen {
                    let meta = &mut st.slabs[idx];
                    meta.transition_range(
                        pos,
                        need_pages,
                        WxPageState::Free,
                        WxPageState::Writable,
                    );
                    meta.next_fit = (pos + need_pages) % self.slab_pages;
                    return Ok((meta.id, Arc::clone(&meta.slab), pos));
                }

                // 3. On first miss, try coalesced reclamation on slabs that have retired pages.
                if attempt == 0 {
                    let mut leases = Vec::new();
                    for meta in &mut st.slabs {
                        if meta.retired_pages > 0
                            && meta.free_pages + meta.retired_pages >= need_pages
                        {
                            let runs = meta.lease_retired_runs();
                            if !runs.is_empty() {
                                leases.push(ReclaimLease {
                                    slab_id: meta.id,
                                    slab: Arc::clone(&meta.slab),
                                    runs,
                                });
                            }
                        }
                    }
                    leases
                } else {
                    Vec::new()
                }
            };

            if !reclaim_leases.is_empty() {
                self.finish_reclaim_leases(reclaim_leases);
                continue;
            }
            break;
        }

        // 4. Allocate a fresh 2 MiB RW slab outside the pool mutex.
        let new_slab = Arc::new(WxSlab::new(self.config.slab_bytes, self.page_size)?);
        let mut st = self.lock_state();
        let slab_id = st.next_slab_id;
        st.next_slab_id += 1;
        st.slab_mmap_calls += 1;
        let mut meta = SlabMeta::new(slab_id, Arc::clone(&new_slab), self.slab_pages);
        meta.transition_range(0, need_pages, WxPageState::Free, WxPageState::Writable);
        meta.next_fit = need_pages % self.slab_pages;
        st.slabs.push(meta);
        Ok((slab_id, new_slab, 0))
    }

    /// Publishes an already-filled `Writable` span to `Executable`, failing closed
    /// into `Quarantined` if `mprotect(RX)` returns an error.
    fn commit_writable_to_executable(
        self: &Arc<Self>,
        slab_id: u64,
        slab: Arc<WxSlab>,
        page_start: usize,
        page_count: usize,
        used_code_bytes: usize,
        unit_count: u64,
    ) -> Result<Arc<WxSlabSlice>, MemoryError> {
        #[cfg(test)]
        let injected_fail = {
            let mut st = self.lock_state();
            if st.fault_inject == FaultInject::FailNextPublish {
                st.fault_inject = FaultInject::None;
                true
            } else {
                false
            }
        };
        #[cfg(not(test))]
        let injected_fail = false;

        let res = if injected_fail {
            Err(MemoryError::MprotectFailed(libc::ENOMEM))
        } else {
            // SAFETY: `[page_start .. page_start + page_count)` is exclusively owned in `Writable`.
            unsafe { slab.protect_pages(page_start, page_count, Prot::ReadExec) }
        };

        match res {
            Ok(()) => {
                let mut st = self.lock_state();
                if let Some(meta) = st.find_slab_mut(slab_id) {
                    meta.transition_range(
                        page_start,
                        page_count,
                        WxPageState::Writable,
                        WxPageState::Executable,
                    );
                }
                st.mprotect_publish_calls += 1;
                st.publish_batches += 1;
                st.publish_units += unit_count;
                st.used_code_bytes += used_code_bytes;
                Ok(Arc::new(WxSlabSlice {
                    pool: Arc::clone(self),
                    slab,
                    slab_id,
                    page_start,
                    page_count,
                    used_code_bytes,
                }))
            }
            Err(err) => {
                // Fail closed: best-effort PROT_NONE and quarantine permanently.
                // SAFETY: `page_start..page_start+page_count` lies inside `slab` and failed publication.
                let _ = unsafe { slab.protect_pages(page_start, page_count, Prot::None) };
                let mut st = self.lock_state();
                st.mprotect_failures += 1;
                if let Some(meta) = st.find_slab_mut(slab_id) {
                    meta.transition_range(
                        page_start,
                        page_count,
                        WxPageState::Writable,
                        WxPageState::Quarantined,
                    );
                }
                Err(err)
            }
        }
    }
}

/// Owned handle to a published executable page span inside a [`WxSlab`].
///
/// Multiple [`CodeArena`]s created by [`WxArenaPool::publish_batch`] share one
/// `Arc<WxSlabSlice>`. Dropping the last reference proves quiescence and moves
/// the page span from `Executable` to `Retired` (triggering coalesced
/// reclamation once the slab reaches the batch threshold or becomes fully retired).
pub(crate) struct WxSlabSlice {
    pool: Arc<WxArenaPoolInner>,
    slab: Arc<WxSlab>,
    slab_id: u64,
    page_start: usize,
    page_count: usize,
    used_code_bytes: usize,
}

impl WxSlabSlice {
    #[inline]
    pub(crate) fn base_ptr(&self) -> *const u8 {
        // SAFETY: `page_start * page_size` is in bounds of `self.slab`.
        unsafe {
            self.slab
                .base_ptr()
                .add(self.slab.page_offset(self.page_start))
        }
    }
}

impl Drop for WxSlabSlice {
    fn drop(&mut self) {
        let leases = {
            let mut st = self.pool.lock_state();
            st.used_code_bytes = st.used_code_bytes.saturating_sub(self.used_code_bytes);
            let over_slab_cap = st.slabs.len() > self.pool.config.max_retained_free_slabs;
            if let Some(meta) = st.find_slab_mut(self.slab_id) {
                meta.transition_range(
                    self.page_start,
                    self.page_count,
                    WxPageState::Executable,
                    WxPageState::Retired,
                );
                let should_reclaim = meta.retired_pages >= self.pool.config.reclaim_batch_pages
                    || (meta.executable_pages == 0
                        && meta.writable_pages == 0
                        && meta.reclaiming_pages == 0
                        && meta.retired_pages > 0
                        && (over_slab_cap || meta.free_pages == 0));
                if should_reclaim {
                    let runs = meta.lease_retired_runs();
                    if runs.is_empty() {
                        Vec::new()
                    } else {
                        vec![ReclaimLease {
                            slab_id: meta.id,
                            slab: Arc::clone(&meta.slab),
                            runs,
                        }]
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        };
        self.pool.finish_reclaim_leases(leases);
    }
}

/// RAII guard returning a `Writable` reservation to `Free` if publication is
/// aborted before `mprotect(RX)` runs.
struct WritableLease<'a> {
    pool: &'a Arc<WxArenaPoolInner>,
    slab_id: u64,
    page_start: usize,
    page_count: usize,
    armed: bool,
}

impl Drop for WritableLease<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.pool.lock_state();
            if let Some(meta) = st.find_slab_mut(self.slab_id) {
                meta.transition_range(
                    self.page_start,
                    self.page_count,
                    WxPageState::Writable,
                    WxPageState::Free,
                );
            }
        }
    }
}

/// Thread-safe strict single-mapping W^X 2 MiB slab pool.
#[derive(Clone)]
pub struct WxArenaPool {
    inner: Arc<WxArenaPoolInner>,
}

impl WxArenaPool {
    /// Creates a new isolated `WxArenaPool` with `config`.
    pub fn new(mut config: WxArenaConfig) -> Self {
        let page_size = crate::host_page_size();
        let slab_bytes =
            round_up_page(config.slab_bytes.max(page_size)).unwrap_or(WX_SLAB_BYTES.max(page_size));
        config.slab_bytes = slab_bytes;
        config.max_pooled_bytes = config.max_pooled_bytes.min(slab_bytes);
        let slab_pages = slab_bytes / page_size;
        Self {
            inner: Arc::new(WxArenaPoolInner {
                config,
                page_size,
                slab_pages,
                state: Mutex::new(PoolState::new()),
            }),
        }
    }

    /// Publishes a single machine-code unit into strict W^X executable memory.
    pub fn publish(&self, code: &[u8]) -> Result<CodeArena, MemoryError> {
        if code.len() > self.inner.config.max_pooled_bytes {
            let arena = CodeArena::publish_dedicated(code)?;
            let mut st = self.inner.lock_state();
            st.dedicated_allocs += 1;
            st.mprotect_publish_calls += 1;
            st.publish_batches += 1;
            st.publish_units += 1;
            return Ok(arena);
        }

        let mapped_len = round_up_page(code.len().max(1))?;
        let need_pages = mapped_len / self.inner.page_size;
        let (slab_id, slab, page_start) = self.inner.reserve_writable(need_pages)?;
        let mut lease = WritableLease {
            pool: &self.inner,
            slab_id,
            page_start,
            page_count: need_pages,
            armed: true,
        };

        // Copy machine code and pad remainder of page span with `0xcc` (`int3`)
        // OUTSIDE the pool mutex (exclusive `Writable` page ownership).
        let byte_off = slab.page_offset(page_start);
        // SAFETY: `[byte_off .. byte_off + mapped_len)` is exclusively owned in
        // `Writable` (`PROT_READ | PROT_WRITE`) state and in bounds of `slab`.
        unsafe {
            let dst = slab.base_ptr().add(byte_off);
            if !code.is_empty() {
                ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            }
            if mapped_len > code.len() {
                ptr::write_bytes(dst.add(code.len()), 0xcc, mapped_len - code.len());
            }
        }

        lease.armed = false;
        let slice = self.inner.commit_writable_to_executable(
            slab_id,
            slab,
            page_start,
            need_pages,
            code.len(),
            1,
        )?;
        Ok(CodeArena::from_slab_slice(slice, 0, code.len()))
    }

    /// Packs multiple related code units into a single contiguous page span
    /// (16-byte aligned with `0xcc` padding) and publishes them with ONE
    /// `mprotect(PROT_READ | PROT_EXEC)` transition.
    pub fn publish_batch(&self, units: &[&[u8]]) -> Result<Vec<CodeArena>, MemoryError> {
        if units.is_empty() {
            return Ok(Vec::new());
        }
        if units.len() == 1 {
            return Ok(vec![self.publish(units[0])?]);
        }

        // Compute 16-byte aligned offsets within a single packed publication span.
        let mut offsets: Vec<usize> = Vec::with_capacity(units.len());
        let mut cursor = 0usize;
        let mut used_bytes = 0usize;
        for &u in units {
            offsets.push(cursor);
            used_bytes = used_bytes
                .checked_add(u.len())
                .ok_or(MemoryError::LimitExceeded)?;
            let step = u.len().max(1);
            let next = cursor.checked_add(step).ok_or(MemoryError::LimitExceeded)?;
            cursor = next.checked_add(15).ok_or(MemoryError::LimitExceeded)? & !15;
        }

        if cursor > self.inner.config.max_pooled_bytes {
            // Too large for a single pooled span; publish each unit independently.
            let mut out = Vec::with_capacity(units.len());
            for &u in units {
                out.push(self.publish(u)?);
            }
            return Ok(out);
        }

        let mapped_len = round_up_page(cursor.max(1))?;
        let need_pages = mapped_len / self.inner.page_size;
        let (slab_id, slab, page_start) = self.inner.reserve_writable(need_pages)?;
        let mut lease = WritableLease {
            pool: &self.inner,
            slab_id,
            page_start,
            page_count: need_pages,
            armed: true,
        };

        let byte_off = slab.page_offset(page_start);
        // SAFETY: `[byte_off .. byte_off + mapped_len)` is exclusively owned in
        // `Writable` (`PROT_READ | PROT_WRITE`) state.
        unsafe {
            let dst = slab.base_ptr().add(byte_off);
            ptr::write_bytes(dst, 0xcc, mapped_len);
            for (&u, &off) in units.iter().zip(offsets.iter()) {
                if !u.is_empty() {
                    ptr::copy_nonoverlapping(u.as_ptr(), dst.add(off), u.len());
                }
            }
        }

        lease.armed = false;
        let slice = self.inner.commit_writable_to_executable(
            slab_id,
            slab,
            page_start,
            need_pages,
            used_bytes,
            units.len() as u64,
        )?;
        let arenas = units
            .iter()
            .zip(offsets.iter())
            .map(|(&u, &off)| CodeArena::from_slab_slice(Arc::clone(&slice), off, u.len()))
            .collect();
        Ok(arenas)
    }

    /// Reclaims all `Retired` pages across all slabs via coalesced `mprotect(RW)`
    /// transitions and unmaps excess completely-free slabs.
    #[cfg(test)]
    pub(crate) fn reclaim_retired(&self) {
        self.inner.reclaim_all_retired();
    }

    /// Explicitly unmaps completely-free slabs beyond `max_keep` (useful under
    /// memory pressure).
    #[cfg(test)]
    pub(crate) fn trim_free_slabs(&self, max_keep: usize) {
        let to_unmap = {
            let mut st = self.inner.lock_state();
            st.take_excess_free_slabs(max_keep)
        };
        drop(to_unmap);
    }

    /// Returns a point-in-time diagnostic snapshot of slab/page states,
    /// fragmentation, estimated VMA runs, and syscall counts.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> WxArenaStats {
        let st = self.inner.lock_state();
        let mut stats = WxArenaStats {
            total_slabs: st.slabs.len(),
            dedicated_allocs: st.dedicated_allocs,
            used_code_bytes: st.used_code_bytes,
            slab_mmap_calls: st.slab_mmap_calls,
            slab_munmap_calls: st.slab_munmap_calls,
            mprotect_publish_calls: st.mprotect_publish_calls,
            mprotect_reclaim_calls: st.mprotect_reclaim_calls,
            mprotect_failures: st.mprotect_failures,
            publish_batches: st.publish_batches,
            publish_units: st.publish_units,
            ..WxArenaStats::default()
        };
        for meta in &st.slabs {
            if meta.is_completely_free() {
                stats.free_slabs += 1;
            }
            if meta.quarantined_pages > 0 {
                stats.quarantined_slabs += 1;
            }
            stats.pages_free += meta.free_pages;
            stats.pages_writable += meta.writable_pages;
            stats.pages_executable += meta.executable_pages;
            stats.pages_retired += meta.retired_pages;
            stats.pages_quarantined += meta.quarantined_pages;
            stats.estimated_vma_runs += meta.vma_run_count();
        }
        stats.executable_page_bytes = stats.pages_executable * self.inner.page_size;
        stats
    }

    #[cfg(test)]
    pub(crate) fn inject_fault(&self, mode: FaultInject) {
        self.inner.lock_state().fault_inject = mode;
    }
}

/// Process-wide strict single-mapping W^X 2 MiB slab pool used by
/// [`CodeArena::publish`].
pub(crate) fn global_wx_pool() -> &'static WxArenaPool {
    static POOL: OnceLock<WxArenaPool> = OnceLock::new();
    POOL.get_or_init(|| WxArenaPool::new(WxArenaConfig::default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::CodeOffset;
    use crate::x64::{Asm, Reg};

    fn emit_const_fn(val: u32) -> Vec<u8> {
        let mut asm = Asm::with_capacity(16);
        asm.mov_ri32(Reg::Rax, val);
        asm.ret();
        asm.try_into_bytes().expect("valid x64")
    }

    #[test]
    fn wx_arena_lifecycle_coalesced_reclaim_and_vma_merging() {
        let cfg = WxArenaConfig {
            slab_bytes: WX_SLAB_BYTES,
            max_pooled_bytes: WX_MAX_POOLED_BYTES,
            max_retained_free_slabs: 1,
            reclaim_batch_pages: 16,
        };
        let pool = WxArenaPool::new(cfg);

        // Publish 8 tiny modules sequentially into a single 2 MiB slab.
        let mut arenas = Vec::new();
        for i in 0..8u32 {
            let code = emit_const_fn(100 + i);
            arenas.push(pool.publish(&code).expect("publish"));
        }
        for (i, a) in arenas.iter().enumerate() {
            // SAFETY: Test published valid `extern "C" fn() -> u32` x86-64 machine code at offset 0.
            let f: extern "C" fn() -> u32 = unsafe { a.fn_ptr(CodeOffset(0)) };
            assert_eq!(f(), 100 + i as u32);
        }

        let s1 = pool.stats();
        assert_eq!(s1.total_slabs, 1);
        assert_eq!(s1.slab_mmap_calls, 1);
        assert_eq!(s1.pages_executable, 8);
        assert_eq!(s1.pages_retired, 0);
        // Sequential next-fit puts all 8 RX pages adjacent -> only 2 VMA runs (RX + RW tail)!
        assert_eq!(s1.estimated_vma_runs, 2);

        // Drop 4 adjacent arenas (below reclaim_batch_pages=16, slab still has live code):
        // pages move Executable -> Retired with zero mprotect(RW) yet.
        arenas.drain(0..4);
        let s2 = pool.stats();
        assert_eq!(s2.pages_executable, 4);
        assert_eq!(s2.pages_retired, 4);
        assert_eq!(s2.mprotect_reclaim_calls, 0);

        // Explicit reclaim coalesces the 4 adjacent Retired pages into ONE mprotect(RW).
        pool.reclaim_retired();
        let s3 = pool.stats();
        assert_eq!(s3.pages_retired, 0);
        assert_eq!(s3.pages_executable, 4);
        assert_eq!(s3.mprotect_reclaim_calls, 1);

        // Drop remaining 4 arenas -> below batch threshold (16) and within retained
        // slab cap (1), so pages stay Retired (zero extra mprotect) until batch or
        // explicit reclaim_retired() coalesces them into 1 mprotect(RW).
        drop(arenas);
        let s4_pre = pool.stats();
        assert_eq!(s4_pre.pages_executable, 0);
        assert_eq!(s4_pre.pages_retired, 4);
        assert_eq!(s4_pre.mprotect_reclaim_calls, 1);

        pool.reclaim_retired();
        let s4 = pool.stats();
        assert_eq!(s4.pages_executable, 0);
        assert_eq!(s4.pages_retired, 0);
        assert_eq!(s4.free_slabs, 1);
        assert_eq!(s4.mprotect_reclaim_calls, 2);
        assert_eq!(s4.estimated_vma_runs, 1);

        // Trim free slabs to 0 -> unmaps the idle 2 MiB slab cleanly.
        pool.trim_free_slabs(0);
        let s5 = pool.stats();
        assert_eq!(s5.total_slabs, 0);
        assert_eq!(s5.slab_munmap_calls, 1);
    }

    #[test]
    fn wx_arena_batch_publication_amortizes_mprotect_and_fragmentation() {
        let pool = WxArenaPool::new(WxArenaConfig::default());
        let blobs: Vec<Vec<u8>> = (0..32u32).map(emit_const_fn).collect();
        let slices: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();

        let arenas = pool.publish_batch(&slices).expect("batch publish");
        assert_eq!(arenas.len(), 32);
        for (i, a) in arenas.iter().enumerate() {
            // SAFETY: Test published valid `extern "C" fn() -> u32` x86-64 machine code at offset 0.
            let f: extern "C" fn() -> u32 = unsafe { a.fn_ptr(CodeOffset(0)) };
            assert_eq!(f(), i as u32);
        }

        let s = pool.stats();
        // 32 small functions fit inside ONE 4 KiB page with ONE mprotect(RX)!
        assert_eq!(s.pages_executable, 1);
        assert_eq!(s.mprotect_publish_calls, 1);
        assert_eq!(s.publish_batches, 1);
        assert_eq!(s.publish_units, 32);

        // Dropping 31 of the 32 arenas must keep the shared page Executable (quiescence!).
        let survivor = arenas.into_iter().last().unwrap();
        assert_eq!(pool.stats().pages_executable, 1);
        assert_eq!(pool.stats().pages_retired, 0);
        // SAFETY: `survivor` owns live executable `extern "C" fn() -> u32` machine code at offset 0.
        let f: extern "C" fn() -> u32 = unsafe { survivor.fn_ptr(CodeOffset(0)) };
        assert_eq!(f(), 31);

        // Dropping the final survivor moves the shared page to Retired; explicit
        // reclaim_retired() transitions Retired -> Free.
        drop(survivor);
        assert_eq!(pool.stats().pages_executable, 0);
        assert_eq!(pool.stats().pages_retired, 1);
        pool.reclaim_retired();
        assert_eq!(pool.stats().pages_retired, 0);
    }

    #[test]
    fn wx_arena_bounds_retained_free_slabs_and_handles_large_dedicated_alloc() {
        let ps = crate::host_page_size();
        let cfg = WxArenaConfig {
            slab_bytes: 16 * ps, // 64 KiB test slabs
            max_pooled_bytes: 8 * ps,
            max_retained_free_slabs: 1,
            reclaim_batch_pages: 4,
        };
        let pool = WxArenaPool::new(cfg);

        // Allocate across 3 slabs simultaneously, then drop all -> only 1 retained, 2 unmapped.
        let chunk = vec![0xc3u8; 8 * ps];
        let live: Vec<CodeArena> = (0..5)
            .map(|_| pool.publish(&chunk).expect("publish"))
            .collect();
        assert_eq!(pool.stats().total_slabs, 3);
        drop(live);
        let s = pool.stats();
        assert_eq!(s.total_slabs, 1);
        assert_eq!(s.free_slabs, 1);
        assert_eq!(s.slab_munmap_calls, 2);

        // Allocation > max_pooled_bytes uses a dedicated MmapRegion without touching slabs.
        let huge = vec![0xc3u8; 9 * ps];
        let big = pool.publish(&huge).expect("dedicated publish");
        assert_eq!(pool.stats().dedicated_allocs, 1);
        // SAFETY: `big` owns live executable `extern "C" fn()` NOP-sled + `ret` machine code at offset 0.
        let f: extern "C" fn() = unsafe { big.fn_ptr(CodeOffset(0)) };
        f();
    }

    #[test]
    fn wx_arena_fails_closed_and_quarantines_on_mprotect_errors() {
        let pool = WxArenaPool::new(WxArenaConfig {
            reclaim_batch_pages: 64,
            ..WxArenaConfig::default()
        });
        let code = emit_const_fn(77);

        // 1. Inject failure on Writable -> Executable publish.
        pool.inject_fault(FaultInject::FailNextPublish);
        let err = pool.publish(&code).err();
        assert_eq!(err, Some(MemoryError::MprotectFailed(libc::ENOMEM)));
        let s1 = pool.stats();
        assert_eq!(s1.mprotect_failures, 1);
        assert_eq!(s1.pages_quarantined, 1);
        assert_eq!(s1.pages_executable, 0);
        assert_eq!(s1.quarantined_slabs, 1);

        // Subsequent publish succeeds on fresh Free pages (never touches quarantined page).
        let ok_arena = pool.publish(&code).expect("publish after quarantine");
        // SAFETY: `ok_arena` owns live executable `extern "C" fn() -> u32` machine code at offset 0.
        let f: extern "C" fn() -> u32 = unsafe { ok_arena.fn_ptr(CodeOffset(0)) };
        assert_eq!(f(), 77);

        // 2. Inject failure on Retired -> Free reclaim.
        pool.inject_fault(FaultInject::FailNextReclaim);
        drop(ok_arena);
        pool.reclaim_retired();
        let s2 = pool.stats();
        assert_eq!(s2.mprotect_failures, 2);
        assert_eq!(s2.pages_quarantined, 2);
        assert_eq!(s2.pages_retired, 0);
        assert_eq!(s2.free_slabs, 0); // Quarantined slab is never classified free!
    }

    #[test]
    fn wx_arena_concurrent_compile_and_churn_stress() {
        let pool = WxArenaPool::new(WxArenaConfig {
            max_retained_free_slabs: 2,
            reclaim_batch_pages: 16,
            ..WxArenaConfig::default()
        });
        let threads: Vec<_> = (0..4u32)
            .map(|tid| {
                let p = pool.clone();
                std::thread::spawn(move || {
                    for iter in 0..80u32 {
                        let expected = tid * 1000 + iter;
                        let code = emit_const_fn(expected);
                        let arena = p.publish(&code).expect("concurrent publish");
                        // SAFETY: `arena` owns live executable `extern "C" fn() -> u32` machine code at offset 0.
                        let f: extern "C" fn() -> u32 = unsafe { arena.fn_ptr(CodeOffset(0)) };
                        assert_eq!(f(), expected);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("worker thread panicked");
        }
        pool.reclaim_retired();
        let s = pool.stats();
        assert_eq!(s.pages_executable, 0);
        assert_eq!(s.pages_writable, 0);
        assert_eq!(s.pages_retired, 0);
        assert_eq!(s.pages_quarantined, 0);
        assert!(
            s.total_slabs <= 2,
            "excess free slabs must be bounded: {s:?}"
        );
        assert!(
            s.slab_mmap_calls <= 4,
            "320 churn publishes must reuse slabs instead of per-publish mmap: {s:?}"
        );
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn wx_arena_bench_publish_reclaim_concurrent_and_churn() {
        use std::time::Instant;
        let code = emit_const_fn(42);
        let n = 2_000usize;

        // 1. Baseline: dedicated per-unit mmap + mprotect(RX) + munmap.
        let t0 = Instant::now();
        {
            let mut held = Vec::with_capacity(n);
            for _ in 0..n {
                held.push(CodeArena::publish_dedicated(&code).expect("dedicated"));
            }
            drop(held);
        }
        let dedicated_us = t0.elapsed().as_micros();

        // 2. Pooled 2 MiB WxArenaPool single-unit publish + coalesced reclaim.
        let pool = WxArenaPool::new(WxArenaConfig::default());
        let _warm = pool.publish(&code).expect("warm slab");
        drop(_warm);
        let t1 = Instant::now();
        {
            let mut held = Vec::with_capacity(n);
            for _ in 0..n {
                held.push(pool.publish(&code).expect("pooled"));
            }
            drop(held);
            pool.reclaim_retired();
        }
        let pooled_us = t1.elapsed().as_micros();
        let pooled_stats = pool.stats();

        // 3. Batched publish_batch (16 units per batch = 125 batches, 2,000 units).
        let batch_pool = WxArenaPool::new(WxArenaConfig::default());
        let _warm2 = batch_pool.publish(&code).expect("warm batch slab");
        drop(_warm2);
        let slices: Vec<&[u8]> = vec![code.as_slice(); 16];
        let t2 = Instant::now();
        {
            let mut held = Vec::with_capacity(n);
            for _ in 0..(n / 16) {
                held.extend(batch_pool.publish_batch(&slices).expect("batch"));
            }
            drop(held);
            batch_pool.reclaim_retired();
        }
        let batched_us = t2.elapsed().as_micros();
        let batch_stats = batch_pool.stats();

        // 4. 4-thread concurrent publish/drop churn (4 x 500 = 2,000 cycles).
        let conc_pool = WxArenaPool::new(WxArenaConfig::default());
        let t3 = Instant::now();
        let threads: Vec<_> = (0..4u32)
            .map(|tid| {
                let p = conc_pool.clone();
                std::thread::spawn(move || {
                    for iter in 0..500u32 {
                        let c = emit_const_fn(tid * 1000 + iter);
                        let a = p.publish(&c).expect("conc");
                        // SAFETY: `a` owns live executable `extern "C" fn() -> u32` machine code at offset 0.
                        let f: extern "C" fn() -> u32 = unsafe { a.fn_ptr(CodeOffset(0)) };
                        assert_eq!(f(), tid * 1000 + iter);
                    }
                })
            })
            .collect();
        for th in threads {
            th.join().expect("join");
        }
        conc_pool.reclaim_retired();
        let conc_us = t3.elapsed().as_micros();
        let conc_stats = conc_pool.stats();

        // 5. Long-running churn: 10,000 publish/drop cycles verifying bounded memory.
        let churn_pool = WxArenaPool::new(WxArenaConfig::default());
        let t4 = Instant::now();
        for i in 0..10_000u32 {
            let a = churn_pool.publish(&code).expect("churn");
            if i % 1000 == 0 {
                // SAFETY: `a` owns live executable `extern "C" fn() -> u32` machine code at offset 0.
                let f: extern "C" fn() -> u32 = unsafe { a.fn_ptr(CodeOffset(0)) };
                assert_eq!(f(), 42);
            }
        }
        churn_pool.reclaim_retired();
        let churn_us = t4.elapsed().as_micros();
        let churn_stats = churn_pool.stats();

        println!(
            "WxArena 2000-unit publish+reclaim: dedicated={dedicated_us}us pooled={pooled_us}us ({:.2}x) batched16={batched_us}us ({:.2}x)",
            dedicated_us as f64 / pooled_us.max(1) as f64,
            dedicated_us as f64 / batched_us.max(1) as f64,
        );
        println!("  pooled stats: {pooled_stats:?}");
        println!("  batch  stats: {batch_stats:?}");
        println!("  conc 4x500:   {conc_us}us stats={conc_stats:?}");
        println!("  churn 10000:  {churn_us}us stats={churn_stats:?}");
    }
}
