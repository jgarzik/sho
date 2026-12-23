//! Per-domain dynamic WebAssembly loader, host resource tables, wire-ABI call
//! trampoline, and Tier-2 optimization handlers (`OP_MODULE_*`, `OP_WASM_CTL`).

mod call;
mod registry;
mod resources;
mod tier_up;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::subfiber::{
    RawSubFiberExec, handle_wasm_ctl_fiber_drop, handle_wasm_ctl_fiber_resume,
    handle_wasm_ctl_fiber_spawn, handle_wasm_ctl_fiber_yield,
};
use super::{
    DomainStats, GuestCqe, GuestSqe, PrecompiledModule, RING_EINVAL, RING_ELIMIT, RING_EPERM,
    WASM_CTL_EXTERNREF_LIVE_IDS, WASM_CTL_FIBER_DROP, WASM_CTL_FIBER_RESUME, WASM_CTL_FIBER_SPAWN,
    WASM_CTL_FIBER_YIELD, WASM_CTL_FUNC_SIG, WASM_CTL_GLOBAL_GET, WASM_CTL_GLOBAL_NEW,
    WASM_CTL_GLOBAL_SET, WASM_CTL_INSTANTIATE, WASM_CTL_LOAD_PRECOMPILED, WASM_CTL_MEM_GROW,
    WASM_CTL_MEM_NEW, WASM_CTL_MEM_READ, WASM_CTL_MEM_SIZE, WASM_CTL_MEM_WRITE,
    WASM_CTL_OPTIMIZE_MODULE, WASM_CTL_OPTIMIZE_MODULE_ASYNC, WASM_CTL_RES_FREE,
    WASM_CTL_TABLE_GET, WASM_CTL_TABLE_GROW, WASM_CTL_TABLE_NEW, WASM_CTL_TABLE_SET,
    WASM_CTL_TABLE_SIZE,
};
use crate::fiber::FiberStackPool;
use crate::ipc::{CapTable, lock_unpoisoned};
use crate::runtime::{GlobalHandle, HostCaller, MemoryHandle, TableHandle, TierStats};
use crate::trap::Trap;

pub(super) use self::call::{decode_wire_val, encode_wire_val, handle_guest_module_call};
pub(super) use self::registry::{
    handle_guest_module_compile, handle_guest_module_instantiate, handle_guest_module_unload,
};

pub(super) struct DynamicModuleEntry {
    pub(super) allocated_slots: Vec<(u32, u32)>,
}

/// Active dynamic module handle table and host-registered precompiled bundles.
pub(super) struct ModuleRegistry {
    next_id: u32,
    modules: HashMap<u32, DynamicModuleEntry>,
    precompiled: HashMap<u32, (PrecompiledModule, &'static [u8])>,
}

impl ModuleRegistry {
    fn new(precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>) -> Self {
        let mut precompiled = HashMap::with_capacity(precompiled_modules.len());
        for (id, m, meta) in precompiled_modules {
            precompiled.insert(id, (m, meta));
        }
        Self {
            next_id: 1,
            modules: HashMap::new(),
            precompiled,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.modules.len()
    }

    #[inline]
    pub(super) fn contains(&self, mod_id: u32) -> bool {
        self.modules.contains_key(&mod_id)
    }

    #[inline]
    pub(super) fn get(&self, mod_id: u32) -> Option<&DynamicModuleEntry> {
        self.modules.get(&mod_id)
    }

    #[inline]
    pub(super) fn get_mut(&mut self, mod_id: u32) -> Option<&mut DynamicModuleEntry> {
        self.modules.get_mut(&mod_id)
    }

    #[inline]
    pub(super) fn remove(&mut self, mod_id: u32) -> Option<DynamicModuleEntry> {
        self.modules.remove(&mod_id)
    }

    #[inline]
    pub(super) fn get_precompiled(
        &self,
        bundle_id: u32,
    ) -> Option<&(PrecompiledModule, &'static [u8])> {
        self.precompiled.get(&bundle_id)
    }

    pub(super) fn register_new(&mut self, max_modules: usize) -> Result<u32, i32> {
        if self.modules.len() >= max_modules {
            return Err(RING_ELIMIT);
        }
        let id = self.next_id;
        let Some(next) = id.checked_add(1) else {
            return Err(RING_ELIMIT);
        };
        self.next_id = next;
        self.modules.insert(
            id,
            DynamicModuleEntry {
                allocated_slots: Vec::new(),
            },
        );
        Ok(id)
    }
}

/// Free-list, deduplication cache, owner map, and ABA epoch for dynamic
/// `__indirect_function_table` slots.
#[derive(Default)]
pub(super) struct TableSlotPool {
    free_slots: Vec<(u32, u32)>,
    funcref_cache: HashMap<(u32, u32), u32>,
    slot_owner: HashMap<(u32, u32), u32>,
    /// Monotonically incremented whenever table slots are cleared/recycled so
    /// re-entrant unloads during dynamic `start` invalidate any in-flight
    /// taken `funcref_cache` snapshot.
    unload_epoch: u64,
}

pub(super) type SlotScratch = (Vec<(u32, u32)>, HashMap<(u32, u32), u32>, u64);

impl TableSlotPool {
    pub(super) fn take_scratch(&mut self) -> SlotScratch {
        (
            std::mem::take(&mut self.free_slots),
            std::mem::take(&mut self.funcref_cache),
            self.unload_epoch,
        )
    }

    pub(super) fn return_scratch(
        &mut self,
        free_slots: Vec<(u32, u32)>,
        cache: HashMap<(u32, u32), u32>,
        start_epoch: u64,
    ) {
        self.free_slots.extend(free_slots);
        // Only merge back the taken cache snapshot if no re-entrant unload
        // invalidated or recycled slots while the scratch buffers were checked out.
        if self.unload_epoch == start_epoch {
            self.funcref_cache.extend(cache);
        }
    }

    pub(super) fn take_cache(&mut self) -> HashMap<(u32, u32), u32> {
        std::mem::take(&mut self.funcref_cache)
    }

    pub(super) fn finish_recycle(
        &mut self,
        pairs: &[(u32, u32)],
        scrubbed_cache: HashMap<(u32, u32), u32>,
    ) {
        self.funcref_cache.extend(scrubbed_cache);
        for &pair in pairs {
            self.slot_owner.remove(&pair);
        }
        self.free_slots.extend_from_slice(pairs);
        self.unload_epoch = self.unload_epoch.wrapping_add(1);
    }

    pub(super) fn record_owners(&mut self, pairs: &[(u32, u32)], mod_id: u32) {
        for &pair in pairs {
            self.slot_owner.insert(pair, mod_id);
        }
    }

    #[inline]
    pub(super) fn owner_of(&self, table_addr: u32, slot: u32) -> u32 {
        self.slot_owner
            .get(&(table_addr, slot))
            .copied()
            .unwrap_or(0)
    }
}

/// Guest-visible handle registry for dynamic `WebAssembly.{Memory,Table,Global}`
/// resources created via `WASM_CTL_*` or exported by dynamically instantiated modules.
pub(super) struct DynamicResourceTable {
    next_res_id: u32,
    pub(super) memories: HashMap<u32, MemoryHandle>,
    pub(super) tables: HashMap<u32, TableHandle>,
    pub(super) globals: HashMap<u32, GlobalHandle>,
}

impl DynamicResourceTable {
    fn new() -> Self {
        Self {
            next_res_id: 1,
            memories: HashMap::new(),
            tables: HashMap::new(),
            globals: HashMap::new(),
        }
    }

    #[inline]
    pub(super) fn total_count(&self) -> usize {
        self.memories.len() + self.tables.len() + self.globals.len()
    }

    #[inline]
    pub(super) fn cap(max_instances: usize) -> usize {
        max_instances.saturating_mul(16).max(256)
    }

    #[inline]
    pub(super) fn can_allocate(&self, count: usize, max_instances: usize) -> bool {
        self.total_count().saturating_add(count) <= Self::cap(max_instances)
            && u32::MAX.saturating_sub(self.next_res_id) >= count as u32
    }

    pub(super) fn alloc_id(&mut self, max_instances: usize) -> Result<u32, i32> {
        if self.total_count() >= Self::cap(max_instances) || self.next_res_id == u32::MAX {
            return Err(RING_ELIMIT);
        }
        let id = self.next_res_id;
        self.next_res_id += 1;
        Ok(id)
    }

    /// Returns `(id, inserted_new)` for `handle`, deduplicating existing entries.
    pub(super) fn intern_memory(
        &mut self,
        mh: MemoryHandle,
        max_instances: usize,
    ) -> Result<(u32, bool), i32> {
        if let Some(existing) = self
            .memories
            .iter()
            .find_map(|(&k, &v)| (v == mh).then_some(k))
        {
            return Ok((existing, false));
        }
        let id = self.alloc_id(max_instances)?;
        self.memories.insert(id, mh);
        Ok((id, true))
    }

    /// Returns `(id, inserted_new)` for `handle`, deduplicating existing entries.
    pub(super) fn intern_table(
        &mut self,
        th: TableHandle,
        max_instances: usize,
    ) -> Result<(u32, bool), i32> {
        if let Some(existing) = self
            .tables
            .iter()
            .find_map(|(&k, &v)| (v == th).then_some(k))
        {
            return Ok((existing, false));
        }
        let id = self.alloc_id(max_instances)?;
        self.tables.insert(id, th);
        Ok((id, true))
    }

    /// Returns `(id, inserted_new)` for `handle`, deduplicating existing entries.
    pub(super) fn intern_global(
        &mut self,
        gh: GlobalHandle,
        max_instances: usize,
    ) -> Result<(u32, bool), i32> {
        if let Some(existing) = self
            .globals
            .iter()
            .find_map(|(&k, &v)| (v == gh).then_some(k))
        {
            return Ok((existing, false));
        }
        let id = self.alloc_id(max_instances)?;
        self.globals.insert(id, gh);
        Ok((id, true))
    }
}

/// Bounded cooperative sub-fiber table owned by a domain (`WASM_CTL_FIBER_*`).
pub(in crate::kernel) struct SubFiberTable {
    pub(in crate::kernel) next_fiber_id: u32,
    pub(in crate::kernel) fibers: HashMap<u32, RawSubFiberExec>,
    pub(in crate::kernel) active_stack: Vec<u32>,
    pub(in crate::kernel) max_fibers: usize,
    pub(in crate::kernel) stack_bytes: usize,
    pub(in crate::kernel) stack_pool: Arc<FiberStackPool>,
}

impl SubFiberTable {
    fn new(max_fibers: usize, stack_bytes: usize, stack_pool: Arc<FiberStackPool>) -> Self {
        Self {
            next_fiber_id: 1,
            fibers: HashMap::new(),
            active_stack: Vec::new(),
            max_fibers,
            stack_bytes,
            stack_pool,
        }
    }
}

/// Per-domain dynamic module and instantiation quotas.
pub(super) struct DynamicQuotas {
    total_instances: usize,
    total_instance_bytes: usize,
    pub(super) max_modules: usize,
    pub(super) max_module_bytes: usize,
    pub(super) max_instances: usize,
    max_instance_bytes: usize,
}

impl DynamicQuotas {
    fn new(
        max_modules: usize,
        max_module_bytes: usize,
        max_instances: usize,
        max_instance_bytes: usize,
    ) -> Self {
        Self {
            total_instances: 0,
            total_instance_bytes: 0,
            max_modules,
            max_module_bytes,
            max_instances,
            max_instance_bytes,
        }
    }

    pub(super) fn try_reserve_instance(&mut self, footprint_bytes: usize) -> bool {
        if self.total_instances >= self.max_instances {
            return false;
        }
        let Some(next_bytes) = self.total_instance_bytes.checked_add(footprint_bytes) else {
            return false;
        };
        if next_bytes > self.max_instance_bytes {
            return false;
        }
        self.total_instances += 1;
        self.total_instance_bytes = next_bytes;
        true
    }

    pub(super) fn rollback_instance(&mut self, footprint_bytes: usize) {
        self.total_instances = self.total_instances.saturating_sub(1);
        self.total_instance_bytes = self.total_instance_bytes.saturating_sub(footprint_bytes);
    }
}

/// Cumulative dynamic loader telemetry counters.
#[derive(Default)]
pub(super) struct DynamicStats {
    pub(super) compile_count: u64,
    pub(super) instantiate_count: u64,
    pub(super) unload_count: u64,
    pub(super) total_wasm_bytes: u64,
    pub(super) total_x64_bytes: u64,
    pub(super) compile_ns: u64,
    pub(super) instantiate_ns: u64,
    pub(super) unload_ns: u64,
}

/// Per-domain bounded dynamic WASM loader state composed of focused sub-structs.
///
/// Compiled code artifacts, live instances, Tier-2/OSR optimization state, and
/// the cumulative W^X code-byte budget live in `Store`'s
/// [`crate::runtime::tier::TierManager`].
pub(in crate::kernel) struct DomainDynamicCodeState {
    pub(super) registry: ModuleRegistry,
    pub(super) slots: TableSlotPool,
    pub(super) resources: DynamicResourceTable,
    pub(in crate::kernel) fibers: SubFiberTable,
    pub(super) quotas: DynamicQuotas,
    pub(super) stats: DynamicStats,
}

impl DomainDynamicCodeState {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernel) fn new(
        max_modules: usize,
        max_module_bytes: usize,
        max_instances: usize,
        max_instance_bytes: usize,
        max_sub_fibers: usize,
        sub_fiber_stack_bytes: usize,
        precompiled_modules: Vec<(u32, PrecompiledModule, &'static [u8])>,
        stack_pool: Arc<FiberStackPool>,
    ) -> Self {
        Self {
            registry: ModuleRegistry::new(precompiled_modules),
            slots: TableSlotPool::default(),
            resources: DynamicResourceTable::new(),
            fibers: SubFiberTable::new(max_sub_fibers, sub_fiber_stack_bytes, stack_pool),
            quotas: DynamicQuotas::new(
                max_modules,
                max_module_bytes,
                max_instances,
                max_instance_bytes,
            ),
            stats: DynamicStats::default(),
        }
    }

    pub(in crate::kernel) fn snapshot_stats(
        &self,
        fuel_consumed: u64,
        tier: TierStats,
    ) -> DomainStats {
        DomainStats {
            fuel_consumed,
            dynamic_compiles: self.stats.compile_count,
            dynamic_instantiates: self.stats.instantiate_count,
            dynamic_unloads: self.stats.unload_count,
            dynamic_wasm_bytes: self.stats.total_wasm_bytes,
            dynamic_x64_bytes: self
                .stats
                .total_x64_bytes
                .saturating_add(tier.tier2_x64_bytes),
            dynamic_compile_ns: self.stats.compile_ns.saturating_add(tier.tier2_compile_ns),
            dynamic_instantiate_ns: self.stats.instantiate_ns,
            dynamic_unload_ns: self.stats.unload_ns,
            dynamic_bg_compiles: tier.bg_compiles,
            osr_entries: tier.osr_entries,
        }
    }
}

pub(super) fn handle_guest_wasm_ctl(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }

    match sqe.flags {
        WASM_CTL_MEM_NEW | WASM_CTL_MEM_GROW | WASM_CTL_MEM_READ | WASM_CTL_MEM_WRITE
        | WASM_CTL_MEM_SIZE => resources::handle_wasm_ctl_memory(caller, dynamic_code, sqe),
        WASM_CTL_TABLE_NEW | WASM_CTL_TABLE_GET | WASM_CTL_TABLE_SET | WASM_CTL_TABLE_GROW
        | WASM_CTL_TABLE_SIZE => resources::handle_wasm_ctl_table(caller, dynamic_code, sqe),
        WASM_CTL_GLOBAL_NEW | WASM_CTL_GLOBAL_GET | WASM_CTL_GLOBAL_SET => {
            resources::handle_wasm_ctl_global(caller, dynamic_code, sqe)
        }
        WASM_CTL_FUNC_SIG | WASM_CTL_EXTERNREF_LIVE_IDS | WASM_CTL_RES_FREE => {
            resources::handle_wasm_ctl_meta_and_free(caller, dynamic_code, sqe)
        }
        WASM_CTL_INSTANTIATE => {
            registry::handle_guest_wasm_ctl_instantiate(caller, dynamic_code, sqe)
        }
        WASM_CTL_OPTIMIZE_MODULE => tier_up::handle_guest_wasm_ctl_optimize(caller, sqe),
        WASM_CTL_OPTIMIZE_MODULE_ASYNC => {
            tier_up::handle_guest_wasm_ctl_optimize_async(caller, sqe)
        }
        WASM_CTL_LOAD_PRECOMPILED => {
            registry::handle_guest_wasm_ctl_load_precompiled(caller, dynamic_code, sqe)
        }
        WASM_CTL_FIBER_SPAWN => handle_wasm_ctl_fiber_spawn(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_RESUME => handle_wasm_ctl_fiber_resume(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_YIELD => handle_wasm_ctl_fiber_yield(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_DROP => handle_wasm_ctl_fiber_drop(caller, dynamic_code, sqe),
        _ => Ok(GuestCqe::err(sqe.user_data, RING_EINVAL)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_slot_pool_epoch_invalidates_stale_funcref_cache_on_reentrant_recycle() {
        let mut pool = TableSlotPool::default();
        pool.record_owners(&[(0, 10), (0, 11)], 7);
        assert_eq!(pool.owner_of(0, 10), 7);

        let (free, mut cache, start_epoch) = pool.take_scratch();
        cache.insert((0, 99), 10);

        // Simulate re-entrant unload during `start()` recycling slot `(0, 10)`.
        let scrubbed = pool.take_cache();
        pool.finish_recycle(&[(0, 10)], scrubbed);
        assert_eq!(pool.owner_of(0, 10), 0);

        // Returning the stale pre-unload cache must NOT reintroduce `(0, 99) -> 10`.
        pool.return_scratch(free, cache, start_epoch);
        assert!(!pool.funcref_cache.contains_key(&(0, 99)));
        assert_eq!(pool.free_slots, vec![(0, 10)]);
    }

    #[test]
    fn dynamic_resource_table_intern_deduplicates_handles() {
        let mut table = DynamicResourceTable::new();
        let mut store = crate::runtime::Store::new(crate::runtime::InstanceConfig::default());
        let m1 = store
            .new_memory(crate::binary::MemType {
                limits: crate::binary::Limits {
                    is_64: false,
                    min: 1,
                    max: Some(2),
                },
            })
            .unwrap();
        let m2 = store
            .new_memory(crate::binary::MemType {
                limits: crate::binary::Limits {
                    is_64: false,
                    min: 1,
                    max: Some(2),
                },
            })
            .unwrap();

        let (id1, inserted1) = table.intern_memory(m1, 16).unwrap();
        let (id1_again, inserted1_again) = table.intern_memory(m1, 16).unwrap();
        let (id2, inserted2) = table.intern_memory(m2, 16).unwrap();
        assert!(inserted1);
        assert!(!inserted1_again);
        assert_eq!(id1, id1_again);
        assert!(inserted2);
        assert_ne!(id1, id2);
        assert_eq!(table.total_count(), 2);
    }
}
