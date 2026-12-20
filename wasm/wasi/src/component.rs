//! Component Model `SHCP` v1 execution engine, Canonical ABI lifting/lowering,
//! resource handle tables, and WASI 0.2 (`wasi:cli`, `wasi:io`, `wasi:clocks`,
//! `wasi:random`) host interfaces layered directly over `sho.ring_enter`.

use std::collections::BTreeMap;

use crate::core_scan::scan_core_module;
use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CoreVal,
    GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, OP_CANCEL, OP_FS_READ, OP_FS_WRITE, OP_IO_POLL,
    OP_RANDOM_BYTES, OP_TIMEOUT, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, clock_read_u64,
    guest_mem_read, guest_mem_write, module_call, module_compile, proc_info_bytes,
    proc_stdio_handles, ring_enter, ring_submit_one,
};

pub const PLAN_MAGIC: [u8; 4] = *b"SHCP";
pub const PLAN_VERSION: u32 = 1;

/// Callback IDs `>= COMPONENT_CB_BASE` route `__sho_wasm_js_import` to `ComponentRuntime`.
pub const COMPONENT_CB_BASE: u32 = 1024;

// ---------------------------------------------------------------------------
// Decoded `SHCP` v1 plan IR
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum PlanCoreInstance {
    Instantiate {
        module_idx: u32,
        args: Vec<(String, u32)>,
    },
    FromExports(Vec<(String, u8, u32)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanSort {
    Core(u8),
    Func,
    Value,
    Type,
    Component,
    Instance,
}

#[derive(Clone, Debug)]
enum PlanAliasTarget {
    Export { instance_idx: u32, name: String },
    CoreExport { instance_idx: u32, name: String },
    Outer,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StringEncoding {
    #[default]
    Utf8,
    Utf16,
    Latin1Utf16,
}

#[derive(Clone, Copy, Debug, Default)]
struct CanonOpts {
    memory: Option<u32>,
    realloc: Option<u32>,
    post_return: Option<u32>,
    encoding: StringEncoding,
}

#[derive(Clone, Debug)]
enum PlanCanon {
    Lift {
        core_func_idx: u32,
        type_idx: u32,
        opts: CanonOpts,
    },
    Lower {
        func_idx: u32,
        opts: CanonOpts,
    },
    ResourceNew {
        type_idx: u32,
    },
    ResourceDrop {
        type_idx: u32,
    },
    ResourceRep {
        type_idx: u32,
    },
}

#[derive(Clone, Debug)]
enum PlanItem {
    CoreModule,
    CoreInstance(PlanCoreInstance),
    CoreType,
    InstanceFromExports(Vec<(String, PlanSort, u32)>),
    Alias {
        sort: PlanSort,
        target: PlanAliasTarget,
    },
    Type(PlanType),
    Canon(PlanCanon),
    Import {
        name: String,
        desc_kind: u8,
    },
    Export {
        name: String,
        sort: PlanSort,
        idx: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostResourceKind {
    IoError,
    Pollable,
    InputStream,
    OutputStream,
}

#[derive(Clone, Debug)]
enum PlanType {
    Resource { dtor: Option<u32> },
    HostResource(HostResourceKind),
    Result,
    Func { result_type: Option<u32> },
    Other,
}

#[derive(Clone, Debug)]
pub struct DecodedPlan {
    core_modules: Vec<Vec<u8>>,
    items: Vec<PlanItem>,
}

impl DecodedPlan {
    pub fn item_count(&self) -> usize {
        self.items.len()
    }
}

struct PlanReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PlanReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn bounded_cap(&self, count: usize, cap: usize) -> usize {
        count.min(self.remaining()).min(cap)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let &b = self
            .bytes
            .get(self.pos)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        self.pos = end;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.read_u32()? as usize;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "truncated SHCP bytes".to_owned())?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated SHCP bytes".to_owned())?;
        self.pos = end;
        Ok(s.to_vec())
    }

    fn read_str(&mut self) -> Result<String, String> {
        let b = self.read_bytes()?;
        String::from_utf8(b).map_err(|_| "invalid UTF-8 in SHCP plan".to_owned())
    }

    fn read_sort(&mut self) -> Result<PlanSort, String> {
        match self.read_u8()? {
            0 => Ok(PlanSort::Core(self.read_u8()?)),
            1 => Ok(PlanSort::Func),
            2 => Ok(PlanSort::Value),
            3 => Ok(PlanSort::Type),
            4 => Ok(PlanSort::Component),
            5 => Ok(PlanSort::Instance),
            other => Err(format!("invalid SHCP sort {other}")),
        }
    }

    fn skip_valtype(&mut self) -> Result<(), String> {
        match self.read_u8()? {
            0 => {
                let _ = self.read_u8()?;
                Ok(())
            }
            1 => {
                let _ = self.read_u32()?;
                Ok(())
            }
            other => Err(format!("invalid SHCP valtype {other}")),
        }
    }

    fn skip_extern_desc(&mut self) -> Result<u8, String> {
        let kind = self.read_u8()?;
        match kind {
            0 | 1 | 4 | 5 => {
                let _ = self.read_u32()?;
            }
            2 => match self.read_u8()? {
                0 => {
                    let _ = self.read_u32()?;
                }
                1 => self.skip_valtype()?,
                other => return Err(format!("invalid SHCP value bound {other}")),
            },
            3 => {
                let bound = self.read_u8()?;
                if bound == 0 {
                    let _ = self.read_u32()?;
                }
            }
            other => return Err(format!("invalid SHCP extern desc {other}")),
        }
        Ok(kind)
    }

    fn read_canon_opts(&mut self) -> Result<CanonOpts, String> {
        let n = self.read_u32()? as usize;
        let mut opts = CanonOpts::default();
        for _ in 0..n {
            match self.read_u8()? {
                0 => opts.encoding = StringEncoding::Utf8,
                1 => opts.encoding = StringEncoding::Utf16,
                2 => opts.encoding = StringEncoding::Latin1Utf16,
                3 => opts.memory = Some(self.read_u32()?),
                4 => opts.realloc = Some(self.read_u32()?),
                5 => opts.post_return = Some(self.read_u32()?),
                other => return Err(format!("invalid SHCP canon opt {other}")),
            }
        }
        Ok(opts)
    }

    fn read_plan_type(&mut self) -> Result<PlanType, String> {
        match self.read_u8()? {
            0 => {
                // DefinedType
                let def_tag = self.read_u8()?;
                match def_tag {
                    0 => {
                        let _ = self.read_u8()?;
                    }
                    1 => {
                        let n = self.read_u32()? as usize;
                        for _ in 0..n {
                            let _ = self.read_str()?;
                            self.skip_valtype()?;
                        }
                    }
                    2 => {
                        let n = self.read_u32()? as usize;
                        for _ in 0..n {
                            let _ = self.read_str()?;
                            if self.read_u8()? == 1 {
                                self.skip_valtype()?;
                            }
                        }
                    }
                    3 | 7 => self.skip_valtype()?,
                    4 => {
                        let n = self.read_u32()? as usize;
                        for _ in 0..n {
                            self.skip_valtype()?;
                        }
                    }
                    5 | 6 => {
                        let n = self.read_u32()? as usize;
                        for _ in 0..n {
                            let _ = self.read_str()?;
                        }
                    }
                    8 => {
                        if self.read_u8()? == 1 {
                            self.skip_valtype()?;
                        }
                        if self.read_u8()? == 1 {
                            self.skip_valtype()?;
                        }
                        return Ok(PlanType::Result);
                    }
                    9 | 10 => {
                        let _ = self.read_u32()?;
                    }
                    other => return Err(format!("invalid SHCP defined type {other}")),
                }
                Ok(PlanType::Other)
            }
            1 => {
                let np = self.read_u32()? as usize;
                for _ in 0..np {
                    let _ = self.read_str()?;
                    self.skip_valtype()?;
                }
                let result_type = if self.read_u8()? == 1 {
                    match self.read_u8()? {
                        0 => {
                            let _ = self.read_u8()?;
                            None
                        }
                        1 => Some(self.read_u32()?),
                        other => return Err(format!("invalid SHCP valtype {other}")),
                    }
                } else {
                    None
                };
                Ok(PlanType::Func { result_type })
            }
            2 => {
                let _rep = self.read_u8()?;
                let dtor = if self.read_u8()? == 1 {
                    Some(self.read_u32()?)
                } else {
                    None
                };
                Ok(PlanType::Resource { dtor })
            }
            3 => {
                let n = self.read_u32()? as usize;
                for _ in 0..n {
                    let _ = self.read_str()?;
                    let _ = self.skip_extern_desc()?;
                }
                Ok(PlanType::Other)
            }
            4 => Ok(PlanType::Other),
            other => Err(format!("invalid SHCP component type {other}")),
        }
    }
}

pub fn decode_plan(bytes: &[u8]) -> Result<DecodedPlan, String> {
    if bytes.len() < 8 || bytes[..4] != PLAN_MAGIC {
        return Err("invalid SHCP plan magic".to_owned());
    }
    let mut r = PlanReader::new(&bytes[4..]);
    let ver = r.read_u32()?;
    if ver != PLAN_VERSION {
        return Err(format!("unsupported SHCP plan version {ver}"));
    }
    let n_mods = r.read_u32()? as usize;
    let mut core_modules = Vec::with_capacity(r.bounded_cap(n_mods, 256));
    for _ in 0..n_mods {
        core_modules.push(r.read_bytes()?);
    }
    let n_items = r.read_u32()? as usize;
    let mut items = Vec::with_capacity(r.bounded_cap(n_items, 256));
    for _ in 0..n_items {
        let tag = r.read_u8()?;
        let item = match tag {
            1 => {
                let _ = r.read_u32()?;
                PlanItem::CoreModule
            }
            2 => match r.read_u8()? {
                0 => {
                    let module_idx = r.read_u32()?;
                    let n = r.read_u32()? as usize;
                    let mut args = Vec::with_capacity(r.bounded_cap(n, 256));
                    for _ in 0..n {
                        args.push((r.read_str()?, r.read_u32()?));
                    }
                    PlanItem::CoreInstance(PlanCoreInstance::Instantiate { module_idx, args })
                }
                1 => {
                    let n = r.read_u32()? as usize;
                    let mut exps = Vec::with_capacity(r.bounded_cap(n, 256));
                    for _ in 0..n {
                        exps.push((r.read_str()?, r.read_u8()?, r.read_u32()?));
                    }
                    PlanItem::CoreInstance(PlanCoreInstance::FromExports(exps))
                }
                other => return Err(format!("invalid SHCP core instance tag {other}")),
            },
            3 => PlanItem::CoreType,
            5 => {
                let sub = r.read_u8()?;
                if sub != 1 {
                    return Err(format!("unsupported SHCP instance subtag {sub}"));
                }
                let n = r.read_u32()? as usize;
                let mut exps = Vec::with_capacity(r.bounded_cap(n, 256));
                for _ in 0..n {
                    exps.push((r.read_str()?, r.read_sort()?, r.read_u32()?));
                }
                PlanItem::InstanceFromExports(exps)
            }
            6 => {
                let sort = r.read_sort()?;
                let target = match r.read_u8()? {
                    0 => PlanAliasTarget::Export {
                        instance_idx: r.read_u32()?,
                        name: r.read_str()?,
                    },
                    1 => PlanAliasTarget::CoreExport {
                        instance_idx: r.read_u32()?,
                        name: r.read_str()?,
                    },
                    2 => {
                        let _count = r.read_u32()?;
                        let _index = r.read_u32()?;
                        PlanAliasTarget::Outer
                    }
                    other => return Err(format!("invalid SHCP alias target {other}")),
                };
                PlanItem::Alias { sort, target }
            }
            7 => PlanItem::Type(r.read_plan_type()?),
            8 => {
                let c = match r.read_u8()? {
                    0 => {
                        let core_func_idx = r.read_u32()?;
                        let type_idx = r.read_u32()?;
                        let opts = r.read_canon_opts()?;
                        PlanCanon::Lift {
                            core_func_idx,
                            type_idx,
                            opts,
                        }
                    }
                    1 => {
                        let func_idx = r.read_u32()?;
                        let opts = r.read_canon_opts()?;
                        PlanCanon::Lower { func_idx, opts }
                    }
                    2 => PlanCanon::ResourceNew {
                        type_idx: r.read_u32()?,
                    },
                    3 => PlanCanon::ResourceDrop {
                        type_idx: r.read_u32()?,
                    },
                    4 => PlanCanon::ResourceRep {
                        type_idx: r.read_u32()?,
                    },
                    other => return Err(format!("invalid SHCP canon tag {other}")),
                };
                PlanItem::Canon(c)
            }
            10 => {
                let name = r.read_str()?;
                let desc_kind = r.skip_extern_desc()?;
                PlanItem::Import { name, desc_kind }
            }
            11 => PlanItem::Export {
                name: r.read_str()?,
                sort: r.read_sort()?,
                idx: r.read_u32()?,
            },
            other => return Err(format!("invalid SHCP item tag {other}")),
        };
        items.push(item);
    }
    Ok(DecodedPlan {
        core_modules,
        items,
    })
}

// ---------------------------------------------------------------------------
// Canonical ABI Resource Handle Table (`own<T>` / `borrow<T>`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum HostResource {
    /// Guest-defined component resource (`rep: u32`, optional dtor core func slot).
    Guest {
        type_idx: u32,
        rep: u32,
        dtor_slot: Option<u32>,
    },
    /// `wasi:io/error@0.2.x` error resource.
    IoError(String),
    /// `wasi:io/streams@0.2.x` input-stream backed by a `shoken` cap handle.
    InputStream { cap_handle: u32, closed: bool },
    /// `wasi:io/streams@0.2.x` output-stream backed by a `shoken` cap handle.
    OutputStream { cap_handle: u32, closed: bool },
    /// `wasi:io/poll@0.2.x` pollable backed by monotonic deadline or fd readiness.
    Pollable(PollableKind),
}

#[derive(Clone, Debug)]
pub enum PollableKind {
    MonotonicDeadline(u64),
    FdReady { cap_handle: u32, mask: u16 },
    AlwaysReady,
}

#[derive(Clone, Debug)]
struct ResourceSlot {
    res: HostResource,
    lend_count: u32,
}

/// Bounded Canonical ABI handle table (`handle >= 1`, `0` reserved/invalid).
#[derive(Default)]
pub struct ResourceTable {
    slots: BTreeMap<u32, ResourceSlot>,
    next_id: u32,
}

const MAX_RESOURCES: usize = 8192;

impl ResourceTable {
    pub fn insert(&mut self, res: HostResource) -> Result<u32, String> {
        if self.slots.len() >= MAX_RESOURCES {
            return Err("component resource table limit exceeded".to_owned());
        }
        let mut id = self.next_id.max(1);
        while self.slots.contains_key(&id) {
            id = id
                .checked_add(1)
                .ok_or_else(|| "component resource handle space exhausted".to_owned())?;
        }
        self.next_id = id.saturating_add(1);
        self.slots.insert(id, ResourceSlot { res, lend_count: 0 });
        Ok(id)
    }

    pub fn get(&self, id: u32) -> Option<&HostResource> {
        self.slots.get(&id).map(|s| &s.res)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut HostResource> {
        self.slots.get_mut(&id).map(|s| &mut s.res)
    }

    pub fn borrow_enter(&mut self, id: u32) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(&id)
            .ok_or_else(|| format!("invalid resource handle {id}"))?;
        slot.lend_count = slot
            .lend_count
            .checked_add(1)
            .ok_or_else(|| "resource borrow count overflow".to_owned())?;
        Ok(())
    }

    pub fn borrow_exit(&mut self, id: u32) {
        if let Some(slot) = self.slots.get_mut(&id) {
            slot.lend_count = slot.lend_count.saturating_sub(1);
        }
    }

    pub fn drop_handle(&mut self, id: u32) -> Result<HostResource, String> {
        self.drop_matching(id, |_| true)
    }

    pub fn drop_matching<F>(&mut self, id: u32, pred: F) -> Result<HostResource, String>
    where
        F: FnOnce(&HostResource) -> bool,
    {
        let Some(slot) = self.slots.get(&id) else {
            return Err(format!("invalid resource handle {id} on drop"));
        };
        if !pred(&slot.res) {
            return Err(format!("resource handle {id} type mismatch on drop"));
        }
        if slot.lend_count != 0 {
            return Err(format!("cannot drop borrowed resource handle {id}"));
        }
        Ok(self.slots.remove(&id).unwrap().res)
    }
}

// ---------------------------------------------------------------------------
// Component Runtime & WASI 0.2 Host Interfaces
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum CoreExternVal {
    /// Compiled guest function registered in `__indirect_function_table` slot.
    FuncSlot(u32),
    /// Dynamic lowered host/resource function dispatched via `__sho_wasm_js_import(cb_id)`.
    HostCb(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
}

#[derive(Clone, Debug)]
enum CompFunc {
    Host {
        interface: String,
        name: String,
    },
    Lifted {
        core_func_slot: u32,
        opts: CanonOpts,
        returns_result: bool,
    },
}

#[derive(Clone, Debug)]
enum CompInstanceVal {
    HostInterface(String),
    Exports(BTreeMap<String, (PlanSort, u32)>),
}

#[derive(Clone, Debug)]
enum LoweredAction {
    HostCall {
        interface: String,
        name: String,
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
    },
    ResourceNew {
        type_idx: u32,
        dtor_slot: Option<u32>,
    },
    ResourceDrop {
        type_idx: u32,
    },
    HostResourceDrop(HostResourceKind),
    ResourceRep {
        type_idx: u32,
    },
}

/// Core instantiation request produced by `ComponentRuntime::step_plan_item` so
/// the caller can drop any `RefCell` borrow around `wasm_ctl_instantiate`.
pub struct PreparedCoreInstantiate {
    pub module_idx: u32,
    pub mod_id: u32,
    pub req: Vec<u8>,
    pub export_names: Vec<String>,
}

/// Outcome of advancing one `SHCP` v1 plan item.
pub enum PlanStep {
    Done,
    InstantiateCore(PreparedCoreInstantiate),
}

/// Deferred guest callback / Canonical ABI allocation step returned by
/// `ComponentRuntime::begin_dispatch_lowered` so the caller can invoke
/// `module_call` (`dtor` or `cabi_realloc`) with `ACTIVE` unborrowed.
pub enum DispatchStep {
    Done(Vec<CoreVal>),
    CallDtor {
        slot: u32,
        rep: u32,
    },
    WriteBytesRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        bytes: Vec<u8>,
    },
    WriteOkBytesRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        bytes: Vec<u8>,
    },
    WriteStringRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        text: String,
    },
    WriteOptionStringRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        text: Option<String>,
    },
    WriteStringListRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        items: Vec<String>,
    },
    WriteStringPairListRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        pairs: Vec<(String, String)>,
    },
    WriteU32ListRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        items: Vec<u32>,
    },
}

/// Strips `@semver` suffix from a WIT interface name (e.g., `"wasi:cli/stdout@0.2.3"` -> `"wasi:cli/stdout"`).
pub fn strip_interface_version(iface: &str) -> &str {
    iface.split('@').next().unwrap_or(iface)
}

pub struct ComponentRuntime {
    core_modules_bytes: Vec<Vec<u8>>,
    core_modules_compiled: Vec<Option<u32>>,
    core_instances: Vec<BTreeMap<String, CoreExternVal>>,
    core_funcs: Vec<CoreExternVal>,
    core_memories: Vec<u32>,
    core_tables: Vec<u32>,
    core_globals: Vec<u32>,
    comp_types: Vec<PlanType>,
    comp_instances: Vec<CompInstanceVal>,
    comp_funcs: Vec<CompFunc>,
    comp_exports: BTreeMap<String, (PlanSort, u32)>,
    lowered: Vec<LoweredAction>,
    resources: ResourceTable,
    stdio_caps: [u32; 3],
    pub exit_code: Option<i32>,
    pub trap_error: Option<String>,
}

impl ComponentRuntime {
    pub fn new(plan: DecodedPlan) -> Self {
        let n_mods = plan.core_modules.len();
        Self {
            core_modules_bytes: plan.core_modules,
            core_modules_compiled: vec![None; n_mods],
            core_instances: Vec::new(),
            core_funcs: Vec::new(),
            core_memories: Vec::new(),
            core_tables: Vec::new(),
            core_globals: Vec::new(),
            comp_types: Vec::new(),
            comp_instances: Vec::new(),
            comp_funcs: Vec::new(),
            comp_exports: BTreeMap::new(),
            lowered: Vec::new(),
            resources: ResourceTable::default(),
            stdio_caps: proc_stdio_handles(),
            exit_code: None,
            trap_error: None,
        }
    }

    pub fn step_plan_item(&mut self, plan: &DecodedPlan, idx: usize) -> Result<PlanStep, String> {
        let item = plan
            .items
            .get(idx)
            .ok_or_else(|| format!("plan item index {idx} out of bounds"))?;
        match item {
            PlanItem::CoreModule | PlanItem::CoreType => {}
            PlanItem::Type(t) => self.comp_types.push(t.clone()),
            PlanItem::Import { name, desc_kind } => match desc_kind {
                1 => {
                    self.comp_funcs.push(CompFunc::Host {
                        interface: String::new(),
                        name: name.clone(),
                    });
                }
                3 => {
                    self.comp_types.push(PlanType::Resource { dtor: None });
                }
                5 => {
                    self.comp_instances
                        .push(CompInstanceVal::HostInterface(name.clone()));
                }
                other => {
                    return Err(format!(
                        "unsupported component import `{name}` (desc kind {other})"
                    ));
                }
            },
            PlanItem::InstanceFromExports(exps) => {
                let mut map = BTreeMap::new();
                for (name, sort, idx) in exps {
                    map.insert(name.clone(), (*sort, *idx));
                }
                self.comp_instances.push(CompInstanceVal::Exports(map));
            }
            PlanItem::Alias { sort, target } => match target {
                PlanAliasTarget::Export { instance_idx, name } => {
                    let inst = self
                        .comp_instances
                        .get(*instance_idx as usize)
                        .ok_or_else(|| format!("invalid instance index {instance_idx}"))?
                        .clone();
                    match (sort, inst) {
                        (PlanSort::Func, CompInstanceVal::HostInterface(iface)) => {
                            self.comp_funcs.push(CompFunc::Host {
                                interface: iface,
                                name: name.clone(),
                            });
                        }
                        (PlanSort::Type, CompInstanceVal::HostInterface(iface)) => {
                            let ty = match (strip_interface_version(&iface), name.as_str()) {
                                ("wasi:io/error", "error") => {
                                    PlanType::HostResource(HostResourceKind::IoError)
                                }
                                ("wasi:io/poll", "pollable") => {
                                    PlanType::HostResource(HostResourceKind::Pollable)
                                }
                                ("wasi:io/streams", "input-stream") => {
                                    PlanType::HostResource(HostResourceKind::InputStream)
                                }
                                ("wasi:io/streams", "output-stream") => {
                                    PlanType::HostResource(HostResourceKind::OutputStream)
                                }
                                _ => PlanType::Resource { dtor: None },
                            };
                            self.comp_types.push(ty);
                        }
                        (PlanSort::Func, CompInstanceVal::Exports(map)) => {
                            let &(_, idx) = map
                                .get(name)
                                .ok_or_else(|| format!("missing instance export `{name}`"))?;
                            let f = self
                                .comp_funcs
                                .get(idx as usize)
                                .ok_or_else(|| format!("invalid func idx {idx}"))?
                                .clone();
                            self.comp_funcs.push(f);
                        }
                        (PlanSort::Type, CompInstanceVal::Exports(_)) => {
                            self.comp_types.push(PlanType::Other);
                        }
                        _ => {
                            return Err(format!(
                                "unsupported component export alias `{name}` ({sort:?})"
                            ));
                        }
                    }
                }
                PlanAliasTarget::CoreExport { instance_idx, name } => {
                    let inst = self
                        .core_instances
                        .get(*instance_idx as usize)
                        .ok_or_else(|| format!("invalid core instance {instance_idx}"))?;
                    let &val = inst.get(name).ok_or_else(|| {
                        format!("missing core export `{name}` on core instance {instance_idx}")
                    })?;
                    match (sort, val) {
                        (
                            PlanSort::Core(0x00),
                            f @ (CoreExternVal::FuncSlot(_) | CoreExternVal::HostCb(_)),
                        ) => {
                            self.core_funcs.push(f);
                        }
                        (PlanSort::Core(0x02), CoreExternVal::Memory(m)) => {
                            self.core_memories.push(m);
                        }
                        (PlanSort::Core(0x01), CoreExternVal::Table(t)) => {
                            self.core_tables.push(t);
                        }
                        (PlanSort::Core(0x03), CoreExternVal::Global(g)) => {
                            self.core_globals.push(g);
                        }
                        _ => {
                            return Err(format!(
                                "mismatched core export alias `{name}` ({sort:?})"
                            ));
                        }
                    }
                }
                PlanAliasTarget::Outer => {
                    return Err("outer component alias unsupported in flat plan".to_owned());
                }
            },
            PlanItem::Canon(canon) => match canon {
                PlanCanon::Lift {
                    core_func_idx,
                    type_idx,
                    opts,
                } => {
                    let cf = *self
                        .core_funcs
                        .get(*core_func_idx as usize)
                        .ok_or_else(|| format!("invalid core func {core_func_idx}"))?;
                    let CoreExternVal::FuncSlot(slot) = cf else {
                        return Err("canon lift requires a compiled core function".to_owned());
                    };
                    let returns_result = matches!(
                        self.comp_types.get(*type_idx as usize),
                        Some(PlanType::Func {
                            result_type: Some(rt)
                        }) if matches!(self.comp_types.get(*rt as usize), Some(PlanType::Result))
                    );
                    self.comp_funcs.push(CompFunc::Lifted {
                        core_func_slot: slot,
                        opts: *opts,
                        returns_result,
                    });
                }
                PlanCanon::Lower { func_idx, opts } => {
                    let cf = self
                        .comp_funcs
                        .get(*func_idx as usize)
                        .ok_or_else(|| format!("invalid component func {func_idx}"))?
                        .clone();
                    let CompFunc::Host { interface, name } = cf else {
                        return Err(
                            "canon lower of non-host lifted function not yet supported".to_owned()
                        );
                    };
                    let mem_id = opts
                        .memory
                        .and_then(|mi| self.core_memories.get(mi as usize).copied());
                    let realloc_slot = opts.realloc.and_then(|fi| {
                        match self.core_funcs.get(fi as usize).copied() {
                            Some(CoreExternVal::FuncSlot(s)) => Some(s),
                            _ => None,
                        }
                    });
                    let cb_id = COMPONENT_CB_BASE + self.lowered.len() as u32;
                    self.lowered.push(LoweredAction::HostCall {
                        interface,
                        name,
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                    });
                    self.core_funcs.push(CoreExternVal::HostCb(cb_id));
                }
                PlanCanon::ResourceNew { type_idx } => {
                    let dtor_slot = match self.comp_types.get(*type_idx as usize) {
                        Some(PlanType::Resource { dtor: Some(fidx) }) => {
                            match self.core_funcs.get(*fidx as usize).copied() {
                                Some(CoreExternVal::FuncSlot(s)) => Some(s),
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let cb_id = COMPONENT_CB_BASE + self.lowered.len() as u32;
                    self.lowered.push(LoweredAction::ResourceNew {
                        type_idx: *type_idx,
                        dtor_slot,
                    });
                    self.core_funcs.push(CoreExternVal::HostCb(cb_id));
                }
                PlanCanon::ResourceDrop { type_idx } => {
                    let cb_id = COMPONENT_CB_BASE + self.lowered.len() as u32;
                    let action = match self.comp_types.get(*type_idx as usize) {
                        Some(PlanType::HostResource(kind)) => {
                            LoweredAction::HostResourceDrop(*kind)
                        }
                        _ => LoweredAction::ResourceDrop {
                            type_idx: *type_idx,
                        },
                    };
                    self.lowered.push(action);
                    self.core_funcs.push(CoreExternVal::HostCb(cb_id));
                }
                PlanCanon::ResourceRep { type_idx } => {
                    let cb_id = COMPONENT_CB_BASE + self.lowered.len() as u32;
                    self.lowered.push(LoweredAction::ResourceRep {
                        type_idx: *type_idx,
                    });
                    self.core_funcs.push(CoreExternVal::HostCb(cb_id));
                }
            },
            PlanItem::CoreInstance(ci) => match ci {
                PlanCoreInstance::FromExports(exps) => {
                    let mut map = BTreeMap::new();
                    for (name, csort, idx) in exps {
                        let val = match *csort {
                            0x00 => *self
                                .core_funcs
                                .get(*idx as usize)
                                .ok_or_else(|| format!("invalid core func {idx}"))?,
                            0x01 => CoreExternVal::Table(
                                *self
                                    .core_tables
                                    .get(*idx as usize)
                                    .ok_or_else(|| format!("invalid core table {idx}"))?,
                            ),
                            0x02 => CoreExternVal::Memory(
                                *self
                                    .core_memories
                                    .get(*idx as usize)
                                    .ok_or_else(|| format!("invalid core memory {idx}"))?,
                            ),
                            0x03 => CoreExternVal::Global(
                                *self
                                    .core_globals
                                    .get(*idx as usize)
                                    .ok_or_else(|| format!("invalid core global {idx}"))?,
                            ),
                            other => {
                                return Err(format!("unsupported core export sort 0x{other:02x}"));
                            }
                        };
                        map.insert(name.clone(), val);
                    }
                    self.core_instances.push(map);
                }
                PlanCoreInstance::Instantiate { module_idx, args } => {
                    let prep = self.prepare_core_instantiate(*module_idx, args)?;
                    return Ok(PlanStep::InstantiateCore(prep));
                }
            },
            PlanItem::Export { name, sort, idx } => {
                self.comp_exports.insert(name.clone(), (*sort, *idx));
                // Exports also append to their corresponding index space per Component Model spec.
                match sort {
                    PlanSort::Func => {
                        if let Some(f) = self.comp_funcs.get(*idx as usize).cloned() {
                            self.comp_funcs.push(f);
                        }
                    }
                    PlanSort::Instance => {
                        if let Some(i) = self.comp_instances.get(*idx as usize).cloned() {
                            self.comp_instances.push(i);
                        }
                    }
                    PlanSort::Type => {
                        if let Some(t) = self.comp_types.get(*idx as usize).cloned() {
                            self.comp_types.push(t);
                        }
                    }
                    PlanSort::Core(0x00) => {
                        if let Some(&f) = self.core_funcs.get(*idx as usize) {
                            self.core_funcs.push(f);
                        }
                    }
                    PlanSort::Core(0x01) => {
                        if let Some(&t) = self.core_tables.get(*idx as usize) {
                            self.core_tables.push(t);
                        }
                    }
                    PlanSort::Core(0x02) => {
                        if let Some(&m) = self.core_memories.get(*idx as usize) {
                            self.core_memories.push(m);
                        }
                    }
                    PlanSort::Core(0x03) => {
                        if let Some(&g) = self.core_globals.get(*idx as usize) {
                            self.core_globals.push(g);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(PlanStep::Done)
    }

    fn prepare_core_instantiate(
        &mut self,
        module_idx: u32,
        args: &[(String, u32)],
    ) -> Result<PreparedCoreInstantiate, String> {
        let m_idx = module_idx as usize;
        let wasm = self
            .core_modules_bytes
            .get(m_idx)
            .ok_or_else(|| format!("invalid core module index {module_idx}"))?;
        let meta = scan_core_module(wasm)
            .ok_or_else(|| format!("failed to scan core module {module_idx}"))?;

        let mod_id = if let Some(id) = self.core_modules_compiled[m_idx] {
            id
        } else {
            let id = module_compile(wasm, true)
                .map_err(|st| format!("core module {module_idx} compile failed ({st})"))?;
            self.core_modules_compiled[m_idx] = Some(id);
            id
        };

        let mut arg_map: BTreeMap<&str, u32> = BTreeMap::new();
        for (name, inst_idx) in args {
            arg_map.insert(name.as_str(), *inst_idx);
        }

        let mut req = Vec::with_capacity(64 + meta.imports.len() * 32);
        req.extend_from_slice(&(meta.imports.len() as u32).to_le_bytes());
        for imp in &meta.imports {
            let Some(&inst_idx) = arg_map.get(imp.module.as_str()) else {
                return Err(format!(
                    "missing core instantiate arg `{}` for import `{}`",
                    imp.module, imp.name
                ));
            };
            let inst = self
                .core_instances
                .get(inst_idx as usize)
                .ok_or_else(|| format!("invalid core instance {inst_idx}"))?;
            let &val = inst
                .get(&imp.name)
                .ok_or_else(|| format!("missing core import `{}`::`{}`", imp.module, imp.name))?;
            req.extend_from_slice(&(imp.module.len() as u32).to_le_bytes());
            req.extend_from_slice(imp.module.as_bytes());
            req.extend_from_slice(&(imp.name.len() as u32).to_le_bytes());
            req.extend_from_slice(imp.name.as_bytes());
            let (kind_b, val_u32) = match val {
                CoreExternVal::FuncSlot(s) => (0u8, s),
                CoreExternVal::HostCb(cb) => (1u8, cb),
                CoreExternVal::Memory(m) => (2u8, m),
                CoreExternVal::Table(t) => (3u8, t),
                CoreExternVal::Global(g) => (4u8, g),
            };
            req.extend_from_slice(&[kind_b, 0, 0, 0]);
            req.extend_from_slice(&val_u32.to_le_bytes());
        }

        let export_names = meta.exports.into_iter().map(|e| e.name).collect();
        Ok(PreparedCoreInstantiate {
            module_idx,
            mod_id,
            req,
            export_names,
        })
    }

    pub fn finish_core_instantiate(&mut self, export_names: &[String], raw_exports: &[(u8, u32)]) {
        let mut out = BTreeMap::new();
        for (name, &(kind, id)) in export_names.iter().zip(raw_exports.iter()) {
            let v = match kind {
                0 => CoreExternVal::FuncSlot(id),
                1 => CoreExternVal::Memory(id),
                2 => CoreExternVal::Table(id),
                3 => CoreExternVal::Global(id),
                _ => continue,
            };
            out.insert(name.clone(), v);
        }
        self.core_instances.push(out);
    }

    /// Resolves `(run_core_func_slot, optional_post_return_slot, returns_result)`
    /// without holding a `RefCell` borrow across `module_call`.
    pub fn resolve_run_slots(&self, export_hint: &str) -> Result<(u32, Option<u32>, bool), String> {
        let target_func = self.find_run_func(export_hint)?;
        let CompFunc::Lifted {
            core_func_slot,
            opts,
            returns_result,
        } = target_func
        else {
            return Err("resolved run export is not a lifted core function".to_owned());
        };
        let post_return_slot = opts.post_return.and_then(|pr_idx| {
            match self.core_funcs.get(pr_idx as usize).copied() {
                Some(CoreExternVal::FuncSlot(s)) => Some(s),
                _ => None,
            }
        });
        Ok((core_func_slot, post_return_slot, returns_result))
    }

    fn find_run_func(&self, hint: &str) -> Result<CompFunc, String> {
        if !hint.is_empty() {
            // 1. Direct function export matching explicit `--wasm-func` hint.
            if let Some(&(PlanSort::Func, idx)) = self.comp_exports.get(hint) {
                return self
                    .comp_funcs
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported func idx {idx}"));
            }
            // 2. Explicit `interface#func` export lookup.
            if let Some((iface_hint, func_hint)) = hint.split_once('#') {
                for (name, &(sort, idx)) in &self.comp_exports {
                    if sort == PlanSort::Instance
                        && (name == iface_hint || strip_interface_version(name) == iface_hint)
                        && let Some(CompInstanceVal::Exports(map)) =
                            self.comp_instances.get(idx as usize)
                        && let Some(&(PlanSort::Func, fidx)) = map.get(func_hint)
                        && let Some(f) = self.comp_funcs.get(fidx as usize)
                    {
                        return Ok(f.clone());
                    }
                }
            }
            return Err(format!("component missing export `{hint}`"));
        }
        // Default entry when no explicit `--wasm-func` was given:
        // 1. `wasi:cli/run[@ver]` exported instance containing `"run"` func.
        for (name, &(sort, idx)) in &self.comp_exports {
            if sort == PlanSort::Instance
                && strip_interface_version(name) == "wasi:cli/run"
                && let Some(CompInstanceVal::Exports(map)) = self.comp_instances.get(idx as usize)
                && let Some(&(PlanSort::Func, fidx)) = map.get("run")
                && let Some(f) = self.comp_funcs.get(fidx as usize)
            {
                return Ok(f.clone());
            }
        }
        // 2. Fallback: direct `"run"` function export.
        if let Some(&(PlanSort::Func, idx)) = self.comp_exports.get("run")
            && let Some(f) = self.comp_funcs.get(idx as usize)
        {
            return Ok(f.clone());
        }
        Err("component does not export `wasi:cli/run` or `run`".to_owned())
    }

    // -----------------------------------------------------------------------
    // Dynamic Canonical ABI trampoline dispatch (`cb_id >= COMPONENT_CB_BASE`)
    // -----------------------------------------------------------------------

    pub fn begin_dispatch_lowered(
        &mut self,
        cb_id: u32,
        args: &[CoreVal],
    ) -> Result<DispatchStep, String> {
        let idx = (cb_id - COMPONENT_CB_BASE) as usize;
        let Some(action) = self.lowered.get(idx).cloned() else {
            return Err(format!("unknown component callback id {cb_id}"));
        };
        match action {
            LoweredAction::ResourceNew {
                type_idx,
                dtor_slot,
            } => {
                let rep = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.resources
                    .insert(HostResource::Guest {
                        type_idx,
                        rep,
                        dtor_slot,
                    })
                    .map(|h| DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            LoweredAction::ResourceDrop { type_idx } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let dropped = self.resources.drop_matching(
                    h,
                    |r| matches!(r, HostResource::Guest { type_idx: t, .. } if *t == type_idx),
                )?;
                if let HostResource::Guest {
                    rep,
                    dtor_slot: Some(slot),
                    ..
                } = dropped
                {
                    Ok(DispatchStep::CallDtor { slot, rep })
                } else {
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
            LoweredAction::HostResourceDrop(kind) => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let _ = self.resources.drop_matching(h, |r| {
                    matches!(
                        (kind, r),
                        (HostResourceKind::IoError, HostResource::IoError(_))
                            | (HostResourceKind::Pollable, HostResource::Pollable(_))
                            | (
                                HostResourceKind::InputStream,
                                HostResource::InputStream { .. }
                            )
                            | (
                                HostResourceKind::OutputStream,
                                HostResource::OutputStream { .. }
                            )
                    )
                })?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::ResourceRep { type_idx } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                match self.resources.get(h) {
                    Some(HostResource::Guest {
                        type_idx: t, rep, ..
                    }) if *t == type_idx => Ok(DispatchStep::Done(vec![CoreVal::I32(*rep as i32)])),
                    _ => Err(format!("invalid guest resource handle {h}")),
                }
            }
            LoweredAction::HostCall {
                interface,
                name,
                mem_id,
                realloc_slot,
                encoding,
            } => self.dispatch_wasi_host(
                strip_interface_version(&interface),
                &name,
                mem_id,
                realloc_slot,
                encoding,
                args,
            ),
        }
    }

    fn write_retptr(mem_id: Option<u32>, retptr: u32, bytes: &[u8]) -> Result<(), String> {
        let m = mem_id.ok_or_else(|| "missing canonical memory for retptr write".to_owned())?;
        if !guest_mem_write(m, retptr, bytes) {
            return Err("guest memory write fault at retptr".to_owned());
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Concrete WASI 0.2 host interfaces
    // -----------------------------------------------------------------------

    fn dispatch_wasi_host(
        &mut self,
        iface: &str,
        name: &str,
        mem_id: Option<u32>,
        realloc: Option<u32>,
        encoding: StringEncoding,
        args: &[CoreVal],
    ) -> Result<DispatchStep, String> {
        let a32 = |i: usize| args.get(i).map_or(0u32, |v| v.as_i32() as u32);
        let a64 = |i: usize| args.get(i).map_or(0u64, |v| v.as_i64() as u64);

        match (iface, name) {
            // -- wasi:cli/exit --
            ("wasi:cli/exit", "exit") => {
                // `status: result<_, _>` lowered as i32 (0 = ok -> 0, 1 = err -> 1).
                let status = a32(0);
                self.exit_code = Some(if status == 0 { 0 } else { 1 });
                Err("wasi:cli/exit".to_owned())
            }
            ("wasi:cli/exit", "exit-with-code") => {
                self.exit_code = Some(i32::from(a32(0) as u8));
                Err("wasi:cli/exit-with-code".to_owned())
            }

            // -- wasi:cli/environment --
            ("wasi:cli/environment", "get-arguments") => {
                let m = mem_id.ok_or_else(|| "missing memory for get-arguments".to_owned())?;
                let retptr = a32(0);
                let raw = proc_info_bytes(PROC_INFO_ARGV)
                    .map(|(b, _)| b)
                    .unwrap_or_default();
                let items = split_nul_strings(&raw);
                Ok(DispatchStep::WriteStringListRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    encoding,
                    items,
                })
            }
            ("wasi:cli/environment", "get-environment") => {
                let m = mem_id.ok_or_else(|| "missing memory for get-environment".to_owned())?;
                let retptr = a32(0);
                let raw = proc_info_bytes(PROC_INFO_ENV)
                    .map(|(b, _)| b)
                    .unwrap_or_default();
                let pairs = split_nul_strings(&raw)
                    .into_iter()
                    .map(|entry| match entry.split_once('=') {
                        Some((k, v)) => (k.to_owned(), v.to_owned()),
                        None => (entry, String::new()),
                    })
                    .collect();
                Ok(DispatchStep::WriteStringPairListRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    encoding,
                    pairs,
                })
            }
            ("wasi:cli/environment", "initial-cwd") => {
                let m = mem_id.ok_or_else(|| "missing memory for initial-cwd".to_owned())?;
                let retptr = a32(0);
                let text = proc_info_bytes(PROC_INFO_CWD)
                    .ok()
                    .and_then(|(bytes, _)| String::from_utf8(bytes).ok())
                    .filter(|s| !s.is_empty());
                Ok(DispatchStep::WriteOptionStringRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    encoding,
                    text,
                })
            }

            // -- wasi:cli/stdin, stdout, stderr --
            ("wasi:cli/stdin", "get-stdin") => {
                let h = self.resources.insert(HostResource::InputStream {
                    cap_handle: self.stdio_caps[0],
                    closed: self.stdio_caps[0] == 0,
                })?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            ("wasi:cli/stdout", "get-stdout") => {
                let h = self.resources.insert(HostResource::OutputStream {
                    cap_handle: self.stdio_caps[1],
                    closed: self.stdio_caps[1] == 0,
                })?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            ("wasi:cli/stderr", "get-stderr") => {
                let h = self.resources.insert(HostResource::OutputStream {
                    cap_handle: self.stdio_caps[2],
                    closed: self.stdio_caps[2] == 0,
                })?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }

            // -- wasi:clocks/monotonic-clock --
            ("wasi:clocks/monotonic-clock", "now") => {
                let ns = clock_read_u64(CLOCK_MONOTONIC_NS)
                    .map_err(|_| "monotonic clock read failed".to_owned())?;
                Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
            }
            ("wasi:clocks/monotonic-clock", "resolution") => {
                let ns = clock_read_u64(CLOCK_MONOTONIC_RES).unwrap_or(1);
                Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
            }
            ("wasi:clocks/monotonic-clock", "subscribe-instant") => {
                let when = a64(0);
                let h = self.resources.insert(HostResource::Pollable(
                    PollableKind::MonotonicDeadline(when),
                ))?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            ("wasi:clocks/monotonic-clock", "subscribe-duration") => {
                let dur = a64(0);
                let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
                let h = self.resources.insert(HostResource::Pollable(
                    PollableKind::MonotonicDeadline(now.saturating_add(dur)),
                ))?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }

            // -- wasi:clocks/wall-clock --
            ("wasi:clocks/wall-clock", "now") => {
                let retptr = a32(0);
                let ns = clock_read_u64(CLOCK_REALTIME_NS)
                    .map_err(|_| "wall clock read failed".to_owned())?;
                let secs = ns / 1_000_000_000;
                let nsecs = (ns % 1_000_000_000) as u32;
                let mut ret = [0u8; 16];
                ret[0..8].copy_from_slice(&secs.to_le_bytes());
                ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:clocks/wall-clock", "resolution") => {
                let retptr = a32(0);
                let ns = clock_read_u64(CLOCK_REALTIME_RES).unwrap_or(1);
                let secs = ns / 1_000_000_000;
                let nsecs = (ns % 1_000_000_000) as u32;
                let mut ret = [0u8; 16];
                ret[0..8].copy_from_slice(&secs.to_le_bytes());
                ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }

            // -- wasi:random/random, insecure, insecure-seed --
            ("wasi:random/random", "get-random-u64")
            | ("wasi:random/insecure", "get-insecure-random-u64") => {
                let mut buf = [0u8; 8];
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_RANDOM_BYTES,
                    ptr: buf.as_mut_ptr() as u32,
                    len: 8,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    return Err("random bytes denied".to_owned());
                }
                Ok(DispatchStep::Done(vec![CoreVal::I64(
                    u64::from_le_bytes(buf) as i64,
                )]))
            }
            ("wasi:random/random", "get-random-bytes")
            | ("wasi:random/insecure", "get-insecure-random-bytes") => {
                let m = mem_id.ok_or_else(|| "missing memory for get-random-bytes".to_owned())?;
                let req_len = a64(0);
                if req_len > 16 * 1024 * 1024 {
                    return Err(format!(
                        "get-random-bytes length {req_len} exceeds 16 MiB limit"
                    ));
                }
                let len = req_len as usize;
                let retptr = a32(1);
                let mut out = vec![0u8; len];
                let mut done = 0usize;
                while done < len {
                    let chunk = (len - done).min(MAX_RANDOM_BYTES);
                    let cqe = ring_submit_one(GuestSqe {
                        opcode: OP_RANDOM_BYTES,
                        ptr: out[done..].as_mut_ptr() as u32,
                        len: chunk as u32,
                        ..GuestSqe::default()
                    });
                    if cqe.status < 0 {
                        return Err("random bytes denied".to_owned());
                    }
                    done += chunk;
                }
                Ok(DispatchStep::WriteBytesRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    bytes: out,
                })
            }
            ("wasi:random/insecure-seed", "insecure-seed") => {
                let retptr = a32(0);
                let mut buf = [0u8; 16];
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_RANDOM_BYTES,
                    ptr: buf.as_mut_ptr() as u32,
                    len: 16,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    return Err("random bytes denied".to_owned());
                }
                Self::write_retptr(mem_id, retptr, &buf)?;
                Ok(DispatchStep::Done(Vec::new()))
            }

            // -- wasi:cli/terminal-* --
            ("wasi:cli/terminal-stdin", "get-terminal-stdin")
            | ("wasi:cli/terminal-stdout", "get-terminal-stdout")
            | ("wasi:cli/terminal-stderr", "get-terminal-stderr") => {
                // Report `None` (`option<own<terminal-*>>`) as no raw TTY control is exposed.
                let retptr = a32(0);
                Self::write_retptr(mem_id, retptr, &[0u8; 8])?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:cli/terminal-input", "[resource-drop]terminal-input")
            | ("wasi:cli/terminal-output", "[resource-drop]terminal-output") => {
                Ok(DispatchStep::Done(Vec::new()))
            }

            // -- wasi:io/error --
            ("wasi:io/error", "[method]error.to-debug-string") => {
                let m = mem_id.ok_or_else(|| "missing memory for to-debug-string".to_owned())?;
                let h = a32(0);
                let retptr = a32(1);
                let msg = match self.resources.get(h) {
                    Some(HostResource::IoError(s)) => s.clone(),
                    _ => return Err(format!("invalid error handle {h}")),
                };
                Ok(DispatchStep::WriteStringRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    encoding,
                    text: msg,
                })
            }
            ("wasi:io/error", "[resource-drop]error") => {
                let h = a32(0);
                let _ = self
                    .resources
                    .drop_matching(h, |r| matches!(r, HostResource::IoError(_)))?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/poll", "[resource-drop]pollable") => {
                let h = a32(0);
                let _ = self
                    .resources
                    .drop_matching(h, |r| matches!(r, HostResource::Pollable(_)))?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[resource-drop]input-stream") => {
                let h = a32(0);
                let _ = self
                    .resources
                    .drop_matching(h, |r| matches!(r, HostResource::InputStream { .. }))?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[resource-drop]output-stream") => {
                let h = a32(0);
                let _ = self
                    .resources
                    .drop_matching(h, |r| matches!(r, HostResource::OutputStream { .. }))?;
                Ok(DispatchStep::Done(Vec::new()))
            }

            // -- wasi:io/poll --
            ("wasi:io/poll", "[method]pollable.ready") => {
                let h = a32(0);
                let ready = self.pollable_is_ready(h)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(ready))]))
            }
            ("wasi:io/poll", "[method]pollable.block") => {
                let h = a32(0);
                let _ = self.poll_handles(&[h])?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/poll", "poll") => {
                let m = mem_id.ok_or_else(|| "missing memory for poll".to_owned())?;
                let list_ptr = a32(0);
                let list_len = a32(1) as usize;
                let retptr = a32(2);
                if list_len == 0 || list_len > 256 {
                    return Err("invalid pollable list length".to_owned());
                }
                let mut raw = vec![0u8; list_len * 4];
                if !guest_mem_read(m, list_ptr, &mut raw) {
                    return Err("guest memory read fault in poll".to_owned());
                }
                let handles: Vec<u32> = (0..list_len)
                    .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                    .collect();
                let ready_indices = self.poll_handles(&handles)?;
                Ok(DispatchStep::WriteU32ListRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    items: ready_indices,
                })
            }

            // -- wasi:io/streams --
            ("wasi:io/streams", "[method]input-stream.read")
            | ("wasi:io/streams", "[method]input-stream.blocking-read") => {
                let m = mem_id.ok_or_else(|| "missing memory for input-stream.read".to_owned())?;
                let h = a32(0);
                let max_len = a64(1).min(MAX_IO_CHUNK_BYTES as u64) as usize;
                let retptr = a32(2);
                let is_blocking = name == "[method]input-stream.blocking-read";
                let (cap_handle, closed) = match self.resources.get(h) {
                    Some(HostResource::InputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid input-stream handle {h}")),
                };
                if closed {
                    let mut ret = [0u8; 12];
                    ret[0] = 1; // Err
                    ret[4] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if max_len == 0
                    || (!is_blocking
                        && !Self::fd_poll_ready_now(
                            cap_handle,
                            IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                        ))
                {
                    return Ok(DispatchStep::WriteOkBytesRetptr {
                        mem_id: m,
                        realloc,
                        retptr,
                        bytes: Vec::new(),
                    });
                }
                let mut buf = vec![0u8; max_len];
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_READ,
                    flags: 0,
                    handle: cap_handle,
                    ptr: buf.as_mut_ptr() as u32,
                    len: max_len as u32,
                    arg: u64::MAX,
                    user_data: 0,
                });
                let mut ret = [0u8; 12];
                if cqe.status < 0 {
                    let err_h = self
                        .resources
                        .insert(HostResource::IoError(format!("read error {}", cqe.status)))?;
                    ret[0] = 1; // Err
                    ret[4] = 0; // stream-error::last-operation-failed
                    ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    Ok(DispatchStep::Done(Vec::new()))
                } else if cqe.status == 0 {
                    if let Some(HostResource::InputStream { closed, .. }) =
                        self.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    ret[0] = 1; // Err
                    ret[4] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    Ok(DispatchStep::Done(Vec::new()))
                } else {
                    let n = cqe.status as usize;
                    buf.truncate(n);
                    Ok(DispatchStep::WriteOkBytesRetptr {
                        mem_id: m,
                        realloc,
                        retptr,
                        bytes: buf,
                    })
                }
            }
            ("wasi:io/streams", "[method]input-stream.skip")
            | ("wasi:io/streams", "[method]input-stream.blocking-skip") => {
                let h = a32(0);
                let max_len = a64(1).min(MAX_IO_CHUNK_BYTES as u64) as usize;
                let retptr = a32(2);
                let is_blocking = name == "[method]input-stream.blocking-skip";
                let (cap_handle, closed) = match self.resources.get(h) {
                    Some(HostResource::InputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid input-stream handle {h}")),
                };
                let mut ret = [0u8; 16];
                if closed {
                    ret[0] = 1;
                    ret[8] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if max_len == 0
                    || (!is_blocking
                        && !Self::fd_poll_ready_now(
                            cap_handle,
                            IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                        ))
                {
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let mut buf = vec![0u8; max_len];
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_READ,
                    flags: 0,
                    handle: cap_handle,
                    ptr: buf.as_mut_ptr() as u32,
                    len: max_len as u32,
                    arg: u64::MAX,
                    user_data: 0,
                });
                if cqe.status < 0 {
                    let err_h = self
                        .resources
                        .insert(HostResource::IoError(format!("skip error {}", cqe.status)))?;
                    ret[0] = 1;
                    ret[8] = 0; // last-operation-failed
                    ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                } else if cqe.status == 0 {
                    if let Some(HostResource::InputStream { closed, .. }) =
                        self.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    ret[0] = 1;
                    ret[8] = 1; // closed
                } else {
                    ret[0] = 0; // Ok(u64)
                    ret[8..16].copy_from_slice(&(cqe.status as u64).to_le_bytes());
                }
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]input-stream.subscribe") => {
                let h = a32(0);
                let kind = match self.resources.get(h) {
                    Some(HostResource::InputStream {
                        cap_handle,
                        closed: false,
                    }) => PollableKind::FdReady {
                        cap_handle: *cap_handle,
                        mask: IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                    },
                    Some(HostResource::InputStream { closed: true, .. }) => {
                        PollableKind::AlwaysReady
                    }
                    _ => return Err(format!("invalid input-stream handle {h}")),
                };
                let ph = self.resources.insert(HostResource::Pollable(kind))?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
            }
            ("wasi:io/streams", "[method]output-stream.check-write") => {
                let h = a32(0);
                let retptr = a32(1);
                let closed = match self.resources.get(h) {
                    Some(HostResource::OutputStream { closed, .. }) => *closed,
                    _ => return Err(format!("invalid output-stream handle {h}")),
                };
                let mut ret = [0u8; 16];
                if closed {
                    ret[0] = 1; // Err
                    ret[8] = 1; // stream-error::closed
                } else {
                    ret[0] = 0; // Ok(u64)
                    ret[8..16].copy_from_slice(&(65_536u64).to_le_bytes());
                }
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]output-stream.write")
            | ("wasi:io/streams", "[method]output-stream.blocking-write-and-flush") => {
                let m =
                    mem_id.ok_or_else(|| "missing memory for output-stream.write".to_owned())?;
                let h = a32(0);
                let ptr = a32(1);
                let len = a32(2) as usize;
                let retptr = a32(3);
                let (cap_handle, closed) = match self.resources.get(h) {
                    Some(HostResource::OutputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid output-stream handle {h}")),
                };
                let mut ret = [0u8; 12];
                if closed {
                    ret[0] = 1;
                    ret[4] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let mut buf = vec![0u8; len.min(MAX_IO_CHUNK_BYTES)];
                let mut offset = 0usize;
                while offset < len {
                    let chunk_len = (len - offset).min(buf.len());
                    let Some(guest_ptr) = ptr.checked_add(offset as u32) else {
                        return Err("guest pointer overflow in output-stream.write".to_owned());
                    };
                    if !guest_mem_read(m, guest_ptr, &mut buf[..chunk_len]) {
                        return Err("guest memory read fault in output-stream.write".to_owned());
                    }
                    let mut written = 0usize;
                    while written < chunk_len {
                        let cqe = ring_submit_one(GuestSqe {
                            opcode: OP_FS_WRITE,
                            flags: 0,
                            handle: cap_handle,
                            ptr: buf[written..].as_ptr() as u32,
                            len: (chunk_len - written) as u32,
                            arg: u64::MAX,
                            user_data: 0,
                        });
                        if cqe.status < 0 {
                            let err_h = self.resources.insert(HostResource::IoError(format!(
                                "write error {}",
                                cqe.status
                            )))?;
                            ret[0] = 1;
                            ret[4] = 0; // last-operation-failed
                            ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                            Self::write_retptr(mem_id, retptr, &ret)?;
                            return Ok(DispatchStep::Done(Vec::new()));
                        }
                        if cqe.status == 0 {
                            if let Some(HostResource::OutputStream { closed, .. }) =
                                self.resources.get_mut(h)
                            {
                                *closed = true;
                            }
                            ret[0] = 1;
                            ret[4] = 1; // stream-error::closed
                            Self::write_retptr(mem_id, retptr, &ret)?;
                            return Ok(DispatchStep::Done(Vec::new()));
                        }
                        written += cqe.status as usize;
                    }
                    offset += chunk_len;
                }
                // Ok(()) => ret[0] == 0
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]output-stream.write-zeroes")
            | ("wasi:io/streams", "[method]output-stream.blocking-write-zeroes-and-flush") => {
                let h = a32(0);
                let mut rem = a64(1);
                let retptr = a32(2);
                let (cap_handle, closed) = match self.resources.get(h) {
                    Some(HostResource::OutputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid output-stream handle {h}")),
                };
                let mut ret = [0u8; 12];
                if closed {
                    ret[0] = 1;
                    ret[4] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let zeros = [0u8; 4096];
                while rem > 0 {
                    let chunk = rem.min(zeros.len() as u64) as usize;
                    let cqe = ring_submit_one(GuestSqe {
                        opcode: OP_FS_WRITE,
                        flags: 0,
                        handle: cap_handle,
                        ptr: zeros.as_ptr() as u32,
                        len: chunk as u32,
                        arg: u64::MAX,
                        user_data: 0,
                    });
                    if cqe.status < 0 {
                        let err_h = self
                            .resources
                            .insert(HostResource::IoError(format!("write error {}", cqe.status)))?;
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                        Self::write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    if cqe.status == 0 {
                        if let Some(HostResource::OutputStream { closed, .. }) =
                            self.resources.get_mut(h)
                        {
                            *closed = true;
                        }
                        ret[0] = 1;
                        ret[4] = 1;
                        Self::write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    rem = rem.saturating_sub(cqe.status as u64);
                }
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]output-stream.splice")
            | ("wasi:io/streams", "[method]output-stream.blocking-splice") => {
                let out_h = a32(0);
                let in_h = a32(1);
                let max_len = a64(2).min(MAX_IO_CHUNK_BYTES as u64) as usize;
                let retptr = a32(3);
                let is_blocking = name == "[method]output-stream.blocking-splice";
                let (out_cap, out_closed) = match self.resources.get(out_h) {
                    Some(HostResource::OutputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid output-stream handle {out_h}")),
                };
                let (in_cap, in_closed) = match self.resources.get(in_h) {
                    Some(HostResource::InputStream { cap_handle, closed }) => {
                        (*cap_handle, *closed)
                    }
                    _ => return Err(format!("invalid input-stream handle {in_h}")),
                };
                let mut ret = [0u8; 16];
                if out_closed || in_closed {
                    ret[0] = 1;
                    ret[8] = 1; // stream-error::closed
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if max_len == 0
                    || (!is_blocking
                        && !Self::fd_poll_ready_now(
                            in_cap,
                            IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                        ))
                {
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let mut buf = vec![0u8; max_len];
                let rcqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_READ,
                    flags: 0,
                    handle: in_cap,
                    ptr: buf.as_mut_ptr() as u32,
                    len: max_len as u32,
                    arg: u64::MAX,
                    user_data: 0,
                });
                if rcqe.status < 0 {
                    let err_h = self
                        .resources
                        .insert(HostResource::IoError(format!("read error {}", rcqe.status)))?;
                    ret[0] = 1;
                    ret[8] = 0;
                    ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if rcqe.status == 0 {
                    if let Some(HostResource::InputStream { closed, .. }) =
                        self.resources.get_mut(in_h)
                    {
                        *closed = true;
                    }
                    ret[0] = 1;
                    ret[8] = 1;
                    Self::write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let nread = rcqe.status as usize;
                let mut written = 0usize;
                while written < nread {
                    let wcqe = ring_submit_one(GuestSqe {
                        opcode: OP_FS_WRITE,
                        flags: 0,
                        handle: out_cap,
                        ptr: buf[written..].as_ptr() as u32,
                        len: (nread - written) as u32,
                        arg: u64::MAX,
                        user_data: 0,
                    });
                    if wcqe.status < 0 {
                        let err_h = self.resources.insert(HostResource::IoError(format!(
                            "write error {}",
                            wcqe.status
                        )))?;
                        ret[0] = 1;
                        ret[8] = 0;
                        ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                        Self::write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    if wcqe.status == 0 {
                        if let Some(HostResource::OutputStream { closed, .. }) =
                            self.resources.get_mut(out_h)
                        {
                            *closed = true;
                        }
                        ret[0] = 1;
                        ret[8] = 1;
                        Self::write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    written += wcqe.status as usize;
                }
                ret[0] = 0;
                ret[8..16].copy_from_slice(&(written as u64).to_le_bytes());
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]output-stream.flush")
            | ("wasi:io/streams", "[method]output-stream.blocking-flush") => {
                let h = a32(0);
                let retptr = a32(1);
                let closed = match self.resources.get(h) {
                    Some(HostResource::OutputStream { closed, .. }) => *closed,
                    _ => return Err(format!("invalid output-stream handle {h}")),
                };
                let mut ret = [0u8; 12];
                if closed {
                    ret[0] = 1;
                    ret[4] = 1;
                }
                Self::write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            ("wasi:io/streams", "[method]output-stream.subscribe") => {
                let h = a32(0);
                let kind = match self.resources.get(h) {
                    Some(HostResource::OutputStream {
                        cap_handle,
                        closed: false,
                    }) => PollableKind::FdReady {
                        cap_handle: *cap_handle,
                        mask: IO_POLL_OUT | IO_POLL_HUP | IO_POLL_ERR,
                    },
                    Some(HostResource::OutputStream { closed: true, .. }) => {
                        PollableKind::AlwaysReady
                    }
                    _ => return Err(format!("invalid output-stream handle {h}")),
                };
                let ph = self.resources.insert(HostResource::Pollable(kind))?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
            }
            _ => Err(format!(
                "unsupported WASI Component interface `{iface}::{name}`"
            )),
        }
    }

    fn fd_poll_ready_now(cap_handle: u32, mask: u16) -> bool {
        // Race OP_IO_POLL against a 0-ns timeout for non-blocking readiness check.
        let sqes = [
            GuestSqe {
                opcode: OP_IO_POLL,
                flags: mask,
                handle: cap_handle,
                user_data: 1,
                ..GuestSqe::default()
            },
            GuestSqe {
                opcode: OP_TIMEOUT,
                arg: 0,
                user_data: 2,
                ..GuestSqe::default()
            },
        ];
        let mut cqes = [GuestCqe::default(); 4];
        let n = ring_enter(&sqes, &mut cqes, 1);
        let mut fd_ready = false;
        let mut got1 = false;
        let mut got2 = false;
        if n > 0 {
            for c in &cqes[..n as usize] {
                if c.user_data == 1 {
                    got1 = true;
                    fd_ready = c.status >= 0;
                } else if c.user_data == 2 {
                    got2 = true;
                }
            }
        }
        if !got1 {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_CANCEL,
                arg: 1,
                user_data: 99,
                ..GuestSqe::default()
            });
            let mut drain = [GuestCqe::default(); 4];
            let _ = ring_enter(&[], &mut drain, 1);
        }
        if !got2 {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_CANCEL,
                arg: 2,
                user_data: 98,
                ..GuestSqe::default()
            });
            let mut drain = [GuestCqe::default(); 4];
            let _ = ring_enter(&[], &mut drain, 1);
        }
        fd_ready
    }

    fn pollable_is_ready(&self, handle: u32) -> Result<bool, String> {
        let Some(HostResource::Pollable(kind)) = self.resources.get(handle) else {
            return Err(format!("invalid pollable handle {handle}"));
        };
        match *kind {
            PollableKind::AlwaysReady => Ok(true),
            PollableKind::MonotonicDeadline(deadline) => {
                let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
                Ok(now >= deadline)
            }
            PollableKind::FdReady { cap_handle, mask } => {
                Ok(Self::fd_poll_ready_now(cap_handle, mask))
            }
        }
    }

    fn poll_handles(&self, handles: &[u32]) -> Result<Vec<u32>, String> {
        let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
        let mut ready = Vec::new();
        let mut sqes = Vec::new();
        let mut slot_to_idx = Vec::new();

        for (i, &h) in handles.iter().enumerate() {
            let Some(HostResource::Pollable(kind)) = self.resources.get(h) else {
                return Err(format!("invalid pollable handle {h}"));
            };
            match *kind {
                PollableKind::AlwaysReady => ready.push(i as u32),
                PollableKind::MonotonicDeadline(dl) => {
                    if now >= dl {
                        ready.push(i as u32);
                    } else {
                        let ud = (slot_to_idx.len() + 1) as u64;
                        slot_to_idx.push(i as u32);
                        sqes.push(GuestSqe {
                            opcode: OP_TIMEOUT,
                            arg: dl - now,
                            user_data: ud,
                            ..GuestSqe::default()
                        });
                    }
                }
                PollableKind::FdReady { cap_handle, mask } => {
                    let ud = (slot_to_idx.len() + 1) as u64;
                    slot_to_idx.push(i as u32);
                    sqes.push(GuestSqe {
                        opcode: OP_IO_POLL,
                        flags: mask,
                        handle: cap_handle,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                }
            }
        }
        if !ready.is_empty() || sqes.is_empty() {
            return Ok(ready);
        }

        let mut cqes = vec![GuestCqe::default(); sqes.len()];
        let n = ring_enter(&sqes, &mut cqes, 1);
        if n < 0 {
            return Err("ring_enter failed during poll".to_owned());
        }
        let mut done = vec![false; sqes.len()];
        for c in &cqes[..n as usize] {
            if c.user_data >= 1 && (c.user_data as usize) <= slot_to_idx.len() {
                let s = (c.user_data - 1) as usize;
                if !done[s] {
                    done[s] = true;
                    ready.push(slot_to_idx[s]);
                }
            }
        }
        // Cancel and reap remaining in-flight poll ops cleanly.
        let mut cancels = Vec::new();
        for (s, &d) in done.iter().enumerate() {
            if !d {
                cancels.push(GuestSqe {
                    opcode: OP_CANCEL,
                    arg: (s + 1) as u64,
                    user_data: 0x8000_0000 + s as u64,
                    ..GuestSqe::default()
                });
            }
        }
        if !cancels.is_empty() {
            let mut drain = vec![GuestCqe::default(); cancels.len() * 2 + 4];
            let k = ring_enter(&cancels, &mut drain, cancels.len() as u32);
            let mut rem = done.iter().filter(|&&d| !d).count();
            if k > 0 {
                for c in &drain[..k as usize] {
                    if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                        let s = (c.user_data - 1) as usize;
                        if !done[s] {
                            done[s] = true;
                            rem = rem.saturating_sub(1);
                        }
                    }
                }
            }
            while rem > 0 {
                let k2 = ring_enter(&[], &mut drain, 1);
                if k2 <= 0 {
                    break;
                }
                for c in &drain[..k2 as usize] {
                    if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                        let s = (c.user_data - 1) as usize;
                        if !done[s] {
                            done[s] = true;
                            rem = rem.saturating_sub(1);
                        }
                    }
                }
            }
        }
        Ok(ready)
    }
}

fn cabi_alloc(realloc_slot: Option<u32>, align: u32, size: u32) -> Result<u32, String> {
    let align = align.max(1);
    if size == 0 {
        return Ok(align);
    }
    let slot = realloc_slot.ok_or_else(|| "missing cabi_realloc in canon lower".to_owned())?;
    let vals = module_call(
        slot,
        &[
            CoreVal::I32(0),
            CoreVal::I32(0),
            CoreVal::I32(align as i32),
            CoreVal::I32(size as i32),
        ],
    )
    .map_err(|cqe| format!("cabi_realloc trapped ({})", cqe.status))?;
    let ptr = vals.first().map_or(0u32, |v| v.as_i32() as u32);
    if ptr == 0 || !ptr.is_multiple_of(align) {
        return Err("cabi_realloc returned null or misaligned pointer".to_owned());
    }
    Ok(ptr)
}

fn write_cabi_bytes(
    mem_id: u32,
    realloc_slot: Option<u32>,
    bytes: &[u8],
) -> Result<(u32, u32), String> {
    let len = bytes.len() as u32;
    let ptr = cabi_alloc(realloc_slot, 1, len)?;
    if !bytes.is_empty() && !guest_mem_write(mem_id, ptr, bytes) {
        return Err("guest memory write fault in canonical ABI".to_owned());
    }
    Ok((ptr, len))
}

fn write_cabi_string(
    mem_id: u32,
    realloc_slot: Option<u32>,
    encoding: StringEncoding,
    s: &str,
) -> Result<(u32, u32), String> {
    match encoding {
        StringEncoding::Utf8 => write_cabi_bytes(mem_id, realloc_slot, s.as_bytes()),
        StringEncoding::Utf16 => {
            let units: Vec<u16> = s.encode_utf16().collect();
            let byte_len =
                u32::try_from(units.len().checked_mul(2).ok_or("UTF-16 string overflow")?)
                    .map_err(|_| "UTF-16 string overflow".to_owned())?;
            let ptr = cabi_alloc(realloc_slot, 2, byte_len)?;
            let mut raw = Vec::with_capacity(byte_len as usize);
            for u in &units {
                raw.extend_from_slice(&u.to_le_bytes());
            }
            if !raw.is_empty() && !guest_mem_write(mem_id, ptr, &raw) {
                return Err("guest memory write fault in UTF-16 string".to_owned());
            }
            Ok((ptr, units.len() as u32))
        }
        StringEncoding::Latin1Utf16 => {
            if s.chars().all(|c| (c as u32) <= 0xFF) {
                let latin1: Vec<u8> = s.chars().map(|c| c as u8).collect();
                write_cabi_bytes(mem_id, realloc_slot, &latin1)
            } else {
                let units: Vec<u16> = s.encode_utf16().collect();
                if units.len() > 0x7FFF_FFFF {
                    return Err("latin1+utf16 string exceeds maximum length".to_owned());
                }
                let byte_len = (units.len() * 2) as u32;
                let ptr = cabi_alloc(realloc_slot, 2, byte_len)?;
                let mut raw = Vec::with_capacity(byte_len as usize);
                for u in &units {
                    raw.extend_from_slice(&u.to_le_bytes());
                }
                if !raw.is_empty() && !guest_mem_write(mem_id, ptr, &raw) {
                    return Err("guest memory write fault in latin1+utf16 string".to_owned());
                }
                Ok((ptr, (units.len() as u32) | 0x8000_0000))
            }
        }
    }
}

/// Executes any deferred `module_call` (`dtor` or `cabi_realloc`) outside of
/// `ACTIVE`'s `RefCell` borrow so re-entrant guest calls never conflict.
pub fn finish_dispatch_step(step: DispatchStep) -> Result<Vec<CoreVal>, String> {
    match step {
        DispatchStep::Done(vals) => Ok(vals),
        DispatchStep::CallDtor { slot, rep } => {
            module_call(slot, &[CoreVal::I32(rep as i32)])
                .map_err(|cqe| format!("resource destructor trapped ({})", cqe.status))?;
            Ok(Vec::new())
        }
        DispatchStep::WriteBytesRetptr {
            mem_id,
            realloc,
            retptr,
            bytes,
        } => {
            let (p, l) = write_cabi_bytes(mem_id, realloc, &bytes)?;
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&p.to_le_bytes());
            ret[4..8].copy_from_slice(&l.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteOkBytesRetptr {
            mem_id,
            realloc,
            retptr,
            bytes,
        } => {
            let (p, l) = write_cabi_bytes(mem_id, realloc, &bytes)?;
            let mut ret = [0u8; 12];
            ret[0] = 0; // Ok
            ret[4..8].copy_from_slice(&p.to_le_bytes());
            ret[8..12].copy_from_slice(&l.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            text,
        } => {
            let (p, l) = write_cabi_string(mem_id, realloc, encoding, &text)?;
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&p.to_le_bytes());
            ret[4..8].copy_from_slice(&l.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteOptionStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            text,
        } => {
            let mut ret = [0u8; 12];
            if let Some(s) = text {
                let (p, l) = write_cabi_string(mem_id, realloc, encoding, &s)?;
                ret[0] = 1; // Some
                ret[4..8].copy_from_slice(&p.to_le_bytes());
                ret[8..12].copy_from_slice(&l.to_le_bytes());
            }
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteStringListRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            items,
        } => {
            let mut pairs = Vec::with_capacity(items.len() * 8);
            for s in &items {
                let (p, l) = write_cabi_string(mem_id, realloc, encoding, s)?;
                pairs.extend_from_slice(&p.to_le_bytes());
                pairs.extend_from_slice(&l.to_le_bytes());
            }
            let list_ptr = cabi_alloc(realloc, 4, pairs.len() as u32)?;
            if !pairs.is_empty() && !guest_mem_write(mem_id, list_ptr, &pairs) {
                return Err("guest memory write fault".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&list_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(items.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteStringPairListRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            pairs,
        } => {
            let mut tuples = Vec::with_capacity(pairs.len() * 16);
            for (k, v) in &pairs {
                let (kp, kl) = write_cabi_string(mem_id, realloc, encoding, k)?;
                let (vp, vl) = write_cabi_string(mem_id, realloc, encoding, v)?;
                tuples.extend_from_slice(&kp.to_le_bytes());
                tuples.extend_from_slice(&kl.to_le_bytes());
                tuples.extend_from_slice(&vp.to_le_bytes());
                tuples.extend_from_slice(&vl.to_le_bytes());
            }
            let list_ptr = cabi_alloc(realloc, 4, tuples.len() as u32)?;
            if !tuples.is_empty() && !guest_mem_write(mem_id, list_ptr, &tuples) {
                return Err("guest memory write fault".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&list_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(pairs.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteU32ListRetptr {
            mem_id,
            realloc,
            retptr,
            items,
        } => {
            let mut out_bytes = Vec::with_capacity(items.len() * 4);
            for idx in &items {
                out_bytes.extend_from_slice(&idx.to_le_bytes());
            }
            let out_ptr = cabi_alloc(realloc, 4, out_bytes.len() as u32)?;
            if !out_bytes.is_empty() && !guest_mem_write(mem_id, out_ptr, &out_bytes) {
                return Err("guest memory write fault in poll".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&out_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(items.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
    }
}

fn split_nul_strings(raw: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == 0 {
            if let Ok(s) = core::str::from_utf8(&raw[start..i]) {
                out.push(s.to_owned());
            }
            start = i + 1;
        }
    }
    out
}
