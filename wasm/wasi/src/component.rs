//! Component Model `SHCP` v3 execution engine supporting nested component
//! instantiation, `AliasTarget::Outer`, component `start`, Component Model
//! Async, and full cross-component Canonical ABI marshaling.

use std::collections::BTreeMap;

use crate::async_abi::{
    AsyncLiftedTarget, AsyncState, BLOCKED, CallerResultSink, GuestIoBuf, SUBTASK_RETURNED,
    YIELD_TAG_SYNC_FUTURE_READ, YIELD_TAG_SYNC_FUTURE_WRITE, YIELD_TAG_SYNC_STREAM_READ,
    YIELD_TAG_SYNC_STREAM_WRITE, YIELD_TAG_SYNC_SUBTASK_CANCEL, YIELD_TAG_SYNC_SUBTASK_WAIT,
    YIELD_TAG_WAIT_SET, YIELD_TAG_YIELD, lower_error_context_debug_message, pack_subtask_start,
};
use crate::canon::{
    BorrowGuard, CanonVal, LiftCtx, LowerCtx, MAX_FLAT_ASYNC_PARAMS, ResolvedFuncType,
    ResolvedType, cabi_alloc, flatten_params, lift_async_lowered_call_args,
    lift_lifted_call_result, lift_lowered_call_args, lift_task_return_value,
    lower_lifted_call_params, lower_lowered_call_result, read_cabi_string_budgeted,
    resolve_func_type, resolve_val_type, size_align, store_flat_result_to_mem,
    unpack_async_indirect_params_to_flat, validate_and_borrow_resources, validate_return_resource,
    write_cabi_bytes, write_cabi_string,
};
use crate::core_scan::scan_core_module;
use crate::host::{CoreVal, guest_mem_write, module_call, module_compile, proc_stdio_handles};
use crate::plan::{
    DecodedPlan, HostResourceKind, PlanAliasTarget, PlanCanon, PlanCompInstance, PlanComponent,
    PlanCoreInstance, PlanInstanceDecl, PlanItem, PlanSort, PlanType, PlanValType, StringEncoding,
};
use crate::preview1::PreopenSpec;
use crate::resources::{HostResource, ResourceTable};
use crate::wasi_core::dispatch_wasi_core;

/// Callback IDs `>= COMPONENT_CB_BASE` route `__sho_wasm_js_import` to `ComponentRuntime`.
pub const COMPONENT_CB_BASE: u32 = 1024;

const MAX_SCOPES: usize = 256;

/// Strips `@semver` suffix from a WIT interface name (e.g., `"wasi:cli/stdout@0.2.3"` -> `"wasi:cli/stdout"`).
pub fn strip_interface_version(iface: &str) -> &str {
    iface.split('@').next().unwrap_or(iface)
}

fn map_host_resource(iface: &str, name: &str) -> Option<HostResourceKind> {
    match (strip_interface_version(iface), name) {
        ("wasi:io/error", "error") => Some(HostResourceKind::IoError),
        ("wasi:io/poll", "pollable") => Some(HostResourceKind::Pollable),
        ("wasi:io/streams", "input-stream") => Some(HostResourceKind::InputStream),
        ("wasi:io/streams", "output-stream") => Some(HostResourceKind::OutputStream),
        ("wasi:filesystem/types", "descriptor") => Some(HostResourceKind::Descriptor),
        ("wasi:filesystem/types", "directory-entry-stream") => {
            Some(HostResourceKind::DirectoryEntryStream)
        }
        ("wasi:sockets/network", "network") => Some(HostResourceKind::Network),
        ("wasi:sockets/tcp", "tcp-socket") | ("wasi:sockets/types", "tcp-socket") => {
            Some(HostResourceKind::TcpSocket)
        }
        ("wasi:sockets/udp", "udp-socket") | ("wasi:sockets/types", "udp-socket") => {
            Some(HostResourceKind::UdpSocket)
        }
        ("wasi:sockets/udp", "incoming-datagram-stream") => {
            Some(HostResourceKind::IncomingDatagramStream)
        }
        ("wasi:sockets/udp", "outgoing-datagram-stream") => {
            Some(HostResourceKind::OutgoingDatagramStream)
        }
        ("wasi:sockets/ip-name-lookup", "resolve-address-stream") => {
            Some(HostResourceKind::ResolveAddressStream)
        }
        ("wasi:http/types", "fields") => Some(HostResourceKind::HttpFields),
        ("wasi:http/types", "incoming-request") => Some(HostResourceKind::HttpIncomingRequest),
        ("wasi:http/types", "outgoing-request") => Some(HostResourceKind::HttpOutgoingRequest),
        ("wasi:http/types", "request-options") => Some(HostResourceKind::HttpRequestOptions),
        ("wasi:http/types", "response-outparam") => Some(HostResourceKind::HttpResponseOutparam),
        ("wasi:http/types", "incoming-response") => Some(HostResourceKind::HttpIncomingResponse),
        ("wasi:http/types", "outgoing-response") => Some(HostResourceKind::HttpOutgoingResponse),
        ("wasi:http/types", "incoming-body") => Some(HostResourceKind::HttpIncomingBody),
        ("wasi:http/types", "outgoing-body") => Some(HostResourceKind::HttpOutgoingBody),
        ("wasi:http/types", "future-trailers") => Some(HostResourceKind::HttpFutureTrailers),
        ("wasi:http/types", "future-incoming-response") => {
            Some(HostResourceKind::HttpFutureIncomingResponse)
        }
        ("wasi:http/types", "request") => Some(HostResourceKind::HttpRequest),
        ("wasi:http/types", "response") => Some(HostResourceKind::HttpResponse),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum CoreExternVal {
    FuncSlot(u32),
    HostCb(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CoreModuleRef {
    owner_scope: usize,
    mod_idx: u32,
}

#[derive(Clone, Copy, Debug)]
struct CompRef {
    owner_scope: usize,
    comp_idx: u32,
}

#[derive(Clone, Debug)]
struct LiftedFunc {
    scope_idx: usize,
    core_func_slot: u32,
    callback_slot: Option<u32>,
    is_async: bool,
    mem_id: Option<u32>,
    realloc_slot: Option<u32>,
    post_return_slot: Option<u32>,
    encoding: StringEncoding,
    sig: ResolvedFuncType,
    returns_result: bool,
}

#[derive(Clone, Debug)]
enum CompFunc {
    Host {
        interface: String,
        name: String,
        sig: Option<ResolvedFuncType>,
    },
    Lifted(Box<LiftedFunc>),
}

#[derive(Clone, Debug)]
enum CompInstanceVal {
    HostInterface {
        name: String,
        func_sigs: BTreeMap<String, ResolvedFuncType>,
        type_exports: BTreeMap<String, PlanType>,
    },
    Exports {
        owner_scope: usize,
        entries: BTreeMap<String, (PlanSort, u32)>,
    },
}

#[derive(Clone, Debug)]
enum BoundExtern {
    CoreModule(CoreModuleRef),
    Func(CompFunc),
    Value(CanonVal),
    Type(PlanType),
    Component(CompRef),
    Instance(CompInstanceVal),
}

#[derive(Clone, Debug)]
enum LoweredAction {
    HostCall {
        interface: String,
        name: String,
        sig: Option<ResolvedFuncType>,
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
    },
    CrossCall {
        callee: Box<LiftedFunc>,
        caller_mem_id: Option<u32>,
        caller_realloc_slot: Option<u32>,
        caller_encoding: StringEncoding,
        caller_async: bool,
    },
    ResourceNew {
        type_id: u32,
        dtor_slot: Option<u32>,
    },
    ResourceDrop {
        type_id: u32,
    },
    HostResourceDrop(HostResourceKind),
    ResourceRep {
        type_id: u32,
    },
    TaskCancel,
    SubtaskCancel {
        is_async: bool,
    },
    TaskReturn {
        result_ty: Option<ResolvedType>,
        mem_id: Option<u32>,
        encoding: StringEncoding,
    },
    ContextGet {
        slot: u32,
    },
    ContextSet {
        slot: u32,
    },
    ThreadYield,
    SubtaskDrop,
    StreamNew {
        elem_ty: Option<ResolvedType>,
    },
    StreamRead {
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
    },
    StreamWrite {
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
    },
    StreamCancelRead,
    StreamCancelWrite,
    StreamDropReadable,
    StreamDropWritable,
    FutureNew {
        elem_ty: Option<ResolvedType>,
    },
    FutureRead {
        elem_ty: Option<ResolvedType>,
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
    },
    FutureWrite {
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
        is_async: bool,
    },
    FutureCancelRead,
    FutureCancelWrite,
    FutureDropReadable,
    FutureDropWritable,
    ErrorContextNew {
        mem_id: Option<u32>,
        encoding: StringEncoding,
    },
    ErrorContextDebugMessage {
        mem_id: Option<u32>,
        realloc_slot: Option<u32>,
        encoding: StringEncoding,
    },
    ErrorContextDrop,
    WaitableSetNew,
    WaitableSetWait {
        mem_id: u32,
    },
    WaitableSetPoll {
        mem_id: u32,
    },
    WaitableSetDrop,
    WaitableJoin,
    BackpressureInc {
        scope_idx: usize,
    },
    BackpressureDec {
        scope_idx: usize,
    },
}

struct ComponentScope {
    parent_scope: Option<usize>,
    plan: PlanComponent,
    import_bindings: BTreeMap<String, BoundExtern>,
    core_modules: Vec<CoreModuleRef>,
    core_instances: Vec<BTreeMap<String, CoreExternVal>>,
    core_funcs: Vec<CoreExternVal>,
    core_memories: Vec<u32>,
    core_tables: Vec<u32>,
    core_globals: Vec<u32>,
    nested_components: Vec<CompRef>,
    comp_types: Vec<PlanType>,
    comp_instances: Vec<CompInstanceVal>,
    comp_funcs: Vec<CompFunc>,
    comp_values: Vec<CanonVal>,
    comp_exports: BTreeMap<String, (PlanSort, u32)>,
}

impl ComponentScope {
    fn new(
        parent_scope: Option<usize>,
        plan: PlanComponent,
        import_bindings: BTreeMap<String, BoundExtern>,
    ) -> Self {
        Self {
            parent_scope,
            plan,
            import_bindings,
            core_modules: Vec::new(),
            core_instances: Vec::new(),
            core_funcs: Vec::new(),
            core_memories: Vec::new(),
            core_tables: Vec::new(),
            core_globals: Vec::new(),
            nested_components: Vec::new(),
            comp_types: Vec::new(),
            comp_instances: Vec::new(),
            comp_funcs: Vec::new(),
            comp_values: Vec::new(),
            comp_exports: BTreeMap::new(),
        }
    }
}

struct InstFrame {
    scope_idx: usize,
    next_item: usize,
}

/// Core instantiation request produced by `ComponentRuntime::advance_plan` so
/// the caller can drop any `RefCell` borrow around `wasm_ctl_instantiate`.
pub struct PreparedCoreInstantiate {
    pub scope_idx: usize,
    pub module_idx: u32,
    pub mod_id: u32,
    pub req: Vec<u8>,
    pub export_names: Vec<String>,
}

/// Deferred component `start` invocation executed outside `ACTIVE`'s borrow.
pub struct PreparedStartCall {
    pub scope_idx: usize,
    pub core_func_slot: u32,
    pub post_return_slot: Option<u32>,
    pub callee_lower: LowerCtx,
    pub callee_lift: LiftCtx,
    pub sig: ResolvedFuncType,
    pub arg_vals: Vec<CanonVal>,
    pub expected_results: u32,
}

/// Outcome of advancing the iterative `SHCP` v2 instantiation work-stack.
pub enum PlanStep {
    Finished,
    InstantiateCore(PreparedCoreInstantiate),
    InvokeStart(PreparedStartCall),
}

/// Deferred cross-component canonical call executed outside `ACTIVE`'s borrow.
pub struct PreparedCrossCall {
    pub callee_slot: u32,
    pub callee_post_return: Option<u32>,
    pub callee_lower: LowerCtx,
    pub callee_lift: LiftCtx,
    pub caller_lower: LowerCtx,
    pub caller_retptr: Option<u32>,
    pub sig: ResolvedFuncType,
    pub arg_vals: Vec<CanonVal>,
    pub borrowed_handles: Vec<BorrowGuard>,
    pub moved_own_handles: Vec<u32>,
    pub return_subtask_returned: bool,
}

/// Resolved HTTP server handler export (`V02` sync or `V03` async).
pub enum ResolvedHttpHandler {
    V02 {
        slot: u32,
        post_return_slot: Option<u32>,
    },
    V03 {
        target: AsyncLiftedTarget,
    },
}

/// Resolved root entry export (`Sync` for WASI 0.2 or `Async` for WASI 0.3).
pub enum ResolvedRunEntry {
    Sync {
        slot: u32,
        post_return_slot: Option<u32>,
        returns_result: bool,
    },
    Async {
        target: AsyncLiftedTarget,
        returns_result: bool,
    },
}

/// Deferred guest callback / Canonical ABI allocation step returned by
/// `ComponentRuntime::begin_dispatch_lowered` so the caller can invoke
/// `module_call` (`dtor`, `cabi_realloc`, or cross-component callee) with
/// `ACTIVE` unborrowed.
pub enum DispatchStep {
    Done(Vec<CoreVal>),
    CallDtor {
        slot: u32,
        rep: u32,
    },
    CrossCall(Box<PreparedCrossCall>),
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
    WritePreopensRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        items: Vec<(u32, String)>,
    },
    WriteOkStringRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        text: String,
    },
    WriteFsReadRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        bytes: Vec<u8>,
        eof: bool,
    },
    WriteDirEntryRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        entry: Option<(u8, String)>,
    },
    WriteDatagramsRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        datagrams: Vec<(Vec<u8>, [u8; 32])>,
    },
    WriteBytesListRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        items: Vec<Vec<u8>>,
    },
    WriteHeaderEntriesRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        entries: Vec<(String, Vec<u8>)>,
    },
    WriteVariantStringRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        encoding: StringEncoding,
        prefix: Vec<u8>,
        text: String,
    },
    ErrorContextDebugMessage {
        mem_id: u32,
        realloc: Option<u32>,
        encoding: StringEncoding,
        retptr: u32,
        msg: String,
    },
    /// Yield from a stackful sub-fiber back to the cooperative async scheduler.
    FiberYieldWait {
        tag: u32,
        handle: u32,
        mem_id: Option<u32>,
        retptr: u32,
    },
    /// Yield from a stackful sub-fiber waiting for a synchronous cross-component
    /// call into an async lifted callee, lowering its result upon resume.
    FiberYieldSyncCall {
        handle: u32,
        child_task_id: u32,
        caller_lower: LowerCtx,
        result_ty: Option<ResolvedType>,
        caller_retptr: Option<u32>,
    },
    /// Drive the cooperative async scheduler on the main fiber until `ws_h` fires.
    DriveWaitableSet {
        ws_h: u32,
        mem_id: u32,
        retptr: u32,
    },
    /// Perform a single non-blocking scheduler/ring poll for `waitable-set.poll`.
    DrivePollOnce {
        ws_h: u32,
        mem_id: u32,
        retptr: u32,
    },
    /// Drive the cooperative async scheduler on the main fiber until a sync
    /// stream/future/subtask operation finishes.
    DriveSyncWait {
        tag: u32,
        handle: u32,
        caller_lower: Option<LowerCtx>,
        result_ty: Option<ResolvedType>,
        caller_retptr: Option<u32>,
    },
    WriteOkRawListRetptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        align: u32,
        elem_count: u32,
        raw: Vec<u8>,
    },
    WriteUdpRecv03Retptr {
        mem_id: u32,
        realloc: Option<u32>,
        retptr: u32,
        addr: [u8; 32],
        data: Vec<u8>,
    },
    /// Executes inner deferred write outside `ACTIVE` and returns `SUBTASK_RETURNED`.
    AsyncSubtaskReturned(Box<DispatchStep>),
    /// Directly returns a packed async subtask status/handle (`SUBTASK_RETURNED`
    /// or `pack_subtask_start(SUBTASK_STARTED, h)`) from a host call.
    AsyncSubtaskStatus(u32),
}

pub struct ComponentRuntime {
    scopes: Vec<ComponentScope>,
    inst_stack: Vec<InstFrame>,
    compiled_modules: BTreeMap<CoreModuleRef, u32>,
    lowered: Vec<LoweredAction>,
    pub resources: ResourceTable,
    pub async_state: AsyncState,
    next_resource_type_id: u32,
    pub preopens: Vec<PreopenSpec>,
    pub stdio_caps: [u32; 3],
    pub svc_handle: u32,
    pub stream_buffers: BTreeMap<u32, Vec<u8>>,
    pub stream_trailers: BTreeMap<u32, Vec<(String, Vec<u8>)>>,
    next_stream_buf_id: u32,
    pub pending_http_responses:
        BTreeMap<u32, Result<crate::resources::CompletedServerResponse, u8>>,
    next_http_slot_id: u32,
    pub exit_code: Option<i32>,
    pub trap_error: Option<String>,
}

impl ComponentRuntime {
    pub fn new(plan: DecodedPlan, preopens: Vec<PreopenSpec>, svc_handle: u32) -> Self {
        let root = ComponentScope::new(None, plan.root, BTreeMap::new());
        Self {
            scopes: vec![root],
            inst_stack: vec![InstFrame {
                scope_idx: 0,
                next_item: 0,
            }],
            compiled_modules: BTreeMap::new(),
            lowered: Vec::new(),
            resources: ResourceTable::default(),
            async_state: AsyncState::new(),
            next_resource_type_id: 1,
            preopens,
            stdio_caps: proc_stdio_handles(),
            svc_handle,
            stream_buffers: BTreeMap::new(),
            stream_trailers: BTreeMap::new(),
            next_stream_buf_id: 1,
            pending_http_responses: BTreeMap::new(),
            next_http_slot_id: 1,
            exit_code: None,
            trap_error: None,
        }
    }

    pub fn alloc_stream_buffer(&mut self) -> u32 {
        let mut id = self.next_stream_buf_id.max(1);
        while self.stream_buffers.contains_key(&id) {
            id = if id == u32::MAX { 1 } else { id + 1 };
        }
        self.next_stream_buf_id = if id == u32::MAX { 1 } else { id + 1 };
        self.stream_buffers.insert(id, Vec::new());
        id
    }

    pub fn alloc_http_response_slot(&mut self) -> u32 {
        let id = self.next_http_slot_id.max(1);
        self.next_http_slot_id = id.wrapping_add(1).max(1);
        id
    }

    /// Resolves `wasi:http/incoming-handler#handle` (WASI 0.2) or
    /// `wasi:http/handler#handle` (WASI 0.3 async) for `--serve`.
    pub fn resolve_http_handler(&self) -> Result<ResolvedHttpHandler, String> {
        let root = &self.scopes[0];
        for (name, &(sort, idx)) in &root.comp_exports {
            if sort == PlanSort::Instance
                && let Some(CompInstanceVal::Exports {
                    owner_scope,
                    entries,
                }) = root.comp_instances.get(idx as usize)
                && let Some(&(PlanSort::Func, fidx)) = entries.get("handle")
                && let Some(CompFunc::Lifted(lifted)) =
                    self.scopes[*owner_scope].comp_funcs.get(fidx as usize)
            {
                let clean = strip_interface_version(name);
                if clean == "wasi:http/incoming-handler" {
                    return Ok(ResolvedHttpHandler::V02 {
                        slot: lifted.core_func_slot,
                        post_return_slot: lifted.post_return_slot,
                    });
                }
                if clean == "wasi:http/handler" {
                    return Ok(ResolvedHttpHandler::V03 {
                        target: AsyncLiftedTarget {
                            scope_idx: lifted.scope_idx,
                            core_func_slot: lifted.core_func_slot,
                            callback_slot: lifted.callback_slot,
                            mem_id: lifted.mem_id,
                            realloc_slot: lifted.realloc_slot,
                            post_return_slot: lifted.post_return_slot,
                            encoding: lifted.encoding,
                            sig: lifted.sig.clone(),
                        },
                    });
                }
            }
        }
        Err(
            "component does not export `wasi:http/incoming-handler` or `wasi:http/handler`"
                .to_owned(),
        )
    }

    /// Drives the iterative component instantiation stack until either a core
    /// module instantiation, component `start` call, or full completion occurs.
    pub fn advance_plan(&mut self) -> Result<PlanStep, String> {
        loop {
            let Some(frame) = self.inst_stack.last_mut() else {
                return Ok(PlanStep::Finished);
            };
            let scope_idx = frame.scope_idx;
            let item_idx = frame.next_item;
            let total_items = self.scopes[scope_idx].plan.items.len();

            if item_idx >= total_items {
                self.inst_stack.pop();
                if let Some(parent_frame) = self.inst_stack.last() {
                    let parent_idx = parent_frame.scope_idx;
                    let entries = self.scopes[scope_idx].comp_exports.clone();
                    self.scopes[parent_idx]
                        .comp_instances
                        .push(CompInstanceVal::Exports {
                            owner_scope: scope_idx,
                            entries,
                        });
                }
                continue;
            }

            frame.next_item += 1;
            let item = self.scopes[scope_idx].plan.items[item_idx].clone();
            if let Some(step) = self.execute_item(scope_idx, item)? {
                return Ok(step);
            }
        }
    }

    fn execute_item(
        &mut self,
        scope_idx: usize,
        item: PlanItem,
    ) -> Result<Option<PlanStep>, String> {
        match item {
            PlanItem::CoreModule(local_idx) => {
                self.scopes[scope_idx].core_modules.push(CoreModuleRef {
                    owner_scope: scope_idx,
                    mod_idx: local_idx,
                });
            }
            PlanItem::CoreType => {}
            PlanItem::NestedComponent(local_idx) => {
                self.scopes[scope_idx].nested_components.push(CompRef {
                    owner_scope: scope_idx,
                    comp_idx: local_idx,
                });
            }
            PlanItem::Type(t) => {
                let resolved = match t {
                    PlanType::Resource { dtor } => {
                        let dtor_slot = dtor.and_then(|fidx| {
                            match self.scopes[scope_idx]
                                .core_funcs
                                .get(fidx as usize)
                                .copied()
                            {
                                Some(CoreExternVal::FuncSlot(s)) => Some(s),
                                _ => None,
                            }
                        });
                        let type_id = self.next_resource_type_id;
                        self.next_resource_type_id = self.next_resource_type_id.saturating_add(1);
                        PlanType::RuntimeResource {
                            type_id,
                            dtor_slot,
                            defining_scope: Some(scope_idx),
                        }
                    }
                    other => other,
                };
                self.scopes[scope_idx].comp_types.push(resolved);
            }
            PlanItem::Import {
                name,
                desc_kind,
                desc_idx,
            } => {
                if let Some(bound) = self.scopes[scope_idx].import_bindings.get(&name).cloned() {
                    self.bind_imported_extern(scope_idx, desc_kind, &name, bound)?;
                } else if self.scopes[scope_idx].parent_scope.is_none() {
                    self.bind_root_host_import(scope_idx, &name, desc_kind, desc_idx)?;
                } else {
                    return Err(format!("missing instantiation argument `{name}`"));
                }
            }
            PlanItem::CompInstance(ci) => match ci {
                PlanCompInstance::FromExports(exps) => {
                    let mut entries = BTreeMap::new();
                    for (name, sort, idx) in exps {
                        entries.insert(name, (sort, idx));
                    }
                    self.scopes[scope_idx]
                        .comp_instances
                        .push(CompInstanceVal::Exports {
                            owner_scope: scope_idx,
                            entries,
                        });
                }
                PlanCompInstance::Instantiate {
                    component_idx,
                    args,
                } => {
                    if self.scopes.len() >= MAX_SCOPES {
                        return Err("nested component instantiation limit exceeded".to_owned());
                    }
                    let cref = *self.scopes[scope_idx]
                        .nested_components
                        .get(component_idx as usize)
                        .ok_or_else(|| format!("invalid component index {component_idx}"))?;
                    let child_plan = self.scopes[cref.owner_scope]
                        .plan
                        .nested_components
                        .get(cref.comp_idx as usize)
                        .ok_or_else(|| format!("invalid nested component ref {}", cref.comp_idx))?
                        .clone();
                    let mut bindings = BTreeMap::new();
                    for (name, sort, idx) in args {
                        let bound = self.resolve_extern_in_scope(scope_idx, sort, idx)?;
                        bindings.insert(name, bound);
                    }
                    let child_scope_idx = self.scopes.len();
                    self.scopes.push(ComponentScope::new(
                        Some(cref.owner_scope),
                        child_plan,
                        bindings,
                    ));
                    self.inst_stack.push(InstFrame {
                        scope_idx: child_scope_idx,
                        next_item: 0,
                    });
                }
            },
            PlanItem::Alias { sort, target } => {
                self.execute_alias(scope_idx, sort, target)?;
            }
            PlanItem::Canon(canon) => {
                self.execute_canon(scope_idx, canon)?;
            }
            PlanItem::CoreInstance(ci) => match ci {
                PlanCoreInstance::FromExports(exps) => {
                    let mut map = BTreeMap::new();
                    let scope = &self.scopes[scope_idx];
                    for (name, csort, idx) in exps {
                        let val = match csort {
                            0x00 => *scope
                                .core_funcs
                                .get(idx as usize)
                                .ok_or_else(|| format!("invalid core func {idx}"))?,
                            0x01 => CoreExternVal::Table(
                                *scope
                                    .core_tables
                                    .get(idx as usize)
                                    .ok_or_else(|| format!("invalid core table {idx}"))?,
                            ),
                            0x02 => CoreExternVal::Memory(
                                *scope
                                    .core_memories
                                    .get(idx as usize)
                                    .ok_or_else(|| format!("invalid core memory {idx}"))?,
                            ),
                            0x03 => CoreExternVal::Global(
                                *scope
                                    .core_globals
                                    .get(idx as usize)
                                    .ok_or_else(|| format!("invalid core global {idx}"))?,
                            ),
                            other => {
                                return Err(format!("unsupported core export sort 0x{other:02x}"));
                            }
                        };
                        map.insert(name, val);
                    }
                    self.scopes[scope_idx].core_instances.push(map);
                }
                PlanCoreInstance::Instantiate { module_idx, args } => {
                    let prep = self.prepare_core_instantiate(scope_idx, module_idx, &args)?;
                    return Ok(Some(PlanStep::InstantiateCore(prep)));
                }
            },
            PlanItem::Start => {
                let st = self.scopes[scope_idx]
                    .plan
                    .start
                    .clone()
                    .ok_or_else(|| "missing component start metadata".to_owned())?;
                let func = self.scopes[scope_idx]
                    .comp_funcs
                    .get(st.func_idx as usize)
                    .ok_or_else(|| format!("invalid start func index {}", st.func_idx))?
                    .clone();
                let CompFunc::Lifted(lifted) = func else {
                    return Err("component start target must be a lifted function".to_owned());
                };
                let mut arg_vals = Vec::with_capacity(st.args.len());
                for a_idx in st.args {
                    let v = self.scopes[scope_idx]
                        .comp_values
                        .get(a_idx as usize)
                        .ok_or_else(|| format!("invalid start value index {a_idx}"))?
                        .clone();
                    arg_vals.push(v);
                }
                return Ok(Some(PlanStep::InvokeStart(PreparedStartCall {
                    scope_idx,
                    core_func_slot: lifted.core_func_slot,
                    post_return_slot: lifted.post_return_slot,
                    callee_lower: LowerCtx {
                        mem_id: lifted.mem_id,
                        realloc_slot: lifted.realloc_slot,
                        encoding: lifted.encoding,
                    },
                    callee_lift: LiftCtx {
                        mem_id: lifted.mem_id,
                        encoding: lifted.encoding,
                    },
                    sig: lifted.sig,
                    arg_vals,
                    expected_results: st.results,
                })));
            }
            PlanItem::Export { name, sort, idx } => {
                self.scopes[scope_idx]
                    .comp_exports
                    .insert(name, (sort, idx));
                self.append_export_to_index_space(scope_idx, sort, idx)?;
            }
        }
        Ok(None)
    }

    fn bind_imported_extern(
        &mut self,
        scope_idx: usize,
        desc_kind: u8,
        name: &str,
        bound: BoundExtern,
    ) -> Result<(), String> {
        let scope = &mut self.scopes[scope_idx];
        match (desc_kind, bound) {
            (0, BoundExtern::CoreModule(m)) => scope.core_modules.push(m),
            (1, BoundExtern::Func(f)) => scope.comp_funcs.push(f),
            (2, BoundExtern::Value(v)) => scope.comp_values.push(v),
            (3, BoundExtern::Type(t)) => scope.comp_types.push(t),
            (4, BoundExtern::Component(c)) => scope.nested_components.push(c),
            (5, BoundExtern::Instance(i)) => scope.comp_instances.push(i),
            _ => {
                return Err(format!(
                    "mismatched import kind for `{name}` (expected kind {desc_kind})"
                ));
            }
        }
        Ok(())
    }

    fn resolve_host_instance_type(
        &mut self,
        scope_idx: usize,
        iface: &str,
        ty_idx: u32,
    ) -> (
        BTreeMap<String, ResolvedFuncType>,
        BTreeMap<String, PlanType>,
    ) {
        let mut func_sigs = BTreeMap::new();
        let mut type_exports = BTreeMap::new();
        let decls = match self.scopes[scope_idx].comp_types.get(ty_idx as usize) {
            Some(PlanType::Instance(d)) => d.clone(),
            _ => return (func_sigs, type_exports),
        };
        let mut local_types: Vec<PlanType> = Vec::new();
        for decl in decls {
            match decl {
                PlanInstanceDecl::CoreType => {}
                PlanInstanceDecl::Type(pt) => local_types.push(pt),
                PlanInstanceDecl::Alias {
                    sort: PlanSort::Type,
                    target,
                } => {
                    let resolved = match target {
                        PlanAliasTarget::Outer { count: 0, index } => {
                            resolve_type_for_transfer(&local_types, index).ok()
                        }
                        PlanAliasTarget::Outer { count, index } => {
                            let mut cur = Some(scope_idx);
                            for _ in 1..count {
                                cur = cur.and_then(|s| self.scopes[s].parent_scope);
                            }
                            cur.and_then(|s| {
                                resolve_type_for_transfer(&self.scopes[s].comp_types, index).ok()
                            })
                        }
                        _ => None,
                    };
                    if let Some(ty) = resolved {
                        local_types.push(ty);
                    } else {
                        local_types.push(PlanType::Component);
                    }
                }
                PlanInstanceDecl::Alias { .. } => {}
                PlanInstanceDecl::Export {
                    name: member,
                    desc_kind,
                    desc_idx,
                } => match desc_kind {
                    3 => {
                        let ty = if let Some(eq_idx) = desc_idx {
                            resolve_type_for_transfer(&local_types, eq_idx)
                                .unwrap_or(PlanType::Component)
                        } else if let Some(kind) = map_host_resource(iface, &member) {
                            PlanType::HostResource(kind)
                        } else {
                            let type_id = self.next_resource_type_id;
                            self.next_resource_type_id =
                                self.next_resource_type_id.saturating_add(1);
                            PlanType::RuntimeResource {
                                type_id,
                                dtor_slot: None,
                                defining_scope: None,
                            }
                        };
                        local_types.push(ty.clone());
                        type_exports.insert(member, ty);
                    }
                    1 => {
                        if let Some(fty) = desc_idx {
                            let sig = match local_types.get(fty as usize) {
                                Some(PlanType::Func(ft)) => {
                                    resolve_func_type(ft, &local_types).ok()
                                }
                                Some(PlanType::ResolvedFunc(rft)) => Some(rft.clone()),
                                _ => None,
                            };
                            if let Some(s) = sig {
                                func_sigs.insert(member, s);
                            }
                        }
                    }
                    _ => {}
                },
            }
        }
        (func_sigs, type_exports)
    }

    fn bind_root_host_import(
        &mut self,
        scope_idx: usize,
        name: &str,
        desc_kind: u8,
        desc_idx: Option<u32>,
    ) -> Result<(), String> {
        match desc_kind {
            1 => {
                let sig = desc_idx.and_then(|fty| {
                    let scope = &self.scopes[scope_idx];
                    match scope.comp_types.get(fty as usize) {
                        Some(PlanType::Func(ft)) => resolve_func_type(ft, &scope.comp_types).ok(),
                        Some(PlanType::ResolvedFunc(rft)) => Some(rft.clone()),
                        _ => None,
                    }
                });
                self.scopes[scope_idx].comp_funcs.push(CompFunc::Host {
                    interface: String::new(),
                    name: name.to_owned(),
                    sig,
                });
            }
            3 => {
                let ty = if let Some(eq_idx) = desc_idx {
                    resolve_type_for_transfer(&self.scopes[scope_idx].comp_types, eq_idx)?
                } else {
                    let type_id = self.next_resource_type_id;
                    self.next_resource_type_id = self.next_resource_type_id.saturating_add(1);
                    PlanType::RuntimeResource {
                        type_id,
                        dtor_slot: None,
                        defining_scope: None,
                    }
                };
                self.scopes[scope_idx].comp_types.push(ty);
            }
            5 => {
                let (func_sigs, type_exports) = match desc_idx {
                    Some(ty_idx) => self.resolve_host_instance_type(scope_idx, name, ty_idx),
                    None => (BTreeMap::new(), BTreeMap::new()),
                };
                self.scopes[scope_idx]
                    .comp_instances
                    .push(CompInstanceVal::HostInterface {
                        name: name.to_owned(),
                        func_sigs,
                        type_exports,
                    });
            }
            other => {
                return Err(format!(
                    "unsupported root component import `{name}` (desc kind {other})"
                ));
            }
        }
        Ok(())
    }

    fn resolve_extern_in_scope(
        &self,
        scope_idx: usize,
        sort: PlanSort,
        idx: u32,
    ) -> Result<BoundExtern, String> {
        let scope = &self.scopes[scope_idx];
        match sort {
            PlanSort::Core(0x11) => scope
                .core_modules
                .get(idx as usize)
                .copied()
                .map(BoundExtern::CoreModule)
                .ok_or_else(|| format!("invalid core module index {idx}")),
            PlanSort::Func => scope
                .comp_funcs
                .get(idx as usize)
                .cloned()
                .map(BoundExtern::Func)
                .ok_or_else(|| format!("invalid component func index {idx}")),
            PlanSort::Value => scope
                .comp_values
                .get(idx as usize)
                .cloned()
                .map(BoundExtern::Value)
                .ok_or_else(|| format!("invalid component value index {idx}")),
            PlanSort::Type => {
                resolve_type_for_transfer(&scope.comp_types, idx).map(BoundExtern::Type)
            }
            PlanSort::Component => scope
                .nested_components
                .get(idx as usize)
                .copied()
                .map(BoundExtern::Component)
                .ok_or_else(|| format!("invalid component index {idx}")),
            PlanSort::Instance => scope
                .comp_instances
                .get(idx as usize)
                .cloned()
                .map(BoundExtern::Instance)
                .ok_or_else(|| format!("invalid component instance index {idx}")),
            other => Err(format!("unsupported instantiate arg sort {other:?}")),
        }
    }

    fn execute_alias(
        &mut self,
        scope_idx: usize,
        sort: PlanSort,
        target: PlanAliasTarget,
    ) -> Result<(), String> {
        match target {
            PlanAliasTarget::Export { instance_idx, name } => {
                let inst = self.scopes[scope_idx]
                    .comp_instances
                    .get(instance_idx as usize)
                    .ok_or_else(|| format!("invalid instance index {instance_idx}"))?
                    .clone();
                match (sort, inst) {
                    (
                        PlanSort::Func,
                        CompInstanceVal::HostInterface {
                            name: iface,
                            func_sigs,
                            ..
                        },
                    ) => {
                        let sig = func_sigs.get(&name).cloned();
                        self.scopes[scope_idx].comp_funcs.push(CompFunc::Host {
                            interface: iface,
                            name,
                            sig,
                        });
                    }
                    (
                        PlanSort::Type,
                        CompInstanceVal::HostInterface {
                            name: iface,
                            type_exports,
                            ..
                        },
                    ) => {
                        let ty = if let Some(kind) = map_host_resource(&iface, &name) {
                            PlanType::HostResource(kind)
                        } else if let Some(exported) = type_exports.get(&name) {
                            exported.clone()
                        } else {
                            let type_id = self.next_resource_type_id;
                            self.next_resource_type_id =
                                self.next_resource_type_id.saturating_add(1);
                            PlanType::RuntimeResource {
                                type_id,
                                dtor_slot: None,
                                defining_scope: None,
                            }
                        };
                        self.scopes[scope_idx].comp_types.push(ty);
                    }
                    (
                        sort,
                        CompInstanceVal::Exports {
                            owner_scope,
                            entries,
                        },
                    ) => {
                        let &(exp_sort, idx) = entries
                            .get(&name)
                            .ok_or_else(|| format!("missing instance export `{name}`"))?;
                        if exp_sort != sort {
                            return Err(format!(
                                "mismatched alias export `{name}`: expected {sort:?}, got {exp_sort:?}"
                            ));
                        }
                        self.copy_item_across_scopes(owner_scope, scope_idx, sort, idx)?;
                    }
                    _ => {
                        return Err(format!(
                            "unsupported component export alias `{name}` ({sort:?})"
                        ));
                    }
                }
            }
            PlanAliasTarget::CoreExport { instance_idx, name } => {
                let inst = self.scopes[scope_idx]
                    .core_instances
                    .get(instance_idx as usize)
                    .ok_or_else(|| format!("invalid core instance {instance_idx}"))?;
                let &val = inst.get(&name).ok_or_else(|| {
                    format!("missing core export `{name}` on core instance {instance_idx}")
                })?;
                let scope = &mut self.scopes[scope_idx];
                match (sort, val) {
                    (
                        PlanSort::Core(0x00),
                        f @ (CoreExternVal::FuncSlot(_) | CoreExternVal::HostCb(_)),
                    ) => scope.core_funcs.push(f),
                    (PlanSort::Core(0x01), CoreExternVal::Table(t)) => scope.core_tables.push(t),
                    (PlanSort::Core(0x02), CoreExternVal::Memory(m)) => scope.core_memories.push(m),
                    (PlanSort::Core(0x03), CoreExternVal::Global(g)) => scope.core_globals.push(g),
                    _ => {
                        return Err(format!("mismatched core export alias `{name}` ({sort:?})"));
                    }
                }
            }
            PlanAliasTarget::Outer { count, index } => {
                let mut cur = scope_idx;
                for _ in 0..count {
                    cur = self.scopes[cur].parent_scope.ok_or_else(|| {
                        format!("outer alias count {count} exceeds enclosing scopes")
                    })?;
                }
                self.copy_item_across_scopes(cur, scope_idx, sort, index)?;
            }
        }
        Ok(())
    }

    fn copy_item_across_scopes(
        &mut self,
        src_scope: usize,
        dst_scope: usize,
        sort: PlanSort,
        idx: u32,
    ) -> Result<(), String> {
        match sort {
            PlanSort::Core(0x11) => {
                let m = *self.scopes[src_scope]
                    .core_modules
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid core module idx {idx}"))?;
                self.scopes[dst_scope].core_modules.push(m);
            }
            PlanSort::Core(0x10) => {}
            PlanSort::Func => {
                let f = self.scopes[src_scope]
                    .comp_funcs
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid func idx {idx}"))?
                    .clone();
                self.scopes[dst_scope].comp_funcs.push(f);
            }
            PlanSort::Value => {
                let v = self.scopes[src_scope]
                    .comp_values
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid value idx {idx}"))?
                    .clone();
                self.scopes[dst_scope].comp_values.push(v);
            }
            PlanSort::Type => {
                let resolved = resolve_type_for_transfer(&self.scopes[src_scope].comp_types, idx)?;
                self.scopes[dst_scope].comp_types.push(resolved);
            }
            PlanSort::Component => {
                let c = *self.scopes[src_scope]
                    .nested_components
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid component idx {idx}"))?;
                self.scopes[dst_scope].nested_components.push(c);
            }
            PlanSort::Instance => {
                let i = self.scopes[src_scope]
                    .comp_instances
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid instance idx {idx}"))?
                    .clone();
                self.scopes[dst_scope].comp_instances.push(i);
            }
            other => {
                return Err(format!("unsupported cross-scope alias sort {other:?}"));
            }
        }
        Ok(())
    }

    fn execute_canon(&mut self, scope_idx: usize, canon: PlanCanon) -> Result<(), String> {
        let resolve_mem = |scope: &ComponentScope, m: Option<u32>| {
            m.and_then(|mi| scope.core_memories.get(mi as usize).copied())
        };
        let resolve_fn = |scope: &ComponentScope, f: Option<u32>| {
            f.and_then(|fi| match scope.core_funcs.get(fi as usize).copied() {
                Some(CoreExternVal::FuncSlot(s)) => Some(s),
                _ => None,
            })
        };
        let push_cb = |rt: &mut Self, scope_idx: usize, action: LoweredAction| {
            let cb_id = COMPONENT_CB_BASE + rt.lowered.len() as u32;
            rt.lowered.push(action);
            rt.scopes[scope_idx]
                .core_funcs
                .push(CoreExternVal::HostCb(cb_id));
        };

        match canon {
            PlanCanon::Lift {
                core_func_idx,
                type_idx,
                opts,
            } => {
                let scope = &self.scopes[scope_idx];
                let cf = *scope
                    .core_funcs
                    .get(core_func_idx as usize)
                    .ok_or_else(|| format!("invalid core func {core_func_idx}"))?;
                let CoreExternVal::FuncSlot(slot) = cf else {
                    return Err("canon lift requires a compiled core function".to_owned());
                };
                let sig = match scope.comp_types.get(type_idx as usize) {
                    Some(PlanType::Func(ft)) => resolve_func_type(ft, &scope.comp_types)?,
                    Some(PlanType::ResolvedFunc(rft)) => rft.clone(),
                    _ => return Err(format!("canon lift type {type_idx} is not a function type")),
                };
                let returns_result =
                    matches!(sig.result, Some(crate::canon::ResolvedType::Result { .. }));
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                let post_return_slot = resolve_fn(scope, opts.post_return);
                let callback_slot = resolve_fn(scope, opts.callback);
                // Derive lift calling convention strictly from `opts.is_async`:
                // an `async func` type lifted without `async` uses sync core ABI
                // (returning directly rather than calling `task.return`).
                let is_async = opts.is_async;
                self.scopes[scope_idx]
                    .comp_funcs
                    .push(CompFunc::Lifted(Box::new(LiftedFunc {
                        scope_idx,
                        core_func_slot: slot,
                        callback_slot,
                        is_async,
                        mem_id,
                        realloc_slot,
                        post_return_slot,
                        encoding: opts.encoding,
                        sig,
                        returns_result,
                    })));
            }
            PlanCanon::Lower { func_idx, opts } => {
                let scope = &self.scopes[scope_idx];
                let cf = scope
                    .comp_funcs
                    .get(func_idx as usize)
                    .ok_or_else(|| format!("invalid component func {func_idx}"))?
                    .clone();
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                let action = match cf {
                    CompFunc::Host {
                        interface,
                        name,
                        sig,
                    } => LoweredAction::HostCall {
                        interface,
                        name,
                        sig,
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                        is_async: opts.is_async,
                    },
                    CompFunc::Lifted(callee) => LoweredAction::CrossCall {
                        callee,
                        caller_mem_id: mem_id,
                        caller_realloc_slot: realloc_slot,
                        caller_encoding: opts.encoding,
                        caller_async: opts.is_async,
                    },
                };
                push_cb(self, scope_idx, action);
            }
            PlanCanon::ResourceNew { type_idx } => {
                let (type_id, dtor_slot) =
                    match self.scopes[scope_idx].comp_types.get(type_idx as usize) {
                        Some(PlanType::RuntimeResource {
                            type_id, dtor_slot, ..
                        }) => (*type_id, *dtor_slot),
                        _ => {
                            return Err(format!(
                                "canon resource.new type {type_idx} is not a resource"
                            ));
                        }
                    };
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::ResourceNew { type_id, dtor_slot },
                );
            }
            PlanCanon::ResourceDrop { type_idx } => {
                let action = match self.scopes[scope_idx].comp_types.get(type_idx as usize) {
                    Some(PlanType::HostResource(kind)) => LoweredAction::HostResourceDrop(*kind),
                    Some(PlanType::RuntimeResource { type_id, .. }) => {
                        LoweredAction::ResourceDrop { type_id: *type_id }
                    }
                    _ => {
                        return Err(format!(
                            "canon resource.drop type {type_idx} is not a resource"
                        ));
                    }
                };
                push_cb(self, scope_idx, action);
            }
            PlanCanon::ResourceRep { type_idx } => {
                let type_id = match self.scopes[scope_idx].comp_types.get(type_idx as usize) {
                    Some(PlanType::RuntimeResource { type_id, .. }) => *type_id,
                    _ => {
                        return Err(format!(
                            "canon resource.rep type {type_idx} is not a resource"
                        ));
                    }
                };
                push_cb(self, scope_idx, LoweredAction::ResourceRep { type_id });
            }
            PlanCanon::TaskCancel => push_cb(self, scope_idx, LoweredAction::TaskCancel),
            PlanCanon::SubtaskCancel { async_ } => {
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::SubtaskCancel { is_async: async_ },
                );
            }
            PlanCanon::TaskReturn { result, opts } => {
                let scope = &self.scopes[scope_idx];
                let result_ty = match result {
                    None => None,
                    Some(vt) => Some(resolve_val_type(vt, &scope.comp_types, 0)?),
                };
                let mem_id = resolve_mem(scope, opts.memory);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::TaskReturn {
                        result_ty,
                        mem_id,
                        encoding: opts.encoding,
                    },
                );
            }
            PlanCanon::ContextGet { slot, .. } => {
                push_cb(self, scope_idx, LoweredAction::ContextGet { slot });
            }
            PlanCanon::ContextSet { slot, .. } => {
                push_cb(self, scope_idx, LoweredAction::ContextSet { slot });
            }
            PlanCanon::ThreadYield => push_cb(self, scope_idx, LoweredAction::ThreadYield),
            PlanCanon::SubtaskDrop => push_cb(self, scope_idx, LoweredAction::SubtaskDrop),
            PlanCanon::StreamNew { type_idx } => {
                let scope = &self.scopes[scope_idx];
                let elem_ty =
                    match resolve_val_type(PlanValType::Defined(type_idx), &scope.comp_types, 0)? {
                        ResolvedType::Stream(inner) => inner.map(|b| *b),
                        other => {
                            return Err(format!(
                                "stream.new type {type_idx} is not a stream (got {other:?})"
                            ));
                        }
                    };
                push_cb(self, scope_idx, LoweredAction::StreamNew { elem_ty });
            }
            PlanCanon::StreamRead { opts, .. } => {
                let scope = &self.scopes[scope_idx];
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::StreamRead {
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                        is_async: opts.is_async,
                    },
                );
            }
            PlanCanon::StreamWrite { opts, .. } => {
                let scope = &self.scopes[scope_idx];
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::StreamWrite {
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                        is_async: opts.is_async,
                    },
                );
            }
            PlanCanon::StreamCancelRead { .. } => {
                push_cb(self, scope_idx, LoweredAction::StreamCancelRead);
            }
            PlanCanon::StreamCancelWrite { .. } => {
                push_cb(self, scope_idx, LoweredAction::StreamCancelWrite);
            }
            PlanCanon::StreamDropReadable { .. } => {
                push_cb(self, scope_idx, LoweredAction::StreamDropReadable);
            }
            PlanCanon::StreamDropWritable { .. } => {
                push_cb(self, scope_idx, LoweredAction::StreamDropWritable);
            }
            PlanCanon::FutureNew { type_idx } => {
                let scope = &self.scopes[scope_idx];
                let elem_ty =
                    match resolve_val_type(PlanValType::Defined(type_idx), &scope.comp_types, 0)? {
                        ResolvedType::Future(inner) => inner.map(|b| *b),
                        other => {
                            return Err(format!(
                                "future.new type {type_idx} is not a future (got {other:?})"
                            ));
                        }
                    };
                push_cb(self, scope_idx, LoweredAction::FutureNew { elem_ty });
            }
            PlanCanon::FutureRead { type_idx, opts } => {
                let scope = &self.scopes[scope_idx];
                let elem_ty =
                    match resolve_val_type(PlanValType::Defined(type_idx), &scope.comp_types, 0)? {
                        ResolvedType::Future(inner) => inner.map(|b| *b),
                        _ => None,
                    };
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::FutureRead {
                        elem_ty,
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                        is_async: opts.is_async,
                    },
                );
            }
            PlanCanon::FutureWrite { opts, .. } => {
                let scope = &self.scopes[scope_idx];
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::FutureWrite {
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                        is_async: opts.is_async,
                    },
                );
            }
            PlanCanon::FutureCancelRead { .. } => {
                push_cb(self, scope_idx, LoweredAction::FutureCancelRead);
            }
            PlanCanon::FutureCancelWrite { .. } => {
                push_cb(self, scope_idx, LoweredAction::FutureCancelWrite);
            }
            PlanCanon::FutureDropReadable { .. } => {
                push_cb(self, scope_idx, LoweredAction::FutureDropReadable);
            }
            PlanCanon::FutureDropWritable { .. } => {
                push_cb(self, scope_idx, LoweredAction::FutureDropWritable);
            }
            PlanCanon::ErrorContextNew { opts } => {
                let scope = &self.scopes[scope_idx];
                let mem_id = resolve_mem(scope, opts.memory);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::ErrorContextNew {
                        mem_id,
                        encoding: opts.encoding,
                    },
                );
            }
            PlanCanon::ErrorContextDebugMessage { opts } => {
                let scope = &self.scopes[scope_idx];
                let mem_id = resolve_mem(scope, opts.memory);
                let realloc_slot = resolve_fn(scope, opts.realloc);
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::ErrorContextDebugMessage {
                        mem_id,
                        realloc_slot,
                        encoding: opts.encoding,
                    },
                );
            }
            PlanCanon::ErrorContextDrop => {
                push_cb(self, scope_idx, LoweredAction::ErrorContextDrop);
            }
            PlanCanon::WaitableSetNew => push_cb(self, scope_idx, LoweredAction::WaitableSetNew),
            PlanCanon::WaitableSetWait { memory } => {
                let mem_id = self.scopes[scope_idx]
                    .core_memories
                    .get(memory as usize)
                    .copied()
                    .ok_or_else(|| format!("invalid waitable-set.wait memory {memory}"))?;
                push_cb(self, scope_idx, LoweredAction::WaitableSetWait { mem_id });
            }
            PlanCanon::WaitableSetPoll { memory } => {
                let mem_id = self.scopes[scope_idx]
                    .core_memories
                    .get(memory as usize)
                    .copied()
                    .ok_or_else(|| format!("invalid waitable-set.poll memory {memory}"))?;
                push_cb(self, scope_idx, LoweredAction::WaitableSetPoll { mem_id });
            }
            PlanCanon::WaitableSetDrop => push_cb(self, scope_idx, LoweredAction::WaitableSetDrop),
            PlanCanon::WaitableJoin => push_cb(self, scope_idx, LoweredAction::WaitableJoin),
            PlanCanon::BackpressureInc => {
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::BackpressureInc { scope_idx },
                );
            }
            PlanCanon::BackpressureDec => {
                push_cb(
                    self,
                    scope_idx,
                    LoweredAction::BackpressureDec { scope_idx },
                );
            }
        }
        Ok(())
    }

    fn append_export_to_index_space(
        &mut self,
        scope_idx: usize,
        sort: PlanSort,
        idx: u32,
    ) -> Result<(), String> {
        let scope = &mut self.scopes[scope_idx];
        match sort {
            PlanSort::Func => {
                let f = scope
                    .comp_funcs
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported component func index {idx}"))?;
                scope.comp_funcs.push(f);
            }
            PlanSort::Value => {
                let v = scope
                    .comp_values
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported component value index {idx}"))?;
                scope.comp_values.push(v);
            }
            PlanSort::Instance => {
                let i = scope
                    .comp_instances
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported component instance index {idx}"))?;
                scope.comp_instances.push(i);
            }
            PlanSort::Type => {
                let t = scope
                    .comp_types
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported component type index {idx}"))?;
                scope.comp_types.push(t);
            }
            PlanSort::Component => {
                let c = *scope
                    .nested_components
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported nested component index {idx}"))?;
                scope.nested_components.push(c);
            }
            PlanSort::Core(0x00) => {
                let f = *scope
                    .core_funcs
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported core func index {idx}"))?;
                scope.core_funcs.push(f);
            }
            PlanSort::Core(0x01) => {
                let t = *scope
                    .core_tables
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported core table index {idx}"))?;
                scope.core_tables.push(t);
            }
            PlanSort::Core(0x02) => {
                let m = *scope
                    .core_memories
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported core memory index {idx}"))?;
                scope.core_memories.push(m);
            }
            PlanSort::Core(0x03) => {
                let g = *scope
                    .core_globals
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported core global index {idx}"))?;
                scope.core_globals.push(g);
            }
            PlanSort::Core(0x11) => {
                let m = *scope
                    .core_modules
                    .get(idx as usize)
                    .ok_or_else(|| format!("invalid exported core module index {idx}"))?;
                scope.core_modules.push(m);
            }
            _ => {}
        }
        Ok(())
    }

    fn prepare_core_instantiate(
        &mut self,
        scope_idx: usize,
        module_idx: u32,
        args: &[(String, u32)],
    ) -> Result<PreparedCoreInstantiate, String> {
        let mref = *self.scopes[scope_idx]
            .core_modules
            .get(module_idx as usize)
            .ok_or_else(|| format!("invalid core module index {module_idx}"))?;
        let wasm = self.scopes[mref.owner_scope]
            .plan
            .core_modules
            .get(mref.mod_idx as usize)
            .ok_or_else(|| format!("invalid core module ref {}", mref.mod_idx))?;
        let meta = scan_core_module(wasm)
            .ok_or_else(|| format!("failed to scan core module {module_idx}"))?;

        let mod_id = if let Some(&id) = self.compiled_modules.get(&mref) {
            id
        } else {
            let id = module_compile(wasm, true)
                .map_err(|st| format!("core module {module_idx} compile failed ({st})"))?;
            self.compiled_modules.insert(mref, id);
            id
        };

        let mut arg_map: BTreeMap<&str, u32> = BTreeMap::new();
        for (name, inst_idx) in args {
            arg_map.insert(name.as_str(), *inst_idx);
        }

        let scope = &self.scopes[scope_idx];
        let mut req = Vec::with_capacity(64 + meta.imports.len() * 32);
        req.extend_from_slice(&(meta.imports.len() as u32).to_le_bytes());
        for imp in &meta.imports {
            let Some(&inst_idx) = arg_map.get(imp.module.as_str()) else {
                return Err(format!(
                    "missing core instantiate arg `{}` for import `{}`",
                    imp.module, imp.name
                ));
            };
            let inst = scope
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
            scope_idx,
            module_idx,
            mod_id,
            req,
            export_names,
        })
    }

    pub fn finish_core_instantiate(
        &mut self,
        scope_idx: usize,
        export_names: &[String],
        raw_exports: &[(u8, u32)],
    ) {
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
        self.scopes[scope_idx].core_instances.push(out);
    }

    pub fn finish_start_call(
        &mut self,
        scope_idx: usize,
        result: Option<CanonVal>,
        expected_results: u32,
    ) {
        if expected_results == 0 {
            return;
        }
        if expected_results == 1 {
            if let Some(val) = result {
                self.scopes[scope_idx].comp_values.push(val);
            }
        } else if let Some(CanonVal::Tuple(vals)) = result {
            for v in vals.into_iter().take(expected_results as usize) {
                self.scopes[scope_idx].comp_values.push(v);
            }
        }
    }

    /// Resolves `(run_core_func_slot, optional_post_return_slot, returns_result)`
    /// or an async [`AsyncLiftedTarget`] on the root component without holding a
    /// `RefCell` borrow across `module_call`.
    pub fn resolve_run_entry(&self, export_hint: &str) -> Result<ResolvedRunEntry, String> {
        let target_func = self.find_run_func(export_hint)?;
        let CompFunc::Lifted(lifted) = target_func else {
            return Err("resolved run export is not a lifted core function".to_owned());
        };
        if lifted.is_async {
            Ok(ResolvedRunEntry::Async {
                target: AsyncLiftedTarget {
                    scope_idx: lifted.scope_idx,
                    core_func_slot: lifted.core_func_slot,
                    callback_slot: lifted.callback_slot,
                    mem_id: lifted.mem_id,
                    realloc_slot: lifted.realloc_slot,
                    post_return_slot: lifted.post_return_slot,
                    encoding: lifted.encoding,
                    sig: lifted.sig,
                },
                returns_result: lifted.returns_result,
            })
        } else {
            Ok(ResolvedRunEntry::Sync {
                slot: lifted.core_func_slot,
                post_return_slot: lifted.post_return_slot,
                returns_result: lifted.returns_result,
            })
        }
    }

    fn find_run_func(&self, hint: &str) -> Result<CompFunc, String> {
        let root = &self.scopes[0];
        if !hint.is_empty() {
            if let Some(&(PlanSort::Func, idx)) = root.comp_exports.get(hint) {
                return root
                    .comp_funcs
                    .get(idx as usize)
                    .cloned()
                    .ok_or_else(|| format!("invalid exported func idx {idx}"));
            }
            if let Some((iface_hint, func_hint)) = hint.split_once('#') {
                for (name, &(sort, idx)) in &root.comp_exports {
                    if sort == PlanSort::Instance
                        && (name == iface_hint || strip_interface_version(name) == iface_hint)
                        && let Some(CompInstanceVal::Exports {
                            owner_scope,
                            entries,
                        }) = root.comp_instances.get(idx as usize)
                        && let Some(&(PlanSort::Func, fidx)) = entries.get(func_hint)
                        && let Some(f) = self.scopes[*owner_scope].comp_funcs.get(fidx as usize)
                    {
                        return Ok(f.clone());
                    }
                }
            }
            return Err(format!("component missing export `{hint}`"));
        }
        for (name, &(sort, idx)) in &root.comp_exports {
            if sort == PlanSort::Instance
                && strip_interface_version(name) == "wasi:cli/run"
                && let Some(CompInstanceVal::Exports {
                    owner_scope,
                    entries,
                }) = root.comp_instances.get(idx as usize)
                && let Some(&(PlanSort::Func, fidx)) = entries.get("run")
                && let Some(f) = self.scopes[*owner_scope].comp_funcs.get(fidx as usize)
            {
                return Ok(f.clone());
            }
        }
        if let Some(&(PlanSort::Func, idx)) = root.comp_exports.get("run")
            && let Some(f) = root.comp_funcs.get(idx as usize)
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
            LoweredAction::ResourceNew { type_id, dtor_slot } => {
                let rep = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.resources
                    .insert(HostResource::Guest {
                        type_id,
                        rep,
                        dtor_slot,
                    })
                    .map(|h| DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            LoweredAction::ResourceDrop { type_id } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let dropped = self.resources.drop_resource_matching(
                    h,
                    |r| matches!(r, HostResource::Guest { type_id: t, .. } if *t == type_id),
                )?;
                if let Some(HostResource::Guest {
                    rep,
                    dtor_slot: Some(slot),
                    ..
                }) = dropped
                {
                    Ok(DispatchStep::CallDtor { slot, rep })
                } else {
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
            LoweredAction::HostResourceDrop(kind) => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                if let Some(dropped) = self
                    .resources
                    .drop_resource_matching(h, |r| r.matches_host_kind(kind))?
                {
                    self.reclaim_dropped_host_resource(&dropped);
                }
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::ResourceRep { type_id } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                match self.resources.get(h) {
                    Some(HostResource::Guest {
                        type_id: t, rep, ..
                    }) if *t == type_id => Ok(DispatchStep::Done(vec![CoreVal::I32(*rep as i32)])),
                    _ => Err(format!("invalid guest resource handle {h}")),
                }
            }
            LoweredAction::CrossCall {
                callee,
                caller_mem_id,
                caller_realloc_slot,
                caller_encoding,
                caller_async,
            } => {
                let caller_lift = LiftCtx {
                    mem_id: caller_mem_id,
                    encoding: caller_encoding,
                };
                if caller_async {
                    let (mut arg_vals, caller_retptr) =
                        lift_async_lowered_call_args(caller_lift, &callee.sig, args)?;
                    let mut borrowed_handles = Vec::new();
                    let _moved = validate_and_borrow_resources(
                        &mut self.resources,
                        callee.scope_idx,
                        &callee.sig.params,
                        &mut arg_vals,
                        &mut borrowed_handles,
                    )?;
                    let sink = caller_retptr.map(|rp| CallerResultSink {
                        mem_id: caller_mem_id,
                        realloc_slot: caller_realloc_slot,
                        encoding: caller_encoding,
                        retptr: rp,
                        result_ty: callee.sig.result.clone(),
                    });
                    if callee.is_async {
                        let target = AsyncLiftedTarget {
                            scope_idx: callee.scope_idx,
                            core_func_slot: callee.core_func_slot,
                            callback_slot: callee.callback_slot,
                            mem_id: callee.mem_id,
                            realloc_slot: callee.realloc_slot,
                            post_return_slot: callee.post_return_slot,
                            encoding: callee.encoding,
                            sig: callee.sig,
                        };
                        let (tid, sub_h, state) = match self
                            .async_state
                            .spawn_async_task(target, arg_vals, sink, true)
                        {
                            Ok(v) => v,
                            Err(e) => {
                                self.release_borrows(&borrowed_handles);
                                self.reclaim_moved_own_handles(&_moved);
                                return Err(e);
                            }
                        };
                        if let Some(t) = self.async_state.tasks.get_mut(&tid) {
                            t.borrowed_handles = borrowed_handles;
                        }
                        let h = sub_h.unwrap_or(0);
                        return Ok(DispatchStep::Done(vec![CoreVal::I32(
                            pack_subtask_start(state, h) as i32,
                        )]));
                    }
                    // Async-lowered call to a synchronous lifted callee: execute
                    // via CrossCall and return `SUBTASK_RETURNED` directly.
                    return Ok(DispatchStep::CrossCall(Box::new(PreparedCrossCall {
                        callee_slot: callee.core_func_slot,
                        callee_post_return: callee.post_return_slot,
                        callee_lower: LowerCtx {
                            mem_id: callee.mem_id,
                            realloc_slot: callee.realloc_slot,
                            encoding: callee.encoding,
                        },
                        callee_lift: LiftCtx {
                            mem_id: callee.mem_id,
                            encoding: callee.encoding,
                        },
                        caller_lower: LowerCtx {
                            mem_id: caller_mem_id,
                            realloc_slot: caller_realloc_slot,
                            encoding: caller_encoding,
                        },
                        caller_retptr,
                        sig: callee.sig,
                        arg_vals,
                        borrowed_handles,
                        moved_own_handles: _moved,
                        return_subtask_returned: true,
                    })));
                }

                // Synchronous caller calling an async lifted callee: spawn async
                // subtask and block until it returns!
                if callee.is_async {
                    let (mut arg_vals, caller_retptr) =
                        lift_lowered_call_args(caller_lift, &callee.sig, args)?;
                    let mut borrowed_handles = Vec::new();
                    let _moved = validate_and_borrow_resources(
                        &mut self.resources,
                        callee.scope_idx,
                        &callee.sig.params,
                        &mut arg_vals,
                        &mut borrowed_handles,
                    )?;
                    let target = AsyncLiftedTarget {
                        scope_idx: callee.scope_idx,
                        core_func_slot: callee.core_func_slot,
                        callback_slot: callee.callback_slot,
                        mem_id: callee.mem_id,
                        realloc_slot: callee.realloc_slot,
                        post_return_slot: callee.post_return_slot,
                        encoding: callee.encoding,
                        sig: callee.sig.clone(),
                    };
                    let (tid, sub_h, _) = match self
                        .async_state
                        .spawn_async_task(target, arg_vals, None, true)
                    {
                        Ok(v) => v,
                        Err(e) => {
                            self.release_borrows(&borrowed_handles);
                            self.reclaim_moved_own_handles(&_moved);
                            return Err(e);
                        }
                    };
                    if let Some(t) = self.async_state.tasks.get_mut(&tid) {
                        t.borrowed_handles = borrowed_handles;
                    }
                    let h = sub_h.unwrap_or(0);
                    let caller_lower = LowerCtx {
                        mem_id: caller_mem_id,
                        realloc_slot: caller_realloc_slot,
                        encoding: caller_encoding,
                    };
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldSyncCall {
                            handle: h,
                            child_task_id: tid,
                            caller_lower,
                            result_ty: callee.sig.result,
                            caller_retptr,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: h,
                        caller_lower: Some(caller_lower),
                        result_ty: callee.sig.result,
                        caller_retptr,
                    });
                }

                let (mut arg_vals, caller_retptr) =
                    lift_lowered_call_args(caller_lift, &callee.sig, args)?;
                let mut borrowed_handles = Vec::new();
                let moved_own_handles = validate_and_borrow_resources(
                    &mut self.resources,
                    callee.scope_idx,
                    &callee.sig.params,
                    &mut arg_vals,
                    &mut borrowed_handles,
                )?;
                Ok(DispatchStep::CrossCall(Box::new(PreparedCrossCall {
                    callee_slot: callee.core_func_slot,
                    callee_post_return: callee.post_return_slot,
                    callee_lower: LowerCtx {
                        mem_id: callee.mem_id,
                        realloc_slot: callee.realloc_slot,
                        encoding: callee.encoding,
                    },
                    callee_lift: LiftCtx {
                        mem_id: callee.mem_id,
                        encoding: callee.encoding,
                    },
                    caller_lower: LowerCtx {
                        mem_id: caller_mem_id,
                        realloc_slot: caller_realloc_slot,
                        encoding: caller_encoding,
                    },
                    caller_retptr,
                    sig: callee.sig,
                    arg_vals,
                    borrowed_handles,
                    moved_own_handles,
                    return_subtask_returned: false,
                })))
            }
            LoweredAction::TaskCancel => {
                let borrows = self.async_state.task_cancel()?;
                if !borrows.is_empty() {
                    self.release_borrows(&borrows);
                }
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::SubtaskCancel { is_async } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let (res, borrows) = self.async_state.subtask_cancel(h, is_async)?;
                if !borrows.is_empty() {
                    self.release_borrows(&borrows);
                }
                if res == BLOCKED && !is_async {
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldWait {
                            tag: YIELD_TAG_SYNC_SUBTASK_CANCEL,
                            handle: h,
                            mem_id: None,
                            retptr: 0,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_CANCEL,
                        handle: h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::TaskReturn {
                result_ty,
                mem_id,
                encoding,
            } => {
                let lift_ctx = LiftCtx { mem_id, encoding };
                let mut val = lift_task_return_value(lift_ctx, result_ty.as_ref(), args)?;
                if let (Some(ty), Some(v)) = (result_ty.as_ref(), val.as_mut()) {
                    let _ = validate_return_resource(&mut self.resources, ty, v)?;
                }
                let borrows = self.async_state.task_return(val)?;
                if !borrows.is_empty() {
                    self.release_borrows(&borrows);
                }
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::ContextGet { slot } => {
                let v = self.async_state.context_get(slot)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(v as i32)]))
            }
            LoweredAction::ContextSet { slot } => {
                let v = args.first().map_or(0u32, |x| x.as_i32() as u32);
                self.async_state.context_set(slot, v)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::ThreadYield => {
                if self.async_state.is_in_stackful_sub_fiber() {
                    return Ok(DispatchStep::FiberYieldWait {
                        tag: YIELD_TAG_YIELD,
                        handle: 0,
                        mem_id: None,
                        retptr: 0,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
            }
            LoweredAction::SubtaskDrop => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.subtask_drop(h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::StreamNew { elem_ty } => {
                let (rh, wh) = self.async_state.stream_new(elem_ty)?;
                let packed = u64::from(rh) | (u64::from(wh) << 32);
                Ok(DispatchStep::Done(vec![CoreVal::I64(packed as i64)]))
            }
            LoweredAction::StreamRead {
                mem_id,
                realloc_slot,
                encoding,
                is_async,
            } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let ptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                let len = args.get(2).map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.stream_read(
                    h,
                    GuestIoBuf {
                        mem_id,
                        realloc_slot,
                        encoding,
                        ptr,
                        len,
                    },
                    &mut self.resources,
                )?;
                if res == BLOCKED && !is_async {
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldWait {
                            tag: YIELD_TAG_SYNC_STREAM_READ,
                            handle: h,
                            mem_id: None,
                            retptr: 0,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_STREAM_READ,
                        handle: h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::StreamWrite {
                mem_id,
                realloc_slot,
                encoding,
                is_async,
            } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let ptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                let len = args.get(2).map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.stream_write(
                    h,
                    GuestIoBuf {
                        mem_id,
                        realloc_slot,
                        encoding,
                        ptr,
                        len,
                    },
                )?;
                if res == BLOCKED && !is_async {
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldWait {
                            tag: YIELD_TAG_SYNC_STREAM_WRITE,
                            handle: h,
                            mem_id: None,
                            retptr: 0,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_STREAM_WRITE,
                        handle: h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::StreamCancelRead => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.stream_cancel_read(h)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::StreamCancelWrite => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.stream_cancel_write(h)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::StreamDropReadable => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.stream_drop_readable(h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::StreamDropWritable => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state
                    .stream_drop_writable(h, &mut self.resources)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::FutureNew { elem_ty } => {
                let (rh, wh) = self.async_state.future_new(elem_ty)?;
                let packed = u64::from(rh) | (u64::from(wh) << 32);
                Ok(DispatchStep::Done(vec![CoreVal::I64(packed as i64)]))
            }
            LoweredAction::FutureRead {
                elem_ty,
                mem_id,
                realloc_slot,
                encoding,
                is_async,
            } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let ptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.future_read_typed(
                    h,
                    GuestIoBuf {
                        mem_id,
                        realloc_slot,
                        encoding,
                        ptr,
                        len: 1,
                    },
                    elem_ty.as_ref(),
                )?;
                if res == BLOCKED && !is_async {
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldWait {
                            tag: YIELD_TAG_SYNC_FUTURE_READ,
                            handle: h,
                            mem_id: None,
                            retptr: 0,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_FUTURE_READ,
                        handle: h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::FutureWrite {
                mem_id,
                realloc_slot,
                encoding,
                is_async,
            } => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let ptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.future_write(
                    h,
                    GuestIoBuf {
                        mem_id,
                        realloc_slot,
                        encoding,
                        ptr,
                        len: 1,
                    },
                )?;
                if res == BLOCKED && !is_async {
                    if self.async_state.is_in_stackful_sub_fiber() {
                        return Ok(DispatchStep::FiberYieldWait {
                            tag: YIELD_TAG_SYNC_FUTURE_WRITE,
                            handle: h,
                            mem_id: None,
                            retptr: 0,
                        });
                    }
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_FUTURE_WRITE,
                        handle: h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::FutureCancelRead => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.future_cancel_read(h)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::FutureCancelWrite => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let res = self.async_state.future_cancel_write(h)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(res as i32)]))
            }
            LoweredAction::FutureDropReadable => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.future_drop_readable(h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::FutureDropWritable => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.future_drop_writable(h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::ErrorContextNew { mem_id, encoding } => {
                let mem = mem_id.ok_or_else(|| "error-context.new requires memory".to_owned())?;
                let ptr = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let len = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                let mut budget = 64 * 1024usize;
                let msg = read_cabi_string_budgeted(mem, encoding, ptr, len, &mut budget)?;
                let h = self.async_state.error_context_new(msg)?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            LoweredAction::ErrorContextDebugMessage {
                mem_id,
                realloc_slot,
                encoding,
            } => {
                let mem = mem_id
                    .ok_or_else(|| "error-context.debug-message requires memory".to_owned())?;
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let retptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                if !retptr.is_multiple_of(4) {
                    return Err("misaligned retptr in error-context.debug-message".to_owned());
                }
                let msg = self.async_state.error_context_message(h)?.to_owned();
                Ok(DispatchStep::ErrorContextDebugMessage {
                    mem_id: mem,
                    realloc: realloc_slot,
                    encoding,
                    retptr,
                    msg,
                })
            }
            LoweredAction::ErrorContextDrop => {
                let h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.error_context_drop(h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::WaitableSetNew => {
                let h = self.async_state.waitable_set_new()?;
                Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
            }
            LoweredAction::WaitableSetWait { mem_id } => {
                let ws_h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let retptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                if !retptr.is_multiple_of(4) {
                    return Err("misaligned retptr in waitable-set.wait".to_owned());
                }
                if let Some(ev) = self.async_state.pop_waitable_set_event(ws_h)? {
                    let mut pair = [0u8; 8];
                    pair[0..4].copy_from_slice(&ev.handle.to_le_bytes());
                    pair[4..8].copy_from_slice(&ev.payload.to_le_bytes());
                    if !guest_mem_write(mem_id, retptr, &pair) {
                        return Err("guest memory write fault in waitable-set.wait".to_owned());
                    }
                    return Ok(DispatchStep::Done(vec![CoreVal::I32(ev.code as i32)]));
                }
                if self.async_state.is_in_stackful_sub_fiber() {
                    return Ok(DispatchStep::FiberYieldWait {
                        tag: YIELD_TAG_WAIT_SET,
                        handle: ws_h,
                        mem_id: Some(mem_id),
                        retptr,
                    });
                }
                Ok(DispatchStep::DriveWaitableSet {
                    ws_h,
                    mem_id,
                    retptr,
                })
            }
            LoweredAction::WaitableSetPoll { mem_id } => {
                let ws_h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let retptr = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                if !retptr.is_multiple_of(4) {
                    return Err("misaligned retptr in waitable-set.poll".to_owned());
                }
                if let Some(ev) = self.async_state.pop_waitable_set_event(ws_h)? {
                    let mut pair = [0u8; 8];
                    pair[0..4].copy_from_slice(&ev.handle.to_le_bytes());
                    pair[4..8].copy_from_slice(&ev.payload.to_le_bytes());
                    if !guest_mem_write(mem_id, retptr, &pair) {
                        return Err("guest memory write fault in waitable-set.poll".to_owned());
                    }
                    return Ok(DispatchStep::Done(vec![CoreVal::I32(ev.code as i32)]));
                }
                Ok(DispatchStep::DrivePollOnce {
                    ws_h,
                    mem_id,
                    retptr,
                })
            }
            LoweredAction::WaitableSetDrop => {
                let ws_h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.waitable_set_drop(ws_h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::WaitableJoin => {
                let waitable_h = args.first().map_or(0u32, |v| v.as_i32() as u32);
                let ws_h = args.get(1).map_or(0u32, |v| v.as_i32() as u32);
                self.async_state.waitable_join(waitable_h, ws_h)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::BackpressureInc { scope_idx } => {
                self.async_state.backpressure_inc(scope_idx)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::BackpressureDec { scope_idx } => {
                self.async_state.backpressure_dec(scope_idx)?;
                Ok(DispatchStep::Done(Vec::new()))
            }
            LoweredAction::HostCall {
                interface,
                name,
                sig,
                mem_id,
                realloc_slot,
                encoding,
                is_async,
            } => {
                // For `canon lower ... async`, Canonical ABI spills params into
                // a single indirect tuple pointer above `MAX_FLAT_ASYNC_PARAMS = 4`,
                // and ALWAYS passes a trailing `retptr` whenever `sig.result` is Some.
                let mut unpacked_buf: Option<Vec<CoreVal>> = None;
                let mut async_retptr: Option<u32> = None;
                if is_async && let Some(ref s) = sig {
                    let flat_param_len = flatten_params(&s.params).len();
                    let retptr = if let Some(ref rty) = s.result {
                        let rp_idx = if flat_param_len <= MAX_FLAT_ASYNC_PARAMS {
                            flat_param_len
                        } else {
                            1
                        };
                        let rp = args
                            .get(rp_idx)
                            .ok_or_else(|| {
                                format!("missing async retptr for `{interface}::{name}`")
                            })?
                            .as_i32() as u32;
                        let (_, ralign) = size_align(rty)?;
                        if !rp.is_multiple_of(ralign) {
                            return Err(format!(
                                "misaligned async retptr for `{interface}::{name}`"
                            ));
                        }
                        Some(rp)
                    } else {
                        None
                    };
                    async_retptr = retptr;
                    if flat_param_len > MAX_FLAT_ASYNC_PARAMS {
                        let params_ptr = args
                            .first()
                            .ok_or_else(|| {
                                format!(
                                    "missing indirect async params ptr for `{interface}::{name}`"
                                )
                            })?
                            .as_i32() as u32;
                        unpacked_buf = Some(unpack_async_indirect_params_to_flat(
                            mem_id, &s.params, params_ptr, retptr,
                        )?);
                    }
                }
                let call_args: &[CoreVal] = unpacked_buf.as_deref().unwrap_or(args);

                let clean_iface = strip_interface_version(&interface);
                let step = if crate::wasi03::is_wasi_03_interface(&interface) {
                    if clean_iface.starts_with("wasi:http/") {
                        crate::http03::dispatch_wasi_http_03(
                            self,
                            clean_iface,
                            &name,
                            mem_id,
                            realloc_slot,
                            encoding,
                            is_async,
                            call_args,
                        )?
                    } else {
                        crate::wasi03::dispatch_wasi_03(
                            self,
                            clean_iface,
                            &name,
                            mem_id,
                            realloc_slot,
                            encoding,
                            is_async,
                            call_args,
                        )?
                    }
                } else if clean_iface.starts_with("wasi:filesystem/") {
                    crate::fs::dispatch_wasi_filesystem(
                        self,
                        clean_iface,
                        &name,
                        mem_id,
                        realloc_slot,
                        encoding,
                        call_args,
                    )?
                } else if clean_iface.starts_with("wasi:sockets/") {
                    crate::sockets::dispatch_wasi_sockets(
                        self,
                        clean_iface,
                        &name,
                        mem_id,
                        realloc_slot,
                        encoding,
                        call_args,
                    )?
                } else if clean_iface.starts_with("wasi:http/") {
                    crate::http::dispatch_wasi_http(
                        self,
                        clean_iface,
                        &name,
                        mem_id,
                        realloc_slot,
                        encoding,
                        call_args,
                    )?
                } else {
                    dispatch_wasi_core(
                        self,
                        clean_iface,
                        &name,
                        mem_id,
                        realloc_slot,
                        encoding,
                        call_args,
                    )?
                };

                if !is_async {
                    return Ok(step);
                }
                match step {
                    DispatchStep::AsyncSubtaskStatus(code) => {
                        Ok(DispatchStep::Done(vec![CoreVal::I32(code as i32)]))
                    }
                    DispatchStep::AsyncSubtaskReturned(_)
                    | DispatchStep::FiberYieldWait { .. }
                    | DispatchStep::FiberYieldSyncCall { .. }
                    | DispatchStep::DriveWaitableSet { .. }
                    | DispatchStep::DrivePollOnce { .. }
                    | DispatchStep::DriveSyncWait { .. } => Ok(step),
                    DispatchStep::Done(vals) => {
                        if !vals.is_empty()
                            && let (Some(rty), Some(rp)) =
                                (sig.as_ref().and_then(|s| s.result.as_ref()), async_retptr)
                        {
                            store_flat_result_to_mem(mem_id, encoding, rty, &vals, rp)?;
                        }
                        Ok(DispatchStep::Done(vec![CoreVal::I32(
                            SUBTASK_RETURNED as i32,
                        )]))
                    }
                    other => Ok(DispatchStep::AsyncSubtaskReturned(Box::new(other))),
                }
            }
        }
    }

    pub fn release_borrows(&mut self, guards: &[BorrowGuard]) {
        for &g in guards {
            match g {
                BorrowGuard::DirectRep { owner_handle } => self.resources.borrow_exit(owner_handle),
                BorrowGuard::BorrowHandle { borrow_handle } => {
                    self.resources.release_borrow_handle(borrow_handle);
                }
            }
        }
    }

    pub fn reclaim_dropped_host_resource(&mut self, dropped: &HostResource) {
        crate::fs::close_dropped_descriptor(dropped);
        crate::sockets::close_dropped_socket(dropped);
        crate::http::reclaim_dropped_http_resource(
            &mut self.stream_buffers,
            &mut self.stream_trailers,
            dropped,
        );
        match dropped {
            HostResource::HttpRequest {
                body_stream,
                trailers_future,
                ..
            }
            | HostResource::HttpResponse {
                body_stream,
                trailers_future,
                ..
            } => {
                if let Some(sh) = body_stream {
                    let _ = self.async_state.stream_drop_readable(*sh);
                }
                if let Some(fh) = trailers_future {
                    let _ = self.async_state.future_drop_readable(*fh);
                }
            }
            _ => {}
        }
    }

    pub fn reclaim_moved_own_handles(&mut self, handles: &[u32]) {
        for &h in handles {
            if let Ok(dropped) = self.resources.drop_handle(h) {
                self.reclaim_dropped_host_resource(&dropped);
            }
        }
    }
}

fn resolve_type_for_transfer(src_types: &[PlanType], idx: u32) -> Result<PlanType, String> {
    let t = src_types
        .get(idx as usize)
        .ok_or_else(|| format!("invalid type idx {idx}"))?
        .clone();
    match t {
        PlanType::Defined(_) => Ok(PlanType::ResolvedDefined(crate::canon::resolve_val_type(
            PlanValType::Defined(idx),
            src_types,
            0,
        )?)),
        PlanType::Func(ref ft) => Ok(PlanType::ResolvedFunc(resolve_func_type(ft, src_types)?)),
        other => Ok(other),
    }
}

/// Executes a component `start` function outside of `ACTIVE`'s `RefCell` borrow.
pub fn execute_start_call(prep: &PreparedStartCall) -> Result<Option<CanonVal>, String> {
    let core_args = lower_lifted_call_params(prep.callee_lower, &prep.sig, &prep.arg_vals)?;
    let core_rets = module_call(prep.core_func_slot, &core_args)
        .map_err(|cqe| format!("component start function trapped ({})", cqe.status))?;
    let val = lift_lifted_call_result(prep.callee_lift, prep.sig.result.as_ref(), &core_rets)?;
    if let Some(pr) = prep.post_return_slot {
        let _ = module_call(pr, &core_rets);
    }
    Ok(val)
}

/// Lowers cross-component parameters into the callee's linear memory/ABI.
pub fn lower_cross_call_params(prep: &PreparedCrossCall) -> Result<Vec<CoreVal>, String> {
    lower_lifted_call_params(prep.callee_lower, &prep.sig, &prep.arg_vals)
}

/// Runs a cross-component callee outside of `ACTIVE`'s `RefCell` borrow and
/// returns the lifted Canonical ABI result (if any) so the caller can validate
/// and move returned `own<T>` resources before lowering into the caller.
pub fn invoke_cross_callee(
    prep: &PreparedCrossCall,
    core_args: &[CoreVal],
) -> Result<Option<CanonVal>, String> {
    let core_rets = module_call(prep.callee_slot, core_args)
        .map_err(|cqe| format!("cross-component callee trapped ({})", cqe.status))?;
    let val = lift_lifted_call_result(prep.callee_lift, prep.sig.result.as_ref(), &core_rets)?;
    if let Some(pr) = prep.callee_post_return {
        let _ = module_call(pr, &core_rets);
    }
    Ok(val)
}

/// Lowers a validated cross-component return value into the caller's ABI.
pub fn finish_cross_call_lower(
    prep: &PreparedCrossCall,
    val: Option<&CanonVal>,
) -> Result<Vec<CoreVal>, String> {
    if prep.return_subtask_returned {
        if let (Some(rty), Some(v), Some(rp)) = (prep.sig.result.as_ref(), val, prep.caller_retptr)
        {
            crate::canon::lower_value_to_mem(prep.caller_lower, rty, v, rp, 0)?;
        }
        return Ok(vec![CoreVal::I32(SUBTASK_RETURNED as i32)]);
    }
    lower_lowered_call_result(
        prep.caller_lower,
        prep.sig.result.as_ref(),
        val,
        prep.caller_retptr,
    )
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
        DispatchStep::CrossCall(_) => {
            unreachable!("DispatchStep::CrossCall is handled directly by the callback dispatcher")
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
        DispatchStep::WritePreopensRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            items,
        } => {
            let mut tuples = Vec::with_capacity(items.len() * 12);
            for (h, path) in &items {
                let (p, l) = write_cabi_string(mem_id, realloc, encoding, path)?;
                tuples.extend_from_slice(&h.to_le_bytes());
                tuples.extend_from_slice(&p.to_le_bytes());
                tuples.extend_from_slice(&l.to_le_bytes());
            }
            let list_ptr = cabi_alloc(realloc, 4, tuples.len() as u32)?;
            if !tuples.is_empty() && !guest_mem_write(mem_id, list_ptr, &tuples) {
                return Err("guest memory write fault in get-directories".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&list_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(items.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteOkStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            text,
        } => {
            let (p, l) = write_cabi_string(mem_id, realloc, encoding, &text)?;
            let mut ret = [0u8; 12];
            ret[0] = 0; // Ok
            ret[4..8].copy_from_slice(&p.to_le_bytes());
            ret[8..12].copy_from_slice(&l.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteFsReadRetptr {
            mem_id,
            realloc,
            retptr,
            bytes,
            eof,
        } => {
            let (p, l) = write_cabi_bytes(mem_id, realloc, &bytes)?;
            let mut ret = [0u8; 16];
            ret[0] = 0; // Ok
            ret[4..8].copy_from_slice(&p.to_le_bytes());
            ret[8..12].copy_from_slice(&l.to_le_bytes());
            ret[12] = u8::from(eof);
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteDirEntryRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            entry,
        } => {
            let mut ret = [0u8; 20];
            ret[0] = 0; // Ok
            if let Some((dtype, name)) = entry {
                let (p, l) = write_cabi_string(mem_id, realloc, encoding, &name)?;
                ret[4] = 1; // Some
                ret[8] = dtype;
                ret[12..16].copy_from_slice(&p.to_le_bytes());
                ret[16..20].copy_from_slice(&l.to_le_bytes());
            }
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteDatagramsRetptr {
            mem_id,
            realloc,
            retptr,
            datagrams,
        } => {
            let mut items = Vec::with_capacity(datagrams.len() * 40);
            for (data, addr) in &datagrams {
                let (p, l) = write_cabi_bytes(mem_id, realloc, data)?;
                items.extend_from_slice(&p.to_le_bytes());
                items.extend_from_slice(&l.to_le_bytes());
                items.extend_from_slice(addr);
            }
            let list_ptr = cabi_alloc(realloc, 4, items.len() as u32)?;
            if !items.is_empty() && !guest_mem_write(mem_id, list_ptr, &items) {
                return Err("guest memory write fault in udp receive".to_owned());
            }
            let mut ret = [0u8; 12];
            ret[0] = 0; // Ok
            ret[4..8].copy_from_slice(&list_ptr.to_le_bytes());
            ret[8..12].copy_from_slice(&(datagrams.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteBytesListRetptr {
            mem_id,
            realloc,
            retptr,
            items,
        } => {
            let mut pairs = Vec::with_capacity(items.len() * 8);
            for b in &items {
                let (p, l) = write_cabi_bytes(mem_id, realloc, b)?;
                pairs.extend_from_slice(&p.to_le_bytes());
                pairs.extend_from_slice(&l.to_le_bytes());
            }
            let list_ptr = cabi_alloc(realloc, 4, pairs.len() as u32)?;
            if !pairs.is_empty() && !guest_mem_write(mem_id, list_ptr, &pairs) {
                return Err("guest memory write fault in bytes list".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&list_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(items.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteHeaderEntriesRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            entries,
        } => {
            let mut tuples = Vec::with_capacity(entries.len() * 16);
            for (k, v) in &entries {
                let (kp, kl) = write_cabi_string(mem_id, realloc, encoding, k)?;
                let (vp, vl) = write_cabi_bytes(mem_id, realloc, v)?;
                tuples.extend_from_slice(&kp.to_le_bytes());
                tuples.extend_from_slice(&kl.to_le_bytes());
                tuples.extend_from_slice(&vp.to_le_bytes());
                tuples.extend_from_slice(&vl.to_le_bytes());
            }
            let list_ptr = cabi_alloc(realloc, 4, tuples.len() as u32)?;
            if !tuples.is_empty() && !guest_mem_write(mem_id, list_ptr, &tuples) {
                return Err("guest memory write fault in header entries".to_owned());
            }
            let mut ret = [0u8; 8];
            ret[0..4].copy_from_slice(&list_ptr.to_le_bytes());
            ret[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &ret) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteVariantStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            mut prefix,
            text,
        } => {
            let (p, l) = write_cabi_string(mem_id, realloc, encoding, &text)?;
            prefix.extend_from_slice(&p.to_le_bytes());
            prefix.extend_from_slice(&l.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &prefix) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::ErrorContextDebugMessage {
            mem_id,
            realloc,
            encoding,
            retptr,
            msg,
        } => {
            lower_error_context_debug_message(mem_id, realloc, encoding, retptr, &msg)?;
            Ok(Vec::new())
        }
        DispatchStep::WriteOkRawListRetptr {
            mem_id,
            realloc,
            retptr,
            align,
            elem_count,
            raw,
        } => {
            let list_ptr = cabi_alloc(realloc, align, raw.len() as u32)?;
            if !raw.is_empty() && !guest_mem_write(mem_id, list_ptr, &raw) {
                return Err("guest memory write fault in list retptr".to_owned());
            }
            let mut out = [0u8; 12];
            out[0] = 0;
            out[4..8].copy_from_slice(&list_ptr.to_le_bytes());
            out[8..12].copy_from_slice(&elem_count.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &out) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::WriteUdpRecv03Retptr {
            mem_id,
            realloc,
            retptr,
            addr,
            data,
        } => {
            let ptr = cabi_alloc(realloc, 1, data.len() as u32)?;
            if !data.is_empty() && !guest_mem_write(mem_id, ptr, &data) {
                return Err("guest memory write fault in udp.receive".to_owned());
            }
            let mut out = [0u8; 44];
            out[0] = 0;
            out[4..8].copy_from_slice(&ptr.to_le_bytes());
            out[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
            out[12..44].copy_from_slice(&addr);
            if !guest_mem_write(mem_id, retptr, &out) {
                return Err("guest memory write fault at retptr".to_owned());
            }
            Ok(Vec::new())
        }
        DispatchStep::AsyncSubtaskReturned(inner) => {
            let _ = finish_dispatch_step(*inner)?;
            Ok(vec![CoreVal::I32(SUBTASK_RETURNED as i32)])
        }
        DispatchStep::AsyncSubtaskStatus(code) => Ok(vec![CoreVal::I32(code as i32)]),
        DispatchStep::FiberYieldWait { .. }
        | DispatchStep::FiberYieldSyncCall { .. }
        | DispatchStep::DriveWaitableSet { .. }
        | DispatchStep::DrivePollOnce { .. }
        | DispatchStep::DriveSyncWait { .. } => {
            unreachable!("async scheduler dispatch steps are handled by the trampoline")
        }
    }
}
