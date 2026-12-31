//! Encapsulated per-runtime Node.js host state composed of focused sub-structs.

use std::any::Any;

use crate::ext::{AsyncContextSnapshot, HostState, HostTracer};
use crate::fxhash::FxHashMap;
use crate::host::{
    CLOCK_MONOTONIC_NS, HostSqe, OP_PROC_INFO, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV,
    PROC_INFO_STDIO, RING_EBUFFER_TOO_SMALL, RING_OK, host_clock_now_ms, host_clock_read_u64,
    host_ring_submit_one,
};
use crate::node::codec::HttpAtomCache;
use crate::node::event_loop::EventLoopState;
use crate::node::io::normalize_posix_path;
use crate::runtime::Runtime;
use crate::value::{GcRef, JsValue, ShapeId, SymId};

/// Parsed framed `NodeHost` boot configuration sent by `shojs`.
#[derive(Clone, Debug, Default)]
pub struct NodeBootConfig {
    pub svc_call: u32,
    pub evt_rx: u32,
    pub parent_rx: u32,
    pub parent_tx: u32,
    pub ipc_fd: u32,
    pub ipc_serialization: String,
    pub worker_id: u32,
    pub worker_data_json: Option<String>,
    /// Preopened directory capabilities: `(cap_handle, canonical_mount_path)`.
    pub dirs: Vec<(u32, String)>,
    /// Handles from `dirs` opened read-only (`--allow-read` without `--allow-write`).
    pub ro_dirs: Vec<u32>,
    pub conditions: Vec<String>,
    pub preloads: Vec<String>,
    pub exec_argv: Vec<String>,
    pub sandbox_argv: Vec<String>,
    pub entry_path: Option<String>,
    pub mode: String,
    pub print_result: bool,
    pub no_strip_types: bool,
    pub test_name_pattern: Option<String>,
}

impl NodeBootConfig {
    /// Returns whether erasable TypeScript type-stripping is enabled (default `true`).
    #[inline]
    pub const fn strip_types(&self) -> bool {
        !self.no_strip_types
    }

    /// Parses a length-prefixed `(key, value)` payload from
    /// [`sho_abi::session::SessionReq::NodeHost`].
    pub fn parse_framed(payload: &[u8]) -> Self {
        let mut cfg = Self::default();
        for (k, v) in sho_abi::session::KvIter::new(payload) {
            match k {
                "svc_call" => cfg.svc_call = v.parse().unwrap_or(0),
                "evt_rx" => cfg.evt_rx = v.parse().unwrap_or(0),
                "parent_rx" => cfg.parent_rx = v.parse().unwrap_or(0),
                "parent_tx" => cfg.parent_tx = v.parse().unwrap_or(0),
                "ipc_fd" => cfg.ipc_fd = v.parse().unwrap_or(0),
                "ipc_serialization" => cfg.ipc_serialization = v.to_owned(),
                "worker_id" => cfg.worker_id = v.parse().unwrap_or(0),
                "worker_data" => cfg.worker_data_json = Some(v.to_owned()),
                "dir" => {
                    if let Some((h_str, path)) = v.split_once(':')
                        && let Ok(h) = h_str.parse::<u32>()
                    {
                        cfg.dirs.push((h, normalize_posix_path(path)));
                    }
                }
                "ro_dir" => {
                    if let Ok(h) = v.parse::<u32>() {
                        cfg.ro_dirs.push(h);
                    }
                }
                "cond" => cfg.conditions.push(v.to_owned()),
                "require" => cfg.preloads.push(v.to_owned()),
                "exec_arg" => cfg.exec_argv.push(v.to_owned()),
                "sandbox_arg" => cfg.sandbox_argv.push(v.to_owned()),
                "entry" => {
                    if !v.is_empty() {
                        cfg.entry_path = Some(v.to_owned());
                    }
                }
                "mode" => cfg.mode = v.to_owned(),
                "print" => cfg.print_result = v == "1",
                "strip_types" => cfg.no_strip_types = v == "0",
                "test_name_pattern" if !v.is_empty() => {
                    cfg.test_name_pattern = Some(v.to_owned());
                }
                _ => {}
            }
        }
        // Sort longest mount prefix first for unambiguous capability path resolution.
        cfg.dirs.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        cfg
    }
}

struct ProcessState {
    argv: Vec<String>,
    argv_loaded: bool,
    env: FxHashMap<String, String>,
    env_loaded: bool,
    cwd: String,
    stdin_handle: u32,
    stdout_handle: u32,
    stderr_handle: u32,
    exit_code: Option<i32>,
    boot_ms: f64,
    boot_mono_ns: u64,
}

impl ProcessState {
    fn new() -> Self {
        let cwd = query_proc_info_cwd().unwrap_or_else(|| "/".to_owned());
        let (stdin_handle, stdout_handle, stderr_handle) = query_proc_info_stdio();
        let boot_ms = host_clock_now_ms();
        let boot_mono_ns = host_clock_read_u64(CLOCK_MONOTONIC_NS)
            .unwrap_or_else(|| (boot_ms.max(0) as u64).saturating_mul(1_000_000));
        Self {
            argv: Vec::new(),
            argv_loaded: false,
            env: FxHashMap::default(),
            env_loaded: false,
            cwd,
            stdin_handle,
            stdout_handle,
            stderr_handle,
            exit_code: None,
            boot_ms: boot_ms as f64,
            boot_mono_ns,
        }
    }

    fn ensure_argv(&mut self) {
        if !self.argv_loaded {
            self.argv_loaded = true;
            self.argv = query_proc_info_nul_list(PROC_INFO_ARGV).unwrap_or_default();
        }
    }

    fn ensure_env(&mut self) {
        if !self.env_loaded {
            self.env_loaded = true;
            let env_raw = query_proc_info_nul_list(PROC_INFO_ENV).unwrap_or_default();
            self.env.reserve(env_raw.len());
            for item in env_raw {
                if let Some((k, v)) = item.split_once('=') {
                    self.env.insert(k.to_owned(), v.to_owned());
                }
            }
        }
    }
}

struct IoCacheState {
    read_buf_pool: Vec<Vec<u8>>,
    send_buf_pool: Vec<Vec<u8>>,
    readdir_scratch: Vec<u8>,
    stats_shape: Option<ShapeId>,
    http_head_shape: Option<ShapeId>,
    tls_feed_shape: Option<ShapeId>,
    http_atoms: Option<Box<HttpAtomCache>>,
}

impl IoCacheState {
    fn new() -> Self {
        Self {
            read_buf_pool: Vec::with_capacity(16),
            send_buf_pool: Vec::with_capacity(16),
            readdir_scratch: Vec::new(),
            stats_shape: None,
            http_head_shape: None,
            tls_feed_shape: None,
            http_atoms: None,
        }
    }

    fn take_read_buf(&mut self, len: usize) -> Vec<u8> {
        if let Some(pos) = self.read_buf_pool.iter().position(|b| b.capacity() >= len) {
            let mut b = self.read_buf_pool.swap_remove(pos);
            if b.len() < len {
                b.resize(len, 0);
            } else {
                b.truncate(len);
            }
            return b;
        }
        vec![0u8; len]
    }

    fn recycle_read_buf(&mut self, buf: Vec<u8>) {
        if self.read_buf_pool.len() < 16
            && buf.capacity() >= 16 * 1024
            && buf.capacity() <= 128 * 1024
        {
            self.read_buf_pool.push(buf);
        }
    }

    fn take_send_buf(&mut self, needed: usize) -> Vec<u8> {
        let mut buf = if let Some(pos) = self
            .send_buf_pool
            .iter()
            .position(|b| b.capacity() >= needed)
        {
            self.send_buf_pool.swap_remove(pos)
        } else {
            Vec::with_capacity(needed.max(256))
        };
        buf.clear();
        buf
    }

    fn recycle_send_buf(&mut self, mut buf: Vec<u8>) {
        if self.send_buf_pool.len() < 16 && buf.capacity() >= 64 && buf.capacity() <= 128 * 1024 {
            buf.clear();
            self.send_buf_pool.push(buf);
        }
    }
}

#[derive(Default)]
struct WorkerIpcState {
    evt_rx_ud: Option<u64>,
    parent_rx_ud: Option<u64>,
    active_refed_workers: u32,
    parent_port_refed: bool,
}

#[derive(Default)]
struct BootstrapState {
    roots: FxHashMap<String, JsValue>,
    vm_lex_envs: FxHashMap<GcRef, FxHashMap<SymId, (JsValue, bool)>>,
    entry_ran: bool,
    globals_loaded: bool,
    loading_globals: bool,
    lazy_global_getters: FxHashMap<SymId, GcRef>,
    loaded_bundles: u32,
}

/// Active Node.js host state attached to `Runtime::host_state` when booted by `shojs`.
pub struct NodeState {
    boot: NodeBootConfig,
    proc: ProcessState,
    io: IoCacheState,
    ipc: WorkerIpcState,
    bootstrap: BootstrapState,
    event_loop: EventLoopState,
    pub(crate) esm_paths: FxHashMap<(String, String), String>,
    pub(crate) last_export: Option<(String, String, String)>,
}

impl NodeState {
    pub fn from_boot(mut boot: NodeBootConfig) -> Self {
        for (_, path) in &mut boot.dirs {
            *path = normalize_posix_path(path);
        }
        boot.dirs.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        Self {
            boot,
            proc: ProcessState::new(),
            io: IoCacheState::new(),
            ipc: WorkerIpcState::default(),
            bootstrap: BootstrapState::default(),
            event_loop: EventLoopState::new(),
            esm_paths: FxHashMap::default(),
            last_export: None,
        }
    }

    #[inline]
    pub(crate) fn boot(&self) -> &NodeBootConfig {
        &self.boot
    }

    #[inline]
    pub(crate) fn argv(&mut self) -> &[String] {
        self.proc.ensure_argv();
        &self.proc.argv
    }

    #[inline]
    pub(crate) fn env(&mut self) -> &FxHashMap<String, String> {
        self.proc.ensure_env();
        &self.proc.env
    }

    #[inline]
    pub(crate) fn env_mut(&mut self) -> &mut FxHashMap<String, String> {
        self.proc.ensure_env();
        &mut self.proc.env
    }

    #[inline]
    pub(crate) fn cwd(&self) -> &str {
        &self.proc.cwd
    }

    #[inline]
    pub(crate) fn set_cwd(&mut self, cwd: String) {
        self.proc.cwd = cwd;
    }

    #[inline]
    pub(crate) fn stdin_handle(&self) -> u32 {
        self.proc.stdin_handle
    }

    #[inline]
    pub(crate) fn stdio_handles(&self) -> (u32, u32, u32) {
        (
            self.proc.stdin_handle,
            self.proc.stdout_handle,
            self.proc.stderr_handle,
        )
    }

    #[inline]
    pub(crate) fn exit_code(&self) -> Option<i32> {
        self.proc.exit_code
    }

    #[inline]
    pub(crate) fn set_exit_code(&mut self, code: Option<i32>) {
        self.proc.exit_code = code;
    }

    #[inline]
    pub(crate) fn boot_ms(&self) -> f64 {
        self.proc.boot_ms
    }

    #[inline]
    pub(crate) fn boot_mono_ns(&self) -> u64 {
        self.proc.boot_mono_ns
    }

    // ---- Reusable I/O buffer pools & shape/atom caches ----

    pub(crate) fn take_read_buf(&mut self, len: usize) -> Vec<u8> {
        self.io.take_read_buf(len)
    }

    pub(crate) fn recycle_read_buf(&mut self, buf: Vec<u8>) {
        self.io.recycle_read_buf(buf);
    }

    pub(crate) fn take_send_buf(&mut self, needed: usize) -> Vec<u8> {
        self.io.take_send_buf(needed)
    }

    pub(crate) fn recycle_send_buf(&mut self, buf: Vec<u8>) {
        self.io.recycle_send_buf(buf);
    }

    #[inline]
    pub(crate) fn take_readdir_scratch(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.io.readdir_scratch)
    }

    #[inline]
    pub(crate) fn return_readdir_scratch(&mut self, buf: Vec<u8>) {
        self.io.readdir_scratch = buf;
    }

    #[inline]
    pub(crate) fn stats_shape(&self) -> Option<ShapeId> {
        self.io.stats_shape
    }

    #[inline]
    pub(crate) fn set_stats_shape(&mut self, shape: ShapeId) {
        self.io.stats_shape = Some(shape);
    }

    #[inline]
    pub(crate) fn http_head_shape(&self) -> Option<ShapeId> {
        self.io.http_head_shape
    }

    #[inline]
    pub(crate) fn set_http_head_shape(&mut self, shape: ShapeId) {
        self.io.http_head_shape = Some(shape);
    }

    #[inline]
    pub(crate) fn tls_feed_shape(&self) -> Option<ShapeId> {
        self.io.tls_feed_shape
    }

    #[inline]
    pub(crate) fn set_tls_feed_shape(&mut self, shape: ShapeId) {
        self.io.tls_feed_shape = Some(shape);
    }

    #[inline]
    pub(crate) fn http_atoms(&self) -> Option<&HttpAtomCache> {
        self.io.http_atoms.as_deref()
    }

    #[inline]
    pub(crate) fn set_http_atoms(&mut self, atoms: Box<HttpAtomCache>) {
        self.io.http_atoms = Some(atoms);
    }

    // ---- Worker IPC channel state ----

    #[inline]
    pub(crate) fn evt_rx_ud(&self) -> Option<u64> {
        self.ipc.evt_rx_ud
    }

    #[inline]
    pub(crate) fn set_evt_rx_ud(&mut self, ud: Option<u64>) {
        self.ipc.evt_rx_ud = ud;
    }

    #[inline]
    pub(crate) fn parent_rx_ud(&self) -> Option<u64> {
        self.ipc.parent_rx_ud
    }

    #[inline]
    pub(crate) fn set_parent_rx_ud(&mut self, ud: Option<u64>) {
        self.ipc.parent_rx_ud = ud;
    }

    #[inline]
    pub(crate) fn active_refed_workers(&self) -> u32 {
        self.ipc.active_refed_workers
    }

    pub(crate) fn adjust_refed_workers(&mut self, delta: i32) {
        if delta > 0 {
            self.ipc.active_refed_workers =
                self.ipc.active_refed_workers.saturating_add(delta as u32);
        } else if delta < 0 {
            self.ipc.active_refed_workers = self
                .ipc
                .active_refed_workers
                .saturating_sub(delta.unsigned_abs());
        }
        if let Some(ud) = self.ipc.evt_rx_ud {
            self.event_loop
                .set_async_op_ref(ud, self.ipc.active_refed_workers > 0);
        }
    }

    #[inline]
    pub(crate) fn parent_port_refed(&self) -> bool {
        self.ipc.parent_port_refed
    }

    pub(crate) fn set_parent_port_refed(&mut self, refed: bool) {
        self.ipc.parent_port_refed = refed;
        if let Some(ud) = self.ipc.parent_rx_ud {
            self.event_loop.set_async_op_ref(ud, refed);
        }
    }

    // ---- Event loop facades ----

    #[inline]
    pub(super) fn event_loop(&self) -> &EventLoopState {
        &self.event_loop
    }

    #[inline]
    pub(super) fn event_loop_mut(&mut self) -> &mut EventLoopState {
        &mut self.event_loop
    }

    #[inline]
    pub(crate) fn push_next_tick(
        &mut self,
        cb: JsValue,
        args: Vec<JsValue>,
        async_ctx: AsyncContextSnapshot,
    ) {
        self.event_loop.push_next_tick(cb, args, async_ctx);
    }

    #[inline]
    pub(crate) fn schedule_immediate(
        &mut self,
        cb: JsValue,
        args: Vec<JsValue>,
        async_ctx: AsyncContextSnapshot,
    ) -> u32 {
        self.event_loop.schedule_immediate(cb, args, async_ctx)
    }

    #[inline]
    pub(crate) fn clear_immediate(&mut self, id: u32) {
        self.event_loop.clear_immediate(id);
    }

    #[inline]
    pub(crate) fn set_immediate_ref(&mut self, id: u32, refed: bool) {
        self.event_loop.set_immediate_ref(id, refed);
    }

    #[inline]
    pub(crate) fn set_async_op_ref(&mut self, ud: u64, refed: bool) {
        self.event_loop.set_async_op_ref(ud, refed);
    }

    /// Cancels a pending async op: if its SQE is still queued, removes it and
    /// recycles its read buffer (returning `true` so callers skip `OP_CANCEL`);
    /// otherwise marks the in-flight op unref'd and non-multishot (`false`).
    pub(crate) fn cancel_async_op(&mut self, ud: u64) -> bool {
        if let Some(buf) = self.event_loop.cancel_or_disarm_op(ud) {
            if !buf.is_empty() {
                self.io.recycle_read_buf(buf);
            }
            return true;
        }
        false
    }

    // ---- Bootstrap & GC roots ----

    #[inline]
    pub(crate) fn root(&self, name: &str) -> Option<JsValue> {
        self.bootstrap.roots.get(name).copied()
    }

    #[inline]
    pub(crate) fn set_root(&mut self, name: impl Into<String>, val: JsValue) {
        self.bootstrap.roots.insert(name.into(), val);
    }

    #[inline]
    pub(crate) fn vm_lex_env(&self, sandbox: GcRef) -> Option<&FxHashMap<SymId, (JsValue, bool)>> {
        self.bootstrap.vm_lex_envs.get(&sandbox)
    }

    #[inline]
    pub(crate) fn take_vm_lex_env(
        &mut self,
        sandbox: GcRef,
    ) -> Option<FxHashMap<SymId, (JsValue, bool)>> {
        self.bootstrap.vm_lex_envs.remove(&sandbox)
    }

    #[inline]
    pub(crate) fn set_vm_lex_env(
        &mut self,
        sandbox: GcRef,
        env: FxHashMap<SymId, (JsValue, bool)>,
    ) {
        self.bootstrap.vm_lex_envs.insert(sandbox, env);
    }

    pub(super) fn take_unrun_cjs_entry(&mut self) -> Option<String> {
        if !self.bootstrap.entry_ran
            && matches!(self.boot.mode.as_str(), "commonjs" | "cjs")
            && self.boot.entry_path.is_some()
        {
            self.bootstrap.entry_ran = true;
            self.boot.entry_path.clone()
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn globals_loaded(&self) -> bool {
        self.bootstrap.globals_loaded
    }

    #[inline]
    pub(super) fn begin_loading_globals(&mut self) -> bool {
        if self.bootstrap.globals_loaded || self.bootstrap.loading_globals {
            return false;
        }
        self.bootstrap.loading_globals = true;
        true
    }

    #[inline]
    pub(super) fn mark_globals_loaded(&mut self) {
        self.bootstrap.lazy_global_getters.clear();
        self.bootstrap.globals_loaded = true;
        self.bootstrap.loading_globals = false;
    }

    #[inline]
    pub(super) fn abort_loading_globals(&mut self) {
        self.bootstrap.loading_globals = false;
    }

    #[inline]
    pub(super) fn insert_lazy_global_getter(&mut self, sym: SymId, getter_ref: GcRef) {
        self.bootstrap.lazy_global_getters.insert(sym, getter_ref);
    }

    #[inline]
    pub(super) fn lazy_global_getters_snapshot(&self) -> FxHashMap<SymId, GcRef> {
        self.bootstrap.lazy_global_getters.clone()
    }

    #[inline]
    pub(super) fn try_mark_bundle_loading(&mut self, bundle_id: u32) -> bool {
        let bit = 1u32 << bundle_id;
        if (self.bootstrap.loaded_bundles & bit) != 0 {
            return false;
        }
        self.bootstrap.loaded_bundles |= bit;
        true
    }

    #[inline]
    pub(super) fn unmark_bundle_loaded(&mut self, bundle_id: u32) {
        self.bootstrap.loaded_bundles &= !(1u32 << bundle_id);
    }

    fn trace_roots_inner(&self, tracer: &mut HostTracer<'_>) {
        self.event_loop.trace_roots(tracer);
        for &v in self.bootstrap.roots.values() {
            tracer.mark_value(v);
        }
        for bindings in self.bootstrap.vm_lex_envs.values() {
            for &(val, _) in bindings.values() {
                tracer.mark_value(val);
            }
        }
        if let Some(ref atoms) = self.io.http_atoms {
            atoms.trace_roots(tracer);
        }
    }
}

impl HostState for NodeState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace_roots(&self, tracer: &mut HostTracer<'_>) {
        self.trace_roots_inner(tracer);
    }

    fn sweep_weak_refs(&mut self, is_live: &dyn Fn(GcRef) -> bool) {
        self.bootstrap
            .vm_lex_envs
            .retain(|&sandbox_ref, _| is_live(sandbox_ref));
    }

    fn exit_code(&self) -> Option<i32> {
        self.proc.exit_code
    }
}

#[inline]
pub(crate) fn node_state(rt: &Runtime) -> Option<&NodeState> {
    rt.host_state::<NodeState>()
}

#[inline]
pub(crate) fn node_state_mut(rt: &mut Runtime) -> Option<&mut NodeState> {
    rt.host_state_mut::<NodeState>()
}

fn query_proc_info_nul_list(flags: u16) -> Option<Vec<String>> {
    let mut buf = vec![0u8; 4096];
    loop {
        let cqe = host_ring_submit_one(HostSqe {
            opcode: OP_PROC_INFO,
            flags,
            ptr: buf.as_mut_ptr() as usize,
            len: buf.len() as u32,
            ..HostSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let need = cqe.aux as usize;
            if need == 0 || need > 1024 * 1024 {
                return None;
            }
            buf.resize(need, 0);
            continue;
        }
        if cqe.status < 0 {
            return None;
        }
        let data = &buf[..cqe.status as usize];
        let mut out = Vec::new();
        for chunk in data.split(|&b| b == 0) {
            if !chunk.is_empty() {
                out.push(String::from_utf8_lossy(chunk).into_owned());
            }
        }
        return Some(out);
    }
}

fn query_proc_info_cwd() -> Option<String> {
    let mut buf = vec![0u8; 1024];
    loop {
        let cqe = host_ring_submit_one(HostSqe {
            opcode: OP_PROC_INFO,
            flags: PROC_INFO_CWD,
            ptr: buf.as_mut_ptr() as usize,
            len: buf.len() as u32,
            ..HostSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let need = cqe.aux as usize;
            if need == 0 || need > 65_536 {
                return None;
            }
            buf.resize(need, 0);
            continue;
        }
        if cqe.status < 0 {
            return None;
        }
        return Some(String::from_utf8_lossy(&buf[..cqe.status as usize]).into_owned());
    }
}

fn query_proc_info_stdio() -> (u32, u32, u32) {
    let mut out = [0u8; 12];
    let cqe = host_ring_submit_one(HostSqe {
        opcode: OP_PROC_INFO,
        flags: PROC_INFO_STDIO,
        ptr: out.as_mut_ptr() as usize,
        len: 12,
        ..HostSqe::default()
    });
    if cqe.status == RING_OK {
        (
            u32::from_le_bytes(out[0..4].try_into().unwrap()),
            u32::from_le_bytes(out[4..8].try_into().unwrap()),
            u32::from_le_bytes(out[8..12].try_into().unwrap()),
        )
    } else {
        (0, 0, 0)
    }
}
