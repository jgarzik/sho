//! Opt-in Node.js and Web platform runtime inside `shomado-js`.
//!
//! Strictly inactive by default (leaving pure ECMA-262 / Test262 untouched);
//! activated only when `shojs` sends the `\0NODE_HOST\n...` boot envelope over
//! `eval_ipc`. All host I/O flows through `sho.ring_enter` (`OP_FS_*`,
//! `OP_NET_*`, `OP_DNS_RESOLVE`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`,
//! `OP_TIMEOUT`) plus the `shojs` pure-Rust host service channel (`zlib`,
//! `crypto`, `tls`, `os`, `worker_threads`).

pub mod bindings;
pub mod loader;

use std::collections::VecDeque;

use crate::ext::{HostClassOps, HostPropDescriptor, HostPropResult};
use crate::fxhash::FxHashMap;
use crate::gc::PropertyAttrs;

use crate::host::{
    FS_OPEN_READ, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES,
    OP_CANCEL, OP_FS_OPENAT, OP_FS_READ, OP_FS_STAT, OP_IO_CLOSE, OP_IPC_RECV, OP_PROC_INFO,
    OP_TIMEOUT, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO,
    RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT, RING_EINVAL, RING_EIO,
    RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_MORE, RING_OK, host_clock_now_ms,
    host_drain_stashed_cqes, host_ipc_call, host_ring_enter, host_ring_submit_one, host_stash_cqes,
    host_unstash_cqes_front,
};
use crate::runtime::{Runtime, TimerEntry};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId, format_number};

// Service request opcodes and async worker event tags from shared `sho-abi`.
pub use sho_abi::broker::*;

/// Parsed `\0NODE_HOST\n...` boot configuration sent by `shojs`.
#[derive(Clone, Debug, Default)]
pub struct NodeBootConfig {
    pub svc_call: u32,
    pub evt_rx: u32,
    pub parent_rx: u32,
    pub parent_tx: u32,
    pub worker_id: u32,
    pub worker_data_json: Option<String>,
    /// Preopened directory capabilities: `(cap_handle, canonical_mount_path)`.
    pub dirs: Vec<(u32, String)>,
    /// Handles from `dirs` opened read-only (`--allow-read` without `--allow-write`).
    pub ro_dirs: Vec<u32>,
    pub conditions: Vec<String>,
    pub preloads: Vec<String>,
    pub entry_path: Option<String>,
    pub mode: String,
    pub print_result: bool,
}

impl NodeBootConfig {
    pub fn parse(body: &str) -> Self {
        let mut cfg = Self::default();
        for line in body.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k {
                "svc_call" => cfg.svc_call = v.parse().unwrap_or(0),
                "evt_rx" => cfg.evt_rx = v.parse().unwrap_or(0),
                "parent_rx" => cfg.parent_rx = v.parse().unwrap_or(0),
                "parent_tx" => cfg.parent_tx = v.parse().unwrap_or(0),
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
                "entry" => {
                    if !v.is_empty() {
                        cfg.entry_path = Some(v.to_owned());
                    }
                }
                "mode" => cfg.mode = v.to_owned(),
                "print" => cfg.print_result = v == "1",
                _ => {}
            }
        }
        // Sort longest mount prefix first for unambiguous capability path resolution.
        cfg.dirs.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        cfg
    }
}

/// Callback invoked when an async `sho.ring_enter` operation completes.
pub type AsyncIoCallback = fn(&mut Runtime, u64, GuestCqe, &mut PendingAsyncOp) -> JsResult<()>;

/// Heap-pinned buffers and JS callback state for an in-flight `sho.ring_enter` op.
pub struct PendingAsyncOp {
    pub user_data: u64,
    /// When `true`, keeps the Node event loop alive (unref'd handles do not).
    pub refed: bool,
    /// When `true`, remains registered across `RING_MORE` CQEs (multishot accept).
    pub multishot: bool,
    /// Primary pinned byte buffer (e.g., recv/read/stat/dns output or send payload).
    pub buf: Vec<u8>,
    /// Secondary pinned byte buffer (e.g., sockaddr or descriptor bytes).
    pub aux_buf: Box<[u8]>,
    /// Optional 16-byte descriptor buffer (kept pinned until CQE).
    pub desc: Box<[u8]>,
    /// Associated JS callback/target object (GC-rooted).
    pub js_cb: JsValue,
    /// Associated JS auxiliary value (e.g. socket/server/promise resolve/reject, GC-rooted).
    pub js_aux: JsValue,
    /// Associated JS extra value (GC-rooted).
    pub js_extra: JsValue,
    /// Numeric tag (fd handle, worker id, etc.).
    pub tag: u64,
    pub on_complete: AsyncIoCallback,
}

/// Scheduled `setImmediate` callback entry.
pub struct ImmediateEntry {
    pub id: u32,
    pub callback: JsValue,
    pub args: Vec<JsValue>,
    pub refed: bool,
}

/// Decoded `statx` 88-byte record from `OP_FS_STAT`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StatRecord {
    pub size: u64,
    pub ino: u64,
    pub dev: u64,
    pub nlink: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub blksize: u32,
    pub blocks: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub atime_sec: i64,
    pub atime_nsec: u32,
    pub btime_sec: i64,
    pub btime_nsec: u32,
}

impl StatRecord {
    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < FS_STAT_RECORD_SIZE {
            return None;
        }
        Some(Self {
            size: u64::from_le_bytes(b[0..8].try_into().ok()?),
            ino: u64::from_le_bytes(b[8..16].try_into().ok()?),
            dev: u64::from_le_bytes(b[16..24].try_into().ok()?),
            nlink: u32::from_le_bytes(b[24..28].try_into().ok()?),
            mode: u32::from_le_bytes(b[28..32].try_into().ok()?),
            uid: u32::from_le_bytes(b[32..36].try_into().ok()?),
            gid: u32::from_le_bytes(b[36..40].try_into().ok()?),
            blksize: u32::from_le_bytes(b[40..44].try_into().ok()?),
            blocks: u64::from_le_bytes(b[44..52].try_into().ok()?),
            mtime_sec: i64::from_le_bytes(b[52..60].try_into().ok()?),
            mtime_nsec: u32::from_le_bytes(b[60..64].try_into().ok()?),
            atime_sec: i64::from_le_bytes(b[64..72].try_into().ok()?),
            atime_nsec: u32::from_le_bytes(b[72..76].try_into().ok()?),
            btime_sec: i64::from_le_bytes(b[76..84].try_into().ok()?),
            btime_nsec: u32::from_le_bytes(b[84..88].try_into().ok()?),
        })
    }

    pub fn is_file(&self) -> bool {
        (self.mode & 0o170000) == 0o100000
    }

    pub fn is_dir(&self) -> bool {
        (self.mode & 0o170000) == 0o040000
    }

    pub fn is_symlink(&self) -> bool {
        (self.mode & 0o170000) == 0o120000
    }

    pub fn is_fifo(&self) -> bool {
        (self.mode & 0o170000) == 0o010000
    }

    pub fn is_socket(&self) -> bool {
        (self.mode & 0o170000) == 0o140000
    }
}

/// RAII guard for a host ring capability descriptor (`fd`, socket, or process
/// handle) that automatically issues `OP_IO_CLOSE` on drop unless disarmed via
/// [`RingFd::into_raw`].
pub struct RingFd(u32);

impl RingFd {
    #[inline]
    pub const fn new(handle: u32) -> Self {
        Self(handle)
    }

    #[inline]
    pub const fn raw(&self) -> u32 {
        self.0
    }

    #[inline]
    pub fn into_raw(mut self) -> u32 {
        let h = self.0;
        self.0 = 0;
        h
    }
}

impl Drop for RingFd {
    fn drop(&mut self) {
        if self.0 != 0 {
            let h = self.0;
            self.0 = 0;
            let _ = host_ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: h,
                ..GuestSqe::default()
            });
        }
    }
}

/// Little-endian binary request encoder for `shojs` `SVC_*` IPC frames.
#[derive(Default)]
pub struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn push_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn push_len16_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len().min(u16::MAX as usize);
        self.push_u16(len as u16);
        self.buf.extend_from_slice(&bytes[..len]);
    }

    #[inline]
    pub fn push_len32_bytes(&mut self, data: &[u8]) {
        self.push_u32(data.len() as u32);
        self.buf.extend_from_slice(data);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

/// Little-endian binary response reader for `shojs` `SVC_*` IPC frames.
pub struct WireReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Option<u32> {
        let end = self.pos.checked_add(4)?;
        let bytes: [u8; 4] = self.data.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(u32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn read_len32_bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.read_u32()? as usize;
        let end = self.pos.checked_add(len)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
}

/// Cached common HTTP/1.1 JS strings and interned header `SymId`s (GC-rooted
/// by `NodeState::trace_roots`), avoiding repeated per-request string heap
/// allocations and interner lookups inside `b_http_parse_head` / `b_http_collect_headers`.
pub struct HttpAtomCache {
    pub s_11: JsValue,
    pub s_10: JsValue,
    pub s_get: JsValue,
    pub s_post: JsValue,
    pub s_put: JsValue,
    pub s_delete: JsValue,
    pub s_head: JsValue,
    pub s_ok: JsValue,
    pub s_keep_alive: JsValue,
    pub s_close: JsValue,
    pub s_app_json: JsValue,
    pub s_text_plain: JsValue,
    pub s_app_octet: JsValue,
    pub s_chunked: JsValue,
    pub s_host_h: JsValue,
    pub s_conn_h: JsValue,
    pub s_ct_h: JsValue,
    pub s_cl_h: JsValue,
    pub s_te_h: JsValue,
    pub s_date_h: JsValue,
    pub sym_host: SymId,
    pub sym_connection: SymId,
    pub sym_content_type: SymId,
    pub sym_content_length: SymId,
    pub sym_transfer_encoding: SymId,
    pub sym_accept: SymId,
    pub sym_user_agent: SymId,
    pub sym_date: SymId,
}

impl HttpAtomCache {
    pub fn init(rt: &mut Runtime) -> Self {
        // Trigger any pending GC once up front, then allocate all 20 atom
        // strings directly on the heap without intervening `maybe_gc()` checks
        // so none can be collected before being stored into `NodeState::http_atoms`.
        rt.maybe_gc();
        let mut alloc = |s: &str| {
            JsValue::from_string(
                rt.heap
                    .alloc_string(crate::js_string::JsString::from_str_slice(s)),
            )
        };
        let s_11 = alloc("1.1");
        let s_10 = alloc("1.0");
        let s_get = alloc("GET");
        let s_post = alloc("POST");
        let s_put = alloc("PUT");
        let s_delete = alloc("DELETE");
        let s_head = alloc("HEAD");
        let s_ok = alloc("OK");
        let s_keep_alive = alloc("keep-alive");
        let s_close = alloc("close");
        let s_app_json = alloc("application/json");
        let s_text_plain = alloc("text/plain");
        let s_app_octet = alloc("application/octet-stream");
        let s_chunked = alloc("chunked");
        let s_host_h = alloc("Host");
        let s_conn_h = alloc("Connection");
        let s_ct_h = alloc("Content-Type");
        let s_cl_h = alloc("Content-Length");
        let s_te_h = alloc("Transfer-Encoding");
        let s_date_h = alloc("Date");
        let sym_host = rt.interner.intern("host");
        let sym_connection = rt.interner.intern("connection");
        let sym_content_type = rt.interner.intern("content-type");
        let sym_content_length = rt.interner.intern("content-length");
        let sym_transfer_encoding = rt.interner.intern("transfer-encoding");
        let sym_accept = rt.interner.intern("accept");
        let sym_user_agent = rt.interner.intern("user-agent");
        let sym_date = rt.interner.intern("date");
        Self {
            s_11,
            s_10,
            s_get,
            s_post,
            s_put,
            s_delete,
            s_head,
            s_ok,
            s_keep_alive,
            s_close,
            s_app_json,
            s_text_plain,
            s_app_octet,
            s_chunked,
            s_host_h,
            s_conn_h,
            s_ct_h,
            s_cl_h,
            s_te_h,
            s_date_h,
            sym_host,
            sym_connection,
            sym_content_type,
            sym_content_length,
            sym_transfer_encoding,
            sym_accept,
            sym_user_agent,
            sym_date,
        }
    }

    #[inline]
    pub fn lookup_str(&self, bytes: &[u8]) -> Option<JsValue> {
        match bytes {
            b"1.1" => Some(self.s_11),
            b"1.0" => Some(self.s_10),
            b"GET" => Some(self.s_get),
            b"POST" => Some(self.s_post),
            b"PUT" => Some(self.s_put),
            b"DELETE" => Some(self.s_delete),
            b"HEAD" => Some(self.s_head),
            b"OK" => Some(self.s_ok),
            b"keep-alive" => Some(self.s_keep_alive),
            b"close" => Some(self.s_close),
            b"application/json" => Some(self.s_app_json),
            b"text/plain" => Some(self.s_text_plain),
            b"application/octet-stream" => Some(self.s_app_octet),
            b"chunked" => Some(self.s_chunked),
            b"Host" => Some(self.s_host_h),
            b"Connection" => Some(self.s_conn_h),
            b"Content-Type" => Some(self.s_ct_h),
            b"Content-Length" => Some(self.s_cl_h),
            b"Transfer-Encoding" => Some(self.s_te_h),
            b"Date" => Some(self.s_date_h),
            _ => None,
        }
    }

    #[inline]
    pub fn lookup_header_sym(&self, key_b: &[u8]) -> Option<SymId> {
        match key_b.len() {
            4 => {
                if key_b.eq_ignore_ascii_case(b"host") {
                    Some(self.sym_host)
                } else if key_b.eq_ignore_ascii_case(b"date") {
                    Some(self.sym_date)
                } else {
                    None
                }
            }
            6 if key_b.eq_ignore_ascii_case(b"accept") => Some(self.sym_accept),
            10 => {
                if key_b.eq_ignore_ascii_case(b"connection") {
                    Some(self.sym_connection)
                } else if key_b.eq_ignore_ascii_case(b"user-agent") {
                    Some(self.sym_user_agent)
                } else {
                    None
                }
            }
            12 if key_b.eq_ignore_ascii_case(b"content-type") => Some(self.sym_content_type),
            14 if key_b.eq_ignore_ascii_case(b"content-length") => Some(self.sym_content_length),
            17 if key_b.eq_ignore_ascii_case(b"transfer-encoding") => {
                Some(self.sym_transfer_encoding)
            }
            _ => None,
        }
    }

    pub fn trace_roots(&self, out: &mut Vec<crate::value::GcRoot>) {
        for v in [
            self.s_11,
            self.s_10,
            self.s_get,
            self.s_post,
            self.s_put,
            self.s_delete,
            self.s_head,
            self.s_ok,
            self.s_keep_alive,
            self.s_close,
            self.s_app_json,
            self.s_text_plain,
            self.s_app_octet,
            self.s_chunked,
            self.s_host_h,
            self.s_conn_h,
            self.s_ct_h,
            self.s_cl_h,
            self.s_te_h,
            self.s_date_h,
        ] {
            if let Some(r) = v.as_gc_root() {
                out.push(r);
            }
        }
    }
}

/// Active Node.js host state owned by `Runtime::node` when booted by `shojs`.
pub struct NodeState {
    pub boot: NodeBootConfig,
    pub argv: Vec<String>,
    pub argv_loaded: bool,
    pub env: FxHashMap<String, String>,
    pub env_loaded: bool,
    pub cwd: String,
    pub stdin_handle: u32,
    pub stdout_handle: u32,
    pub stderr_handle: u32,
    pub exit_code: Option<i32>,
    pub exited: bool,
    pub next_tick_queue: VecDeque<(JsValue, Vec<JsValue>)>,
    pub immediate_queue: VecDeque<ImmediateEntry>,
    pub next_immediate_id: u32,
    pub next_async_ud: u64,
    pub async_ops: FxHashMap<u64, PendingAsyncOp>,
    /// Deferred async SQEs queued during the current JS turn and flushed in one
    /// batched `sho.ring_enter` call (or when reaching 128 entries).
    pub queued_sqes: Vec<GuestSqe>,
    /// Small free-list pool of reusable read/recv buffers (eliminates repeated
    /// 16–64 KiB heap allocations and zero-fill faults across steady-state I/O).
    pub read_buf_pool: Vec<Vec<u8>>,
    /// Small free-list pool of reusable send/write buffers recycled on
    /// `on_async_status_cb` completion (eliminates per-packet malloc/free churn).
    pub send_buf_pool: Vec<Vec<u8>>,
    /// Reusable 64 KiB scratch buffer for synchronous `OP_FS_READDIR`.
    pub readdir_scratch: Vec<u8>,
    /// Cached hidden-class `ShapeId` for 14-field `fs.Stats` objects.
    pub stats_shape: Option<crate::value::ShapeId>,
    /// Cached hidden-class `ShapeId` for 11-field `httpParseHead` result objects.
    pub http_head_shape: Option<crate::value::ShapeId>,
    /// Cached hidden-class `ShapeId` for 4-field `tlsFeed` result objects.
    pub tls_feed_shape: Option<crate::value::ShapeId>,
    /// Cached common HTTP/1.1 JS strings and lowercase header `SymId`s.
    pub http_atoms: Option<Box<HttpAtomCache>>,
    /// Active `OP_TIMEOUT` user_data currently armed in kernel ring for timers.
    pub armed_timer_ud: Option<u64>,
    /// Deadline (epoch ms) corresponding to `armed_timer_ud`, kept armed across
    /// I/O wakeups so timers do not cancel/re-arm on every network event.
    pub armed_timer_due_ms: Option<i64>,
    /// Cached JS references (`binding`, `internal`, hooks, `workerEventHandler`).
    pub roots: FxHashMap<String, JsValue>,
    /// `evt_rx` async recv `user_data` if currently armed.
    pub evt_rx_ud: Option<u64>,
    /// `parent_rx` async recv `user_data` if currently armed.
    pub parent_rx_ud: Option<u64>,
    /// Boot timestamp in milliseconds (for `performance.now()` / `process.uptime()`).
    pub boot_ms: f64,
    /// Number of active ref'd child `worker_threads` keeping `evt_rx` alive.
    pub active_refed_workers: u32,
    /// Whether `parentPort` keeps this worker's event loop alive.
    pub parent_port_refed: bool,
    /// Per-context lexical bindings for `node:vm` keyed by live sandbox `GcRef`.
    pub vm_lex_envs: FxHashMap<GcRef, FxHashMap<crate::value::SymId, (JsValue, bool)>>,
    /// Set once the entry CommonJS file has been executed (so REPL/subsequent calls run normally).
    pub entry_ran: bool,
    /// True once `GLOBALS_JS` has been compiled and executed in this realm.
    pub globals_loaded: bool,
    /// Re-entrancy guard while `GLOBALS_JS` is executing.
    pub loading_globals: bool,
    /// Map of installed native lazy global symbols to their placeholder getter
    /// `GcRef`, used during `ensure_node_globals_loaded` to detect and preserve
    /// any user override (via assignment OR `Object.defineProperty`).
    pub lazy_global_getters: FxHashMap<SymId, GcRef>,
    /// Bitmask of lazily loaded JS runtime bundles (bit `1 << bundle_id`).
    pub loaded_bundles: u32,
    /// Uncaught exception captured during a nested microtask/`nextTick` drain
    /// to be surfaced by `drive_node_event_loop`.
    pub uncaught_error: Option<JsValue>,
    /// Rejected promises that had no handler when rejected; inspected one by
    /// one at the end of each microtask checkpoint so remaining entries stay
    /// GC-rooted while listeners execute.
    pub unhandled_rejections: VecDeque<GcRef>,
}

impl NodeState {
    pub fn from_boot(boot: NodeBootConfig) -> Self {
        let cwd = query_proc_info_cwd().unwrap_or_else(|| "/".to_owned());
        let (stdin_handle, stdout_handle, stderr_handle) = query_proc_info_stdio();
        Self {
            boot,
            argv: Vec::new(),
            argv_loaded: false,
            env: FxHashMap::default(),
            env_loaded: false,
            cwd,
            stdin_handle,
            stdout_handle,
            stderr_handle,
            exit_code: None,
            exited: false,
            next_tick_queue: VecDeque::new(),
            immediate_queue: VecDeque::new(),
            next_immediate_id: 1,
            next_async_ud: 1,
            async_ops: FxHashMap::default(),
            queued_sqes: Vec::with_capacity(32),
            read_buf_pool: Vec::with_capacity(16),
            send_buf_pool: Vec::with_capacity(16),
            readdir_scratch: Vec::new(),
            stats_shape: None,
            http_head_shape: None,
            tls_feed_shape: None,
            http_atoms: None,
            armed_timer_ud: None,
            armed_timer_due_ms: None,
            roots: FxHashMap::default(),
            evt_rx_ud: None,
            parent_rx_ud: None,
            boot_ms: host_clock_now_ms() as f64,
            active_refed_workers: 0,
            parent_port_refed: false,
            vm_lex_envs: FxHashMap::default(),
            entry_ran: false,
            globals_loaded: false,
            loading_globals: false,
            lazy_global_getters: FxHashMap::default(),
            loaded_bundles: 0,
            uncaught_error: None,
            unhandled_rejections: VecDeque::new(),
        }
    }

    pub fn ensure_argv(&mut self) {
        if !self.argv_loaded {
            self.argv_loaded = true;
            self.argv = query_proc_info_nul_list(PROC_INFO_ARGV).unwrap_or_default();
        }
    }

    pub fn ensure_env(&mut self) {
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

    pub fn alloc_async_ud(&mut self) -> u64 {
        let id = self.next_async_ud;
        self.next_async_ud = self.next_async_ud.wrapping_add(1).max(1);
        id
    }

    pub fn trace_roots(&self, out: &mut Vec<crate::value::GcRoot>) {
        for (cb, args) in &self.next_tick_queue {
            if let Some(r) = cb.as_gc_root() {
                out.push(r);
            }
            for &a in args {
                if let Some(r) = a.as_gc_root() {
                    out.push(r);
                }
            }
        }
        for imm in &self.immediate_queue {
            if let Some(r) = imm.callback.as_gc_root() {
                out.push(r);
            }
            for &a in &imm.args {
                if let Some(r) = a.as_gc_root() {
                    out.push(r);
                }
            }
        }
        for op in self.async_ops.values() {
            if let Some(r) = op.js_cb.as_gc_root() {
                out.push(r);
            }
            if let Some(r) = op.js_aux.as_gc_root() {
                out.push(r);
            }
            if let Some(r) = op.js_extra.as_gc_root() {
                out.push(r);
            }
        }
        for &v in self.roots.values() {
            if let Some(r) = v.as_gc_root() {
                out.push(r);
            }
        }
        for bindings in self.vm_lex_envs.values() {
            for &(val, _) in bindings.values() {
                if let Some(r) = val.as_gc_root() {
                    out.push(r);
                }
            }
        }
        if let Some(r) = self.uncaught_error.and_then(JsValue::as_gc_root) {
            out.push(r);
        }
        for &prom_ref in &self.unhandled_rejections {
            out.push(crate::value::GcRoot::Object(prom_ref));
        }
        if let Some(ref atoms) = self.http_atoms {
            atoms.trace_roots(out);
        }
    }

    /// Invokes the `shojs` pure-Rust host service broker inline via
    /// `OP_IPC_CALL`, reusing thread-local request/response scratch buffers
    /// to avoid per-call heap allocations and `resp.remove(0)` memmoves.
    pub fn service_call_with<R>(
        &self,
        op: u16,
        fill_body: impl FnOnce(&mut Vec<u8>),
        parse_ok: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, String> {
        const MAX_RETAINED_SCRATCH: usize = 256 * 1024;
        thread_local! {
            static SVC_REQ_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static SVC_RESP_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        if self.boot.svc_call == 0 {
            return Err("host service channel unavailable".to_owned());
        }
        SVC_REQ_SCRATCH.with(|req_cell| {
            SVC_RESP_SCRATCH.with(|resp_cell| {
                let mut req = req_cell.borrow_mut();
                req.clear();
                req.extend_from_slice(&op.to_le_bytes());
                fill_body(&mut req);
                let mut resp = resp_cell.borrow_mut();
                let n = host_ipc_call(self.boot.svc_call, &req, &mut resp);
                if req.capacity() > MAX_RETAINED_SCRATCH {
                    req.clear();
                    req.shrink_to(64 * 1024);
                }
                let out = if n <= 0 || (n as usize) > resp.len() {
                    Err(format!("service call failed (ring status {n})"))
                } else {
                    let slice = &resp[..n as usize];
                    if slice[0] == 0 {
                        Ok(parse_ok(&slice[1..]))
                    } else {
                        Err(String::from_utf8_lossy(&slice[1..]).into_owned())
                    }
                };
                if resp.len() > MAX_RETAINED_SCRATCH {
                    resp.truncate(64 * 1024);
                    resp.shrink_to(64 * 1024);
                }
                out
            })
        })
    }

    /// Calls the `shojs` pure-Rust host service broker over `OP_IPC_CALL`.
    pub fn service_call(&self, op: u16, body: &[u8]) -> Result<Vec<u8>, String> {
        self.service_call_with(
            op,
            |buf| buf.extend_from_slice(body),
            |ok_payload| ok_payload.to_vec(),
        )
    }

    /// Resolves a POSIX path (relative to `self.cwd` or absolute) against the
    /// longest matching preopened directory capability, returning `(dir_handle, rel_path)`.
    /// Returns `Err(libc::EPERM = 1)` if no granted directory covers the path.
    pub fn resolve_dir_cap(&self, raw_path: &str) -> Result<(u32, String), i32> {
        let abs_cow: std::borrow::Cow<'_, str> = if raw_path.starts_with('/') {
            normalize_posix_path_cow(raw_path)
        } else if self.cwd == "/" {
            std::borrow::Cow::Owned(normalize_posix_path(&format!("/{raw_path}")))
        } else {
            std::borrow::Cow::Owned(normalize_posix_path(&format!("{}/{raw_path}", self.cwd)))
        };
        let abs = abs_cow.as_ref();
        for (handle, mount) in &self.boot.dirs {
            if mount == "/" {
                let rel = abs.trim_start_matches('/');
                return Ok((
                    *handle,
                    if rel.is_empty() {
                        ".".to_owned()
                    } else {
                        rel.to_owned()
                    },
                ));
            }
            if abs == mount.as_str() {
                return Ok((*handle, ".".to_owned()));
            }
            if let Some(rest) = abs.strip_prefix(mount.as_str())
                && let Some(sub) = rest.strip_prefix('/')
            {
                return Ok((
                    *handle,
                    if sub.is_empty() {
                        ".".to_owned()
                    } else {
                        sub.to_owned()
                    },
                ));
            }
        }
        Err(1) // EPERM
    }

    /// Borrows a buffer of exact length `len` from the reusable read pool,
    /// allocating a fresh zeroed buffer only on pool miss.
    pub fn take_read_buf(&mut self, len: usize) -> Vec<u8> {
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

    /// Returns a reusable read/recv buffer to the pool (bounded to 16 entries).
    pub fn recycle_read_buf(&mut self, buf: Vec<u8>) {
        if self.read_buf_pool.len() < 16
            && buf.capacity() >= 16 * 1024
            && buf.capacity() <= 128 * 1024
        {
            self.read_buf_pool.push(buf);
        }
    }

    /// Takes a pooled send/write buffer with at least `needed` capacity (or allocates one).
    pub fn take_send_buf(&mut self, needed: usize) -> Vec<u8> {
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

    /// Returns a reusable send/write buffer to the pool (bounded to 16 entries).
    pub fn recycle_send_buf(&mut self, mut buf: Vec<u8>) {
        if self.send_buf_pool.len() < 16 && buf.capacity() >= 64 && buf.capacity() <= 128 * 1024 {
            buf.clear();
            self.send_buf_pool.push(buf);
        }
    }

    /// Synchronously reads an entire file via `OP_FS_OPENAT` + `OP_FS_READ` + `OP_IO_CLOSE`.
    pub fn fs_read_file_sync(&self, path: &str) -> Result<Vec<u8>, i32> {
        let (dir_h, rel) = self.resolve_dir_cap(path)?;
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_OPENAT,
            flags: FS_OPEN_READ,
            handle: dir_h,
            ptr: rel.as_ptr() as u32,
            len: rel.len() as u32,
            arg: 0,
            user_data: 0,
        });
        if cqe.status != RING_OK {
            return Err(cqe_to_errno(cqe));
        }
        let fd = RingFd::new(cqe.aux);
        // Read directly into `out` (zero intermediate copy for small files <= 16 KiB).
        let mut out = vec![0u8; 16 * 1024];
        let mut off = 0usize;
        loop {
            if off == out.len() {
                let grow = (out.len()).clamp(64 * 1024, MAX_IO_CHUNK_BYTES);
                out.resize(off + grow, 0);
            }
            let cap = (out.len() - off).min(MAX_IO_CHUNK_BYTES);
            let rcqe = host_ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                flags: 0,
                handle: fd.raw(),
                ptr: out[off..].as_mut_ptr() as u32,
                len: cap as u32,
                arg: off as u64,
                user_data: 0,
            });
            if rcqe.status < 0 {
                return Err(cqe_to_errno(rcqe));
            }
            let n = rcqe.status as usize;
            if n == 0 {
                break;
            }
            off += n;
        }
        out.truncate(off);
        Ok(out)
    }

    /// Synchronously stats a path via `OP_FS_STAT`.
    pub fn fs_stat_sync(&self, path: &str, nofollow: bool) -> Result<StatRecord, i32> {
        let (dir_h, rel) = self.resolve_dir_cap(path)?;
        let mut out = [0u8; FS_STAT_RECORD_SIZE];
        let mut desc = [0u8; 16];
        let is_dot = rel == ".";
        if is_dot {
            desc[0..4].copy_from_slice(&0u32.to_le_bytes());
            desc[4..8].copy_from_slice(&0u32.to_le_bytes());
        } else {
            desc[0..4].copy_from_slice(&(rel.as_ptr() as u32).to_le_bytes());
            desc[4..8].copy_from_slice(&(rel.len() as u32).to_le_bytes());
        }
        desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
        desc[12..16].copy_from_slice(&(FS_STAT_RECORD_SIZE as u32).to_le_bytes());
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_STAT,
            flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
            handle: dir_h,
            ptr: desc.as_ptr() as u32,
            len: 16,
            arg: 0,
            user_data: 0,
        });
        if cqe.status != RING_OK {
            return Err(cqe_to_errno(cqe));
        }
        StatRecord::from_le_bytes(&out).ok_or(5) // EIO
    }

    /// Writes bytes directly to stdout/stderr capability handle (falls back to `OP_LOG`).
    pub fn write_stdio(&self, is_stderr: bool, data: &[u8]) {
        let handle = if is_stderr {
            self.stderr_handle
        } else {
            self.stdout_handle
        };
        if handle == 0 {
            if let Ok(s) = std::str::from_utf8(data) {
                crate::host::host_log(s.trim_end_matches('\n'));
            }
            return;
        }
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(MAX_IO_CHUNK_BYTES);
            let cqe = host_ring_submit_one(GuestSqe {
                opcode: crate::host::OP_FS_WRITE,
                flags: 0,
                handle,
                ptr: data[off..].as_ptr() as u32,
                len: chunk as u32,
                arg: u64::MAX, // append / stream fd (current offset)
                user_data: 0,
            });
            if cqe.status <= 0 {
                break;
            }
            off += cqe.status as usize;
        }
    }

    pub fn has_refed_async_ops(&self) -> bool {
        self.async_ops.values().any(|op| op.refed)
    }

    pub fn has_refed_immediates(&self) -> bool {
        self.immediate_queue.iter().any(|im| im.refed)
    }
}

/// Returns `true` if `path` is already a canonical normalized absolute POSIX path
/// (starts with `/`, no `//`, no `.` or `..` segments, no trailing `/` unless `"/"`).
#[inline]
fn is_clean_abs_posix_path(path: &str) -> bool {
    let b = path.as_bytes();
    if b.is_empty() || b[0] != b'/' {
        return false;
    }
    if b.len() == 1 {
        return true;
    }
    if b[b.len() - 1] == b'/' {
        return false;
    }
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' {
            let next = i + 1;
            if next < b.len() {
                if b[next] == b'/' {
                    return false;
                }
                if b[next] == b'.' {
                    if next + 1 == b.len() || b[next + 1] == b'/' {
                        return false;
                    }
                    if b[next + 1] == b'.' && (next + 2 == b.len() || b[next + 2] == b'/') {
                        return false;
                    }
                }
            }
        }
        i += 1;
    }
    true
}

/// Zero-allocation fast path for `normalize_posix_path` on already-clean absolute paths.
pub fn normalize_posix_path_cow(path: &str) -> std::borrow::Cow<'_, str> {
    if is_clean_abs_posix_path(path) {
        std::borrow::Cow::Borrowed(path)
    } else {
        std::borrow::Cow::Owned(normalize_posix_path(path))
    }
}

/// Normalizes a POSIX path lexically (collapsing `//`, `.`, and `..`).
pub fn normalize_posix_path(path: &str) -> String {
    if is_clean_abs_posix_path(path) {
        return path.to_owned();
    }
    let is_abs = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if !parts.is_empty() && *parts.last().unwrap() != ".." {
                    parts.pop();
                } else if !is_abs {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if is_abs {
        format!("/{}", parts.join("/"))
    } else if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

/// Maps a `GuestCqe` failure status into a positive Linux `errno`.
pub fn cqe_to_errno(cqe: GuestCqe) -> i32 {
    if cqe.aux > 0
        && matches!(
            cqe.status,
            RING_EIO | RING_EPERM | RING_ECLOSED | RING_EINVAL | RING_ECANCELED | RING_ENOENT
        )
    {
        return cqe.aux as i32;
    }
    match cqe.status {
        RING_EPERM => 1,       // EPERM
        RING_ECLOSED => 9,     // EBADF
        RING_EFAULT => 14,     // EFAULT
        RING_ELIMIT => 24,     // EMFILE
        RING_EINVAL => 22,     // EINVAL
        RING_ECANCELED => 125, // ECANCELED
        RING_ENOENT => 2,      // ENOENT
        _ => 5,                // EIO
    }
}

fn query_proc_info_nul_list(flags: u16) -> Option<Vec<String>> {
    let mut buf = vec![0u8; 4096];
    loop {
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_PROC_INFO,
            flags,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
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
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_PROC_INFO,
            flags: PROC_INFO_CWD,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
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
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_INFO,
        flags: PROC_INFO_STDIO,
        ptr: out.as_mut_ptr() as u32,
        len: 12,
        ..GuestSqe::default()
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

const GLOBALS_JS: &str = include_str!("js/globals.js");
const WEB_CORE_JS: &str = include_str!("js/web_core.js");
const WEB_EXTRA_JS: &str = include_str!("js/web_extra.js");
const PATH_JS: &str = include_str!("js/path.js");
const FS_JS: &str = include_str!("js/fs.js");
const STREAM_JS: &str = include_str!("js/stream.js");
const UTIL_ASSERT_JS: &str = include_str!("js/util_assert.js");
const MISC_T1_JS: &str = include_str!("js/misc_t1.js");
const CRYPTO_ZLIB_JS: &str = include_str!("js/crypto_zlib.js");
const NET_DNS_JS: &str = include_str!("js/net_dns.js");
const TLS_HTTP_JS: &str = include_str!("js/tls_http.js");
const PROC_JS: &str = include_str!("js/proc.js");
const WORKER_VM_TEST_JS: &str = include_str!("js/worker_vm_test.js");
const WASI_JS: &str = include_str!("js/wasi.js");

/// Ordered table of all 14 built-in Node/Web JS runtime bundles (`0..14`).
/// Shared between runtime lazy loading and `precompile_node_bundles` AOT build.
pub const NODE_BUNDLE_SOURCES: [(&str, &str); 14] = [
    ("globals", GLOBALS_JS),
    ("web_core", WEB_CORE_JS),
    ("web_extra", WEB_EXTRA_JS),
    ("path", PATH_JS),
    ("fs", FS_JS),
    ("stream", STREAM_JS),
    ("util_assert", UTIL_ASSERT_JS),
    ("misc_t1", MISC_T1_JS),
    ("crypto_zlib", CRYPTO_ZLIB_JS),
    ("net_dns", NET_DNS_JS),
    ("tls_http", TLS_HTTP_JS),
    ("proc", PROC_JS),
    ("worker_vm_test", WORKER_VM_TEST_JS),
    ("wasi", WASI_JS),
];

/// Evaluates a built-in Node/Web JS bundle (`0..13`), preferring a host-provided
/// Cranelift AOT precompiled module via `WASM_CTL_LOAD_PRECOMPILED` and falling
/// back seamlessly to runtime JS compilation when absent.
fn eval_node_bundle(rt: &mut Runtime, bundle_id: u32, src: &str) -> JsResult<JsValue> {
    if let Some((mod_id, meta)) = crate::host::host_load_precompiled(bundle_id) {
        return crate::compiler::eval_precompiled_script(rt, bundle_id, mod_id, &meta);
    }
    crate::compiler::eval_script_source(rt, src, false)
}

/// Lazily compiles and registers an individual Node/Web runtime bundle on first
/// `require()` / `import` or Web global property access.
pub fn ensure_bundle_loaded(rt: &mut Runtime, bundle_id: u32) -> JsResult<()> {
    if bundle_id == 0 || (bundle_id as usize) >= NODE_BUNDLE_SOURCES.len() {
        return Ok(());
    }
    let src = NODE_BUNDLE_SOURCES[bundle_id as usize].1;
    let bit = 1u32 << bundle_id;
    if rt
        .node
        .as_ref()
        .is_none_or(|n| (n.loaded_bundles & bit) != 0)
    {
        return Ok(());
    }
    if let Some(node) = rt.node.as_mut() {
        node.loaded_bundles |= bit;
    }
    let (binding, internal) = match rt.node.as_ref() {
        Some(n) => (
            n.roots
                .get("binding")
                .copied()
                .unwrap_or(JsValue::UNDEFINED),
            n.roots
                .get("internal")
                .copied()
                .unwrap_or(JsValue::UNDEFINED),
        ),
        None => return Ok(()),
    };
    let res = {
        let mut rt = rt.shadow_scope();
        rt.root(binding)?;
        rt.root(internal)?;
        let init_fn = eval_node_bundle(&mut rt, bundle_id, src)?;
        rt.root(init_fn)?;
        rt.call_value(init_fn, JsValue::UNDEFINED, &[binding, internal])?;
        Ok(())
    };
    if res.is_err()
        && let Some(node) = rt.node.as_mut()
    {
        node.loaded_bundles &= !bit;
    }
    res
}

const LAZY_NODE_GLOBALS: &[&str] = &[
    "process",
    "Buffer",
    "require",
    "module",
    "exports",
    "__filename",
    "__dirname",
    "setTimeout",
    "clearTimeout",
    "setInterval",
    "clearInterval",
    "setImmediate",
    "clearImmediate",
    "queueMicrotask",
    "btoa",
    "atob",
    "TextEncoder",
    "TextDecoder",
    "URL",
    "URLSearchParams",
    "structuredClone",
    "Event",
    "CustomEvent",
    "EventTarget",
    "AbortSignal",
    "AbortController",
    "performance",
    "crypto",
    "CryptoKey",
    "ReadableStream",
    "WritableStream",
    "TransformStream",
    "CountQueuingStrategy",
    "ByteLengthQueuingStrategy",
    "Headers",
    "Request",
    "Response",
    "fetch",
];

fn lazy_node_global_get(rt: &mut Runtime, idx: usize) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let sym = rt.interner.intern(LAZY_NODE_GLOBALS[idx]);
    let global_val = JsValue::from_object(rt.global_obj);
    rt.get_property_sym(global_val, sym)
}

fn lazy_node_global_set(rt: &mut Runtime, idx: usize, args: &[JsValue]) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(LAZY_NODE_GLOBALS[idx]);
    let global_obj = rt.global_obj;
    rt.define_own_data_property(global_obj, sym, val, PropertyAttrs::DATA_DEFAULT);
    Ok(JsValue::UNDEFINED)
}

macro_rules! lazy_global_table {
    ($($idx:literal),+ $(,)?) => {
        const LAZY_GLOBAL_GETTERS: &[crate::ext::HostFnCallback] = &[
            $({
                fn g(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
                    lazy_node_global_get(rt, $idx)
                }
                g
            }),+
        ];
        const LAZY_GLOBAL_SETTERS: &[crate::ext::HostFnCallback] = &[
            $({
                fn s(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
                    lazy_node_global_set(rt, $idx, args)
                }
                s
            }),+
        ];
    };
}

lazy_global_table!(
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37
);

const _: () = {
    assert!(LAZY_NODE_GLOBALS.len() == LAZY_GLOBAL_GETTERS.len());
    assert!(LAZY_NODE_GLOBALS.len() == LAZY_GLOBAL_SETTERS.len());
};

fn try_fast_format_console(rt: &Runtime, args: &[JsValue]) -> Option<String> {
    let mut out = String::new();
    for (i, &arg) in args.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        if arg.is_undefined() {
            out.push_str("undefined");
        } else if arg.is_null() {
            out.push_str("null");
        } else if let Some(b) = arg.as_bool() {
            out.push_str(if b { "true" } else { "false" });
        } else if let Some(n) = arg.as_number() {
            if n == 0.0 && n.is_sign_negative() {
                out.push_str("-0");
            } else {
                out.push_str(&format_number(n));
            }
        } else {
            let sref = arg.as_string_ref()?;
            let s = rt.heap.get_string(sref);
            if let Some(ascii) = s.as_ascii_str() {
                if i == 0 && args.len() > 1 && ascii.contains('%') {
                    return None;
                }
                out.push_str(ascii);
            } else {
                let text = s.to_rust_string_lossy();
                if i == 0 && args.len() > 1 && text.contains('%') {
                    return None;
                }
                out.push_str(&text);
            }
        }
    }
    out.push('\n');
    Some(out)
}

fn fast_console_dispatch(
    rt: &mut Runtime,
    is_stderr: bool,
    method: &str,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let globals_loaded = rt.node.as_ref().is_some_and(|n| n.globals_loaded);
    if !globals_loaded && let Some(line) = try_fast_format_console(rt, args) {
        if let Some(node) = rt.node.as_ref() {
            node.write_stdio(is_stderr, line.as_bytes());
        }
        return Ok(JsValue::UNDEFINED);
    }
    ensure_node_globals_loaded(rt)?;
    let real_console = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("defaultConsole").copied())
        .unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(method);
    let func = rt.get_property_sym(real_console, sym)?;
    rt.call_value(func, real_console, args)
}

fn fast_console_log(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "log", args)
}

fn fast_console_info(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "info", args)
}

fn fast_console_debug(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "debug", args)
}

fn fast_console_warn(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, true, "warn", args)
}

fn fast_console_err(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, true, "error", args)
}

fn real_console_val(rt: &mut Runtime) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    Ok(rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("defaultConsole").copied())
        .unwrap_or(JsValue::UNDEFINED))
}

fn fast_console_hook_get(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    _receiver: JsValue,
) -> JsResult<HostPropResult<JsValue>> {
    let globals_loaded = rt.node.as_ref().is_some_and(|n| n.globals_loaded);
    if !globals_loaded && let Some(name) = rt.interner.try_get(key) {
        let root_key = match name {
            "log" => Some("fastConsoleLog"),
            "info" => Some("fastConsoleInfo"),
            "debug" => Some("fastConsoleDebug"),
            "warn" => Some("fastConsoleWarn"),
            "error" => Some("fastConsoleErr"),
            _ => None,
        };
        if let Some(rk) = root_key
            && let Some(f) = rt.node.as_ref().and_then(|n| n.roots.get(rk).copied())
        {
            return Ok(HostPropResult::Handled(f));
        }
    }
    let real = real_console_val(rt)?;
    Ok(HostPropResult::Handled(rt.get_property_sym(real, key)?))
}

fn fast_console_hook_set(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    value: JsValue,
    _receiver: JsValue,
    strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    rt.set_property_sym(real, key, value, strict)?;
    Ok(HostPropResult::Handled(true))
}

fn fast_console_hook_has(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(HostPropResult::Handled(false));
    };
    Ok(HostPropResult::Handled(rt.has_property_sym(r, key)))
}

fn fast_console_hook_delete(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    let ok = rt.delete_property_sym(real, key, strict)?;
    Ok(HostPropResult::Handled(ok))
}

fn fast_console_hook_get_own_property(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<Option<HostPropDescriptor>>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(HostPropResult::Handled(None));
    };
    if let Some(prop) = rt.heap.get_object(r).lookup_prop(&rt.shapes, key) {
        let val = rt.heap.get_object(r).slots[prop.slot as usize];
        if val.as_accessor_ref().is_some() {
            // Never expose raw internal TAG_ACCESSOR values as a data descriptor.
            return Ok(HostPropResult::NotHandled);
        }
        Ok(HostPropResult::Handled(Some(HostPropDescriptor {
            value: val,
            writable: prop.attrs.writable(),
            enumerable: prop.attrs.enumerable(),
            configurable: prop.attrs.configurable(),
        })))
    } else {
        Ok(HostPropResult::Handled(None))
    }
}

fn fast_console_hook_own_keys(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
) -> JsResult<Vec<SymId>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(Vec::new());
    };
    let keys = rt.own_enumerable_keys(r)?;
    Ok(keys
        .iter()
        .map(|k| rt.interner.intern_js_string(k))
        .collect())
}

static FAST_CONSOLE_OPS: HostClassOps = HostClassOps {
    get: Some(fast_console_hook_get),
    set: Some(fast_console_hook_set),
    has: Some(fast_console_hook_has),
    delete: Some(fast_console_hook_delete),
    get_own_property: Some(fast_console_hook_get_own_property),
    own_keys: Some(fast_console_hook_own_keys),
    trace: None,
    finalize: None,
};

enum SavedGlobalProp {
    Data(SymId, JsValue, PropertyAttrs),
    Accessor(SymId, JsValue, JsValue, PropertyAttrs),
}

/// Lazily compiles and executes `GLOBALS_JS` on the first access to any Node/Web
/// global, CommonJS entry, or `node:*` ESM import. Zero cost for pure JS +
/// primitive `console.log` cold startups.
pub fn ensure_node_globals_loaded(rt: &mut Runtime) -> JsResult<()> {
    let Some(node) = rt.node.as_mut() else {
        return Ok(());
    };
    if node.globals_loaded || node.loading_globals {
        return Ok(());
    }
    node.loading_globals = true;

    let global_obj = rt.global_obj;
    let global_val = JsValue::from_object(global_obj);
    let sym_console = rt.interner.intern("console");
    let fast_console_val = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("fastConsole").copied());

    let mut rt = rt.shadow_scope();
    let res = (|| -> JsResult<()> {
        // Capture any user overrides (assignment OR `Object.defineProperty`,
        // both data and accessor descriptors) on lazy globals and `console`,
        // then strip our temporary native lazy accessors so `GLOBALS_JS` installs
        // its real values cleanly without re-entering our setters.
        let lazy_getters = rt
            .node
            .as_ref()
            .map(|n| n.lazy_global_getters.clone())
            .unwrap_or_default();
        let mut saved_overrides: Vec<SavedGlobalProp> = Vec::new();
        for &name in LAZY_NODE_GLOBALS {
            let sym = rt.interner.intern(name);
            let Some(prop) = rt.heap.get_object(global_obj).lookup_prop(&rt.shapes, sym) else {
                continue;
            };
            let raw = rt.heap.get_object(global_obj).slots[prop.slot as usize];
            if let Some(acc_ref) = raw.as_accessor_ref() {
                let (getter, setter) = rt.heap.get_accessor(acc_ref);
                let is_our_lazy = lazy_getters
                    .get(&sym)
                    .is_some_and(|&expected| getter.as_object_ref() == Some(expected));
                if !is_our_lazy {
                    rt.root(getter)?;
                    rt.root(setter)?;
                    saved_overrides
                        .push(SavedGlobalProp::Accessor(sym, getter, setter, prop.attrs));
                }
            } else {
                rt.root(raw)?;
                saved_overrides.push(SavedGlobalProp::Data(sym, raw, prop.attrs));
            }
        }
        if let Some(fc) = fast_console_val
            && let Some(prop) = rt
                .heap
                .get_object(global_obj)
                .lookup_prop(&rt.shapes, sym_console)
        {
            let raw = rt.heap.get_object(global_obj).slots[prop.slot as usize];
            if let Some(acc_ref) = raw.as_accessor_ref() {
                let (getter, setter) = rt.heap.get_accessor(acc_ref);
                rt.root(getter)?;
                rt.root(setter)?;
                saved_overrides.push(SavedGlobalProp::Accessor(
                    sym_console,
                    getter,
                    setter,
                    prop.attrs,
                ));
            } else if raw.0 != fc.0 {
                rt.root(raw)?;
                saved_overrides.push(SavedGlobalProp::Data(sym_console, raw, prop.attrs));
            }
        }

        // Temporarily remove both placeholder lazy accessors and any
        // configurable user overrides (including getter-only accessors like
        // `console`) so `GLOBALS_JS` can install its defaults cleanly without
        // throwing `Cannot set property ... which has only a getter`. All user
        // overrides are restored verbatim immediately after `GLOBALS_JS` runs.
        for (&sym, &expected_getter) in &lazy_getters {
            let is_placeholder = rt
                .heap
                .get_object(global_obj)
                .lookup_prop(&rt.shapes, sym)
                .and_then(|prop| {
                    let raw = rt.heap.get_object(global_obj).slots[prop.slot as usize];
                    raw.as_accessor_ref().map(|acc_ref| {
                        let (g, _) = rt.heap.get_accessor(acc_ref);
                        g.as_object_ref() == Some(expected_getter)
                    })
                })
                .unwrap_or(false);
            if is_placeholder {
                let _ = rt.delete_property_sym(global_val, sym, false);
            }
        }
        for saved in &saved_overrides {
            let (sym, attrs) = match *saved {
                SavedGlobalProp::Data(s, _, a) | SavedGlobalProp::Accessor(s, _, _, a) => (s, a),
            };
            if attrs.configurable() {
                let _ = rt.delete_property_sym(global_val, sym, false);
            }
        }

        let binding = bindings::create_internal_binding_object(&mut rt)?;
        rt.root(binding)?;
        let init_fn = eval_node_bundle(&mut rt, 0, GLOBALS_JS)?;
        rt.root(init_fn)?;
        rt.call_value(init_fn, JsValue::UNDEFINED, &[binding])?;
        let default_console = rt.get_property_sym(global_val, sym_console)?;
        if let Some(node) = rt.node.as_mut() {
            node.roots.insert("binding".to_owned(), binding);
            node.roots
                .insert("defaultConsole".to_owned(), default_console);
            node.lazy_global_getters.clear();
            node.globals_loaded = true;
            node.loading_globals = false;
        }
        if let Some((pending_mod, pending_req)) = rt.node.as_ref().and_then(|n| {
            Some((
                n.roots.get("pendingMainMod").copied()?,
                n.roots.get("pendingMainReq").copied()?,
            ))
        }) && let Some(adopt_fn) = rt
            .node
            .as_ref()
            .and_then(|n| n.roots.get("adoptMainModule").copied())
            && rt.is_callable(adopt_fn)
        {
            let real_req =
                rt.call_value(adopt_fn, JsValue::UNDEFINED, &[pending_mod, pending_req])?;
            if let Some(node) = rt.node.as_mut() {
                node.roots.insert("adoptedMainReq".to_owned(), real_req);
            }
        }
        for saved in saved_overrides {
            match saved {
                SavedGlobalProp::Data(sym, val, attrs) => {
                    rt.define_own_data_property(global_obj, sym, val, attrs);
                }
                SavedGlobalProp::Accessor(sym, getter, setter, attrs) => {
                    rt.define_own_accessor_property(global_obj, sym, getter, setter, attrs);
                }
            }
        }
        Ok(())
    })();

    if res.is_err()
        && let Some(node) = rt.node.as_mut()
    {
        node.loading_globals = false;
    }
    res
}

fn drain_node_next_ticks_hook(rt: &mut Runtime) -> JsResult<bool> {
    if !rt
        .node
        .as_ref()
        .is_some_and(|n| !n.exited && !n.next_tick_queue.is_empty())
    {
        return Ok(false);
    }
    drain_next_ticks(rt)?;
    Ok(true)
}

fn record_node_unhandled_rejection(rt: &mut Runtime, promise: GcRef) {
    if let Some(node) = rt.node.as_mut()
        && !node.exited
    {
        node.unhandled_rejections.push_back(promise);
    }
}

fn clear_node_unhandled_rejection(rt: &mut Runtime, promise: GcRef) {
    if let Some(node) = rt.node.as_mut() {
        node.unhandled_rejections.retain(|&r| r != promise);
    }
}

fn record_node_uncaught_error(rt: &mut Runtime, exc: JsValue) {
    if let Some(node) = rt.node.as_mut()
        && node.uncaught_error.is_none()
    {
        node.uncaught_error = Some(exc);
    }
}

/// Installs the opt-in Node.js runtime state, native fast `console`, and lazy
/// global accessors on `rt` (invoked on `\0NODE_HOST\n`), deferring `GLOBALS_JS`
/// compilation until first Node/Web global or module access.
pub fn install_node_host(rt: &mut Runtime, boot: NodeBootConfig) -> JsResult<()> {
    let eager_load = !boot.preloads.is_empty() || boot.worker_id != 0;
    let state = NodeState::from_boot(boot);
    rt.node = Some(Box::new(state));
    rt.host_hooks.on_drive_event_loop = Some(drive_node_event_loop);
    rt.host_hooks.on_drain_host_ticks = Some(drain_node_next_ticks_hook);
    rt.host_hooks.on_unhandled_rejection = Some(record_node_unhandled_rejection);
    rt.host_hooks.on_rejection_handled = Some(clear_node_unhandled_rejection);
    rt.host_hooks.on_uncaught_error = Some(record_node_uncaught_error);
    rt.host_hooks.on_resolve_module = Some(loader::resolve_node_esm_specifier);
    rt.host_hooks.on_load_module = Some(loader::load_node_esm_or_synthetic);
    rt.host_hooks.import_meta_file_urls = true;

    let global_obj = rt.global_obj;
    let sym_global = rt.interner.intern("global");
    rt.define_own_data_property(
        global_obj,
        sym_global,
        JsValue::from_object(global_obj),
        PropertyAttrs::DATA_DEFAULT,
    );

    if eager_load {
        ensure_node_globals_loaded(rt)?;
        let run_preloads = rt
            .node
            .as_ref()
            .and_then(|n| n.roots.get("runPreloads").copied())
            .unwrap_or(JsValue::UNDEFINED);
        if rt.is_callable(run_preloads) {
            rt.call_value(run_preloads, JsValue::UNDEFINED, &[])?;
        }
        return Ok(());
    }

    let mut rt = rt.shadow_scope();
    let fast_console_methods: [(&str, &str, crate::ext::HostFnCallback); 5] = [
        ("log", "fastConsoleLog", fast_console_log),
        ("info", "fastConsoleInfo", fast_console_info),
        ("debug", "fastConsoleDebug", fast_console_debug),
        ("warn", "fastConsoleWarn", fast_console_warn),
        ("error", "fastConsoleErr", fast_console_err),
    ];
    let mut method_vals: Vec<(&str, JsValue)> = Vec::with_capacity(fast_console_methods.len());
    for &(name, root_key, cb) in &fast_console_methods {
        let id = rt.register_host_fn(cb);
        let fn_val = JsValue::from_object(rt.alloc_host_fn(name, id, 0, false));
        rt.root(fn_val)?;
        method_vals.push((root_key, fn_val));
    }

    let cls_id = rt.register_host_class(FAST_CONSOLE_OPS);
    let proto = rt.intrinsics.object_proto;
    let fast_console = JsValue::from_object(rt.alloc_host_object(cls_id, 0, Some(proto)));
    rt.root(fast_console)?;

    if let Some(node) = rt.node.as_mut() {
        node.roots.insert("fastConsole".to_owned(), fast_console);
        for (root_key, fn_val) in method_vals {
            node.roots.insert(root_key.to_owned(), fn_val);
        }
    }

    let sym_console = rt.interner.intern("console");
    rt.define_own_data_property(
        global_obj,
        sym_console,
        fast_console,
        PropertyAttrs::DATA_DEFAULT,
    );

    for (idx, &name) in LAZY_NODE_GLOBALS.iter().enumerate() {
        let g_id = rt.register_host_fn(LAZY_GLOBAL_GETTERS[idx]);
        let s_id = rt.register_host_fn(LAZY_GLOBAL_SETTERS[idx]);
        let getter_ref = rt.alloc_host_fn(name, g_id, 0, false);
        let getter = JsValue::from_object(getter_ref);
        rt.root(getter)?;
        let setter = JsValue::from_object(rt.alloc_host_fn(name, s_id, 1, false));
        rt.root(setter)?;
        let sym = rt.interner.intern(name);
        if let Some(node) = rt.node.as_mut() {
            node.lazy_global_getters.insert(sym, getter_ref);
        }
        rt.define_own_accessor_property(
            global_obj,
            sym,
            getter,
            setter,
            PropertyAttrs::accessor(true, true),
        );
    }
    Ok(())
}

fn posix_dirname_rust(p: &str) -> &str {
    match p.rfind('/') {
        None => ".",
        Some(0) => "/",
        Some(idx) => &p[..idx],
    }
}

fn lazy_cjs_require(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let real_req = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("adoptedMainReq").copied())
        .unwrap_or(JsValue::UNDEFINED);
    rt.call_value(real_req, JsValue::UNDEFINED, args)
}

fn lazy_req_prop_get(rt: &mut Runtime, prop: &str) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let req = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("pendingMainReq").copied())
        .unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(prop);
    rt.get_property_sym(req, sym)
}

fn lazy_req_resolve_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "resolve")
}

fn lazy_req_cache_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "cache")
}

fn lazy_req_ext_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "extensions")
}

/// Evaluates an entry script in CommonJS file mode when `boot.mode` is
/// `"commonjs"` (or `"cjs"`) and `boot.entry_path` is set; returns
/// `Ok(Some(val))` if handled as a CJS file or `Ok(None)` to fall through to
/// standard script evaluation (`-e`/`-p`/REPL).
pub fn try_run_cjs_entry(rt: &mut Runtime, src: &str) -> JsResult<Option<JsValue>> {
    let entry_opt = rt.node.as_mut().and_then(|n| {
        if !n.entry_ran
            && matches!(n.boot.mode.as_str(), "commonjs" | "cjs")
            && n.boot.entry_path.is_some()
        {
            n.entry_ran = true;
            n.boot.entry_path.clone()
        } else {
            None
        }
    });
    let Some(entry_path) = entry_opt else {
        return Ok(None);
    };

    // If `GLOBALS_JS` is already loaded (e.g., via `--require`), delegate to `runCjsFile`.
    if rt.node.as_ref().is_some_and(|n| n.globals_loaded) {
        let run_fn = rt
            .node
            .as_ref()
            .and_then(|n| n.roots.get("runCjsFile").copied())
            .unwrap_or(JsValue::UNDEFINED);
        if !rt.is_callable(run_fn) {
            return Ok(None);
        }
        let mut rt = rt.shadow_scope();
        let p_val = rt.alloc_string(entry_path);
        rt.root(p_val)?;
        let s_val = rt.alloc_string(src.to_owned());
        rt.root(s_val)?;
        return rt
            .call_value(run_fn, JsValue::UNDEFINED, &[p_val, s_val])
            .map(Some);
    }

    // Zero-JS fast CJS entry: wrap and run the file natively without parsing
    // `GLOBALS_JS`; `require(...)` or any Node global lazily bootstraps and
    // adopts this main module into `CjsModule._cache` / `CjsModule._main`.
    let resolved = normalize_posix_path(&entry_path);
    let dirname = posix_dirname_rust(&resolved).to_owned();
    let mut rt = rt.shadow_scope();

    let exports_val = rt.alloc_ordinary_object();
    rt.root(exports_val)?;
    let mod_val = rt.alloc_ordinary_object();
    rt.root(mod_val)?;
    let children_val = rt.alloc_array(Vec::new());
    rt.root(children_val)?;
    let paths_val = rt.alloc_array(Vec::new());
    rt.root(paths_val)?;
    let filename_val = rt.alloc_string(resolved);
    rt.root(filename_val)?;
    let dirname_val = rt.alloc_string(dirname);
    rt.root(dirname_val)?;
    let dot_val = rt.alloc_string(".".to_owned());
    rt.root(dot_val)?;

    let req_id = rt.register_host_fn(lazy_cjs_require);
    let req_ref = rt.alloc_host_fn("require", req_id, 1, false);
    let req_val = JsValue::from_object(req_ref);
    rt.root(req_val)?;

    for (prop, cb) in [
        (
            "resolve",
            lazy_req_resolve_get as crate::ext::HostFnCallback,
        ),
        ("cache", lazy_req_cache_get as crate::ext::HostFnCallback),
        ("extensions", lazy_req_ext_get as crate::ext::HostFnCallback),
    ] {
        let g_id = rt.register_host_fn(cb);
        let getter = JsValue::from_object(rt.alloc_host_fn(prop, g_id, 0, false));
        rt.root(getter)?;
        let sym = rt.interner.intern(prop);
        rt.define_own_accessor_property(
            req_ref,
            sym,
            getter,
            JsValue::UNDEFINED,
            PropertyAttrs::accessor(true, true),
        );
    }
    let sym_main = rt.interner.intern("main");
    rt.define_own_data_property(req_ref, sym_main, mod_val, PropertyAttrs::DATA_DEFAULT);

    let mod_ref = mod_val.as_object_ref().expect("ordinary object");
    for (k, v) in [
        ("id", dot_val),
        ("filename", filename_val),
        ("path", dirname_val),
        ("exports", exports_val),
        ("parent", JsValue::NULL),
        ("loaded", JsValue::from_bool(false)),
        ("children", children_val),
        ("paths", paths_val),
        ("require", req_val),
    ] {
        let sym = rt.interner.intern(k);
        rt.define_own_data_property(mod_ref, sym, v, PropertyAttrs::DATA_DEFAULT);
    }

    if let Some(node) = rt.node.as_mut() {
        node.roots.insert("pendingMainMod".to_owned(), mod_val);
        node.roots.insert("pendingMainReq".to_owned(), req_val);
    }

    let clean = strip_shebang(src);
    let wrapped =
        format!("(function(exports, require, module, __filename, __dirname) {{\n{clean}\n}})");
    let fn_val = crate::compiler::eval_script_source(&mut rt, &wrapped, false)?;
    rt.root(fn_val)?;
    rt.call_value(
        fn_val,
        exports_val,
        &[exports_val, req_val, mod_val, filename_val, dirname_val],
    )?;
    let sym_loaded = rt.interner.intern("loaded");
    rt.define_own_data_property(
        mod_ref,
        sym_loaded,
        JsValue::from_bool(true),
        PropertyAttrs::DATA_DEFAULT,
    );
    let sym_exports = rt.interner.intern("exports");
    let final_exports = rt.get_property_sym(mod_val, sym_exports)?;
    Ok(Some(final_exports))
}

/// Invokes a zero-arg Node lifecycle hook (`emitBeforeExit` / `emitExit`).
fn invoke_node_lifecycle_hook(rt: &mut Runtime, name: &str) -> JsResult<()> {
    if rt.node.as_ref().is_none_or(|n| !n.globals_loaded) {
        return Ok(());
    }
    let cb = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get(name).copied())
        .unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(cb) {
        return Ok(());
    }
    rt.call_value(cb, JsValue::UNDEFINED, &[]).map(|_| ())
}

/// Drains `process.nextTick` callbacks before Promise microtasks.
pub fn drain_next_ticks(rt: &mut Runtime) -> JsResult<()> {
    const MAX_TICKS: usize = 100_000;
    let mut count = 0usize;
    while count < MAX_TICKS {
        let next = rt.node.as_mut().and_then(|n| {
            if n.exited {
                None
            } else {
                n.next_tick_queue.pop_front()
            }
        });
        let Some((cb, args)) = next else {
            break;
        };
        count += 1;
        let saved_sp = rt.shadow.sp();
        let mut ok = rt.try_root_push(cb).is_some();
        if ok {
            for &a in &args {
                if rt.try_root_push(a).is_none() {
                    ok = false;
                    break;
                }
            }
        }
        let res = if ok {
            rt.call_value(cb, JsValue::UNDEFINED, &args).map(|_| ())
        } else {
            Ok(())
        };
        rt.shadow.pop_to(saved_sp);
        res?;
    }
    Ok(())
}

/// Invokes a boolean-returning Node lifecycle hook registered via `b.setNodeHook`.
fn invoke_node_bool_hook(rt: &mut Runtime, name: &str, args: &[JsValue]) -> JsResult<bool> {
    if rt.node.as_ref().is_none_or(|n| !n.globals_loaded) {
        return Ok(false);
    }
    let hook = rt.node.as_ref().and_then(|n| n.roots.get(name).copied());
    let Some(fn_val) = hook else {
        return Ok(false);
    };
    let saved_sp = rt.shadow.sp();
    let mut ok = rt.try_root_push(fn_val).is_some();
    if ok {
        for &a in args {
            if rt.try_root_push(a).is_none() {
                ok = false;
                break;
            }
        }
    }
    if !ok {
        rt.shadow.pop_to(saved_sp);
        return Ok(false);
    }
    let res = rt.call_value(fn_val, JsValue::UNDEFINED, args);
    rt.shadow.pop_to(saved_sp);
    res.map(|v| rt.to_boolean(v))
}

/// Drains `process.nextTick`, microtasks, deferred uncaught microtask/`nextTick`
/// errors, and unhandled promise rejections in a unified turn loop.
fn drain_turn_queues(rt: &mut Runtime) -> JsResult<()> {
    loop {
        if rt.is_exiting() {
            return Ok(());
        }
        if let Err(JsThrow) = drain_next_ticks(rt) {
            if rt.is_exiting() {
                return Ok(());
            }
            let err = rt.take_exception();
            if let Some(node) = rt.node.as_mut()
                && node.uncaught_error.is_none()
            {
                node.uncaught_error = Some(err);
            }
        }
        rt.drain_microtasks();
        if rt.is_exiting() {
            return Ok(());
        }
        if let Some(err) = rt.node.as_mut().and_then(|n| n.uncaught_error.take()) {
            let saved_sp = rt.shadow.sp();
            let _ = rt.try_root_push(err);
            let handled = invoke_node_bool_hook(rt, "emitUncaughtException", &[err]);
            rt.shadow.pop_to(saved_sp);
            if rt.is_exiting() {
                return Ok(());
            }
            if !handled? {
                rt.pending_exception = err;
                return Err(JsThrow);
            }
            continue;
        }
        // Pop one rejected promise at a time so any remaining entries stay
        // GC-rooted in `NodeState::unhandled_rejections` while JS listeners run.
        let next_prom = rt
            .node
            .as_mut()
            .and_then(|n| n.unhandled_rejections.pop_front());
        if let Some(prom_ref) = next_prom {
            let reason_opt = match &mut rt.heap.get_object_mut(prom_ref).kind {
                crate::gc::ObjectKind::Promise(p)
                    if p.state == crate::gc::PromiseState::Rejected && !p.handled =>
                {
                    p.handled = true;
                    Some(p.result)
                }
                _ => None,
            };
            if let Some(reason) = reason_opt {
                let prom_val = JsValue::from_object(prom_ref);
                let saved_sp = rt.shadow.sp();
                let _ = rt.try_root_push(reason);
                let _ = rt.try_root_push(prom_val);
                let handled =
                    invoke_node_bool_hook(rt, "emitUnhandledRejection", &[reason, prom_val]);
                rt.shadow.pop_to(saved_sp);
                if rt.is_exiting() {
                    return Ok(());
                }
                if !handled? {
                    rt.pending_exception = reason;
                    return Err(JsThrow);
                }
            }
            continue;
        }
        let has_more = rt.node.as_ref().is_some_and(|n| {
            !n.next_tick_queue.is_empty()
                || n.uncaught_error.is_some()
                || !n.unhandled_rejections.is_empty()
        }) || !rt.microtasks.is_empty();
        if !has_more {
            break;
        }
    }
    Ok(())
}

/// Unified Node.js event loop over `sho.ring_enter`:
/// 1. Drains `process.nextTick` + microtasks + unhandled rejections.
/// 2. Fires due timers (`setTimeout`/`setInterval`).
/// 3. Polls non-blocking `sho.ring_enter` completions (plus stashed CQEs).
/// 4. Fires `setImmediate` callbacks.
/// 5. Exits when `process.exit()` fired or when no ref'd timers, immediates,
///    or async I/O operations remain; otherwise parks in `sho.ring_enter` with
///    the earliest ref'd timer's `OP_TIMEOUT` armed alongside active I/O.
pub fn drive_node_event_loop(rt: &mut Runtime) -> JsResult<()> {
    let mut cqes = [GuestCqe::default(); 64];
    let mut stashed = Vec::new();

    loop {
        if rt.node.as_ref().is_some_and(|n| n.exited) {
            break;
        }
        drain_turn_queues(rt)?;
        if rt.node.as_ref().is_some_and(|n| n.exited) {
            break;
        }

        // 1. Fire all currently due timers (skip `OP_CLOCK_NOW` when no timers exist).
        let mut fired_timer = false;
        if !rt.timers.is_empty() {
            let now = host_clock_now_ms();
            while let Some(idx) = find_earliest_due_timer(&rt.timers, now) {
                fired_timer = true;
                let entry = rt.timers.remove(idx);
                rt.async_waiters.retain(|w| w.timer_id != Some(entry.id));
                if let Some(iv) = entry.interval_ms {
                    rt.timers.push(TimerEntry {
                        id: entry.id,
                        callback: entry.callback,
                        args: entry.args.clone(),
                        due_ms: now.saturating_add(iv),
                        interval_ms: Some(iv),
                        refed: entry.refed,
                    });
                }
                let res = invoke_timer_entry(rt, &entry);
                capture_callback_result(rt, res)?;
                drain_turn_queues(rt)?;
                if rt.node.as_ref().is_some_and(|n| n.exited) {
                    return Ok(());
                }
            }
        }

        // 2. Drain any stashed CQEs; when timers or immediates will keep this
        //    turn busy, flush queued SQEs or perform a non-blocking poll so
        //    ready I/O completions are never starved by `setImmediate`/0ms timer loops.
        stashed.clear();
        host_drain_stashed_cqes(&mut stashed);
        let has_immediates = rt
            .node
            .as_ref()
            .is_some_and(|n| !n.immediate_queue.is_empty());
        let has_queued = rt.node.as_ref().is_some_and(|n| !n.queued_sqes.is_empty());
        let has_inflight_io = rt
            .node
            .as_ref()
            .is_some_and(|n| !n.async_ops.is_empty() || n.armed_timer_ud.is_some());
        if stashed.is_empty() && (fired_timer || has_immediates) {
            if has_queued {
                flush_queued_sqes_nonblocking(rt);
                host_drain_stashed_cqes(&mut stashed);
            } else if has_inflight_io {
                let n = host_ring_enter(&[], &mut cqes, 0);
                if n > 0 {
                    let count = (n as usize).min(cqes.len());
                    stashed.extend_from_slice(&cqes[..count]);
                }
            }
        }
        let mut dispatched_cqe = false;
        if !stashed.is_empty() {
            for i in 0..stashed.len() {
                let cqe = stashed[i];
                if let Some(node) = rt.node.as_mut()
                    && node.armed_timer_ud == Some(cqe.user_data)
                {
                    node.armed_timer_ud = None;
                    node.armed_timer_due_ms = None;
                    continue;
                }
                if cqe.user_data == 0 {
                    continue;
                }
                dispatched_cqe = true;
                let res = dispatch_async_cqe(rt, cqe);
                let step = capture_callback_result(rt, res).and_then(|()| drain_turn_queues(rt));
                if step.is_err() || rt.node.as_ref().is_some_and(|n| n.exited) {
                    if i + 1 < stashed.len() {
                        host_unstash_cqes_front(&stashed[i + 1..]);
                    }
                    step?;
                    return Ok(());
                }
            }
            stashed.clear();
        }

        // 3. Fire one batch of `setImmediate` callbacks, popping one entry at a
        //    time so remaining queued entries stay GC-rooted in `immediate_queue`.
        let imm_batch = rt.node.as_ref().map_or(0, |n| n.immediate_queue.len());
        if imm_batch > 0 {
            for _ in 0..imm_batch {
                let Some(imm) = rt.node.as_mut().and_then(|n| n.immediate_queue.pop_front()) else {
                    break;
                };
                let saved_sp = rt.shadow.sp();
                let mut ok = rt.try_root_push(imm.callback).is_some();
                if ok {
                    for &a in &imm.args {
                        if rt.try_root_push(a).is_none() {
                            ok = false;
                            break;
                        }
                    }
                }
                let res = if ok {
                    let global_this = JsValue::from_object(rt.global_obj);
                    rt.call_value(imm.callback, global_this, &imm.args)
                        .map(|_| ())
                } else {
                    Ok(())
                };
                rt.shadow.pop_to(saved_sp);
                capture_callback_result(rt, res)?;
                drain_turn_queues(rt)?;
                if rt.node.as_ref().is_some_and(|n| n.exited) {
                    return Ok(());
                }
            }
            continue;
        }

        if fired_timer || dispatched_cqe {
            continue;
        }

        // 4. Determine whether any ref'd work keeps the event loop alive.
        let has_refed_timers = rt.timers.iter().any(|t| t.refed);
        let has_refed_io = rt
            .node
            .as_ref()
            .is_some_and(|n| n.has_refed_async_ops() || n.has_refed_immediates());
        let has_next_ticks = rt
            .node
            .as_ref()
            .is_some_and(|n| !n.next_tick_queue.is_empty());
        if has_next_ticks {
            continue;
        }
        if !has_refed_timers && !has_refed_io {
            // Flush any trailing fire-and-forget SQEs (e.g. `OP_IO_CLOSE`) before
            // firing lifecycle hooks or returning to REPL/exit.
            if rt.node.as_ref().is_some_and(|n| !n.queued_sqes.is_empty()) {
                flush_queued_sqes_nonblocking(rt);
            }
            // Fire `process.emit('beforeExit')` once when the loop empties; if
            // listeners schedule new work, continue looping.
            let is_repl = rt.node.as_ref().is_some_and(|n| n.boot.mode == "repl");
            if !is_repl {
                invoke_node_lifecycle_hook(rt, "emitBeforeExit")?;
                drain_turn_queues(rt)?;
                if rt.node.as_ref().is_some_and(|n| n.exited) {
                    break;
                }
                let more_work = rt.timers.iter().any(|t| t.refed)
                    || rt.node.as_ref().is_some_and(|n| {
                        n.has_refed_async_ops()
                            || n.has_refed_immediates()
                            || !n.next_tick_queue.is_empty()
                    });
                if more_work {
                    continue;
                }
                invoke_node_lifecycle_hook(rt, "emitExit")?;
            }
            if let Some(node) = rt.node.as_mut()
                && let Some(prev) = node.armed_timer_ud.take()
            {
                node.armed_timer_due_ms = None;
                node.queued_sqes.push(GuestSqe {
                    opcode: OP_CANCEL,
                    arg: prev,
                    user_data: 0,
                    ..GuestSqe::default()
                });
            }
            if rt.node.as_ref().is_some_and(|n| !n.queued_sqes.is_empty()) {
                flush_queued_sqes_nonblocking(rt);
            }
            break;
        }

        // 5. Park in `sho.ring_enter(..., min_complete=1)`, flushing all queued
        //    async SQEs and keeping any matching `OP_TIMEOUT` armed persistently
        //    across turns (only cancelling/re-arming when the earliest deadline
        //    changes, and flushing synchronous `OP_CANCEL` SQEs non-blockingly
        //    before parking so `user_data == 0` completions never spin the loop).
        let mut sqes = rt
            .node
            .as_mut()
            .map(|n| std::mem::take(&mut n.queued_sqes))
            .unwrap_or_default();
        let next_due = rt.timers.iter().map(|t| t.due_ms).min();
        if let Some(due_ms) = next_due {
            let now2 = host_clock_now_ms();
            if due_ms <= now2 {
                if let Some(node) = rt.node.as_mut() {
                    node.queued_sqes = sqes;
                }
                continue;
            }
            let already_armed = rt.node.as_ref().is_some_and(|n| {
                n.armed_timer_ud.is_some() && n.armed_timer_due_ms == Some(due_ms)
            });
            if !already_armed {
                let wait_ns = ((due_ms - now2) as u64).saturating_mul(1_000_000);
                if let Some(node) = rt.node.as_mut() {
                    if let Some(prev) = node.armed_timer_ud.take() {
                        node.armed_timer_due_ms = None;
                        sqes.push(GuestSqe {
                            opcode: OP_CANCEL,
                            arg: prev,
                            user_data: 0,
                            ..GuestSqe::default()
                        });
                    }
                    let ud = node.alloc_async_ud();
                    node.armed_timer_ud = Some(ud);
                    node.armed_timer_due_ms = Some(due_ms);
                    sqes.push(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: wait_ns,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                }
            }
        } else if let Some(node) = rt.node.as_mut()
            && let Some(prev) = node.armed_timer_ud.take()
        {
            node.armed_timer_due_ms = None;
            sqes.push(GuestSqe {
                opcode: OP_CANCEL,
                arg: prev,
                user_data: 0,
                ..GuestSqe::default()
            });
        }
        // Flush synchronous fire-and-forget `OP_CANCEL` SQEs non-blockingly so
        // their immediate `user_data == 0` CQE never short-circuits `min_complete=1`.
        if sqes
            .iter()
            .any(|s| s.opcode == OP_CANCEL && s.user_data == 0)
        {
            let mut cancels = Vec::new();
            let mut remaining = Vec::with_capacity(sqes.len());
            for s in sqes {
                if s.opcode == OP_CANCEL && s.user_data == 0 {
                    cancels.push(s);
                } else {
                    remaining.push(s);
                }
            }
            sqes = remaining;
            let cn = host_ring_enter(&cancels, &mut cqes, 0);
            if cn > 0 {
                let ccount = (cn as usize).min(cqes.len());
                let keep: Vec<GuestCqe> = cqes[..ccount]
                    .iter()
                    .copied()
                    .filter(|c| c.user_data != 0)
                    .collect();
                if !keep.is_empty() {
                    host_stash_cqes(&keep);
                    if let Some(node) = rt.node.as_mut() {
                        node.queued_sqes = sqes;
                    }
                    continue;
                }
            }
        }
        let cur_armed_ud = rt.node.as_ref().and_then(|n| n.armed_timer_ud);
        let n = host_ring_enter(&sqes, &mut cqes, 1);
        if n < 0 {
            if !sqes.is_empty() {
                let synth: Vec<GuestCqe> = sqes
                    .iter()
                    .filter(|s| s.user_data != 0 && cur_armed_ud != Some(s.user_data))
                    .map(|s| GuestCqe {
                        user_data: s.user_data,
                        status: n,
                        aux: 0,
                    })
                    .collect();
                if !synth.is_empty() {
                    host_stash_cqes(&synth);
                }
            }
            break;
        }
        let count = (n as usize).min(cqes.len());
        for (i, &cqe) in cqes[..count].iter().enumerate() {
            if cur_armed_ud == Some(cqe.user_data) {
                if let Some(node) = rt.node.as_mut()
                    && node.armed_timer_ud == cur_armed_ud
                {
                    node.armed_timer_ud = None;
                    node.armed_timer_due_ms = None;
                }
                continue;
            }
            if cqe.user_data == 0 {
                continue;
            }
            let res = dispatch_async_cqe(rt, cqe);
            let step = capture_callback_result(rt, res).and_then(|()| drain_turn_queues(rt));
            if step.is_err() || rt.node.as_ref().is_some_and(|n| n.exited) {
                if i + 1 < count {
                    host_unstash_cqes_front(&cqes[i + 1..count]);
                }
                if let Some(node) = rt.node.as_mut()
                    && let Some(ud) = node.armed_timer_ud.take()
                {
                    node.armed_timer_due_ms = None;
                    let _ = host_ring_submit_one(GuestSqe {
                        opcode: OP_CANCEL,
                        arg: ud,
                        ..GuestSqe::default()
                    });
                }
                step?;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn capture_callback_result(rt: &mut Runtime, res: JsResult<()>) -> JsResult<()> {
    if res.is_err() {
        if rt.is_exiting() {
            return Ok(());
        }
        let err = rt.take_exception();
        if let Some(node) = rt.node.as_mut()
            && node.uncaught_error.is_none()
        {
            node.uncaught_error = Some(err);
        }
    }
    Ok(())
}

fn find_earliest_due_timer(timers: &[TimerEntry], now: i64) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, t) in timers.iter().enumerate() {
        if t.due_ms <= now {
            match best {
                None => best = Some(i),
                Some(b) => {
                    let bt = &timers[b];
                    if t.due_ms < bt.due_ms || (t.due_ms == bt.due_ms && t.id < bt.id) {
                        best = Some(i);
                    }
                }
            }
        }
    }
    best
}

fn invoke_timer_entry(rt: &mut Runtime, entry: &TimerEntry) -> JsResult<()> {
    let saved_sp = rt.shadow.sp();
    let saved_exc = rt.pending_exception;
    let mut root_ok =
        rt.try_root_push(saved_exc).is_some() && rt.try_root_push(entry.callback).is_some();
    if root_ok {
        for &a in &entry.args {
            if rt.try_root_push(a).is_none() {
                root_ok = false;
                break;
            }
        }
    }
    let mut cb_res: JsResult<()> = Ok(());
    if root_ok {
        rt.pending_exception = JsValue::UNDEFINED;
        if rt.is_callable(entry.callback) {
            let global_this = JsValue::from_object(rt.global_obj);
            if rt
                .call_value(entry.callback, global_this, &entry.args)
                .is_err()
            {
                cb_res = Err(JsThrow);
            }
        } else if let Some(eval_fn) = rt.eval_compiler {
            match rt.to_string_rust(entry.callback) {
                Ok(src) => {
                    if eval_fn(rt, &src, false).is_err() {
                        cb_res = Err(JsThrow);
                    }
                }
                Err(JsThrow) => cb_res = Err(JsThrow),
            }
        }
    }
    rt.shadow.pop_to(saved_sp);
    if cb_res.is_err() {
        return Err(JsThrow);
    }
    rt.pending_exception = saved_exc;
    Ok(())
}

fn dispatch_async_cqe(rt: &mut Runtime, cqe: GuestCqe) -> JsResult<()> {
    let is_more = cqe.status == RING_MORE;
    let op_opt = rt.node.as_mut().and_then(|n| {
        if let Some(op) = n.async_ops.get(&cqe.user_data)
            && op.multishot
            && is_more
        {
            // Temporarily remove while invoking callback, then re-insert!
            return n.async_ops.remove(&cqe.user_data);
        }
        n.async_ops.remove(&cqe.user_data)
    });
    let Some(mut op) = op_opt else {
        return Ok(());
    };
    let keep = op.multishot && is_more;
    let cb = op.on_complete;
    // Root all JS references owned by `op` across allocations inside `cb` so
    // GC triggered by `cb` cannot sweep `js_cb`/`js_aux`/`js_extra` before
    // invocation or multishot re-insertion.
    let res = {
        let mut rt = rt.shadow_scope();
        rt.root(op.js_cb)?;
        rt.root(op.js_aux)?;
        rt.root(op.js_extra)?;
        cb(&mut rt, cqe.user_data, cqe, &mut op)
    };
    if keep && let Some(node) = rt.node.as_mut() {
        node.async_ops.insert(cqe.user_data, op);
    }
    res
}

/// Strips a leading Unix shebang (`#!...`) line from a JS script or module.
pub fn strip_shebang(src: &str) -> &str {
    if src.starts_with("#!") {
        match src.find('\n') {
            Some(pos) => &src[pos..],
            None => "",
        }
    } else {
        src
    }
}

/// Flushes all queued async SQEs non-blockingly (`min_complete = 0`), stashing
/// any ready completions (or synthetic error CQEs on negative `ring_enter` return).
pub fn flush_queued_sqes_nonblocking(rt: &mut Runtime) {
    let sqes = match rt.node.as_mut() {
        Some(node) if !node.queued_sqes.is_empty() => std::mem::take(&mut node.queued_sqes),
        _ => return,
    };
    let mut cqes = [GuestCqe::default(); 64];
    let n = host_ring_enter(&sqes, &mut cqes, 0);
    if n < 0 {
        let synth: Vec<GuestCqe> = sqes
            .iter()
            .filter(|s| s.user_data != 0)
            .map(|s| GuestCqe {
                user_data: s.user_data,
                status: n,
                aux: 0,
            })
            .collect();
        if !synth.is_empty() {
            host_stash_cqes(&synth);
        }
        return;
    }
    if n > 0 {
        host_stash_cqes(&cqes[..(n as usize).min(cqes.len())]);
    }
}

/// Queues an async `sho.ring_enter` SQE in `NodeState::queued_sqes` and registers
/// `op` in `NodeState::async_ops`. Flushes early once 128 SQEs are buffered so
/// batches always remain comfortably below `MAX_BATCH_SQES` (256).
pub fn submit_async_op(rt: &mut Runtime, mut sqe: GuestSqe, mut op: PendingAsyncOp) -> u64 {
    let Some(node) = rt.node.as_mut() else {
        return 0;
    };
    let ud = node.alloc_async_ud();
    sqe.user_data = ud;
    op.user_data = ud;
    node.async_ops.insert(ud, op);
    node.queued_sqes.push(sqe);
    if node.queued_sqes.len() >= 128 {
        flush_queued_sqes_nonblocking(rt);
    }
    ud
}

/// Queues a fire-and-forget SQE (`user_data = 0`, e.g., `OP_IO_CLOSE` or
/// `OP_CANCEL`) into `NodeState::queued_sqes`.
pub fn queue_fire_and_forget_sqe(rt: &mut Runtime, mut sqe: GuestSqe) {
    let Some(node) = rt.node.as_mut() else {
        return;
    };
    sqe.user_data = 0;
    node.queued_sqes.push(sqe);
    if node.queued_sqes.len() >= 128 {
        flush_queued_sqes_nonblocking(rt);
    }
}

/// Resolves symlinks for `abs_path` via the host broker's `SVC_REALPATH`
/// (confined to allowed read roots). Returns `None` if unavailable or denied.
pub fn realpath_via_service(rt: &Runtime, abs_path: &str) -> Option<String> {
    let node = rt.node.as_ref()?;
    let bytes = node.service_call(SVC_REALPATH, abs_path.as_bytes()).ok()?;
    String::from_utf8(bytes).ok()
}

/// Arms an async `OP_IPC_RECV` on `ipc_handle` with a configurable initial buffer size.
pub fn arm_ipc_recv_with_size(
    rt: &mut Runtime,
    ipc_handle: u32,
    refed: bool,
    buf_size: usize,
    on_complete: AsyncIoCallback,
) -> u64 {
    let cap = buf_size.clamp(4096, 16 * 1024 * 1024);
    let mut buf = vec![0u8; cap];
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let op = PendingAsyncOp {
        user_data: 0,
        refed,
        multishot: false,
        buf,
        aux_buf: Box::new([]),
        desc: Box::new([]),
        js_cb: JsValue::UNDEFINED,
        js_aux: JsValue::UNDEFINED,
        js_extra: JsValue::UNDEFINED,
        tag: u64::from(ipc_handle),
        on_complete,
    };
    submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_IPC_RECV,
            handle: ipc_handle,
            ptr,
            len,
            ..GuestSqe::default()
        },
        op,
    )
}

/// Arms an async `OP_IPC_RECV` on `ipc_handle` with the default 64 KiB buffer.
pub fn arm_ipc_recv(
    rt: &mut Runtime,
    ipc_handle: u32,
    refed: bool,
    on_complete: AsyncIoCallback,
) -> u64 {
    arm_ipc_recv_with_size(rt, ipc_handle, refed, 64 * 1024, on_complete)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_callback(
        _rt: &mut Runtime,
        _ud: u64,
        _cqe: GuestCqe,
        _op: &mut PendingAsyncOp,
    ) -> JsResult<()> {
        Ok(())
    }

    #[test]
    fn submit_async_op_stashes_synthetic_error_cqe_on_negative_ring_enter() {
        // Drain any leftover stashed CQEs from prior tests on this thread.
        let mut drained = Vec::new();
        host_drain_stashed_cqes(&mut drained);

        let mut rt = Runtime::new();
        rt.node = Some(Box::new(NodeState::from_boot(NodeBootConfig::default())));

        let op = PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: Vec::new(),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: JsValue::UNDEFINED,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: 0,
            on_complete: noop_callback,
        };

        // On non-wasm32 host tests, `host_ring_enter` returns `RING_ECLOSED` (< 0).
        let ud = submit_async_op(&mut rt, GuestSqe::default(), op);
        assert_ne!(ud, 0, "submit_async_op must return the allocated user_data");
        flush_queued_sqes_nonblocking(&mut rt);
        assert!(
            rt.node
                .as_ref()
                .expect("node state present")
                .async_ops
                .contains_key(&ud),
            "pending op must remain registered so the synthetic error CQE can dispatch it"
        );

        let mut stashed = Vec::new();
        host_drain_stashed_cqes(&mut stashed);
        assert_eq!(stashed.len(), 1);
        assert_eq!(stashed[0].user_data, ud);
        assert_eq!(stashed[0].status, RING_ECLOSED);
        assert_eq!(stashed[0].aux, 0);
    }
}
