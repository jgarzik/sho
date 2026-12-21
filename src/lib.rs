//! `shoken`: x86-64-v3 WebAssembly Core 3.0 microkernel and engine library.
//!
//! This crate exposes a curated WasmKit embedding facade at the crate root
//! ([`Engine`], [`Module`], [`Store`], [`Imports`], [`Instance`], [`Kernel`],
//! [`DomainSpec`], [`CapTable`], [`ChannelEndpoint`], [`TagHandle`],
//! [`ExnRef`], [`Val`], [`Trap`]) plus build-time AOT compilation in [`aot`].
//! Low-level codegen, fiber, guard-page memory, and signal-trap machinery
//! remain crate-private.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
compile_error!("shoken targets x86-64-v3 Linux hosts only");

use std::sync::{Arc, OnceLock};

pub mod aot;
pub mod binary;
pub mod cache;
pub mod component;
pub mod types;
pub mod validate;
pub mod wit;

pub(crate) mod compile;
pub(crate) mod cranelift;
pub(crate) mod fiber;
pub(crate) mod gc;
pub(crate) mod io;
pub(crate) mod ipc;
pub(crate) mod kernel;
pub(crate) mod memory;
pub(crate) mod runtime;
pub(crate) mod simd;
pub(crate) mod trap;
pub(crate) mod uring;
pub(crate) mod wx_arena;
pub(crate) mod x64;

pub use binary::{
    ArrayType, CatchClause, CompositeType, DecodeConfig, DecodeError, ExportKind, FieldType,
    FuncType, GcInstr, GlobalType, HeapType, Limits, MemType, PackedType, RecGroup, RefType,
    SimdInstr, StorageType, StructType, SubType, TableDef, TableType, TagType, ValType,
};
pub use cache::{CodeCache, CodeCacheKey};
pub use compile::{CompileConfig, CompileError, CompiledModule as Module};
pub use gc::{DEFAULT_MAX_GC_BYTES, DEFAULT_MAX_GC_OBJECTS, GcRef, I31};
pub use ipc::{
    CapError, CapHandle, CapTable, ChannelEndpoint, ChannelError, DEFAULT_MAX_OPEN_FDS, DomainId,
    NetAddrRule, NetPolicy, ProcPolicy, Rights, ServiceHandler,
};
pub use kernel::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CompletionRing,
    Cqe, CqeResult, DEFAULT_MAX_DYNAMIC_CODE_BYTES, DEFAULT_MAX_DYNAMIC_INSTANCES,
    DEFAULT_MAX_DYNAMIC_INSTANTIATION_BYTES, DEFAULT_MAX_DYNAMIC_MODULE_BYTES,
    DEFAULT_MAX_DYNAMIC_MODULES, DEFAULT_MAX_SUB_FIBERS, DEFAULT_SUB_FIBER_STACK_BYTES,
    DomainHandle, DomainOutcome, DomainSpec, DomainStats, FIBER_STATUS_FINISHED,
    FIBER_STATUS_YIELDED, FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE,
    FS_OPEN_DIRECTORY, FS_OPEN_EXCL, FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE,
    FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, FS_UTIME_NOW, FS_UTIME_OMIT,
    FS_WRITE_APPEND, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT,
    IO_POLL_RDHUP, IPC_CALL_DRAIN_REPLY, Kernel, LogSink, MAX_DOMAIN_INFLIGHT_IO_BYTES,
    MAX_IO_CHUNK_BYTES, MAX_MODULE_CALL_ARGS, MAX_RANDOM_BYTES, MODULE_CALL_TAG_EXTERNREF,
    MODULE_CALL_TAG_F32, MODULE_CALL_TAG_F64, MODULE_CALL_TAG_FUNCREF, MODULE_CALL_TAG_I32,
    MODULE_CALL_TAG_I64, MODULE_COMPILE_OPTIMIZE, MODULE_INSTANTIATE_NO_ENV, NET_ACCEPT_MULTISHOT,
    NET_AF_INET, NET_AF_INET6, NET_AF_UNIX, NET_MSG_ADDR, NET_OPT_BROADCAST, NET_OPT_IP_TTL,
    NET_OPT_IPV6_UNICAST_HOPS, NET_OPT_IPV6_V6ONLY, NET_OPT_KEEPALIVE, NET_OPT_NODELAY,
    NET_OPT_RCVBUF, NET_OPT_REUSEADDR, NET_OPT_REUSEPORT, NET_OPT_SNDBUF, NET_OPT_SO_ERROR,
    NET_OPT_TCP_KEEPCNT, NET_OPT_TCP_KEEPIDLE, NET_OPT_TCP_KEEPINTVL, NET_RECV_NONBLOCK,
    NET_SEND_NONBLOCK, NET_SHUT_RD, NET_SHUT_RDWR, NET_SHUT_WR, NET_SOCK_DGRAM, NET_SOCK_STREAM,
    NET_SOCKOPT_GET, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR, NET_SOCKOPT_SET, OP_CANCEL,
    OP_CLOCK_NOW, OP_DNS_RESOLVE, OP_FS_FSYNC, OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ,
    OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME, OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE,
    OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE, OP_IO_CLOSE, OP_IO_POLL, OP_IPC_CALL, OP_IPC_RECV,
    OP_IPC_SEND, OP_LOG, OP_MODULE_CALL, OP_MODULE_COMPILE, OP_MODULE_INSTANTIATE,
    OP_MODULE_UNLOAD, OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV,
    OP_NET_SEND, OP_NET_SHUTDOWN, OP_NET_SOCKET, OP_NET_SOCKOPT, OP_PROC_INFO, OP_PROC_KILL,
    OP_PROC_SPAWN, OP_PROC_WAIT, OP_RANDOM_BYTES, OP_TIMEOUT, OP_WASM_CTL, PROC_INFO_ARGV,
    PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO, PROC_SPAWN_INHERIT_ENV, PROC_SPAWN_PIPE_STDERR,
    PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT, PrecompiledModule, RING_EBUFFER_TOO_SMALL,
    RING_ECANCELED, RING_ECLOSED, RING_EFAULT, RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT,
    RING_EPERM, RING_ETRAP, RING_MORE, RING_OK, RingError, Sqe, WASM_CTL_EXTERNREF_LIVE_IDS,
    WASM_CTL_FIBER_DROP, WASM_CTL_FIBER_RESUME, WASM_CTL_FIBER_SPAWN, WASM_CTL_FIBER_YIELD,
    WASM_CTL_FUNC_SIG, WASM_CTL_GLOBAL_GET, WASM_CTL_GLOBAL_NEW, WASM_CTL_GLOBAL_SET,
    WASM_CTL_INSTANTIATE, WASM_CTL_LOAD_PRECOMPILED, WASM_CTL_MEM_GROW, WASM_CTL_MEM_NEW,
    WASM_CTL_MEM_READ, WASM_CTL_MEM_SIZE, WASM_CTL_MEM_WRITE, WASM_CTL_OPTIMIZE_MODULE,
    WASM_CTL_OPTIMIZE_MODULE_ASYNC, WASM_CTL_TABLE_GET, WASM_CTL_TABLE_GROW, WASM_CTL_TABLE_NEW,
    WASM_CTL_TABLE_SET, WASM_CTL_TABLE_SIZE,
};
pub use memory::{CodeArena, CodeOffset, MemoryError};
pub use runtime::{
    ExnRef, ExternVal, FuncHandle, GlobalHandle, GuestMemoryError, HostCallback, HostCaller,
    HostError, Imports, Instance, InstanceConfig, InstanceId, LinkError, MemoryHandle, RawVal,
    Store, TableHandle, TagHandle, Val,
};
pub use trap::Trap;
pub use types::{
    CanonArrayType, CanonCompositeType, CanonFieldType, CanonFuncType, CanonHeapType,
    CanonRecGroup, CanonRefType, CanonStorageType, CanonStructType, CanonSubType, CanonValType,
    CanonicalTypeEntry, CanonicalTypeId, CompositeKind, TypeRegistry, TypeRegistryError,
};
pub use wx_arena::{
    WX_DEFAULT_MAX_RETAINED_FREE_SLABS, WX_DEFAULT_RECLAIM_BATCH_PAGES, WX_MAX_POOLED_BYTES,
    WX_SLAB_BYTES, WxArenaConfig, WxArenaPool, WxArenaStats, WxPageState,
};

/// Reusable WebAssembly compilation engine holding decode/compile limits and
/// an optional authenticated [`CodeCache`] for Cranelift Tier-2 artifacts.
#[derive(Clone, Default)]
pub struct Engine {
    config: CompileConfig,
    code_cache: Option<Arc<dyn CodeCache>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("config", &self.config)
            .field("has_code_cache", &self.code_cache.is_some())
            .finish()
    }
}

impl Engine {
    /// Creates a new engine with default decode and compile limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new engine with explicit decode and compile limits.
    pub fn with_config(config: CompileConfig) -> Self {
        Self {
            config,
            code_cache: None,
        }
    }

    /// Attaches an authenticated [`CodeCache`] used by [`Engine::compile_optimized`].
    pub fn with_code_cache(mut self, cache: Arc<dyn CodeCache>) -> Self {
        self.code_cache = Some(cache);
        self
    }

    /// Returns the configured decode and JIT compilation limits.
    pub fn config(&self) -> CompileConfig {
        self.config
    }

    /// Decodes, validates, and JIT-compiles a WebAssembly binary with baseline T1.
    pub fn compile(&self, wasm: &[u8]) -> Result<Arc<Module>, CompileError> {
        Module::from_bytes_with_config(wasm, self.config)
    }

    /// Decodes, validates, and compiles a WebAssembly binary with Cranelift
    /// (`opt_level=speed`, x86-64-v3) when eligible, falling back to baseline T1.
    /// When a [`CodeCache`] is attached, Cranelift artifacts are loaded/stored
    /// fail-open through the cache.
    pub fn compile_optimized(&self, wasm: &[u8]) -> Result<Arc<Module>, CompileError> {
        Module::from_bytes_optimized_with_cache(wasm, self.config, self.code_cache.as_deref())
    }

    /// JIT-compiles a pre-validated WebAssembly module.
    pub fn compile_validated(
        &self,
        module: validate::ValidatedModule,
    ) -> Result<Arc<Module>, CompileError> {
        Module::compile_with_config(module, self.config)
    }

    /// Loads an AOT-compiled static module emitted by [`aot::emit_builtin`].
    ///
    /// # Safety
    /// `data` must satisfy the invariants documented on [`Module::from_static`].
    pub unsafe fn load_static(
        &self,
        data: &'static aot::StaticModuleData,
    ) -> Result<Arc<Module>, CompileError> {
        // SAFETY: Preconditions forwarded to `Module::from_static`.
        unsafe { Module::from_static(data) }
    }
}

/// Returns a diagnostic snapshot of the process-wide strict single-mapping W^X
/// 2 MiB slab pool (fragmentation, VMA run count, syscall counters, quarantines).
pub fn wx_arena_stats() -> WxArenaStats {
    wx_arena::global_wx_pool().stats()
}

/// Reclaims all retired pages in the process-wide W^X slab pool via coalesced
/// `mprotect(RW)` transitions and unmaps excess idle slabs.
pub fn wx_arena_reclaim_retired() {
    wx_arena::global_wx_pool().reclaim_retired();
}

/// Returns the crate version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the cached host OS virtual memory page size in bytes.
pub fn host_page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns a
        // positive page size on Linux.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).expect("positive host page size")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert!(!version().is_empty());
    }

    #[test]
    fn host_page_size_is_power_of_two() {
        let page = host_page_size();
        assert!(page >= 4096 && page.is_power_of_two());
    }

    #[test]
    fn engine_compiles_and_runs_module() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let engine = Engine::new();
        let module = engine.compile(wasm).expect("compile add module");
        let mut inst =
            Instance::instantiate(module, &Imports::new(), InstanceConfig::default()).unwrap();
        assert_eq!(
            inst.call("add", &[Val::I32(20), Val::I32(22)]),
            Ok(vec![Val::I32(42)])
        );
    }
}
