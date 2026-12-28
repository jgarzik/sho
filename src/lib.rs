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
#[doc(hidden)]
pub mod binary;
pub(crate) mod cache;
pub mod component;
pub mod jit;
#[doc(hidden)]
pub mod types;
pub(crate) mod validate;
pub mod wit;

/// Linux 6.6+ `io_uring` proactor ring primitives exposed for native hosts
/// (`shojs`) reusing `shoken`'s single-issuer ring driver.
pub mod io_uring {
    pub use crate::io::OpenHow;
    pub use crate::uring::{IoUring, IoUringCqe, IoUringFd, KernelTimespec, RingFull};
}

/// Guest-facing `sho.ring_enter` ABI opcodes, flags, status codes, and wire
/// layouts re-exported from the single-source-of-truth `sho-abi` crate.
pub mod abi {
    pub use crate::kernel::MAX_DOMAIN_INFLIGHT_IO_BYTES;
    pub use sho_abi::ring::*;
    pub use sho_abi::session;
}

pub(crate) mod compile;
pub(crate) mod cranelift;
pub(crate) mod fiber;
pub(crate) mod gc;
pub(crate) mod io;
pub(crate) mod ipc;
pub(crate) mod kernel;
pub(crate) mod memory;
pub mod os_ipc;
pub(crate) mod runtime;
pub mod sandbox;
pub(crate) mod simd;
pub(crate) mod trap;
pub(crate) mod uring;
pub mod verify;
pub(crate) mod vm_abi;
pub(crate) mod wx_arena;
pub(crate) mod x64;

pub use binary::{
    DecodeConfig, DecodeError, GlobalType, HeapType, Limits, MemType, RefType, TableType, ValType,
};
pub use cache::{
    CACHE_TIER_CRANELIFT, CACHE_TIER_JS_SSA, CodeCache, CodeCacheKey,
    split_cached_pic_for_shared_memfd,
};
pub use compile::{CompileConfig, CompileError, CompiledModule as Module};
pub use gc::{GcRef, I31};
pub use ipc::{
    CapError, CapHandle, CapTable, ChannelEndpoint, ChannelError, ChannelTransport, DomainId,
    NetAddrRule, NetPolicy, ProcPolicy, Rights, ServiceHandler,
};
pub use kernel::{
    CompletionRing, Cqe, CqeResult, DomainHandle, DomainOutcome, DomainSpec, DomainStats, Kernel,
    LogSink, NativeRing, NativeRingCancelHandle, NativeSqe, PrecompiledModule, RingError, Sqe,
};
pub use os_ipc::{MAX_SCM_FDS, OsChannelFds, OsProcessChannel, SharedCodeMemfd};
pub use runtime::{
    ExnRef, ExternVal, FuncHandle, GlobalHandle, GuestMemoryError, HostCallback, HostCaller,
    HostError, Imports, Instance, InstanceConfig, InstanceId, LinkError, MemoryHandle, Store,
    TableHandle, TagHandle, Val,
};
pub use sandbox::{ChildCgroupGuard, SandboxMode, SandboxPolicy, SandboxReport};
pub use trap::Trap;
pub use verify::{VerifyError, VerifyMetadata, VerifyMode, VerifyStats, verify_x64_v3};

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

/// Returns the crate version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the cached host OS virtual memory page size in bytes.
pub(crate) fn host_page_size() -> usize {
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
