# Architecture and design

`sho` separates the trusted native execution kernel (`shoken`) from modular
WebAssembly browser and runtime components (`shomado`, under `wasm/`) and
end-user applications (`shojs` and the planned `websho` headless browser).
The kernel knows nothing about JavaScript or browser protocols; those live as
isolated WebAssembly components.

## Product family and boundaries

Four deliverables share one native engine and one guest completion-ring ABI:

- **`shoken` (root crate `shoken`):** Reusable `>= x86-64-v3` WebAssembly
  Core 3.0 JIT/AOT engine and high-performance native async I/O microkernel
  (Linux 6.1+ `io_uring` today, Windows `IOCP + RIO` planned). Keeps
  hardware- and OS-coupled primitives (baseline T1 JIT, Cranelift AOT/T2, SMP
  fibers, native async I/O, capability enforcement) native rather than
  extracting them into guest WASM. Pure Rust (`libc` + `cranelift-codegen`/
  `cranelift-frontend`), default-deny on all capabilities.
- **`shomado` (`wasm/`):** Collection of modular `.wasm` components
  (`shomado-unicode`, `shomado-regexp`, `shomado-wasi`, `shomado-js`,
  `shomado-dom`, `shomado-html`, `shomado-css`, and planned browser/stdlib
  modules such as `crypto`, `streams`, `fetch`, `layout`, `storage`, and
  `webidl`). Decomposition follows efficiency: extract cohesive
  browser/JS subsystems into separate `.wasm` modules (~80%+ of the browser
  stack) without splitting tight hot loops across linear memories
  unnecessarily. Modules default to zero-dependency pure Rust on
  `wasm32-unknown-unknown` (see [doc/wasm-modules.md](doc/wasm-modules.md) and
  [doc/document-engine.md](doc/document-engine.md)).
- **`shojs` (`shojs/`, binary `shojs`):** Near-term Node.js-compatible CLI
  runtime linking `shoken` and `shomado`. Grants Node-compatible host
  capabilities by default so real scripts and HTTP servers run as drop-in
  stand-ins for A/B testing against Node.js/V8, while exposing opt-in
  sandboxing flags (`--deny-*`, `--allow-*`, `--fuel`) backed by `shoken`'s
  default-deny `CapTable`.
- **`websho` (planned app):** Long-term headless web browser assembled from
  `shoken` and `shomado`, controlled externally over high-speed WebSockets and
  Protocol Buffers.

## System overview

```text
                  shojs / downstream Rust embedders
                                  |
           Curated WasmKit facade (Engine, Module, Store,
                  Kernel, CompletionRing, shoken::aot)
                                  |
   +-------------------------------------------------------------+
   | OS process boundary (macro isolation)                       |
   |                                                             |
   |  +-------------------------------------------------------+  |
   |  | shomado WASM components (micro isolation: SFI)        |  |
   |  | js | regexp | unicode | dom | html | css              |  |
   |  +-------------------------------------------------------+  |
   |                             |                               |
   |        Sole persistent guest ABI: `sho.ring_enter`          |
   |   (LOG, IPC, TIMEOUT, MODULE/WASM_CTL, FS, NET, DNS, PROC)  |
   |                             |                               |
   |  +-------------------------------------------------------+  |
   |  | shoken kernel (pure-Rust >= x86-64-v3)                 |  |
   |  |   Core 3.0 decoder & validator -> 100% PIC x86-64-v3  |  |
   |  |   Dynamic W^X JIT | Static ELF `.text`/`.rodata` AOT  |  |
   |  |   8 GiB / Memory64 guard slabs | EH unwind | traps    |  |
   |  |   Per-core SMP workers | fibers | io_uring / IOCP+RIO |  |
   |  +-------------------------------------------------------+  |
   +-------------------------------------------------------------+
```

## Two-tier isolation model

Browser workloads require two complementary security boundaries:

1. **Macro boundary (OS processes).** Mutually untrusted sites and privileged
   brokers belong in separate Linux processes with `seccomp` and namespaces so
   hardware MMU isolation removes cross-origin data from the address space.
2. **Micro boundary (in-process WASM domains).** Tightly coupled same-site
   components run as shared-nothing WebAssembly domains inside one OS process,
   containing memory corruption via Software Fault Isolation (SFI) without
   paying per-component OS-process RSS and syscall costs.

Guests address channels exclusively through opaque, generation-checked
capability handles over `sho.ring_enter` backed by `ChannelTransport`,
decoupling guest code from the underlying in-process or cross-process
transport.

## Native 100% PIC x86-64-v3 engine and compiled-in AOT

`shoken` executes WebAssembly directly via a single-pass pure-Rust x86-64-v3
baseline emitter with no interpreter:

- **Decoder and validator.** Bounded binary reader implementing the complete
  [WebAssembly Core 3.0](https://webassembly.github.io/spec/core/) wire
  grammar, including iso-recursive `rec` groups, `sub`/`sub final` types,
  WasmGC (`0xFB`) opcodes, and typed function references. Validation enforces
  iso-recursive structural subtyping via `TypeRegistry`, definite local
  initialization for non-nullable reference locals, operand/control stack
  types, stack-polymorphic unreachable code (including `br_table` least-upper-
  bound meeting), extended WasmGC constant expressions, alignment limits, and
  index bounds before code emission. Post-Core-3.0 proposals (threads, stack
  switching) fail fast at decode time (`DecodeError::UnsupportedFeature`).
- **100% PIC codegen via `VmCtx.helpers`.** Internal branches, calls, and
  `br_table` jumps are RIP-relative, and all runtime helper calls dispatch
  through a `#[repr(C)] static RUNTIME_HELPERS` table pointed to by
  `VmCtx.helpers`. Emitted machine code contains zero absolute addresses and
  runs identically from dynamic JIT arenas or static ELF `.text`.
- **Pinned registers.** Compiled WASM functions reserve three SysV
  callee-saved registers across calls: `rbx` (`VmCtx` pointer), `r12` (linear
  memory 0 base), and `r13` (remaining slice fuel).
- **Fixed-frame stack layout and v128 SIMD.** Each validated function
  precomputes its maximum operand stack depth and allocates one
  16-byte-aligned stack frame in its prologue (`rbp`-relative locals and
  operand slots). `rsp` stays constant across the body, preserving SysV
  alignment and enabling O(1)-stack tail calls (`return_call`,
  `return_call_indirect`, `return_call_ref`). Scalar functions keep compact
  8-byte slots, while functions using `v128` allocate 16-byte-aligned slots;
  `call_args`, `call_rets`, globals, and exception payloads use
  16-byte-aligned `ValSlot` storage. Fixed-Width and Relaxed SIMD instructions
  lower inline to SSE4.2/AVX2/FMA3 machine code, with pure-Rust helpers for
  edge-case NaN, saturating truncation, byte-shift, and popcount semantics.
- **Per-store WasmGC heap and precise stack maps.** `Store` owns a canonical
  `TypeRegistry` (with O(1) supertype display checks for cross-module linking,
  `call_indirect`, and `ref.test`/`ref.cast`) and a generational, ABA-safe
  `GcHeap` slot arena bounded by `max_gc_objects` and `max_gc_bytes`. Internal
  JIT values use single-word tagged `RawVal` handles (`u64::MAX` null, unboxed
  31-bit `I31`, generational GC struct/array handles, and boxed host
  `externref` handles so `any.convert_extern` / `extern.convert_any` emit zero
  instructions). Stop-the-world iterative mark-sweep collection traces globals,
  tables, passive element segments, exception payloads, explicit host roots,
  and live native JIT frames via sorted PC-indexed `StackMapEntry` tables
  emitted at every call and GC allocation safepoint.
- **Zero-cost exception handling and `Store` linking.** `Store` owns shared
  memories, tables (including Core 3.0 table initializer expressions),
  globals, host/guest functions, and exception tags (`TagHandle`, `ExnRef`),
  linking multiple instances with O(1) cross-instance calls and tail calls.
  `try_table` emits zero code on the normal path; catch clauses live in
  immutable innermost-first PC-indexed tables. `throw` and `throw_ref` unwind
  JIT frames along the saved `rbp` chain, stopping cleanly at `enter_jit` so
  WASM-to-host-to-WASM exceptions propagate through Rust without skipping
  `Drop` glue.
- **Unified `Module` backing (T1 JIT, Cranelift AOT/T2, static ELF, cache).**
  `Module` (`Arc<Module>`) wraps an opaque W^X `CodeArena` backed either by
  runtime-compiled machine code (`Engine::compile` for fast baseline T1 or
  `Engine::compile_optimized` for Cranelift `opt_level=speed` `x86-64-v3`
  `CallConv::Tail`) published into a strict single-mapping 2 MiB `WxArenaPool`
  slab (falling back to dedicated `mmap` for oversized payloads), or by
  zero-cold-start static ELF `.text` emitted by `shoken::aot::emit_builtin`
  and loaded with `shoken::include_builtin!`. Build-time AOT places PIC code in
  ELF `.text.shoken_builtin_<name>`, linker-relocated `func_ptrs` in
  `.data.rel.ro`, and pre-sorted exports, `TrapSite` tables (`SIGILL`/`SIGFPE`),
  `clif_deltas`, folded constants, and passive segment blobs in `.rodata`
  (`Cow::Borrowed` at instantiation, verified against `AOT_ABI_VERSION`).
  `shoken::cache::CodeCache` defines a fail-open binary codec and composite key
  for persisting Cranelift artifacts across runs without adding crypto crates
  to `shoken`. Cranelift modules meter fuel on loop backedges and non-leaf
  prologues via a `PreserveAll` refill stub and interoperate seamlessly with T1
  via tiny adapter thunks plus zero-thunk `clif_delta` / `clif_entry_ptr` fast
  paths.
- **Background Tier-2 compilation and targeted WASM loop OSR.** A bounded lazy
  Cranelift worker pool (`1..=2` threads with 8 MiB stacks) compiles hot
  dynamic modules asynchronously (`WASM_CTL_OPTIMIZE_MODULE_ASYNC`) and
  auto-installs upgraded code into live instances at domain safepoints
  (`sho.ring_enter` entry and fuel-slice refills via a lock-free atomic flag).
  Baseline T1 modules eligible for Cranelift also emit zero-hot-overhead
  `OsrLoopSite` cold loop fuel stubs (`rt_loop_fuel_check`) for
  `base_height == 0` loops in non-tail-call functions. Once cumulative T1 loop
  fuel crosses `osr_fuel_threshold` (enabled by default on `DomainSpec`,
  opt-in on `Store`), the background pool compiles a standalone 100% PIC
  Cranelift OSR entry for that `(func_idx, loop_pc)` (charged against the
  shared domain dynamic-code budget, followed by whole-module upgrade for
  multi-function modules) and transfers live T1 locals, pinned `r14`/`r15`
  values, and loop-param stack slots directly from the T1 cold stub with zero
  Rust frames on the JIT `rbp` chain and exact 1:1 fuel parity
  (`SHO_DEBUG=tierup` traces tier-up and OSR events).
- **RAII memory and zero-allocation host ABI.** All `mmap`, `mprotect`, and
  `munmap` syscalls go through an RAII `MmapRegion` with a W^X `Prot` enum (no
  `RWX` variant) under `#![deny(unsafe_op_in_unsafe_fn)]`. Host callbacks
  write results into pre-sized `&mut [Val]` slices via `HostCaller`, and
  direct embedders can use `Instance::call_into` / `call_func_idx_into`.

## Guard-page linear memory, Memory64, and traps

Each 32-bit linear memory reserves an 8 GiB + 64 KiB `PROT_NONE` slab via
`mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)`. Only active 64 KiB pages
are enabled with `mprotect(PROT_READ | PROT_WRITE)`. Because any `u32` guest
index plus `u32` `memarg` offset stays below 8 GiB, memory 0 loads and stores
compile to a zero-extended offset add and indexed access off `r12` with no
bounds-check branch. `memory.grow` commits pages in place via `mprotect`,
keeping the base pointer stable.

Each 64-bit linear memory (`memory64`) reserves a bounded `PROT_NONE` slab
sized to its configured maximum plus a 64 KiB guard tail. Loads and stores
check `u64` effective addresses, clamp speculative out-of-range offsets
branchlessly to `0` with `cmov` (preventing Spectre v1 speculative
out-of-bounds reads), and trap architecturally with `MemoryOutOfBounds`.
Table64 enforces 64-bit bounds across table operations and mixed 32/64
`memory.copy` / `table.copy`.

Out-of-bounds accesses and stack-guard hits raise `SIGSEGV`, handled by a
process-wide `sigaction` handler inspecting `rip`, `si_addr`, and the
thread-local `TrapFrame`:

- Function prologues compare `rsp` against `VmCtx.stack_limit` (stack guard
  end plus 64 KiB of host headroom) before adjusting `rsp`, trapping
  `CallStackExhausted` in JIT code before entering Rust. Direct
  `Instance::call` invocations also execute on an owned `FiberStack`.
- `SIGSEGV` recovery triggers strictly when `rip` is inside the active
  `CodeArena` and `si_addr` lies in a registered linear-memory slab or fiber
  stack guard. Per-thread alternate signal stacks save and restore any prior
  `sigaltstack`, and recovery frames use RAII `TrapFrameGuard`. Unrelated
  faults chain to the prior handler (unblocking `SIGSEGV` before re-raising
  default dispositions).
- Valid guest faults reconcile live `r13` fuel, record the `Trap`, and
  redirect `ucontext` to the recovery trampoline.

## Linux 6.1+ `io_uring` proactor, SMP scheduler, and `sho.ring_enter`

Each `Kernel` runs `N` worker threads (one per CPU core via
`Kernel::with_host_cpus()`). Each worker owns a local runqueue and a dedicated
single-issuer Linux 6.1+ `io_uring` (`IORING_SETUP_SINGLE_ISSUER |
IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG`) built over RAII
`MmapRegion`s and `libc::syscall`:

- **Lockless wakeups and kernel timers.** Idle workers steal from sibling
  queues before sleeping in `io_uring_enter(GETEVENTS)`. Producers wake
  sleeping workers locklessly via `IORING_OP_MSG_RING` over `Arc<OwnedFd>`
  handles (eliminating fd-reuse races), and guest timers arm
  `IORING_OP_TIMEOUT` on sleeping workers.
- **Preemptive fibers and exact fuel.** Domains run `start` and their entry
  export on an `mmap`'d x86-64 fiber stack. Prologues and loop back-edges
  decrement `r13` (1 unit per check, slice-size invariant); bulk memory/table
  ops and ring I/O charge fuel proportionally and yield in chunks. All trap
  exits reconcile live `r13` fuel into `VmCtx`.
- **Host `CompletionRing`.** A `!Send` thread-affine `io_uring`-backed ring
  multiplexing `Sqe::{SendChannel, RecvChannel, JoinDomain, Timeout, Cancel}`
  with owned buffers (`Vec<u8>`). `as_raw_fd()` / `as_fd()` exposes the real
  Linux `io_uring` fd for external `poll`/`epoll` loops (with `try_reap()`
  flushing deferred `DEFER_TASKRUN` completions), alongside sync sugar
  (`send_blocking`, `recv_blocking`, `join`, `join_timeout`).
- **Sole persistent guest ABI (`sho.ring_enter`).** Guests invoke one import,
  `sho.ring_enter(sq_ptr, sq_len, cq_ptr, cq_cap, min_complete) -> i32`,
  submitting 32-byte `GuestSqe`s and reaping 16-byte `GuestCqe`s (`OP_LOG`,
  `OP_IPC_SEND`, `OP_IPC_RECV`, `OP_IPC_CALL`, `OP_TIMEOUT`, `OP_CANCEL`,
  `OP_MODULE_COMPILE`, `OP_MODULE_INSTANTIATE`, `OP_MODULE_UNLOAD`,
  `OP_CLOCK_NOW`, `OP_MODULE_CALL`, `OP_WASM_CTL`, `OP_RANDOM_BYTES`,
  `OP_IO_CLOSE`, `OP_IO_POLL`, `OP_FS_*`, `OP_NET_*`, `OP_DNS_RESOLVE`,
  `OP_PROC_*`).
  Pending SQEs persist across calls (up to `MAX_PENDING_GUEST_SQES`), and
  unreaped CQEs are bounded (`MAX_READY_GUEST_CQES`). Security-checked
  metadata (paths, `OpenHow`, `sockaddr`, descriptors) is always copied to
  host memory before capability validation; opaque byte payloads for
  `OP_FS_READ`, `OP_FS_WRITE`, `OP_NET_SEND`, and non-`NET_MSG_ADDR`
  `OP_NET_RECV` perform zero-copy DMA directly against bounds-validated guest
  linear memory pinned via `Arc<MmapRegion>` until the final CQE (with
  per-domain in-flight byte quotas `MAX_DOMAIN_INFLIGHT_IO_BYTES` and raw
  pointer host access avoiding whole-memory `&mut [u8]` aliasing).
  `OP_IPC_CALL` invokes a registered synchronous [`ServiceHandler`] capability
  inline on the calling worker directly from borrowed guest request memory
  (zero OS thread hop, preserving the exact serialized boundary for future
  cross-process brokers) and stashes oversized replies atomically for
  `IPC_CALL_DRAIN_REPLY` on `RING_EBUFFER_TOO_SMALL` (`-5`).
  `OP_IPC_RECV` keeps oversized messages queued atomically, returning
  `RING_EBUFFER_TOO_SMALL` (`-5`) with exact required byte length in
  `GuestCqe.aux`; OS syscall failures map to `RING_*` / `RING_EIO` (`-10`)
  with the exact positive Linux `errno` in `GuestCqe.aux`.
- **Capability-gated host I/O (`OP_FS_*`, `OP_IO_POLL`, `OP_NET_*`,
  `OP_DNS_RESOLVE`, `OP_PROC_*`).** Native Linux 6.1+ filesystem (`OPENAT2`
  with `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS`, `READ`, `WRITE`, `STATX`,
  `READDIR`, `MKDIRAT`, `RENAMEAT`, `UNLINKAT`, `FSYNC`, `TRUNCATE`,
  `UTIMENS`, `LINK`, `SYMLINK`, `READLINK`, `CLOSE`), async fd readiness
  polling (`OP_IO_POLL` over `IORING_OP_POLL_ADD`), nanosecond wall/monotonic
  clocks and resolutions (`OP_CLOCK_NOW`), TCP/UDP/Unix sockets (`SOCKET`,
  `BIND`, `LISTEN`, single-shot and `IORING_ACCEPT_MULTISHOT` `ACCEPT`,
  `CONNECT`, `SEND`/`SENDMSG` with a non-blocking `MSG_DONTWAIT | MSG_NOSIGNAL`
  fast path and optional `NET_SEND_NONBLOCK` when no async send is pending on
  the socket, `RECV`/`RECVMSG` with optional `NET_RECV_NONBLOCK`
  (`MSG_DONTWAIT`) fast path, `SHUTDOWN`, `SOCKOPT` including `IP_TTL`,
  `IPV6_UNICAST_HOPS`, `TCP_KEEPIDLE`/`INTVL`/`CNT`, and read-only
  `SO_ERROR`), and async `pidfd` child waits
  (`POLL_ADD`) execute on each worker's single-issuer `io_uring` ring, with
  solo-worker direct `io_uring_enter(to_submit, 1, GETEVENTS)` avoiding fiber
  switches when eligible, cross-worker cancellation routed via
  `IORING_OP_MSG_RING` + `IORING_OP_ASYNC_CANCEL`, and synchronous direct
  syscalls for single-SQE blocking regular-file ops (`openat2`, `pread`/
  `pwrite`, `unlinkat`, exclusive `close`), stack-buffered `statx`, and
  stack-buffered `getdents64` pagination (pipes, sockets, and all batched/
  async ops remain strictly asynchronous on `io_uring`). For multishot
  `OP_NET_ACCEPT`, `RING_MORE` (`1`) signals a continuing accept (new socket
  handle in `aux`) while any negative status is strictly terminal;
  byte-transfer opcodes report non-negative byte counts in `status`. Blocking
  NSS `getaddrinfo` DNS lookups run on a lazy bounded helper pool (detached
  on shutdown) with per-domain concurrency caps. `OP_RANDOM_BYTES` (up to
  64 KiB via `getrandom(2)`), `OP_PROC_INFO` (`argv`/`env`/`cwd`/`stdio`),
  and `OP_PROC_SPAWN` (absolute paths only, filtered guest env, default
  signal dispositions restored) are strictly default-deny on `CapTable::new()`.
- **Capability-gated dynamic WASM loading and JS API control plane.** Domains
  granted `Rights::CODE_LOAD` (default-deny) compile validated `.wasm` binaries
  inside the kernel (`OP_MODULE_COMPILE`), instantiate them linked against the
  calling instance's `"env"` exports (`OP_MODULE_INSTANTIATE`) or with explicit
  per-import bindings (`OP_WASM_CTL` / `WASM_CTL_INSTANTIATE`, including
  re-entrant JS-function import callbacks and host-backed `Memory`, `Table`,
  and `Global` handles via `WASM_CTL_{MEM,TABLE,GLOBAL}_*`), invoke any live
  `__indirect_function_table` slot with dynamically typed signatures (`i32`,
  `i64`, `f32`, `f64`, `externref`, `funcref`, multi-value returns, and
  catchable traps via `RING_ETRAP` / `-9`) through `OP_MODULE_CALL`, inspect
  `funcref` signatures (`WASM_CTL_FUNC_SIG`), spawn/resume/yield/drop bounded
  cooperative sub-fibers with opt-in per-fiber WASM shadow-stack switching and
  precise GC root tracing (`WASM_CTL_FIBER_{SPAWN,RESUME,YIELD,DROP}`,
  bounded by `DomainSpec::{max_sub_fibers,sub_fiber_stack_bytes}`), reclaim
  unreachable cross-store `externref` handles (`WASM_CTL_EXTERNREF_LIVE_IDS`),
  and null/recycle table slots on `OP_MODULE_UNLOAD` (while pinning physical
  `CodeArena`s until domain teardown to prevent UAF). Dynamic modules enforce
  configurable per-domain module-count, binary-size, cumulative native-code,
  and dynamic-instance count/byte quotas on `DomainSpec` and charge domain
  fuel.
- **Live logging and fault isolation.** `OP_LOG` enforces per-message byte,
  total byte, and entry-count quotas (`RING_ELIMIT`), buffering into
  `DomainOutcome::logs` or streaming live through `DomainSpec::log_sink`.
  `DomainHandle::cancel()` and `Kernel::drop` wake and cancel live domains
  (`Trap::Cancelled`), draining pending ring SQEs and closing owned
  capabilities without affecting sibling domains.

## Capabilities and workspace layout

Domains hold zero ambient authority. Capabilities live in a per-domain
`CapTable` with O(1) free-list slot reuse, granular rights bits (`SEND`,
`RECV`, `LOG`, `CODE_LOAD`, `FS_*`, `NET_*`, `PROC_*`), `Arc<OwnedFd>` OS
resources (`Dir`, `File`, `Pipe`, `Socket`, `Process`), per-domain open-fd and
child-process quotas, default-deny `NetPolicy`/`ProcPolicy`/`allow_random`
controls, and non-aliasing 15-bit generation counters (retiring exhausted
slots permanently and rejecting handles with bit 31 set).

Workspace layout avoids hyper-splitting while isolating guest components:

- `shoken` (root library crate): curated top-level WasmKit embedding facade,
  `shoken::aot`, `binary`, `cache`, `component` (pure-Rust Component Model
  binary decoder, validator, Component Model Async types/canonical builtins,
  and compact `SHCP` v3 nested-component execution-plan encoder), `types`,
  `validate`, and `wit` (zero-dependency pure-Rust WIT text lexer/parser with
  `error-context`, `stream`, `future`, and `async` functions, multi-file
  package resolver, and component-to-world conformance checker); low-level
  engine and kernel modules remain `pub(crate)`.
- `shojs`: Node-compatible CLI (`shojs [OPTIONS] [ENTRY] [ARGS]...`)
  depending on `shoken` plus audited pure-Rust crypto/TLS/zlib crates (zero
  C/`*-sys` on Linux x86-64). Compiles `wasm/unicode`, `wasm/regexp`,
  `wasm/wasi`, `wasm/js`, and 14 lazy Node/Web JS runtime bundles (including
  `node:wasi`) into Cranelift-optimized ELF `.text`/`.rodata` at build time
  (attached via `DomainSpec::with_lazy_precompiled_module` and loaded on
  demand over `WASM_CTL_LOAD_PRECOMPILED`), implements
  `shoken::cache::CodeCache` with an HMAC-SHA256 authenticated disk cache
  (`shojs/src/code_cache.rs`, using `dir_fd` `*at` syscalls and disabled
  automatically when sandbox FS grants overlap the cache directory), runs a
  pure-Rust `HostServiceBroker` (`shojs/src/service/`) inline via `OP_IPC_CALL`
  with an in-repo `rustls` `CryptoProvider` (`shojs/src/tls_provider.rs`),
  cached `ClientConfig`/`ServerConfig` TLS 1.3 session resumption, RustCrypto,
  `flate2`, OS metadata, and `node:worker_threads` SMP domains, launches all
  script/module/REPL/worker domains through a unified RAII `NodeDomain`
  (`shojs/src/runner.rs`), and maps `--deny-*`/`--allow-*`/`--dir`/
  `--env-file`/`--fuel`/`--no-code-cache`/`--code-cache-dir`/`--no-osr`/
  `--serve`/`--wit`/`--wit-world` flags onto `shoken`'s default-deny
  `CapTable`, `shoken::wit`, and domain config (`shojs/src/sandbox.rs`).
  Auto-detects Component Model, Core WASI 0.1, and plain Core `.wasm` binaries
  (keeping plain Core `.wasm` execution zero-builtin), serves WASI 0.2
  `wasi:http/incoming-handler` and WASI 0.3 async `wasi:http/handler`
  components over `--serve <ADDR>` (with bounded in-flight request
  multiplexing per worker plus `SO_REUSEPORT` scaling across `--workers N`
  and inline brokered HTTPS for WASI 0.2/0.3 HTTP clients), validates
  standalone WIT packages and component conformance via `--wit`, and supports
  CommonJS (`require`,
  `package.json` `exports`/`imports`/`main`/`type`, `node_modules`), ESM
  (`node:*`, `.json`, `.wasm`, CJS interop), `-r`/`--require`, `--conditions`,
  shebangs, HTTP/HTTPS keep-alive connection pooling, and an interactive REPL
  (including `worker_threads`).
- `wasm/wasi`: standalone `wasm32-unknown-unknown` zero-dependency pure-Rust
  WASI 0.1 (`wasi_snapshot_preview1`, all 46 calls), WASI 0.2, and WASI 0.3
  Component Model runtime (`SHCP` v3 recursive nested component instantiation,
  `AliasTarget::Outer`, component `start`, full cross-component Canonical ABI
  marshaling for primitives, UTF-8/UTF-16/Latin1+UTF-16 strings, lists,
  records, tuples, variants, enums, flags, options, results, and linear
  `own`/`borrow` resource handles; Component Model Async ABI covering
  `stream<T?>`, `future<T?>`, `error-context`, `waitable-set`, subtasks,
  backpressure, task context slots, callback-mode and cooperative stackful
  sub-fiber concurrency; plus WASI 0.2/0.3 `cli`, `io`, `clocks`, `random`,
  `filesystem`, `sockets`, and `http` HTTP/1.1 client and multiplexed async
  server with optional inline `OP_IPC_CALL` TLS) layered directly over
  `sho.ring_enter` and `OP_WASM_CTL`.
- `wasm/unicode`: standalone `wasm32-unknown-unknown` zero-dependency
  pure-Rust Unicode 17.0.0 property and simple case-folding component exposing
  Core 1.0 scalar `u_*` exports covering all ECMA-262 binary code-point
  properties, General Categories, Scripts, Script_Extensions, ES2024 properties
  of strings, Simple Case Folding, and `ID_Start`/`ID_Continue` identifier
  classification, linked into `wasm/regexp` and `wasm/js` via
  `DomainSpec::linked_modules`.
- `wasm/regexp`: standalone `wasm32-unknown-unknown` pure-Rust ES2025 RegExp
  bytecode compiler and explicit-stack backtracking VM with zero external
  `wasm32` dependencies, UTF-16 code-unit & Unicode 17.0.0 Simple Case Folding,
  `\p{}`/`\P{}` property escapes, ES2024 `v` (`unicodeSets`) set operations and
  string disjunctions, ES2025 inline modifiers (`(?ims-ims:...)`) and duplicate
  named capturing groups across alternatives, O(1)-memory greedy class loops,
  Annex B non-`u` syntax, generational `i64` handles (`GenArena<T>`), and
  Core 1.0 scalar `rx_*` exports linked into `wasm/js` via
  `DomainSpec::linked_modules` (same `Store`, isolated linear memories, shared
  fuel, GC-swept handle reclamation).
- `wasm/dom`, `wasm/html`, `wasm/css`: standalone zero-dependency
  `wasm32-unknown-unknown` document-engine components linked inside one
  `Store` (see [doc/document-engine.md](doc/document-engine.md)):
  - `wasm/dom` owns generational `i64` DOM trees, `Send + Sync` reference-
    counted `StringPool` interning, UTF-16 boundary conversion, live ranges
    and iterators, shadow roots and `<slot>` assignment, bounded mutation
    observer and reaction queues, event paths, and split `DomRead`/`DomMut`
    traits for lock-free native multi-core reads.
  - `wasm/html` implements the WHATWG HTML5 tokenizer (compile-time sorted
    named character reference table) and iterative tree builder directly
    against `"dom"`, with streaming script pauses, `document.write`
    insertion, BOM and `<meta charset>` prescan, and element/attribute filters.
  - `wasm/css` implements Selectors Level 4 matching, editable stylesheets,
    cascade origins/layers/`@scope`/`@media`/`@supports`/`@container`/
    `@property`, bounded `var()` and `:has()` budgets, and DOM-revision
    computed-style caching directly against read-only `"dom"` queries.
- `wasm/js`: standalone `wasm32-unknown-unknown` compiled JS-to-WASM engine
  (`cdylib` + `rlib`) with zero external `wasm32` dependencies:
  - **Value model, allocator, and GC:** 64-bit NaN-boxed `JsValue` ABI
    (IEEE-754 `f64`, 50-bit `Int50`, WTF-16 strings, arbitrary-precision
    `BigInt`), dense typed GC arenas (`objects`, `strings`, `envs`, `bigints`,
    `accessors`) with stable linear-memory base pointers in `Runtime`'s
    `#[repr(C)]` header, cold-boxed `ObjectKind`/`JsFunction` payloads,
    inline `PropSlots` with heap spillover, O(1) hashed hidden-class shapes
    and dictionary-mode (`DictProps`) fallback for large or mutated objects,
    dense unboxed `i32`/`f64` array storage, a single-threaded small-object
    slab allocator (`SmallSlabAlloc`) with an O(1) scoped 512 KiB compiler
    scratch bump arena on `wasm32`, a fixed linear-memory shadow root stack
    managed via RAII `ShadowScope` / `GcInhibitGuard`, and an iterative
    mark-sweep GC with ephemeron `WeakMap`/`WeakSet` collection,
    `WeakRef`/`FinalizationRegistry`, and byte-budget triggers.
  - **Host extension interface (`wasm/js/src/ext.rs`) and opt-in Node host
    (`wasm/js/src/node/`):** exposes domain-agnostic opaque host objects
    (`HostClassId` + `u64` payload), host functions and constructors, dynamic
    indexed/named property hooks (`get`, `set`, `has`, `delete`,
    `get_own_property`, `own_keys` with expando/prototype fallthrough),
    cross-graph GC tracing and finalization hooks, and microtask/script
    checkpoints for `shojs` and embedding `shomado` modules. When booted with
    `shojs`'s `\0NODE_HOST\n` envelope, installs Node/Web globals, CJS/ESM
    loaders, unified `sho.ring_enter` event loop, and lazily compiled `node:*`
    Tier 1/2 modules while remaining completely inactive for pure ECMA-262
    embedders.
  - **Compilation and async runtime:** parses cold non-IIFE block functions in
    larger scripts via single-parser `PreParser` mode (retaining zero cold AST
    nodes and delazifying on first invocation via `FLAG_LAZY` with sibling
    caching and transitive GC liveness) and compiles scripts, ES modules (live
    bindings, cycles, dynamic `import()`), direct `eval`, ES6
    `NamedEvaluation`, pooled state-machine generators, and `async`/`await` +
    async iteration into dynamic WebAssembly modules over `sho.ring_enter`
    using WASM SSA register locals (with static unboxed `i64`/`f64` inference
    and compile-time constant folding), loop-invariant property shape/slot-
    pointer CSE, direct global lexical cells, inline monomorphic and shared
    4-way polymorphic/prototype/getter property ICs, inline dense array,
    `Map`/`Set`, `Promise.then`, `Math`, and string fast paths, zero-copy
    HTTP header parsing, fast register-ABI entry points
    (`(rt, env, this, a0..a_{k-1}) -> i64`) with direct static calls and lazy
    `ShadowStack` frames, and non-blocking background Tier-1 -> Cranelift
    Tier-2 promotion (`WASM_CTL_OPTIMIZE_MODULE_ASYNC`) plus mid-loop OSR for
    hot scripts, alongside pooled direct `Promise` reactions/microtasks, `OP_TIMEOUT` timers, `ShadowRealm`
    isolation, and the `WebAssembly` JS API (full `importObject` linking with
    re-entrant JS callbacks, host-backed shared `Memory`/`Table`/`Global`,
    synthesized `funcref` wrappers, GC-reclaimed `externref` handles,
    multi-value returns, and catchable traps over `OP_MODULE_CALL` and
    `OP_WASM_CTL`).
  - **Standard library and explicit boundaries:** implements ES2025 standard
    ECMAScript built-ins (classes with public/private fields, private
    methods/accessors, `#x in obj`, and `static` blocks; `Proxy`/`Reflect` MOP;
    `Date` over `OP_CLOCK_NOW`; `Promise.{allSettled,any,withResolvers,try}`;
    `Object.groupBy`/`Map.groupBy`; ES2025 `Set` methods and `Iterator`
    helpers; `Error` `cause`/`isError` and `AggregateError`; global URI
    functions; `ResizableArrayBuffer`, `SharedArrayBuffer`, `Atomics`,
    `DataView`, all 12 TypedArrays including `Float16Array`, and ES2023
    immutable `TypedArray` methods; ES2025 `RegExp` including `RegExp.escape`,
    inline modifiers, and duplicate named groups linked against `wasm/regexp`
    and `wasm/unicode`), plus pure-Rust foundational ECMA-402 `Intl`
    (`en`/`en-US`/`und`, UTC and fixed `±HH:MM` offsets) and ES2026 `Temporal`
    (ISO-8601 calendar, UTC and fixed `±HH:MM` offsets). Unsupported non-UTC
    IANA time zones and non-ISO calendars fail explicitly with `RangeError`.
