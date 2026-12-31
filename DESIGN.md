# Architecture and design

`sho` separates the trusted native execution kernel (`shoken`) from the native
x86-64-v3 JavaScript engine (`sho-js`), modular WebAssembly browser and runtime
components (`shomado`, under `wasm/`), and end-user applications (`shojs` and
`websho`). The kernel knows nothing about JavaScript or browser protocols;
JavaScript runs natively inside the `shojs` or `websho` renderer process with
direct Cranelift JIT compilation while untrusted parsers, media codecs, and
WASI/WebAssembly modules run inside isolated WebAssembly domains.

## Product family and boundaries

Five deliverables share one native engine and one capability completion-ring ABI:

- **`shoken` (root crate `shoken`):** Reusable `>= x86-64-v3` WebAssembly
  Core 3.0 JIT/AOT engine and high-performance native async I/O microkernel
  (Linux 6.6+ `io_uring` today, Windows `IOCP + RIO` planned). Keeps
  hardware- and OS-coupled primitives (baseline T1 JIT, Cranelift AOT/T2, SMP
  fibers, native async I/O, `NativeRing` for direct Rust callers, capability
  enforcement) native rather than extracting them into guest WASM. Pure Rust
  (`libc` + `cranelift-codegen`/`cranelift-frontend`), default-deny on all
  capabilities.
- **`sho-js` (`sho-js/`, rlib):** Native pure-Rust ECMAScript 2025+/ES2026
  runtime and multi-tier JIT engine targeting `>= x86-64-v3` directly via
  `shoken`'s Cranelift backend (`clif_emit` Tier-1/Tier-2 + Rank-2 JS-semantic
  SSA IR `jit_ssa`), removing WASM linear-memory indirection and `wasm32`
  address-space overhead while preserving Node.js (`shojs`) and per-site OS
  process + `seccomp-bpf` (`websho`) security boundaries.
- **`shomado` (`wasm/`):** Collection of modular `.wasm` components
  (`shomado-unicode`, `shomado-regexp`, `shomado-wasi`, `shomado-dom`,
  `shomado-html`, `shomado-css`, `shomado-layout`, `shomado-font`,
  `shomado-image`, `shomado-raster`, and planned browser/stdlib modules such
  as `crypto`, `streams`, `fetch`, `storage`, and `webidl`). Decomposition
  follows efficiency and isolation: keep untrusted decoders (`image`, `font`,
  `raster`) and WASI/document subsystems in separate `.wasm` modules without
  splitting tight JS hot loops across linear memories unnecessarily. Modules
  default to zero-dependency pure Rust on `wasm32-unknown-unknown` (see
  [doc/wasm-modules.md](doc/wasm-modules.md) and
  [doc/document-engine.md](doc/document-engine.md)).
- **`shojs` (`shojs/`, binary `shojs`):** Near-term Node.js-compatible CLI
  runtime linking `shoken` (`NativeRing`), native `sho-js`, and AOT-embedded
  `shomado` modules (`unicode`, `regexp`, `wasi`). Grants Node-compatible host
  capabilities by default so real scripts and HTTP servers run as drop-in
  stand-ins for A/B testing against Node.js/V8, while exposing opt-in
  sandboxing flags (`--deny-*`, `--allow-*`, `--fuel`) backed by `shoken`'s
  default-deny `CapTable`.
- **`websho` (`websho/`, binary `websho`):** Default-deny headless web browser
  combining a privileged broker process, a `seccomp-bpf`-sandboxed per-site
  child renderer process (linking native `sho-js --features browser` and
  `shomado` document/layout modules), and a host `Compositor` running
  AOT-embedded `shomado-font`, `shomado-image`, and `shomado-raster` in
  isolated `shoken` WASM domains, exposing a one-shot CLI (including
  `--screenshot`) and an RFC 6455 WebSocket + Protocol Buffers v1 remote
  control server (`interfaces/websho/v1/browser.proto`).

## System overview

```text
              shojs / websho / downstream Rust embedders
                                  |
           Curated WasmKit facade (Engine, Module, Store,
                  Kernel, CompletionRing, NativeRing, shoken::aot)
                                  |
   +-------------------------------------------------------------+
   | OS process boundary (macro isolation: seccomp-bpf renderer) |
   |                                                             |
   |  +------------------------+  +---------------------------+  |
   |  | native sho-js (x64-v3) |  | shomado WASM components   |  |
   |  | T0 VM -> T1 clif_emit  |  | (micro isolation: SFI)    |  |
   |  | -> T2 JS-SSA (jit_ssa) |  | wasi | regexp | unicode   |  |
   |  |                        |  | dom | html | css | layout |  |
   |  |                        |  | font | image | raster     |  |
   |  +-----------+------------+  +-------------+-------------+  |
   |              |                             |                |
   |   NativeRing (in-process)     sho.ring_enter (guest ABI)    |
   |         Shared contracts: `sho-abi` (ring/broker/SHCP/DOM)  |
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
   brokers belong in separate Linux processes with `PR_SET_DUMPABLE(0)`, safe
   `rlimit` caps, `PR_SET_NO_NEW_PRIVS`, strict `seccomp-bpf`, opportunistic
   (or `--strict-sandbox` mandatory) `CLONE_NEWUSER | CLONE_NEWNET |
   CLONE_NEWNS | CLONE_NEWIPC` namespaces, and optional parent-delegated
   cgroup v2 caps (`shoken::sandbox`; see [doc/sandbox.md](doc/sandbox.md)).
2. **Micro boundary (in-process WASM domains).** Tightly coupled same-site
   components run as shared-nothing WebAssembly domains inside one OS process,
   containing memory corruption via Software Fault Isolation (SFI) and a
   fail-closed structural x86-64-v3 native-code verifier (`shoken::verify`)
   without paying per-component OS-process RSS and syscall costs.

Guests address channels exclusively through opaque, generation-checked
capability handles over `sho.ring_enter` backed by `ChannelTransport`
(`InProcess` rings or cross-process `OsProcess` sealed `memfd` SPSC rings +
`eventfd` doorbells integrated with worker `io_uring` `IORING_OP_POLL_ADD` and
`SCM_RIGHTS` fd handoff in `src/os_ipc.rs`), decoupling guest code from the
underlying transport. Verified PIC machine code can be shared zero-copy across
OS processes via kernel-sealed `SharedCodeMemfd` (`F_SEAL_WRITE | F_SEAL_SHRINK
| F_SEAL_GROW | F_SEAL_SEAL`, mapped `MAP_SHARED` `PROT_READ | PROT_EXEC`).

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
- **Unified `Module` backing, structural verifier, and cross-process code cache.**
  `Module` (`Arc<Module>`) wraps an opaque W^X `CodeArena` backed either by
  runtime-compiled machine code (`Engine::compile` for fast baseline T1 or
  `Engine::compile_optimized` for Cranelift `opt_level=speed` `x86-64-v3`
  `CallConv::Tail`) published into a strict single-mapping 2 MiB `WxArenaPool`
  slab (or a dedicated `mmap` / kernel-sealed `SharedCodeMemfd` `MAP_SHARED` RX
  mapping via `CodeCache::load_shared_memfd`), or by zero-cold-start static ELF
  `.text` emitted by `shoken::aot::emit_builtin` and loaded with
  `shoken::include_builtin!`. Every `shoken` WASM compilation path (T1
  baseline, Cranelift T2/OSR, cached PIC load, shared-memfd load, and
  build-time AOT) runs the fail-closed pure-Rust x86-64-v3 verifier
  (`src/verify/`) before publishing RX pages (decoding every reachable
  instruction, enforcing an x86-64-v3 opcode allowlist, validating
  CFG/jump-table/trap/stack-map boundaries, and checking T1 pinned-register and
  SFI memory-write invariants). `sho-js` also caches PIC-eligible Tier-2
  `jit_ssa` kernels under `CACHE_TIER_JS_SSA` with ASLR-neutral GOT
  relocations. Build-time AOT places PIC code in
  ELF `.text.shoken_builtin_<name>`, linker-relocated `func_ptrs` in
  `.data.rel.ro`, and pre-sorted exports, `TrapSite` tables (`SIGILL`/`SIGFPE`),
  `clif_deltas`, folded constants, and passive segment blobs in `.rodata`
  (`Cow::Borrowed` at instantiation, verified against `AOT_ABI_VERSION`).
  `shoken::cache::CodeCache` defines a fail-open binary codec and composite key
  for persisting Cranelift artifacts across runs without adding crypto crates
  to `shoken`. Cranelift currently lowers scalar Core WebAssembly instructions
  (integer/float arithmetic, linear memory 0, structured control flow, direct/
  indirect calls); modules using SIMD, WasmGC, exception handling, reference/
  table ops, or memory64 fall back explicitly to the baseline T1 backend.
  Cranelift modules devirtualize immutable local `funcref` tables, inline
  pure-leaf local callees, mark indirect-call miss/trap paths cold, meter fuel
  on loop backedges and non-leaf prologues via a `PreserveAll` refill stub (or
  use hybrid epoch preemption on non-leaf functions when running with unlimited
  fuel), and interoperate seamlessly with T1 via tiny adapter thunks plus
  zero-thunk `clif_delta` / `clif_entry_ptr` fast paths.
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

## Linux 6.6+ `io_uring` proactor, SMP scheduler, and `sho.ring_enter`

Each `Kernel` runs `N` worker threads (one per CPU core via
`Kernel::with_host_cpus()`). Each worker owns a local runqueue and a dedicated
single-issuer Linux 6.6+ `io_uring` (`IORING_SETUP_SINGLE_ISSUER |
IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG |
IORING_SETUP_NO_SQARRAY`, registered via `IORING_REGISTER_RING_FDS` so
`io_uring_enter` uses `IORING_ENTER_REGISTERED_RING`) built over RAII
`MmapRegion`s and `libc::syscall`:

- **Lockless wakeups, kernel timers, and O(1) proactor dispatch.** Idle
  workers steal from sibling queues before sleeping in
  `io_uring_enter(GETEVENTS)`. Producers wake sleeping workers locklessly via
  `IORING_OP_MSG_RING` over `Arc<OwnedFd>` handles (eliminating fd-reuse
  races), and guest timers arm `IORING_OP_TIMEOUT` on sleeping workers. Each
  worker tracks in-flight `io_uring` operations in a local O(1) generational
  `IoSlab` (encoding slot and generation into `user_data`), drains up to 32
  completed I/O items per `ring_enter` without heap allocation, maintains O(1)
  pending-op counters for `try_solo_wait_current_worker_io`, and skips
  redundant wakeup locks when completing I/O for the currently executing
  domain.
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
  `OP_DNS_RESOLVE`, `OP_PROC_*`).** Native Linux 6.6+ filesystem (`OPENAT2`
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

Workspace layout avoids hyper-splitting while isolating guest components and
sharing wire contracts from a single source of truth:

- **`wasm/abi` (`sho-abi`, `#![no_std]`):** Zero-dependency shared ABI crate
  owning `sho.ring_enter` opcodes/status/flags/layouts (`ring`), host service
  broker opcodes (`broker`), Component Model `SHCP` v3 wire tags (`shcp`),
  framed `eval_ipc` session protocol & canonical guest export hook names
  (`session`), and DOM ABI enums (`dom`).
- **`wasm/guest` (`sho-guest`, `#![no_std] + alloc`):** Zero-dependency shared
  guest support crate for `shomado` `.wasm` components providing
  `sho.ring_enter` client/stashing helpers, staging buffer ABI codecs, and DOM
  peer helpers.
- **`wasm/gfx` (`sho-gfx`):** Zero-dependency contracts of the visual pipeline:
  display list, glyph and outline words, colors, `calc()`, transforms, and the
  DEFLATE decoder shared by font and image decoding.
- **`wasm/http` (`sho-http`, `#![no_std] + alloc`):** Zero-dependency HTTP/1.1
  parser and serializer shared by `wasm/wasi` and `wasm/js`.
- **`shoken` (root library crate):** Curated top-level WasmKit embedding facade
  (`Engine`, `Module`, `Store`, `Kernel`, `CompletionRing`), `shoken::abi`
  (re-exporting `sho_abi::{ring,session}`), `shoken::aot`, `cache`, `component`
  (Component Model decoder, validator, and `SHCP` v3 plan encoder), `types`,
  and `wit` (WIT parser, resolver, and conformance checker). Internal tiering
  and instantiation share `TierManager` and `ModuleLinkView`; guest ring
  dispatch uses declarative `GUEST_OP_SPECS` with `OpCtx`/`OpOutcome` and
  modular `kernel/dynamic/*`. Low-level engine, validator (`pub(crate) mod
  validate`), and kernel modules stay crate-private (`binary` is
  `#[doc(hidden)]` for the AST fuzz oracle).
- **`shojs` (`shojs/`, binary `shojs`):** Node-compatible CLI linking `shoken`
  (`NativeRing`), native `sho-js`, and pure-Rust crypto/TLS/zlib crates (zero
  C/`*-sys`).
  - Compiles `wasm/{unicode,regexp,wasi}` into Cranelift AOT ELF sections at
    build time and embeds 14 lazy Node/Web JS runtime bundles directly in
    native `sho-js`.
  - Executes JS directly on native 64-bit x86-64-v3 via `sho-js` (with
    `WebAssembly.*` APIs routed directly to `shoken::Engine` / `Store`) and
    dispatches all FS/NET/DNS/PROC/IPC/clock operations through
    `shoken::NativeRing` honoring `CapTable` policies without WASM linear
    memory staging.
  - Parses CLI execution modes upfront into a typed `RunMode` enum (`main.rs`)
    and splits execution into `runner/{mod,workers,wasi,esm_repl,
    test_runner}.rs`, `sandbox.rs`, `code_cache.rs` (HMAC-SHA256 disk cache),
    `tls_provider.rs`, and inline `service/` (`HostServiceBroker` over
    `OP_IPC_CALL`).
  - Reports a Node 22.12.0 compatibility target for synchronous
    `require(esm)` interop and identifies itself in `process.versions.shojs`.
    The version selects package compatibility paths. It does not guarantee
    complete coverage of Node APIs or support for native addons.
  - Supports CommonJS compilation hooks, module subclasses and lazy
    stack formatting. Call sites describe active module transitions.
    Coordinates refer to the first non-whitespace character of the module.
    Individual call sites and their instruction positions remain unavailable.
    Async hooks observe explicit `AsyncResource` lifecycles. The `v8` module
    exposes the configured runtime memory budget as `heap_size_limit`.
    The `http2` module supplies header, method and status constants only.
  - Resolves package maps with runtime-local conditions. The fallible
    `try_resolve_module` hook propagates Node errors during linking and
    rejects dynamic imports. Other hosts can use `on_resolve_module`.
    Each CommonJS `require` checks remembered paths against `require.cache`.
    Explicit resolution rechecks the file. ES imports reuse a resolved path
    only while its module record exists.
  - Auto-detects Component Model, Core WASI 0.1, plain Core `.wasm`, CJS, ESM
    (including Node 23+ automatic top-level ESM syntax detection for `.js`/
    `.ts`), and erasable TypeScript (`.ts`/`.mts`/`.cts`, opt-out via
    `--no-strip-types`); supports `-c`/`--check` parse-only validation,
    `--test` isolated domain-per-file test execution on a shared SMP `Kernel`
    with per-domain stdio pipe capture, synchronous `require(esm)`,
    `import.meta.resolve`, HTTP/HTTPS keep-alive pooling and `upgrade`,
    RFC 6455 `WebSocket`,
    `node:dgram` IPv4/IPv6 UDP (unicast, connected, broadcast, multicast),
    `node:async_hooks` (`AsyncLocalStorage`/`AsyncResource` backed by a
    first-class per-`Runtime` `AsyncContext` register),
    `node:diagnostics_channel`, `node:tty` (brokered `isatty`/`TIOCGWINSZ`/
    raw-mode termios with restore-on-exit), `node:readline`/`readline/promises`,
    `child_process.fork()` over kernel `AF_UNIX` `socketpair` IPC, `fs` links/
    utimes/chmod, `DOMException`, `Blob`/`File`/`FormData`,
    `CompressionStream`/`DecompressionStream`, global
    `MessageChannel`/`MessagePort`, `node:worker_threads`, WASI 0.2/0.3 HTTP
    serving (`--serve`), WIT validation (`--wit`), and an interactive REPL.
- **`websho` (`websho/`, binary `websho`):** Sandboxed pure-Rust headless
  browser combining a privileged host broker + WASM compositor with a
  two-tier confined per-site child renderer process (`websho/src/renderer.rs`)
  running native `sho-js --features browser` alongside AOT-compiled `shomado`
  document and visual modules (`unicode`, `regexp`, `dom`, `html`, `css`,
  `font`, `image`, `layout`, `raster`).
  - Spawns each untrusted site renderer as a dedicated `execve` child process
    with `env_clear()`, `close_range(4..)`, sealed `memfd` SPSC IPC rings
    (`OsProcessChannel`) transferred via `SCM_RIGHTS` over `fd 3`,
    broker-owned read-only `SharedCodeMemfd` code sharing (`BrokerCodeCache` —
    untrusted renderers never write to executable cache), `PR_SET_DUMPABLE(0)`,
    safe `setrlimit` caps, opportunistic (or `--strict-sandbox` mandatory)
    `user`/`net`/`mount`/`ipc` namespaces, optional parent-delegated cgroup v2
    (`WEBSHO_CGROUP_DIR`), `PR_SET_NO_NEW_PRIVS`, and a strict allowlist Linux
    `seccomp-bpf` filter (blocking filesystem, network, process-spawn, and
    broad `fcntl`, permitting only read-only `fcntl(F_GET_SEALS)`). All guest
    network (`SVC_BROWSER_FETCH`), cookie (`SVC_BROWSER_COOKIE`), origin
    storage (`SVC_BROWSER_STORAGE`), console (`SVC_BROWSER_CONSOLE`),
    navigation (`SVC_BROWSER_NAVIGATE`), bundled font (`SVC_BROWSER_FONT`),
    isolated image decode (`SVC_BROWSER_IMAGE`), and display-list paint handoff
    (`SVC_BROWSER_PAINT`) operations flow through `BrowserServiceBroker`.
  - Separates pixel-handling from the renderer via a host `Compositor`
    (`compositor.rs`): each untrusted image decodes in a fresh disposable
    `shomado_image` `Store` and uploads into a lazy per-page
    `shomado_font`+`shomado_raster` `Store`, returning only `(handle, width,
    height)` metadata to `shomado_layout`. Bundled SIL-OFL Liberation TTFs
    load in identical order on both sides for 1:1 font handle alignment, and
    runs that do not query layout geometry or screenshots never instantiate
    the rasterizer or load fonts.
  - Implements pure-Rust HTTP/1.1 + HTTPS fetch over `sho-http`, `rustls`
    (sharing `shojs/src/tls_provider.rs` + `webpki-roots`), and `flate2`,
    an RFC 6265 in-memory cookie jar (`HttpOnly`, `Secure`, `Path`, `Domain`,
    `Max-Age`), origin-partitioned `localStorage`, `data:`/`about:blank`, and
    opt-in `file://` (`--allow-file`).
  - Exposes a one-shot CLI (`--dump-dom`, `--eval`, `--query`, `--wait-idle`,
    `--screenshot`, `--full-page`, `--scale`, `--omit-background`,
    `--console`, `--fuel`, `--timeout-ms`) and a pure-Rust RFC 6455 WebSocket
    + Protobuf v1 (`interfaces/websho/v1/browser.proto`, pure-Rust `prost`
    runtime without `protoc`) remote control server (`--listen <addr>`) with
    live `ConsoleEvent` streaming and `Screenshot` capture.
- **`wasm/wasi`:** Standalone `wasm32-unknown-unknown` WASI 0.1 (46 calls),
  WASI 0.2, and WASI 0.3 Component Model runtime layered over `sho.ring_enter`
  and `OP_WASM_CTL`.
  - Pre-resolves all WASI 0.2/0.3 host imports once at lower time into typed
    `WasiHostOp` (`host_abi.rs`, `CanonArgs`/`ResultWriter`), shares ring
    clock/FS/socket/HTTP primitives across 0.1/0.2/0.3 in `ops/*`, dispatches
    via generic `LowerCanon` (`component.rs`), drives async tasks with an
    explicit 6-state `TaskPhase` machine across modular `async_abi/*`
    (including non-blocking WASI 0.3 outbound HTTP via `AsyncHttpClientOp`
    over `NET_{SEND,RECV}_NONBLOCK`, `OP_IO_POLL`, and `OP_TIMEOUT`), unifies
    host stream I/O in `stream_io.rs`, and separates runtime entry points
    (`rt_ctx.rs`, `trampoline.rs`, `scheduler.rs`, `serve.rs`).
  - **Known gap:** WASI 0.3 host streams currently buffer bounded chunks
    eagerly rather than streaming zero-copy directly from `io_uring`.
- **`wasm/unicode`:** Standalone `wasm32-unknown-unknown` zero-dependency
  Unicode 17.0.0 property and simple case-folding component (`u_*` scalar
  exports). Generated tables (`tables.rs`) are pinned by
  `wasm/unicode/ucd-manifest.json` and verified/regenerated by
  `tools/gen_unicode_tables.py`.
- **`wasm/regexp`:** Standalone `wasm32-unknown-unknown` ES2025 RegExp
  bytecode compiler and explicit-stack VM (`rx_*` scalar exports, `GenArena<T>`
  handles, linked against `wasm/unicode`).
- **`wasm/dom`, `wasm/html`, `wasm/css`:** Standalone document-engine
  components linked inside one `Store` (see
  [doc/document-engine.md](doc/document-engine.md)).
- **`wasm/layout`, `wasm/font`, `wasm/image`, `wasm/raster`:** Standalone
  visual-pipeline components turning a styled DOM into geometry and pixels
  (see [doc/visual-pipeline.md](doc/visual-pipeline.md)). `raster` depends on
  layout only through the serialized display list, and `image` imports nothing
  so each untrusted file can decode in a disposable store.
- **`sho-js` (`sho-js/`, native `rlib`):** Native `>= x86-64-v3` pure-Rust
  JS engine compiling directly to W^X Cranelift machine code without a WASM
  guest wrapper:
  - **Value model, allocator, and GC (`gc/`, `runtime/gc_driver.rs`):** 64-bit
    NaN-boxed `JsValue` ABI (`f64`, `Int50`, WTF-16 strings, `BigInt`), dense
    typed GC arenas, hashed hidden-class shapes with dictionary-mode fallback,
    dense unboxed `i32`/`f64` arrays, unboxed inline `TypedArrayData` headers
    with cached `(data_ptr, live_len)` synced on buffer detach/resize,
    O(1) interned canonical array-index caching, small-object slab allocator
    with 2 MiB compiler scratch bump arena, fallible `ArrayBuffer`/
    `WebAssembly.Memory` allocation bounded by `--max-memory-mb` (`shojs`
    default 1 GiB), RAII `ShadowScope` / `GcInhibitGuard` rooting, and a
    two-generation Young/Old tracing GC with compiled inline write barriers,
    remembered sets, Cranelift `user_stack_maps` native frame walking for
    Tier-2 JS-SSA frames (`trace_ssa_stack_maps`), and ephemeron
    `WeakMap`/`WeakSet`, `WeakRef`, and `FinalizationRegistry`.
  - **Host extension interface (`ext.rs`, `host.rs`) and opt-in Node host
    (`node/`):** Core JS runtime and compiler hold zero `crate::node`
    references, communicating with optional host layers strictly through
    `HostRuntimeHooks`, `JsHost` (`NativeRing` / broker IPC), opaque
    `HostState` (traced via GC hooks), `HostClassId` objects, and the
    per-`Runtime` `AsyncContext` register (`AsyncContextSnapshot`, propagated
    across Promises, microtasks, timers, and host async continuations); Node
    globals, declarative `node/manifest.rs` bundles, and `node/*` modules
    remain inactive for pure ECMA-262 embedders.
  - **Parser, Tier-0 VM, direct Cranelift Tier-1/Tier-2 (`clif_emit`), and
    Rank-2 JS-semantic SSA IR (`jit_ssa`):**
    - Streaming on-demand lexer feeding an iterative Pratt/statement parser
      (`parser/{mod,stmt,expr,validate}.rs`, `MAX_PARSE_DEPTH = 128`
      true-nesting guard) with ESM top-level `await`; single-parser
      `PreParser` lazy compilation (32 KiB / 48-token default); selective
      Tier-0 stack bytecode VM (`vm/`) for cold scripts, direct `eval`, and
      lazy functions collecting `FunctionFeedback` (`feedback.rs`) before
      automatic hotness promotion.
    - **Tier-1 / baseline Tier-2 (`compiler/`, `clif_ir.rs`, `clif_emit.rs`):**
      Compiles JS AST -> typed expression IR (`ir.rs`) -> `ClifModule` ->
      direct x86-64-v3 `CallConv::SystemV` W^X machine code via Cranelift
      (`opt_level=none` for instant Tier-1, `opt_level=speed` with ASLR-safe
      PC-relative GOT relocations and disk `CodeCache` for Tier-2, falling back
      to `none` above 32,768 ops), with safe `var`/loop unboxing, inline
      `TypedArray`/`Math.*`/class-field fast paths, monomorphic and 4-way
      polymorphic property ICs (`ic_poly.rs`), and `func_table` routing for
      SSA-promoted sibling callees.
    - **Rank-2 optimizing JS-semantic SSA IR (`jit_ssa/{ir,ast_scan,build,opt,
      lower,deopt}.rs`):** Background Tier-2 compiles hot SSA-eligible
      functions (including delazified functions from >32 KiB libraries) into a
      typed CFG SSA IR with speculative monomorphic cross-script inlining
      (guarded by `GuardGlobalCallee` over `global_obj`, `proto_epoch`,
      `slots_len`, and `table_slot`), parameter/`var`/`let`/asm.js unboxing
      (wrapping `(a ± b) | 0`, `Math.imul`, `Int32 -> Float64` one-time
      overflow re-specialization), forward type propagation & constant folding,
      inner-to-outer JS-alias-aware LICM, counted-loop TypedArray/Array BCE
      (including nested `base + iv` preheader `GuardLoopBound` hoisting and
      register-only `LoopTickCheckIv` cooperative polling), and direct
      Cranelift lowering using disjoint `AliasRegion`s (`rt_vmctx`,
      `obj_header`, `ta_header`, `ta_data`, `arr_header`, `arr_data`, per-slot
      `obj_prop`). Fast-ABI SSA frames eliminate `ShadowStack` traffic
      entirely by marking live `JsValue` registers with
      `declare_value_needs_stack_map` and linking a 6-instruction
      `ssa_rt_trampoline` to `Runtime::ssa_exit_frame` for precise GC root
      walking. Cold deopt side-exits execute zero-overhead pure-prefix entry
      restarts (`js_rt_ssa_deopt_entry`) or exact post-effect mid-function
      general-JS SSA continuations (`js_rt_ssa_deopt_mid`, never duplicating
      side effects) while reverting `func_table` to baseline.
  - **Standard library and explicit boundaries:** Declarative domain builtin
    tables and modular realm installers (`builtins/*`), ES2025 built-ins plus
    foundational ECMA-402 `Intl` (`en`/`en-US`/`und`, UTC and fixed `±HH:MM`
    offsets) and ES2026 `Temporal` (ISO-8601 calendar, UTC and fixed `±HH:MM`
    offsets). Unsupported non-UTC IANA time zones and non-ISO calendars fail
    explicitly with `RangeError`.
