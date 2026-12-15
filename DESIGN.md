# Architecture and design

`sho` separates the trusted native execution kernel (`sho` library crate) from
CLI/application shells (`sho-cli`, future browser wrappers) and untrusted or
first-party WebAssembly workloads (`wasm/`). The kernel knows nothing about
HTML, DOM, CSS, or JavaScript; those live as isolated WebAssembly components
under `wasm/`.

## System overview

```text
      sho-cli / downstream embedders / future WebDriver controller
                                 |
          Curated WasmKit facade (Engine, Module, Kernel,
                    CompletionRing, sho::aot)
                                 |
   +-------------------------------------------------------------+
   | OS process boundary (macro isolation: per-site / broker)    |
   |                                                             |
   |  +-------------------------------------------------------+  |
   |  | WASM userspace components (micro isolation: SFI)      |  |
   |  |   sho_js.wasm | future: html/dom/css/decoders/workers |  |
   |  +-------------------------------------------------------+  |
   |                             |                               |
   |        Sole persistent guest ABI: `sho.ring_enter`          |
   |          (OP_LOG, OP_IPC_SEND/RECV, OP_TIMEOUT/CANCEL)      |
   |                             |                               |
   |  +-------------------------------------------------------+  |
   |  | sho kernel (pure-Rust x86-64-v3 Linux 6.1+)           |  |
   |  |   Core 3.0 decoder & validator -> 100% PIC x86-64-v3  |  |
   |  |   Dynamic W^X JIT | Static ELF `.text`/`.rodata` AOT  |  |
   |  |   8 GiB guard-page memory | signal traps              |  |
   |  |   Per-core SMP workers | fibers | Linux `io_uring`    |  |
   |  +-------------------------------------------------------+  |
   +-------------------------------------------------------------+
```

## Two-tier isolation model

Modern browsers require two distinct security boundaries because neither
suffices alone:

1. **Macro boundary (OS processes).** Mutually untrusted sites (`scheme +
   eTLD+1`) and privileged brokers (network, storage, controller) belong in
   separate Linux processes with `seccomp` and namespaces. Hardware MMU
   separation removes cross-origin data from the virtual address space,
   structurally mitigating speculative-execution leaks (Spectre). Mutable
   shared state across OS processes is zero by design; processes exchange
   explicit IPC messages, single-writer buffers, and read-only compiled
   code mappings.
2. **Micro boundary (in-process WASM domains).** Tightly coupled same-site
   components (JS engine, DOM, HTML/CSS, decoders, Web Workers, guest WASM)
   run as shared-nothing WebAssembly domains inside one OS process. WASM
   Software Fault Isolation (SFI) contains memory-corruption bugs without
   paying OS-process RSS and syscall costs per component.

Both tiers share one uniform capability-checked `Channel` abstraction exposed
to guests through `sho.ring_enter`. A guest module only holds opaque,
generation-checked capability handles and cannot tell whether its peer runs in
a sibling fiber or another OS process. The initial release implements the
in-process transport; future cross-process transports (`socketpair` / `memfd`)
plug behind the same channel abstraction without changing guest code.

## Native 100% PIC x86-64-v3 engine and compiled-in AOT

`sho` executes WebAssembly directly via a single-pass pure-Rust x86-64-v3
baseline emitter with no interpreter:

- **Decoder and validator.** Bounded binary reader targeting the pinned
  WebAssembly Core 3.0 wire grammar and section order (`Custom`, `Type`,
  `Import`, `Function`, `Table`, `Memory`, `Tag`, `Global`, `Export`, `Start`,
  `Element`, `DataCount`, `Code`, `Data`). Validation enforces operand/control
  stack types, stack-polymorphic unreachable code (including `br_table`
  bottom-type meeting), Core 3.0 constant-expression global rules, alignment
  limits, and index bounds before code emission. Unimplemented Core 3.0
  proposals fail fast at decode/validate time.
- **100% PIC codegen via `VmCtx.helpers`.** All internal branches, calls, and
  `br_table` jumps are RIP-relative, and every runtime helper call dispatches
  through a `#[repr(C)] static RUNTIME_HELPERS` table pointed to by
  `VmCtx.helpers`. Emitted machine code contains zero absolute addresses and
  runs verbatim from either dynamic JIT arenas or static ELF `.text`.
- **Pinned registers.** Compiled WASM functions reserve three SysV
  callee-saved registers across calls:
  - `rbx`: pointer to the domain's `VmCtx`.
  - `r12`: base address of linear memory 0.
  - `r13`: remaining fuel in the current preemption slice.
- **Fixed-frame stack layout.** Each validated function precomputes its
  maximum operand stack depth and allocates one 16-byte-aligned stack frame
  in its prologue (`rbp`-relative slots for locals followed by operand stack
  slots). `rsp` stays constant throughout the body, preserving SysV alignment
  for every call and enabling O(1)-stack tail calls (`return_call`,
  `return_call_indirect`).
- **Unified `Module` backing (dynamic JIT + static AOT).** `Module`
  (`Arc<Module>`) supports both runtime-compiled W^X `CodeArena::Mmap`
  modules (`Engine::compile`) and zero-cold-start compiled-in
  `CodeArena::Static` modules emitted by `sho::aot::emit_builtin` and loaded
  with `sho::include_builtin!`. Build-time AOT places PIC machine code in ELF
  `.text.sho_builtin_<name>`, linker-relocated `func_ptrs` in
  `.data.rel.ro`, and pre-sorted exports, constant-folded globals/offsets, and
  passive segment blobs in `.rodata` (`Cow::Borrowed` at instantiation,
  checked at load time by `AOT_ABI_VERSION`).
- **RAII memory and zero-allocation host ABI.** All `mmap`, `mprotect`, and
  `munmap` syscalls are centralized behind an RAII `MmapRegion` with a
  compile-time W^X `Prot` enum (no `RWX` variant) under
  `#![deny(unsafe_op_in_unsafe_fn)]`. Host import callbacks (`HostCallback`)
  write return values into pre-sized stack slices (`&mut [Val]`) through a
  disjoint-borrow `HostCaller`, and direct callers can use
  `Instance::call_into` / `Instance::call_func_idx_into`.

## Guard-page linear memory and traps

Each 32-bit linear memory reserves an 8 GiB + 64 KiB `PROT_NONE` virtual
address slab via `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)`. Only
active 64 KiB WebAssembly pages are enabled with `mprotect(PROT_READ |
PROT_WRITE)`.

Because any `u32` guest index plus `u32` `memarg` offset fits below 8 GiB,
loads and stores to memory 0 compile to a single zero-extended offset add and
indexed memory access off `r12` with no bounds-check branch. `memory.grow`
commits additional pages in place via `mprotect`, so the base pointer never
moves.

Out-of-bounds memory accesses and fiber stack-guard hits raise `SIGSEGV`. A
process-wide `sigaction` handler inspects the faulting `rip`, fault address,
and thread-local `TrapFrame`:

- Every compiled function prologue checks `rsp` against `VmCtx.stack_limit`
  (the `PROT_NONE` stack guard end plus 64 KiB of native host headroom) before
  adjusting `rsp`, trapping `CallStackExhausted` in JIT code so Rust helpers
  and host imports never overflow into the guard slab. Direct `Instance::call`
  invocations also run on an owned `FiberStack`.
- `SIGSEGV` recovery applies strictly when `rip` is inside the active
  `CodeArena` (`[base, base + code_len)`) and `si_addr` lies inside either one
  of the instance's registered linear-memory slabs or its fiber stack guard.
  Per-thread alternate signal stacks save and restore any prior `sigaltstack`,
  and thread-local recovery frames use RAII `TrapFrameGuard`. Unrelated faults
  chain to the previously installed `sigaction` (unblocking `SIGSEGV` before
  re-raising default dispositions).
- Valid guest faults capture live `r13` fuel, record the `Trap` kind, and
  redirect `ucontext` directly to the recovery trampoline, unwinding cleanly
  to Rust.

## Linux 6.1+ `io_uring` proactor, SMP scheduler, and `sho.ring_enter`

Each `Kernel` spawns `N` worker threads (one per CPU core by default). Every
worker owns a local runqueue and a dedicated Linux 6.1+ `io_uring`
(`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`) backed by RAII
`MmapRegion`s and pure `libc::syscall` calls:

- **Lockless wakeups and kernel timers.** Idle workers steal runnable domains
  from sibling queues before parking in `io_uring_enter(GETEVENTS)`. Producers
  wake sleeping workers locklessly via `IORING_OP_MSG_RING` over `Arc<OwnedFd>`
  handles (eliminating fd-reuse races), and guest timeouts arm Linux
  `IORING_OP_TIMEOUT` entries on sleeping workers.
- **Preemptive fibers and exact fuel.** Every domain runs its `start` function
  (if any) and entry export on an `mmap`'d x86-64 fiber stack. Function
  prologues and loop back-edges decrement `r13` (1 unit per check, slice-size
  invariant); bulk memory/table operations and ring transfers charge fuel
  proportionally and yield in chunks. All trap exits reconcile live `r13` fuel
  back into `VmCtx`.
- **Host `CompletionRing`.** Embedders can multiplex `Sqe::SendChannel`,
  `Sqe::RecvChannel`, `Sqe::JoinDomain`, `Sqe::Timeout`, and `Sqe::Cancel`
  with owned buffers (`Vec<u8>`) on a single `io_uring`-backed
  `CompletionRing`. `CompletionRing::as_raw_fd()` / `as_fd()` exposes the real
  Linux `io_uring` fd for `poll`/`epoll`/GUI event-loop integration, alongside
  thin sync helpers (`send_blocking`, `recv_blocking`, `join`, `join_timeout`).
- **Sole persistent guest ABI (`sho.ring_enter`).** Guests interact with the
  kernel through one import:
  `sho.ring_enter(sq_ptr, sq_len, cq_ptr, cq_cap, min_complete) -> i32`,
  passing 32-byte `GuestSqe`s and reaping 16-byte `GuestCqe`s (`OP_LOG`,
  `OP_IPC_SEND`, `OP_IPC_RECV`, `OP_TIMEOUT`, `OP_CANCEL`). Unfinished SQEs
  remain armed persistently across calls with kernel-owned transfer buffers
  (never handing guest linear-memory pointers directly to Linux `io_uring`).
  `OP_IPC_RECV` preserves Zircon-style atomic short-buffer semantics (leaving
  oversized messages queued, returning `RING_EBUFFER_TOO_SMALL` `-5` with
  exact required length in `GuestCqe.aux`).
- **Cancellation and isolation on fault.** Domains can be cancelled via
  `DomainHandle::cancel()`, and dropping a `Kernel` cancels and wakes all
  runnable and parked domains (`Trap::Cancelled`). On completion, trap, or
  cancellation, the kernel clears all pending ring SQEs and waiters, closes
  owned capabilities, and drops linear memory and fiber stacks cleanly.

## Capabilities and workspace layout

Domains start with zero ambient authority. Capabilities are granted via a
per-domain `CapTable` with O(1) free-list slot reuse, rights bits (`SEND`,
`RECV`, `LOG`), and non-aliasing 15-bit generation counters (retiring
exhausted slots permanently and rejecting handles with bit 31 set). `OP_LOG`
enforces configurable per-message byte, per-domain total byte, and per-domain
entry-count quotas (`RING_ELIMIT` `-4`) alongside proportional fuel.

Repository layout keeps the native WasmKit engine cohesive without
hyper-splitting:

- Root library crate `sho`: curated top-level WasmKit embedding facade
  (`Engine`, `Module`, `Imports`, `Instance`, `Kernel`, `CompletionRing`,
  `Sqe`, `Cqe`, `DomainSpec`, `DomainHandle`, `CapTable`, `ChannelEndpoint`,
  `Val`, `RawVal`, `Trap`, `GuestSqe`, `GuestCqe`, `aot`, plus `binary` and
  `validate`), with low-level internals (`x64`, `fiber`, `memory`, `trap`,
  `uring`, `compile`, `runtime`, `ipc`, `kernel`) encapsulated as `pub(crate)`.
- `sho-cli`: thin Node-compatible CLI binary (`sho [OPTIONS] [ENTRY] [ARGS]...`)
  depending on `sho` in both `[dependencies]` and `[build-dependencies]`,
  compiling `wasm/js` directly into ELF `.text`/`.rodata` at build time, with
  `--no-builtins` / `--no-builtin <NAME>` / `--builtin <NAME=PATH>` controls,
  raw `.wasm` auto-detection, stdin execution, and a persistent TTY REPL.
- `wasm/js`: first guest component (`sho_js.wasm`), a pure-Rust JavaScript
  interpreter talking exclusively over `sho.ring_enter`. Future browser
  services (`wasm/html`, `wasm/dom`, `wasm/css`, `wasm/net`) sit alongside it.
