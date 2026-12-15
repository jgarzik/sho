# Architecture and design

`sho` separates the trusted native execution kernel from browser services
and untrusted web workloads. The kernel knows nothing about HTML, DOM, CSS,
or JavaScript; those live as isolated WebAssembly components under `wasm/`.

## System overview

```text
           CLI / automation / future WebDriver controller
                                |
  +-------------------------------------------------------------+
  | OS process boundary (macro isolation: per-site / broker)    |
  |                                                             |
  |  +-------------------------------------------------------+  |
  |  | WASM userspace components (micro isolation: SFI)      |  |
  |  |   sho_js.wasm | future: html/dom/css/decoders/workers |  |
  |  +-------------------------------------------------------+  |
  |                             |                               |
  |           Capability-checked Channel IPC ABI                |
  |                             |                               |
  |  +-------------------------------------------------------+  |
  |  | sho kernel (pure-Rust x86-64-v3 Linux)                |  |
  |  |   Core 3.0 decoder & validator -> x86-64-v3 JIT       |  |
  |  |   8 GiB guard-page memory | W^X code | signal traps   |  |
  |  |   Per-core SMP workers | preemptive x86-64 fibers     |  |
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

Both tiers share one uniform capability-checked `Channel` ABI (`ipc_send`,
`ipc_recv`). A guest module only holds opaque, generation-checked capability
handles and cannot tell whether its peer runs in a sibling fiber or another
OS process. The initial release implements the in-process transport; the
cross-process transport (`socketpair` / `memfd`) plugs behind the same
channel abstraction without changing guest code.

## Native x86-64-v3 JIT engine

`sho` executes WebAssembly directly via a single-pass pure-Rust x86-64-v3
baseline emitter with no interpreter:

- **Decoder and validator.** Bounded binary reader targeting the pinned
  WebAssembly Core 3.0 (December 2026) wire grammar and section order
  (`Custom`, `Type`, `Import`, `Function`, `Table`, `Memory`, `Tag`,
  `Global`, `Export`, `Start`, `Element`, `DataCount`, `Code`, `Data`).
  Validation enforces operand/control stack types, stack-polymorphic
  unreachable code, alignment limits, and index bounds before code emission.
  Unimplemented Core 3.0 proposals fail fast at decode/validate time.
- **Pinned registers.** Compiled WASM functions reserve three SysV
  callee-saved registers across calls:
  - `rbx`: pointer to the domain's `VmCtx`.
  - `r12`: base address of linear memory 0.
  - `r13`: remaining fuel in the current preemption slice.
- **Fixed-frame stack layout.** Each validated function precomputes its
  maximum operand stack depth and allocates one 16-byte-aligned stack frame
  in its prologue (`rbp`-relative slots for locals followed by operand
  stack slots). `rsp` stays constant throughout the body, preserving SysV
  alignment for every call and making multi-value branches and O(1)-stack
  tail calls (`return_call`, `return_call_indirect`) straightforward.
- **W^X code publication and RAII memory.** All `mmap`, `mprotect`, and
  `munmap` syscalls are centralized behind an RAII `MmapRegion` with a
  compile-time W^X `Prot` enum (no `RWX` variant) under
  `#![deny(unsafe_op_in_unsafe_fn)]`. Machine code is assembled into a safe
  `Vec<u8>`, copied into an anonymous `PROT_READ | PROT_WRITE` mapping, and
  switched to `PROT_READ | PROT_EXEC` before execution. `CompiledModule`
  (`Arc<CompiledModule>`) is immutable, precomputes its function-pointer
  table and O(1) export index once, and is shared safely across domains and
  CPU cores.
- **Zero-allocation host ABI.** Host import callbacks (`HostCallback`) write
  typed return values into pre-sized stack slices (`&mut [Val]`) through a
  disjoint-borrow `HostCaller`, avoiding per-call `Vec` allocations and
  cross-core `Arc` contention. Direct callers can likewise use
  `Instance::call_into` / `Instance::call_func_idx_into` for zero-allocation
  invocation.

## Guard-page linear memory and traps

Each 32-bit linear memory reserves an 8 GiB + 64 KiB `PROT_NONE` virtual
address slab via `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)`. Only
active 64 KiB WebAssembly pages are enabled with `mprotect(PROT_READ |
PROT_WRITE)`.

Because any `u32` guest index plus `u32` `memarg` offset fits below 8 GiB,
loads and stores to memory 0 compile to a single zero-extended offset add
and indexed memory access off `r12` with no bounds-check branch. `memory.grow`
commits additional pages in place via `mprotect`, so the base pointer never
moves.

Out-of-bounds memory accesses and fiber stack-guard hits raise `SIGSEGV`. A
process-wide `sigaction` handler inspects the faulting `rip`, fault address,
and thread-local `TrapFrame`:

- Every compiled function prologue checks `rsp` against `VmCtx.stack_limit`
  (the `PROT_NONE` stack guard end plus 64 KiB of native host headroom) before
  adjusting `rsp`, trapping `CallStackExhausted` in JIT code so Rust helpers
  and host imports never overflow into the guard slab and giant frames cannot
  skip past the guard. Direct `Instance::call` invocations also run on an
  owned `FiberStack`.
- `SIGSEGV` recovery applies strictly when `rip` is inside the active JIT
  `CodeArena` (`[base, base + code_len)`) and `si_addr` lies inside either
  one of the instance's registered linear-memory slabs or its fiber stack
  guard. Per-thread alternate signal stacks save and restore any prior
  `sigaltstack`, and thread-local recovery frames use RAII `TrapFrameGuard`.
  Unrelated faults chain to the previously installed `sigaction` (unblocking
  `SIGSEGV` before re-raising default dispositions so host or compiler bugs
  never go masked).
- Valid guest faults capture live `r13` fuel, record the `Trap` kind, and
  redirect `ucontext` directly to the recovery trampoline, unwinding cleanly
  to Rust.

## Per-core SMP scheduler and preemptive fibers

Each kernel spawns `N` worker threads (one per CPU core by default), each
owning a local runqueue for cache locality. Idle workers steal runnable
domains from sibling queues before parking on a condvar.

Every domain executes its `start` function (if any) and entry export on its
own `mmap`'d x86-64 fiber stack protected at the bottom by a `PROT_NONE` guard
slab and 64 KiB native host headroom:

- **Preemption and exact fuel.** Function prologues and loop back-edges
  decrement `r13` (1 unit per check, slice-size invariant). Bulk memory/table
  operations and host I/O charge fuel proportionally and yield in chunks so
  large transfers cannot starve a core. All trap exits reconcile live `r13`
  fuel back into `VmCtx`.
- **Blocking IPC.** `ipc_send` validates capability rights and channel byte
  limits before copying guest memory and parks on full channels. `ipc_recv`
  and `ipc_try_recv` use a Zircon-style 4-argument ABI (`handle, buf_ptr,
  buf_cap, out_len_ptr`): buffers are bounds-checked first, oversized messages
  remain atomically queued, the exact required `u32` byte length is written to
  `*out_len_ptr` (when non-zero), and `-5` is returned so guests resize in one
  step.
- **Cancellation and isolation on fault.** Domains can be cancelled via
  `DomainHandle::cancel()`, and dropping a `Kernel` cancels and wakes all
  runnable and parked domains (`Trap::Cancelled`). Any finished, trapped, or
  cancelled domain unwinds cleanly, closes its owned channel endpoints
  (unblocking peers), and drops its linear memory and fiber stack without
  affecting sibling domains.

## Capabilities and component layout

Domains start with zero ambient authority. Host imports and IPC channels are
explicitly granted via a per-domain capability table with O(1) free-list
slot reuse, rights bits (`SEND`, `RECV`, `LOG`), and non-aliasing 15-bit
generation counters (slots retire permanently on generation exhaustion and
raw handles with bit 31 set are rejected). `sho.log` enforces configurable
per-message byte, per-domain total byte, and per-domain entry-count quotas
(returning `-4` when exceeded) alongside proportional fuel.

Repository layout avoids hyper-splitting the native engine while leaving a
clean home for first-party WASM services:

- Root crate `sho`: complete native WASM decoder, validator, x86-64-v3
  emitter, JIT compiler, trap/memory layer, fiber SMP kernel, IPC, and CLI.
- `wasm/js`: first guest component (`sho_js.wasm`), a pure-Rust JavaScript
  interpreter compiled to `wasm32-unknown-unknown` with an ECMAScript subset
  compliance unit test suite. Future browser services (`wasm/html`,
  `wasm/dom`, `wasm/css`, `wasm/net`) sit alongside it.
