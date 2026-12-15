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
  |  |   js.wasm   |  future: html/dom/css/decoders/workers  |  |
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
- **W^X code publication.** Machine code is assembled into a safe `Vec<u8>`,
  copied into an anonymous `PROT_READ | PROT_WRITE` mapping, and switched to
  `PROT_READ | PROT_EXEC` before execution. Code pages are never writable
  and executable simultaneously. Compiled modules (`Arc<CompiledModule>`) are
  immutable and shared safely across domains and CPU cores.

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
process-wide `sigaction` handler inspects the faulting `rip` and thread-local
`TrapContext`:

- Faults originating outside registered JIT code arenas or active fiber
  stack guards chain to the default handler (never masking host bugs).
- Valid guest faults record the `Trap` kind and redirect `ucontext` directly
  to the active fiber's recovery trampoline, unwinding cleanly to Rust.

## Per-core SMP scheduler and preemptive fibers

Each kernel spawns `N` worker threads (one per CPU core by default), each
owning a local runqueue for cache locality. Idle workers steal runnable
domains from sibling queues before parking on a condvar.

Every domain executes on its own `mmap`'d x86-64 fiber stack protected at
the bottom by a `PROT_NONE` guard page:

- **Preemption.** Function prologues and loop back-edges decrement `r13`.
  When a slice expires, a small trampoline deducts the slice from the
  domain's total fuel budget (trapping with `OutOfFuel` if exhausted) and
  performs a 12-instruction callee-saved x86-64 register swap back to the
  worker scheduler. Tight guest infinite loops cannot starve a core.
- **Blocking IPC.** `ipc_send` on a full bounded channel or `ipc_recv` on an
  empty channel parks the fiber and yields its worker immediately; the peer
  wakes it onto its home worker's runqueue when space or data arrives.
- **Isolation on fault.** A trapping or cancelled domain closes its owned
  channel endpoints (unblocking waiting peers) and drops its linear memory
  and fiber stack without affecting sibling domains.

## Capabilities and component layout

Domains start with zero ambient authority. Host imports and IPC channels are
explicitly granted via a per-domain capability table with rights bits
(`SEND`, `RECV`, `LOG`) and generation counters so stale or revoked handles
fail deterministically.

Repository layout avoids hyper-splitting the native engine while leaving a
clean home for first-party WASM services:

- Root crate `sho`: complete native WASM decoder, validator, x86-64-v3
  emitter, JIT compiler, trap/memory layer, fiber SMP kernel, IPC, and CLI.
- `wasm/js`: first guest component (`js.wasm`), a pure-Rust JavaScript
  interpreter compiled to `wasm32-unknown-unknown`. Future browser services
  (`wasm/html`, `wasm/dom`, `wasm/css`, `wasm/net`) sit alongside it.
