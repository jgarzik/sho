# Roadmap

Remaining work in rational build order, nearest first. Each milestone builds
on the previous one and keeps `cargo test` green at every step. Completed
architecture lives in [DESIGN.md](../DESIGN.md).

## 1. Complete WebAssembly Core 3.0 execution

Expand the baseline x86-64-v3 emitter across the remaining pinned Core 3.0
(December 2026) proposals:

- **Exception handling.** Emit unwind frames and catch-table dispatch for
  `tag` sections, `try_table`, `throw`, and `throw_ref`.
- **Memory64.** Add explicit software bounds checks (or masked/guarded fast
  paths) for 64-bit linear memories (`i64` limits and offsets) alongside
  guard-page 32-bit memories.
- **v128 SIMD (`0xFD`).** Lower the 128-bit vector instruction set directly
  to x86-64-v3 SSE4.2/AVX2 instructions, including relaxed SIMD where
  explicitly enabled.
- **WasmGC (`0xFB`).** Implement recursive type groups, subtyping checks,
  `struct.*`/`array.*`/`i31ref` operations, `ref.test`/`ref.cast`, and a
  per-domain tracing garbage collector with precise stack maps.
- **Spec test suite.** Wire the pinned upstream WebAssembly Core 3.0 spec
  test vectors into `cargo test` and differential fuzzing.

## 2. Two-tier OS-process isolation and hardening

Plug the macro security boundary behind the existing `Channel` ABI without
changing guest WASM code:

- **Cross-process transport.** Implement `OsProcess` channels backed by
  Linux `socketpair` and `memfd` ring buffers, plus read-only shared
  mappings for immutable compiled browser WASM code.
- **Linux process sandboxing.** Confine child site and utility processes
  with `seccomp-bpf`, user/mount/network namespaces, `rlimit`/cgroup memory
  caps, and explicit brokered file-descriptor passing.
- **Native-code verification and fuzzing.** Add structural verification of
  emitted x86-64-v3 code (SFI invariants, no raw jumps or unguarded memory
  accesses) and continuous fuzzing of decoder, validator, and JIT.

## 3. Optimizing compilation tier and code cache

- **Tier-2 optimizing compiler.** Add an SSA optimizing tier (Cranelift or
  custom x86-64-v3 register allocator + constant folding + redundant check
  elimination) for hot guest functions and offline AOT compilation of
  first-party browser components (`wasm/*.wasm`).
- **Authenticated code cache.** Key cached native artifacts by module hash,
  compiler build, CPU feature level, and sandbox ABI.

## 4. Standardized interfaces (WASI and Component Model)

- **WASI 0.1 adapter.** Layer capability-checked `wasi_snapshot_preview1`
  imports over kernel channels so existing C/Rust CLI tools run inside
  `sho` with explicit directory/clock/random grants.
- **Component Model and WASI 0.3.** Implement the component binary parser,
  WIT validation, Canonical ABI lifting/lowering, and async `wasi:http` /
  `wasi:sockets` / `wasi:filesystem` adapters for internal browser services.

## 5. Production JavaScript engine and ECMAScript host integration

- **Full ECMAScript compliance.** Grow `wasm/js` or compile a full-featured
  JS engine (such as QuickJS-ng or StarlingMonkey) to WASM running inside
  `sho`, validated against Test262.
- **ECMAScript host hooks.** Implement realms, microtask/promise job queues,
  ES module loading, `import.meta`, CSP compilation checks, and the public
  WebAssembly JS API (`WebAssembly.Module`/`Instance`/`Memory`).
- **Browser event loop.** Layer WHATWG task queues, timers, and microtask
  checkpoints on top of the kernel scheduler.

## 6. Core browser services in WASM (`wasm/`)

Build browser subsystems as capability-isolated WASM components talking over
typed IPC channels:

- **Networking (`wasm/net`).** Brokered DNS, TLS, HTTP/1.1, HTTP/2, Fetch
  API, CORS/CORB enforcement, and cookie/storage partitioning.
- **HTML and DOM (`wasm/html`, `wasm/dom`).** Spec-compliant HTML5 tokenizer
  and tree builder, DOM tree, mutation observers, and event dispatch.
- **Web IDL bindings.** Generate JS-to-DOM bindings and internal typed
  service adapters from pinned W3C `webref` IDL definitions, coordinating
  wrapper identity, UTF-16 `DOMString` semantics, and GC roots.
- **Storage (`wasm/storage`).** Origin-partitioned `localStorage`,
  IndexedDB, and HTTP cache backed by brokered host storage.

## 7. Headless browser controller, CSS, and layout

- **Navigation and origin policy.** Build the browser controller managing
  browsing contexts, site-per-process allocation, CSP, permissions, and
  navigation cancellation.
- **CSS and demand-driven layout (`wasm/css`, `wasm/layout`).** Implement
  selector matching, cascade, computed styles, and box/flex/grid geometry
  for observable DOM queries and hit testing.
- **Automation protocol.** Expose a WebDriver BiDi (and pragmatic CDP)
  endpoint for headless browsing and AI agent automation.
- **Media, graphics, and Web Platform Tests.** Add disposable micro-sandbox
  decoders (images, fonts), software rasterization for screenshots, and
  continuous testing against pinned Web Platform Tests (WPT).
