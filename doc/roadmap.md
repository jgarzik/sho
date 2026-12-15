# Roadmap

Remaining work in priority order, nearest first. Each milestone builds on the
previous one and keeps `cargo test --workspace` green. Current architecture
lives in [DESIGN.md](../DESIGN.md).

## 1. Production JavaScript engine and ECMAScript compliance

Grow the sandboxed JavaScript guest (`wasm/js`) into a spec-compliant
[ECMAScript](https://tc39.es/ecma262/) runtime running inside `sho`:

- **Core language completeness.** Full lexical, statement, and expression
  grammar (scoping/TDZ, control flow, destructuring, spread/rest, classes,
  generators, `async`/`await`, and `RegExp`).
- **Object model and built-ins.** Prototype chains, property descriptors,
  `Symbol`, `Proxy`/`Reflect`, collections (`Map`/`Set`), `Promise`, typed
  arrays, `BigInt`, `Date`, `Error` subclasses, and full `JSON`.
- **Bytecode VM and GC inside `wasm/js`.** Replace AST tree-walking with a
  bytecode compiler and tracing GC inside the WASM domain for bounded memory
  and higher throughput.
- **Test262 compliance.** Wire official ECMAScript Test262 subsets into
  automated testing and track pass rates monotonically.
- **Host hooks and event loop.** Realms, microtask/Promise job queues, ES
  module loading, `OP_TIMEOUT` timers via `sho.ring_enter`, and the
  `WebAssembly` JS API.

## 2. Complete WebAssembly Core 3.0 execution

Extend the x86-64-v3 emitter across the remaining Core 3.0 proposals and
enable their official `.wast` suites in `tests/wasm_spec.rs`:

- **Exception handling.** Unwind frames and catch-table dispatch for `tag`
  sections, `try_table`, `throw`, and `throw_ref`.
- **Memory64.** Software bounds checks (or guarded fast paths) for 64-bit
  linear memories (`i64` limits and offsets).
- **v128 SIMD (`0xFD`).** Lower 128-bit vector operations directly to
  x86-64-v3 SSE4.2/AVX2 instructions, including relaxed SIMD where enabled.
- **WasmGC (`0xFB`).** Recursive type groups, subtyping,
  `struct`/`array`/`i31ref` operations, `ref.test`/`ref.cast`, and a
  per-domain tracing GC with precise stack maps.
- **Cross-module linking and fuzzing.** Support imported memories, tables,
  and globals where granted, plus continuous differential fuzzing.

## 3. Two-tier OS-process isolation and hardening

Plug the macro security boundary behind `ChannelTransport` and
`sho.ring_enter` without changing guest WASM code:

- **Cross-process transport.** Implement `OsProcess` channels over Linux
  `socketpair` and `memfd` ring buffers integrated with worker `io_uring`,
  plus read-only shared mappings for compiled browser WASM code.
- **Linux process sandboxing.** Confine child site and utility processes with
  `seccomp-bpf`, user/mount/network namespaces, `rlimit`/cgroup memory caps,
  and brokered fd passing.
- **Native-code verification.** Structural verification of emitted x86-64-v3
  code (SFI invariants, no raw jumps or unguarded memory accesses).

## 4. Optimizing compilation tier and runtime code cache

Build on 100% PIC codegen and `sho::aot`:

- **Tier-2 optimizing compiler.** Pure-Rust SSA optimizing tier (register
  allocation, constant folding, redundant check elimination) for hot guest
  functions and build-time `sho::aot` artifacts.
- **Authenticated disk code cache.** Key cached native artifacts for dynamic
  `.wasm` by module hash, compiler build, CPU feature level, and
  `AOT_ABI_VERSION`.

## 5. Standardized interfaces (WASI and Component Model)

- **WASI 0.1 adapter.** Capability-checked `wasi_snapshot_preview1` imports
  over kernel channels and `CompletionRing`.
- **Component Model and WASI 0.3.** Component binary parser, WIT validation,
  Canonical ABI lifting/lowering, and async `wasi:http`, `wasi:sockets`, and
  `wasi:filesystem` adapters.

## 6. Core browser services in WASM (`wasm/`)

Build browser subsystems as capability-isolated WASM components communicating
over `sho.ring_enter`:

- **Networking (`wasm/net`).** Brokered DNS, TLS, HTTP/1.1, HTTP/2, Fetch,
  CORS/CORB enforcement, and cookie/storage partitioning.
- **HTML and DOM (`wasm/html`, `wasm/dom`).** HTML5 tokenizer and tree
  builder, DOM tree, mutation observers, and event dispatch.
- **Web IDL bindings.** Generate JS-to-DOM and internal typed bindings from
  W3C `webref` IDL definitions, coordinating wrapper identity, UTF-16
  `DOMString` semantics, and GC roots.
- **Storage (`wasm/storage`).** Origin-partitioned `localStorage`,
  IndexedDB, and HTTP cache backed by brokered host storage.

## 7. Headless browser controller, CSS, and layout

- **Navigation and origin policy.** Browser controller managing browsing
  contexts, site-per-process allocation, CSP, permissions, and navigation
  cancellation.
- **CSS and demand-driven layout (`wasm/css`, `wasm/layout`).** Selector
  matching, cascade, computed styles, and box/flex/grid geometry for DOM
  queries and hit testing.
- **Automation protocol.** WebDriver BiDi (and pragmatic CDP) endpoint for
  headless browsing and agent automation.
- **Media, graphics, and Web Platform Tests.** Disposable micro-sandbox
  decoders (images, fonts), software rasterization for screenshots, and
  continuous testing against Web Platform Tests (WPT).
