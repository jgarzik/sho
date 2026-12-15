# Roadmap

Remaining work in priority build order, nearest first. Each milestone builds
on the previous one and keeps `cargo test --workspace` green at every step.
Completed architecture (including WasmKit facade, 100% PIC AOT `sho::aot`,
Linux 6.1+ `io_uring`, `CompletionRing`, `sho.ring_enter`, and the 26,301-
assertion official WebAssembly Core 2.0 / Tail-Call / Multi-Memory `.wast`
suite) lives in [DESIGN.md](../DESIGN.md).

## 1. Production JavaScript engine and ECMAScript compliance (next priority)

Expand the sandboxed JavaScript guest (`wasm/js`) from its current minimal
ES subset into a spec-compliant, production-grade ECMAScript runtime running
inside `sho`:

- **Core language completeness.** Implement full lexical/statement/expression
  grammar (`var` hoisting, `let`/`const` TDZ, `switch`, `do..while`, `for..in`,
  `for..of`, labeled loops, `finally`, destructuring, spread/rest, default
  parameters, template literals, classes, getters/setters, generators,
  `async`/`await`, and `RegExp`).
- **Object model and built-ins.** Prototype chains (`Object.create`,
  `Object.defineProperty`, property descriptors, `Symbol`, `Proxy`/`Reflect`),
  `Array`, `String`, `Number`, `BigInt`, `Map`, `Set`, `WeakMap`, `WeakSet`,
  `Promise`, `ArrayBuffer` / `TypedArray` / `DataView`, `Date`, `Error`
  subclasses, full `JSON.parse`/`JSON.stringify`, and `Math`.
- **Bytecode VM and GC inside `wasm/js`.** Replace direct AST tree-walking
  with a compact bytecode compiler + mark-sweep/generational GC inside the
  WASM domain for predictable memory bounds and high throughput.
- **Test262 compliance.** Wire pinned official ECMAScript Test262 subsets
  into automated testing and track pass rates monotonically.
- **ECMAScript host hooks and event loop.** Implement realms, microtask /
  Promise job queues, ES module loading, timers (`OP_TIMEOUT` via
  `sho.ring_enter`), and the public `WebAssembly` JS API.

## 2. Complete WebAssembly Core 3.0 execution

Expand the baseline x86-64-v3 emitter across the remaining pinned Core 3.0
proposals and extend `tests/wasm_spec.rs` with their official `.wast` suites:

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
- **Cross-module linking and fuzzing.** Support imported memories, tables, and
  globals where explicitly granted, plus continuous differential fuzzing.

## 3. Two-tier OS-process isolation and hardening

Plug the macro security boundary behind the existing `Channel` abstraction and
`sho.ring_enter` without changing guest WASM code:

- **Cross-process transport.** Implement `OsProcess` channels backed by Linux
  `socketpair` and `memfd` ring buffers integrated directly with worker
  `io_uring` `IORING_OP_POLL_ADD` / `READ` / `WRITE`, plus read-only shared
  mappings for compiled browser WASM code.
- **Linux process sandboxing.** Confine child site and utility processes with
  `seccomp-bpf`, user/mount/network namespaces, `rlimit`/cgroup memory caps,
  and explicit brokered file-descriptor passing.
- **Native-code verification.** Add structural verification of emitted
  x86-64-v3 code (SFI invariants, no raw jumps or unguarded memory accesses).

## 4. Optimizing compilation tier and runtime code cache

Build on the existing 100% PIC codegen and `sho::aot` static-artifact format:

- **Tier-2 optimizing compiler.** Add a pure-Rust SSA optimizing tier
  (x86-64-v3 register allocation, constant folding, and redundant check
  elimination) for hot guest functions and build-time `sho::aot` artifacts.
- **Authenticated disk code cache.** Key cached native artifacts for dynamic
  web `.wasm` by module hash, compiler build, CPU feature level, and
  `AOT_ABI_VERSION`.

## 5. Standardized interfaces (WASI and Component Model)

- **WASI 0.1 adapter.** Layer capability-checked `wasi_snapshot_preview1`
  imports over kernel channels and `CompletionRing` so existing C/Rust CLI
  tools run inside `sho` with explicit directory/clock/random grants.
- **Component Model and WASI 0.3.** Implement the component binary parser,
  WIT validation, Canonical ABI lifting/lowering, and async `wasi:http` /
  `wasi:sockets` / `wasi:filesystem` adapters for internal browser services.

## 6. Core browser services in WASM (`wasm/`)

Build browser subsystems as capability-isolated WASM components talking over
`sho.ring_enter` typed IPC channels:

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

- **Navigation and origin policy.** Build the browser controller (and optional
  downstream `sho-browser` wrapper) managing browsing contexts, site-per-
  process allocation, CSP, permissions, and navigation cancellation.
- **CSS and demand-driven layout (`wasm/css`, `wasm/layout`).** Implement
  selector matching, cascade, computed styles, and box/flex/grid geometry for
  observable DOM queries and hit testing.
- **Automation protocol.** Expose a WebDriver BiDi (and pragmatic CDP)
  endpoint for headless browsing and AI agent automation.
- **Media, graphics, and Web Platform Tests.** Add disposable micro-sandbox
  decoders (images, fonts), software rasterization for screenshots, and
  continuous testing against pinned Web Platform Tests (WPT).
