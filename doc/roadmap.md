# Roadmap

Remaining work in dependency and priority order, nearest first. Each milestone
builds on the previous one and keeps `cargo test --workspace` green. Current
architecture lives in [DESIGN.md](../DESIGN.md).

**Product alignment:**

- **Near-term product:** `shojs`, a Node.js-like CLI runtime (Node.js core
  parity, CommonJS/ESM loaders, `node:*` Tier 1/2 modules, Web globals,
  capability sandboxing, and A/B parity + benchmark harnesses against
  Node.js/V8 are achieved; optimizing compilation and HTTP/JS throughput come
  next).
- **Long-term products:** `shoken` (reusable x86-64-v3 Wasm 3.0 engine and
  `io_uring` microkernel), `shomado` (modular `.wasm` browser and runtime
  component catalog), `shojs`, and `websho` (headless web browser controlled
  over high-speed WebSockets and Protocol Buffers).
- **Internal spec milestones:** Both >90% standard WebAssembly Core 3.0 (100%
  binary Core 3.0 spec compliance) and >90% full standard ECMA-262 JavaScript
  (CI-gated on upstream Test262) are achieved.

## 1. Steady-state JS throughput

`shojs` beats Node.js on cold CLI and end-to-end Node workloads via build-time
Cranelift AOT (`shomado_{unicode,regexp,js}` plus all 13 Node/Web JS runtime
bundles), dynamic Tier-1 -> Cranelift Tier-2 promotion, per-table direct
`call_indirect` dispatch, hand-emitted PIC import stubs, a strict single-mapping
2 MiB `WxArena` slab pool, an authenticated disk code cache, loop-invariant
property-shape/slot CSE, inline `Map`/`Set`/`Promise.then` fast paths, dense
unboxed `i32`/`f64` arrays, direct global lexical cells, `Shape` property hash
indexing, small-object slab allocation on `wasm32`, compile-time constant
folding, and zero-copy HTTP header parsing. Remaining work targets the
steady-state JS and small-packet I/O gap against V8 TurboFan (see
[perf-ideas.md](perf-ideas.md)):

- **Lazy per-function compilation:** Parse cold function bodies to source
  ranges and emit stubs that compile AST -> WASM -> x86-64 on first invocation,
  avoiding upfront codegen for large modules with unused functions.
- **Compiler scratch arena allocator:** Use a dedicated bump/arena allocator
  for short-lived AST, IR, and Wasm-emit scratch allocations in
  `shomado_js.wasm` (complementing the steady-state small-object slab
  allocator).
- **Background/OSR tier-up:** Compile hot dynamic modules on a worker thread
  or at hot loop back-edges so single-call long loops promote mid-loop without
  blocking execution.
- **TLS/HTTPS and small-packet I/O tuning:** Add a TLS/HTTPS streaming fast
  path and further reduce per-request JS object overhead on sustained
  keep-alive HTTP and small-packet TCP ping-pong workloads.

## 2. Product packaging (`shoken`, `shomado`, `shojs`), Windows I/O, and WASI

Formalize the multi-product catalog, native OS backends, and standards adapters:

- **Native Windows async I/O backend:** Add a native Windows `IOCP + RIO`
  proactor backend for `shoken` (`>= x86-64-v3`) without lowest-common-
  denominator portability wrappers.
- **Packaging and schemas:** Publish versioned `shoken` engine releases, a
  versioned `shomado` `.wasm` module catalog with `interfaces/` schemas, and
  `shojs` distribution builds while keeping `shoken::aot` build-time embedding
  seamless.
- **WASI 0.1 and Component Model / WASI 0.3:** Layer `wasi-adapter.wasm`
  (`wasi_snapshot_preview1`, Component Model binary/WIT/Canonical ABI, and
  async `wasi:http`, `wasi:sockets`, `wasi:filesystem`) directly over
  `sho.ring_enter`'s async host I/O opcodes.

## 3. Two-tier OS-process isolation and hardening

Plug the macro security boundary behind `ChannelTransport` and `sho.ring_enter`
for multi-origin untrusted web content without changing guest WASM code:

- **Cross-process transport:** Implement `OsProcess` channels over Linux
  `socketpair` and `memfd` ring buffers integrated with worker `io_uring`,
  plus read-only shared mappings for compiled browser WASM code.
- **Linux process sandboxing:** Confine child site and utility processes with
  `seccomp-bpf`, user/mount/network namespaces, `rlimit`/cgroup memory caps,
  and brokered fd passing.
- **Native-code verification:** Structural verification of emitted x86-64-v3
  code (SFI invariants, no raw jumps or unguarded memory accesses).

## 4. `shomado` browser modules and `websho` headless browser

Assemble the headless browser from modular `shomado` `.wasm` components (see
[document-engine.md](document-engine.md) for the implemented
`wasm/{dom,html,css}` modules and [wasm-modules.md](wasm-modules.md) for new
standalone `shomado` crates):

- **Document, style, and layout completion:** Expand `wasm/css` grammar and
  computed-value coverage, evaluate native UTF-16 DOM internals where needed,
  add extended fuzzing and performance targets, and build `wasm/layout`
  (demand-driven box/flex/grid geometry for DOM queries and hit testing).
- **Web platform services:** `wasm/fetch` (HTTP/1.1, HTTP/2, TLS, CORS/CORB,
  cookies), `wasm/storage` (origin-partitioned `localStorage`, IndexedDB, HTTP
  cache), `wasm/streams`, Web IDL bindings coordinating JS wrapper identity and
  GC roots (unlocking JS-driven DOM/CSS WPT and `scripted_*.dat` parser
  suites), and same-origin multi-realm shared-heap support (`iframe` /
  `DOMParser`, deferred while `shojs` uses single-realm, `node:vm`, and
  `ShadowRealm` isolation).
- **`websho` browser controller and protocol:** Browsing contexts,
  site-per-process navigation, CSP, permissions, and a dedicated high-speed
  WebSocket + Protocol Buffers control protocol (defined by versioned `.proto`
  schemas under `interfaces/`).
- **Media, graphics, and WPT:** Disposable micro-sandbox decoders (images,
  fonts), software rasterization for screenshots, and continuous testing
  against Web Platform Tests (WPT).
