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

## 1. Steady-state JS throughput and disk code cache

`shojs` beats Node.js on cold CLI and end-to-end Node workloads via build-time
Cranelift AOT (`shomado_{unicode,regexp,js}` plus all 13 Node/Web JS runtime
bundles) and dynamic Tier-1 -> Cranelift Tier-2 promotion. Remaining work
targets the steady-state gap against V8 TurboFan (see
[perf-ideas.md](perf-ideas.md)):

- **JavaScript engine steady-state optimizations:**
  - **Inline WASM ICs and direct calls:** Emit inline shape/slot checks for
    monomorphic property accesses, direct WASM-to-WASM JS call fast paths,
    unboxed numeric locals in hot loops, lazy per-function compilation, dense
    unboxed numeric arrays, and zero-copy HTTP header parsing.
  - **Guest Wasm arena allocator:** Replace `dlmalloc` for short-lived AST,
    IR, Wasm-emit, and compiler scratch allocations in `shomado_js.wasm` with
    a custom arena/bump allocator.
- **Native Cranelift & dynamic JIT improvements:** Fast `call_indirect`
  dispatch, hand-emitted PIC import dispatch stubs for dynamic tier-up, and
  ping-pong dynamic `WxArena` allocation.
- **Authenticated disk code cache:** Key cached native artifacts for dynamic
  `.wasm` by module hash, compiler build, CPU feature level, and
  `AOT_ABI_VERSION`.

## 2. Product packaging (`shoken`, `shomado`, `shojs`) and WASI adapters

Formalize the multi-product catalog and standards adapters:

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
