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

## 1. Optimizing compilation tier and JS/HTTP performance

Build on 100% PIC codegen, `shoken::aot`, and native `io_uring` I/O to compete
head-to-head with Node.js/V8:

- **Tier-2 optimizing JIT:** Pure-Rust SSA optimizing tier (register
  allocation, constant folding, redundant check elimination) for hot guest
  functions and build-time `shoken::aot` artifacts.
- **JavaScript engine optimizations:**
  - **Pre-compiled / snapshotted Node builtins:** Pre-compile or snapshot
    `globals.js` and lazy `node:*` bundles at build time to eliminate the
    remaining ~18 ms cold parse/emit/JIT cost on `shojs` startup.
  - **Inline caches and fast compilation:** Monomorphic/polymorphic inline
    caches for property/method lookups, lazy compilation for inner functions,
    fast direct-call specialization, unboxed numeric locals in hot loops, and
    zero-copy `Buffer`/HTTP parser fast paths.
  - **Guest Wasm allocator:** Replace `dlmalloc` for short-lived AST, IR,
    Wasm-emit, and JS runtime scratch allocations in `shomado_js.wasm` with a
    custom arena/bump allocator (profiling showed `dlmalloc` taking 15–25% of
    CPU time on short runs).
  - **Filesystem sync path overhead:** Reduce per-file `OP_FS_*` ring/path
    overhead for high-count synchronous `fs` workloads (`writeFileSync`,
    `readFileSync`, `unlinkSync`).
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
  `DOMParser`, deferred from Stages 1–5 while `shojs` uses single-realm +
  `ShadowRealm` isolation until `node:vm`).
- **`websho` browser controller and protocol:** Browsing contexts,
  site-per-process navigation, CSP, permissions, and a dedicated high-speed
  WebSocket + Protocol Buffers control protocol (defined by versioned `.proto`
  schemas under `interfaces/`).
- **Media, graphics, and WPT:** Disposable micro-sandbox decoders (images,
  fonts), software rasterization for screenshots, and continuous testing
  against Web Platform Tests (WPT).
