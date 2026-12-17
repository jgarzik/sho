# Roadmap

Remaining work in dependency and priority order, nearest first. Each milestone
builds on the previous one and keeps `cargo test --workspace` green. Current
architecture lives in [DESIGN.md](../DESIGN.md).

**Product alignment:**

- **Near-term product:** `shojs` (currently `sho-cli` -> `sho`), a Node.js-like
  CLI runtime duplicating >80% of Node.js core functionality for drop-in
  execution, A/B compatibility testing, and head-to-head benchmarking (compute,
  filesystem, and HTTP server performance) against Node.js/V8.
- **Long-term products:** `sho-lib` (reusable x86-64-v3 Wasm 3.0 engine and
  `io_uring` microkernel), `sho-kit` (modular `.wasm` component catalog
  culminating in a browser), `shojs`, and `websho` (headless web browser
  controlled over high-speed WebSockets and Protocol Buffers).
- **Internal spec milestones:** >90% standard WebAssembly Core 3.0 (already
  achieved at 100% binary Core 3.0 spec compliance) and >90% full standard
  ECMA-262 JavaScript.

## 1. Standard JavaScript >90% (full ECMA-262 Test262)

Close remaining standard ECMAScript gaps so real-world Node.js packages and
frameworks run unmodified:

- **Standard built-ins and syntax:** Complete ES2020–ES2025 built-in methods
  (`Promise.{allSettled,any,withResolvers,try}`, ES2023 immutable `TypedArray`
  methods `toSorted`/`toReversed`/`with`/`findLast`/`findLastIndex`,
  `Object.groupBy`/`Map.groupBy`, ES2025 `Set` methods, `Iterator` helpers,
  `ResizableArrayBuffer`, `Float16Array`, `Error` `cause`/`isError`, and
  `RegExp` `escape`/modifiers/duplicate named groups).
- **WebAssembly JS API `importObject` and ref lifecycle:** Complete JS-to-Wasm
  `importObject` bridging (JS-function imports, shared `Memory`/`Table`/
  `Global`), synthesized JS wrappers for unexported or GC'd `funcref` values,
  and cross-store `externref` reclamation so long-lived sessions never retain
  unreachable boxed JS values in the host store.
- **Full standard Test262 gate:** Expand `tests/test262/manifest.txt` from the
  curated subset to the full standard ECMA-262 corpus (excluding Stage <4
  proposals), add `$262`/module/cross-realm harness support, and gate a ≥90%
  overall pass rate.

## 2. Capability-gated async host I/O in `sho-lib` (`sho.ring_enter`)

Expose Linux 6.1+ `io_uring` filesystem and networking primitives directly
through `sho.ring_enter` and `CapTable` rights, giving `shojs` zero-`libuv`
async I/O and serving as the shared substrate for WASI and `websho`:

- **Filesystem (`OP_FS_*`):** Capability-scoped directory handles (`openat`,
  `read`, `write`, `stat`, `readdir`, `mkdir`, `rename`, `unlink`, `fsync`,
  `close`) executed asynchronously on worker `io_uring` rings.
- **Networking (`OP_NET_*`, `OP_DNS_*`):** Non-blocking TCP, UDP, and Unix
  domain sockets (`socket`, `bind`, `listen`, `accept`/multishot accept,
  `connect`, `send`, `recv`, `shutdown`, `setsockopt`) plus async DNS
  resolution.
- **Process, stdio, env, and entropy:** Capability-gated `stdin`/`stdout`/
  `stderr` streams, `argv`/`env`/cwd queries, CSPRNG (`OP_RANDOM` via
  `getrandom`), and child process spawning/pipes (`OP_PROC_SPAWN`).

## 3. `shojs` (>80% Node.js core parity) and A/B Node/V8 harness

Turn `sho-cli` into a drop-in Node.js stand-in (`shojs`) covering >80% of
Node.js core functionality, with Node-compatible defaults and opt-in
`--deny-*`/`--allow-*`/`--fuel` sandboxing over `sho-lib`'s default-deny
`CapTable`:

- **Module loaders and CLI parity:** CommonJS (`require()`, `module.exports`,
  `__dirname`, `__filename`, `package.json` `main`/`exports`/`type`,
  `node_modules` resolution), `node:` specifier loading in ESM and CJS, JSON
  and `.wasm` module imports, shebangs, and Node CLI flags (`-r`/`--require`,
  `--conditions`, `--env-file`).
- **Node and Web globals:** `process` (`argv`, `env`, `cwd`, `exit`,
  `exitCode`, `stdout`/`stderr`/`stdin`, `hrtime.bigint`, `nextTick`,
  `platform`, `arch`, `pid`, `memoryUsage`), `Buffer` (`utf8`/`hex`/`base64`/
  `base64url`/`latin1`), full `console`, `URL`/`URLSearchParams`,
  `TextEncoder`/`TextDecoder`, `atob`/`btoa`, `structuredClone`,
  `AbortController`/`AbortSignal`, `EventTarget`/`Event`, `performance.now()`,
  `crypto` (WebCrypto), `fetch`/`Headers`/`Request`/`Response`, Web Streams,
  and `setImmediate`. Extend `HostClassOps` with a full `get_own_property`
  descriptor hook when `Buffer`/`process.env` bindings require custom
  `writable`/`enumerable`/`configurable` attributes without invoking `get`.
- **Core `node:*` modules:**
  - Tier 1: `node:fs` (`fs/promises`, sync/async), `node:path`, `node:os`,
    `node:url`, `node:util`, `node:events` (`EventEmitter`), `node:buffer`,
    `node:assert`, `node:process`, `node:timers`, `node:stream` (`Readable`,
    `Writable`, `Duplex`, `Transform`, `pipeline`, `stream/promises`,
    `stream/web`), `node:string_decoder`, `node:querystring`, `node:module`.
  - Tier 2: `node:net`, `node:http` & `node:https` (client + high-throughput
    server), `node:tls`, `node:dns`, `node:crypto`, `node:zlib`,
    `node:child_process`, `node:worker_threads` (backed by `sho` SMP domains
    and `SharedArrayBuffer`), `node:vm`, `node:test`.
- **A/B Node.js parity and benchmark suite:** Automated runner executing
  matched Node.js compatibility tests and real-world workloads (notably
  Node.js-written HTTP servers, streaming file I/O, and compute kernels) on
  both `shojs` and `node` with byte-exact output comparison.

## 4. Optimizing compilation tier and JS/HTTP performance

Build on 100% PIC codegen, `sho::aot`, and native `io_uring` I/O to compete
head-to-head with Node.js/V8:

- **Tier-2 optimizing JIT:** Pure-Rust SSA optimizing tier (register
  allocation, constant folding, redundant check elimination) for hot guest
  functions and build-time `sho::aot` artifacts.
- **JavaScript engine optimizations:** Monomorphic inline caches for
  property/method lookups, lazy compilation for inner functions, fast
  direct-call specialization, unboxed numeric locals in hot loops, and
  zero-copy `Buffer`/HTTP parser fast paths.
- **Authenticated disk code cache:** Key cached native artifacts for dynamic
  `.wasm` by module hash, compiler build, CPU feature level, and
  `AOT_ABI_VERSION`.

## 5. Product packaging (`sho-lib`, `sho-kit`, `shojs`) and WASI adapters

Formalize the multi-product workspace and standards adapters:

- **Workspace packaging:** Expose `sho-lib` (engine/microkernel crate),
  `sho-kit` (versioned `.wasm` module catalog and `interfaces/` schemas), and
  the `shojs` binary target while keeping `sho::aot` build-time embedding
  seamless.
- **WASI 0.1 and Component Model / WASI 0.3:** Layer `wasi-adapter.wasm`
  (`wasi_snapshot_preview1`, Component Model binary/WIT/Canonical ABI, and
  async `wasi:http`, `wasi:sockets`, `wasi:filesystem`) directly over
  `sho.ring_enter`'s async host I/O opcodes.

## 6. Two-tier OS-process isolation and hardening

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

## 7. `sho-kit` browser modules and `websho` headless browser

Assemble the headless browser from modular `sho-kit` `.wasm` components (see
[wasm-modules.md](wasm-modules.md) for the parallel development track for
`wasm/html`, `wasm/css`, and `wasm/dom`):

- **Document and style components:** `wasm/html` (WHATWG HTML5 tokenizer and
  tree builder), `wasm/dom` (arena DOM tree, mutation observers, events),
  `wasm/css` (CSS Syntax 3, Selectors 4, cascade, computed values), and
  `wasm/layout` (demand-driven box/flex/grid geometry for DOM queries and hit
  testing).
- **Web platform services:** `wasm/fetch` (HTTP/1.1, HTTP/2, TLS, CORS/CORB,
  cookies), `wasm/storage` (origin-partitioned `localStorage`, IndexedDB, HTTP
  cache), `wasm/streams`, Web IDL bindings coordinating JS wrapper identity and
  GC roots, and same-origin multi-realm shared-heap support (`iframe` /
  `DOMParser`, deferred from Stages 1–6 while `shojs` uses single-realm +
  `ShadowRealm` isolation).
- **`websho` browser controller and protocol:** Browsing contexts,
  site-per-process navigation, CSP, permissions, and a dedicated high-speed
  WebSocket + Protocol Buffers control protocol (defined by versioned `.proto`
  schemas under `interfaces/`).
- **Media, graphics, and WPT:** Disposable micro-sandbox decoders (images,
  fonts), software rasterization for screenshots, and continuous testing
  against Web Platform Tests (WPT).
