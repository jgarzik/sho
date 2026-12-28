# sho

`sho` is a pure-Rust `>= x86-64-v3` WebAssembly microkernel and platform stack
powering five tightly integrated components: an embeddable WebAssembly Core 3.0
engine (`shoken`), a native x86-64-v3 JavaScript/TypeScript engine (`sho-js`),
modular zero-C `.wasm` platform components (`shomado`), a fast Node.js/TS/WASI
runtime (`shojs`), and a `seccomp-bpf`-sandboxed headless browser (`websho`).

Instead of shipping separate C++ engines for WebAssembly, JavaScript, HTML,
CSS, and I/O, `sho` builds every layer in pure Rust on one native kernel:
JavaScript executes natively on x86-64-v3 via direct Cranelift Tier-1/Tier-2
JS-semantic SSA compilation (`sho-js`), while WASI and browser document/visual
subsystems run as SFI-isolated WebAssembly components (`shomado`) over one
completion-ring ABI (`sho.ring_enter` / `NativeRing`).

```text
+----------------------------------------------------------------------------+
| Applications & embedders                                                   |
|   shojs (Node.js / TS / WASI CLI)    websho (seccomp headless browser)     |
|   Rust embedders (shoken::Engine, Store, Kernel, CompletionRing, aot)      |
+----------------------------------------------------------------------------+
                       |                                    |
+--------------------------------------+  +----------------------------------+
| sho-js: native x86-64-v3 JS/TS JIT   |  | shomado: zero-C .wasm components |
|   T0 bytecode | T1 Cranelift (clif)  |  |   wasi (0.1-0.3) | dom | html    |
|   T2 JS-SSA (jit_ssa) + user stack   |  |   css | layout | font | image    |
|   maps | Generational NaN-boxed GC   |  |   raster | regexp | unicode      |
+--------------------------------------+  +----------------------------------+
                       |                                    |
         Shared wire ABI: sho-abi / sho.ring_enter / NativeRing
                                      |
+----------------------------------------------------------------------------+
| shoken: pure-Rust >= x86-64-v3 WebAssembly Core 3.0 microkernel            |
|   T1 baseline JIT | Cranelift T2 + mid-loop OSR | Static ELF AOT           |
|   Single-mapping W^X | 8 GiB / Memory64 guard slabs | Default-deny caps    |
|   Work-stealing SMP fibers | Linux 6.6+ io_uring (Windows IOCP+RIO next)   |
+----------------------------------------------------------------------------+
```

## Why sho

- **Zero C/C++ or external WASM runtimes:** Pure Rust from the x86-64-v3 code
  emitter up through JS, HTML5, CSS, DOM, TLS 1.3, and Protobuf, eliminating
  native build toolchains (`cc`, `cmake`, `bindgen`) and C++ memory-safety
  attack surfaces.
- **Instant startup with tiered native speed:** Built-in components compile
  ahead of time into static ELF `.text` (`shoken::aot`), while dynamic modules
  start immediately on a single-pass x86-64-v3 baseline JIT and promote hot
  code via Cranelift Tier-2, mid-loop OSR, and an authenticated disk cache.
- **Native async I/O and multicore fibers:** Isolated WebAssembly domains run
  on preemptive fuel-metered fibers scheduled across work-stealing SMP workers
  backed directly by per-core Linux 6.6+ `io_uring` (with native Windows
  `IOCP + RIO` planned).
- **Default-deny capability security & two-tier isolation:** Single-mapping W^X
  arenas, fail-closed structural x86-64-v3 native-code verification
  (`shoken::verify`), 8 GiB and Memory64 hardware guard slabs, sealed `memfd`
  IPC + read-only `SharedCodeMemfd` code sharing, explicit capability tables,
  and layered Linux confinement (`PR_SET_DUMPABLE(0)`, `rlimit`s, namespaces,
  delegated cgroups, `seccomp-bpf`, `--strict-sandbox`; see
  [doc/sandbox.md](doc/sandbox.md)).
- **Standards-first verification:** Validated continuously against the official
  WebAssembly Core 3.0 spec suite, upstream TC39 Test262, and WHATWG
  `html5lib-tests` (including live `<script>` / `document.write()` fixtures).

## Components

### `shoken` — embeddable WASM Core 3.0 engine and I/O microkernel

Root library crate (`shoken`) exposing a curated Rust embedding API (`Engine`,
`Module`, `Store`, `Kernel`, `CompletionRing`, `CapTable`, `shoken::aot`).

- **Complete WebAssembly Core 3.0:** 100% PIC x86-64-v3 baseline JIT, WasmGC
  with precise stack-map GC, zero-cost `try_table` exceptions, tail calls,
  fixed-width and relaxed SIMD, Memory64, and Component Model + WIT
  validation.
- **Three compilation tiers:** Zero-cold-start static ELF embedding
  (`shoken::aot`), single-pass T1 JIT, and background Cranelift Tier-2 with
  mid-loop OSR and fail-open cached artifacts.
- **High-throughput async kernel:** Per-core single-issuer `io_uring` workers,
  lockless `IORING_OP_MSG_RING` wakeups, zero-copy guest linear-memory DMA,
  and inline `OP_IPC_CALL` service brokers.

### `sho-js` — native x86-64-v3 JavaScript and TypeScript engine

Workspace library crate (`sho-js/`) executing ES2025 JavaScript and erasable
TypeScript natively on 64-bit `x86-64-v3` without a WASM intermediate hop.

- **Three execution tiers:** Selective Tier-0 bytecode VM (with a bounded
  GC-safe direct-`eval` cache), direct Cranelift Tier-1 (`clif_emit` with
  persistent `DiskCodeCache` for large modules), and a Rank-3 JS-semantic SSA
  optimizing compiler (`jit_ssa`) with speculative monomorphic/polymorphic
  inlining, escape analysis/SRA, loop unswitching, `EnvSlot` register
  promotion, LICM, counted/masked BCE, and pure-prefix/mid-function deopt.
- **Precise generational GC:** 64-bit NaN-boxed values, hidden-class shapes,
  inline small ASCII strings (`<= 30` bytes inside 64 B `StringArenaSlot`s),
  dense unboxed `i32`/`f64` arrays, and Cranelift `user_stack_maps` GC root
  walking with zero `ShadowStack` traffic in fast-ABI SSA frames.

### `shomado` — modular pure-Rust `.wasm` platform components

Standalone `wasm32-unknown-unknown` crates under `wasm/` with zero external
Cargo dependencies on `wasm32`, linked inside `shoken` or embedded via AOT.

- **WASI (`wasm/wasi`):** Unified WASI 0.1 / 0.2 / 0.3 Component Model runtime
  and HTTP incoming-handler server.
- **Document engine (`wasm/dom`, `wasm/html`, `wasm/css`):** Linked DOM tree,
  Shadow DOM, MutationObserver, WHATWG HTML5 streaming tokenizer/tree builder,
  and Selectors Level 4 cascade with shorthands, Media Queries 4, and
  incremental computed-style caching.
- **Visual pipeline (`wasm/layout`, `wasm/font`, `wasm/image`, `wasm/raster`):**
  Sandboxed CSS layout (flow, inline, flex, grid, table, hit testing),
  TrueType/OpenType/WOFF/WOFF2 font shaping and outlines, PNG/APNG/JPEG/GIF/
  WebP/BMP/ICO decoding, and tile-pure RGBA8 rasterization + PNG encoding.
- **Text & pattern engines (`wasm/unicode`, `wasm/regexp`):** Unicode 17.0.0
  property/case-folding tables and an ES2025 RegExp bytecode VM with `v`-flag
  set operations and strict DoS budgets.
- **Shared wire-contract crates (`wasm/abi`, `wasm/guest`, `wasm/http`,
  `wasm/gfx`):** Single source of truth for ring, broker, SHCP, DOM, HTTP/1.1,
  display-list, color, and glyph/outline contracts.

### `shojs` — fast, sandboxable Node.js and WASI CLI runtime

Standalone binary (`shojs/`) for running JavaScript, TypeScript, and WASI HTTP
services with low memory overhead and opt-in capability sandboxing.

- **Node.js & TypeScript workflows:** CommonJS, ESM, automatic ESM detection,
  synchronous `require(esm)`, built-in `.ts`/`.mts`/`.cts` type stripping,
  `-c`/`--check` syntax checking, isolated SMP `--test` runner, and an
  interactive REPL.
- **Core `node:*` and Web APIs:** `fs`, `net`, `http`/`https` (keep-alive +
  TLS 1.3 via `rustls`), RFC 6455 `WebSocket`, `dgram`, `crypto`, `zlib`,
  `child_process.fork`, `worker_threads`, `async_hooks` (`AsyncLocalStorage`),
  `tty`, `readline`, `fetch`, `Blob`/`File`/`FormData`, and compression
  streams.
- **WASI edge serving and sandboxing:** Serve `wasi:http/incoming-handler`
  components across SMP workers (`--serve`, `--workers`, `--wit`) and restrict
  any script with `--deny-*`, `--allow-*`, and `--fuel`.

### `websho` — default-deny headless browser for automation and AI agents

Standalone binary (`websho/`) assembling `shoken` with native `sho-js
--features browser` and AOT-embedded `shomado` document and visual modules
(`unicode`, `regexp`, `dom`, `html`, `css`, `font`, `image`, `layout`,
`raster`) inside `seccomp-bpf`-confined per-site child renderers.

- **Strict per-navigation OS-process & compositor isolation:** Every navigation
  spawns a fresh `execve` renderer child over sealed `memfd` SPSC rings and
  `SCM_RIGHTS` brokered read-only `SharedCodeMemfd` code sharing, locked down
  with `shoken::sandbox` (`PR_SET_DUMPABLE(0)`, safe `rlimit`s, opportunistic
  or `--strict-sandbox` namespaces, optional delegated cgroup v2) and a strict
  `seccomp-bpf` allowlist; all HTTP/HTTPS fetches, cookies, storage, and
  images flow through a host broker. Untrusted images decode inside disposable
  per-image `shomado_image` stores and screenshots rasterize in a lazy host
  `shomado_raster` store so raw pixels never enter page memory.
- **Live scripted DOM, CSS & layout geometry:** Executes inline/external
  `<script>`, `<script type="module">`, `document.write()`,
  `MutationObserver`, `DOMParser`, `querySelector`, `getComputedStyle`
  (including layout-resolved lengths), `getBoundingClientRect`/`getClientRects`,
  `offset*`/`client*`/`scroll*`, and `elementFromPoint`, passing 100% of
  upstream `html5lib-tests` `scripted_*.dat` fixtures.
- **CLI, PNG screenshots & typed remote control:** Inspect or render pages
  one-shot (`--dump-dom`, `--eval`, `--query`, `--wait-idle`, `--screenshot`,
  `--full-page`, `--scale`, `--omit-background`) or drive sessions over RFC
  6455 WebSocket + Protobuf v1 (`--listen`, CSWSH `Origin` rejection, optional
  `--auth-token`, `Screenshot` RPC, schema in
  `interfaces/websho/v1/browser.proto`).

## Performance and standards

Measured on an Intel Core Ultra 9 285K (`x86-64-v3` Linux 6.8, pinned P-core
`cpu2` and E-core `cpu12`) against Node.js `v26.15.1` with byte-exact output
verification (ratios report `node / shojs`, `>1.0x` means `shojs` is faster;
see [doc/benchmark.md](doc/benchmark.md) for full P/E-core tables, sustained
I/O, Layer-A WASM kernels, and reproduction scripts):

| Benchmark | `shojs` | `node` | Speedup |
| :--- | ---: | ---: | ---: |
| Cold startup (`print ok`) | 1.31 ms | 14.44 ms | 11.0x |
| Cold CLI (22-case geomean, P-core / E-core) | 18.4–19.1 MiB RSS | 46–57 MiB RSS | 3.98x / 3.98x |
| Steady JS (22-case geomean, P-core / E-core) | — | — | 0.77x / 0.79x |
| Steady `lib_32k` kernels (4-case geomean, P-core) | — | — | 1.22x |
| JS compute + JSON (5k objects) | 3.62 ms | 19.72 ms | 5.45x |
| Crypto SHA-256 + Zlib gzip (50x) | 14.56 ms | 19.83 ms | 1.36x |
| HTTP/1.1 loopback + `fetch` (50 reqs) | 45.06 ms | 83.92 ms | 1.86x |
| WASI 0.2 HTTP `--serve` (1 worker) | 30,085 req/s (33.2 µs/req) | — | — |

On sustained in-process I/O, `shojs` reaches `1.03x` P-core / `1.00x` E-core
geomean vs Node.js (up to `2.38x` faster on bulk loopback TCP), while Layer-A
raw WebAssembly kernels reach `0.85x` geomean of V8 TurboFan.

## Quick start

Requires Rust 1.96+ on `>= x86-64-v3` (Linux 6.6+) with the
`wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo build --workspace --release --locked
```

### Run JavaScript, TypeScript, and WASI services (`shojs`)

```bash
target/release/shojs -p 'const sq = x => x * x; sq(7)'
target/release/shojs app.mjs
target/release/shojs app.mts
target/release/shojs --check app.ts
target/release/shojs --test
target/release/shojs --deny-all --allow-read=. app.js
target/release/shojs --serve 127.0.0.1:8080 --workers 4 handler.wasm
target/release/shojs --wit wit/ --wit-world proxy --serve 127.0.0.1:8080 handler.wasm
target/release/shojs --no-builtins module.wasm
```

### Drive the sandboxed headless browser (`websho`)

```bash
target/release/websho https://example.com --dump-dom
target/release/websho https://example.com --eval 'document.title'
target/release/websho https://example.com --query 'h1'
target/release/websho https://example.com --screenshot page.png --full-page
target/release/websho --listen 127.0.0.1:9222 --auth-token "$TOKEN"
```

### Render a local HTML file to a PNG

Parse, style, lay out, shape fonts, decode images, and rasterize each in its own
sandboxed `shomado` module:

```bash
cargo run --release --example html_to_png -- page.html page.png 1024
```

### Embed `shoken` in Rust

```rust
use shoken::{Engine, Imports, Instance, InstanceConfig, Val};

let engine = Engine::new();
let module = engine.compile(&wasm_bytes)?; // or compile_optimized(&wasm_bytes)?
let mut inst = Instance::instantiate(
    module,
    &Imports::new(),
    InstanceConfig::default(),
)?;
let out = inst.call("add", &[Val::I32(20), Val::I32(22)])?;
assert_eq!(out, vec![Val::I32(42)]);
```

### Test and verify

```bash
cargo test --workspace --release --locked
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the unified check runner
(`tools/check.py`), lints, and standalone `wasm/*` test commands.

## Non-goals

- CPU architectures other than `>= x86-64-v3` (no cross-architecture
  portability layers).
- C/C++, `*-sys`, native build scripts, or external WebAssembly runtime
  dependencies in the core stack.
- A desktop GUI shell.

## Documentation

| Topic | Document |
| :--- | :--- |
| Architecture, invariants & boundaries | [DESIGN.md](DESIGN.md) |
| Developer setup, lints & test matrix | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Benchmarks & Node.js A/B harness | [doc/benchmark.md](doc/benchmark.md) |
| Open milestones & priorities | [doc/roadmap.md](doc/roadmap.md) |
| Document engine (`dom`/`html`/`css`) | [doc/document-engine.md](doc/document-engine.md) |
| Visual pipeline (`layout`/`font`/`image`/`raster`) | [doc/visual-pipeline.md](doc/visual-pipeline.md) |
| Building `shomado` `.wasm` modules | [doc/wasm-modules.md](doc/wasm-modules.md) |
| Headless browser Protobuf v1 schema | [interfaces/websho/v1/browser.proto](interfaces/websho/v1/browser.proto) |
| Agent rules & repo invariants | [AGENTS.md](AGENTS.md) |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
