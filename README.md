# sho

`sho` aims to be the fastest WebAssembly kernel, Node.js-style engine, and
WASM-based browser for `>= x86-64-v3` hardware.

By targeting modern x86-64 instructions and native OS async I/O directly
(`io_uring`, soon Windows `IOCP + RIO`), with zero C/C++ runtime dependencies,
`sho` delivers instant startup, high-throughput I/O, and capability-based
sandboxing in a small, auditable codebase.

## Why sho

- **Instant startup, native speed:** Runtime code pairs a single-pass
  x86-64-v3 baseline JIT with optimizing Tier-2 compilation and an
  authenticated disk code cache.
- **Native async I/O and multicore scaling:** Isolated WebAssembly domains run
  on preemptive fibers across work-stealing SMP workers backed directly by
  per-core native async I/O (`io_uring` on Linux 6.1+, with Windows
  `IOCP + RIO` planned).
- **Default-deny capability security:** Strict single-mapping W^X memory,
  hardware guard pages, and fine-grained filesystem, network, process, and
  environment sandboxing (`--deny-*` / `--allow-*`).
- **Standards-first, pure Rust:** Complete WebAssembly Core 3.0 support
  (including WasmGC and exceptions) and standard ES2025 JavaScript compiled
  directly to WebAssembly, verified against the official Wasm spec and upstream
  TC39 Test262 suites.

## What's inside

| Component | Path | Purpose |
|---|---|---|
| `shoken` | root crate | Embeddable WASM Core 3.0 engine and high performance I/O microkernel |
| `shomado` | `wasm/` | Modular pure-Rust `.wasm` components (JS, WASI, RegExp, Unicode, DOM, HTML, CSS) |
| `shojs` | `shojs/` | Node.js-compatible CLI runtime with CommonJS/ESM, `node:*` APIs, and sandboxing |
| `websho` | `websho/` | Sandboxed pure-Rust headless browser (`shoken` + `shomado`) with CLI and WebSocket + Protobuf v1 server |

## Quick start

Requires Rust 1.96+ on `>= x86-64-v3` (currently Linux 6.1+) with the
`wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo build --workspace --release --locked
```

Run JavaScript, TypeScript (`.ts`/`.mts`/`.cts`), ES modules, WASI
0.1/0.2/0.3 components, raw `.wasm` binaries, WIT checks, test suites, or an
interactive REPL:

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

Run the sandboxed headless browser (`websho`) for one-shot inspection, JS
evaluation, or remote control over WebSocket + Protobuf (`interfaces/websho/v1/browser.proto`):

```bash
target/release/websho https://example.com --dump-dom
target/release/websho https://example.com --eval 'document.title'
target/release/websho --listen 127.0.0.1:9222
```

Render a local HTML file to a PNG, with parsing, styling, layout, fonts, images,
and rasterizing each in its own sandboxed module:

```bash
cargo run --release --example html_to_png -- page.html page.png 1024
```

Verify the workspace build and tests (see [CONTRIBUTING.md](CONTRIBUTING.md)
for formatting, lints, and standalone `wasm/*` test commands):

```bash
cargo test --workspace --release --locked
```

## Non-goals

- CPU architectures other than `>= x86-64-v3` (no cross-architecture
  portability layers).
- C/C++, `*-sys`, or external WebAssembly runtime dependencies in the core
  engine.
- A desktop GUI shell.

## Documentation

| Topic | Document |
|---|---|
| Architecture & invariants | [DESIGN.md](DESIGN.md) |
| Developer setup & test matrix | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Benchmarks & Node.js A/B harness | [doc/benchmark.md](doc/benchmark.md) |
| Open milestones & priorities | [doc/roadmap.md](doc/roadmap.md) |
| Document engine (`dom`/`html`/`css`) | [doc/document-engine.md](doc/document-engine.md) |
| Visual pipeline (`layout`/`font`/`image`/`raster`) | [doc/visual-pipeline.md](doc/visual-pipeline.md) |
| Building `shomado` `.wasm` modules | [doc/wasm-modules.md](doc/wasm-modules.md) |
| Agent rules & repo invariants | [AGENTS.md](AGENTS.md) |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
