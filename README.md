# sho

`sho` is a fast, pure-Rust WebAssembly Core 3.0 runtime and Node.js-compatible
JavaScript platform built specifically for `>= x86-64-v3` hardware. By
targeting modern x86-64 instructions and native OS async I/O directly (Linux
6.1+ `io_uring` today, with native Windows I/O planned)—with zero C/C++ runtime
dependencies—`sho` delivers instant startup, high-throughput I/O, and
capability-based sandboxing in a small, auditable codebase.

## Why sho

- **Instant startup, native speed:** Built-in components compile ahead of time
  into ELF `.text` via Cranelift, while runtime code pairs a single-pass
  x86-64-v3 baseline JIT with optimizing Tier-2 compilation and an
  authenticated disk code cache.
- **Native Linux `io_uring` and multicore scaling:** Isolated WebAssembly
  domains run on preemptive fibers across work-stealing SMP workers backed
  directly by per-core `io_uring` rings.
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
| `shoken` | root crate | Embeddable WebAssembly Core 3.0 engine and `io_uring` microkernel |
| `shomado` | `wasm/` | Modular pure-Rust `.wasm` components (JS, RegExp, Unicode, DOM, HTML, CSS) |
| `shojs` | `shojs/` | Node.js-compatible CLI runtime with CommonJS/ESM, `node:*` APIs, and sandboxing |
| `websho` | planned | Headless browser assembled from `shoken` + `shomado`, controlled via WebSocket + Protobuf |

## Quick start

Requires Rust 1.96+ on `>= x86-64-v3` (currently Linux 6.1+) with the
`wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo build --workspace --release --locked
```

Run JavaScript, ES modules, raw `.wasm` binaries, or an interactive REPL:

```bash
target/release/shojs -p 'const sq = x => x * x; sq(7)'
target/release/shojs app.mjs
target/release/shojs --deny-all --allow-read=. app.js
target/release/shojs --no-builtins module.wasm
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
| Building `shomado` `.wasm` modules | [doc/wasm-modules.md](doc/wasm-modules.md) |
| Agent rules & repo invariants | [AGENTS.md](AGENTS.md) |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
