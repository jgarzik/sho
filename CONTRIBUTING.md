# Contributing to sho

Welcome to `sho`. This project values small, idiomatic Rust, strict
semantics, explicit failure on unimplemented features, and minimal
abstractions.

## Prerequisites

- Linux 6.1 or newer (for `io_uring` `SINGLE_ISSUER`, `DEFER_TASKRUN`,
  `TASKRUN_FLAG`, and `IORING_OP_MSG_RING`) on an `x86-64-v3` CPU (AVX2, FMA,
  BMI1, BMI2, LZCNT, TZCNT, POPCNT).
- Rust 1.96 or newer with the `wasm32-unknown-unknown` target installed:

```bash
rustup target add wasm32-unknown-unknown
```

## Build and test workflow

Use `nice` for local builds and tests so interactive work stays responsive:

```bash
nice cargo fmt --all --check
nice cargo fmt --manifest-path wasm/dom/Cargo.toml --check
nice cargo fmt --manifest-path wasm/html/Cargo.toml --check
nice cargo fmt --manifest-path wasm/css/Cargo.toml --check
nice cargo fmt --manifest-path wasm/unicode/Cargo.toml --check
nice cargo fmt --manifest-path wasm/regexp/Cargo.toml --check
nice cargo fmt --manifest-path wasm/wasi/Cargo.toml --check
nice cargo fmt --manifest-path wasm/js/Cargo.toml --check
nice cargo clippy --workspace --release --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/dom/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/dom/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/html/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/html/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/css/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/css/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/unicode/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/unicode/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/regexp/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/regexp/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/wasi/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/wasi/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo clippy --manifest-path wasm/js/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/js/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo test --manifest-path wasm/dom/Cargo.toml --locked
nice cargo test --manifest-path wasm/html/Cargo.toml --locked
nice cargo test --manifest-path wasm/css/Cargo.toml --locked
nice cargo test --manifest-path wasm/unicode/Cargo.toml --locked
nice cargo test --manifest-path wasm/regexp/Cargo.toml --locked
nice cargo test --manifest-path wasm/wasi/Cargo.toml --locked
nice cargo test --manifest-path wasm/js/Cargo.toml --locked
nice cargo test --workspace --locked
nice cargo test --workspace --release --locked
nice cargo build --workspace --release --locked
```

`cargo test --workspace` runs:

- Unit tests across `shoken` (decoder, validator, x86-64 emitter, PIC/AOT,
  `io_uring`, memory/traps, runtime, IPC, and SMP kernel) and `shojs`.
- Compile-fail encapsulation doctests.
- Exhaustive instruction tests (`tests/wasm_ops.rs`).
- Official WebAssembly Core 3.0 `.wast` specification tests
  (`tests/wasm_spec.rs`, fetched and SHA-256-verified on first run into
  `~/.cache/sho/wasm-spec/`; set `SHO_OFFLINE=1` to require a warm cache).
- WasmGC stack-map, re-entrancy, cycle-collection, quota, and SMP fiber stress
  tests (`tests/wasm_gc.rs`) plus pure-Rust differential and binary mutation
  fuzzing (`tests/fuzz_diff.rs`; run
  `cargo run --release --locked --example fuzz_runner` for continuous
  multi-threaded runs).
- End-to-end integration, compiled JS-to-WASM compliance, capability-gated
  async host I/O (`OP_FS_*`, `OP_NET_*`, `OP_DNS_RESOLVE`, `OP_PROC_*`,
  `OP_RANDOM_BYTES`), and SMP `io_uring`/`CompletionRing` stress tests
  (`tests/integration.rs`, `tests/host_io.rs`, `tests/wasi.rs`,
  `tests/js_compiled.rs`, `tests/js_layer_b.rs`), plus `shojs` binary CLI tests (`shojs/tests/cli_*.rs`)
  and side-by-side A/B Node.js parity tests (`shojs/tests/node_ab.rs`).
- Hash-locked upstream TC39 Test262 ECMAScript suites (`tests/test262.rs`,
  fetched and SHA-256-verified on first run into `~/.cache/sho/test262/`;
  set `SHO_OFFLINE=1` to require a warm cache and `SHO_TEST262_SHARD=<i>/<n>`
  for deterministic parallel sharding).
- Linked `wasm/{dom,html,css}` integration, WPT/html5lib compliance, Chromium
  computed-value goldens, and randomized mutation/restyle suites
  (`tests/document.rs`, fetched and SHA-256-verified on first run into
  `~/.cache/sho/document/`; set `SHO_OFFLINE=1` to require a warm cache).

`cargo test --manifest-path wasm/{dom,html,css}/Cargo.toml --locked` runs the
native DOM arena/pool, HTML tokenizer/tree-builder, and CSS selector/cascade
unit tests (see [doc/document-engine.md](doc/document-engine.md)).

`cargo test --manifest-path wasm/unicode/Cargo.toml --locked` runs the Unicode
17.0.0 property and case-folding lookup unit tests for `wasm/unicode`.
`cargo test --manifest-path wasm/regexp/Cargo.toml --locked` runs the ES2025
RegExp parser, bytecode VM, Unicode property/case-folding, `v`-flag set
operations, generational handle, and Core 1.0 ABI unit tests for `wasm/regexp`.
`cargo test --manifest-path wasm/js/Cargo.toml --locked` runs the native
runtime, tracing GC, typed arenas/shapes, JSON, parser, and WASM-compiler unit
tests for `wasm/js`. See [doc/benchmark.md](doc/benchmark.md) for the A/B
benchmark harness (`tools/bench-js` and `examples/js_bench.rs`).

## Engineering rules

- **Target `>= x86-64-v3` with native OS I/O.** Do not add cross-architecture
  portability layers; the current OS backend is Linux 6.1+ (`io_uring`), with
  native Windows `IOCP + RIO` support planned later.
- **Pure Rust with justified minimal dependencies.**
  - Minimize dependencies as a strong preference, justifying each crate with
    engineering or security data. Never add C, C++, native build crates
    (`cc`, `cmake`, `bindgen`), `*-sys` crates, or external WASM runtimes.
  - `shoken` uses `libc` plus pure-Rust `cranelift-codegen` and
    `cranelift-frontend` (x86-64-v3 optimizing AOT and Tier-2 codegen).
  - `shomado` guest `.wasm` modules (`wasm/*`) default to zero Cargo
    dependencies on `wasm32-unknown-unknown`.
  - Thin application crates (`shojs`, `websho`) may use pure-Rust CLI,
    protocol, and audited TLS/crypto crates (such as `clap`, `rustls`,
    RustCrypto, `flate2`), preferring the app edge over `shomado`.
  - Test harnesses (such as `wast`) belong strictly in `[dev-dependencies]`.
    Pin Cargo dependencies to major versions only.
- **Fail fast on missing features.** An unimplemented WebAssembly opcode or
  proposal must return an explicit error, never act as a no-op.
- **Delete dead code.** Always delete obsolete code; never hide it behind
  conditional compilation (`#[cfg(...)]`).
- **Test every semantic change.** Pure functions get focused unit tests;
  runtime, trap, IPC, `io_uring`, SMP, CLI, and guest behaviors get
  integration tests under `tests/`.
- **Keep docs current.** Update affected documentation in the same commit as
  the code change. Wrap prose at 78–80 columns and use sentence-case headings.
  For `wasm/{dom,html,css}` interfaces see
  [doc/document-engine.md](doc/document-engine.md); for new standalone
  `shomado` `.wasm` modules follow [doc/wasm-modules.md](doc/wasm-modules.md).
- **Commit cleanly on `updates`.** Use small, logical, bisectable commits
  that each build and pass all checks. Never amend commits. Never create
  changelog files; git history is the changelog.
