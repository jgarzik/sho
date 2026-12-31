# Contributing to sho

Welcome to `sho`. This project values small, idiomatic Rust, strict
semantics, explicit failure on unimplemented features, and minimal
abstractions.

## Prerequisites

- Linux 6.6 or newer (for `io_uring` `SINGLE_ISSUER`, `DEFER_TASKRUN`,
  `TASKRUN_FLAG`, `NO_SQARRAY`, and `IORING_OP_MSG_RING`) on an `x86-64-v3` CPU
  (AVX2, FMA, BMI1, BMI2, LZCNT, TZCNT, POPCNT).
- Rust 1.96 or newer with the `wasm32-unknown-unknown` target installed:

```bash
rustup target add wasm32-unknown-unknown
```

## Build and test workflow

Use the unified check runner (`tools/check.py`, shared with CI) with `--nice`
for local development so interactive work stays responsive:

```bash
python3 tools/check.py --nice --quick          # fast local fmt, guardrails, wasm/* + gc-stress tests, clippy
python3 tools/check.py --nice --lint           # full CI lint-and-wasm check (host + wasm32 clippy, deps, tests)
python3 tools/check.py --nice --test-release   # workspace release tests (add --with-test262 to include Test262)
python3 tools/check.py --nice --test-overflow  # workspace overflow-checked tests
python3 tools/check.py --nice                  # full local verification (--lint + --test-release + --build-release)
python3 tools/check.py --fmt-fix               # format workspace + all standalone wasm/* crates
```

`cargo test --workspace` runs:

- Unit tests across `shoken` (decoder, validator, x86-64 emitter, PIC/AOT,
  `io_uring`, memory/traps, runtime, IPC, and SMP kernel), `shojs`, and
  `websho`.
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
  `tests/js_compiled.rs`, `tests/js_layer_b.rs`), plus `shojs` binary CLI
  tests (`shojs/tests/cli_*.rs`) and side-by-side A/B Node.js parity tests
  (`shojs/tests/node_ab.rs`).
- Hash-locked upstream TC39 Test262 ECMAScript suites (`tests/test262.rs`,
  fetched and SHA-256-verified on first run into `~/.cache/sho/test262/`;
  set `SHO_OFFLINE=1` to require a warm cache and `SHO_TEST262_SHARD=<i>/<n>`
  for deterministic parallel sharding).
- Linked `wasm/{dom,html,css}` integration, WPT/html5lib compliance, Chromium
  computed-value goldens, and randomized mutation/restyle suites
  (`tests/document.rs`, fetched and SHA-256-verified on first run into
  `~/.cache/sho/document/`; set `SHO_OFFLINE=1` to require a warm cache).
- Sandboxed headless browser integration and E2E tests
  (`websho/tests/browser_e2e.rs`), covering live `<script>` / ES module /
  `document.write()` execution (including upstream `html5lib-tests`
  `scripted_*.dat`), default-deny domain isolation, and the WebSocket +
  Protobuf v1 control server.

- Linked `wasm/{layout,font,image,raster}` pipeline tests from HTML text to PNG
  bytes (`tests/visual.rs`).

`cargo test --manifest-path wasm/{gfx,layout,font,image,raster}/Cargo.toml
--locked` runs the visual-pipeline unit, hostile-input, and golden tests.
Fixtures are checked in. The scripts in `testdata/` that regenerate them need
Chromium (`layout`), fontTools (`font`), or Pillow (`image`); the tests do not.
See [doc/visual-pipeline.md](doc/visual-pipeline.md).

`cargo test --manifest-path wasm/{dom,html,css}/Cargo.toml --locked` runs the
native DOM arena/pool, HTML tokenizer/tree-builder, and CSS selector/cascade
unit tests (see [doc/document-engine.md](doc/document-engine.md)).

`cargo test --manifest-path wasm/unicode/Cargo.toml --locked` runs the Unicode
17.0.0 property and case-folding lookup unit tests for `wasm/unicode`.
`cargo test --manifest-path wasm/regexp/Cargo.toml --locked` runs the ES2025
RegExp parser, bytecode VM, Unicode property/case-folding, `v`-flag set
operations, generational handle, and Core 1.0 ABI unit tests for `wasm/regexp`.
`cargo test -p sho-js --features "browser,gc-stress" --lib` runs the native
`sho-js` runtime, generational GC, hidden-class shapes, inline ASCII strings,
JSON, parser, Tier-0 VM, direct Cranelift Tier-1, and Tier-2 JS-SSA (`jit_ssa`)
unit tests under GC stress. See [doc/benchmark.md](doc/benchmark.md) for the
A/B benchmark harness (`tools/bench-js` and `sho-js/examples/js_bench.rs`).

## External Node.js CLI comparisons

Build with `nice cargo build --release --locked -p shojs`, then run
`nice python3 scripts/check_node_cli.py`. The runner uses `node` and `npm`
from `PATH`. It runs the same installed CLI files under both engines and
compares exit status, stdout and stderr byte for byte. Each invocation uses
a fresh working directory and home directory. Use a trusted npm installation.

The reference corpus uses Node 26.15.1 and npm 11.21.3 with its bundled
`semver`, `which`, `cssesc`, `qrcode-terminal` and `nopt` dependencies. Set
`--npm-root` to the directory containing npm's `package.json` when the npm
launcher is a wrapper. Pass project names to select a subset, for example
`nice python3 scripts/check_node_cli.py which npm`. Missing projects and
failed Node baselines count as errors. Keep reduced cases in the workspace
tests so CI can exercise the same behavior without an npm installation.

### Upstream tests

Use disposable, trusted Git checkouts. These tests execute external code,
launch subprocesses and write fixtures. Put the following repositories
under one directory, preserving the names in the second column.

| GitHub owner | Directory | Reference |
| --- | --- | --- |
| mathiasbynens | cssesc | v3.0.0 |
| gtanner | qrcode-terminal | 90f66cf5c6b10bcb4358df96a9580f9eb383307b |
| npm | node-semver | v7.8.6 |
| npm | node-which | v6.0.1 |
| npm | nopt | v9.0.0 |
| npm | cli | v11.21.3 |

Run the following in the parent directory of the checkouts.

```sh
nice npm install --ignore-scripts --no-audit --no-fund \
  tap@16.3.10 mocha@10.8.2 sinon@1.17.7 expect.js@0.3.1 isexe@4 abbrev@4
(cd cli && nice npm ci --ignore-scripts --no-audit --no-fund)
```

From the sho repository run
`nice python3 scripts/check_node_suites.py /path/to/checkouts`.
Append project names to select a subset. Use `--jobs` to limit parallelism.
The runner uses the Mocha CLI for cssesc and qrcode-terminal. It runs
tracked TAP test files directly for the other projects. It excludes
fixtures and npm workspace subprojects. A failed Node baseline, timeout,
nonzero exit, missing plan or different assertion counts fails the check.
The upstream suites are independent of the offline workspace tests.

The npm CLI symlink test looks for a file named `node` in the directory
containing `process.execPath`. To isolate that filename assumption, rerun
with a temporary copy of the same executable. Leave `PATH` unchanged so
the baseline still uses Node.

```sh
(
  set -e
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  cp target/release/shojs "$tmp/node"
  nice python3 scripts/check_node_suites.py /path/to/checkouts cli \
    --shojs "$tmp/node"
)
```

## Engineering rules

- **Target `>= x86-64-v3` with native OS I/O.** Do not add cross-architecture
  portability layers; the current OS backend is Linux 6.6+ (`io_uring`), with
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
  [doc/document-engine.md](doc/document-engine.md); for
  `wasm/{gfx,layout,font,image,raster}` see
  [doc/visual-pipeline.md](doc/visual-pipeline.md); for new standalone
  `shomado` `.wasm` modules follow [doc/wasm-modules.md](doc/wasm-modules.md).
- **Commit cleanly on `updates`.** Use small, logical, bisectable commits
  that each build and pass all checks. Never amend commits. Never create
  changelog files; git history is the changelog.
