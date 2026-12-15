# sho

`sho` is a pure-Rust, x86-64-v3 Linux 6.1+ WebAssembly microkernel and
embeddable "WasmKit" execution substrate for a WASM-native headless web
browser. The core engine compiles WebAssembly directly to 100%
position-independent x86-64-v3 machine code with zero external WASM or
compiler crates in the runtime, hosting isolated guest components (starting
with `sho_js.wasm`, a pure-Rust JavaScript interpreter compiled directly into
the `sho` binary's ELF `.text`/`.rodata` at build time) on a preemptive,
`io_uring`-backed per-core SMP scheduler.

By specializing for one host platform (`x86-64-v3` Linux 6.1+), `sho` uses
hardware instructions and modern Linux kernel primitives directly:

- Pure-Rust single-pass 100% PIC x86-64-v3 emitter with no interpreter layer,
  supporting both runtime JIT compilation (`Engine::compile`) and zero-cold-
  start ahead-of-time compiled-in ELF modules (`sho::aot`).
- 8 GiB `PROT_NONE` guard-page slabs for zero-branch 32-bit linear memory
  bounds checking, paired with W^X (`PROT_READ | PROT_EXEC`) code memory and
  thread-local `SIGSEGV` trap recovery.
- Shared-nothing WASM domains multiplexed onto per-core work-stealing SMP
  workers using lightweight x86-64 fibers, fuel-slice preemption, and per-
  worker Linux 6.1+ `io_uring` rings woken locklessly via `IORING_OP_MSG_RING`.
- Default-deny capability handles, an embedder-facing `io_uring`-backed
  `CompletionRing` (`as_raw_fd()` for external event loops), and one minimal
  persistent guest kernel ABI (`sho.ring_enter`) supporting logging, bounded
  IPC, monotonic timers, and cancellation.
- WebAssembly Core 3.0 binary grammar and section model, verified against
  26,206 assertions across 113 official Core 3.0 `.wast` specification files
  (`WebAssembly/spec` `main`), failing fast on deferred Core 3.0 proposals.

## Goals

- Build a small, auditable, pure-Rust WebAssembly sandbox kernel and library
  crate (`sho`) with minimal runtime dependencies (`libc` only).
- Run first-party browser subsystems (`sho_js.wasm`, and later HTML, DOM, CSS,
  network, and decoders) as isolated WebAssembly components under one
  capability-checked completion-ring ABI.
- Eliminate cold-start overhead for built-in WASM components by compiling them
  at build time into immutable ELF `.text`, `.data.rel.ro`, and `.rodata`.
- Scale cleanly on modern multicore x86-64 hardware with per-core runqueues,
  work-stealing, `io_uring` wakeups, and preemptive scheduling.

## Non-goals

- Hosts other than x86-64-v3 Linux 6.1+. Add no portability layers.
- Reusing existing Rust WebAssembly runtimes, parsers, or C/C++ libraries in
  the core runtime or build pipeline.
- A desktop GUI shell or full browser compatibility in the initial sandbox
  release.

## Quick start

Install Rust 1.96 or newer with the `wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo test --workspace --release --locked
```

Build the release binary and evaluate JavaScript directly (like `node`, backed
by the compiled-in `wasm/js` module with zero runtime WASM compilation), run a
raw `.wasm` module, or launch the interactive REPL:

```bash
cargo build --workspace --release --locked
target/release/sho -p 'const sq = x => x * x; console.log("hi"); sq(7)'
target/release/sho --no-builtins module.wasm
```

For development checks, run formatting, lints, and both debug (overflow
checks enabled) and release test suites (see [CONTRIBUTING.md](CONTRIBUTING.md)
for the full `wasm/js` check commands):

```bash
cargo fmt --all --check
cargo clippy --workspace --release --locked --all-targets -- -D warnings
cargo test --manifest-path wasm/js/Cargo.toml --locked
cargo test --workspace --locked
cargo test --workspace --release --locked
```

## Documentation

| Reader | Start here |
|---|---|
| Architects | [DESIGN.md](DESIGN.md): WasmKit API, AOT, `io_uring`, JIT |
| Contributors | [CONTRIBUTING.md](CONTRIBUTING.md): setup, tests, rules |
| Planning | [doc/roadmap.md](doc/roadmap.md): JS priority & browser plan |
| Agents | [AGENTS.md](AGENTS.md): non-negotiable repo invariants |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
