# sho

`sho` is a pure-Rust, x86-64-v3 WebAssembly microkernel and the execution
substrate for a WASM-native headless web browser. The core engine compiles
WebAssembly directly to native x86-64-v3 machine code with zero external
WASM or compiler crates, hosting isolated guest components (starting with
`sho_js.wasm`, a pure-Rust JavaScript interpreter) on a preemptive, per-core
SMP scheduler.

By specializing for one host ISA (`x86-64-v3` Linux), `sho` uses hardware
instructions and Linux virtual memory directly:

- Pure-Rust single-pass x86-64-v3 JIT emitter with no interpreter layer.
- 8 GiB `PROT_NONE` guard-page slabs for zero-branch 32-bit linear memory
  bounds checking, paired with W^X (`PROT_READ | PROT_EXEC`) code memory and
  thread-local `SIGSEGV` trap recovery.
- Shared-nothing WASM domains multiplexed onto per-core work-stealing SMP
  workers using lightweight x86-64 fibers with fuel-slice preemption.
- Default-deny capability handles and bounded IPC channels designed for
  two-tier isolation (in-process WASM domains inside OS-process site
  boundaries).
- WebAssembly Core 3.0 (December 2026) binary grammar and section model,
  failing fast on unimplemented proposals.

## Goals

- Build a small, auditable, pure-Rust WebAssembly sandbox kernel with
  minimal dependencies (`libc` only in the core runtime).
- Run first-party browser subsystems (`sho_js.wasm`, and later HTML, DOM, CSS,
  network, and decoders) as isolated WebAssembly components under one
  capability-checked kernel ABI.
- Scale cleanly on modern multicore x86-64 hardware with per-core runqueues,
  work-stealing, and preemptive scheduling.
- Stay strict on semantics and isolation: unimplemented instructions fail
  explicitly, never silently act as no-ops.

## Non-goals

- Hosts other than x86-64-v3 Linux. Add no portability layers.
- Reusing existing Rust WebAssembly runtimes, parsers, or C/C++ libraries in
  the core engine.
- A desktop GUI shell or full browser compatibility in the initial sandbox
  release.

## Quick start

Install Rust 1.96 or newer with the `wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo test --release --locked
```

Build the release binary and evaluate JavaScript inside the sandboxed
`wasm/js` component (or run any `.wasm` module directly):

```bash
cargo build --release --locked
target/release/sho js -e 'const sq = x => x * x; console.log("hi"); sq(7)'
```

For development checks, run formatting, lints, and both debug (overflow
checks enabled) and release test suites (see [CONTRIBUTING.md](CONTRIBUTING.md)
for the full `wasm/js` check commands):

```bash
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --manifest-path wasm/js/Cargo.toml --locked
cargo test --locked
cargo test --release --locked
```

## Documentation

| Reader | Start here |
|---|---|
| Architects | [DESIGN.md](DESIGN.md): isolation, JIT ABI, SMP scheduler |
| Contributors | [CONTRIBUTING.md](CONTRIBUTING.md): setup, tests, rules |
| Planning | [doc/roadmap.md](doc/roadmap.md): Core 3.0 & browser plan |
| Agents | [AGENTS.md](AGENTS.md): non-negotiable repo invariants |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
