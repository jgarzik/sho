# sho

`sho` is a pure-Rust, x86-64-v3 Linux 6.1+ WebAssembly Core 3.0 microkernel,
modular `.wasm` component toolkit, and embeddable runtime substrate. Its core
engine (`shoken`) pairs a fast single-pass x86-64-v3 baseline JIT with an
optimizing Cranelift `x86-64-v3` AOT/Tier-2 compiler backend, hosting isolated
`shomado` guest components (including `shomado_js.wasm`, a pure-Rust JavaScript
engine that compiles standard ECMAScript directly to WebAssembly at runtime) on
a preemptive, `io_uring`-backed SMP scheduler.

## Product family

The repository builds four deliverables:

- **`shoken` (root crate `shoken`):** Embeddable x86-64-v3 WebAssembly
  Core 3.0 engine and capability-checked `io_uring` microkernel.
- **`shomado` (`wasm/`):** Modular pure-Rust `.wasm` browser and runtime
  components (`shomado-js`, `shomado-regexp`, `shomado-unicode`, `shomado-dom`,
  `shomado-html`, `shomado-css`, and planned browser subsystems).
- **`shojs` (`shojs/`, binary `shojs`):** Node.js-compatible CLI runtime with
  CommonJS/ESM loaders, `node:*` core modules, Web globals, capability
  sandboxing (`--deny-*`/`--allow-*`), and A/B parity and benchmark suites
  against Node.js/V8.
- **`websho` (planned app):** Headless web browser assembled from `shoken` and
  `shomado`, controlled over high-speed WebSockets and Protocol Buffers.

## Highlights

Specializing for `x86-64-v3` Linux 6.1+ lets `shoken` use hardware instructions
and kernel primitives directly:

- Single-pass 100% PIC x86-64-v3 emitter with no interpreter, lowering scalar
  and v128 Fixed-Width + Relaxed SIMD (`SSE4.2`/`AVX2`/`FMA3`) directly to
  native machine code for both runtime JIT (`Engine::compile`) and
  zero-cold-start compiled-in ELF modules (`shoken::aot`).
- 8 GiB `PROT_NONE` guard-page slabs for zero-branch 32-bit linear memory
  bounds checking, bounded `PROT_NONE` slabs with branchless Spectre v1
  `cmov` index clamping for Memory64, 64-bit Table64 bounds enforcement, W^X
  (`PROT_READ | PROT_EXEC`) code memory, and thread-local `SIGSEGV` trap
  recovery.
- Shared-nothing `Store` cross-module linking (memories, tables, globals,
  functions, tags, and table initializer expressions), per-store WasmGC
  managed heap (`struct`/`array`/`i31ref`, iso-recursive subtyping, typed
  `call_ref`/`return_call_ref`, precise PC-indexed stack maps), and zero-cost
  PC-indexed WebAssembly exception handling (`try_table`, `throw`,
  `throw_ref`, `ExnRef`).
- Shared-nothing WASM domains multiplexed onto per-core work-stealing SMP
  workers using x86-64 fibers, fuel-slice preemption, and per-worker Linux
  6.1+ `io_uring` rings woken locklessly via `IORING_OP_MSG_RING`.
- Default-deny capability handles (`CapTable`), an embedder-facing `io_uring`-
  backed `CompletionRing` (`as_raw_fd()` for external event loops), and one
  persistent guest kernel ABI (`sho.ring_enter`) covering logging, bounded
  IPC, monotonic timers, UTC wall-clock time (`OP_CLOCK_NOW`), cancellation,
  capability-gated async Linux `io_uring` filesystem (`OP_FS_*` with
  `openat2(RESOLVE_BENEATH)`), TCP/UDP/Unix networking and multishot accept
  (`OP_NET_*`), async DNS (`OP_DNS_RESOLVE`), stdio/argv/env/cwd/child-process
  `pidfd` control (`OP_PROC_*`), CSPRNG (`OP_RANDOM_BYTES`), and dynamic
  WebAssembly compilation, linking, invocation, and unloading (`OP_MODULE_*`,
  `OP_WASM_CTL`).
- Complete WebAssembly Core 3.0 binary execution (including WasmGC and typed
  function references, exceeding the >90% Wasm 3.0 milestone) verified against
  the official Core 3.0 `.wast` specification suite and differential fuzzing
  (`examples/fuzz_runner.rs`), plus ES2025 standard ECMAScript execution
  (compiled JS-to-WASM, ES2025 RegExp, Unicode 17.0.0, ES modules,
  `ShadowRealm`, full `WebAssembly` JS API `importObject` and ref lifecycle,
  `ResizableArrayBuffer`, `Float16Array`, `Set` methods, `Iterator` helpers,
  and foundational `Intl`/`Temporal`) passing >90% of the full standard
  ECMA-262 upstream TC39 Test262 corpus in CI.

## Goals

- Maintain a small, auditable, pure-Rust WebAssembly engine library (`shoken`)
  with justified minimal dependencies (`libc` + pure-Rust Cranelift codegen,
  zero C/C++/`*-sys`).
- Deliver `shojs` as a near-term Node.js stand-in (>80% Node.js core parity)
  with native Linux `io_uring` filesystem and networking performance that can
  be A/B tested and benchmarked head-to-head against Node.js/V8.
- Assemble `shomado` as a modular suite of zero-dependency pure-Rust `.wasm`
  components that power both `shojs` and the long-term `websho` headless
  browser (controlled via high-speed WebSockets and Protocol Buffers).
- Eliminate cold-start overhead for built-in components by compiling them at
  build time into immutable ELF `.text`, `.data.rel.ro`, and `.rodata`.
- Scale cleanly on multicore x86-64 hardware with per-core runqueues,
  work-stealing, `io_uring` wakeups, and preemptive scheduling.

## Non-goals

- Hosts other than x86-64-v3 Linux 6.1+. Add no portability layers.
- External WebAssembly runtimes, parsers, or C/C++ libraries in the core
  runtime or build pipeline.
- A desktop GUI shell.

## Quick start

Install Rust 1.96 or newer with the `wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
cargo test --workspace --release --locked
```

Build the release binary and run JavaScript scripts or ES modules (like `node`,
backed by the compiled-in `wasm/js`, `wasm/regexp`, and `wasm/unicode`
modules), execute a raw `.wasm` module, or launch the interactive REPL:

```bash
cargo build --workspace --release --locked
target/release/shojs -p 'const sq = x => x * x; console.log("hi"); sq(7)'
target/release/shojs app.mjs
target/release/shojs --no-builtins module.wasm
```

Run formatting, lints, and debug + release test suites (see
[CONTRIBUTING.md](CONTRIBUTING.md) for the full `wasm/*` commands):

```bash
cargo fmt --all --check
cargo clippy --workspace --release --locked --all-targets -- -D warnings
cargo test --manifest-path wasm/dom/Cargo.toml --locked
cargo test --manifest-path wasm/html/Cargo.toml --locked
cargo test --manifest-path wasm/css/Cargo.toml --locked
cargo test --manifest-path wasm/unicode/Cargo.toml --locked
cargo test --manifest-path wasm/regexp/Cargo.toml --locked
cargo test --manifest-path wasm/js/Cargo.toml --locked
cargo test --workspace --locked
cargo test --workspace --release --locked
```

## Documentation

| Reader | Start here |
|---|---|
| Architects | [DESIGN.md](DESIGN.md): product family, WasmKit API, AOT, `io_uring`, JIT |
| Contributors | [CONTRIBUTING.md](CONTRIBUTING.md): setup, tests, dependency policy |
| Document engine | [doc/document-engine.md](doc/document-engine.md): `dom`/`html`/`css` ABI |
| WASM module authors | [doc/wasm-modules.md](doc/wasm-modules.md): standalone `shomado` guide |
| Performance | [doc/benchmark.md](doc/benchmark.md): A/B harness and counters |
| Planning | [doc/roadmap.md](doc/roadmap.md): open milestones and priorities |
| Agents | [AGENTS.md](AGENTS.md): repository invariants |

## License

`sho` is licensed under [GPL-3.0-only](LICENSE).
