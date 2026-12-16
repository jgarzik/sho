# Agent guide

Follow [CONTRIBUTING.md](CONTRIBUTING.md); it applies to agents unchanged.
Read [DESIGN.md](DESIGN.md) before changing architecture and
[doc/roadmap.md](doc/roadmap.md) before selecting next work.

Rules that are easy to miss:

- The host is x86-64-v3 Linux 6.1+ only. Add no portability layers.
- The core `sho` library crate (`[dependencies]` and `[build-dependencies]`)
  is pure Rust with minimal dependencies (`libc` only). Add no C, C++,
  native-build crates, or external Rust WASM crates. Thin CLI crates such as
  `sho-cli` may use pure-Rust CLI libraries (`clap`), and test-only harnesses
  (such as `wast` for official `.wast` spec compliance) are permitted strictly
  in `[dev-dependencies]`.
- Pin Cargo dependencies to major versions only.
- Do not hyper-split the core engine into many small crates. Keep native
  kernel/WasmKit code in `sho`, the thin CLI binary in `sho-cli`, and guest
  WASM services under `wasm/<name>`.
- An unimplemented WebAssembly instruction or proposal must fail explicitly,
  never act as a no-op.
- Always delete dead code. Never hide obsolete code behind conditional
  compilation.
- Every semantic change carries a unit or integration test run by
  `cargo test --workspace`.
- Commit sequentially to `updates`; never amend commits; never create
  changelog files.
