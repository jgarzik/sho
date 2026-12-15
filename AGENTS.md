# Agent guide

Follow [CONTRIBUTING.md](CONTRIBUTING.md); it applies to agents unchanged.
Read [DESIGN.md](DESIGN.md) before changing architecture and
[doc/roadmap.md](doc/roadmap.md) before selecting next work.

Rules that are easy to miss:

- The host is x86-64-v3 Linux only. Add no portability layers.
- The core runtime is pure Rust with minimal dependencies (`libc` only). Add
  no C, C++, native-build crates, or external Rust WASM crates.
- Pin Cargo dependencies to major versions only.
- Do not hyper-split the core engine into many small crates. Keep native
  kernel code in `sho` and guest WASM services under `wasm/<name>`.
- An unimplemented WebAssembly instruction or proposal must fail explicitly,
  never act as a no-op.
- Every semantic change carries a unit or integration test run by
  `cargo test`.
- Commit sequentially to `updates`; never amend commits; never create
  changelog files.
