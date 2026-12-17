# Agent guide

Follow [CONTRIBUTING.md](CONTRIBUTING.md); it applies to agents unchanged.
Read [DESIGN.md](DESIGN.md) before changing architecture,
[doc/roadmap.md](doc/roadmap.md) before selecting next work,
[doc/document-engine.md](doc/document-engine.md) before modifying
`wasm/{dom,html,css}`, and [doc/wasm-modules.md](doc/wasm-modules.md) before
building new standalone `shomado` `.wasm` modules.

Rules that are easy to miss:

- The host is x86-64-v3 Linux 6.1+ only. Add no portability layers.
- Keep `shoken` (root crate `[dependencies]` and `[build-dependencies]`)
  strictly pure Rust with `libc` only, and keep `shomado` (`wasm/*`) modules
  zero-dependency pure Rust by default. Never add C, C++, `*-sys`/native-build
  crates, or external WASM runtimes. Pure-Rust exceptions (such as `clap` or
  audited TLS/crypto when security or data justify it) belong in app crates
  (`shojs`, `websho`) when possible; test harnesses (`wast`) belong strictly
  in `[dev-dependencies]`.
- Pin Cargo dependencies to major versions only.
- Do not hyper-split the core engine into many small crates, and do not extract
  native engine/kernel primitives into guest WASM unnecessarily. Keep the
  native engine in `shoken`, CLI/app binaries in their app crates (`shojs`),
  and modular guest `.wasm` components under `wasm/<name>`.
- An unimplemented WebAssembly instruction or proposal must fail explicitly,
  never act as a no-op.
- Always delete dead code. Never hide obsolete code behind conditional
  compilation.
- Every semantic change carries a unit or integration test run by
  `cargo test --workspace`.
- Commit sequentially to `updates`; never amend commits; never create
  changelog files.
