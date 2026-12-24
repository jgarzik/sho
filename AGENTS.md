# Agent guide

Follow [CONTRIBUTING.md](CONTRIBUTING.md); it applies to agents unchanged.
Read [DESIGN.md](DESIGN.md) before changing architecture,
[doc/roadmap.md](doc/roadmap.md) before selecting next work,
[doc/document-engine.md](doc/document-engine.md) before modifying
`wasm/{dom,html,css}`, [doc/visual-pipeline.md](doc/visual-pipeline.md) before
modifying `wasm/{gfx,layout,font,image,raster}`, and
[doc/wasm-modules.md](doc/wasm-modules.md) before building new standalone
`shomado` `.wasm` modules.

Rules that are easy to miss:

- The CPU target is `>= x86-64-v3` only (no cross-architecture portability
  layers). The current OS backend is Linux 6.6+ (`io_uring`), with native
  Windows `IOCP + RIO` support planned later without lowest-common-denominator
  portability wrappers.
- Prefer minimal pure-Rust dependencies and justify every added crate with
  engineering data. Never add C, C++, `*-sys`/native-build crates, or external
  WASM runtimes. `shoken` uses `libc` plus pure-Rust `cranelift-codegen` /
  `cranelift-frontend` for optimizing x86-64-v3 AOT and Tier-2 compilation;
  `shomado` (`wasm/*`) modules default to zero dependencies on `wasm32`.
  Pure-Rust app crates (such as `clap` or audited TLS/crypto) belong in
  `shojs`/`websho`; test harnesses (`wast`) belong strictly in
  `[dev-dependencies]`.
- Pin Cargo dependencies to major versions only.
- Do not hyper-split the core engine into many small crates, and do not extract
  native engine/kernel primitives into guest WASM unnecessarily. Keep the
  native WASM/IO engine in `shoken`, the native x86-64-v3 JS engine in
  `sho-js`, CLI/app binaries in their app crates (`shojs`, `websho`), and
  modular guest `.wasm` components under `wasm/<name>`.
- An unimplemented WebAssembly instruction or proposal must fail explicitly,
  never act as a no-op.
- Always delete dead code. Never hide obsolete code behind conditional
  compilation.
- Enforce repository architecture guardrails (checked in CI):
  - Shared wire contracts live in `wasm/abi` (`sho-abi`) and `wasm/http`
    (`sho-http`); never duplicate ring, broker, SHCP, DOM, or HTTP/1.1
    constants/parsers across crates.
  - Zero `use super::*` in non-test code; use explicit minimal imports.
  - Zero raw `.shadow.push(` calls outside `sho-js/src/gc/` and
    `sho-js/src/runtime/mod.rs`; use `Runtime::root_push` / `ShadowScope`.
  - Every `unsafe` block and `unsafe impl` must carry an accurate
    `// SAFETY:` comment (`-D clippy::undocumented_unsafe_blocks`).
  - Keep non-generated, non-test source files focused and ideally under
    2,000 lines; document new abstractions in `DESIGN.md` or `doc/` before
    adding features over ~1,000 lines.
- Every semantic change carries a unit or integration test run by
  `cargo test --workspace`. Name tests after the behavior or subsystem
  invariant under test (never after review rounds, phases, tracks, or dates),
  keep regression tests next to their owning subsystem, and share guest WASM
  builders via `tests/common/mod.rs`.
- Commit sequentially to `updates`; never amend commits; never create
  changelog files.
