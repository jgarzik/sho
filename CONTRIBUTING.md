# Contributing to sho

Welcome to `sho`. This project values small, idiomatic Rust, strict
semantics, explicit failure on unimplemented features, and zero unnecessary
abstractions.

## Prerequisites

- Linux on an `x86-64-v3` CPU (AVX2, BMI1, BMI2, LZCNT, TZCNT, POPCNT).
- Rust 1.96 or newer with the `wasm32-unknown-unknown` target installed:

```bash
rustup target add wasm32-unknown-unknown
```

## Build and test workflow

Use `nice` for local builds and tests so interactive work stays responsive:

```bash
nice cargo fmt --check
nice cargo fmt --manifest-path wasm/js/Cargo.toml --check
nice cargo clippy --release --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/js/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/js/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
nice cargo test --manifest-path wasm/js/Cargo.toml --locked
nice cargo test --locked
nice cargo test --release --locked
nice cargo build --release --locked
```

`cargo test` runs unit tests (LEB128, decoder, validator, x86-64 instruction
encoding, memory/trap guards, runtime/fuel/host contracts, capability tables,
and SMP kernel scheduling), compile-fail encapsulation doctests, and
end-to-end integration tests that compile `wasm/js` to
`wasm32-unknown-unknown` and execute JavaScript inside the JIT sandbox.
`cargo test --manifest-path wasm/js/Cargo.toml --locked` runs the native
ECMAScript subset compliance unit tests for `wasm/js`.

## Engineering rules

- **Target only x86-64-v3 Linux.** Do not add cross-OS or cross-architecture
  portability layers.
- **Pure Rust with minimal dependencies.** Do not add C, C++, native build
  crates (`cc`, `cmake`, `bindgen`), or external Rust WebAssembly crates.
  Pin dependencies to major versions only.
- **Fail fast on missing features.** An unimplemented WebAssembly opcode or
  proposal must return an explicit error, never act as a no-op.
- **Test every semantic change.** Pure functions get focused unit tests;
  runtime, trap, IPC, SMP, and guest behaviors get integration tests under
  `tests/`.
- **Keep docs current.** Update affected documentation in the same commit
  as the code change. Follow 78–80 column wrapping and sentence-case
  headings.
- **Commit cleanly on `updates`.** Use small, logical, bisectable commits
  that each build and pass all checks. Never amend commits. Never create
  changelog files; git history is the changelog.
