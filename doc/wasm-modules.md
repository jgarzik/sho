# Standalone `shomado` WASM module guide

This guide describes how to build a standalone `shomado` `.wasm` component
under `wasm/<name>/` (such as `layout`, `fetch`, `storage`, `streams`, or
`crypto`) so it drops cleanly into `shoken`. Use `wasm/dom`, `wasm/html`,
`wasm/css`, `wasm/unicode`, and `wasm/regexp` as live reference
implementations; see [document-engine.md](document-engine.md) for the
implemented `dom`/`html`/`css` ABI.

## Crate layout and dependencies

Create a standalone crate under `wasm/<name>/` (not a member of the root Cargo
workspace; add `"wasm/<name>"` to `exclude` in root `Cargo.toml` and
`"/wasm/<name>/target"` to `.gitignore` on check-in):

```toml
[workspace]

[package]
name = "shomado-<name>"
version = "0.1.0"
edition = "2024"
description = "Sandboxed pure-Rust <summary> component for shomado"
license = "GPL-3.0-only"
publish = false

[lib]
crate-type = ["cdylib", "rlib"]

[profile.release]
opt-level = "s"
lto = true
codegen-units = 1
panic = "abort"
strip = "symbols"
```

Dependency rules:

- **Zero external Cargo dependencies on `wasm32-unknown-unknown`** by default:
  pure Rust, zero C/C++/`*-sys` crates. Internal zero-dependency shared
  contract crates (`wasm/abi`, `wasm/guest`, `wasm/http`) may be referenced by
  path when sharing ring, DOM, staging, or HTTP/1.1 wire contracts.
- Native host builds
  (`[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`) may reference
  peer `wasm/*` crates by path (see `wasm/html/Cargo.toml` and
  `wasm/css/Cargo.toml` linking `shomado-dom`, or `wasm/regexp/Cargo.toml`
  linking `shomado-unicode`).
- **Zero ambient host imports:** pure parsers, style/layout engines, and tree
  stores do not import `sho.ring_enter`. Only peer `shomado` imports (for
  example, `#[link(wasm_import_module = "dom")]`) are allowed when
  cross-linking.

## WebAssembly ABI conventions

`shoken` links peer `shomado` `.wasm` modules inside one `Store` with isolated
linear memories and shared fuel (`DomainSpec::linked_modules` or
`Imports::add_instance`). Follow these rules so every module links cleanly and
stays compatible with both JIT and build-time `shoken::aot`:

- **Core 1.0 scalar exports:** Export `#[unsafe(no_mangle)] pub extern "C" fn`
  functions taking and returning `i32`/`i64` only, prefixed by module name
  (`dom_*`, `html_*`, `css_*`, `layout_*`, `rx_*`, `u_*`). Do not require
  WasmGC or Component Model ABI types at the module boundary.
- **Symmetric 64-bit word staging:** Exchange UTF-8/binary payloads through
  bounded module-local staging buffers using `*_stage_reset`, `*_push_u64`,
  `*_pull_u64`, and `*_read_len` (optionally alongside single-byte `*_stage`
  and `*_byte` helpers). Never dereference raw pointers across linear memories.
- **Generational `i64` handles with reclamation:** Represent every dynamically
  allocated cross-module resource (DOM nodes, compiled RegExps, stylesheets,
  parsers) as a strictly positive `i64` generational handle packing a 31-bit
  non-zero generation above a 32-bit dense slot index:
  `(generation << 32) | slot_index`, with `generation in 1..=0x7fff_ffff`.
  Reserve `0` for null/absent and negative `i64`/`i32` values for module-defined
  ABI error codes (for example, `shomado-regexp` uses `ERR_INVALID_HANDLE = -1`,
  `ERR_LIMIT = -2`, `ERR_SYNTAX = -3`, `ERR_INVALID_ARG = -4`, while
  `sho_abi::dom::DomError` uses `Stale = -1`, `Hierarchy = -2`, `Limit = -3`,
  `Missing = -4`, `Invalid = -5`). Enforce an explicit `MAX_HANDLES` cap on
  both live handles and backing slot capacity, validate generation and slot on
  every lookup and free, and **never wrap generations** (permanently retire
  slots that reach `0x7fff_ffff` instead of recycling them). Expose explicit
  `*_free(h: i64)` and `*_live_count()` exports, and use typed Rust newtypes
  (`RegExpHandle`, `NodeId`) internally. Static read-only table indices (such
  as Unicode property IDs) may stay compact `u16`/`i32` values, provided every
  ABI narrowing conversion uses fallible `u16::try_from` / `usize::try_from`
  rather than truncating `as`. See `wasm/regexp/src/arena.rs` (`GenArena<T>`)
  for the zero-dependency reference implementation reusable by new `shomado`
  components without breaking module memory isolation. Note that `wasm/css`
  currently allocates monotonic `i64` stylesheet handles rather than
  `GenArena<T>`.
- **Never panic on untrusted input:** Enforce explicit byte, handle-count,
  node-count, recursion-depth, quantifier, cache-size, and work-step budgets.
  Return negative error codes distinct from normal non-match/empty results,
  and expose `*_error_len()` / `*_error_u64(off)` (or `*_last_error_*`) for
  structured diagnostics without trapping the domain.
- **Zero `thread_local!` in native `rlib` APIs:** Place guest `thread_local!`
  instances, staging buffers, and `#[unsafe(no_mangle)] pub extern "C"` exports
  exclusively in `#[cfg(target_arch = "wasm32")] mod abi;` (matching
  `wasm/dom`, `wasm/html`, `wasm/css`, `wasm/unicode`, and `wasm/regexp`).
  Native `rlib` consumers must use idiomatic Rust APIs with explicitly owned
  state (`Dom`, `RegExpStore`) or direct pure queries (`shomado_unicode::*`)
  and split read/write traits (`DomRead`, `DomMut`), with zero TLS or
  emulated WASM marshalling.

## Check-in checklist

Before committing a new `wasm/<name>/` module, verify every item:

1. **Formatting and strict lints (both host and `wasm32`):**

```bash
nice cargo fmt --manifest-path wasm/<name>/Cargo.toml --check
nice cargo clippy --manifest-path wasm/<name>/Cargo.toml --locked --all-targets -- -D warnings -D clippy::undocumented_unsafe_blocks
nice cargo clippy --manifest-path wasm/<name>/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings -D clippy::undocumented_unsafe_blocks
```

2. **Native unit tests:**

```bash
nice cargo test --manifest-path wasm/<name>/Cargo.toml --locked
```

3. **Release `.wasm` build and `shoken` runtime smoke test:**

```bash
nice cargo build --manifest-path wasm/<name>/Cargo.toml --target wasm32-unknown-unknown --release --locked
```

   Verify the emitted `shomado_<name>.wasm` decodes, validates, instantiates,
   and executes end-to-end on `shoken::Engine` / `Store` (exercising normal
   inputs, handle reclamation, malformed-input error codes, DoS budgets, and
   fuel exhaustion), add `wasm/<name>` to `tools/check.py` (which drives both
   local checks and CI) and to the `rust-cache` workspace list in
   `.github/workflows/rust.yml`.
4. **No workspace regressions:** Leave `git status` clean of scratch artifacts
   and commit sequentially on `updates` with a detailed message.
