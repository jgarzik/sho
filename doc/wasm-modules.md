# Parallel `sho-kit` WASM module guide (`html`, `css`, `dom`)

This guide lets an agent or contributor build a standalone `sho-kit` `.wasm`
module (`wasm/html`, `wasm/css`, or `wasm/dom`) independently on a parallel
track and return with a drop-in crate ready to check in. Follow
`wasm/unicode` and `wasm/regexp` as live reference implementations.

## Crate layout and dependencies

Create a standalone crate under `wasm/<name>/` (not a member of the root Cargo
workspace; add `"wasm/<name>"` to `exclude` in root `Cargo.toml` on check-in):

```toml
[workspace]

[package]
name = "sho-<name>"
version = "0.1.0"
edition = "2024"
description = "Sandboxed pure-Rust <summary> component for sho"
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

- **Zero Cargo dependencies on `wasm32-unknown-unknown`** by default: pure
  Rust, zero C/C++/`*-sys` crates.
- Native host tests (`[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`)
  may reference peer `wasm/*` crates by path (see `wasm/regexp/Cargo.toml`
  linking `sho-unicode`).
- **Zero ambient host imports:** pure parsers, style engines, and tree stores
  do not import `sho.ring_enter`. Only peer `sho-kit` imports (for example,
  `#[link(wasm_import_module = "dom")]`) are allowed when cross-linking.

## WebAssembly ABI conventions

`sho-lib` links peer `sho-kit` `.wasm` modules inside one `Store` with isolated
linear memories and shared fuel (`DomainSpec::linked_modules`). Follow these
rules so every module links cleanly and stays compatible with both JIT and
build-time `sho::aot`:

- **Core 1.0 scalar exports:** Export `#[unsafe(no_mangle)] pub extern "C" fn`
  functions taking and returning `i32`/`i64` only, prefixed by module name
  (`dom_*`, `html_*`, `css_*`). Do not require WasmGC or Component Model ABI
  types at the module boundary.
- **Explicit staging buffers:** Pass strings/byte slices through bounded
  staging buffers inside the module's linear memory (for example,
  `*_stage_reset(kind, len) -> i32`, `*_stage_push_bytes(kind, ptr, len)` or
  scalar/word chunk pushes), or export a `*_alloc`/`*_dealloc` linear-memory
  slice allocator. Never dereference raw pointers across linear memories.
- **Opaque handles with reclamation:** Represent documents, stylesheets, and
  parsed results as non-zero `u32`/`i32` handles backed by an arena with a
  free-list (`Vec<Option<T>>` + `free_list`), exposing explicit `*_free(h)` and
  `*_live_count()` exports (see `RegExpStore` in `wasm/regexp/src/lib.rs`).
- **Never panic on untrusted input:** Enforce explicit byte, node-count, and
  nesting-depth caps. Return negative error codes (`-1`, etc.) and expose
  `*_last_error_len()` / `*_last_error_byte(idx)` so callers retrieve
  structured diagnostics without trapping the domain.
- **Clean Rust library API:** Expose idiomatic Rust types and functions via
  the `rlib` target alongside the `extern "C"` WASM ABI so host unit tests and
  fuzzers can exercise the engine directly without going through FFI. `wasm/js`
  likewise builds as `["cdylib", "rlib"]` and provides a generic host extension
  interface (`wasm/js/src/ext.rs`) with opaque host objects, host functions,
  property hooks, cross-graph GC tracing/finalization, and script checkpoints.

## Parallel track specifications

Each module below is designed so three agents can build `wasm/dom`,
`wasm/html`, and `wasm/css` simultaneously without blocking on each other.

### 1. `wasm/dom` (arena DOM tree and mutation store)

- **Scope:** Core arena-backed DOM tree (`Document`, `DocumentType`, `Element`,
  `Text`, `Comment`, `DocumentFragment`), namespace support (HTML, SVG,
  MathML), string/tag/attribute interning, and tree operations:
  - Creation and attributes: `create_document`, `create_element_ns`,
    `create_text`, `create_comment`, `set_attr`, `get_attr`, `remove_attr`,
    `has_attr`, `attr_count`.
  - Hierarchy and mutation: `append_child`, `insert_before`, `remove_child`,
    `replace_child`, `clone_node` (shallow/deep), `parent`, `first_child`,
    `last_child`, `prev_sibling`, `next_sibling`, `text_content`.
  - Cycle and depth guards: reject ancestor-insertion cycles and excessive
    nesting explicitly; reclaim freed subtrees cleanly.
  - Deterministic serialization: HTML/tree-dump serializer (html5lib tree
    format) for golden testing.
- **Out of scope:** JavaScript wrapper identity, `EventTarget` JS callbacks,
  and Web IDL bindings (those live in a separate binding layer).
- **WASM ABI prefix:** `dom_*`.

### 2. `wasm/html` (WHATWG HTML5 tokenizer and tree builder)

- **Scope:** Pure-Rust [WHATWG HTML](https://html.spec.whatwg.org/multipage/parsing.html)
  tokenizer and tree construction state machine:
  - Full HTML5 tokenizer states, named and numeric character references,
    `<script>`/`<style>`/`<textarea>`/`<title>` RAWTEXT/RCDATA rules, and
    UTF-8/BOM handling.
  - Full tree construction insertion modes, active formatting elements
    (adoption agency algorithm), foster parenting, foreign content
    (SVG/MathML tag and attribute case adjustments), quirks/limited-quirks
    mode detection, `<template>` contents, and fragment parsing.
  - Explicit script pause points (yield control back to caller at `</script>`
    when parsing incrementally) without assuming a JS engine is linked.
- **Parallel decoupling (`HtmlSink`):** Emit tree-construction mutations
  through an internal Rust `HtmlSink` trait (defaulting to an in-memory tree
  recorder for standalone tests and serialization). Expose both a standalone
  `html_parse_*` API (returning a serialized tree/op stream) and an optional
  `dom`-linked sink adapter so `wasm/html` develops and tests completely
  independently of `wasm/dom`.
- **Tests:** Run against upstream `html5lib-tests` tokenizer and
  tree-construction fixtures (via hash-locked fetch or embedded unit cases)
  plus malformed/deeply-nested fuzz inputs.
- **WASM ABI prefix:** `html_*`.

### 3. `wasm/css` (CSS Syntax 3, Selectors 4, cascade, computed values)

- **Scope:** Pure-Rust CSS engine implementing:
  - [CSS Syntax Level 3](https://www.w3.org/TR/css-syntax-3/) tokenizer and
    parser (`@media`, `@supports`, `@import`, `@keyframes`, qualified rules,
    declarations, `!important`, spec error recovery).
  - [Selectors Level 4](https://www.w3.org/TR/selectors-4/) parser,
    specificity calculation, and matcher (type, universal, `#id`, `.class`,
    attribute selectors with `=`/`~=`/`|=`/`^=`/`$=`/`*=` and `i`/`s` flags,
    combinators ` `, `>`, `+`, `~`, pseudo-classes `:root`, `:empty`,
    `:first-child`, `:last-child`, `:nth-child(An+B)`, `:not()`, `:is()`,
    `:where()`, `:has()`).
  - Cascade and computed styles: origin/specificity/source-order resolution,
    inheritance, initial/inherit/unset/revert keywords, custom properties
    (`--*` / `var()`), and typed value parsing (lengths, colors, display,
    position, flexbox/grid/box properties needed by `wasm/layout`).
- **Parallel decoupling (`DomQuery`):** Match selectors against an abstract
  Rust `DomQuery` trait (tag/namespace, id, class list, attribute lookup,
  parent/prev-sibling/next-sibling traversal, element state flags). Use a
  lightweight mock DOM in unit tests so `wasm/css` develops independently of
  `wasm/dom`, and provide a thin `dom_*` WASM import adapter for integration.
- **Tests:** CSS Syntax error-recovery cases, Selectors 4 specificity and
  matching fixtures, cascade/inheritance/custom-property tests, and malformed
  stylesheet fuzz inputs.
- **WASM ABI prefix:** `css_*`.

## Check-in checklist

Before returning with a completed `wasm/<name>/` module, verify every item:

1. **Formatting and strict lints (both host and `wasm32`):**

```bash
nice cargo fmt --manifest-path wasm/<name>/Cargo.toml --check
nice cargo clippy --manifest-path wasm/<name>/Cargo.toml --locked --all-targets -- -D warnings
nice cargo clippy --manifest-path wasm/<name>/Cargo.toml --locked --target wasm32-unknown-unknown --release -- -D warnings
```

2. **Native unit tests:**

```bash
nice cargo test --manifest-path wasm/<name>/Cargo.toml --locked
```

3. **Release `.wasm` build and `sho` runtime smoke test:**

```bash
nice cargo build --manifest-path wasm/<name>/Cargo.toml --target wasm32-unknown-unknown --release --locked
```

   Verify the emitted `sho_<name>.wasm` decodes, validates, instantiates, and
   executes end-to-end on `sho::Engine`/`Store` (exercising normal inputs,
   handle reclamation, malformed-input error codes, and fuel exhaustion).
4. **No workspace regressions:** Do not modify `sho` core or `sho-cli` unless
   explicitly integrating the new module; leave `git status` clean of scratch
   artifacts and commit sequentially on `updates` with a detailed message.
