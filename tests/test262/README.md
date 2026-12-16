# Hash-locked TC39 Test262 compliance suite

`sho` validates its compiled JS-to-WASM engine (`wasm/js`) against a pinned
commit of upstream [`tc39/test262`](https://github.com/tc39/test262) without
vendoring upstream test sources into git.

## Layout

- `manifest.txt` pins the upstream repository, commit SHA, extracted harness
  and test directory prefixes, expected `.js` file count, and canonical
  SHA-256 tree hash.
- `fetch.py` downloads the pinned archive into
  `$XDG_CACHE_HOME/sho/test262/<tree_sha256>` (default
  `~/.cache/sho/test262/<tree_sha256>`), verifies the canonical tree hash
  under an exclusive `flock`, and atomically renames the verified directory
  into place.
- `tests/test262.rs` parses Test262 YAML frontmatter (`negative`, `flags`
  including `async` via `$DONE`, `features`, `includes`), runs each test inside
  an isolated `sho` domain on the compiled JS-to-WASM engine, reports
  `passed / failed / skipped / unsupported` counts separately (plus optional
  per-directory breakdown via `SHO_TEST262_STATS=1`), enforces zero unexpected
  failures on gated directories, and guards a monotonic overall pass floor.

## Running

```sh
cargo test --release --locked --test test262 -- --nocapture
```

To fail closed instead of fetching from GitHub in offline environments:

```sh
SHO_OFFLINE=1 cargo test --release --locked --test test262
```
