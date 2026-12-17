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
  including `async` via `$DONE` and `module`, `features`, `includes`), runs the
  full standard ECMA-262 corpus (`test/language`, `test/built-ins`, and curated
  `test/intl402`, excluding Stage <4 proposals) across pooled `shoken` worker
  domains (resetting the JS runtime cleanly per test with opt-in `$262` hooks
  and ES module / dynamic-import fixture registration), reports
  `passed / failed / skipped / unsupported` counts and pass percentage (with
  optional per-bucket stats via `SHO_TEST262_STATS=1` and prefix filtering via
  `SHO_TEST262_FILTER=<prefix>`), enforces zero unexpected failures on gated
  directories, and gates a >=90% overall pass rate and monotonic pass floor.

## Running

```sh
cargo test --release --locked --test test262 -- --nocapture
```

To fail closed instead of fetching from GitHub in offline environments:

```sh
SHO_OFFLINE=1 cargo test --release --locked --test test262
```
