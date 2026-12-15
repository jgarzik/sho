# Official WebAssembly Core 3.0 specification tests

[tests/wasm_spec.rs](../wasm_spec.rs) executes the upstream WebAssembly Core
3.0 `.wast` corpus from `WebAssembly/spec` (`test/core/`).

Rather than vendoring `.wast` files into git, [manifest.txt](manifest.txt)
pins the upstream commit and canonical SHA-256 tree hash. On first test run,
[fetch.py](fetch.py) downloads, SHA-256-verifies, and caches the extracted
suite under `$XDG_CACHE_HOME/sho/wasm-spec/<tree_sha256>` (default
`~/.cache/sho/wasm-spec/<tree_sha256>`). Set `SHO_OFFLINE=1` to fail instead
of fetching on a cold cache.

Deferred Core 3.0 proposals fail fast in `sho`'s decoder
(`DecodeError::UnsupportedFeature`) and are skipped until implemented (see
[doc/roadmap.md](../../doc/roadmap.md)).

Upstream tests are licensed under the Apache License, Version 2.0 by the
WebAssembly Community Group.
