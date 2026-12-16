# Official WebAssembly Core 3.0 specification tests

[tests/wasm_spec.rs](../wasm_spec.rs) executes the upstream WebAssembly Core
3.0 `.wast` corpus from `WebAssembly/spec` (`test/core/`).

Rather than vendoring `.wast` files into git, [manifest.txt](manifest.txt)
pins the upstream commit and canonical SHA-256 tree hash. On first test run,
[fetch.py](fetch.py) downloads, SHA-256-verifies, and caches the extracted
suite under `$XDG_CACHE_HOME/sho/wasm-spec/<tree_sha256>` (default
`~/.cache/sho/wasm-spec/<tree_sha256>`). Set `SHO_OFFLINE=1` to fail instead
of fetching on a cold cache.

All WebAssembly Core 3.0 `.wast` suites execute with zero deferred features
(only pure WAT text-lexer syntax tests are skipped). Non-Core-3.0 proposals
such as threads and stack switching fail fast at decode time
(`DecodeError::UnsupportedFeature`).

Upstream tests are licensed under the Apache License, Version 2.0 by the
WebAssembly Community Group.
