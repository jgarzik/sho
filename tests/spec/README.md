# Official WebAssembly Core 3.0 specification tests

This directory contains official upstream WebAssembly Core 3.0 `.wast`
specification test suites from `WebAssembly/spec` (`main` branch), executed by
[tests/wasm_spec.rs](../wasm_spec.rs):

- `test/core/*.wast`
- `test/core/bulk-memory/*.wast`
- `test/core/multi-memory/*.wast`

Deferred Core 3.0 proposals (WasmGC, v128 SIMD, Memory64, and Exception
Handling) fail fast in `sho`'s decoder (`DecodeError::UnsupportedFeature`) and
are explicitly tracked as skipped until Milestone 2.

Upstream tests are licensed under the Apache License, Version 2.0 by the
WebAssembly Community Group.
