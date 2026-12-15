# Official WebAssembly specification tests

This directory contains pinned upstream `.wast` specification test suites
executed by [tests/wasm_spec.rs](../wasm_spec.rs):

- Core 2.0 (`test/core/*.wast`): from `WebAssembly/spec` (`wg-2.0` branch).
- Tail-call (`return_call.wast`, `return_call_indirect.wast`): from
  `WebAssembly/tail-call` (`main` branch).
- Multi-memory (`multi-memory/*.wast`): from `WebAssembly/spec` (`main` branch,
  `test/core/multi-memory`).

Upstream tests are licensed under the Apache License, Version 2.0 by the
WebAssembly Community Group.
