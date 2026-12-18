# Performance ideas

Open optimization hypotheses for `shoken` and `wasm/js`. Each change follows
an A/B loop: state a concrete bottleneck, measure before and after using
[benchmark.md](benchmark.md), and keep only changes that win without relaxing
correctness, W^X, or SFI isolation.

## Native x86-64-v3 JIT and Cranelift backend (`src/compile/`, `src/cranelift/`)

1. **Background/OSR tier-up.** Compile hot dynamic modules on a worker thread
   or at hot loop back-edges so single-call long loops promote mid-loop without
   blocking execution.

## JavaScript engine (`wasm/js/src/`)

1. **Lazy per-function compilation.** Parse cold function bodies to source
   ranges and emit small stubs that compile AST -> WASM -> x86-64 on first
   invocation, avoiding upfront codegen for unused functions.
2. **Compiler scratch arena allocator.** Complement `SmallSlabAlloc` with a
   dedicated bump/arena allocator for short-lived AST, IR, and Wasm-emit
   compiler scratch allocations in `shomado_js.wasm`.
3. **TLS/HTTPS streaming fast path and small-packet TCP/HTTP runtime tuning.**
   Eliminate remaining IPC/copy overhead on TLS/HTTPS streams and further trim
   per-request `ClientRequest` / `ServerResponse` / `IncomingMessage` JS object
   overhead on `http_keepalive_rps` and `tcp_ping_pong_rtt`.
