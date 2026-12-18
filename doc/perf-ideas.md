# Performance ideas

Open optimization hypotheses for `shoken` and `wasm/js`. Each change follows
an A/B loop: state a concrete bottleneck, measure before and after using
[benchmark.md](benchmark.md), and keep only changes that win without relaxing
correctness, W^X, or SFI isolation.

## Native x86-64-v3 JIT and Cranelift backend (`src/compile/`, `src/cranelift/`)

1. **Fast `call_indirect` dispatch.** Inline or streamline the table bounds and
   type check in `call_indirect` (`wasm_call_indirect_100k` is `0.04x` of V8)
   and avoid redundant `clif_delta` indirection when caller and callee share
   Tier-2 ABI.
2. **Hand-emitted Cranelift import stubs.** Emit fixed PIC x86-64 import
   dispatch stubs directly instead of running Cranelift's full egraph/regalloc
   pipeline per imported `js_rt_*` helper during dynamic `WASM_CTL_OPTIMIZE_MODULE`.
3. **Ping-pong dynamic `WxArena`.** Bump-allocate small dynamic WASM modules
   from a shared arena to avoid per-`eval` `mmap`/`mprotect` syscalls.
4. **Background/OSR tier-up.** Compile hot dynamic modules on a worker thread
   or at hot loop back-edges so single-call long loops promote mid-loop without
   blocking execution.

## JavaScript engine (`wasm/js/src/`)

1. **Loop-invariant property-shape and slot-pointer CSE.** Hoist repeated
   `obj_ptr`, shape, and `PropSlots` base checks across consecutive property
   reads and writes on the same `const` object in a basic block or inner loop
   (targeting `macro_nbody_f64` and `object_shapes_100k`).
2. **Inline `Map`/`Set` hash lookups and fast generator/promise frames.**
   Specialize `Map.prototype.{get,set,has,delete}` and `Set.prototype.*` on
   intact prototypes and pool short-lived generator/promise records (targeting
   `map_set_churn_20k`, `gen_iter_for_of_20k`, and `promise_microtask_5k`).
3. **Top-level global lexical cells.** Cache top-level script lexical bindings
   in direct cells instead of routing every access through `js_rt_global_get`
   and `js_rt_global_set`.
4. **Lazy per-function compilation.** Parse cold function bodies to source
   ranges and emit small stubs that compile AST -> WASM -> x86-64 on first
   invocation, avoiding upfront codegen for unused functions.
5. **Dense unboxed numeric arrays.** Specialize dense numeric arrays into raw
   `Vec<i32>` or `Vec<f64>` storage, transitioning to `Vec<JsValue>` on
   non-numeric writes.
6. **Shape property hash index.** Add an open-addressed hash table on
   `Shape.props` for medium shape-mode objects (~8–64 keys) to avoid linear
   property scans below the `DictProps` transition threshold.
7. **Custom guest Wasm arena allocator.** Replace `dlmalloc` for short-lived
   AST, IR, Wasm-emit, and compiler scratch allocations in `shomado_js.wasm`
   with an arena/bump allocator.
8. **TLS/HTTPS streaming fast path and small-packet TCP/HTTP runtime tuning.**
   Eliminate remaining IPC/copy overhead on TLS/HTTPS streams (deferred from
   plain TCP/HTTP/FS tuning) and further trim per-request `ClientRequest` /
   `ServerResponse` / `IncomingMessage` JS object overhead on `http_keepalive_rps`
   and `tcp_ping_pong_rtt`.
