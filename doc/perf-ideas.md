# Performance ideas

Open optimization hypotheses for `shoken` and `wasm/js`. Each change follows
an A/B loop: state a concrete bottleneck, measure before and after using
[benchmark.md](benchmark.md), and keep only changes that win without relaxing
correctness, W^X, or SFI isolation.

## Native x86-64-v3 JIT (`src/compile.rs`, `src/x64.rs`)

1. **XMM operand-stack caching and `f64` local pinning.** Cache hot `f32`/`f64`
   values in `xmm0`–`xmm15` and pin hot float locals to avoid `movq`
   round-trips on FP-heavy WASM.
2. **Custom internal WASM calling convention.** Pass scalar, float, and `v128`
   arguments directly in registers across internal WASM calls, translating to
   the SysV C ABI only at `enter_jit` and `RUNTIME_HELPERS` boundaries.
3. **Immutable W^X Tier-2 optimizing JIT.** Profile hot WASM functions via
   cheap RW counters, recompile hot functions with an SSA pass (constant
   folding, LICM, CSE, linear-scan register allocation, hoisted fuel checks),
   and swap `funcref` table entries atomically without W^X flips or SMP TLB
   shootdowns.
4. **PC-indexed side tables vs inline patchpoints.** Extend the zero-cost
   `TryTableEntry` side-table pattern to profiling, safepoints, and OSR
   metadata; benchmark indirect RW feedback tables against inline patchpoints
   before introducing code patching.
5. **Ping-pong dynamic `WxArena`.** Bump-allocate small dynamic WASM modules
   from a shared arena to avoid per-`eval` `mmap`/`mprotect` syscalls.

## JavaScript engine (`wasm/js/src/`)

1. **Inline caches for property access.** Allocate per-callsite RW feedback
   slots holding `(expected_shape_id, slot_index)` so compiled JS-to-WASM
   loads and stores `obj.slots[slot_index]` inline on a shape hit without
   exiting to `js_rt_get_prop` or `js_rt_set_prop`.
2. **Direct WASM-to-WASM JS call fast path.** Bypass `js_rt_call` ->
   `call_value` -> `invoke_compiled` on monomorphic and self-recursive JS
   calls with inline shadow-stack frame bumps.
3. **Unboxed WASM locals and outlined binop slow paths.** Keep non-captured
   numeric locals and loop induction variables in raw WASM `i64`/`f64` locals,
   fuse comparison + branch, and outline cold 3-way binop slow paths to shrink
   L1i footprint on FP-heavy functions.
4. **Top-level global lexical cells.** Cache top-level script lexical bindings
   in direct cells instead of routing every access through `js_rt_global_get`
   and `js_rt_global_set`.
5. **Lazy per-function compilation.** Parse cold function bodies to source
   ranges and emit small stubs that compile AST -> WASM -> x86-64 on first
   invocation, avoiding upfront codegen for unused functions.
6. **Dense unboxed numeric arrays.** Specialize dense numeric arrays into raw
   `Vec<i32>` or `Vec<f64>` storage, transitioning to `Vec<JsValue>` on
   non-numeric writes.
7. **Shape hash index and cold `ObjectKind` boxing.** Add an open-addressed
   hash table on `Shape.props` above ~8 keys and box cold `ObjectKind`
   payloads out of the inline `HeapObj` enum so hot object headers stay in one
   cache line.
8. **Zero-copy `Buffer` and HTTP parser fast paths.** Route `Buffer` slices
   and HTTP/1.1 header parsing directly over shared linear-memory buffers to
   minimize copies between `sho.ring_enter` completions and JS handlers.
9. **Pre-compiled or snapshotted Node builtins.** Pre-compile or snapshot
   `globals.js` and lazy `node:*` bundles at build time to remove the
   remaining ~18 ms parse/emit/JIT startup floor on `shojs`.
10. **Custom guest Wasm arena allocator.** Replace `dlmalloc` for short-lived
    AST, IR, Wasm-emit, and compiler scratch allocations in `shomado_js.wasm`
    with an arena/bump allocator (profiling showed `dlmalloc` taking 15–25% of
    CPU time on short runs).
