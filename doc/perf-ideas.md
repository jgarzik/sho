# Performance Ideas & A/B Experiment Backlog

Every optimization in `sho` follows a strict scientific loop:

1. **Hypothesize** — state a concrete mechanism and expected bottleneck.
2. **Probe & A/B test** — measure before and after on reproducible benchmarks
   (`cargo run --release --locked --example js_bench` plus targeted micro-probes)
   with identical workload, CPU governor, and semantic compliance gates
   (`js_compiled`, `test262`, `wasm_spec`).
3. **Integrate or discard** — keep only changes that measurably win without
   compromising correctness, W^X, or SFI isolation.

## Baseline (`130c8c1`, 128-bit `JsValue`, 48-byte `PropertySlot`)

Measured with `cargo run --release --locked --example js_bench`:

| Benchmark | `sho` cold | `sho` warm | `node -e` |
| :--- | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 1.03 ms | 0.04 ms | 20.29 ms |
| `numeric_loop_1m` | 46.12 ms | 42.72 ms | 29.26 ms |
| `recursive_fib_24` | 90.97 ms | 84.59 ms | 21.11 ms |
| `object_shapes_100k` | 25.53 ms | 24.07 ms | 27.26 ms |
| `array_map_filter_20k` | 16.76 ms | 13.18 ms | 24.14 ms |
| `closure_calls_100k` | 45.75 ms | 45.65 ms | 21.03 ms |
| `cyclic_gc_10k` | 16.68 ms | 15.29 ms | 20.93 ms |
| `eval_compile_unload_200` | 8.76 ms | 7.01 ms | 18.33 ms |

## Active Experiments (In Progress)

- **EXP-01: 64-bit NaN-boxed `JsValue` with 50-bit biased `Int50`**
  - *Hypothesis:* Shrinking `JsValue` from 16 bytes to 8 bytes doubles L1/L2
    cache density across `ShadowStack`, `Array`, `Map`, `Set`, `JsEnv`, and
    `GeneratorData`, halves slot copy traffic, and adds inline 50-bit signed
    integer (`[-2^49, 2^49)`) arithmetic, comparisons, and bitwise ops without
    biasing or canonicalizing `f64` on x86-64.
  - *Status:* Implementing and A/B testing on `updates`.
- **EXP-02: 8-byte `JsObject.slots` via GC-boxed accessor pairs**
  - *Hypothesis:* Moving `PropertySlot::Accessor { getter, setter }` out-of-line
    into a GC-managed `HeapObj::Accessor` shrinks every object property slot from
    48 bytes (`PropertySlot` enum) to 8 bytes (`JsValue`), cutting object heap
    footprint and GC scan bandwidth ~6x.
  - *Status:* Implementing and A/B testing as a separate commit on `updates`.

## Banked Hypotheses — `sho` Native x86-64-v3 JIT (`src/compile.rs`, `src/x64.rs`)

1. **Single-pass operand-stack & local register cache (Winch/Liftoff style)**
   - `src/compile.rs` currently emits memory-to-memory `rbp`-relative spills on
     nearly every WASM instruction. Keeping top-of-stack operands and hot locals
     in scratch GPRs (`rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8`–`r11`), spare
     callee-saved GPRs (`r14`, `r15`), and `xmm0`–`xmm15` (flushing on joins and
     calls) is the highest-leverage speedup for both WASM and JS.
2. **Custom internal WASM-to-WASM calling convention**
   - `sho` owns 100% of emitted x86-64 code. Internal WASM calls do not need
     SysV C ABI constraints: pass scalar/float/`v128` args directly in registers,
     keep `r14`/`r15` and upper `xmm` callee-saved across internal calls, and
     translate to SysV only at `enter_jit` / `RUNTIME_HELPERS` boundaries.
3. **Register-file "L0 cache" probes (creative/unconventional)**
   - Probe pinning hot per-domain pointers or top-of-shadow-stack slots in
     otherwise-unused architectural registers (`r14`, `r15`, `xmm8`–`xmm15`, or
     `ymm` lanes with `vzeroupper` discipline at host exits). Also A/B-verify
     any exotic register-file ideas before rejecting or accepting them on data.
4. **Control-flow layout, `rel8` branches, and shared arena trampolines**
   - Borrow proven patterns from `armemu` T1: emit `rel8` short branches for
     tight local jumps, keep cold slow-path/trap/fuel stubs out-of-line after
     the hot loop body for better fall-through prediction and L1 I-cache
     density, and embed shared slow-path trampolines inside `CodeArena` for
     compact RIP-relative calls.
5. **Immutable W^X Tier-2 optimizing JIT with atomic `funcref` swap**
   - Profile hot WASM functions via cheap RW counters (or sampling), recompile
     only hot functions through an optimizing SSA pass (constant folding, LICM,
     CSE, linear-scan register allocation, hoisted fuel checks), and swap their
     `funcref` table entry atomically with zero W^X flips and zero SMP TLB
     shootdowns.
6. **PC-indexed side tables vs inline patchpoints (A/B probe)**
   - Extend the zero-cost `TryTableEntry` side-table pattern to profiling,
     safepoints, and OSR metadata; if ever testing inline NOP patchpoints for
     single-branch flips, benchmark SMP/W^X/I-cache cost head-to-head against
     indirect RW feedback tables.

## Banked Hypotheses — `wasm/js` Engine (`wasm/js/src/`)

1. **Inline RW-memory monomorphic/polymorphic Inline Caches (ICs)**
   - Allocate a per-callsite feedback slot in linear memory holding
     `(expected_shape_id, slot_index)` (V8 Feedback Vector / CacheIR style).
     Compiled JS-to-WASM checks `obj.shape == expected_shape` inline and loads
     or stores `obj.slots[slot_index]` directly without calling `js_rt_get_prop`
     or `js_rt_set_prop`. Target: `object_shapes_100k`.
2. **Direct WASM-to-WASM JS call fast path**
   - `recursive_fib_24` (84.6 ms) and `closure_calls_100k` (45.7 ms) spend most
     of their time crossing `js_rt_call` → Rust `call_value` → `invoke_compiled`
     → `call_indirect`. A monomorphic/self-recursive direct WASM call fast path
     with inline shadow-stack frame bump (or register-passed args) should yield
     a multi-x speedup on call-heavy JS.
3. **Lazy per-function JS compilation**
   - Parse cold function bodies to source byte ranges and emit tiny stubs that
     compile `AST → WASM → x86-64` on first invocation, avoiding upfront codegen
     for unused functions in large scripts without adding a JS bytecode
     interpreter.
4. **Dense unboxed numeric array storage (`PackedI32` / `PackedF64`)**
   - Specialize dense numeric arrays into raw `Vec<i32>` / `Vec<f64>` backing
     buffers (transitioning to `Vec<JsValue>` on non-numeric write) for
     higher cache density and SIMD auto-vectorization.
5. **Fast `ShapeTable` lookup & hot/cold `JsObject` split**
   - Replace linear `Shape.props` scans with a small open-addressed hash table
     once a shape exceeds ~8 properties, and keep hot fields (`shape`, `proto`,
     `slots` pointer) packed in the first cache line of `JsObject`.
6. **Direct WASM `i32`/`f64` unboxed local specialization for hot JS loops**
   - For functions with purely numeric loop induction variables (`for (let i = 0; i < N; i++)`),
     keep `i` and loop accumulators in raw WASM `i64`/`f64` locals instead of
     bouncing through `ShadowStack` linear memory on every iteration.
