# Performance Ideas & A/B Experiment Backlog

Every optimization in `sho` follows a strict scientific loop:

1. **Hypothesize** — state a concrete mechanism and expected bottleneck.
2. **Probe & A/B test** — measure before and after on reproducible benchmarks
   (`cargo run --release --locked --example js_bench` plus targeted micro-probes)
   with identical workload, CPU governor, and semantic compliance gates
   (`js_compiled`, `test262`, `wasm_spec`).
3. **Integrate or discard** — keep only changes that measurably win without
   compromising correctness, W^X, or SFI isolation.

## Completed A/B Experiments (`js_bench`, warm times)

Measured with `cargo run --release --locked --example js_bench` on x86-64-v3
Linux:

| Benchmark | Baseline (`130c8c1`, 128-bit) | EXP-01 (`d5eced7`, 64-bit NaN-box + `Int50`) | EXP-02 (8-byte slots + `is_special_slot`) | EXP-01 vs Base |
| :--- | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 0.04 ms | 0.05 ms | 0.05 ms | ~flat |
| `numeric_loop_1m` | 42.72 ms | 33.72 ms | 33.39 ms | -21.1% |
| `recursive_fib_24` | 84.59 ms | 69.03 ms | 71.29–72.71 ms | -18.4% |
| `object_shapes_100k` | 24.07 ms | 22.73 ms | 22.34–23.10 ms | -5.6% |
| `array_map_filter_20k` | 13.18 ms | 9.27 ms | 9.56–9.78 ms | -29.7% |
| `closure_calls_100k` | 45.65 ms | 29.21 ms | 30.01–30.30 ms | -36.0% |
| `cyclic_gc_10k` | 15.29 ms | 11.96 ms | 11.82–12.16 ms | -21.8% |
| `eval_compile_unload_200` | 7.01 ms | 7.58 ms | 7.29–7.53 ms | +8.1% (compile-bound) |

- **EXP-01: 64-bit NaN-boxed `JsValue` with 50-bit biased `Int50` — KEPT (`d5eced7`)**
  - *Mechanism:* Shrunk `JsValue` from 16 bytes to 8 bytes (`#[repr(transparent)] struct JsValue(u64)`), keeping IEEE-754 `f64` completely unbiased (`bits < 0xFFF9_0000_0000_0000`, safely above x86-64's `0xFFF8_0000_0000_0000` QNaN) and packing 50-bit signed integers (`[-2^49, 2^49)`) at `>= 0xFFFC_0000_0000_0000` (`V_INT_BIAS = 0xFFFE_0000_0000_0000`).
  - *Result:* -18% to -36% warm latency across numeric, recursion, array, closure, and GC benchmarks with zero Test262 regressions (3,623 passed).
- **EXP-02: 8-byte `JsObject.slots` via GC-boxed `HeapObj::Accessor` — KEPT**
  - *Mechanism:* Replaced `Vec<PropertySlot>` (48B baseline / 24B post-EXP-01 per slot) with `Vec<JsValue>` (8B per slot), storing `(getter, setter)` out-of-line in `HeapObj::Accessor` (`TAG_ACCESSOR = 0xFFF9_0008`, adjacent to `TAG_EMPTY = 0xFFF9_0009`).
  - *A/B diagnostic finding:* Initial two-branch slot check (`as_accessor_ref()` then `!is_empty()`) regressed `object_shapes_100k` by +8.5% (22.97 ms → 25.05 ms). Placing `TAG_ACCESSOR` and `TAG_EMPTY` adjacent for a single-range `is_special_slot()` data fast path recovered `object_shapes_100k` to 22.34–23.10 ms.
  - *Result:* 6x smaller property slots vs Baseline (3x vs EXP-01) and flat 8-byte `JsValue` slot arrays ready for inline caches (`js_bench` CPU delta vs EXP-01 is within host load noise on single-object L1-hot loops).
- **PROBE-01: `wasm/js` `opt-level = 3` vs `opt-level = "s"` — DISCARDED (not a root cause)**
  - *Mechanism:* Rebuilt `sho_js.wasm` with `opt-level = 3` to test whether optimizing the guest runtime for size (`"s"`) caused the speed gap vs Node/V8.
  - *Result:* Bloated `sho_js.wasm` by +45% (580 KiB → 841 KiB) and shifted steady-state latency from **+11.5% regression** (`closure_calls_100k`: 23.43 ms → 26.13 ms) to **-15.2%** (`map_set_churn_20k`), with `numeric_loop_1m` and `recursive_fib_24` flat (+0.8% / +1.3%). Kept `opt-level = "s"`.
- **EXP-03: O(1) hash-indexed `Map`/`Set` — KEPT (`74c8e5c`)**
  - *Mechanism:* Added open-addressed `Vec<u32>` hash index alongside insertion-order `entries` in `MapData`/`SetData` (rebuilt on GC compaction and load-factor growth).
  - *Result:* `map_set_churn_20k` steady dropped `300.96 ms -> 20.65 ms` (14.6x in Layer B alone; `3.52 ms` / **85.4x** combined with T1).
- **EXP-04: ASCII `String` fast paths & zero-temp `op_add` — KEPT (`602bc69`)**
  - *Mechanism:* Byte-slice ASCII fast paths in `String.prototype.{slice,substring,indexOf,lastIndexOf}`, zero-clone `coerce_to_string_val`, and direct `String+String`/`String+Int50` formatting in `Runtime::op_add`.
  - *Result:* `string_concat_slice_20k` steady dropped `70.64 ms -> 38.92 ms` (1.82x in Layer B; `7.56 ms` / **9.34x** combined with T1).
- **EXP-05: Compile-time `ShapeId` templates for object literals — KEPT (`5aacfda`)**
  - *Mechanism:* Pre-intern static object-literal keys into a cached `ShapeId` at compile time (`js_rt_new_object_shape`) with pre-sized slot storage.
  - *Result:* `cyclic_gc_10k` steady dropped `12.26 ms -> 4.23 ms` (2.90x in Layer B; `1.19 ms` / **10.27x** combined with T1).
- **EXP-06: Inline `ShadowStack` frame enter/exit & zero-alloc `js_rt_call` — KEPT (`f134c36`)**
  - *Mechanism:* `#[repr(C)] ShadowStack` at offset 0 of `Runtime`, inline frame bump/pop in compiled JS, O(1) `pop_to`, and zero-alloc `js_rt_call` (`call_compiled_from_shadow`/`invoke_compiled_rooted`, `[JsValue; 8]` stack args) without double rooting.
  - *Result:* `recursive_fib_24` `34.85 -> 12.89 ms` (2.70x), `closure_calls_100k` `23.93 -> 11.26 ms` (2.13x), `poly_proto_access_50k` `34.50 -> 18.21 ms` (1.89x).
- **EXP-07: `sho` DIY T1 baseline JIT (`call_indirect` inline + out-of-line fuel/trap + `rel8` + virtual stack + `r14`/`r15` hot-local pinning + fused cmp+br) — KEPT (`b491341`, `254870f`, `cb585fe`)**
  - *Mechanism:* Replaced `src/compile.rs` memory-to-memory stack machine with inline WASM `call_indirect`, `PreserveAll` shared arena trampolines + out-of-line fuel stubs + backward `rel8` branches, 9-GPR `VSlot` operand cache, EH-safe loop-weighted `r14`/`r15` local pinning, fused compare+branch, immediate ALU/shift/mul folding, Memory32 SIB `disp32`, and parallel-move call args.
  - *Result (combined Step 1 + Step 2 vs `2b4785e`):* **5.26x** Layer-A raw WASM geomean (`wasm_numeric_loop_1m` **1.03x** of V8, `wasm_mem_sum_100k` **1.03x** of V8), **5.80x** steady JS geomean, **5.61x** warm JS geomean, and **3.91x** cold CLI geomean (`sho` beats Node on **17/18** cold CLI benchmarks, geomean **0.33x**).

## Quantified Root-Cause Ranking vs Node.js v26 (`doc/benchmark.md`)

Full 4-mode (`cold`, `warm`, `steady`, Layer-A `wasm`) + hardware `perf stat`/`perf record`
root-cause analysis lives in [benchmark.md](benchmark.md). Key measured findings
updating the backlog priorities below:

- **Hardware PMU finding:** `sho` runs at `3.26–5.36 IPC` with `0.05%–0.31%` branch
  misses — the gap vs V8 is **instruction count** (`28x–954x` more x86-64 instructions
  per iteration), not branch misprediction or cache stalls.
- **Layer-A raw WASM multiplier (`sho` JIT vs V8 WASM):** `3.57x–10.99x` on loops/fib/mem
  (`5.4x–5.8x` insns from `rbp`-relative spills + inline fuel stubs + unfused compare/branch),
  and **`41.81x` on `call_indirect`** (`58%` spent exiting JIT into Rust `rt_resolve_indirect`).
- **Newly uncovered Layer-B structural hotspots (all confirmed by `perf record`):**
  - `js_rt_call` allocates a `Vec<JsValue>` on `dlmalloc` on every JS call (`~10%` of
    `recursive_fib_24` and `closure_calls_100k`), plus double `ShadowStack` rooting in
    `call_value` + `invoke_compiled`.
  - `Map`/`Set` lack a hash index and linearly scan tombstoned `Vec<Option<...>>` (`92.5%`
    of `map_set_churn_20k`, `1,154x` slower than Node).
  - `String.prototype.{slice,substring,indexOf,lastIndexOf}` collect `&str` into `Vec<char>`
    on every call (`34%+` of `string_concat_slice_20k`, dropping IPC to `2.48`).
  - Object literals with static keys (`{ a: x }`) go through `js_rt_const_str` +
    `js_rt_set_elem` + `Interner::intern` SipHash + 0-cap `Vec` growth (`63.3%` of `cyclic_gc_10k`).
  - Top-level script scope bindings route through `js_rt_global_get`/`set` (`1.94x–1.96x`
    slower than function-local scope on identical loops/recursion).
  - 3-way inline binop expansion inflates `macro_nbody_f64` (25 lines of JS) to **141 KiB**
    of x86-64 machine code (>2x L1i).

## Banked Hypotheses — `sho` Native x86-64-v3 JIT (`src/compile.rs`, `src/x64.rs`)

1. **XMM operand-stack caching & `f64`-heavy T1 specialization**
   - `EXP-07` implemented GPR `VSlot` caching, `r14`/`r15` hot-local pinning,
     fused compare+branch, out-of-line fuel/trap stubs, shared trampolines,
     `rel8` backward branches, and inline `call_indirect`. Caching hot `f32`/`f64`
     values directly in `xmm0`–`xmm15` (and pinning hot `f64` locals) avoids
     `movq xmm, r` round-trips on FP-heavy WASM.
2. **Custom internal WASM-to-WASM calling convention**
   - `sho` owns 100% of emitted x86-64 code. Internal WASM calls do not need
     SysV C ABI constraints: pass scalar/float/`v128` args directly in registers,
     keep upper `xmm` callee-saved across internal calls, and translate to SysV
     only at `enter_jit` / `RUNTIME_HELPERS` boundaries.
3. **Immutable W^X Tier-2 optimizing JIT with atomic `funcref` swap**
   - Profile hot WASM functions via cheap RW counters (or sampling), recompile
     only hot functions through an optimizing SSA pass (constant folding, LICM,
     CSE, linear-scan register allocation, hoisted fuel checks), and swap their
     `funcref` table entry atomically with zero W^X flips and zero SMP TLB
     shootdowns.
4. **PC-indexed side tables vs inline patchpoints (A/B probe)**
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
   - `recursive_fib_24` (~70 ms) and `closure_calls_100k` (~30 ms) spend most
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
5. **Fast `ShapeTable` lookup & compact `HeapSlot` / `ObjectKind` boxing**
   - Replace linear `Shape.props` scans with a small open-addressed hash table
     once a shape exceeds ~8 properties, box cold `ObjectKind` payloads
     (`GeneratorData`, `PromiseData`, `MapData`, `SetData`) out of the inline
     `HeapObj` enum so every `Heap.slots` entry shrinks dramatically, and keep
     hot fields (`shape`, `proto`, `slots` pointer) packed in one cache line.
6. **Direct WASM `i32`/`f64` unboxed local specialization for hot JS loops**
   - For functions with purely numeric loop induction variables (`for (let i = 0; i < N; i++)`),
     keep `i` and loop accumulators in raw WASM `i64`/`f64` locals instead of
     bouncing through `ShadowStack` linear memory on every iteration.
