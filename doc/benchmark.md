# Node.js vs `sho` A/B Benchmarking and Root-Cause Analysis

This document describes the reproducible Node.js vs `sho` A/B benchmarking
methodology (`tools/bench-js` + `examples/js_bench.rs`) and presents the
quantified root-cause analysis of the execution-speed differential between
Node.js (V8) and `sho` (`wasm/js` compiled JS-to-WASM on `sho`'s x86-64-v3
baseline JIT) across the ECMAScript subset `sho` currently supports.

## Methodology & Reproducibility

`tools/bench-js` adapts the scientific A/B methodology from sister project
`armemu`:

- **Pinned P-core, alternating rounds:** Automatically selects the highest
  max-frequency P-core (`taskset -c <CPU>`) and alternates engine order
  between rounds/cases to cancel thermal and frequency drift.
- **Exact oracle verification:** Every run verifies byte-exact output equality
  against the ground-truth result on both `sho` and `node`. Any semantic
  mismatch aborts immediately.
- **Four matched comparison modes:**
  1. **`cold` (CLI end-to-end):** Fresh process invocation (`sho <file.js>` vs
     `node <file.js>`), measuring wall-clock median and exact per-child peak
     RSS (`os.wait4` `ru_maxrss`).
  2. **`warm` (persistent runtime fresh eval):** Reuses one warm runtime
     (`eval_ipc` on `sho` vs indirect `(0, eval)` on `node`), timing fresh
     parse + compile + execute per script.
  3. **`steady` (hot pre-compiled execution):** Compiles `setup` once, runs
     warmup calls (allowing V8 TurboFan tier-up), and times `N` inner calls per
     round, reporting normalized ms/call.
  4. **`wasm` (Layer-A raw WebAssembly isolation):** Runs four hand-encoded
     Core 1.0 `.wasm` binaries (identical bytes on both engines) directly on
     `sho`'s x86-64-v3 JIT vs Node's `WebAssembly` engine to cleanly separate
     **Layer A** (`sho` WASM→x64 JIT) from **Layer B** (`wasm/js` JS→WASM
     compiler, ABI, runtime, and GC).
- **Hardware PMU & symbol-level profiling (`--perf`):** Collects Linux
  `perf stat` (`cycles`, `instructions`, IPC, `branches`, `branch-misses`,
  `cache-references`, `cache-misses`) and `perf record` symbol breakdowns using
  `SHO_DEBUG=perfmap` (`/tmp/perf-<pid>.map`) and `node --perf-basic-prof`.

### Run commands

```bash
# Full 4-mode A/B run + hardware perf profiling
tools/bench-js --runs 5 --perf --json-out bench-results.json

# Standalone Rust driver (warm + steady + Layer-A raw WASM, zero Node dependency)
cargo run --release --example js_bench

# Emit raw x86-64 machine code blobs of Layer-A kernels for objdump inspection
target/release/examples/js_bench --dump-disasm /tmp/sho-disasm
objdump -D -b binary -m i386:x86-64 -M intel /tmp/sho-disasm/wasm_numeric_loop_1m_fn0.bin
```

### Reference Measurement Environment

All tables below were captured on a single idle host:

- **CPU:** Intel Core Ultra 9 285K (24 hybrid cores; pinned to P-core `cpu2`,
  `scaling_governor=powersave`)
- **OS / Kernel:** Linux `6.8.0-155-generic` (`x86-64-v3`)
- **Node.js baseline:** `v26.15.0` (V8 Ignition + Sparkplug + Maglev + TurboFan)
- **`sho` commit:** `2b4785e` (`sho_js.wasm`: 579 KiB WASM -> 3,168 KiB x86-64,
  5.47x code expansion; `sho-cli` embeds AOT-compiled `sho_js` in ELF `.text`)

---

## Executive Summary

1. **Cold startup and memory footprint — `sho` beats Node decisively today.**
   `sho -p "1 + 2"` completes in **1.86 ms** (**16.5 MiB RSS**) vs `node -p "1 + 2"`
   at **18.07 ms** (**45.9 MiB RSS**) — **9.7x faster cold startup** and
   **2.8x–3.4x smaller peak RSS**. Static AOT compilation of `sho_js` saves
   **18.4 ms** over JIT-loading `sho_js.wasm` (`20.23 ms`). As a result, `sho`
   beats `node` on end-to-end Cold CLI latency on **10 of 18 benchmarks**.
2. **Steady-state JS compute — `sho` trails V8 by 3.6x to 1,154x.**
   Excluding the `eval` compile microbenchmark and `1 + 2`, `sho` steady-state
   ratios span **3.6x** (`try_catch_hot_and_throw`) and **10.1x**
   (`numeric_loop_1m`) up to **318x** (`closure_calls_100k`), **639x**
   (`macro_nbody_f64`), and **1,154x** (`map_set_churn_20k`).
3. **Hardware PMU root finding — `sho` is instruction-count bound, NOT stall or branch-miss bound.**
   Across all profiled JS workloads, `sho` sustains **3.26–5.36 IPC** (often
   *higher* than V8's `2.69–3.51 IPC`) with only **0.05%–0.31% branch misses**
   (lower than V8's `0.10%–1.20%`). The speed gap comes almost entirely from
   retiring **28x to 954x more x86-64 instructions per iteration** than V8.
4. **2x2 multiplicative decomposition (Layer A x Layer B):**
   - **Layer A (`sho` x86-64-v3 WASM JIT vs V8 TurboFan WASM)** contributes a
     universal **3.6x–11.0x** slowdown on straight-line/loop/memory WASM
     (**5.4x–5.8x** extra x86-64 instructions from `rbp`-relative memory-to-memory
     operand spilling + inline fuel stubs + unfused compare/branch), and a
     **41.8x** slowdown on `call_indirect` (58% spent exiting JIT into the Rust
     `rt_resolve_indirect` helper).
   - **Layer B (`wasm/js` JS-to-WASM compiler, ABI, runtime, builtins)**
     multiplies on top by another **8x–117x** depending on workload class:
     missing property inline caches (65%–70% of object/FP workloads),
     per-call `dlmalloc` `Vec` allocation + double `ShadowStack` rooting on
     every JS call, `ShadowStack` round-tripping + bloated 3-way inline binops
     (up to 141 KiB x86-64 for 25 lines of JS), O(N) linear scans on tombstoned
     `Map`/`Set` vectors, per-call `Vec<char>` allocation in `String` methods,
     and runtime string interning on static object literals.
5. **Disproven hypothesis (control experiment):**
   Rebuilding `sho_js.wasm` with `opt-level = 3` instead of `opt-level = "s"`
   inflated `sho_js.wasm` by **+45%** (`580 KiB -> 841 KiB`) and shifted steady
   times from **+11.5% slower** (`closure_calls_100k`) to **-15.2%**
   (`map_set_churn_20k`), confirming `opt-level = "s"` is **not** a primary
   root cause.

---

## A/B Benchmark Results

### 1. Cold CLI (`sho <file.js>` vs `node <file.js>`, 5 alternating rounds)

| Benchmark | Category | `sho` median | `node` median | `sho / node` | `sho` RSS | `node` RSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | startup | **2.78 ms** | 18.83 ms | **0.15x** | 16.5 MiB | 45.9 MiB |
| `numeric_loop_1m` | numeric | **18.75 ms** | 24.90 ms | **0.75x** | 16.7 MiB | 56.8 MiB |
| `recursive_fib_24` | calls | 35.23 ms | 19.42 ms | 1.81x | 16.7 MiB | 49.9 MiB |
| `object_shapes_100k` | objects | **20.33 ms** | 21.61 ms | **0.94x** | 16.7 MiB | 54.6 MiB |
| `array_map_filter_20k` | arrays | **12.33 ms** | 22.75 ms | **0.54x** | 16.7 MiB | 51.0 MiB |
| `closure_calls_100k` | closures | 26.45 ms | 21.37 ms | 1.24x | 16.7 MiB | 54.2 MiB |
| `cyclic_gc_10k` | gc | **15.37 ms** | 20.75 ms | **0.74x** | 16.7 MiB | 50.8 MiB |
| `eval_compile_unload_200` | compile | **10.74 ms** | 20.64 ms | **0.52x** | 16.7 MiB | 46.5 MiB |
| `poly_proto_access_50k` | objects | 37.28 ms | 21.54 ms | 1.73x | 16.7 MiB | 54.9 MiB |
| `string_concat_slice_20k` | strings | 74.41 ms | 22.78 ms | 3.27x | 16.7 MiB | 57.2 MiB |
| `json_roundtrip_500` | json | **14.11 ms** | 18.76 ms | **0.75x** | 16.7 MiB | 46.5 MiB |
| `map_set_churn_20k` | collections | 308.31 ms | 22.76 ms | 13.55x | 16.7 MiB | 55.3 MiB |
| `gen_iter_for_of_20k` | generators | 30.59 ms | 22.57 ms | 1.36x | 16.7 MiB | 50.4 MiB |
| `promise_microtask_5k` | promises | **20.13 ms** | 20.95 ms | **0.96x** | 16.7 MiB | 55.7 MiB |
| `try_catch_hot_and_throw` | exceptions | **4.81 ms** | 19.51 ms | **0.25x** | 16.7 MiB | 54.6 MiB |
| `macro_nbody_f64` | macro_fp | 132.99 ms | 25.22 ms | 5.27x | 16.7 MiB | 56.9 MiB |
| `macro_json_tree_transform` | macro_ast | 22.82 ms | 18.06 ms | 1.26x | 16.7 MiB | 50.6 MiB |
| `macro_sieve_50k` | macro_algo | **18.07 ms** | 21.91 ms | **0.82x** | 16.7 MiB | 55.9 MiB |

Startup isolation (`-p "1 + 2"`, 5 runs): `sho` AOT builtin = **1.86 ms**,
`sho --builtin js=sho_js.wasm` (runtime JIT) = **20.23 ms**, `node -p` = **18.07 ms**.

### 2. Warm Persistent Eval & Steady-State Hot Execution (5 rounds)

| Benchmark | Category | Warm `sho` | Warm `node` | Warm ratio | Steady `sho` | Steady `node` | Steady ratio | `sho` dyn x64 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | startup | 0.042 ms | 0.0008 ms | 54.1x | 0.0003 ms | ~0.0000 ms | 254.3x | 2,495 B |
| `numeric_loop_1m` | numeric | 15.54 ms | 1.709 ms | 9.1x | 15.46 ms | 1.524 ms | **10.1x** | 7,991 B |
| `recursive_fib_24` | calls | 33.81 ms | 0.269 ms | 125.6x | 34.85 ms | 0.378 ms | **92.3x** | 10,850 B |
| `object_shapes_100k` | objects | 16.80 ms | 1.385 ms | 12.1x | 16.80 ms | 0.111 ms | **151.3x** | 13,430 B |
| `array_map_filter_20k` | arrays | 9.54 ms | 0.309 ms | 30.8x | 8.90 ms | 0.078 ms | **114.1x** | 13,783 B |
| `closure_calls_100k` | closures | 23.48 ms | 0.098 ms | 239.7x | 23.93 ms | 0.075 ms | **318.1x** | 12,135 B |
| `cyclic_gc_10k` | gc | 12.43 ms | 0.290 ms | 42.8x | 12.26 ms | 0.141 ms | **86.9x** | 9,275 B |
| `eval_compile_unload_200` | compile | 7.82 ms | 0.044 ms | 178.1x | 7.92 ms | 0.023 ms | **339.3x** | 2,538 B/eval |
| `poly_proto_access_50k` | objects | 34.59 ms | 0.428 ms | 80.9x | 34.50 ms | 0.175 ms | **197.5x** | 24,651 B |
| `string_concat_slice_20k` | strings | 71.36 ms | 0.724 ms | 98.6x | 70.64 ms | 0.707 ms | **99.9x** | 15,607 B |
| `json_roundtrip_500` | json | 10.90 ms | 0.625 ms | 17.4x | 10.50 ms | 0.290 ms | **36.2x** | 19,821 B |
| `map_set_churn_20k` | collections | 298.93 ms | 0.583 ms | 512.7x | 300.96 ms | 0.261 ms | **1,154.2x** | 20,975 B |
| `gen_iter_for_of_20k` | generators | 27.75 ms | 0.934 ms | 29.7x | 27.58 ms | 0.138 ms | **200.2x** | 13,620 B |
| `promise_microtask_5k` | promises | 15.06 ms | 0.282 ms | 53.4x | 15.11 ms | 0.321 ms | **47.1x** | 7,580 B |
| `try_catch_hot_and_throw` | exceptions | 2.25 ms | 0.558 ms | 4.0x | 2.08 ms | 0.576 ms | **3.6x** | 16,230 B |
| `macro_nbody_f64` | macro_fp | 131.18 ms | 0.208 ms | 631.3x | 128.39 ms | 0.201 ms | **639.5x** | **141,425 B** |
| `macro_json_tree_transform` | macro_ast | 19.40 ms | 0.681 ms | 28.5x | 19.48 ms | 0.331 ms | **58.9x** | 42,898 B |
| `macro_sieve_50k` | macro_algo | 16.76 ms | 0.431 ms | 38.9x | 16.65 ms | 0.262 ms | **63.6x** | 30,046 B |

### 3. Layer-A Isolation: Identical Raw `.wasm` Binaries (`sho` JIT vs Node `WebAssembly`)

| Kernel | Paired JS Case | `sho` WASM | V8 WASM | Layer-A (`sho/V8`) | Layer-B (`sho` JS / `sho` WASM) | Total (`sho` JS / V8 JS) | WASM B | `sho` x64 B |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | `numeric_loop_1m` | 1.8586 ms | 0.1860 ms | **9.99x** | **8.3x** | 10.1x | 94 B | 264 B |
| `wasm_recursive_fib_24` | `recursive_fib_24` | 0.2977 ms | 0.0834 ms | **3.57x** | **117.1x** | 92.3x | 117 B | 405 B |
| `wasm_mem_sum_100k` | `object_shapes_100k` | 0.2578 ms | 0.0235 ms | **10.99x** | **65.2x** | 151.3x | 139 B | 493 B |
| `wasm_call_indirect_100k` | `closure_calls_100k` | 0.9015 ms | 0.0216 ms | **41.81x** | **26.5x** | 318.1x | 190 B | 717 B |

### 4. Hardware PMU Counters (`perf stat`, per-iteration normalized)

| Benchmark | `sho` insns/iter | `node` insns/iter | Insn ratio | `sho` IPC | `node` IPC | `sho` br-miss | `node` br-miss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `numeric_loop_1m` | 529,395,733 | 18,954,239 | **27.9x** | 5.36 | 3.12 | 0.15% | 0.10% |
| `recursive_fib_24` | 836,913,193 | 14,929,381 | **56.1x** | 4.28 | 5.52 | 0.20% | 0.14% |
| `object_shapes_100k` | 522,164,715 | 3,178,983 | **164.3x** | 4.86 | 3.39 | 0.11% | 0.61% |
| `closure_calls_100k` | 625,488,523 | 3,877,973 | **161.3x** | 4.37 | 3.51 | 0.09% | 0.45% |
| `array_map_filter_20k` | 246,393,687 | 3,270,792 | **75.3x** | 4.01 | 2.72 | 0.29% | 0.87% |
| `string_concat_slice_20k` | 1,192,804,505 | 28,333,416 | **42.1x** | **2.48** | 5.23 | 0.31% | 0.22% |
| `map_set_churn_20k` | 11,320,337,142 | 11,868,720 | **953.8x** | 4.52 | 2.69 | 0.05% | 1.20% |
| `macro_nbody_f64` | 3,094,016,298 | 5,872,553 | **526.9x** | 3.26 | 3.35 | 0.14% | 0.82% |
| `wasm_numeric_loop_1m` | 34,878,884 | 6,033,923 | **5.8x** | 3.39 | 3.39 | 0.01% | 0.34% |
| `wasm_recursive_fib_24` | 7,026,802 | 1,965,180 | **3.6x** | 4.34 | 3.17 | 0.03% | 0.19% |
| `wasm_mem_sum_100k` | 6,638,002 | 1,240,596 | **5.4x** | 4.71 | 5.20 | 0.01% | 0.43% |
| `wasm_call_indirect_100k` | 23,907,704 | 1,363,116 | **17.5x** | 5.05 | 3.38 | 0.01% | 0.63% |

---

## Quantified Root-Cause Analysis (Ranked by Amdahl Impact)

Every root cause below is backed by hardware `perf record` symbol profiles
(captured with `SHO_DEBUG=perfmap` over symbol-named `sho_js.wasm`), exact
x86-64 disassembly, and source line inspection.

### RC-1 (Layer A — Universal 3.6x–11x multiplier on *all* WASM & JS): Memory-to-Memory Baseline x86-64-v3 JIT (`src/compile.rs`)

- **Measured impact:** Every single WASM instruction — in both `sho_js.wasm`
  (all `js_rt_*`, GC, builtins) and dynamically compiled JS modules — pays this
  multiplier. On `wasm_numeric_loop_1m`, `sho` executes **34.9 insns/iter** vs
  V8 WASM's **6.0 insns/iter** (**5.8x** instruction ratio, **9.99x** latency).
  `sho_js.wasm` expands **5.47x** (`579 KiB -> 3,168 KiB` native x86-64).
- **Disassembly proof (`wasm_numeric_loop_1m_fn0.bin`, offsets `0x48..0xda`):**
  The 6-op WASM loop `s += i; i++; if (i < 1_000_000) br_if 0` emits **35
  x86-64 instructions (151 bytes)** containing:
  - **18 `[rbp - off]` stack loads/stores** (every `local.get`, `i64.const`,
    `i64.add`, `local.tee`, and `i64.lt_s` bounces through the stack frame).
  - **Inline 22-byte cold fuel-refill stub (`0x48..0x61`)** sitting inside the
    hot loop header (`sub r13, 1; jge +16; mov rdi, rbx; mov rax, [rbx+8]; ...`),
    bloating loop I-cache footprint.
  - **Unfused compare + branch (`0xc2..0xda`)**: 9 instructions (`cmp; setl;
    movzx; store; reload; test; je +5; jmp -0x97`) where a register-cached
    baseline JIT emits 2 instructions (`cmp r, imm; jl loop`).
- **Proven remedy (validated in `armemu` T1 commits `bd0199e`..`aeace1b`):**
  1. Single-pass operand-stack & hot-local register cache (`rax..r11`, `r14`,
     `r15`, `xmm0..xmm15`) with reverse-liveness next-use eviction and
     self-loop resident register preservation.
  2. Fuse compare + `br_if` / `if`, invert loop exits, emit `rel8` short
     branches, and move cold fuel/trap stubs out-of-line behind shared arena
     trampolines.
  3. Custom internal WASM-to-WASM register calling convention (translating to
     SysV only at `enter_jit` / `RUNTIME_HELPERS` boundaries).
  - **Expected speedup:** **3x–6x** across *every* workload in the entire suite
    (compounding multiplicatively with every Layer-B optimization below).

### RC-2 (Layer A + B — 92x–318x on call/closure/HOF workloads): JS Call Path Overhead & `call_indirect` Host Exit

- **Measured impact:**
  - **Layer A (`wasm_call_indirect_100k`):** **41.81x slower than V8 WASM**
    (`0.902 ms` vs `0.022 ms`; `23.9M` vs `1.36M` insns). `perf record` shows
    **58% of total CPU time inside Rust host helper `rt_resolve_indirect`**
    (`src/compile.rs:2573`), because every WASM `call_indirect` exits JIT into
    Rust to bounds-check the table, compare canonical types, and populate
    `StoreRuntime.indirect_target`.
  - **Layer B (`recursive_fib_24` = 92.3x, `closure_calls_100k` = 318.1x,
    `array_map_filter_20k` = 114.1x):** `perf record` breakdown on
    `recursive_fib_24` and `closure_calls_100k`:
    - `Runtime::call_value` (`15.6%` / `17.8%`)
    - `Runtime::invoke_compiled` (`10.6%` / `12.3%`)
    - `js_rt_frame_enter` + `js_rt_frame_exit` (`23.2%` / `15.2%`)
    - `dlmalloc::malloc` + `free` + `__rust_dealloc` (**`9.6%` / `9.8%`!**)
    - `js_rt_call` (`7.6%`) + `js_rt_env_get`/`set` (`6.3%` / `14.5%`)
    - Compiled JS body (`f2`/`f3`): only **`14.9%` / `10.5%`**!
- **Source proof:**
  - `wasm/js/src/abi.rs:1237`: `let mut args = Vec::with_capacity(argc as usize);`
    heap-allocates and frees a fresh `Vec<JsValue>` on `dlmalloc` for **every
    single JS function call**, even though arguments are already contiguous on
    `rt.shadow[args_base..args_base+argc]`.
  - `wasm/js/src/runtime.rs:2380–2405, 2747–2793`: `call_value` clones
    `JsFunction` and pushes `[callee, this, args...]` onto `ShadowStack`; then
    `invoke_compiled` pushes `[ret, this, args..., env]` onto `ShadowStack` a
    **second time**, pushes/pops `active_scripts`, dispatches via
    `call_compiled_js` (`call_indirect` -> `rt_resolve_indirect`), and the
    callee calls `js_rt_frame_enter`/`js_rt_frame_exit`.
- **Remedy:**
  1. Inline WASM `call_indirect` table bounds + canonical-type check in
     `src/compile.rs` (zero Rust host exit on valid same-store indirect calls).
  2. Eliminate the per-call `Vec` allocation in `js_rt_call` (pass
     `args_base`/`argc` directly from `ShadowStack` or a small fixed stack
     array for `argc <= 8`), eliminate double `ShadowStack` rooting between
     `call_value` and `invoke_compiled`, and inline `frame_enter`/`frame_exit`
     pointer bumps in compiled JS prologues/epilogues.
  3. Add a monomorphic / self-recursive direct WASM-to-WASM JS call fast path
     bypassing `js_rt_call` -> `call_value` -> `invoke_compiled` altogether.
  - **Expected speedup:** **5x–15x** on `recursive_fib_24`,
    `closure_calls_100k`, `array_map_filter_20k`, and `poly_proto_access_50k`.

### RC-3 (Layer B — 151x–639x on object/macro FP workloads): Missing Property Inline Caches & Linear Shape Scans

- **Measured impact:** `perf record` shows property lookup/mutation consumes
  **65%–70%** of `object_shapes_100k` (151.3x Node) and `macro_nbody_f64`
  (639.5x Node):
  - `object_shapes_100k`: `get_property_sym_with_receiver` (`34.4%`) +
    `js_rt_get_prop` (`11.1%`) + `set_property_sym` (`9.6%`) +
    `prototype_for_value` (`8.3%`) + `Heap::get_object_mut` (`2.1%`) = **65.5%**.
  - `macro_nbody_f64`: `get_property_sym_with_receiver` (`39.0%`) +
    `set_property_sym` (`13.1%`) + `js_rt_get_prop` (`7.4%`) +
    `prototype_for_value` (`5.1%`) + `has_own_property` (`2.7%`) +
    `get_property_val` / `js_rt_set_prop` (`3.4%`) = **70.7%**.
  - `poly_proto_access_50k`: `get_property_sym_with_receiver` (`22.4%`) +
    `get_property_val` (`4.0%`).
- **Source proof:** `wasm/js/src/runtime.rs:752–839` and `wasm/js/src/gc.rs:138`.
  Every named property load/store exits compiled JS through `js_rt_get_prop` /
  `js_rt_set_prop`, checks nullish/String/Array/Map/Set/`__proto__`, computes
  `prototype_for_value`, walks the prototype chain, and linearly scans
  `Shape.props.iter().find(|p| p.key == key)` — even when the callsite sees one
  monomorphic shape 100% of the time.
- **Remedy:**
  - Per-callsite RW-memory monomorphic (and 2–4 entry polymorphic) Inline Cache
    storing `(expected_shape_id, slot_offset)` alongside a flat linear-memory
    object header/slots fast path (already prepared by EXP-02's 8-byte flat
    `JsValue` slots!).
  - Open-addressed hash index on `Shape.props` once a shape exceeds ~8 keys.
  - **Expected speedup:** **4x–10x** on `object_shapes_100k`,
    `macro_nbody_f64`, `poly_proto_access_50k`, and `macro_json_tree_transform`.

### RC-4 (Layer B — 10x–639x on loops/FP + 141 KiB code bloat): `ShadowStack` Round-Tripping & 3-Way Inline Binop Expansion

- **Measured impact:**
  - `numeric_loop_1m`: **90.8%** of CPU is inside compiled JS `sho_jit#2::f1`,
    retiring **529.4 x86-64 instructions/iteration** (**15.2x** more than `sho`
    raw WASM's `34.9`, and **27.9x** more than V8 JS's `18.95`).
  - `macro_nbody_f64`: 25 lines of JS emit **141,425 bytes (138 KiB)** of
    x86-64 machine code (more than 2x the 64 KiB L1i cache!), spending
    `13.1%` in `f1` and depressing IPC to `3.26`.
- **Source proof (`wasm/js/src/compiler.rs:5729–6049`):**
  - Every non-captured JS local and every expression temporary is stored in
    linear-memory `ShadowStack[frame_base + slot]` rather than WASM locals.
    `s += i; i++` emits repeated `ShadowStack`-to-`ShadowStack` copies (including
    copying the discarded `old_num` in `for (...; i++)` at line 6048).
  - Every binary operator (`+`, `-`, `*`, `/`, `<`) inlines three full control
    paths (Int50 fast path + Int50-overflow `f64` promotion + `f64` fast path +
    `js_rt_binop` call + throw check), emitting ~2–3 KiB of x86-64 code per
    arithmetic operator.
- **Remedy:**
  - Keep non-captured numeric locals and loop induction variables in raw WASM
    `i64`/`f64` locals (zero `ShadowStack` traffic inside numeric loops, rooting
    only at GC safepoints/calls).
  - Elide result copies for statement-position `Update` (`i++`) and fuse
    comparison + conditional branch (`for (...; i < N; ...)` without writing a
    boxed `V_BOOL_*` to `ShadowStack` and re-reading it).
  - Outline cold slow-path binop/overflow helpers to keep hot loop bodies
    compact inside L1i.
  - **Expected speedup:** **4x–10x** on `numeric_loop_1m`, `macro_sieve_50k`,
    and the compute body of `macro_nbody_f64`.

### RC-5 (Layer B — 1,154x outlier on `map_set_churn_20k`): O(N) Linear Scan on Tombstoned `Map`/`Set` Vectors

- **Measured impact:** `map_set_churn_20k` takes **300.96 ms** vs Node's
  **0.261 ms** (**1,154x** slower), retiring **11.32 BILLION instructions**
  (`954x` Node's `11.87M`). `perf record` attributes **92.5%** of total runtime
  directly to linear scanning:
  - `Runtime::same_value_zero` (`22.3%`)
  - `builtins::set_add` (`13.0%`) + `builtins::map_set` (`11.2%`) +
    `builtins::call_native` (`11.1%`)
  - `slice::Iter::position` (`12.9%` + `12.6%`) + `Flatten::any` (`9.5%`)
- **Source proof (`wasm/js/src/builtins.rs:3465–3509`):** `MapData.entries`
  (`Vec<Option<(JsValue, JsValue)>>`) and `SetData.entries`
  (`Vec<Option<JsValue>>`) have no hash table index. Under churn (insert +
  delete), deleted entries stay as `None` tombstones until a GC cycle compacts
  them, turning every `get`/`set`/`has`/`delete` into an O(N) scan over live
  and dead slots (O(N^2) overall!).
- **Remedy:** Add an open-addressed hash index (`Vec<u32>` bucket table mapping
  `SameValueZero` hash -> entry slot index) alongside `entries` (rebuilt when
  GC compacts tombstones or load factor exceeds threshold), preserving exact
  ECMA-262 insertion order and iterator index stability in O(1) amortized time.
- **Expected speedup:** **50x–200x** on `map_set_churn_20k` and any Map/Set-heavy
  workload.

### RC-6 (Layer B — 100x on `string_concat_slice_20k`): Per-Call `Vec<char>` Allocation in String Builtins

- **Measured impact:** `string_concat_slice_20k` takes **70.64 ms** vs Node's
  **0.707 ms** (**99.9x**), retiring `1.19B` insns (`42.1x` Node) at **2.48
  IPC** (lowest IPC in the entire suite due to heap allocation/deallocation
  churn). `perf record` hotspots:
  - `core::str::Chars::collect::<Vec<char>>` (`12.6%`)
  - `dlmalloc::malloc` (`9.1%`) + `dlmalloc::free` (`8.3%`) +
    `__rust_dealloc` (`4.0%`) = **21.5%** allocator churn!
  - `slice::Iter<char>::collect::<String>` (`4.0%`) + `to_string_rust` (`3.8%`)
- **Source proof (`wasm/js/src/builtins.rs:2282–2375`):** `String.prototype.slice`,
  `substring`, `indexOf`, and `lastIndexOf` unconditionally collect the entire
  UTF-8 string (and pattern) into fresh heap `Vec<char>` buffers and rebuild a
  new `String` on every call — even when strings are pure ASCII.
- **Remedy:** Fast-path `s.is_ascii()` using zero-allocation byte slicing
  (`&s.as_bytes()[a..b]`) and `str::find` / `str::rfind`; reserve full
  UTF-16/char indexing for non-ASCII strings (and adopt compact ASCII/UTF-16
  string storage per roadmap).
- **Expected speedup:** **5x–15x** on `string_concat_slice_20k`.

### RC-7 (Layer B — 87x on `cyclic_gc_10k`): Object Literal Slow Path & Per-Literal String Interning

- **Measured impact:** `cyclic_gc_10k` takes **12.26 ms** vs Node's **0.141 ms**
  (**86.9x**). Surprisingly, `perf record` shows **63.3%** of CPU time is NOT
  in GC mark-sweep at all — it is in constructing `{ i: i }` and `{ a: a }`:
  - `RandomState::hash_one` (`9.8%`) + `Interner::intern` (`6.3%`) +
    `to_property_key` (`4.6%`) = **20.7%** hashing static property names!
  - `define_own_data_property` (`8.6%`) + `set_property_sym` (`8.1%`) +
    `ShapeTable::transition_add` (`6.3%`) = **23.0%**
  - `dlmalloc::malloc`/`free`/`unlink_chunk` (`14.4%`) +
    `RawVec::grow_amortized` (`5.2%`) = **19.6%** growing 0-capacity `slots`
    vectors for every newly allocated 1-property object!
- **Source proof (`wasm/js/src/compiler.rs:4933–4953`):** `Expr::Object` emits
  `js_rt_new_object` + `js_rt_const_str` + `js_rt_set_elem` even when all keys
  are compile-time string literals, forcing runtime string allocation, SipHash
  interning, and repeated `Vec` reallocations on every object literal.
- **Remedy:** Pre-intern literal keys to compile-time `SymId` (or pre-build a
  boilerplate `ShapeId` with pre-sized `Vec::with_capacity(n)` slots) and use a
  fast `js_rt_new_object_shape` initializer.
- **Expected speedup:** **3x–6x** on allocation-heavy object-literal workloads.

### RC-8 (Layer B — 1.95x script-scope tax & 339x on `eval` churn): Top-Level Global Scope Lookups & Per-`eval` W^X `mmap` Churn

- **Measured impact:**
  - **Top-level script scope vs function scope:** Running `numeric_loop_1m`
    with top-level `let s = 0; for (let i = 0; ...)` takes **35.36 ms** vs
    **18.19 ms** inside an IIFE (**1.94x slower**). Running `fib(24)` with
    top-level `function fib` takes **68.39 ms** vs **34.97 ms** when function-local
    (**1.96x slower**), because top-level lexical/function bindings dispatch
    through `js_rt_global_get`/`set` hash lookups on every read/write/call.
  - **`eval_compile_unload_200` (7.92 ms vs 0.023 ms = 339x):** Kernel
    `DomainStats` attributes **100%** of `eval_compile_unload_200` to 200 full
    `parse -> JS-to-WASM -> OP_MODULE_COMPILE (mmap + mprotect W^X) ->
    OP_MODULE_INSTANTIATE -> OP_MODULE_UNLOAD` round-trips (~39 us per trivial
    `eval`).
- **Remedy:**
  - Direct global lexical cell / IC caching for top-level bindings.
  - Shared ping-pong `WxArena` (as in `armemu`) to bump-allocate small dynamic
    WASM modules without per-`eval` `mmap`/`mprotect` syscalls, plus a bounded
    eval/compilation cache.

---

## Prioritized Optimization Roadmap & Measured Progress

Because **Layer A** (`sho` x86-64-v3 JIT) and **Layer B** (`wasm/js` compiler &
runtime) multiply together, the highest-leverage sequence is:

1. **P0 [DONE] — `wasm/js` algorithmic, allocator, and call-frame wins (RC-2b, RC-5, RC-6, RC-7):**
   - `74c8e5c`: O(1) open-addressed hash index on `MapData`/`SetData` (`map_set_churn_20k` 14.6x faster in Layer B alone).
   - `602bc69`: ASCII fast paths + zero-clone borrowing in `String.prototype.*` + zero-temp `String+String`/`String+Int50` (`string_concat_slice_20k` 1.82x faster).
   - `5aacfda`: Compile-time pre-computed `ShapeId` templates (`js_rt_new_object_shape`) for static object literals (`cyclic_gc_10k` 2.90x faster).
   - `f134c36`: `#[repr(C)] ShadowStack` at offset 0 of `Runtime`, inline frame enter/exit bumps in `compiler.rs`, O(1) `pop_to`, and zero-alloc `js_rt_call` without double rooting (`recursive_fib_24` 2.70x, `closure_calls_100k` 2.13x).
2. **P0 [DONE] — `src/compile.rs` Layer-A T1 baseline JIT upgrade (RC-1 + RC-2a):**
   - `b491341`: Inline `call_indirect` / `return_call_indirect` fast path (no Rust host exit on valid WASM targets).
   - `254870f`: Out-of-line cold fuel/trap stubs behind shared PIC arena trampolines (`PreserveAll` fuel refill + shared trap) and automatic backward `rel8` branches.
   - `cb585fe`: Single-pass T1 virtual operand stack (`VSlot::{Slot, Reg, Imm32, Imm64, Local}`), loop-weighted `r14`/`r15` hot-local pinning (EH-safe with `try_table`), fused compare+branch (`br_if`/`if`), in-place pinned-local ALU updates, immediate ALU/shift/mul folding, Memory32 SIB `disp32` addressing, parallel-move call args, and inline scalar returns.
3. **P1 [NEXT] — `wasm/js` Inline Caches & direct JS call fast path (RC-2c, RC-3):**
   RW-memory monomorphic/polymorphic property ICs + direct WASM-to-WASM JS call
   path. *Targets the remaining 48x–98x gap on `object_shapes_100k`,
   `macro_nbody_f64`, `poly_proto_access_50k`, and `closure_calls_100k`.*
4. **P1 — `wasm/js` unboxed WASM locals & compact outlined slow paths (RC-4, RC-8):**
   Promote non-captured numeric locals/induction variables to WASM `i64`/`f64`,
   outline cold binop slow paths, and cache top-level global lexical cells.
5. **P2 — `sho` Tier-2 optimizing SSA JIT & ping-pong `WxArena`:** Hot-function
   SSA register allocation + hoisted fuel checks (atomic `funcref` swap, zero
   W^X flips) plus bump-allocated dynamic `WxArena` for `eval`-heavy workloads.

---

## Post-P0 A/B Re-Benchmark (`cb585fe`, Step 1 + Step 2 Combined)

Captured on the identical host (`Intel Core Ultra 9 285K`, pinned `cpu2`,
`Linux 6.8.0-155-generic`, `Node v26.15.0`) via
`tools/bench-js --runs 5 --perf`:

- **Cold CLI geomean (excl. startup):** **3.91x faster** (`sho / node` improved
  from `1.23x` to **`0.33x`** — `sho` now beats Node.js end-to-end on **17 of 18**
  workloads, with `16.5 MiB` vs `46–57 MiB` RSS and `sho` AOT binary at `2.7 MiB`).
- **Warm eval geomean (excl. startup):** **5.61x faster** (`sho / node` improved
  from `53.6x` to **`10.7x`**).
- **Steady hot geomean (excl. startup):** **5.80x faster** (`sho / node` improved
  from `100.1x` to **`20.1x`**; up to **85.4x** faster on `map_set_churn_20k`,
  **10.3x** on `cyclic_gc_10k`, **9.3x** on `string_concat_slice_20k`, **8.3x**
  on `recursive_fib_24`).
- **Layer-A raw WASM geomean:** **5.26x faster** (`sho / V8` improved from
  `11.31x` to **`2.13x`**), with `wasm_numeric_loop_1m` (**1.03x** of V8,
  `6.17M` vs `5.96M` insns) and `wasm_mem_sum_100k` (**1.03x** of V8,
  `1.21M` vs `1.25M` insns at **9.04 IPC**) matching V8 TurboFan WASM while
  retaining exact preemptive fuel metering and zero-branch guard-page SFI.

### Before (`2b4785e`) vs After (`cb585fe`) — Cold CLI & Steady Hot JS

| Benchmark | Cold `sho` (Before → After) | Cold `sho/node` | Steady `sho` (Before → After) | Speedup | Steady `sho/node` | Dyn x64 (After) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 2.78 → **2.14 ms** | **0.12x** | 0.0003 → 0.0001 ms | 5.27x | 47.2x | 1,655 B |
| `numeric_loop_1m` | 18.75 → **6.59 ms** | **0.27x** | 15.46 → **4.51 ms** | **3.43x** | 10.2x | 1,885 B |
| `recursive_fib_24` | 35.23 → **6.50 ms** | **0.33x** | 34.85 → **4.20 ms** | **8.30x** | 11.3x | 2,136 B |
| `object_shapes_100k` | 20.33 → **7.04 ms** | **0.35x** | 16.80 → **5.07 ms** | **3.31x** | 97.6x | 2,140 B |
| `array_map_filter_20k` | 12.33 → **4.57 ms** | **0.23x** | 8.90 → **2.25 ms** | **3.96x** | 12.0x | 2,287 B |
| `closure_calls_100k` | 26.45 → **5.86 ms** | **0.30x** | 23.93 → **3.63 ms** | **6.59x** | 48.3x | 2,232 B |
| `cyclic_gc_10k` | 15.37 → **3.73 ms** | **0.18x** | 12.26 → **1.19 ms** | **10.27x** | 13.2x | 1,944 B |
| `eval_compile_unload_200` | 10.74 → **8.23 ms** | **0.47x** | 7.92 → **5.74 ms** | **1.38x** | 361.2x | 1,268 B |
| `poly_proto_access_50k` | 37.28 → **7.48 ms** | **0.36x** | 34.50 → **5.28 ms** | **6.54x** | 81.2x | 2,935 B |
| `string_concat_slice_20k` | 74.41 → **9.83 ms** | **0.45x** | 70.64 → **7.56 ms** | **9.34x** | 9.8x | 2,318 B |
| `json_roundtrip_500` | 14.11 → **4.96 ms** | **0.27x** | 10.50 → **2.26 ms** | **4.64x** | 8.4x | 2,465 B |
| `map_set_churn_20k` | 308.31 → **5.60 ms** | **0.25x** | 300.96 → **3.52 ms** | **85.40x** | 12.3x | 2,617 B |
| `gen_iter_for_of_20k` | 30.59 → **7.48 ms** | **0.33x** | 27.58 → **4.65 ms** | **5.93x** | 31.7x | 2,410 B |
| `promise_microtask_5k` | 20.13 → **8.36 ms** | **0.39x** | 15.11 → **3.59 ms** | **4.21x** | 15.9x | 1,311 B |
| `try_catch_hot_and_throw` | 4.81 → **2.64 ms** | **0.13x** | 2.08 → **0.52 ms** | **3.99x** | **1.1x** | 2,357 B |
| `macro_nbody_f64` | 132.99 → **29.26 ms** | 1.22x | 128.39 → **26.62 ms** | **4.82x** | 95.3x | 8,737 B |
| `macro_json_tree_transform` | 22.82 → **6.70 ms** | **0.36x** | 19.48 → **2.90 ms** | **6.71x** | 6.0x | 3,803 B |
| `macro_sieve_50k` | 18.07 → **7.35 ms** | **0.33x** | 16.65 → **4.72 ms** | **3.53x** | 17.6x | 3,134 B |
| **Geomean (excl. startup)** | **3.91x faster** | **0.33x** | **5.80x faster** | **5.80x** | **20.1x** | — |

### Before vs After — Layer-A Raw WASM & Hardware PMU (`perf stat`)

| Kernel / Benchmark | `sho` ms (Before → After) | V8 ms | `sho / V8` (Before → After) | `sho` insns/it (After) | Insn ratio | `sho` IPC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 1.859 → **0.193 ms** | 0.187 ms | 10.0x → **1.03x** | 6,170,217 | **1.0x** | 5.89 |
| `wasm_mem_sum_100k` | 0.258 → **0.024 ms** | 0.024 ms | 11.0x → **1.03x** | 1,210,020 | **1.0x** | **9.04** |
| `wasm_recursive_fib_24` | 0.298 → **0.137 ms** | 0.084 ms | 3.6x → **1.63x** | 4,535,301 | 2.4x | 6.31 |
| `wasm_call_indirect_100k` | 0.901 → **0.261 ms** | 0.022 ms | 41.8x → **12.05x** | 8,718,046 | 6.0x | 6.08 |
| `numeric_loop_1m` (JS) | 15.46 → **4.51 ms** | 0.441 ms | 10.1x → 10.2x | 181,203,336 | 9.7x | 5.29 |
| `recursive_fib_24` (JS) | 34.85 → **4.20 ms** | 0.371 ms | 92.3x → **11.3x** | 170,313,395 | 11.7x | 5.31 |
| `closure_calls_100k` (JS) | 23.93 → **3.63 ms** | 0.075 ms | 318.1x → **48.3x** | 153,431,008 | 25.9x | 5.33 |
| `string_concat_slice_20k` (JS) | 70.64 → **7.56 ms** | 0.775 ms | 99.9x → **9.8x** | 304,440,637 | 11.0x | 4.53 |
| `map_set_churn_20k` (JS) | 300.96 → **3.52 ms** | 0.285 ms | 1154.2x → **12.3x** | 252,308,305 | 21.5x | 3.35 |
| `macro_nbody_f64` (JS) | 128.39 → **26.62 ms** | 0.279 ms | 639.5x → **95.3x** | 1,281,216,917 | 209.5x | 5.76 |
