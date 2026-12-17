# Benchmarking

`sho` includes an A/B benchmarking harness (`tools/bench-js` and
`examples/js_bench.rs`) that compares `shojs` and `shoken` against Node.js
(V8) across cold startup, persistent eval, steady-state JS execution, and
identical raw `.wasm` kernels.

## Methodology

`tools/bench-js` pins runs to the highest-frequency P-core (`taskset -c`),
alternates engine order across rounds to cancel thermal and frequency drift,
and verifies byte-exact output equality on every case before recording timings.

Four matched comparison modes separate startup, compilation, WASM JIT, and JS
runtime overhead:

1. **`cold` (CLI end-to-end):** Runs `shojs <file.js>` vs `node <file.js>` per
   round and records median wall-clock latency plus peak RSS (`ru_maxrss`).
2. **`warm` (persistent runtime eval):** Reuses one warm runtime (`eval_ipc` vs
   indirect `(0, eval)`) to measure fresh parse, compile, and execute cost.
3. **`steady` (hot pre-compiled execution):** Compiles setup once, warms up
   both engines, and times `N` inner calls per round (normalized ms/call).
4. **`wasm` (Layer-A raw WebAssembly isolation):** Executes identical Core 1.0
   `.wasm` binaries on `shoken`'s x86-64-v3 JIT vs Node's `WebAssembly` engine
   to separate Layer A (`shoken` WASM -> x64 JIT) from Layer B (`wasm/js`
   compiler, ABI, runtime, and GC).

`scripts/bench_vs_node.py` runs matched Node.js workloads (cold startup, JS
compute + JSON, filesystem I/O, crypto + zlib, and HTTP/1.1 loopback server +
`fetch`) on both `shojs` and `node` with byte-exact output checks.

Passing `--perf` collects Linux `perf stat` counters (`cycles`, `instructions`,
IPC, `branches`, `branch-misses`, `cache-references`, `cache-misses`) and
`perf record` profiles using `SHO_DEBUG=perfmap` (`/tmp/perf-<pid>.map`) and
`node --perf-basic-prof`.

## Running benchmarks

```bash
# Node.js workload A/B benchmark (startup, compute, FS, crypto/zlib, HTTP)
python3 scripts/bench_vs_node.py --runs 5

# Full 4-mode A/B run with hardware perf counters
tools/bench-js --runs 5 --perf --json-out bench-results.json

# Standalone Rust driver (warm + steady + Layer-A raw WASM, no Node required)
cargo run --release --locked --example js_bench

# Dump emitted x86-64 blobs of Layer-A kernels for disassembly
target/release/examples/js_bench --dump-disasm /tmp/sho-disasm
objdump -D -b binary -m i386:x86-64 -M intel /tmp/sho-disasm/wasm_numeric_loop_1m_fn0.bin
```

## Reference snapshot

Captured on an idle Intel Core Ultra 9 285K (pinned to P-core `cpu2`,
`scaling_governor=powersave`), Linux `6.8.0-155-generic` (`x86-64-v3`), Node.js
`v26.15.0`, at `sho` commit `cb585fe`:

- **Cold CLI:** `shojs` beats Node.js on 17 of 18 cases (geomean `0.33x` of
  Node latency, `16.5 MiB` vs `46–57 MiB` RSS; `shojs -p "1 + 2"` takes
  `1.86 ms` AOT vs `18.07 ms` for `node -p`).
- **Layer-A raw WASM:** Geomean `2.13x` of V8 TurboFan WASM; tight loop and
  memory kernels (`wasm_numeric_loop_1m`, `wasm_mem_sum_100k`) run at `1.03x`
  of V8 while keeping exact fuel metering and zero-branch guard-page SFI.
- **Steady JS:** Geomean `20.1x` of V8 (`1.1x` on exception handling, `6–12x`
  on numeric, string, JSON, array, and `Map`/`Set` workloads; `48–98x` on
  monomorphic object/closure/FP workloads without property inline caches).

### Node.js workload A/B snapshot

Captured with `python3 scripts/bench_vs_node.py --runs 5 --warmup 1` on the
same x86-64-v3 Linux host (`shojs` release vs `node v26.15.0`):

| Workload | `shojs` (ms) | `node` (ms) | `shojs / node` |
| :--- | ---: | ---: | ---: |
| Cold startup (`print ok`) | 24.90 | 17.93 | 1.39x |
| JS compute + JSON (5k objects) | 27.26 | 24.25 | 1.12x |
| FS sync write/read/rm (100 files) | 41.26 | 18.76 | 2.20x |
| Crypto SHA-256 + Zlib gzip (50x) | 27.82 | 25.32 | 1.10x |
| HTTP/1.1 loopback server + `fetch` (50 reqs) | 83.79 | 66.36 | 1.26x |

### Cold CLI and steady JS

| Benchmark | Cold `sho` | Cold `sho/node` | Steady `sho` | Steady `sho/node` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 2.14 ms | 0.12x | 0.0001 ms | 47.2x | 1,655 B |
| `numeric_loop_1m` | 6.59 ms | 0.27x | 4.51 ms | 10.2x | 1,885 B |
| `recursive_fib_24` | 6.50 ms | 0.33x | 4.20 ms | 11.3x | 2,136 B |
| `object_shapes_100k` | 7.04 ms | 0.35x | 5.07 ms | 97.6x | 2,140 B |
| `array_map_filter_20k` | 4.57 ms | 0.23x | 2.25 ms | 12.0x | 2,287 B |
| `closure_calls_100k` | 5.86 ms | 0.30x | 3.63 ms | 48.3x | 2,232 B |
| `cyclic_gc_10k` | 3.73 ms | 0.18x | 1.19 ms | 13.2x | 1,944 B |
| `eval_compile_unload_200` | 8.23 ms | 0.47x | 5.74 ms | 361.2x | 1,268 B |
| `poly_proto_access_50k` | 7.48 ms | 0.36x | 5.28 ms | 81.2x | 2,935 B |
| `string_concat_slice_20k` | 9.83 ms | 0.45x | 7.56 ms | 9.8x | 2,318 B |
| `json_roundtrip_500` | 4.96 ms | 0.27x | 2.26 ms | 8.4x | 2,465 B |
| `map_set_churn_20k` | 5.60 ms | 0.25x | 3.52 ms | 12.3x | 2,617 B |
| `gen_iter_for_of_20k` | 7.48 ms | 0.33x | 4.65 ms | 31.7x | 2,410 B |
| `promise_microtask_5k` | 8.36 ms | 0.39x | 3.59 ms | 15.9x | 1,311 B |
| `try_catch_hot_and_throw` | 2.64 ms | 0.13x | 0.52 ms | 1.1x | 2,357 B |
| `macro_nbody_f64` | 29.26 ms | 1.22x | 26.62 ms | 95.3x | 8,737 B |
| `macro_json_tree_transform` | 6.70 ms | 0.36x | 2.90 ms | 6.0x | 3,803 B |
| `macro_sieve_50k` | 7.35 ms | 0.33x | 4.72 ms | 17.6x | 3,134 B |
| **Geomean (excl. startup)** | — | **0.33x** | — | **20.1x** | — |

### Layer-A raw WASM and PMU counters

| Kernel / benchmark | `sho` ms | V8 ms | `sho / V8` | `sho` insns/iter | Insn ratio | `sho` IPC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 0.193 ms | 0.187 ms | 1.03x | 6,170,217 | 1.0x | 5.89 |
| `wasm_mem_sum_100k` | 0.024 ms | 0.024 ms | 1.03x | 1,210,020 | 1.0x | 9.04 |
| `wasm_recursive_fib_24` | 0.137 ms | 0.084 ms | 1.63x | 4,535,301 | 2.4x | 6.31 |
| `wasm_call_indirect_100k` | 0.261 ms | 0.022 ms | 12.05x | 8,718,046 | 6.0x | 6.08 |
| `numeric_loop_1m` (JS) | 4.51 ms | 0.441 ms | 10.2x | 181,203,336 | 9.7x | 5.29 |
| `recursive_fib_24` (JS) | 4.20 ms | 0.371 ms | 11.3x | 170,313,395 | 11.7x | 5.31 |
| `closure_calls_100k` (JS) | 3.63 ms | 0.075 ms | 48.3x | 153,431,008 | 25.9x | 5.33 |
| `string_concat_slice_20k` (JS) | 7.56 ms | 0.775 ms | 9.8x | 304,440,637 | 11.0x | 4.53 |
| `map_set_churn_20k` (JS) | 3.52 ms | 0.285 ms | 12.3x | 252,308,305 | 21.5x | 3.35 |
| `macro_nbody_f64` (JS) | 26.62 ms | 0.279 ms | 95.3x | 1,281,216,917 | 209.5x | 5.76 |

Open optimization hypotheses targeting the remaining steady-state gap live in
[perf-ideas.md](perf-ideas.md).
