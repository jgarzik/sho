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

Ratios report `node / sho` (or `v8 / sho`), where `>1.0x` means `shojs` is
faster and `<1.0x` means `shojs` is slower.

Captured on an idle Intel Core Ultra 9 285K (pinned to P-core `cpu2`,
`scaling_governor=powersave`), Linux `6.8.0-155-generic` (`x86-64-v3`), Node.js
`v26.15.0`, at `sho` commit `fec63c9`:

- **Node.js workload suite (`scripts/bench_vs_node.py`):** `shojs` beats
  Node.js on all 5 of 5 workloads (`1.64x`–`4.71x` faster, 100% byte-exact
  output match).
- **Cold CLI (`tools/bench-js`):** `shojs` beats Node.js on all 18 of 18 cases
  (geomean `2.51x` faster than Node, `16.7 MiB` vs `45–57 MiB` RSS).
- **Steady JS (`tools/bench-js`):** Dynamic Tier-1 -> Cranelift Tier-2
  promotion (`WASM_CTL_OPTIMIZE_MODULE`), 5-parameter register-only JS call/IC
  ABIs, 4-way polymorphic property ICs, and 4-slot inline `JsObject` storage
  bring exception handling to `0.93x` of V8, JSON/AST workloads to `0.26x`–
  `0.29x` of V8, and numeric/call/string workloads to `0.09x`–`0.15x` of V8.
- **Layer-A raw WASM:** Tight loop and memory kernels run at `0.82x`–`0.83x` of
  V8 TurboFan while keeping exact fuel metering and zero-branch guard-page SFI.

### Node.js workload A/B snapshot

Captured with `python3 scripts/bench_vs_node.py --runs 11` on the same
x86-64-v3 Linux host (`shojs` release vs `node v26.15.0`):

| Workload | `shojs` (ms) | `node` (ms) | `node / shojs` |
| :--- | ---: | ---: | ---: |
| Cold startup (`print ok`) | 3.83 | 18.04 | 4.71x |
| JS compute + JSON (5k objects) | 7.95 | 23.70 | 2.98x |
| FS sync write/read/rm (100 files) | 12.50 | 20.52 | 1.64x |
| Crypto SHA-256 + Zlib gzip (50x) | 10.84 | 22.90 | 2.11x |
| HTTP/1.1 loopback server + `fetch` (50 reqs) | 27.37 | 66.10 | 2.42x |

### Cold CLI and steady JS

| Benchmark | Cold `sho` | Cold `node/sho` | Steady `sho` | Steady `node/sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 3.61 ms | 4.70x | 0.0000 ms | 0.04x | 2,300 B |
| `numeric_loop_1m` | 8.33 ms | 2.62x | 3.98 ms | 0.11x | 2,642 B |
| `recursive_fib_24` | 7.84 ms | 2.23x | 2.54 ms | 0.15x | 3,090 B |
| `object_shapes_100k` | 5.54 ms | 3.22x | 2.15 ms | 0.02x | 3,149 B |
| `array_map_filter_20k` | 5.58 ms | 3.15x | 1.87 ms | 0.04x | 3,259 B |
| `closure_calls_100k` | 6.64 ms | 2.53x | 2.24 ms | 0.03x | 3,223 B |
| `cyclic_gc_10k` | 4.70 ms | 3.79x | 0.95 ms | 0.002x | 2,783 B |
| `eval_compile_unload_200` | 11.56 ms | 1.37x | 7.32 ms | 0.003x | 1,436 B |
| `poly_proto_access_50k` | 8.51 ms | 1.94x | 4.37 ms | 0.04x | 4,815 B |
| `string_concat_slice_20k` | 9.09 ms | 2.06x | 5.30 ms | 0.13x | 3,418 B |
| `json_roundtrip_500` | 4.77 ms | 3.36x | 1.01 ms | 0.26x | 3,768 B |
| `map_set_churn_20k` | 6.62 ms | 2.62x | 2.79 ms | 0.09x | 3,769 B |
| `gen_iter_for_of_20k` | 9.06 ms | 2.26x | 4.24 ms | 0.03x | 3,763 B |
| `promise_microtask_5k` | 7.77 ms | 2.47x | 2.21 ms | 0.14x | 1,536 B |
| `try_catch_hot_and_throw` | 4.17 ms | 4.34x | 0.51 ms | 0.93x | 3,433 B |
| `macro_nbody_f64` | 17.55 ms | 1.19x | 11.91 ms | 0.02x | 13,502 B |
| `macro_json_tree_transform` | 5.59 ms | 2.99x | 1.40 ms | 0.29x | 5,733 B |
| `macro_sieve_50k` | 7.26 ms | 2.65x | 3.24 ms | 0.09x | 4,626 B |
| **Geomean (excl. startup)** | — | **2.51x** | — | **0.06x** | — |

### Layer-A raw WASM

| Kernel | `sho` ms | V8 ms | `v8 / sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 0.219 ms | 0.183 ms | 0.83x | 559 B |
| `wasm_recursive_fib_24` | 0.129 ms | 0.082 ms | 0.63x | 799 B |
| `wasm_mem_sum_100k` | 0.029 ms | 0.024 ms | 0.82x | 607 B |
| `wasm_call_indirect_100k` | 0.543 ms | 0.022 ms | 0.04x | 1,263 B |

Open optimization hypotheses targeting the remaining steady-state gap live in
[perf-ideas.md](perf-ideas.md).
