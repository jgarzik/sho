# Benchmarking

`sho` includes an A/B benchmarking harness (`tools/bench-js` and
`examples/js_bench.rs`) that compares `shojs` and `shoken` against Node.js
(V8) across cold startup, persistent eval, steady-state JS execution, and
identical raw `.wasm` kernels.

## Methodology

`tools/bench-js` pins runs to the highest-frequency P-core (`taskset -c`),
alternates engine order across rounds to cancel thermal and frequency drift,
and verifies byte-exact output equality on every case before recording timings.
Optimization work follows an A/B loop: state a concrete bottleneck, measure
before and after, and keep only changes that win without relaxing correctness,
W^X, or SFI isolation.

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
`scripts/bench_io_vs_node.py` isolates sustained in-process File I/O, TCP,
HTTP/1.1, TLS 1.3, and HTTPS/1.1 throughput and latency (excluding process
startup via warmup + `process.hrtime.bigint()`) with byte-exact checksum
verification.

Passing `--perf` collects Linux `perf stat` counters (`cycles`, `instructions`,
IPC, `branches`, `branch-misses`, `cache-references`, `cache-misses`) and
`perf record` profiles using `SHO_DEBUG=perfmap` (`/tmp/perf-<pid>.map`) and
`node --perf-basic-prof`.

## Running benchmarks

```bash
# Node.js workload A/B benchmark (startup, compute, FS, crypto/zlib, HTTP)
python3 scripts/bench_vs_node.py --runs 5

# Sustained in-process File I/O, TCP, and HTTP/1.1 A/B benchmark
python3 scripts/bench_io_vs_node.py --runs 5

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
`v26.15.0`, at `sho` commit `a298f4b`:

- **Node.js workload suite (`scripts/bench_vs_node.py`):** `shojs` beats
  Node.js on all 5 of 5 workloads (`1.99x`–`4.12x` faster, 100% byte-exact
  output match), including `3.85x` faster on HTTP/1.1 loopback server + `fetch`.
- **Cold CLI (`tools/bench-js`):** `shojs` beats Node.js on all 18 of 18 cases
  (geomean `2.92x` faster than Node, `16.5–18.4 MiB` vs `45–56 MiB` RSS).
- **Steady JS (`tools/bench-js`):** Loop-invariant property CSE, inline
  `Map`/`Set`/`Promise.then` fast paths, pooled generator/promise frames, dense
  unboxed `i32`/`f64` arrays, direct global lexical cells, `Shape` property hash
  indexing, small-object slab allocation, constant folding, and dynamic Tier-1
  -> Cranelift Tier-2 promotion bring exception handling to `1.46x` faster than
  V8, `recursive_fib_24` to `0.65x` of V8, `numeric_loop_1m` to `0.55x` of V8,
  `macro_sieve_50k` to `0.48x` of V8 (`1.78x` faster than V8 on warm eval),
  `string_concat_slice_20k` to `0.41x` of V8, `promise_microtask_5k` to `0.37x`
  of V8, and `object_shapes_100k`/`map_set_churn_20k`/`array_map_filter_20k` to
  `0.30x`–`0.32x` of V8 (overall 17-case steady geomean `0.18x`).
- **Layer-A raw WASM:** Tight loop and memory kernels run at `0.82x`–`0.84x` of
  V8 TurboFan while keeping exact fuel metering and zero-branch guard-page SFI.

### Node.js workload A/B snapshot

Captured with `python3 scripts/bench_vs_node.py --runs 5` on the same
x86-64-v3 Linux host (`shojs` release vs `node v26.15.0`):

| Workload | `shojs` (ms) | `node` (ms) | `node / shojs` |
| :--- | ---: | ---: | ---: |
| Cold startup (`print ok`) | 4.31 | 17.76 | 4.12x |
| JS compute + JSON (5k objects) | 7.43 | 21.67 | 2.92x |
| FS sync write/read/rm (100 files) | 9.29 | 18.52 | 1.99x |
| Crypto SHA-256 + Zlib gzip (50x) | 8.66 | 24.63 | 2.84x |
| HTTP/1.1 loopback server + `fetch` (50 reqs) | 15.38 | 59.14 | 3.85x |

### Sustained File I/O, TCP, HTTP/1.1, TLS, and HTTPS A/B snapshot

Captured with `python3 scripts/bench_io_vs_node.py --runs 5` (in-process
warmed steady-state timings excluding process startup, `shojs` release vs
`node v26.15.0`, `node / shojs` where `>1.0x` means `shojs` is faster), after
inline `OP_IPC_CALL` service dispatch, non-blocking `OP_NET_SEND`, cached
`rustls` `ClientConfig`/`ServerConfig` TLS 1.3 session resumption, HTTPS
keep-alive pooling, `HttpAtomCache` + `b.httpCollectHeaders`, single-listener
`EventEmitter`, and pooled `send_buf_pool`:

| Benchmark | `shojs` (ms) | `node` (ms) | `node / shojs` |
| :--- | ---: | ---: | ---: |
| FS sync write+read 1000x4KiB | 20.00 | 15.33 | 0.77x |
| FS sync stat(2000x) + readdir(200x100) | 7.00 | 5.87 | 0.84x |
| FS sync 32MiB write+read (64KiB chunks) | 17.00 | 15.08 | 0.89x |
| FS async promises.readFile 8x128x16KiB | 7.00 | 6.20 | 0.89x |
| FS stream ReadStream->WriteStream 16MiB | 11.00 | 12.07 | 1.10x |
| TCP echo ping-pong 2000x64B | 20.00 | 13.79 | 0.69x |
| TCP loopback bulk 32MiB (64KiB chunks) | 8.00 | 18.13 | 2.27x |
| TCP 100 concurrent sockets x 20 echoes | 44.00 | 43.29 | 0.98x |
| HTTP/1.1 keep-alive 16 clients x 100 reqs | 63.00 | 47.81 | 0.76x |
| HTTP/1.1 chunked 100 reqs x 16x8KiB (12.8MiB) | 18.00 | 14.27 | 0.79x |
| TLS echo ping-pong 2000x64B | 37.00 | 16.19 | 0.44x |
| TLS loopback bulk 32MiB (64KiB chunks) | 55.00 | 25.11 | 0.46x |
| HTTPS/1.1 keep-alive 16 clients x 100 reqs | 97.00 | 69.90 | 0.72x |
| HTTPS/1.1 fresh-conn 200 reqs (TLS handshake) | 306.00 | 230.13 | 0.75x |
| **Geomean (14 cases)** | — | — | **0.81x** |

Compared against the pre-tuning baseline on the same host, `HTTPS/1.1
keep-alive` improved `34.4x` (`3339 ms` -> `97 ms`), `TLS echo ping-pong`
improved `2.78x` (`103 ms` -> `37 ms`, cutting context switches from `26,224`
to `21`), `TLS loopback bulk` improved `1.51x` (`83 ms` -> `55 ms`), `HTTPS/1.1
fresh-conn` improved `1.42x` (`436 ms` -> `306 ms`), `HTTP/1.1 keep-alive`
improved `1.32x` (`83 ms` -> `63 ms`), `TCP echo ping-pong` improved `1.15x`
(`23 ms` -> `20 ms`), and cold startup (`scripts/bench_vs_node.py`) dropped
from `4.31 ms` to `3.91 ms` (`4.97x` faster than Node `19.42 ms`).

### Cold CLI and steady JS

| Benchmark | Cold `sho` | Cold `node/sho` | Steady `sho` | Steady `node/sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 4.18 ms | 4.03x | 0.0000 ms | 0.01x | 3,373 B |
| `numeric_loop_1m` | 7.23 ms | 2.86x | 0.75 ms | 0.55x | 3,409 B |
| `recursive_fib_24` | 8.33 ms | 1.98x | 0.55 ms | 0.65x | 6,877 B |
| `object_shapes_100k` | 4.25 ms | 3.98x | 0.33 ms | 0.32x | 5,858 B |
| `array_map_filter_20k` | 4.58 ms | 3.62x | 0.39 ms | 0.30x | 7,125 B |
| `closure_calls_100k` | 6.04 ms | 2.62x | 0.59 ms | 0.12x | 5,715 B |
| `cyclic_gc_10k` | 4.91 ms | 3.58x | 0.72 ms | 0.003x | 4,711 B |
| `eval_compile_unload_200` | 10.77 ms | 1.43x | 6.17 ms | 0.004x | 679 B |
| `poly_proto_access_50k` | 9.54 ms | 1.78x | 1.37 ms | 0.13x | 8,655 B |
| `string_concat_slice_20k` | 5.50 ms | 3.27x | 1.49 ms | 0.41x | 6,863 B |
| `json_roundtrip_500` | 6.01 ms | 2.92x | 0.91 ms | 0.30x | 7,705 B |
| `map_set_churn_20k` | 5.27 ms | 3.28x | 0.83 ms | 0.31x | 8,793 B |
| `gen_iter_for_of_20k` | 4.97 ms | 3.65x | 1.11 ms | 0.12x | 5,712 B |
| `promise_microtask_5k` | 5.57 ms | 2.81x | 0.69 ms | 0.37x | 3,646 B |
| `try_catch_hot_and_throw` | 3.80 ms | 4.24x | 0.30 ms | 1.46x | 4,365 B |
| `macro_nbody_f64` | 6.92 ms | 2.73x | 2.43 ms | 0.08x | 24,908 B |
| `macro_json_tree_transform` | 6.00 ms | 2.62x | 1.15 ms | 0.32x | 15,269 B |
| `macro_sieve_50k` | 4.31 ms | 4.26x | 0.49 ms | 0.48x | 6,086 B |
| **Geomean (excl. startup)** | — | **2.92x** | — | **0.18x** | — |

### Large cold bundle (`large_cold_bundle_300fn`)

Captured at `sho` commit `70ae0c7` on the same host (`290 KiB`, 300 outer +
300 inner functions, 10% invoked, `node v26.15.0`) exercising `PreParser` lazy
per-function compilation and the O(1) scoped compiler scratch arena:

| Mode | `shojs` | `node` | `node / sho` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Cold CLI | 35.96 ms | 17.61 ms | 0.49x | RSS `40.3 MiB` vs Node `45.6 MiB` |
| Warm eval | 25.95 ms | 0.13 ms | 0.005x | `36.5 ms` total JIT across 3 runs |
| Steady hot | 0.0445 ms | 0.0127 ms | 0.29x | Inner helpers co-compiled |

### Background Tier-2 and single-call OSR

Measured with `--no-code-cache` (A/B `--no-osr` vs default OSR + async Tier-2,
`shojs` release vs `node v26.15.0`; pass `SHO_DEBUG=tierup` to trace events):

| Workload | `shojs --no-osr` | `shojs` (OSR) | OSR gain | `node` | `node / sho` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `nbody_single_5m` (JS f64 loop) | 171.13 ms | 71.60 ms | 2.39x | 71.73 ms | 1.00x |
| `wasm_inst_50m` (`WebAssembly.Instance`) | 61.76 ms | 24.28 ms | 2.54x | 81.00 ms | 3.34x |
| `single_loop_50m` (top-level JS loop) | 178.80 ms | 113.71 ms | 1.57x | 53.65 ms | 0.47x |
| `const_bound_20m` (single-call JS fn) | 37.57 ms | 27.54 ms | 1.36x | 21.58 ms | 0.78x |
| `nbody_warm_stall` (5 warm calls) | 6.49 ms | 5.98 ms | 1.08x | 16.65 ms | 2.78x |

In-process warm-up stall on `nbody_warm_stall` drops from `7–10 ms` (sync
foreground compile) to `0.00 ms` with `WASM_CTL_OPTIMIZE_MODULE_ASYNC`.

### WASI 0.2 HTTP serving and WIT parsing

Measured with release `shojs` and `shomado_wasi.wasm` (`447 KiB`, zero
external `wasm32` dependencies, `opt-level = "s"`, LTO, stripped) on the same
x86-64-v3 Linux host:

| Workload | Result | Notes |
| :--- | ---: | :--- |
| `shojs --serve 127.0.0.1:0` (`wasi:http/incoming-handler`, 500 fresh TCP reqs) | 33.2 µs/req (`30,085 req/s`) | Single worker, persistent component instance |
| `shojs --wit` cold CLI (50 runs, WASI 0.2 WIT package) | 0.79 ms/run | Process spawn + lex/parse/resolve + exit |

### Layer-A raw WASM

| Kernel | `sho` ms | V8 ms | `v8 / sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 0.210 ms | 0.176 ms | 0.84x | 559 B |
| `wasm_recursive_fib_24` | 0.126 ms | 0.079 ms | 0.63x | 799 B |
| `wasm_mem_sum_100k` | 0.027 ms | 0.022 ms | 0.82x | 607 B |
| `wasm_call_indirect_100k` | 0.476 ms | 0.020 ms | 0.04x | 1,215 B |

Open optimization hypotheses targeting the remaining steady-state gap live in
[roadmap.md](roadmap.md).
