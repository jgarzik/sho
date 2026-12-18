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
`scripts/bench_io_vs_node.py` isolates sustained in-process File I/O, TCP, and
HTTP/1.1 throughput and latency (excluding process startup via warmup +
`process.hrtime.bigint()`) with byte-exact checksum verification.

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
`v26.15.0`, at `sho` commit `598a1ea`:

- **Node.js workload suite (`scripts/bench_vs_node.py`):** `shojs` beats
  Node.js on all 5 of 5 workloads (`1.85x`–`4.49x` faster, 100% byte-exact
  output match).
- **Cold CLI (`tools/bench-js`):** `shojs` beats Node.js on all 18 of 18 cases
  (geomean `2.75x` faster than Node, `16.7–20.1 MiB` vs `45–56 MiB` RSS).
- **Steady JS (`tools/bench-js`):** Inline 4-way polymorphic/proto/getter
  property ICs, WASM SSA register locals with static unboxed `i64`/`f64`
  lowering, fast register-ABI entry points with direct static calls and lazy
  `ShadowStack` frames, inline dense array/`Math`/string fast paths, and
  dynamic Tier-1 -> Cranelift Tier-2 promotion (`WASM_CTL_OPTIMIZE_MODULE`)
  bring exception handling to `1.62x` faster than V8, `recursive_fib_24` to
  `0.68x` of V8, `numeric_loop_1m` to `0.46x` of V8, `macro_sieve_50k` to
  `0.43x` of V8 (`1.03x` on warm eval), and string/array/AST workloads to
  `0.33x`–`0.37x` of V8 (overall steady geomean `0.15x`, up from `0.06x`).
- **Layer-A raw WASM:** Tight loop and memory kernels run at `0.82x`–`0.83x` of
  V8 TurboFan while keeping exact fuel metering and zero-branch guard-page SFI.

### Node.js workload A/B snapshot

Captured with `python3 scripts/bench_vs_node.py --runs 11` on the same
x86-64-v3 Linux host (`shojs` release vs `node v26.15.0`):

| Workload | `shojs` (ms) | `node` (ms) | `node / shojs` |
| :--- | ---: | ---: | ---: |
| Cold startup (`print ok`) | 4.50 | 20.21 | 4.49x |
| JS compute + JSON (5k objects) | 8.27 | 25.78 | 3.12x |
| FS sync write/read/rm (100 files) | 10.99 | 20.33 | 1.85x |
| Crypto SHA-256 + Zlib gzip (50x) | 9.01 | 25.00 | 2.77x |
| HTTP/1.1 loopback server + `fetch` (50 reqs) | 31.31 | 70.09 | 2.24x |

### Sustained File I/O, TCP, and HTTP/1.1 A/B snapshot

Captured with `python3 scripts/bench_io_vs_node.py --runs 5` (in-process
warmed steady-state timings excluding process startup, `shojs` release vs
`node v26.15.0`, `node / shojs` where `>1.0x` means `shojs` is faster):

| Benchmark | `shojs` (ms) | `node` (ms) | `node / shojs` |
| :--- | ---: | ---: | ---: |
| FS sync write+read 1000x4KiB | 18.00 | 16.66 | 0.93x |
| FS sync stat(2000x) + readdir(200x100) | 7.00 | 9.10 | 1.30x |
| FS sync 32MiB write+read (64KiB chunks) | 16.00 | 15.53 | 0.97x |
| FS async promises.readFile 8x128x16KiB | 8.00 | 6.27 | 0.78x |
| FS stream ReadStream->WriteStream 16MiB | 11.00 | 12.09 | 1.10x |
| TCP echo ping-pong 2000x64B | 25.00 | 12.23 | 0.49x |
| TCP loopback bulk 32MiB (64KiB chunks) | 9.00 | 15.36 | 1.71x |
| TCP 100 concurrent sockets x 20 echoes | 49.00 | 46.32 | 0.94x |
| HTTP/1.1 keep-alive 16 clients x 100 reqs | 103.00 | 50.49 | 0.49x |
| HTTP/1.1 chunked 100 reqs x 16x8KiB (12.8MiB) | 21.00 | 15.02 | 0.71x |
| **Geomean (10 cases)** | — | — | **0.88x** |

### Cold CLI and steady JS

| Benchmark | Cold `sho` | Cold `node/sho` | Steady `sho` | Steady `node/sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 3.96 ms | 3.58x | 0.0000 ms | 0.29x | 3,727 B |
| `numeric_loop_1m` | 6.53 ms | 3.16x | 0.95 ms | 0.46x | 3,526 B |
| `recursive_fib_24` | 7.87 ms | 2.03x | 0.52 ms | 0.68x | 7,070 B |
| `object_shapes_100k` | 4.57 ms | 3.81x | 0.73 ms | 0.15x | 5,587 B |
| `array_map_filter_20k` | 4.66 ms | 4.10x | 0.53 ms | 0.34x | 7,239 B |
| `closure_calls_100k` | 5.95 ms | 2.88x | 0.69 ms | 0.13x | 5,915 B |
| `cyclic_gc_10k` | 4.81 ms | 3.53x | 0.63 ms | 0.14x | 4,859 B |
| `eval_compile_unload_200` | 12.61 ms | 1.26x | 7.93 ms | 0.002x | 1,535 B |
| `poly_proto_access_50k` | 9.48 ms | 1.75x | 1.76 ms | 0.04x | 8,848 B |
| `string_concat_slice_20k` | 5.56 ms | 3.38x | 1.91 ms | 0.37x | 7,121 B |
| `json_roundtrip_500` | 4.94 ms | 2.79x | 1.02 ms | 0.25x | 7,772 B |
| `map_set_churn_20k` | 6.17 ms | 2.70x | 2.77 ms | 0.11x | 8,908 B |
| `gen_iter_for_of_20k` | 8.64 ms | 1.99x | 4.02 ms | 0.04x | 6,008 B |
| `promise_microtask_5k` | 7.72 ms | 2.21x | 2.42 ms | 0.09x | 3,776 B |
| `try_catch_hot_and_throw` | 4.13 ms | 4.08x | 0.27 ms | 1.62x | 4,506 B |
| `macro_nbody_f64` | 8.41 ms | 2.63x | 3.61 ms | 0.05x | 22,170 B |
| `macro_json_tree_transform` | 6.25 ms | 2.56x | 1.23 ms | 0.33x | 15,504 B |
| `macro_sieve_50k` | 4.39 ms | 4.15x | 0.57 ms | 0.43x | 5,974 B |
| **Geomean (excl. startup)** | — | **2.75x** | — | **0.15x** | — |

### Layer-A raw WASM

| Kernel | `sho` ms | V8 ms | `v8 / sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 0.219 ms | 0.183 ms | 0.83x | 559 B |
| `wasm_recursive_fib_24` | 0.129 ms | 0.082 ms | 0.63x | 799 B |
| `wasm_mem_sum_100k` | 0.029 ms | 0.024 ms | 0.82x | 607 B |
| `wasm_call_indirect_100k` | 0.543 ms | 0.022 ms | 0.04x | 1,263 B |

Open optimization hypotheses targeting the remaining steady-state gap live in
[perf-ideas.md](perf-ideas.md).
