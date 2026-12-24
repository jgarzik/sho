# Benchmarking

`sho` includes an A/B benchmarking harness (`tools/bench-js` and
`examples/js_bench.rs`) that compares `shojs` and `shoken` against Node.js
(V8) across cold startup, persistent eval, steady-state JS execution, and
identical raw `.wasm` kernels.

## Methodology

`tools/bench-js` pins runs to the highest-frequency P-core (`taskset -c`),
alternates engine order across rounds to cancel thermal and frequency drift,
and verifies byte-exact output equality on every case before recording timings.
On hybrid x86-64 CPUs (such as Intel Arrow Lake P-cores + E-cores), engine and
memory changes are also checked on a pinned E-core (`taskset -c 12`) to verify
both microarchitectures before keeping a change. Optimization work follows an
A/B loop: state a concrete bottleneck, measure before and after, and keep only
changes that win without relaxing correctness, W^X, or SFI isolation.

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
`v26.15.0`, at `sho` commit `bd05f16` (`scripts/bench_vs_node.py` and
`scripts/bench_io_vs_node.py` tables below captured at `a298f4b` on the same
host):

- **Node.js workload suite (`scripts/bench_vs_node.py`):** `shojs` beats
  Node.js on all 5 of 5 workloads (`1.99x`–`4.12x` faster, 100% byte-exact
  output match), including `3.85x` faster on HTTP/1.1 loopback server + `fetch`.
- **Cold CLI (`tools/bench-js`):** `shojs` beats Node.js on 18 of 19 cases
  (geomean `2.65x` faster on the 17 non-startup core cases, `17.8–21.0 MiB` vs
  `45.6–56.6 MiB` RSS).
- **Warm eval (`tools/bench-js`):** Selective Tier-0 bytecode execution runs
  cold scripts and direct `eval` with zero dynamic WASM compilation
  (`cold_expr_1_plus_2` in `0.0029 ms`, `eval_compile_unload_200` in
  `0.37 ms`, `large_cold_bundle_300fn` in `10.11 ms`).
- **Steady JS (`tools/bench-js`):** Generational nursery GC with compiled
  inline write barriers, unrolled out-of-line polymorphic property ICs,
  stateless closure env elision, outlined cold-path stubs, loop-invariant
  property CSE, inline `Map`/`Set`/`Promise.then` fast paths, dense unboxed
  `i32`/`f64` arrays, direct global lexical cells, and dynamic Tier-1 ->
  Cranelift Tier-2 promotion (overall 17-case non-startup steady geomean
  `0.28x` of V8, `1.65x` faster than the pre-milestone baseline).
- **Layer-A raw WASM:** Static table devirtualization, pure-leaf inlining, and
  hybrid epoch preemption bring all 4 kernels to `0.85x` geomean of V8
  TurboFan (`wasm_call_indirect_100k` at `1.12x` faster than V8) while keeping
  exact fuel/epoch preemption and zero-branch guard-page SFI.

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

### Cold CLI and steady JS

| Benchmark | Cold `sho` | Cold `node/sho` | Steady `sho` | Steady `node/sho` | Dyn x64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 4.14 ms | 3.68x | 0.0000 ms | 0.04x | 13,074 B |
| `numeric_loop_1m` | 7.08 ms | 2.66x | 0.41 ms | 3.58x | 13,530 B |
| `recursive_fib_24` | 8.00 ms | 2.11x | 0.88 ms | 0.41x | 27,004 B |
| `object_shapes_100k` | 4.45 ms | 3.95x | 0.30 ms | 0.17x | 31,510 B |
| `array_map_filter_20k` | 5.02 ms | 3.40x | 0.35 ms | 0.25x | 38,352 B |
| `closure_calls_100k` | 6.33 ms | 2.59x | 0.57 ms | 0.15x | 29,940 B |
| `cyclic_gc_10k` | 5.29 ms | 2.90x | 0.59 ms | 0.14x | 12,489 B |
| `eval_compile_unload_200` | 10.98 ms | 1.32x | 0.18 ms | 0.13x | 11,568 B |
| `poly_proto_access_50k` | 16.25 ms | 1.06x | 1.01 ms | 0.06x | 49,160 B |
| `string_concat_slice_20k` | 5.72 ms | 3.18x | 1.59 ms | 0.37x | 19,914 B |
| `json_roundtrip_500` | 5.65 ms | 2.78x | 0.85 ms | 0.32x | 22,529 B |
| `map_set_churn_20k` | 5.47 ms | 3.16x | 0.84 ms | 0.34x | 50,788 B |
| `gen_iter_for_of_20k` | 7.82 ms | 2.28x | 1.13 ms | 0.15x | 31,032 B |
| `promise_microtask_5k` | 5.72 ms | 2.77x | 0.97 ms | 0.25x | 18,969 B |
| `try_catch_hot_and_throw` | 4.08 ms | 4.17x | 0.16 ms | 3.43x | 19,936 B |
| `macro_nbody_f64` | 7.89 ms | 2.55x | 3.62 ms | 0.05x | 131,498 B |
| `macro_json_tree_transform` | 6.33 ms | 2.60x | 1.92 ms | 0.21x | 88,988 B |
| `macro_sieve_50k` | 4.70 ms | 4.02x | 0.37 ms | 0.63x | 34,559 B |
| **Geomean (excl. startup)** | — | **2.65x** | — | **0.28x** | — |

On `macro_nbody_f64`, once background Tier-2 completes (`~39 ms` on a single
pinned core), steady-state execution drops to `1.58–1.69 ms/call`.

### Large cold bundle (`large_cold_bundle_300fn`)

Captured at `sho` commit `bd05f16` on the same host (`290 KiB`, 300 outer +
300 inner functions, 10% invoked, `node v26.15.0`) exercising `PreParser` lazy
per-function compilation, selective Tier-0 bytecode execution, and the O(1)
scoped compiler scratch arena:

| Mode | `shojs` | `node` | `node / sho` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Cold CLI | 52.99 ms | 18.53 ms | 0.35x | RSS `53.7 MiB` vs Node `46.1 MiB` |
| Warm eval | 10.11 ms | 0.16 ms | 0.016x | `0 B` dynamic JIT (Tier-0 bytecode) |
| Steady hot | 0.0545 ms | 0.0132 ms | 0.24x | Hot lazy functions auto-promoted to WASM |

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
| `wasm_numeric_loop_1m` | 0.211 ms | 0.177 ms | 0.84x | 879 B |
| `wasm_recursive_fib_24` | 0.120 ms | 0.079 ms | 0.66x | 1,087 B |
| `wasm_mem_sum_100k` | 0.027 ms | 0.022 ms | 0.83x | 927 B |
| `wasm_call_indirect_100k` | 0.018 ms | 0.021 ms | 1.12x | 1,119 B |
| **Geomean (4 kernels)** | — | — | **0.85x** | — |

### Hybrid P-core vs E-core and memory/startup wave

Measured on the same Intel Core Ultra 9 285K host (Linux `6.8`, THP
`[madvise]`, P-core `taskset -c 2` vs E-core `taskset -c 12`) before and after
disabling the Cranelift IR verifier in release builds, replacing AOT
`.data.rel.ro` `func_ptrs` with `.rodata` `u32` `func_offsets`, 2 MiB-aligning
linear memory slabs with fail-open `MADV_HUGEPAGE`/`MADV_COLLAPSE` above
32 MiB, and pooling `MADV_DONTNEED`-scrubbed `FiberStack`s per kernel:

| Metric | Before | After | Delta |
| :--- | ---: | ---: | ---: |
| `shojs` `R_X86_64_RELATIVE` relocations | 22,245 | 14,041 | -36.9% |
| `websho` `R_X86_64_RELATIVE` relocations | 14,012 | 9,025 | -35.6% |
| Cold `shojs -e '1+1'` P-core (20-run mean) | 3.14 ms (1,194 faults) | 2.04 ms (1,109 faults) | 1.54x faster |
| Cold `shojs -e '1+1'` E-core (20-run mean) | 3.25 ms (1,194 faults) | 2.11 ms (1,108 faults) | 1.54x faster |
| 64 MiB `Uint8Array` touch P-core (5-run mean) | 34.34 ms (17,679 faults) | 14.35 ms (1,737 faults) | 2.39x faster (-90.2% faults) |
| 64 MiB `Uint8Array` touch E-core (5-run mean) | — | 14.49 ms (1,735 faults) | 13.4 MiB small-script RSS |

Layer-A WASM compile and execution (`js_bench --mode wasm --runs 5 --warmup 2`,
non-cold kernels exclude first-call ISA initialization):

| Kernel | P-core compile (before -> after) | P-core median | E-core compile (before -> after) | E-core median |
| :--- | ---: | ---: | ---: | ---: |
| `wasm_numeric_loop_1m` | 0.505 -> 0.496 ms | 0.213 ms | 0.621 -> 0.793 ms (cold ISA) | 0.436 ms |
| `wasm_recursive_fib_24` | 0.200 -> 0.166 ms (-17.0%) | 0.118 ms | 0.200 -> 0.161 ms (-19.5%) | 0.198 ms |
| `wasm_mem_sum_100k` | 0.125 -> 0.100 ms (-20.0%) | 0.027 ms | 0.152 -> 0.120 ms (-21.1%) | 0.044 ms |
| `wasm_call_indirect_100k` | 0.213 -> 0.185 ms (-13.1%) | 0.018 ms | 0.240 -> 0.204 ms (-15.0%) | 0.044 ms |

### Linux 6.6+ `io_uring` proactor wave

Measured on the same Intel Core Ultra 9 285K host (Linux `6.8.0-155-generic`,
Node.js `v26.15.1`, P-core `taskset -c 2` vs E-core `taskset -c 12`) after
enabling `IORING_SETUP_NO_SQARRAY` unconditionally (Linux 6.6+ minimum),
registering single-issuer ring fds via `IORING_REGISTER_RING_FDS`
(`IORING_ENTER_REGISTERED_RING`), replacing worker `HashMap<u64, InFlightIo>`
with an O(1) generational `IoSlab`, draining `<= 32` `CompletedIo` items on
the stack, maintaining O(1) pending-op counters, and eliding redundant wakeups
for the active running domain:

| Metric | P-core (`cpu2`) | E-core (`cpu12`) | Notes |
| :--- | ---: | ---: | :--- |
| `io_uring_enter` NOP (300k ops, raw -> registered ring fd) | 71.3 -> 63.0 ns/op (-11.6%) | 110.8 -> 103.0 ns/op (-7.0%) | 5/5 rounds faster on both cores |
| `scripts/bench_io_vs_node.py` 14-case geomean vs Node.js | 0.98x -> 1.03x | 1.00x -> 1.00x | `FS async` `1.76x`, `TCP bulk` `2.38x`, `HTTP keep-alive` `1.20x` |
| `scripts/bench_vs_node.py` 5-case suite (`shojs` wins 5/5) | 2.06x–6.25x faster | 2.17x–6.21x faster | Cold startup `2.55 ms` (P) / `2.90 ms` (E) |

Rejected A/B candidates on the same host (all measured on both P-core and
E-core and kept out of the tree):

- **Direct descriptors (`IORING_REGISTER_FILES2` / `FILES_UPDATE2`):** Saves
  `~8 ns/SQE` against `189 ns` (P-core) / `267 ns` (E-core) per
  register+unregister pair (24–34 async SQE break-even per fd; net loss on
  short-lived fds and incompatible with inline `MSG_DONTWAIT` sends).
- **`IORING_OP_SEND_ZC`:** 37.3% slower on P-core (`2.98 ms` vs `2.17 ms`
  `IORING_OP_SEND` / `2.07 ms` `MSG_DONTWAIT`) and 39.5% slower on E-core
  (`5.26 ms` vs `3.77 ms`) on 32 MiB loopback TCP, plus unsafe over mutable
  guest linear memory (concurrent-mutation TOCTOU and page-pinning DoS).
- **`IORING_OP_PROVIDE_BUFFERS` + multishot `IORING_OP_RECV`:** 4.4%–6.0%
  slower than single-shot `IORING_OP_RECV` on 64 B TCP echo (`2.12` vs
  `2.00 µs` P-core, `3.76` vs `3.60 µs` E-core); `IORING_REGISTER_PBUF_RING`
  returns `EINVAL` on this Ubuntu `6.8.0-155-generic` kernel (including via
  `liburing.so.2`).
- **Inline `MSG_DONTWAIT` on blocking `OP_NET_RECV` / batching `OP_NET_SEND`
  into `io_uring`:** Inline recv regressed TCP ping-pong (`EAGAIN` misses);
  batching sends regressed P-core (`1.05x -> 1.02x`) and E-core
  (`1.00x -> 0.96x`) geomean vs inline `MSG_DONTWAIT` sends.

### JS compute, TypedArrays, class fields, and Tier-2 wave

Measured on the same Intel Core Ultra 9 285K host (Linux `6.8.0-155-generic`,
Node.js `v26.15.0`, P-core `taskset -c 2` and E-core `taskset -c 12`) across
pure-JS `libsodium-sumo` (13 crypto primitives), post-quantum `uov` (UOV-Is,
byte-exact `#sigsum = -1046629823`), `@oneregex/revera` (POSIX ERE engine),
and targeted loop/class/TypedArray probes after removing the 64 MiB
`ArrayBuffer` cap, overhauling the streaming/iterative parser, inlining
`TypedArray` loads/stores and `Math.*`/aliased `Math.imul`, unboxing `var` and
dynamic-bound loops, enabling per-script cross-script `call_indirect` plus
namespace/getter/`TypedArray`/SET-transition ICs, inlining pure class fields
and fast constructors, prioritizing the Tier-2 queue by instruction cost with
adaptive `opt_level` above 32K instructions, and outlining `$__binop_slow`:

| Workload / Probe | Before | After | Speedup |
| :--- | ---: | ---: | ---: |
| `libsodium-sumo` load (parse + init) | ~810 ms (blocked) | 230.3 ms | 3.5x |
| `libsodium-sumo` `argon2id` (P-core) | 834.0 ms | 136.0 ms | 6.1x |
| `libsodium-sumo` `x25519` / `ed25519_sign` (P-core) | 23.0 / 25.3 ms | 3.20 / 3.73 ms | 7.2x / 6.8x |
| `libsodium-sumo` `sha3_256` / `blake2b` (P-core) | 15.0 / 19.6 ms | 3.95 / 6.33 ms | 3.8x / 3.1x |
| `uov` `sign` / `verify` / `keypair` (P-core) | 55.6 / 12.5 / 840 ms | 2.21 / 0.656 / 106 ms | 25x / 19x / 7.9x |
| `uov` `sign` / `verify` / `keypair` (E-core) | — | 2.85 / 0.751 / 148 ms | byte-exact |
| `revera` `compile` / `test` / `matches` (unpinned) | ~2.1 / ~2.5 / ~110 ms | 0.212 / 0.439 / 42.3 ms | 10x / 5.7x / 2.6x |
| `let_i_lt_param` / `Uint32Array` kernel (P-core) | 19.5 / 58.0 ms | 0.51 / 2.65 ms | 38x / 21.9x |
| `new_class_4_fields` / `new_class_ctor_4_args` (P-core) | 218.7 / 102.2 ns | 39.9 / 54.4 ns | 5.5x / 1.88x |
| `scripts/bench_vs_node.py` (5 workloads) | wins 5/5 | 1.77x–4.82x faster | cold `3.41 ms` |
