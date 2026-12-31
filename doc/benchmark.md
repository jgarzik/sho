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
   to separate Layer A (`shoken` WASM -> x64 JIT) from Layer B (`sho-js`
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

### Rank 1 (native `sho-js` + `clif_emit`) & Rank 2 (JS-semantic SSA IR `jit_ssa`) wave

Measured on the same Intel Core Ultra 9 285K host (Linux `6.8.0-155-generic`,
pinned to P-core `cpu2`, `scaling_governor=powersave`, Node.js `v26.15.1`) with
`tools/bench-js --modes cold,warm,steady --runs 5` after migrating `sho-js` to
native 64-bit x86-64-v3 direct Cranelift (`clif_emit`), adding `shoken::NativeRing`
and `websho` `seccomp-bpf` per-site child renderers, and adding the Rank-2
JS-semantic SSA IR optimizing compiler (`jit_ssa`: feedback vectors, speculative
monomorphic cross-script inlining, parameter/`var`/`let`/asm.js unboxing,
wrapping `(a ± b) | 0`, inner-to-outer JS-alias LICM, counted-loop & nested
`base + iv` BCE, Cranelift `AliasRegion`s, pure-prefix/mid-function deopt, and
Cranelift `user_stack_maps` GC root walking with zero `ShadowStack` in fast-ABI
SSA frames). Ratios report `node / sho` (`> 1.0x` means `shojs` is faster,
`< 1.0x` means `shojs` is slower):

- **Cold CLI (`23/23` wins):** `shojs` beats Node.js on all 23 of 23 cases
  (`1.25x`–`6.26x` faster, `18.6–20.4 MiB` vs `45.2–56.6 MiB` RSS; `large_cold_bundle_300fn`
  improved from `52.99 ms` / `0.35x` to `15.40 ms` / `1.27x` faster than Node,
  and all four ~37 KiB library bundles run `1.59x`–`1.68x` faster than Node).
- **Steady hot (`jit_ssa` wins):** `recursive_fib_24` (`0.2506 ms`, `1.43x` faster
  than Node, up from `0.88 ms` / `0.41x`), `try_catch_hot_and_throw` (`0.2437 ms`,
  `1.79x` faster than Node), `lib_typed_array_crypto_32k` (`0.0559 ms`, `1.80x`
  faster than Node, `13.8x` faster than Tier-1), `lib_mono_shapes_pipeline_32k`
  (`0.0353 ms`, `13.8x` faster than Tier-1), `lib_matrix_f64_32k` (`0.1631 ms`,
  `4.3x` faster than Tier-1), `macro_sieve_50k` (`0.3496 ms`, `0.73x`),
  `macro_json_tree_transform` (`0.7955 ms`, `0.57x`, `2.4x` faster than before),
  and `large_cold_bundle_300fn` (`0.0298 ms`, `0.46x`, `1.83x` faster than before).

| Benchmark | Cold `sho` | Cold `node` | Cold `node/sho` | Steady `sho` | Steady `node` | Steady `node/sho` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 3.10 ms | 19.40 ms | 6.26x | 0.0000 ms | 0.0000 ms | — |
| `numeric_loop_1m` | 8.40 ms | 26.29 ms | 3.13x | 1.7965 ms | 1.4571 ms | 0.81x |
| `recursive_fib_24` | 7.82 ms | 21.29 ms | 2.72x | 0.2506 ms | 0.3587 ms | 1.43x |
| `object_shapes_100k` | 8.76 ms | 19.67 ms | 2.24x | 0.2795 ms | 0.0493 ms | 0.18x |
| `array_map_filter_20k` | 7.88 ms | 21.53 ms | 2.73x | 0.2661 ms | 0.0652 ms | 0.25x |
| `closure_calls_100k` | 5.46 ms | 17.10 ms | 3.13x | 0.4237 ms | 0.0715 ms | 0.17x |
| `cyclic_gc_10k` | 4.89 ms | 17.65 ms | 3.61x | 0.3504 ms | 0.0020 ms | 0.01x |
| `eval_compile_unload_200` | 4.37 ms | 14.48 ms | 3.31x | 0.1696 ms | 0.0144 ms | 0.08x |
| `poly_proto_access_50k` | 8.94 ms | 17.16 ms | 1.92x | 0.6274 ms | 0.0587 ms | 0.09x |
| `string_concat_slice_20k` | 9.19 ms | 21.80 ms | 2.37x | 1.5452 ms | 0.6989 ms | 0.45x |
| `json_roundtrip_500` | 7.35 ms | 19.09 ms | 2.60x | 0.5080 ms | 0.2585 ms | 0.51x |
| `map_set_churn_20k` | 8.50 ms | 19.75 ms | 2.32x | 0.4798 ms | 0.2468 ms | 0.51x |
| `gen_iter_for_of_20k` | 8.15 ms | 20.60 ms | 2.53x | 0.5404 ms | 0.1397 ms | 0.26x |
| `promise_microtask_5k` | 6.63 ms | 21.04 ms | 3.17x | 0.7176 ms | 0.2693 ms | 0.38x |
| `try_catch_hot_and_throw` | 5.21 ms | 20.03 ms | 3.84x | 0.2437 ms | 0.4360 ms | 1.79x |
| `macro_nbody_f64` | 18.68 ms | 23.43 ms | 1.25x | 3.3686 ms | 0.2668 ms | 0.08x |
| `macro_json_tree_transform` | 8.94 ms | 18.23 ms | 2.04x | 0.7955 ms | 0.4508 ms | 0.57x |
| `macro_sieve_50k` | 6.70 ms | 18.93 ms | 2.82x | 0.3496 ms | 0.2540 ms | 0.73x |
| `large_cold_bundle_300fn` | 15.40 ms | 19.51 ms | 1.27x | 0.0298 ms | 0.0136 ms | 0.46x |
| `lib_typed_array_crypto_32k` | 13.88 ms | 22.07 ms | 1.59x | 0.0559 ms | 0.1008 ms | 1.80x |
| `lib_matrix_f64_32k` | 14.27 ms | 23.15 ms | 1.62x | 0.1631 ms | 0.0663 ms | 0.41x |
| `lib_asmjs_hash_var_32k` | 13.37 ms | 22.25 ms | 1.66x | 0.2945 ms | 0.0622 ms | 0.21x |
| `lib_mono_shapes_pipeline_32k` | 14.92 ms | 25.07 ms | 1.68x | 0.0353 ms | 0.0217 ms | 0.61x |
| **Geomean (4 `lib_32k` cases)** | — | — | **1.64x** | — | — | **0.56x** |
| **Geomean (22 non-startup cases)** | — | — | **2.32x** | — | — | **0.32x** |

### Rank 3 steady-state `jit_ssa`, inline strings, eval cache & Tier-1 disk cache wave

Measured on the same Intel Core Ultra 9 285K host (Linux `6.8.0-163-generic`,
`scaling_governor=powersave`, Node.js `v26.15.1`) on **both** P-core (`cpu2`)
and E-core (`cpu12`) with `tools/bench-js --modes cold,steady --runs 5` and
`scripts/bench_vs_node.py --runs 3` after landing:

- Split `AliasClass::{RuntimeFlags, GlobalSlot}`, bitwise `expr_contains_f64`
  fix, short constant-loop poll elision (`< 4096`), and `LoopTickCheckIv` on
  `next_iv`.
- Pre-resolved object/array literals (`AllocObj`/`AllocArr`, zero-`Vec`
  inline `PropSlots`), `Array.prototype.push`, `Math.round`, entry-hoisted
  runtime-flag guards, and quadratic/variable-step/masked-index BCE.
- Escape analysis & Scalar Replacement of Aggregates (`opt_sra`, eliminating
  non-escaping objects and closed young allocation cycles), `CallConv::PreserveAll`
  cold in-loop trampolines, and constant rematerialization on mid-function deopt.
- Closures (`LoadFnEnv`/`LoadEnvSlot`/`StoreEnvSlot`/`CallJsVal`, guarded
  2-way closure inlining), general Loop Unswitching (`opt_unswitch`), and
  loop-carried `EnvSlot` register promotion (`opt_promote_loop_env`).
- Polymorphic 1–4-way own-data, prototype-method, and prototype-getter
  inlining (`GuardProtoEpoch`/`GuardPolyProto`/`LoadPolyOwnProp`).
- Background Tier-2 compile-latency elimination (`fast_isa` for already-SSA
  slots, skipping cold baselines, true statement+expression `count_ast_nodes`),
  single-script loop polling + Tier-1 `func_table` routing, inline small ASCII
  strings (`JsString::InlineAscii <= 30 B` inside 64 B `StringArenaSlot`s,
  zero `malloc`/`free`), bounded GC-safe Tier-0 direct-`eval` cache, and
  persistent Tier-1 `DiskCodeCache` for large modules (`>= 1024` ops).

Summary vs Rank-2 baseline (`31ae3b7` -> `5053486`, ratios report `node / sho`,
`> 1.0x` means `shojs` is faster):

| Metric | P-core (`cpu2`) | E-core (`cpu12`) | Self speedup |
| :--- | ---: | ---: | ---: |
| Cold CLI (22 non-startup cases vs Node) | 2.28x -> **3.98x** | **3.98x** | **1.76x** (P) |
| Steady hot (22 non-startup cases vs V8) | 0.306x -> **0.766x** | 0.262x -> **0.794x** | **2.79x** (P) / **3.23x** (E) |
| Steady `lib_32k` (4 cases vs V8) | 0.331x -> **1.215x** | 0.213x -> **0.983x** | **4.19x** (P) / **5.65x** (E) |

Per-case P-core (`cpu2`) and E-core (`cpu12`) steady medians (`tools/bench-js
--modes cold,steady --runs 5`):

| Benchmark | P Cold `sho` | P Steady `sho` | P Steady `node/sho` | E Steady `sho` | E Steady `node/sho` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cold_expr_1_plus_2` | 1.99 ms | 0.0000 ms | — | 0.0000 ms | — |
| `numeric_loop_1m` | 5.07 ms | 0.4159 ms | 3.66x | 0.4407 ms | 1.17x |
| `recursive_fib_24` | 4.25 ms | 0.2585 ms | 1.41x | 0.3766 ms | 1.35x |
| `object_shapes_100k` | 3.46 ms | 0.0446 ms | 1.17x | 0.0445 ms | 3.35x |
| `array_map_filter_20k` | 6.59 ms | 0.2596 ms | 0.69x | 0.3416 ms | 0.70x |
| `closure_calls_100k` | 3.03 ms | 0.0395 ms | 1.91x | 0.0452 ms | 3.46x |
| `cyclic_gc_10k` | 3.08 ms | 0.0027 ms | 1.11x | 0.0049 ms | 0.71x |
| `eval_compile_unload_200` | 2.43 ms | 0.0586 ms | 0.27x | 0.0657 ms | 0.30x |
| `poly_proto_access_50k` | 7.50 ms | 0.1041 ms | 0.63x | 0.1345 ms | 0.58x |
| `string_concat_slice_20k` | 3.86 ms | 1.2139 ms | 0.50x | 1.1990 ms | 0.86x |
| `json_roundtrip_500` | 3.03 ms | 0.4964 ms | 0.53x | 0.6157 ms | 0.61x |
| `map_set_churn_20k` | 6.26 ms | 0.6363 ms | 0.43x | 0.6235 ms | 0.79x |
| `gen_iter_for_of_20k` | 3.08 ms | 0.5770 ms | 0.26x | 0.7540 ms | 0.30x |
| `promise_microtask_5k` | 3.68 ms | 0.8579 ms | 0.34x | 0.7798 ms | 0.37x |
| `try_catch_hot_and_throw` | 2.62 ms | 0.2519 ms | 1.86x | 0.2719 ms | 2.16x |
| `macro_nbody_f64` | 6.92 ms | 0.5946 ms | 0.30x | 0.7394 ms | 0.35x |
| `macro_json_tree_transform` | 3.40 ms | 0.7148 ms | 0.47x | 0.8937 ms | 0.72x |
| `macro_sieve_50k` | 5.97 ms | 0.2933 ms | 0.85x | 0.7103 ms | 0.32x |
| `large_cold_bundle_300fn` | 14.32 ms | 0.0314 ms | 0.41x | 0.0337 ms | 0.53x |
| `lib_typed_array_crypto_32k` | 7.08 ms | 0.0557 ms | 1.00x | 0.0706 ms | 0.93x |
| `lib_matrix_f64_32k` | 6.25 ms | 0.0351 ms | 1.71x | 0.0397 ms | 1.67x |
| `lib_asmjs_hash_var_32k` | 6.64 ms | 0.0749 ms | 0.98x | 0.0891 ms | 0.83x |
| `lib_mono_shapes_pipeline_32k` | 6.72 ms | 0.0346 ms | 1.31x | 0.0617 ms | 0.72x |
| **Geomean (4 `lib_32k` cases)** | — | — | **1.22x** | — | **0.98x** |
| **Geomean (22 non-startup cases)** | — | — | **0.77x** | — | **0.79x** |

End-to-end Node.js workloads (`scripts/bench_vs_node.py --runs 3`, P-core
`cpu2`) before vs after enabling persistent Tier-1 `DiskCodeCache` for large
modules (`>= 1024` ops):

| Workload | Before (`shojs`) | After (`shojs`) | `node` | `node / shojs` |
| :--- | ---: | ---: | ---: | ---: |
| Cold startup (`print ok`) | 1.36 ms | 1.31 ms | 14.44 ms | 11.0x |
| JS compute + JSON (5k objects) | 6.46 ms | 3.62 ms | 19.72 ms | 5.45x |
| FS sync write/read/rm (100 files) | 190.94 ms | 18.68 ms | 16.57 ms | 0.89x |
| Crypto SHA-256 + Zlib gzip (50x) | 160.85 ms | 14.56 ms | 19.83 ms | 1.36x |
| HTTP/1.1 loopback + `fetch` (50 reqs) | 515.13 ms | 45.06 ms | 83.92 ms | 1.86x |

Rejected / reverted A/B design choices during this wave:

- **Inlining multi-loop kernels into thin outer wrappers:** Counting only AST
  statements allowed 295-instruction kernels (`macro_nbody_f64`) to duplicate
  into `__run_loop`, doubling Cranelift `opt_level=speed` latency; switching
  `count_ast_nodes` to statements + expressions (`MAX_INLINE_NODES = 200`) cut
  `macro_nbody_f64` `w=3` latency `7.5x` (`4.53 -> 0.60 ms`) without hurting
  `lib_32k` helpers.
- **Caching tiny Tier-1 scripts in `DiskCodeCache`:** Gated Tier-1 disk cache
  to `>= 1024` CLIF ops so cold CLI scripts avoid filesystem I/O (`1.31 ms`
  cold startup preserved) while built-in Node bundles speed up `10x–11.4x`.

## npm package workloads

Build with `nice cargo build --release --locked -p shojs`. Run
`python3 scripts/bench_packages.py --cpu 2` on an available P-core and
repeat on an E-core. The harness installs lockfile-pinned packages in a
temporary directory via `npm ci --ignore-scripts`. Use `npm_config_offline=true`
with a warm npm cache. Set `--shojs` to compare a saved binary.

Each case alternates Node and shojs across seven paired runs. Startup times
include process creation, loading both module formats and verifying results.
The steady cases warm up for one batch and time an equal batch in process.
The harness compares checksums and reports median milliseconds, median
absolute deviation (MAD) and Node time divided by shojs time. The throughput
target is a geometric mean of 0.90x across the five steady cases.

The hypothesis is that repeated resolution dominates loaded module access.
With 1,000 warmup and 1,000 measured calls, use
`strace -f -c shojs workload.mjs require 1000` in the installed fixture to
check whether metadata lookups scale with calls. The library cases exercise
string matching and brace expansion independently of loader throughput.

On a Core Ultra 9 285K with Node 26.15.1 and a release build, the baseline
at `03e2922` measured 0.107x on CPU 2 and 0.154x on CPU 12. The table shows
medians in milliseconds with path caching. Each time includes its MAD in
parentheses. Startup stands alone.

| CPU | Case | Node | shojs | Ratio |
| --- | --- | ---: | ---: | ---: |
| 2 | Startup | 25.63 (0.38) | 23.86 (1.06) | 1.074x |
| 2 | Resolve | 55.35 (0.87) | 5.77 (0.03) | 9.598x |
| 2 | Require | 0.428 (0.010) | 2.530 (0.045) | 0.169x |
| 2 | Import | 8.74 (0.13) | 1.69 (0.01) | 5.169x |
| 2 | Balanced match | 2.37 (0.19) | 13.75 (0.06) | 0.172x |
| 2 | Brace expansion | 4.63 (0.58) | 25.40 (0.54) | 0.182x |
| 2 | Steady geometric mean | | | 0.766x |
| 12 | Startup | 30.42 (1.35) | 25.95 (0.35) | 1.172x |
| 12 | Resolve | 83.24 (2.43) | 9.44 (0.28) | 8.822x |
| 12 | Require | 0.887 (0.250) | 3.710 (0.034) | 0.239x |
| 12 | Import | 14.57 (0.06) | 2.37 (0.02) | 6.158x |
| 12 | Balanced match | 3.06 (0.27) | 17.04 (0.15) | 0.179x |
| 12 | Brace expansion | 3.89 (0.09) | 34.09 (0.63) | 0.114x |
| 12 | Steady geometric mean | | | 0.767x |

The trace dropped from 14,122 to 87 `readlink` calls and from 2,046 to
38 `statx` calls with path caching. On CPU 2, 20,000 cached requires took
182.13 ms initially, 3.66 ms with path reuse and 2.53 ms with the small
repeated-request branch. Node timings vary on short batches, particularly
on CPU 12. Repeat with `--scale 5` before attributing small changes to code.
Both cores remain below target. Profile string and array operations inside
the two libraries next.
