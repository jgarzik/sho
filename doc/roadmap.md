# Roadmap

Remaining work in dependency and priority order, nearest first. Each milestone
builds on the previous one and keeps `cargo test --workspace` green. Current
architecture lives in [DESIGN.md](../DESIGN.md).

## 1. Product packaging (`shoken`, `shomado`, `shojs`) and Windows I/O

Formalize the multi-product catalog and native OS backends:

- **Native Windows async I/O backend:** Add a native Windows `IOCP + RIO`
  proactor backend for `shoken` (`>= x86-64-v3`) without lowest-common-
  denominator portability wrappers.
- **Packaging and schemas:** Publish versioned `shoken` engine releases, a
  versioned `shomado` `.wasm` module catalog with `interfaces/` schemas, and
  `shojs` distribution builds while keeping `shoken::aot` build-time embedding
  seamless.

## 2. Two-tier OS-process isolation and hardening (Completed on Linux 6.6+)

Completed end-to-end across `shoken`, `sho-js`, and `websho` (see
[doc/sandbox.md](sandbox.md)):

- **Cross-process transport & shared RX code:** `ChannelTransport::OsProcess`
  (`shoken::OsProcessChannel`) provides `SIGBUS`-proof sealed `memfd` SPSC
  rings (`F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`) with `eventfd` doorbells
  integrated into worker `io_uring` (`IORING_OP_POLL_ADD`), `CompletionRing`,
  and `NativeRing`, plus `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) descriptor passing.
  `SharedCodeMemfd` (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`)
  enables zero-copy cross-process RX page sharing through `CodeCache`,
  alongside PIC-eligible `sho-js` Tier-2 `jit_ssa` caching (`CACHE_TIER_JS_SSA`).
- **Linux confinement:** `shoken::sandbox` provides `PR_SET_DUMPABLE(0)`,
  safe `rlimit` caps, opportunistic (or `--strict-sandbox` mandatory)
  `CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWIPC` namespaces, and
  optional parent-delegated cgroup v2 (`memory.max`, `pids.max`). `websho`
  runs every per-site renderer over sealed `memfd` rings, broker-owned
  read-only `SharedCodeMemfd` sharing, `shoken::sandbox`, and tightened
  `seccomp-bpf` (`fcntl` restricted strictly to `F_GET_SEALS`).
- **Native-code verification:** Always-on fail-closed pure-Rust x86-64-v3
  structural verifier (`shoken::verify`) runs before `mprotect(RX)` on all
  `shoken` WASM code (T1 baseline JIT, Cranelift T2/OSR, cached PIC,
  `SharedCodeMemfd`, and build-time AOT), enforcing x86-64-v3 opcode allowlists,
  CFG/jump-table/metadata bounds, and T1 pinned-register/SFI write invariants.

## 3. Expanding `websho` and `shomado` browser modules

The Browser MVP foundation (`sho-js --features browser` Web IDL DOM/Events/
CSS/CSSOM View geometry/MutationObserver/DOMParser/live `<script>` +
`document.write()` passing 100% of upstream `html5lib-tests` `scripted_*.dat`,
plus the `seccomp-bpf`-sandboxed `websho` CLI with `--screenshot`, isolated
host compositor, and WebSocket + Protobuf v1 server under
`interfaces/websho/v1/browser.proto`) is in place. Remaining browser
milestones:

- **Layout and text coverage:** Bidirectional text and complex-script shaping,
  `@font-face`, `@import`, counters, multi-column layout, subgrid, and
  percentage heights in table cells.
- **Full Web platform & multi-realm isolation:** HTTP/2, CORS/CORB, CSP,
  IndexedDB, HTTP cache, `wasm/streams`, and same-origin multi-realm
  shared-heap support (`iframe` navigation and `postMessage`).
- **Site-per-process & permissions:** Connect `websho` browsing contexts to
  Tier-2 OS process isolation (milestone 2) with origin-bound permissions and
  extended Protobuf control RPCs (network interception, tracing, emulation).
- **Media and WPT:** Audio and video, SVG and canvas drawing on `wasm/raster`,
  and continuous testing against Web Platform Tests (WPT), including reftests
  now that pages can be rendered.

## 4. `sho-js` and `shoken` x86-64-v3 performance and kernel tuning

Measured x86-64-v3 engine and Linux `io_uring` kernel optimizations prioritized
by P-core and E-core A/B impact (always keeping strict single-mapping W^X and
x86-64-v3 compliance; dual-mapped/PKU code arenas and `%gs` linear-memory base
were explicitly rejected on security and latency grounds):

- **`sho-js` Tier-2 JS-SSA (`jit_ssa`) & runtime next wins:** Rank-3 `jit_ssa`
  (aggregates, escape analysis/SRA, `PreserveAll` trampolines, closures,
  polymorphic prototype methods/getters, loop unswitching, `EnvSlot` register
  promotion, inline small ASCII strings, Tier-0 eval cache, and Tier-1
  `DiskCodeCache`) reached `0.77x` P-core / `0.79x` E-core steady geomean of
  V8 and `1.22x` on `lib_32k`. Next highest-ROI items: specialize CommonJS
  module-wrapper `outer_envs` constant bindings (`const` arrays/functions in
  CLI scripts), lower `for..of` generator iterators and Promise microtask
  chains directly, and extend `jit_ssa` string/JSON intrinsics.

- **Cranelift Tier-2 & OSR codegen:** Rotate loops so the back-edge is the sole
  taken branch (closing the tight-loop gap on both P-cores and E-cores), inline
  module-defined globals in `VmCtx` (cutting 3 dependent loads to 1 on shadow
  stack ops), add reference/table instruction lowering with per-function T1
  fallback so one unsupported opcode never keeps an entire module in T1, and
  explore `single_pass` / `speed_and_size` OSR settings and cross-module
  inlining of small hot runtime helpers.
- **T1 baseline emitter & indirect calls:** Add an XMM register class for
  `f32`/`f64` (eliminating GPR round-trips, inlining `min`/`max`, RIP-relative
  float constants), track known-zero upper 32 bits to elide `mov r32, r32`
  before memory accesses (gated by debug SFI traps and Milestone 2's native
  code verifier), shorten `call_indirect` (same-instance context-restore
  elision, callee-side type check, 64 B dispatch entry), and adopt BMI2
  (`shlx`/`shrx`/`sarx`/`rorx`), `andn`, SIB `lea`, and VEX 3-operand SIMD.
- **Hybrid CPU scheduling, prologue & cold start:** Detect hybrid P/E-core
  topology (place main domain on P-cores, Cranelift pool on E-cores), align
  `WorkerQueue` to 64 B cache lines with brief adaptive `tpause`/`pause` spin
  before `io_uring_enter`, fold preemption into a unified stack-guard prologue
  with leaf stack-check elision and optional epoch-mode AOT, and evaluate
  page-aligned CoW `mmap` of initial linear memory / build-time heap snapshots.
- **Native SIMD/crypto imports & Linux 6.9+ `io_uring`:** Expose JIT-dispatched
  AVX2/VAES/SHA-NI/GFNI built-in memory kernels (`memchr`, UTF-8 validation,
  Latin-1/UTF-16 transcoding, base64, CRC32C, SHA-256) plus wide-arithmetic
  (`add`/`adc`/`mulx`), and profile-drive Linux 6.9+ `io_uring` features
  (`IORING_REGISTER_NAPI` busy-poll and re-evaluating
  `IORING_REGISTER_PBUF_RING` on newer kernels where registration succeeds;
  `FILES_UPDATE2`, `PROVIDE_BUFFERS` multishot recv, and `IORING_OP_SEND_ZC`
  were measured and rejected on Linux 6.8 P/E-core A/B runs).
- **Longer-term compilation & profile-guided layout:** Single-pass fused
  decode/validate/emit for T1, PGO + HFSort AOT function layout with 2 MiB
  huge-page hot AOT text, and hardware LBR (`perf_event_open`) speculative
  `call_indirect` devirtualization for Tier-2.
