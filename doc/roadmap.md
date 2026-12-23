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

## 2. Two-tier OS-process isolation and hardening

Plug the macro security boundary behind `ChannelTransport` and `sho.ring_enter`
for multi-origin untrusted web content without changing guest WASM code:

- **Cross-process transport:** Implement `OsProcess` channels over Linux
  `socketpair` and `memfd` ring buffers integrated with worker `io_uring`,
  plus read-only shared mappings for compiled browser WASM code.
- **Linux process sandboxing:** Confine child site and utility processes with
  `seccomp-bpf`, user/mount/network namespaces, `rlimit`/cgroup memory caps,
  and brokered fd passing.
- **Native-code verification:** Structural verification of emitted x86-64-v3
  code (SFI invariants, no raw jumps or unguarded memory accesses).

## 3. Expanding `websho` and `shomado` browser modules

The Browser MVP foundation (`wasm/js --features browser` Web IDL DOM/Events/
CSS/MutationObserver/DOMParser/live `<script>` + `document.write()` passing
100% of upstream `html5lib-tests` `scripted_*.dat`, plus the default-deny
`websho` CLI and WebSocket + Protobuf v1 server under
`interfaces/websho/v1/browser.proto`) is in place. Remaining browser milestones:

- **Connect the visual pipeline to `websho`:** `wasm/{layout,font,image,raster}`
  render HTML to PNG on their own (see
  [doc/visual-pipeline.md](visual-pipeline.md)). Bind geometry to
  `getBoundingClientRect`, `offset*`, `client*`, `scroll*`, `elementFromPoint`,
  and `getComputedStyle` lengths, add `--screenshot`, and share the
  user-agent stylesheet in `wasm/css` instead of a second one in `browser.js`.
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

## 4. `shoken` x86-64-v3 performance and kernel tuning

Measured x86-64-v3 engine and Linux `io_uring` kernel optimizations prioritized
by P-core and E-core A/B impact (always keeping strict single-mapping W^X and
x86-64-v3 compliance; dual-mapped/PKU code arenas and `%gs` linear-memory base
were explicitly rejected on security and latency grounds):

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
- **Native SIMD/crypto imports & `io_uring` proactor:** Expose JIT-dispatched
  AVX2/VAES/SHA-NI/GFNI built-in memory kernels (`memchr`, UTF-8 validation,
  Latin-1/UTF-16 transcoding, base64, CRC32C, SHA-256) plus wide-arithmetic
  (`add`/`adc`/`mulx`), and profile-drive advanced `io_uring` features
  (registered ring fd, direct descriptors, provided-buffer rings + multishot
  recv, `SEND_ZC`, `IORING_SETUP_NO_SQARRAY`, NAPI busy-poll).
- **Longer-term compilation & profile-guided layout:** Single-pass fused
  decode/validate/emit for T1, PGO + HFSort AOT function layout with 2 MiB
  huge-page hot AOT text, and hardware LBR (`perf_event_open`) speculative
  `call_indirect` devirtualization for Tier-2.
