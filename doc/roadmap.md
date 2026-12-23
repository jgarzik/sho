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
