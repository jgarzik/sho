//! Shared guest-side support library for `shomado` WebAssembly modules.
//!
//! Consolidates the four low-level mechanisms previously duplicated across
//! `wasm/{dom,html,css,js,wasi}`:
//! - [`ring`]: `sho.ring_enter` wrapper, synchronous submission, stashed CQE
//!   queue, IPC send/recv/call, clock/proc-info, and guest linear-memory helpers.
//! - [`arena`]: O(1) generational handle arena (`GenHandle`, `GenArena<T>`).
//! - [`staging`]: bounded word/byte staging buffers + C-ABI export macro.
//! - [`dom_client`]: shared `DomRead`/`DomMut` peer traits and `wasm32`
//!   `"dom"` import bridge (`WasmDom`).

pub mod arena;
pub mod dom_client;
pub mod ring;
pub mod staging;
