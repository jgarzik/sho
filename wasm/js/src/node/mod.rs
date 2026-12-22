//! Opt-in Node.js and Web platform runtime inside `shomado-js`.
//!
//! Strictly inactive by default (leaving pure ECMA-262 / Test262 untouched);
//! activated only when `shojs` sends a framed [`sho_abi::session::SessionReq::NodeHost`]
//! boot request over `eval_ipc`. All host I/O flows through `sho.ring_enter`
//! (`OP_FS_*`, `OP_NET_*`, `OP_DNS_RESOLVE`, `OP_PROC_*`, `OP_IO_CLOSE`,
//! `OP_RANDOM_BYTES`, `OP_TIMEOUT`) plus the `shojs` pure-Rust host service
//! channel (`zlib`, `crypto`, `tls`, `os`, `worker_threads`).

pub mod bindings;
mod boot;
mod codec;
mod console;
mod event_loop;
mod globals;
mod io;
pub mod loader;
pub mod manifest;
mod state;

pub(crate) use boot::verify_cjs_wrapper_containment;
pub use boot::{boot_node_host, check_syntax_request, install_node_host};
pub use manifest::NODE_BUNDLE_SOURCES;
pub use state::NodeBootConfig;

pub(crate) use codec::{HttpAtomCache, WireReader, WireWriter};
pub(crate) use event_loop::{
    PendingAsyncOp, arm_ipc_recv, arm_ipc_recv_with_size, flush_queued_sqes_nonblocking,
    queue_fire_and_forget_sqe, submit_async_op,
};
#[cfg(test)]
pub(crate) use globals::LAZY_NODE_GLOBALS;
pub(crate) use globals::{ensure_bundle_loaded, ensure_node_globals_loaded};
pub(crate) use io::{
    RingFd, StatRecord, normalize_posix_path, realpath_via_service, strip_shebang,
};
pub(crate) use state::{node_state, node_state_mut};

// Service request opcodes and async worker event tags from shared `sho-abi`.
pub use sho_abi::broker::*;
