//! `websho`: sandboxed pure-Rust headless browser built on per-site
//! `seccomp-bpf` jailed native `shomado-js` renderers and an isolated
//! WebAssembly compositor (`font`, `image`, `raster`).

pub mod broker;
pub mod cli;
pub mod compositor;
pub mod cookies;
pub mod http_client;
pub mod json;
pub mod page;
pub mod protocol;
pub mod renderer;
pub mod storage;
pub mod ws_server;

#[allow(dead_code)]
#[path = "../../shojs/src/tls_provider.rs"]
mod tls_provider;

shoken::include_builtin!(font);
shoken::include_builtin!(image);
shoken::include_builtin!(raster);
