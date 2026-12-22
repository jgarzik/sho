//! `websho`: sandboxed pure-Rust headless browser built on `shoken` and
//! `shomado` (`dom`, `html`, `css`, `js`, `unicode`, `regexp`).

pub mod broker;
pub mod cli;
pub mod cookies;
pub mod http_client;
pub mod json;
pub mod page;
pub mod protocol;
pub mod storage;
pub mod ws_server;

#[allow(dead_code)]
#[path = "../../shojs/src/tls_provider.rs"]
mod tls_provider;

shoken::include_builtin!(unicode);
shoken::include_builtin!(regexp);
shoken::include_builtin!(dom);
shoken::include_builtin!(html);
shoken::include_builtin!(css);
shoken::include_builtin!(js_browser);
