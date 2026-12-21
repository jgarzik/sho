//! Read-only peer DOM bridge for `shomado-css`.
//!
//! Both native and `wasm32-unknown-unknown` share the canonical `DomRead` trait
//! from `sho-guest::dom_client`; native tests additionally re-export
//! `shomado_dom::Dom`, while `wasm32` uses `sho_guest::dom_client::WasmDom`.

#[cfg(target_arch = "wasm32")]
pub use sho_guest::dom_client::WasmDom;
pub use sho_guest::dom_client::{
    DomError, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult, ReadKey, state_bits,
};
#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::Dom;
