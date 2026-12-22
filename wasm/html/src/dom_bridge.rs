//! Peer DOM bridge for `shomado-html`.
//!
//! Both native and `wasm32-unknown-unknown` share the canonical `DomRead` /
//! `DomMut` traits from `sho-guest::dom_client`; native tests additionally
//! re-export `shomado_dom::Dom`, while `wasm32` uses `sho_guest::dom_client::WasmDom`.

#[cfg(target_arch = "wasm32")]
pub use sho_guest::dom_client::WasmDom;
pub use sho_guest::dom_client::{
    AttachMode, DomError, DomMut, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult, ReadKey,
};
#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::Dom;
