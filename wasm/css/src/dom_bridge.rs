//! Read-only peer DOM bridge for `shomado-css`.
//!
//! On native targets, `shomado-css` re-exports [`shomado_dom::peer::DomRead`] directly
//! so multiple threads can match selectors and compute styles concurrently over
//! a shared `&Dom` with zero `thread_local!` state. On `wasm32-unknown-unknown`,
//! `shomado-css` has zero Cargo dependencies and imports read-only `"dom"` queries
//! via symmetric 64-bit word staging (`dom_push_u64` / `dom_pull_u64`).

#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::peer::{
    DomRead, GetKey, Namespace, NodeKind, PeerResult, ReadKey, state_bits,
};
#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::{Dom, DomError, NodeId};

#[cfg(target_arch = "wasm32")]
pub use wasm_peer::{
    DomError, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult, ReadKey, WasmDom,
    state_bits,
};

#[cfg(target_arch = "wasm32")]
mod wasm_peer {
    pub use sho_abi::dom::{DomError, GetKey, Namespace, NodeId, NodeKind, ReadKey, state_bits};

    /// Result type for peer DOM operations.
    pub type PeerResult<T> = std::result::Result<T, DomError>;

    /// Immutable DOM query trait used by CSS selector matching and style computation.
    pub trait DomRead {
        fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64>;
        fn read_name(&self, node: NodeId) -> PeerResult<String>;
        fn read_data(&self, node: NodeId) -> PeerResult<String>;
        fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>>;
        fn revision(&self) -> PeerResult<u64>;
        fn change_at(&self, rev: u64) -> PeerResult<NodeId>;
    }

    /// Zero-sized WASM guest peer client for `"dom"`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct WasmDom;

    #[link(wasm_import_module = "dom")]
    unsafe extern "C" {
        fn dom_stage_reset(slot: i32, cap: i32) -> i64;
        fn dom_push_u64(slot: i32, word: i64, len: i32) -> i64;
        fn dom_pull_u64(offset: i32) -> i64;
        fn dom_get(node: NodeId, key: i32) -> i64;
        fn dom_read(node: NodeId, key: i32) -> i64;
        fn dom_revision() -> i64;
        fn dom_change(rev: i64) -> NodeId;
    }

    #[inline]
    fn check(raw: i64) -> PeerResult<i64> {
        if raw < 0 {
            Err(DomError::from_i64(raw))
        } else {
            Ok(raw)
        }
    }

    fn stage_str(slot: i32, s: &str) -> PeerResult<()> {
        let bytes = s.as_bytes();
        // SAFETY: Core 1.0 scalar imports validated against the linked `dom` instance.
        unsafe {
            check(dom_stage_reset(slot, bytes.len() as i32))?;
            for chunk in bytes.chunks(8) {
                let mut word = [0u8; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                check(dom_push_u64(
                    slot,
                    i64::from_le_bytes(word),
                    chunk.len() as i32,
                ))?;
            }
        }
        Ok(())
    }

    fn read_output(len: i64) -> PeerResult<String> {
        let total = usize::try_from(len).map_err(|_| DomError::Invalid)?;
        let mut buf = Vec::with_capacity(total);
        let mut off = 0usize;
        while off < total {
            // SAFETY: scalar read bounded by `total` returned by `dom_read`.
            let word = unsafe { dom_pull_u64(off as i32) };
            let bytes = word.to_le_bytes();
            let take = (total - off).min(8);
            buf.extend_from_slice(&bytes[..take]);
            off += take;
        }
        String::from_utf8(buf).map_err(|_| DomError::Invalid)
    }

    impl DomRead for WasmDom {
        fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64> {
            // SAFETY: scalar import.
            check(unsafe { dom_get(node, key as i32) })
        }

        fn read_name(&self, node: NodeId) -> PeerResult<String> {
            // SAFETY: scalar import.
            let len = check(unsafe { dom_read(node, ReadKey::NAME) })?;
            read_output(len)
        }

        fn read_data(&self, node: NodeId) -> PeerResult<String> {
            // SAFETY: scalar import.
            let len = check(unsafe { dom_read(node, ReadKey::DATA) })?;
            read_output(len)
        }

        fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>> {
            stage_str(0, name)?;
            // SAFETY: scalar import.
            let raw = unsafe { dom_read(node, ReadKey::ATTR_VALUE) };
            if raw == DomError::Missing as i64 {
                return Ok(None);
            }
            let len = check(raw)?;
            read_output(len).map(Some)
        }

        fn revision(&self) -> PeerResult<u64> {
            // SAFETY: scalar import.
            Ok(check(unsafe { dom_revision() })? as u64)
        }

        fn change_at(&self, rev: u64) -> PeerResult<NodeId> {
            // SAFETY: scalar import.
            check(unsafe { dom_change(rev as i64) })
        }
    }
}
