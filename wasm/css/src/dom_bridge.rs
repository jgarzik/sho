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
    /// Generational DOM node handle (`(generation << 32) | slot_index`).
    pub type NodeId = i64;

    /// Error codes matching `shomado_dom::DomError`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i64)]
    pub enum DomError {
        Stale = -1,
        Hierarchy = -2,
        Limit = -3,
        Missing = -4,
        Invalid = -5,
    }

    impl DomError {
        #[inline]
        pub const fn from_i64(code: i64) -> Self {
            match code {
                -1 => Self::Stale,
                -2 => Self::Hierarchy,
                -3 => Self::Limit,
                -4 => Self::Missing,
                _ => Self::Invalid,
            }
        }
    }

    /// Result type for peer DOM operations.
    pub type PeerResult<T> = std::result::Result<T, DomError>;

    /// DOM node kind discriminants matching `shomado_dom::peer::NodeKind`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum NodeKind {
        Element = 1,
        Text = 3,
        Document = 9,
        ShadowRoot = 12,
    }

    /// Element namespace discriminants matching `shomado_dom::peer::Namespace`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum Namespace {
        Html = 1,
    }

    /// Scalar property keys matching `shomado_dom::peer::GetKey`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum GetKey {
        Kind = 0,
        Namespace = 1,
        Parent = 2,
        FirstChild = 3,
        PrevSibling = 5,
        NextSibling = 6,
        State = 10,
        Host = 11,
        AssignedSlot = 13,
    }

    /// Text/serialization read keys matching `shomado_dom::peer::ReadKey`.
    pub struct ReadKey;

    impl ReadKey {
        pub const NAME: i32 = 0;
        pub const DATA: i32 = 1;
        pub const ATTR_VALUE: i32 = 2;
    }

    /// Element pseudo-class state bitflags matching `shomado_dom::peer::state_bits`.
    pub mod state_bits {
        pub const HOVER: u32 = 1 << 0;
        pub const FOCUS: u32 = 1 << 1;
        pub const CHECKED: u32 = 1 << 2;
        pub const DEFINED: u32 = 1 << 3;
    }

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
