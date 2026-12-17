//! Peer DOM bridge for `shomado-html`.
//!
//! On native targets, `shomado-html` re-exports [`shomado_dom::peer`] directly so callers
//! pass `&mut Dom` with zero `thread_local!` state. On `wasm32-unknown-unknown`,
//! `shomado-html` has zero Cargo dependencies and calls the linked `"dom"` module
//! through [`WasmDom`] using symmetric 64-bit word staging (`dom_push_u64` /
//! `dom_pull_u64`) and `dom_append_data`.

#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::peer::{
    AttachMode, DomMut, DomRead, GetKey, Namespace, NodeKind, PeerResult, ReadKey,
};
#[cfg(not(target_arch = "wasm32"))]
pub use shomado_dom::{Dom, DomError, NodeId};

#[cfg(target_arch = "wasm32")]
pub use wasm_peer::{
    AttachMode, DomError, DomMut, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult,
    ReadKey, WasmDom,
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
        ProcessingInstruction = 7,
        Comment = 8,
        Document = 9,
        DocumentType = 10,
        DocumentFragment = 11,
    }

    /// Element namespace discriminants matching `shomado_dom::peer::Namespace`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(i32)]
    pub enum Namespace {
        #[default]
        None = 0,
        Html = 1,
        Svg = 2,
        MathMl = 3,
    }

    /// Attachment modes matching `shomado_dom::peer::AttachMode`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AttachMode {
        TemplateContent = 0,
        OpenShadow = 1,
        ClosedShadow = 2,
    }

    /// Scalar property keys matching `shomado_dom::peer::GetKey`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum GetKey {
        Kind = 0,
        Parent = 2,
        FirstChild = 3,
        LastChild = 4,
        PrevSibling = 5,
        NextSibling = 6,
        ShadowRoot = 8,
        AttrCount = 14,
    }

    /// Text/serialization read keys matching `shomado_dom::peer::ReadKey`.
    pub struct ReadKey;

    impl ReadKey {
        pub const NAME: i32 = 0;
        pub const ATTR_VALUE: i32 = 2;
    }

    /// Immutable DOM queries needed by the HTML tree builder.
    pub trait DomRead {
        fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64>;
        fn read_name(&self, node: NodeId) -> PeerResult<String>;
        fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>>;
    }

    /// Mutable DOM operations needed by the HTML tree builder.
    pub trait DomMut: DomRead {
        fn create_node(&mut self, kind: NodeKind, ns: Namespace, value: &str)
        -> PeerResult<NodeId>;
        fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId>;
        fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()>;
        fn remove(&mut self, node: NodeId) -> PeerResult<()>;
        fn free_node(&mut self, node: NodeId) -> PeerResult<()>;
        fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId>;
        fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()>;
        fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()>;
        fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()>;
        fn init_attr(&mut self, node: NodeId, name: &str, value: &str) -> PeerResult<()>;
    }

    /// Zero-sized WASM guest peer client for `"dom"`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct WasmDom;

    #[link(wasm_import_module = "dom")]
    unsafe extern "C" {
        fn dom_stage_reset(slot: i32, cap: i32) -> i64;
        fn dom_push_u64(slot: i32, word: i64, len: i32) -> i64;
        fn dom_pull_u64(offset: i32) -> i64;
        fn dom_create(kind: i32, ns: i32) -> NodeId;
        fn dom_attach(host: NodeId, mode: i32) -> NodeId;
        fn dom_insert(parent: NodeId, child: NodeId, before: NodeId) -> i64;
        fn dom_remove(node: NodeId) -> i64;
        fn dom_free(node: NodeId) -> i64;
        fn dom_clone(node: NodeId, deep: i32) -> NodeId;
        fn dom_set_data(node: NodeId) -> i64;
        fn dom_append_data(node: NodeId) -> i64;
        fn dom_set_attr(node: NodeId, remove: i32) -> i64;
        fn dom_get(node: NodeId, key: i32) -> i64;
        fn dom_read(node: NodeId, key: i32) -> i64;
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
        // SAFETY: Core 1.0 scalar imports resolved against the linked `dom` instance.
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
    }

    impl DomMut for WasmDom {
        fn create_node(
            &mut self,
            kind: NodeKind,
            ns: Namespace,
            value: &str,
        ) -> PeerResult<NodeId> {
            stage_str(0, value)?;
            // SAFETY: scalar import.
            check(unsafe { dom_create(kind as i32, ns as i32) })
        }

        fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId> {
            // SAFETY: scalar import.
            check(unsafe { dom_attach(host, mode as i32) })
        }

        fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()> {
            // SAFETY: scalar import.
            check(unsafe { dom_insert(parent, child, before) })?;
            Ok(())
        }

        fn remove(&mut self, node: NodeId) -> PeerResult<()> {
            // SAFETY: scalar import.
            check(unsafe { dom_remove(node) })?;
            Ok(())
        }

        fn free_node(&mut self, node: NodeId) -> PeerResult<()> {
            // SAFETY: scalar import.
            check(unsafe { dom_free(node) })?;
            Ok(())
        }

        fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId> {
            // SAFETY: scalar import.
            check(unsafe { dom_clone(node, i32::from(deep)) })
        }

        fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()> {
            stage_str(0, data)?;
            // SAFETY: scalar import.
            check(unsafe { dom_set_data(node) })?;
            Ok(())
        }

        fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()> {
            if chunk.is_empty() {
                return Ok(());
            }
            stage_str(0, chunk)?;
            // SAFETY: scalar import.
            check(unsafe { dom_append_data(node) })?;
            Ok(())
        }

        fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()> {
            stage_str(0, name)?;
            match value {
                Some(v) => {
                    stage_str(1, v)?;
                    // SAFETY: scalar import.
                    check(unsafe { dom_set_attr(node, 0) })?;
                }
                None => {
                    // SAFETY: scalar import.
                    check(unsafe { dom_set_attr(node, 1) })?;
                }
            }
            Ok(())
        }

        fn init_attr(&mut self, node: NodeId, name: &str, value: &str) -> PeerResult<()> {
            stage_str(0, name)?;
            stage_str(1, value)?;
            // SAFETY: scalar import.
            check(unsafe { dom_set_attr(node, 2) })?;
            Ok(())
        }
    }
}
