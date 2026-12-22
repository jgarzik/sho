//! Shared `DomRead` / `DomMut` peer traits and `wasm32` `"dom"` import client
//! (`WasmDom`) for `shomado` document-engine modules (`dom`, `html`, `css`,
//! and future `layout`/`dom-events` modules).

pub use sho_abi::dom::{
    AttachMode, BoundaryKey, DomError, GetKey, Namespace, NodeId, NodeKind, ReadKey, RecordKey,
    state_bits,
};

/// Result type shared by [`DomRead`] and [`DomMut`] implementations.
pub type PeerResult<T> = core::result::Result<T, DomError>;

/// Immutable DOM query interface used by CSS selector matching and style
/// computation. All methods take `&self`, enabling lock-free parallel reads
/// over a shared `&Dom` on native multi-core targets.
pub trait DomRead {
    /// Reads a scalar property of `node`.
    fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64>;

    /// Reads the element tag name, doctype name, or PI target of `node`.
    fn read_name(&self, node: NodeId) -> PeerResult<String>;

    /// Reads the character data of a `Text`, `Cdata`, `Comment`, or `PI` node.
    fn read_data(&self, node: NodeId) -> PeerResult<String>;

    /// Looks up attribute `name` on element `node` (case-sensitive exact match).
    fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>>;

    /// Returns the monotonic DOM mutation revision counter.
    fn revision(&self) -> PeerResult<u64>;

    /// Returns the node handle recorded for revision `rev`, or `0` if evicted.
    fn change_at(&self, rev: u64) -> PeerResult<NodeId>;
}

/// Mutable DOM operations used by `shomado-html` tree construction and DOM
/// mutation clients.
pub trait DomMut: DomRead {
    /// Allocates a new detached node of `kind` and `ns` initialized with `value`.
    fn create_node(&mut self, kind: NodeKind, ns: Namespace, value: &str) -> PeerResult<NodeId>;

    /// Attaches a template content fragment or shadow root to `host`.
    fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId>;

    /// Inserts `child` into `parent` before `before` (`0` appends at the end).
    fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()>;

    /// Detaches `node` from its parent.
    fn remove(&mut self, node: NodeId) -> PeerResult<()>;

    /// Frees detached subtree `node` and reclaims all its handles and memory.
    fn free_node(&mut self, node: NodeId) -> PeerResult<()>;

    /// Clones `node` shallowly or deeply.
    fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId>;

    /// Replaces character data of `node`.
    fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()>;

    /// Appends `chunk` directly to character data of `node` in O(chunk) time.
    fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()>;

    /// Sets or removes (`None`) attribute `name` on element `node`.
    fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()>;

    /// Sets an initial attribute on a detached element during parsing without
    /// emitting observer records, custom-element reactions, or revision churn.
    fn init_attr(&mut self, node: NodeId, name: &str, value: &str) -> PeerResult<()>;
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "dom")]
unsafe extern "C" {
    fn dom_stage_reset(slot: i32, cap: i32) -> i64;
    fn dom_push_u64(slot: i32, word: i64, len: i32) -> i64;
    fn dom_pull_u64(offset: i32) -> i64;
    fn dom_create(kind: i32, ns: i32) -> i64;
    fn dom_attach(host: i64, mode: i32) -> i64;
    fn dom_insert(parent: i64, child: i64, before: i64) -> i64;
    fn dom_remove(node: i64) -> i64;
    fn dom_free(node: i64) -> i64;
    fn dom_clone(node: i64, deep: i32) -> i64;
    fn dom_set_data(node: i64) -> i64;
    fn dom_append_data(node: i64) -> i64;
    fn dom_set_attr(node: i64, remove: i32) -> i64;
    fn dom_get(node: i64, key: i32) -> i64;
    fn dom_read(node: i64, key: i32) -> i64;
    fn dom_revision() -> i64;
    fn dom_change(rev: i64) -> i64;
}

/// Zero-sized `wasm32` handle forwarding [`DomRead`] and [`DomMut`] calls to
/// the peer `"dom"` WebAssembly module linked into the same `shoken::Store`.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug, Default)]
pub struct WasmDom;

#[cfg(target_arch = "wasm32")]
impl WasmDom {
    #[inline]
    fn check(rc: i64) -> PeerResult<i64> {
        if rc < 0 {
            Err(DomError::from_i64(rc))
        } else {
            Ok(rc)
        }
    }

    fn stage_str(slot: i32, s: &str) -> PeerResult<()> {
        let bytes = s.as_bytes();
        let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
        // SAFETY: scalar-only peer WASM import into `"dom"` staging slot.
        Self::check(unsafe { dom_stage_reset(slot, cap) })?;
        let mut off = 0usize;
        while off < bytes.len() {
            let take = (bytes.len() - off).min(8);
            let mut word = [0u8; 8];
            word[..take].copy_from_slice(&bytes[off..off + take]);
            // SAFETY: scalar-only peer WASM import into `"dom"` staging slot.
            Self::check(unsafe { dom_push_u64(slot, i64::from_le_bytes(word), take as i32) })?;
            off += take;
        }
        Ok(())
    }

    fn read_output(len: i64) -> PeerResult<String> {
        let len = usize::try_from(len).map_err(|_| DomError::Invalid)?;
        let mut out = Vec::with_capacity(len);
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(8);
            // SAFETY: scalar-only peer WASM import from `"dom"` output buffer.
            let word = unsafe { dom_pull_u64(off as i32) }.to_le_bytes();
            out.extend_from_slice(&word[..take]);
            off += take;
        }
        String::from_utf8(out).map_err(|_| DomError::Invalid)
    }
}

#[cfg(target_arch = "wasm32")]
impl DomRead for WasmDom {
    fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_get(node, key as i32) })
    }

    fn read_name(&self, node: NodeId) -> PeerResult<String> {
        // SAFETY: scalar-only peer WASM import.
        let len = Self::check(unsafe { dom_read(node, ReadKey::NAME) })?;
        Self::read_output(len)
    }

    fn read_data(&self, node: NodeId) -> PeerResult<String> {
        // SAFETY: scalar-only peer WASM import.
        let len = Self::check(unsafe { dom_read(node, ReadKey::DATA) })?;
        Self::read_output(len)
    }

    fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>> {
        Self::stage_str(0, name)?;
        // SAFETY: scalar-only peer WASM import.
        let rc = unsafe { dom_read(node, ReadKey::ATTR_VALUE) };
        if rc == DomError::Missing as i64 {
            return Ok(None);
        }
        let len = Self::check(rc)?;
        Ok(Some(Self::read_output(len)?))
    }

    fn revision(&self) -> PeerResult<u64> {
        // SAFETY: scalar-only peer WASM import.
        let rev = Self::check(unsafe { dom_revision() })?;
        Ok(rev as u64)
    }

    fn change_at(&self, rev: u64) -> PeerResult<NodeId> {
        let rev_i = i64::try_from(rev).map_err(|_| DomError::Invalid)?;
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_change(rev_i) })
    }
}

#[cfg(target_arch = "wasm32")]
impl DomMut for WasmDom {
    fn create_node(&mut self, kind: NodeKind, ns: Namespace, value: &str) -> PeerResult<NodeId> {
        Self::stage_str(0, value)?;
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_create(kind as i32, ns as i32) })
    }

    fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_attach(host, mode as i32) })
    }

    fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_insert(parent, child, before) })?;
        Ok(())
    }

    fn remove(&mut self, node: NodeId) -> PeerResult<()> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_remove(node) })?;
        Ok(())
    }

    fn free_node(&mut self, node: NodeId) -> PeerResult<()> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_free(node) })?;
        Ok(())
    }

    fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId> {
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_clone(node, i32::from(deep)) })
    }

    fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()> {
        Self::stage_str(0, data)?;
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_set_data(node) })?;
        Ok(())
    }

    fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        Self::stage_str(0, chunk)?;
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_append_data(node) })?;
        Ok(())
    }

    fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()> {
        Self::stage_str(0, name)?;
        let remove = if let Some(v) = value {
            Self::stage_str(1, v)?;
            0
        } else {
            1
        };
        // SAFETY: scalar-only peer WASM import.
        Self::check(unsafe { dom_set_attr(node, remove) })?;
        Ok(())
    }

    fn init_attr(&mut self, node: NodeId, name: &str, value: &str) -> PeerResult<()> {
        Self::stage_str(0, name)?;
        Self::stage_str(1, value)?;
        // SAFETY: scalar-only peer WASM import (`mode = 2` = parser initial attr).
        Self::check(unsafe { dom_set_attr(node, 2) })?;
        Ok(())
    }
}
