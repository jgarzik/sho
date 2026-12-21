//! Shared DOM ABI constants, typed keys, and [`DomRead`] / [`DomMut`] peer
//! traits used by `shomado-html`, `shomado-css`, and native host tests.
//!
//! Splitting immutable [`DomRead`] (`&self`) from mutable [`DomMut`] (`&mut self`)
//! allows CSS selector matching and style resolution to read `&Dom` concurrently
//! across threads on native targets with zero `thread_local!` state.

use crate::Dom;
pub use sho_abi::dom::{
    AttachMode, BoundaryKey, DomError, GetKey, Namespace, NodeId, NodeKind, ReadKey, RecordKey,
    state_bits,
};

/// Result type shared by [`DomRead`] and [`DomMut`] implementations.
pub type PeerResult<T> = std::result::Result<T, DomError>;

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

/// Mutable DOM operations used by `shomado-html` tree construction.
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

impl DomRead for Dom {
    fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64> {
        self.get_scalar(node, key)
    }

    fn read_name(&self, node: NodeId) -> PeerResult<String> {
        let n = self.get(node)?;
        Ok(self.pool_str(n.name).to_owned())
    }

    fn read_data(&self, node: NodeId) -> PeerResult<String> {
        let n = self.get(node)?;
        Ok(n.data.clone())
    }

    fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>> {
        let n = self.get(node)?;
        Ok(self.node_attr(n, name).map(str::to_owned))
    }

    fn revision(&self) -> PeerResult<u64> {
        Ok(self.revision)
    }

    fn change_at(&self, rev: u64) -> PeerResult<NodeId> {
        Ok(self.change(rev))
    }
}

impl DomMut for Dom {
    fn create_node(&mut self, kind: NodeKind, ns: Namespace, value: &str) -> PeerResult<NodeId> {
        self.create(kind, ns, value)
    }

    fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId> {
        self.attach(host, mode)
    }

    fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()> {
        self.insert(parent, child, before)
    }

    fn remove(&mut self, node: NodeId) -> PeerResult<()> {
        self.remove(node)
    }

    fn free_node(&mut self, node: NodeId) -> PeerResult<()> {
        self.free(node)
    }

    fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId> {
        self.clone_node(node, deep)
    }

    fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()> {
        self.data(node, data)
    }

    fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()> {
        self.append_data(node, chunk)
    }

    fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()> {
        self.attr(node, name, value)
    }

    fn init_attr(&mut self, node: NodeId, name: &str, value: &str) -> PeerResult<()> {
        self.init_attr(node, name, value)
    }
}
