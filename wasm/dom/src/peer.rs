//! Shared DOM ABI constants, typed keys, and [`DomRead`] / [`DomMut`] peer
//! traits used by `shomado-html`, `shomado-css`, and native host tests.
//!
//! Splitting immutable [`DomRead`] (`&self`) from mutable [`DomMut`] (`&mut self`)
//! allows CSS selector matching and style resolution to read `&Dom` concurrently
//! across threads on native targets with zero `thread_local!` state.

use crate::Dom;
pub use sho_guest::dom_client::{
    AttachMode, BoundaryKey, DomError, DomMut, DomRead, GetKey, Namespace, NodeId, NodeKind,
    PeerResult, ReadKey, RecordKey, state_bits,
};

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
