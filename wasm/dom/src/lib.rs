//! `shomado-dom`: standalone pure-Rust generational arena DOM tree component for
//! `sho` (`shomado_dom.wasm`).
//!
//! Design invariants:
//! - Positive `i64` node handles ([`NodeId`]) pack a 32-bit generation above a
//!   32-bit dense slot index (`(gen << 32) | idx`). Zero represents null/absent.
//! - Detached subtrees remain live until explicitly released via [`Dom::free`].
//! - All string names and attribute keys/values live in a dense `Send + Sync`
//!   reference-counted [`StringPool`] (`AtomId(u32)`), eliminating atomic `Arc`
//!   bouncing and bounding total heap footprint under [`MAX_BYTES`].
//! - All mutation queues (`observers`, `reactions`, `slot_changes`, `changes`),
//!   node counts, tree depth, attribute counts, ranges, and iterators enforce
//!   hard resource caps so untrusted input can never OOM or panic the guest.

#[cfg(target_arch = "wasm32")]
mod abi;
pub mod peer;
pub mod pool;

#[cfg(target_arch = "wasm32")]
pub use abi::*;
pub use peer::{
    AttachMode, BoundaryKey, DomMut, DomRead, GetKey, Namespace, NodeKind, PeerResult, ReadKey,
    RecordKey, state_bits,
};
pub use pool::{AtomId, StringPool};

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write as _;

/// Generational 64-bit DOM node handle (`(generation << 32) | slot_index`).
/// `0` denotes the absent/null node.
pub type NodeId = i64;

/// Maximum live nodes permitted in a single [`Dom`] store.
pub const MAX_NODES: usize = 100_000;
/// Maximum ancestor/nesting depth permitted in a DOM tree.
pub const MAX_DEPTH: usize = 512;
/// Maximum combined bytes across interned atoms, node overhead, attribute vectors,
/// and character-data nodes.
pub const MAX_BYTES: usize = 12 << 20;
/// Accounted structural overhead per live node in [`MAX_BYTES`].
const NODE_OVERHEAD_BYTES: usize = 64;
/// Accounted structural overhead per attribute `(AtomId, AtomId)` pair in [`MAX_BYTES`].
const ATTR_ENTRY_BYTES: usize = size_of::<(AtomId, AtomId)>();
/// Maximum attributes permitted on a single element.
pub const MAX_ATTRS_PER_ELEMENT: usize = 4_096;
/// Maximum live ranges or tree iterators tracked simultaneously.
pub const MAX_TRACKED_HANDLES: usize = 4_096;
/// Maximum queued mutation records retained per watched root.
pub const MAX_OBSERVER_RECORDS_PER_NODE: usize = 4_096;
/// Maximum combined old-value bytes retained across all observer queues.
pub const MAX_OBSERVER_BYTES: usize = 4 << 20;
/// Maximum queued custom-element reactions retained before dropping oldest.
pub const MAX_REACTIONS: usize = 16_384;
/// Maximum coalesced slot-change notifications retained.
pub const MAX_SLOT_CHANGES: usize = 4_096;
/// Maximum recent revision-to-node entries retained for incremental restyling.
pub const MAX_CHANGES: usize = 4_096;

/// Negative status codes returned across the Core 1.0 WASM `dom_*` ABI.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(i32)]
pub enum DomError {
    /// Handle was freed or never existed (generation mismatch).
    Stale = -1,
    /// Operation violates DOM tree hierarchy or cycle constraints.
    Hierarchy = -2,
    /// Resource cap (nodes, depth, bytes, attributes, or tracked handles) exceeded.
    Limit = -3,
    /// Requested child, attribute, observer, or queue entry does not exist.
    Missing = -4,
    /// Invalid node kind, key, offset, UTF-8/UTF-16 encoding, or argument.
    Invalid = -5,
}

impl DomError {
    /// Short human-readable diagnostic message exposed via `dom_last_error_*`.
    #[inline]
    pub const fn message(self) -> &'static str {
        match self {
            Self::Stale => "stale or freed DOM handle",
            Self::Hierarchy => "DOM hierarchy constraint violated",
            Self::Limit => "DOM resource limit exceeded",
            Self::Missing => "DOM target or entry not found",
            Self::Invalid => "invalid DOM argument or encoding",
        }
    }
}

/// Result alias for [`Dom`] operations.
pub type Result<T> = std::result::Result<T, DomError>;

/// Single arena-resident DOM node.
#[derive(Clone, Debug)]
pub struct Node {
    pub kind: NodeKind,
    pub ns: Namespace,
    pub name: AtomId,
    pub data: String,
    pub parent: NodeId,
    pub prev_sibling: NodeId,
    pub next_sibling: NodeId,
    pub owner: NodeId,
    pub host: NodeId,
    pub shadow: NodeId,
    pub shadow_closed: bool,
    pub content: NodeId,
    pub state: u32,
    pub children: Vec<NodeId>,
    pub attrs: Vec<(AtomId, AtomId)>,
}

impl Node {
    fn new(kind: NodeKind, ns: Namespace) -> Self {
        Self {
            kind,
            ns,
            name: AtomId::EMPTY,
            data: String::new(),
            parent: 0,
            prev_sibling: 0,
            next_sibling: 0,
            owner: 0,
            host: 0,
            shadow: 0,
            shadow_closed: false,
            content: 0,
            state: 0,
            children: Vec::new(),
            attrs: Vec::new(),
        }
    }
}

/// Mutation record queued on watched ancestor nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub target: NodeId,
    pub added: Vec<NodeId>,
    pub removed: Vec<NodeId>,
    pub previous: NodeId,
    pub next: NodeId,
    pub attribute: Option<String>,
    pub old: Option<String>,
}

impl Record {
    fn byte_len(&self) -> usize {
        self.attribute.as_ref().map_or(0, String::len)
            + self.old.as_ref().map_or(0, String::len)
            + (self.added.len() + self.removed.len()) * size_of::<NodeId>()
    }
}

/// Live DOM boundary point `(container_node, offset)`.
///
/// For character-data nodes (`Text`, `Cdata`, `Comment`, `PI`), `offset` is
/// measured in UTF-16 code units; for container nodes it is a child index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point(pub NodeId, pub usize);

/// Generational arena DOM store (`Send + Sync`, zero ambient imports).
pub struct Dom {
    slots: Vec<(u32, Option<Node>)>,
    free: Vec<usize>,
    live_count: usize,
    data_bytes: usize,
    pool: StringPool,
    pub ranges: BTreeMap<NodeId, [Point; 2]>,
    pub iterators: BTreeMap<NodeId, (NodeId, NodeId)>,
    pub observers: BTreeMap<NodeId, VecDeque<Record>>,
    observer_bytes: usize,
    pub reactions: VecDeque<(NodeId, NodeId)>,
    pub slot_changes: VecDeque<NodeId>,
    pub changes: VecDeque<NodeId>,
    pub revision: u64,
}

impl Default for Dom {
    fn default() -> Self {
        Self::new()
    }
}

impl Dom {
    /// Creates an empty DOM arena store.
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live_count: 0,
            data_bytes: 0,
            pool: StringPool::new(),
            ranges: BTreeMap::new(),
            iterators: BTreeMap::new(),
            observers: BTreeMap::new(),
            observer_bytes: 0,
            reactions: VecDeque::new(),
            slot_changes: VecDeque::new(),
            changes: VecDeque::new(),
            revision: 0,
        }
    }

    /// Number of currently live nodes (accurately excluding retired slots).
    #[inline]
    pub fn live(&self) -> usize {
        self.live_count
    }

    /// Combined UTF-8 bytes stored in interned atoms and node character data.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.data_bytes.saturating_add(self.pool.total_bytes())
    }

    /// Resolves an interned [`AtomId`] into its `&str`.
    #[inline]
    pub fn pool_str(&self, id: AtomId) -> &str {
        self.pool.get(id)
    }

    /// Looks up attribute `name` on `node` without allocating.
    #[inline]
    pub fn node_attr<'a>(&'a self, node: &Node, name: &str) -> Option<&'a str> {
        node.attrs
            .iter()
            .find(|&&(k, _)| self.pool.get(k) == name)
            .map(|&(_, v)| self.pool.get(v))
    }

    /// Returns a shared reference to live node `handle`, or [`DomError::Stale`].
    #[inline]
    pub fn get(&self, handle: NodeId) -> Result<&Node> {
        if handle <= 0 {
            return Err(DomError::Stale);
        }
        self.slots
            .get(handle as u32 as usize)
            .filter(|s| i64::from(s.0) == (handle >> 32))
            .and_then(|s| s.1.as_ref())
            .ok_or(DomError::Stale)
    }

    #[inline]
    fn edit(&mut self, handle: NodeId) -> Result<&mut Node> {
        if handle <= 0 {
            return Err(DomError::Stale);
        }
        self.slots
            .get_mut(handle as u32 as usize)
            .filter(|s| i64::from(s.0) == (handle >> 32))
            .and_then(|s| s.1.as_mut())
            .ok_or(DomError::Stale)
    }

    /// Allocates a new detached DOM node initialized with `value`.
    pub fn create(&mut self, kind: NodeKind, ns: Namespace, value: &str) -> Result<NodeId> {
        if self.live_count >= MAX_NODES {
            return Err(DomError::Limit);
        }
        let base_overhead = self
            .total_bytes()
            .checked_add(NODE_OVERHEAD_BYTES)
            .ok_or(DomError::Limit)?;
        if base_overhead > MAX_BYTES {
            return Err(DomError::Limit);
        }
        let mut node = Node::new(kind, ns);
        if matches!(kind, NodeKind::Text | NodeKind::Cdata | NodeKind::Comment) {
            let next_bytes = base_overhead
                .checked_add(value.len())
                .ok_or(DomError::Limit)?;
            if next_bytes > MAX_BYTES {
                return Err(DomError::Limit);
            }
            node.data = value.to_owned();
            self.data_bytes += NODE_OVERHEAD_BYTES + value.len();
        } else {
            let other = self
                .data_bytes
                .checked_add(NODE_OVERHEAD_BYTES)
                .ok_or(DomError::Limit)?;
            node.name = self.pool.intern(value, other, MAX_BYTES)?;
            self.data_bytes = other;
        }

        let slot_idx = match self.free.pop() {
            Some(i) => i,
            None => {
                self.slots.push((1, None));
                self.slots.len() - 1
            }
        };
        let handle = (i64::from(self.slots[slot_idx].0) << 32) | (slot_idx as i64);
        if kind == NodeKind::Document {
            node.owner = handle;
        }
        self.slots[slot_idx].1 = Some(node);
        self.live_count += 1;
        Ok(handle)
    }

    /// Reads scalar property `key` of `handle`.
    pub fn get_scalar(&self, handle: NodeId, key: GetKey) -> Result<i64> {
        let n = self.get(handle)?;
        Ok(match key {
            GetKey::Kind => n.kind as i64,
            GetKey::Namespace => n.ns as i64,
            GetKey::Parent => n.parent,
            GetKey::FirstChild => n.children.first().copied().unwrap_or(0),
            GetKey::LastChild => n.children.last().copied().unwrap_or(0),
            GetKey::PrevSibling => self.sibling(handle, false)?,
            GetKey::NextSibling => self.sibling(handle, true)?,
            GetKey::OwnerDocument => n.owner,
            GetKey::ShadowRoot => n.shadow,
            GetKey::TemplateContent => n.content,
            GetKey::State => i64::from(n.state),
            GetKey::Host => n.host,
            GetKey::LifetimeRoot => self.root(handle, true)?,
            GetKey::AssignedSlot => self.assigned_slot(handle)?,
            GetKey::AttrCount => n.attrs.len() as i64,
            GetKey::ShadowClosed => i64::from(n.shadow_closed),
        })
    }

    /// Walks up to the root of `handle` (crossing `host` links when `include_hosts` is true).
    pub fn root(&self, mut handle: NodeId, include_hosts: bool) -> Result<NodeId> {
        loop {
            let n = self.get(handle)?;
            let parent = if include_hosts && n.parent == 0 {
                n.host
            } else {
                n.parent
            };
            if parent == 0 {
                return Ok(handle);
            }
            handle = parent;
        }
    }

    fn ancestors(&self, mut handle: NodeId, include_hosts: bool) -> Result<Vec<NodeId>> {
        let mut path = Vec::new();
        while handle != 0 {
            path.push(handle);
            let n = self.get(handle)?;
            handle = if include_hosts && n.parent == 0 {
                n.host
            } else {
                n.parent
            };
        }
        Ok(path)
    }

    fn walk(&self, handle: NodeId, include_hosts: bool) -> Result<Vec<(NodeId, usize)>> {
        let mut stack = vec![(handle, 0usize)];
        let mut out = Vec::new();
        while let Some((cur, depth)) = stack.pop() {
            let n = self.get(cur)?;
            out.push((cur, depth));
            if include_hosts {
                if n.content != 0 {
                    stack.push((n.content, depth + 1));
                }
                if n.shadow != 0 {
                    stack.push((n.shadow, depth + 1));
                }
            }
            stack.extend(n.children.iter().rev().map(|&c| (c, depth + 1)));
        }
        Ok(out)
    }

    /// Attaches a `<template>` content fragment or `ShadowRoot` to element `host`.
    pub fn attach(&mut self, host: NodeId, mode: AttachMode) -> Result<NodeId> {
        let n = self.get(host)?;
        let is_shadow = matches!(mode, AttachMode::OpenShadow | AttachMode::ClosedShadow);
        if n.kind != NodeKind::Element
            || (is_shadow && n.shadow != 0)
            || (!is_shadow && n.content != 0)
        {
            return Err(DomError::Hierarchy);
        }
        if self.ancestors(host, true)?.len() >= MAX_DEPTH {
            return Err(DomError::Limit);
        }
        let owner = n.owner;
        let child_kind = if is_shadow {
            NodeKind::ShadowRoot
        } else {
            NodeKind::DocumentFragment
        };
        let child = self.create(child_kind, Namespace::None, "")?;
        let child_node = self.edit(child)?;
        child_node.host = host;
        child_node.owner = owner;
        child_node.shadow_closed = mode == AttachMode::ClosedShadow;
        if is_shadow {
            self.edit(host)?.shadow = child;
        } else {
            self.edit(host)?.content = child;
        }
        self.changed(host);
        Ok(child)
    }

    fn changed(&mut self, handle: NodeId) {
        self.revision = self.revision.wrapping_add(1);
        if self.changes.len() == MAX_CHANGES {
            self.changes.pop_front();
        }
        self.changes.push_back(handle);
    }

    /// Returns the node handle mutated at `rev`, or `0` if outside the ring buffer.
    pub fn change(&self, rev: u64) -> NodeId {
        let Some(age) = self.revision.checked_sub(rev) else {
            return 0;
        };
        usize::try_from(age)
            .ok()
            .and_then(|a| a.checked_add(1))
            .and_then(|offset| self.changes.len().checked_sub(offset))
            .and_then(|i| self.changes.get(i))
            .copied()
            .unwrap_or(0)
    }

    /// Sets element pseudo-class state bitflags (`state_bits::*`).
    pub fn state(&mut self, handle: NodeId, bits: u32) -> Result<()> {
        self.edit(handle)?.state = bits;
        self.changed(handle);
        Ok(())
    }

    fn push_reaction(&mut self, element: NodeId, payload: NodeId) {
        if self.reactions.len() >= MAX_REACTIONS {
            self.reactions.pop_front();
        }
        self.reactions.push_back((element, payload));
    }

    fn notify(&mut self, record: Record) {
        self.changed(record.target);
        for &node in record.added.iter().chain(&record.removed) {
            self.changed(node);
        }
        if self.observers.is_empty() {
            return;
        }
        let mut ancestors = Vec::new();
        let mut cur = record.target;
        while cur != 0 {
            if self.observers.contains_key(&cur) {
                ancestors.push(cur);
            }
            cur = self.get(cur).map_or(0, |n| n.parent);
        }
        for watched in ancestors {
            let rec_bytes = record.byte_len();
            if rec_bytes > MAX_OBSERVER_BYTES {
                continue;
            }
            let Some(queue) = self.observers.get_mut(&watched) else {
                continue;
            };
            while queue.len() >= MAX_OBSERVER_RECORDS_PER_NODE {
                if let Some(dropped) = queue.pop_front() {
                    self.observer_bytes = self.observer_bytes.saturating_sub(dropped.byte_len());
                }
            }
            while self.observer_bytes.saturating_add(rec_bytes) > MAX_OBSERVER_BYTES {
                if let Some(dropped) = queue.pop_front() {
                    self.observer_bytes = self.observer_bytes.saturating_sub(dropped.byte_len());
                } else {
                    break;
                }
            }
            if self.observer_bytes.saturating_add(rec_bytes) <= MAX_OBSERVER_BYTES {
                self.observer_bytes += rec_bytes;
                queue.push_back(record.clone());
            }
        }
    }

    /// Enables or disables mutation observation on subtree `handle`.
    pub fn set_watch(&mut self, handle: NodeId, enabled: bool) -> Result<()> {
        self.get(handle)?;
        if enabled {
            self.observers.entry(handle).or_default();
        } else if let Some(queue) = self.observers.remove(&handle) {
            let bytes: usize = queue.iter().map(Record::byte_len).sum();
            self.observer_bytes = self.observer_bytes.saturating_sub(bytes);
        }
        Ok(())
    }

    /// Pops and returns the oldest queued mutation record for `watched`.
    pub fn pop_record(&mut self, watched: NodeId) -> Result<Record> {
        let queue = self.observers.get_mut(&watched).ok_or(DomError::Missing)?;
        let rec = queue.pop_front().ok_or(DomError::Missing)?;
        self.observer_bytes = self.observer_bytes.saturating_sub(rec.byte_len());
        Ok(rec)
    }

    fn has_observer_for(&self, handle: NodeId) -> bool {
        if self.observers.is_empty() {
            return false;
        }
        let mut cur = handle;
        let mut depth = 0usize;
        while cur != 0 && depth <= MAX_DEPTH {
            if self.observers.contains_key(&cur) {
                return true;
            }
            let Ok(n) = self.get(cur) else {
                break;
            };
            cur = n.parent;
            depth += 1;
        }
        false
    }

    #[inline]
    fn is_custom_element(&self, node: &Node) -> bool {
        node.kind == NodeKind::Element
            && node.ns == Namespace::Html
            && is_valid_custom_element_name(self.pool.get(node.name))
    }

    /// Sets or removes (`None`) attribute `key` on element `handle`.
    pub fn attr(&mut self, handle: NodeId, key: &str, value: Option<&str>) -> Result<()> {
        self.set_attr_inner(handle, key, value, true)
    }

    /// Sets an initial attribute on a newly created detached element without
    /// emitting observer records, custom-element reactions, or revision churn.
    pub fn init_attr(&mut self, handle: NodeId, key: &str, value: &str) -> Result<()> {
        self.set_attr_inner(handle, key, Some(value), false)
    }

    fn set_attr_inner(
        &mut self,
        handle: NodeId,
        key: &str,
        value: Option<&str>,
        emit_events: bool,
    ) -> Result<()> {
        let n = self.get(handle)?;
        if n.kind != NodeKind::Element || key.is_empty() {
            return Err(DomError::Invalid);
        }
        let pos = n.attrs.iter().position(|&(k, _)| self.pool.get(k) == key);
        if pos.is_none() && value.is_none() {
            return Ok(());
        }
        if pos.is_none() && n.attrs.len() >= MAX_ATTRS_PER_ELEMENT {
            return Err(DomError::Limit);
        }
        let extra_struct_bytes = if pos.is_none() && value.is_some() {
            ATTR_ENTRY_BYTES
        } else {
            0
        };
        let next_data_bytes = self
            .data_bytes
            .checked_add(extra_struct_bytes)
            .ok_or(DomError::Limit)?;
        if next_data_bytes
            .checked_add(self.pool.total_bytes())
            .ok_or(DomError::Limit)?
            > MAX_BYTES
        {
            return Err(DomError::Limit);
        }
        let old_ids = pos.map(|i| n.attrs[i]);
        let is_custom = self.is_custom_element(n);
        let old_str = if emit_events && self.has_observer_for(handle) {
            old_ids.map(|(_, v)| self.pool.get(v).to_owned())
        } else {
            None
        };
        let slots = if emit_events {
            self.slots_before(handle)?
        } else {
            Vec::new()
        };

        let new_pair = match value {
            Some(v) => {
                let k_id = self.pool.intern(key, next_data_bytes, MAX_BYTES)?;
                let v_id = match self.pool.intern(v, next_data_bytes, MAX_BYTES) {
                    Ok(id) => id,
                    Err(e) => {
                        self.pool.release(k_id);
                        return Err(e);
                    }
                };
                Some((k_id, v_id))
            }
            None => None,
        };

        let attrs = &mut self.edit(handle)?.attrs;
        match (pos, new_pair) {
            (Some(i), Some((k_id, v_id))) => {
                let (old_k, old_v) = attrs[i];
                attrs[i] = (k_id, v_id);
                self.pool.release(old_k);
                self.pool.release(old_v);
            }
            (Some(i), None) => {
                let (old_k, old_v) = attrs.remove(i);
                self.pool.release(old_k);
                self.pool.release(old_v);
                self.data_bytes = self.data_bytes.saturating_sub(ATTR_ENTRY_BYTES);
            }
            (None, Some(pair)) => {
                attrs.push(pair);
                self.data_bytes = next_data_bytes;
            }
            (None, None) => {}
        }

        if emit_events {
            self.notify(Record {
                target: handle,
                attribute: Some(key.to_owned()),
                old: old_str,
                added: Vec::new(),
                removed: Vec::new(),
                previous: 0,
                next: 0,
            });
            if is_custom {
                self.push_reaction(handle, handle);
            }
            self.check_slots(slots)?;
        }
        Ok(())
    }

    /// Replaces character data of `handle` (clamping live range offsets).
    pub fn data(&mut self, handle: NodeId, text: &str) -> Result<()> {
        self.set_data_inner(handle, text, true)
    }

    fn set_data_inner(&mut self, handle: NodeId, text: &str, emit_events: bool) -> Result<()> {
        let n = self.get(handle)?;
        if !matches!(
            n.kind,
            NodeKind::Text
                | NodeKind::Cdata
                | NodeKind::Comment
                | NodeKind::ProcessingInstruction
                | NodeKind::Attribute
                | NodeKind::DocumentType
        ) {
            return Err(DomError::Invalid);
        }
        let old_len = n.data.len();
        let next_data_bytes = self
            .data_bytes
            .saturating_sub(old_len)
            .checked_add(text.len())
            .ok_or(DomError::Limit)?;
        if next_data_bytes
            .checked_add(self.pool.total_bytes())
            .ok_or(DomError::Limit)?
            > MAX_BYTES
        {
            return Err(DomError::Limit);
        }
        let record_old = emit_events && self.has_observer_for(handle);
        let old = std::mem::replace(&mut self.edit(handle)?.data, text.to_owned());
        self.data_bytes = next_data_bytes;

        // WHATWG DOM "replace data(node, 0, old_len, text)": live range offsets
        // inside the replaced span reset to offset 0.
        if !self.ranges.is_empty() {
            for Point(x, offset) in self.ranges.values_mut().flatten() {
                if *x == handle && *offset > 0 {
                    *offset = 0;
                }
            }
        }
        if emit_events {
            self.notify(Record {
                target: handle,
                attribute: None,
                old: record_old.then_some(old),
                added: Vec::new(),
                removed: Vec::new(),
                previous: 0,
                next: 0,
            });
        }
        Ok(())
    }

    /// Appends `chunk` directly to character data of `handle` in O(chunk) time.
    pub fn append_data(&mut self, handle: NodeId, chunk: &str) -> Result<()> {
        let n = self.get(handle)?;
        if !matches!(
            n.kind,
            NodeKind::Text
                | NodeKind::Cdata
                | NodeKind::Comment
                | NodeKind::ProcessingInstruction
                | NodeKind::Attribute
        ) {
            return Err(DomError::Invalid);
        }
        if chunk.is_empty() {
            return Ok(());
        }
        let next_data_bytes = self
            .data_bytes
            .checked_add(chunk.len())
            .ok_or(DomError::Limit)?;
        if next_data_bytes
            .checked_add(self.pool.total_bytes())
            .ok_or(DomError::Limit)?
            > MAX_BYTES
        {
            return Err(DomError::Limit);
        }
        let old = if self.has_observer_for(handle) {
            Some(self.get(handle)?.data.clone())
        } else {
            None
        };
        self.edit(handle)?.data.push_str(chunk);
        self.data_bytes = next_data_bytes;
        self.notify(Record {
            target: handle,
            attribute: None,
            old,
            added: Vec::new(),
            removed: Vec::new(),
            previous: 0,
            next: 0,
        });
        Ok(())
    }

    /// Returns the previous (`next == false`) or next (`next == true`) sibling
    /// of `handle` in O(1) time, or `0` if none.
    #[inline]
    pub fn sibling(&self, handle: NodeId, next: bool) -> Result<NodeId> {
        let n = self.get(handle)?;
        Ok(if next { n.next_sibling } else { n.prev_sibling })
    }

    /// Removes `handle` from its parent, emitting mutation notifications.
    pub fn remove(&mut self, handle: NodeId) -> Result<()> {
        self.detach(handle, true)
    }

    fn detach(&mut self, handle: NodeId, emit_notify: bool) -> Result<()> {
        let parent = self.get(handle)?.parent;
        if parent == 0 {
            return Err(DomError::Missing);
        }
        let slots = self.slots_before(parent)?;
        let children = &self.get(parent)?.children;
        let idx = children
            .iter()
            .position(|&v| v == handle)
            .ok_or(DomError::Missing)?;
        let previous = children.get(idx.wrapping_sub(1)).copied().unwrap_or(0);
        let next = children.get(idx + 1).copied().unwrap_or(0);

        if !self.ranges.is_empty() || !self.iterators.is_empty() {
            let subtree: HashSet<NodeId> =
                self.walk(handle, false)?.into_iter().map(|v| v.0).collect();
            let preceding = if previous == 0 {
                parent
            } else {
                self.walk(previous, false)?
                    .last()
                    .ok_or(DomError::Missing)?
                    .0
            };
            for point in self.ranges.values_mut().flatten() {
                if subtree.contains(&point.0) {
                    *point = Point(parent, idx);
                } else if point.0 == parent && point.1 > idx {
                    point.1 -= 1;
                }
            }
            for (root, cur) in self.iterators.values_mut() {
                if !subtree.contains(root) && subtree.contains(cur) {
                    *cur = preceding;
                }
            }
        }

        self.edit(parent)?.children.remove(idx);
        {
            let node = self.edit(handle)?;
            node.parent = 0;
            node.prev_sibling = 0;
            node.next_sibling = 0;
        }
        if previous != 0 {
            self.edit(previous)?.next_sibling = next;
        }
        if next != 0 {
            self.edit(next)?.prev_sibling = previous;
        }
        let custom_removed: Vec<NodeId> = self
            .walk(handle, false)?
            .into_iter()
            .filter_map(|(sub, _)| {
                self.get(sub)
                    .ok()
                    .filter(|n| self.is_custom_element(n))
                    .map(|_| sub)
            })
            .collect();
        if emit_notify {
            self.notify(Record {
                target: parent,
                added: Vec::new(),
                removed: vec![handle],
                previous,
                next,
                attribute: None,
                old: None,
            });
        }
        for sub in custom_removed {
            self.push_reaction(sub, 0);
        }
        self.check_slots(slots)
    }

    /// Inserts `child` (or all children of a `DocumentFragment`) into `parent`
    /// before `before` (`0` appends at the end).
    pub fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> Result<()> {
        self.splice(parent, child, before, false, true)
    }

    /// Replaces `old` inside `parent` with `child`.
    pub fn replace(&mut self, parent: NodeId, child: NodeId, old: NodeId) -> Result<()> {
        if old == 0 {
            return Err(DomError::Missing);
        }
        self.splice(parent, child, old, true, true)
    }

    fn splice(
        &mut self,
        parent: NodeId,
        child: NodeId,
        mut before: NodeId,
        replace: bool,
        emit_events: bool,
    ) -> Result<()> {
        let parent_node = self.get(parent)?;
        let parent_kind = parent_node.kind;
        let owner = parent_node.owner;
        if !matches!(
            parent_kind,
            NodeKind::Document
                | NodeKind::Element
                | NodeKind::DocumentFragment
                | NodeKind::ShadowRoot
        ) {
            return Err(DomError::Hierarchy);
        }
        if before != 0 && self.get(before)?.parent != parent {
            return Err(DomError::Missing);
        }
        let path = self.ancestors(parent, true)?;
        let child_node = self.get(child)?;
        let is_fragment = child_node.kind == NodeKind::DocumentFragment;
        if path.contains(&child) || (child_node.host != 0 && !is_fragment) {
            return Err(DomError::Hierarchy);
        }
        let added = if is_fragment {
            child_node.children.clone()
        } else {
            vec![child]
        };

        for &item in &added {
            let k = self.get(item)?.kind;
            if matches!(
                k,
                NodeKind::Document | NodeKind::ShadowRoot | NodeKind::Attribute
            ) || (k == NodeKind::DocumentType && parent_kind != NodeKind::Document)
                || (matches!(k, NodeKind::Text | NodeKind::Cdata)
                    && parent_kind == NodeKind::Document)
            {
                return Err(DomError::Hierarchy);
            }
            if self
                .walk(item, true)?
                .iter()
                .any(|&(_, depth)| path.len() + depth >= MAX_DEPTH)
            {
                return Err(DomError::Limit);
            }
        }
        if child == before {
            return Ok(());
        }
        if parent_kind == NodeKind::Document {
            let parent_children = &self.get(parent)?.children;
            let mut kinds = Vec::new();
            for &c in parent_children.iter().chain(std::iter::once(&0)) {
                if c == before {
                    for &item in &added {
                        kinds.push(self.get(item)?.kind);
                    }
                }
                if c != 0 && c != child && (!replace || c != before) {
                    kinds.push(self.get(c)?.kind);
                }
            }
            kinds.retain(|k| matches!(*k, NodeKind::DocumentType | NodeKind::Element));
            if !matches!(
                kinds.as_slice(),
                [] | [NodeKind::DocumentType]
                    | [NodeKind::Element]
                    | [NodeKind::DocumentType, NodeKind::Element]
            ) {
                return Err(DomError::Hierarchy);
            }
        }

        for &item in &added {
            if self.get(item)?.parent != 0 {
                self.detach(item, emit_events && !is_fragment)?;
            }
        }
        if emit_events && is_fragment && !added.is_empty() {
            self.notify(Record {
                target: child,
                added: Vec::new(),
                removed: added.clone(),
                previous: 0,
                next: 0,
                attribute: None,
                old: None,
            });
        }
        let mut removed = Vec::new();
        if replace {
            let old = before;
            before = self.sibling(old, true)?;
            self.detach(old, false)?;
            removed.push(old);
        }
        if added.is_empty() && !replace {
            return Ok(());
        }

        let slots = if emit_events {
            self.slots_before(parent)?
        } else {
            Vec::new()
        };
        let children = &self.get(parent)?.children;
        let insert_idx = if before == 0 {
            children.len()
        } else {
            children
                .iter()
                .position(|&c| c == before)
                .ok_or(DomError::Missing)?
        };
        let previous = children
            .get(insert_idx.wrapping_sub(1))
            .copied()
            .unwrap_or(0);

        for Point(x, offset) in self.ranges.values_mut().flatten() {
            if *x == parent && *offset > insert_idx {
                *offset += added.len();
            }
        }
        for (offset_i, &item) in added.iter().enumerate() {
            let prev_sib = if offset_i == 0 {
                previous
            } else {
                added[offset_i - 1]
            };
            let next_sib = added.get(offset_i + 1).copied().unwrap_or(before);
            {
                let node = self.edit(item)?;
                node.parent = parent;
                node.prev_sibling = prev_sib;
                node.next_sibling = next_sib;
            }
            if owner != 0 && self.get(item)?.owner != owner {
                for (sub, _) in self.walk(item, true)? {
                    self.edit(sub)?.owner = owner;
                }
            }
            if emit_events {
                let custom_added: Vec<NodeId> = self
                    .walk(item, false)?
                    .into_iter()
                    .filter_map(|(sub, _)| {
                        self.get(sub)
                            .ok()
                            .filter(|n| self.is_custom_element(n))
                            .map(|_| sub)
                    })
                    .collect();
                for sub in custom_added {
                    self.push_reaction(sub, parent);
                }
            }
        }
        if let Some(&first_added) = added.first()
            && previous != 0
        {
            self.edit(previous)?.next_sibling = first_added;
        }
        if let Some(&last_added) = added.last()
            && before != 0
        {
            self.edit(before)?.prev_sibling = last_added;
        }
        self.edit(parent)?
            .children
            .splice(insert_idx..insert_idx, added.iter().copied());
        if emit_events {
            self.notify(Record {
                target: parent,
                added,
                removed,
                previous,
                next: before,
                attribute: None,
                old: None,
            });
            self.check_slots(slots)?;
        }
        Ok(())
    }

    /// Adopts `handle` (and its subtree) into `doc`.
    pub fn adopt(&mut self, doc: NodeId, handle: NodeId) -> Result<()> {
        if self.get(doc)?.kind != NodeKind::Document
            || matches!(
                self.get(handle)?.kind,
                NodeKind::Document | NodeKind::ShadowRoot
            )
            || self.get(handle)?.host != 0
        {
            return Err(DomError::Hierarchy);
        }
        if self.get(handle)?.parent != 0 {
            self.remove(handle)?;
        }
        for (sub, _) in self.walk(handle, true)? {
            self.edit(sub)?.owner = doc;
        }
        self.changed(handle);
        Ok(())
    }

    /// Clones `handle` (shallowly or deeply) without emitting spurious
    /// mutation observer records or custom-element reactions on the detached clone.
    pub fn clone_node(&mut self, handle: NodeId, deep: bool) -> Result<NodeId> {
        if self.get(handle)?.kind == NodeKind::ShadowRoot {
            return Err(DomError::Hierarchy);
        }
        let mut stack = vec![(handle, 0i64, false)];
        let mut root = 0i64;
        let result = (|| -> Result<NodeId> {
            while let Some((src, dst_parent, is_content)) = stack.pop() {
                let src_node = self.get(src)?.clone();
                let copy = if is_content {
                    self.attach(dst_parent, AttachMode::TemplateContent)?
                } else {
                    let init_str = if matches!(
                        src_node.kind,
                        NodeKind::Text | NodeKind::Comment | NodeKind::Cdata
                    ) {
                        src_node.data.clone()
                    } else {
                        self.pool.get(src_node.name).to_owned()
                    };
                    let copy = self.create(src_node.kind, src_node.ns, &init_str)?;
                    if dst_parent == 0 {
                        root = copy;
                        if src_node.kind != NodeKind::Document {
                            self.edit(copy)?.owner = src_node.owner;
                        }
                    } else {
                        self.splice(dst_parent, copy, 0, false, false)?;
                    }
                    if matches!(
                        src_node.kind,
                        NodeKind::ProcessingInstruction
                            | NodeKind::Attribute
                            | NodeKind::DocumentType
                    ) && !src_node.data.is_empty()
                    {
                        self.set_data_inner(copy, &src_node.data, false)?;
                    }
                    if !src_node.attrs.is_empty() {
                        let attr_bytes = src_node
                            .attrs
                            .len()
                            .checked_mul(ATTR_ENTRY_BYTES)
                            .ok_or(DomError::Limit)?;
                        let next_data_bytes = self
                            .data_bytes
                            .checked_add(attr_bytes)
                            .ok_or(DomError::Limit)?;
                        if next_data_bytes
                            .checked_add(self.pool.total_bytes())
                            .ok_or(DomError::Limit)?
                            > MAX_BYTES
                        {
                            return Err(DomError::Limit);
                        }
                        for &(k, v) in &src_node.attrs {
                            self.pool.retain(k);
                            self.pool.retain(v);
                        }
                        self.edit(copy)?.attrs = src_node.attrs;
                        self.data_bytes = next_data_bytes;
                    }
                    copy
                };
                if deep {
                    stack.extend(src_node.children.iter().rev().map(|&c| (c, copy, false)));
                    if src_node.content != 0 {
                        stack.push((src_node.content, copy, true));
                    }
                }
            }
            Ok(root)
        })();
        if result.is_err() && root != 0 {
            let _ = self.free(root);
        }
        result
    }

    /// Computes DOM `Node.textContent` for `handle`.
    pub fn text_content(&self, handle: NodeId) -> Result<String> {
        let n = self.get(handle)?;
        if matches!(
            n.kind,
            NodeKind::Comment | NodeKind::ProcessingInstruction | NodeKind::Attribute
        ) {
            return Ok(n.data.clone());
        }
        let mut text = String::new();
        for (sub, _) in self.walk(handle, false)? {
            let cur = self.get(sub)?;
            if matches!(cur.kind, NodeKind::Text | NodeKind::Cdata) {
                text.push_str(&cur.data);
            }
        }
        Ok(text)
    }

    /// Validates and creates a live range boundary pair, enforcing tree order
    /// `(start_node, start_off) <= (end_node, end_off)` within one connected tree.
    pub fn validate_range(&self, start: Point, end: Point) -> Result<()> {
        for Point(h, off) in [start, end] {
            let n = self.get(h)?;
            let max_off = match n.kind {
                NodeKind::Text
                | NodeKind::Cdata
                | NodeKind::ProcessingInstruction
                | NodeKind::Comment => n.data.encode_utf16().count(),
                NodeKind::DocumentType => return Err(DomError::Invalid),
                _ => n.children.len(),
            };
            if off > max_off {
                return Err(DomError::Invalid);
            }
        }
        if self.root(start.0, false)? != self.root(end.0, false)? {
            return Err(DomError::Hierarchy);
        }
        if !self.point_le(start, end)? {
            return Err(DomError::Invalid);
        }
        Ok(())
    }

    /// Returns `true` iff boundary point `a <= b` in document tree order.
    fn point_le(&self, a: Point, b: Point) -> Result<bool> {
        if a.0 == b.0 {
            return Ok(a.1 <= b.1);
        }
        let pa = self.ancestors(a.0, false)?;
        let pb = self.ancestors(b.0, false)?;
        // Case 1: `a.0` is an ancestor of `b.0`.
        if let Some(pos) = pb.iter().position(|&id| id == a.0) {
            let child_of_a = pb[pos - 1];
            let idx = self
                .get(a.0)?
                .children
                .iter()
                .position(|&c| c == child_of_a)
                .ok_or(DomError::Missing)?;
            return Ok(a.1 <= idx);
        }
        // Case 2: `b.0` is an ancestor of `a.0`.
        if let Some(pos) = pa.iter().position(|&id| id == b.0) {
            let child_of_b = pa[pos - 1];
            let idx = self
                .get(b.0)?
                .children
                .iter()
                .position(|&c| c == child_of_b)
                .ok_or(DomError::Missing)?;
            return Ok(idx < b.1);
        }
        // Case 3: Diverging subtrees beneath lowest common ancestor.
        let mut ia = pa.len();
        let mut ib = pb.len();
        while ia > 0 && ib > 0 && pa[ia - 1] == pb[ib - 1] {
            ia -= 1;
            ib -= 1;
        }
        let lca = pa[ia];
        let ca = pa[ia - 1];
        let cb = pb[ib - 1];
        let children = &self.get(lca)?.children;
        let idx_a = children
            .iter()
            .position(|&c| c == ca)
            .ok_or(DomError::Missing)?;
        let idx_b = children
            .iter()
            .position(|&c| c == cb)
            .ok_or(DomError::Missing)?;
        Ok(idx_a < idx_b)
    }

    /// Advances live tree iterator `iter_id` in pre-order traversal, returning `0` at end.
    pub fn iterator_next(&mut self, iter_id: NodeId) -> Result<NodeId> {
        let &(root, current) = self.iterators.get(&iter_id).ok_or(DomError::Stale)?;
        let mut cur = current;
        let mut next = self.get(cur)?.children.first().copied().unwrap_or(0);
        while next == 0 && cur != root {
            next = self.sibling(cur, true)?;
            cur = self.get(cur)?.parent;
        }
        if next != 0 {
            self.iterators.insert(iter_id, (root, next));
        }
        Ok(next)
    }

    /// Releases detached subtree `handle`, reclaiming all node slots, atoms,
    /// observer queues, live ranges, and tree iterators referencing freed nodes.
    pub fn free(&mut self, handle: NodeId) -> Result<()> {
        let n = self.get(handle)?;
        if n.parent != 0 || n.host != 0 {
            return Err(DomError::Hierarchy);
        }
        let nodes = self.walk(handle, true)?;
        let freed_set: HashSet<NodeId> = if !self.ranges.is_empty() || !self.iterators.is_empty() {
            nodes.iter().map(|&(id, _)| id).collect()
        } else {
            HashSet::new()
        };

        for (id, _) in nodes {
            let slot_idx = id as u32 as usize;
            if let Some(queue) = self.observers.remove(&id) {
                let bytes: usize = queue.iter().map(Record::byte_len).sum();
                self.observer_bytes = self.observer_bytes.saturating_sub(bytes);
            }
            let slot = &mut self.slots[slot_idx];
            let node = slot.1.take().ok_or(DomError::Stale)?;
            let attr_bytes = node.attrs.len().saturating_mul(ATTR_ENTRY_BYTES);
            self.data_bytes = self
                .data_bytes
                .saturating_sub(NODE_OVERHEAD_BYTES + node.data.len() + attr_bytes);
            self.pool.release(node.name);
            for (k, v) in node.attrs {
                self.pool.release(k);
                self.pool.release(v);
            }
            self.live_count = self.live_count.saturating_sub(1);
            if slot.0 < i32::MAX as u32 {
                slot.0 += 1;
                self.free.push(slot_idx);
            }
        }
        if !freed_set.is_empty() {
            self.ranges
                .retain(|_, [s, e]| !freed_set.contains(&s.0) && !freed_set.contains(&e.0));
            self.iterators
                .retain(|_, (r, c)| !freed_set.contains(r) && !freed_set.contains(c));
        }
        self.changed(handle);
        Ok(())
    }

    #[inline]
    fn is_html_slot(&self, node: &Node) -> bool {
        node.kind == NodeKind::Element
            && node.ns == Namespace::Html
            && self.pool.get(node.name) == "slot"
    }

    /// Returns the HTML `<slot>` assigned to `handle` in its parent's shadow tree, or `0`.
    pub fn assigned_slot(&self, handle: NodeId) -> Result<NodeId> {
        let n = self.get(handle)?;
        if n.parent == 0 || !matches!(n.kind, NodeKind::Element | NodeKind::Text) {
            return Ok(0);
        }
        let shadow = self.get(n.parent)?.shadow;
        if shadow == 0 {
            return Ok(0);
        }
        let want_slot = if n.kind == NodeKind::Element {
            self.node_attr(n, "slot").unwrap_or("")
        } else {
            ""
        };
        for (cand, _) in self.walk(shadow, false)? {
            let slot = self.get(cand)?;
            if self.is_html_slot(slot) && self.node_attr(slot, "name").unwrap_or("") == want_slot {
                return Ok(cand);
            }
        }
        Ok(0)
    }

    /// Returns the flattened child list for `handle` (resolving shadow roots
    /// and `<slot>` assignments recursively with a depth guard).
    pub fn flat_children(&self, handle: NodeId) -> Result<Vec<NodeId>> {
        self.flat_children_depth(handle, 0)
    }

    fn flat_children_depth(&self, handle: NodeId, depth: usize) -> Result<Vec<NodeId>> {
        if depth >= MAX_DEPTH {
            return Err(DomError::Limit);
        }
        let n = self.get(handle)?;
        if n.shadow != 0 {
            return Ok(self.get(n.shadow)?.children.clone());
        }
        if self.is_html_slot(n) {
            let root_id = self.root(handle, false)?;
            let root = self.get(root_id)?;
            if root.kind == NodeKind::ShadowRoot && root.host != 0 {
                let mut assigned = Vec::new();
                for &child in &self.get(root.host)?.children {
                    if self.assigned_slot(child)? == handle {
                        let cn = self.get(child)?;
                        if self.is_html_slot(cn) {
                            assigned.extend(self.flat_children_depth(child, depth + 1)?);
                        } else {
                            assigned.push(child);
                        }
                    }
                }
                if !assigned.is_empty() {
                    return Ok(assigned);
                }
            }
        }
        Ok(n.children.clone())
    }

    fn slots_before(&self, handle: NodeId) -> Result<Vec<(NodeId, Vec<NodeId>)>> {
        let n = self.get(handle)?;
        let root = self.root(handle, false)?;
        let mut shadow_roots = Vec::new();
        if self.get(root)?.kind == NodeKind::ShadowRoot {
            shadow_roots.push(root);
        }
        if n.shadow != 0 && !shadow_roots.contains(&n.shadow) {
            shadow_roots.push(n.shadow);
        }
        if n.parent != 0 {
            let ps = self.get(n.parent)?.shadow;
            if ps != 0 && !shadow_roots.contains(&ps) {
                shadow_roots.push(ps);
            }
        }
        if shadow_roots.is_empty() {
            return Ok(Vec::new());
        }
        let mut slots = Vec::new();
        for sr in shadow_roots {
            for (cand, _) in self.walk(sr, false)? {
                if self.is_html_slot(self.get(cand)?) {
                    slots.push((cand, self.flat_children(cand)?));
                }
            }
        }
        Ok(slots)
    }

    fn check_slots(&mut self, slots: Vec<(NodeId, Vec<NodeId>)>) -> Result<()> {
        for (slot_id, old_children) in slots {
            if old_children != self.flat_children(slot_id)? {
                if self.slot_changes.len() < MAX_SLOT_CHANGES
                    && !self.slot_changes.contains(&slot_id)
                {
                    self.slot_changes.push_back(slot_id);
                }
                self.changed(0);
            }
        }
        Ok(())
    }

    /// Computes the DOM event dispatch path `[(current_target, retargeted_target)]`.
    pub fn event_path(&self, handle: NodeId, composed: bool) -> Result<Vec<(NodeId, NodeId)>> {
        let mut path = Vec::new();
        let mut cur = handle;
        let mut target = handle;
        let mut hops = 0usize;
        while cur != 0 {
            if hops >= MAX_DEPTH * 2 {
                return Err(DomError::Limit);
            }
            hops += 1;
            path.push((cur, target));
            let n = self.get(cur)?;
            if n.kind == NodeKind::ShadowRoot {
                if self.root(target, false)? == cur {
                    if !composed {
                        break;
                    }
                    target = n.host;
                }
                cur = n.host;
            } else {
                let slot = self.assigned_slot(cur)?;
                cur = if slot != 0 { slot } else { n.parent };
            }
        }
        Ok(path)
    }

    /// Serializes `handle` either as HTML (`test_tree == false`) or in the
    /// deterministic html5lib tree-dump format (`test_tree == true`).
    pub fn serialize(&self, handle: NodeId, test_tree: bool) -> Result<String> {
        let mut out = String::new();
        let mut stack = vec![(handle, 0usize, false)];
        while let Some((cur, depth, closing)) = stack.pop() {
            let n = self.get(cur)?;
            let name_str = self.pool.get(n.name);
            if closing {
                let _ = write!(out, "</{name_str}>");
                if out.len() > MAX_BYTES {
                    return Err(DomError::Limit);
                }
                continue;
            }
            let visible = !matches!(
                n.kind,
                NodeKind::Document | NodeKind::DocumentFragment | NodeKind::ShadowRoot
            );
            if visible && test_tree {
                out.push_str("| ");
                for _ in 0..depth {
                    out.push_str("  ");
                }
            }
            let mut descend = true;
            match n.kind {
                NodeKind::Element => {
                    out.push('<');
                    if test_tree {
                        match n.ns {
                            Namespace::Svg => out.push_str("svg "),
                            Namespace::MathMl => out.push_str("math "),
                            _ => {}
                        }
                    }
                    out.push_str(name_str);
                    let mut attrs: Vec<(&str, &str)> = n
                        .attrs
                        .iter()
                        .map(|&(k, v)| (self.pool.get(k), self.pool.get(v)))
                        .collect();
                    if test_tree {
                        attrs.sort_by_cached_key(|&(k, _)| dump_attr(n.ns, k));
                        out.push('>');
                    }
                    for (k, v) in attrs {
                        if test_tree {
                            out.push('\n');
                            out.push_str("| ");
                            for _ in 0..depth {
                                out.push_str("  ");
                            }
                            out.push(' ');
                        }
                        out.push(' ');
                        if test_tree {
                            out.push_str(&dump_attr(n.ns, k));
                        } else {
                            out.push_str(k);
                        }
                        out.push_str("=\"");
                        if test_tree {
                            if out.len().saturating_add(v.len()) > MAX_BYTES {
                                return Err(DomError::Limit);
                            }
                            out.push_str(v);
                        } else {
                            push_escaped_attr(&mut out, v)?;
                        }
                        out.push('"');
                        if out.len() > MAX_BYTES {
                            return Err(DomError::Limit);
                        }
                    }
                    if !test_tree {
                        out.push('>');
                        descend = n.ns != Namespace::Html || !is_html_void_element(name_str);
                        if descend {
                            stack.push((cur, depth, true));
                        }
                    }
                }
                NodeKind::Text | NodeKind::Cdata => {
                    if test_tree {
                        if out.len().saturating_add(n.data.len()) + 2 > MAX_BYTES {
                            return Err(DomError::Limit);
                        }
                        let _ = write!(out, "\"{}\"", n.data);
                    } else if self.get(n.parent).is_ok_and(|p| {
                        p.ns == Namespace::Html && is_html_raw_text_parent(self.pool.get(p.name))
                    }) {
                        if out.len().saturating_add(n.data.len()) > MAX_BYTES {
                            return Err(DomError::Limit);
                        }
                        out.push_str(&n.data);
                    } else {
                        push_escaped_text(&mut out, &n.data)?;
                    }
                }
                NodeKind::Comment => {
                    if test_tree {
                        let _ = write!(out, "<!-- {} -->", n.data);
                    } else {
                        let _ = write!(out, "<!--{}-->", n.data);
                    }
                }
                NodeKind::DocumentType => {
                    if test_tree {
                        let _ = write!(out, "<!DOCTYPE {name_str}{}>", n.data);
                    } else {
                        let _ = write!(out, "<!DOCTYPE {name_str}>");
                    }
                }
                NodeKind::ProcessingInstruction => {
                    let _ = write!(out, "<?{name_str} {}?>", n.data);
                }
                _ => {}
            }
            if visible && test_tree {
                out.push('\n');
            }
            if descend {
                let mut child_depth = depth + usize::from(visible);
                let source = if n.content != 0 {
                    if test_tree {
                        out.push_str("| ");
                        for _ in 0..depth {
                            out.push_str("  ");
                        }
                        out.push_str("  content\n");
                        child_depth += 1;
                    }
                    self.get(n.content)?
                } else {
                    n
                };
                stack.extend(
                    source
                        .children
                        .iter()
                        .rev()
                        .map(|&c| (c, child_depth, false)),
                );
            }
            if out.len() > MAX_BYTES {
                return Err(DomError::Limit);
            }
        }
        Ok(out)
    }
}

fn dump_attr(ns: Namespace, key: &str) -> String {
    if ns != Namespace::Html {
        if key == "xmlns" {
            return "xmlns xmlns".to_owned();
        }
        if matches!(
            key,
            "xml:lang"
                | "xml:space"
                | "xmlns:xlink"
                | "xlink:actuate"
                | "xlink:arcrole"
                | "xlink:href"
                | "xlink:role"
                | "xlink:show"
                | "xlink:title"
                | "xlink:type"
        ) {
            return key.replace(':', " ");
        }
    }
    key.to_owned()
}

#[inline]
fn is_valid_custom_element_name(name: &str) -> bool {
    name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && name.contains('-')
        && !matches!(
            name,
            "annotation-xml"
                | "color-profile"
                | "font-face"
                | "font-face-src"
                | "font-face-uri"
                | "font-face-format"
                | "font-face-name"
                | "missing-glyph"
        )
}

#[inline]
fn is_html_void_element(name: &str) -> bool {
    matches!(
        name,
        "area"
            | "base"
            | "basefont"
            | "bgsound"
            | "br"
            | "col"
            | "embed"
            | "frame"
            | "hr"
            | "img"
            | "input"
            | "keygen"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

#[inline]
fn is_html_raw_text_parent(name: &str) -> bool {
    matches!(
        name,
        "script" | "style" | "xmp" | "plaintext" | "iframe" | "noembed" | "noframes"
    )
}

fn push_escaped_attr(out: &mut String, s: &str) -> Result<()> {
    for ch in s.chars() {
        let add = match ch {
            '&' => "&amp;",
            '\u{00A0}' => "&nbsp;",
            '"' => "&quot;",
            _ => {
                if out.len().saturating_add(ch.len_utf8()) > MAX_BYTES {
                    return Err(DomError::Limit);
                }
                out.push(ch);
                continue;
            }
        };
        if out.len().saturating_add(add.len()) > MAX_BYTES {
            return Err(DomError::Limit);
        }
        out.push_str(add);
    }
    Ok(())
}

fn push_escaped_text(out: &mut String, s: &str) -> Result<()> {
    for ch in s.chars() {
        let add = match ch {
            '&' => "&amp;",
            '\u{00A0}' => "&nbsp;",
            '<' => "&lt;",
            '>' => "&gt;",
            _ => {
                if out.len().saturating_add(ch.len_utf8()) > MAX_BYTES {
                    return Err(DomError::Limit);
                }
                out.push(ch);
                continue;
            }
        };
        if out.len().saturating_add(add.len()) > MAX_BYTES {
            return Err(DomError::Limit);
        }
        out.push_str(add);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dom_is_send_and_sync_for_parallel_readers() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Dom>();
        assert_send_sync::<StringPool>();
    }

    #[test]
    fn fragment_replace_and_silent_clone() -> Result<()> {
        let mut d = Dom::default();
        let frag = d.create(NodeKind::DocumentFragment, Namespace::None, "")?;
        let p = d.create(NodeKind::Element, Namespace::Html, "p")?;
        for s in ["a", "b"] {
            let t = d.create(NodeKind::Text, Namespace::None, s)?;
            d.insert(frag, t, 0)?;
        }
        let old = d.create(NodeKind::Comment, Namespace::None, "")?;
        d.insert(p, old, 0)?;
        d.set_watch(p, true)?;
        d.replace(p, frag, old)?;
        assert_eq!(d.observers[&p].len(), 1);
        assert_eq!(d.observers[&p][0].removed, [old]);

        // Clone of custom element with attributes must not emit reactions or observer records.
        let ce = d.create(NodeKind::Element, Namespace::Html, "x-widget")?;
        d.attr(ce, "data-k", Some("v"))?;
        d.reactions.clear();
        let copy = d.clone_node(ce, true)?;
        assert!(d.reactions.is_empty());
        assert_eq!(d.node_attr(d.get(copy)?, "data-k"), Some("v"));

        let p_copy = d.clone_node(p, true)?;
        assert_eq!(d.text_content(p_copy)?, "ab");
        let doc = d.create(NodeKind::Document, Namespace::None, "")?;
        d.adopt(doc, p_copy)?;
        assert_eq!(d.get(p_copy)?.owner, doc);
        Ok(())
    }

    #[test]
    fn string_pool_reclaims_dead_keys_immediately() -> Result<()> {
        let mut d = Dom::default();
        let payload = "x".repeat(64 * 1024);
        // Repeatedly allocate and free 64 KiB unique element names (>> MAX_BYTES if leaked).
        for i in 0..300 {
            let name = format!("{i}-{payload}");
            let h = d.create(NodeKind::Element, Namespace::Html, &name)?;
            d.free(h)?;
        }
        assert_eq!(d.live(), 0);
        assert_eq!(d.total_bytes(), 0);
        assert_eq!(d.pool.live_strings(), 0);
        Ok(())
    }

    #[test]
    fn shadow_slotting_svg_non_match_ranges_and_cleanup() -> Result<()> {
        let mut d = Dom::default();
        let host = d.create(NodeKind::Element, Namespace::Html, "x-host")?;
        let root = d.attach(host, AttachMode::OpenShadow)?;
        // An SVG <slot> must NOT act as an HTML slotting element.
        let svg_slot = d.create(NodeKind::Element, Namespace::Svg, "slot")?;
        d.insert(root, svg_slot, 0)?;
        let html_slot = d.create(NodeKind::Element, Namespace::Html, "slot")?;
        d.insert(root, html_slot, 0)?;
        d.set_watch(host, true)?;

        let t = d.create(NodeKind::Text, Namespace::None, "hello")?;
        d.insert(host, t, 0)?;
        assert_eq!(d.assigned_slot(t)?, html_slot);
        assert_eq!(d.flat_children(html_slot)?, [t]);
        assert_eq!(
            d.slot_changes.iter().copied().collect::<Vec<_>>(),
            [html_slot]
        );
        assert_eq!(
            d.event_path(html_slot, true)?,
            [(html_slot, html_slot), (root, html_slot), (host, host)]
        );

        // append_data preserves existing valid range offsets; data() follows
        // WHATWG "replace data(0, old_len, text)" resetting offsets to 0.
        d.ranges.insert(1, [Point(t, 2), Point(t, 5)]);
        d.append_data(t, " world")?;
        assert_eq!(d.ranges[&1], [Point(t, 2), Point(t, 5)]);
        d.data(t, "hi")?;
        assert_eq!(d.ranges[&1], [Point(t, 0), Point(t, 0)]);

        // Inverted range rejected.
        assert_eq!(
            d.validate_range(Point(t, 2), Point(t, 1)),
            Err(DomError::Invalid)
        );
        assert!(d.validate_range(Point(t, 1), Point(t, 2)).is_ok());

        // Free cleans up ranges and iterators referencing freed nodes.
        d.iterators.insert(2, (host, t));
        let doc = d.create(NodeKind::Document, Namespace::None, "")?;
        d.insert(doc, host, 0)?;
        assert_eq!(d.get(html_slot)?.owner, doc);
        assert_eq!(d.insert(html_slot, host, 0), Err(DomError::Hierarchy));
        d.free(doc)?;
        assert_eq!(d.live(), 0);
        assert!(d.ranges.is_empty());
        assert!(d.iterators.is_empty());
        Ok(())
    }

    #[test]
    fn observer_and_reaction_queues_are_capped() -> Result<()> {
        let mut d = Dom::default();
        let host = d.create(NodeKind::Element, Namespace::Html, "x-cap")?;
        d.set_watch(host, true)?;
        let big = "a".repeat(256 * 1024);
        for _ in 0..64 {
            d.attr(host, "data-v", Some(&big))?;
        }
        assert!(d.observer_bytes <= MAX_OBSERVER_BYTES);
        assert!(d.observers[&host].len() <= MAX_OBSERVER_RECORDS_PER_NODE);
        assert!(d.reactions.len() <= MAX_REACTIONS);
        Ok(())
    }

    #[test]
    fn serialization_doctype_rawtext_ns_and_nbsp() -> Result<()> {
        let mut d = Dom::default();
        let doc = d.create(NodeKind::Document, Namespace::None, "")?;
        let dt = d.create(NodeKind::DocumentType, Namespace::None, "html")?;
        d.data(dt, " \"-//W3C//DTD HTML 4.01//EN\" \"\"")?;
        d.insert(doc, dt, 0)?;
        let html = d.create(NodeKind::Element, Namespace::Html, "html")?;
        d.insert(doc, html, 0)?;
        let svg_style = d.create(NodeKind::Element, Namespace::Svg, "style")?;
        let txt = d.create(NodeKind::Text, Namespace::None, "a<b\u{00A0}c")?;
        d.insert(svg_style, txt, 0)?;
        d.insert(html, svg_style, 0)?;
        assert_eq!(
            d.serialize(doc, false)?,
            "<!DOCTYPE html><html><style>a&lt;b&nbsp;c</style></html>"
        );
        assert!(
            d.serialize(doc, true)?
                .starts_with("| <!DOCTYPE html \"-//W3C//DTD HTML 4.01//EN\" \"\">\n")
        );
        Ok(())
    }

    #[test]
    fn serialize_caps_interned_atom_and_entity_amplification() -> Result<()> {
        let mut d = Dom::default();
        let el = d.create(NodeKind::Element, Namespace::Html, "div")?;
        // One 64 KiB interned atom reused across 300 attributes (~19 MiB serialized > MAX_BYTES).
        let big = "\"".repeat(64 * 1024);
        for i in 0..300 {
            d.attr(el, &format!("a{i}"), Some(&big))?;
        }
        assert_eq!(d.serialize(el, false), Err(DomError::Limit));
        assert_eq!(d.serialize(el, true), Err(DomError::Limit));

        // Entity expansion inside a single text node also stops at MAX_BYTES.
        let t = d.create(
            NodeKind::Text,
            Namespace::None,
            &"&".repeat(3 * 1024 * 1024),
        )?;
        assert_eq!(d.serialize(t, false), Err(DomError::Limit));
        Ok(())
    }

    #[test]
    fn attr_storage_charges_max_bytes_on_clone() -> Result<()> {
        let mut d = Dom::default();
        let el = d.create(NodeKind::Element, Namespace::Html, "div")?;
        for i in 0..2048 {
            d.attr(el, &format!("a{i}"), Some("v"))?;
        }
        // Repeated cloning must hit MAX_BYTES (`Limit`) cleanly rather than OOMing.
        let mut hit_limit = false;
        for _ in 0..1000 {
            match d.clone_node(el, false) {
                Ok(_) => {}
                Err(DomError::Limit) => {
                    hit_limit = true;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        assert!(hit_limit);
        Ok(())
    }

    #[test]
    fn o1_siblings_subtree_reactions_template_content_and_iterator() -> Result<()> {
        let mut d = Dom::default();
        let body = d.create(NodeKind::Element, Namespace::Html, "body")?;
        let mut children = Vec::with_capacity(5_000);
        for _ in 0..5_000 {
            let p = d.create(NodeKind::Element, Namespace::Html, "p")?;
            d.insert(body, p, 0)?;
            children.push(p);
        }
        // Walk all 5,000 siblings forward and backward in O(N).
        let mut cur = d.get(body)?.children[0];
        let mut count = 0usize;
        while cur != 0 {
            count += 1;
            cur = d.sibling(cur, true)?;
        }
        assert_eq!(count, 5_000);
        assert_eq!(d.sibling(children[2500], false)?, children[2499]);

        // Inserting `<div><x-foo>` queues connected reaction for nested `<x-foo>`,
        // while PI `xml-stylesheet` and MathML `annotation-xml` queue nothing.
        let wrap = d.create(NodeKind::Element, Namespace::Html, "div")?;
        let xfoo = d.create(NodeKind::Element, Namespace::Html, "x-foo")?;
        let pi = d.create(
            NodeKind::ProcessingInstruction,
            Namespace::None,
            "xml-stylesheet",
        )?;
        let math_ax = d.create(NodeKind::Element, Namespace::MathMl, "annotation-xml")?;
        d.insert(wrap, xfoo, 0)?;
        d.insert(wrap, pi, 0)?;
        d.insert(wrap, math_ax, 0)?;
        d.reactions.clear();
        d.insert(body, wrap, 0)?;
        assert_eq!(d.reactions.len(), 1);
        assert_eq!(d.reactions[0], (xfoo, body));

        // Inserting a `<template>`'s content fragment moves its children into target.
        let tpl = d.create(NodeKind::Element, Namespace::Html, "template")?;
        let content = d.attach(tpl, AttachMode::TemplateContent)?;
        let span = d.create(NodeKind::Element, Namespace::Html, "span")?;
        d.insert(content, span, 0)?;
        d.insert(body, content, 0)?;
        assert_eq!(d.get(span)?.parent, body);
        assert!(d.get(content)?.children.is_empty());

        // Pre-order iterator traversal via native `iterator_next`.
        d.iterators.insert(99, (wrap, wrap));
        assert_eq!(d.iterator_next(99)?, xfoo);
        assert_eq!(d.iterator_next(99)?, pi);
        assert_eq!(d.iterator_next(99)?, math_ax);
        assert_eq!(d.iterator_next(99)?, 0);
        Ok(())
    }
}
