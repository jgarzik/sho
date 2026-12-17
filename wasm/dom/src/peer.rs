//! Shared DOM ABI constants, typed keys, and [`DomRead`] / [`DomMut`] peer
//! traits used by `sho-html`, `sho-css`, and native host tests.
//!
//! Splitting immutable [`DomRead`] (`&self`) from mutable [`DomMut`] (`&mut self`)
//! allows CSS selector matching and style resolution to read `&Dom` concurrently
//! across threads on native targets with zero `thread_local!` state, while
//! monomorphizing to zero-overhead Core 1.0 scalar calls through [`WasmDom`] on
//! `wasm32-unknown-unknown`.

use crate::{Dom, DomError, NodeId};

/// Result type shared by [`DomRead`] and [`DomMut`] implementations.
pub type PeerResult<T> = std::result::Result<T, DomError>;

/// DOM node kind discriminants matching W3C DOM `Node.nodeType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum NodeKind {
    Element = 1,
    Attribute = 2,
    Text = 3,
    Cdata = 4,
    ProcessingInstruction = 7,
    Comment = 8,
    Document = 9,
    DocumentType = 10,
    DocumentFragment = 11,
    ShadowRoot = 12,
}

impl NodeKind {
    /// Converts a raw ABI integer to [`NodeKind`], returning `None` if invalid.
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Element),
            2 => Some(Self::Attribute),
            3 => Some(Self::Text),
            4 => Some(Self::Cdata),
            7 => Some(Self::ProcessingInstruction),
            8 => Some(Self::Comment),
            9 => Some(Self::Document),
            10 => Some(Self::DocumentType),
            11 => Some(Self::DocumentFragment),
            12 => Some(Self::ShadowRoot),
            _ => None,
        }
    }
}

/// Element namespace discriminants used across the DOM/HTML/CSS boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Namespace {
    #[default]
    None = 0,
    Html = 1,
    Svg = 2,
    MathMl = 3,
}

impl Namespace {
    /// Converts a raw ABI integer to [`Namespace`].
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Html),
            2 => Some(Self::Svg),
            3 => Some(Self::MathMl),
            _ => None,
        }
    }
}

/// Attachment kind passed to `dom_attach(host, mode)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AttachMode {
    /// `<template>` inert `DocumentFragment` content container.
    TemplateContent = 0,
    /// Open `ShadowRoot` (`mode = "open"`).
    OpenShadow = 1,
    /// Closed `ShadowRoot` (`mode = "closed"`).
    ClosedShadow = 2,
}

impl AttachMode {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::TemplateContent),
            1 => Some(Self::OpenShadow),
            2 => Some(Self::ClosedShadow),
            _ => None,
        }
    }
}

/// Scalar property keys accepted by `dom_get(handle, key)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum GetKey {
    Kind = 0,
    Namespace = 1,
    Parent = 2,
    FirstChild = 3,
    LastChild = 4,
    PrevSibling = 5,
    NextSibling = 6,
    OwnerDocument = 7,
    ShadowRoot = 8,
    TemplateContent = 9,
    State = 10,
    Host = 11,
    LifetimeRoot = 12,
    AssignedSlot = 13,
    AttrCount = 14,
    ShadowClosed = 15,
}

impl GetKey {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Kind),
            1 => Some(Self::Namespace),
            2 => Some(Self::Parent),
            3 => Some(Self::FirstChild),
            4 => Some(Self::LastChild),
            5 => Some(Self::PrevSibling),
            6 => Some(Self::NextSibling),
            7 => Some(Self::OwnerDocument),
            8 => Some(Self::ShadowRoot),
            9 => Some(Self::TemplateContent),
            10 => Some(Self::State),
            11 => Some(Self::Host),
            12 => Some(Self::LifetimeRoot),
            13 => Some(Self::AssignedSlot),
            14 => Some(Self::AttrCount),
            15 => Some(Self::ShadowClosed),
            _ => None,
        }
    }
}

/// Text/serialization read keys accepted by `dom_read(handle, key)`.
///
/// Keys `>= ReadKey::ATTR_BASE` read indexed `(name, value)` pairs:
/// `ATTR_BASE + 2 * i` reads attribute `i`'s name, and `ATTR_BASE + 2 * i + 1`
/// reads attribute `i`'s value.
pub struct ReadKey;

impl ReadKey {
    pub const TEXT_CONTENT: i32 = -1;
    pub const NAME: i32 = 0;
    pub const DATA: i32 = 1;
    pub const ATTR_VALUE: i32 = 2;
    pub const HTML: i32 = 3;
    pub const TEST_TREE: i32 = 4;
    pub const ATTR_BASE: i32 = 5;
}

/// Mutation record query keys accepted by `dom_record(handle, key, index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RecordKey {
    Count = 0,
    Pop = 1,
    Target = 2,
    PreviousSibling = 3,
    NextSibling = 4,
    AddedCount = 5,
    RemovedCount = 6,
    AddedAt = 7,
    RemovedAt = 8,
    AttributeName = 9,
    OldValue = 10,
}

impl RecordKey {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Count),
            1 => Some(Self::Pop),
            2 => Some(Self::Target),
            3 => Some(Self::PreviousSibling),
            4 => Some(Self::NextSibling),
            5 => Some(Self::AddedCount),
            6 => Some(Self::RemovedCount),
            7 => Some(Self::AddedAt),
            8 => Some(Self::RemovedAt),
            9 => Some(Self::AttributeName),
            10 => Some(Self::OldValue),
            _ => None,
        }
    }
}

/// Live-range boundary query keys accepted by `dom_boundary(range_id, key)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum BoundaryKey {
    StartNode = 0,
    StartOffset = 1,
    EndNode = 2,
    EndOffset = 3,
}

impl BoundaryKey {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::StartNode),
            1 => Some(Self::StartOffset),
            2 => Some(Self::EndNode),
            3 => Some(Self::EndOffset),
            _ => None,
        }
    }
}

/// Element pseudo-class state bitflags stored on [`crate::Node::state`].
pub mod state_bits {
    pub const HOVER: u32 = 1 << 0;
    pub const FOCUS: u32 = 1 << 1;
    pub const CHECKED: u32 = 1 << 2;
    pub const DEFINED: u32 = 1 << 3;
    pub const ACTIVE: u32 = 1 << 4;
    pub const DISABLED: u32 = 1 << 5;
    pub const VISITED: u32 = 1 << 6;
}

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

    /// Reads the `index`-th attribute `(name, value)` pair on element `node`.
    fn read_attr_at(&self, node: NodeId, index: usize) -> PeerResult<(String, String)>;

    /// Returns the monotonic DOM mutation revision counter.
    fn revision(&self) -> PeerResult<u64>;

    /// Returns the node handle recorded for revision `rev`, or `0` if evicted.
    fn change_at(&self, rev: u64) -> PeerResult<NodeId>;
}

/// Mutable DOM operations used by `sho-html` tree construction.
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

    fn read_attr_at(&self, node: NodeId, index: usize) -> PeerResult<(String, String)> {
        let n = self.get(node)?;
        let &(k, v) = n.attrs.get(index).ok_or(DomError::Missing)?;
        Ok((self.pool_str(k).to_owned(), self.pool_str(v).to_owned()))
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
}

/// Zero-sized WASM guest peer client calling the linked `"dom"` module via
/// symmetric 64-bit word staging (`dom_push_u64` / `dom_pull_u64`).
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug, Default)]
pub struct WasmDom;

#[cfg(target_arch = "wasm32")]
mod wasm_imports {
    use crate::NodeId;

    #[link(wasm_import_module = "dom")]
    unsafe extern "C" {
        pub fn dom_stage_reset(slot: i32, cap: i32) -> i64;
        pub fn dom_push_u64(slot: i32, word: i64, len: i32) -> i64;
        pub fn dom_pull_u64(offset: i32) -> i64;
        pub fn dom_create(kind: i32, ns: i32) -> NodeId;
        pub fn dom_attach(host: NodeId, mode: i32) -> NodeId;
        pub fn dom_insert(parent: NodeId, child: NodeId, before: NodeId) -> i64;
        pub fn dom_remove(node: NodeId) -> i64;
        pub fn dom_free(node: NodeId) -> i64;
        pub fn dom_clone(node: NodeId, deep: i32) -> NodeId;
        pub fn dom_set_data(node: NodeId) -> i64;
        pub fn dom_append_data(node: NodeId) -> i64;
        pub fn dom_set_attr(node: NodeId, remove: i32) -> i64;
        pub fn dom_get(node: NodeId, key: i32) -> i64;
        pub fn dom_read(node: NodeId, key: i32) -> i64;
        pub fn dom_revision() -> i64;
        pub fn dom_change(rev: i64) -> NodeId;
    }
}

#[cfg(target_arch = "wasm32")]
fn check(raw: i64) -> PeerResult<i64> {
    if raw < 0 {
        Err(DomError::from_i64(raw))
    } else {
        Ok(raw)
    }
}

#[cfg(target_arch = "wasm32")]
fn stage_str(slot: i32, s: &str) -> PeerResult<()> {
    let bytes = s.as_bytes();
    // SAFETY: Core 1.0 scalar imports validated by the linked `dom` instance.
    unsafe {
        check(wasm_imports::dom_stage_reset(slot, bytes.len() as i32))?;
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            check(wasm_imports::dom_push_u64(
                slot,
                i64::from_le_bytes(word),
                chunk.len() as i32,
            ))?;
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn read_output(len: i64) -> PeerResult<String> {
    let total = usize::try_from(len).map_err(|_| DomError::Invalid)?;
    let mut buf = Vec::with_capacity(total);
    let mut off = 0usize;
    while off < total {
        // SAFETY: scalar read bounded by `total` returned by `dom_read`.
        let word = unsafe { wasm_imports::dom_pull_u64(off as i32) };
        let bytes = word.to_le_bytes();
        let take = (total - off).min(8);
        buf.extend_from_slice(&bytes[..take]);
        off += take;
    }
    String::from_utf8(buf).map_err(|_| DomError::Invalid)
}

#[cfg(target_arch = "wasm32")]
impl DomRead for WasmDom {
    fn get_scalar(&self, node: NodeId, key: GetKey) -> PeerResult<i64> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_get(node, key as i32) })
    }

    fn read_name(&self, node: NodeId) -> PeerResult<String> {
        // SAFETY: scalar import.
        let len = check(unsafe { wasm_imports::dom_read(node, ReadKey::NAME) })?;
        read_output(len)
    }

    fn read_data(&self, node: NodeId) -> PeerResult<String> {
        // SAFETY: scalar import.
        let len = check(unsafe { wasm_imports::dom_read(node, ReadKey::DATA) })?;
        read_output(len)
    }

    fn read_attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>> {
        stage_str(0, name)?;
        // SAFETY: scalar import.
        let raw = unsafe { wasm_imports::dom_read(node, ReadKey::ATTR_VALUE) };
        if raw == DomError::Missing as i64 {
            return Ok(None);
        }
        let len = check(raw)?;
        read_output(len).map(Some)
    }

    fn read_attr_at(&self, node: NodeId, index: usize) -> PeerResult<(String, String)> {
        let base = ReadKey::ATTR_BASE
            .checked_add((index as i32).checked_mul(2).ok_or(DomError::Limit)?)
            .ok_or(DomError::Limit)?;
        // SAFETY: scalar imports.
        let name_len = check(unsafe { wasm_imports::dom_read(node, base) })?;
        let name = read_output(name_len)?;
        let val_len = check(unsafe { wasm_imports::dom_read(node, base + 1) })?;
        let val = read_output(val_len)?;
        Ok((name, val))
    }

    fn revision(&self) -> PeerResult<u64> {
        // SAFETY: scalar import.
        Ok(check(unsafe { wasm_imports::dom_revision() })? as u64)
    }

    fn change_at(&self, rev: u64) -> PeerResult<NodeId> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_change(rev as i64) })
    }
}

#[cfg(target_arch = "wasm32")]
impl DomMut for WasmDom {
    fn create_node(&mut self, kind: NodeKind, ns: Namespace, value: &str) -> PeerResult<NodeId> {
        stage_str(0, value)?;
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_create(kind as i32, ns as i32) })
    }

    fn attach(&mut self, host: NodeId, mode: AttachMode) -> PeerResult<NodeId> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_attach(host, mode as i32) })
    }

    fn insert(&mut self, parent: NodeId, child: NodeId, before: NodeId) -> PeerResult<()> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_insert(parent, child, before) })?;
        Ok(())
    }

    fn remove(&mut self, node: NodeId) -> PeerResult<()> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_remove(node) })?;
        Ok(())
    }

    fn free_node(&mut self, node: NodeId) -> PeerResult<()> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_free(node) })?;
        Ok(())
    }

    fn clone_node(&mut self, node: NodeId, deep: bool) -> PeerResult<NodeId> {
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_clone(node, i32::from(deep)) })
    }

    fn set_data(&mut self, node: NodeId, data: &str) -> PeerResult<()> {
        stage_str(0, data)?;
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_set_data(node) })?;
        Ok(())
    }

    fn append_data(&mut self, node: NodeId, chunk: &str) -> PeerResult<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        stage_str(0, chunk)?;
        // SAFETY: scalar import.
        check(unsafe { wasm_imports::dom_append_data(node) })?;
        Ok(())
    }

    fn set_attr(&mut self, node: NodeId, name: &str, value: Option<&str>) -> PeerResult<()> {
        stage_str(0, name)?;
        match value {
            Some(v) => {
                stage_str(1, v)?;
                // SAFETY: scalar import.
                check(unsafe { wasm_imports::dom_set_attr(node, 0) })?;
            }
            None => {
                // SAFETY: scalar import.
                check(unsafe { wasm_imports::dom_set_attr(node, 1) })?;
            }
        }
        Ok(())
    }
}
