//! Shared `shomado-dom` ABI types, error codes, and property keys.
//!
//! Consumed by `shomado-dom`, `shomado-html`, and `shomado-css` on both native
//! and `wasm32-unknown-unknown` targets so bridge enums never drift.

/// Generational 64-bit DOM node handle (`(generation << 32) | slot_index`).
/// `0` denotes the absent/null node.
pub type NodeId = i64;

/// Negative status codes returned across the Core 1.0 WASM `dom_*` ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Decodes a raw negative ABI return code into [`DomError`].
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

/// Element pseudo-class state bitflags stored on DOM element nodes.
pub mod state_bits {
    pub const HOVER: u32 = 1 << 0;
    pub const FOCUS: u32 = 1 << 1;
    pub const CHECKED: u32 = 1 << 2;
    pub const DEFINED: u32 = 1 << 3;
    pub const ACTIVE: u32 = 1 << 4;
    pub const DISABLED: u32 = 1 << 5;
    pub const VISITED: u32 = 1 << 6;
}
