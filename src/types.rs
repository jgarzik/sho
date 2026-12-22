//! Engine- and store-scoped canonical iso-recursive WebAssembly Core 3.0 type
//! registry.
//!
//! Decoded modules refer to defined types by module-local `typeidx`. Before
//! validation and runtime execution, recursive type groups (`rec`) are
//! canonicalized into compact [`CanonicalTypeId`] handles so structurally
//! identical iso-recursive types defined in different modules share the exact
//! same canonical identity, while subtype relationships are queried in O(1) via
//! per-type supertype displays.

use std::collections::HashMap;
use std::fmt;

use crate::binary::{
    ArrayType, CompositeType, FieldType, FuncType, HeapType, PackedType, RecGroup, RefType,
    StorageType, StructType, SubType, ValType,
};

/// Default upper bound on total distinct canonical types per registry.
pub const DEFAULT_MAX_CANONICAL_TYPES: usize = 65_536;

/// Maximum Core 3.0 subtype chain depth (number of strict supertypes).
pub const MAX_SUBTYPE_DEPTH: usize = 63;

/// Maximum number of types inside a single `rec` group.
pub const MAX_REC_GROUP_SIZE: usize = 4_096;

/// Compact canonical type identifier scoped to a [`TypeRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CanonicalTypeId(pub u32);

impl CanonicalTypeId {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Errors raised while canonicalizing recursive type groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRegistryError {
    /// Forward reference to a type outside the current or preceding `rec` groups.
    UnknownTypeIndex(u32),
    /// A `sub` declaration listed more than one supertype (unsupported in Core 3.0).
    MultipleSupertypes,
    /// A `sub` declaration referenced a non-preceding or cyclic supertype.
    InvalidSupertypeIndex(u32),
    /// Subtype chain exceeded [`MAX_SUBTYPE_DEPTH`].
    SubtypeDepthExceeded,
    /// Single `rec` group exceeded [`MAX_REC_GROUP_SIZE`].
    RecGroupTooLarge,
    /// Total distinct canonical types exceeded the registry quota.
    RegistryLimitExceeded,
}

impl fmt::Display for TypeRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTypeIndex(idx) => write!(f, "unknown type index {idx}"),
            Self::MultipleSupertypes => write!(f, "multiple supertypes are not supported"),
            Self::InvalidSupertypeIndex(idx) => {
                write!(f, "supertype index {idx} must strictly precede subtype")
            }
            Self::SubtypeDepthExceeded => {
                write!(f, "sub type depth exceeds limit ({MAX_SUBTYPE_DEPTH})")
            }
            Self::RecGroupTooLarge => {
                write!(f, "rec group size exceeds limit ({MAX_REC_GROUP_SIZE})")
            }
            Self::RegistryLimitExceeded => write!(f, "canonical type registry quota exceeded"),
        }
    }
}

impl std::error::Error for TypeRegistryError {}

/// Canonicalized heap type.
///
/// Inside a [`CanonRecGroup`] interning key, references to types within the same
/// recursive group use [`Self::RecGroupIdx`] so structurally identical groups
/// hash identically regardless of their module-local indices. Once registered,
/// stored [`CanonicalTypeEntry`] records resolve all [`Self::RecGroupIdx`] values
/// to [`Self::Canonical`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CanonHeapType {
    Func,
    Extern,
    Exn,
    Any,
    Eq,
    I31,
    Struct,
    Array,
    NoFunc,
    NoExtern,
    NoExn,
    None,
    Canonical(CanonicalTypeId),
    RecGroupIdx(u32),
}

impl CanonHeapType {
    /// Returns the abstract top hierarchy bucket for this heap type if it is
    /// an abstract heap type (returning `None` for concrete/rec-group types).
    #[inline]
    pub const fn abstract_top(self) -> Option<Self> {
        match self {
            Self::Func | Self::NoFunc => Some(Self::Func),
            Self::Extern | Self::NoExtern => Some(Self::Extern),
            Self::Exn | Self::NoExn => Some(Self::Exn),
            Self::Any | Self::Eq | Self::I31 | Self::Struct | Self::Array | Self::None => {
                Some(Self::Any)
            }
            Self::Canonical(_) | Self::RecGroupIdx(_) => Option::None,
        }
    }

    #[inline]
    pub const fn is_bottom(self) -> bool {
        matches!(
            self,
            Self::None | Self::NoFunc | Self::NoExtern | Self::NoExn
        )
    }
}

/// Canonicalized reference type (`nullable` + [`CanonHeapType`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanonRefType {
    pub nullable: bool,
    pub heap: CanonHeapType,
}

impl CanonRefType {
    pub const FUNCREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Func,
    };
    pub const EXTERNREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Extern,
    };
    pub const EXNREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Exn,
    };
    pub const ANYREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Any,
    };
    pub const EQREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Eq,
    };
    pub const I31REF: Self = Self {
        nullable: true,
        heap: CanonHeapType::I31,
    };
    pub const STRUCTREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Struct,
    };
    pub const ARRAYREF: Self = Self {
        nullable: true,
        heap: CanonHeapType::Array,
    };

    #[inline]
    pub const fn new(nullable: bool, heap: CanonHeapType) -> Self {
        Self { nullable, heap }
    }

    #[inline]
    pub const fn non_null(self) -> Self {
        Self {
            nullable: false,
            heap: self.heap,
        }
    }

    /// Core 3.0 cast-failure difference type `diff(from, to)`:
    /// `from` with nullability cleared if `to` accepts null.
    #[inline]
    pub const fn diff(from: Self, to: Self) -> Self {
        Self {
            nullable: from.nullable && !to.nullable,
            heap: from.heap,
        }
    }
}

/// Canonicalized value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CanonValType {
    I32,
    I64,
    F32,
    F64,
    V128,
    Ref(CanonRefType),
}

impl CanonValType {
    pub const FUNCREF: Self = Self::Ref(CanonRefType::FUNCREF);
    pub const EXTERNREF: Self = Self::Ref(CanonRefType::EXTERNREF);
    pub const EXNREF: Self = Self::Ref(CanonRefType::EXNREF);
    pub const ANYREF: Self = Self::Ref(CanonRefType::ANYREF);
    pub const EQREF: Self = Self::Ref(CanonRefType::EQREF);
    pub const I31REF: Self = Self::Ref(CanonRefType::I31REF);
    pub const STRUCTREF: Self = Self::Ref(CanonRefType::STRUCTREF);
    pub const ARRAYREF: Self = Self::Ref(CanonRefType::ARRAYREF);

    #[inline]
    pub const fn as_ref(self) -> Option<CanonRefType> {
        match self {
            Self::Ref(rt) => Some(rt),
            _ => None,
        }
    }

    /// Returns `true` if values of this type have a WebAssembly default value
    /// (all numeric/vector types and all nullable reference types).
    #[inline]
    pub const fn is_defaultable(self) -> bool {
        match self {
            Self::I32 | Self::I64 | Self::F32 | Self::F64 | Self::V128 => true,
            Self::Ref(rt) => rt.nullable,
        }
    }
}

/// Canonicalized field storage type (`valtype` or packed `i8`/`i16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CanonStorageType {
    Val(CanonValType),
    Packed(PackedType),
}

impl CanonStorageType {
    /// Unpacks packed storage types (`i8`/`i16`) to `i32`, leaving value types unchanged.
    #[inline]
    pub const fn unpack(self) -> CanonValType {
        match self {
            Self::Val(vt) => vt,
            Self::Packed(_) => CanonValType::I32,
        }
    }

    #[inline]
    pub const fn is_defaultable(self) -> bool {
        match self {
            Self::Val(vt) => vt.is_defaultable(),
            Self::Packed(_) => true,
        }
    }
}

/// Canonicalized struct/array field descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanonFieldType {
    pub storage: CanonStorageType,
    pub mutable: bool,
}

/// Canonicalized function signature.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonFuncType {
    pub params: Box<[CanonValType]>,
    pub results: Box<[CanonValType]>,
}

/// Canonicalized struct type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonStructType {
    pub fields: Box<[CanonFieldType]>,
}

/// Canonicalized array type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanonArrayType {
    pub element: CanonFieldType,
}

/// Canonicalized composite type definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CanonCompositeType {
    Func(CanonFuncType),
    Struct(CanonStructType),
    Array(CanonArrayType),
}

/// Coarse composite kind for fast runtime hierarchy classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompositeKind {
    Func,
    Struct,
    Array,
}

impl CanonCompositeType {
    #[inline]
    pub const fn kind(&self) -> CompositeKind {
        match self {
            Self::Func(_) => CompositeKind::Func,
            Self::Struct(_) => CompositeKind::Struct,
            Self::Array(_) => CompositeKind::Array,
        }
    }
}

/// Canonicalized `sub` / `sub final` type definition inside a [`CanonRecGroup`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonSubType {
    pub is_final: bool,
    pub super_type: Option<CanonHeapType>,
    pub composite: CanonCompositeType,
}

/// Hashable iso-recursive group key used to deduplicate structurally identical
/// recursive type groups across modules.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonRecGroup {
    pub types: Vec<CanonSubType>,
}

/// Fully resolved canonical type entry stored in [`TypeRegistry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalTypeEntry {
    pub is_final: bool,
    pub super_type: Option<CanonicalTypeId>,
    /// Ordered supertype display from root ancestor `[0]` through self `[depth]`.
    pub supertypes: Box<[CanonicalTypeId]>,
    pub depth: u16,
    /// Composite type with every `RecGroupIdx` resolved to [`CanonHeapType::Canonical`].
    pub composite: CanonCompositeType,
    pub rec_group_base: CanonicalTypeId,
    pub rec_group_len: u32,
}

impl CanonicalTypeEntry {
    #[inline]
    pub const fn kind(&self) -> CompositeKind {
        self.composite.kind()
    }

    #[inline]
    pub fn as_func(&self) -> Option<&CanonFuncType> {
        match &self.composite {
            CanonCompositeType::Func(ft) => Some(ft),
            _ => None,
        }
    }

    #[inline]
    pub fn as_struct(&self) -> Option<&CanonStructType> {
        match &self.composite {
            CanonCompositeType::Struct(st) => Some(st),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&CanonArrayType> {
        match &self.composite {
            CanonCompositeType::Array(at) => Some(at),
            _ => None,
        }
    }
}

/// Bounded canonical iso-recursive type registry supporting cross-module type
/// equivalence and O(1) runtime/validation subtype queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeRegistry {
    entries: Vec<CanonicalTypeEntry>,
    groups: HashMap<CanonRecGroup, CanonicalTypeId>,
    max_types: usize,
}

impl Default for TypeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeRegistry {
    pub fn new() -> Self {
        Self::with_max_types(DEFAULT_MAX_CANONICAL_TYPES)
    }

    pub fn with_max_types(max_types: usize) -> Self {
        Self {
            entries: Vec::new(),
            groups: HashMap::new(),
            max_types,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, id: CanonicalTypeId) -> Option<&CanonicalTypeEntry> {
        self.entries.get(id.0 as usize)
    }

    /// Registers a module's recursive type groups transactionally and returns the
    /// flat `module_type_idx -> CanonicalTypeId` mapping. On any error in any
    /// group, rolls back all entries and group keys inserted during this call.
    pub fn register_rec_groups(
        &mut self,
        rec_groups: &[RecGroup],
    ) -> Result<Vec<CanonicalTypeId>, TypeRegistryError> {
        let orig_entries_len = self.entries.len();
        let result = self.register_rec_groups_inner(rec_groups);
        if result.is_err() {
            self.entries.truncate(orig_entries_len);
            self.groups
                .retain(|_, base| (base.0 as usize) < orig_entries_len);
        }
        result
    }

    fn register_rec_groups_inner(
        &mut self,
        rec_groups: &[RecGroup],
    ) -> Result<Vec<CanonicalTypeId>, TypeRegistryError> {
        let total: usize = rec_groups.iter().map(|g| g.types.len()).sum();
        let mut module_ids = Vec::with_capacity(total);

        for group in rec_groups {
            if group.types.len() > MAX_REC_GROUP_SIZE {
                return Err(TypeRegistryError::RecGroupTooLarge);
            }
            let base_idx = module_ids.len() as u32;
            let group_end = base_idx
                .checked_add(group.types.len() as u32)
                .ok_or(TypeRegistryError::RecGroupTooLarge)?;

            // Build canonical iso-recursive hash key for this group.
            let mut key_types = Vec::with_capacity(group.types.len());
            for (rel_pos, sub) in group.types.iter().enumerate() {
                let cur_idx = base_idx + rel_pos as u32;
                if sub.supers.len() > 1 {
                    return Err(TypeRegistryError::MultipleSupertypes);
                }
                let super_type = if let Some(&sup_idx) = sub.supers.first() {
                    if sup_idx >= cur_idx {
                        return Err(TypeRegistryError::InvalidSupertypeIndex(sup_idx));
                    }
                    Some(canonicalize_concrete_idx(
                        sup_idx,
                        base_idx,
                        group_end,
                        &module_ids,
                    )?)
                } else {
                    None
                };
                let composite =
                    canonicalize_composite(&sub.composite, base_idx, group_end, &module_ids)?;
                key_types.push(CanonSubType {
                    is_final: sub.is_final,
                    super_type,
                    composite,
                });
            }

            let key = CanonRecGroup { types: key_types };
            if let Some(&existing_base) = self.groups.get(&key) {
                for rel in 0..group.types.len() as u32 {
                    module_ids.push(CanonicalTypeId(existing_base.0 + rel));
                }
                continue;
            }

            // Allocate new contiguous CanonicalTypeIds for this unique rec group.
            let new_base_u32 = self.entries.len() as u32;
            let new_len = self
                .entries
                .len()
                .checked_add(group.types.len())
                .ok_or(TypeRegistryError::RegistryLimitExceeded)?;
            if new_len > self.max_types {
                return Err(TypeRegistryError::RegistryLimitExceeded);
            }
            let new_base = CanonicalTypeId(new_base_u32);

            for (rel, ksub) in key.types.iter().enumerate() {
                let my_id = CanonicalTypeId(new_base_u32 + rel as u32);
                let resolved_super = ksub.super_type.map(|ht| match ht {
                    CanonHeapType::Canonical(cid) => cid,
                    CanonHeapType::RecGroupIdx(pos) => CanonicalTypeId(new_base_u32 + pos),
                    _ => unreachable!("supertype must be concrete"),
                });
                let supertypes: Box<[CanonicalTypeId]> = if let Some(sup_id) = resolved_super {
                    let sup_entry = &self.entries[sup_id.0 as usize];
                    let next_depth = (sup_entry.depth as usize) + 1;
                    if next_depth > MAX_SUBTYPE_DEPTH {
                        return Err(TypeRegistryError::SubtypeDepthExceeded);
                    }
                    let mut chain = Vec::with_capacity(next_depth + 1);
                    chain.extend_from_slice(&sup_entry.supertypes);
                    chain.push(my_id);
                    chain.into_boxed_slice()
                } else {
                    vec![my_id].into_boxed_slice()
                };
                let depth = (supertypes.len() - 1) as u16;
                let resolved_composite = resolve_rec_group_composite(&ksub.composite, new_base_u32);
                self.entries.push(CanonicalTypeEntry {
                    is_final: ksub.is_final,
                    super_type: resolved_super,
                    supertypes,
                    depth,
                    composite: resolved_composite,
                    rec_group_base: new_base,
                    rec_group_len: group.types.len() as u32,
                });
            }

            self.groups.insert(key, new_base);
            for rel in 0..group.types.len() as u32 {
                module_ids.push(CanonicalTypeId(new_base_u32 + rel));
            }
        }

        Ok(module_ids)
    }

    /// Resolves a standalone host [`FuncType`] containing only abstract or
    /// primitive value types (rejecting any module-local [`HeapType::Concrete`]).
    pub fn resolve_standalone_func_type(
        &self,
        ft: &FuncType,
    ) -> Result<CanonFuncType, TypeRegistryError> {
        let mut params = Vec::with_capacity(ft.params.len());
        for &vt in &ft.params {
            if let ValType::Ref(rt) = vt
                && let HeapType::Concrete(idx) = rt.heap
            {
                return Err(TypeRegistryError::UnknownTypeIndex(idx));
            }
            let cvt = self
                .resolve_val_type(vt, &[])
                .ok_or(TypeRegistryError::UnknownTypeIndex(0))?;
            params.push(cvt);
        }
        let mut results = Vec::with_capacity(ft.results.len());
        for &vt in &ft.results {
            if let ValType::Ref(rt) = vt
                && let HeapType::Concrete(idx) = rt.heap
            {
                return Err(TypeRegistryError::UnknownTypeIndex(idx));
            }
            let cvt = self
                .resolve_val_type(vt, &[])
                .ok_or(TypeRegistryError::UnknownTypeIndex(0))?;
            results.push(cvt);
        }
        Ok(CanonFuncType {
            params: params.into_boxed_slice(),
            results: results.into_boxed_slice(),
        })
    }

    /// Convenience helper registering a standalone non-recursive function type
    /// (for host functions and legacy unit tests). Rejects module-local
    /// [`HeapType::Concrete`] indices explicitly so they never alias the
    /// singleton rec-group self-reference.
    pub fn register_func_type(
        &mut self,
        ft: &FuncType,
    ) -> Result<CanonicalTypeId, TypeRegistryError> {
        let _ = self.resolve_standalone_func_type(ft)?;
        let group = RecGroup {
            types: vec![SubType {
                is_final: true,
                supers: Vec::new(),
                composite: CompositeType::Func(ft.clone()),
            }],
        };
        let ids = self.register_rec_groups(&[group])?;
        Ok(ids[0])
    }

    /// Returns `true` if a standalone host function/tag with canonical signature
    /// `host_ft` structurally matches `expected` when `expected` is a singleton
    /// non-subtype function declaration (`(sub (func ...))` or `(sub final (func ...))`).
    #[inline]
    pub fn is_standalone_structural_match(
        &self,
        host_ft: &CanonFuncType,
        expected: CanonicalTypeId,
    ) -> bool {
        let Some(entry) = self.get(expected) else {
            return false;
        };
        if entry.rec_group_len != 1 || entry.super_type.is_some() {
            return false;
        }
        entry.as_func() == Some(host_ft)
    }

    /// Resolves a module-local [`HeapType`] into a [`CanonHeapType`].
    #[inline]
    pub fn resolve_heap_type(
        &self,
        ht: HeapType,
        module_types: &[CanonicalTypeId],
    ) -> Option<CanonHeapType> {
        Some(match ht {
            HeapType::Func => CanonHeapType::Func,
            HeapType::Extern => CanonHeapType::Extern,
            HeapType::Exn => CanonHeapType::Exn,
            HeapType::Any => CanonHeapType::Any,
            HeapType::Eq => CanonHeapType::Eq,
            HeapType::I31 => CanonHeapType::I31,
            HeapType::Struct => CanonHeapType::Struct,
            HeapType::Array => CanonHeapType::Array,
            HeapType::NoFunc => CanonHeapType::NoFunc,
            HeapType::NoExtern => CanonHeapType::NoExtern,
            HeapType::NoExn => CanonHeapType::NoExn,
            HeapType::None => CanonHeapType::None,
            HeapType::Concrete(idx) => CanonHeapType::Canonical(*module_types.get(idx as usize)?),
        })
    }

    /// Resolves a module-local [`RefType`] into a [`CanonRefType`].
    #[inline]
    pub fn resolve_ref_type(
        &self,
        rt: RefType,
        module_types: &[CanonicalTypeId],
    ) -> Option<CanonRefType> {
        Some(CanonRefType {
            nullable: rt.nullable,
            heap: self.resolve_heap_type(rt.heap, module_types)?,
        })
    }

    /// Resolves a module-local [`ValType`] into a [`CanonValType`].
    #[inline]
    pub fn resolve_val_type(
        &self,
        vt: ValType,
        module_types: &[CanonicalTypeId],
    ) -> Option<CanonValType> {
        Some(match vt {
            ValType::I32 => CanonValType::I32,
            ValType::I64 => CanonValType::I64,
            ValType::F32 => CanonValType::F32,
            ValType::F64 => CanonValType::F64,
            ValType::V128 => CanonValType::V128,
            ValType::Ref(rt) => CanonValType::Ref(self.resolve_ref_type(rt, module_types)?),
        })
    }

    /// O(1) concrete canonical subtyping check (`sub <: sup`).
    #[inline]
    pub fn is_subtype_id(&self, sub: CanonicalTypeId, sup: CanonicalTypeId) -> bool {
        if sub == sup {
            return true;
        }
        let Some(sub_entry) = self.entries.get(sub.0 as usize) else {
            return false;
        };
        let Some(sup_entry) = self.entries.get(sup.0 as usize) else {
            return false;
        };
        sub_entry.supertypes.get(sup_entry.depth as usize) == Some(&sup)
    }

    /// Returns the top abstract hierarchy (`Func`, `Extern`, `Exn`, or `Any`)
    /// that a canonical heap type belongs to.
    #[inline]
    pub fn top_heap_type(&self, ht: CanonHeapType) -> Option<CanonHeapType> {
        if let Some(top) = ht.abstract_top() {
            return Some(top);
        }
        if let CanonHeapType::Canonical(cid) = ht {
            let entry = self.entries.get(cid.0 as usize)?;
            return Some(match entry.kind() {
                CompositeKind::Func => CanonHeapType::Func,
                CompositeKind::Struct | CompositeKind::Array => CanonHeapType::Any,
            });
        }
        None
    }

    /// Returns `true` if a canonical storage type can hold a GC heap handle
    /// (either `Any`-hierarchy or `Extern`-hierarchy via `extern.convert_any`).
    #[inline]
    pub(crate) fn storage_may_hold_gc_ref(&self, storage: CanonStorageType) -> bool {
        match storage {
            CanonStorageType::Val(CanonValType::Ref(rt)) => matches!(
                self.top_heap_type(rt.heap),
                Some(CanonHeapType::Any | CanonHeapType::Extern)
            ),
            _ => false,
        }
    }

    /// Core 3.0 heap-type subtyping (`sub <: sup`).
    pub fn is_subtype_heap(&self, sub: CanonHeapType, sup: CanonHeapType) -> bool {
        if sub == sup {
            return true;
        }
        use CanonHeapType::*;
        match (sub, sup) {
            // Bottom types are subtypes of every type in their own hierarchy.
            (None, Any | Eq | I31 | Struct | Array) => true,
            (None, Canonical(cid)) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| matches!(e.kind(), CompositeKind::Struct | CompositeKind::Array)),
            (NoFunc, Func) => true,
            (NoFunc, Canonical(cid)) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| e.kind() == CompositeKind::Func),
            (NoExtern, Extern) => true,
            (NoExn, Exn) => true,

            // Abstract internal hierarchy: i31/struct/array <: eq <: any.
            (Eq | I31 | Struct | Array, Any) => true,
            (I31 | Struct | Array, Eq) => true,

            // Concrete types <: abstract supertypes.
            (Canonical(cid), Func) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| e.kind() == CompositeKind::Func),
            (Canonical(cid), Struct) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| e.kind() == CompositeKind::Struct),
            (Canonical(cid), Array) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| e.kind() == CompositeKind::Array),
            (Canonical(cid), Eq | Any) => self
                .entries
                .get(cid.0 as usize)
                .is_some_and(|e| matches!(e.kind(), CompositeKind::Struct | CompositeKind::Array)),

            // Concrete <: concrete via O(1) supertype display.
            (Canonical(sub_id), Canonical(sup_id)) => self.is_subtype_id(sub_id, sup_id),

            _ => false,
        }
    }

    /// Core 3.0 reference-type subtyping (`sub <: sup`).
    #[inline]
    pub fn is_subtype_ref(&self, sub: CanonRefType, sup: CanonRefType) -> bool {
        (!sub.nullable || sup.nullable) && self.is_subtype_heap(sub.heap, sup.heap)
    }

    /// Core 3.0 value-type subtyping (`sub <: sup`).
    #[inline]
    pub fn is_subtype_val(&self, sub: CanonValType, sup: CanonValType) -> bool {
        match (sub, sup) {
            (CanonValType::Ref(a), CanonValType::Ref(b)) => self.is_subtype_ref(a, b),
            (a, b) => a == b,
        }
    }

    /// Core 3.0 storage-type subtyping (`sub <: sup`).
    #[inline]
    pub fn is_subtype_storage(&self, sub: CanonStorageType, sup: CanonStorageType) -> bool {
        match (sub, sup) {
            (CanonStorageType::Val(a), CanonStorageType::Val(b)) => self.is_subtype_val(a, b),
            (CanonStorageType::Packed(a), CanonStorageType::Packed(b)) => a == b,
            _ => false,
        }
    }

    /// Core 3.0 field-type subtyping: immutable fields are covariant, mutable
    /// fields are invariant.
    #[inline]
    pub fn is_subtype_field(&self, sub: &CanonFieldType, sup: &CanonFieldType) -> bool {
        if sub.mutable != sup.mutable {
            return false;
        }
        if sub.mutable {
            self.is_subtype_storage(sub.storage, sup.storage)
                && self.is_subtype_storage(sup.storage, sub.storage)
        } else {
            self.is_subtype_storage(sub.storage, sup.storage)
        }
    }

    /// Core 3.0 composite-type subtyping (`sub <: sup`).
    pub fn is_subtype_composite(&self, sub: &CanonCompositeType, sup: &CanonCompositeType) -> bool {
        match (sub, sup) {
            (CanonCompositeType::Func(a), CanonCompositeType::Func(b)) => {
                // Contravariant params, covariant results.
                a.params.len() == b.params.len()
                    && a.results.len() == b.results.len()
                    && b.params
                        .iter()
                        .zip(a.params.iter())
                        .all(|(&bp, &ap)| self.is_subtype_val(bp, ap))
                    && a.results
                        .iter()
                        .zip(b.results.iter())
                        .all(|(&ar, &br)| self.is_subtype_val(ar, br))
            }
            (CanonCompositeType::Struct(a), CanonCompositeType::Struct(b)) => {
                // Width + depth subtyping: subtype may have more fields.
                a.fields.len() >= b.fields.len()
                    && a.fields
                        .iter()
                        .zip(b.fields.iter())
                        .all(|(af, bf)| self.is_subtype_field(af, bf))
            }
            (CanonCompositeType::Array(a), CanonCompositeType::Array(b)) => {
                self.is_subtype_field(&a.element, &b.element)
            }
            _ => false,
        }
    }

    /// Validates that `id`'s declared supertype (if any) is non-final and
    /// structurally compatible per Core 3.0 subtyping rules.
    pub fn validate_subtype_entry(&self, id: CanonicalTypeId) -> Result<(), &'static str> {
        let entry = self
            .entries
            .get(id.0 as usize)
            .ok_or("unknown canonical type")?;
        let Some(sup_id) = entry.super_type else {
            return Ok(());
        };
        let sup_entry = self
            .entries
            .get(sup_id.0 as usize)
            .ok_or("unknown supertype")?;
        if sup_entry.is_final {
            return Err("sub type cannot extend a final supertype");
        }
        if !self.is_subtype_composite(&entry.composite, &sup_entry.composite) {
            return Err("sub type does not match supertype");
        }
        Ok(())
    }

    /// Returns the least upper bound (join) of two heap types in the same
    /// hierarchy, if one exists (used for `select` / polymorphic type joins).
    pub fn lub_heap(&self, a: CanonHeapType, b: CanonHeapType) -> Option<CanonHeapType> {
        if self.is_subtype_heap(a, b) {
            return Some(b);
        }
        if self.is_subtype_heap(b, a) {
            return Some(a);
        }
        match (a, b) {
            (CanonHeapType::Canonical(ca), CanonHeapType::Canonical(cb)) => {
                let ea = self.entries.get(ca.0 as usize)?;
                let eb = self.entries.get(cb.0 as usize)?;
                if ea.kind() == eb.kind() {
                    // Walk common prefix of supertype displays.
                    let mut common = None;
                    for (&sa, &sb) in ea.supertypes.iter().zip(eb.supertypes.iter()) {
                        if sa == sb {
                            common = Some(CanonHeapType::Canonical(sa));
                        } else {
                            break;
                        }
                    }
                    if let Some(c) = common {
                        return Some(c);
                    }
                    return Some(match ea.kind() {
                        CompositeKind::Func => CanonHeapType::Func,
                        CompositeKind::Struct => CanonHeapType::Struct,
                        CompositeKind::Array => CanonHeapType::Array,
                    });
                }
                if self.top_heap_type(a) == Some(CanonHeapType::Any)
                    && self.top_heap_type(b) == Some(CanonHeapType::Any)
                {
                    return Some(CanonHeapType::Eq);
                }
                None
            }
            _ => {
                let ta = self.top_heap_type(a)?;
                let tb = self.top_heap_type(b)?;
                if ta != tb {
                    return None;
                }
                if ta == CanonHeapType::Any {
                    if self.is_subtype_heap(a, CanonHeapType::Eq)
                        && self.is_subtype_heap(b, CanonHeapType::Eq)
                    {
                        return Some(CanonHeapType::Eq);
                    }
                    return Some(CanonHeapType::Any);
                }
                Some(ta)
            }
        }
    }
}

fn canonicalize_concrete_idx(
    idx: u32,
    base_idx: u32,
    group_end: u32,
    prev_ids: &[CanonicalTypeId],
) -> Result<CanonHeapType, TypeRegistryError> {
    if idx < base_idx {
        Ok(CanonHeapType::Canonical(prev_ids[idx as usize]))
    } else if idx < group_end {
        Ok(CanonHeapType::RecGroupIdx(idx - base_idx))
    } else {
        Err(TypeRegistryError::UnknownTypeIndex(idx))
    }
}

fn canonicalize_heap(
    ht: HeapType,
    base_idx: u32,
    group_end: u32,
    prev_ids: &[CanonicalTypeId],
) -> Result<CanonHeapType, TypeRegistryError> {
    Ok(match ht {
        HeapType::Func => CanonHeapType::Func,
        HeapType::Extern => CanonHeapType::Extern,
        HeapType::Exn => CanonHeapType::Exn,
        HeapType::Any => CanonHeapType::Any,
        HeapType::Eq => CanonHeapType::Eq,
        HeapType::I31 => CanonHeapType::I31,
        HeapType::Struct => CanonHeapType::Struct,
        HeapType::Array => CanonHeapType::Array,
        HeapType::NoFunc => CanonHeapType::NoFunc,
        HeapType::NoExtern => CanonHeapType::NoExtern,
        HeapType::NoExn => CanonHeapType::NoExn,
        HeapType::None => CanonHeapType::None,
        HeapType::Concrete(idx) => canonicalize_concrete_idx(idx, base_idx, group_end, prev_ids)?,
    })
}

fn canonicalize_val(
    vt: ValType,
    base_idx: u32,
    group_end: u32,
    prev_ids: &[CanonicalTypeId],
) -> Result<CanonValType, TypeRegistryError> {
    Ok(match vt {
        ValType::I32 => CanonValType::I32,
        ValType::I64 => CanonValType::I64,
        ValType::F32 => CanonValType::F32,
        ValType::F64 => CanonValType::F64,
        ValType::V128 => CanonValType::V128,
        ValType::Ref(rt) => CanonValType::Ref(CanonRefType {
            nullable: rt.nullable,
            heap: canonicalize_heap(rt.heap, base_idx, group_end, prev_ids)?,
        }),
    })
}

fn canonicalize_field(
    ft: &FieldType,
    base_idx: u32,
    group_end: u32,
    prev_ids: &[CanonicalTypeId],
) -> Result<CanonFieldType, TypeRegistryError> {
    let storage = match ft.storage {
        StorageType::Val(vt) => {
            CanonStorageType::Val(canonicalize_val(vt, base_idx, group_end, prev_ids)?)
        }
        StorageType::Packed(p) => CanonStorageType::Packed(p),
    };
    Ok(CanonFieldType {
        storage,
        mutable: ft.mutable,
    })
}

fn canonicalize_composite(
    comp: &CompositeType,
    base_idx: u32,
    group_end: u32,
    prev_ids: &[CanonicalTypeId],
) -> Result<CanonCompositeType, TypeRegistryError> {
    Ok(match comp {
        CompositeType::Func(ft) => {
            let mut params = Vec::with_capacity(ft.params.len());
            for &p in &ft.params {
                params.push(canonicalize_val(p, base_idx, group_end, prev_ids)?);
            }
            let mut results = Vec::with_capacity(ft.results.len());
            for &r in &ft.results {
                results.push(canonicalize_val(r, base_idx, group_end, prev_ids)?);
            }
            CanonCompositeType::Func(CanonFuncType {
                params: params.into_boxed_slice(),
                results: results.into_boxed_slice(),
            })
        }
        CompositeType::Struct(StructType { fields }) => {
            let mut out = Vec::with_capacity(fields.len());
            for f in fields {
                out.push(canonicalize_field(f, base_idx, group_end, prev_ids)?);
            }
            CanonCompositeType::Struct(CanonStructType {
                fields: out.into_boxed_slice(),
            })
        }
        CompositeType::Array(ArrayType { element }) => CanonCompositeType::Array(CanonArrayType {
            element: canonicalize_field(element, base_idx, group_end, prev_ids)?,
        }),
    })
}

fn resolve_rec_group_heap(ht: CanonHeapType, group_base: u32) -> CanonHeapType {
    match ht {
        CanonHeapType::RecGroupIdx(pos) => {
            CanonHeapType::Canonical(CanonicalTypeId(group_base + pos))
        }
        other => other,
    }
}

fn resolve_rec_group_val(vt: CanonValType, group_base: u32) -> CanonValType {
    match vt {
        CanonValType::Ref(rt) => CanonValType::Ref(CanonRefType {
            nullable: rt.nullable,
            heap: resolve_rec_group_heap(rt.heap, group_base),
        }),
        other => other,
    }
}

fn resolve_rec_group_field(ft: CanonFieldType, group_base: u32) -> CanonFieldType {
    let storage = match ft.storage {
        CanonStorageType::Val(vt) => CanonStorageType::Val(resolve_rec_group_val(vt, group_base)),
        CanonStorageType::Packed(p) => CanonStorageType::Packed(p),
    };
    CanonFieldType {
        storage,
        mutable: ft.mutable,
    }
}

fn resolve_rec_group_composite(comp: &CanonCompositeType, group_base: u32) -> CanonCompositeType {
    match comp {
        CanonCompositeType::Func(ft) => CanonCompositeType::Func(CanonFuncType {
            params: ft
                .params
                .iter()
                .map(|&v| resolve_rec_group_val(v, group_base))
                .collect(),
            results: ft
                .results
                .iter()
                .map(|&v| resolve_rec_group_val(v, group_base))
                .collect(),
        }),
        CanonCompositeType::Struct(st) => CanonCompositeType::Struct(CanonStructType {
            fields: st
                .fields
                .iter()
                .map(|&f| resolve_rec_group_field(f, group_base))
                .collect(),
        }),
        CanonCompositeType::Array(at) => CanonCompositeType::Array(CanonArrayType {
            element: resolve_rec_group_field(at.element, group_base),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_func_sub(is_final: bool, supers: Vec<u32>) -> SubType {
        SubType {
            is_final,
            supers,
            composite: CompositeType::Func(FuncType {
                params: Vec::new(),
                results: Vec::new(),
            }),
        }
    }

    #[test]
    fn iso_recursive_equivalence_and_rec_group_distinction() {
        let mut reg = TypeRegistry::new();

        // Module A: singleton `(type $s (struct (field (ref null $s))))`
        let mod_a = vec![RecGroup {
            types: vec![SubType {
                is_final: true,
                supers: Vec::new(),
                composite: CompositeType::Struct(StructType {
                    fields: vec![FieldType {
                        storage: StorageType::Val(ValType::Ref(RefType::nullable(
                            HeapType::Concrete(0),
                        ))),
                        mutable: false,
                    }],
                }),
            }],
        }];
        // Module B: dummy type 0, then the exact same recursive struct at index 1.
        let mod_b = vec![
            RecGroup {
                types: vec![empty_func_sub(true, Vec::new())],
            },
            RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: Vec::new(),
                    composite: CompositeType::Struct(StructType {
                        fields: vec![FieldType {
                            storage: StorageType::Val(ValType::Ref(RefType::nullable(
                                HeapType::Concrete(1),
                            ))),
                            mutable: false,
                        }],
                    }),
                }],
            },
        ];
        // Module C: 2-element rec group with two identical empty funcs (NOT equal to singleton!).
        let mod_c = vec![RecGroup {
            types: vec![
                empty_func_sub(true, Vec::new()),
                empty_func_sub(true, Vec::new()),
            ],
        }];

        let ids_a = reg.register_rec_groups(&mod_a).unwrap();
        let ids_b = reg.register_rec_groups(&mod_b).unwrap();
        let ids_c = reg.register_rec_groups(&mod_c).unwrap();

        assert_eq!(
            ids_a[0], ids_b[1],
            "same iso-recursive struct must share id"
        );
        assert_ne!(
            ids_b[0], ids_c[0],
            "singleton rec group and 2-type rec group must be distinct"
        );
        assert_ne!(ids_c[0], ids_c[1], "distinct positions in rec group differ");
    }

    #[test]
    fn subtype_display_and_struct_width_depth_variance() {
        let mut reg = TypeRegistry::new();
        // $base = (sub (struct (field (ref null any))))
        // $derived = (sub final $base (struct (field (ref i31)) (field (mut i8))))
        let groups = vec![
            RecGroup {
                types: vec![SubType {
                    is_final: false,
                    supers: Vec::new(),
                    composite: CompositeType::Struct(StructType {
                        fields: vec![FieldType {
                            storage: StorageType::Val(ValType::ANYREF),
                            mutable: false,
                        }],
                    }),
                }],
            },
            RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: vec![0],
                    composite: CompositeType::Struct(StructType {
                        fields: vec![
                            FieldType {
                                storage: StorageType::Val(ValType::Ref(RefType::non_null(
                                    HeapType::I31,
                                ))),
                                mutable: false,
                            },
                            FieldType {
                                storage: StorageType::Packed(PackedType::I8),
                                mutable: true,
                            },
                        ],
                    }),
                }],
            },
        ];
        let ids = reg.register_rec_groups(&groups).unwrap();
        assert!(reg.validate_subtype_entry(ids[0]).is_ok());
        assert!(reg.validate_subtype_entry(ids[1]).is_ok());
        assert!(reg.is_subtype_id(ids[1], ids[0]));
        assert!(!reg.is_subtype_id(ids[0], ids[1]));
        assert!(reg.is_subtype_heap(CanonHeapType::Canonical(ids[1]), CanonHeapType::Struct));
        assert!(reg.is_subtype_heap(CanonHeapType::Canonical(ids[1]), CanonHeapType::Eq));
        assert!(reg.is_subtype_heap(CanonHeapType::Canonical(ids[1]), CanonHeapType::Any));
        assert!(!reg.is_subtype_heap(CanonHeapType::Canonical(ids[1]), CanonHeapType::Func));
        assert!(reg.is_subtype_heap(CanonHeapType::None, CanonHeapType::Canonical(ids[1])));
        assert!(!reg.is_subtype_heap(CanonHeapType::NoFunc, CanonHeapType::Canonical(ids[1])));
    }

    #[test]
    fn reject_final_supertype_and_depth_limit() {
        let mut reg = TypeRegistry::new();
        let bad_final = vec![
            RecGroup {
                types: vec![empty_func_sub(true, Vec::new())],
            },
            RecGroup {
                types: vec![empty_func_sub(true, vec![0])],
            },
        ];
        let ids = reg.register_rec_groups(&bad_final).unwrap();
        assert!(reg.validate_subtype_entry(ids[1]).is_err());

        // Chain of depth MAX_SUBTYPE_DEPTH + 1 must fail.
        let mut deep_groups = Vec::new();
        for i in 0..=(MAX_SUBTYPE_DEPTH + 1) {
            let supers = if i == 0 {
                Vec::new()
            } else {
                vec![(i - 1) as u32]
            };
            deep_groups.push(RecGroup {
                types: vec![empty_func_sub(false, supers)],
            });
        }
        assert_eq!(
            reg.register_rec_groups(&deep_groups),
            Err(TypeRegistryError::SubtypeDepthExceeded)
        );
    }

    #[test]
    fn register_rec_groups_is_transactional_across_groups() {
        let mut reg = TypeRegistry::with_max_types(2);
        let first = vec![RecGroup {
            types: vec![empty_func_sub(false, Vec::new())],
        }];
        let ids = reg.register_rec_groups(&first).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(reg.entries.len(), 1);
        assert_eq!(reg.groups.len(), 1);

        // Two brand-new rec groups in one registration call: group 1 fits (entries=2),
        // group 2 exceeds max_types=2 -> BOTH must be rolled back!
        let failing = vec![
            RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: Vec::new(),
                    composite: CompositeType::Struct(StructType {
                        fields: vec![FieldType {
                            storage: StorageType::Val(ValType::I32),
                            mutable: false,
                        }],
                    }),
                }],
            },
            RecGroup {
                types: vec![SubType {
                    is_final: true,
                    supers: Vec::new(),
                    composite: CompositeType::Struct(StructType {
                        fields: vec![FieldType {
                            storage: StorageType::Val(ValType::I64),
                            mutable: false,
                        }],
                    }),
                }],
            },
        ];
        assert_eq!(
            reg.register_rec_groups(&failing),
            Err(TypeRegistryError::RegistryLimitExceeded)
        );
        assert_eq!(reg.entries.len(), 1);
        assert_eq!(reg.groups.len(), 1);
    }
}
