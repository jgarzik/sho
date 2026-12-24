//! Hidden-class object shapes, property descriptors, and dictionary-mode storage.

use crate::fxhash::FxHashMap;
use crate::value::{ShapeId, SymId};

/// Property descriptor attribute bitmask (ECMA-262 6.1.7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PropertyAttrs(u8);

impl PropertyAttrs {
    pub const NONE: Self = Self(0);
    pub const WRITABLE: Self = Self(1 << 0);
    pub const ENUMERABLE: Self = Self(1 << 1);
    pub const CONFIGURABLE: Self = Self(1 << 2);
    pub const ACCESSOR: Self = Self(1 << 3);

    /// Standard ordinary data property (`{ writable: true, enumerable: true, configurable: true }`).
    pub const DATA_DEFAULT: Self =
        Self(Self::WRITABLE.0 | Self::ENUMERABLE.0 | Self::CONFIGURABLE.0);

    /// Built-in method / non-enumerable configurable data property
    /// (`{ writable: true, enumerable: false, configurable: true }`).
    pub const METHOD_DEFAULT: Self = Self(Self::WRITABLE.0 | Self::CONFIGURABLE.0);

    /// Read-only constant property (`{ writable: false, enumerable: false, configurable: false }`).
    pub const CONST_HIDDEN: Self = Self(0);

    #[inline]
    pub const fn new(writable: bool, enumerable: bool, configurable: bool) -> Self {
        let mut bits = 0u8;
        if writable {
            bits |= Self::WRITABLE.0;
        }
        if enumerable {
            bits |= Self::ENUMERABLE.0;
        }
        if configurable {
            bits |= Self::CONFIGURABLE.0;
        }
        Self(bits)
    }

    #[inline]
    pub const fn accessor(enumerable: bool, configurable: bool) -> Self {
        let mut bits = Self::ACCESSOR.0;
        if enumerable {
            bits |= Self::ENUMERABLE.0;
        }
        if configurable {
            bits |= Self::CONFIGURABLE.0;
        }
        Self(bits)
    }

    #[inline]
    pub const fn writable(self) -> bool {
        (self.0 & Self::WRITABLE.0) != 0
    }

    #[inline]
    pub const fn enumerable(self) -> bool {
        (self.0 & Self::ENUMERABLE.0) != 0
    }

    #[inline]
    pub const fn configurable(self) -> bool {
        (self.0 & Self::CONFIGURABLE.0) != 0
    }

    #[inline]
    pub const fn is_accessor(self) -> bool {
        (self.0 & Self::ACCESSOR.0) != 0
    }
}

/// Property entry stored in a [`Shape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeProp {
    pub key: SymId,
    pub slot: u32,
    pub attrs: PropertyAttrs,
}

/// Minimum property count on a [`Shape`] before attaching an open-addressed
/// hash index for O(1) lookup (`ShapeTable::lookup`).
const SHAPE_HASH_THRESHOLD: usize = 8;

/// Builds a compact power-of-2 open-addressed hash table mapping `SymId` ->
/// index in `props` (`u16::MAX` = empty slot) for shapes with `>= 8` keys.
fn build_shape_prop_index(props: &[ShapeProp]) -> Option<Box<[u16]>> {
    let n = props.len();
    if n < SHAPE_HASH_THRESHOLD || n >= u16::MAX as usize {
        return None;
    }
    let cap = (n * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut table = vec![u16::MAX; cap].into_boxed_slice();
    for (i, prop) in props.iter().enumerate() {
        let mut idx = (prop.key.0.wrapping_mul(0x9E37_79B9) as usize) & mask;
        while table[idx] != u16::MAX {
            idx = (idx + 1) & mask;
        }
        table[idx] = i as u16;
    }
    Some(table)
}

/// Hidden class / object shape describing property insertion order, slot
/// offsets, and descriptor attributes shared across structurally identical
/// objects.
#[derive(Clone, Debug)]
pub struct Shape {
    pub props: Vec<ShapeProp>,
    /// Optional open-addressed hash index into `props` for shapes with `>= 8`
    /// properties, making [`ShapeTable::lookup`] O(1) across medium shapes.
    prop_index: Option<Box<[u16]>>,
    pub next_slot: u32,
    /// Cached array-index key check: `0` = unchecked, `1` = none, `2` = has index keys.
    pub has_index_props: u8,
    transitions: Vec<(SymId, PropertyAttrs, ShapeId)>,
}

/// Maximum own properties kept in hidden-class shape mode before automatically
/// migrating an object to O(1) dictionary mode (`DictProps`).
pub const DICT_MODE_THRESHOLD: usize = 64;

/// Insertion-ordered, O(1) dictionary-mode property table attached lazily to
/// objects that exceed [`DICT_MODE_THRESHOLD`] keys or undergo property deletion.
#[derive(Clone, Debug)]
pub struct DictProps {
    order: Vec<Option<ShapeProp>>,
    index: FxHashMap<SymId, usize>,
    free_slots: Vec<u32>,
    next_slot: u32,
}

impl DictProps {
    /// Materializes a dictionary table from an existing hidden-class [`Shape`],
    /// preserving exact insertion order, slot offsets, and descriptor attributes.
    pub fn from_shape(shape: &Shape) -> Self {
        let mut order = Vec::with_capacity(shape.props.len());
        let mut index = FxHashMap::with_capacity_and_hasher(shape.props.len(), Default::default());
        for (pos, &prop) in shape.props.iter().enumerate() {
            order.push(Some(prop));
            index.insert(prop.key, pos);
        }
        Self {
            order,
            index,
            free_slots: Vec::new(),
            next_slot: shape.next_slot,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn lookup(&self, key: SymId) -> Option<ShapeProp> {
        let &pos = self.index.get(&key)?;
        self.order[pos]
    }

    /// Adds a new property `key` with `attrs` and returns its allocated slot index.
    pub fn add(&mut self, key: SymId, attrs: PropertyAttrs) -> usize {
        let slot = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        };
        let pos = self.order.len();
        self.order.push(Some(ShapeProp { key, slot, attrs }));
        self.index.insert(key, pos);
        slot as usize
    }

    /// Updates attributes of an existing property `key` in-place.
    #[inline]
    pub fn reconfigure(&mut self, key: SymId, new_attrs: PropertyAttrs) {
        if let Some(&pos) = self.index.get(&key)
            && let Some(prop) = &mut self.order[pos]
        {
            prop.attrs = new_attrs;
        }
    }

    /// Removes `key`, returning its freed slot index if present.
    pub fn delete(&mut self, key: SymId) -> Option<usize> {
        let pos = self.index.remove(&key)?;
        let slot = self.order[pos].take()?.slot;
        self.free_slots.push(slot);
        if self.order.len() > self.index.len().saturating_mul(2) + 16 {
            self.compact();
        }
        Some(slot as usize)
    }

    fn compact(&mut self) {
        self.order.retain(Option::is_some);
        self.index.clear();
        for (pos, prop) in self.order.iter().enumerate() {
            if let Some(p) = prop {
                self.index.insert(p.key, pos);
            }
        }
    }

    /// Marks every own property non-configurable (and non-writable for data
    /// properties when `freeze` is `true`) in a single O(N) pass.
    pub fn freeze_or_seal(&mut self, freeze: bool) {
        for prop in self.order.iter_mut().flatten() {
            prop.attrs = freeze_or_seal_attrs(prop.attrs, freeze);
        }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = ShapeProp> + '_ {
        self.order.iter().flatten().copied()
    }
}

#[inline]
const fn freeze_or_seal_attrs(attrs: PropertyAttrs, freeze: bool) -> PropertyAttrs {
    if attrs.is_accessor() {
        PropertyAttrs::accessor(attrs.enumerable(), false)
    } else if freeze {
        PropertyAttrs::new(false, attrs.enumerable(), false)
    } else {
        PropertyAttrs::new(attrs.writable(), attrs.enumerable(), false)
    }
}

/// Arena of immutable object [`Shape`]s with cached transition edges.
pub struct ShapeTable {
    shapes: Vec<Shape>,
    /// O(1) first-property transition map from [`Self::EMPTY`] (`ShapeId(0)`).
    /// Avoids the 32-edge linear cap on the shared root shape so distinct classes
    /// and object literals never leak uncached duplicate shape chains.
    root_transitions: FxHashMap<(SymId, PropertyAttrs), ShapeId>,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeTable {
    /// Empty root shape shared by newly allocated objects.
    pub const EMPTY: ShapeId = ShapeId(0);
    /// Sentinel shape assigned to dictionary-mode objects (`JsObject::dict.is_some()`).
    pub const DICT: ShapeId = ShapeId(1);
    /// Hard cap on distinct root-shape transitions before falling back to dict mode.
    const MAX_ROOT_TRANSITIONS: usize = 4_096;
    /// Hard cap on transition fan-out for non-root shapes before falling back to dict mode.
    const MAX_CHILD_TRANSITIONS: usize = 32;

    pub fn new() -> Self {
        Self {
            shapes: vec![
                Shape {
                    props: Vec::new(),
                    prop_index: None,
                    next_slot: 0,
                    has_index_props: 1,
                    transitions: Vec::new(),
                },
                Shape {
                    props: Vec::new(),
                    prop_index: None,
                    next_slot: 0,
                    has_index_props: 0,
                    transitions: Vec::new(),
                },
            ],
            root_transitions: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn get(&self, id: ShapeId) -> &Shape {
        &self.shapes[id.0 as usize]
    }

    #[inline]
    pub fn get_mut(&mut self, id: ShapeId) -> &mut Shape {
        &mut self.shapes[id.0 as usize]
    }

    #[inline]
    pub fn lookup(&self, id: ShapeId, key: SymId) -> Option<ShapeProp> {
        let shape = &self.shapes[id.0 as usize];
        if let Some(ref table) = shape.prop_index {
            let mask = table.len() - 1;
            let mut idx = (key.0.wrapping_mul(0x9E37_79B9) as usize) & mask;
            loop {
                let entry = table[idx];
                if entry == u16::MAX {
                    return None;
                }
                let prop = shape.props[entry as usize];
                if prop.key == key {
                    return Some(prop);
                }
                idx = (idx + 1) & mask;
            }
        }
        shape.props.iter().copied().find(|p| p.key == key)
    }

    /// Follows or creates a cached hidden-class transition adding `key` with `attrs`.
    /// Returns `None` if `from` has already reached its transition fan-out cap so the
    /// caller can fall back to dictionary mode without leaking uncached duplicate shapes.
    pub fn try_transition_add(
        &mut self,
        from: ShapeId,
        key: SymId,
        attrs: PropertyAttrs,
    ) -> Option<(ShapeId, usize)> {
        if from == Self::EMPTY {
            if let Some(&target) = self.root_transitions.get(&(key, attrs)) {
                return Some((target, 0));
            }
            if self.root_transitions.len() >= Self::MAX_ROOT_TRANSITIONS {
                return None;
            }
            let new_id = ShapeId(self.shapes.len() as u32);
            self.shapes.push(Shape {
                props: vec![ShapeProp {
                    key,
                    slot: 0,
                    attrs,
                }],
                prop_index: None,
                next_slot: 1,
                has_index_props: 0,
                transitions: Vec::new(),
            });
            self.root_transitions.insert((key, attrs), new_id);
            return Some((new_id, 0));
        }

        if let Some(&(_, _, target)) = self.shapes[from.0 as usize]
            .transitions
            .iter()
            .find(|&&(k, a, _)| k == key && a == attrs)
        {
            let slot = self.shapes[target.0 as usize]
                .props
                .last()
                .expect("transition target non-empty")
                .slot as usize;
            return Some((target, slot));
        }

        if self.shapes[from.0 as usize].transitions.len() >= Self::MAX_CHILD_TRANSITIONS {
            return None;
        }

        let slot = self.shapes[from.0 as usize].next_slot;
        let mut props = self.shapes[from.0 as usize].props.clone();
        props.push(ShapeProp { key, slot, attrs });
        let prop_index = build_shape_prop_index(&props);
        let new_id = ShapeId(self.shapes.len() as u32);
        self.shapes.push(Shape {
            props,
            prop_index,
            next_slot: slot + 1,
            has_index_props: 0,
            transitions: Vec::new(),
        });
        self.shapes[from.0 as usize]
            .transitions
            .push((key, attrs, new_id));
        Some((new_id, slot as usize))
    }

    /// Follows or creates a hidden-class transition adding `key` with `attrs`
    /// (used for bounded compile-time object-literal templates and bootstrap shapes).
    pub fn transition_add(
        &mut self,
        from: ShapeId,
        key: SymId,
        attrs: PropertyAttrs,
    ) -> (ShapeId, usize) {
        if let Some(res) = self.try_transition_add(from, key, attrs) {
            return res;
        }
        let slot = self.shapes[from.0 as usize].next_slot;
        let mut props = self.shapes[from.0 as usize].props.clone();
        props.push(ShapeProp { key, slot, attrs });
        let prop_index = build_shape_prop_index(&props);
        let new_id = ShapeId(self.shapes.len() as u32);
        self.shapes.push(Shape {
            props,
            prop_index,
            next_slot: slot + 1,
            has_index_props: 0,
            transitions: Vec::new(),
        });
        (new_id, slot as usize)
    }

    /// Creates a shape derived from `from` with `key`'s attributes updated to `new_attrs`.
    pub fn transition_reconfigure(
        &mut self,
        from: ShapeId,
        key: SymId,
        new_attrs: PropertyAttrs,
    ) -> ShapeId {
        let mut props = self.shapes[from.0 as usize].props.clone();
        let prop_index = self.shapes[from.0 as usize].prop_index.clone();
        let next_slot = self.shapes[from.0 as usize].next_slot;
        let has_index_props = self.shapes[from.0 as usize].has_index_props;
        if let Some(p) = props.iter_mut().find(|p| p.key == key) {
            p.attrs = new_attrs;
        }
        let new_id = ShapeId(self.shapes.len() as u32);
        self.shapes.push(Shape {
            props,
            prop_index,
            next_slot,
            has_index_props,
            transitions: Vec::new(),
        });
        new_id
    }

    /// Creates a single frozen (`freeze == true`) or sealed (`freeze == false`) shape
    /// from `from` in one O(N) pass, avoiding O(N²) intermediate shapes.
    pub fn transition_freeze_or_seal(&mut self, from: ShapeId, freeze: bool) -> ShapeId {
        let cur = &self.shapes[from.0 as usize];
        if cur.props.is_empty() {
            return from;
        }
        let mut changed = false;
        let mut props = cur.props.clone();
        for p in &mut props {
            let next = freeze_or_seal_attrs(p.attrs, freeze);
            if next != p.attrs {
                p.attrs = next;
                changed = true;
            }
        }
        if !changed {
            return from;
        }
        let prop_index = cur.prop_index.clone();
        let next_slot = cur.next_slot;
        let has_index_props = cur.has_index_props;
        let new_id = ShapeId(self.shapes.len() as u32);
        self.shapes.push(Shape {
            props,
            prop_index,
            next_slot,
            has_index_props,
            transitions: Vec::new(),
        });
        new_id
    }
}
