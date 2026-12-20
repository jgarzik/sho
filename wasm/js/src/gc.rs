//! Guest-managed tracing mark-sweep garbage collector, linear-memory shadow
//! root stack, hidden-class object shapes, and heap object representations.
//!
//! Collects cyclic object, array, prototype, closure-environment, `Map`, and
//! `Set` graphs deterministically with zero `Rc`/`RefCell` leaks.

use std::collections::VecDeque;

use crate::bigint::JsBigInt;
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::js_string::JsString;
use crate::value::{GcRef, GcRoot, JsValue, ShapeId, SymId};

/// Fixed capacity of the 8-byte-aligned linear-memory shadow root stack
/// (`16_384 * 8 = 128 KiB`). Because the backing buffer never reallocates,
/// compiled WASM functions cache its linear-memory base address in their
/// prologue for direct inline slot loads/stores while keeping every live
/// value precisely GC-rooted.
pub const SHADOW_STACK_CAPACITY: usize = 16_384;

/// Initial object count before the first automatic mark-sweep cycle.
const INITIAL_GC_THRESHOLD: usize = 8_192;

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

/// Built-in native function identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeFn {
    // Global functions
    ParseInt,
    ParseFloat,
    IsNaN,
    IsFinite,
    Eval,
    FunctionCtor,
    // Console & sho IPC
    ConsoleLog,
    IpcSend,
    IpcRecv,
    SetTimeout,
    ClearTimeout,
    SetInterval,
    ClearInterval,
    QueueMicrotask,
    // ShadowRealm
    ShadowRealmCtor,
    ShadowRealmProtoEvaluate,
    ShadowRealmProtoImportValue,
    // WebAssembly JS API
    WasmValidate,
    WasmCompile,
    WasmInstantiate,
    WasmCompileErrorCtor,
    WasmLinkErrorCtor,
    WasmRuntimeErrorCtor,
    WasmModuleCtor,
    WasmModuleExports,
    WasmModuleImports,
    WasmModuleCustomSections,
    WasmInstanceCtor,
    WasmMemoryCtor,
    WasmMemoryProtoGetBuffer,
    WasmMemoryProtoGrow,
    WasmTableCtor,
    WasmTableProtoGetLength,
    WasmTableProtoGet,
    WasmTableProtoSet,
    WasmTableProtoGrow,
    WasmGlobalCtor,
    WasmGlobalProtoGetValue,
    WasmGlobalProtoSetValue,
    // Object constructor & prototype
    ObjectCtor,
    ObjectCreate,
    ObjectDefineProperty,
    ObjectDefineProperties,
    ObjectGetOwnPropertyDescriptor,
    ObjectGetOwnPropertyNames,
    ObjectGetOwnPropertySymbols,
    ObjectGetPrototypeOf,
    ObjectSetPrototypeOf,
    ObjectKeys,
    ObjectValues,
    ObjectEntries,
    ObjectAssign,
    ObjectFreeze,
    ObjectIsFrozen,
    ObjectSeal,
    ObjectIsSealed,
    ObjectPreventExtensions,
    ObjectIsExtensible,
    ObjectHasOwn,
    ObjectIs,
    ObjectGroupBy,
    ObjectProtoHasOwnProperty,
    ObjectProtoIsPrototypeOf,
    ObjectProtoPropertyIsEnumerable,
    ObjectProtoToString,
    ObjectProtoValueOf,
    // Function prototype
    FunctionProtoCall,
    FunctionProtoApply,
    FunctionProtoBind,
    FunctionProtoToString,
    FunctionProtoHasInstance,
    // Array constructor & prototype
    ArrayCtor,
    ArrayIsArray,
    ArrayFrom,
    ArrayOf,
    ArrayProtoPush,
    ArrayProtoPop,
    ArrayProtoShift,
    ArrayProtoUnshift,
    ArrayProtoSlice,
    ArrayProtoSplice,
    ArrayProtoConcat,
    ArrayProtoJoin,
    ArrayProtoIndexOf,
    ArrayProtoLastIndexOf,
    ArrayProtoIncludes,
    ArrayProtoReverse,
    ArrayProtoSort,
    ArrayProtoMap,
    ArrayProtoFilter,
    ArrayProtoReduce,
    ArrayProtoReduceRight,
    ArrayProtoForEach,
    ArrayProtoFind,
    ArrayProtoFindIndex,
    ArrayProtoFindLast,
    ArrayProtoFindLastIndex,
    ArrayProtoSome,
    ArrayProtoEvery,
    ArrayProtoFlat,
    ArrayProtoFlatMap,
    ArrayProtoFill,
    ArrayProtoCopyWithin,
    ArrayProtoAt,
    ArrayProtoToReversed,
    ArrayProtoToSorted,
    ArrayProtoToSpliced,
    ArrayProtoWith,
    ArrayProtoKeys,
    ArrayProtoValues,
    ArrayProtoEntries,
    ArrayProtoToString,
    // String constructor & prototype
    StringCtor,
    StringFromCharCode,
    StringFromCodePoint,
    StringRaw,
    StringProtoCharAt,
    StringProtoCharCodeAt,
    StringProtoCodePointAt,
    StringProtoConcat,
    StringProtoSlice,
    StringProtoSubstring,
    StringProtoIndexOf,
    StringProtoLastIndexOf,
    StringProtoIncludes,
    StringProtoStartsWith,
    StringProtoEndsWith,
    StringProtoMatch,
    StringProtoMatchAll,
    StringProtoSearch,
    StringProtoSplit,
    StringProtoTrim,
    StringProtoTrimStart,
    StringProtoTrimEnd,
    StringProtoToUpperCase,
    StringProtoToLowerCase,
    StringProtoRepeat,
    StringProtoReplace,
    StringProtoReplaceAll,
    StringProtoPadStart,
    StringProtoPadEnd,
    StringProtoToString,
    StringProtoIterator,
    // Number constructor & prototype
    NumberCtor,
    NumberIsNaN,
    NumberIsFinite,
    NumberIsInteger,
    NumberIsSafeInteger,
    NumberProtoToFixed,
    NumberProtoToString,
    NumberProtoValueOf,
    // Boolean constructor & prototype
    BooleanCtor,
    BooleanProtoToString,
    BooleanProtoValueOf,
    // Math
    MathFloor,
    MathCeil,
    MathRound,
    MathTrunc,
    MathAbs,
    MathSqrt,
    MathPow,
    MathMin,
    MathMax,
    MathSign,
    MathClz32,
    MathImul,
    MathFround,
    MathF16round,
    MathSin,
    MathCos,
    MathTan,
    MathLog,
    MathExp,
    // JSON
    JsonStringify,
    JsonParse,
    // Error constructors & prototype
    ErrorCtor,
    TypeErrorCtor,
    ReferenceErrorCtor,
    SyntaxErrorCtor,
    RangeErrorCtor,
    UriErrorCtor,
    EvalErrorCtor,
    AggregateErrorCtor,
    ErrorIsError,
    ErrorProtoToString,
    // Map & Set
    MapCtor,
    MapGroupBy,
    MapProtoGet,
    MapProtoSet,
    MapProtoHas,
    MapProtoDelete,
    MapProtoClear,
    MapProtoForEach,
    MapProtoKeys,
    MapProtoValues,
    MapProtoEntries,
    SetCtor,
    SetProtoAdd,
    SetProtoHas,
    SetProtoDelete,
    SetProtoClear,
    SetProtoForEach,
    SetProtoValues,
    SetProtoEntries,
    SetProtoUnion,
    SetProtoIntersection,
    SetProtoDifference,
    SetProtoSymmetricDifference,
    SetProtoIsSubsetOf,
    SetProtoIsSupersetOf,
    SetProtoIsDisjointFrom,
    // Iterators & ES2025 Iterator Helpers
    IteratorCtor,
    IteratorFrom,
    IteratorProtoConstructorGet,
    IteratorProtoConstructorSet,
    IteratorProtoToStringTagGet,
    IteratorProtoToStringTagSet,
    IteratorProtoIterator,
    IteratorProtoMap,
    IteratorProtoFilter,
    IteratorProtoTake,
    IteratorProtoDrop,
    IteratorProtoFlatMap,
    IteratorProtoReduce,
    IteratorProtoToArray,
    IteratorProtoForEach,
    IteratorProtoSome,
    IteratorProtoEvery,
    IteratorProtoFind,
    IteratorHelperProtoNext,
    IteratorHelperProtoReturn,
    WrapForValidIterProtoNext,
    WrapForValidIterProtoReturn,
    ArrayIterProtoNext,
    StringIterProtoNext,
    MapIterProtoNext,
    SetIterProtoNext,
    // Generators
    GeneratorFunctionCtor,
    GeneratorProtoNext,
    GeneratorProtoReturn,
    GeneratorProtoThrow,
    // Promise
    PromiseCtor,
    PromiseResolve,
    PromiseReject,
    PromiseAll,
    PromiseAllSettled,
    PromiseAny,
    PromiseRace,
    PromiseWithResolvers,
    PromiseTry,
    PromiseSpecies,
    PromiseProtoThen,
    PromiseProtoCatch,
    PromiseProtoFinally,
    // Symbol
    SymbolCtor,
    SymbolFor,
    SymbolKeyFor,
    SymbolProtoToString,
    SymbolProtoValueOf,
    SymbolProtoToPrimitive,
    SymbolProtoDescription,
    // RegExp
    RegExpCtor,
    RegExpEscape,
    RegExpSpecies,
    RegExpProtoExec,
    RegExpProtoTest,
    RegExpProtoToString,
    RegExpProtoSource,
    RegExpProtoFlags,
    RegExpProtoHasIndices,
    RegExpProtoGlobal,
    RegExpProtoIgnoreCase,
    RegExpProtoMultiline,
    RegExpProtoDotAll,
    RegExpProtoUnicode,
    RegExpProtoUnicodeSets,
    RegExpProtoSticky,
    RegExpProtoMatch,
    RegExpProtoMatchAll,
    RegExpProtoReplace,
    RegExpProtoSearch,
    RegExpProtoSplit,
    RegExpStringIterProtoNext,
    // AsyncFunction, AsyncGenerator, AsyncIterator, AsyncFromSyncIterator
    AsyncFunctionCtor,
    AsyncGeneratorFunctionCtor,
    AsyncGeneratorProtoNext,
    AsyncGeneratorProtoReturn,
    AsyncGeneratorProtoThrow,
    AsyncIteratorProtoAsyncIterator,
    AsyncFromSyncIteratorProtoNext,
    AsyncFromSyncIteratorProtoReturn,
    AsyncFromSyncIteratorProtoThrow,
    // Proxy & Reflect
    ProxyCtor,
    ProxyRevocable,
    ReflectApply,
    ReflectConstruct,
    ReflectDefineProperty,
    ReflectDeleteProperty,
    ReflectGet,
    ReflectGetOwnPropertyDescriptor,
    ReflectGetPrototypeOf,
    ReflectHas,
    ReflectIsExtensible,
    ReflectOwnKeys,
    ReflectPreventExtensions,
    ReflectSet,
    ReflectSetPrototypeOf,
    // WeakMap, WeakSet, WeakRef & FinalizationRegistry
    WeakMapCtor,
    WeakMapProtoGet,
    WeakMapProtoSet,
    WeakMapProtoHas,
    WeakMapProtoDelete,
    WeakSetCtor,
    WeakSetProtoAdd,
    WeakSetProtoHas,
    WeakSetProtoDelete,
    WeakRefCtor,
    WeakRefProtoDeref,
    FinalizationRegistryCtor,
    FinalizationRegistryProtoRegister,
    FinalizationRegistryProtoUnregister,
    // BigInt
    BigIntCtor,
    BigIntAsIntN,
    BigIntAsUintN,
    BigIntProtoToString,
    BigIntProtoValueOf,
    // Date
    DateCtor,
    DateNow,
    DateParse,
    DateUTC,
    DateProtoGetTime,
    DateProtoGetTimezoneOffset,
    DateProtoGetFullYear,
    DateProtoGetYear,
    DateProtoGetMonth,
    DateProtoGetDate,
    DateProtoGetDay,
    DateProtoGetHours,
    DateProtoGetMinutes,
    DateProtoGetSeconds,
    DateProtoGetMilliseconds,
    DateProtoSetTime,
    DateProtoSetFullYear,
    DateProtoSetMonth,
    DateProtoSetDate,
    DateProtoSetHours,
    DateProtoSetMinutes,
    DateProtoSetSeconds,
    DateProtoSetMilliseconds,
    DateProtoToISOString,
    DateProtoToUTCString,
    DateProtoToString,
    DateProtoToDateString,
    DateProtoToTimeString,
    DateProtoToJSON,
    DateProtoToPrimitive,
    // ArrayBuffer, SharedArrayBuffer, Atomics, DataView, TypedArray
    ArrayBufferCtor,
    ArrayBufferIsView,
    ArrayBufferSpecies,
    ArrayBufferProtoByteLength,
    ArrayBufferProtoMaxByteLength,
    ArrayBufferProtoResizable,
    ArrayBufferProtoDetached,
    ArrayBufferProtoResize,
    ArrayBufferProtoTransfer,
    ArrayBufferProtoTransferToFixedLength,
    ArrayBufferProtoSlice,
    SharedArrayBufferCtor,
    SharedArrayBufferProtoByteLength,
    SharedArrayBufferProtoMaxByteLength,
    SharedArrayBufferProtoGrowable,
    SharedArrayBufferProtoGrow,
    SharedArrayBufferProtoSlice,
    AtomicsLoad,
    AtomicsStore,
    AtomicsAdd,
    AtomicsSub,
    AtomicsAnd,
    AtomicsOr,
    AtomicsXor,
    AtomicsExchange,
    AtomicsCompareExchange,
    AtomicsIsLockFree,
    AtomicsPause,
    AtomicsWait,
    AtomicsWaitAsync,
    AtomicsNotify,
    DataViewCtor,
    DataViewProtoBuffer,
    DataViewProtoByteLength,
    DataViewProtoByteOffset,
    DataViewGetInt8,
    DataViewGetUint8,
    DataViewGetInt16,
    DataViewGetUint16,
    DataViewGetInt32,
    DataViewGetUint32,
    DataViewGetFloat16,
    DataViewGetFloat32,
    DataViewGetFloat64,
    DataViewGetBigInt64,
    DataViewGetBigUint64,
    DataViewSetInt8,
    DataViewSetUint8,
    DataViewSetInt16,
    DataViewSetUint16,
    DataViewSetInt32,
    DataViewSetUint32,
    DataViewSetFloat16,
    DataViewSetFloat32,
    DataViewSetFloat64,
    DataViewSetBigInt64,
    DataViewSetBigUint64,
    TypedArrayBaseCtor,
    TypedArrayCtor(TypedArrayKind),
    TypedArrayFrom,
    TypedArrayOf,
    TypedArrayProtoBuffer,
    TypedArrayProtoByteLength,
    TypedArrayProtoByteOffset,
    TypedArrayProtoLength,
    TypedArrayProtoToStringTag,
    TypedArrayProtoSet,
    TypedArrayProtoSubarray,
    TypedArrayProtoSlice,
    TypedArrayProtoFill,
    TypedArrayProtoCopyWithin,
    TypedArrayProtoMap,
    TypedArrayProtoFilter,
    TypedArrayProtoForEach,
    TypedArrayProtoReduce,
    TypedArrayProtoReduceRight,
    TypedArrayProtoFind,
    TypedArrayProtoFindIndex,
    TypedArrayProtoFindLast,
    TypedArrayProtoFindLastIndex,
    TypedArrayProtoEvery,
    TypedArrayProtoSome,
    TypedArrayProtoIncludes,
    TypedArrayProtoIndexOf,
    TypedArrayProtoLastIndexOf,
    TypedArrayProtoJoin,
    TypedArrayProtoReverse,
    TypedArrayProtoToReversed,
    TypedArrayProtoSort,
    TypedArrayProtoToSorted,
    TypedArrayProtoWith,
    TypedArrayProtoAt,
    TypedArrayProtoKeys,
    TypedArrayProtoValues,
    TypedArrayProtoEntries,
    // ECMA-402 Intl
    Intl(crate::intl::IntlFn),
    // Global URI functions (ECMA-262 19.2.6)
    EncodeURI,
    EncodeURIComponent,
    DecodeURI,
    DecodeURIComponent,
    // Object.prototype extras & %ThrowTypeError%
    ObjectProtoToLocaleString,
    ObjectProtoDefineGetter,
    ObjectProtoDefineSetter,
    ObjectProtoLookupGetter,
    ObjectProtoLookupSetter,
    ThrowTypeError,
    FunctionProtoNoop,
    // Map/Set size getters
    MapProtoGetSize,
    SetProtoGetSize,
    // Array/String/Number prototype additions
    ArrayProtoToLocaleString,
    StringProtoAt,
    StringProtoIsWellFormed,
    StringProtoToWellFormed,
    StringProtoLocaleCompare,
    NumberProtoToExponential,
    NumberProtoToPrecision,
    NumberProtoToLocaleString,
    // ES6 Math methods
    MathAcos,
    MathAcosh,
    MathAsin,
    MathAsinh,
    MathAtan,
    MathAtan2,
    MathAtanh,
    MathCbrt,
    MathCosh,
    MathExpm1,
    MathHypot,
    MathLog1p,
    MathLog10,
    MathLog2,
    MathRandom,
    MathSinh,
    MathTanh,
    // ES2026 Temporal
    Temporal(crate::temporal::TemporalFn),
    // Opt-in Test262 `$262` host hooks (installed only via `\0TEST262_HOST\n`)
    Test262EvalScript,
    Test262DetachArrayBuffer,
    Test262Gc,
}

/// Boxed cold payload for `Function.prototype.bind`.
#[derive(Clone, Debug)]
pub struct BoundFnData {
    pub target: GcRef,
    pub bound_this: JsValue,
    pub bound_args: Vec<JsValue>,
}

/// Boxed cold payload for `Promise.{all,allSettled,any}` element handlers.
#[derive(Clone, Debug)]
pub struct PromiseAllElementData {
    pub values: GcRef,
    pub remaining_cell: GcRef,
    pub index: usize,
    pub resolve: JsValue,
    pub already_called: GcRef,
    pub mode: PromiseCombinatorMode,
}

/// Boxed cold payload for `Promise.prototype.finally` wrapper thunks.
#[derive(Clone, Copy, Debug)]
pub struct PromiseFinallyThunkData {
    pub on_finally: JsValue,
    pub ctor: JsValue,
    pub is_throw: bool,
}

/// Boxed cold payload for exported WebAssembly functions.
#[derive(Clone, Debug)]
pub struct WasmExportFnData {
    pub mod_ref: Option<GcRef>,
    pub inst_ref: Option<GcRef>,
    pub table_slot: u32,
    pub sig: crate::wasm_api::WasmFuncSig,
}

/// Fixed-layout C-ABI payload for [`JsFunction::Compiled`], read directly by
/// inline compiled JS-to-WASM `call_indirect` fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompiledFnData {
    pub script_id: u32,
    pub table_slot: u32,
    /// Raw `GcRef.0` for captured lexical environment, or `u32::MAX` if `None`.
    pub env_raw: u32,
    /// Table slot of the fast register-ABI entry point, or `u32::MAX` if none.
    pub fast_table_slot: u32,
    pub arity: u16,
    /// Fast register-ABI arity (`0..=3`), or `0xFF` if no fast entry exists.
    pub fast_arity: u8,
    pub flags: u8,
    pub name: SymId,
}

impl CompiledFnData {
    pub const FLAG_STRICT: u8 = 1 << 0;
    pub const FLAG_ARROW: u8 = 1 << 1;
    pub const FLAG_GENERATOR: u8 = 1 << 2;
    pub const FLAG_ASYNC: u8 = 1 << 3;
    pub const FLAG_CONSTRUCTOR: u8 = 1 << 4;
    pub const FLAG_HAS_DIRECT_EVAL: u8 = 1 << 5;
    pub const FLAG_LAZY: u8 = 1 << 6;
    /// Bitmask of flags that disqualify a function from the inline `call_indirect` fast path.
    pub const FLAG_SLOW_CALL_MASK: u8 =
        Self::FLAG_GENERATOR | Self::FLAG_ASYNC | Self::FLAG_HAS_DIRECT_EVAL | Self::FLAG_LAZY;

    #[inline]
    pub fn env(self) -> Option<GcRef> {
        if self.env_raw == u32::MAX {
            None
        } else {
            Some(GcRef(self.env_raw))
        }
    }

    #[inline]
    pub fn is_strict(self) -> bool {
        (self.flags & Self::FLAG_STRICT) != 0
    }

    #[inline]
    pub fn is_arrow(self) -> bool {
        (self.flags & Self::FLAG_ARROW) != 0
    }

    #[inline]
    pub fn is_lazy(self) -> bool {
        (self.flags & Self::FLAG_LAZY) != 0
    }

    #[inline]
    pub fn is_generator(self) -> bool {
        (self.flags & Self::FLAG_GENERATOR) != 0
    }

    #[inline]
    pub fn is_async(self) -> bool {
        (self.flags & Self::FLAG_ASYNC) != 0
    }

    #[inline]
    pub fn is_constructor(self) -> bool {
        (self.flags & Self::FLAG_CONSTRUCTOR) != 0
    }
}

/// Callable function backing stored inside [`ObjectKind::Function`].
/// `#[repr(C, u8)]` guarantees tag byte `0` for `Compiled` and payload at
/// `align_of::<JsFunction>()`, enabling inline compiled JS `call_indirect`.
#[repr(C, u8)]
#[derive(Clone, Debug)]
pub enum JsFunction {
    /// Compiled JS-to-WASM function registered in `__indirect_function_table`.
    Compiled(CompiledFnData) = 0,
    /// Built-in native runtime function.
    Native {
        func: NativeFn,
        arity: u32,
        is_constructor: bool,
        name: SymId,
    },
    /// Function created via `Function.prototype.bind`.
    Bound(Box<BoundFnData>),
    /// ES6 `Promise` resolve/reject capability function sharing a single `BoolCell`.
    PromiseResolve {
        promise: GcRef,
        cell: GcRef,
        is_reject: bool,
    },
    /// ES6/ES2020/ES2021 `Promise.{all,allSettled,any}` per-element handler.
    PromiseAllElement(Box<PromiseAllElementData>),
    /// `Promise.prototype.finally` wrapper invoking `on_finally`.
    PromiseFinallyThunk(Box<PromiseFinallyThunkData>),
    /// Internal value/throw passthrough thunk used by `Promise.prototype.finally`.
    PromiseValueThunk { value: JsValue, is_throw: bool },
    /// ECMA-262 `GetCapabilitiesExecutor` capturing `(resolve, reject)` into a 2-slot array.
    PromiseCapabilityExecutor { cap_arr: GcRef },
    /// Internal microtask reaction resuming an active `async function` frame after `await`.
    AsyncResume { frame: GcRef, is_throw: bool },
    /// Internal microtask reaction resuming an active `async function*` after an internal `await`.
    AsyncGenAwaitResume { gen_ref: GcRef, is_throw: bool },
    /// Internal microtask reaction completing `AsyncGeneratorAwaitReturn` for `.return(p)`.
    AsyncGenAwaitReturnResume { gen_ref: GcRef, is_throw: bool },
    /// Internal reaction wrapping a fulfilled value as `{ value, done }` in `AsyncFromSyncIterator`.
    AsyncFromSyncContinuation { done: bool },
    /// Internal reaction closing the wrapped sync iterator on awaited value rejection (ES2022).
    AsyncFromSyncCloseOnReject { sync_iter: JsValue },
    /// Revocation function returned by `Proxy.revocable(target, handler)`.
    ProxyRevoke { proxy: GcRef },
    /// Live getter for a Module Namespace Object export cell.
    ModuleGetter { env: GcRef, slot: u32 },
    /// Wrapped callable exported across a `ShadowRealm` boundary (parent -> child).
    /// Traces `realm_obj` so the owning `ShadowRealm` stays alive while this wrapper lives.
    WrappedRealmFn {
        realm_obj: GcRef,
        realm_id: u32,
        export_slot: u32,
    },
    /// Reverse-wrapped callable passed into a `ShadowRealm` (child -> parent).
    ParentRealmFn { export_slot: u32 },
    /// Exported WebAssembly function backed by `__indirect_function_table` slot.
    WasmExportFn(Box<WasmExportFnData>),
    /// Host extension function/constructor registered via `Runtime::register_host_fn`.
    HostExt {
        fn_id: crate::ext::HostFnId,
        arity: u32,
        is_constructor: bool,
        name: SymId,
    },
}

/// Iteration kind for built-in ES6 collection iterators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterKind {
    ArrayKeys,
    ArrayValues,
    ArrayEntries,
    StringChars,
    MapKeys,
    MapValues,
    MapEntries,
    SetValues,
    SetEntries,
    TypedArrayKeys,
    TypedArrayValues,
    TypedArrayEntries,
}

/// Internal state of a built-in ES6 iterator (`Array`, `String`, `Map`, `Set`).
#[derive(Clone, Copy, Debug)]
pub struct BuiltinIterator {
    /// Target object/string being iterated, or `None` once exhausted.
    pub target: Option<GcRef>,
    /// Current element index (or UTF-8 byte offset for `StringChars`).
    pub index: usize,
    pub kind: IterKind,
}

/// Execution state of an ES6 Generator object (ECMA-262 25.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenStatus {
    SuspendedStart,
    SuspendedYield,
    Executing,
    Completed,
}

/// Incoming resume operation for an ES6 Generator (`.next`, `.return`, `.throw`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GenResumeKind {
    Next = 0,
    Return = 1,
    Throw = 2,
}

/// Reason a compiled suspendable state machine suspended via `js_rt_gen_yield`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SuspendKind {
    /// Normal `yield value` (generator / async generator).
    Yield = 0,
    /// Sync `yield*` delegating a raw inner `{ value, done }` result object.
    YieldRaw = 1,
    /// `await promise` (async function / async generator / `for await`).
    Await = 2,
    /// Initial suspension right after synchronous parameter binding in `function*` / `async function*`.
    InitialStart = 3,
}

impl SuspendKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::YieldRaw,
            2 => Self::Await,
            3 => Self::InitialStart,
            _ => Self::Yield,
        }
    }
}

/// Heap-allocated, GC-traced state for a compiled suspendable function frame
/// (ES6 Generator, ES2017 AsyncFunction, or ES2018 AsyncGenerator).
#[derive(Clone, Debug)]
pub struct GeneratorData {
    pub script_id: u32,
    pub table_slot: u32,
    pub status: GenStatus,
    /// Next state-machine basic-block PC (`0` = initial start, `>= 1` = resume label).
    pub pc: u32,
    /// Active closure `JsEnv` saved across suspensions.
    pub saved_env: Option<GcRef>,
    /// Snapshot of the suspendable frame's shadow-stack slots across suspensions.
    pub saved_slots: Vec<JsValue>,
    /// Original receiver `this` captured when the function was called.
    pub this_val: JsValue,
    /// Original call arguments captured for initial parameter binding on first step.
    pub args: Vec<JsValue>,
    /// Outer closure environment of the suspendable function.
    pub outer_env: Option<GcRef>,
    /// Pending resume kind and value passed to `.next(v)` / `.return(v)` / `.throw(e)` / `await`.
    pub resume_kind: GenResumeKind,
    pub resume_val: JsValue,
    /// Value yielded, awaited, or returned by the compiled WASM state machine.
    pub yield_val: JsValue,
    /// `true` if the last step suspended (`yield` / `await`), `false` if it returned/completed.
    pub did_yield: bool,
    /// Distinguishes `yield`, `yield*` raw result, and `await` suspensions.
    pub suspend_kind: SuspendKind,
}

/// Heap-allocated, GC-traced state for an in-flight ES2017 `async function` call.
#[derive(Clone, Debug)]
pub struct AsyncFrameData {
    pub frame: GeneratorData,
    pub resolve: JsValue,
    pub reject: JsValue,
}

/// Execution state of an ES2018 `AsyncGenerator` object (ECMA-262 27.6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsyncGenState {
    SuspendedStart,
    SuspendedYield,
    Executing,
    AwaitingReturn,
    Completed,
}

/// Queued `.next` / `.return` / `.throw` request in `[[AsyncGeneratorQueue]]`.
#[derive(Clone, Copy, Debug)]
pub struct AsyncGenRequest {
    pub kind: GenResumeKind,
    pub value: JsValue,
    pub resolve: JsValue,
    pub reject: JsValue,
}

/// Heap-allocated, GC-traced state for an ES2018 `AsyncGenerator` instance.
#[derive(Clone, Debug)]
pub struct AsyncGeneratorData {
    pub frame: GeneratorData,
    pub state: AsyncGenState,
    pub queue: VecDeque<AsyncGenRequest>,
}

/// Internal slots for `%AsyncFromSyncIteratorPrototype%` (ECMA-262 27.1.4).
#[derive(Clone, Copy, Debug)]
pub struct AsyncFromSyncIterData {
    pub sync_iter: JsValue,
    pub sync_next: JsValue,
}

/// Settlement state of an ES6 `Promise` (ECMA-262 25.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromiseState {
    Pending,
    Fulfilled,
    Rejected,
}

/// Target capability for a [`PromiseReaction`].
#[derive(Clone, Copy, Debug)]
pub enum PromiseTarget {
    /// Built-in `%Promise%` child whose `resolve`/`reject` closures never escape to JS.
    Direct(GcRef),
    /// Custom/subclass capability (or `UNDEFINED` for internal fire-and-forget reactions).
    Capability { resolve: JsValue, reject: JsValue },
}

/// Reaction record registered on a `Promise` via `.then()`.
#[derive(Clone, Copy, Debug)]
pub struct PromiseReaction {
    /// Child promise capability or direct built-in child `Promise`.
    pub target: PromiseTarget,
    /// `onFulfilled` / `onRejected` callback (`JsValue::UNDEFINED` for identity/thrower).
    pub handler: JsValue,
    pub is_fulfill: bool,
}

/// Heap-allocated, GC-traced state for an ES6 `Promise` object.
/// Stores the first fulfill/reject reaction inline to avoid `Vec` allocations
/// on single-`.then()` promise chains.
#[derive(Clone, Debug)]
pub struct PromiseData {
    pub state: PromiseState,
    pub result: JsValue,
    pub first_fulfill: Option<PromiseReaction>,
    pub first_reject: Option<PromiseReaction>,
    pub fulfill_reactions: Vec<PromiseReaction>,
    pub reject_reactions: Vec<PromiseReaction>,
    /// True once a rejection handler (or `.then`) has observed this promise.
    pub handled: bool,
}

impl PromiseData {
    #[inline]
    pub fn push_fulfill(&mut self, rx: PromiseReaction) {
        if self.first_fulfill.is_none() {
            self.first_fulfill = Some(rx);
        } else {
            self.fulfill_reactions.push(rx);
        }
    }

    #[inline]
    pub fn push_reject(&mut self, rx: PromiseReaction) {
        if self.first_reject.is_none() {
            self.first_reject = Some(rx);
        } else {
            self.reject_reactions.push(rx);
        }
    }

    #[inline]
    pub fn reset_pending(&mut self) {
        self.state = PromiseState::Pending;
        self.result = JsValue::UNDEFINED;
        self.first_fulfill = None;
        self.first_reject = None;
        self.fulfill_reactions.clear();
        self.reject_reactions.clear();
        self.handled = false;
    }
}

/// Empty bucket sentinel in [`MapData::buckets`] / [`SetData::buckets`].
pub const COLLECTION_BUCKET_EMPTY: u32 = u32::MAX;
/// Deleted-key tombstone sentinel in [`MapData::buckets`] / [`SetData::buckets`].
pub const COLLECTION_BUCKET_TOMBSTONE: u32 = u32::MAX - 1;

/// Insertion-ordered, tombstone-preserving storage for ES6 `Map` so live
/// iterators and `forEach` observe concurrent `delete`/`clear`/`set` mutations
/// per ECMA-262 23.1.5.2.1 without skipping entries, paired with an
/// open-addressed hash index (`buckets`) for O(1) lookup, insert, and delete.
#[derive(Clone, Debug, Default)]
pub struct MapData {
    pub entries: Vec<Option<(JsValue, JsValue)>>,
    pub live_len: usize,
    /// Open-addressed power-of-2 hash table storing indices into `entries`.
    pub buckets: Vec<u32>,
    /// Number of occupied slots in `buckets` (live entries plus tombstones).
    pub bucket_used: usize,
    /// Active `Map.prototype.forEach` frames pinning indices against GC compaction.
    pub iter_depth: u32,
}

/// Mode for per-element handlers in `Promise.{all, allSettled, any}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromiseCombinatorMode {
    All,
    AllSettledFulfill,
    AllSettledReject,
    AnyReject,
}

/// Lifecycle state for ES2025 lazy `%IteratorHelperPrototype%` objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IteratorHelperState {
    SuspendedStart,
    SuspendedYield,
    Executing,
    Completed,
}

/// Operation kind for ES2025 lazy `%IteratorHelperPrototype%` objects.
#[derive(Clone, Debug)]
pub enum IteratorHelperKind {
    Map {
        mapper: JsValue,
        counter: u64,
    },
    Filter {
        predicate: JsValue,
        counter: u64,
    },
    Take {
        remaining: u64,
        infinite: bool,
    },
    Drop {
        remaining: u64,
    },
    FlatMap {
        mapper: JsValue,
        counter: u64,
        inner_iter: JsValue,
        inner_next: JsValue,
    },
}

/// Internal slots for ES2025 `%IteratorHelperPrototype%` objects.
#[derive(Clone, Debug)]
pub struct IteratorHelperData {
    pub underlying_iter: JsValue,
    pub underlying_next: JsValue,
    pub state: IteratorHelperState,
    pub kind: IteratorHelperKind,
}

/// Insertion-ordered, tombstone-preserving storage for ES6 `Set` with an
/// open-addressed hash index (`buckets`) for O(1) lookup, insert, and delete.
#[derive(Clone, Debug, Default)]
pub struct SetData {
    pub entries: Vec<Option<JsValue>>,
    pub live_len: usize,
    /// Open-addressed power-of-2 hash table storing indices into `entries`.
    pub buckets: Vec<u32>,
    /// Number of occupied slots in `buckets` (live entries plus tombstones).
    pub bucket_used: usize,
    /// Active `Set.prototype.forEach` frames pinning indices against GC compaction.
    pub iter_depth: u32,
}

/// Compiled ES2022 `RegExp` internal slots (`[[OriginalSource]]`,
/// `[[OriginalFlags]]`, and handle into `shomado_regexp.wasm`).
///
/// The compiled handle is freed automatically when GC sweeps the object or when
/// [`Heap`] is dropped.
#[derive(Clone, Debug)]
pub struct RegExpData {
    pub handle: i64,
    pub source: String,
    pub flags: u8,
    pub capture_count: u16,
    pub named_groups: Vec<(u16, String)>,
}

/// Internal state of `%RegExpStringIteratorPrototype%` (`RegExp.prototype[@@matchAll]`).
#[derive(Clone, Copy, Debug)]
pub struct RegExpStringIterData {
    pub regexp: GcRef,
    pub string: GcRef,
    pub global: bool,
    pub unicode: bool,
    pub done: bool,
}

/// Internal slots of an ES6 `Proxy` exotic object (ECMA-262 10.5).
#[derive(Clone, Copy, Debug)]
pub struct ProxyData {
    pub target: Option<GcRef>,
    pub handler: Option<GcRef>,
    pub is_callable: bool,
    pub is_constructor: bool,
}

/// Key held weakly in ES6 `WeakMap` / `WeakSet` (ECMA-262 ES2023 `CanBeHeldWeakly`:
/// any Object or non-registered Symbol).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeakKey {
    Object(GcRef),
    Symbol(u32),
}

/// Element type for the 12 ECMAScript TypedArray constructors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedArrayKind {
    Int8,
    Uint8,
    Uint8Clamped,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float16,
    Float32,
    Float64,
    BigInt64,
    BigUint64,
}

impl TypedArrayKind {
    #[inline]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 | Self::BigInt64 | Self::BigUint64 => 8,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float16 => "Float16Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
            Self::BigInt64 => "BigInt64Array",
            Self::BigUint64 => "BigUint64Array",
        }
    }

    #[inline]
    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::BigInt64 | Self::BigUint64)
    }

    #[inline]
    pub const fn intrinsic_index(self) -> usize {
        match self {
            Self::Int8 => 0,
            Self::Uint8 => 1,
            Self::Uint8Clamped => 2,
            Self::Int16 => 3,
            Self::Uint16 => 4,
            Self::Int32 => 5,
            Self::Uint32 => 6,
            Self::Float32 => 7,
            Self::Float64 => 8,
            Self::BigInt64 => 9,
            Self::BigUint64 => 10,
            Self::Float16 => 11,
        }
    }
}

/// Backing byte buffer for ES6/ES2024 `ArrayBuffer` (fixed or resizable).
#[derive(Clone, Debug)]
pub struct ArrayBufferData {
    pub data: Vec<u8>,
    pub max_byte_length: usize,
    pub resizable: bool,
    pub detached: bool,
    /// Owning `WebAssembly.Memory` when this buffer backs a Wasm linear memory.
    /// Keeps the `Memory` wrapper alive while any typed-array/DataView view
    /// references the buffer, and makes the buffer non-detachable by `transfer()`.
    pub wasm_memory: Option<GcRef>,
}

/// Backing byte buffer for ES2017/ES2024 `SharedArrayBuffer`.
#[derive(Clone, Debug)]
pub struct SharedArrayBufferData {
    pub data: Vec<u8>,
    pub max_byte_length: usize,
    pub growable: bool,
}

/// Internal slots of ES6/ES2024 `DataView` (fixed or length-tracking).
#[derive(Clone, Copy, Debug)]
pub struct DataViewData {
    pub buffer: GcRef,
    pub byte_offset: usize,
    pub byte_length: usize,
    pub auto_length: bool,
}

/// Internal slots of an ES6/ES2024 integer-indexed `%TypedArray%` view.
#[derive(Clone, Copy, Debug)]
pub struct TypedArrayData {
    pub buffer: GcRef,
    pub kind: TypedArrayKind,
    pub byte_offset: usize,
    pub length: usize,
    pub auto_length: bool,
}

/// Registration cell inside an ES2021 `FinalizationRegistry`.
#[derive(Clone, Debug)]
pub struct FinalizationCell {
    /// Weak target; set to `None` by GC when the target is reclaimed.
    pub target: Option<WeakKey>,
    /// Strongly held value passed to `cleanup_callback` once `target` is reclaimed.
    pub held_value: JsValue,
    /// Optional weak unregister token.
    pub unregister_token: Option<WeakKey>,
}

/// Internal slots of an ES2021 `FinalizationRegistry`.
#[derive(Clone, Debug)]
pub struct FinalizationRegistryData {
    pub cleanup_callback: JsValue,
    pub cells: Vec<FinalizationCell>,
}

/// Internal kind of an ES2022 class private element (`#field`, `#method`, or `get/set #prop`).
#[derive(Clone, Debug)]
pub enum PrivateKind {
    Field,
    Method(JsValue),
    Accessor {
        get: Option<JsValue>,
        set: Option<JsValue>,
    },
}

/// Internal GC-managed ES2022 `PrivateName` record bound in a class's lexical
/// `PrivateEnvironment`. Distinct class evaluations allocate distinct records
/// with distinct `GcRef` identities.
#[derive(Clone, Debug)]
pub struct PrivateNameData {
    pub brand_id: u32,
    pub is_static: bool,
    pub owner_ctor: Option<GcRef>,
    pub kind: PrivateKind,
}

/// Per-object invisible ES2022 `[[PrivateElements]]` storage allocated lazily
/// only for objects that receive private fields or private method/accessor brands.
#[derive(Clone, Debug, Default)]
pub struct PrivateStorage {
    pub brands: Vec<u32>,
    pub fields: Vec<(GcRef, JsValue)>,
}

/// Owned `#[repr(C)]` `JsValue` buffer with guaranteed `(ptr, len, cap)` layout
/// used by [`JsEnv::slots`] for direct linear-memory closure cell indexing.
#[repr(C)]
pub struct JsSlotVec {
    ptr: *mut JsValue,
    len: usize,
    cap: usize,
}

// SAFETY: `JsSlotVec` owns its heap allocation exclusively, identical to `Vec<JsValue>`.
unsafe impl Send for JsSlotVec {}
unsafe impl Sync for JsSlotVec {}

struct JsSlotVecMutGuard<'a> {
    arr: &'a mut JsSlotVec,
    vec: std::mem::ManuallyDrop<Vec<JsValue>>,
}

impl<'a> Drop for JsSlotVecMutGuard<'a> {
    #[inline]
    fn drop(&mut self) {
        self.arr.ptr = self.vec.as_mut_ptr();
        self.arr.len = self.vec.len();
        self.arr.cap = self.vec.capacity();
    }
}

impl JsSlotVec {
    #[inline]
    pub fn new() -> Self {
        Self::from(Vec::new())
    }

    #[inline]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        // SAFETY: `(self.ptr, self.len, self.cap)` always came from a live `Vec<JsValue>`.
        let vec = unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) };
        self.ptr = std::ptr::NonNull::dangling().as_ptr();
        self.len = 0;
        self.cap = 0;
        let mut guard = JsSlotVecMutGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    pub fn as_slice(&self) -> &[JsValue] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized `JsValue` elements.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [JsValue] {
        // SAFETY: `self.ptr` is exclusively owned and valid for `self.len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn push(&mut self, val: JsValue) {
        self.with_vec_mut(|v| v.push(val));
    }
}

impl Default for JsSlotVec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl From<Vec<JsValue>> for JsSlotVec {
    #[inline]
    fn from(vec: Vec<JsValue>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
            cap: vec.capacity(),
        }
    }
}

impl Clone for JsSlotVec {
    #[inline]
    fn clone(&self) -> Self {
        Self::from(self.as_slice().to_vec())
    }
}

impl std::fmt::Debug for JsSlotVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl Drop for JsSlotVec {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `(self.ptr, self.len, self.cap)` always came from a live `Vec<JsValue>`.
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
        }
    }
}

impl std::ops::Deref for JsSlotVec {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for JsSlotVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a JsSlotVec {
    type Item = &'a JsValue;
    type IntoIter = std::slice::Iter<'a, JsValue>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Dense [`JsArray`] backing representation tags stored at `JsArray::elem_kind`.
pub const ARRAY_ELEM_BOXED: u8 = 0;
pub const ARRAY_ELEM_I32: u8 = 1;
pub const ARRAY_ELEM_F64: u8 = 2;

#[inline]
fn canonical_f64(f: f64) -> f64 {
    if f.is_nan() {
        f64::from_bits(0x7ff8_0000_0000_0000)
    } else {
        f
    }
}

/// Owned `#[repr(C)]` dense JS array backing buffer with guaranteed
/// `(ptr, len, cap, elem_kind)` layout so inline compiled JS-to-WASM element
/// GET/SET, `push`, and `.length` fast paths can index dense `i32` (`4 B`),
/// `f64` (`8 B`), or NaN-boxed `JsValue` (`8 B`) buffers directly.
///
/// Empty arrays start in `ARRAY_ELEM_I32` mode and transition monotonically
/// (`I32 -> F64 -> BOXED`) on non-i32 numeric writes, non-numeric writes, or
/// hole creation, keeping numeric arrays hole-free and zero-cost for GC tracing.
#[repr(C)]
pub struct JsArray {
    ptr: *mut u8,
    len: usize,
    cap: usize,
    elem_kind: u8,
}

// SAFETY: `JsArray` owns its heap allocation exclusively, identical to `Vec<T>`.
unsafe impl Send for JsArray {}
unsafe impl Sync for JsArray {}

struct TypedVecGuard<'a, T> {
    arr: &'a mut JsArray,
    vec: std::mem::ManuallyDrop<Vec<T>>,
}

impl<'a, T> Drop for TypedVecGuard<'a, T> {
    #[inline]
    fn drop(&mut self) {
        self.arr.ptr = self.vec.as_mut_ptr().cast::<u8>();
        self.arr.len = self.vec.len();
        self.arr.cap = self.vec.capacity();
    }
}

impl JsArray {
    #[inline]
    pub fn new() -> Self {
        Self::from_i32_vec(Vec::new())
    }

    #[inline]
    pub fn from_i32_vec(vec: Vec<i32>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_I32,
        }
    }

    #[inline]
    pub fn from_f64_vec(vec: Vec<f64>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_F64,
        }
    }

    #[inline]
    pub fn from_boxed_vec(vec: Vec<JsValue>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr().cast::<u8>(),
            len: vec.len(),
            cap: vec.capacity(),
            elem_kind: ARRAY_ELEM_BOXED,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn elem_kind(&self) -> u8 {
        self.elem_kind
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        let elem_size = if self.elem_kind == ARRAY_ELEM_I32 {
            4
        } else {
            8
        };
        self.cap.saturating_mul(elem_size)
    }

    #[inline]
    fn with_i32_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<i32>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_I32);
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    fn with_f64_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<f64>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_F64);
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<f64>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<f64>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    #[inline]
    fn with_boxed_raw_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_BOXED);
        let vec = unsafe { Vec::from_raw_parts(self.ptr.cast::<JsValue>(), self.len, self.cap) };
        self.ptr = std::ptr::NonNull::<JsValue>::dangling()
            .as_ptr()
            .cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut guard = TypedVecGuard {
            arr: self,
            vec: std::mem::ManuallyDrop::new(vec),
        };
        f(&mut guard.vec)
    }

    /// Transitions `ARRAY_ELEM_I32` -> `ARRAY_ELEM_F64` in place (unwind-safe).
    #[cold]
    fn transition_i32_to_f64(&mut self) {
        debug_assert_eq!(self.elem_kind, ARRAY_ELEM_I32);
        let old = unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
        // Clear fields immediately so `JsArray::drop` cannot double-free `old` if
        // `Vec::with_capacity` unwinds (keep properly aligned dangling ptr for `i32`).
        self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
        self.len = 0;
        self.cap = 0;
        let mut out = Vec::with_capacity(old.capacity().max(old.len()));
        for x in old {
            out.push(f64::from(x));
        }
        let mut out = std::mem::ManuallyDrop::new(out);
        self.ptr = out.as_mut_ptr().cast::<u8>();
        self.len = out.len();
        self.cap = out.capacity();
        self.elem_kind = ARRAY_ELEM_F64;
    }

    /// Transitions `ARRAY_ELEM_I32` or `ARRAY_ELEM_F64` -> `ARRAY_ELEM_BOXED`
    /// in place (unwind-safe).
    #[cold]
    pub fn ensure_boxed_mode(&mut self) {
        match self.elem_kind {
            ARRAY_ELEM_BOXED => {}
            ARRAY_ELEM_I32 => {
                let old =
                    unsafe { Vec::from_raw_parts(self.ptr.cast::<i32>(), self.len, self.cap) };
                self.ptr = std::ptr::NonNull::<i32>::dangling().as_ptr().cast::<u8>();
                self.len = 0;
                self.cap = 0;
                let mut out = Vec::with_capacity(old.capacity().max(old.len()));
                for x in old {
                    out.push(JsValue::from_i32(x));
                }
                let mut out = std::mem::ManuallyDrop::new(out);
                self.ptr = out.as_mut_ptr().cast::<u8>();
                self.len = out.len();
                self.cap = out.capacity();
                self.elem_kind = ARRAY_ELEM_BOXED;
            }
            ARRAY_ELEM_F64 => {
                let old =
                    unsafe { Vec::from_raw_parts(self.ptr.cast::<f64>(), self.len, self.cap) };
                self.ptr = std::ptr::NonNull::<f64>::dangling().as_ptr().cast::<u8>();
                self.len = 0;
                self.cap = 0;
                let mut out = Vec::with_capacity(old.capacity().max(old.len()));
                for x in old {
                    out.push(JsValue::from_number(x));
                }
                let mut out = std::mem::ManuallyDrop::new(out);
                self.ptr = out.as_mut_ptr().cast::<u8>();
                self.len = out.len();
                self.cap = out.capacity();
                self.elem_kind = ARRAY_ELEM_BOXED;
            }
            _ => unreachable!(),
        }
    }

    /// Returns `Some(&[JsValue])` iff this array is in boxed mode (`None` for
    /// unboxed `i32`/`f64` arrays, allowing O(1) GC trace skipping).
    #[inline]
    pub fn as_boxed_slice(&self) -> Option<&[JsValue]> {
        if self.elem_kind == ARRAY_ELEM_BOXED {
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<JsValue>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        if self.elem_kind == ARRAY_ELEM_I32 {
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<i32>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        if self.elem_kind == ARRAY_ELEM_F64 {
            Some(unsafe { std::slice::from_raw_parts(self.ptr.cast::<f64>(), self.len) })
        } else {
            None
        }
    }

    #[inline]
    pub fn ensure_boxed_slice_mut(&mut self) -> &mut [JsValue] {
        self.ensure_boxed_mode();
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<JsValue>(), self.len) }
    }

    #[inline]
    pub fn with_vec_mut<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        self.ensure_boxed_mode();
        self.with_boxed_raw_mut(f)
    }

    #[inline]
    pub fn get_val(&self, idx: usize) -> Option<JsValue> {
        if idx >= self.len {
            return None;
        }
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                let v = unsafe { *self.ptr.cast::<i32>().add(idx) };
                Some(JsValue::from_i32(v))
            }
            ARRAY_ELEM_F64 => {
                let v = unsafe { *self.ptr.cast::<f64>().add(idx) };
                Some(JsValue::from_bits(v.to_bits()))
            }
            ARRAY_ELEM_BOXED => Some(unsafe { *self.ptr.cast::<JsValue>().add(idx) }),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn set_val(&mut self, idx: usize, val: JsValue) {
        assert!(idx < self.len, "JsArray index out of bounds");
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = val.as_i32_exact() {
                    unsafe { self.ptr.cast::<i32>().add(idx).write(n) };
                } else if let Some(f) = val.as_number() {
                    self.transition_i32_to_f64();
                    unsafe { self.ptr.cast::<f64>().add(idx).write(canonical_f64(f)) };
                } else {
                    self.ensure_boxed_mode();
                    unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = val.as_number() {
                    unsafe { self.ptr.cast::<f64>().add(idx).write(canonical_f64(f)) };
                } else {
                    self.ensure_boxed_mode();
                    unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
                }
            }
            ARRAY_ELEM_BOXED => {
                unsafe { self.ptr.cast::<JsValue>().add(idx).write(val) };
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn push(&mut self, val: JsValue) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = val.as_i32_exact() {
                    if self.len < self.cap {
                        unsafe { self.ptr.cast::<i32>().add(self.len).write(n) };
                        self.len += 1;
                    } else {
                        self.with_i32_vec_mut(|v| v.push(n));
                    }
                } else if let Some(f) = val.as_number() {
                    self.transition_i32_to_f64();
                    self.with_f64_vec_mut(|v| v.push(canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = val.as_number() {
                    let cf = canonical_f64(f);
                    if self.len < self.cap {
                        unsafe { self.ptr.cast::<f64>().add(self.len).write(cf) };
                        self.len += 1;
                    } else {
                        self.with_f64_vec_mut(|v| v.push(cf));
                    }
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            ARRAY_ELEM_BOXED => {
                if self.len < self.cap {
                    unsafe { self.ptr.cast::<JsValue>().add(self.len).write(val) };
                    self.len += 1;
                } else {
                    self.with_boxed_raw_mut(|v| v.push(val));
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<JsValue> {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(Vec::pop).map(JsValue::from_i32),
            ARRAY_ELEM_F64 => self
                .with_f64_vec_mut(Vec::pop)
                .map(|f| JsValue::from_bits(f.to_bits())),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(Vec::pop),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, fill: JsValue) {
        if new_len <= self.len {
            self.truncate(new_len);
            return;
        }
        match self.elem_kind {
            ARRAY_ELEM_I32 => {
                if let Some(n) = fill.as_i32_exact() {
                    self.with_i32_vec_mut(|v| v.resize(new_len, n));
                } else if let Some(f) = fill.as_number() {
                    self.transition_i32_to_f64();
                    self.with_f64_vec_mut(|v| v.resize(new_len, canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
                }
            }
            ARRAY_ELEM_F64 => {
                if let Some(f) = fill.as_number() {
                    self.with_f64_vec_mut(|v| v.resize(new_len, canonical_f64(f)));
                } else {
                    self.ensure_boxed_mode();
                    self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
                }
            }
            ARRAY_ELEM_BOXED => {
                self.with_boxed_raw_mut(|v| v.resize(new_len, fill));
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.truncate(new_len)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.truncate(new_len)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.truncate(new_len)),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(Vec::clear),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(Vec::clear),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(Vec::clear),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn reverse(&mut self) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<i32>(), self.len).reverse();
            },
            ARRAY_ELEM_F64 => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<f64>(), self.len).reverse();
            },
            ARRAY_ELEM_BOXED => unsafe {
                std::slice::from_raw_parts_mut(self.ptr.cast::<JsValue>(), self.len).reverse();
            },
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.reserve(additional)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.reserve(additional)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.reserve(additional)),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn try_reserve(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self.with_i32_vec_mut(|v| v.try_reserve(additional)),
            ARRAY_ELEM_F64 => self.with_f64_vec_mut(|v| v.try_reserve(additional)),
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.try_reserve(additional)),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, other: &[JsValue]) {
        for &v in other {
            self.push(v);
        }
    }

    #[inline]
    pub fn insert(&mut self, index: usize, val: JsValue) {
        self.with_vec_mut(|v| v.insert(index, val));
    }

    #[inline]
    pub fn remove(&mut self, index: usize) -> JsValue {
        match self.elem_kind {
            ARRAY_ELEM_I32 => JsValue::from_i32(self.with_i32_vec_mut(|v| v.remove(index))),
            ARRAY_ELEM_F64 => {
                let f = self.with_f64_vec_mut(|v| v.remove(index));
                JsValue::from_bits(f.to_bits())
            }
            ARRAY_ELEM_BOXED => self.with_boxed_raw_mut(|v| v.remove(index)),
            _ => unreachable!(),
        }
    }

    pub fn to_boxed_vec(&self) -> Vec<JsValue> {
        match self.elem_kind {
            ARRAY_ELEM_I32 => self
                .as_i32_slice()
                .unwrap()
                .iter()
                .map(|&x| JsValue::from_i32(x))
                .collect(),
            ARRAY_ELEM_F64 => self
                .as_f64_slice()
                .unwrap()
                .iter()
                .map(|&x| JsValue::from_bits(x.to_bits()))
                .collect(),
            ARRAY_ELEM_BOXED => self.as_boxed_slice().unwrap().to_vec(),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn with_capacity_i32(cap: usize) -> Self {
        Self::from_i32_vec(Vec::with_capacity(cap))
    }

    #[inline]
    pub fn from_dense_slice(slice: &[JsValue]) -> Self {
        if slice.is_empty() {
            return Self::new();
        }
        let mut all_i32 = true;
        let mut all_num = true;
        for &v in slice {
            if v.as_i32_exact().is_none() {
                all_i32 = false;
                if v.as_number().is_none() {
                    all_num = false;
                    break;
                }
            }
        }
        if all_i32 {
            let mut out = Vec::with_capacity(slice.len());
            for &v in slice {
                out.push(v.as_i32_exact().unwrap());
            }
            Self::from_i32_vec(out)
        } else if all_num {
            let mut out = Vec::with_capacity(slice.len());
            for &v in slice {
                out.push(canonical_f64(v.as_number().unwrap()));
            }
            Self::from_f64_vec(out)
        } else {
            Self::from_boxed_vec(slice.to_vec())
        }
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<JsValue> {
        self.to_boxed_vec()
    }

    #[inline]
    pub fn iter_vals(&self) -> JsArrayIter<'_> {
        JsArrayIter {
            arr: self,
            idx: 0,
            end: self.len,
        }
    }
}

pub struct JsArrayIter<'a> {
    arr: &'a JsArray,
    idx: usize,
    end: usize,
}

impl Iterator for JsArrayIter<'_> {
    type Item = JsValue;

    #[inline]
    fn next(&mut self) -> Option<JsValue> {
        if self.idx >= self.end {
            return None;
        }
        let v = self.arr.get_val(self.idx);
        self.idx += 1;
        v
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for JsArrayIter<'_> {}

impl Default for JsArray {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl From<Vec<JsValue>> for JsArray {
    #[inline]
    fn from(vec: Vec<JsValue>) -> Self {
        if vec.is_empty() {
            Self::new()
        } else {
            Self::from_boxed_vec(vec)
        }
    }
}

impl Clone for JsArray {
    #[inline]
    fn clone(&self) -> Self {
        match self.elem_kind {
            ARRAY_ELEM_I32 => Self::from_i32_vec(self.as_i32_slice().unwrap().to_vec()),
            ARRAY_ELEM_F64 => Self::from_f64_vec(self.as_f64_slice().unwrap().to_vec()),
            ARRAY_ELEM_BOXED => Self::from_boxed_vec(self.as_boxed_slice().unwrap().to_vec()),
            _ => unreachable!(),
        }
    }
}

impl std::fmt::Debug for JsArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.to_boxed_vec().fmt(f)
    }
}

impl Drop for JsArray {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            match self.elem_kind {
                ARRAY_ELEM_I32 => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<i32>(),
                        self.len,
                        self.cap,
                    ));
                }
                ARRAY_ELEM_F64 => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<f64>(),
                        self.len,
                        self.cap,
                    ));
                }
                ARRAY_ELEM_BOXED => {
                    drop(Vec::from_raw_parts(
                        self.ptr.cast::<JsValue>(),
                        self.len,
                        self.cap,
                    ));
                }
                _ => unreachable!(),
            }
        }
    }
}

/// Specialized internal representation attached to a [`JsObject`].
///
/// Cold payloads are boxed so `ObjectKind` stays compact (<= 40 bytes), keeping
/// ordinary objects, arrays, and functions dense in [`Heap`]'s object arena.
/// `#[repr(C, u8)]` guarantees tag byte `0` for `Ordinary` and `1` for `Array`
/// at offset 0, with the `JsArray` payload at offset `align_of::<ObjectKind>()`,
/// enabling inline WASM property IC and dense array fast paths.
#[repr(C, u8)]
#[derive(Clone, Debug)]
pub enum ObjectKind {
    Ordinary = 0,
    Array(JsArray) = 1,
    Function(JsFunction) = 2,
    Map(Box<MapData>) = 3,
    Set(Box<SetData>) = 4,
    Promise(Box<PromiseData>) = 5,
    Error {
        name: SymId,
    },
    BoxedPrimitive(JsValue),
    WeakMap(Box<FxHashMap<WeakKey, JsValue>>),
    WeakSet(Box<FxHashSet<WeakKey>>),
    WeakRef(Option<WeakKey>),
    FinalizationRegistry(Box<FinalizationRegistryData>),
    BuiltinIterator(BuiltinIterator),
    /// ES2025 `Iterator.from` wrapper (`%WrapForValidIteratorPrototype%`).
    WrapForValidIterator {
        iter: JsValue,
        next: JsValue,
    },
    /// ES2025 lazy iterator helper (`%IteratorHelperPrototype%`).
    IteratorHelper(Box<IteratorHelperData>),
    RegExp(Box<RegExpData>),
    RegExpStringIterator(RegExpStringIterData),
    Generator(Box<GeneratorData>),
    AsyncFrame(Box<AsyncFrameData>),
    AsyncGenerator(Box<AsyncGeneratorData>),
    AsyncFromSyncIterator(AsyncFromSyncIterData),
    Proxy(Box<ProxyData>),
    Date(f64),
    ArrayBuffer(Box<ArrayBufferData>),
    SharedArrayBuffer(Box<SharedArrayBufferData>),
    DataView(Box<DataViewData>),
    TypedArray(Box<TypedArrayData>),
    /// Isolated `ShadowRealm` handle indexing `Runtime::shadow_realms`.
    ShadowRealm(u32),
    WasmModule(Box<crate::wasm_api::WasmModuleData>),
    /// Keeps the backing `WebAssembly.Module` and JS import callbacks alive for
    /// as long as the instance or its exported functions live.
    WasmInstance(Box<crate::wasm_api::WasmInstanceData>),
    WasmMemory(Box<crate::wasm_api::WasmMemoryData>),
    WasmTable(Box<crate::wasm_api::WasmTableData>),
    WasmGlobal(Box<crate::wasm_api::WasmGlobalData>),
    /// Shared single-use boolean guard cell (e.g. Promise resolving functions).
    BoolCell(bool),
    /// Shared remaining counter for `Promise.all`.
    PromiseAllCounter(usize),
    /// Internal ES2022 class `PrivateName` lexical binding (never exposed to JS).
    PrivateName(Box<PrivateNameData>),
    /// ECMA-402 `Intl` internationalization objects.
    Intl(Box<crate::intl::IntlObject>),
    /// ES2026 `Temporal` date/time/duration objects.
    Temporal(Box<crate::temporal::TemporalObject>),
    /// Function `arguments` exotic object (`[[ParameterMap]]` / `"[object Arguments]"`).
    Arguments,
    /// Opaque host extension object with dynamic class hooks and GC tracing/finalization.
    HostObject(crate::ext::HostObjectData),
}

const _: () = {
    assert!(std::mem::size_of::<ObjectKind>() <= 40);
};

/// Compile-time `wasm32` layout constants shared with compiled JS-to-WASM
/// inline polymorphic property IC, dense array, `Math`, `JsEnv`, `String`, and
/// `call_indirect` fast paths (verified below by `const assert!`).
pub const RT_OFF_IC_TABLE_PTR: u32 = 12;
pub const RT_OFF_FAST_MATH_VALID: u32 = 16;
pub const RT_OFF_CALL_DEPTH: u32 = 20;
pub const RT_OFF_FAST_CALL_DISABLED: u32 = 24;
pub const RT_OFF_GLOBAL_OBJ: u32 = 28;
pub const RT_OFF_PROTO_EPOCH: u32 = 32;
/// Holds `intrinsics.array_proto.0` while `Array.prototype` & `Object.prototype`
/// remain unmutated, else `FAST_BUILTIN_INVALID` (`u32::MAX - 1`, never matches
/// any `GcRef` or `null` `u32::MAX`).
pub const RT_OFF_FAST_ARRAY_PROTO: u32 = 36;
pub const FAST_BUILTIN_INVALID: u32 = u32::MAX - 1;
/// Non-zero while `String.prototype` & `Object.prototype` remain unmutated.
pub const RT_OFF_FAST_STRING_VALID: u32 = 40;
/// Holds `intrinsics.map_proto.0` while `Map.prototype` & `Object.prototype`
/// remain unmutated, else `FAST_BUILTIN_INVALID`.
pub const RT_OFF_FAST_MAP_PROTO: u32 = 44;
/// Holds `intrinsics.set_proto.0` while `Set.prototype` & `Object.prototype`
/// remain unmutated, else `FAST_BUILTIN_INVALID`.
pub const RT_OFF_FAST_SET_PROTO: u32 = 48;
/// Direct-indexed cell for top-level script lexical bindings (`let`/`const`/`class`).
///
/// `#[repr(C)]` 16-byte layout (`val` at +0, `flags` at +8) allows compiled JS
/// functions to read and write global lexical bindings via direct linear-memory
/// loads/stores instead of calling `js_rt_global_get`/`js_rt_global_set`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlobalLexCell {
    pub val: JsValue,
    /// `0` = undeclared, `1` = declared mutable `let`, `2` = declared `const`.
    pub flags: u64,
}

pub const GLOBAL_LEX_UNDECLARED: u64 = 0;
pub const GLOBAL_LEX_LET: u64 = 1;
pub const GLOBAL_LEX_CONST: u64 = 2;
pub const GLOBAL_LEX_CELL_STRIDE: u32 = 16;
pub const GLOBAL_LEX_OFF_VAL: u32 = 0;
pub const GLOBAL_LEX_OFF_FLAGS: u32 = 8;

/// Holds `intrinsics.promise_proto.0` while `Promise`, `Promise.prototype`,
/// and `Object.prototype` remain unmutated, else `FAST_BUILTIN_INVALID`.
pub const RT_OFF_FAST_PROMISE_PROTO: u32 = 52;
/// Raw `wasm32` pointer to `Runtime::global_lex_cells.as_ptr()` (`0` while
/// inside `vm.runInContext` so compiled fast paths fall back cleanly).
pub const RT_OFF_GLOBAL_LEX_PTR: u32 = 56;
/// Number of active cells in `Runtime::global_lex_cells` (`0` while inside
/// `vm.runInContext`).
pub const RT_OFF_GLOBAL_LEX_LEN: u32 = 60;
pub const RT_OFF_OBJECTS_PTR: u32 = 64;
pub const RT_OFF_ENVS_PTR: u32 = 96;
pub const RT_OFF_STRINGS_PTR: u32 = 128;
pub const OBJ_SLOT_SHIFT: u32 = 7; // 128-byte ObjectArenaSlot stride
pub const OBJ_OFF_SHAPE: u32 = 0;
pub const OBJ_OFF_IS_PROTO: u32 = 4;
/// Packed 4-byte flags `(is_proto, extensible, sealed_elements, frozen_elements)`
/// at offset 4: equals `0x0000_0100` on little-endian iff writable non-proto extensible.
pub const OBJ_OFF_FLAGS_U32: u32 = 4;
pub const OBJ_FLAGS_WRITABLE_ARRAY: u32 = 0x0000_0100;
pub const OBJ_OFF_FROZEN_ELEMENTS: u32 = 7;
pub const OBJ_OFF_SLOTS_HEAP_PTR: u32 = 8;
pub const OBJ_OFF_SLOTS_INLINE: u32 = 16;
pub const OBJ_OFF_KIND_TAG: u32 = 64;
pub const OBJ_KIND_ARRAY: u32 = 1;
pub const OBJ_KIND_FUNCTION: u32 = 2;
pub const OBJ_KIND_MAP: u32 = 3;
pub const OBJ_KIND_SET: u32 = 4;
pub const OBJ_KIND_PROMISE: u32 = 5;
/// Maximum `ObjectKind` discriminant eligible for prototype-chain property IC
/// (`Ordinary=0, Array=1, Function=2, Map=3, Set=4, Promise=5`).
pub const OBJ_KIND_MAX_PROTO_CACHEABLE: u32 = 5;
pub const OBJ_OFF_ARRAY_PTR: u32 = 72;
pub const OBJ_OFF_ARRAY_LEN: u32 = 76;
pub const OBJ_OFF_ARRAY_CAP: u32 = 80;
pub const OBJ_OFF_ARRAY_ELEM_KIND: u32 = 84;
pub const OBJ_OFF_FUNC_TAG: u32 = 72;
pub const FUNC_TAG_COMPILED: u32 = 0;
pub const OBJ_OFF_FN_SCRIPT_ID: u32 = 80;
pub const OBJ_OFF_FN_TABLE_SLOT: u32 = 84;
pub const OBJ_OFF_FN_ENV_RAW: u32 = 88;
pub const OBJ_OFF_FN_FAST_TABLE_SLOT: u32 = 92;
pub const OBJ_OFF_FN_FAST_ARITY: u32 = 98;
pub const OBJ_OFF_FN_FLAGS: u32 = 99;
pub const OBJ_OFF_PROTO_RAW: u32 = 104;
pub const ENV_SLOT_SHIFT: u32 = 6; // 64-byte EnvArenaSlot stride
pub const ENV_OFF_SLOTS_PTR: u32 = 0;
pub const STR_SLOT_SHIFT: u32 = 5; // 32-byte StringArenaSlot stride
pub const STR_OFF_PTR: u32 = 0;
pub const STR_OFF_LEN: u32 = 4;
pub const STR_OFF_IS_UTF16: u32 = 8;
pub const FAST_IC_STRIDE: u32 = 72;
pub const FAST_IC_ENTRY_STRIDE: u32 = 16;
pub const FAST_IC_ENTRIES_BYTES: u32 = 64;
pub const FAST_IC_OFF_SHAPE: u32 = 0;
pub const FAST_IC_OFF_PROTO_REF: u32 = 4;
pub const FAST_IC_OFF_HOLDER_REF: u32 = 8;
pub const FAST_IC_OFF_SLOT_KIND: u32 = 12;
pub const FAST_IC_OFF_PROTO_EPOCH: u32 = 64;
/// High bit set on `FastIcEntry::shape` for prototype-chain entries so Entry 0
/// own-data checks (`obj.shape == entry0.shape`) never match proto entries
/// without loading `slot_kind` first.
pub const FAST_IC_SHAPE_PROTO_BIT: u32 = 0x8000_0000;
pub const FAST_IC_KIND_OWN_DATA: u32 = 0;
pub const FAST_IC_KIND_PROTO_DATA: u32 = 1;
pub const FAST_IC_KIND_PROTO_GETTER: u32 = 2;

/// Maximum own property slots stored inline inside [`JsObject`] without a
/// separate heap allocation. Covers small object literals (`{ a, b, c }`,
/// `{ value, done }`), closures (`{ length, name, prototype }`), and errors.
pub const INLINE_PROP_SLOTS: usize = 4;

/// Compact `#[repr(C)]` small-object property slot storage: up to
/// [`INLINE_PROP_SLOTS`] values live inline inside `JsObject` (`heap_ptr == 0`),
/// spilling to a heap `Vec` (`heap_ptr == heap.as_ptr() as u32`) at >4 slots.
/// Compiled JS-to-WASM monomorphic ICs select between `heap_ptr` and
/// `obj_ptr + OBJ_OFF_SLOTS_INLINE` with a single `select` (`cmov`) instruction.
#[repr(C)]
#[derive(Debug)]
pub struct PropSlots {
    pub heap_ptr: u32,
    pub len: u32,
    pub inline: [JsValue; INLINE_PROP_SLOTS],
    heap: Vec<JsValue>,
}

impl Clone for PropSlots {
    fn clone(&self) -> Self {
        if self.heap.is_empty() {
            Self {
                heap_ptr: 0,
                len: self.len,
                inline: self.inline,
                heap: Vec::new(),
            }
        } else {
            let heap = self.heap.clone();
            let heap_ptr = if heap.is_empty() {
                0
            } else {
                heap.as_ptr() as usize as u32
            };
            Self {
                heap_ptr,
                len: heap.len() as u32,
                inline: [JsValue::EMPTY; INLINE_PROP_SLOTS],
                heap,
            }
        }
    }
}

impl PropSlots {
    #[inline]
    pub const fn new() -> Self {
        Self {
            heap_ptr: 0,
            len: 0,
            inline: [JsValue::EMPTY; INLINE_PROP_SLOTS],
            heap: Vec::new(),
        }
    }

    #[inline]
    pub const fn from_inline1(v0: JsValue) -> Self {
        Self {
            heap_ptr: 0,
            len: 1,
            inline: [v0, JsValue::EMPTY, JsValue::EMPTY, JsValue::EMPTY],
            heap: Vec::new(),
        }
    }

    #[inline]
    pub const fn from_inline2(v0: JsValue, v1: JsValue) -> Self {
        Self {
            heap_ptr: 0,
            len: 2,
            inline: [v0, v1, JsValue::EMPTY, JsValue::EMPTY],
            heap: Vec::new(),
        }
    }

    #[inline]
    pub const fn from_inline3(v0: JsValue, v1: JsValue, v2: JsValue) -> Self {
        Self {
            heap_ptr: 0,
            len: 3,
            inline: [v0, v1, v2, JsValue::EMPTY],
            heap: Vec::new(),
        }
    }

    #[inline]
    pub const fn from_inline_array(len: u32, data: [JsValue; INLINE_PROP_SLOTS]) -> Self {
        Self {
            heap_ptr: 0,
            len,
            inline: data,
            heap: Vec::new(),
        }
    }

    #[inline]
    pub fn from_vec(heap: Vec<JsValue>) -> Self {
        if heap.len() <= INLINE_PROP_SLOTS {
            let mut inline = [JsValue::EMPTY; INLINE_PROP_SLOTS];
            inline[..heap.len()].copy_from_slice(&heap);
            Self {
                heap_ptr: 0,
                len: heap.len() as u32,
                inline,
                heap: Vec::new(),
            }
        } else {
            let heap_ptr = heap.as_ptr() as usize as u32;
            let len = heap.len() as u32;
            Self {
                heap_ptr,
                len,
                inline: [JsValue::EMPTY; INLINE_PROP_SLOTS],
                heap,
            }
        }
    }

    #[inline]
    pub fn is_inline(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub fn push(&mut self, val: JsValue) {
        if self.heap.is_empty() {
            let n = self.len as usize;
            if n < INLINE_PROP_SLOTS {
                self.inline[n] = val;
                self.len = (n + 1) as u32;
                return;
            }
            let mut v = Vec::with_capacity(INLINE_PROP_SLOTS * 2);
            v.extend_from_slice(&self.inline[..INLINE_PROP_SLOTS]);
            v.push(val);
            self.heap_ptr = v.as_ptr() as usize as u32;
            self.len = v.len() as u32;
            self.heap = v;
        } else {
            self.heap.push(val);
            self.heap_ptr = self.heap.as_ptr() as usize as u32;
            self.len = self.heap.len() as u32;
        }
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, fill: JsValue) {
        if self.heap.is_empty() {
            let cur = self.len as usize;
            if new_len <= INLINE_PROP_SLOTS {
                if new_len > cur {
                    self.inline[cur..new_len].fill(fill);
                }
                self.len = new_len as u32;
                return;
            }
            let mut v = Vec::with_capacity(new_len);
            v.extend_from_slice(&self.inline[..cur]);
            v.resize(new_len, fill);
            self.heap_ptr = v.as_ptr() as usize as u32;
            self.len = v.len() as u32;
            self.heap = v;
        } else if new_len == 0 {
            self.heap.clear();
            self.heap_ptr = 0;
            self.len = 0;
        } else {
            self.heap.resize(new_len, fill);
            self.heap_ptr = self.heap.as_ptr() as usize as u32;
            self.len = self.heap.len() as u32;
        }
    }
}

impl Default for PropSlots {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for PropSlots {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        if self.heap.is_empty() {
            &self.inline[..self.len as usize]
        } else {
            self.heap.as_slice()
        }
    }
}

impl std::ops::DerefMut for PropSlots {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        if self.heap.is_empty() {
            &mut self.inline[..self.len as usize]
        } else {
            self.heap.as_mut_slice()
        }
    }
}

impl<'a> IntoIterator for &'a PropSlots {
    type Item = &'a JsValue;
    type IntoIter = std::slice::Iter<'a, JsValue>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// GC-managed ECMAScript object with hidden-class shape (or O(1) dictionary
/// mode via `dict`), prototype link, compact 8-byte property slots (`JsValue`,
/// with `JsValue::EMPTY` for deleted properties and `TAG_ACCESSOR` pointing to
/// a GC-boxed accessor pair), extensibility flag, and optional specialized payload.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct JsObject {
    pub shape: ShapeId,
    /// True once this object has been installed as the prototype of any other object;
    /// mutations to such objects bump `Runtime::proto_epoch` to invalidate prototype ICs.
    pub is_proto: bool,
    pub extensible: bool,
    pub sealed_elements: bool,
    pub frozen_elements: bool,
    pub slots: PropSlots,
    pub kind: ObjectKind,
    /// Direct prototype object handle (`u32::MAX` for `null` prototype), stored
    /// as a raw `u32` so inline prototype-chain property ICs can verify it in
    /// one `i32.load`.
    pub proto_raw: u32,
    pub dict: Option<Box<DictProps>>,
    pub private_slots: Option<Box<PrivateStorage>>,
    /// True once any canonical array-index property has been defined on this object.
    pub has_index_props: bool,
    pub(crate) gc_live: bool,
    pub(crate) gc_marked: bool,
}

#[cfg(target_arch = "wasm32")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(offset_of!(JsObject, shape) == OBJ_OFF_SHAPE as usize);
    assert!(offset_of!(JsObject, is_proto) == OBJ_OFF_IS_PROTO as usize);
    assert!(offset_of!(JsObject, frozen_elements) == OBJ_OFF_FROZEN_ELEMENTS as usize);
    assert!(
        offset_of!(JsObject, slots) + offset_of!(PropSlots, heap_ptr)
            == OBJ_OFF_SLOTS_HEAP_PTR as usize
    );
    assert!(
        offset_of!(JsObject, slots) + offset_of!(PropSlots, inline)
            == OBJ_OFF_SLOTS_INLINE as usize
    );
    assert!(offset_of!(JsObject, kind) == OBJ_OFF_KIND_TAG as usize);
    // For `#[repr(C, u8)]`, the payload union starts at `align_of::<ObjectKind>()`.
    assert!(align_of::<ObjectKind>() == 8);
    assert!(offset_of!(JsObject, kind) + align_of::<ObjectKind>() == OBJ_OFF_ARRAY_PTR as usize);
    assert!(offset_of!(JsArray, ptr) == 0);
    assert!(offset_of!(JsArray, len) == 4);
    assert!(offset_of!(JsArray, cap) == 8);
    assert!(offset_of!(JsArray, elem_kind) == 12);
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, len)
            == OBJ_OFF_ARRAY_LEN as usize
    );
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, cap)
            == OBJ_OFF_ARRAY_CAP as usize
    );
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, elem_kind)
            == OBJ_OFF_ARRAY_ELEM_KIND as usize
    );
    assert!(offset_of!(JsObject, is_proto) == OBJ_OFF_FLAGS_U32 as usize);
    assert!(offset_of!(JsObject, extensible) == OBJ_OFF_FLAGS_U32 as usize + 1);
    assert!(offset_of!(JsObject, sealed_elements) == OBJ_OFF_FLAGS_U32 as usize + 2);
    assert!(offset_of!(JsObject, frozen_elements) == OBJ_OFF_FLAGS_U32 as usize + 3);
    assert!(align_of::<JsFunction>() == 8);
    assert!(offset_of!(JsObject, kind) + align_of::<ObjectKind>() == OBJ_OFF_FUNC_TAG as usize);
    let fn_base = offset_of!(JsObject, kind) + align_of::<ObjectKind>() + align_of::<JsFunction>();
    assert!(fn_base + offset_of!(CompiledFnData, script_id) == OBJ_OFF_FN_SCRIPT_ID as usize);
    assert!(fn_base + offset_of!(CompiledFnData, table_slot) == OBJ_OFF_FN_TABLE_SLOT as usize);
    assert!(fn_base + offset_of!(CompiledFnData, env_raw) == OBJ_OFF_FN_ENV_RAW as usize);
    assert!(
        fn_base + offset_of!(CompiledFnData, fast_table_slot)
            == OBJ_OFF_FN_FAST_TABLE_SLOT as usize
    );
    assert!(fn_base + offset_of!(CompiledFnData, fast_arity) == OBJ_OFF_FN_FAST_ARITY as usize);
    assert!(fn_base + offset_of!(CompiledFnData, flags) == OBJ_OFF_FN_FLAGS as usize);
    assert!(offset_of!(JsObject, proto_raw) == OBJ_OFF_PROTO_RAW as usize);
    assert!(size_of::<JsObject>() <= (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<ObjectArenaSlot>() == (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<JsEnv>() <= (1usize << ENV_SLOT_SHIFT));
    assert!(size_of::<EnvArenaSlot>() == (1usize << ENV_SLOT_SHIFT));
    assert!(offset_of!(JsEnv, slots) + offset_of!(JsSlotVec, ptr) == ENV_OFF_SLOTS_PTR as usize);
    assert!(offset_of!(Heap, objects) == 0);
    assert!(offset_of!(ObjectArena, fast_ptr) == 0);
    assert!(offset_of!(Heap, envs) == (RT_OFF_ENVS_PTR - RT_OFF_OBJECTS_PTR) as usize);
    assert!(offset_of!(EnvArena, fast_ptr) == 0);
    assert!(offset_of!(Heap, strings) == (RT_OFF_STRINGS_PTR - RT_OFF_OBJECTS_PTR) as usize);
    assert!(offset_of!(StringArena, fast_ptr) == 0);
    assert!(size_of::<StringArenaSlot>() == (1usize << STR_SLOT_SHIFT));
    assert!(offset_of!(StringArenaSlot, data_ptr) == STR_OFF_PTR as usize);
    assert!(offset_of!(StringArenaSlot, len) == STR_OFF_LEN as usize);
    assert!(offset_of!(StringArenaSlot, is_utf16) == STR_OFF_IS_UTF16 as usize);
};

impl JsObject {
    #[inline]
    pub fn proto(&self) -> Option<GcRef> {
        if self.proto_raw == u32::MAX {
            None
        } else {
            Some(GcRef(self.proto_raw))
        }
    }

    #[inline]
    pub fn set_proto_raw(&mut self, proto: Option<GcRef>) {
        self.proto_raw = proto.map_or(u32::MAX, |p| p.0);
    }

    pub fn new_ordinary(proto: Option<GcRef>) -> Self {
        Self {
            shape: ShapeTable::EMPTY,
            is_proto: false,
            extensible: true,
            sealed_elements: false,
            frozen_elements: false,
            slots: PropSlots::new(),
            kind: ObjectKind::Ordinary,
            proto_raw: proto.map_or(u32::MAX, |p| p.0),
            dict: None,
            private_slots: None,
            has_index_props: false,
            gc_live: false,
            gc_marked: false,
        }
    }

    pub fn new_array(proto: Option<GcRef>, elems: Vec<JsValue>) -> Self {
        Self {
            shape: ShapeTable::EMPTY,
            is_proto: false,
            extensible: true,
            sealed_elements: false,
            frozen_elements: false,
            slots: PropSlots::new(),
            kind: ObjectKind::Array(JsArray::from(elems)),
            proto_raw: proto.map_or(u32::MAX, |p| p.0),
            dict: None,
            private_slots: None,
            has_index_props: false,
            gc_live: false,
            gc_marked: false,
        }
    }

    pub fn new_function(proto: Option<GcRef>, func: JsFunction) -> Self {
        Self {
            shape: ShapeTable::EMPTY,
            is_proto: false,
            extensible: true,
            sealed_elements: false,
            frozen_elements: false,
            slots: PropSlots::new(),
            kind: ObjectKind::Function(func),
            proto_raw: proto.map_or(u32::MAX, |p| p.0),
            dict: None,
            private_slots: None,
            has_index_props: false,
            gc_live: false,
            gc_marked: false,
        }
    }

    #[inline]
    pub fn is_callable(&self) -> bool {
        match &self.kind {
            ObjectKind::Function(_) => true,
            ObjectKind::Proxy(p) => p.is_callable,
            _ => false,
        }
    }

    #[inline]
    pub fn is_array(&self) -> bool {
        matches!(self.kind, ObjectKind::Array(_))
    }

    #[inline]
    pub fn is_dict(&self) -> bool {
        self.dict.is_some()
    }

    /// Looks up own property `key` in dictionary mode or hidden-class shape mode.
    #[inline]
    pub fn lookup_prop(&self, shapes: &ShapeTable, key: SymId) -> Option<ShapeProp> {
        if let Some(d) = &self.dict {
            d.lookup(key)
        } else {
            shapes.lookup(self.shape, key)
        }
    }

    /// Returns the number of own named/symbol properties on this object.
    #[inline]
    pub fn prop_count(&self, shapes: &ShapeTable) -> usize {
        if let Some(d) = &self.dict {
            d.len()
        } else {
            shapes.get(self.shape).props.len()
        }
    }

    /// Returns own property descriptors in exact ES2015 insertion order.
    pub fn own_props_vec(&self, shapes: &ShapeTable) -> Vec<ShapeProp> {
        if let Some(d) = &self.dict {
            d.iter().collect()
        } else {
            shapes.get(self.shape).props.clone()
        }
    }

    /// Invokes `f` on every own property in exact ES2015 insertion order without allocating.
    #[inline]
    pub fn for_each_own_prop(&self, shapes: &ShapeTable, mut f: impl FnMut(ShapeProp)) {
        if let Some(d) = &self.dict {
            for p in d.iter() {
                f(p);
            }
        } else {
            for &p in &shapes.get(self.shape).props {
                f(p);
            }
        }
    }

    /// Evaluates `pred` across all own properties in insertion order.
    #[inline]
    pub fn all_props_match(
        &self,
        shapes: &ShapeTable,
        mut pred: impl FnMut(ShapeProp) -> bool,
    ) -> bool {
        if let Some(d) = &self.dict {
            d.iter().all(pred)
        } else {
            shapes.get(self.shape).props.iter().copied().all(&mut pred)
        }
    }

    /// Migrates this object into dictionary mode (idempotent) and returns its [`DictProps`].
    pub fn to_dict_mode(&mut self, shapes: &ShapeTable) -> &mut DictProps {
        if self.dict.is_none() {
            let dict = DictProps::from_shape(shapes.get(self.shape));
            self.shape = ShapeTable::DICT;
            self.dict = Some(Box::new(dict));
        }
        self.dict.as_deref_mut().expect("dict initialized")
    }
}

/// GC-managed closure capture environment holding indexed lexical cells.
/// `names` is populated only for scopes containing direct `eval(...)`.
/// `#[repr(C)]` keeps `slots.ptr` at offset 0 (`ENV_OFF_SLOTS_PTR`) so compiled
/// JS-to-WASM code inlines `hops == 0` closure reads/writes directly in memory.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct JsEnv {
    pub slots: JsSlotVec,
    pub parent: Option<GcRef>,
    pub names: Vec<(SymId, bool)>,
    pub is_var_env: bool,
    pub(crate) gc_live: bool,
    pub(crate) gc_marked: bool,
}

impl JsEnv {
    #[inline]
    pub fn new(parent: Option<GcRef>, slots: Vec<JsValue>) -> Self {
        Self {
            slots: JsSlotVec::from(slots),
            parent,
            names: Vec::new(),
            is_var_env: false,
            gc_live: false,
            gc_marked: false,
        }
    }

    #[inline]
    fn dead_empty() -> Self {
        Self {
            slots: JsSlotVec::new(),
            parent: None,
            names: Vec::new(),
            is_var_env: false,
            gc_live: false,
            gc_marked: false,
        }
    }
}

/// 64-byte-aligned environment slot on `wasm32` so compiled JS-to-WASM inlines
/// `envs_ptr + (id << 6)` directly in linear memory with zero helper calls.
#[cfg_attr(target_arch = "wasm32", repr(C, align(64)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C))]
struct EnvArenaSlot {
    val: JsEnv,
}

/// Dense `JsEnv` arena keeping `fast_ptr` at offset 0 for direct linear-memory
/// closure reads/writes from compiled JS-to-WASM code.
#[repr(C)]
struct EnvArena {
    fast_ptr: u32,
    slots: Vec<EnvArenaSlot>,
    free: Vec<u32>,
    live_count: usize,
}

impl EnvArena {
    fn with_capacity(cap: usize) -> Self {
        let slots = Vec::with_capacity(cap);
        let fast_ptr = slots.as_ptr() as usize as u32;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    fn alloc(&mut self, mut val: JsEnv) -> GcRef {
        val.gc_live = true;
        val.gc_marked = false;
        self.live_count += 1;
        if let Some(id) = self.free.pop() {
            self.slots[id as usize].val = val;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(EnvArenaSlot { val });
            self.fast_ptr = self.slots.as_ptr() as usize as u32;
            GcRef(id)
        }
    }

    #[inline]
    fn get(&self, r: GcRef) -> &JsEnv {
        let env = &self.slots[r.0 as usize].val;
        debug_assert!(env.gc_live, "dangling JsEnv GcRef");
        env
    }

    #[inline]
    fn get_mut(&mut self, r: GcRef) -> &mut JsEnv {
        let env = &mut self.slots[r.0 as usize].val;
        debug_assert!(env.gc_live, "dangling JsEnv GcRef");
        env
    }

    #[inline]
    fn get_opt(&self, r: GcRef) -> Option<&JsEnv> {
        let env = &self.slots.get(r.0 as usize)?.val;
        env.gc_live.then_some(env)
    }

    #[inline]
    fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.val.gc_live)
    }

    #[inline]
    fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_marked)
    }

    #[inline]
    fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }

    fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.val.gc_live {
                if slot.val.gc_marked {
                    slot.val.gc_marked = false;
                } else {
                    slot.val = JsEnv::dead_empty();
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }
}

/// 128-byte-aligned object slot on `wasm32` so compiled JS-to-WASM inline ICs
/// index `objects_ptr + (id << 7)` directly in linear memory with zero helper call.
#[cfg_attr(target_arch = "wasm32", repr(C, align(128)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C))]
struct ObjectArenaSlot {
    val: JsObject,
}

/// Specialized dense object arena keeping `fast_ptr` at offset 0 for direct
/// linear-memory reads from compiled JS-to-WASM inline property caches.
#[repr(C)]
struct ObjectArena {
    fast_ptr: u32,
    slots: Vec<ObjectArenaSlot>,
    free: Vec<u32>,
    live_count: usize,
}

impl ObjectArena {
    fn with_capacity(cap: usize) -> Self {
        let slots = Vec::with_capacity(cap);
        let fast_ptr = slots.as_ptr() as usize as u32;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    fn alloc(&mut self, mut val: JsObject) -> GcRef {
        val.gc_live = true;
        val.gc_marked = false;
        self.live_count += 1;
        if let Some(id) = self.free.pop() {
            self.slots[id as usize].val = val;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(ObjectArenaSlot { val });
            self.fast_ptr = self.slots.as_ptr() as usize as u32;
            GcRef(id)
        }
    }

    #[inline]
    fn get(&self, r: GcRef) -> &JsObject {
        let obj = &self.slots[r.0 as usize].val;
        debug_assert!(obj.gc_live, "dangling GcRef");
        obj
    }

    #[inline]
    fn get_mut(&mut self, r: GcRef) -> &mut JsObject {
        let obj = &mut self.slots[r.0 as usize].val;
        debug_assert!(obj.gc_live, "dangling GcRef");
        obj
    }

    #[inline]
    fn get_opt(&self, r: GcRef) -> Option<&JsObject> {
        let obj = &self.slots.get(r.0 as usize)?.val;
        obj.gc_live.then_some(obj)
    }

    #[inline]
    fn get_opt_mut(&mut self, r: GcRef) -> Option<&mut JsObject> {
        let obj = &mut self.slots.get_mut(r.0 as usize)?.val;
        obj.gc_live.then_some(obj)
    }

    #[inline]
    fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.val.gc_live)
    }

    #[inline]
    fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.val.gc_live && s.val.gc_marked)
    }

    #[inline]
    fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.val.gc_live
            && !slot.val.gc_marked
        {
            slot.val.gc_marked = true;
            return true;
        }
        false
    }
}

/// 32-byte-aligned string slot on `wasm32` exposing `(data_ptr, len, is_utf16)`
/// directly to inline WASM `String.length` and `String.prototype.charCodeAt`.
#[cfg_attr(target_arch = "wasm32", repr(C, align(32)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C))]
struct StringArenaSlot {
    data_ptr: u32,
    len: u32,
    is_utf16: u8,
    live: bool,
    marked: bool,
    _pad: u8,
    val: JsString,
}

impl StringArenaSlot {
    #[inline]
    fn new_live(val: JsString) -> Self {
        let (data_ptr, len, is_utf16) = val.raw_header();
        Self {
            data_ptr,
            len,
            is_utf16,
            live: true,
            marked: false,
            _pad: 0,
            val,
        }
    }

    #[inline]
    fn dead_empty() -> Self {
        Self {
            data_ptr: 0,
            len: 0,
            is_utf16: 0,
            live: false,
            marked: false,
            _pad: 0,
            val: JsString::empty(),
        }
    }
}

/// Specialized dense string arena keeping `fast_ptr` at offset 0 for direct
/// linear-memory reads from compiled JS-to-WASM string fast paths.
#[repr(C)]
struct StringArena {
    fast_ptr: u32,
    slots: Vec<StringArenaSlot>,
    free: Vec<u32>,
    live_count: usize,
}

impl StringArena {
    fn with_capacity(cap: usize) -> Self {
        let slots = Vec::with_capacity(cap);
        let fast_ptr = slots.as_ptr() as usize as u32;
        Self {
            fast_ptr,
            slots,
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    fn alloc(&mut self, val: JsString) -> GcRef {
        self.live_count += 1;
        let slot = StringArenaSlot::new_live(val);
        if let Some(id) = self.free.pop() {
            self.slots[id as usize] = slot;
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(slot);
            self.fast_ptr = self.slots.as_ptr() as usize as u32;
            GcRef(id)
        }
    }

    #[inline]
    fn get(&self, r: GcRef) -> &JsString {
        let slot = &self.slots[r.0 as usize];
        debug_assert!(slot.live, "dangling string GcRef");
        &slot.val
    }

    #[inline]
    fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(|s| s.live)
    }

    #[inline]
    fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .is_some_and(|s| s.live && s.marked)
    }

    #[inline]
    fn mark(&mut self, r: GcRef) -> bool {
        if let Some(slot) = self.slots.get_mut(r.0 as usize)
            && slot.live
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.live {
                if slot.marked {
                    slot.marked = false;
                } else {
                    *slot = StringArenaSlot::dead_empty();
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }
}

struct ArenaSlot<T> {
    marked: bool,
    val: T,
}

/// Dense typed arena backing one GC heap class (`JsObject`, `JsString`, `JsEnv`,
/// `JsBigInt`, or `(JsValue, JsValue)` accessor pair) with O(1) free-list reuse.
struct TypedArena<T> {
    slots: Vec<Option<ArenaSlot<T>>>,
    free: Vec<u32>,
    live_count: usize,
}

impl<T> TypedArena<T> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free: Vec::new(),
            live_count: 0,
        }
    }

    #[inline]
    fn alloc(&mut self, val: T) -> GcRef {
        self.live_count += 1;
        let entry = ArenaSlot { marked: false, val };
        if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(entry);
            GcRef(id)
        } else {
            let id = self.slots.len() as u32;
            self.slots.push(Some(entry));
            GcRef(id)
        }
    }

    #[inline]
    fn get(&self, r: GcRef) -> &T {
        &self.slots[r.0 as usize]
            .as_ref()
            .expect("dangling GcRef")
            .val
    }

    #[inline]
    fn get_mut(&mut self, r: GcRef) -> &mut T {
        &mut self.slots[r.0 as usize]
            .as_mut()
            .expect("dangling GcRef")
            .val
    }

    #[inline]
    fn is_live(&self, r: GcRef) -> bool {
        self.slots.get(r.0 as usize).is_some_and(Option::is_some)
    }

    #[inline]
    fn is_marked(&self, r: GcRef) -> bool {
        self.slots
            .get(r.0 as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.marked)
    }

    #[inline]
    fn mark(&mut self, r: GcRef) -> bool {
        if let Some(Some(slot)) = self.slots.get_mut(r.0 as usize)
            && !slot.marked
        {
            slot.marked = true;
            return true;
        }
        false
    }

    fn sweep(&mut self) -> usize {
        let mut freed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(s) = slot {
                if s.marked {
                    s.marked = false;
                } else {
                    *slot = None;
                    self.free.push(idx as u32);
                    self.live_count -= 1;
                    freed += 1;
                }
            }
        }
        freed
    }
}

/// Fixed-capacity 8-byte-aligned linear-memory shadow stack for precise GC
/// rooting of active compiled JS frames, locals, temporaries, and arguments.
///
/// `#[repr(C)]` layout (`sp` at +0, `cap` at +4, `ptr` at +8) matches both
/// `wasm32` and 64-bit hosts with zero padding so compiled JS-to-WASM
/// prologues/epilogues can inline frame bumps and pops directly off `P_RT`.
#[repr(C)]
pub struct ShadowStack {
    sp: u32,
    cap: u32,
    ptr: std::ptr::NonNull<JsValue>,
}

const _: () = {
    assert!(std::mem::offset_of!(ShadowStack, sp) == 0);
    assert!(std::mem::offset_of!(ShadowStack, cap) == 4);
    assert!(std::mem::offset_of!(ShadowStack, ptr) == 8);
};

impl Default for ShadowStack {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ShadowStack {
    fn drop(&mut self) {
        let layout =
            std::alloc::Layout::array::<JsValue>(self.cap as usize).expect("shadow stack layout");
        // SAFETY: `self.ptr` was allocated once with this exact `layout` in `ShadowStack::new`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), layout) };
    }
}

impl ShadowStack {
    pub fn new() -> Self {
        let cap = SHADOW_STACK_CAPACITY;
        let layout = std::alloc::Layout::array::<JsValue>(cap).expect("shadow stack layout");
        // SAFETY: `cap > 0` and `size_of::<JsValue>() == 8`, so layout size is non-zero.
        let raw = unsafe { std::alloc::alloc(layout).cast::<JsValue>() };
        let ptr =
            std::ptr::NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        for i in 0..cap {
            // SAFETY: `i < cap` within the newly allocated buffer.
            unsafe { ptr.as_ptr().add(i).write(JsValue::UNDEFINED) };
        }
        Self {
            sp: 0,
            cap: cap as u32,
            ptr,
        }
    }

    #[inline]
    pub fn sp(&self) -> usize {
        self.sp as usize
    }

    /// Pushes one rooted [`JsValue`] onto the shadow stack and returns its slot index.
    #[inline]
    pub fn push(&mut self, val: JsValue) -> Option<usize> {
        if self.sp >= self.cap {
            return None;
        }
        let idx = self.sp as usize;
        // SAFETY: `idx < self.cap`.
        unsafe { self.ptr.as_ptr().add(idx).write(val) };
        self.sp += 1;
        Some(idx)
    }

    /// Restores the shadow stack pointer to `saved_sp` in O(1).
    ///
    /// GC only scans `0..self.sp`, and every future `push`/`push_frame`
    /// overwrites reserved slots before any GC safepoint can observe them.
    #[inline]
    pub fn pop_to(&mut self, saved_sp: usize) {
        debug_assert!(saved_sp <= self.sp as usize);
        self.sp = saved_sp as u32;
    }

    #[inline]
    pub fn get(&self, slot: usize) -> JsValue {
        assert!(slot < self.cap as usize, "shadow stack slot out of bounds");
        // SAFETY: Bounds checked above.
        unsafe { self.ptr.as_ptr().add(slot).read() }
    }

    #[inline]
    pub fn set(&mut self, slot: usize, val: JsValue) {
        assert!(slot < self.cap as usize, "shadow stack slot out of bounds");
        // SAFETY: Bounds checked above.
        unsafe { self.ptr.as_ptr().add(slot).write(val) };
    }

    /// Copies `len` slots starting at `base` into `dst` (reusing `dst`'s capacity).
    #[inline]
    pub fn copy_range_into(&self, base: usize, len: usize, dst: &mut Vec<JsValue>) {
        assert!(
            base.checked_add(len)
                .is_some_and(|end| end <= self.cap as usize),
            "shadow stack range out of bounds"
        );
        dst.clear();
        dst.reserve(len);
        // SAFETY: Bounds checked above; `dst`'s heap buffer is disjoint from `self.ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr().add(base), dst.as_mut_ptr(), len);
            dst.set_len(len);
        }
    }

    /// Copies `src` into shadow-stack slots starting at `base`.
    #[inline]
    pub fn copy_from_slice(&mut self, base: usize, src: &[JsValue]) {
        assert!(
            base.checked_add(src.len())
                .is_some_and(|end| end <= self.cap as usize),
            "shadow stack range out of bounds"
        );
        // SAFETY: Bounds checked above; `src` is disjoint from `self.ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(base), src.len());
        }
    }

    /// Visits every active rooted slot via raw reads (never forming a slice reference).
    #[inline]
    pub fn for_each_active(&self, mut f: impl FnMut(JsValue)) {
        for i in 0..self.sp as usize {
            // SAFETY: `i < self.sp <= self.cap`.
            f(unsafe { self.ptr.as_ptr().add(i).read() });
        }
    }
}

/// Byte-allocation trigger threshold for GC so large string/buffer loops reclaim
/// dead allocations promptly even when object count stays low.
const GC_BYTES_THRESHOLD: usize = 4 * 1024 * 1024;

/// Dense typed-arena tracing mark-sweep garbage collector.
#[repr(C)]
pub struct Heap {
    objects: ObjectArena,
    envs: EnvArena,
    strings: StringArena,
    bigints: TypedArena<JsBigInt>,
    accessors: TypedArena<(JsValue, JsValue)>,
    gc_threshold: usize,
    bytes_since_gc: usize,
    pub collections: u64,
    pub total_allocated: u64,
    /// `ShadowRealm` IDs swept during GC, awaiting drop of their child `Runtime`.
    pub dead_shadow_realms: Vec<u32>,
    /// `(realm_id, export_slot)` pairs for swept `WrappedRealmFn` wrappers.
    pub dead_wrapped_child_fns: Vec<(u32, u32)>,
    /// `export_slot`s in the parent realm for swept `ParentRealmFn` wrappers.
    pub dead_wrapped_parent_fns: Vec<u32>,
    /// Live `FinalizationRegistry` objects that had one or more cells cleared during GC.
    pub pending_finalization_registries: Vec<GcRef>,
    /// Unreachable `HostObject`s swept during GC, awaiting class finalizers.
    pub dead_host_objects: Vec<crate::ext::HostObjectData>,
    /// `cb_id`s for JS import callbacks owned by swept `WebAssembly.Instance`s.
    pub dead_wasm_import_callbacks: Vec<u32>,
    /// Recycled `Box<PromiseData>` frames reclaimed during GC sweep to avoid
    /// `dlmalloc` churn on short-lived promise chains.
    #[allow(clippy::vec_box)]
    promise_pool: Vec<Box<PromiseData>>,
    /// Per-heap RegExp handle store (ZST on `wasm32`, isolated `RegExpStore` on native).
    pub regexp: crate::regexp_bridge::RegExpEngine,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum MarkWork {
    Object(GcRef),
    Env(GcRef),
}

impl Heap {
    pub fn new() -> Self {
        Self {
            objects: ObjectArena::with_capacity(256),
            envs: EnvArena::with_capacity(64),
            strings: StringArena::with_capacity(128),
            bigints: TypedArena::with_capacity(16),
            accessors: TypedArena::with_capacity(32),
            gc_threshold: INITIAL_GC_THRESHOLD,
            bytes_since_gc: 0,
            collections: 0,
            total_allocated: 0,
            dead_shadow_realms: Vec::new(),
            dead_wrapped_child_fns: Vec::new(),
            dead_wrapped_parent_fns: Vec::new(),
            pending_finalization_registries: Vec::new(),
            dead_host_objects: Vec::new(),
            dead_wasm_import_callbacks: Vec::new(),
            promise_pool: Vec::new(),
            regexp: crate::regexp_bridge::RegExpEngine::new(),
        }
    }

    #[inline]
    pub fn take_promise_data(&mut self) -> Box<PromiseData> {
        if let Some(mut p) = self.promise_pool.pop() {
            p.reset_pending();
            p
        } else {
            Box::new(PromiseData {
                state: PromiseState::Pending,
                result: JsValue::UNDEFINED,
                first_fulfill: None,
                first_reject: None,
                fulfill_reactions: Vec::new(),
                reject_reactions: Vec::new(),
                handled: false,
            })
        }
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.objects.live_count
            + self.strings.live_count
            + self.envs.live_count
            + self.bigints.live_count
            + self.accessors.live_count
    }

    #[inline]
    pub fn should_collect(&self) -> bool {
        self.live_count() >= self.gc_threshold || self.bytes_since_gc >= GC_BYTES_THRESHOLD
    }

    /// Charges heap growth (e.g. pushing elements into a live `Array`) toward the
    /// byte-budget GC trigger so repeated array-building calls reclaim garbage promptly.
    #[inline]
    pub fn charge_bytes(&mut self, bytes: usize) {
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(bytes);
    }

    #[inline]
    pub fn alloc_string(&mut self, s: impl Into<JsString>) -> GcRef {
        let s = s.into();
        let bytes = s
            .utf16_len()
            .saturating_mul(if s.is_ascii() { 1 } else { 2 });
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(bytes);
        self.total_allocated += 1;
        self.strings.alloc(s)
    }

    #[inline]
    pub fn alloc_bigint(&mut self, b: JsBigInt) -> GcRef {
        self.total_allocated += 1;
        self.bigints.alloc(b)
    }

    #[inline]
    pub fn alloc_object(&mut self, obj: JsObject) -> GcRef {
        match &obj.kind {
            ObjectKind::Array(elems) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(elems.len() * 8);
            }
            ObjectKind::ArrayBuffer(ab) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(ab.data.len());
            }
            ObjectKind::SharedArrayBuffer(sab) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(sab.data.len());
            }
            ObjectKind::WasmTable(t) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(t.elements.len() * 8);
            }
            ObjectKind::ShadowRealm(_) => {
                // Account for the owned child `Box<Runtime>` native footprint so
                // loops creating ephemeral `ShadowRealm`s trigger GC promptly.
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(512 * 1024);
            }
            _ => {}
        }
        if let Some(p) = obj.proto() {
            let p_obj = self.objects.get_mut(p);
            if !p_obj.is_proto {
                p_obj.is_proto = true;
            }
        }
        self.total_allocated += 1;
        self.objects.alloc(obj)
    }

    #[inline]
    pub fn alloc_env(&mut self, env: JsEnv) -> GcRef {
        self.total_allocated += 1;
        self.envs.alloc(env)
    }

    #[inline]
    pub fn alloc_accessor(&mut self, getter: JsValue, setter: JsValue) -> GcRef {
        self.total_allocated += 1;
        self.accessors.alloc((getter, setter))
    }

    #[inline]
    pub fn is_object_live(&self, r: GcRef) -> bool {
        self.objects.is_live(r)
    }

    #[inline]
    pub fn is_string_live(&self, r: GcRef) -> bool {
        self.strings.is_live(r)
    }

    #[inline]
    pub fn is_env_live(&self, r: GcRef) -> bool {
        self.envs.is_live(r)
    }

    #[inline]
    pub fn is_bigint_live(&self, r: GcRef) -> bool {
        self.bigints.is_live(r)
    }

    #[inline]
    pub fn is_accessor_live(&self, r: GcRef) -> bool {
        self.accessors.is_live(r)
    }

    #[inline]
    pub fn get_string(&self, r: GcRef) -> &JsString {
        self.strings.get(r)
    }

    #[inline]
    pub fn get_bigint(&self, r: GcRef) -> &JsBigInt {
        self.bigints.get(r)
    }

    #[inline]
    pub fn get_object(&self, r: GcRef) -> &JsObject {
        self.objects.get(r)
    }

    #[inline]
    pub fn get_object_mut(&mut self, r: GcRef) -> &mut JsObject {
        self.objects.get_mut(r)
    }

    #[inline]
    pub fn get_env(&self, r: GcRef) -> &JsEnv {
        self.envs.get(r)
    }

    #[inline]
    pub fn get_env_mut(&mut self, r: GcRef) -> &mut JsEnv {
        self.envs.get_mut(r)
    }

    #[inline]
    pub fn get_accessor(&self, r: GcRef) -> (JsValue, JsValue) {
        *self.accessors.get(r)
    }

    #[inline]
    pub fn set_accessor(&mut self, r: GcRef, new_getter: JsValue, new_setter: JsValue) {
        *self.accessors.get_mut(r) = (new_getter, new_setter);
    }

    /// Returns all currently live `HostObjectData` entries in the heap (used on `Runtime::drop`).
    pub fn collect_live_host_objects(&self) -> Vec<crate::ext::HostObjectData> {
        let mut out = Vec::new();
        for slot in &self.objects.slots {
            if slot.val.gc_live
                && let ObjectKind::HostObject(data) = slot.val.kind
            {
                out.push(data);
            }
        }
        out
    }

    #[inline]
    fn is_root_marked(&self, root: GcRoot) -> bool {
        match root {
            GcRoot::Object(r) => self.objects.is_marked(r),
            GcRoot::String(r) => self.strings.is_marked(r),
            GcRoot::Env(r) => self.envs.is_marked(r),
            GcRoot::BigInt(r) => self.bigints.is_marked(r),
            GcRoot::Accessor(r) => self.accessors.is_marked(r),
        }
    }

    #[inline]
    fn mark_root(&mut self, root: GcRoot, worklist: &mut Vec<MarkWork>) {
        match root {
            GcRoot::Object(r) => {
                if self.objects.mark(r) {
                    worklist.push(MarkWork::Object(r));
                }
            }
            GcRoot::Env(r) => {
                if self.envs.mark(r) {
                    worklist.push(MarkWork::Env(r));
                }
            }
            GcRoot::String(r) => {
                self.strings.mark(r);
            }
            GcRoot::BigInt(r) => {
                self.bigints.mark(r);
            }
            GcRoot::Accessor(r) => {
                if self.accessors.mark(r) {
                    let (getter, setter) = *self.accessors.get(r);
                    if let Some(c) = getter.as_gc_root() {
                        self.mark_root(c, worklist);
                    }
                    if let Some(c) = setter.as_gc_root() {
                        self.mark_root(c, worklist);
                    }
                }
            }
        }
    }

    /// Runs a precise mark-sweep collection starting from `roots`, invoking
    /// per-class host trace hooks during marking and recording swept host objects,
    /// returning the number of freed heap slots across all arenas.
    pub fn collect(
        &mut self,
        roots: &[GcRoot],
        host_classes: &[crate::ext::HostClassOps],
    ) -> usize {
        let mut worklist: Vec<MarkWork> = Vec::with_capacity(roots.len() * 2);
        let mut children: Vec<GcRoot> = Vec::with_capacity(64);
        let mut pinned_collections: Vec<u32> = Vec::new();
        let mut live_weak_maps: Vec<GcRef> = Vec::new();
        let mut live_weak_sets: Vec<GcRef> = Vec::new();
        let mut live_weak_refs: Vec<GcRef> = Vec::new();
        let mut live_fin_regs: Vec<GcRef> = Vec::new();

        for &root in roots {
            self.mark_root(root, &mut worklist);
        }

        // Ephemeron-aware mark phase: drain strong references, then iterate over
        // live WeakMaps to mark values whose keys are marked until fixpoint.
        loop {
            while let Some(item) = worklist.pop() {
                children.clear();
                match item {
                    MarkWork::Env(r) => {
                        if let Some(env) = self.envs.get_opt(r) {
                            if let Some(p) = env.parent {
                                children.push(GcRoot::Env(p));
                            }
                            for &v in &env.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                        }
                    }
                    MarkWork::Object(r) => {
                        if let Some(obj) = self.objects.get_opt(r) {
                            if let Some(p) = obj.proto() {
                                children.push(GcRoot::Object(p));
                            }
                            for &v in &obj.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                            if let Some(ps) = &obj.private_slots {
                                for &(k_ref, val) in &ps.fields {
                                    children.push(GcRoot::Object(k_ref));
                                    if let Some(c) = val.as_gc_root() {
                                        children.push(c);
                                    }
                                }
                            }
                            trace_object_kind(
                                r,
                                &obj.kind,
                                host_classes,
                                &mut children,
                                &mut pinned_collections,
                                &mut live_weak_maps,
                                &mut live_weak_sets,
                                &mut live_weak_refs,
                                &mut live_fin_regs,
                            );
                        }
                    }
                }
                for &child in &children {
                    self.mark_root(child, &mut worklist);
                }
            }

            // Ephemeron fixpoint step: mark values in live WeakMaps whose keys are marked.
            let mut newly_marked: Vec<GcRoot> = Vec::new();
            for &wm_ref in &live_weak_maps {
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for (&k, &v) in entries.iter() {
                        let key_alive = match k {
                            WeakKey::Object(kr) => self.objects.is_marked(kr),
                            WeakKey::Symbol(_) => true,
                        };
                        if key_alive
                            && let Some(vr) = v.as_gc_root()
                            && !self.is_root_marked(vr)
                        {
                            newly_marked.push(vr);
                        }
                    }
                }
            }
            if newly_marked.is_empty() {
                break;
            }
            for vr in newly_marked {
                self.mark_root(vr, &mut worklist);
            }
        }

        // Prune dead weak keys from live WeakMaps & WeakSets BEFORE sweep clears mark bits!
        if !live_weak_maps.is_empty() {
            let mut dead_wm: Vec<(GcRef, Vec<WeakKey>)> = Vec::new();
            for &wm_ref in &live_weak_maps {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for &k in entries.keys() {
                        if let WeakKey::Object(kr) = k
                            && !self.objects.is_marked(kr)
                        {
                            dead_keys.push(k);
                        }
                    }
                }
                if !dead_keys.is_empty() {
                    dead_wm.push((wm_ref, dead_keys));
                }
            }
            for (wm_ref, dead_keys) in dead_wm {
                if let Some(obj) = self.objects.get_opt_mut(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &mut obj.kind
                {
                    for k in dead_keys {
                        entries.remove(&k);
                    }
                }
            }
        }
        if !live_weak_sets.is_empty() {
            let mut dead_ws: Vec<(GcRef, Vec<WeakKey>)> = Vec::new();
            for &ws_ref in &live_weak_sets {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(ws_ref)
                    && let ObjectKind::WeakSet(entries) = &obj.kind
                {
                    for &k in entries.iter() {
                        if let WeakKey::Object(kr) = k
                            && !self.objects.is_marked(kr)
                        {
                            dead_keys.push(k);
                        }
                    }
                }
                if !dead_keys.is_empty() {
                    dead_ws.push((ws_ref, dead_keys));
                }
            }
            for (ws_ref, dead_keys) in dead_ws {
                if let Some(obj) = self.objects.get_opt_mut(ws_ref)
                    && let ObjectKind::WeakSet(entries) = &mut obj.kind
                {
                    for k in dead_keys {
                        entries.remove(&k);
                    }
                }
            }
        }

        // Clear dead targets in live WeakRefs BEFORE sweep clears mark bits.
        if !live_weak_refs.is_empty() {
            let mut dead_wrs: Vec<GcRef> = Vec::new();
            for &wr_ref in &live_weak_refs {
                if let Some(obj) = self.objects.get_opt(wr_ref)
                    && let ObjectKind::WeakRef(Some(WeakKey::Object(tr))) = obj.kind
                    && !self.objects.is_marked(tr)
                {
                    dead_wrs.push(wr_ref);
                }
            }
            for wr_ref in dead_wrs {
                if let Some(obj) = self.objects.get_opt_mut(wr_ref)
                    && let ObjectKind::WeakRef(target) = &mut obj.kind
                {
                    *target = None;
                }
            }
        }

        // Clear dead targets & dead unregister tokens in live FinalizationRegistries BEFORE sweep.
        if !live_fin_regs.is_empty() {
            let mut updates: Vec<(GcRef, Vec<usize>, Vec<usize>)> = Vec::new();
            for &fr_ref in &live_fin_regs {
                let mut dead_targets = Vec::new();
                let mut dead_tokens = Vec::new();
                if let Some(obj) = self.objects.get_opt(fr_ref)
                    && let ObjectKind::FinalizationRegistry(fr) = &obj.kind
                {
                    for (idx, cell) in fr.cells.iter().enumerate() {
                        if let Some(WeakKey::Object(tr)) = cell.target
                            && !self.objects.is_marked(tr)
                        {
                            dead_targets.push(idx);
                        }
                        if let Some(WeakKey::Object(ur)) = cell.unregister_token
                            && !self.objects.is_marked(ur)
                        {
                            dead_tokens.push(idx);
                        }
                    }
                }
                if !dead_targets.is_empty() || !dead_tokens.is_empty() {
                    updates.push((fr_ref, dead_targets, dead_tokens));
                }
            }
            for (fr_ref, dead_targets, dead_tokens) in updates {
                let has_dead_target = !dead_targets.is_empty();
                if let Some(obj) = self.objects.get_opt_mut(fr_ref)
                    && let ObjectKind::FinalizationRegistry(fr) = &mut obj.kind
                {
                    for idx in dead_targets {
                        fr.cells[idx].target = None;
                    }
                    for idx in dead_tokens {
                        fr.cells[idx].unregister_token = None;
                    }
                }
                if has_dead_target && !self.pending_finalization_registries.contains(&fr_ref) {
                    self.pending_finalization_registries.push(fr_ref);
                }
            }
        }

        pinned_collections.sort_unstable();
        pinned_collections.dedup();

        // Sweep non-object arenas in tight, finalizer-free loops.
        let mut freed = self.strings.sweep()
            + self.envs.sweep()
            + self.bigints.sweep()
            + self.accessors.sweep();

        // Sweep objects arena, compacting Map/Set tombstones on live collections and
        // running resource finalizers on unreachable objects.
        for (idx, slot) in self.objects.slots.iter_mut().enumerate() {
            if slot.val.gc_live {
                if slot.val.gc_marked {
                    slot.val.gc_marked = false;
                    match &mut slot.val.kind {
                        ObjectKind::Map(m)
                            if m.iter_depth == 0
                                && m.entries.len() > m.live_len.saturating_mul(2) + 16
                                && pinned_collections.binary_search(&(idx as u32)).is_err() =>
                        {
                            m.entries.retain(Option::is_some);
                            m.buckets.clear();
                            m.bucket_used = 0;
                        }
                        ObjectKind::Set(set)
                            if set.iter_depth == 0
                                && set.entries.len() > set.live_len.saturating_mul(2) + 16
                                && pinned_collections.binary_search(&(idx as u32)).is_err() =>
                        {
                            set.entries.retain(Option::is_some);
                            set.buckets.clear();
                            set.bucket_used = 0;
                        }
                        _ => {}
                    }
                } else {
                    match &slot.val.kind {
                        ObjectKind::RegExp(re) => self.regexp.free(re.handle),
                        ObjectKind::WasmModule(wm) => {
                            let _ = crate::host::host_module_unload(wm.mod_id);
                        }
                        ObjectKind::WasmInstance(wi) => {
                            self.dead_wasm_import_callbacks
                                .extend_from_slice(&wi.callback_ids);
                        }
                        ObjectKind::WasmMemory(m) => {
                            if let Some(hid) = m.host_id {
                                let _ = crate::host::host_wasm_res_free(1, hid);
                            }
                        }
                        ObjectKind::WasmTable(t) => {
                            if let Some(hid) = t.host_id {
                                let _ = crate::host::host_wasm_res_free(2, hid);
                            }
                        }
                        ObjectKind::WasmGlobal(g) => {
                            if let Some(hid) = g.host_id {
                                let _ = crate::host::host_wasm_res_free(3, hid);
                            }
                        }
                        ObjectKind::ShadowRealm(id) => {
                            self.dead_shadow_realms.push(*id);
                        }
                        ObjectKind::Function(JsFunction::WrappedRealmFn {
                            realm_id,
                            export_slot,
                            ..
                        }) => {
                            self.dead_wrapped_child_fns.push((*realm_id, *export_slot));
                        }
                        ObjectKind::Function(JsFunction::ParentRealmFn { export_slot }) => {
                            self.dead_wrapped_parent_fns.push(*export_slot);
                        }
                        ObjectKind::HostObject(data) => {
                            self.dead_host_objects.push(*data);
                        }
                        _ => {}
                    }
                    // Reset to empty dead ordinary object (`shape == 0`, `gc_live == false`)
                    // recycling pooled PromiseData boxes and dropping other owned buffers.
                    let dead = std::mem::replace(&mut slot.val, JsObject::new_ordinary(None));
                    if let ObjectKind::Promise(mut p) = dead.kind
                        && self.promise_pool.len() < 1024
                    {
                        p.reset_pending();
                        self.promise_pool.push(p);
                    }
                    self.objects.free.push(idx as u32);
                    self.objects.live_count -= 1;
                    freed += 1;
                }
            }
        }
        self.collections += 1;
        self.bytes_since_gc = 0;
        self.gc_threshold = (self.live_count().saturating_mul(2)).max(INITIAL_GC_THRESHOLD);
        freed
    }

    /// Collects all `script_id`s still referenced by live compiled closures or generators.
    pub fn collect_live_script_ids(&self, out: &mut Vec<u32>) {
        out.clear();
        for slot in &self.objects.slots {
            if !slot.val.gc_live {
                continue;
            }
            match &slot.val.kind {
                ObjectKind::Function(JsFunction::Compiled(cf)) => {
                    out.push(cf.script_id);
                }
                ObjectKind::Generator(g) if g.status != GenStatus::Completed => {
                    out.push(g.script_id);
                }
                ObjectKind::AsyncFrame(f) if f.frame.status != GenStatus::Completed => {
                    out.push(f.frame.script_id);
                }
                ObjectKind::AsyncGenerator(ag) if ag.state != AsyncGenState::Completed => {
                    out.push(ag.frame.script_id);
                }
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_object_kind(
    r: GcRef,
    kind: &ObjectKind,
    host_classes: &[crate::ext::HostClassOps],
    children: &mut Vec<GcRoot>,
    pinned_collections: &mut Vec<u32>,
    live_weak_maps: &mut Vec<GcRef>,
    live_weak_sets: &mut Vec<GcRef>,
    live_weak_refs: &mut Vec<GcRef>,
    live_fin_regs: &mut Vec<GcRef>,
) {
    match kind {
        ObjectKind::Ordinary | ObjectKind::Arguments | ObjectKind::Error { .. } => {}
        ObjectKind::Array(elems) => {
            if let Some(slice) = elems.as_boxed_slice() {
                for &v in slice {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
            }
        }
        ObjectKind::Function(func) => match func {
            JsFunction::Compiled(cf) => {
                if let Some(e) = cf.env() {
                    children.push(GcRoot::Env(e));
                }
            }
            JsFunction::Native { .. }
            | JsFunction::HostExt { .. }
            | JsFunction::AsyncFromSyncContinuation { .. }
            | JsFunction::ParentRealmFn { .. } => {}
            JsFunction::Bound(b) => {
                children.push(GcRoot::Object(b.target));
                if let Some(c) = b.bound_this.as_gc_root() {
                    children.push(c);
                }
                for &v in &b.bound_args {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
            }
            JsFunction::PromiseResolve { promise, cell, .. } => {
                children.push(GcRoot::Object(*promise));
                children.push(GcRoot::Object(*cell));
            }
            JsFunction::PromiseAllElement(d) => {
                children.push(GcRoot::Object(d.values));
                children.push(GcRoot::Object(d.remaining_cell));
                children.push(GcRoot::Object(d.already_called));
                if let Some(c) = d.resolve.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseFinallyThunk(d) => {
                if let Some(c) = d.on_finally.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = d.ctor.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseValueThunk { value, .. } => {
                if let Some(c) = value.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseCapabilityExecutor { cap_arr } => {
                children.push(GcRoot::Object(*cap_arr));
            }
            JsFunction::AsyncResume { frame, .. } => {
                children.push(GcRoot::Object(*frame));
            }
            JsFunction::AsyncGenAwaitResume { gen_ref, .. }
            | JsFunction::AsyncGenAwaitReturnResume { gen_ref, .. } => {
                children.push(GcRoot::Object(*gen_ref));
            }
            JsFunction::AsyncFromSyncCloseOnReject { sync_iter } => {
                if let Some(c) = sync_iter.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::ProxyRevoke { proxy } => {
                children.push(GcRoot::Object(*proxy));
            }
            JsFunction::ModuleGetter { env, .. } => {
                children.push(GcRoot::Env(*env));
            }
            JsFunction::WrappedRealmFn { realm_obj, .. } => {
                children.push(GcRoot::Object(*realm_obj));
            }
            JsFunction::WasmExportFn(w) => {
                if let Some(m) = w.mod_ref {
                    children.push(GcRoot::Object(m));
                }
                if let Some(inst) = w.inst_ref {
                    children.push(GcRoot::Object(inst));
                }
            }
        },
        ObjectKind::Proxy(p) => {
            if let Some(t) = p.target {
                children.push(GcRoot::Object(t));
            }
            if let Some(h) = p.handler {
                children.push(GcRoot::Object(h));
            }
        }
        ObjectKind::BoxedPrimitive(v) => {
            if let Some(c) = v.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::Map(m) => {
            for &(k, v) in m.entries.iter().flatten() {
                if let Some(c) = k.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::Set(s) => {
            for &v in s.entries.iter().flatten() {
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::WeakMap(_) => live_weak_maps.push(r),
        ObjectKind::WeakSet(_) => live_weak_sets.push(r),
        ObjectKind::WeakRef(_) => live_weak_refs.push(r),
        ObjectKind::FinalizationRegistry(fr) => {
            if let Some(c) = fr.cleanup_callback.as_gc_root() {
                children.push(c);
            }
            for cell in &fr.cells {
                if let Some(c) = cell.held_value.as_gc_root() {
                    children.push(c);
                }
            }
            live_fin_regs.push(r);
        }
        ObjectKind::BuiltinIterator(it) => {
            if let Some(t) = it.target {
                if it.kind == IterKind::StringChars {
                    children.push(GcRoot::String(t));
                } else {
                    children.push(GcRoot::Object(t));
                    if matches!(
                        it.kind,
                        IterKind::MapKeys
                            | IterKind::MapValues
                            | IterKind::MapEntries
                            | IterKind::SetValues
                            | IterKind::SetEntries
                    ) {
                        pinned_collections.push(t.0);
                    }
                }
            }
        }
        ObjectKind::WrapForValidIterator { iter, next } => {
            if let Some(c) = iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = next.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::IteratorHelper(h) => {
            if let Some(c) = h.underlying_iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = h.underlying_next.as_gc_root() {
                children.push(c);
            }
            match &h.kind {
                IteratorHelperKind::Map { mapper, .. }
                | IteratorHelperKind::Filter {
                    predicate: mapper, ..
                } => {
                    if let Some(c) = mapper.as_gc_root() {
                        children.push(c);
                    }
                }
                IteratorHelperKind::FlatMap {
                    mapper,
                    inner_iter,
                    inner_next,
                    ..
                } => {
                    if let Some(c) = mapper.as_gc_root() {
                        children.push(c);
                    }
                    if let Some(c) = inner_iter.as_gc_root() {
                        children.push(c);
                    }
                    if let Some(c) = inner_next.as_gc_root() {
                        children.push(c);
                    }
                }
                IteratorHelperKind::Take { .. } | IteratorHelperKind::Drop { .. } => {}
            }
        }
        ObjectKind::Generator(g) => trace_generator_data(g, children),
        ObjectKind::AsyncFrame(f) => {
            trace_generator_data(&f.frame, children);
            if let Some(c) = f.resolve.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = f.reject.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::AsyncGenerator(ag) => {
            trace_generator_data(&ag.frame, children);
            for req in &ag.queue {
                if let Some(c) = req.value.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = req.resolve.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = req.reject.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::AsyncFromSyncIterator(it) => {
            if let Some(c) = it.sync_iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = it.sync_next.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::Promise(p) => {
            if let Some(c) = p.result.as_gc_root() {
                children.push(c);
            }
            for rx in p
                .first_fulfill
                .iter()
                .chain(p.first_reject.iter())
                .chain(p.fulfill_reactions.iter())
                .chain(p.reject_reactions.iter())
            {
                match rx.target {
                    PromiseTarget::Direct(child) => children.push(GcRoot::Object(child)),
                    PromiseTarget::Capability { resolve, reject } => {
                        if let Some(c) = resolve.as_gc_root() {
                            children.push(c);
                        }
                        if let Some(c) = reject.as_gc_root() {
                            children.push(c);
                        }
                    }
                }
                if let Some(c) = rx.handler.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::RegExp(_) => {}
        ObjectKind::RegExpStringIterator(it) => {
            children.push(GcRoot::Object(it.regexp));
            children.push(GcRoot::String(it.string));
        }
        ObjectKind::BoolCell(_)
        | ObjectKind::PromiseAllCounter(_)
        | ObjectKind::Date(_)
        | ObjectKind::SharedArrayBuffer(_)
        | ObjectKind::ShadowRealm(_)
        | ObjectKind::Temporal(_)
        | ObjectKind::WasmModule(_) => {}
        ObjectKind::ArrayBuffer(ab) => {
            if let Some(mem_ref) = ab.wasm_memory {
                children.push(GcRoot::Object(mem_ref));
            }
        }
        ObjectKind::WasmInstance(wi) => {
            children.push(GcRoot::Object(wi.mod_ref));
            for &cb in &wi.callbacks {
                if let Some(c) = cb.as_gc_root() {
                    children.push(c);
                }
            }
            children.extend(wi.deps.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::WasmMemory(m) => {
            children.push(GcRoot::Object(m.buffer));
        }
        ObjectKind::WasmTable(t) => {
            for &v in &t.elements {
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
            children.extend(t.linked_instances.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::WasmGlobal(g) => {
            if let Some(c) = g.value.as_gc_root() {
                children.push(c);
            }
            children.extend(g.linked_instances.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::DataView(dv) => {
            children.push(GcRoot::Object(dv.buffer));
        }
        ObjectKind::TypedArray(ta) => {
            children.push(GcRoot::Object(ta.buffer));
        }
        ObjectKind::Intl(intl) => {
            if let Some(bf) = intl.bound_fn_ref() {
                children.push(GcRoot::Object(bf));
            }
        }
        ObjectKind::HostObject(data) => {
            if let Some(trace_fn) = host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.trace)
            {
                let mut tracer = crate::ext::HostTracer::new(children);
                trace_fn(r, data.payload, &mut tracer);
            }
        }
        ObjectKind::PrivateName(pn) => {
            if let Some(owner) = pn.owner_ctor {
                children.push(GcRoot::Object(owner));
            }
            match &pn.kind {
                PrivateKind::Field => {}
                PrivateKind::Method(v) => {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
                PrivateKind::Accessor { get, set } => {
                    if let Some(c) = get.and_then(JsValue::as_gc_root) {
                        children.push(c);
                    }
                    if let Some(c) = set.and_then(JsValue::as_gc_root) {
                        children.push(c);
                    }
                }
            }
        }
    }
}

fn trace_generator_data(g: &GeneratorData, children: &mut Vec<GcRoot>) {
    if let Some(e) = g.saved_env {
        children.push(GcRoot::Env(e));
    }
    if let Some(e) = g.outer_env {
        children.push(GcRoot::Env(e));
    }
    if let Some(c) = g.this_val.as_gc_root() {
        children.push(c);
    }
    if let Some(c) = g.resume_val.as_gc_root() {
        children.push(c);
    }
    if let Some(c) = g.yield_val.as_gc_root() {
        children.push(c);
    }
    for &v in &g.saved_slots {
        if let Some(c) = v.as_gc_root() {
            children.push(c);
        }
    }
    for &v in &g.args {
        if let Some(c) = v.as_gc_root() {
            children.push(c);
        }
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        for slot in &self.objects.slots {
            if !slot.val.gc_live {
                continue;
            }
            match &slot.val.kind {
                ObjectKind::RegExp(re) => self.regexp.free(re.handle),
                ObjectKind::WasmModule(wm) => {
                    let _ = crate::host::host_module_unload(wm.mod_id);
                }
                ObjectKind::WasmMemory(m) => {
                    if let Some(hid) = m.host_id {
                        let _ = crate::host::host_wasm_res_free(1, hid);
                    }
                }
                ObjectKind::WasmTable(t) => {
                    if let Some(hid) = t.host_id {
                        let _ = crate::host::host_wasm_res_free(2, hid);
                    }
                }
                ObjectKind::WasmGlobal(g) => {
                    if let Some(hid) = g.host_id {
                        let _ = crate::host::host_wasm_res_free(3, hid);
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prop_slots_inline_spill_and_resize_invariants() {
        let mut s = PropSlots::new();
        assert!(s.is_inline());
        assert_eq!(s.len(), 0);

        for i in 0..INLINE_PROP_SLOTS {
            s.push(JsValue::from_number(i as f64));
        }
        assert!(s.is_inline());
        assert_eq!(s.len(), 4);
        assert_eq!(s[3].as_number(), Some(3.0));

        // 5th push spills cleanly to heap preserving all existing slots.
        s.push(JsValue::from_number(4.0));
        assert!(!s.is_inline());
        assert_eq!(s.len(), 5);
        for i in 0..5 {
            assert_eq!(s[i].as_number(), Some(i as f64));
        }
        let cloned = s.clone();
        assert!(!cloned.is_inline());
        assert_ne!(cloned.heap_ptr, s.heap_ptr);
        assert_eq!(cloned[4].as_number(), Some(4.0));

        // Resize within inline stays inline; resize past 4 spills cleanly.
        let mut r = PropSlots::from_inline1(JsValue::from_number(9.0));
        r.resize(4, JsValue::EMPTY);
        assert!(r.is_inline());
        assert_eq!(r[0].as_number(), Some(9.0));
        assert!(r[3].is_empty());
        r.resize(6, JsValue::UNDEFINED);
        assert!(!r.is_inline());
        assert_eq!(r.len(), 6);
        assert_eq!(r[0].as_number(), Some(9.0));
        assert!(r[3].is_empty());
        assert!(r[5].is_undefined());
    }

    #[test]
    fn js_array_repr_c_and_mutations() {
        let mut a = JsArray::new();
        assert!(a.is_empty());
        assert_eq!(a.elem_kind(), ARRAY_ELEM_I32);
        a.push(JsValue::from_number(10.0));
        a.push(JsValue::from_number(20.0));
        a.extend_from_slice(&[JsValue::from_number(30.0), JsValue::from_number(40.0)]);
        assert_eq!(a.elem_kind(), ARRAY_ELEM_I32);
        assert_eq!(a.len(), 4);
        assert_eq!(a.get_val(2).and_then(JsValue::as_number), Some(30.0));
        assert_eq!(a.pop().and_then(JsValue::as_number), Some(40.0));
        a.push(JsValue::from_number(1.5));
        assert_eq!(a.elem_kind(), ARRAY_ELEM_F64);
        assert_eq!(a.pop().and_then(JsValue::as_number), Some(1.5));
        a.insert(1, JsValue::from_number(15.0));
        assert_eq!(a.elem_kind(), ARRAY_ELEM_BOXED);
        assert_eq!(a.get_val(1).and_then(JsValue::as_number), Some(15.0));
        assert_eq!(a.remove(1).as_number(), Some(15.0));
        let b = a.clone();
        assert_ne!(a.ptr, b.ptr);
        assert_eq!(b.len(), 3);
        a.resize(5, JsValue::EMPTY);
        assert_eq!(a.len(), 5);
        assert!(a.get_val(4).unwrap().is_empty());
        a.truncate(2);
        assert_eq!(a.len(), 2);
        a.clear();
        assert!(a.is_empty());

        // Verify `#[repr(C, u8)] ObjectKind::Array` byte offset matches payload union alignment.
        let obj = JsObject::new_array(None, vec![JsValue::from_number(7.0)]);
        let base = (&raw const obj).cast::<u8>() as usize;
        let kind_off = (&raw const obj.kind).cast::<u8>() as usize - base;
        if let ObjectKind::Array(ref arr) = obj.kind {
            let ptr_off = (&raw const arr.ptr).cast::<u8>() as usize - base;
            let len_off = (&raw const arr.len).cast::<u8>() as usize - base;
            let elem_kind_off = (&raw const arr.elem_kind).cast::<u8>() as usize - base;
            assert_eq!(ptr_off, kind_off + std::mem::align_of::<ObjectKind>());
            assert_eq!(len_off, ptr_off + std::mem::size_of::<*mut u8>());
            assert_eq!(elem_kind_off, len_off + 2 * std::mem::size_of::<usize>());
        } else {
            panic!("expected ObjectKind::Array");
        }
    }
}
