//! Heap object representations (`JsObject`, `ObjectKind`, `JsFunction`, `JsEnv`,
//! `PropSlots`, and built-in internal slot payloads).

use std::collections::VecDeque;

use crate::fxhash::{FxHashMap, FxHashSet};
use crate::value::{GcRef, JsValue, ShapeId, SymId};

use crate::gc::array::{JsArray, JsSlotVec};
use crate::gc::native_fn::NativeFn;
use crate::gc::shape::{DictProps, ShapeProp, ShapeTable};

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
    pub const FLAG_USES_NEW_TARGET: u8 = 1 << 7;
    /// Bitmask of flags that disqualify a function from the inline `call_indirect` fast path.
    pub const FLAG_SLOW_CALL_MASK: u8 = Self::FLAG_GENERATOR
        | Self::FLAG_ASYNC
        | Self::FLAG_HAS_DIRECT_EVAL
        | Self::FLAG_LAZY
        | Self::FLAG_USES_NEW_TARGET;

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

    #[inline]
    pub fn uses_new_target(self) -> bool {
        (self.flags & Self::FLAG_USES_NEW_TARGET) != 0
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
    /// Tier-0 bytecode function (cold scripts, `eval`, or cold lazy functions).
    Bytecode(Box<crate::vm::BytecodeFnData>),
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

/// Compact VM async execution context snapshot captured when scheduling an
/// async continuation and restored around its invocation.
///
/// Matches V8 `AsyncContextFrame` / TC39 `AsyncContext`: a single GC-traced
/// `JsValue` (`UNDEFINED` when empty) paired with lightweight causal IDs.
#[derive(Clone, Copy, Debug)]
pub struct AsyncContextSnapshot {
    pub context: JsValue,
    pub async_id: u64,
    pub trigger_async_id: u64,
}

impl Default for AsyncContextSnapshot {
    #[inline]
    fn default() -> Self {
        Self {
            context: JsValue::UNDEFINED,
            async_id: 1,
            trigger_async_id: 0,
        }
    }
}

/// Per-`Runtime` active async context register, GC-rooted saved stack across
/// nested callback invocations, and monotonic async ID counter.
#[derive(Clone, Debug)]
pub struct AsyncContextState {
    pub current: AsyncContextSnapshot,
    pub saved: Vec<AsyncContextSnapshot>,
    pub next_id: u64,
}

impl AsyncContextState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            current: AsyncContextSnapshot {
                context: JsValue::UNDEFINED,
                async_id: 1,
                trigger_async_id: 0,
            },
            saved: Vec::new(),
            next_id: 2,
        }
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(2);
        id
    }
}

impl Default for AsyncContextState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Reaction record registered on a `Promise` via `.then()`.
#[derive(Clone, Copy, Debug)]
pub struct PromiseReaction {
    /// Child promise capability or direct built-in child `Promise`.
    pub target: PromiseTarget,
    /// `onFulfilled` / `onRejected` callback (`JsValue::UNDEFINED` for identity/thrower).
    pub handler: JsValue,
    pub is_fulfill: bool,
    /// Captured VM async context from the `.then()` / `await` attachment site.
    pub async_ctx: AsyncContextSnapshot,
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
///
/// Discriminants `0..=8` are the 9 hot numeric kinds handled directly by the
/// inline WASM TypedArray load/store helpers (`br_table` over `0..=8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypedArrayKind {
    Int8 = 0,
    Uint8 = 1,
    Uint8Clamped = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Float32 = 7,
    Float64 = 8,
    Float16 = 9,
    BigInt64 = 10,
    BigUint64 = 11,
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

/// Backing byte storage for [`ArrayBufferData`].
///
/// Ordinary JS `ArrayBuffer`s own a heap `Vec<u8>`. On native x86-64, buffers
/// backing a `WebAssembly.Memory` point directly into `shoken::Store`'s fixed
/// 8 GiB virtual `LinearMemory` reservation (`External`) for zero-copy views.
#[derive(Debug)]
pub enum AbBytes {
    Owned(Vec<u8>),
    /// Zero-copy view into a live `shoken::Store` `LinearMemory`.
    /// Lifetime is anchored by `ArrayBufferData::wasm_memory` (which GC-roots
    /// the owning `WebAssembly.Memory`) and detached before `memory.grow` or free.
    External {
        ptr: *mut u8,
        len: usize,
    },
}

impl Default for AbBytes {
    #[inline]
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl Clone for AbBytes {
    fn clone(&self) -> Self {
        Self::Owned(self.as_slice().to_vec())
    }
}

impl From<Vec<u8>> for AbBytes {
    #[inline]
    fn from(v: Vec<u8>) -> Self {
        Self::Owned(v)
    }
}

impl AbBytes {
    #[inline]
    pub fn is_external(&self) -> bool {
        matches!(self, Self::External { .. })
    }

    #[inline]
    pub fn as_owned_mut(&mut self) -> Option<&mut Vec<u8>> {
        match self {
            Self::Owned(v) => Some(v),
            Self::External { .. } => None,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match *self {
            Self::Owned(ref v) => v.as_slice(),
            Self::External { ptr, len } => {
                if len == 0 {
                    &[]
                } else {
                    // SAFETY: `ptr..ptr+len` is the committed linear memory of
                    // the live `WebAssembly.Memory` pinned by `wasm_memory`.
                    unsafe { std::slice::from_raw_parts(ptr, len) }
                }
            }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match *self {
            Self::Owned(ref mut v) => v.as_mut_slice(),
            Self::External { ptr, len } => {
                if len == 0 {
                    &mut []
                } else {
                    // SAFETY: `ptr..ptr+len` is the committed linear memory of
                    // the live `WebAssembly.Memory`, accessed exclusively while
                    // JS holds `&mut Runtime` (no concurrent Wasm execution).
                    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
                }
            }
        }
    }

    #[inline]
    pub fn try_reserve_exact(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        match self {
            Self::Owned(v) => v.try_reserve_exact(additional),
            Self::External { .. } => Ok(()),
        }
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, value: u8) {
        if let Self::Owned(v) = self {
            v.resize(new_len, value);
        }
    }

    #[inline]
    pub fn take_owned_vec(&mut self) -> Vec<u8> {
        match std::mem::take(self) {
            Self::Owned(v) => v,
            Self::External { ptr, len } => {
                if len == 0 {
                    Vec::new()
                } else {
                    // SAFETY: `ptr..ptr+len` is committed linear memory.
                    unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
                }
            }
        }
    }
}

impl std::ops::Deref for AbBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AbBytes {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// Backing byte buffer for ES6/ES2024 `ArrayBuffer` (fixed or resizable).
#[derive(Clone, Debug)]
pub struct ArrayBufferData {
    pub data: AbBytes,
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

/// Internal slots of an ES6/ES2024 integer-indexed `%TypedArray%` view,
/// stored inline in [`ObjectKind::TypedArray`] so compiled WASM element
/// loads/stores read `data_ptr`, `live_len`, and `kind` at fixed offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TypedArrayData {
    /// Cached direct pointer to element 0 (`buf_ptr + byte_offset`), or null
    /// when detached, empty, or out-of-bounds. Refreshed on every buffer
    /// detach, resize, or grow via `Heap::sync_typed_array_views`.
    pub data_ptr: *mut u8,
    /// Cached live element count (`0` when detached or out-of-bounds).
    pub live_len: u32,
    pub buffer: GcRef,
    pub byte_offset: usize,
    pub length: usize,
    pub kind: TypedArrayKind,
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
    TypedArray(TypedArrayData) = 6,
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
    #[cfg(target_arch = "wasm32")]
    assert!(std::mem::size_of::<ObjectKind>() <= 40);
    #[cfg(not(target_arch = "wasm32"))]
    assert!(std::mem::size_of::<ObjectKind>() <= 48);
};

/// Compile-time layout constants shared with compiled inline polymorphic
/// property IC, dense array, `Math`, `JsEnv`, `String`, and fast-call paths
/// (derived directly via `offset_of!` / `align_of!` on the active target, or
/// exact `wasm32` target offsets when host-cross-compiling with `precompile`).
#[cfg(not(all(not(target_arch = "wasm32"), feature = "precompile")))]
mod layout_offs {
    use super::{
        CompiledFnData, JsArray, JsEnv, JsFunction, JsObject, ObjectKind, PropSlots, TypedArrayData,
    };
    pub const RT_OFF_IC_TABLE_PTR: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_ic_ptrs) as u32;
    pub const RT_OFF_FAST_MATH_VALID: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_math_valid) as u32;
    pub const RT_OFF_CALL_DEPTH: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, call_depth) as u32;
    pub const RT_OFF_FAST_CALL_DISABLED: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_call_disabled) as u32;
    pub const RT_OFF_GLOBAL_OBJ: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, global_obj) as u32;
    pub const RT_OFF_PROTO_EPOCH: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, proto_epoch) as u32;
    pub const RT_OFF_FAST_ARRAY_PROTO: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_array_proto) as u32;
    pub const RT_OFF_FAST_STRING_VALID: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_string_valid) as u32;
    pub const RT_OFF_FAST_MAP_PROTO: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_map_proto) as u32;
    pub const RT_OFF_FAST_SET_PROTO: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_set_proto) as u32;
    pub const RT_OFF_FAST_PROMISE_PROTO: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_promise_proto) as u32;
    pub const RT_OFF_GLOBAL_LEX_PTR: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, global_lex_ptr) as u32;
    pub const RT_OFF_GLOBAL_LEX_LEN: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, global_lex_len) as u32;
    pub const RT_OFF_FAST_TA_VALID: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_ta_valid) as u32;
    pub const RT_OFF_FAST_MATH_IMUL_FN: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, fast_math_imul_fn) as u32;
    pub const RT_OFF_SCRIPT_FAST_OK_PTR: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, script_fast_ok_ptr) as u32;
    pub const RT_OFF_FUNC_TABLE_PTR: u32 =
        std::mem::offset_of!(crate::runtime::Runtime, func_table_ptr) as u32;
    pub const RT_OFF_OBJECTS_PTR: u32 = (std::mem::offset_of!(crate::runtime::Runtime, heap)
        + std::mem::offset_of!(crate::gc::Heap, objects))
        as u32;
    pub const RT_OFF_ENVS_PTR: u32 = (std::mem::offset_of!(crate::runtime::Runtime, heap)
        + std::mem::offset_of!(crate::gc::Heap, envs)) as u32;
    pub const RT_OFF_STRINGS_PTR: u32 = (std::mem::offset_of!(crate::runtime::Runtime, heap)
        + std::mem::offset_of!(crate::gc::Heap, strings))
        as u32;
    #[cfg(target_arch = "wasm32")]
    pub const OBJ_SLOT_SHIFT: u32 = 7;
    #[cfg(not(target_arch = "wasm32"))]
    pub const OBJ_SLOT_SHIFT: u32 = 8;
    pub const OBJ_OFF_SHAPE: u32 = std::mem::offset_of!(JsObject, shape) as u32;
    pub const OBJ_OFF_IS_PROTO: u32 = std::mem::offset_of!(JsObject, is_proto) as u32;
    pub const OBJ_OFF_FLAGS_U32: u32 = std::mem::offset_of!(JsObject, is_proto) as u32;
    pub const OBJ_OFF_EXTENSIBLE: u32 = std::mem::offset_of!(JsObject, extensible) as u32;
    pub const OBJ_OFF_FROZEN_ELEMENTS: u32 = std::mem::offset_of!(JsObject, frozen_elements) as u32;
    pub const OBJ_OFF_SLOTS_HEAP_PTR: u32 =
        (std::mem::offset_of!(JsObject, slots) + std::mem::offset_of!(PropSlots, heap_ptr)) as u32;
    pub const OBJ_OFF_SLOTS_LEN: u32 =
        (std::mem::offset_of!(JsObject, slots) + std::mem::offset_of!(PropSlots, len)) as u32;
    pub const OBJ_OFF_SLOTS_INLINE: u32 =
        (std::mem::offset_of!(JsObject, slots) + std::mem::offset_of!(PropSlots, inline)) as u32;
    pub const OBJ_OFF_KIND_TAG: u32 = std::mem::offset_of!(JsObject, kind) as u32;
    const OBJ_KIND_PAYLOAD_OFF: usize =
        std::mem::offset_of!(JsObject, kind) + std::mem::align_of::<ObjectKind>();
    pub const OBJ_OFF_ARRAY_PTR: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(JsArray, ptr)) as u32;
    pub const OBJ_OFF_ARRAY_LEN: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(JsArray, len)) as u32;
    pub const OBJ_OFF_ARRAY_CAP: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(JsArray, cap)) as u32;
    pub const OBJ_OFF_ARRAY_ELEM_KIND: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(JsArray, elem_kind)) as u32;
    pub const OBJ_OFF_TA_DATA_PTR: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(TypedArrayData, data_ptr)) as u32;
    pub const OBJ_OFF_TA_LIVE_LEN: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(TypedArrayData, live_len)) as u32;
    pub const OBJ_OFF_TA_KIND: u32 =
        (OBJ_KIND_PAYLOAD_OFF + std::mem::offset_of!(TypedArrayData, kind)) as u32;
    pub const OBJ_OFF_FUNC_TAG: u32 = OBJ_KIND_PAYLOAD_OFF as u32;
    const OBJ_FN_PAYLOAD_OFF: usize = OBJ_KIND_PAYLOAD_OFF + std::mem::align_of::<JsFunction>();
    pub const OBJ_OFF_FN_SCRIPT_ID: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, script_id)) as u32;
    pub const OBJ_OFF_FN_TABLE_SLOT: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, table_slot)) as u32;
    pub const OBJ_OFF_FN_ENV_RAW: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, env_raw)) as u32;
    pub const OBJ_OFF_FN_FAST_TABLE_SLOT: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, fast_table_slot)) as u32;
    pub const OBJ_OFF_FN_FAST_ARITY: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, fast_arity)) as u32;
    pub const OBJ_OFF_FN_FLAGS: u32 =
        (OBJ_FN_PAYLOAD_OFF + std::mem::offset_of!(CompiledFnData, flags)) as u32;
    pub const OBJ_OFF_PROTO_RAW: u32 = std::mem::offset_of!(JsObject, proto_raw) as u32;
    pub const OBJ_OFF_GC_BARRIER: u32 = std::mem::offset_of!(JsObject, gc_barrier) as u32;
    #[cfg(target_arch = "wasm32")]
    pub const ENV_SLOT_SHIFT: u32 = 6;
    #[cfg(not(target_arch = "wasm32"))]
    pub const ENV_SLOT_SHIFT: u32 = 7;
    pub const ENV_OFF_SLOTS_PTR: u32 =
        (std::mem::offset_of!(JsEnv, slots) + std::mem::offset_of!(super::JsSlotVec, ptr)) as u32;
    pub const ENV_OFF_GC_BARRIER: u32 = std::mem::offset_of!(JsEnv, gc_barrier) as u32;
    #[cfg(target_arch = "wasm32")]
    pub const STR_SLOT_SHIFT: u32 = 5;
    #[cfg(not(target_arch = "wasm32"))]
    pub const STR_SLOT_SHIFT: u32 = 6;
    pub const STR_OFF_PTR: u32 = 0;
    pub const STR_OFF_LEN: u32 = std::mem::size_of::<usize>() as u32;
    pub const STR_OFF_IS_UTF16: u32 = (std::mem::size_of::<usize>() + 4) as u32;
}

#[cfg(all(not(target_arch = "wasm32"), feature = "precompile"))]
mod layout_offs {
    pub const RT_OFF_IC_TABLE_PTR: u32 = 12;
    pub const RT_OFF_FAST_MATH_VALID: u32 = 16;
    pub const RT_OFF_CALL_DEPTH: u32 = 20;
    pub const RT_OFF_FAST_CALL_DISABLED: u32 = 24;
    pub const RT_OFF_GLOBAL_OBJ: u32 = 28;
    pub const RT_OFF_PROTO_EPOCH: u32 = 32;
    pub const RT_OFF_FAST_ARRAY_PROTO: u32 = 36;
    pub const RT_OFF_FAST_STRING_VALID: u32 = 40;
    pub const RT_OFF_FAST_MAP_PROTO: u32 = 44;
    pub const RT_OFF_FAST_SET_PROTO: u32 = 48;
    pub const RT_OFF_FAST_PROMISE_PROTO: u32 = 52;
    pub const RT_OFF_GLOBAL_LEX_PTR: u32 = 56;
    pub const RT_OFF_GLOBAL_LEX_LEN: u32 = 60;
    pub const RT_OFF_FAST_TA_VALID: u32 = 64;
    pub const RT_OFF_FAST_MATH_IMUL_FN: u32 = 68;
    pub const RT_OFF_SCRIPT_FAST_OK_PTR: u32 = 72;
    pub const RT_OFF_FUNC_TABLE_PTR: u32 = 76;
    pub const RT_OFF_OBJECTS_PTR: u32 = 80;
    pub const RT_OFF_ENVS_PTR: u32 = 112;
    pub const RT_OFF_STRINGS_PTR: u32 = 144;
    pub const OBJ_SLOT_SHIFT: u32 = 7;
    pub const OBJ_OFF_SHAPE: u32 = 0;
    pub const OBJ_OFF_IS_PROTO: u32 = 4;
    pub const OBJ_OFF_FLAGS_U32: u32 = 4;
    pub const OBJ_OFF_EXTENSIBLE: u32 = 5;
    pub const OBJ_OFF_FROZEN_ELEMENTS: u32 = 7;
    pub const OBJ_OFF_SLOTS_HEAP_PTR: u32 = 8;
    pub const OBJ_OFF_SLOTS_LEN: u32 = 12;
    pub const OBJ_OFF_SLOTS_INLINE: u32 = 16;
    pub const OBJ_OFF_KIND_TAG: u32 = 64;
    pub const OBJ_OFF_ARRAY_PTR: u32 = 72;
    pub const OBJ_OFF_ARRAY_LEN: u32 = 76;
    pub const OBJ_OFF_ARRAY_CAP: u32 = 80;
    pub const OBJ_OFF_ARRAY_ELEM_KIND: u32 = 84;
    pub const OBJ_OFF_TA_DATA_PTR: u32 = 72;
    pub const OBJ_OFF_TA_LIVE_LEN: u32 = 76;
    pub const OBJ_OFF_TA_KIND: u32 = 92;
    pub const OBJ_OFF_FUNC_TAG: u32 = 72;
    pub const OBJ_OFF_FN_SCRIPT_ID: u32 = 80;
    pub const OBJ_OFF_FN_TABLE_SLOT: u32 = 84;
    pub const OBJ_OFF_FN_ENV_RAW: u32 = 88;
    pub const OBJ_OFF_FN_FAST_TABLE_SLOT: u32 = 92;
    pub const OBJ_OFF_FN_FAST_ARITY: u32 = 98;
    pub const OBJ_OFF_FN_FLAGS: u32 = 99;
    pub const OBJ_OFF_PROTO_RAW: u32 = 104;
    pub const OBJ_OFF_GC_BARRIER: u32 = 120;
    pub const ENV_SLOT_SHIFT: u32 = 6;
    pub const ENV_OFF_SLOTS_PTR: u32 = 0;
    pub const ENV_OFF_GC_BARRIER: u32 = 36;
    pub const STR_SLOT_SHIFT: u32 = 5;
    pub const STR_OFF_PTR: u32 = 0;
    pub const STR_OFF_LEN: u32 = 4;
    pub const STR_OFF_IS_UTF16: u32 = 8;
}

pub use layout_offs::{
    ENV_OFF_GC_BARRIER, ENV_OFF_SLOTS_PTR, ENV_SLOT_SHIFT, OBJ_OFF_ARRAY_CAP,
    OBJ_OFF_ARRAY_ELEM_KIND, OBJ_OFF_ARRAY_LEN, OBJ_OFF_ARRAY_PTR, OBJ_OFF_EXTENSIBLE,
    OBJ_OFF_FLAGS_U32, OBJ_OFF_FN_ENV_RAW, OBJ_OFF_FN_FAST_ARITY, OBJ_OFF_FN_FAST_TABLE_SLOT,
    OBJ_OFF_FN_FLAGS, OBJ_OFF_FN_SCRIPT_ID, OBJ_OFF_FN_TABLE_SLOT, OBJ_OFF_FROZEN_ELEMENTS,
    OBJ_OFF_FUNC_TAG, OBJ_OFF_GC_BARRIER, OBJ_OFF_IS_PROTO, OBJ_OFF_KIND_TAG, OBJ_OFF_PROTO_RAW,
    OBJ_OFF_SHAPE, OBJ_OFF_SLOTS_HEAP_PTR, OBJ_OFF_SLOTS_INLINE, OBJ_OFF_SLOTS_LEN,
    OBJ_OFF_TA_DATA_PTR, OBJ_OFF_TA_KIND, OBJ_OFF_TA_LIVE_LEN, OBJ_SLOT_SHIFT, RT_OFF_CALL_DEPTH,
    RT_OFF_ENVS_PTR, RT_OFF_FAST_ARRAY_PROTO, RT_OFF_FAST_CALL_DISABLED, RT_OFF_FAST_MAP_PROTO,
    RT_OFF_FAST_MATH_IMUL_FN, RT_OFF_FAST_MATH_VALID, RT_OFF_FAST_PROMISE_PROTO,
    RT_OFF_FAST_SET_PROTO, RT_OFF_FAST_STRING_VALID, RT_OFF_FAST_TA_VALID, RT_OFF_FUNC_TABLE_PTR,
    RT_OFF_GLOBAL_LEX_LEN, RT_OFF_GLOBAL_LEX_PTR, RT_OFF_GLOBAL_OBJ, RT_OFF_IC_TABLE_PTR,
    RT_OFF_OBJECTS_PTR, RT_OFF_PROTO_EPOCH, RT_OFF_SCRIPT_FAST_OK_PTR, RT_OFF_STRINGS_PTR,
    STR_OFF_IS_UTF16, STR_OFF_LEN, STR_OFF_PTR, STR_SLOT_SHIFT,
};

pub const FAST_BUILTIN_INVALID: u32 = u32::MAX - 1;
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

pub const OBJ_FLAGS_WRITABLE_ARRAY: u32 = 0x0000_0100;
pub const OBJ_KIND_ARRAY: u32 = 1;
pub const OBJ_KIND_FUNCTION: u32 = 2;
pub const OBJ_KIND_MAP: u32 = 3;
pub const OBJ_KIND_SET: u32 = 4;
pub const OBJ_KIND_PROMISE: u32 = 5;
pub const OBJ_KIND_TYPED_ARRAY: u32 = 6;
/// Maximum `ObjectKind` discriminant eligible for prototype-chain property IC
/// (`Ordinary=0, Array=1, Function=2, Map=3, Set=4, Promise=5, TypedArray=6`).
pub const OBJ_KIND_MAX_PROTO_CACHEABLE: u32 = 6;
pub const FUNC_TAG_COMPILED: u32 = 0;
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
/// High bit set on `FastIcEntry::proto_ref` for null-prototype receiver-pinned
/// entries (such as ES module namespace `ModuleGetter` bindings), distinguishing
/// exact receiver `GcRef` keys from prototype `GcRef` keys.
pub const FAST_IC_NS_RECEIVER_BIT: u32 = 0x8000_0000;
pub const FAST_IC_KIND_OWN_DATA: u32 = 0;
pub const FAST_IC_KIND_PROTO_DATA: u32 = 1;
pub const FAST_IC_KIND_PROTO_GETTER: u32 = 2;
pub const FAST_IC_KIND_MODULE_GETTER: u32 = 3;
pub const FAST_IC_KIND_SET_TRANSITION: u32 = 4;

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
    pub heap_ptr: usize,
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
                heap.as_ptr() as usize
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
            let heap_ptr = heap.as_ptr() as usize;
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
            self.heap_ptr = v.as_ptr() as usize;
            self.len = v.len() as u32;
            self.heap = v;
        } else {
            self.heap.push(val);
            self.heap_ptr = self.heap.as_ptr() as usize;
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
            self.heap_ptr = v.as_ptr() as usize;
            self.len = v.len() as u32;
            self.heap = v;
        } else if new_len == 0 {
            self.heap.clear();
            self.heap_ptr = 0;
            self.len = 0;
        } else {
            self.heap.resize(new_len, fill);
            self.heap_ptr = self.heap.as_ptr() as usize;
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
    /// True once this object has survived at least one collection (tenured).
    pub(crate) gc_old: bool,
    /// `1` when this object is tenured (`gc_old`) and not yet recorded in the
    /// generational remembered set; `0` when young or already remembered.
    pub(crate) gc_barrier: u8,
}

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
            gc_old: false,
            gc_barrier: 0,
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
            gc_old: false,
            gc_barrier: 0,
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
            gc_old: false,
            gc_barrier: 0,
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
    pub(crate) gc_old: bool,
    pub(crate) gc_barrier: u8,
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
            gc_old: false,
            gc_barrier: 0,
        }
    }

    #[inline]
    pub(super) fn dead_empty() -> Self {
        Self {
            slots: JsSlotVec::new(),
            parent: None,
            names: Vec::new(),
            is_var_env: false,
            gc_live: false,
            gc_marked: false,
            gc_old: false,
            gc_barrier: 0,
        }
    }
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "precompile")))]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(align_of::<ObjectKind>() == 8);
    assert!(align_of::<JsFunction>() == 8);
    assert!(offset_of!(JsArray, ptr) == 0);
    assert!(offset_of!(JsObject, is_proto) == OBJ_OFF_FLAGS_U32 as usize);
    assert!(offset_of!(JsObject, extensible) == OBJ_OFF_FLAGS_U32 as usize + 1);
    assert!(offset_of!(JsObject, sealed_elements) == OBJ_OFF_FLAGS_U32 as usize + 2);
    assert!(offset_of!(JsObject, frozen_elements) == OBJ_OFF_FLAGS_U32 as usize + 3);
    assert!(size_of::<JsObject>() <= (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<JsEnv>() <= (1usize << ENV_SLOT_SHIFT));
};

#[cfg(target_arch = "wasm32")]
const _: () = {
    assert!(RT_OFF_IC_TABLE_PTR == 12);
    assert!(RT_OFF_SCRIPT_FAST_OK_PTR == 72);
    assert!(RT_OFF_FUNC_TABLE_PTR == 76);
    assert!(RT_OFF_OBJECTS_PTR == 80);
    assert!(RT_OFF_ENVS_PTR == 112);
    assert!(RT_OFF_STRINGS_PTR == 144);
    assert!(OBJ_OFF_GC_BARRIER == 120);
    assert!(ENV_OFF_GC_BARRIER == 36);
};
