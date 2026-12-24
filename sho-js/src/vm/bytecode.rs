//! Compact Tier-0 bytecode representation for cold scripts, `eval()`, and
//! cold lazily-parsed functions.

use std::cell::Cell;
use std::rc::Rc;

use crate::value::{GcRef, JsValue, ShapeId, SymId};

/// Call/backedge hotness threshold at which a lazy Tier-0 bytecode function
/// promotes to dynamic WASM compilation (`delazify_function`).
pub const TIER0_TIERUP_HOTNESS: u32 = 128;

/// Weight charged per function call toward `TIER0_TIERUP_HOTNESS`
/// (8 calls with no loops -> promotes to WASM).
pub const TIER0_CALL_WEIGHT: u32 = 16;

/// Heap payload for [`crate::gc::JsFunction::Bytecode`].
#[derive(Clone, Debug)]
pub struct BytecodeFnData {
    pub module: Rc<BytecodeModule>,
    pub func_idx: u32,
    pub env: Option<GcRef>,
    /// `(parent_script_id, lazy_idx)` when this function was delazified from a
    /// lazy entry and can promote to WASM once hot.
    pub parent_lazy: Option<(u32, u32)>,
    pub name: SymId,
    pub arity: u16,
    pub is_strict: bool,
    pub is_arrow: bool,
    pub is_constructor: bool,
}

/// Descriptor used by `Op::MakeLazyClosure` to instantiate a `FLAG_LAZY`
/// [`crate::gc::JsFunction::Compiled`] closure pointing back to a parent script.
#[derive(Clone, Copy, Debug)]
pub struct LazyClosureDesc {
    pub script_id: u32,
    pub lazy_idx: u32,
    pub arity: u16,
    pub flags: u8,
    pub name_sym: SymId,
    pub name_str_idx: u16,
}

/// Shared constant pool and compiled function table for a Tier-0 bytecode unit.
#[derive(Debug)]
pub struct BytecodeModule {
    /// Non-GC constant values (`f64`, `Int50`, etc.).
    pub const_vals: Vec<JsValue>,
    /// GC-traced constant strings (including function names).
    pub const_strings: Vec<GcRef>,
    /// Interned property / identifier symbols.
    pub const_syms: Vec<SymId>,
    /// Pre-built object literal `ShapeId` templates.
    pub const_shapes: Vec<ShapeId>,
    /// Lexical environment slot name/const metadata for `JsEnv` creation.
    pub env_metas: Vec<Vec<(SymId, bool)>>,
    /// Lazy closure descriptors referencing the parent `CompiledScript`.
    pub lazy_descs: Vec<LazyClosureDesc>,
    /// Owning `CompiledScript` id kept alive whenever `lazy_descs` is non-empty
    /// so eager Tier-0 closures executing `Op::MakeLazyClosure` never observe
    /// an unloaded or reused parent script slot.
    pub lazy_owner_script_id: Option<u32>,
    /// Compiled functions (`funcs[0]` is the script/eval/lazy entry).
    pub funcs: Vec<BytecodeFn>,
}

/// Single compiled Tier-0 bytecode function or script entry.
#[derive(Debug)]
pub struct BytecodeFn {
    pub name_sym: SymId,
    pub name_str_idx: u16,
    pub arity: u16,
    pub param_count: u16,
    pub num_locals: u16,
    pub is_strict: bool,
    pub is_arrow: bool,
    pub is_constructor: bool,
    /// True for script / `eval` top-level entries (returns completion value in local 0).
    pub is_script_entry: bool,
    /// True if this function allocates a `JsEnv` frame on entry.
    pub has_own_env: bool,
    /// Index into `BytecodeModule::env_metas` when `has_own_env` is true.
    pub env_meta_idx: u16,
    /// Parameter bindings stored into the function's own `JsEnv`: `(param_idx, env_slot)`.
    pub captured_params: Vec<(u16, u16)>,
    /// Uncaptured parameter bindings stored into local slots: `(param_idx, local_slot)`.
    pub local_params: Vec<(u16, u16)>,
    /// Initial value for each local slot (`true` = `V_EMPTY` TDZ, `false` = `V_UNDEFINED`).
    pub local_tdz: Vec<bool>,
    pub code: Vec<Op>,
    /// Optional `(script_id, lazy_idx)` enabling hot eager Tier-0 closures
    /// created via `Op::MakeClosure` to promote to compiled WASM on demand.
    pub parent_lazy: Option<(u32, u32)>,
    /// Execution hotness counter incremented on calls and loop backedges.
    pub hotness: Cell<u32>,
    /// Set to `true` after a failed WASM promotion (e.g. missing `CODE_LOAD`
    /// or exhausted dynamic-code quota) so calls keep executing in Tier-0
    /// without throwing or retrying compilation.
    pub promotion_failed: Cell<bool>,
    /// Per-function runtime type/call/property/element feedback collected in Tier-0.
    pub feedback: std::cell::RefCell<crate::feedback::FunctionFeedback>,
}

/// Compact stack-machine Tier-0 bytecode opcode.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    // --- Constants & stack ---
    Undef,
    Null,
    True,
    False,
    Int(i32),
    ConstVal(u16),
    ConstStr(u16),
    Pop,
    Dup,
    /// Duplicates top 2 stack values: `[a, b] -> [a, b, a, b]`.
    Dup2,
    /// Swaps top 2 stack values: `[a, b] -> [b, a]`.
    Swap,

    // --- Locals & `this` ---
    GetLocal(u16),
    /// Pops value, stores into local (TDZ-checked), and pushes value back? No:
    /// `SetLocal` peeks TOS and stores into local (keeping value on stack).
    SetLocal(u16),
    /// Peeks TOS and initializes local without TDZ check (for `let`/`const` init & completion).
    InitLocal(u16),
    /// Resets a block-scoped local back to TDZ (`V_EMPTY`) on block re-entry inside loops.
    ResetLocalTdz(u16),
    GetThis,

    // --- Lexical closure environments ---
    GetEnv {
        hops: u16,
        slot: u16,
    },
    /// Peeks TOS, checks TDZ/const, stores into env slot (with GC write barrier).
    SetEnv {
        hops: u16,
        slot: u16,
        is_const: bool,
    },
    /// Peeks TOS and writes `cur_env.slots[slot]` without TDZ/const checks.
    InitEnv(u16),
    /// Direct-eval dynamic lookup walking `cur_env` chain -> global lex -> global obj.
    EnvOrGlobalGet(u16),
    /// Direct-eval dynamic assignment (peeks TOS) walking `cur_env` -> global lex -> global obj.
    EnvOrGlobalSet(u16),
    /// Direct-eval `typeof ident` (never throws `ReferenceError`).
    EnvOrGlobalTypeof(u16),

    // --- Globals ---
    GetGlobal(u16),
    /// Peeks TOS, writes global lex or global obj.
    SetGlobal(u16),
    /// Declares a top-level global `let`/`const` in TDZ (`V_EMPTY`) before script execution.
    DeclareGlobalLex {
        sym: u16,
        is_const: bool,
    },
    /// Declares and initializes a top-level global `let`/`const` (peeks TOS).
    InitGlobalLex {
        sym: u16,
        is_const: bool,
    },
    /// Declares a top-level global `var` property (configurable = `is_eval`).
    DeclareGlobalVar {
        sym: u16,
        configurable: bool,
    },
    TypeofGlobal(u16),

    // --- Closures ---
    MakeClosure(u16),
    MakeLazyClosure(u16),
    /// ES6 NamedEvaluation: peeks TOS and sets anonymous function `name` to `const_syms[u16]`.
    SetFnName(u16),

    // --- Objects & arrays ---
    NewObject,
    NewObjectShape {
        shape_idx: u16,
        count: u16,
    },
    NewArray(u16),
    GetProp(u16),
    /// Stack: `[obj, val] -> [val]`.
    SetProp(u16),
    /// Stack: `[obj, key] -> [val]`.
    GetElem,
    /// Stack: `[obj, key, val] -> [val]`.
    SetElem,

    // --- Operators ---
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    Eq,
    Neq,
    StrictEq,
    StrictNeq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    Instanceof,
    Neg,
    Pos,
    Not,
    BitNot,
    Typeof,
    Void,
    ToNumeric,
    IncNum,
    DecNum,
    /// Pops `count` values, converts each to string, and concatenates.
    ConcatStrings(u16),

    // --- Control flow ---
    Jump(u32),
    JumpIfFalse(u32),
    JumpIfTrue(u32),
    JumpIfFalseKeep(u32),
    JumpIfTrueKeep(u32),
    JumpIfNotNullishKeep(u32),
    Backedge(u32),
    Return,

    // --- Calls ---
    /// Stack: `[callee, a0..a_{argc-1}] -> [ret]`.
    Call(u16),
    /// Stack: `[recv, callee, a0..a_{argc-1}] -> [ret]`.
    CallWithThis(u16),
    /// Stack: `[callee, a0..a_{argc-1}] -> [obj]`.
    New(u16),
}
