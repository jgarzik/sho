//! Compact flat-arena typed expression IR for the JS-to-WASM compiler.
//!
//! Lowers an AST [`Expr`] subtree once into a contiguous flat arena of
//! [`IrNode`] entries with bottom-up constant folding, single-pass variable
//! resolution, and single-pass static type/effect flags (`CANNOT_GC`,
//! `PURE_NUMBER`, `UNBOXED_INT`, `DEFINITELY_NUMBER`, `HAS_F64_HINT`,
//! `CONST_LOCAL`).
//!
//! Eliminates the repeated O(N^2) recursive AST predicate walks and allows the
//! single [`ValRepr`]-polymorphic emitter in `ir_emit/` to handle every
//! `ast::Expr` across register, boolean, discard, and `ShadowStack` slot modes.

use crate::abi::{
    BINOP_ADD, BINOP_BIT_AND, BINOP_BIT_OR, BINOP_BIT_XOR, BINOP_DIV, BINOP_EQ, BINOP_GE, BINOP_GT,
    BINOP_IN, BINOP_INSTANCEOF, BINOP_LE, BINOP_LT, BINOP_MOD, BINOP_MUL, BINOP_NEQ, BINOP_POW,
    BINOP_SHL, BINOP_SHR, BINOP_STRICT_EQ, BINOP_STRICT_NEQ, BINOP_SUB, BINOP_USHR,
};
use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, ClassNode, Expr, FuncNode, LogicOp,
    MemberProp, ObjProp, Pattern, UnaryOp, UpdateOp,
};
use crate::js_string::JsString;
use crate::value::{JsValue, to_int32, to_uint32};

use super::VarStorage;
use super::fast_ops::is_fast_cmp;
use super::num_analysis::as_safe_i64_lit;

/// Index into an [`IrArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IrId(pub(super) u32);

/// Requested WASM value representation for emitting an [`IrNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ValRepr {
    /// NaN-boxed 64-bit [`JsValue`] pushed as WASM `i64`.
    JsVal,
    /// Unboxed signed integer in `[-2^48, 2^48]` pushed as WASM `i64`.
    Int64,
    /// Unboxed IEEE-754 number pushed as WASM `f64`.
    Float64,
    /// Truthiness boolean (`0` or `1`) pushed as WASM `i32`.
    BoolI32,
    /// Value discarded (nothing left on the WASM stack).
    Discard,
    /// Store NaN-boxed 64-bit [`JsValue`] into relative `ShadowStack` slot
    /// `u32`, leaving the WASM operand stack unchanged.
    Slot(u32),
}

/// Statically inferred primary type of an [`IrNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IrType {
    Int64,
    Float64,
    Bool,
    Any,
}

/// Bitflags summarizing static type, side-effect, and rooting invariants of an
/// [`IrNode`], computed once bottom-up during AST -> IR lowering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IrFlags(u8);

impl IrFlags {
    pub(super) const NONE: Self = Self(0);
    pub(super) const CANNOT_GC: Self = Self(1 << 0);
    pub(super) const PURE_NUMBER: Self = Self(1 << 1);
    pub(super) const UNBOXED_INT: Self = Self(1 << 2);
    pub(super) const DEFINITELY_NUMBER: Self = Self(1 << 3);
    pub(super) const HAS_F64_HINT: Self = Self(1 << 4);
    pub(super) const CONST_LOCAL: Self = Self(1 << 5);

    #[inline]
    pub(super) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(super) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(super) const fn cannot_gc(self) -> bool {
        self.contains(Self::CANNOT_GC)
    }

    #[inline]
    pub(super) const fn is_pure_number(self) -> bool {
        self.contains(Self::PURE_NUMBER)
    }

    #[inline]
    pub(super) const fn is_unboxed_int(self) -> bool {
        self.contains(Self::UNBOXED_INT)
    }

    #[inline]
    pub(super) const fn is_definitely_number(self) -> bool {
        self.contains(Self::DEFINITELY_NUMBER)
    }

    #[inline]
    pub(super) const fn has_f64_hint(self) -> bool {
        self.contains(Self::HAS_F64_HINT)
    }

    #[inline]
    pub(super) const fn prefers_f64(self) -> bool {
        self.is_definitely_number() && self.has_f64_hint()
    }

    #[inline]
    pub(super) const fn is_const_local(self) -> bool {
        self.contains(Self::CONST_LOCAL)
    }
}

/// Recognized inline built-in method call pattern detected once during lowering.
#[derive(Clone, Copy, Debug)]
pub(super) enum BuiltinFastCall<'ast> {
    ArrayPush {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        arg: &'ast Expr,
    },
    StrCharCodeAt {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        idx: &'ast Expr,
    },
    StrSlice {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        start: &'ast Expr,
        end: &'ast Expr,
    },
    StrIndexOf {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        needle: &'ast Expr,
    },
    MapGet {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        key: &'ast Expr,
    },
    MapSet {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        key: &'ast Expr,
        val: &'ast Expr,
    },
    SetAdd {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        key: &'ast Expr,
    },
    MapSetBool {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        key: &'ast Expr,
        is_delete: bool,
    },
    PromiseThen {
        obj: &'ast Expr,
        prop: &'ast MemberProp,
        ful: &'ast Expr,
        rej: Option<&'ast Expr>,
    },
}

/// Compact expression IR instruction stored in [`IrArena`].
#[derive(Clone, Copy, Debug)]
pub(super) enum IrKind<'ast> {
    /// Compile-time folded primitive constant (`Number`, `Bool`, `Null`, `Undefined`).
    Const(JsValue),
    /// BigInt literal (`123n`).
    BigInt(&'ast str),
    /// String literal.
    Str(&'ast JsString),
    /// RegExp literal `/pattern/flags`.
    RegExp {
        pattern: &'ast str,
        flags: &'ast str,
    },
    /// `this` value (handles captured `$this`, fast-reg, suspendable, and standard ABI).
    This,
    /// `new.target` meta-property.
    NewTarget,
    /// `import.meta` meta-property.
    ImportMeta,
    /// Dynamic `import(specifier)`.
    DynamicImport(&'ast Expr),
    /// Identifier read with binding resolved once during lowering.
    Ident {
        name: &'ast str,
        storage: Option<VarStorage>,
    },
    /// Array literal `[a, , ...b]`.
    Array(&'ast [ArrayElem]),
    /// Object literal `{ a: 1, ...b }`.
    Object(&'ast [ObjProp]),
    /// Untapped template literal `` `a${x}b` ``.
    Template {
        quasis: &'ast [JsString],
        exprs: &'ast [Expr],
    },
    /// Tagged template literal `` tag`a${x}b` ``.
    TaggedTemplate {
        tag: &'ast Expr,
        cooked: &'ast [Option<JsString>],
        raw: &'ast [JsString],
        exprs: &'ast [Expr],
    },
    /// Function expression `function f(...) { ... }`.
    Function(&'ast FuncNode),
    /// Arrow function expression `(...) => ...`.
    Arrow(&'ast FuncNode),
    /// Class expression `class C extends B { ... }`.
    Class(&'ast ClassNode),
    /// `typeof ident` where `ident` has no lexical binding (never throws `ReferenceError`).
    TypeofUndeclared(&'ast str),
    /// `delete expr` (`Member`, `Ident`, or general expression).
    Delete(&'ast Expr),
    /// Unary operator (`!`, `-`, `+`, `~`, `typeof`, `void`).
    Unary { op: UnaryOp, arg: IrId },
    /// Binary arithmetic, bitwise, comparison, `**`, `in`, or `instanceof` operator.
    Binary { op: BinOp, lhs: IrId, rhs: IrId },
    /// Ergonomic brand check `#priv in rhs`.
    PrivateIn { name: &'ast str, rhs: &'ast Expr },
    /// Short-circuit logical `&&`, `||`, or `??`.
    Logical { op: LogicOp, lhs: IrId, rhs: IrId },
    /// Ternary `test ? cons : alt`.
    Conditional { test: IrId, cons: IrId, alt: IrId },
    /// Comma sequence `(e1, e2, ..., en)`.
    Sequence(&'ast [Expr]),
    /// Named property access `obj.name` or `obj?.name`.
    MemberNamed {
        obj_ast: &'ast Expr,
        name: &'ast str,
        optional: bool,
    },
    /// Computed element access `obj[key]` or `obj?.[key]`.
    MemberComputed {
        obj: IrId,
        key: IrId,
        optional: bool,
    },
    /// Private field/method access `obj.#name` or `obj?.#name`.
    MemberPrivate {
        obj_ast: &'ast Expr,
        name: &'ast str,
        optional: bool,
    },
    /// Guarded intrinsic `Math.{sqrt,abs,floor,ceil,trunc,clz32,fround}(arg)`.
    MathUnary {
        math_op: u32,
        obj_ast: &'ast Expr,
        prop: &'ast MemberProp,
        arg: IrId,
    },
    /// Guarded intrinsic `Math.{imul,min,max}(lhs, rhs)`.
    MathBinary {
        math_op: u32,
        obj_ast: &'ast Expr,
        prop: &'ast MemberProp,
        lhs: IrId,
        rhs: IrId,
    },
    /// Guarded inline fast path for `Array`/`String`/`Map`/`Set`/`Promise` methods.
    BuiltinCall { kind: BuiltinFastCall<'ast> },
    /// Flattened multi-link postfix chain (`a.b[c]?.d(e)()` including optional links).
    PostfixChain(&'ast Expr),
    /// Call expression `callee(args)` or `callee?.(args)`.
    Call {
        callee: &'ast Expr,
        args: &'ast [CallArg],
        optional: bool,
    },
    /// Construct expression `new callee(args)`.
    New {
        callee: &'ast Expr,
        args: &'ast [CallArg],
    },
    /// Derived constructor `super(args)`.
    SuperCall(&'ast [CallArg]),
    /// Super property lookup `super.prop` or `super[key]`.
    SuperMember(&'ast MemberProp),
    /// Generator `yield` / `yield*`.
    Yield {
        arg: Option<&'ast Expr>,
        delegate: bool,
    },
    /// Async `await expr`.
    Await(&'ast Expr),
    /// `++target` / `--target` / `target++` / `target--` on any `AssignTarget`.
    Update {
        op: UpdateOp,
        prefix: bool,
        target: &'ast AssignTarget,
        storage: Option<VarStorage>,
    },
    /// `x = rhs`, `x op= rhs`, or `x &&=/||=/??= rhs` on an identifier.
    AssignIdent {
        op: AssignOp,
        name: &'ast str,
        storage: Option<VarStorage>,
        right: IrId,
        right_ast: &'ast Expr,
    },
    /// `obj.prop = rhs`, `obj.prop op= rhs`, or logical assign.
    AssignMemberNamed {
        op: AssignOp,
        obj: IrId,
        obj_ast: &'ast Expr,
        name: &'ast str,
        right: IrId,
        right_ast: &'ast Expr,
    },
    /// `obj[key] = rhs`, `obj[key] op= rhs`, or logical assign.
    AssignMemberComputed {
        op: AssignOp,
        obj: IrId,
        key: IrId,
        right: IrId,
        right_ast: &'ast Expr,
    },
    /// `obj.#priv = rhs`, `obj.#priv op= rhs`, or logical assign.
    AssignMemberPrivate {
        op: AssignOp,
        obj_ast: &'ast Expr,
        name: &'ast str,
        right_ast: &'ast Expr,
    },
    /// Destructuring assignment `[a, b] = rhs` or `({a} = rhs)`.
    AssignPattern {
        op: AssignOp,
        pat: &'ast Pattern,
        right_ast: &'ast Expr,
    },
}

/// One node inside an [`IrArena`].
#[derive(Clone, Copy, Debug)]
pub(super) struct IrNode<'ast> {
    pub(super) kind: IrKind<'ast>,
    pub(super) ty: IrType,
    pub(super) flags: IrFlags,
}

/// Minimal read-only environment queried by AST -> IR lowering so the lowerer
/// is decoupled from WASM emission and directly unit-testable.
pub(super) trait IrEnv {
    fn resolve_var(&self, name: &str) -> Option<VarStorage>;
    fn has_direct_eval(&self) -> bool;
    fn is_direct_eval(&self) -> bool;
    fn is_suspendable(&self) -> bool;
}

/// Contiguous flat arena of [`IrNode`]s for a single lowered expression tree.
///
/// Backed by a heap `Vec` (allocated from the bump-pointer compile scratch
/// arena on `wasm32`) so recursive compiler stack frames stay minimal.
pub(super) struct IrArena<'ast> {
    nodes: Vec<IrNode<'ast>>,
}

/// Explicit post-order work item for iterative AST -> IR lowering.
enum LowerWork<'ast> {
    Visit(&'ast Expr),
    Unary(UnaryOp),
    Binary(BinOp),
    Logical(LogicOp),
    Conditional,
    MemberComputed(bool),
    MathUnary {
        math_op: u32,
        obj_ast: &'ast Expr,
        prop: &'ast MemberProp,
    },
    MathBinary {
        math_op: u32,
        obj_ast: &'ast Expr,
        prop: &'ast MemberProp,
    },
    AssignIdent {
        op: AssignOp,
        name: &'ast str,
        storage: Option<VarStorage>,
        right_ast: &'ast Expr,
    },
    AssignMemberNamed {
        op: AssignOp,
        obj_ast: &'ast Expr,
        name: &'ast str,
        right_ast: &'ast Expr,
    },
    AssignMemberComputed {
        op: AssignOp,
        right_ast: &'ast Expr,
    },
}

impl<'ast> IrArena<'ast> {
    #[inline]
    pub(super) fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub(super) fn get(&self, id: IrId) -> &IrNode<'ast> {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    fn push(&mut self, node: IrNode<'ast>) -> IrId {
        let idx = self.nodes.len() as u32;
        self.nodes.push(node);
        IrId(idx)
    }

    /// Lowers `expr` into this arena in a single iterative bottom-up pass
    /// (O(1) Rust call stack), folding pure constant subtrees and computing
    /// all [`IrFlags`] and [`IrType`]s.
    pub(super) fn lower_expr(&mut self, env: &impl IrEnv, expr: &'ast Expr) -> IrId {
        // Fast path for the most common leaf expressions: zero worklist allocation.
        if let Some(id) = self.try_lower_leaf(env, expr) {
            return id;
        }

        let mut work: Vec<LowerWork<'ast>> = Vec::with_capacity(8);
        let mut vals: Vec<IrId> = Vec::with_capacity(8);
        work.push(LowerWork::Visit(expr));

        while let Some(item) = work.pop() {
            match item {
                LowerWork::Visit(e) => {
                    if let Some(id) = self.try_lower_leaf(env, e) {
                        vals.push(id);
                        continue;
                    }
                    match e {
                        Expr::Unary(op, inner) => {
                            work.push(LowerWork::Unary(*op));
                            work.push(LowerWork::Visit(inner));
                        }
                        Expr::Binary(op, lhs, rhs) => {
                            work.push(LowerWork::Binary(*op));
                            work.push(LowerWork::Visit(rhs));
                            work.push(LowerWork::Visit(lhs));
                        }
                        Expr::Logical(op, lhs, rhs) => {
                            work.push(LowerWork::Logical(*op));
                            work.push(LowerWork::Visit(rhs));
                            work.push(LowerWork::Visit(lhs));
                        }
                        Expr::Conditional { test, cons, alt } => {
                            work.push(LowerWork::Conditional);
                            work.push(LowerWork::Visit(alt));
                            work.push(LowerWork::Visit(cons));
                            work.push(LowerWork::Visit(test));
                        }
                        Expr::Member {
                            obj,
                            prop: MemberProp::Computed(key),
                            optional,
                        } => {
                            work.push(LowerWork::MemberComputed(*optional));
                            work.push(LowerWork::Visit(key));
                            work.push(LowerWork::Visit(obj));
                        }
                        Expr::Call {
                            callee,
                            args,
                            optional,
                        } => {
                            if let Some((math_op, obj_ast, prop, arg_expr)) =
                                match_math_unary(env, callee, args, *optional)
                            {
                                work.push(LowerWork::MathUnary {
                                    math_op,
                                    obj_ast,
                                    prop,
                                });
                                work.push(LowerWork::Visit(arg_expr));
                            } else if let Some((math_op, obj_ast, prop, lhs_expr, rhs_expr)) =
                                match_math_binary(env, callee, args, *optional)
                            {
                                work.push(LowerWork::MathBinary {
                                    math_op,
                                    obj_ast,
                                    prop,
                                });
                                work.push(LowerWork::Visit(rhs_expr));
                                work.push(LowerWork::Visit(lhs_expr));
                            } else {
                                vals.push(self.lower_call_leaf(env, callee, args, *optional));
                            }
                        }
                        Expr::Assign {
                            op,
                            left: AssignTarget::Ident(name),
                            right,
                        } => {
                            let storage = env.resolve_var(name);
                            work.push(LowerWork::AssignIdent {
                                op: *op,
                                name: name.as_str(),
                                storage,
                                right_ast: right,
                            });
                            work.push(LowerWork::Visit(right));
                        }
                        Expr::Assign {
                            op,
                            left:
                                AssignTarget::Member {
                                    obj,
                                    prop: MemberProp::Named(name),
                                },
                            right,
                        } => {
                            work.push(LowerWork::AssignMemberNamed {
                                op: *op,
                                obj_ast: obj,
                                name: name.as_str(),
                                right_ast: right,
                            });
                            work.push(LowerWork::Visit(right));
                            work.push(LowerWork::Visit(obj));
                        }
                        Expr::Assign {
                            op,
                            left:
                                AssignTarget::Member {
                                    obj,
                                    prop: MemberProp::Computed(key),
                                },
                            right,
                        } => {
                            work.push(LowerWork::AssignMemberComputed {
                                op: *op,
                                right_ast: right,
                            });
                            work.push(LowerWork::Visit(right));
                            work.push(LowerWork::Visit(key));
                            work.push(LowerWork::Visit(obj));
                        }
                        _ => unreachable!("leaf expression handled by try_lower_leaf"),
                    }
                }
                LowerWork::Unary(op) => {
                    let arg_id = vals.pop().expect("unary arg");
                    vals.push(self.finish_unary(op, arg_id));
                }
                LowerWork::Binary(op) => {
                    let r_id = vals.pop().expect("binary rhs");
                    let l_id = vals.pop().expect("binary lhs");
                    vals.push(self.finish_binary(op, l_id, r_id));
                }
                LowerWork::Logical(op) => {
                    let r_id = vals.pop().expect("logical rhs");
                    let l_id = vals.pop().expect("logical lhs");
                    vals.push(self.push(IrNode {
                        kind: IrKind::Logical {
                            op,
                            lhs: l_id,
                            rhs: r_id,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::Conditional => {
                    let a_id = vals.pop().expect("cond alt");
                    let c_id = vals.pop().expect("cond cons");
                    let t_id = vals.pop().expect("cond test");
                    let mut flags = IrFlags::NONE;
                    if self.get(c_id).flags.is_definitely_number()
                        && self.get(a_id).flags.is_definitely_number()
                    {
                        flags = flags.union(IrFlags::DEFINITELY_NUMBER);
                    }
                    vals.push(self.push(IrNode {
                        kind: IrKind::Conditional {
                            test: t_id,
                            cons: c_id,
                            alt: a_id,
                        },
                        ty: IrType::Any,
                        flags,
                    }));
                }
                LowerWork::MemberComputed(optional) => {
                    let key_id = vals.pop().expect("member key");
                    let obj_id = vals.pop().expect("member obj");
                    vals.push(self.push(IrNode {
                        kind: IrKind::MemberComputed {
                            obj: obj_id,
                            key: key_id,
                            optional,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::MathUnary {
                    math_op,
                    obj_ast,
                    prop,
                } => {
                    let arg_id = vals.pop().expect("math arg");
                    vals.push(self.push(IrNode {
                        kind: IrKind::MathUnary {
                            math_op,
                            obj_ast,
                            prop,
                            arg: arg_id,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::MathBinary {
                    math_op,
                    obj_ast,
                    prop,
                } => {
                    let rhs_id = vals.pop().expect("math rhs");
                    let lhs_id = vals.pop().expect("math lhs");
                    vals.push(self.push(IrNode {
                        kind: IrKind::MathBinary {
                            math_op,
                            obj_ast,
                            prop,
                            lhs: lhs_id,
                            rhs: rhs_id,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::AssignIdent {
                    op,
                    name,
                    storage,
                    right_ast,
                } => {
                    let r_id = vals.pop().expect("assign rhs");
                    vals.push(self.push(IrNode {
                        kind: IrKind::AssignIdent {
                            op,
                            name,
                            storage,
                            right: r_id,
                            right_ast,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::AssignMemberNamed {
                    op,
                    obj_ast,
                    name,
                    right_ast,
                } => {
                    let r_id = vals.pop().expect("assign member rhs");
                    let obj_id = vals.pop().expect("assign member obj");
                    vals.push(self.push(IrNode {
                        kind: IrKind::AssignMemberNamed {
                            op,
                            obj: obj_id,
                            obj_ast,
                            name,
                            right: r_id,
                            right_ast,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
                LowerWork::AssignMemberComputed { op, right_ast } => {
                    let r_id = vals.pop().expect("assign elem rhs");
                    let key_id = vals.pop().expect("assign elem key");
                    let obj_id = vals.pop().expect("assign elem obj");
                    vals.push(self.push(IrNode {
                        kind: IrKind::AssignMemberComputed {
                            op,
                            obj: obj_id,
                            key: key_id,
                            right: r_id,
                            right_ast,
                        },
                        ty: IrType::Any,
                        flags: IrFlags::NONE,
                    }));
                }
            }
        }

        vals.pop().expect("lower_expr root")
    }

    fn try_lower_leaf(&mut self, env: &impl IrEnv, expr: &'ast Expr) -> Option<IrId> {
        let node = match expr {
            Expr::Number(n) => const_node(JsValue::from_number(*n)),
            Expr::Bool(b) => IrNode {
                kind: IrKind::Const(JsValue::from_bool(*b)),
                ty: IrType::Bool,
                flags: IrFlags::CANNOT_GC,
            },
            Expr::Null => IrNode {
                kind: IrKind::Const(JsValue::NULL),
                ty: IrType::Any,
                flags: IrFlags::CANNOT_GC,
            },
            Expr::BigInt(raw) => IrNode {
                kind: IrKind::BigInt(raw.as_str()),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Str(s) => IrNode {
                kind: IrKind::Str(s),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::RegExp { pattern, flags } => IrNode {
                kind: IrKind::RegExp {
                    pattern: pattern.as_str(),
                    flags: flags.as_str(),
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::This => IrNode {
                kind: IrKind::This,
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::NewTarget => IrNode {
                kind: IrKind::NewTarget,
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::ImportMeta => IrNode {
                kind: IrKind::ImportMeta,
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::DynamicImport(spec) => IrNode {
                kind: IrKind::DynamicImport(spec),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Ident(name) => {
                let storage = env.resolve_var(name);
                let (ty, flags) = match storage {
                    Some(VarStorage::UnboxedInt { .. }) => (
                        IrType::Int64,
                        IrFlags::CANNOT_GC
                            .union(IrFlags::PURE_NUMBER)
                            .union(IrFlags::UNBOXED_INT)
                            .union(IrFlags::DEFINITELY_NUMBER),
                    ),
                    Some(VarStorage::UnboxedF64 { .. }) => (
                        IrType::Float64,
                        IrFlags::CANNOT_GC
                            .union(IrFlags::PURE_NUMBER)
                            .union(IrFlags::DEFINITELY_NUMBER)
                            .union(IrFlags::HAS_F64_HINT),
                    ),
                    Some(VarStorage::Local {
                        wasm_local: Some(_),
                        tdz: false,
                        is_const,
                        ..
                    }) => (
                        IrType::Any,
                        if is_const {
                            IrFlags::CANNOT_GC.union(IrFlags::CONST_LOCAL)
                        } else {
                            IrFlags::CANNOT_GC
                        },
                    ),
                    Some(VarStorage::Local { is_const: true, .. }) => {
                        (IrType::Any, IrFlags::CONST_LOCAL)
                    }
                    Some(VarStorage::FastParam { .. }) => (IrType::Any, IrFlags::CANNOT_GC),
                    _ => (IrType::Any, IrFlags::NONE),
                };
                IrNode {
                    kind: IrKind::Ident {
                        name: name.as_str(),
                        storage,
                    },
                    ty,
                    flags,
                }
            }
            Expr::Unary(UnaryOp::Typeof, inner) if matches!(inner.as_ref(), Expr::Ident(name) if env.resolve_var(name).is_none()) =>
            {
                let Expr::Ident(name) = inner.as_ref() else {
                    unreachable!();
                };
                IrNode {
                    kind: IrKind::TypeofUndeclared(name.as_str()),
                    ty: IrType::Any,
                    flags: IrFlags::NONE,
                }
            }
            Expr::Unary(UnaryOp::Delete, inner) => IrNode {
                kind: IrKind::Delete(inner),
                ty: IrType::Bool,
                flags: IrFlags::NONE,
            },
            Expr::Sequence(list) => IrNode {
                kind: IrKind::Sequence(list),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Call { .. } | Expr::Member { .. } if has_postfix_links(expr, 3) => IrNode {
                kind: IrKind::PostfixChain(expr),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Member {
                obj,
                prop: MemberProp::Named(name),
                optional,
            } => IrNode {
                kind: IrKind::MemberNamed {
                    obj_ast: obj,
                    name: name.as_str(),
                    optional: *optional,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Member {
                obj,
                prop: MemberProp::Private(name),
                optional,
            } => IrNode {
                kind: IrKind::MemberPrivate {
                    obj_ast: obj,
                    name: name.as_str(),
                    optional: *optional,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::New { callee, args } => IrNode {
                kind: IrKind::New { callee, args },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::SuperCall(args) => IrNode {
                kind: IrKind::SuperCall(args),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::SuperMember(prop) => IrNode {
                kind: IrKind::SuperMember(prop),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Yield { arg, delegate } => IrNode {
                kind: IrKind::Yield {
                    arg: arg.as_deref(),
                    delegate: *delegate,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Await(inner) => IrNode {
                kind: IrKind::Await(inner),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Array(elems) => IrNode {
                kind: IrKind::Array(elems),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Object(props) => IrNode {
                kind: IrKind::Object(props),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Template { quasis, exprs } => IrNode {
                kind: IrKind::Template { quasis, exprs },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::TaggedTemplate {
                tag,
                cooked,
                raw,
                exprs,
            } => IrNode {
                kind: IrKind::TaggedTemplate {
                    tag,
                    cooked,
                    raw,
                    exprs,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Function(func) => IrNode {
                kind: IrKind::Function(func),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Arrow(func) => IrNode {
                kind: IrKind::Arrow(func),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Class(class) => IrNode {
                kind: IrKind::Class(class),
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::PrivateIn { name, rhs } => IrNode {
                kind: IrKind::PrivateIn {
                    name: name.as_str(),
                    rhs,
                },
                ty: IrType::Bool,
                flags: IrFlags::NONE,
            },
            Expr::Update { op, prefix, target } => {
                let storage = match target {
                    AssignTarget::Ident(name) => env.resolve_var(name),
                    _ => None,
                };
                IrNode {
                    kind: IrKind::Update {
                        op: *op,
                        prefix: *prefix,
                        target,
                        storage,
                    },
                    ty: IrType::Any,
                    flags: IrFlags::NONE,
                }
            }
            Expr::Assign {
                op,
                left:
                    AssignTarget::Member {
                        obj,
                        prop: MemberProp::Private(name),
                    },
                right,
            } => IrNode {
                kind: IrKind::AssignMemberPrivate {
                    op: *op,
                    obj_ast: obj,
                    name: name.as_str(),
                    right_ast: right,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            Expr::Assign {
                op,
                left: AssignTarget::Pattern(pat),
                right,
            } => IrNode {
                kind: IrKind::AssignPattern {
                    op: *op,
                    pat,
                    right_ast: right,
                },
                ty: IrType::Any,
                flags: IrFlags::NONE,
            },
            _ => return None,
        };
        Some(self.push(node))
    }

    fn finish_unary(&mut self, op: UnaryOp, arg_id: IrId) -> IrId {
        let arg = *self.get(arg_id);
        if let IrKind::Const(v) = arg.kind
            && let Some(folded) = fold_unary(op, v)
        {
            return self.push(const_node(folded));
        }
        let mut flags = IrFlags::NONE;
        match op {
            UnaryOp::Neg => {
                if arg.flags.is_pure_number() {
                    flags = flags.union(IrFlags::CANNOT_GC).union(IrFlags::PURE_NUMBER);
                }
                if arg.flags.is_definitely_number() {
                    flags = flags.union(IrFlags::DEFINITELY_NUMBER);
                }
                if arg.flags.has_f64_hint() {
                    flags = flags.union(IrFlags::HAS_F64_HINT);
                }
            }
            UnaryOp::Pos => {
                if arg.flags.is_pure_number() {
                    flags = flags.union(IrFlags::CANNOT_GC).union(IrFlags::PURE_NUMBER);
                }
                flags = flags.union(IrFlags::DEFINITELY_NUMBER);
                if arg.flags.has_f64_hint() {
                    flags = flags.union(IrFlags::HAS_F64_HINT);
                }
            }
            UnaryOp::BitNot => {
                if arg.flags.is_pure_number() {
                    flags = flags.union(IrFlags::CANNOT_GC).union(IrFlags::PURE_NUMBER);
                }
                if arg.flags.is_definitely_number() {
                    flags = flags.union(IrFlags::DEFINITELY_NUMBER);
                }
                if arg.flags.is_unboxed_int() {
                    flags = flags.union(IrFlags::UNBOXED_INT);
                }
            }
            _ => {}
        }
        let ty = match op {
            UnaryOp::Not => IrType::Bool,
            UnaryOp::BitNot if flags.is_unboxed_int() => IrType::Int64,
            _ if flags.prefers_f64() => IrType::Float64,
            _ => IrType::Any,
        };
        self.push(IrNode {
            kind: IrKind::Unary { op, arg: arg_id },
            ty,
            flags,
        })
    }

    /// Returns `true` when `id` can be evaluated directly as a signed `i64`
    /// whose low 32 bits match exact ECMA-262 `ToInt32`: an `UnboxedInt` or an
    /// `Add`/`Sub` tree with at most `leaf_budget` `UnboxedInt` leaves (at most
    /// 8 leaves each in `[-2^49, 2^49)` guarantees `|sum| <= 8 * 2^49 = 2^52 < 2^53`).
    pub(super) fn can_eval_i64_for_bitop(&self, id: IrId, leaf_budget: &mut u8) -> bool {
        let node = self.get(id);
        if node.flags.is_unboxed_int() {
            if *leaf_budget == 0 {
                return false;
            }
            *leaf_budget -= 1;
            return true;
        }
        if let IrKind::Binary {
            op: BinOp::Add | BinOp::Sub,
            lhs,
            rhs,
        } = node.kind
        {
            return self.can_eval_i64_for_bitop(lhs, leaf_budget)
                && self.can_eval_i64_for_bitop(rhs, leaf_budget);
        }
        false
    }

    fn finish_binary(&mut self, op: BinOp, l_id: IrId, r_id: IrId) -> IrId {
        let l = *self.get(l_id);
        let r = *self.get(r_id);
        if let (IrKind::Const(lv), IrKind::Const(rv)) = (l.kind, r.kind)
            && let Some(folded) = fold_binary(op, lv, rv)
        {
            return self.push(const_node(folded));
        }
        let mut flags = IrFlags::NONE;
        if matches!(
            op,
            BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr
        ) && l.flags.is_pure_number()
            && r.flags.is_pure_number()
        {
            flags = flags.union(IrFlags::CANNOT_GC).union(IrFlags::PURE_NUMBER);
        }
        if matches!(
            op,
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr
        ) {
            let mut l_budget = 8u8;
            let mut r_budget = 8u8;
            if self.can_eval_i64_for_bitop(l_id, &mut l_budget)
                && self.can_eval_i64_for_bitop(r_id, &mut r_budget)
            {
                flags = flags.union(IrFlags::UNBOXED_INT);
            }
        }
        let def_num = match op {
            BinOp::Add => l.flags.is_definitely_number() && r.flags.is_definitely_number(),
            BinOp::UShr => true,
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Mod
            | BinOp::Pow
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr => l.flags.is_definitely_number() || r.flags.is_definitely_number(),
            _ => false,
        };
        if def_num {
            flags = flags.union(IrFlags::DEFINITELY_NUMBER);
        }
        let f64_hint = match op {
            BinOp::Div => true,
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                l.flags.has_f64_hint() || r.flags.has_f64_hint()
            }
            _ => false,
        };
        if f64_hint {
            flags = flags.union(IrFlags::HAS_F64_HINT);
        }
        let ty = if is_fast_cmp(op) {
            IrType::Bool
        } else if flags.is_unboxed_int() {
            IrType::Int64
        } else if flags.prefers_f64() {
            IrType::Float64
        } else {
            IrType::Any
        };
        self.push(IrNode {
            kind: IrKind::Binary {
                op,
                lhs: l_id,
                rhs: r_id,
            },
            ty,
            flags,
        })
    }

    fn lower_call_leaf(
        &mut self,
        env: &impl IrEnv,
        callee: &'ast Expr,
        args: &'ast [CallArg],
        optional: bool,
    ) -> IrId {
        if !optional
            && !env.is_suspendable()
            && let Expr::Member {
                obj,
                prop: prop @ MemberProp::Named(method),
                optional: false,
            } = callee
        {
            let builtin = match (method.as_str(), args) {
                ("push", [CallArg::Expr(arg)]) => {
                    Some(BuiltinFastCall::ArrayPush { obj, prop, arg })
                }
                ("charCodeAt", [CallArg::Expr(idx)]) => {
                    Some(BuiltinFastCall::StrCharCodeAt { obj, prop, idx })
                }
                ("slice", [CallArg::Expr(start), CallArg::Expr(end)]) => {
                    Some(BuiltinFastCall::StrSlice {
                        obj,
                        prop,
                        start,
                        end,
                    })
                }
                ("indexOf", [CallArg::Expr(needle)]) => {
                    Some(BuiltinFastCall::StrIndexOf { obj, prop, needle })
                }
                ("get", [CallArg::Expr(key)]) => Some(BuiltinFastCall::MapGet { obj, prop, key }),
                ("set", [CallArg::Expr(key), CallArg::Expr(val)]) => {
                    Some(BuiltinFastCall::MapSet {
                        obj,
                        prop,
                        key,
                        val,
                    })
                }
                ("add", [CallArg::Expr(key)]) => Some(BuiltinFastCall::SetAdd { obj, prop, key }),
                ("has", [CallArg::Expr(key)]) => Some(BuiltinFastCall::MapSetBool {
                    obj,
                    prop,
                    key,
                    is_delete: false,
                }),
                ("delete", [CallArg::Expr(key)]) => Some(BuiltinFastCall::MapSetBool {
                    obj,
                    prop,
                    key,
                    is_delete: true,
                }),
                ("then", [CallArg::Expr(ful)]) => Some(BuiltinFastCall::PromiseThen {
                    obj,
                    prop,
                    ful,
                    rej: None,
                }),
                ("then", [CallArg::Expr(ful), CallArg::Expr(rej)]) => {
                    Some(BuiltinFastCall::PromiseThen {
                        obj,
                        prop,
                        ful,
                        rej: Some(rej),
                    })
                }
                _ => None,
            };
            if let Some(kind) = builtin {
                return self.push(IrNode {
                    kind: IrKind::BuiltinCall { kind },
                    ty: IrType::Any,
                    flags: IrFlags::NONE,
                });
            }
        }

        self.push(IrNode {
            kind: IrKind::Call {
                callee,
                args,
                optional,
            },
            ty: IrType::Any,
            flags: IrFlags::NONE,
        })
    }
}

/// Returns `true` when `expr` is a left-associative postfix chain of at least
/// `min_links` steps or a shorter chain after an optional link.
/// Stop before direct `eval(...)` or
/// `super.prop(...)` calls whose receiver/scope semantics are special.
fn has_postfix_links(mut expr: &Expr, min_links: usize) -> bool {
    let mut n = 0;
    loop {
        match expr {
            Expr::Call {
                callee, optional, ..
            } => {
                if (!*optional && matches!(callee.as_ref(), Expr::Ident(id) if id == "eval"))
                    || matches!(callee.as_ref(), Expr::SuperMember(_))
                {
                    return false;
                }
                n += 1;
                if n >= min_links
                    || (n > 1
                        && (*optional
                            || matches!(callee.as_ref(), Expr::Member { optional: true, .. })))
                {
                    return true;
                }
                expr = match callee.as_ref() {
                    Expr::Member { obj, .. } => obj,
                    other => other,
                };
            }
            Expr::Member { obj, optional, .. } => {
                n += 1;
                if n >= min_links || (n > 1 && *optional) {
                    return true;
                }
                expr = obj;
            }
            _ => return false,
        }
    }
}

fn match_math_unary<'ast>(
    env: &impl IrEnv,
    callee: &'ast Expr,
    args: &'ast [CallArg],
    optional: bool,
) -> Option<(u32, &'ast Expr, &'ast MemberProp, &'ast Expr)> {
    if optional || env.is_suspendable() || env.has_direct_eval() || env.is_direct_eval() {
        return None;
    }
    let Expr::Member {
        obj,
        prop: prop @ MemberProp::Named(method),
        optional: false,
    } = callee
    else {
        return None;
    };
    if env.resolve_var("Math").is_some() {
        return None;
    }
    let [CallArg::Expr(arg_expr)] = args else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "Math") {
        return None;
    }
    let math_op = match method.as_str() {
        "sqrt" => crate::abi::MATH_UNOP_SQRT,
        "abs" => crate::abi::MATH_UNOP_ABS,
        "floor" => crate::abi::MATH_UNOP_FLOOR,
        "ceil" => crate::abi::MATH_UNOP_CEIL,
        "trunc" => crate::abi::MATH_UNOP_TRUNC,
        "clz32" => crate::abi::MATH_UNOP_CLZ32,
        "fround" => crate::abi::MATH_UNOP_FROUND,
        _ => return None,
    };
    Some((math_op, obj, prop, arg_expr))
}

fn match_math_binary<'ast>(
    env: &impl IrEnv,
    callee: &'ast Expr,
    args: &'ast [CallArg],
    optional: bool,
) -> Option<(u32, &'ast Expr, &'ast MemberProp, &'ast Expr, &'ast Expr)> {
    if optional || env.is_suspendable() || env.has_direct_eval() || env.is_direct_eval() {
        return None;
    }
    let Expr::Member {
        obj,
        prop: prop @ MemberProp::Named(method),
        optional: false,
    } = callee
    else {
        return None;
    };
    if env.resolve_var("Math").is_some() {
        return None;
    }
    let [CallArg::Expr(lhs_expr), CallArg::Expr(rhs_expr)] = args else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "Math") {
        return None;
    }
    let math_op = match method.as_str() {
        "imul" => crate::abi::MATH_BINOP_IMUL,
        "min" => crate::abi::MATH_BINOP_MIN,
        "max" => crate::abi::MATH_BINOP_MAX,
        _ => return None,
    };
    Some((math_op, obj, prop, lhs_expr, rhs_expr))
}

/// Builds a [`IrNode`] for a folded constant value with exact numeric/boolean
/// type and flag metadata.
fn const_node<'ast>(v: JsValue) -> IrNode<'ast> {
    if let Some(n) = v.as_number() {
        let mut flags = IrFlags::CANNOT_GC
            .union(IrFlags::PURE_NUMBER)
            .union(IrFlags::DEFINITELY_NUMBER);
        let ty = if as_safe_i64_lit(n).is_some() {
            flags = flags.union(IrFlags::UNBOXED_INT);
            IrType::Int64
        } else {
            flags = flags.union(IrFlags::HAS_F64_HINT);
            IrType::Float64
        };
        IrNode {
            kind: IrKind::Const(v),
            ty,
            flags,
        }
    } else if v.as_bool().is_some() {
        IrNode {
            kind: IrKind::Const(v),
            ty: IrType::Bool,
            flags: IrFlags::CANNOT_GC,
        }
    } else {
        IrNode {
            kind: IrKind::Const(v),
            ty: IrType::Any,
            flags: IrFlags::CANNOT_GC,
        }
    }
}

fn fold_unary(op: UnaryOp, v: JsValue) -> Option<JsValue> {
    match op {
        UnaryOp::Neg => v.as_number().map(|n| JsValue::from_number(-n)),
        UnaryOp::Pos => v.as_number().map(JsValue::from_number),
        UnaryOp::BitNot => v.as_number().map(|n| JsValue::from_i32(!to_int32(n))),
        UnaryOp::Not => Some(JsValue::from_bool(!const_truthy(v))),
        UnaryOp::Void => Some(JsValue::UNDEFINED),
        _ => None,
    }
}

fn fold_binary(op: BinOp, lhs: JsValue, rhs: JsValue) -> Option<JsValue> {
    let x = lhs.as_number()?;
    let y = rhs.as_number()?;
    let out = match op {
        BinOp::Add => JsValue::from_number(x + y),
        BinOp::Sub => JsValue::from_number(x - y),
        BinOp::Mul => JsValue::from_number(x * y),
        BinOp::Div => JsValue::from_number(x / y),
        BinOp::Mod => JsValue::from_number(x % y),
        BinOp::BitAnd => JsValue::from_i32(to_int32(x) & to_int32(y)),
        BinOp::BitOr => JsValue::from_i32(to_int32(x) | to_int32(y)),
        BinOp::BitXor => JsValue::from_i32(to_int32(x) ^ to_int32(y)),
        BinOp::Shl => JsValue::from_i32(to_int32(x).wrapping_shl(to_uint32(y) & 31)),
        BinOp::Shr => JsValue::from_i32(to_int32(x).wrapping_shr(to_uint32(y) & 31)),
        BinOp::UShr => {
            JsValue::from_number(f64::from(to_uint32(x).wrapping_shr(to_uint32(y) & 31)))
        }
        BinOp::Lt => JsValue::from_bool(x < y),
        BinOp::Le => JsValue::from_bool(x <= y),
        BinOp::Gt => JsValue::from_bool(x > y),
        BinOp::Ge => JsValue::from_bool(x >= y),
        BinOp::Eq | BinOp::StrictEq => JsValue::from_bool(x == y),
        BinOp::Neq | BinOp::StrictNeq => JsValue::from_bool(x != y),
        _ => return None,
    };
    Some(out)
}

/// Evaluates JS truthiness (`ToBoolean`) for any folded primitive [`JsValue`].
#[inline]
pub(super) fn const_truthy(v: JsValue) -> bool {
    if let Some(n) = v.as_number() {
        n != 0.0 && !n.is_nan()
    } else {
        v.as_bool().unwrap_or(false)
    }
}

pub(super) fn binop_code(op: BinOp) -> u32 {
    match op {
        BinOp::Add => BINOP_ADD,
        BinOp::Sub => BINOP_SUB,
        BinOp::Mul => BINOP_MUL,
        BinOp::Div => BINOP_DIV,
        BinOp::Mod => BINOP_MOD,
        BinOp::Pow => BINOP_POW,
        BinOp::Eq => BINOP_EQ,
        BinOp::Neq => BINOP_NEQ,
        BinOp::StrictEq => BINOP_STRICT_EQ,
        BinOp::StrictNeq => BINOP_STRICT_NEQ,
        BinOp::Lt => BINOP_LT,
        BinOp::Le => BINOP_LE,
        BinOp::Gt => BINOP_GT,
        BinOp::Ge => BINOP_GE,
        BinOp::BitAnd => BINOP_BIT_AND,
        BinOp::BitOr => BINOP_BIT_OR,
        BinOp::BitXor => BINOP_BIT_XOR,
        BinOp::Shl => BINOP_SHL,
        BinOp::Shr => BINOP_SHR,
        BinOp::UShr => BINOP_USHR,
        BinOp::In => BINOP_IN,
        BinOp::Instanceof => BINOP_INSTANCEOF,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fxhash::FxHashMap as HashMap;

    struct MockEnv {
        vars: HashMap<String, VarStorage>,
        has_direct_eval: bool,
        is_suspendable: bool,
    }

    impl MockEnv {
        fn new() -> Self {
            Self {
                vars: HashMap::default(),
                has_direct_eval: false,
                is_suspendable: false,
            }
        }
    }

    impl IrEnv for MockEnv {
        fn resolve_var(&self, name: &str) -> Option<VarStorage> {
            self.vars.get(name).copied()
        }
        fn has_direct_eval(&self) -> bool {
            self.has_direct_eval
        }
        fn is_direct_eval(&self) -> bool {
            false
        }
        fn is_suspendable(&self) -> bool {
            self.is_suspendable
        }
    }

    #[test]
    fn ir_folds_constants_and_preserves_negative_zero_and_nan() {
        let env = MockEnv::new();
        let mut arena = IrArena::new();

        // `10 + 20 * 2` folds to Int64 50.
        let e1 = Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Number(10.0)),
            Box::new(Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Number(20.0)),
                Box::new(Expr::Number(2.0)),
            )),
        );
        let id1 = arena.lower_expr(&env, &e1);
        let n1 = arena.get(id1);
        assert_eq!(n1.ty, IrType::Int64);
        assert!(n1.flags.is_unboxed_int());
        assert!(n1.flags.cannot_gc());
        match n1.kind {
            IrKind::Const(v) => assert_eq!(v.as_int(), Some(50)),
            other => panic!("expected Const(50), got {other:?}"),
        }

        // `-0.0` must stay Float64 (never folded to unboxed Int64 0).
        let e2 = Expr::Unary(UnaryOp::Neg, Box::new(Expr::Number(0.0)));
        let id2 = arena.lower_expr(&env, &e2);
        let n2 = arena.get(id2);
        assert_eq!(n2.ty, IrType::Float64);
        assert!(!n2.flags.is_unboxed_int());
        assert!(n2.flags.prefers_f64());
        match n2.kind {
            IrKind::Const(v) => {
                let f = v.as_number().expect("number");
                assert!(f == 0.0 && f.is_sign_negative());
                assert!(!const_truthy(v));
            }
            other => panic!("expected Const(-0.0), got {other:?}"),
        }

        // `0 / 0` folds to NaN and `const_truthy(NaN) == false`.
        let e3 = Expr::Binary(
            BinOp::Div,
            Box::new(Expr::Number(0.0)),
            Box::new(Expr::Number(0.0)),
        );
        let id3 = arena.lower_expr(&env, &e3);
        match arena.get(id3).kind {
            IrKind::Const(v) => {
                assert!(v.as_number().unwrap().is_nan());
                assert!(!const_truthy(v));
            }
            other => panic!("expected Const(NaN), got {other:?}"),
        }
    }

    #[test]
    fn ir_infers_types_effects_and_f64_hints_in_single_pass() {
        let mut env = MockEnv::new();
        env.vars.insert(
            "i".to_owned(),
            VarStorage::UnboxedInt {
                wasm_local: 5,
                is_const: false,
            },
        );
        env.vars.insert(
            "x".to_owned(),
            VarStorage::UnboxedF64 {
                wasm_local: 6,
                is_const: false,
            },
        );
        env.vars.insert(
            "c".to_owned(),
            VarStorage::Local {
                slot: 0,
                wasm_local: Some(7),
                is_const: true,
                tdz: false,
            },
        );

        let mut arena = IrArena::new();

        // `(i & 255) ^ 7` -> Int64, CANNOT_GC, PURE_NUMBER, UNBOXED_INT.
        let bit_expr = Expr::Binary(
            BinOp::BitXor,
            Box::new(Expr::Binary(
                BinOp::BitAnd,
                Box::new(Expr::Ident("i".to_owned())),
                Box::new(Expr::Number(255.0)),
            )),
            Box::new(Expr::Number(7.0)),
        );
        let bit_id = arena.lower_expr(&env, &bit_expr);
        let bit_node = arena.get(bit_id);
        assert_eq!(bit_node.ty, IrType::Int64);
        assert!(bit_node.flags.is_unboxed_int());
        assert!(bit_node.flags.is_pure_number());
        assert!(bit_node.flags.cannot_gc());
        assert!(!bit_node.flags.prefers_f64());

        // `x * i + 1` -> Float64, PREFERS_F64, PURE_NUMBER, CANNOT_GC.
        let f64_expr = Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Ident("x".to_owned())),
                Box::new(Expr::Ident("i".to_owned())),
            )),
            Box::new(Expr::Number(1.0)),
        );
        let f64_id = arena.lower_expr(&env, &f64_expr);
        let f64_node = arena.get(f64_id);
        assert_eq!(f64_node.ty, IrType::Float64);
        assert!(f64_node.flags.prefers_f64());
        assert!(f64_node.flags.cannot_gc());

        // `c` -> CONST_LOCAL & CANNOT_GC.
        let c_expr = Expr::Ident("c".to_owned());
        let c_id = arena.lower_expr(&env, &c_expr);
        assert!(arena.get(c_id).flags.is_const_local());
        assert!(arena.get(c_id).flags.cannot_gc());
    }

    #[test]
    fn ir_arena_lowers_deep_chain_iteratively() {
        let mut env = MockEnv::new();
        env.vars.insert(
            "i".to_owned(),
            VarStorage::UnboxedInt {
                wasm_local: 5,
                is_const: false,
            },
        );
        // Build a 2,000-node chain `((((i + 1) + 1) ...))` iteratively.
        let mut expr = Expr::Ident("i".to_owned());
        for _ in 0..2000 {
            expr = Expr::Binary(BinOp::Add, Box::new(expr), Box::new(Expr::Number(1.0)));
        }
        let mut arena = IrArena::new();
        let root = arena.lower_expr(&env, &expr);
        assert!(arena.len() > 4000);
        assert!(arena.get(root).flags.is_pure_number());
        assert!(arena.get(root).flags.cannot_gc());
    }

    #[test]
    fn ir_lowers_typeof_undeclared_delete_nullish_pow_optional_and_suspendable() {
        let mut env = MockEnv::new();
        env.vars.insert(
            "declared".to_owned(),
            VarStorage::Local {
                slot: 0,
                wasm_local: Some(3),
                is_const: false,
                tdz: true,
            },
        );
        let mut arena = IrArena::new();

        // `typeof missing` -> TypeofUndeclared (never throws ReferenceError).
        let e_typeof_missing =
            Expr::Unary(UnaryOp::Typeof, Box::new(Expr::Ident("missing".to_owned())));
        let id = arena.lower_expr(&env, &e_typeof_missing);
        assert!(matches!(
            arena.get(id).kind,
            IrKind::TypeofUndeclared("missing")
        ));

        // `typeof declared` -> regular Unary(Typeof) so TDZ check runs.
        let e_typeof_decl = Expr::Unary(
            UnaryOp::Typeof,
            Box::new(Expr::Ident("declared".to_owned())),
        );
        let id = arena.lower_expr(&env, &e_typeof_decl);
        assert!(matches!(
            arena.get(id).kind,
            IrKind::Unary {
                op: UnaryOp::Typeof,
                ..
            }
        ));

        // `delete x` -> IrKind::Delete without lowering `x`.
        let e_del = Expr::Unary(UnaryOp::Delete, Box::new(Expr::Ident("missing".to_owned())));
        let id = arena.lower_expr(&env, &e_del);
        assert!(matches!(arena.get(id).kind, IrKind::Delete(_)));

        // `a ?? b` -> IrKind::Logical(Nullish).
        let e_nullish = Expr::Logical(
            LogicOp::Nullish,
            Box::new(Expr::Ident("declared".to_owned())),
            Box::new(Expr::Number(1.0)),
        );
        let id = arena.lower_expr(&env, &e_nullish);
        assert!(matches!(
            arena.get(id).kind,
            IrKind::Logical {
                op: LogicOp::Nullish,
                ..
            }
        ));

        // `a ** b`, `a in b`, `a instanceof b` -> IrKind::Binary (not Opaque).
        for op in [BinOp::Pow, BinOp::In, BinOp::Instanceof] {
            let mut op_arena = IrArena::new();
            let e = Expr::Binary(
                op,
                Box::new(Expr::Ident("declared".to_owned())),
                Box::new(Expr::Number(2.0)),
            );
            let id = op_arena.lower_expr(&env, &e);
            assert!(matches!(
                op_arena.get(id).kind,
                IrKind::Binary { op: got, .. } if got == op
            ));
        }

        // `a?.b` -> IrKind::MemberNamed { optional: true }.
        let e_opt = Expr::Member {
            obj: Box::new(Expr::Ident("declared".to_owned())),
            prop: MemberProp::Named("b".to_owned()),
            optional: true,
        };
        let id = arena.lower_expr(&env, &e_opt);
        assert!(matches!(
            arena.get(id).kind,
            IrKind::MemberNamed {
                name: "b",
                optional: true,
                ..
            }
        ));

        // Suspendable functions skip `MathUnary` / `BuiltinCall` fast paths and emit general `Call`.
        env.is_suspendable = true;
        let e_math = Expr::Call {
            callee: Box::new(Expr::Member {
                obj: Box::new(Expr::Ident("Math".to_owned())),
                prop: MemberProp::Named("sqrt".to_owned()),
                optional: false,
            }),
            args: vec![CallArg::Expr(Expr::Number(9.0))],
            optional: false,
        };
        let id = arena.lower_expr(&env, &e_math);
        assert!(matches!(
            arena.get(id).kind,
            IrKind::Call {
                optional: false,
                ..
            }
        ));
    }
}
