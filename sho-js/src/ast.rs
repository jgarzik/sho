//! Abstract syntax tree for the ES6+ JavaScript subset compiled directly to
//! WebAssembly by `wasm/js`.

use crate::js_string::JsString;

#[derive(Clone, Debug)]
pub struct Program {
    pub strict: bool,
    pub is_module: bool,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub enum ImportSpecifier {
    Default(String),
    Namespace(String),
    Named { imported: String, local: String },
}

#[derive(Clone, Debug)]
pub struct ExportNamedSpec {
    pub local: String,
    pub exported: String,
}

#[derive(Clone, Debug)]
pub enum ExportDefaultKind {
    Func(FuncNode),
    Class(ClassNode),
    Expr(Expr),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarKind {
    Var,
    Let,
    Const,
}

#[derive(Clone, Debug)]
pub struct VarDeclarator {
    pub pat: Pattern,
    pub init: Option<Expr>,
}

#[derive(Clone, Debug)]
pub enum PropKey {
    Ident(String),
    Str(JsString),
    Num(f64),
    Computed(Box<Expr>),
    Private(String),
}

#[derive(Clone, Debug)]
pub enum Pattern {
    Ident(String),
    Member {
        obj: Box<Expr>,
        prop: MemberProp,
    },
    Array {
        elems: Vec<Option<Pattern>>,
        rest: Option<Box<Pattern>>,
    },
    Object {
        props: Vec<(PropKey, Pattern)>,
        rest: Option<Box<Pattern>>,
    },
    Default {
        pat: Box<Pattern>,
        default: Box<Expr>,
    },
}

#[derive(Clone, Debug)]
pub enum ForInit {
    Var(VarKind, Vec<VarDeclarator>),
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub enum ForEachLeft {
    Var(VarKind, Pattern),
    Target(AssignTarget),
}

#[derive(Clone, Debug)]
pub struct SwitchCase {
    pub test: Option<Expr>,
    pub body: Vec<Stmt>,
}

/// Pre-parsed metadata for a lazily deferred function body (`body` is empty
/// until delazification on first invocation).
#[derive(Clone, Debug)]
pub struct LazyFuncBody {
    /// Byte offset of the parameter list start in the root script source
    /// (`(` for functions/methods or first param token for arrow functions).
    pub params_start: u32,
    /// Byte offset of the opening `{` of the function body in the root source.
    pub body_start: u32,
    /// Exclusive byte offset immediately after the closing `}` in the root source.
    pub body_end: u32,
    /// Strictness inherited from the enclosing scope before any `"use strict"`
    /// directive inside this function's own prologue.
    pub parent_strict: bool,
    /// Whether this function was parsed inside an ES module.
    pub is_module: bool,
    /// Whether `super.prop` is allowed inside this function body.
    pub in_method: bool,
    /// Whether `super()` is allowed inside this function body.
    pub in_derived_ctor: bool,
    /// Whether `new.target` is allowed inside this function body.
    pub allow_new_target: bool,
    /// Conservatively collected identifier names referenced inside this lazy
    /// body (and any nested lazy bodies) for outer capture analysis.
    pub free_idents: Vec<String>,
    /// Unresolved `#private` names referenced inside this lazy body (validated
    /// against enclosing class private scopes).
    pub private_refs: Vec<String>,
    /// True if any direct `eval(...)` call occurs in this or a nested body.
    pub has_direct_eval: bool,
    /// True if `this` is referenced in an arrow scope reaching the enclosing fn.
    pub arrow_uses_this: bool,
    /// True if `arguments` is referenced in this function body.
    pub uses_arguments: bool,
}

#[derive(Clone, Debug)]
pub struct FuncNode {
    pub name: Option<String>,
    pub params: Vec<Pattern>,
    pub rest: Option<Box<Pattern>>,
    pub body: Vec<Stmt>,
    pub lazy: Option<Box<LazyFuncBody>>,
    /// Source byte span `(params_start, body_start, body_end)` in the owning
    /// script when parsed from source, allowing eager Tier-0 bytecode closures
    /// to promote to compiled WASM on demand once hot.
    pub source_span: Option<(u32, u32, u32)>,
    pub is_arrow: bool,
    pub is_strict: bool,
    pub is_method: bool,
    pub is_generator: bool,
    pub is_async: bool,
}

impl FuncNode {
    pub(crate) fn arrow_span(&self) -> Option<(u32, u32)> {
        let (start, _, end) = self.source_span?;
        (self.is_arrow && !self.is_async).then_some((start, end))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassElemKind {
    Method,
    Getter,
    Setter,
}

#[derive(Clone, Debug)]
pub enum ClassElem {
    Method {
        key: PropKey,
        func: FuncNode,
        kind: ClassElemKind,
        is_static: bool,
        is_private: bool,
    },
    Field {
        key: PropKey,
        init: Option<Expr>,
        is_static: bool,
        is_private: bool,
    },
    StaticBlock(Vec<Stmt>),
}

#[derive(Clone, Debug)]
pub struct ClassNode {
    pub name: Option<String>,
    pub super_class: Option<Box<Expr>>,
    pub constructor: Option<FuncNode>,
    pub elems: Vec<ClassElem>,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Empty,
    Expr(Expr),
    Block(Vec<Stmt>),
    VarDecl {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
    },
    If {
        test: Expr,
        cons: Box<Stmt>,
        alt: Option<Box<Stmt>>,
    },
    While {
        test: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        test: Expr,
    },
    For {
        init: Option<Box<ForInit>>,
        test: Option<Box<Expr>>,
        update: Option<Box<Expr>>,
        body: Box<Stmt>,
    },
    ForIn {
        left: ForEachLeft,
        right: Expr,
        body: Box<Stmt>,
    },
    ForOf {
        left: ForEachLeft,
        right: Expr,
        body: Box<Stmt>,
        is_await: bool,
    },
    Switch {
        disc: Expr,
        cases: Vec<SwitchCase>,
    },
    Labeled {
        label: String,
        body: Box<Stmt>,
    },
    Break(Option<String>),
    Continue(Option<String>),
    Return(Option<Expr>),
    Throw(Expr),
    Try {
        body: Vec<Stmt>,
        catch: Option<(Option<Pattern>, Vec<Stmt>)>,
        finally: Option<Vec<Stmt>>,
    },
    FuncDecl(FuncNode),
    ClassDecl(ClassNode),
    ImportDecl {
        specifiers: Vec<ImportSpecifier>,
        source: String,
    },
    ExportNamed {
        decl: Option<Box<Stmt>>,
        specifiers: Vec<ExportNamedSpec>,
        source: Option<String>,
    },
    ExportDefault(Box<ExportDefaultKind>),
    ExportAll {
        alias: Option<String>,
        source: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BitNot,
    Typeof,
    Void,
    Delete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateOp {
    Inc,
    Dec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Eq,
    Neq,
    StrictEq,
    StrictNeq,
    Lt,
    Le,
    Gt,
    Ge,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    In,
    Instanceof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
    Nullish,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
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
    And,
    Or,
    Nullish,
}

#[derive(Clone, Debug)]
pub enum MemberProp {
    Named(String),
    Computed(Box<Expr>),
    Private(String),
}

#[derive(Clone, Debug)]
pub enum AssignTarget {
    Ident(String),
    Member { obj: Box<Expr>, prop: MemberProp },
    Pattern(Pattern),
}

#[derive(Clone, Debug)]
pub enum ArrayElem {
    Expr(Expr),
    Spread(Expr),
    Hole,
}

#[derive(Clone, Debug)]
pub enum ObjProp {
    Prop(PropKey, Expr),
    Method(PropKey, FuncNode),
    Getter(PropKey, FuncNode),
    Setter(PropKey, FuncNode),
    Spread(Expr),
    /// Cover initialized name (`{ a = default }`) valid only in destructuring assignment patterns.
    CoverInit(String, Expr),
}

#[derive(Clone, Debug)]
pub enum CallArg {
    Expr(Expr),
    Spread(Expr),
}

#[derive(Clone, Debug)]
pub enum Expr {
    Null,
    Bool(bool),
    Number(f64),
    BigInt(String),
    Str(JsString),
    RegExp {
        pattern: String,
        flags: String,
    },
    This,
    NewTarget,
    ImportMeta,
    DynamicImport(Box<Expr>),
    Ident(String),
    Array(Vec<ArrayElem>),
    Object(Vec<ObjProp>),
    Template {
        quasis: Vec<JsString>,
        exprs: Vec<Expr>,
    },
    TaggedTemplate {
        tag: Box<Expr>,
        cooked: Vec<Option<JsString>>,
        raw: Vec<JsString>,
        exprs: Vec<Expr>,
    },
    Function(Box<FuncNode>),
    Arrow(Box<FuncNode>),
    Class(Box<ClassNode>),
    Unary(UnaryOp, Box<Expr>),
    Update {
        op: UpdateOp,
        prefix: bool,
        target: AssignTarget,
    },
    Binary(BinOp, Box<Expr>, Box<Expr>),
    PrivateIn {
        name: String,
        rhs: Box<Expr>,
    },
    Logical(LogicOp, Box<Expr>, Box<Expr>),
    Assign {
        op: AssignOp,
        left: AssignTarget,
        right: Box<Expr>,
    },
    Conditional {
        test: Box<Expr>,
        cons: Box<Expr>,
        alt: Box<Expr>,
    },
    Sequence(Vec<Expr>),
    Member {
        obj: Box<Expr>,
        prop: MemberProp,
        optional: bool,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
        optional: bool,
    },
    New {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
    SuperCall(Vec<CallArg>),
    SuperMember(MemberProp),
    Yield {
        arg: Option<Box<Expr>>,
        delegate: bool,
    },
    Await(Box<Expr>),
}

#[inline]
fn is_leaf_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::This
            | Expr::NewTarget
            | Expr::ImportMeta
            | Expr::Ident(_)
    )
}

#[inline]
fn push_if_non_leaf(slot: &mut Expr, out: &mut Vec<Expr>) {
    if !is_leaf_expr(slot) {
        out.push(core::mem::replace(slot, Expr::Null));
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        if is_leaf_expr(self) {
            return;
        }
        let mut stack: Vec<Expr> = Vec::new();
        drain_expr_children(self, &mut stack);
        while let Some(mut child) = stack.pop() {
            drain_expr_children(&mut child, &mut stack);
        }
    }
}

/// Moves nested non-leaf child [`Expr`] subtrees out of `expr` into `out`
/// (replacing them with [`Expr::Null`]) so dropping arbitrarily deep
/// left-associative chains (`a+b+...`, `b.b(1).b(1)...`, `a||b||...`) uses
/// O(1) call stack while shallow leaf expressions drop with zero `Vec` allocs.
fn drain_expr_children(expr: &mut Expr, out: &mut Vec<Expr>) {
    match expr {
        Expr::DynamicImport(a)
        | Expr::Unary(_, a)
        | Expr::PrivateIn { rhs: a, .. }
        | Expr::Await(a) => {
            push_if_non_leaf(a.as_mut(), out);
        }
        Expr::Yield { arg: Some(a), .. } => {
            push_if_non_leaf(a.as_mut(), out);
        }
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            push_if_non_leaf(a.as_mut(), out);
            push_if_non_leaf(b.as_mut(), out);
        }
        Expr::Conditional { test, cons, alt } => {
            push_if_non_leaf(test.as_mut(), out);
            push_if_non_leaf(cons.as_mut(), out);
            push_if_non_leaf(alt.as_mut(), out);
        }
        Expr::Member { obj, prop, .. } => {
            push_if_non_leaf(obj.as_mut(), out);
            if let MemberProp::Computed(k) = prop {
                push_if_non_leaf(k.as_mut(), out);
            }
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            push_if_non_leaf(callee.as_mut(), out);
            for a in args.iter_mut() {
                let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                push_if_non_leaf(e, out);
            }
        }
        Expr::Assign { left, right, .. } => {
            push_if_non_leaf(right.as_mut(), out);
            if let AssignTarget::Member { obj, prop } = left {
                push_if_non_leaf(obj.as_mut(), out);
                if let MemberProp::Computed(k) = prop {
                    push_if_non_leaf(k.as_mut(), out);
                }
            }
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            push_if_non_leaf(tag.as_mut(), out);
            for e in exprs.iter_mut() {
                push_if_non_leaf(e, out);
            }
        }
        Expr::Sequence(es) | Expr::Template { exprs: es, .. } => {
            for e in es.iter_mut() {
                push_if_non_leaf(e, out);
            }
        }
        _ => {}
    }
}
