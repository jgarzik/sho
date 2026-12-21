//! Pure-Rust WebAssembly Interface Types (WIT) text parser, multi-file package
//! resolver, and Component Model conformance checker.
//!
//! Zero external dependencies beyond `std`. Enforces configurable [`WitLimits`]
//! on input size, token count, nesting depth, and resolved item counts.

mod check;
mod lexer;
mod parser;
mod resolve;

use std::fmt;
use std::path::Path;

pub use check::{ConformanceError, ConformanceReport, validate_component_against_world};
pub use resolve::{Resolve, ResolvedInterface, ResolvedPackage, ResolvedWorld, WorldExtern};

/// Source location within a WIT text file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub offset: usize,
    pub line: u32,
    pub col: u32,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Configurable DoS limits enforced during WIT lexing, parsing, and resolution.
#[derive(Clone, Copy, Debug)]
pub struct WitLimits {
    pub max_bytes: usize,
    pub max_tokens: usize,
    pub max_ident_bytes: usize,
    pub max_nesting_depth: usize,
    pub max_files: usize,
    pub max_items: usize,
}

impl Default for WitLimits {
    fn default() -> Self {
        Self {
            max_bytes: 8 * 1024 * 1024,
            max_tokens: 512_000,
            max_ident_bytes: 1_024,
            max_nesting_depth: 64,
            max_files: 512,
            max_items: 16_384,
        }
    }
}

/// Error returned while lexing, parsing, or resolving WIT documents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitError {
    Syntax { span: Span, message: String },
    Resolve(String),
    Io(String),
    LimitExceeded(&'static str),
}

impl fmt::Display for WitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { span, message } => write!(f, "WIT syntax error at {span}: {message}"),
            Self::Resolve(msg) => write!(f, "WIT resolve error: {msg}"),
            Self::Io(msg) => write!(f, "WIT I/O error: {msg}"),
            Self::LimitExceeded(what) => write!(f, "WIT limit exceeded: {what}"),
        }
    }
}

impl std::error::Error for WitError {}

/// Semantic version attached to a WIT package or `@since`/`@deprecated` gate.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
    pub build: Option<String>,
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if let Some(pre) = &self.pre {
            write!(f, "-{pre}")?;
        }
        if let Some(build) = &self.build {
            write!(f, "+{build}")?;
        }
        Ok(())
    }
}

/// Qualified WIT package name, e.g. `wasi:http@0.2.0` or `foo:bar:baz@1.0.0`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PackageName {
    pub namespace: String,
    pub name: String,
    pub version: Option<SemVer>,
}

impl PackageName {
    /// Returns the unversioned `namespace:name` prefix.
    pub fn base_name(&self) -> String {
        format!("{}:{}", self.namespace, self.name)
    }

    /// Formats an interface/world qualified identifier in this package:
    /// `namespace:name/item[@version]`.
    pub fn qualified_item(&self, item: &str) -> String {
        match &self.version {
            Some(v) => format!("{}:{}/{item}@{v}", self.namespace, self.name),
            None => format!("{}:{}/{item}", self.namespace, self.name),
        }
    }
}

impl fmt::Display for PackageName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.namespace, self.name)?;
        if let Some(v) = &self.version {
            write!(f, "@{v}")?;
        }
        Ok(())
    }
}

/// Stability gate attribute (`@since`, `@unstable`, `@deprecated`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gate {
    Since {
        version: SemVer,
        feature: Option<String>,
    },
    Unstable {
        feature: String,
    },
    Deprecated {
        version: SemVer,
    },
}

/// Primitive WIT value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveType {
    Bool,
    U8,
    U16,
    U32,
    U64,
    S8,
    S16,
    S32,
    S64,
    F32,
    F64,
    Char,
    String,
    ErrorContext,
}

/// Type expression inside a WIT declaration or function signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRef {
    Primitive(PrimitiveType),
    Named(String),
    List(Box<TypeRef>),
    FixedList(Box<TypeRef>, u64),
    Option(Box<TypeRef>),
    Result {
        ok: Option<Box<TypeRef>>,
        err: Option<Box<TypeRef>>,
    },
    Tuple(Vec<TypeRef>),
    Own(String),
    Borrow(String),
    Future(Option<Box<TypeRef>>),
    Stream(Option<Box<TypeRef>>),
}

/// Kind of a named type definition inside an interface or world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeDefKind {
    Alias(TypeRef),
    Record(Vec<(String, TypeRef)>),
    Variant(Vec<(String, Option<TypeRef>)>),
    Enum(Vec<String>),
    Flags(Vec<String>),
    Resource(ResourceDef),
}

/// Resource declaration and its optional method set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceDef {
    pub methods: Vec<FuncDef>,
}

/// Named type definition (`type`, `record`, `variant`, `enum`, `flags`, `resource`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeDef {
    pub name: String,
    pub gates: Vec<Gate>,
    pub kind: TypeDefKind,
    pub span: Span,
}

/// Kind of function inside an interface, resource, or world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuncKind {
    Freestanding,
    Constructor,
    Method,
    Static,
}

/// Return type of a WIT function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuncResults {
    None,
    Anon(TypeRef),
    Named(Vec<(String, TypeRef)>),
}

impl FuncResults {
    /// Number of top-level WIT result values (`0`, `1`, or `N` named results).
    pub fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Anon(_) => 1,
            Self::Named(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Function signature declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncDef {
    pub name: String,
    pub kind: FuncKind,
    pub is_async: bool,
    pub params: Vec<(String, TypeRef)>,
    pub results: FuncResults,
    pub gates: Vec<Gate>,
    pub span: Span,
}

/// Reference to an interface or world either in the current package or a foreign package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsePath {
    Local(String),
    Package { pkg: PackageName, item: String },
}

/// `use path.{a, b as c};` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UseStmt {
    pub path: UsePath,
    pub names: Vec<(String, Option<String>)>,
    pub gates: Vec<Gate>,
    pub span: Span,
}

/// Top-level `use pkg/iface [as alias];` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopLevelUse {
    pub path: UsePath,
    pub as_name: Option<String>,
    pub gates: Vec<Gate>,
    pub span: Span,
}

/// Item declared inside a WIT `interface`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterfaceItem {
    Use(UseStmt),
    Type(TypeDef),
    Func(FuncDef),
}

/// WIT `interface` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interface {
    pub name: String,
    pub gates: Vec<Gate>,
    pub items: Vec<InterfaceItem>,
    pub span: Span,
}

/// Target of a world `import` or `export` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldExternKind {
    /// `import foo:bar/baz@0.2.0;` or `import local-iface;`
    InterfacePath(UsePath),
    /// `import name: interface { ... }`
    InlineInterface {
        name: String,
        items: Vec<InterfaceItem>,
    },
    /// `import name: func(...);`
    Func(FuncDef),
}

/// Item declared inside a WIT `world`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldItem {
    Use(UseStmt),
    Type(TypeDef),
    Import {
        kind: WorldExternKind,
        gates: Vec<Gate>,
        span: Span,
    },
    Export {
        kind: WorldExternKind,
        gates: Vec<Gate>,
        span: Span,
    },
    Include {
        from: UsePath,
        renames: Vec<(String, String)>,
        gates: Vec<Gate>,
        span: Span,
    },
}

/// WIT `world` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct World {
    pub name: String,
    pub gates: Vec<Gate>,
    pub items: Vec<WorldItem>,
    pub span: Span,
}

/// Top-level declaration inside a WIT file or nested `package` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TopItem {
    Interface(Interface),
    World(World),
    Use(TopLevelUse),
    NestedPackage(Document),
}

/// Parsed single WIT document (or nested `package ns:name { ... }` block).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Document {
    pub package: Option<PackageName>,
    pub items: Vec<TopItem>,
}

/// Parse a single WIT document from text using default [`WitLimits`].
pub fn parse_wit_str(src: &str) -> Result<Document, WitError> {
    parse_wit_str_with_limits(src, WitLimits::default())
}

/// Parse a single WIT document from text enforcing `limits`.
pub fn parse_wit_str_with_limits(src: &str, limits: WitLimits) -> Result<Document, WitError> {
    let tokens = lexer::lex(src, limits)?;
    parser::parse_document(&tokens, limits)
}

/// Parse and resolve a WIT file or package directory (including `deps/`) using default limits.
pub fn parse_wit_path(path: &Path) -> Result<Resolve, WitError> {
    Resolve::parse_path(path)
}

#[cfg(test)]
mod tests;
