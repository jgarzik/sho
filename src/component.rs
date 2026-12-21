//! Pure-Rust WebAssembly Component Model binary decoder, structural validator,
//! and compact execution-plan encoder.
//!
//! Implements the Component Model MVP binary format (`\0asm\x0d\x00\x01\x00`),
//! decoding all standard sections (custom, core module, core instance, core
//! type, nested component, component instance, alias, component type, canonical
//! lift/lower/resource ops, start, import, export) with strict DoS limits and
//! explicit rejection of unknown or unimplemented post-MVP opcodes.

use std::fmt;

use crate::binary;

/// Component Model binary preamble: `\0asm`, version `0x000d` (13), layer `0x0001` (1).
pub const COMPONENT_PREAMBLE: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];

/// Magic prefix and version for the compact validated execution plan passed to `shomado-wasi`.
pub use sho_abi::shcp::{PLAN_MAGIC, PLAN_VERSION};

/// Returns `true` when `bytes` begins with the WebAssembly Component Model preamble.
#[inline]
pub fn is_component_binary(bytes: &[u8]) -> bool {
    bytes.len() >= COMPONENT_PREAMBLE.len() && bytes[..8] == COMPONENT_PREAMBLE
}

/// Returns `true` when `bytes` is a Core WebAssembly module importing from
/// `"wasi_snapshot_preview1"`.
pub fn is_core_wasi_preview1(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || bytes[..8] != [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] {
        return false;
    }
    let Ok(m) = binary::decode_module(bytes) else {
        return false;
    };
    m.imports
        .iter()
        .any(|imp| imp.module == "wasi_snapshot_preview1")
}

/// Configurable DoS limits enforced while decoding a Component Model binary.
#[derive(Clone, Copy, Debug)]
pub struct ComponentLimits {
    pub max_bytes: usize,
    pub max_nesting_depth: usize,
    pub max_sections: usize,
    pub max_core_modules: usize,
    pub max_core_instances: usize,
    pub max_core_types: usize,
    pub max_components: usize,
    pub max_instances: usize,
    pub max_types: usize,
    pub max_aliases: usize,
    pub max_canons: usize,
    pub max_imports: usize,
    pub max_exports: usize,
    pub max_vec_len: usize,
    pub max_name_bytes: usize,
}

impl Default for ComponentLimits {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_nesting_depth: 16,
            max_sections: 4_096,
            max_core_modules: 256,
            max_core_instances: 2_048,
            max_core_types: 4_096,
            max_components: 128,
            max_instances: 2_048,
            max_types: 8_192,
            max_aliases: 8_192,
            max_canons: 8_192,
            max_imports: 2_048,
            max_exports: 2_048,
            max_vec_len: 16_384,
            max_name_bytes: 4_096,
        }
    }
}

/// Error returned while decoding or validating a Component Model binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentError {
    BadPreamble,
    UnexpectedEof,
    InvalidLeb128,
    InvalidUtf8,
    TrailingBytes { section_id: u8, remaining: usize },
    Malformed(String),
    LimitExceeded(&'static str),
    UnsupportedFeature(String),
    InvalidCoreModule(String),
    InvalidIndex { kind: &'static str, index: u32 },
}

impl fmt::Display for ComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadPreamble => write!(f, "invalid WebAssembly component binary preamble"),
            Self::UnexpectedEof => write!(f, "unexpected end of component binary"),
            Self::InvalidLeb128 => write!(f, "invalid LEB128 integer in component binary"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in component binary"),
            Self::TrailingBytes {
                section_id,
                remaining,
            } => write!(
                f,
                "trailing {remaining} byte(s) in component section {section_id}"
            ),
            Self::Malformed(msg) => write!(f, "malformed component binary: {msg}"),
            Self::LimitExceeded(what) => write!(f, "component decode limit exceeded: {what}"),
            Self::UnsupportedFeature(feat) => {
                write!(f, "unsupported Component Model feature: {feat}")
            }
            Self::InvalidCoreModule(msg) => {
                write!(f, "invalid embedded core module in component: {msg}")
            }
            Self::InvalidIndex { kind, index } => {
                write!(f, "out-of-bounds component {kind} index {index}")
            }
        }
    }
}

impl std::error::Error for ComponentError {}

// ---------------------------------------------------------------------------
// Component Model AST
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CoreSort {
    Func = 0x00,
    Table = 0x01,
    Memory = 0x02,
    Global = 0x03,
    Type = 0x10,
    Module = 0x11,
    Instance = 0x12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    Core(CoreSort),
    Func,
    Value,
    Type,
    Component,
    Instance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrimValType {
    Bool = 0x7f,
    S8 = 0x7e,
    U8 = 0x7d,
    S16 = 0x7c,
    U16 = 0x7b,
    S32 = 0x7a,
    U32 = 0x79,
    S64 = 0x78,
    U64 = 0x77,
    F32 = 0x76,
    F64 = 0x75,
    Char = 0x74,
    String = 0x73,
    ErrorContext = 0x64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentValType {
    Primitive(PrimValType),
    Defined(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DefinedType {
    Primitive(PrimValType),
    Record(Vec<(String, ComponentValType)>),
    Variant(Vec<(String, Option<ComponentValType>)>),
    List(ComponentValType),
    Tuple(Vec<ComponentValType>),
    Flags(Vec<String>),
    Enum(Vec<String>),
    Option(ComponentValType),
    Result {
        ok: Option<ComponentValType>,
        err: Option<ComponentValType>,
    },
    Own(u32),
    Borrow(u32),
    Future(Option<ComponentValType>),
    Stream(Option<ComponentValType>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentFuncType {
    pub is_async: bool,
    pub params: Vec<(String, ComponentValType)>,
    pub result: Option<ComponentValType>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeBound {
    Eq(u32),
    SubResource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueBound {
    Eq(u32),
    Type(ComponentValType),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExternDesc {
    CoreModule(u32),
    Func(u32),
    Value(ValueBound),
    Type(TypeBound),
    Component(u32),
    Instance(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstanceDecl {
    CoreType(CoreType),
    Type(ComponentType),
    Alias(Alias),
    Export { name: String, desc: ExternDesc },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentDecl {
    CoreType(CoreType),
    Type(ComponentType),
    Alias(Alias),
    Import { name: String, desc: ExternDesc },
    Export { name: String, desc: ExternDesc },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentType {
    Defined(DefinedType),
    Func(ComponentFuncType),
    Component(Vec<ComponentDecl>),
    Instance(Vec<InstanceDecl>),
    Resource { rep: u8, dtor: Option<u32> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreType {
    Func {
        params: Vec<u8>,
        results: Vec<u8>,
    },
    Module {
        imports: Vec<(String, String)>,
        exports: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreInstance {
    Instantiate {
        module_idx: u32,
        args: Vec<(String, u32)>,
    },
    FromExports(Vec<(String, CoreSort, u32)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentInstance {
    Instantiate {
        component_idx: u32,
        args: Vec<(String, Sort, u32)>,
    },
    FromExports(Vec<(String, Sort, u32)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasTarget {
    Export { instance_idx: u32, name: String },
    CoreExport { instance_idx: u32, name: String },
    Outer { count: u32, index: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alias {
    pub sort: Sort,
    pub target: AliasTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringEncoding {
    Utf8,
    Utf16,
    Latin1Utf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonOpt {
    Encoding(StringEncoding),
    Memory(u32),
    Realloc(u32),
    PostReturn(u32),
    Async,
    Callback(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Canon {
    Lift {
        core_func_idx: u32,
        opts: Vec<CanonOpt>,
        type_idx: u32,
    },
    Lower {
        func_idx: u32,
        opts: Vec<CanonOpt>,
    },
    ResourceNew {
        type_idx: u32,
    },
    ResourceDrop {
        type_idx: u32,
    },
    ResourceRep {
        type_idx: u32,
    },
    TaskCancel,
    SubtaskCancel {
        async_: bool,
    },
    TaskReturn {
        result: Option<ComponentValType>,
        opts: Vec<CanonOpt>,
    },
    ContextGet {
        ty: u8,
        slot: u32,
    },
    ContextSet {
        ty: u8,
        slot: u32,
    },
    ThreadYield,
    SubtaskDrop,
    StreamNew {
        type_idx: u32,
    },
    StreamRead {
        type_idx: u32,
        opts: Vec<CanonOpt>,
    },
    StreamWrite {
        type_idx: u32,
        opts: Vec<CanonOpt>,
    },
    StreamCancelRead {
        type_idx: u32,
        async_: bool,
    },
    StreamCancelWrite {
        type_idx: u32,
        async_: bool,
    },
    StreamDropReadable {
        type_idx: u32,
    },
    StreamDropWritable {
        type_idx: u32,
    },
    FutureNew {
        type_idx: u32,
    },
    FutureRead {
        type_idx: u32,
        opts: Vec<CanonOpt>,
    },
    FutureWrite {
        type_idx: u32,
        opts: Vec<CanonOpt>,
    },
    FutureCancelRead {
        type_idx: u32,
        async_: bool,
    },
    FutureCancelWrite {
        type_idx: u32,
        async_: bool,
    },
    FutureDropReadable {
        type_idx: u32,
    },
    FutureDropWritable {
        type_idx: u32,
    },
    ErrorContextNew {
        opts: Vec<CanonOpt>,
    },
    ErrorContextDebugMessage {
        opts: Vec<CanonOpt>,
    },
    ErrorContextDrop,
    WaitableSetNew,
    WaitableSetWait {
        memory: u32,
    },
    WaitableSetPoll {
        memory: u32,
    },
    WaitableSetDrop,
    WaitableJoin,
    BackpressureInc,
    BackpressureDec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentImport {
    pub name: String,
    pub desc: ExternDesc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentExport {
    pub name: String,
    pub sort: Sort,
    pub idx: u32,
    pub desc: Option<ExternDesc>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentStart {
    pub func_idx: u32,
    pub args: Vec<u32>,
    pub results: u32,
}

/// Ordered declaration step preserving section interleaving order for instantiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentItem {
    CoreModule(u32),
    CoreInstance(u32),
    CoreType(u32),
    NestedComponent(u32),
    Instance(u32),
    Alias(u32),
    Type(u32),
    Canon(u32),
    Start,
    Import(u32),
    Export(u32),
}

/// Decoded and structurally validated WebAssembly Component Model module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Component {
    pub core_modules: Vec<Vec<u8>>,
    pub core_instances: Vec<CoreInstance>,
    pub core_types: Vec<CoreType>,
    pub components: Vec<Component>,
    pub instances: Vec<ComponentInstance>,
    pub aliases: Vec<Alias>,
    pub types: Vec<ComponentType>,
    pub canons: Vec<Canon>,
    pub start: Option<ComponentStart>,
    pub imports: Vec<ComponentImport>,
    pub exports: Vec<ComponentExport>,
    pub items: Vec<ComponentItem>,
}

/// Decodes and validates a Component Model binary using default [`ComponentLimits`].
pub fn decode_component(bytes: &[u8]) -> Result<Component, ComponentError> {
    decode_component_with_limits(bytes, ComponentLimits::default())
}

/// Decodes and validates a Component Model binary enforcing `limits`.
pub fn decode_component_with_limits(
    bytes: &[u8],
    limits: ComponentLimits,
) -> Result<Component, ComponentError> {
    decode_component_inner(bytes, limits, 0)
}

fn decode_component_inner(
    bytes: &[u8],
    limits: ComponentLimits,
    depth: usize,
) -> Result<Component, ComponentError> {
    if depth > limits.max_nesting_depth {
        return Err(ComponentError::LimitExceeded("component nesting depth"));
    }
    if bytes.len() > limits.max_bytes {
        return Err(ComponentError::LimitExceeded("component binary size"));
    }
    if !is_component_binary(bytes) {
        return Err(ComponentError::BadPreamble);
    }

    let mut r = Reader::new(&bytes[8..], limits);
    let mut comp = Component::default();
    let mut section_count = 0usize;

    while !r.is_eof() {
        section_count += 1;
        if section_count > limits.max_sections {
            return Err(ComponentError::LimitExceeded("component sections"));
        }
        let sec_id = r.read_u8()?;
        let sec_len = r.read_u32()? as usize;
        let payload = r.read_slice(sec_len)?;
        let mut sr = Reader::new(payload, limits);

        match sec_id {
            0 => {
                // Custom section: validate UTF-8 name, ignore payload.
                let _name = sr.read_name()?;
                continue;
            }
            1 => {
                // Core module section: full payload is one Core WebAssembly binary.
                if comp.core_modules.len() >= limits.max_core_modules {
                    return Err(ComponentError::LimitExceeded("core modules"));
                }
                binary::decode_module(payload)
                    .map_err(|e| ComponentError::InvalidCoreModule(e.to_string()))?;
                let idx = comp.core_modules.len() as u32;
                comp.core_modules.push(payload.to_vec());
                comp.items.push(ComponentItem::CoreModule(idx));
                continue;
            }
            2 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.core_instances.len() >= limits.max_core_instances {
                        return Err(ComponentError::LimitExceeded("core instances"));
                    }
                    let inst = sr.read_core_instance()?;
                    let idx = comp.core_instances.len() as u32;
                    comp.core_instances.push(inst);
                    comp.items.push(ComponentItem::CoreInstance(idx));
                }
            }
            3 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.core_types.len() >= limits.max_core_types {
                        return Err(ComponentError::LimitExceeded("core types"));
                    }
                    let ty = sr.read_core_type()?;
                    let idx = comp.core_types.len() as u32;
                    comp.core_types.push(ty);
                    comp.items.push(ComponentItem::CoreType(idx));
                }
            }
            4 => {
                if comp.components.len() >= limits.max_components {
                    return Err(ComponentError::LimitExceeded("nested components"));
                }
                let nested = decode_component_inner(payload, limits, depth + 1)?;
                let idx = comp.components.len() as u32;
                comp.components.push(nested);
                comp.items.push(ComponentItem::NestedComponent(idx));
                continue;
            }
            5 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.instances.len() >= limits.max_instances {
                        return Err(ComponentError::LimitExceeded("component instances"));
                    }
                    let inst = sr.read_component_instance()?;
                    let idx = comp.instances.len() as u32;
                    comp.instances.push(inst);
                    comp.items.push(ComponentItem::Instance(idx));
                }
            }
            6 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.aliases.len() >= limits.max_aliases {
                        return Err(ComponentError::LimitExceeded("aliases"));
                    }
                    let alias = sr.read_alias()?;
                    let idx = comp.aliases.len() as u32;
                    comp.aliases.push(alias);
                    comp.items.push(ComponentItem::Alias(idx));
                }
            }
            7 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.types.len() >= limits.max_types {
                        return Err(ComponentError::LimitExceeded("component types"));
                    }
                    let ty = sr.read_component_type()?;
                    let idx = comp.types.len() as u32;
                    comp.types.push(ty);
                    comp.items.push(ComponentItem::Type(idx));
                }
            }
            8 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.canons.len() >= limits.max_canons {
                        return Err(ComponentError::LimitExceeded("canonical definitions"));
                    }
                    let canon = sr.read_canon()?;
                    let idx = comp.canons.len() as u32;
                    comp.canons.push(canon);
                    comp.items.push(ComponentItem::Canon(idx));
                }
            }
            9 => {
                if comp.start.is_some() {
                    return Err(ComponentError::Malformed(
                        "duplicate component start section".to_owned(),
                    ));
                }
                let func_idx = sr.read_u32()?;
                let n_args = sr.read_vec_len()?;
                let mut args = Vec::with_capacity(sr.bounded_cap(n_args));
                for _ in 0..n_args {
                    args.push(sr.read_u32()?);
                }
                let results = sr.read_u32()?;
                comp.start = Some(ComponentStart {
                    func_idx,
                    args,
                    results,
                });
                comp.items.push(ComponentItem::Start);
            }
            10 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.imports.len() >= limits.max_imports {
                        return Err(ComponentError::LimitExceeded("component imports"));
                    }
                    let imp = sr.read_import()?;
                    let idx = comp.imports.len() as u32;
                    comp.imports.push(imp);
                    comp.items.push(ComponentItem::Import(idx));
                }
            }
            11 => {
                let count = sr.read_vec_len()?;
                for _ in 0..count {
                    if comp.exports.len() >= limits.max_exports {
                        return Err(ComponentError::LimitExceeded("component exports"));
                    }
                    let exp = sr.read_export()?;
                    let idx = comp.exports.len() as u32;
                    comp.exports.push(exp);
                    comp.items.push(ComponentItem::Export(idx));
                }
            }
            12 => {
                return Err(ComponentError::UnsupportedFeature(
                    "component value section (section 12)".to_owned(),
                ));
            }
            other => {
                return Err(ComponentError::UnsupportedFeature(format!(
                    "unknown component section id {other}"
                )));
            }
        }

        if !sr.is_eof() {
            return Err(ComponentError::TrailingBytes {
                section_id: sec_id,
                remaining: sr.remaining(),
            });
        }
    }

    validate_component_indices(&comp, depth)?;
    Ok(comp)
}

// ---------------------------------------------------------------------------
// Structural index-space validation
// ---------------------------------------------------------------------------

#[derive(Default)]
struct IndexSpaces {
    core_modules: u32,
    core_instances: u32,
    core_funcs: u32,
    core_tables: u32,
    core_memories: u32,
    core_globals: u32,
    core_types: u32,
    components: u32,
    instances: u32,
    funcs: u32,
    values: u32,
    types: u32,
}

impl IndexSpaces {
    fn check_sort(&self, sort: Sort, idx: u32) -> Result<(), ComponentError> {
        let (kind, limit) = match sort {
            Sort::Core(CoreSort::Func) => ("core func", self.core_funcs),
            Sort::Core(CoreSort::Table) => ("core table", self.core_tables),
            Sort::Core(CoreSort::Memory) => ("core memory", self.core_memories),
            Sort::Core(CoreSort::Global) => ("core global", self.core_globals),
            Sort::Core(CoreSort::Type) => ("core type", self.core_types),
            Sort::Core(CoreSort::Module) => ("core module", self.core_modules),
            Sort::Core(CoreSort::Instance) => ("core instance", self.core_instances),
            Sort::Func => ("func", self.funcs),
            Sort::Value => ("value", self.values),
            Sort::Type => ("type", self.types),
            Sort::Component => ("component", self.components),
            Sort::Instance => ("instance", self.instances),
        };
        if idx >= limit {
            Err(ComponentError::InvalidIndex { kind, index: idx })
        } else {
            Ok(())
        }
    }

    fn bump_sort(&mut self, sort: Sort) {
        match sort {
            Sort::Core(CoreSort::Func) => self.core_funcs += 1,
            Sort::Core(CoreSort::Table) => self.core_tables += 1,
            Sort::Core(CoreSort::Memory) => self.core_memories += 1,
            Sort::Core(CoreSort::Global) => self.core_globals += 1,
            Sort::Core(CoreSort::Type) => self.core_types += 1,
            Sort::Core(CoreSort::Module) => self.core_modules += 1,
            Sort::Core(CoreSort::Instance) => self.core_instances += 1,
            Sort::Func => self.funcs += 1,
            Sort::Value => self.values += 1,
            Sort::Type => self.types += 1,
            Sort::Component => self.components += 1,
            Sort::Instance => self.instances += 1,
        }
    }

    fn check_valtype(&self, vt: ComponentValType) -> Result<(), ComponentError> {
        if let ComponentValType::Defined(idx) = vt
            && idx >= self.types
        {
            return Err(ComponentError::InvalidIndex {
                kind: "type",
                index: idx,
            });
        }
        Ok(())
    }

    fn check_desc(&self, desc: &ExternDesc) -> Result<(), ComponentError> {
        match *desc {
            ExternDesc::CoreModule(i) => self.check_sort(Sort::Core(CoreSort::Type), i),
            ExternDesc::Func(i) | ExternDesc::Component(i) | ExternDesc::Instance(i) => {
                self.check_sort(Sort::Type, i)
            }
            ExternDesc::Value(ValueBound::Eq(i)) => self.check_sort(Sort::Value, i),
            ExternDesc::Value(ValueBound::Type(vt)) => self.check_valtype(vt),
            ExternDesc::Type(TypeBound::Eq(i)) => self.check_sort(Sort::Type, i),
            ExternDesc::Type(TypeBound::SubResource) => Ok(()),
        }
    }
}

fn validate_component_indices(comp: &Component, depth: usize) -> Result<(), ComponentError> {
    let mut sp = IndexSpaces::default();
    for item in &comp.items {
        match *item {
            ComponentItem::CoreModule(_) => sp.core_modules += 1,
            ComponentItem::CoreType(_) => sp.core_types += 1,
            ComponentItem::NestedComponent(_) => sp.components += 1,
            ComponentItem::CoreInstance(idx) => {
                match &comp.core_instances[idx as usize] {
                    CoreInstance::Instantiate { module_idx, args } => {
                        sp.check_sort(Sort::Core(CoreSort::Module), *module_idx)?;
                        for (_, inst_idx) in args {
                            sp.check_sort(Sort::Core(CoreSort::Instance), *inst_idx)?;
                        }
                    }
                    CoreInstance::FromExports(exps) => {
                        for (_, csort, item_idx) in exps {
                            sp.check_sort(Sort::Core(*csort), *item_idx)?;
                        }
                    }
                }
                sp.core_instances += 1;
            }
            ComponentItem::Instance(idx) => {
                match &comp.instances[idx as usize] {
                    ComponentInstance::Instantiate {
                        component_idx,
                        args,
                    } => {
                        sp.check_sort(Sort::Component, *component_idx)?;
                        for (_, sort, item_idx) in args {
                            sp.check_sort(*sort, *item_idx)?;
                        }
                    }
                    ComponentInstance::FromExports(exps) => {
                        for (_, sort, item_idx) in exps {
                            sp.check_sort(*sort, *item_idx)?;
                        }
                    }
                }
                sp.instances += 1;
            }
            ComponentItem::Alias(idx) => {
                let alias = &comp.aliases[idx as usize];
                match &alias.target {
                    AliasTarget::Export { instance_idx, .. } => {
                        sp.check_sort(Sort::Instance, *instance_idx)?;
                    }
                    AliasTarget::CoreExport { instance_idx, .. } => {
                        sp.check_sort(Sort::Core(CoreSort::Instance), *instance_idx)?;
                    }
                    AliasTarget::Outer { count, index } => {
                        if (*count as usize) > depth {
                            return Err(ComponentError::InvalidIndex {
                                kind: "outer component",
                                index: *count,
                            });
                        }
                        if *count == 0 {
                            sp.check_sort(alias.sort, *index)?;
                        }
                    }
                }
                sp.bump_sort(alias.sort);
            }
            ComponentItem::Type(idx) => {
                match &comp.types[idx as usize] {
                    ComponentType::Defined(dt) => match dt {
                        DefinedType::Primitive(_)
                        | DefinedType::Flags(_)
                        | DefinedType::Enum(_) => {}
                        DefinedType::Record(fields) => {
                            for (_, vt) in fields {
                                sp.check_valtype(*vt)?;
                            }
                        }
                        DefinedType::Variant(cases) => {
                            for (_, opt) in cases {
                                if let Some(vt) = opt {
                                    sp.check_valtype(*vt)?;
                                }
                            }
                        }
                        DefinedType::List(vt) | DefinedType::Option(vt) => sp.check_valtype(*vt)?,
                        DefinedType::Tuple(vts) => {
                            for vt in vts {
                                sp.check_valtype(*vt)?;
                            }
                        }
                        DefinedType::Result { ok, err } => {
                            if let Some(vt) = ok {
                                sp.check_valtype(*vt)?;
                            }
                            if let Some(vt) = err {
                                sp.check_valtype(*vt)?;
                            }
                        }
                        DefinedType::Own(r) | DefinedType::Borrow(r) => {
                            sp.check_sort(Sort::Type, *r)?;
                        }
                        DefinedType::Future(opt) | DefinedType::Stream(opt) => {
                            if let Some(vt) = opt {
                                sp.check_valtype(*vt)?;
                            }
                        }
                    },
                    ComponentType::Func(ft) => {
                        for (_, vt) in &ft.params {
                            sp.check_valtype(*vt)?;
                        }
                        if let Some(vt) = ft.result {
                            sp.check_valtype(vt)?;
                        }
                    }
                    ComponentType::Resource { dtor, .. } => {
                        if let Some(f) = dtor {
                            sp.check_sort(Sort::Core(CoreSort::Func), *f)?;
                        }
                    }
                    ComponentType::Component(_) | ComponentType::Instance(_) => {}
                }
                sp.types += 1;
            }
            ComponentItem::Canon(idx) => match &comp.canons[idx as usize] {
                Canon::Lift {
                    core_func_idx,
                    opts,
                    type_idx,
                } => {
                    sp.check_sort(Sort::Core(CoreSort::Func), *core_func_idx)?;
                    sp.check_sort(Sort::Type, *type_idx)?;
                    check_canon_opts(&sp, opts)?;
                    sp.funcs += 1;
                }
                Canon::Lower { func_idx, opts } => {
                    sp.check_sort(Sort::Func, *func_idx)?;
                    check_canon_opts(&sp, opts)?;
                    sp.core_funcs += 1;
                }
                Canon::ResourceNew { type_idx }
                | Canon::ResourceDrop { type_idx }
                | Canon::ResourceRep { type_idx }
                | Canon::StreamNew { type_idx }
                | Canon::StreamCancelRead { type_idx, .. }
                | Canon::StreamCancelWrite { type_idx, .. }
                | Canon::StreamDropReadable { type_idx }
                | Canon::StreamDropWritable { type_idx }
                | Canon::FutureNew { type_idx }
                | Canon::FutureCancelRead { type_idx, .. }
                | Canon::FutureCancelWrite { type_idx, .. }
                | Canon::FutureDropReadable { type_idx }
                | Canon::FutureDropWritable { type_idx } => {
                    sp.check_sort(Sort::Type, *type_idx)?;
                    sp.core_funcs += 1;
                }
                Canon::StreamRead { type_idx, opts }
                | Canon::StreamWrite { type_idx, opts }
                | Canon::FutureRead { type_idx, opts }
                | Canon::FutureWrite { type_idx, opts } => {
                    sp.check_sort(Sort::Type, *type_idx)?;
                    check_canon_opts(&sp, opts)?;
                    sp.core_funcs += 1;
                }
                Canon::TaskReturn { result, opts } => {
                    if let Some(vt) = result {
                        sp.check_valtype(*vt)?;
                    }
                    check_canon_opts(&sp, opts)?;
                    sp.core_funcs += 1;
                }
                Canon::ErrorContextNew { opts } | Canon::ErrorContextDebugMessage { opts } => {
                    check_canon_opts(&sp, opts)?;
                    sp.core_funcs += 1;
                }
                Canon::WaitableSetWait { memory } | Canon::WaitableSetPoll { memory } => {
                    sp.check_sort(Sort::Core(CoreSort::Memory), *memory)?;
                    sp.core_funcs += 1;
                }
                Canon::TaskCancel
                | Canon::SubtaskCancel { .. }
                | Canon::ContextGet { .. }
                | Canon::ContextSet { .. }
                | Canon::ThreadYield
                | Canon::SubtaskDrop
                | Canon::ErrorContextDrop
                | Canon::WaitableSetNew
                | Canon::WaitableSetDrop
                | Canon::WaitableJoin
                | Canon::BackpressureInc
                | Canon::BackpressureDec => {
                    sp.core_funcs += 1;
                }
            },
            ComponentItem::Start => {
                if let Some(st) = &comp.start {
                    sp.check_sort(Sort::Func, st.func_idx)?;
                    for &v in &st.args {
                        sp.check_sort(Sort::Value, v)?;
                    }
                    sp.values = sp.values.saturating_add(st.results);
                }
            }
            ComponentItem::Import(idx) => {
                let imp = &comp.imports[idx as usize];
                sp.check_desc(&imp.desc)?;
                match imp.desc {
                    ExternDesc::CoreModule(_) => sp.core_modules += 1,
                    ExternDesc::Func(_) => sp.funcs += 1,
                    ExternDesc::Value(_) => sp.values += 1,
                    ExternDesc::Type(_) => sp.types += 1,
                    ExternDesc::Component(_) => sp.components += 1,
                    ExternDesc::Instance(_) => sp.instances += 1,
                }
            }
            ComponentItem::Export(idx) => {
                let exp = &comp.exports[idx as usize];
                sp.check_sort(exp.sort, exp.idx)?;
                if let Some(desc) = &exp.desc {
                    sp.check_desc(desc)?;
                }
                sp.bump_sort(exp.sort);
            }
        }
    }
    Ok(())
}

fn check_canon_opts(sp: &IndexSpaces, opts: &[CanonOpt]) -> Result<(), ComponentError> {
    for opt in opts {
        match *opt {
            CanonOpt::Encoding(_) | CanonOpt::Async => {}
            CanonOpt::Memory(m) => sp.check_sort(Sort::Core(CoreSort::Memory), m)?,
            CanonOpt::Realloc(f) | CanonOpt::PostReturn(f) | CanonOpt::Callback(f) => {
                sp.check_sort(Sort::Core(CoreSort::Func), f)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Low-level bounded binary reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    limits: ComponentLimits,
    type_depth: usize,
    total_types: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8], limits: ComponentLimits) -> Self {
        Self {
            data,
            pos: 0,
            limits,
            type_depth: 0,
            total_types: 0,
        }
    }

    #[inline]
    fn bounded_cap(&self, n: usize) -> usize {
        n.min(self.remaining()).min(256)
    }

    fn enter_type_recursion(&mut self) -> Result<(), ComponentError> {
        self.total_types += 1;
        if self.total_types > self.limits.max_types {
            return Err(ComponentError::LimitExceeded("nested component types"));
        }
        self.type_depth += 1;
        if self.type_depth > self.limits.max_nesting_depth {
            return Err(ComponentError::LimitExceeded(
                "component type nesting depth",
            ));
        }
        Ok(())
    }

    fn leave_type_recursion(&mut self) {
        self.type_depth = self.type_depth.saturating_sub(1);
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, ComponentError> {
        let Some(&b) = self.data.get(self.pos) else {
            return Err(ComponentError::UnexpectedEof);
        };
        self.pos += 1;
        Ok(b)
    }

    fn peek_u8(&self) -> Result<u8, ComponentError> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or(ComponentError::UnexpectedEof)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], ComponentError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(ComponentError::UnexpectedEof);
        };
        if end > self.data.len() {
            return Err(ComponentError::UnexpectedEof);
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, ComponentError> {
        let mut out: u32 = 0;
        let mut shift = 0u32;
        for i in 0..5 {
            let b = self.read_u8()?;
            if i == 4 && (b & 0xf0) != 0 {
                return Err(ComponentError::InvalidLeb128);
            }
            out |= u32::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err(ComponentError::InvalidLeb128)
    }

    fn read_s33(&mut self) -> Result<i64, ComponentError> {
        let mut out: i64 = 0;
        let mut shift = 0u32;
        for i in 0..5 {
            let b = self.read_u8()?;
            out |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if i == 4 {
                    let sign_bits = b & 0x70;
                    if (b & 0x10) != 0 {
                        if sign_bits != 0x70 {
                            return Err(ComponentError::InvalidLeb128);
                        }
                        out |= !0i64 << 33;
                    } else if sign_bits != 0 {
                        return Err(ComponentError::InvalidLeb128);
                    }
                } else if (b & 0x40) != 0 {
                    out |= !0i64 << shift;
                }
                return Ok(out);
            }
        }
        Err(ComponentError::InvalidLeb128)
    }

    fn read_vec_len(&mut self) -> Result<usize, ComponentError> {
        let n = self.read_u32()? as usize;
        if n > self.limits.max_vec_len {
            return Err(ComponentError::LimitExceeded("vector length"));
        }
        Ok(n)
    }

    fn read_name(&mut self) -> Result<String, ComponentError> {
        let len = self.read_u32()? as usize;
        if len > self.limits.max_name_bytes {
            return Err(ComponentError::LimitExceeded("name length"));
        }
        let s = self.read_slice(len)?;
        std::str::from_utf8(s)
            .map(str::to_owned)
            .map_err(|_| ComponentError::InvalidUtf8)
    }

    fn read_extern_name(&mut self) -> Result<String, ComponentError> {
        let tag = self.read_u8()?;
        match tag {
            0x00 | 0x01 => self.read_name(),
            other => Err(ComponentError::Malformed(format!(
                "invalid externname tag 0x{other:02x}"
            ))),
        }
    }

    fn read_core_sort(&mut self) -> Result<CoreSort, ComponentError> {
        match self.read_u8()? {
            0x00 => Ok(CoreSort::Func),
            0x01 => Ok(CoreSort::Table),
            0x02 => Ok(CoreSort::Memory),
            0x03 => Ok(CoreSort::Global),
            0x10 => Ok(CoreSort::Type),
            0x11 => Ok(CoreSort::Module),
            0x12 => Ok(CoreSort::Instance),
            other => Err(ComponentError::Malformed(format!(
                "invalid core sort 0x{other:02x}"
            ))),
        }
    }

    fn read_sort(&mut self) -> Result<Sort, ComponentError> {
        match self.read_u8()? {
            0x00 => Ok(Sort::Core(self.read_core_sort()?)),
            0x01 => Ok(Sort::Func),
            0x02 => Ok(Sort::Value),
            0x03 => Ok(Sort::Type),
            0x04 => Ok(Sort::Component),
            0x05 => Ok(Sort::Instance),
            other => Err(ComponentError::Malformed(format!(
                "invalid component sort 0x{other:02x}"
            ))),
        }
    }

    fn read_prim_valtype(&mut self, b: u8) -> Result<PrimValType, ComponentError> {
        match b {
            0x7f => Ok(PrimValType::Bool),
            0x7e => Ok(PrimValType::S8),
            0x7d => Ok(PrimValType::U8),
            0x7c => Ok(PrimValType::S16),
            0x7b => Ok(PrimValType::U16),
            0x7a => Ok(PrimValType::S32),
            0x79 => Ok(PrimValType::U32),
            0x78 => Ok(PrimValType::S64),
            0x77 => Ok(PrimValType::U64),
            0x76 => Ok(PrimValType::F32),
            0x75 => Ok(PrimValType::F64),
            0x74 => Ok(PrimValType::Char),
            0x73 => Ok(PrimValType::String),
            0x64 => Ok(PrimValType::ErrorContext),
            other => Err(ComponentError::Malformed(format!(
                "invalid primitive valtype 0x{other:02x}"
            ))),
        }
    }

    fn read_valtype(&mut self) -> Result<ComponentValType, ComponentError> {
        let first = self.peek_u8()?;
        if (0x73..=0x7f).contains(&first) || first == 0x64 {
            let b = self.read_u8()?;
            return Ok(ComponentValType::Primitive(self.read_prim_valtype(b)?));
        }
        let v = self.read_s33()?;
        if v < 0 || v > i64::from(u32::MAX) {
            return Err(ComponentError::Malformed(format!(
                "invalid component valtype s33 {v}"
            )));
        }
        Ok(ComponentValType::Defined(v as u32))
    }

    fn read_core_instance(&mut self) -> Result<CoreInstance, ComponentError> {
        match self.read_u8()? {
            0x00 => {
                let module_idx = self.read_u32()?;
                let n = self.read_vec_len()?;
                let mut args = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_name()?;
                    let kind = self.read_u8()?;
                    if kind != 0x12 {
                        return Err(ComponentError::Malformed(format!(
                            "unexpected core instantiate arg sort 0x{kind:02x}"
                        )));
                    }
                    let inst_idx = self.read_u32()?;
                    args.push((name, inst_idx));
                }
                Ok(CoreInstance::Instantiate { module_idx, args })
            }
            0x01 => {
                let n = self.read_vec_len()?;
                let mut exps = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_name()?;
                    let sort = self.read_core_sort()?;
                    let idx = self.read_u32()?;
                    exps.push((name, sort, idx));
                }
                Ok(CoreInstance::FromExports(exps))
            }
            other => Err(ComponentError::Malformed(format!(
                "invalid core instance tag 0x{other:02x}"
            ))),
        }
    }

    fn read_core_type(&mut self) -> Result<CoreType, ComponentError> {
        self.enter_type_recursion()?;
        let res = self.read_core_type_inner();
        self.leave_type_recursion();
        res
    }

    fn read_core_type_inner(&mut self) -> Result<CoreType, ComponentError> {
        match self.read_u8()? {
            0x60 => {
                let np = self.read_vec_len()?;
                let params = self.read_slice(np)?.to_vec();
                let nr = self.read_vec_len()?;
                let results = self.read_slice(nr)?.to_vec();
                Ok(CoreType::Func { params, results })
            }
            0x50 => {
                // Core module type declaration list.
                let n = self.read_vec_len()?;
                let mut imports = Vec::new();
                let mut exports = Vec::new();
                for _ in 0..n {
                    match self.read_u8()? {
                        0x00 => {
                            let m = self.read_name()?;
                            let name = self.read_name()?;
                            self.skip_core_import_desc()?;
                            imports.push((m, name));
                        }
                        0x01 => {
                            let _ = self.read_core_type()?;
                        }
                        0x02 => {
                            // Core outer alias inside module type: sort (u8), target (0x01), count, idx.
                            let _sort = self.read_core_sort()?;
                            let tag = self.read_u8()?;
                            if tag != 0x01 {
                                return Err(ComponentError::Malformed(format!(
                                    "invalid core alias target 0x{tag:02x}"
                                )));
                            }
                            let _count = self.read_u32()?;
                            let _idx = self.read_u32()?;
                        }
                        0x03 => {
                            let name = self.read_name()?;
                            self.skip_core_import_desc()?;
                            exports.push(name);
                        }
                        other => {
                            return Err(ComponentError::Malformed(format!(
                                "invalid core module type decl 0x{other:02x}"
                            )));
                        }
                    }
                }
                Ok(CoreType::Module { imports, exports })
            }
            other => Err(ComponentError::UnsupportedFeature(format!(
                "core type opcode 0x{other:02x}"
            ))),
        }
    }

    fn skip_core_import_desc(&mut self) -> Result<(), ComponentError> {
        match self.read_u8()? {
            0x00 => {
                let _tidx = self.read_u32()?;
            }
            0x01 => {
                // table: reftype + limits
                let _reftype = self.read_u8()?;
                self.skip_core_limits()?;
            }
            0x02 => {
                // memory: limits
                self.skip_core_limits()?;
            }
            0x03 => {
                // global: valtype + mutability
                let _vt = self.read_u8()?;
                let _mut = self.read_u8()?;
            }
            0x04 => {
                // tag: attr + typeidx
                let _attr = self.read_u8()?;
                let _tidx = self.read_u32()?;
            }
            other => {
                return Err(ComponentError::Malformed(format!(
                    "invalid core import desc 0x{other:02x}"
                )));
            }
        }
        Ok(())
    }

    fn skip_core_limits(&mut self) -> Result<(), ComponentError> {
        let flags = self.read_u8()?;
        let _min = self.read_u32()?;
        if (flags & 0x01) != 0 {
            let _max = self.read_u32()?;
        }
        Ok(())
    }

    fn read_component_instance(&mut self) -> Result<ComponentInstance, ComponentError> {
        match self.read_u8()? {
            0x00 => {
                let component_idx = self.read_u32()?;
                let n = self.read_vec_len()?;
                let mut args = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_name()?;
                    let sort = self.read_sort()?;
                    let idx = self.read_u32()?;
                    args.push((name, sort, idx));
                }
                Ok(ComponentInstance::Instantiate {
                    component_idx,
                    args,
                })
            }
            0x01 => {
                let n = self.read_vec_len()?;
                let mut exps = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_extern_name()?;
                    let sort = self.read_sort()?;
                    let idx = self.read_u32()?;
                    exps.push((name, sort, idx));
                }
                Ok(ComponentInstance::FromExports(exps))
            }
            other => Err(ComponentError::Malformed(format!(
                "invalid component instance tag 0x{other:02x}"
            ))),
        }
    }

    fn read_alias(&mut self) -> Result<Alias, ComponentError> {
        let sort = self.read_sort()?;
        let target = match self.read_u8()? {
            0x00 => {
                let instance_idx = self.read_u32()?;
                let name = self.read_name()?;
                AliasTarget::Export { instance_idx, name }
            }
            0x01 => {
                let instance_idx = self.read_u32()?;
                let name = self.read_name()?;
                AliasTarget::CoreExport { instance_idx, name }
            }
            0x02 => {
                let count = self.read_u32()?;
                let index = self.read_u32()?;
                AliasTarget::Outer { count, index }
            }
            other => {
                return Err(ComponentError::Malformed(format!(
                    "invalid alias target tag 0x{other:02x}"
                )));
            }
        };
        Ok(Alias { sort, target })
    }

    fn read_component_type(&mut self) -> Result<ComponentType, ComponentError> {
        self.enter_type_recursion()?;
        let res = self.read_component_type_inner();
        self.leave_type_recursion();
        res
    }

    fn read_component_type_inner(&mut self) -> Result<ComponentType, ComponentError> {
        let tag = self.read_u8()?;
        match tag {
            0x73..=0x7f | 0x64 => Ok(ComponentType::Defined(DefinedType::Primitive(
                self.read_prim_valtype(tag)?,
            ))),
            0x72 => {
                let n = self.read_vec_len()?;
                let mut fields = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_name()?;
                    let vt = self.read_valtype()?;
                    fields.push((name, vt));
                }
                Ok(ComponentType::Defined(DefinedType::Record(fields)))
            }
            0x71 => {
                let n = self.read_vec_len()?;
                let mut cases = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    let name = self.read_name()?;
                    let payload = match self.read_u8()? {
                        0x00 => None,
                        0x01 => Some(self.read_valtype()?),
                        other => {
                            return Err(ComponentError::Malformed(format!(
                                "invalid variant payload flag 0x{other:02x}"
                            )));
                        }
                    };
                    // `refines` byte (must be 0x00 in MVP; 0x01 + u32 deprecated).
                    match self.read_u8()? {
                        0x00 => {}
                        0x01 => {
                            let _ = self.read_u32()?;
                        }
                        other => {
                            return Err(ComponentError::Malformed(format!(
                                "invalid variant refines flag 0x{other:02x}"
                            )));
                        }
                    }
                    cases.push((name, payload));
                }
                Ok(ComponentType::Defined(DefinedType::Variant(cases)))
            }
            0x70 => Ok(ComponentType::Defined(DefinedType::List(
                self.read_valtype()?,
            ))),
            0x6f => {
                let n = self.read_vec_len()?;
                let mut vts = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    vts.push(self.read_valtype()?);
                }
                Ok(ComponentType::Defined(DefinedType::Tuple(vts)))
            }
            0x6e => {
                let n = self.read_vec_len()?;
                let mut names = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    names.push(self.read_name()?);
                }
                Ok(ComponentType::Defined(DefinedType::Flags(names)))
            }
            0x6d => {
                let n = self.read_vec_len()?;
                let mut names = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    names.push(self.read_name()?);
                }
                Ok(ComponentType::Defined(DefinedType::Enum(names)))
            }
            0x6b => Ok(ComponentType::Defined(DefinedType::Option(
                self.read_valtype()?,
            ))),
            0x6a => {
                let ok = match self.read_u8()? {
                    0x00 => None,
                    0x01 => Some(self.read_valtype()?),
                    other => {
                        return Err(ComponentError::Malformed(format!(
                            "invalid result ok flag 0x{other:02x}"
                        )));
                    }
                };
                let err = match self.read_u8()? {
                    0x00 => None,
                    0x01 => Some(self.read_valtype()?),
                    other => {
                        return Err(ComponentError::Malformed(format!(
                            "invalid result err flag 0x{other:02x}"
                        )));
                    }
                };
                Ok(ComponentType::Defined(DefinedType::Result { ok, err }))
            }
            0x69 => Ok(ComponentType::Defined(DefinedType::Own(self.read_u32()?))),
            0x68 => Ok(ComponentType::Defined(DefinedType::Borrow(
                self.read_u32()?,
            ))),
            0x65 => {
                let payload = match self.read_u8()? {
                    0x00 => None,
                    0x01 => Some(self.read_valtype()?),
                    other => {
                        return Err(ComponentError::Malformed(format!(
                            "invalid future payload flag 0x{other:02x}"
                        )));
                    }
                };
                Ok(ComponentType::Defined(DefinedType::Future(payload)))
            }
            0x66 => {
                let payload = match self.read_u8()? {
                    0x00 => None,
                    0x01 => Some(self.read_valtype()?),
                    other => {
                        return Err(ComponentError::Malformed(format!(
                            "invalid stream payload flag 0x{other:02x}"
                        )));
                    }
                };
                Ok(ComponentType::Defined(DefinedType::Stream(payload)))
            }
            0x40 | 0x43 => {
                let is_async = tag == 0x43;
                let np = self.read_vec_len()?;
                let mut params = Vec::with_capacity(self.bounded_cap(np));
                for _ in 0..np {
                    let name = self.read_name()?;
                    let vt = self.read_valtype()?;
                    params.push((name, vt));
                }
                let result = self.read_resultlist()?;
                Ok(ComponentType::Func(ComponentFuncType {
                    is_async,
                    params,
                    result,
                }))
            }
            0x41 => {
                let n = self.read_vec_len()?;
                let mut decls = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    match self.read_u8()? {
                        0x00 => decls.push(ComponentDecl::CoreType(self.read_core_type()?)),
                        0x01 => decls.push(ComponentDecl::Type(self.read_component_type()?)),
                        0x02 => decls.push(ComponentDecl::Alias(self.read_alias()?)),
                        0x03 => {
                            let name = self.read_extern_name()?;
                            let desc = self.read_extern_desc()?;
                            decls.push(ComponentDecl::Import { name, desc });
                        }
                        0x04 => {
                            let name = self.read_extern_name()?;
                            let desc = self.read_extern_desc()?;
                            decls.push(ComponentDecl::Export { name, desc });
                        }
                        other => {
                            return Err(ComponentError::Malformed(format!(
                                "invalid component type decl 0x{other:02x}"
                            )));
                        }
                    }
                }
                Ok(ComponentType::Component(decls))
            }
            0x42 => {
                let n = self.read_vec_len()?;
                let mut decls = Vec::with_capacity(self.bounded_cap(n));
                for _ in 0..n {
                    match self.read_u8()? {
                        0x00 => decls.push(InstanceDecl::CoreType(self.read_core_type()?)),
                        0x01 => decls.push(InstanceDecl::Type(self.read_component_type()?)),
                        0x02 => decls.push(InstanceDecl::Alias(self.read_alias()?)),
                        0x04 => {
                            let name = self.read_extern_name()?;
                            let desc = self.read_extern_desc()?;
                            decls.push(InstanceDecl::Export { name, desc });
                        }
                        other => {
                            return Err(ComponentError::Malformed(format!(
                                "invalid instance type decl 0x{other:02x}"
                            )));
                        }
                    }
                }
                Ok(ComponentType::Instance(decls))
            }
            0x3f => {
                let rep = self.read_u8()?;
                if rep != 0x7f {
                    return Err(ComponentError::Malformed(format!(
                        "invalid resource rep 0x{rep:02x} (expected 0x7f i32)"
                    )));
                }
                let dtor = match self.read_u8()? {
                    0x00 => None,
                    0x01 => Some(self.read_u32()?),
                    other => {
                        return Err(ComponentError::Malformed(format!(
                            "invalid resource dtor flag 0x{other:02x}"
                        )));
                    }
                };
                Ok(ComponentType::Resource { rep, dtor })
            }
            other => Err(ComponentError::UnsupportedFeature(format!(
                "component type opcode 0x{other:02x}"
            ))),
        }
    }

    fn read_extern_desc(&mut self) -> Result<ExternDesc, ComponentError> {
        match self.read_u8()? {
            0x00 => {
                let kind = self.read_u8()?;
                if kind != 0x11 {
                    return Err(ComponentError::Malformed(format!(
                        "expected core module externdesc 0x11, got 0x{kind:02x}"
                    )));
                }
                Ok(ExternDesc::CoreModule(self.read_u32()?))
            }
            0x01 => Ok(ExternDesc::Func(self.read_u32()?)),
            0x02 => match self.read_u8()? {
                0x00 => Ok(ExternDesc::Value(ValueBound::Eq(self.read_u32()?))),
                0x01 => Ok(ExternDesc::Value(ValueBound::Type(self.read_valtype()?))),
                other => Err(ComponentError::Malformed(format!(
                    "invalid value bound tag 0x{other:02x}"
                ))),
            },
            0x03 => match self.read_u8()? {
                0x00 => Ok(ExternDesc::Type(TypeBound::Eq(self.read_u32()?))),
                0x01 => Ok(ExternDesc::Type(TypeBound::SubResource)),
                other => Err(ComponentError::Malformed(format!(
                    "invalid type bound 0x{other:02x}"
                ))),
            },
            0x04 => Ok(ExternDesc::Component(self.read_u32()?)),
            0x05 => Ok(ExternDesc::Instance(self.read_u32()?)),
            other => Err(ComponentError::Malformed(format!(
                "invalid externdesc tag 0x{other:02x}"
            ))),
        }
    }

    fn read_resultlist(&mut self) -> Result<Option<ComponentValType>, ComponentError> {
        match self.read_u8()? {
            0x00 => Ok(Some(self.read_valtype()?)),
            0x01 => {
                let nr = self.read_vec_len()?;
                if nr != 0 {
                    return Err(ComponentError::UnsupportedFeature(
                        "multi-result component functions".to_owned(),
                    ));
                }
                Ok(None)
            }
            other => Err(ComponentError::Malformed(format!(
                "invalid resultlist tag 0x{other:02x}"
            ))),
        }
    }

    fn read_bool_flag(&mut self, what: &str) -> Result<bool, ComponentError> {
        match self.read_u8()? {
            0x00 => Ok(false),
            0x01 => Ok(true),
            other => Err(ComponentError::Malformed(format!(
                "invalid {what} flag 0x{other:02x}"
            ))),
        }
    }

    fn read_zero_flag(&mut self, what: &str) -> Result<(), ComponentError> {
        match self.read_u8()? {
            0x00 => Ok(()),
            other => Err(ComponentError::Malformed(format!(
                "invalid {what} zero byte 0x{other:02x}"
            ))),
        }
    }

    fn read_canon_opts(&mut self) -> Result<Vec<CanonOpt>, ComponentError> {
        let n = self.read_vec_len()?;
        if n > 64 {
            return Err(ComponentError::LimitExceeded("too many canonical options"));
        }
        let mut opts = Vec::with_capacity(n);
        for _ in 0..n {
            match self.read_u8()? {
                0x00 => opts.push(CanonOpt::Encoding(StringEncoding::Utf8)),
                0x01 => opts.push(CanonOpt::Encoding(StringEncoding::Utf16)),
                0x02 => opts.push(CanonOpt::Encoding(StringEncoding::Latin1Utf16)),
                0x03 => opts.push(CanonOpt::Memory(self.read_u32()?)),
                0x04 => opts.push(CanonOpt::Realloc(self.read_u32()?)),
                0x05 => opts.push(CanonOpt::PostReturn(self.read_u32()?)),
                0x06 => opts.push(CanonOpt::Async),
                0x07 => opts.push(CanonOpt::Callback(self.read_u32()?)),
                other => {
                    return Err(ComponentError::UnsupportedFeature(format!(
                        "canonical option 0x{other:02x}"
                    )));
                }
            }
        }
        Ok(opts)
    }

    fn read_canon(&mut self) -> Result<Canon, ComponentError> {
        match self.read_u8()? {
            0x00 => {
                let sub = self.read_u8()?;
                if sub != 0x00 {
                    return Err(ComponentError::UnsupportedFeature(format!(
                        "canon lift sub-opcode 0x{sub:02x}"
                    )));
                }
                let core_func_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                let type_idx = self.read_u32()?;
                Ok(Canon::Lift {
                    core_func_idx,
                    opts,
                    type_idx,
                })
            }
            0x01 => {
                let sub = self.read_u8()?;
                if sub != 0x00 {
                    return Err(ComponentError::UnsupportedFeature(format!(
                        "canon lower sub-opcode 0x{sub:02x}"
                    )));
                }
                let func_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::Lower { func_idx, opts })
            }
            0x02 => Ok(Canon::ResourceNew {
                type_idx: self.read_u32()?,
            }),
            0x03 => Ok(Canon::ResourceDrop {
                type_idx: self.read_u32()?,
            }),
            0x04 => Ok(Canon::ResourceRep {
                type_idx: self.read_u32()?,
            }),
            0x05 => Ok(Canon::TaskCancel),
            0x06 => Ok(Canon::SubtaskCancel {
                async_: self.read_bool_flag("subtask.cancel async")?,
            }),
            0x09 => {
                let result = self.read_resultlist()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::TaskReturn { result, opts })
            }
            0x0a => {
                let ty = self.read_u8()?;
                if ty != 0x7f {
                    return Err(ComponentError::Malformed(format!(
                        "invalid context.get valtype 0x{ty:02x} (expected 0x7f i32)"
                    )));
                }
                let slot = self.read_u32()?;
                Ok(Canon::ContextGet { ty, slot })
            }
            0x0b => {
                let ty = self.read_u8()?;
                if ty != 0x7f {
                    return Err(ComponentError::Malformed(format!(
                        "invalid context.set valtype 0x{ty:02x} (expected 0x7f i32)"
                    )));
                }
                let slot = self.read_u32()?;
                Ok(Canon::ContextSet { ty, slot })
            }
            0x0c => {
                self.read_zero_flag("thread.yield")?;
                Ok(Canon::ThreadYield)
            }
            0x0d => Ok(Canon::SubtaskDrop),
            0x0e => Ok(Canon::StreamNew {
                type_idx: self.read_u32()?,
            }),
            0x0f => {
                let type_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::StreamRead { type_idx, opts })
            }
            0x10 => {
                let type_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::StreamWrite { type_idx, opts })
            }
            0x11 => Ok(Canon::StreamCancelRead {
                type_idx: self.read_u32()?,
                async_: self.read_bool_flag("stream.cancel-read async")?,
            }),
            0x12 => Ok(Canon::StreamCancelWrite {
                type_idx: self.read_u32()?,
                async_: self.read_bool_flag("stream.cancel-write async")?,
            }),
            0x13 => Ok(Canon::StreamDropReadable {
                type_idx: self.read_u32()?,
            }),
            0x14 => Ok(Canon::StreamDropWritable {
                type_idx: self.read_u32()?,
            }),
            0x15 => Ok(Canon::FutureNew {
                type_idx: self.read_u32()?,
            }),
            0x16 => {
                let type_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::FutureRead { type_idx, opts })
            }
            0x17 => {
                let type_idx = self.read_u32()?;
                let opts = self.read_canon_opts()?;
                Ok(Canon::FutureWrite { type_idx, opts })
            }
            0x18 => Ok(Canon::FutureCancelRead {
                type_idx: self.read_u32()?,
                async_: self.read_bool_flag("future.cancel-read async")?,
            }),
            0x19 => Ok(Canon::FutureCancelWrite {
                type_idx: self.read_u32()?,
                async_: self.read_bool_flag("future.cancel-write async")?,
            }),
            0x1a => Ok(Canon::FutureDropReadable {
                type_idx: self.read_u32()?,
            }),
            0x1b => Ok(Canon::FutureDropWritable {
                type_idx: self.read_u32()?,
            }),
            0x1c => Ok(Canon::ErrorContextNew {
                opts: self.read_canon_opts()?,
            }),
            0x1d => Ok(Canon::ErrorContextDebugMessage {
                opts: self.read_canon_opts()?,
            }),
            0x1e => Ok(Canon::ErrorContextDrop),
            0x1f => Ok(Canon::WaitableSetNew),
            0x20 => {
                self.read_zero_flag("waitable-set.wait")?;
                Ok(Canon::WaitableSetWait {
                    memory: self.read_u32()?,
                })
            }
            0x21 => {
                self.read_zero_flag("waitable-set.poll")?;
                Ok(Canon::WaitableSetPoll {
                    memory: self.read_u32()?,
                })
            }
            0x22 => Ok(Canon::WaitableSetDrop),
            0x23 => Ok(Canon::WaitableJoin),
            0x24 => Ok(Canon::BackpressureInc),
            0x25 => Ok(Canon::BackpressureDec),
            other @ 0x26..=0x2b => Err(ComponentError::UnsupportedFeature(format!(
                "component model threading canonical operation 0x{other:02x}"
            ))),
            other => Err(ComponentError::UnsupportedFeature(format!(
                "canonical operation 0x{other:02x}"
            ))),
        }
    }

    fn read_import(&mut self) -> Result<ComponentImport, ComponentError> {
        let name = self.read_extern_name()?;
        let desc = self.read_extern_desc()?;
        Ok(ComponentImport { name, desc })
    }

    fn read_export(&mut self) -> Result<ComponentExport, ComponentError> {
        let name = self.read_extern_name()?;
        let sort = self.read_sort()?;
        let idx = self.read_u32()?;
        let desc = match self.read_u8()? {
            0x00 => None,
            0x01 => Some(self.read_extern_desc()?),
            other => {
                return Err(ComponentError::Malformed(format!(
                    "invalid export externdesc option 0x{other:02x}"
                )));
            }
        };
        Ok(ComponentExport {
            name,
            sort,
            idx,
            desc,
        })
    }
}

// ---------------------------------------------------------------------------
// Compact validated execution-plan encoder (for `shomado-wasi`)
// ---------------------------------------------------------------------------

impl Component {
    /// Serializes a validated [`Component`] (including nested components and
    /// optional `start` section) into the compact binary plan format (`SHCP` v2)
    /// consumed by `shomado-wasi`.
    pub fn encode_plan(&self) -> Result<Vec<u8>, ComponentError> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&PLAN_MAGIC);
        push_u32(&mut out, PLAN_VERSION);
        self.encode_plan_body(&mut out, 0)?;
        Ok(out)
    }

    fn encode_plan_body(&self, out: &mut Vec<u8>, depth: usize) -> Result<(), ComponentError> {
        use sho_abi::shcp::*;
        if depth > MAX_PLAN_NESTING_DEPTH {
            return Err(ComponentError::LimitExceeded("component nesting depth"));
        }

        // 1. Core modules (each prefixed by byte length).
        push_u32(out, self.core_modules.len() as u32);
        for m in &self.core_modules {
            push_bytes(out, m);
        }

        // 2. Nested components (encoded recursively in declaration order).
        push_u32(out, self.components.len() as u32);
        for nested in &self.components {
            nested.encode_plan_body(out, depth + 1)?;
        }

        // 3. Optional component start section.
        match &self.start {
            None => out.push(0),
            Some(st) => {
                out.push(1);
                push_u32(out, st.func_idx);
                push_u32(out, st.args.len() as u32);
                for &a in &st.args {
                    push_u32(out, a);
                }
                push_u32(out, st.results);
            }
        }

        // 4. Ordered execution items.
        push_u32(out, self.items.len() as u32);
        for item in &self.items {
            match *item {
                ComponentItem::CoreModule(idx) => {
                    out.push(ITEM_CORE_MODULE);
                    push_u32(out, idx);
                }
                ComponentItem::CoreInstance(idx) => {
                    out.push(ITEM_CORE_INSTANCE);
                    match &self.core_instances[idx as usize] {
                        CoreInstance::Instantiate { module_idx, args } => {
                            out.push(CORE_INST_INSTANTIATE);
                            push_u32(out, *module_idx);
                            push_u32(out, args.len() as u32);
                            for (name, inst_idx) in args {
                                push_str(out, name);
                                push_u32(out, *inst_idx);
                            }
                        }
                        CoreInstance::FromExports(exps) => {
                            out.push(CORE_INST_FROM_EXPORTS);
                            push_u32(out, exps.len() as u32);
                            for (name, csort, item_idx) in exps {
                                push_str(out, name);
                                out.push(*csort as u8);
                                push_u32(out, *item_idx);
                            }
                        }
                    }
                }
                ComponentItem::CoreType(_) => {
                    out.push(ITEM_CORE_TYPE);
                }
                ComponentItem::NestedComponent(idx) => {
                    out.push(ITEM_NESTED_COMPONENT);
                    push_u32(out, idx);
                }
                ComponentItem::Instance(idx) => {
                    out.push(ITEM_INSTANCE);
                    match &self.instances[idx as usize] {
                        ComponentInstance::Instantiate {
                            component_idx,
                            args,
                        } => {
                            out.push(INST_INSTANTIATE);
                            push_u32(out, *component_idx);
                            push_u32(out, args.len() as u32);
                            for (name, sort, item_idx) in args {
                                push_str(out, name);
                                push_sort(out, *sort);
                                push_u32(out, *item_idx);
                            }
                        }
                        ComponentInstance::FromExports(exps) => {
                            out.push(INST_FROM_EXPORTS);
                            push_u32(out, exps.len() as u32);
                            for (name, sort, item_idx) in exps {
                                push_str(out, name);
                                push_sort(out, *sort);
                                push_u32(out, *item_idx);
                            }
                        }
                    }
                }
                ComponentItem::Alias(idx) => {
                    out.push(ITEM_ALIAS);
                    let a = &self.aliases[idx as usize];
                    push_sort(out, a.sort);
                    match &a.target {
                        AliasTarget::Export { instance_idx, name } => {
                            out.push(ALIAS_EXPORT);
                            push_u32(out, *instance_idx);
                            push_str(out, name);
                        }
                        AliasTarget::CoreExport { instance_idx, name } => {
                            out.push(ALIAS_CORE_EXPORT);
                            push_u32(out, *instance_idx);
                            push_str(out, name);
                        }
                        AliasTarget::Outer { count, index } => {
                            out.push(ALIAS_OUTER);
                            push_u32(out, *count);
                            push_u32(out, *index);
                        }
                    }
                }
                ComponentItem::Type(idx) => {
                    out.push(ITEM_TYPE);
                    encode_component_type(out, &self.types[idx as usize]);
                }
                ComponentItem::Canon(idx) => {
                    out.push(ITEM_CANON);
                    match &self.canons[idx as usize] {
                        Canon::Lift {
                            core_func_idx,
                            opts,
                            type_idx,
                        } => {
                            out.push(CANON_LIFT);
                            push_u32(out, *core_func_idx);
                            push_u32(out, *type_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::Lower { func_idx, opts } => {
                            out.push(CANON_LOWER);
                            push_u32(out, *func_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::ResourceNew { type_idx } => {
                            out.push(CANON_RESOURCE_NEW);
                            push_u32(out, *type_idx);
                        }
                        Canon::ResourceDrop { type_idx } => {
                            out.push(CANON_RESOURCE_DROP);
                            push_u32(out, *type_idx);
                        }
                        Canon::ResourceRep { type_idx } => {
                            out.push(CANON_RESOURCE_REP);
                            push_u32(out, *type_idx);
                        }
                        Canon::TaskCancel => out.push(CANON_TASK_CANCEL),
                        Canon::SubtaskCancel { async_ } => {
                            out.push(CANON_SUBTASK_CANCEL);
                            out.push(u8::from(*async_));
                        }
                        Canon::TaskReturn { result, opts } => {
                            out.push(CANON_TASK_RETURN);
                            match result {
                                None => out.push(0),
                                Some(vt) => {
                                    out.push(1);
                                    push_valtype(out, *vt);
                                }
                            }
                            encode_canon_opts(out, opts);
                        }
                        Canon::ContextGet { ty, slot } => {
                            out.push(CANON_CONTEXT_GET);
                            out.push(*ty);
                            push_u32(out, *slot);
                        }
                        Canon::ContextSet { ty, slot } => {
                            out.push(CANON_CONTEXT_SET);
                            out.push(*ty);
                            push_u32(out, *slot);
                        }
                        Canon::ThreadYield => out.push(CANON_THREAD_YIELD),
                        Canon::SubtaskDrop => out.push(CANON_SUBTASK_DROP),
                        Canon::StreamNew { type_idx } => {
                            out.push(CANON_STREAM_NEW);
                            push_u32(out, *type_idx);
                        }
                        Canon::StreamRead { type_idx, opts } => {
                            out.push(CANON_STREAM_READ);
                            push_u32(out, *type_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::StreamWrite { type_idx, opts } => {
                            out.push(CANON_STREAM_WRITE);
                            push_u32(out, *type_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::StreamCancelRead { type_idx, async_ } => {
                            out.push(CANON_STREAM_CANCEL_READ);
                            push_u32(out, *type_idx);
                            out.push(u8::from(*async_));
                        }
                        Canon::StreamCancelWrite { type_idx, async_ } => {
                            out.push(CANON_STREAM_CANCEL_WRITE);
                            push_u32(out, *type_idx);
                            out.push(u8::from(*async_));
                        }
                        Canon::StreamDropReadable { type_idx } => {
                            out.push(CANON_STREAM_DROP_READABLE);
                            push_u32(out, *type_idx);
                        }
                        Canon::StreamDropWritable { type_idx } => {
                            out.push(CANON_STREAM_DROP_WRITABLE);
                            push_u32(out, *type_idx);
                        }
                        Canon::FutureNew { type_idx } => {
                            out.push(CANON_FUTURE_NEW);
                            push_u32(out, *type_idx);
                        }
                        Canon::FutureRead { type_idx, opts } => {
                            out.push(CANON_FUTURE_READ);
                            push_u32(out, *type_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::FutureWrite { type_idx, opts } => {
                            out.push(CANON_FUTURE_WRITE);
                            push_u32(out, *type_idx);
                            encode_canon_opts(out, opts);
                        }
                        Canon::FutureCancelRead { type_idx, async_ } => {
                            out.push(CANON_FUTURE_CANCEL_READ);
                            push_u32(out, *type_idx);
                            out.push(u8::from(*async_));
                        }
                        Canon::FutureCancelWrite { type_idx, async_ } => {
                            out.push(CANON_FUTURE_CANCEL_WRITE);
                            push_u32(out, *type_idx);
                            out.push(u8::from(*async_));
                        }
                        Canon::FutureDropReadable { type_idx } => {
                            out.push(CANON_FUTURE_DROP_READABLE);
                            push_u32(out, *type_idx);
                        }
                        Canon::FutureDropWritable { type_idx } => {
                            out.push(CANON_FUTURE_DROP_WRITABLE);
                            push_u32(out, *type_idx);
                        }
                        Canon::ErrorContextNew { opts } => {
                            out.push(CANON_ERROR_CONTEXT_NEW);
                            encode_canon_opts(out, opts);
                        }
                        Canon::ErrorContextDebugMessage { opts } => {
                            out.push(CANON_ERROR_CONTEXT_DEBUG_MESSAGE);
                            encode_canon_opts(out, opts);
                        }
                        Canon::ErrorContextDrop => out.push(CANON_ERROR_CONTEXT_DROP),
                        Canon::WaitableSetNew => out.push(CANON_WAITABLE_SET_NEW),
                        Canon::WaitableSetWait { memory } => {
                            out.push(CANON_WAITABLE_SET_WAIT);
                            push_u32(out, *memory);
                        }
                        Canon::WaitableSetPoll { memory } => {
                            out.push(CANON_WAITABLE_SET_POLL);
                            push_u32(out, *memory);
                        }
                        Canon::WaitableSetDrop => out.push(CANON_WAITABLE_SET_DROP),
                        Canon::WaitableJoin => out.push(CANON_WAITABLE_JOIN),
                        Canon::BackpressureInc => out.push(CANON_BACKPRESSURE_INC),
                        Canon::BackpressureDec => out.push(CANON_BACKPRESSURE_DEC),
                    }
                }
                ComponentItem::Start => {
                    out.push(ITEM_START);
                }
                ComponentItem::Import(idx) => {
                    out.push(ITEM_IMPORT);
                    let imp = &self.imports[idx as usize];
                    push_str(out, &imp.name);
                    encode_extern_desc(out, &imp.desc);
                }
                ComponentItem::Export(idx) => {
                    out.push(ITEM_EXPORT);
                    let exp = &self.exports[idx as usize];
                    push_str(out, &exp.name);
                    push_sort(out, exp.sort);
                    push_u32(out, exp.idx);
                }
            }
        }
        Ok(())
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_bytes(out, s.as_bytes());
}

fn push_sort(out: &mut Vec<u8>, s: Sort) {
    use sho_abi::shcp::*;
    match s {
        Sort::Core(cs) => {
            out.push(SORT_CORE);
            out.push(cs as u8);
        }
        Sort::Func => out.push(SORT_FUNC),
        Sort::Value => out.push(SORT_VALUE),
        Sort::Type => out.push(SORT_TYPE),
        Sort::Component => out.push(SORT_COMPONENT),
        Sort::Instance => out.push(SORT_INSTANCE),
    }
}

fn push_valtype(out: &mut Vec<u8>, vt: ComponentValType) {
    use sho_abi::shcp::*;
    match vt {
        ComponentValType::Primitive(p) => {
            out.push(VALTYPE_PRIM);
            out.push(p as u8);
        }
        ComponentValType::Defined(i) => {
            out.push(VALTYPE_DEFINED);
            push_u32(out, i);
        }
    }
}

fn encode_extern_desc(out: &mut Vec<u8>, d: &ExternDesc) {
    use sho_abi::shcp::*;
    match *d {
        ExternDesc::CoreModule(i) => {
            out.push(EXT_CORE_MODULE);
            push_u32(out, i);
        }
        ExternDesc::Func(i) => {
            out.push(EXT_FUNC);
            push_u32(out, i);
        }
        ExternDesc::Value(ValueBound::Eq(i)) => {
            out.push(EXT_VALUE);
            out.push(VALUE_BOUND_EQ);
            push_u32(out, i);
        }
        ExternDesc::Value(ValueBound::Type(vt)) => {
            out.push(EXT_VALUE);
            out.push(VALUE_BOUND_TYPE);
            push_valtype(out, vt);
        }
        ExternDesc::Type(TypeBound::Eq(i)) => {
            out.push(EXT_TYPE);
            out.push(TYPE_BOUND_EQ);
            push_u32(out, i);
        }
        ExternDesc::Type(TypeBound::SubResource) => {
            out.push(EXT_TYPE);
            out.push(TYPE_BOUND_SUB_RESOURCE);
        }
        ExternDesc::Component(i) => {
            out.push(EXT_COMPONENT);
            push_u32(out, i);
        }
        ExternDesc::Instance(i) => {
            out.push(EXT_INSTANCE);
            push_u32(out, i);
        }
    }
}

fn encode_canon_opts(out: &mut Vec<u8>, opts: &[CanonOpt]) {
    use sho_abi::shcp::*;
    push_u32(out, opts.len() as u32);
    for opt in opts {
        match *opt {
            CanonOpt::Encoding(StringEncoding::Utf8) => out.push(OPT_UTF8),
            CanonOpt::Encoding(StringEncoding::Utf16) => out.push(OPT_UTF16),
            CanonOpt::Encoding(StringEncoding::Latin1Utf16) => out.push(OPT_LATIN1_UTF16),
            CanonOpt::Memory(m) => {
                out.push(OPT_MEMORY);
                push_u32(out, m);
            }
            CanonOpt::Realloc(f) => {
                out.push(OPT_REALLOC);
                push_u32(out, f);
            }
            CanonOpt::PostReturn(f) => {
                out.push(OPT_POST_RETURN);
                push_u32(out, f);
            }
            CanonOpt::Async => out.push(OPT_ASYNC),
            CanonOpt::Callback(f) => {
                out.push(OPT_CALLBACK);
                push_u32(out, f);
            }
        }
    }
}

fn encode_component_type(out: &mut Vec<u8>, ty: &ComponentType) {
    use sho_abi::shcp::*;
    match ty {
        ComponentType::Defined(dt) => {
            out.push(TYPE_DEFINED);
            match dt {
                DefinedType::Primitive(p) => {
                    out.push(DEF_PRIMITIVE);
                    out.push(*p as u8);
                }
                DefinedType::Record(fields) => {
                    out.push(DEF_RECORD);
                    push_u32(out, fields.len() as u32);
                    for (name, vt) in fields {
                        push_str(out, name);
                        push_valtype(out, *vt);
                    }
                }
                DefinedType::Variant(cases) => {
                    out.push(DEF_VARIANT);
                    push_u32(out, cases.len() as u32);
                    for (name, opt) in cases {
                        push_str(out, name);
                        match opt {
                            None => out.push(0),
                            Some(vt) => {
                                out.push(1);
                                push_valtype(out, *vt);
                            }
                        }
                    }
                }
                DefinedType::List(vt) => {
                    out.push(DEF_LIST);
                    push_valtype(out, *vt);
                }
                DefinedType::Tuple(vts) => {
                    out.push(DEF_TUPLE);
                    push_u32(out, vts.len() as u32);
                    for vt in vts {
                        push_valtype(out, *vt);
                    }
                }
                DefinedType::Flags(names) => {
                    out.push(DEF_FLAGS);
                    push_u32(out, names.len() as u32);
                    for name in names {
                        push_str(out, name);
                    }
                }
                DefinedType::Enum(names) => {
                    out.push(DEF_ENUM);
                    push_u32(out, names.len() as u32);
                    for name in names {
                        push_str(out, name);
                    }
                }
                DefinedType::Option(vt) => {
                    out.push(DEF_OPTION);
                    push_valtype(out, *vt);
                }
                DefinedType::Result { ok, err } => {
                    out.push(DEF_RESULT);
                    match ok {
                        None => out.push(0),
                        Some(vt) => {
                            out.push(1);
                            push_valtype(out, *vt);
                        }
                    }
                    match err {
                        None => out.push(0),
                        Some(vt) => {
                            out.push(1);
                            push_valtype(out, *vt);
                        }
                    }
                }
                DefinedType::Own(r) => {
                    out.push(DEF_OWN);
                    push_u32(out, *r);
                }
                DefinedType::Borrow(r) => {
                    out.push(DEF_BORROW);
                    push_u32(out, *r);
                }
                DefinedType::Future(opt) => {
                    out.push(DEF_FUTURE);
                    match opt {
                        None => out.push(0),
                        Some(vt) => {
                            out.push(1);
                            push_valtype(out, *vt);
                        }
                    }
                }
                DefinedType::Stream(opt) => {
                    out.push(DEF_STREAM);
                    match opt {
                        None => out.push(0),
                        Some(vt) => {
                            out.push(1);
                            push_valtype(out, *vt);
                        }
                    }
                }
            }
        }
        ComponentType::Func(ft) => {
            out.push(TYPE_FUNC);
            out.push(u8::from(ft.is_async));
            push_u32(out, ft.params.len() as u32);
            for (name, vt) in &ft.params {
                push_str(out, name);
                push_valtype(out, *vt);
            }
            match ft.result {
                None => out.push(0),
                Some(vt) => {
                    out.push(1);
                    push_valtype(out, vt);
                }
            }
        }
        ComponentType::Resource { rep, dtor } => {
            out.push(TYPE_RESOURCE);
            out.push(*rep);
            match dtor {
                None => out.push(0),
                Some(f) => {
                    out.push(1);
                    push_u32(out, *f);
                }
            }
        }
        ComponentType::Instance(decls) => {
            out.push(TYPE_INSTANCE);
            push_u32(out, decls.len() as u32);
            for decl in decls {
                match decl {
                    InstanceDecl::CoreType(_) => out.push(DECL_CORE_TYPE),
                    InstanceDecl::Type(ct) => {
                        out.push(DECL_TYPE);
                        encode_component_type(out, ct);
                    }
                    InstanceDecl::Alias(a) => {
                        out.push(DECL_ALIAS);
                        push_sort(out, a.sort);
                        match &a.target {
                            AliasTarget::Export { instance_idx, name } => {
                                out.push(ALIAS_EXPORT);
                                push_u32(out, *instance_idx);
                                push_str(out, name);
                            }
                            AliasTarget::CoreExport { instance_idx, name } => {
                                out.push(ALIAS_CORE_EXPORT);
                                push_u32(out, *instance_idx);
                                push_str(out, name);
                            }
                            AliasTarget::Outer { count, index } => {
                                out.push(ALIAS_OUTER);
                                push_u32(out, *count);
                                push_u32(out, *index);
                            }
                        }
                    }
                    InstanceDecl::Export { name, desc } => {
                        out.push(DECL_EXPORT);
                        push_str(out, name);
                        encode_extern_desc(out, desc);
                    }
                }
            }
        }
        ComponentType::Component(_) => {
            out.push(TYPE_COMPONENT);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_leb_u32(out: &mut Vec<u8>, mut v: u32) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
        out.push(id);
        push_leb_u32(out, payload.len() as u32);
        out.extend_from_slice(payload);
    }

    fn push_name_leb(out: &mut Vec<u8>, s: &str) {
        push_leb_u32(out, s.len() as u32);
        out.extend_from_slice(s.as_bytes());
    }

    fn wat_bytes(src: &str) -> Vec<u8> {
        let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
        let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
        wat.encode().expect("encode wat")
    }

    fn minimal_core_module() -> Vec<u8> {
        // Minimal valid core module exporting `run() -> i32` returning 0 and `memory`.
        wat_bytes(
            r#"(module
              (memory (export "memory") 1)
              (func (export "run") (result i32) (i32.const 0))
            )"#,
        )
    }

    #[test]
    fn decode_valid_component_with_core_module_canon_lift_and_plan() {
        let core = minimal_core_module();
        let mut comp = COMPONENT_PREAMBLE.to_vec();

        // Section 0: custom section
        let mut custom = Vec::new();
        push_name_leb(&mut custom, "producers");
        custom.extend_from_slice(b"sho-test");
        push_section(&mut comp, 0, &custom);

        // Section 1: core module 0
        push_section(&mut comp, 1, &core);

        // Section 2: core instance 0 = instantiate core module 0 with 0 args
        let mut ci = Vec::new();
        push_leb_u32(&mut ci, 1);
        ci.push(0x00); // instantiate
        push_leb_u32(&mut ci, 0); // module 0
        push_leb_u32(&mut ci, 0); // 0 args
        push_section(&mut comp, 2, &ci);

        // Section 6: aliases (core func 0 = "run", core memory 0 = "memory")
        let mut aliases = Vec::new();
        push_leb_u32(&mut aliases, 2);
        aliases.extend_from_slice(&[0x00, 0x00, 0x01]); // core func, core export
        push_leb_u32(&mut aliases, 0);
        push_name_leb(&mut aliases, "run");
        aliases.extend_from_slice(&[0x00, 0x02, 0x01]); // core memory, core export
        push_leb_u32(&mut aliases, 0);
        push_name_leb(&mut aliases, "memory");
        push_section(&mut comp, 6, &aliases);

        // Section 7: type 0 = result<_, _>, type 1 = func() -> type 0
        let mut types = Vec::new();
        push_leb_u32(&mut types, 2);
        types.extend_from_slice(&[0x6a, 0x00, 0x00]); // result
        types.extend_from_slice(&[0x40, 0x00, 0x00, 0x00]); // func () -> type 0
        push_section(&mut comp, 7, &types);

        // Section 8: canon lift core_func 0 with memory 0 as type 1
        let mut canons = Vec::new();
        push_leb_u32(&mut canons, 1);
        canons.extend_from_slice(&[0x00, 0x00]); // canon lift
        push_leb_u32(&mut canons, 0); // core func 0
        push_leb_u32(&mut canons, 1); // 1 opt
        canons.push(0x03); // memory
        push_leb_u32(&mut canons, 0);
        push_leb_u32(&mut canons, 1); // type 1
        push_section(&mut comp, 8, &canons);

        // Section 11: export "run" func 0
        let mut exps = Vec::new();
        push_leb_u32(&mut exps, 1);
        exps.push(0x00); // kebab externname
        push_name_leb(&mut exps, "run");
        exps.push(0x01); // sort: func
        push_leb_u32(&mut exps, 0);
        exps.push(0x00); // no externdesc override
        push_section(&mut comp, 11, &exps);

        assert!(is_component_binary(&comp));
        assert!(!is_core_wasi_preview1(&comp));

        let decoded = decode_component(&comp).expect("valid component");
        assert_eq!(decoded.core_modules.len(), 1);
        assert_eq!(decoded.core_instances.len(), 1);
        assert_eq!(decoded.aliases.len(), 2);
        assert_eq!(decoded.types.len(), 2);
        assert_eq!(decoded.canons.len(), 1);
        assert_eq!(decoded.exports.len(), 1);
        assert_eq!(decoded.exports[0].name, "run");

        let plan = decoded.encode_plan().expect("encode plan");
        assert_eq!(&plan[..4], &PLAN_MAGIC);
    }

    #[test]
    fn reject_bad_preamble_invalid_index_limits_and_unsupported_sections() {
        assert_eq!(
            decode_component(b"\0asm\x01\x00\x00\x00"),
            Err(ComponentError::BadPreamble)
        );

        // Out-of-bounds core module index in core instance section.
        let mut bad_idx = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut bad_idx, 2, &[1, 0x00, 5, 0]);
        assert_eq!(
            decode_component(&bad_idx),
            Err(ComponentError::InvalidIndex {
                kind: "core module",
                index: 5
            })
        );

        // Section 12 (value) fails explicitly.
        let mut sec12 = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut sec12, 12, &[]);
        assert!(matches!(
            decode_component(&sec12),
            Err(ComponentError::UnsupportedFeature(_))
        ));

        // Unknown section 99 fails explicitly.
        let mut sec99 = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut sec99, 99, &[]);
        assert!(matches!(
            decode_component(&sec99),
            Err(ComponentError::UnsupportedFeature(_))
        ));

        // DoS limit enforcement on nesting depth.
        let mut nested = COMPONENT_PREAMBLE.to_vec();
        for _ in 0..4 {
            let mut outer = COMPONENT_PREAMBLE.to_vec();
            push_section(&mut outer, 4, &nested);
            nested = outer;
        }
        let limits = ComponentLimits {
            max_nesting_depth: 2,
            ..ComponentLimits::default()
        };
        assert_eq!(
            decode_component_with_limits(&nested, limits),
            Err(ComponentError::LimitExceeded("component nesting depth"))
        );
    }

    #[test]
    fn detect_core_wasi_preview1_binary() {
        let wasi_mod = wat_bytes(
            r#"(module
              (import "wasi_snapshot_preview1" "proc_exit" (func (param i32)))
              (func (export "_start") (call 0 (i32.const 0)))
            )"#,
        );
        assert!(is_core_wasi_preview1(&wasi_mod));
        assert!(!is_component_binary(&wasi_mod));

        let plain_mod = minimal_core_module();
        assert!(!is_core_wasi_preview1(&plain_mod));
    }

    #[test]
    fn reject_deep_type_recursion_and_invalid_outer_alias() {
        // 1. Deeply nested instance types (0x42 -> 1 decl -> 0x01 component type -> 0x42 ...)
        //    must hit `LimitExceeded` cleanly without overflowing the stack.
        let mut payload = Vec::new();
        push_leb_u32(&mut payload, 1);
        for _ in 0..80 {
            payload.extend_from_slice(&[0x42, 0x01, 0x01]);
        }
        payload.extend_from_slice(&[0x42, 0x00]);
        let mut deep = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut deep, 7, &payload);
        assert_eq!(
            decode_component(&deep),
            Err(ComponentError::LimitExceeded(
                "component type nesting depth"
            ))
        );

        // 2. Top-level AliasTarget::Outer { count: 1 } exceeds enclosing depth 0.
        let mut bad_outer = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut bad_outer, 6, &[1, 0x03, 0x02, 1, 0]);
        assert_eq!(
            decode_component(&bad_outer),
            Err(ComponentError::InvalidIndex {
                kind: "outer component",
                index: 1
            })
        );

        // 3. ValueBound::Type in ExternDesc::Value decodes and encodes into SHCP v2.
        let mut val_imp = COMPONENT_PREAMBLE.to_vec();
        let mut imps = vec![1, 0x00];
        push_name_leb(&mut imps, "v");
        imps.extend_from_slice(&[0x02, 0x01, 0x79]); // ExternDesc::Value(Type(U32))
        push_section(&mut val_imp, 10, &imps);
        let decoded = decode_component(&val_imp).expect("valid value import");
        let plan = decoded.encode_plan().expect("encode SHCP v2");
        assert_eq!(&plan[..4], &PLAN_MAGIC);
        assert_eq!(
            u32::from_le_bytes(plan[4..8].try_into().unwrap()),
            PLAN_VERSION
        );

        // 4. Nested component + ComponentInstance::Instantiate + AliasTarget::Outer + Start encode into SHCP v2.
        let inner_core = minimal_core_module();
        let mut inner = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut inner, 1, &inner_core); // core mod 0
        push_section(&mut inner, 2, &[1, 0x00, 0, 0]); // core inst 0
        let mut ia = vec![1, 0x00, 0x00, 0x01, 0];
        push_name_leb(&mut ia, "run");
        push_section(&mut inner, 6, &ia); // core func 0 = "run"
        // Alias outer type (count=1, idx=0) -> comp type 0 (func () -> u32)
        push_section(&mut inner, 6, &[1, 0x03, 0x02, 1, 0]);
        // Canon lift core func 0 as type 0 -> comp func 0
        push_section(&mut inner, 8, &[1, 0x00, 0x00, 0, 0, 0]);
        // Start: call comp func 0 with 0 args, 1 result
        push_section(&mut inner, 9, &[0, 0, 1]);
        // Export "f" = comp func 0
        let mut ie = vec![1, 0x00];
        push_name_leb(&mut ie, "f");
        ie.extend_from_slice(&[0x01, 0, 0x00]);
        push_section(&mut inner, 11, &ie);

        let mut outer = COMPONENT_PREAMBLE.to_vec();
        // Type 0: func () -> u32
        push_section(&mut outer, 7, &[1, 0x40, 0x00, 0x00, 0x79]);
        // Nested component 0
        push_section(&mut outer, 4, &inner);
        // Component instance 0 = instantiate component 0 with 0 args
        push_section(&mut outer, 5, &[1, 0x00, 0, 0]);
        let decoded_outer = decode_component(&outer).expect("decode nested component");
        assert_eq!(decoded_outer.components.len(), 1);
        assert!(decoded_outer.components[0].start.is_some());
        let nested_plan = decoded_outer.encode_plan().expect("encode nested SHCP v3");
        assert_eq!(&nested_plan[..4], &PLAN_MAGIC);
    }

    fn component_wat_bytes(src: &str) -> Vec<u8> {
        wat_bytes(src)
    }

    #[test]
    fn decode_and_encode_all_component_model_async_types_and_builtins() {
        let bytes = component_wat_bytes(
            r#"(component
              (core module $m
                (memory (export "mem") 1)
                (func (export "realloc") (param i32 i32 i32 i32) (result i32) i32.const 0)
                (func (export "f") (param i32) (result i32) i32.const 0)
                (func (export "cb") (param i32 i32 i32) (result i32) i32.const 0)
              )
              (core instance $i (instantiate $m))
              (alias core export $i "mem" (core memory $mem))
              (alias core export $i "realloc" (core func $realloc))
              (alias core export $i "f" (core func $f))
              (alias core export $i "cb" (core func $cb))

              (type $ec error-context)
              (type $fu (future))
              (type $fu8 (future u8))
              (type $st (stream))
              (type $st8 (stream u8))
              (type $af (func async (param "a" u32) (param "e" error-context) (result u32)))

              (func $lifted (type $af) (canon lift (core func $f) async (callback $cb) (memory $mem) (realloc $realloc)))
              (core func $lowered (canon lower (func $lifted) async (memory $mem) (realloc $realloc)))

              (core func $tr (canon task.return (result u32) (memory $mem)))
              (core func $tr0 (canon task.return))
              (core func $tc (canon task.cancel))
              (core func $bp_inc (canon backpressure.inc))
              (core func $bp_dec (canon backpressure.dec))
              (core func $cg (canon context.get i32 0))
              (core func $cs (canon context.set i32 0))
              (core func $ty (canon thread.yield))
              (core func $sd (canon subtask.drop))
              (core func $sc (canon subtask.cancel))
              (core func $sca (canon subtask.cancel async))

              (core func $sn (canon stream.new $st8))
              (core func $sr (canon stream.read $st8 (memory $mem)))
              (core func $sra (canon stream.read $st8 async (memory $mem)))
              (core func $sw (canon stream.write $st8 (memory $mem)))
              (core func $swa (canon stream.write $st8 async (memory $mem)))
              (core func $scr (canon stream.cancel-read $st8))
              (core func $scra (canon stream.cancel-read $st8 async))
              (core func $scw (canon stream.cancel-write $st8))
              (core func $scwa (canon stream.cancel-write $st8 async))
              (core func $sdr (canon stream.drop-readable $st8))
              (core func $sdw (canon stream.drop-writable $st8))

              (core func $fn (canon future.new $fu8))
              (core func $fr (canon future.read $fu8 (memory $mem)))
              (core func $fra (canon future.read $fu8 async (memory $mem)))
              (core func $fw (canon future.write $fu8 (memory $mem)))
              (core func $fwa (canon future.write $fu8 async (memory $mem)))
              (core func $fcr (canon future.cancel-read $fu8))
              (core func $fcra (canon future.cancel-read $fu8 async))
              (core func $fcw (canon future.cancel-write $fu8))
              (core func $fcwa (canon future.cancel-write $fu8 async))
              (core func $fdr (canon future.drop-readable $fu8))
              (core func $fdw (canon future.drop-writable $fu8))

              (core func $en (canon error-context.new (memory $mem)))
              (core func $edm (canon error-context.debug-message (memory $mem) (realloc $realloc)))
              (core func $ed (canon error-context.drop))

              (core func $wsn (canon waitable-set.new))
              (core func $wsw (canon waitable-set.wait (memory $mem)))
              (core func $wsp (canon waitable-set.poll (memory $mem)))
              (core func $wsd (canon waitable-set.drop))
              (core func $wj (canon waitable.join))
              (export "run" (func $lifted))
            )"#,
        );

        let decoded = decode_component(&bytes).expect("decode cm-async component");
        assert_eq!(decoded.types.len(), 6);
        assert_eq!(
            decoded.types[0],
            ComponentType::Defined(DefinedType::Primitive(PrimValType::ErrorContext))
        );
        assert_eq!(
            decoded.types[1],
            ComponentType::Defined(DefinedType::Future(None))
        );
        assert_eq!(
            decoded.types[2],
            ComponentType::Defined(DefinedType::Future(Some(ComponentValType::Primitive(
                PrimValType::U8
            ))))
        );
        assert_eq!(
            decoded.types[3],
            ComponentType::Defined(DefinedType::Stream(None))
        );
        assert_eq!(
            decoded.types[4],
            ComponentType::Defined(DefinedType::Stream(Some(ComponentValType::Primitive(
                PrimValType::U8
            ))))
        );
        match &decoded.types[5] {
            ComponentType::Func(ft) => {
                assert!(ft.is_async);
                assert_eq!(ft.params.len(), 2);
                assert_eq!(
                    ft.params[1].1,
                    ComponentValType::Primitive(PrimValType::ErrorContext)
                );
            }
            other => panic!("expected async func type, got {other:?}"),
        }
        assert_eq!(decoded.canons.len(), 43);
        let plan = decoded.encode_plan().expect("encode SHCP v3 plan");
        assert_eq!(&plan[..4], &PLAN_MAGIC);
        assert_eq!(
            u32::from_le_bytes(plan[4..8].try_into().unwrap()),
            PLAN_VERSION
        );
    }

    #[test]
    fn reject_cm_threading_and_legacy_cancellable_flags() {
        // cm-threading opcode 0x26 (`thread.index`) must fail explicitly.
        let mut th = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut th, 8, &[1, 0x26]);
        assert!(matches!(
            decode_component(&th),
            Err(ComponentError::UnsupportedFeature(_))
        ));

        // Legacy cancellable byte 0x01 on `thread.yield` (0x0c) must be rejected.
        let mut bad_yield = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut bad_yield, 8, &[1, 0x0c, 0x01]);
        assert!(matches!(
            decode_component(&bad_yield),
            Err(ComponentError::Malformed(_))
        ));

        // Legacy cancellable byte 0x01 on `waitable-set.wait` (0x20) must be rejected.
        let mut bad_wait = COMPONENT_PREAMBLE.to_vec();
        push_section(&mut bad_wait, 8, &[1, 0x20, 0x01, 0x00]);
        assert!(matches!(
            decode_component(&bad_wait),
            Err(ComponentError::Malformed(_))
        ));
    }
}
