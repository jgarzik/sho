//! `SHCP` v3 binary execution-plan IR and panic-free decoder.
//!
//! Decodes compact validated plans produced by `shoken::component::Component::encode_plan`,
//! including recursive nested components, `ComponentInstance::Instantiate`,
//! `AliasTarget::Outer`, `ComponentStart`, full Canonical ABI type definitions,
//! and Component Model Async types and canonical builtins.

pub const PLAN_MAGIC: [u8; 4] = *b"SHCP";
pub const PLAN_VERSION: u32 = 3;

const MAX_NESTING_DEPTH: usize = 32;
const MAX_ITEMS_PER_COMPONENT: usize = 32_768;
const MAX_TYPES_FIELDS: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanPrim {
    Bool,
    S8,
    U8,
    S16,
    U16,
    S32,
    U32,
    S64,
    U64,
    F32,
    F64,
    Char,
    String,
    ErrorContext,
}

impl PlanPrim {
    pub fn from_byte(b: u8) -> Result<Self, String> {
        match b {
            0x7f => Ok(Self::Bool),
            0x7e => Ok(Self::S8),
            0x7d => Ok(Self::U8),
            0x7c => Ok(Self::S16),
            0x7b => Ok(Self::U16),
            0x7a => Ok(Self::S32),
            0x79 => Ok(Self::U32),
            0x78 => Ok(Self::S64),
            0x77 => Ok(Self::U64),
            0x76 => Ok(Self::F32),
            0x75 => Ok(Self::F64),
            0x74 => Ok(Self::Char),
            0x73 => Ok(Self::String),
            0x64 => Ok(Self::ErrorContext),
            other => Err(format!("invalid SHCP primitive valtype 0x{other:02x}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanValType {
    Primitive(PlanPrim),
    Defined(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanDefinedType {
    Primitive(PlanPrim),
    Record(Vec<(String, PlanValType)>),
    Variant(Vec<(String, Option<PlanValType>)>),
    List(PlanValType),
    Tuple(Vec<PlanValType>),
    Flags(Vec<String>),
    Enum(Vec<String>),
    Option(PlanValType),
    Result {
        ok: Option<PlanValType>,
        err: Option<PlanValType>,
    },
    Own(u32),
    Borrow(u32),
    Future(Option<PlanValType>),
    Stream(Option<PlanValType>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanFuncType {
    pub is_async: bool,
    pub params: Vec<(String, PlanValType)>,
    pub result: Option<PlanValType>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostResourceKind {
    IoError,
    Pollable,
    InputStream,
    OutputStream,
    Descriptor,
    DirectoryEntryStream,
    Network,
    TcpSocket,
    UdpSocket,
    IncomingDatagramStream,
    OutgoingDatagramStream,
    ResolveAddressStream,
    HttpFields,
    HttpIncomingRequest,
    HttpOutgoingRequest,
    HttpRequestOptions,
    HttpResponseOutparam,
    HttpIncomingResponse,
    HttpOutgoingResponse,
    HttpIncomingBody,
    HttpOutgoingBody,
    HttpFutureTrailers,
    HttpFutureIncomingResponse,
    HttpRequest,
    HttpResponse,
}

#[derive(Clone, Debug)]
pub enum PlanInstanceDecl {
    CoreType,
    Type(PlanType),
    Alias {
        sort: PlanSort,
        target: PlanAliasTarget,
    },
    Export {
        name: String,
        desc_kind: u8,
        desc_idx: Option<u32>,
    },
}

#[derive(Clone, Debug)]
pub enum PlanType {
    Defined(PlanDefinedType),
    Func(PlanFuncType),
    /// Scope-independent value type resolved when aliased across component scopes.
    ResolvedDefined(crate::canon::ResolvedType),
    /// Scope-independent function type resolved when aliased across component scopes.
    ResolvedFunc(crate::canon::ResolvedFuncType),
    Resource {
        dtor: Option<u32>,
    },
    /// Assigned at runtime when instantiating a resource type or aliasing a host resource.
    HostResource(HostResourceKind),
    /// Assigned at runtime to give each component's defined resource a unique global type ID.
    RuntimeResource {
        type_id: u32,
        dtor_slot: Option<u32>,
        defining_scope: Option<usize>,
    },
    Instance(Vec<PlanInstanceDecl>),
    Component,
}

#[derive(Clone, Debug)]
pub enum PlanCoreInstance {
    Instantiate {
        module_idx: u32,
        args: Vec<(String, u32)>,
    },
    FromExports(Vec<(String, u8, u32)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanSort {
    Core(u8),
    Func,
    Value,
    Type,
    Component,
    Instance,
}

#[derive(Clone, Debug)]
pub enum PlanCompInstance {
    Instantiate {
        component_idx: u32,
        args: Vec<(String, PlanSort, u32)>,
    },
    FromExports(Vec<(String, PlanSort, u32)>),
}

#[derive(Clone, Debug)]
pub enum PlanAliasTarget {
    Export { instance_idx: u32, name: String },
    CoreExport { instance_idx: u32, name: String },
    Outer { count: u32, index: u32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StringEncoding {
    #[default]
    Utf8,
    Utf16,
    Latin1Utf16,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CanonOpts {
    pub memory: Option<u32>,
    pub realloc: Option<u32>,
    pub post_return: Option<u32>,
    pub encoding: StringEncoding,
    pub is_async: bool,
    pub callback: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum PlanCanon {
    Lift {
        core_func_idx: u32,
        type_idx: u32,
        opts: CanonOpts,
    },
    Lower {
        func_idx: u32,
        opts: CanonOpts,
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
        result: Option<PlanValType>,
        opts: CanonOpts,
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
        opts: CanonOpts,
    },
    StreamWrite {
        type_idx: u32,
        opts: CanonOpts,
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
        opts: CanonOpts,
    },
    FutureWrite {
        type_idx: u32,
        opts: CanonOpts,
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
        opts: CanonOpts,
    },
    ErrorContextDebugMessage {
        opts: CanonOpts,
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

#[derive(Clone, Debug)]
pub struct PlanStart {
    pub func_idx: u32,
    pub args: Vec<u32>,
    pub results: u32,
}

#[derive(Clone, Debug)]
pub enum PlanItem {
    CoreModule(u32),
    CoreInstance(PlanCoreInstance),
    CoreType,
    NestedComponent(u32),
    CompInstance(PlanCompInstance),
    Alias {
        sort: PlanSort,
        target: PlanAliasTarget,
    },
    Type(PlanType),
    Canon(PlanCanon),
    Start,
    Import {
        name: String,
        desc_kind: u8,
        desc_idx: Option<u32>,
    },
    Export {
        name: String,
        sort: PlanSort,
        idx: u32,
    },
}

#[derive(Clone, Debug)]
pub struct PlanComponent {
    pub core_modules: Vec<Vec<u8>>,
    pub nested_components: Vec<PlanComponent>,
    pub start: Option<PlanStart>,
    pub items: Vec<PlanItem>,
}

#[derive(Clone, Debug)]
pub struct DecodedPlan {
    pub root: PlanComponent,
}

struct PlanReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PlanReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn bounded_cap(&self, count: usize, cap: usize) -> usize {
        count.min(self.remaining()).min(cap)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let &b = self
            .bytes
            .get(self.pos)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated SHCP plan".to_owned())?;
        self.pos = end;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.read_u32()? as usize;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "truncated SHCP bytes".to_owned())?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated SHCP bytes".to_owned())?;
        self.pos = end;
        Ok(s.to_vec())
    }

    fn read_str(&mut self) -> Result<String, String> {
        let b = self.read_bytes()?;
        String::from_utf8(b).map_err(|_| "invalid UTF-8 in SHCP plan".to_owned())
    }

    fn read_sort(&mut self) -> Result<PlanSort, String> {
        match self.read_u8()? {
            0 => Ok(PlanSort::Core(self.read_u8()?)),
            1 => Ok(PlanSort::Func),
            2 => Ok(PlanSort::Value),
            3 => Ok(PlanSort::Type),
            4 => Ok(PlanSort::Component),
            5 => Ok(PlanSort::Instance),
            other => Err(format!("invalid SHCP sort {other}")),
        }
    }

    fn read_valtype(&mut self) -> Result<PlanValType, String> {
        match self.read_u8()? {
            0 => Ok(PlanValType::Primitive(PlanPrim::from_byte(
                self.read_u8()?,
            )?)),
            1 => Ok(PlanValType::Defined(self.read_u32()?)),
            other => Err(format!("invalid SHCP valtype {other}")),
        }
    }

    fn read_extern_desc(&mut self) -> Result<(u8, Option<u32>), String> {
        let kind = self.read_u8()?;
        let idx = match kind {
            0 | 1 | 4 | 5 => Some(self.read_u32()?),
            2 => match self.read_u8()? {
                0 => Some(self.read_u32()?),
                1 => {
                    let _ = self.read_valtype()?;
                    None
                }
                other => return Err(format!("invalid SHCP value bound {other}")),
            },
            3 => match self.read_u8()? {
                0 => Some(self.read_u32()?),
                1 => None,
                other => return Err(format!("invalid SHCP type bound {other}")),
            },
            other => return Err(format!("invalid SHCP extern desc {other}")),
        };
        Ok((kind, idx))
    }

    fn read_canon_opts(&mut self) -> Result<CanonOpts, String> {
        let n = self.read_u32()? as usize;
        if n > 64 {
            return Err("too many SHCP canon opts".to_owned());
        }
        let mut opts = CanonOpts::default();
        for _ in 0..n {
            match self.read_u8()? {
                0 => opts.encoding = StringEncoding::Utf8,
                1 => opts.encoding = StringEncoding::Utf16,
                2 => opts.encoding = StringEncoding::Latin1Utf16,
                3 => opts.memory = Some(self.read_u32()?),
                4 => opts.realloc = Some(self.read_u32()?),
                5 => opts.post_return = Some(self.read_u32()?),
                6 => opts.is_async = true,
                7 => opts.callback = Some(self.read_u32()?),
                other => return Err(format!("invalid SHCP canon opt {other}")),
            }
        }
        Ok(opts)
    }

    fn read_plan_type(&mut self, depth: usize) -> Result<PlanType, String> {
        if depth > MAX_NESTING_DEPTH {
            return Err("SHCP type nesting depth exceeded".to_owned());
        }
        match self.read_u8()? {
            0 => {
                let def_tag = self.read_u8()?;
                let dt = match def_tag {
                    0 => PlanDefinedType::Primitive(PlanPrim::from_byte(self.read_u8()?)?),
                    1 => {
                        let n = self.read_u32()? as usize;
                        if n > MAX_TYPES_FIELDS {
                            return Err("SHCP record field limit exceeded".to_owned());
                        }
                        let mut fields = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            fields.push((self.read_str()?, self.read_valtype()?));
                        }
                        PlanDefinedType::Record(fields)
                    }
                    2 => {
                        let n = self.read_u32()? as usize;
                        if n > MAX_TYPES_FIELDS {
                            return Err("SHCP variant case limit exceeded".to_owned());
                        }
                        let mut cases = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            let name = self.read_str()?;
                            let payload = match self.read_u8()? {
                                0 => None,
                                1 => Some(self.read_valtype()?),
                                other => return Err(format!("invalid SHCP option tag {other}")),
                            };
                            cases.push((name, payload));
                        }
                        PlanDefinedType::Variant(cases)
                    }
                    3 => PlanDefinedType::List(self.read_valtype()?),
                    4 => {
                        let n = self.read_u32()? as usize;
                        if n > MAX_TYPES_FIELDS {
                            return Err("SHCP tuple field limit exceeded".to_owned());
                        }
                        let mut elems = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            elems.push(self.read_valtype()?);
                        }
                        PlanDefinedType::Tuple(elems)
                    }
                    5 => {
                        let n = self.read_u32()? as usize;
                        if n > MAX_TYPES_FIELDS {
                            return Err("SHCP flags limit exceeded".to_owned());
                        }
                        let mut names = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            names.push(self.read_str()?);
                        }
                        PlanDefinedType::Flags(names)
                    }
                    6 => {
                        let n = self.read_u32()? as usize;
                        if n > MAX_TYPES_FIELDS {
                            return Err("SHCP enum limit exceeded".to_owned());
                        }
                        let mut names = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            names.push(self.read_str()?);
                        }
                        PlanDefinedType::Enum(names)
                    }
                    7 => PlanDefinedType::Option(self.read_valtype()?),
                    8 => {
                        let ok = match self.read_u8()? {
                            0 => None,
                            1 => Some(self.read_valtype()?),
                            other => return Err(format!("invalid SHCP result ok tag {other}")),
                        };
                        let err = match self.read_u8()? {
                            0 => None,
                            1 => Some(self.read_valtype()?),
                            other => return Err(format!("invalid SHCP result err tag {other}")),
                        };
                        PlanDefinedType::Result { ok, err }
                    }
                    9 => PlanDefinedType::Own(self.read_u32()?),
                    10 => PlanDefinedType::Borrow(self.read_u32()?),
                    11 => {
                        let inner = match self.read_u8()? {
                            0 => None,
                            1 => Some(self.read_valtype()?),
                            other => return Err(format!("invalid SHCP future tag {other}")),
                        };
                        PlanDefinedType::Future(inner)
                    }
                    12 => {
                        let inner = match self.read_u8()? {
                            0 => None,
                            1 => Some(self.read_valtype()?),
                            other => return Err(format!("invalid SHCP stream tag {other}")),
                        };
                        PlanDefinedType::Stream(inner)
                    }
                    other => return Err(format!("invalid SHCP defined type {other}")),
                };
                Ok(PlanType::Defined(dt))
            }
            1 => {
                let is_async = match self.read_u8()? {
                    0 => false,
                    1 => true,
                    other => return Err(format!("invalid SHCP func async tag {other}")),
                };
                let np = self.read_u32()? as usize;
                if np > MAX_TYPES_FIELDS {
                    return Err("SHCP func param limit exceeded".to_owned());
                }
                let mut params = Vec::with_capacity(self.bounded_cap(np, 256));
                for _ in 0..np {
                    params.push((self.read_str()?, self.read_valtype()?));
                }
                let result = match self.read_u8()? {
                    0 => None,
                    1 => Some(self.read_valtype()?),
                    other => return Err(format!("invalid SHCP func result tag {other}")),
                };
                Ok(PlanType::Func(PlanFuncType {
                    is_async,
                    params,
                    result,
                }))
            }
            2 => {
                let _rep = self.read_u8()?;
                let dtor = match self.read_u8()? {
                    0 => None,
                    1 => Some(self.read_u32()?),
                    other => return Err(format!("invalid SHCP resource dtor tag {other}")),
                };
                Ok(PlanType::Resource { dtor })
            }
            3 => {
                let n = self.read_u32()? as usize;
                if n > MAX_TYPES_FIELDS {
                    return Err("SHCP instance decl limit exceeded".to_owned());
                }
                let mut decls = Vec::with_capacity(self.bounded_cap(n, 256));
                for _ in 0..n {
                    match self.read_u8()? {
                        0 => decls.push(PlanInstanceDecl::CoreType),
                        1 => decls.push(PlanInstanceDecl::Type(self.read_plan_type(depth + 1)?)),
                        2 => {
                            let sort = self.read_sort()?;
                            let target = match self.read_u8()? {
                                0 => PlanAliasTarget::Export {
                                    instance_idx: self.read_u32()?,
                                    name: self.read_str()?,
                                },
                                1 => PlanAliasTarget::CoreExport {
                                    instance_idx: self.read_u32()?,
                                    name: self.read_str()?,
                                },
                                2 => PlanAliasTarget::Outer {
                                    count: self.read_u32()?,
                                    index: self.read_u32()?,
                                },
                                other => {
                                    return Err(format!("invalid SHCP instance alias tag {other}"));
                                }
                            };
                            decls.push(PlanInstanceDecl::Alias { sort, target });
                        }
                        3 => {
                            let name = self.read_str()?;
                            let (desc_kind, desc_idx) = self.read_extern_desc()?;
                            decls.push(PlanInstanceDecl::Export {
                                name,
                                desc_kind,
                                desc_idx,
                            });
                        }
                        other => return Err(format!("invalid SHCP instance decl tag {other}")),
                    }
                }
                Ok(PlanType::Instance(decls))
            }
            4 => Ok(PlanType::Component),
            other => Err(format!("invalid SHCP component type {other}")),
        }
    }

    fn read_component_body(&mut self, depth: usize) -> Result<PlanComponent, String> {
        if depth > MAX_NESTING_DEPTH {
            return Err("SHCP component nesting depth exceeded".to_owned());
        }
        let n_mods = self.read_u32()? as usize;
        if n_mods > 512 {
            return Err("SHCP core module count exceeded".to_owned());
        }
        let mut core_modules = Vec::with_capacity(self.bounded_cap(n_mods, 256));
        for _ in 0..n_mods {
            core_modules.push(self.read_bytes()?);
        }

        let n_nested = self.read_u32()? as usize;
        if n_nested > 256 {
            return Err("SHCP nested component count exceeded".to_owned());
        }
        let mut nested_components = Vec::with_capacity(self.bounded_cap(n_nested, 64));
        for _ in 0..n_nested {
            nested_components.push(self.read_component_body(depth + 1)?);
        }

        let start = match self.read_u8()? {
            0 => None,
            1 => {
                let func_idx = self.read_u32()?;
                let n_args = self.read_u32()? as usize;
                if n_args > 256 {
                    return Err("SHCP start arg count exceeded".to_owned());
                }
                let mut args = Vec::with_capacity(self.bounded_cap(n_args, 64));
                for _ in 0..n_args {
                    args.push(self.read_u32()?);
                }
                let results = self.read_u32()?;
                Some(PlanStart {
                    func_idx,
                    args,
                    results,
                })
            }
            other => return Err(format!("invalid SHCP start tag {other}")),
        };

        let n_items = self.read_u32()? as usize;
        if n_items > MAX_ITEMS_PER_COMPONENT {
            return Err("SHCP item count exceeded".to_owned());
        }
        let mut items = Vec::with_capacity(self.bounded_cap(n_items, 256));
        for _ in 0..n_items {
            let tag = self.read_u8()?;
            let item = match tag {
                1 => PlanItem::CoreModule(self.read_u32()?),
                2 => match self.read_u8()? {
                    0 => {
                        let module_idx = self.read_u32()?;
                        let n = self.read_u32()? as usize;
                        let mut args = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            args.push((self.read_str()?, self.read_u32()?));
                        }
                        PlanItem::CoreInstance(PlanCoreInstance::Instantiate { module_idx, args })
                    }
                    1 => {
                        let n = self.read_u32()? as usize;
                        let mut exps = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            exps.push((self.read_str()?, self.read_u8()?, self.read_u32()?));
                        }
                        PlanItem::CoreInstance(PlanCoreInstance::FromExports(exps))
                    }
                    other => return Err(format!("invalid SHCP core instance tag {other}")),
                },
                3 => PlanItem::CoreType,
                4 => PlanItem::NestedComponent(self.read_u32()?),
                5 => match self.read_u8()? {
                    0 => {
                        let component_idx = self.read_u32()?;
                        let n = self.read_u32()? as usize;
                        let mut args = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            args.push((self.read_str()?, self.read_sort()?, self.read_u32()?));
                        }
                        PlanItem::CompInstance(PlanCompInstance::Instantiate {
                            component_idx,
                            args,
                        })
                    }
                    1 => {
                        let n = self.read_u32()? as usize;
                        let mut exps = Vec::with_capacity(self.bounded_cap(n, 256));
                        for _ in 0..n {
                            exps.push((self.read_str()?, self.read_sort()?, self.read_u32()?));
                        }
                        PlanItem::CompInstance(PlanCompInstance::FromExports(exps))
                    }
                    other => return Err(format!("invalid SHCP instance subtag {other}")),
                },
                6 => {
                    let sort = self.read_sort()?;
                    let target = match self.read_u8()? {
                        0 => PlanAliasTarget::Export {
                            instance_idx: self.read_u32()?,
                            name: self.read_str()?,
                        },
                        1 => PlanAliasTarget::CoreExport {
                            instance_idx: self.read_u32()?,
                            name: self.read_str()?,
                        },
                        2 => PlanAliasTarget::Outer {
                            count: self.read_u32()?,
                            index: self.read_u32()?,
                        },
                        other => return Err(format!("invalid SHCP alias target {other}")),
                    };
                    PlanItem::Alias { sort, target }
                }
                7 => PlanItem::Type(self.read_plan_type(0)?),
                8 => {
                    let c = match self.read_u8()? {
                        0 => {
                            let core_func_idx = self.read_u32()?;
                            let type_idx = self.read_u32()?;
                            let opts = self.read_canon_opts()?;
                            PlanCanon::Lift {
                                core_func_idx,
                                type_idx,
                                opts,
                            }
                        }
                        1 => {
                            let func_idx = self.read_u32()?;
                            let opts = self.read_canon_opts()?;
                            PlanCanon::Lower { func_idx, opts }
                        }
                        2 => PlanCanon::ResourceNew {
                            type_idx: self.read_u32()?,
                        },
                        3 => PlanCanon::ResourceDrop {
                            type_idx: self.read_u32()?,
                        },
                        4 => PlanCanon::ResourceRep {
                            type_idx: self.read_u32()?,
                        },
                        5 => PlanCanon::TaskCancel,
                        6 => PlanCanon::SubtaskCancel {
                            async_: self.read_u8()? != 0,
                        },
                        7 => {
                            let result = match self.read_u8()? {
                                0 => None,
                                1 => Some(self.read_valtype()?),
                                other => {
                                    return Err(format!("invalid SHCP task.return tag {other}"));
                                }
                            };
                            let opts = self.read_canon_opts()?;
                            PlanCanon::TaskReturn { result, opts }
                        }
                        8 => PlanCanon::ContextGet {
                            ty: self.read_u8()?,
                            slot: self.read_u32()?,
                        },
                        9 => PlanCanon::ContextSet {
                            ty: self.read_u8()?,
                            slot: self.read_u32()?,
                        },
                        10 => PlanCanon::ThreadYield,
                        11 => PlanCanon::SubtaskDrop,
                        12 => PlanCanon::StreamNew {
                            type_idx: self.read_u32()?,
                        },
                        13 => PlanCanon::StreamRead {
                            type_idx: self.read_u32()?,
                            opts: self.read_canon_opts()?,
                        },
                        14 => PlanCanon::StreamWrite {
                            type_idx: self.read_u32()?,
                            opts: self.read_canon_opts()?,
                        },
                        15 => PlanCanon::StreamCancelRead {
                            type_idx: self.read_u32()?,
                            async_: self.read_u8()? != 0,
                        },
                        16 => PlanCanon::StreamCancelWrite {
                            type_idx: self.read_u32()?,
                            async_: self.read_u8()? != 0,
                        },
                        17 => PlanCanon::StreamDropReadable {
                            type_idx: self.read_u32()?,
                        },
                        18 => PlanCanon::StreamDropWritable {
                            type_idx: self.read_u32()?,
                        },
                        19 => PlanCanon::FutureNew {
                            type_idx: self.read_u32()?,
                        },
                        20 => PlanCanon::FutureRead {
                            type_idx: self.read_u32()?,
                            opts: self.read_canon_opts()?,
                        },
                        21 => PlanCanon::FutureWrite {
                            type_idx: self.read_u32()?,
                            opts: self.read_canon_opts()?,
                        },
                        22 => PlanCanon::FutureCancelRead {
                            type_idx: self.read_u32()?,
                            async_: self.read_u8()? != 0,
                        },
                        23 => PlanCanon::FutureCancelWrite {
                            type_idx: self.read_u32()?,
                            async_: self.read_u8()? != 0,
                        },
                        24 => PlanCanon::FutureDropReadable {
                            type_idx: self.read_u32()?,
                        },
                        25 => PlanCanon::FutureDropWritable {
                            type_idx: self.read_u32()?,
                        },
                        26 => PlanCanon::ErrorContextNew {
                            opts: self.read_canon_opts()?,
                        },
                        27 => PlanCanon::ErrorContextDebugMessage {
                            opts: self.read_canon_opts()?,
                        },
                        28 => PlanCanon::ErrorContextDrop,
                        29 => PlanCanon::WaitableSetNew,
                        30 => PlanCanon::WaitableSetWait {
                            memory: self.read_u32()?,
                        },
                        31 => PlanCanon::WaitableSetPoll {
                            memory: self.read_u32()?,
                        },
                        32 => PlanCanon::WaitableSetDrop,
                        33 => PlanCanon::WaitableJoin,
                        34 => PlanCanon::BackpressureInc,
                        35 => PlanCanon::BackpressureDec,
                        other => return Err(format!("invalid SHCP canon tag {other}")),
                    };
                    PlanItem::Canon(c)
                }
                9 => PlanItem::Start,
                10 => {
                    let name = self.read_str()?;
                    let (desc_kind, desc_idx) = self.read_extern_desc()?;
                    PlanItem::Import {
                        name,
                        desc_kind,
                        desc_idx,
                    }
                }
                11 => PlanItem::Export {
                    name: self.read_str()?,
                    sort: self.read_sort()?,
                    idx: self.read_u32()?,
                },
                other => return Err(format!("invalid SHCP item tag {other}")),
            };
            items.push(item);
        }

        Ok(PlanComponent {
            core_modules,
            nested_components,
            start,
            items,
        })
    }
}

pub fn decode_plan(bytes: &[u8]) -> Result<DecodedPlan, String> {
    if bytes.len() < 8 || bytes[..4] != PLAN_MAGIC {
        return Err("invalid SHCP plan magic".to_owned());
    }
    let mut r = PlanReader::new(&bytes[4..]);
    let ver = r.read_u32()?;
    if ver != PLAN_VERSION {
        return Err(format!("unsupported SHCP plan version {ver}"));
    }
    let root = r.read_component_body(0)?;
    if r.remaining() != 0 {
        return Err(format!("trailing {} byte(s) in SHCP plan", r.remaining()));
    }
    Ok(DecodedPlan { root })
}
