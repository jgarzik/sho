//! Component Model binary conformance validation against a resolved WIT world.

use std::fmt;

use crate::component::{
    Canon, Component, ComponentInstance, ComponentType, ExternDesc, InstanceDecl, Sort,
};

use super::resolve::{Resolve, WorldExtern};

/// Individual conformance mismatch between a decoded [`Component`] and a WIT [`ResolvedWorld`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConformanceError {
    WorldSelection(String),
    UnexpectedImport {
        name: String,
    },
    MissingExport {
        name: String,
    },
    SortMismatch {
        direction: &'static str,
        name: String,
        expected: &'static str,
        actual: &'static str,
    },
    FuncArityMismatch {
        direction: &'static str,
        name: String,
        expected_params: usize,
        actual_params: usize,
    },
    FuncAsyncMismatch {
        direction: &'static str,
        name: String,
        expected_async: bool,
        actual_async: bool,
    },
    MissingInterfaceMember {
        direction: &'static str,
        interface: String,
        member: String,
    },
}

impl fmt::Display for ConformanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorldSelection(msg) => write!(f, "world selection error: {msg}"),
            Self::UnexpectedImport { name } => {
                write!(
                    f,
                    "component imports `{name}`, which is not declared by the WIT world"
                )
            }
            Self::MissingExport { name } => {
                write!(f, "component is missing required WIT world export `{name}`")
            }
            Self::SortMismatch {
                direction,
                name,
                expected,
                actual,
            } => write!(
                f,
                "{direction} `{name}` sort mismatch: WIT world expects {expected}, component has {actual}"
            ),
            Self::FuncArityMismatch {
                direction,
                name,
                expected_params,
                actual_params,
            } => write!(
                f,
                "{direction} function `{name}` parameter count mismatch: WIT world expects {expected_params}, component has {actual_params}"
            ),
            Self::FuncAsyncMismatch {
                direction,
                name,
                expected_async,
                actual_async,
            } => write!(
                f,
                "{direction} function `{name}` async modifier mismatch: WIT world expects async={expected_async}, component has async={actual_async}"
            ),
            Self::MissingInterfaceMember {
                direction,
                interface,
                member,
            } => write!(
                f,
                "{direction} interface `{interface}` is missing expected member `{member}`"
            ),
        }
    }
}

impl std::error::Error for ConformanceError {}

/// Summary returned when a decoded [`Component`] conforms to a WIT world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConformanceReport {
    pub world_name: String,
    pub checked_imports: usize,
    pub checked_exports: usize,
}

/// Validate a decoded WebAssembly [`Component`] against a resolved WIT world.
///
/// Checks that:
/// 1. Every import declared by the component is permitted by the WIT world with
///    matching extern kind (instance vs function) and compatible arity/members
///    when component type metadata is present.
/// 2. Every export required by the WIT world is provided by the component with
///    matching extern kind and compatible arity/members.
pub fn validate_component_against_world(
    comp: &Component,
    resolve: &Resolve,
    world_name: Option<&str>,
) -> Result<ConformanceReport, Vec<ConformanceError>> {
    let world = match resolve.select_world(world_name) {
        Ok(w) => w,
        Err(e) => return Err(vec![ConformanceError::WorldSelection(e.to_string())]),
    };

    let mut errors = Vec::new();
    let mut checked_imports = 0usize;
    let mut checked_exports = 0usize;

    let type_space = build_type_index_space(comp);

    // 1. Validate every component import is allowed by the world.
    for imp in &comp.imports {
        let Some(expected) = find_world_extern(&world.imports, &imp.name) else {
            errors.push(ConformanceError::UnexpectedImport {
                name: imp.name.clone(),
            });
            continue;
        };
        checked_imports += 1;
        check_import_desc(&type_space, &imp.name, &imp.desc, expected, &mut errors);
    }

    // 2. Validate every required world export is present on the component.
    for (wkey, expected) in &world.exports {
        let matched = comp
            .exports
            .iter()
            .find(|ex| extern_name_matches(&ex.name, wkey, expected));
        let Some(exp) = matched else {
            errors.push(ConformanceError::MissingExport { name: wkey.clone() });
            continue;
        };
        checked_exports += 1;
        check_export_sort(
            comp,
            &type_space,
            &exp.name,
            exp.sort,
            exp.idx,
            exp.desc.as_ref(),
            expected,
            &mut errors,
        );
    }

    if errors.is_empty() {
        Ok(ConformanceReport {
            world_name: world.qualified_name.clone(),
            checked_imports,
            checked_exports,
        })
    } else {
        Err(errors)
    }
}

fn find_world_extern<'a>(
    map: &'a std::collections::BTreeMap<String, WorldExtern>,
    comp_name: &str,
) -> Option<&'a WorldExtern> {
    if let Some(exact) = map.get(comp_name) {
        return Some(exact);
    }
    for (k, v) in map {
        if extern_name_matches(comp_name, k, v) {
            return Some(v);
        }
    }
    None
}

fn extern_name_matches(comp_name: &str, world_key: &str, ext: &WorldExtern) -> bool {
    if comp_name == world_key {
        return true;
    }
    if let WorldExtern::Interface {
        wire_name,
        unversioned_name,
        ..
    } = ext
    {
        if comp_name == wire_name {
            return true;
        }
        // When both specify `@version`, require exact version match.
        // When the WIT interface is unversioned (no `@`), match `ns:pkg/iface`
        // regardless of whether the component carries `@version`.
        // When the component omits `@version`, also match a versioned WIT world
        // if the base name matches.
        if let Some(unv) = unversioned_name {
            let comp_base = comp_name.split('@').next().unwrap_or(comp_name);
            let comp_has_ver = comp_name.contains('@');
            let wit_has_ver = wire_name.contains('@');
            if !wit_has_ver && comp_base == unv {
                return true;
            }
            if !comp_has_ver && comp_name == unv {
                return true;
            }
        }
    }
    false
}

fn desc_kind_name(desc: &ExternDesc) -> &'static str {
    match desc {
        ExternDesc::Instance(_) => "interface",
        ExternDesc::Func(_) => "func",
        ExternDesc::Type(_) => "type",
        ExternDesc::Value(_) => "value",
        ExternDesc::Component(_) => "component",
        ExternDesc::CoreModule(_) => "core module",
    }
}

fn sort_kind_name(sort: Sort) -> &'static str {
    match sort {
        Sort::Instance => "interface",
        Sort::Func => "func",
        Sort::Type => "type",
        Sort::Value => "value",
        Sort::Component => "component",
        Sort::Core(_) => "core item",
    }
}

/// Builds the component's type index space in declaration order (`Type`,
/// `Import(Type)`, `Alias(Type)`, `Export(Type)`), mapping each component
/// type-space index to its resolved `&ComponentType` when locally defined.
fn build_type_index_space(comp: &Component) -> Vec<Option<&ComponentType>> {
    let mut out = Vec::new();
    for item in &comp.items {
        match *item {
            crate::component::ComponentItem::Type(i) => {
                out.push(comp.types.get(i as usize));
            }
            crate::component::ComponentItem::Import(i) => {
                if matches!(comp.imports[i as usize].desc, ExternDesc::Type(_)) {
                    out.push(None);
                }
            }
            crate::component::ComponentItem::Alias(i) => {
                if comp.aliases[i as usize].sort == Sort::Type {
                    out.push(None);
                }
            }
            crate::component::ComponentItem::Export(i)
                if comp.exports[i as usize].sort == Sort::Type =>
            {
                let target = comp.exports[i as usize].idx as usize;
                out.push(out.get(target).copied().flatten());
            }
            _ => {}
        }
    }
    out
}

fn check_import_desc(
    type_space: &[Option<&ComponentType>],
    name: &str,
    desc: &ExternDesc,
    expected: &WorldExtern,
    errors: &mut Vec<ConformanceError>,
) {
    match (expected, desc) {
        (WorldExtern::Interface { funcs, .. }, ExternDesc::Instance(ty_idx)) => {
            if let Some(Some(ComponentType::Instance(decls))) = type_space.get(*ty_idx as usize) {
                for decl in decls {
                    if let InstanceDecl::Export {
                        name: member,
                        desc: ExternDesc::Func(fn_ty_idx),
                    } = decl
                    {
                        if let Some(expected_fn) = funcs.get(member) {
                            if let Some(Some(ComponentType::Func(cft))) =
                                type_space.get(*fn_ty_idx as usize)
                            {
                                let full_name = format!("{name}#{member}");
                                if cft.params.len() != expected_fn.params.len() {
                                    errors.push(ConformanceError::FuncArityMismatch {
                                        direction: "import",
                                        name: full_name.clone(),
                                        expected_params: expected_fn.params.len(),
                                        actual_params: cft.params.len(),
                                    });
                                }
                                if cft.is_async != expected_fn.is_async {
                                    errors.push(ConformanceError::FuncAsyncMismatch {
                                        direction: "import",
                                        name: full_name,
                                        expected_async: expected_fn.is_async,
                                        actual_async: cft.is_async,
                                    });
                                }
                            }
                        } else if !member.starts_with("[resource-") {
                            errors.push(ConformanceError::MissingInterfaceMember {
                                direction: "import",
                                interface: name.to_owned(),
                                member: member.clone(),
                            });
                        }
                    }
                }
            }
        }
        (WorldExtern::Func(f), ExternDesc::Func(ty_idx)) => {
            if let Some(Some(ComponentType::Func(cft))) = type_space.get(*ty_idx as usize) {
                if cft.params.len() != f.params.len() {
                    errors.push(ConformanceError::FuncArityMismatch {
                        direction: "import",
                        name: name.to_owned(),
                        expected_params: f.params.len(),
                        actual_params: cft.params.len(),
                    });
                }
                if cft.is_async != f.is_async {
                    errors.push(ConformanceError::FuncAsyncMismatch {
                        direction: "import",
                        name: name.to_owned(),
                        expected_async: f.is_async,
                        actual_async: cft.is_async,
                    });
                }
            }
        }
        (WorldExtern::Interface { .. }, other) => errors.push(ConformanceError::SortMismatch {
            direction: "import",
            name: name.to_owned(),
            expected: "interface",
            actual: desc_kind_name(other),
        }),
        (WorldExtern::Func(_), other) => errors.push(ConformanceError::SortMismatch {
            direction: "import",
            name: name.to_owned(),
            expected: "func",
            actual: desc_kind_name(other),
        }),
    }
}

fn exported_func_type_idx(comp: &Component, func_idx: u32) -> Option<u32> {
    let mut func_types: Vec<Option<u32>> = Vec::new();
    for item in &comp.items {
        match *item {
            crate::component::ComponentItem::Import(i) => {
                if let ExternDesc::Func(ty) = comp.imports[i as usize].desc {
                    func_types.push(Some(ty));
                }
            }
            crate::component::ComponentItem::Alias(i) => {
                if comp.aliases[i as usize].sort == Sort::Func {
                    func_types.push(None);
                }
            }
            crate::component::ComponentItem::Canon(i) => {
                if let Canon::Lift { type_idx, .. } = comp.canons[i as usize] {
                    func_types.push(Some(type_idx));
                }
            }
            crate::component::ComponentItem::Export(i) => {
                let exp = &comp.exports[i as usize];
                if exp.sort == Sort::Func {
                    let ty = match exp.desc {
                        Some(ExternDesc::Func(t)) => Some(t),
                        _ => func_types.get(exp.idx as usize).copied().flatten(),
                    };
                    func_types.push(ty);
                }
            }
            _ => {}
        }
    }
    func_types.get(func_idx as usize).copied().flatten()
}

type InstanceFuncExports<'a> = Vec<(&'a str, Option<u32>)>;

fn instance_type_func_exports<'a>(
    type_space: &[Option<&'a ComponentType>],
    ty_idx: u32,
) -> Option<InstanceFuncExports<'a>> {
    if let Some(Some(ComponentType::Instance(decls))) = type_space.get(ty_idx as usize) {
        Some(
            decls
                .iter()
                .filter_map(|d| match d {
                    InstanceDecl::Export {
                        name,
                        desc: ExternDesc::Func(fn_ty_idx),
                    } => Some((name.as_str(), Some(*fn_ty_idx))),
                    _ => None,
                })
                .collect(),
        )
    } else {
        None
    }
}

fn exported_instance_members<'a>(
    comp: &'a Component,
    type_space: &[Option<&'a ComponentType>],
    inst_idx: u32,
) -> Option<InstanceFuncExports<'a>> {
    let mut inst_members: Vec<Option<InstanceFuncExports<'a>>> = Vec::new();
    for item in &comp.items {
        match *item {
            crate::component::ComponentItem::Import(i) => {
                if let ExternDesc::Instance(ty_idx) = comp.imports[i as usize].desc {
                    inst_members.push(instance_type_func_exports(type_space, ty_idx));
                }
            }
            crate::component::ComponentItem::Instance(i) => {
                let members = match &comp.instances[i as usize] {
                    ComponentInstance::FromExports(exps) => Some(
                        exps.iter()
                            .filter(|(_, s, _)| *s == Sort::Func)
                            .map(|(n, _, fidx)| (n.as_str(), exported_func_type_idx(comp, *fidx)))
                            .collect(),
                    ),
                    ComponentInstance::Instantiate { .. } => None,
                };
                inst_members.push(members);
            }
            crate::component::ComponentItem::Alias(i)
                if comp.aliases[i as usize].sort == Sort::Instance =>
            {
                inst_members.push(None);
            }
            crate::component::ComponentItem::Export(i)
                if comp.exports[i as usize].sort == Sort::Instance =>
            {
                let exp = &comp.exports[i as usize];
                let members = match exp.desc {
                    Some(ExternDesc::Instance(ty_idx)) => {
                        instance_type_func_exports(type_space, ty_idx)
                    }
                    _ => inst_members.get(exp.idx as usize).cloned().flatten(),
                };
                inst_members.push(members);
            }
            _ => {}
        }
    }
    inst_members.get(inst_idx as usize).cloned().flatten()
}

#[allow(clippy::too_many_arguments)]
fn check_export_sort(
    comp: &Component,
    type_space: &[Option<&ComponentType>],
    name: &str,
    sort: Sort,
    idx: u32,
    desc: Option<&ExternDesc>,
    expected: &WorldExtern,
    errors: &mut Vec<ConformanceError>,
) {
    match (expected, sort) {
        (WorldExtern::Interface { funcs, .. }, Sort::Instance) => {
            let exported_funcs = match desc {
                Some(ExternDesc::Instance(ty_idx)) => {
                    instance_type_func_exports(type_space, *ty_idx)
                }
                _ => exported_instance_members(comp, type_space, idx),
            };
            if let Some(exported_funcs) = exported_funcs {
                for (fn_name, expected_fn) in funcs {
                    match exported_funcs.iter().find(|(n, _)| *n == fn_name.as_str()) {
                        None => errors.push(ConformanceError::MissingInterfaceMember {
                            direction: "export",
                            interface: name.to_owned(),
                            member: fn_name.clone(),
                        }),
                        Some((_, Some(fn_ty_idx))) => {
                            if let Some(Some(ComponentType::Func(cft))) =
                                type_space.get(*fn_ty_idx as usize)
                            {
                                let full_name = format!("{name}#{fn_name}");
                                if cft.params.len() != expected_fn.params.len() {
                                    errors.push(ConformanceError::FuncArityMismatch {
                                        direction: "export",
                                        name: full_name.clone(),
                                        expected_params: expected_fn.params.len(),
                                        actual_params: cft.params.len(),
                                    });
                                }
                                if cft.is_async != expected_fn.is_async {
                                    errors.push(ConformanceError::FuncAsyncMismatch {
                                        direction: "export",
                                        name: full_name,
                                        expected_async: expected_fn.is_async,
                                        actual_async: cft.is_async,
                                    });
                                }
                            }
                        }
                        Some((_, None)) => {}
                    }
                }
            }
        }
        (WorldExtern::Func(f), Sort::Func) => {
            let ty_idx = match desc {
                Some(ExternDesc::Func(t)) => Some(*t),
                _ => exported_func_type_idx(comp, idx),
            };
            if let Some(ti) = ty_idx
                && let Some(Some(ComponentType::Func(cft))) = type_space.get(ti as usize)
            {
                if cft.params.len() != f.params.len() {
                    errors.push(ConformanceError::FuncArityMismatch {
                        direction: "export",
                        name: name.to_owned(),
                        expected_params: f.params.len(),
                        actual_params: cft.params.len(),
                    });
                }
                if cft.is_async != f.is_async {
                    errors.push(ConformanceError::FuncAsyncMismatch {
                        direction: "export",
                        name: name.to_owned(),
                        expected_async: f.is_async,
                        actual_async: cft.is_async,
                    });
                }
            }
        }
        (WorldExtern::Interface { .. }, other) => errors.push(ConformanceError::SortMismatch {
            direction: "export",
            name: name.to_owned(),
            expected: "interface",
            actual: sort_kind_name(other),
        }),
        (WorldExtern::Func(_), other) => errors.push(ConformanceError::SortMismatch {
            direction: "export",
            name: name.to_owned(),
            expected: "func",
            actual: sort_kind_name(other),
        }),
    }
}
