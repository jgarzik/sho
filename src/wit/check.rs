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

    // 1. Validate every component import is allowed by the world.
    for imp in &comp.imports {
        let Some(expected) = find_world_extern(&world.imports, &imp.name) else {
            errors.push(ConformanceError::UnexpectedImport {
                name: imp.name.clone(),
            });
            continue;
        };
        checked_imports += 1;
        check_import_desc(comp, &imp.name, &imp.desc, expected, &mut errors);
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
        // regardless of whether the component omits the version.
        if let Some(unv) = unversioned_name {
            let comp_has_ver = comp_name.contains('@');
            let wit_has_ver = wire_name.contains('@');
            if !wit_has_ver && !comp_has_ver && comp_name == unv {
                return true;
            }
            // Also accept unversioned component import matching a versioned WIT world
            // only if the base name matches and component did not specify a conflicting version.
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

fn check_import_desc(
    comp: &Component,
    name: &str,
    desc: &ExternDesc,
    expected: &WorldExtern,
    errors: &mut Vec<ConformanceError>,
) {
    match (expected, desc) {
        (WorldExtern::Interface { funcs, .. }, ExternDesc::Instance(ty_idx)) => {
            if let Some(ComponentType::Instance(decls)) = comp.types.get(*ty_idx as usize) {
                for decl in decls {
                    if let InstanceDecl::Export {
                        name: member,
                        desc: ExternDesc::Func(_),
                    } = decl
                        && !funcs.contains_key(member)
                        && !member.starts_with("[resource-")
                    {
                        errors.push(ConformanceError::MissingInterfaceMember {
                            direction: "import",
                            interface: name.to_owned(),
                            member: member.clone(),
                        });
                    }
                }
            }
        }
        (WorldExtern::Func(f), ExternDesc::Func(ty_idx)) => {
            if let Some(ComponentType::Func(cft)) = comp.types.get(*ty_idx as usize)
                && cft.params.len() != f.params.len()
            {
                errors.push(ConformanceError::FuncArityMismatch {
                    direction: "import",
                    name: name.to_owned(),
                    expected_params: f.params.len(),
                    actual_params: cft.params.len(),
                });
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
    let mut cur = 0u32;
    // Count component-func imports + aliases + lifts in index order.
    for item in &comp.items {
        match *item {
            crate::component::ComponentItem::Import(i) => {
                if let ExternDesc::Func(ty) = comp.imports[i as usize].desc {
                    if cur == func_idx {
                        return Some(ty);
                    }
                    cur += 1;
                }
            }
            crate::component::ComponentItem::Alias(i) => {
                if comp.aliases[i as usize].sort == Sort::Func {
                    if cur == func_idx {
                        return None;
                    }
                    cur += 1;
                }
            }
            crate::component::ComponentItem::Canon(i) => {
                if let Canon::Lift { type_idx, .. } = comp.canons[i as usize] {
                    if cur == func_idx {
                        return Some(type_idx);
                    }
                    cur += 1;
                }
            }
            _ => {}
        }
    }
    None
}

fn exported_instance_members(comp: &Component, inst_idx: u32) -> Option<Vec<&str>> {
    let mut cur = 0u32;
    for item in &comp.items {
        match *item {
            crate::component::ComponentItem::Import(i) => {
                if matches!(comp.imports[i as usize].desc, ExternDesc::Instance(_)) {
                    if cur == inst_idx {
                        return None;
                    }
                    cur += 1;
                }
            }
            crate::component::ComponentItem::Instance(i) => {
                if cur == inst_idx {
                    if let ComponentInstance::FromExports(exps) = &comp.instances[i as usize] {
                        return Some(exps.iter().map(|(n, _, _)| n.as_str()).collect());
                    }
                    return None;
                }
                cur += 1;
            }
            crate::component::ComponentItem::Alias(i)
                if comp.aliases[i as usize].sort == Sort::Instance =>
            {
                if cur == inst_idx {
                    return None;
                }
                cur += 1;
            }
            _ => {}
        }
    }
    None
}

fn check_export_sort(
    comp: &Component,
    name: &str,
    sort: Sort,
    idx: u32,
    desc: Option<&ExternDesc>,
    expected: &WorldExtern,
    errors: &mut Vec<ConformanceError>,
) {
    match (expected, sort) {
        (WorldExtern::Interface { funcs, .. }, Sort::Instance) => {
            if let Some(ExternDesc::Instance(ty_idx)) = desc
                && let Some(ComponentType::Instance(decls)) = comp.types.get(*ty_idx as usize)
            {
                let exported_names: Vec<&str> = decls
                    .iter()
                    .filter_map(|d| match d {
                        InstanceDecl::Export { name, .. } => Some(name.as_str()),
                        _ => None,
                    })
                    .collect();
                if !exported_names.is_empty() {
                    for fn_name in funcs.keys() {
                        if !exported_names.contains(&fn_name.as_str()) {
                            errors.push(ConformanceError::MissingInterfaceMember {
                                direction: "export",
                                interface: name.to_owned(),
                                member: fn_name.clone(),
                            });
                        }
                    }
                }
            } else if let Some(exported_names) = exported_instance_members(comp, idx) {
                for fn_name in funcs.keys() {
                    if !exported_names.contains(&fn_name.as_str()) {
                        errors.push(ConformanceError::MissingInterfaceMember {
                            direction: "export",
                            interface: name.to_owned(),
                            member: fn_name.clone(),
                        });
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
                && let Some(ComponentType::Func(cft)) = comp.types.get(ti as usize)
                && cft.params.len() != f.params.len()
            {
                errors.push(ConformanceError::FuncArityMismatch {
                    direction: "export",
                    name: name.to_owned(),
                    expected_params: f.params.len(),
                    actual_params: cft.params.len(),
                });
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
