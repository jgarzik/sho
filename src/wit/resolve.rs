//! Multi-file WIT package resolver, `use` / `include` expander, and type-reference validator.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use super::{
    Document, FuncDef, FuncResults, Interface, InterfaceItem, PackageName, TopItem, TypeDef,
    TypeDefKind, TypeRef, UsePath, WitError, WitLimits, World, WorldExternKind, WorldItem,
    parse_wit_str_with_limits,
};

/// Resolved WIT package set produced by [`Resolve::parse_str`] or [`Resolve::parse_path`].
#[derive(Clone, Debug)]
pub struct Resolve {
    pub packages: Vec<ResolvedPackage>,
    pub root_package: usize,
}

/// A resolved WIT package aggregating all `.wit` files sharing one `PackageName`.
#[derive(Clone, Debug)]
pub struct ResolvedPackage {
    pub name: Option<PackageName>,
    pub interfaces: BTreeMap<String, ResolvedInterface>,
    pub worlds: BTreeMap<String, ResolvedWorld>,
    /// Top-level `use pkg/item [as alias];` aliases visible in this package.
    pub top_uses: HashMap<String, (usize, String)>,
}

/// A resolved WIT interface with its local types, imported `use` symbols, and functions.
#[derive(Clone, Debug)]
pub struct ResolvedInterface {
    pub name: String,
    pub qualified_name: String,
    pub types: BTreeMap<String, TypeDef>,
    /// Symbols imported via `use` (local name -> `(pkg_idx, iface_name, orig_name)`).
    pub imported_types: HashMap<String, (usize, String, String)>,
    /// Freestanding functions plus resource constructors, methods, and statics.
    pub funcs: BTreeMap<String, FuncDef>,
}

/// External item imported or exported by a resolved [`ResolvedWorld`].
#[derive(Clone, Debug)]
pub enum WorldExtern {
    /// Interface reference (either a resolved package interface or an inline interface).
    Interface {
        /// Canonical component import/export name (e.g. `wasi:cli/stdout@0.2.0` or inline `name`).
        wire_name: String,
        /// Alternate unversioned name (e.g. `wasi:cli/stdout`) if versioned.
        unversioned_name: Option<String>,
        /// Target interface functions (for arity/member conformance validation).
        funcs: BTreeMap<String, FuncDef>,
    },
    /// Freestanding world function import/export.
    Func(FuncDef),
}

/// A fully resolved WIT world with all `include` directives expanded.
#[derive(Clone, Debug)]
pub struct ResolvedWorld {
    pub name: String,
    pub qualified_name: String,
    pub imports: BTreeMap<String, WorldExtern>,
    pub exports: BTreeMap<String, WorldExtern>,
}

impl Resolve {
    /// Parse and resolve a single WIT document from text using default [`WitLimits`].
    pub fn parse_str(src: &str) -> Result<Self, WitError> {
        Self::parse_str_with_limits(src, WitLimits::default())
    }

    /// Parse and resolve a single WIT document from text enforcing `limits`.
    pub fn parse_str_with_limits(src: &str, limits: WitLimits) -> Result<Self, WitError> {
        let doc = parse_wit_str_with_limits(src, limits)?;
        Self::from_documents(vec![doc], limits)
    }

    /// Parse and resolve a single `.wit` file or a WIT package directory (including `deps/`).
    pub fn parse_path(path: &Path) -> Result<Self, WitError> {
        Self::parse_path_with_limits(path, WitLimits::default())
    }

    /// Parse and resolve a WIT file or package directory enforcing `limits`.
    pub fn parse_path_with_limits(path: &Path, limits: WitLimits) -> Result<Self, WitError> {
        let meta = fs::metadata(path).map_err(|e| {
            WitError::Io(format!(
                "failed to access WIT path `{}`: {e}",
                path.display()
            ))
        })?;
        if meta.is_file() {
            let src = read_wit_file_bounded(path, limits)?;
            return Self::parse_str_with_limits(&src, limits);
        }
        if !meta.is_dir() {
            return Err(WitError::Io(format!(
                "WIT path `{}` is neither a file nor a directory",
                path.display()
            )));
        }

        let mut files_loaded = 0usize;

        // 1. Load all `*.wit` files directly in `path` (root package).
        let mut docs = load_wit_package_dir(path, limits, &mut files_loaded, true)?;

        // 2. Load optional `deps/` subdirectories (and `deps/*.wit`).
        let deps_dir = path.join("deps");
        if deps_dir.is_dir() {
            let mut dep_entries: Vec<PathBuf> = fs::read_dir(&deps_dir)
                .map_err(|e| WitError::Io(format!("failed to read `{}`: {e}", deps_dir.display())))?
                .filter_map(|e| e.ok().map(|de| de.path()))
                .collect();
            dep_entries.sort();
            for entry in dep_entries {
                if entry.is_dir() {
                    docs.extend(load_wit_package_dir(
                        &entry,
                        limits,
                        &mut files_loaded,
                        false,
                    )?);
                } else if entry.is_file() && entry.extension().is_some_and(|e| e == "wit") {
                    files_loaded += 1;
                    if files_loaded > limits.max_files {
                        return Err(WitError::LimitExceeded("max_files"));
                    }
                    let src = read_wit_file_bounded(&entry, limits)?;
                    docs.push(parse_wit_str_with_limits(&src, limits)?);
                }
            }
        }

        Self::from_documents(docs, limits)
    }

    /// Resolve a list of parsed [`Document`]s; the first document's package is the root.
    pub fn from_documents(docs: Vec<Document>, limits: WitLimits) -> Result<Self, WitError> {
        if docs.is_empty() {
            return Err(WitError::Resolve("empty WIT document set".to_owned()));
        }

        // Flatten nested `package ns:name { ... }` blocks into per-package buckets.
        struct RawPkg {
            name: Option<PackageName>,
            interfaces: Vec<Interface>,
            worlds: Vec<World>,
            top_uses: Vec<super::TopLevelUse>,
        }
        let mut raw_pkgs: Vec<RawPkg> = Vec::new();
        let mut pkg_index: HashMap<Option<PackageName>, usize> = HashMap::new();

        fn flatten_doc(
            doc: Document,
            raw_pkgs: &mut Vec<RawPkg>,
            pkg_index: &mut HashMap<Option<PackageName>, usize>,
        ) -> usize {
            let idx = *pkg_index.entry(doc.package.clone()).or_insert_with(|| {
                let i = raw_pkgs.len();
                raw_pkgs.push(RawPkg {
                    name: doc.package.clone(),
                    interfaces: Vec::new(),
                    worlds: Vec::new(),
                    top_uses: Vec::new(),
                });
                i
            });
            for item in doc.items {
                match item {
                    TopItem::Interface(i) => raw_pkgs[idx].interfaces.push(i),
                    TopItem::World(w) => raw_pkgs[idx].worlds.push(w),
                    TopItem::Use(u) => raw_pkgs[idx].top_uses.push(u),
                    TopItem::NestedPackage(nested) => {
                        flatten_doc(nested, raw_pkgs, pkg_index);
                    }
                }
            }
            idx
        }

        let mut root_package = 0usize;
        for (i, doc) in docs.into_iter().enumerate() {
            let idx = flatten_doc(doc, &mut raw_pkgs, &mut pkg_index);
            if i == 0 {
                root_package = idx;
            }
        }

        // Phase 1: Register all packages, interfaces, and raw worlds, checking duplicate names.
        let mut packages: Vec<ResolvedPackage> = Vec::with_capacity(raw_pkgs.len());
        let mut raw_worlds_by_pkg: Vec<Vec<World>> = Vec::with_capacity(raw_pkgs.len());
        let mut raw_ifaces_by_pkg: Vec<Vec<Interface>> = Vec::with_capacity(raw_pkgs.len());
        let mut raw_top_uses_by_pkg: Vec<Vec<super::TopLevelUse>> =
            Vec::with_capacity(raw_pkgs.len());

        for rp in raw_pkgs {
            let mut interfaces = BTreeMap::new();
            for iface in &rp.interfaces {
                if interfaces.contains_key(&iface.name) {
                    return Err(WitError::Resolve(format!(
                        "duplicate interface `{}`",
                        iface.name
                    )));
                }
                let qualified_name = match &rp.name {
                    Some(pkg) => pkg.qualified_item(&iface.name),
                    None => iface.name.clone(),
                };
                let mut types = BTreeMap::new();
                let mut funcs = BTreeMap::new();
                for item in &iface.items {
                    match item {
                        InterfaceItem::Use(_) => {}
                        InterfaceItem::Type(td) => {
                            if types.contains_key(&td.name) {
                                return Err(WitError::Resolve(format!(
                                    "duplicate type `{}` in interface `{}`",
                                    td.name, iface.name
                                )));
                            }
                            if let TypeDefKind::Resource(r) = &td.kind {
                                for m in &r.methods {
                                    if funcs.contains_key(&m.name) {
                                        return Err(WitError::Resolve(format!(
                                            "duplicate resource method `{}` in interface `{}`",
                                            m.name, iface.name
                                        )));
                                    }
                                    funcs.insert(m.name.clone(), m.clone());
                                }
                            }
                            types.insert(td.name.clone(), td.clone());
                        }
                        InterfaceItem::Func(f) => {
                            if funcs.contains_key(&f.name) {
                                return Err(WitError::Resolve(format!(
                                    "duplicate function `{}` in interface `{}`",
                                    f.name, iface.name
                                )));
                            }
                            funcs.insert(f.name.clone(), f.clone());
                        }
                    }
                }
                interfaces.insert(
                    iface.name.clone(),
                    ResolvedInterface {
                        name: iface.name.clone(),
                        qualified_name,
                        types,
                        imported_types: HashMap::new(),
                        funcs,
                    },
                );
            }

            let mut worlds = BTreeMap::new();
            for w in &rp.worlds {
                if worlds.contains_key(&w.name) {
                    return Err(WitError::Resolve(format!("duplicate world `{}`", w.name)));
                }
                let qualified_name = match &rp.name {
                    Some(pkg) => pkg.qualified_item(&w.name),
                    None => w.name.clone(),
                };
                worlds.insert(
                    w.name.clone(),
                    ResolvedWorld {
                        name: w.name.clone(),
                        qualified_name,
                        imports: BTreeMap::new(),
                        exports: BTreeMap::new(),
                    },
                );
            }

            packages.push(ResolvedPackage {
                name: rp.name,
                interfaces,
                worlds,
                top_uses: HashMap::new(),
            });
            raw_ifaces_by_pkg.push(rp.interfaces);
            raw_worlds_by_pkg.push(rp.worlds);
            raw_top_uses_by_pkg.push(rp.top_uses);
        }

        // Phase 1b: Resolve top-level `use pkg/item [as alias];` directives.
        for (pkg_idx, top_uses) in raw_top_uses_by_pkg.iter().enumerate() {
            let mut resolved_top = HashMap::new();
            for u in top_uses {
                let (tpkg, tname) = resolve_interface_ref(&packages, pkg_idx, &u.path)
                    .or_else(|_| resolve_world_ref(&packages, pkg_idx, &u.path))?;
                let alias = u.as_name.clone().unwrap_or_else(|| tname.clone());
                resolved_top.insert(alias, (tpkg, tname));
            }
            packages[pkg_idx].top_uses = resolved_top;
        }

        // Phase 2: Resolve `use` statements inside every interface and validate type references.
        for pkg_idx in 0..packages.len() {
            let ifaces = raw_ifaces_by_pkg[pkg_idx].clone();
            for iface in &ifaces {
                let mut imported = HashMap::new();
                for item in &iface.items {
                    if let InterfaceItem::Use(u) = item {
                        let (target_pkg, target_iface) =
                            resolve_interface_ref(&packages, pkg_idx, &u.path)?;
                        if target_pkg == pkg_idx && target_iface == iface.name {
                            return Err(WitError::Resolve(format!(
                                "interface `{}` cannot `use` itself",
                                iface.name
                            )));
                        }
                        for (orig, alias) in &u.names {
                            let local = alias.as_ref().unwrap_or(orig);
                            let exists = packages[target_pkg]
                                .interfaces
                                .get(&target_iface)
                                .is_some_and(|ti| {
                                    ti.types.contains_key(orig)
                                        || ti.imported_types.contains_key(orig)
                                        || raw_ifaces_by_pkg[target_pkg].iter().any(|ri| {
                                            ri.name == target_iface && has_use_name(ri, orig)
                                        })
                                });
                            if !exists {
                                return Err(WitError::Resolve(format!(
                                    "unresolved symbol `{orig}` in interface `{target_iface}`"
                                )));
                            }
                            if packages[pkg_idx].interfaces[&iface.name]
                                .types
                                .contains_key(local)
                                || imported.contains_key(local)
                            {
                                return Err(WitError::Resolve(format!(
                                    "duplicate type `{local}` imported into interface `{}`",
                                    iface.name
                                )));
                            }
                            imported.insert(
                                local.clone(),
                                (target_pkg, target_iface.clone(), orig.clone()),
                            );
                        }
                    }
                }
                packages[pkg_idx]
                    .interfaces
                    .get_mut(&iface.name)
                    .unwrap()
                    .imported_types = imported;
            }
        }

        // Check for cyclic `use` chains across interfaces.
        for pkg_idx in 0..packages.len() {
            let iface_names: Vec<String> = packages[pkg_idx].interfaces.keys().cloned().collect();
            for iface_name in iface_names {
                let imported: Vec<(String, (usize, String, String))> = packages[pkg_idx].interfaces
                    [&iface_name]
                    .imported_types
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for (local, target) in imported {
                    let mut seen = HashSet::new();
                    seen.insert((pkg_idx, iface_name.clone(), local));
                    let mut cur = target;
                    loop {
                        if !seen.insert(cur.clone()) {
                            return Err(WitError::Resolve(format!(
                                "cyclic `use` import involving `{}.{}`",
                                cur.1, cur.2
                            )));
                        }
                        if let Some(next) = packages[cur.0]
                            .interfaces
                            .get(&cur.1)
                            .and_then(|ti| ti.imported_types.get(&cur.2))
                        {
                            cur = next.clone();
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        // Validate every named type reference inside every interface.
        for pkg_idx in 0..packages.len() {
            let iface_names: Vec<String> = packages[pkg_idx].interfaces.keys().cloned().collect();
            for iface_name in iface_names {
                let iface = &packages[pkg_idx].interfaces[&iface_name];
                for td in iface.types.values() {
                    validate_typedef_refs(td, &packages, pkg_idx, &iface_name)?;
                }
                for f in iface.funcs.values() {
                    validate_func_refs(f, &packages, pkg_idx, &iface_name)?;
                }
            }
        }

        // Phase 3: Resolve worlds (including `include` expansion with cycle detection).
        let mut resolved_worlds: HashMap<(usize, String), ResolvedWorld> = HashMap::new();
        for pkg_idx in 0..packages.len() {
            for w in &raw_worlds_by_pkg[pkg_idx] {
                let mut visiting = HashSet::new();
                resolve_world_rec(
                    pkg_idx,
                    &w.name,
                    &raw_worlds_by_pkg,
                    &packages,
                    &mut resolved_worlds,
                    &mut visiting,
                    limits.max_nesting_depth,
                )?;
            }
        }
        for ((pkg_idx, wname), rw) in resolved_worlds {
            packages[pkg_idx].worlds.insert(wname, rw);
        }

        Ok(Self {
            packages,
            root_package,
        })
    }

    /// Look up a world in the root package by name, or select the sole world if `name` is `None`.
    pub fn select_world(&self, name: Option<&str>) -> Result<&ResolvedWorld, WitError> {
        let root = self
            .packages
            .get(self.root_package)
            .ok_or_else(|| WitError::Resolve("missing root WIT package".to_owned()))?;
        if let Some(want) = name {
            if let Some(w) = root.worlds.get(want) {
                return Ok(w);
            }
            // Also search all loaded packages for exact `name` or `qualified_name`.
            for pkg in &self.packages {
                for w in pkg.worlds.values() {
                    if w.name == want || w.qualified_name == want {
                        return Ok(w);
                    }
                }
            }
            return Err(WitError::Resolve(format!(
                "world `{want}` not found in resolved WIT packages"
            )));
        }
        match root.worlds.len() {
            0 => Err(WitError::Resolve(
                "no `world` declarations found in root WIT package".to_owned(),
            )),
            1 => Ok(root.worlds.values().next().unwrap()),
            n => {
                let names: Vec<&str> = root.worlds.keys().map(String::as_str).collect();
                Err(WitError::Resolve(format!(
                    "ambiguous WIT world ({n} worlds available: {}); specify one explicitly with `--wit-world`",
                    names.join(", ")
                )))
            }
        }
    }
}

fn load_wit_package_dir(
    dir: &Path,
    limits: WitLimits,
    files_loaded: &mut usize,
    require_non_empty: bool,
) -> Result<Vec<Document>, WitError> {
    let files = collect_wit_files_in_dir(dir)?;
    if require_non_empty && files.is_empty() {
        return Err(WitError::Resolve(format!(
            "no `.wit` files found in `{}`",
            dir.display()
        )));
    }
    let mut dir_pkg: Option<PackageName> = None;
    let mut docs = Vec::with_capacity(files.len());
    for f in &files {
        *files_loaded += 1;
        if *files_loaded > limits.max_files {
            return Err(WitError::LimitExceeded("max_files"));
        }
        let src = read_wit_file_bounded(f, limits)?;
        let doc = parse_wit_str_with_limits(&src, limits)?;
        if let Some(pkg) = &doc.package {
            if let Some(existing) = &dir_pkg {
                if existing != pkg {
                    return Err(WitError::Resolve(format!(
                        "conflicting package declarations in `{}`: `{existing}` vs `{pkg}`",
                        dir.display()
                    )));
                }
            } else {
                dir_pkg = Some(pkg.clone());
            }
        }
        docs.push(doc);
    }
    if let Some(pkg) = dir_pkg {
        for doc in &mut docs {
            if doc.package.is_none() {
                doc.package = Some(pkg.clone());
            }
        }
    }
    Ok(docs)
}

fn read_wit_file_bounded(path: &Path, limits: WitLimits) -> Result<String, WitError> {
    let file = fs::File::open(path)
        .map_err(|e| WitError::Io(format!("failed to open `{}`: {e}", path.display())))?;
    let mut bytes = Vec::new();
    let max_read = (limits.max_bytes as u64).saturating_add(1);
    file.take(max_read)
        .read_to_end(&mut bytes)
        .map_err(|e| WitError::Io(format!("failed to read `{}`: {e}", path.display())))?;
    if bytes.len() > limits.max_bytes {
        return Err(WitError::LimitExceeded("max_bytes"));
    }
    String::from_utf8(bytes).map_err(|e| {
        WitError::Io(format!(
            "failed to decode UTF-8 in `{}`: {e}",
            path.display()
        ))
    })
}

fn collect_wit_files_in_dir(dir: &Path) -> Result<Vec<PathBuf>, WitError> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| WitError::Io(format!("failed to read directory `{}`: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "wit"))
        .collect();
    files.sort();
    Ok(files)
}

fn has_use_name(iface: &Interface, name: &str) -> bool {
    iface.items.iter().any(|it| match it {
        InterfaceItem::Use(u) => u
            .names
            .iter()
            .any(|(orig, alias)| alias.as_deref().unwrap_or(orig.as_str()) == name),
        _ => false,
    })
}

fn find_package(packages: &[ResolvedPackage], target: &PackageName) -> Result<usize, WitError> {
    // 1. Exact match (including version).
    if let Some(idx) = packages
        .iter()
        .position(|p| p.name.as_ref() == Some(target))
    {
        return Ok(idx);
    }
    // 2. If target omits version, match unique package with matching `namespace:name`.
    if target.version.is_none() {
        let base = target.base_name();
        let matches: Vec<usize> = packages
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                p.name
                    .as_ref()
                    .filter(|pn| pn.base_name() == base)
                    .map(|_| i)
            })
            .collect();
        if matches.len() == 1 {
            return Ok(matches[0]);
        }
    }
    Err(WitError::Resolve(format!(
        "unresolved WIT package `{target}`"
    )))
}

fn resolve_interface_ref(
    packages: &[ResolvedPackage],
    cur_pkg: usize,
    path: &UsePath,
) -> Result<(usize, String), WitError> {
    match path {
        UsePath::Local(name) => {
            if packages[cur_pkg].interfaces.contains_key(name) {
                Ok((cur_pkg, name.clone()))
            } else if let Some((tpkg, tname)) = packages[cur_pkg].top_uses.get(name)
                && packages[*tpkg].interfaces.contains_key(tname)
            {
                Ok((*tpkg, tname.clone()))
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved local interface `{name}`"
                )))
            }
        }
        UsePath::Package { pkg, item } => {
            let pidx = find_package(packages, pkg)?;
            if packages[pidx].interfaces.contains_key(item) {
                Ok((pidx, item.clone()))
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved interface `{item}` in package `{pkg}`"
                )))
            }
        }
    }
}

fn resolve_world_ref(
    packages: &[ResolvedPackage],
    cur_pkg: usize,
    path: &UsePath,
) -> Result<(usize, String), WitError> {
    match path {
        UsePath::Local(name) => {
            if packages[cur_pkg].worlds.contains_key(name) {
                Ok((cur_pkg, name.clone()))
            } else if let Some((tpkg, tname)) = packages[cur_pkg].top_uses.get(name)
                && packages[*tpkg].worlds.contains_key(tname)
            {
                Ok((*tpkg, tname.clone()))
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved local world `{name}`"
                )))
            }
        }
        UsePath::Package { pkg, item } => {
            let pidx = find_package(packages, pkg)?;
            if packages[pidx].worlds.contains_key(item) {
                Ok((pidx, item.clone()))
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved world `{item}` in package `{pkg}`"
                )))
            }
        }
    }
}

fn is_resource_type(
    packages: &[ResolvedPackage],
    mut pkg_idx: usize,
    mut iface_name: String,
    mut ty_name: String,
) -> bool {
    let mut hops = 0usize;
    while hops < 32 {
        hops += 1;
        let Some(iface) = packages[pkg_idx].interfaces.get(&iface_name) else {
            return false;
        };
        if let Some(td) = iface.types.get(&ty_name) {
            return match &td.kind {
                TypeDefKind::Resource(_) => true,
                TypeDefKind::Alias(TypeRef::Named(next)) => {
                    ty_name = next.clone();
                    continue;
                }
                _ => false,
            };
        }
        if let Some((np, ni, nt)) = iface.imported_types.get(&ty_name) {
            pkg_idx = *np;
            iface_name = ni.clone();
            ty_name = nt.clone();
            continue;
        }
        return false;
    }
    false
}

fn validate_type_ref(
    tr: &TypeRef,
    packages: &[ResolvedPackage],
    pkg_idx: usize,
    iface_name: &str,
) -> Result<(), WitError> {
    let iface = &packages[pkg_idx].interfaces[iface_name];
    match tr {
        TypeRef::Primitive(_) => Ok(()),
        TypeRef::Named(name) => {
            if iface.types.contains_key(name) || iface.imported_types.contains_key(name) {
                Ok(())
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved type `{name}` in interface `{iface_name}`"
                )))
            }
        }
        TypeRef::Own(name) | TypeRef::Borrow(name) => {
            if !iface.types.contains_key(name) && !iface.imported_types.contains_key(name) {
                return Err(WitError::Resolve(format!(
                    "unresolved resource `{name}` in interface `{iface_name}`"
                )));
            }
            if !is_resource_type(packages, pkg_idx, iface_name.to_owned(), name.clone()) {
                return Err(WitError::Resolve(format!(
                    "`{name}` in `own`/`borrow` is not a resource in interface `{iface_name}`"
                )));
            }
            Ok(())
        }
        TypeRef::List(inner) | TypeRef::FixedList(inner, _) | TypeRef::Option(inner) => {
            validate_type_ref(inner, packages, pkg_idx, iface_name)
        }
        TypeRef::Result { ok, err } => {
            if let Some(t) = ok {
                validate_type_ref(t, packages, pkg_idx, iface_name)?;
            }
            if let Some(t) = err {
                validate_type_ref(t, packages, pkg_idx, iface_name)?;
            }
            Ok(())
        }
        TypeRef::Tuple(elems) => {
            for e in elems {
                validate_type_ref(e, packages, pkg_idx, iface_name)?;
            }
            Ok(())
        }
        TypeRef::Future(inner) | TypeRef::Stream(inner) => {
            if let Some(t) = inner {
                validate_type_ref(t, packages, pkg_idx, iface_name)?;
            }
            Ok(())
        }
    }
}

fn validate_typedef_refs(
    td: &TypeDef,
    packages: &[ResolvedPackage],
    pkg_idx: usize,
    iface_name: &str,
) -> Result<(), WitError> {
    match &td.kind {
        TypeDefKind::Alias(t) => validate_type_ref(t, packages, pkg_idx, iface_name),
        TypeDefKind::Record(fields) => {
            for (_, ty) in fields {
                validate_type_ref(ty, packages, pkg_idx, iface_name)?;
            }
            Ok(())
        }
        TypeDefKind::Variant(cases) => {
            for (_, payload) in cases {
                if let Some(ty) = payload {
                    validate_type_ref(ty, packages, pkg_idx, iface_name)?;
                }
            }
            Ok(())
        }
        TypeDefKind::Enum(_) | TypeDefKind::Flags(_) | TypeDefKind::Resource(_) => Ok(()),
    }
}

fn validate_func_refs(
    f: &FuncDef,
    packages: &[ResolvedPackage],
    pkg_idx: usize,
    iface_name: &str,
) -> Result<(), WitError> {
    for (_, ty) in &f.params {
        validate_type_ref(ty, packages, pkg_idx, iface_name)?;
    }
    match &f.results {
        FuncResults::None => Ok(()),
        FuncResults::Anon(ty) => validate_type_ref(ty, packages, pkg_idx, iface_name),
        FuncResults::Named(list) => {
            for (_, ty) in list {
                validate_type_ref(ty, packages, pkg_idx, iface_name)?;
            }
            Ok(())
        }
    }
}

fn build_world_extern(
    kind: &WorldExternKind,
    packages: &[ResolvedPackage],
    pkg_idx: usize,
) -> Result<(String, WorldExtern), WitError> {
    match kind {
        WorldExternKind::InterfacePath(path) => {
            let (tpkg, tiface) = resolve_interface_ref(packages, pkg_idx, path)?;
            let ri = &packages[tpkg].interfaces[&tiface];
            let unversioned_name = packages[tpkg]
                .name
                .as_ref()
                .map(|p| format!("{}:{}/{tiface}", p.namespace, p.name));
            Ok((
                ri.qualified_name.clone(),
                WorldExtern::Interface {
                    wire_name: ri.qualified_name.clone(),
                    unversioned_name,
                    funcs: ri.funcs.clone(),
                },
            ))
        }
        WorldExternKind::InlineInterface { name, items } => {
            let mut inline_types: HashMap<String, bool> = HashMap::new();
            let mut local_defs: HashMap<String, &TypeDef> = HashMap::new();
            let mut funcs = BTreeMap::new();

            for item in items {
                match item {
                    InterfaceItem::Use(u) => {
                        let (tpkg, tiface) = resolve_interface_ref(packages, pkg_idx, &u.path)?;
                        let ti = &packages[tpkg].interfaces[&tiface];
                        for (orig, alias) in &u.names {
                            if !ti.types.contains_key(orig) && !ti.imported_types.contains_key(orig)
                            {
                                return Err(WitError::Resolve(format!(
                                    "unresolved symbol `{orig}` in inline interface `{name}`"
                                )));
                            }
                            let local_name = alias.as_ref().unwrap_or(orig).clone();
                            let is_res =
                                is_resource_type(packages, tpkg, tiface.clone(), orig.clone());
                            if inline_types.insert(local_name.clone(), is_res).is_some() {
                                return Err(WitError::Resolve(format!(
                                    "duplicate type `{local_name}` in inline interface `{name}`"
                                )));
                            }
                        }
                    }
                    InterfaceItem::Type(td) => {
                        if inline_types
                            .insert(td.name.clone(), matches!(td.kind, TypeDefKind::Resource(_)))
                            .is_some()
                        {
                            return Err(WitError::Resolve(format!(
                                "duplicate type `{}` in inline interface `{name}`",
                                td.name
                            )));
                        }
                        local_defs.insert(td.name.clone(), td);
                    }
                    InterfaceItem::Func(_) => {}
                }
            }
            resolve_local_resource_aliases(&mut inline_types, &local_defs);

            for item in items {
                match item {
                    InterfaceItem::Func(f) => {
                        validate_func_type_refs(
                            f,
                            &inline_types,
                            &format!("inline interface `{name}`"),
                        )?;
                        if funcs.insert(f.name.clone(), f.clone()).is_some() {
                            return Err(WitError::Resolve(format!(
                                "duplicate function `{}` in inline interface `{name}`",
                                f.name
                            )));
                        }
                    }
                    InterfaceItem::Type(td) => {
                        validate_scope_typedef_refs(
                            td,
                            &inline_types,
                            &format!("inline interface `{name}`"),
                        )?;
                        if let TypeDefKind::Resource(r) = &td.kind {
                            for m in &r.methods {
                                if funcs.insert(m.name.clone(), m.clone()).is_some() {
                                    return Err(WitError::Resolve(format!(
                                        "duplicate method `{}` in inline interface `{name}`",
                                        m.name
                                    )));
                                }
                            }
                        }
                    }
                    InterfaceItem::Use(_) => {}
                }
            }
            Ok((
                name.clone(),
                WorldExtern::Interface {
                    wire_name: name.clone(),
                    unversioned_name: None,
                    funcs,
                },
            ))
        }
        WorldExternKind::Func(f) => Ok((f.name.clone(), WorldExtern::Func(f.clone()))),
    }
}

fn resolve_local_resource_aliases(
    types: &mut HashMap<String, bool>,
    local_defs: &HashMap<String, &TypeDef>,
) {
    let names: Vec<String> = local_defs.keys().cloned().collect();
    for name in names {
        let mut cur = name.as_str();
        let mut is_res = false;
        for _ in 0..64 {
            if let Some(td) = local_defs.get(cur) {
                match &td.kind {
                    TypeDefKind::Resource(_) => {
                        is_res = true;
                        break;
                    }
                    TypeDefKind::Alias(TypeRef::Named(target)) => {
                        cur = target.as_str();
                    }
                    _ => break,
                }
            } else {
                is_res = types.get(cur).copied().unwrap_or(false);
                break;
            }
        }
        types.insert(name, is_res);
    }
}

fn validate_scope_type_ref(
    tr: &TypeRef,
    types: &HashMap<String, bool>,
    scope_desc: &str,
) -> Result<(), WitError> {
    match tr {
        TypeRef::Primitive(_) => Ok(()),
        TypeRef::Named(n) => {
            if types.contains_key(n) {
                Ok(())
            } else {
                Err(WitError::Resolve(format!(
                    "unresolved type `{n}` in {scope_desc}"
                )))
            }
        }
        TypeRef::Own(n) | TypeRef::Borrow(n) => match types.get(n) {
            Some(true) => Ok(()),
            Some(false) => Err(WitError::Resolve(format!(
                "`{n}` in `own`/`borrow` is not a resource in {scope_desc}"
            ))),
            None => Err(WitError::Resolve(format!(
                "unresolved resource `{n}` in {scope_desc}"
            ))),
        },
        TypeRef::List(t) | TypeRef::FixedList(t, _) | TypeRef::Option(t) => {
            validate_scope_type_ref(t, types, scope_desc)
        }
        TypeRef::Result { ok, err } => {
            if let Some(t) = ok {
                validate_scope_type_ref(t, types, scope_desc)?;
            }
            if let Some(t) = err {
                validate_scope_type_ref(t, types, scope_desc)?;
            }
            Ok(())
        }
        TypeRef::Tuple(es) => {
            for e in es {
                validate_scope_type_ref(e, types, scope_desc)?;
            }
            Ok(())
        }
        TypeRef::Future(t) | TypeRef::Stream(t) => {
            if let Some(t) = t {
                validate_scope_type_ref(t, types, scope_desc)?;
            }
            Ok(())
        }
    }
}

fn validate_func_type_refs(
    f: &FuncDef,
    types: &HashMap<String, bool>,
    scope_desc: &str,
) -> Result<(), WitError> {
    for (_, t) in &f.params {
        validate_scope_type_ref(t, types, scope_desc)?;
    }
    match &f.results {
        FuncResults::None => Ok(()),
        FuncResults::Anon(t) => validate_scope_type_ref(t, types, scope_desc),
        FuncResults::Named(l) => {
            for (_, t) in l {
                validate_scope_type_ref(t, types, scope_desc)?;
            }
            Ok(())
        }
    }
}

fn validate_scope_typedef_refs(
    td: &TypeDef,
    types: &HashMap<String, bool>,
    scope_desc: &str,
) -> Result<(), WitError> {
    match &td.kind {
        TypeDefKind::Alias(t) => validate_scope_type_ref(t, types, scope_desc),
        TypeDefKind::Record(fs) => {
            for (_, t) in fs {
                validate_scope_type_ref(t, types, scope_desc)?;
            }
            Ok(())
        }
        TypeDefKind::Variant(cs) => {
            for (_, t) in cs {
                if let Some(ty) = t {
                    validate_scope_type_ref(ty, types, scope_desc)?;
                }
            }
            Ok(())
        }
        TypeDefKind::Resource(r) => {
            for m in &r.methods {
                validate_func_type_refs(m, types, scope_desc)?;
            }
            Ok(())
        }
        TypeDefKind::Enum(_) | TypeDefKind::Flags(_) => Ok(()),
    }
}

fn resolve_world_rec(
    pkg_idx: usize,
    world_name: &str,
    raw_worlds_by_pkg: &[Vec<World>],
    packages: &[ResolvedPackage],
    resolved: &mut HashMap<(usize, String), ResolvedWorld>,
    visiting: &mut HashSet<(usize, String)>,
    max_depth: usize,
) -> Result<ResolvedWorld, WitError> {
    let key = (pkg_idx, world_name.to_owned());
    if let Some(existing) = resolved.get(&key) {
        return Ok(existing.clone());
    }
    if visiting.len() >= max_depth {
        return Err(WitError::LimitExceeded("world include depth"));
    }
    if !visiting.insert(key.clone()) {
        return Err(WitError::Resolve(format!(
            "cyclic world `include` involving `{world_name}`"
        )));
    }

    let raw = raw_worlds_by_pkg[pkg_idx]
        .iter()
        .find(|w| w.name == world_name)
        .ok_or_else(|| WitError::Resolve(format!("world `{world_name}` not found")))?;

    let qualified_name = match &packages[pkg_idx].name {
        Some(pkg) => pkg.qualified_item(world_name),
        None => world_name.to_owned(),
    };
    let mut imports = BTreeMap::new();
    let mut exports = BTreeMap::new();

    // Collect world-local types and `use`-imported types for world-level validation.
    let mut world_types: HashMap<String, bool> = HashMap::new();
    let mut world_local_defs: HashMap<String, &TypeDef> = HashMap::new();
    for item in &raw.items {
        match item {
            WorldItem::Type(td) => {
                world_types.insert(td.name.clone(), matches!(td.kind, TypeDefKind::Resource(_)));
                world_local_defs.insert(td.name.clone(), td);
            }
            WorldItem::Use(u) => {
                let (tpkg, tiface) = resolve_interface_ref(packages, pkg_idx, &u.path)?;
                let ti = &packages[tpkg].interfaces[&tiface];
                for (orig, alias) in &u.names {
                    if !ti.types.contains_key(orig) && !ti.imported_types.contains_key(orig) {
                        return Err(WitError::Resolve(format!(
                            "unresolved symbol `{orig}` in world `{world_name}`"
                        )));
                    }
                    let is_res = is_resource_type(packages, tpkg, tiface.clone(), orig.clone());
                    world_types.insert(alias.as_ref().unwrap_or(orig).clone(), is_res);
                }
            }
            _ => {}
        }
    }
    resolve_local_resource_aliases(&mut world_types, &world_local_defs);

    let world_scope = format!("world `{world_name}`");
    for item in &raw.items {
        match item {
            WorldItem::Use(_) => {}
            WorldItem::Type(td) => validate_scope_typedef_refs(td, &world_types, &world_scope)?,
            WorldItem::Import { kind, .. } => {
                if let WorldExternKind::Func(f) = kind {
                    validate_func_type_refs(f, &world_types, &world_scope)?;
                }
                let (name, ext) = build_world_extern(kind, packages, pkg_idx)?;
                imports.insert(name, ext);
            }
            WorldItem::Export { kind, .. } => {
                if let WorldExternKind::Func(f) = kind {
                    validate_func_type_refs(f, &world_types, &world_scope)?;
                }
                let (name, ext) = build_world_extern(kind, packages, pkg_idx)?;
                exports.insert(name, ext);
            }
            WorldItem::Include { from, renames, .. } => {
                let (tpkg, tworld) = resolve_world_ref(packages, pkg_idx, from)?;
                let included = resolve_world_rec(
                    tpkg,
                    &tworld,
                    raw_worlds_by_pkg,
                    packages,
                    resolved,
                    visiting,
                    max_depth,
                )?;
                let rename_map: HashMap<&str, &str> = renames
                    .iter()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .collect();
                for (k, mut v) in included.imports {
                    let renamed = rename_map.get(k.as_str()).copied();
                    let final_name = renamed.map(str::to_owned).unwrap_or(k);
                    match &mut v {
                        WorldExtern::Interface {
                            wire_name,
                            unversioned_name,
                            ..
                        } => {
                            *wire_name = final_name.clone();
                            if renamed.is_some() {
                                *unversioned_name = None;
                            }
                        }
                        WorldExtern::Func(f) => {
                            if renamed.is_some() {
                                f.name = final_name.clone();
                            }
                        }
                    }
                    imports.insert(final_name, v);
                }
                for (k, mut v) in included.exports {
                    let renamed = rename_map.get(k.as_str()).copied();
                    let final_name = renamed.map(str::to_owned).unwrap_or(k);
                    match &mut v {
                        WorldExtern::Interface {
                            wire_name,
                            unversioned_name,
                            ..
                        } => {
                            *wire_name = final_name.clone();
                            if renamed.is_some() {
                                *unversioned_name = None;
                            }
                        }
                        WorldExtern::Func(f) => {
                            if renamed.is_some() {
                                f.name = final_name.clone();
                            }
                        }
                    }
                    exports.insert(final_name, v);
                }
            }
        }
    }

    visiting.remove(&key);
    let rw = ResolvedWorld {
        name: world_name.to_owned(),
        qualified_name,
        imports,
        exports,
    };
    resolved.insert(key, rw.clone());
    Ok(rw)
}
