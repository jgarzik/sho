//! ES6+ Module Graph Loader, Live-Binding Linker, Namespace Builder, and Dynamic `import()`.

use std::collections::BTreeMap;

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::ast::{
    ArrayElem, AssignTarget, BinOp, CallArg, ClassElem, ClassNode, ExportDefaultKind, Expr,
    ForEachLeft, ForInit, ImportSpecifier, MemberProp, ObjProp, Pattern, Program, PropKey, Stmt,
    VarDeclarator, VarKind,
};
use crate::gc::{
    BoundFnData, JsFunction, JsObject, ObjectKind, PromiseState, PromiseTarget, PropertyAttrs,
};
use crate::intern::SYM_WK_TO_STRING_TAG;
use crate::parser::parse_module_with_lazy;
use crate::runtime::{ModuleExportTarget, ModuleRecord, ModuleStatus, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

/// Returns `true` if `stmts` contains a top-level `await` expression or
/// top-level `for await (...)` loop (without descending into nested function,
/// arrow, method, class field initializer, or class static block bodies).
pub fn program_has_top_level_await(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_tla)
}

fn stmt_has_tla(mut stmt: &Stmt) -> bool {
    loop {
        match stmt {
            Stmt::Empty
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::FuncDecl(_)
            | Stmt::ImportDecl { .. }
            | Stmt::ExportAll { .. } => return false,
            Stmt::Expr(e) | Stmt::Throw(e) => return expr_has_tla(e),
            Stmt::Return(opt) => return opt.as_ref().is_some_and(expr_has_tla),
            Stmt::Block(ss) => return ss.iter().any(stmt_has_tla),
            Stmt::VarDecl { decls, .. } => return decls.iter().any(decl_has_tla),
            Stmt::If { test, cons, alt } => {
                if expr_has_tla(test) || stmt_has_tla(cons) {
                    return true;
                }
                match alt.as_deref() {
                    Some(a) => stmt = a,
                    None => return false,
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                if expr_has_tla(test) {
                    return true;
                }
                stmt = body;
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if init.as_deref().is_some_and(|i| match i {
                    ForInit::Var(_, ds) => ds.iter().any(decl_has_tla),
                    ForInit::Expr(e) => expr_has_tla(e),
                }) || test.as_deref().is_some_and(expr_has_tla)
                    || update.as_deref().is_some_and(expr_has_tla)
                {
                    return true;
                }
                stmt = body;
            }
            Stmt::ForIn { left, right, body } => {
                if for_each_left_has_tla(left) || expr_has_tla(right) {
                    return true;
                }
                stmt = body;
            }
            Stmt::ForOf {
                left,
                right,
                body,
                is_await,
            } => {
                if *is_await || for_each_left_has_tla(left) || expr_has_tla(right) {
                    return true;
                }
                stmt = body;
            }
            Stmt::Switch { disc, cases } => {
                return expr_has_tla(disc)
                    || cases.iter().any(|c| {
                        c.test.as_ref().is_some_and(expr_has_tla) || c.body.iter().any(stmt_has_tla)
                    });
            }
            Stmt::Labeled { body, .. } => stmt = body,
            Stmt::Try {
                body,
                catch,
                finally,
            } => {
                return body.iter().any(stmt_has_tla)
                    || catch.as_ref().is_some_and(|(p, ss)| {
                        p.as_ref().is_some_and(pattern_has_tla) || ss.iter().any(stmt_has_tla)
                    })
                    || finally
                        .as_ref()
                        .is_some_and(|ss| ss.iter().any(stmt_has_tla));
            }
            Stmt::ClassDecl(c) => return class_has_tla(c),
            Stmt::ExportNamed { decl, .. } => match decl.as_deref() {
                Some(d) => stmt = d,
                None => return false,
            },
            Stmt::ExportDefault(kind) => {
                return match kind.as_ref() {
                    ExportDefaultKind::Func(_) => false,
                    ExportDefaultKind::Class(c) => class_has_tla(c),
                    ExportDefaultKind::Expr(e) => expr_has_tla(e),
                };
            }
        }
    }
}

fn decl_has_tla(d: &VarDeclarator) -> bool {
    pattern_has_tla(&d.pat) || d.init.as_ref().is_some_and(expr_has_tla)
}

fn for_each_left_has_tla(left: &ForEachLeft) -> bool {
    match left {
        ForEachLeft::Var(_, p) => pattern_has_tla(p),
        ForEachLeft::Target(t) => assign_target_has_tla(t),
    }
}

fn prop_key_has_tla(k: &PropKey) -> bool {
    matches!(k, PropKey::Computed(e) if expr_has_tla(e))
}

fn member_prop_has_tla(p: &MemberProp) -> bool {
    matches!(p, MemberProp::Computed(e) if expr_has_tla(e))
}

fn class_has_tla(c: &ClassNode) -> bool {
    if c.super_class.as_deref().is_some_and(expr_has_tla) {
        return true;
    }
    c.elems.iter().any(|el| match el {
        ClassElem::Method { key, .. } | ClassElem::Field { key, .. } => prop_key_has_tla(key),
        ClassElem::StaticBlock(_) => false,
    })
}

fn pattern_has_tla(p: &Pattern) -> bool {
    match p {
        Pattern::Ident(_) => false,
        Pattern::Member { obj, prop } => expr_has_tla(obj) || member_prop_has_tla(prop),
        Pattern::Array { elems, rest } => {
            elems
                .iter()
                .any(|e| e.as_ref().is_some_and(pattern_has_tla))
                || rest.as_deref().is_some_and(pattern_has_tla)
        }
        Pattern::Object { props, rest } => {
            props
                .iter()
                .any(|(k, v)| prop_key_has_tla(k) || pattern_has_tla(v))
                || rest.as_deref().is_some_and(pattern_has_tla)
        }
        Pattern::Default { pat, default } => pattern_has_tla(pat) || expr_has_tla(default),
    }
}

fn assign_target_has_tla(t: &AssignTarget) -> bool {
    match t {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { obj, prop } => expr_has_tla(obj) || member_prop_has_tla(prop),
        AssignTarget::Pattern(p) => pattern_has_tla(p),
    }
}

fn call_arg_has_tla(a: &CallArg) -> bool {
    match a {
        CallArg::Expr(e) | CallArg::Spread(e) => expr_has_tla(e),
    }
}

fn expr_has_tla(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::Await(_) => return true,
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
            | Expr::Function(_)
            | Expr::Arrow(_) => return false,
            Expr::Class(c) => return class_has_tla(c),
            Expr::DynamicImport(e)
            | Expr::Unary(_, e)
            | Expr::PrivateIn { rhs: e, .. }
            | Expr::Yield { arg: Some(e), .. }
            | Expr::SuperMember(MemberProp::Computed(e)) => expr = e,
            Expr::Yield { arg: None, .. } | Expr::SuperMember(_) => return false,
            Expr::Update { target, .. } => return assign_target_has_tla(target),
            Expr::Binary(BinOp::Pow, a, b) => {
                if expr_has_tla(a) {
                    return true;
                }
                expr = b;
            }
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                if expr_has_tla(b) {
                    return true;
                }
                expr = a;
            }
            Expr::Assign { left, right, .. } => {
                if assign_target_has_tla(left) {
                    return true;
                }
                expr = right;
            }
            Expr::Conditional { test, cons, alt } => {
                if expr_has_tla(test) || expr_has_tla(cons) {
                    return true;
                }
                expr = alt;
            }
            Expr::Sequence(es) | Expr::Template { exprs: es, .. } => {
                return es.iter().any(expr_has_tla);
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                if exprs.iter().any(expr_has_tla) {
                    return true;
                }
                expr = tag;
            }
            Expr::Array(elems) => {
                return elems.iter().any(|el| match el {
                    ArrayElem::Expr(e) | ArrayElem::Spread(e) => expr_has_tla(e),
                    ArrayElem::Hole => false,
                });
            }
            Expr::Object(props) => {
                return props.iter().any(|p| match p {
                    ObjProp::Prop(k, v) => prop_key_has_tla(k) || expr_has_tla(v),
                    ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                        prop_key_has_tla(k)
                    }
                    ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => expr_has_tla(e),
                });
            }
            Expr::Member { obj, prop, .. } => {
                if member_prop_has_tla(prop) {
                    return true;
                }
                expr = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                if args.iter().any(call_arg_has_tla) {
                    return true;
                }
                expr = callee;
            }
            Expr::SuperCall(args) => return args.iter().any(call_arg_has_tla),
        }
    }
}

/// Local module binding slot metadata passed to the compiler.
#[derive(Clone, Debug)]
pub struct ModuleLocalBinding {
    pub name: String,
    pub slot: u32,
    pub is_const: bool,
    pub is_var: bool,
}

/// Resolved live import binding for the compiler.
#[derive(Clone, Debug)]
pub struct ModuleImportBinding {
    pub local_name: String,
    pub target_env: GcRef,
    pub target_slot: u32,
}

/// Resolved namespace import (`import * as ns from "..."`) for the compiler.
#[derive(Clone, Debug)]
pub struct ModuleNsImport {
    pub local_name: String,
    pub ns_obj: GcRef,
}

/// Resolves a module specifier relative to an optional referrer specifier.
pub fn resolve_specifier(referrer: Option<&str>, spec: &str) -> String {
    if !spec.starts_with("./") && !spec.starts_with("../") && !spec.starts_with('/') {
        return spec.to_owned();
    }
    let has_leading_slash = spec.starts_with('/') || referrer.is_some_and(|r| r.starts_with('/'));
    let combined = if spec.starts_with('/') {
        spec.to_owned()
    } else if let Some(ref_path) = referrer {
        let base_dir = match ref_path.rfind('/') {
            Some(idx) => &ref_path[..idx],
            None => "",
        };
        if base_dir.is_empty() {
            spec.to_owned()
        } else {
            format!("{base_dir}/{spec}")
        }
    } else {
        spec.to_owned()
    };

    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if !parts.is_empty() && *parts.last().unwrap() != ".." {
                    parts.pop();
                } else if !has_leading_slash {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if has_leading_slash {
        format!("/{}", parts.join("/"))
    } else if parts.is_empty() {
        ".".to_owned()
    } else {
        format!("./{}", parts.join("/"))
    }
}

/// Resolved target of an exported name after chasing indirect re-exports and `export *`.
#[derive(Clone, Debug)]
enum ResolvedExport {
    Cell(GcRef, u32),
    Namespace(String),
    Ambiguous,
}

fn collect_pat_names(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member { .. } => {}
        Pattern::Default { pat, .. } => collect_pat_names(pat, out),
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                collect_pat_names(e, out);
            }
            if let Some(r) = rest {
                collect_pat_names(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (_, p) in props {
                collect_pat_names(p, out);
            }
            if let Some(r) = rest {
                collect_pat_names(r, out);
            }
        }
    }
}

fn collect_var_names_in_stmt(stmt: &Stmt, out: &mut Vec<String>) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls,
        } => {
            for d in decls {
                collect_pat_names(&d.pat, out);
            }
        }
        Stmt::Block(ss) => {
            for s in ss {
                collect_var_names_in_stmt(s, out);
            }
        }
        Stmt::If { cons, alt, .. } => {
            collect_var_names_in_stmt(cons, out);
            if let Some(a) = alt {
                collect_var_names_in_stmt(a, out);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => {
            collect_var_names_in_stmt(body, out)
        }
        Stmt::For { init, body, .. } => {
            if let Some(crate::ast::ForInit::Var(VarKind::Var, ds)) = init.as_deref() {
                for d in ds {
                    collect_pat_names(&d.pat, out);
                }
            }
            collect_var_names_in_stmt(body, out);
        }
        Stmt::ForIn { left, body, .. } | Stmt::ForOf { left, body, .. } => {
            if let crate::ast::ForEachLeft::Var(VarKind::Var, p) = left {
                collect_pat_names(p, out);
            }
            collect_var_names_in_stmt(body, out);
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    collect_var_names_in_stmt(s, out);
                }
            }
        }
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                collect_var_names_in_stmt(s, out);
            }
            if let Some((_, cb)) = catch {
                for s in cb {
                    collect_var_names_in_stmt(s, out);
                }
            }
            if let Some(fb) = finally {
                for s in fb {
                    collect_var_names_in_stmt(s, out);
                }
            }
        }
        Stmt::ExportNamed { decl: Some(d), .. } => collect_var_names_in_stmt(d, out),
        _ => {}
    }
}

fn resolve_spec(rt: &mut Runtime, referrer: Option<&str>, spec: &str) -> JsResult<String> {
    if let Some(resolve) = rt.host_hooks.try_resolve_module {
        return resolve(rt, referrer, spec);
    }
    if let Some(resolve) = rt.host_hooks.on_resolve_module {
        Ok(resolve(rt, referrer, spec))
    } else {
        Ok(resolve_specifier(referrer, spec))
    }
}

fn collect_module_deps(rt: &mut Runtime, spec: &str, prog: &Program) -> JsResult<Vec<String>> {
    let mut deps = Vec::new();
    let mut seen = HashSet::default();
    for stmt in &prog.body {
        let raw_src = match stmt {
            Stmt::ImportDecl { source, .. }
            | Stmt::ExportAll { source, .. }
            | Stmt::ExportNamed {
                source: Some(source),
                ..
            } => Some(source.as_str()),
            _ => None,
        };
        if let Some(raw) = raw_src {
            let resolved = resolve_spec(rt, Some(spec), raw)?;
            if seen.insert(resolved.clone()) {
                deps.push(resolved);
            }
        }
    }
    Ok(deps)
}

fn parse_graph(
    rt: &mut Runtime,
    spec: &str,
    parsed: &mut HashMap<String, Program>,
    order: &mut Vec<String>,
) -> JsResult<()> {
    if rt
        .module_records
        .get(spec)
        .is_some_and(|r| r.status != ModuleStatus::Unlinked)
        || parsed.contains_key(spec)
    {
        return Ok(());
    }
    if !rt.module_sources.contains_key(spec)
        && let Some(load) = rt.host_hooks.on_load_module
        && load(rt, spec)?
    {
        return Ok(());
    }
    let Some(raw_src) = rt.module_sources.get(spec).cloned() else {
        rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
        return Err(JsThrow);
    };
    let src = if let Some(transform) = rt.host_hooks.on_transform_module_source {
        transform(rt, spec, &raw_src)?
    } else {
        raw_src
    };
    let prog = match parse_module_with_lazy(&src, rt.lazy_parse_config) {
        Ok(p) => p,
        Err(err) => {
            rt.throw_compile_error(&err);
            return Err(JsThrow);
        }
    };
    let deps = collect_module_deps(rt, spec, &prog)?;
    parsed.insert(spec.to_owned(), prog);
    order.push(spec.to_owned());
    for dep in deps {
        parse_graph(rt, &dep, parsed, order)?;
    }
    Ok(())
}

fn resolve_export_inner(
    rt: &Runtime,
    spec: &str,
    export_name: &str,
    visited: &mut HashSet<(String, String)>,
) -> Option<ResolvedExport> {
    let key = (spec.to_owned(), export_name.to_owned());
    if !visited.insert(key) {
        return None;
    }
    let rec = rt.module_records.get(spec)?;
    let env = rec.env?;
    for (name, target) in &rec.exports {
        if name == export_name {
            return match target {
                ModuleExportTarget::Local { slot } => Some(ResolvedExport::Cell(env, *slot)),
                ModuleExportTarget::Namespace { module } => {
                    Some(ResolvedExport::Namespace(module.clone()))
                }
                ModuleExportTarget::Indirect {
                    module,
                    export_name: target_name,
                } => resolve_export_inner(rt, module, target_name, visited),
            };
        }
    }
    if export_name == "default" {
        return None;
    }
    let mut star_match: Option<ResolvedExport> = None;
    for dep in &rec.star_exports {
        if let Some(res) = resolve_export_inner(rt, dep, export_name, visited) {
            match (&star_match, &res) {
                (None, _) => star_match = Some(res),
                (Some(ResolvedExport::Cell(e1, s1)), ResolvedExport::Cell(e2, s2))
                    if e1 == e2 && s1 == s2 => {}
                (Some(ResolvedExport::Namespace(m1)), ResolvedExport::Namespace(m2))
                    if m1 == m2 => {}
                _ => return Some(ResolvedExport::Ambiguous),
            }
        }
    }
    star_match
}

fn collect_exported_names_inner(
    rt: &Runtime,
    spec: &str,
    visited_mods: &mut HashSet<String>,
    out: &mut BTreeMap<String, ()>,
) {
    if !visited_mods.insert(spec.to_owned()) {
        return;
    }
    let Some(rec) = rt.module_records.get(spec) else {
        return;
    };
    for (name, _) in &rec.exports {
        out.insert(name.clone(), ());
    }
    let star_deps = rec.star_exports.clone();
    for dep in star_deps {
        let mut sub = BTreeMap::new();
        collect_exported_names_inner(rt, &dep, visited_mods, &mut sub);
        for k in sub.keys() {
            if k != "default" {
                out.insert(k.clone(), ());
            }
        }
    }
}

/// Returns (creating & freezing on first access) the Module Namespace Object for `spec`.
pub fn get_or_build_namespace(rt: &mut Runtime, spec: &str) -> JsResult<GcRef> {
    if let Some(ns) = rt.module_records.get(spec).and_then(|r| r.namespace_obj) {
        return Ok(ns);
    }
    let mut names_map = BTreeMap::new();
    let mut visited_mods = HashSet::default();
    collect_exported_names_inner(rt, spec, &mut visited_mods, &mut names_map);

    let mut entries: Vec<(String, ResolvedExport)> = Vec::new();
    for name in names_map.keys() {
        let mut visited = HashSet::default();
        if let Some(resolved) = resolve_export_inner(rt, spec, name, &mut visited)
            && !matches!(resolved, ResolvedExport::Ambiguous)
        {
            entries.push((name.clone(), resolved));
        }
    }

    let ns_ref = rt.alloc_object_with_proto(None);
    // Publish `namespace_obj` before populating entries so cyclic self/mutual
    // `export * as ns from './self.js'` re-exports resolve to the same
    // namespace object without infinite recursion (ECMA-262 GetModuleNamespace).
    if let Some(rec) = rt.module_records.get_mut(spec) {
        rec.namespace_obj = Some(ns_ref);
    }
    let build_res = rt.with_shadow_scope(|rt| -> JsResult<()> {
        rt.root_push(JsValue::from_object(ns_ref))?;

        for (name, target) in entries {
            let sym = rt.interner.intern(&name);
            match target {
                ResolvedExport::Cell(env, slot) => {
                    let getter_ref = rt.heap.alloc_object(JsObject::new_function(
                        Some(rt.intrinsics.function_proto),
                        JsFunction::ModuleGetter { env, slot },
                    ));
                    rt.define_own_accessor_property(
                        ns_ref,
                        sym,
                        JsValue::from_object(getter_ref),
                        JsValue::UNDEFINED,
                        PropertyAttrs::accessor(true, false),
                    );
                }
                ResolvedExport::Namespace(target_mod) => {
                    let target_ns = get_or_build_namespace(rt, &target_mod)?;
                    rt.define_own_data_property(
                        ns_ref,
                        sym,
                        JsValue::from_object(target_ns),
                        PropertyAttrs::new(false, true, false),
                    );
                }
                ResolvedExport::Ambiguous => {}
            }
        }
        let tag_str = rt.alloc_string("Module");
        rt.define_own_data_property(
            ns_ref,
            SYM_WK_TO_STRING_TAG,
            tag_str,
            PropertyAttrs::new(false, false, false),
        );
        rt.heap.get_object_mut(ns_ref).extensible = false;
        Ok(())
    });
    if let Err(err) = build_res {
        if let Some(rec) = rt.module_records.get_mut(spec) {
            rec.namespace_obj = None;
        }
        return Err(err);
    }
    Ok(ns_ref)
}

fn link_new_modules(
    rt: &mut Runtime,
    parsed: &HashMap<String, Program>,
    order: &[String],
) -> JsResult<()> {
    let mut inserted_specs: Vec<String> = Vec::new();
    let res = link_new_modules_inner(rt, parsed, order, &mut inserted_specs);
    if res.is_err() {
        // Roll back any partially linked `ModuleRecord`s inserted during this
        // call so subsequent imports retry linking cleanly instead of hitting
        // stale `Linking` records without `script_id`.
        for s in inserted_specs {
            rt.module_records.remove(&s);
        }
    }
    res
}

fn link_new_modules_inner(
    rt: &mut Runtime,
    parsed: &HashMap<String, Program>,
    order: &[String],
    inserted_specs: &mut Vec<String>,
) -> JsResult<()> {
    // Pass 1: Allocate `JsEnv`, `import.meta`, and export tables for every new module.
    let mut local_tables: HashMap<String, Vec<ModuleLocalBinding>> = HashMap::default();
    let mut import_maps: HashMap<String, HashMap<String, (String, Option<String>)>> =
        HashMap::default();

    for spec in order {
        let prog = &parsed[spec];
        let mut locals: Vec<ModuleLocalBinding> = Vec::new();
        let mut local_idx: HashMap<String, u32> = HashMap::default();
        let mut add_local = |name: String, is_const: bool, is_var: bool| -> u32 {
            if let Some(&slot) = local_idx.get(&name) {
                return slot;
            }
            let slot = locals.len() as u32;
            local_idx.insert(name.clone(), slot);
            locals.push(ModuleLocalBinding {
                name,
                slot,
                is_const,
                is_var,
            });
            slot
        };

        // Track imported local names -> (dep_spec, Some(imported_name) | None for namespace).
        let mut imp_map: HashMap<String, (String, Option<String>)> = HashMap::default();
        for stmt in &prog.body {
            if let Stmt::ImportDecl { specifiers, source } = stmt {
                let dep = resolve_spec(rt, Some(spec), source)?;
                for sp in specifiers {
                    match sp {
                        ImportSpecifier::Default(local) => {
                            imp_map
                                .insert(local.clone(), (dep.clone(), Some("default".to_owned())));
                        }
                        ImportSpecifier::Named { imported, local } => {
                            imp_map.insert(local.clone(), (dep.clone(), Some(imported.clone())));
                        }
                        ImportSpecifier::Namespace(local) => {
                            imp_map.insert(local.clone(), (dep.clone(), None));
                        }
                    }
                }
            }
        }

        // Collect all hoisted `var` names across the module first.
        let mut hoisted_vars = Vec::new();
        for stmt in &prog.body {
            collect_var_names_in_stmt(stmt, &mut hoisted_vars);
        }
        for vn in hoisted_vars {
            add_local(vn, false, true);
        }

        // Collect top-level lexical bindings (`let`, `const`, `function`, `class`, `*default*`).
        for stmt in &prog.body {
            let inner = match stmt {
                Stmt::ExportNamed { decl: Some(d), .. } => d.as_ref(),
                other => other,
            };
            match inner {
                Stmt::VarDecl { kind, decls } if *kind != VarKind::Var => {
                    let mut names = Vec::new();
                    for d in decls {
                        collect_pat_names(&d.pat, &mut names);
                    }
                    for n in names {
                        add_local(n, *kind == VarKind::Const, false);
                    }
                }
                Stmt::FuncDecl(f) => {
                    if let Some(n) = &f.name {
                        add_local(n.clone(), false, true);
                    }
                }
                Stmt::ClassDecl(c) => {
                    if let Some(n) = &c.name {
                        add_local(n.clone(), false, false);
                    }
                }
                Stmt::ExportDefault(kind) => match kind.as_ref() {
                    ExportDefaultKind::Func(f) => {
                        if let Some(n) = &f.name {
                            add_local(n.clone(), false, true);
                        } else {
                            add_local("*default*".to_owned(), false, false);
                        }
                    }
                    ExportDefaultKind::Class(c) => {
                        if let Some(n) = &c.name {
                            add_local(n.clone(), false, false);
                        } else {
                            add_local("*default*".to_owned(), false, false);
                        }
                    }
                    ExportDefaultKind::Expr(_) => {
                        add_local("*default*".to_owned(), false, false);
                    }
                },
                _ => {}
            }
        }

        // Build export table & validate no duplicate exported names.
        let mut exports: Vec<(String, ModuleExportTarget)> = Vec::new();
        let mut export_seen: HashSet<String> = HashSet::default();
        let mut star_exports: Vec<String> = Vec::new();

        for stmt in &prog.body {
            match stmt {
                Stmt::ExportNamed { decl: Some(d), .. } => {
                    let mut names = Vec::new();
                    match d.as_ref() {
                        Stmt::VarDecl { decls, .. } => {
                            for decl in decls {
                                collect_pat_names(&decl.pat, &mut names);
                            }
                        }
                        Stmt::FuncDecl(f) => {
                            if let Some(n) = &f.name {
                                names.push(n.clone());
                            }
                        }
                        Stmt::ClassDecl(c) => {
                            if let Some(n) = &c.name {
                                names.push(n.clone());
                            }
                        }
                        _ => {}
                    }
                    for n in names {
                        if !export_seen.insert(n.clone()) {
                            rt.throw_syntax_error(&format!("Duplicate export '{n}'"));
                            return Err(JsThrow);
                        }
                        let slot = local_idx[&n];
                        exports.push((n, ModuleExportTarget::Local { slot }));
                    }
                }
                Stmt::ExportNamed {
                    decl: None,
                    specifiers,
                    source: Some(src),
                } => {
                    let dep = resolve_spec(rt, Some(spec), src)?;
                    for sp in specifiers {
                        if !export_seen.insert(sp.exported.clone()) {
                            rt.throw_syntax_error(&format!("Duplicate export '{}'", sp.exported));
                            return Err(JsThrow);
                        }
                        exports.push((
                            sp.exported.clone(),
                            ModuleExportTarget::Indirect {
                                module: dep.clone(),
                                export_name: sp.local.clone(),
                            },
                        ));
                    }
                }
                Stmt::ExportNamed {
                    decl: None,
                    specifiers,
                    source: None,
                } => {
                    for sp in specifiers {
                        if !export_seen.insert(sp.exported.clone()) {
                            rt.throw_syntax_error(&format!("Duplicate export '{}'", sp.exported));
                            return Err(JsThrow);
                        }
                        if let Some(&slot) = local_idx.get(&sp.local) {
                            exports.push((sp.exported.clone(), ModuleExportTarget::Local { slot }));
                        } else if let Some((dep, imp_name)) = imp_map.get(&sp.local) {
                            let target = match imp_name {
                                Some(name) => ModuleExportTarget::Indirect {
                                    module: dep.clone(),
                                    export_name: name.clone(),
                                },
                                None => ModuleExportTarget::Namespace {
                                    module: dep.clone(),
                                },
                            };
                            exports.push((sp.exported.clone(), target));
                        } else {
                            rt.throw_syntax_error(&format!(
                                "Export '{}' is not defined in module '{spec}'",
                                sp.local
                            ));
                            return Err(JsThrow);
                        }
                    }
                }
                Stmt::ExportDefault(kind) => {
                    if !export_seen.insert("default".to_owned()) {
                        rt.throw_syntax_error("Duplicate default export");
                        return Err(JsThrow);
                    }
                    let slot = match kind.as_ref() {
                        ExportDefaultKind::Func(f) if f.name.is_some() => {
                            local_idx[f.name.as_ref().unwrap()]
                        }
                        ExportDefaultKind::Class(c) if c.name.is_some() => {
                            local_idx[c.name.as_ref().unwrap()]
                        }
                        _ => local_idx["*default*"],
                    };
                    exports.push(("default".to_owned(), ModuleExportTarget::Local { slot }));
                }
                Stmt::ExportAll {
                    alias: Some(a),
                    source,
                } => {
                    if !export_seen.insert(a.clone()) {
                        rt.throw_syntax_error(&format!("Duplicate export '{a}'"));
                        return Err(JsThrow);
                    }
                    let dep = resolve_spec(rt, Some(spec), source)?;
                    exports.push((a.clone(), ModuleExportTarget::Namespace { module: dep }));
                }
                Stmt::ExportAll {
                    alias: None,
                    source,
                } => {
                    let dep = resolve_spec(rt, Some(spec), source)?;
                    star_exports.push(dep);
                }
                _ => {}
            }
        }

        // Allocate the live module `JsEnv` (var slots = undefined, lex slots = EMPTY for TDZ).
        // Populate `env.names` so direct `eval(...)` inside module code sees module bindings.
        let env_names: Vec<(SymId, bool)> = locals
            .iter()
            .map(|lb| (rt.interner.intern(&lb.name), lb.is_const))
            .collect();
        let env = rt.alloc_env(None, locals.len());
        {
            let env_obj = rt.heap.get_env_mut(env);
            env_obj.names = env_names;
            env_obj.is_var_env = true;
            for lb in &locals {
                if lb.is_var {
                    env_obj.slots[lb.slot as usize] = JsValue::UNDEFINED;
                }
            }
        }
        // Root `env` and `meta_ref` across GC-triggering allocations until inserted into
        // `rt.module_records`.
        let mut scope = rt.shadow_scope();
        scope.root(JsValue::from_env(env))?;
        let meta_ref = scope.alloc_object_with_proto(None);
        scope.root(JsValue::from_object(meta_ref))?;
        let rt = &mut *scope;
        let url_sym = rt.interner.intern("url");
        let use_file_urls = rt.host_hooks.import_meta_file_urls && spec.starts_with('/');
        let url_str = if use_file_urls {
            path_to_file_url_string(spec)
        } else {
            spec.clone()
        };
        let url_val = rt.alloc_string(url_str);
        rt.define_own_data_property(meta_ref, url_sym, url_val, PropertyAttrs::DATA_DEFAULT);
        if use_file_urls {
            let fn_sym = rt.interner.intern("filename");
            let fn_val = rt.alloc_string(spec.clone());
            rt.define_own_data_property(meta_ref, fn_sym, fn_val, PropertyAttrs::DATA_DEFAULT);
            let dn_str = match spec.rfind('/') {
                Some(0) => "/".to_owned(),
                Some(i) => spec[..i].to_owned(),
                None => ".".to_owned(),
            };
            let dn_sym = rt.interner.intern("dirname");
            let dn_val = rt.alloc_string(dn_str);
            rt.define_own_data_property(meta_ref, dn_sym, dn_val, PropertyAttrs::DATA_DEFAULT);
        }
        if rt.host_hooks.on_import_meta_resolve.is_some() {
            install_import_meta_resolve(rt, meta_ref, url_val)?;
        }

        let deps = collect_module_deps(rt, spec, prog)?;
        rt.module_records.insert(
            spec.clone(),
            ModuleRecord {
                specifier: spec.clone(),
                status: ModuleStatus::Linking,
                env: Some(env),
                exports,
                star_exports,
                deps,
                namespace_obj: None,
                meta_obj: Some(meta_ref),
                error: JsValue::UNDEFINED,
                script_id: None,
                entry_slot: None,
                is_async: false,
                eval_promise: None,
            },
        );
        inserted_specs.push(spec.clone());
        local_tables.insert(spec.clone(), locals);
        import_maps.insert(spec.clone(), imp_map);
    }

    // Pass 2: Resolve all imports to live `(env, slot)` cells / namespace objects,
    // compile each module, and run hoisted function declaration initializers.
    for spec in order {
        let prog = &parsed[spec];
        let locals = &local_tables[spec];
        let mut live_imports: Vec<ModuleImportBinding> = Vec::new();
        let mut ns_imports: Vec<ModuleNsImport> = Vec::new();

        for stmt in &prog.body {
            let Stmt::ImportDecl { specifiers, source } = stmt else {
                continue;
            };
            let dep = resolve_spec(rt, Some(spec), source)?;
            for sp in specifiers {
                match sp {
                    ImportSpecifier::Default(local) => {
                        let mut visited = HashSet::default();
                        match resolve_export_inner(rt, &dep, "default", &mut visited) {
                            Some(ResolvedExport::Cell(target_env, target_slot)) => {
                                live_imports.push(ModuleImportBinding {
                                    local_name: local.clone(),
                                    target_env,
                                    target_slot,
                                });
                            }
                            Some(ResolvedExport::Namespace(ns_mod)) => {
                                let ns_obj = get_or_build_namespace(rt, &ns_mod)?;
                                ns_imports.push(ModuleNsImport {
                                    local_name: local.clone(),
                                    ns_obj,
                                });
                            }
                            _ => {
                                rt.throw_syntax_error(&format!(
                                    "Module '{dep}' does not provide a default export"
                                ));
                                return Err(JsThrow);
                            }
                        }
                    }
                    ImportSpecifier::Named { imported, local } => {
                        let mut visited = HashSet::default();
                        match resolve_export_inner(rt, &dep, imported, &mut visited) {
                            Some(ResolvedExport::Cell(target_env, target_slot)) => {
                                live_imports.push(ModuleImportBinding {
                                    local_name: local.clone(),
                                    target_env,
                                    target_slot,
                                });
                            }
                            Some(ResolvedExport::Namespace(ns_mod)) => {
                                let ns_obj = get_or_build_namespace(rt, &ns_mod)?;
                                ns_imports.push(ModuleNsImport {
                                    local_name: local.clone(),
                                    ns_obj,
                                });
                            }
                            Some(ResolvedExport::Ambiguous) => {
                                rt.throw_syntax_error(&format!(
                                    "Ambiguous star export '{imported}' from module '{dep}'"
                                ));
                                return Err(JsThrow);
                            }
                            None => {
                                rt.throw_syntax_error(&format!(
                                    "Module '{dep}' does not provide an export named '{imported}'"
                                ));
                                return Err(JsThrow);
                            }
                        }
                    }
                    ImportSpecifier::Namespace(local) => {
                        let ns_obj = get_or_build_namespace(rt, &dep)?;
                        ns_imports.push(ModuleNsImport {
                            local_name: local.clone(),
                            ns_obj,
                        });
                    }
                }
            }
        }

        let env = rt.module_records[spec].env.expect("module env");
        let meta_obj = rt.module_records[spec].meta_obj;
        let mod_src = rt
            .module_sources
            .get(spec)
            .map(|s| std::rc::Rc::<str>::from(s.as_str()));
        let (script_id, init_slot, entry_slot) = crate::compiler::compile_and_instantiate_module(
            rt,
            spec,
            mod_src,
            prog,
            locals,
            &live_imports,
            &ns_imports,
            meta_obj,
        )?;
        // Run hoisted function declaration initializers before any module body runs
        // so cyclic dependencies calling each other's exported functions succeed.
        rt.invoke_compiled(script_id, init_slot, JsValue::UNDEFINED, &[], Some(env))?;

        let is_async = rt.scripts[script_id as usize]
            .as_ref()
            .and_then(|s| s.funcs.get(1))
            .is_some_and(|f| f.is_async);
        let rec = rt.module_records.get_mut(spec).unwrap();
        rec.script_id = Some(script_id);
        rec.entry_slot = Some(entry_slot);
        rec.is_async = is_async;
        rec.status = ModuleStatus::Linked;
    }

    Ok(())
}

/// Allocates a GC-rooted bound reaction callback invoking `module_async_reaction_fn`
/// with `state_arr` as `bound_this`.
fn make_module_reaction(rt: &mut Runtime, state_arr: JsValue) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    rt.root(state_arr)?;
    let fn_id = rt.register_host_fn_dedup(module_async_reaction_fn);
    let target_ref = rt.alloc_host_fn("", fn_id, 1, false);
    rt.root(JsValue::from_object(target_ref))?;
    let mut bound_obj = JsObject::new_ordinary(Some(rt.intrinsics.function_proto));
    bound_obj.kind = ObjectKind::Function(JsFunction::Bound(Box::new(BoundFnData {
        target: target_ref,
        bound_this: state_arr,
        bound_args: Vec::new(),
    })));
    Ok(JsValue::from_object(rt.heap.alloc_object(bound_obj)))
}

fn attach_module_body_settlement(
    rt: &mut Runtime,
    spec: &str,
    body_p: GcRef,
    outer_p: Option<GcRef>,
) -> JsResult<()> {
    let mut rt = rt.shadow_scope();
    rt.root(JsValue::from_object(body_p))?;
    let outer_v = outer_p.map_or(JsValue::UNDEFINED, JsValue::from_object);
    rt.root(outer_v)?;
    let spec_v = rt.alloc_string(spec.to_owned());
    rt.root(spec_v)?;
    let ful_state = rt.alloc_array(vec![
        JsValue::from_i32(0),
        spec_v,
        outer_v,
        JsValue::from_bool(false),
    ]);
    rt.root(ful_state)?;
    let rej_state = rt.alloc_array(vec![
        JsValue::from_i32(0),
        spec_v,
        outer_v,
        JsValue::from_bool(true),
    ]);
    rt.root(rej_state)?;
    let on_ful = make_module_reaction(&mut rt, ful_state)?;
    rt.root(on_ful)?;
    let on_rej = make_module_reaction(&mut rt, rej_state)?;
    rt.root(on_rej)?;
    rt.perform_promise_then_target(
        body_p,
        on_ful,
        on_rej,
        PromiseTarget::Capability {
            resolve: JsValue::UNDEFINED,
            reject: JsValue::UNDEFINED,
        },
    );
    Ok(())
}

fn attach_dep_waiter(
    rt: &mut Runtime,
    spec: &str,
    outer_p: GcRef,
    dep_promises: Vec<GcRef>,
    idx: usize,
) -> JsResult<()> {
    let Some(&dep_p) = dep_promises.get(idx) else {
        return run_module_body_after_deps(rt, spec, outer_p);
    };
    let mut rt = rt.shadow_scope();
    rt.root(JsValue::from_object(outer_p))?;
    let dep_vals: Vec<JsValue> = dep_promises.into_iter().map(JsValue::from_object).collect();
    for &v in &dep_vals {
        rt.root(v)?;
    }
    let deps_arr = rt.alloc_array(dep_vals);
    rt.root(deps_arr)?;
    let spec_v = rt.alloc_string(spec.to_owned());
    rt.root(spec_v)?;
    let ful_state = rt.alloc_array(vec![
        JsValue::from_i32(1),
        spec_v,
        JsValue::from_object(outer_p),
        JsValue::from_bool(false),
        deps_arr,
        JsValue::from_i32((idx + 1) as i32),
    ]);
    rt.root(ful_state)?;
    let rej_state = rt.alloc_array(vec![
        JsValue::from_i32(1),
        spec_v,
        JsValue::from_object(outer_p),
        JsValue::from_bool(true),
        deps_arr,
        JsValue::from_i32((idx + 1) as i32),
    ]);
    rt.root(rej_state)?;
    let on_ful = make_module_reaction(&mut rt, ful_state)?;
    rt.root(on_ful)?;
    let on_rej = make_module_reaction(&mut rt, rej_state)?;
    rt.root(on_rej)?;
    rt.perform_promise_then_target(
        dep_p,
        on_ful,
        on_rej,
        PromiseTarget::Capability {
            resolve: JsValue::UNDEFINED,
            reject: JsValue::UNDEFINED,
        },
    );
    Ok(())
}

fn run_module_body_after_deps(rt: &mut Runtime, spec: &str, outer_p: GcRef) -> JsResult<()> {
    let (script_id, entry_slot, env, is_async) = match rt.module_records.get(spec) {
        Some(rec) => match rec.status {
            ModuleStatus::Evaluated => {
                rt.fulfill_promise(outer_p, JsValue::UNDEFINED);
                return Ok(());
            }
            ModuleStatus::Errored => {
                let err = rec.error;
                rt.reject_promise(outer_p, err);
                return Ok(());
            }
            _ => {
                let (Some(sid), Some(es), Some(e)) = (rec.script_id, rec.entry_slot, rec.env)
                else {
                    return Ok(());
                };
                (sid, es, e, rec.is_async)
            }
        },
        None => return Ok(()),
    };
    rt.module_stack.push(spec.to_owned());
    if is_async {
        let start_res =
            rt.start_async_function(script_id, entry_slot, Some(env), JsValue::UNDEFINED, &[]);
        rt.module_stack.pop();
        match start_res {
            Ok(body_p_val) => {
                if let Some(body_p) = body_p_val.as_object_ref() {
                    attach_module_body_settlement(rt, spec, body_p, Some(outer_p))?;
                }
            }
            Err(JsThrow) => {
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if let Some(rec) = rt.module_records.get_mut(spec) {
                    rec.status = ModuleStatus::Errored;
                    rec.error = exc;
                }
                rt.reject_promise(outer_p, exc);
            }
        }
    } else {
        let res = rt.invoke_compiled(script_id, entry_slot, JsValue::UNDEFINED, &[], Some(env));
        rt.module_stack.pop();
        match res {
            Ok(_) => {
                if let Some(rec) = rt.module_records.get_mut(spec) {
                    rec.status = ModuleStatus::Evaluated;
                }
                rt.fulfill_promise(outer_p, JsValue::UNDEFINED);
            }
            Err(JsThrow) => {
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if let Some(rec) = rt.module_records.get_mut(spec) {
                    rec.status = ModuleStatus::Errored;
                    rec.error = exc;
                }
                rt.reject_promise(outer_p, exc);
            }
        }
    }
    Ok(())
}

fn module_async_reaction_fn(
    rt: &mut Runtime,
    this_val: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let arg0 = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(arr_ref) = this_val.as_object_ref() else {
        return Ok(JsValue::UNDEFINED);
    };
    let (mode, spec_v, target_v, is_reject, extra_deps, next_idx) =
        match &rt.heap.get_object(arr_ref).kind {
            ObjectKind::Array(a) => (
                a.get_val(0).and_then(JsValue::as_i32_exact).unwrap_or(-1),
                a.get_val(1).unwrap_or(JsValue::UNDEFINED),
                a.get_val(2).unwrap_or(JsValue::UNDEFINED),
                a.get_val(3).is_some_and(|v| v.as_bool() == Some(true)),
                a.get_val(4).unwrap_or(JsValue::UNDEFINED),
                a.get_val(5).and_then(JsValue::as_i32_exact).unwrap_or(0) as usize,
            ),
            _ => return Ok(JsValue::UNDEFINED),
        };
    let spec = rt.to_string_rust(spec_v)?;
    match mode {
        0 => {
            // Module's own async body Promise settled.
            if is_reject {
                if let Some(rec) = rt.module_records.get_mut(&spec) {
                    rec.status = ModuleStatus::Errored;
                    rec.error = arg0;
                }
                if let Some(outer_p) = target_v.as_object_ref() {
                    rt.reject_promise(outer_p, arg0);
                }
            } else {
                if let Some(rec) = rt.module_records.get_mut(&spec) {
                    rec.status = ModuleStatus::Evaluated;
                }
                if let Some(outer_p) = target_v.as_object_ref() {
                    rt.fulfill_promise(outer_p, JsValue::UNDEFINED);
                }
            }
        }
        1 => {
            // Dependency Promise settled for a module awaiting async deps.
            let Some(outer_p) = target_v.as_object_ref() else {
                return Ok(JsValue::UNDEFINED);
            };
            if is_reject {
                if let Some(rec) = rt.module_records.get_mut(&spec) {
                    rec.status = ModuleStatus::Errored;
                    rec.error = arg0;
                }
                rt.reject_promise(outer_p, arg0);
            } else {
                let dep_promises: Vec<GcRef> = match extra_deps
                    .as_object_ref()
                    .map(|r| &rt.heap.get_object(r).kind)
                {
                    Some(ObjectKind::Array(a)) => (0..a.len())
                        .filter_map(|i| a.get_val(i).and_then(JsValue::as_object_ref))
                        .collect(),
                    _ => Vec::new(),
                };
                attach_dep_waiter(rt, &spec, outer_p, dep_promises, next_idx)?;
            }
        }
        2 => {
            // `dynamic_import` outer Promise settlement.
            let Some(import_p) = target_v.as_object_ref() else {
                return Ok(JsValue::UNDEFINED);
            };
            if is_reject {
                rt.reject_promise(import_p, arg0);
            } else {
                match get_or_build_namespace(rt, &spec) {
                    Ok(ns_ref) => rt.fulfill_promise(import_p, JsValue::from_object(ns_ref)),
                    Err(JsThrow) => {
                        let exc = rt.pending_exception;
                        rt.pending_exception = JsValue::UNDEFINED;
                        rt.reject_promise(import_p, exc);
                    }
                }
            }
        }
        _ => {}
    }
    Ok(JsValue::UNDEFINED)
}

/// Starts evaluation of a linked ES module graph.
///
/// Returns `Ok(None)` when the module (and all its dependencies) completed
/// synchronously, or `Ok(Some(promise_ref))` when the module or any dependency
/// uses top-level `await` and settles asynchronously.
fn start_linked_module_evaluation(rt: &mut Runtime, spec: &str) -> JsResult<Option<GcRef>> {
    let (deps, script_id, entry_slot, env, is_async) = {
        let Some(rec) = rt.module_records.get(spec) else {
            rt.throw_type_error(&format!("Cannot find linked module '{spec}'"));
            return Err(JsThrow);
        };
        match rec.status {
            ModuleStatus::Evaluated => return Ok(None),
            ModuleStatus::Evaluating => {
                // On an active cyclic back-edge do not wait on our own ancestor;
                // on a shared diamond async dependency return its eval promise.
                if rt.module_stack.iter().any(|s| s == spec) {
                    return Ok(None);
                }
                return Ok(rec.eval_promise);
            }
            ModuleStatus::Errored => {
                rt.pending_exception = rec.error;
                return Err(JsThrow);
            }
            ModuleStatus::Linked => {}
            ModuleStatus::Unlinked | ModuleStatus::Linking => {
                rt.throw_syntax_error(&format!("Module '{spec}' is not linked"));
                return Err(JsThrow);
            }
        }
        let (Some(script_id), Some(entry_slot), Some(env)) =
            (rec.script_id, rec.entry_slot, rec.env)
        else {
            rt.throw_syntax_error(&format!("Module '{spec}' is missing compiled link state"));
            return Err(JsThrow);
        };
        (rec.deps.clone(), script_id, entry_slot, env, rec.is_async)
    };

    rt.module_records.get_mut(spec).unwrap().status = ModuleStatus::Evaluating;
    rt.module_stack.push(spec.to_owned());

    let mut dep_promises: Vec<GcRef> = Vec::new();
    for dep in &deps {
        match start_linked_module_evaluation(rt, dep) {
            Ok(Some(dp)) => {
                if !dep_promises.contains(&dp) {
                    dep_promises.push(dp);
                }
            }
            Ok(None) => {}
            Err(JsThrow) => {
                rt.module_stack.pop();
                let exc = rt.pending_exception;
                let rec = rt.module_records.get_mut(spec).unwrap();
                rec.status = ModuleStatus::Errored;
                rec.error = exc;
                return Err(JsThrow);
            }
        }
    }

    if !dep_promises.is_empty() {
        rt.module_stack.pop();
        let outer_p = rt.alloc_promise(rt.intrinsics.promise_proto);
        rt.module_records.get_mut(spec).unwrap().eval_promise = Some(outer_p);
        attach_dep_waiter(rt, spec, outer_p, dep_promises, 0)?;
        return Ok(Some(outer_p));
    }

    if is_async {
        let start_res =
            rt.start_async_function(script_id, entry_slot, Some(env), JsValue::UNDEFINED, &[]);
        rt.module_stack.pop();
        match start_res {
            Ok(body_p_val) => {
                let body_p = body_p_val
                    .as_object_ref()
                    .expect("async fn returns Promise");
                rt.module_records.get_mut(spec).unwrap().eval_promise = Some(body_p);
                attach_module_body_settlement(rt, spec, body_p, None)?;
                return Ok(Some(body_p));
            }
            Err(JsThrow) => {
                let exc = rt.pending_exception;
                let rec = rt.module_records.get_mut(spec).unwrap();
                rec.status = ModuleStatus::Errored;
                rec.error = exc;
                return Err(JsThrow);
            }
        }
    }

    let res = rt.invoke_compiled(script_id, entry_slot, JsValue::UNDEFINED, &[], Some(env));
    rt.module_stack.pop();
    match res {
        Ok(_) => {
            rt.module_records.get_mut(spec).unwrap().status = ModuleStatus::Evaluated;
            Ok(None)
        }
        Err(JsThrow) => {
            let exc = rt.pending_exception;
            let rec = rt.module_records.get_mut(spec).unwrap();
            rec.status = ModuleStatus::Errored;
            rec.error = exc;
            Err(JsThrow)
        }
    }
}

/// Parses, links, and evaluates an ES module entry point (driving microtasks
/// and the host event loop if the module graph uses top-level `await`) and
/// returns its frozen Module Namespace Object.
pub fn evaluate_module_entry(rt: &mut Runtime, entry_spec: &str) -> JsResult<GcRef> {
    let mut parsed = HashMap::default();
    let mut order = Vec::new();
    parse_graph(rt, entry_spec, &mut parsed, &mut order)?;
    if !order.is_empty() {
        link_new_modules(rt, &parsed, &order)?;
    }
    if let Some(eval_p) = start_linked_module_evaluation(rt, entry_spec)? {
        let mut rt = rt.shadow_scope();
        rt.root(JsValue::from_object(eval_p))?;
        rt.drain_microtasks();
        let is_pending = matches!(
            rt.heap.get_object(eval_p).kind,
            ObjectKind::Promise(ref p) if p.state == PromiseState::Pending
        );
        if is_pending {
            rt.run_event_loop()?;
            rt.drain_microtasks();
        }
        let state_and_res = match &rt.heap.get_object(eval_p).kind {
            ObjectKind::Promise(p) => Some((p.state, p.result)),
            _ => None,
        };
        match state_and_res {
            Some((PromiseState::Rejected, exc)) => {
                rt.pending_exception = exc;
                return Err(JsThrow);
            }
            Some((PromiseState::Pending, _)) if !rt.is_exiting() => {
                return Err(throw_module_coded_error(
                    &mut rt,
                    "ERR_UNSETTLED_TOP_LEVEL_AWAIT",
                    &format!("Unsettled top-level await in ES module '{entry_spec}'"),
                ));
            }
            _ => {}
        }
    }
    get_or_build_namespace(rt, entry_spec)
}

fn throw_module_coded_error(rt: &mut Runtime, code: &str, msg: &str) -> JsThrow {
    let proto = rt.intrinsics.error_proto;
    rt.throw_error(proto, "Error", msg);
    let exc = rt.pending_exception;
    if let Some(exc_ref) = exc.as_object_ref() {
        let mut rt = rt.shadow_scope();
        if rt.root(exc).is_ok() {
            let code_v = rt.alloc_string(code.to_owned());
            let sym_code = rt.interner.intern("code");
            rt.define_own_data_property(exc_ref, sym_code, code_v, PropertyAttrs::DATA_DEFAULT);
        }
    }
    JsThrow
}

fn check_graph_top_level_await(
    rt: &mut Runtime,
    spec: &str,
    visited: &mut HashSet<String>,
) -> JsResult<()> {
    if !visited.insert(spec.to_owned()) {
        return Ok(());
    }
    if let Some(rec) = rt.module_records.get(spec) {
        if rec.is_async || rec.eval_promise.is_some() {
            return Err(throw_module_coded_error(
                rt,
                "ERR_REQUIRE_ASYNC_MODULE",
                &format!(
                    "require() cannot be used on an ESM graph with top-level await. Use import() instead. To see where the top-level await comes from, check '{spec}'"
                ),
            ));
        }
        let deps = rec.deps.clone();
        for dep in deps {
            check_graph_top_level_await(rt, &dep, visited)?;
        }
        return Ok(());
    }
    // Read pure ES module source without executing CommonJS/side-effecting loaders
    // so rejecting an async graph produces zero premature CJS side effects.
    let raw_src = if let Some(src) = rt.module_sources.get(spec) {
        src.clone()
    } else if let Some(read_esm) = rt.host_hooks.on_read_esm_source {
        match read_esm(rt, spec) {
            Some(s) => s,
            None => return Ok(()),
        }
    } else {
        return Ok(());
    };
    let src = if let Some(transform) = rt.host_hooks.on_transform_module_source {
        transform(rt, spec, &raw_src)?
    } else {
        raw_src
    };
    if let Ok(prog) = parse_module_with_lazy(&src, rt.lazy_parse_config) {
        if program_has_top_level_await(&prog.body) {
            return Err(throw_module_coded_error(
                rt,
                "ERR_REQUIRE_ASYNC_MODULE",
                &format!(
                    "require() cannot be used on an ESM graph with top-level await. Use import() instead. To see where the top-level await comes from, check '{spec}'"
                ),
            ));
        }
        let deps = collect_module_deps(rt, spec, &prog)?;
        for dep in deps {
            check_graph_top_level_await(rt, &dep, visited)?;
        }
    }
    Ok(())
}

/// Synchronously loads and evaluates an ES module graph for CommonJS
/// `require(esm)` (Node 22.12+ / 24 parity).
///
/// Rejects live cycles with `ERR_REQUIRE_CYCLE_MODULE` and top-level `await`
/// graphs with `ERR_REQUIRE_ASYNC_MODULE`. Returns the `'module.exports'`
/// export value if explicitly exported, otherwise the Module Namespace Object.
pub fn require_esm_entry(rt: &mut Runtime, entry_spec: &str) -> JsResult<JsValue> {
    if rt.module_stack.iter().any(|s| s == entry_spec) {
        return Err(throw_module_coded_error(
            rt,
            "ERR_REQUIRE_CYCLE_MODULE",
            &format!("Cannot require() ES Module '{entry_spec}' in a cycle."),
        ));
    }
    if let Some(rec) = rt.module_records.get(entry_spec) {
        if rec.is_async || rec.eval_promise.is_some() {
            return Err(throw_module_coded_error(
                rt,
                "ERR_REQUIRE_ASYNC_MODULE",
                &format!(
                    "require() cannot be used on an ESM graph with top-level await. Use import() instead. To see where the top-level await comes from, check '{entry_spec}'"
                ),
            ));
        }
        match rec.status {
            ModuleStatus::Linking | ModuleStatus::Evaluating => {
                return Err(throw_module_coded_error(
                    rt,
                    "ERR_REQUIRE_CYCLE_MODULE",
                    &format!("Cannot require() ES Module '{entry_spec}' in a cycle."),
                ));
            }
            ModuleStatus::Errored => {
                rt.pending_exception = rec.error;
                return Err(JsThrow);
            }
            ModuleStatus::Evaluated => {
                let ns_ref = get_or_build_namespace(rt, entry_spec)?;
                return extract_require_esm_result(rt, ns_ref);
            }
            ModuleStatus::Unlinked | ModuleStatus::Linked => {}
        }
    }

    let mut visited = HashSet::default();
    check_graph_top_level_await(rt, entry_spec, &mut visited)?;
    // Track `entry_spec` on `module_stack` during parse/link so a CJS dependency
    // executed inside `parse_graph` that calls `require(entry_spec)` immediately
    // sees the live cycle instead of re-entering infinitely.
    rt.module_stack.push(entry_spec.to_owned());
    let eval_res = evaluate_module_entry(rt, entry_spec);
    rt.module_stack.pop();
    let ns_ref = eval_res?;
    extract_require_esm_result(rt, ns_ref)
}

fn extract_require_esm_result(rt: &mut Runtime, ns_ref: GcRef) -> JsResult<JsValue> {
    let sym_mod_exports = rt.interner.intern("module.exports");
    if rt.has_own_property(ns_ref, sym_mod_exports) {
        return rt.get_property_sym(JsValue::from_object(ns_ref), sym_mod_exports);
    }
    Ok(JsValue::from_object(ns_ref))
}

fn import_meta_resolve_host_fn(
    rt: &mut Runtime,
    this_val: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let Some(resolver) = rt.host_hooks.on_import_meta_resolve else {
        rt.throw_type_error("import.meta.resolve is not available in this host");
        return Err(JsThrow);
    };
    let Some(&spec_val) = args.first() else {
        rt.throw_type_error("import.meta.resolve requires a specifier argument");
        return Err(JsThrow);
    };
    let specifier = rt.to_string_rust(spec_val)?;
    let parent = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => rt.to_string_rust(v)?,
        _ => rt.to_string_rust(this_val)?,
    };
    let resolved = resolver(rt, &specifier, &parent)?;
    Ok(rt.alloc_string(resolved))
}

/// Installs a bound `import.meta.resolve(specifier, parent?)` method on `meta_ref`
/// so both `import.meta.resolve('./x')` and detached `const r = import.meta.resolve; r('./x')`
/// resolve relative to `url_val`.
pub(crate) fn install_import_meta_resolve(
    rt: &mut Runtime,
    meta_ref: GcRef,
    url_val: JsValue,
) -> JsResult<()> {
    let mut rt = rt.shadow_scope();
    rt.root(JsValue::from_object(meta_ref))?;
    rt.root(url_val)?;
    let fn_id = rt.register_host_fn(import_meta_resolve_host_fn);
    let target_ref = rt.alloc_host_fn("resolve", fn_id, 1, false);
    rt.root(JsValue::from_object(target_ref))?;
    let mut bound_obj = JsObject::new_ordinary(Some(rt.intrinsics.function_proto));
    bound_obj.kind = ObjectKind::Function(JsFunction::Bound(Box::new(BoundFnData {
        target: target_ref,
        bound_this: url_val,
        bound_args: Vec::new(),
    })));
    let bound_ref = rt.heap.alloc_object(bound_obj);
    rt.root(JsValue::from_object(bound_ref))?;
    let name_sym = rt.interner.intern("name");
    let name_v = rt.alloc_string("resolve");
    rt.define_own_data_property(bound_ref, name_sym, name_v, PropertyAttrs::CONFIGURABLE);
    let len_sym = rt.interner.intern("length");
    rt.define_own_data_property(
        bound_ref,
        len_sym,
        JsValue::from_i32(1),
        PropertyAttrs::CONFIGURABLE,
    );
    let resolve_sym = rt.interner.intern("resolve");
    rt.define_own_data_property(
        meta_ref,
        resolve_sym,
        JsValue::from_object(bound_ref),
        PropertyAttrs::DATA_DEFAULT,
    );
    Ok(())
}

/// Evaluates an ES2020 dynamic `import(specifier)` expression, returning a
/// `Promise` that fulfills with the frozen Module Namespace Object or rejects
/// with any resolution/parse/link/evaluation error.
/// Percent-encodes a POSIX absolute path into a `file://` URL string matching
/// Node.js `url.pathToFileURL` (`%`, `#`, `?`, whitespace, control chars,
/// non-ASCII UTF-8 bytes, and URL-unsafe characters are percent-encoded).
pub(crate) fn path_to_file_url_string(path: &str) -> String {
    let mut out = String::with_capacity("file://".len() + path.len() + 8);
    out.push_str("file://");
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &b in path.as_bytes() {
        let safe = matches!(
            b,
            b'A'..=b'Z'
                | b'a'..=b'z'
                | b'0'..=b'9'
                | b'-'
                | b'_'
                | b'.'
                | b'!'
                | b'~'
                | b'*'
                | b'\''
                | b'('
                | b')'
                | b'/'
                | b':'
                | b'@'
                | b'&'
                | b'='
                | b'+'
                | b'$'
                | b','
                | b';'
        );
        if safe {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

pub fn dynamic_import(
    rt: &mut Runtime,
    lexical_referrer: Option<&str>,
    raw_specifier: &str,
) -> JsResult<JsValue> {
    let referrer_owned: Option<String> = lexical_referrer
        .or_else(|| rt.module_stack.last().map(String::as_str))
        .or(rt.script_base_spec.as_deref())
        .map(str::to_owned);
    let promise_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
    let promise_val = JsValue::from_object(promise_ref);
    let saved = rt.shadow.sp();
    rt.root_push(promise_val)?;
    let resolved = match resolve_spec(rt, referrer_owned.as_deref(), raw_specifier) {
        Ok(path) => path,
        Err(JsThrow) => {
            let exc = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            rt.reject_promise(promise_ref, exc);
            rt.shadow.pop_to(saved);
            return Ok(promise_val);
        }
    };
    let mut parsed = HashMap::default();
    let mut order = Vec::new();
    let eval_start = (|| -> JsResult<Option<GcRef>> {
        parse_graph(rt, &resolved, &mut parsed, &mut order)?;
        if !order.is_empty() {
            link_new_modules(rt, &parsed, &order)?;
        }
        start_linked_module_evaluation(rt, &resolved)
    })();
    match eval_start {
        Ok(None) => match get_or_build_namespace(rt, &resolved) {
            Ok(ns_ref) => rt.fulfill_promise(promise_ref, JsValue::from_object(ns_ref)),
            Err(JsThrow) => {
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                rt.reject_promise(promise_ref, exc);
            }
        },
        Ok(Some(eval_p)) => {
            let attach_res = (|| -> JsResult<()> {
                let mut rt = rt.shadow_scope();
                rt.root(JsValue::from_object(eval_p))?;
                let spec_v = rt.alloc_string(resolved.clone());
                rt.root(spec_v)?;
                let ful_state = rt.alloc_array(vec![
                    JsValue::from_i32(2),
                    spec_v,
                    promise_val,
                    JsValue::from_bool(false),
                ]);
                rt.root(ful_state)?;
                let rej_state = rt.alloc_array(vec![
                    JsValue::from_i32(2),
                    spec_v,
                    promise_val,
                    JsValue::from_bool(true),
                ]);
                rt.root(rej_state)?;
                let on_ful = make_module_reaction(&mut rt, ful_state)?;
                rt.root(on_ful)?;
                let on_rej = make_module_reaction(&mut rt, rej_state)?;
                rt.root(on_rej)?;
                rt.perform_promise_then_target(
                    eval_p,
                    on_ful,
                    on_rej,
                    PromiseTarget::Capability {
                        resolve: JsValue::UNDEFINED,
                        reject: JsValue::UNDEFINED,
                    },
                );
                Ok(())
            })();
            if attach_res.is_err() {
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                rt.reject_promise(promise_ref, exc);
            }
        }
        Err(JsThrow) => {
            let exc = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            rt.reject_promise(promise_ref, exc);
        }
    }
    rt.shadow.pop_to(saved);
    Ok(promise_val)
}

#[test]
fn failed_link_resolution_releases_temporary_roots() {
    let mut rt = Runtime::default();
    let mut parsed = HashMap::default();
    let prog = parse_module_with_lazy("import 'dep';", rt.lazy_parse_config).unwrap();
    parsed.insert("entry".to_owned(), prog);
    rt.host_hooks.try_resolve_module = Some(|rt, _, spec| {
        rt.host_hooks.try_resolve_module = Some(|rt, _, _| {
            Err(throw_module_coded_error(
                rt,
                "ERR_TEST",
                "resolution failed",
            ))
        });
        Ok(spec.to_owned())
    });
    let saved = rt.shadow.sp();
    assert!(link_new_modules(&mut rt, &parsed, &["entry".to_owned()]).is_err());
    assert_eq!(rt.shadow.sp(), saved);
    assert!(!rt.module_records.contains_key("entry"));
}

#[test]
fn module_environment_survives_gc_during_dependency_resolution() {
    let mut rt = Runtime::default();
    let mut parsed = HashMap::default();
    let prog = parse_module_with_lazy(
        "import 'dep'; export let one, two, three;",
        rt.lazy_parse_config,
    )
    .unwrap();
    parsed.insert("entry".to_owned(), prog);
    rt.host_hooks.try_resolve_module = Some(|rt, _, spec| {
        rt.gc_collect();
        // Reuse any prematurely reclaimed environment slots.
        rt.alloc_env(None, 1);
        Ok(spec.to_owned())
    });
    link_new_modules(&mut rt, &parsed, &["entry".to_owned()]).unwrap();
    let env = rt.module_records["entry"].env.unwrap();
    assert_eq!(rt.heap.get_env(env).slots.len(), 3);
}
