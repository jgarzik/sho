//! Node.js ESM/CJS/JSON/WASM module resolution and synthetic `ModuleRecord`
//! synthesis for `wasm/js/src/modules.rs` when booted by `shojs`.

use crate::gc::{ObjectKind, PropertyAttrs};
use crate::node::{normalize_posix_path, strip_shebang};
use crate::runtime::{ModuleExportTarget, ModuleRecord, ModuleStatus, Runtime};
use crate::value::{JsResult, JsThrow, JsValue, SymId};

/// Built-in `node:*` module names recognized by `shojs` (single source of
/// truth in `crate::node::manifest`).
pub use crate::node::manifest::BUILTIN_MODULES;

pub fn is_builtin_module(name: &str) -> bool {
    let bare = name.strip_prefix("node:").unwrap_or(name);
    BUILTIN_MODULES.contains(&bare)
}

fn strip_file_url(s: &str) -> String {
    if let Some(rest) = s.strip_prefix("file://") {
        // Basic percent-decoding for `%20` etc. in file URLs.
        percent_decode(rest)
    } else {
        s.to_owned()
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn dirname_posix(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) => "/",
        Some(i) => &path[..i],
        None => ".",
    }
}

fn path_is_file(rt: &Runtime, abs_path: &str) -> bool {
    let Some(node) = crate::node::node_state(rt) else {
        return false;
    };
    node.fs_stat_sync(abs_path, false)
        .is_ok_and(|st| st.is_file())
}

fn read_text_file(rt: &Runtime, abs_path: &str) -> Option<String> {
    let node = crate::node::node_state(rt)?;
    let bytes = node.fs_read_file_sync(abs_path).ok()?;
    String::from_utf8(bytes).ok()
}

fn canonicalize_resolved(rt: &Runtime, path: String) -> String {
    crate::node::realpath_via_service(rt, &path).unwrap_or(path)
}

const MAX_CONDITION_DEPTH: usize = 32;

/// Structured Node.js module resolution error carrying its standard error `code`.
#[derive(Clone, Debug)]
pub struct ResolveError {
    pub code: &'static str,
    pub message: String,
}

fn strip_types_enabled(rt: &Runtime) -> bool {
    crate::node::node_state(rt).is_none_or(|n| n.boot().strip_types())
}

/// Throws an Error with a Node-standard `.code` property attached.
fn throw_coded_error(
    rt: &mut Runtime,
    proto: crate::value::GcRef,
    name: &str,
    code: &str,
    msg: &str,
) -> JsThrow {
    rt.throw_error(proto, name, msg);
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

/// Preprocesses source text when `path` is a TypeScript file (`.ts`, `.mts`, `.cts`).
///
/// Honors `--no-strip-types` by throwing `ERR_UNKNOWN_FILE_EXTENSION` and
/// forwards non-erasable TypeScript syntax errors as `SyntaxError` with
/// `code = "ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX"`.
pub fn preprocess_ts_source(rt: &mut Runtime, path: &str, src: &str) -> JsResult<String> {
    if !crate::ts_strip::is_typescript_path(path) {
        return Ok(src.to_owned());
    }
    if !strip_types_enabled(rt) {
        let proto = rt.intrinsics.type_error_proto;
        return Err(throw_coded_error(
            rt,
            proto,
            "TypeError",
            "ERR_UNKNOWN_FILE_EXTENSION",
            &format!("Unknown file extension for '{path}' (TypeScript stripping disabled)"),
        ));
    }
    match crate::ts_strip::strip_typescript_types(src) {
        Ok(stripped) => Ok(stripped),
        Err(err) => {
            let proto = rt.intrinsics.syntax_error_proto;
            Err(throw_coded_error(
                rt,
                proto,
                "SyntaxError",
                err.code,
                &format!("{} (line {}, col {})", err.message, err.line, err.col),
            ))
        }
    }
}

fn try_file(rt: &Runtime, base: &str, is_esm: bool) -> Option<String> {
    let norm = normalize_posix_path(base);
    if path_is_file(rt, &norm) {
        return Some(canonicalize_resolved(rt, norm));
    }
    let ts = strip_types_enabled(rt);
    let exts: &[&str] = match (is_esm, ts) {
        (true, true) => &[
            ".mjs", ".js", ".mts", ".ts", ".cjs", ".cts", ".json", ".wasm",
        ],
        (true, false) => &[".mjs", ".js", ".cjs", ".json", ".wasm"],
        (false, true) => &[
            ".js", ".cjs", ".ts", ".cts", ".json", ".wasm", ".mjs", ".mts",
        ],
        (false, false) => &[".js", ".cjs", ".json", ".wasm", ".mjs"],
    };
    for ext in exts {
        let cand = format!("{norm}{ext}");
        if path_is_file(rt, &cand) {
            return Some(canonicalize_resolved(rt, cand));
        }
    }
    None
}

fn try_directory_index(rt: &mut Runtime, norm_dir: &str, is_esm: bool) -> Option<String> {
    let ts = strip_types_enabled(rt);
    let indices: &[&str] = match (is_esm, ts) {
        (true, true) => &[
            "index.mjs",
            "index.js",
            "index.mts",
            "index.ts",
            "index.cjs",
            "index.cts",
            "index.json",
        ],
        (true, false) => &["index.mjs", "index.js", "index.cjs", "index.json"],
        (false, true) => &[
            "index.js",
            "index.cjs",
            "index.ts",
            "index.cts",
            "index.json",
            "index.wasm",
        ],
        (false, false) => &["index.js", "index.cjs", "index.json", "index.wasm"],
    };
    for idx in indices {
        let cand = if norm_dir == "/" {
            format!("/{idx}")
        } else {
            format!("{norm_dir}/{idx}")
        };
        if path_is_file(rt, &cand) {
            return Some(canonicalize_resolved(rt, cand));
        }
    }
    None
}

fn try_directory(rt: &mut Runtime, dir: &str, conds: &[String], is_esm: bool) -> Option<String> {
    let norm = normalize_posix_path(dir);
    let pkg_json_path = if norm == "/" {
        "/package.json".to_owned()
    } else {
        format!("{norm}/package.json")
    };
    if let Some(text) = read_text_file(rt, &pkg_json_path)
        && let PkgTarget::Main(target) = resolve_pkg_json_target(rt, &text, ".", conds, false)
    {
        // Relative/absolute directory loads (`LOAD_AS_DIRECTORY`) ignore
        // `"exports"` and consult `"main"`, falling through to `index.*`
        // if `"main"` points to a missing file (matching Node.js DEP0128).
        let rel = target.strip_prefix("./").unwrap_or(&target);
        let joined = normalize_posix_path(&format!("{norm}/{rel}"));
        if is_within_dir(&norm, &joined) {
            if let Some(hit) = try_file(rt, &joined, is_esm) {
                return Some(hit);
            }
            let idx = format!("{joined}/index");
            if is_within_dir(&norm, &idx)
                && let Some(hit) = try_file(rt, &idx, is_esm)
            {
                return Some(hit);
            }
        }
    }
    try_directory_index(rt, &norm, is_esm)
}

fn build_conditions(rt: &Runtime, is_esm: bool) -> Vec<String> {
    let mut c = Vec::with_capacity(6);
    c.push("node".to_owned());
    c.push("module-sync".to_owned());
    c.push(if is_esm {
        "import".to_owned()
    } else {
        "require".to_owned()
    });
    if let Some(node) = crate::node::node_state(rt) {
        for extra in &node.boot().conditions {
            if !c.contains(extra) {
                c.push(extra.clone());
            }
        }
    }
    c.push("default".to_owned());
    c
}

/// Checks whether the nearest ancestor `package.json` sets top-level `"type": "module"`.
pub fn nearest_package_is_esm(rt: &Runtime, file_path: &str) -> bool {
    package_scope(rt, dirname_posix(file_path))
        .and_then(|(_, text)| extract_json_string_field(&text, "type"))
        .is_some_and(|ty| ty == "module")
}

// A dependency without a manifest cannot inherit its consumer's package.
fn package_scope<'a>(rt: &Runtime, mut dir: &'a str) -> Option<(&'a str, String)> {
    for _ in 0..64 {
        if dir.ends_with("/node_modules") || dir == "node_modules" {
            break;
        }
        let path = format!("{}/package.json", dir.trim_end_matches('/'));
        if let Some(text) = read_text_file(rt, &path) {
            return Some((dir, text));
        }
        if dir == "/" || dir == "." {
            break;
        }
        dir = dirname_posix(dir);
    }
    None
}

/// Depth-aware extraction of a top-level string property from `package.json`
/// so nested keys like `"repository": { "type": "git" }` are never matched.
fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let read_str = |i: &mut usize| -> Option<String> {
        if bytes.get(*i) != Some(&b'"') {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            let b = bytes[*i];
            *i += 1;
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' {
                let esc = *bytes.get(*i)?;
                *i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(bytes.get(*i..*i + 4)?).ok()?;
                        *i += 4;
                        let cp = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    }
                    other => out.push(other as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                let start = *i - 1;
                let ch = json[start..].chars().next()?;
                out.push(ch);
                *i = start + ch.len_utf8();
            }
        }
        None
    };

    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut depth = 1usize;
    let mut expect_key = true;
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            return None;
        }
        if depth == 1 && expect_key && bytes[i] == b'"' {
            let k = read_str(&mut i)?;
            skip_ws(&mut i);
            if bytes.get(i) != Some(&b':') {
                return None;
            }
            i += 1;
            skip_ws(&mut i);
            expect_key = false;
            if k == key && bytes.get(i) == Some(&b'"') {
                return read_str(&mut i);
            }
            continue;
        }
        match bytes[i] {
            b'"' => {
                let _ = read_str(&mut i)?;
            }
            b',' if depth == 1 => {
                expect_key = true;
                i += 1;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return None;
                }
            }
            _ => i += 1,
        }
    }
}

fn is_within_dir(dir: &str, candidate: &str) -> bool {
    let norm_dir = normalize_posix_path(dir);
    let norm_cand = normalize_posix_path(candidate);
    if norm_dir == "/" {
        return norm_cand.starts_with('/');
    }
    norm_cand == norm_dir
        || (norm_cand.starts_with(&norm_dir)
            && norm_cand.as_bytes().get(norm_dir.len()) == Some(&b'/'))
}

enum PkgTarget {
    /// Resolved through `"exports"` (encapsulation active; never fall back to `index.*`).
    ExportsMatch(String),
    /// `"exports"` is defined and does not export the requested subpath.
    NotExported,
    /// Resolved through `"main"` when `"exports"` is absent/ignored (falls back to `index.*` if missing).
    Main(String),
    /// Neither `"exports"` nor `"main"` matched.
    None,
}

fn not_exported(dir: &str, subpath: &str) -> ResolveError {
    ResolveError {
        code: "ERR_PACKAGE_PATH_NOT_EXPORTED",
        message: format!("Package subpath '{subpath}' not exported by {dir}/package.json"),
    }
}

fn resolve_mapped_file(rt: &Runtime, dir: &str, target: &str) -> Result<String, ResolveError> {
    let joined = normalize_posix_path(&format!("{dir}/{target}"));
    if !target.starts_with("./") || !is_within_dir(dir, &joined) {
        return Err(ResolveError {
            code: "ERR_INVALID_PACKAGE_TARGET",
            message: format!("Invalid package target '{target}'"),
        });
    }
    if !path_is_file(rt, &joined) {
        return Err(ResolveError {
            code: "MODULE_NOT_FOUND",
            message: format!("Cannot find module '{joined}'"),
        });
    }
    Ok(canonicalize_resolved(rt, joined))
}

/// Resolves a package `exports` / `main` entry inside `pkg_dir` for `subpath`.
fn resolve_package_entry(
    rt: &mut Runtime,
    pkg_dir: &str,
    subpath: &str,
    conds: &[String],
    is_esm: bool,
) -> Result<Option<String>, ResolveError> {
    let pkg_json_path = format!("{pkg_dir}/package.json");
    if let Some(text) = read_text_file(rt, &pkg_json_path) {
        match resolve_pkg_json_target(rt, &text, subpath, conds, true) {
            PkgTarget::ExportsMatch(target) => {
                let rel = target.strip_prefix("./").unwrap_or(&target);
                let joined = normalize_posix_path(&format!("{pkg_dir}/{rel}"));
                if !is_within_dir(pkg_dir, &joined) {
                    return Err(ResolveError {
                        code: "ERR_INVALID_PACKAGE_TARGET",
                        message: format!("Invalid package target '{target}'"),
                    });
                }
                if let Some(hit) = try_file(rt, &joined, is_esm) {
                    return Ok(Some(hit));
                }
                let idx = format!("{joined}/index");
                if is_within_dir(pkg_dir, &idx)
                    && let Some(hit) = try_file(rt, &idx, is_esm)
                {
                    return Ok(Some(hit));
                }
                return Ok(None);
            }
            PkgTarget::NotExported => {
                // Enforce `package.json` `"exports"` encapsulation: do NOT fall
                // through to arbitrary files inside the package.
                return Err(ResolveError {
                    code: "ERR_PACKAGE_PATH_NOT_EXPORTED",
                    message: format!(
                        "Package subpath '{subpath}' is not defined by \"exports\" in {pkg_json_path}"
                    ),
                });
            }
            PkgTarget::Main(target) => {
                let rel = target.strip_prefix("./").unwrap_or(&target);
                let joined = normalize_posix_path(&format!("{pkg_dir}/{rel}"));
                if !is_within_dir(pkg_dir, &joined) {
                    return Err(ResolveError {
                        code: "ERR_INVALID_PACKAGE_TARGET",
                        message: format!("Invalid package target '{target}'"),
                    });
                }
                if let Some(hit) = try_file(rt, &joined, is_esm) {
                    return Ok(Some(hit));
                }
                let idx = format!("{joined}/index");
                if is_within_dir(pkg_dir, &idx)
                    && let Some(hit) = try_file(rt, &idx, is_esm)
                {
                    return Ok(Some(hit));
                }
                // Missing `"main"` falls through to `index.*` below (matching Node DEP0128).
            }
            PkgTarget::None => {}
        }
    }
    if subpath == "." {
        // `pkg_dir/package.json` ("exports" and "main") was already checked above;
        // fall directly through to `pkg_dir` file/index lookup without re-parsing.
        Ok(try_file(rt, pkg_dir, is_esm)
            .or_else(|| try_directory_index(rt, &normalize_posix_path(pkg_dir), is_esm)))
    } else {
        let rel = subpath.strip_prefix("./").unwrap_or(subpath);
        let joined = normalize_posix_path(&format!("{pkg_dir}/{rel}"));
        if !is_within_dir(pkg_dir, &joined) {
            return Ok(None);
        }
        Ok(try_file(rt, &joined, is_esm).or_else(|| try_directory(rt, &joined, conds, is_esm)))
    }
}

fn resolve_pkg_imports_target(
    rt: &mut Runtime,
    json_text: &str,
    subpath: &str,
    conditions: &[String],
) -> Option<String> {
    let parsed = match crate::json::parse(rt, json_text) {
        Ok(v) => v,
        Err(_) => {
            rt.pending_exception = JsValue::UNDEFINED;
            return None;
        }
    };
    let mut rt = rt.shadow_scope();
    if rt.root(parsed).is_err() {
        rt.pending_exception = JsValue::UNDEFINED;
        return None;
    }
    let sym_imports = rt.interner.intern("imports");
    let Ok(imports_v) = rt.get_property_sym(parsed, sym_imports) else {
        rt.pending_exception = JsValue::UNDEFINED;
        return None;
    };
    if imports_v.is_undefined() || imports_v.is_null() {
        return None;
    }
    match_exports_field(&mut rt, imports_v, subpath, conditions)
}

fn resolve_pkg_json_target(
    rt: &mut Runtime,
    json_text: &str,
    subpath: &str,
    conditions: &[String],
    respect_exports: bool,
) -> PkgTarget {
    let parsed = match crate::json::parse(rt, json_text) {
        Ok(v) => v,
        Err(_) => {
            rt.pending_exception = JsValue::UNDEFINED;
            return PkgTarget::None;
        }
    };
    let mut rt = rt.shadow_scope();
    if rt.root(parsed).is_err() {
        rt.pending_exception = JsValue::UNDEFINED;
        return PkgTarget::None;
    }
    if respect_exports {
        let sym_exports = rt.interner.intern("exports");
        let Ok(exports_v) = rt.get_property_sym(parsed, sym_exports) else {
            rt.pending_exception = JsValue::UNDEFINED;
            return PkgTarget::None;
        };
        if !exports_v.is_undefined() && !exports_v.is_null() {
            return match match_exports_field(&mut rt, exports_v, subpath, conditions) {
                Some(hit) => PkgTarget::ExportsMatch(hit),
                None => PkgTarget::NotExported,
            };
        }
    }
    if subpath == "." {
        let sym_main = rt.interner.intern("main");
        if let Ok(main_v) = rt.get_property_sym(parsed, sym_main)
            && main_v.is_string()
            && let Ok(s) = rt.to_string_rust(main_v)
        {
            return PkgTarget::Main(s);
        }
        rt.pending_exception = JsValue::UNDEFINED;
    }
    PkgTarget::None
}

fn match_exports_field(
    rt: &mut Runtime,
    val: JsValue,
    subpath: &str,
    conditions: &[String],
) -> Option<String> {
    if val.is_string() {
        return if subpath == "." {
            rt.to_string_rust(val).ok()
        } else {
            None
        };
    }
    let r = val.as_object_ref()?;
    let keys = rt.own_enumerable_keys(r).ok()?;
    let has_subpath_keys = keys.iter().any(|k| {
        let s = k.to_rust_string_lossy();
        s.starts_with('.') || s.starts_with('#')
    });
    if has_subpath_keys {
        // Exact match first
        let sym_sub = rt.interner.intern(subpath);
        if rt.has_own_property(r, sym_sub)
            && let Ok(target) = rt.get_property_sym(val, sym_sub)
        {
            return match_condition_target(rt, target, conditions, 0);
        }
        // Wildcard pattern match (`./*` or `#*`): prefer the most specific key
        // (longest prefix before `*`, tie-breaking by longest total key),
        // matching Node.js `PATTERN_KEY_COMPARE`.
        let mut wildcard_matches: Vec<(usize, usize, String, String)> = Vec::new();
        for k in &keys {
            let ks = k.to_rust_string_lossy();
            if let Some((prefix, suffix)) = ks.split_once('*')
                && subpath.starts_with(prefix)
                && subpath.ends_with(suffix)
                && subpath.len() >= prefix.len() + suffix.len()
            {
                let star = subpath[prefix.len()..subpath.len() - suffix.len()].to_owned();
                wildcard_matches.push((prefix.len(), ks.len(), ks, star));
            }
        }
        wildcard_matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, _, ks, star) in wildcard_matches {
            let sym_k = rt.interner.intern(&ks);
            if let Ok(target) = rt.get_property_sym(val, sym_k)
                && let Some(resolved) = match_condition_target(rt, target, conditions, 0)
            {
                return Some(resolved.replace('*', &star));
            }
        }
        return None;
    }
    if subpath == "." {
        return match_condition_target(rt, val, conditions, 0);
    }
    None
}

fn match_condition_target(
    rt: &mut Runtime,
    val: JsValue,
    conditions: &[String],
    depth: usize,
) -> Option<String> {
    if depth >= MAX_CONDITION_DEPTH {
        return None;
    }
    if val.is_string() {
        return rt.to_string_rust(val).ok();
    }
    let r = val.as_object_ref()?;
    if let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind {
        let elems = elems.to_vec();
        for e in elems {
            if let Some(hit) = match_condition_target(rt, e, conditions, depth + 1) {
                return Some(hit);
            }
        }
        return None;
    }
    let keys = rt.own_enumerable_keys(r).ok()?;
    for k in keys {
        let ks = k.to_rust_string_lossy();
        if conditions.iter().any(|c| c == &ks) {
            let sym_k = rt.interner.intern(&ks);
            if let Ok(sub) = rt.get_property_sym(val, sym_k)
                && let Some(hit) = match_condition_target(rt, sub, conditions, depth + 1)
            {
                return Some(hit);
            }
        }
    }
    None
}

fn split_package_specifier(spec: &str) -> (&str, String) {
    if let Some(rest) = spec.strip_prefix('@') {
        if let Some(s1) = rest.find('/') {
            let after_scope = &rest[s1 + 1..];
            if let Some(s2) = after_scope.find('/') {
                let pkg_len = 1 + s1 + 1 + s2;
                return (&spec[..pkg_len], format!(".{}", &spec[pkg_len..]));
            }
        }
        (spec, ".".to_owned())
    } else if let Some(s1) = spec.find('/') {
        (&spec[..s1], format!(".{}", &spec[s1..]))
    } else {
        (spec, ".".to_owned())
    }
}

/// Maximum recursive specifier resolution depth for cyclic `package.json` `"imports"`.
const MAX_RESOLVE_DEPTH: usize = 32;

/// Unified Node.js CJS & ESM module specifier resolver handling built-ins,
/// package `#imports`, relative/absolute paths, and `node_modules` packages
/// with strict `package.json` `"exports"` encapsulation.
pub fn resolve_module(
    rt: &mut Runtime,
    request: &str,
    parent_dir: &str,
    is_esm: bool,
) -> Result<String, ResolveError> {
    resolve_module_inner(rt, request, parent_dir, is_esm, 0)
}

fn resolve_module_inner(
    rt: &mut Runtime,
    request: &str,
    parent_dir: &str,
    is_esm: bool,
    depth: usize,
) -> Result<String, ResolveError> {
    if depth >= MAX_RESOLVE_DEPTH {
        return Err(ResolveError {
            code: "ERR_PACKAGE_IMPORT_NOT_DEFINED",
            message: format!("Package import recursion limit exceeded for '{request}'"),
        });
    }
    if request.starts_with("node:") {
        return Ok(request.to_owned());
    }
    if is_builtin_module(request) {
        return Ok(format!("node:{request}"));
    }
    let spec = strip_file_url(request);
    let base_dir = if parent_dir.is_empty() {
        crate::node::node_state(rt)
            .map(|n| n.cwd().to_owned())
            .unwrap_or_else(|| "/".to_owned())
    } else {
        normalize_posix_path(parent_dir)
    };
    let conds = build_conditions(rt, is_esm);

    // 1. Package `#imports` (walks ancestor `package.json` with strict `is_within_dir` confinement).
    if spec.starts_with('#') {
        let mut cur = base_dir.clone();
        for _ in 0..64 {
            let pkg_path = if cur == "/" {
                "/package.json".to_owned()
            } else {
                format!("{cur}/package.json")
            };
            if let Some(text) = read_text_file(rt, &pkg_path) {
                if let Some(target) = resolve_pkg_imports_target(rt, &text, &spec, &conds) {
                    if target.starts_with("./")
                        || target.starts_with("../")
                        || target.starts_with('/')
                    {
                        let rel = target.strip_prefix("./").unwrap_or(&target);
                        let joined = normalize_posix_path(&format!("{cur}/{rel}"));
                        if !is_within_dir(&cur, &joined) {
                            return Err(ResolveError {
                                code: "ERR_INVALID_PACKAGE_TARGET",
                                message: format!("Invalid package import target '{target}'"),
                            });
                        }
                        if let Some(hit) = try_file(rt, &joined, is_esm) {
                            return Ok(hit);
                        }
                    } else {
                        // Package `#imports` can remap to a bare dependency or built-in.
                        return resolve_module_inner(rt, &target, &cur, is_esm, depth + 1);
                    }
                }
                break;
            }
            if cur == "/" || cur == "." {
                break;
            }
            cur = dirname_posix(&cur).to_owned();
        }
        return Err(ResolveError {
            code: "ERR_PACKAGE_IMPORT_NOT_DEFINED",
            message: format!("Package import specifier '{request}' is not defined"),
        });
    }

    // 2. Relative or absolute filesystem path.
    if spec == "."
        || spec == ".."
        || spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
    {
        let joined = if spec.starts_with('/') {
            normalize_posix_path(&spec)
        } else if base_dir == "/" {
            normalize_posix_path(&format!("/{spec}"))
        } else {
            normalize_posix_path(&format!("{base_dir}/{spec}"))
        };
        if let Some(hit) =
            try_file(rt, &joined, is_esm).or_else(|| try_directory(rt, &joined, &conds, is_esm))
        {
            return Ok(hit);
        }
        return Err(ResolveError {
            code: "MODULE_NOT_FOUND",
            message: format!("Cannot find module '{request}'"),
        });
    }

    // A self-reference has priority only when the scope defines exports.
    let (pkg_name, subpath) = split_package_specifier(&spec);
    if let Some((dir, text)) = package_scope(rt, &base_dir)
        && extract_json_string_field(&text, "name").as_deref() == Some(pkg_name)
    {
        match resolve_pkg_json_target(rt, &text, &subpath, &conds, true) {
            PkgTarget::ExportsMatch(target) => {
                return resolve_mapped_file(rt, dir, &target);
            }
            PkgTarget::NotExported => return Err(not_exported(dir, &subpath)),
            _ => {}
        }
    }

    let mut cur = base_dir;
    for _ in 0..64 {
        let pkg_dir = if cur == "/" {
            format!("/node_modules/{pkg_name}")
        } else {
            format!("{cur}/node_modules/{pkg_name}")
        };
        if let Some(found) = resolve_package_entry(rt, &pkg_dir, &subpath, &conds, is_esm)? {
            return Ok(found);
        }
        if cur == "/" || cur == "." {
            break;
        }
        cur = dirname_posix(&cur).to_owned();
    }

    Err(ResolveError {
        code: "MODULE_NOT_FOUND",
        message: format!("Cannot find module '{request}'"),
    })
}

/// Resolves an ESM import specifier in Node mode.
pub fn resolve_node_esm_specifier(
    rt: &mut Runtime,
    referrer: Option<&str>,
    raw_spec: &str,
) -> String {
    if raw_spec.starts_with("node:") {
        return raw_spec.to_owned();
    }
    if is_builtin_module(raw_spec) {
        return format!("node:{raw_spec}");
    }
    let spec = strip_file_url(raw_spec);
    let ref_path = referrer.map(strip_file_url);

    // Pre-registered in-memory module sources keep their exact specifier.
    if rt.module_sources.contains_key(&spec) || rt.module_records.contains_key(&spec) {
        return spec;
    }

    let base_dir = ref_path
        .as_deref()
        .filter(|p| p.starts_with('/'))
        .map(dirname_posix)
        .or_else(|| crate::node::node_state(rt).map(|n| n.cwd()))
        .unwrap_or("/")
        .to_owned();

    // Check pre-registered relative in-memory modules first.
    if spec.starts_with("./") || spec.starts_with("../") || spec.starts_with('/') {
        let joined = if spec.starts_with('/') {
            normalize_posix_path(&spec)
        } else if base_dir == "/" {
            normalize_posix_path(&format!("/{spec}"))
        } else {
            normalize_posix_path(&format!("{base_dir}/{spec}"))
        };
        if rt.module_sources.contains_key(&joined) || rt.module_records.contains_key(&joined) {
            return joined;
        }
        for ext in [".mjs", ".js", ".mts", ".ts"] {
            let cand = format!("{joined}{ext}");
            if rt.module_sources.contains_key(&cand) || rt.module_records.contains_key(&cand) {
                return cand;
            }
        }
        return resolve_module(rt, raw_spec, &base_dir, true).unwrap_or(joined);
    }

    resolve_module(rt, raw_spec, &base_dir, true).unwrap_or(spec)
}

/// Synthesizes an already-evaluated `ModuleRecord` from a JS value (used for
/// `node:*` built-ins, `.json`, `.wasm`, and CJS-from-ESM interop).
pub fn synthesize_evaluated_module_record(
    rt: &mut Runtime,
    spec: &str,
    default_val: JsValue,
    expose_named_props: bool,
) -> JsResult<()> {
    let mut rt = rt.shadow_scope();
    rt.root(default_val)?;

    let mut entries: Vec<(String, JsValue)> = vec![("default".to_owned(), default_val)];
    if expose_named_props
        && let Some(obj_ref) = default_val.as_object_ref()
        && let Ok(keys) = rt.own_enumerable_keys(obj_ref)
    {
        for k in keys {
            let ks = k.to_rust_string_lossy();
            if ks == "default" || ks == "__esModule" {
                continue;
            }
            let sym = rt.interner.intern(&ks);
            if let Ok(v) = rt.get_property_sym(default_val, sym) {
                if rt.root(v).is_err() {
                    break;
                }
                entries.push((ks, v));
            }
        }
    }

    let env = rt.alloc_env(None, entries.len());
    rt.root(JsValue::from_env(env))?;
    let mut exports = Vec::with_capacity(entries.len());
    let mut env_names: Vec<(SymId, bool)> = Vec::with_capacity(entries.len());
    for (idx, (name, val)) in entries.into_iter().enumerate() {
        env_names.push((rt.interner.intern(&name), true));
        rt.heap.get_env_mut(env).slots[idx] = val;
        exports.push((name, ModuleExportTarget::Local { slot: idx as u32 }));
    }
    {
        let env_obj = rt.heap.get_env_mut(env);
        env_obj.names = env_names;
        env_obj.is_var_env = true;
    }

    let meta_ref = rt.alloc_object_with_proto(None);
    rt.root(JsValue::from_object(meta_ref))?;
    let url_str = if spec.starts_with('/') {
        crate::modules::path_to_file_url_string(spec)
    } else {
        spec.to_owned()
    };
    let url_sym = rt.interner.intern("url");
    let url_val = rt.alloc_string(url_str);
    rt.define_own_data_property(meta_ref, url_sym, url_val, PropertyAttrs::DATA_DEFAULT);
    if rt.host_hooks.on_import_meta_resolve.is_some() {
        crate::modules::install_import_meta_resolve(&mut rt, meta_ref, url_val)?;
    }

    rt.module_records.insert(
        spec.to_owned(),
        ModuleRecord {
            specifier: spec.to_owned(),
            status: ModuleStatus::Evaluated,
            env: Some(env),
            exports,
            star_exports: Vec::new(),
            deps: Vec::new(),
            namespace_obj: None,
            meta_obj: Some(meta_ref),
            error: JsValue::UNDEFINED,
            script_id: None,
            entry_slot: None,
            is_async: false,
            eval_promise: None,
        },
    );
    Ok(())
}

/// Attempts to load `spec` on demand for `modules.rs::parse_graph` when running
/// under `shojs`.
///
/// Returns `Ok(true)` if a synthetic `ModuleRecord` was registered directly
/// (skipping JS ESM parsing), `Ok(false)` if UTF-8 ESM source was placed into
/// `rt.module_sources` (proceed with normal ESM parsing), or `Err(JsThrow)` on error.
pub fn load_node_esm_or_synthetic(rt: &mut Runtime, spec: &str) -> JsResult<bool> {
    // 1. Built-in `node:*` module
    if let Some(bare) = spec.strip_prefix("node:") {
        crate::node::ensure_node_globals_loaded(rt)?;
        let loader_fn = crate::node::node_state(rt)
            .and_then(|n| n.root("loadBuiltin"))
            .unwrap_or(JsValue::UNDEFINED);
        if !rt.is_callable(loader_fn) {
            rt.throw_syntax_error(&format!("Cannot load built-in module '{spec}'"));
            return Err(JsThrow);
        }
        let arg = rt.alloc_string(bare.to_owned());
        let exports_val = rt.with_shadow_scope(|rt| {
            rt.root_push(arg)?;
            rt.call_value(loader_fn, JsValue::UNDEFINED, &[arg])
        })?;
        synthesize_evaluated_module_record(rt, spec, exports_val, true)?;
        return Ok(true);
    }

    // 2. JSON module (`.json`)
    if spec.ends_with(".json") {
        let Some(text) = read_text_file(rt, spec) else {
            rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
            return Err(JsThrow);
        };
        let val = crate::json::parse(rt, &text)?;
        synthesize_evaluated_module_record(rt, spec, val, false)?;
        return Ok(true);
    }

    // 3. WebAssembly module (`.wasm`)
    if spec.ends_with(".wasm") {
        let bytes = {
            let Some(node) = crate::node::node_state(&*rt) else {
                rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
                return Err(JsThrow);
            };
            match node.fs_read_file_sync(spec) {
                Ok(b) => b,
                Err(_) => {
                    rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
                    return Err(JsThrow);
                }
            }
        };
        let wasm_bytes_val = crate::node::bindings::alloc_uint8_array(rt, bytes)?;
        let wasm_exports = rt.with_shadow_scope(|rt| -> JsResult<JsValue> {
            rt.root_push(wasm_bytes_val)?;
            let sym_wa = rt.interner.intern("WebAssembly");
            let global_val = JsValue::from_object(rt.global_obj);
            let wa_obj = rt.get_property_sym(global_val, sym_wa)?;
            let sym_mod = rt.interner.intern("Module");
            let sym_inst = rt.interner.intern("Instance");
            let mod_ctor = rt.get_property_sym(wa_obj, sym_mod)?;
            let inst_ctor = rt.get_property_sym(wa_obj, sym_inst)?;
            let wasm_mod = rt.construct_value(mod_ctor, &[wasm_bytes_val])?;
            rt.root_push(wasm_mod)?;
            let wasm_inst = rt.construct_value(inst_ctor, &[wasm_mod])?;
            rt.root_push(wasm_inst)?;
            let sym_exports = rt.interner.intern("exports");
            rt.get_property_sym(wasm_inst, sym_exports)
        })?;
        synthesize_evaluated_module_record(rt, spec, wasm_exports, true)?;
        return Ok(true);
    }

    // 4. CommonJS interop (`.cjs`, `.cts`, or `.js`/`.ts` without `"type": "module"`
    //    and without top-level ESM syntax)
    let is_ambig = spec.ends_with(".js") || spec.ends_with(".ts");
    let ambig_text = if is_ambig && !nearest_package_is_esm(rt, spec) {
        read_text_file(rt, spec)
    } else {
        None
    };
    let ambig_is_esm = ambig_text
        .as_deref()
        .is_some_and(crate::ts_strip::has_top_level_esm_syntax);
    let is_cjs = spec.ends_with(".cjs")
        || spec.ends_with(".cts")
        || (is_ambig && !nearest_package_is_esm(rt, spec) && !ambig_is_esm);
    if is_cjs {
        crate::node::ensure_node_globals_loaded(rt)?;
        let req_fn = crate::node::node_state(rt)
            .and_then(|n| n.root("requireFromEsm"))
            .unwrap_or(JsValue::UNDEFINED);
        if rt.is_callable(req_fn) {
            let arg = rt.alloc_string(spec.to_owned());
            let exports_val = rt.with_shadow_scope(|rt| {
                rt.root_push(arg)?;
                rt.call_value(req_fn, JsValue::UNDEFINED, &[arg])
            })?;
            synthesize_evaluated_module_record(rt, spec, exports_val, true)?;
            return Ok(true);
        }
    }

    // 5. ES Module source from host filesystem
    let Some(text) = ambig_text.or_else(|| read_text_file(rt, spec)) else {
        rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
        return Err(JsThrow);
    };
    let clean = strip_shebang(&text).to_owned();
    rt.module_sources.insert(spec.to_owned(), clean);
    Ok(false)
}

/// Returns `true` if `abs_path` should be loaded as an ES module (explicit
/// `.mjs`/`.mts`, nearest `package.json` `"type": "module"`, or Node 23+
/// automatic top-level ESM syntax detection for `.js`/`.ts`).
pub fn is_file_esm(rt: &Runtime, abs_path: &str) -> bool {
    if abs_path.ends_with(".mjs") || abs_path.ends_with(".mts") {
        return true;
    }
    if abs_path.ends_with(".cjs")
        || abs_path.ends_with(".cts")
        || abs_path.ends_with(".json")
        || abs_path.ends_with(".wasm")
    {
        return false;
    }
    if nearest_package_is_esm(rt, abs_path) {
        return true;
    }
    read_text_file(rt, abs_path).is_some_and(|text| {
        let clean = strip_shebang(&text);
        crate::ts_strip::has_top_level_esm_syntax(clean)
            || crate::ts_strip::has_top_level_await(clean)
    })
}

/// Read-only ES module source reader used by `check_graph_top_level_await` so
/// checking for top-level `await` never executes CommonJS modules or mutates
/// runtime state prematurely.
pub fn read_node_esm_source_readonly(rt: &mut Runtime, spec: &str) -> Option<String> {
    if spec.starts_with("node:")
        || spec.ends_with(".cjs")
        || spec.ends_with(".cts")
        || spec.ends_with(".json")
        || spec.ends_with(".wasm")
    {
        return None;
    }
    let text = read_text_file(rt, spec)?;
    let clean = strip_shebang(&text);
    if spec.ends_with(".mjs") || spec.ends_with(".mts") || nearest_package_is_esm(rt, spec) {
        return Some(clean.to_owned());
    }
    if crate::ts_strip::has_top_level_esm_syntax(clean)
        || crate::ts_strip::has_top_level_await(clean)
    {
        return Some(clean.to_owned());
    }
    None
}

fn split_url_suffix(spec: &str) -> (&str, &str) {
    match spec.find(['?', '#']) {
        Some(idx) => (&spec[..idx], &spec[idx..]),
        None => (spec, ""),
    }
}

/// Implements `import.meta.resolve(specifier, parentUrl)` in Node mode.
///
/// Matches WHATWG / Node 20+ semantics: relative and `file://` URL specifiers
/// resolve lexically against `parent_url` (preserving `?query` and `#hash`
/// suffixes without checking disk existence), while bare package specifiers
/// and `#imports` resolve via `resolve_module` and throw `ERR_MODULE_NOT_FOUND`
/// when unresolvable.
pub fn import_meta_resolve_node(
    rt: &mut Runtime,
    specifier: &str,
    parent_url: &str,
) -> JsResult<String> {
    if specifier.starts_with("node:") {
        return Ok(specifier.to_owned());
    }
    if is_builtin_module(specifier) {
        return Ok(format!("node:{specifier}"));
    }
    if specifier.starts_with("http://")
        || specifier.starts_with("https://")
        || specifier.starts_with("data:")
    {
        return Ok(specifier.to_owned());
    }
    let (parent_base, _) = split_url_suffix(parent_url);
    let parent_path = strip_file_url(parent_base);
    let parent_dir = if parent_path.starts_with('/') {
        dirname_posix(&parent_path).to_owned()
    } else {
        crate::node::node_state(rt)
            .map(|n| n.cwd().to_owned())
            .unwrap_or_else(|| "/".to_owned())
    };
    let (spec_path, suffix) = split_url_suffix(specifier);
    if spec_path.starts_with("file://") {
        let norm = normalize_posix_path(&strip_file_url(spec_path));
        return Ok(format!(
            "{}{suffix}",
            crate::modules::path_to_file_url_string(&norm)
        ));
    }
    if spec_path == "."
        || spec_path == ".."
        || spec_path.starts_with('/')
        || spec_path.starts_with("./")
        || spec_path.starts_with("../")
    {
        let joined = if spec_path.starts_with('/') {
            normalize_posix_path(spec_path)
        } else if parent_dir == "/" {
            normalize_posix_path(&format!("/{spec_path}"))
        } else {
            normalize_posix_path(&format!("{parent_dir}/{spec_path}"))
        };
        return Ok(format!(
            "{}{suffix}",
            crate::modules::path_to_file_url_string(&joined)
        ));
    }
    match resolve_module(rt, spec_path, &parent_dir, true) {
        Ok(resolved) => {
            if resolved.starts_with("node:") {
                Ok(resolved)
            } else {
                Ok(format!(
                    "{}{suffix}",
                    crate::modules::path_to_file_url_string(&resolved)
                ))
            }
        }
        Err(err) => {
            let code = if err.code == "MODULE_NOT_FOUND" {
                "ERR_MODULE_NOT_FOUND"
            } else {
                err.code
            };
            let proto = rt.intrinsics.error_proto;
            Err(throw_coded_error(rt, proto, "Error", code, &err.message))
        }
    }
}
