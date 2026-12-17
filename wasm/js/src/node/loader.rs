//! Node.js ESM/CJS/JSON/WASM module resolution and synthetic `ModuleRecord`
//! synthesis for `wasm/js/src/modules.rs` when booted by `shojs`.

use crate::gc::{ObjectKind, PropertyAttrs};
use crate::node::{normalize_posix_path, strip_shebang};
use crate::runtime::{ModuleExportTarget, ModuleRecord, ModuleStatus, Runtime};
use crate::value::{JsResult, JsThrow, JsValue, SymId};

/// Built-in `node:*` module names recognized by `shojs`.
pub const BUILTIN_MODULES: &[&str] = &[
    "assert",
    "assert/strict",
    "buffer",
    "child_process",
    "console",
    "crypto",
    "dns",
    "dns/promises",
    "events",
    "fs",
    "fs/promises",
    "http",
    "https",
    "module",
    "net",
    "os",
    "path",
    "path/posix",
    "path/win32",
    "perf_hooks",
    "process",
    "querystring",
    "stream",
    "stream/consumers",
    "stream/promises",
    "stream/web",
    "string_decoder",
    "test",
    "timers",
    "timers/promises",
    "tls",
    "url",
    "util",
    "util/types",
    "vm",
    "worker_threads",
    "zlib",
];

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
    let Some(node) = rt.node.as_ref() else {
        return false;
    };
    node.fs_stat_sync(abs_path, false)
        .is_ok_and(|st| st.is_file())
}

fn read_text_file(rt: &Runtime, abs_path: &str) -> Option<String> {
    let node = rt.node.as_ref()?;
    let bytes = node.fs_read_file_sync(abs_path).ok()?;
    String::from_utf8(bytes).ok()
}

fn canonicalize_resolved(rt: &Runtime, path: String) -> String {
    crate::node::realpath_via_service(rt, &path).unwrap_or(path)
}

fn resolve_file_candidate(rt: &Runtime, base: &str) -> Option<String> {
    let norm = normalize_posix_path(base);
    if path_is_file(rt, &norm) {
        return Some(canonicalize_resolved(rt, norm));
    }
    for ext in [".mjs", ".js", ".cjs", ".json", ".wasm"] {
        let cand = format!("{norm}{ext}");
        if path_is_file(rt, &cand) {
            return Some(canonicalize_resolved(rt, cand));
        }
    }
    for idx in ["index.mjs", "index.js", "index.cjs", "index.json"] {
        let cand = if norm == "/" {
            format!("/{idx}")
        } else {
            format!("{norm}/{idx}")
        };
        if path_is_file(rt, &cand) {
            return Some(canonicalize_resolved(rt, cand));
        }
    }
    None
}

/// Checks whether the nearest ancestor `package.json` sets top-level `"type": "module"`.
pub fn nearest_package_is_esm(rt: &Runtime, file_path: &str) -> bool {
    let mut dir = dirname_posix(file_path).to_owned();
    for _ in 0..64 {
        let pkg_path = if dir == "/" {
            "/package.json".to_owned()
        } else {
            format!("{dir}/package.json")
        };
        if let Some(text) = read_text_file(rt, &pkg_path) {
            if let Some(ty) = extract_json_string_field(&text, "type") {
                return ty == "module";
            }
            return false;
        }
        if dir == "/" || dir == "." {
            break;
        }
        dir = dirname_posix(&dir).to_owned();
    }
    false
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
    Resolved(String),
    NotExported,
    NoExportsField,
}

/// Resolves a package `exports` / `main` entry using JS `JSON.parse` when needed.
fn resolve_package_entry(
    rt: &mut Runtime,
    pkg_dir: &str,
    subpath: &str,
    is_esm_context: bool,
) -> Option<String> {
    let pkg_json_path = format!("{pkg_dir}/package.json");
    if let Some(text) = read_text_file(rt, &pkg_json_path) {
        let conds = {
            let mut c = Vec::new();
            c.push("node".to_owned());
            c.push(if is_esm_context {
                "import".to_owned()
            } else {
                "require".to_owned()
            });
            if let Some(node) = rt.node.as_ref() {
                for extra in &node.boot.conditions {
                    if !c.contains(extra) {
                        c.push(extra.clone());
                    }
                }
            }
            c.push("default".to_owned());
            c
        };
        match resolve_pkg_json_target(rt, &text, subpath, &conds) {
            PkgTarget::Resolved(target) => {
                let rel = target.strip_prefix("./").unwrap_or(&target);
                let joined = normalize_posix_path(&format!("{pkg_dir}/{rel}"));
                if !is_within_dir(pkg_dir, &joined) {
                    return None;
                }
                return resolve_file_candidate(rt, &joined);
            }
            PkgTarget::NotExported => {
                // Enforce `package.json` `"exports"` encapsulation: do NOT fall
                // through to arbitrary files inside the package.
                return None;
            }
            PkgTarget::NoExportsField => {}
        }
    }
    if subpath == "." {
        resolve_file_candidate(rt, pkg_dir)
    } else {
        let rel = subpath.strip_prefix("./").unwrap_or(subpath);
        let joined = normalize_posix_path(&format!("{pkg_dir}/{rel}"));
        if !is_within_dir(pkg_dir, &joined) {
            return None;
        }
        resolve_file_candidate(rt, &joined)
    }
}

fn resolve_pkg_json_target(
    rt: &mut Runtime,
    json_text: &str,
    subpath: &str,
    conditions: &[String],
) -> PkgTarget {
    let parsed = match crate::json::parse(rt, json_text) {
        Ok(v) => v,
        Err(_) => {
            rt.pending_exception = JsValue::UNDEFINED;
            return PkgTarget::NoExportsField;
        }
    };
    let saved = rt.shadow.sp();
    let _ = rt.shadow.push(parsed);
    let result = (|| -> PkgTarget {
        let sym_exports = rt.interner.intern("exports");
        let Ok(exports_v) = rt.get_property_sym(parsed, sym_exports) else {
            rt.pending_exception = JsValue::UNDEFINED;
            return PkgTarget::NoExportsField;
        };
        if !exports_v.is_undefined() && !exports_v.is_null() {
            return match match_exports_field(rt, exports_v, subpath, conditions) {
                Some(hit) => PkgTarget::Resolved(hit),
                None => PkgTarget::NotExported,
            };
        }
        if subpath == "." {
            let sym_main = rt.interner.intern("main");
            if let Ok(main_v) = rt.get_property_sym(parsed, sym_main)
                && main_v.is_string()
                && let Ok(s) = rt.to_string_rust(main_v)
            {
                return PkgTarget::Resolved(s);
            }
            rt.pending_exception = JsValue::UNDEFINED;
        }
        PkgTarget::NoExportsField
    })();
    rt.shadow.pop_to(saved);
    result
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
    let has_subpath_keys = keys
        .iter()
        .any(|k| k.to_rust_string_lossy().starts_with('.'));
    if has_subpath_keys {
        // Exact match first
        let sym_sub = rt.interner.intern(subpath);
        if rt.has_own_property(r, sym_sub)
            && let Ok(target) = rt.get_property_sym(val, sym_sub)
        {
            return match_condition_target(rt, target, conditions);
        }
        // Wildcard pattern match (`./*`): prefer the most specific key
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
                && let Some(resolved) = match_condition_target(rt, target, conditions)
            {
                return Some(resolved.replace('*', &star));
            }
        }
        return None;
    }
    if subpath == "." {
        return match_condition_target(rt, val, conditions);
    }
    None
}

fn match_condition_target(rt: &mut Runtime, val: JsValue, conditions: &[String]) -> Option<String> {
    if val.is_string() {
        return rt.to_string_rust(val).ok();
    }
    let r = val.as_object_ref()?;
    if let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind {
        let elems = elems.clone();
        for e in elems {
            if let Some(hit) = match_condition_target(rt, e, conditions) {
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
                && let Some(hit) = match_condition_target(rt, sub, conditions)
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

/// Resolves an ESM import specifier in Node mode (`rt.node.is_some()`).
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

    // Relative or absolute filesystem path.
    if spec.starts_with("./") || spec.starts_with("../") || spec.starts_with('/') {
        let joined = if spec.starts_with('/') {
            normalize_posix_path(&spec)
        } else {
            let base_dir = ref_path
                .as_deref()
                .filter(|p| p.starts_with('/'))
                .map(dirname_posix)
                .or_else(|| rt.node.as_ref().map(|n| n.cwd.as_str()))
                .unwrap_or("/");
            if base_dir == "/" {
                normalize_posix_path(&format!("/{spec}"))
            } else {
                normalize_posix_path(&format!("{base_dir}/{spec}"))
            }
        };
        if rt.module_sources.contains_key(&joined) || rt.module_records.contains_key(&joined) {
            return joined;
        }
        for ext in [".mjs", ".js"] {
            let cand = format!("{joined}{ext}");
            if rt.module_sources.contains_key(&cand) || rt.module_records.contains_key(&cand) {
                return cand;
            }
        }
        if let Some(found) = resolve_file_candidate(rt, &joined) {
            return found;
        }
        return joined;
    }

    // Bare package specifier -> walk ancestor `node_modules`.
    let (pkg_name, subpath) = split_package_specifier(&spec);
    let mut dir = ref_path
        .as_deref()
        .filter(|p| p.starts_with('/'))
        .map(dirname_posix)
        .or_else(|| rt.node.as_ref().map(|n| n.cwd.as_str()))
        .unwrap_or("/")
        .to_owned();
    for _ in 0..64 {
        let pkg_dir = if dir == "/" {
            format!("/node_modules/{pkg_name}")
        } else {
            format!("{dir}/node_modules/{pkg_name}")
        };
        if let Some(found) = resolve_package_entry(rt, &pkg_dir, &subpath, true) {
            return found;
        }
        if dir == "/" || dir == "." {
            break;
        }
        dir = dirname_posix(&dir).to_owned();
    }

    spec
}

/// Synthesizes an already-evaluated `ModuleRecord` from a JS value (used for
/// `node:*` built-ins, `.json`, `.wasm`, and CJS-from-ESM interop).
pub fn synthesize_evaluated_module_record(
    rt: &mut Runtime,
    spec: &str,
    default_val: JsValue,
    expose_named_props: bool,
) -> JsResult<()> {
    let saved = rt.shadow.sp();
    if rt.shadow.push(default_val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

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
                if rt.shadow.push(v).is_none() {
                    break;
                }
                entries.push((ks, v));
            }
        }
    }

    let env = rt.alloc_env(None, entries.len());
    let _ = rt.shadow.push(JsValue::from_object(env));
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
    let _ = rt.shadow.push(JsValue::from_object(meta_ref));
    let url_str = if spec.starts_with('/') {
        crate::modules::path_to_file_url_string(spec)
    } else {
        spec.to_owned()
    };
    let url_sym = rt.interner.intern("url");
    let url_val = rt.alloc_string(url_str);
    rt.define_own_data_property(meta_ref, url_sym, url_val, PropertyAttrs::DATA_DEFAULT);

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
        },
    );
    rt.shadow.pop_to(saved);
    Ok(())
}

/// Attempts to load `spec` on demand for `modules.rs::parse_graph` when running
/// under `shojs` (`rt.node.is_some()`).
///
/// Returns `Ok(true)` if a synthetic `ModuleRecord` was registered directly
/// (skipping JS ESM parsing), `Ok(false)` if UTF-8 ESM source was placed into
/// `rt.module_sources` (proceed with normal ESM parsing), or `Err(JsThrow)` on error.
pub fn load_node_esm_or_synthetic(rt: &mut Runtime, spec: &str) -> JsResult<bool> {
    // 1. Built-in `node:*` module
    if let Some(bare) = spec.strip_prefix("node:") {
        let loader_fn = rt
            .node
            .as_ref()
            .and_then(|n| n.roots.get("loadBuiltin").copied())
            .unwrap_or(JsValue::UNDEFINED);
        if !rt.is_callable(loader_fn) {
            rt.throw_syntax_error(&format!("Cannot load built-in module '{spec}'"));
            return Err(JsThrow);
        }
        let arg = rt.alloc_string(bare.to_owned());
        let saved = rt.shadow.sp();
        let _ = rt.shadow.push(arg);
        let res = rt.call_value(loader_fn, JsValue::UNDEFINED, &[arg]);
        rt.shadow.pop_to(saved);
        let exports_val = res?;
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
            let Some(node) = rt.node.as_ref() else {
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
        let saved = rt.shadow.sp();
        let _ = rt.shadow.push(wasm_bytes_val);
        let wasm_exports_res = (|| -> JsResult<JsValue> {
            let sym_wa = rt.interner.intern("WebAssembly");
            let global_val = JsValue::from_object(rt.global_obj);
            let wa_obj = rt.get_property_sym(global_val, sym_wa)?;
            let sym_mod = rt.interner.intern("Module");
            let sym_inst = rt.interner.intern("Instance");
            let mod_ctor = rt.get_property_sym(wa_obj, sym_mod)?;
            let inst_ctor = rt.get_property_sym(wa_obj, sym_inst)?;
            let wasm_mod = rt.construct_value(mod_ctor, &[wasm_bytes_val])?;
            let _ = rt.shadow.push(wasm_mod);
            let wasm_inst = rt.construct_value(inst_ctor, &[wasm_mod])?;
            let _ = rt.shadow.push(wasm_inst);
            let sym_exports = rt.interner.intern("exports");
            rt.get_property_sym(wasm_inst, sym_exports)
        })();
        rt.shadow.pop_to(saved);
        let wasm_exports = wasm_exports_res?;
        synthesize_evaluated_module_record(rt, spec, wasm_exports, true)?;
        return Ok(true);
    }

    // 4. CommonJS interop (`.cjs`, or `.js` without `"type": "module"`)
    let is_cjs =
        spec.ends_with(".cjs") || (spec.ends_with(".js") && !nearest_package_is_esm(rt, spec));
    if is_cjs {
        let req_fn = rt
            .node
            .as_ref()
            .and_then(|n| n.roots.get("requireFromEsm").copied())
            .unwrap_or(JsValue::UNDEFINED);
        if rt.is_callable(req_fn) {
            let arg = rt.alloc_string(spec.to_owned());
            let saved = rt.shadow.sp();
            let _ = rt.shadow.push(arg);
            let res = rt.call_value(req_fn, JsValue::UNDEFINED, &[arg]);
            rt.shadow.pop_to(saved);
            let exports_val = res?;
            synthesize_evaluated_module_record(rt, spec, exports_val, true)?;
            return Ok(true);
        }
    }

    // 5. ES Module source from host filesystem
    let Some(text) = read_text_file(rt, spec) else {
        rt.throw_syntax_error(&format!("Cannot find module '{spec}'"));
        return Err(JsThrow);
    };
    let clean = strip_shebang(&text).to_owned();
    rt.module_sources.insert(spec.to_owned(), clean);
    Ok(false)
}
