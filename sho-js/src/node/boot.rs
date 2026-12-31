//! Node.js host bootstrap (`boot_node_host` / `install_node_host`) and fast
//! CommonJS entry wrapper (`try_run_cjs_entry`).

use crate::compiler::{eval_cjs_wrapper_source, eval_script_source};
use crate::ext::HostFnCallback;
use crate::gc::PropertyAttrs;
use crate::node::console::install_fast_console;
use crate::node::event_loop::{
    clear_node_unhandled_rejection, drain_node_next_ticks_hook, drive_node_event_loop,
    record_node_uncaught_error, record_node_unhandled_rejection,
};
use crate::node::globals::{ensure_node_globals_loaded, install_lazy_globals};
use crate::node::io::{normalize_posix_path, strip_shebang};
use crate::node::loader::{
    import_meta_resolve_node, load_node_esm_or_synthetic, preprocess_ts_source,
    read_node_esm_source_readonly, resolve_node_esm_specifier,
};
use crate::node::manifest::NODE_BUNDLE_SOURCES;
use crate::node::state::{NodeBootConfig, NodeState, node_state, node_state_mut};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue};

/// Parses a framed `NodeHost` boot payload and installs the Node.js host on `rt`.
pub fn boot_node_host(rt: &mut Runtime, payload: &[u8]) -> JsResult<()> {
    install_node_host(rt, NodeBootConfig::parse_framed(payload))
}

/// Validates that wrapping CommonJS source inside `(function(...) {\n...\n})`
/// produces exactly one function expression (preventing unmatched `}` / `)` from
/// closing the CJS wrapper early).
pub(crate) fn verify_cjs_wrapper_containment(
    wrapped: &str,
    lazy_cfg: crate::parser::LazyParseConfig,
) -> Result<(), String> {
    let prog = crate::parser::parse_program_with_lazy(wrapped, false, lazy_cfg)
        .map_err(|e| e.to_string())?;
    if prog.body.len() == 1
        && matches!(
            &prog.body[0],
            crate::ast::Stmt::Expr(crate::ast::Expr::Function(_))
        )
    {
        Ok(())
    } else {
        Err("SyntaxError: Unexpected token '}'".to_owned())
    }
}

/// Validates syntax for `shojs -c` / `--check` (including erasable TypeScript
/// stripping for `.ts`/`.mts`/`.cts`) without compiling or executing code.
pub fn check_syntax_request(
    rt: &mut Runtime,
    is_module: bool,
    path: &str,
    source: &str,
) -> Result<(), String> {
    let clean = strip_shebang(source);
    let stripped = match preprocess_ts_source(rt, path, clean) {
        Ok(s) => s,
        Err(_) => {
            let exc = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return Err(rt.format_display(exc));
        }
    };
    if is_module {
        crate::parser::parse_module_with_lazy(&stripped, rt.lazy_parse_config)
            .map(|_| ())
            .map_err(|e| e.to_string())
    } else {
        let wrapped = format!(
            "(function(exports, require, module, __filename, __dirname) {{\n{stripped}\n}})"
        );
        verify_cjs_wrapper_containment(&wrapped, rt.lazy_parse_config)
    }
}

/// Installs the opt-in Node.js runtime state, native fast `console`, and lazy
/// global accessors on `rt`, deferring `GLOBALS_JS` compilation until first
/// Node/Web global or module access.
pub fn install_node_host(rt: &mut Runtime, boot: NodeBootConfig) -> JsResult<()> {
    let eager_load = !boot.preloads.is_empty() || boot.worker_id != 0;
    let state = NodeState::from_boot(boot);
    rt.reserve_aot_script_slots(NODE_BUNDLE_SOURCES.len() as u32);
    rt.set_host_state(Box::new(state));
    rt.host_hooks.on_drive_event_loop = Some(drive_node_event_loop);
    rt.host_hooks.on_drain_host_ticks = Some(drain_node_next_ticks_hook);
    rt.host_hooks.on_unhandled_rejection = Some(record_node_unhandled_rejection);
    rt.host_hooks.on_rejection_handled = Some(clear_node_unhandled_rejection);
    rt.host_hooks.on_uncaught_error = Some(record_node_uncaught_error);
    rt.host_hooks.try_resolve_module = Some(resolve_node_esm_specifier);
    rt.host_hooks.on_load_module = Some(load_node_esm_or_synthetic);
    rt.host_hooks.import_meta_file_urls = true;
    rt.host_hooks.on_import_meta_resolve = Some(import_meta_resolve_node);
    rt.host_hooks.on_preprocess_source = Some(strip_shebang);
    rt.host_hooks.on_transform_module_source = Some(preprocess_ts_source);
    rt.host_hooks.on_read_esm_source = Some(read_node_esm_source_readonly);
    rt.host_hooks.on_run_script_entry = Some(try_run_cjs_entry);

    let global_obj = rt.global_obj;
    let sym_global = rt.interner.intern("global");
    rt.define_own_data_property(
        global_obj,
        sym_global,
        JsValue::from_object(global_obj),
        PropertyAttrs::DATA_DEFAULT,
    );

    if eager_load {
        ensure_node_globals_loaded(rt)?;
        let run_preloads = node_state(rt)
            .and_then(|n| n.root("runPreloads"))
            .unwrap_or(JsValue::UNDEFINED);
        if rt.is_callable(run_preloads) {
            rt.call_value(run_preloads, JsValue::UNDEFINED, &[])?;
        }
        return Ok(());
    }

    install_fast_console(rt)?;
    install_lazy_globals(rt)?;
    Ok(())
}

fn posix_dirname_rust(p: &str) -> &str {
    match p.rfind('/') {
        None => ".",
        Some(0) => "/",
        Some(idx) => &p[..idx],
    }
}

fn lazy_cjs_require(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let real_req = node_state(rt)
        .and_then(|n| n.root("adoptedMainReq"))
        .unwrap_or(JsValue::UNDEFINED);
    rt.call_value(real_req, JsValue::UNDEFINED, args)
}

fn lazy_req_prop_get(rt: &mut Runtime, prop: &str) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let req = node_state(rt)
        .and_then(|n| n.root("pendingMainReq"))
        .unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(prop);
    rt.get_property_sym(req, sym)
}

fn lazy_req_resolve_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "resolve")
}

fn lazy_req_cache_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "cache")
}

fn lazy_req_ext_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    lazy_req_prop_get(rt, "extensions")
}

/// Evaluates an entry script in CommonJS file mode when `boot.mode` is
/// `"commonjs"` (or `"cjs"`) and `boot.entry_path` is set; returns
/// `Ok(Some(val))` if handled as a CJS file or `Ok(None)` to fall through to
/// standard script evaluation (`-e`/`-p`/REPL).
pub fn try_run_cjs_entry(rt: &mut Runtime, src: &str) -> JsResult<Option<JsValue>> {
    let Some(entry_path) = node_state_mut(rt).and_then(NodeState::take_unrun_cjs_entry) else {
        return Ok(None);
    };

    // If `GLOBALS_JS` is already loaded (e.g., via `--require`), delegate to `runCjsFile`.
    if node_state(rt).is_some_and(NodeState::globals_loaded) {
        let run_fn = node_state(rt)
            .and_then(|n| n.root("runCjsFile"))
            .unwrap_or(JsValue::UNDEFINED);
        if !rt.is_callable(run_fn) {
            return Ok(None);
        }
        let mut rt = rt.shadow_scope();
        let p_val = rt.alloc_string(entry_path);
        rt.root(p_val)?;
        let s_val = rt.alloc_string(src.to_owned());
        rt.root(s_val)?;
        return rt
            .call_value(run_fn, JsValue::UNDEFINED, &[p_val, s_val])
            .map(Some);
    }

    // Zero-JS fast CJS entry: wrap and run the file natively without parsing
    // `GLOBALS_JS`; `require(...)` or any Node global lazily bootstraps and
    // adopts this main module into `CjsModule._cache` / `CjsModule._main`.
    let resolved = normalize_posix_path(&entry_path);
    let dirname = posix_dirname_rust(&resolved).to_owned();
    let mut rt = rt.shadow_scope();

    let exports_val = rt.alloc_ordinary_object();
    rt.root(exports_val)?;
    let mod_val = rt.alloc_ordinary_object();
    rt.root(mod_val)?;
    let children_val = rt.alloc_array(Vec::new());
    rt.root(children_val)?;
    let paths_val = rt.alloc_array(Vec::new());
    rt.root(paths_val)?;
    let filename_val = rt.alloc_string(resolved);
    rt.root(filename_val)?;
    let dirname_val = rt.alloc_string(dirname);
    rt.root(dirname_val)?;
    let dot_val = rt.alloc_string(".".to_owned());
    rt.root(dot_val)?;

    let req_id = rt.register_host_fn(lazy_cjs_require);
    let req_ref = rt.alloc_host_fn("require", req_id, 1, false);
    let req_val = JsValue::from_object(req_ref);
    rt.root(req_val)?;

    for (prop, cb) in [
        ("resolve", lazy_req_resolve_get as HostFnCallback),
        ("cache", lazy_req_cache_get as HostFnCallback),
        ("extensions", lazy_req_ext_get as HostFnCallback),
    ] {
        let g_id = rt.register_host_fn(cb);
        let getter = JsValue::from_object(rt.alloc_host_fn(prop, g_id, 0, false));
        rt.root(getter)?;
        let sym = rt.interner.intern(prop);
        rt.define_own_accessor_property(
            req_ref,
            sym,
            getter,
            JsValue::UNDEFINED,
            PropertyAttrs::accessor(true, true),
        );
    }
    let sym_main = rt.interner.intern("main");
    rt.define_own_data_property(req_ref, sym_main, mod_val, PropertyAttrs::DATA_DEFAULT);

    let mod_ref = mod_val.as_object_ref().expect("ordinary object");
    for (k, v) in [
        ("id", dot_val),
        ("filename", filename_val),
        ("path", dirname_val),
        ("exports", exports_val),
        ("parent", JsValue::NULL),
        ("loaded", JsValue::from_bool(false)),
        ("children", children_val),
        ("paths", paths_val),
        ("require", req_val),
    ] {
        let sym = rt.interner.intern(k);
        rt.define_own_data_property(mod_ref, sym, v, PropertyAttrs::DATA_DEFAULT);
    }

    if let Some(node) = node_state_mut(&mut rt) {
        node.set_root("pendingMainMod", mod_val);
        node.set_root("pendingMainReq", req_val);
    }

    let clean = strip_shebang(src);
    let stripped = preprocess_ts_source(&mut rt, &entry_path, clean)?;
    let wrapped =
        format!("(function(exports, require, module, __filename, __dirname) {{\n{stripped}\n}})");
    let fn_val =
        eval_cjs_wrapper_source(&mut rt, &wrapped, Some(normalize_posix_path(&entry_path)))?;
    rt.root(fn_val)?;
    rt.call_value(
        fn_val,
        exports_val,
        &[exports_val, req_val, mod_val, filename_val, dirname_val],
    )?;
    let sym_loaded = rt.interner.intern("loaded");
    rt.define_own_data_property(
        mod_ref,
        sym_loaded,
        JsValue::from_bool(true),
        PropertyAttrs::DATA_DEFAULT,
    );
    let sym_exports = rt.interner.intern("exports");
    let final_exports = rt.get_property_sym(mod_val, sym_exports)?;
    Ok(Some(final_exports))
}

/// Evaluates an entry script (CommonJS file or inline/REPL script) on a Node
/// host runtime, preprocessing shebangs and honoring `on_run_script_entry`.
pub fn eval_node_script_entry(rt: &mut Runtime, script: &str) -> JsResult<JsValue> {
    let exec_src = rt.preprocess_source(script);
    if let Some(run_entry) = rt.host_hooks.on_run_script_entry {
        match run_entry(rt, exec_src) {
            Ok(Some(v)) => return Ok(v),
            Ok(None) => {}
            Err(e) => return Err(e),
        }
    }
    eval_script_source(rt, exec_src, false)
}
