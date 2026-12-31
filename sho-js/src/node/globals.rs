//! Lazy Node/Web global accessors and on-demand JIT bundle evaluation.

use crate::compiler::eval_script_source;
use crate::ext::HostFnCallback;
use crate::gc::PropertyAttrs;
use crate::node::bindings::create_internal_binding_object;
use crate::node::manifest::NODE_BUNDLE_SOURCES;
use crate::node::state::{node_state, node_state_mut};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue, SymId};

/// Evaluates and invokes a built-in Node/Web JS bundle lazily on demand.
///
/// Built-in Node bundles (`globals.js`, `path.js`, `fs.js`, `stream.js`,
/// `proc.js`, etc.) are multi-function libraries often just under the default
/// 32 KiB user-script lazy threshold; keep `min_script_bytes: 0` active across
/// both outer evaluation AND `init_fn` invocation so delazifying the outer
/// IIFE preserves lazy pre-parsing of all cold inner helper functions.
fn eval_and_call_node_bundle(
    rt: &mut Runtime,
    _bundle_id: u32,
    src: &str,
    args: &[JsValue],
) -> JsResult<()> {
    let prev = rt.lazy_parse_config;
    if prev.min_script_bytes != usize::MAX {
        rt.lazy_parse_config = crate::parser::LazyParseConfig {
            min_script_bytes: 0,
            min_func_tokens: 16,
        };
    }
    let res = (|| -> JsResult<()> {
        let mut rt = rt.shadow_scope();
        let init_fn = eval_script_source(&mut rt, src, false)?;
        rt.root(init_fn)?;
        rt.call_value(init_fn, JsValue::UNDEFINED, args)?;
        Ok(())
    })();
    rt.lazy_parse_config = prev;
    res
}

/// Lazily compiles and registers an individual Node/Web runtime bundle on first
/// `require()` / `import` or Web global property access.
pub fn ensure_bundle_loaded(rt: &mut Runtime, bundle_id: u32) -> JsResult<()> {
    if bundle_id == 0 || (bundle_id as usize) >= NODE_BUNDLE_SOURCES.len() {
        return Ok(());
    }
    let src = NODE_BUNDLE_SOURCES[bundle_id as usize].1;
    let should_load = node_state_mut(rt).is_some_and(|n| n.try_mark_bundle_loading(bundle_id));
    if !should_load {
        return Ok(());
    }
    let (binding, internal) = match node_state(rt) {
        Some(n) => (
            n.root("binding").unwrap_or(JsValue::UNDEFINED),
            n.root("internal").unwrap_or(JsValue::UNDEFINED),
        ),
        None => return Ok(()),
    };
    let res: JsResult<()> = (|| {
        let mut rt = rt.shadow_scope();
        rt.root(binding)?;
        rt.root(internal)?;
        eval_and_call_node_bundle(&mut rt, bundle_id, src, &[binding, internal])
    })();
    if res.is_err()
        && let Some(node) = node_state_mut(rt)
    {
        node.unmark_bundle_loaded(bundle_id);
    }
    res
}

pub(crate) const LAZY_NODE_GLOBALS: &[&str] = &[
    "process",
    "Buffer",
    "require",
    "module",
    "exports",
    "__filename",
    "__dirname",
    "setTimeout",
    "clearTimeout",
    "setInterval",
    "clearInterval",
    "setImmediate",
    "clearImmediate",
    "queueMicrotask",
    "DOMException",
    "btoa",
    "atob",
    "TextEncoder",
    "TextDecoder",
    "URL",
    "URLSearchParams",
    "structuredClone",
    "Event",
    "CustomEvent",
    "MessageEvent",
    "CloseEvent",
    "EventTarget",
    "AbortSignal",
    "AbortController",
    "MessagePort",
    "MessageChannel",
    "Blob",
    "File",
    "FormData",
    "performance",
    "crypto",
    "CryptoKey",
    "ReadableStream",
    "WritableStream",
    "TransformStream",
    "CompressionStream",
    "DecompressionStream",
    "CountQueuingStrategy",
    "ByteLengthQueuingStrategy",
    "Headers",
    "Request",
    "Response",
    "fetch",
    "WebSocket",
];

fn lazy_node_global_get(rt: &mut Runtime, idx: usize) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    let sym = rt.interner.intern(LAZY_NODE_GLOBALS[idx]);
    let global_val = JsValue::from_object(rt.global_obj);
    rt.get_property_sym(global_val, sym)
}

fn lazy_node_global_set(rt: &mut Runtime, idx: usize, args: &[JsValue]) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(LAZY_NODE_GLOBALS[idx]);
    let global_obj = rt.global_obj;
    rt.define_own_data_property(global_obj, sym, val, PropertyAttrs::DATA_DEFAULT);
    Ok(JsValue::UNDEFINED)
}

macro_rules! lazy_global_table {
    ($($idx:literal),+ $(,)?) => {
        const LAZY_GLOBAL_GETTERS: &[HostFnCallback] = &[
            $({
                fn g(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
                    lazy_node_global_get(rt, $idx)
                }
                g
            }),+
        ];
        const LAZY_GLOBAL_SETTERS: &[HostFnCallback] = &[
            $({
                fn s(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
                    lazy_node_global_set(rt, $idx, args)
                }
                s
            }),+
        ];
    };
}

lazy_global_table!(
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48
);

const _: () = {
    assert!(LAZY_NODE_GLOBALS.len() == LAZY_GLOBAL_GETTERS.len());
    assert!(LAZY_NODE_GLOBALS.len() == LAZY_GLOBAL_SETTERS.len());
};

/// Installs lazy accessor stubs for all Node/Web globals on `globalThis`.
pub(super) fn install_lazy_globals(rt: &mut Runtime) -> JsResult<()> {
    let global_obj = rt.global_obj;
    let mut rt = rt.shadow_scope();
    // Error is a core intrinsic, so capture can precede any lazy Node global.
    let error = rt.interner.intern("Error");
    let ctor = rt
        .get_property_sym(JsValue::from_object(global_obj), error)?
        .as_object_ref()
        .expect("Error intrinsic");
    let host = rt.register_host_fn(|rt, this, args, _| {
        ensure_node_globals_loaded(rt)?;
        let capture = node_state(rt)
            .and_then(|n| n.root("captureStackTrace"))
            .ok_or_else(|| {
                rt.throw_type_error("Missing stack capture hook");
                crate::value::JsThrow
            })?;
        rt.call_value(capture, this, args)
    });
    let capture = rt.alloc_host_fn("captureStackTrace", host, 2, false);
    let key = rt.interner.intern("captureStackTrace");
    rt.define_own_data_property(
        ctor,
        key,
        JsValue::from_object(capture),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let limit = rt.interner.intern("stackTraceLimit");
    rt.define_own_data_property(
        ctor,
        limit,
        JsValue::from_number(10.0),
        PropertyAttrs::DATA_DEFAULT,
    );
    for (idx, &name) in LAZY_NODE_GLOBALS.iter().enumerate() {
        let g_id = rt.register_host_fn(LAZY_GLOBAL_GETTERS[idx]);
        let s_id = rt.register_host_fn(LAZY_GLOBAL_SETTERS[idx]);
        let getter_ref = rt.alloc_host_fn(name, g_id, 0, false);
        let getter = JsValue::from_object(getter_ref);
        rt.root(getter)?;
        let setter = JsValue::from_object(rt.alloc_host_fn(name, s_id, 1, false));
        rt.root(setter)?;
        let sym = rt.interner.intern(name);
        if let Some(node) = node_state_mut(&mut rt) {
            node.insert_lazy_global_getter(sym, getter_ref);
        }
        rt.define_own_accessor_property(
            global_obj,
            sym,
            getter,
            setter,
            PropertyAttrs::accessor(true, true),
        );
    }
    Ok(())
}

enum SavedGlobalProp {
    Data(SymId, JsValue, PropertyAttrs),
    Accessor(SymId, JsValue, JsValue, PropertyAttrs),
}

/// Lazily compiles and executes `GLOBALS_JS` on the first access to any Node/Web
/// global, CommonJS entry, or `node:*` ESM import. Zero cost for pure JS +
/// primitive `console.log` cold startups.
pub fn ensure_node_globals_loaded(rt: &mut Runtime) -> JsResult<()> {
    if !node_state_mut(rt).is_some_and(crate::node::state::NodeState::begin_loading_globals) {
        return Ok(());
    }

    let global_obj = rt.global_obj;
    let global_val = JsValue::from_object(global_obj);
    let sym_console = rt.interner.intern("console");
    let fast_console_val = node_state(rt).and_then(|n| n.root("fastConsole"));

    let mut rt = rt.shadow_scope();
    let mut saved_overrides: Vec<SavedGlobalProp> = Vec::new();
    let mut saved_placeholders: Vec<(SymId, JsValue, JsValue, PropertyAttrs)> = Vec::new();
    let mut touched_globals = false;
    let res = (|| -> JsResult<()> {
        // Capture any user overrides (assignment OR `Object.defineProperty`,
        // both data and accessor descriptors) on lazy globals and `console`,
        // then strip our temporary native lazy accessors so `GLOBALS_JS` installs
        // its real values cleanly without re-entering our setters.
        let lazy_getters = node_state(&rt)
            .map(crate::node::state::NodeState::lazy_global_getters_snapshot)
            .unwrap_or_default();
        for &name in LAZY_NODE_GLOBALS {
            let sym = rt.interner.intern(name);
            let Some(prop) = rt.heap.get_object(global_obj).lookup_prop(&rt.shapes, sym) else {
                continue;
            };
            let raw = rt.heap.get_object(global_obj).slots[prop.slot as usize];
            if let Some(acc_ref) = raw.as_accessor_ref() {
                let (getter, setter) = rt.heap.get_accessor(acc_ref);
                let is_our_lazy = lazy_getters
                    .get(&sym)
                    .is_some_and(|&expected| getter.as_object_ref() == Some(expected));
                rt.root(getter)?;
                rt.root(setter)?;
                if is_our_lazy {
                    saved_placeholders.push((sym, getter, setter, prop.attrs));
                } else {
                    saved_overrides
                        .push(SavedGlobalProp::Accessor(sym, getter, setter, prop.attrs));
                }
            } else {
                rt.root(raw)?;
                saved_overrides.push(SavedGlobalProp::Data(sym, raw, prop.attrs));
            }
        }
        if let Some(fc) = fast_console_val
            && let Some(prop) = rt
                .heap
                .get_object(global_obj)
                .lookup_prop(&rt.shapes, sym_console)
        {
            let raw = rt.heap.get_object(global_obj).slots[prop.slot as usize];
            if let Some(acc_ref) = raw.as_accessor_ref() {
                let (getter, setter) = rt.heap.get_accessor(acc_ref);
                rt.root(getter)?;
                rt.root(setter)?;
                saved_overrides.push(SavedGlobalProp::Accessor(
                    sym_console,
                    getter,
                    setter,
                    prop.attrs,
                ));
            } else if raw.0 != fc.0 {
                rt.root(raw)?;
                saved_overrides.push(SavedGlobalProp::Data(sym_console, raw, prop.attrs));
            }
        }

        // Temporarily remove both placeholder lazy accessors and any
        // configurable user overrides (including getter-only accessors like
        // `console`) so `GLOBALS_JS` can install its defaults cleanly without
        // throwing `Cannot set property ... which has only a getter`. All user
        // overrides are restored verbatim immediately after `GLOBALS_JS` runs,
        // and placeholders + overrides are rolled back atomically on error.
        touched_globals = true;
        for &(sym, _, _, _) in &saved_placeholders {
            let _ = rt.delete_property_sym(global_val, sym, false);
        }
        for saved in &saved_overrides {
            let (sym, attrs) = match *saved {
                SavedGlobalProp::Data(s, _, a) | SavedGlobalProp::Accessor(s, _, _, a) => (s, a),
            };
            if attrs.configurable() {
                let _ = rt.delete_property_sym(global_val, sym, false);
            }
        }

        let binding = create_internal_binding_object(&mut rt)?;
        rt.root(binding)?;
        eval_and_call_node_bundle(&mut rt, 0, NODE_BUNDLE_SOURCES[0].1, &[binding])?;
        let default_console = rt.get_property_sym(global_val, sym_console)?;
        if let Some(node) = node_state_mut(&mut rt) {
            node.set_root("binding", binding);
            node.set_root("defaultConsole", default_console);
            node.mark_globals_loaded();
        }
        if let Some((pending_mod, pending_req)) = node_state(&rt)
            .and_then(|n| Some((n.root("pendingMainMod")?, n.root("pendingMainReq")?)))
            && let Some(adopt_fn) = node_state(&rt).and_then(|n| n.root("adoptMainModule"))
            && rt.is_callable(adopt_fn)
        {
            let real_req =
                rt.call_value(adopt_fn, JsValue::UNDEFINED, &[pending_mod, pending_req])?;
            if let Some(node) = node_state_mut(&mut rt) {
                node.set_root("adoptedMainReq", real_req);
            }
        }
        for saved in &saved_overrides {
            match *saved {
                SavedGlobalProp::Data(sym, val, attrs) => {
                    rt.define_own_data_property(global_obj, sym, val, attrs);
                }
                SavedGlobalProp::Accessor(sym, getter, setter, attrs) => {
                    rt.define_own_accessor_property(global_obj, sym, getter, setter, attrs);
                }
            }
        }
        Ok(())
    })();

    if res.is_err() {
        if touched_globals {
            // Atomically roll back `globalThis` to its pre-load state so a retry
            // sees every lazy placeholder and user override intact instead of
            // missing globals or half-initialized state.
            for (sym, getter, setter, attrs) in saved_placeholders {
                rt.define_own_accessor_property(global_obj, sym, getter, setter, attrs);
            }
            if let Some(fc) = fast_console_val {
                rt.define_own_data_property(
                    global_obj,
                    sym_console,
                    fc,
                    PropertyAttrs::DATA_DEFAULT,
                );
            }
            for saved in saved_overrides {
                match saved {
                    SavedGlobalProp::Data(sym, val, attrs) => {
                        rt.define_own_data_property(global_obj, sym, val, attrs);
                    }
                    SavedGlobalProp::Accessor(sym, getter, setter, attrs) => {
                        rt.define_own_accessor_property(global_obj, sym, getter, setter, attrs);
                    }
                }
            }
        }
        if let Some(node) = node_state_mut(&mut rt) {
            node.abort_loading_globals();
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::state::{NodeBootConfig, NodeState};

    #[test]
    fn bundle_load_unmarks_on_error() {
        let mut rt = Runtime::new();
        rt.set_host_state(Box::new(NodeState::from_boot(NodeBootConfig::default())));
        // On host unit tests (without shoken host_module_compile), compiling
        // bundle 1 returns an Err. ensure_bundle_loaded must unmark bundle 1
        // so a retry is attempted rather than silently returning Ok(()).
        let first = ensure_bundle_loaded(&mut rt, 1);
        assert!(first.is_err(), "expected host bundle compile failure");
        rt.pending_exception = JsValue::UNDEFINED;
        let second = ensure_bundle_loaded(&mut rt, 1);
        assert!(
            second.is_err(),
            "bundle 1 remained permanently marked loaded after error"
        );
    }
}
