//! Zero-JS native fast `console` proxy that handles primitive `console.{log,info,debug,warn,error}`
//! without bootstrapping `GLOBALS_JS`, lazily delegating to the full Node `console` on demand.

use crate::ext::{HostClassOps, HostFnCallback, HostPropDescriptor, HostPropResult};
use crate::gc::PropertyAttrs;
use crate::node::globals::ensure_node_globals_loaded;
use crate::node::state::{node_state, node_state_mut};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsValue, SymId, format_number};

fn try_fast_format_console(rt: &Runtime, args: &[JsValue]) -> Option<String> {
    let mut out = String::new();
    for (i, &arg) in args.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        if arg.is_undefined() {
            out.push_str("undefined");
        } else if arg.is_null() {
            out.push_str("null");
        } else if let Some(b) = arg.as_bool() {
            out.push_str(if b { "true" } else { "false" });
        } else if let Some(n) = arg.as_number() {
            if n == 0.0 && n.is_sign_negative() {
                out.push_str("-0");
            } else {
                out.push_str(&format_number(n));
            }
        } else {
            let sref = arg.as_string_ref()?;
            let s = rt.heap.get_string(sref);
            if let Some(ascii) = s.as_ascii_str() {
                if i == 0 && args.len() > 1 && ascii.contains('%') {
                    return None;
                }
                out.push_str(ascii);
            } else {
                let text = s.to_rust_string_lossy();
                if i == 0 && args.len() > 1 && text.contains('%') {
                    return None;
                }
                out.push_str(&text);
            }
        }
    }
    out.push('\n');
    Some(out)
}

fn fast_console_dispatch(
    rt: &mut Runtime,
    is_stderr: bool,
    method: &str,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let globals_loaded = node_state(rt).is_some_and(|n| n.globals_loaded());
    if !globals_loaded && let Some(line) = try_fast_format_console(rt, args) {
        if let Some(node) = node_state(rt) {
            node.write_stdio(is_stderr, line.as_bytes());
        }
        return Ok(JsValue::UNDEFINED);
    }
    ensure_node_globals_loaded(rt)?;
    let real_console = node_state(rt)
        .and_then(|n| n.root("defaultConsole"))
        .unwrap_or(JsValue::UNDEFINED);
    let sym = rt.interner.intern(method);
    let func = rt.get_property_sym(real_console, sym)?;
    rt.call_value(func, real_console, args)
}

fn fast_console_log(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "log", args)
}

fn fast_console_info(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "info", args)
}

fn fast_console_debug(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, false, "debug", args)
}

fn fast_console_warn(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, true, "warn", args)
}

fn fast_console_err(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    fast_console_dispatch(rt, true, "error", args)
}

fn real_console_val(rt: &mut Runtime) -> JsResult<JsValue> {
    ensure_node_globals_loaded(rt)?;
    Ok(node_state(rt)
        .and_then(|n| n.root("defaultConsole"))
        .unwrap_or(JsValue::UNDEFINED))
}

fn fast_console_hook_get(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    _receiver: JsValue,
) -> JsResult<HostPropResult<JsValue>> {
    let globals_loaded = node_state(rt).is_some_and(|n| n.globals_loaded());
    if !globals_loaded && let Some(name) = rt.interner.try_get(key) {
        let root_key = match name {
            "log" => Some("fastConsoleLog"),
            "info" => Some("fastConsoleInfo"),
            "debug" => Some("fastConsoleDebug"),
            "warn" => Some("fastConsoleWarn"),
            "error" => Some("fastConsoleErr"),
            _ => None,
        };
        if let Some(rk) = root_key
            && let Some(f) = node_state(rt).and_then(|n| n.root(rk))
        {
            return Ok(HostPropResult::Handled(f));
        }
    }
    let real = real_console_val(rt)?;
    Ok(HostPropResult::Handled(rt.get_property_sym(real, key)?))
}

fn fast_console_hook_set(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    value: JsValue,
    _receiver: JsValue,
    strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    rt.set_property_sym(real, key, value, strict)?;
    Ok(HostPropResult::Handled(true))
}

fn fast_console_hook_has(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(HostPropResult::Handled(false));
    };
    Ok(HostPropResult::Handled(rt.has_property_sym(r, key)))
}

fn fast_console_hook_delete(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let real = real_console_val(rt)?;
    let ok = rt.delete_property_sym(real, key, strict)?;
    Ok(HostPropResult::Handled(ok))
}

fn fast_console_hook_get_own_property(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<Option<HostPropDescriptor>>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(HostPropResult::Handled(None));
    };
    if let Some(prop) = rt.heap.get_object(r).lookup_prop(&rt.shapes, key) {
        let val = rt.heap.get_object(r).slots[prop.slot as usize];
        if val.as_accessor_ref().is_some() {
            // Never expose raw internal TAG_ACCESSOR values as a data descriptor.
            return Ok(HostPropResult::NotHandled);
        }
        Ok(HostPropResult::Handled(Some(HostPropDescriptor {
            value: val,
            writable: prop.attrs.writable(),
            enumerable: prop.attrs.enumerable(),
            configurable: prop.attrs.configurable(),
        })))
    } else {
        Ok(HostPropResult::Handled(None))
    }
}

fn fast_console_hook_own_keys(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
) -> JsResult<Vec<SymId>> {
    let real = real_console_val(rt)?;
    let Some(r) = real.as_object_ref() else {
        return Ok(Vec::new());
    };
    let keys = rt.own_enumerable_keys(r)?;
    Ok(keys
        .iter()
        .map(|k| rt.interner.intern_js_string(k))
        .collect())
}

static FAST_CONSOLE_OPS: HostClassOps = HostClassOps {
    get: Some(fast_console_hook_get),
    set: Some(fast_console_hook_set),
    has: Some(fast_console_hook_has),
    delete: Some(fast_console_hook_delete),
    get_own_property: Some(fast_console_hook_get_own_property),
    own_keys: Some(fast_console_hook_own_keys),
    trace: None,
    finalize: None,
};

/// Installs the lazy native `console` host object on `globalThis`.
pub(super) fn install_fast_console(rt: &mut Runtime) -> JsResult<()> {
    let global_obj = rt.global_obj;
    let mut rt = rt.shadow_scope();
    let fast_console_methods: [(&str, &str, HostFnCallback); 5] = [
        ("log", "fastConsoleLog", fast_console_log),
        ("info", "fastConsoleInfo", fast_console_info),
        ("debug", "fastConsoleDebug", fast_console_debug),
        ("warn", "fastConsoleWarn", fast_console_warn),
        ("error", "fastConsoleErr", fast_console_err),
    ];
    let mut method_vals: Vec<(&str, JsValue)> = Vec::with_capacity(fast_console_methods.len());
    for &(name, root_key, cb) in &fast_console_methods {
        let id = rt.register_host_fn(cb);
        let fn_val = JsValue::from_object(rt.alloc_host_fn(name, id, 0, false));
        rt.root(fn_val)?;
        method_vals.push((root_key, fn_val));
    }

    let cls_id = rt.register_host_class(FAST_CONSOLE_OPS);
    let proto = rt.intrinsics.object_proto;
    let fast_console = JsValue::from_object(rt.alloc_host_object(cls_id, 0, Some(proto)));
    rt.root(fast_console)?;

    if let Some(node) = node_state_mut(&mut rt) {
        node.set_root("fastConsole", fast_console);
        for (root_key, fn_val) in method_vals {
            node.set_root(root_key, fn_val);
        }
    }

    let sym_console = rt.interner.intern("console");
    rt.define_own_data_property(
        global_obj,
        sym_console,
        fast_console,
        PropertyAttrs::DATA_DEFAULT,
    );
    Ok(())
}
