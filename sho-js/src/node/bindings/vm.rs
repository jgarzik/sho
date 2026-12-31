//! Module loader (`resolveModule`, `builtinModules`), CommonJS wrapper, and `node:vm` bindings.

use crate::gc::{JsFunction, ObjectKind, PropertyAttrs};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{arg_bool, arg_str, arg_u32, set_prop};

// ---------------------------------------------------------------------------
// Loader, CommonJS Wrapper, WebAssembly, and `node:vm` Bindings
// ---------------------------------------------------------------------------

/// Active script transitions provide module names even without debug info.
pub(super) fn b_capture_stack_files(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    let omit = args
        .first()
        .and_then(|arg| arg.as_object_ref())
        .and_then(|obj| match &rt.heap.get_object(obj).kind {
            ObjectKind::Function(JsFunction::Compiled(f)) => Some(f.script_id),
            ObjectKind::Function(JsFunction::Bytecode(f)) => {
                f.parent_lazy.map(|p| p.0).or(f.module.lazy_owner_script_id)
            }
            _ => None,
        })
        .and_then(|id| {
            rt.scripts
                .get(id as usize)?
                .as_ref()?
                .module_specifier
                .clone()
        });
    let mut skipping = omit.is_some();
    let mut files = Vec::new();
    for index in (0..rt.active_scripts.len()).rev() {
        let id = rt.active_scripts[index] as usize;
        let Some((name, entry)) = rt
            .scripts
            .get(id)
            .and_then(Option::as_ref)
            .and_then(|s| Some((s.module_specifier.clone()?, s.module_entry)))
        else {
            continue;
        };
        if skipping {
            if Some(&name) == omit.as_ref() {
                skipping = false;
            }
            continue;
        }
        if files.is_empty() && Some(&name) == omit.as_ref() {
            continue;
        }
        let file = rt.alloc_string(name);
        rt.root(file)?;
        let (line, column) = entry.map_or((JsValue::NULL, JsValue::NULL), |(l, c)| {
            (
                JsValue::from_number(l as f64),
                JsValue::from_number(c as f64),
            )
        });
        let site = rt.alloc_array(vec![file, line, column]);
        rt.root(site)?;
        files.push(site);
    }
    Ok(rt.alloc_array(files))
}

pub(super) fn b_compile_cjs_wrapper(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw_src = arg_str(rt, args, 0)?;
    let filename = if args.len() > 1 && !args[1].is_undefined() && !args[1].is_null() {
        arg_str(rt, args, 1)?
    } else {
        String::new()
    };
    let clean = crate::node::strip_shebang(&raw_src);
    let stripped = crate::node::loader::preprocess_ts_source(rt, &filename, clean)?;
    let wrapped =
        format!("(function(exports, require, module, __filename, __dirname) {{\n{stripped}\n}})");
    let spec = (!filename.is_empty()).then_some(filename);
    crate::compiler::eval_cjs_wrapper_source(rt, &wrapped, spec)
}

pub(super) fn b_is_file_esm(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let path = arg_str(rt, args, 0)?;
    Ok(JsValue::from_bool(crate::node::loader::is_file_esm(
        rt, &path,
    )))
}

pub(super) fn b_require_esm_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let path = arg_str(rt, args, 0)?;
    crate::modules::require_esm_entry(rt, &path)
}

pub(super) fn b_set_node_hooks(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let name = arg_str(rt, args, 0)?;
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_root(name, val);
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_vm_run_in_this_context(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let src = arg_str(rt, args, 0)?;
    crate::compiler::eval_script_source(rt, &src, false)
}

/// Runs `src` with `sandbox_obj` acting as the global object while standard
/// built-in intrinsics remain accessible through a realm-scoped fallback proxy.
pub(super) fn b_vm_run_in_context(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let src = arg_str(rt, args, 0)?;
    let sandbox_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let Some(sandbox_ref) = sandbox_val.as_object_ref() else {
        rt.throw_type_error("contextifiedObject must be an object");
        return Err(JsThrow);
    };

    let mut rt = rt.shadow_scope();
    let saved_global = rt.global_obj;
    let orig_proto = rt.heap.get_object(sandbox_ref).proto();
    // Root `sandbox_val`, `saved_global`, `orig_proto`, and every GC-managed
    // binding in both `saved_lex` and `ctx_lex` BEFORE any allocation or swap
    // so GC cannot collect them while `global_obj`/`global_lex`/`proto` change.
    rt.root(sandbox_val)?;
    rt.root(JsValue::from_object(saved_global))?;
    if let Some(p) = orig_proto {
        rt.root(JsValue::from_object(p))?;
    }
    let saved_lex_vals: Vec<JsValue> = rt
        .vm_active_lex
        .as_ref()
        .map(|m| {
            m.values()
                .filter_map(|&(v, _)| v.as_gc_root().map(|_| v))
                .collect()
        })
        .unwrap_or_default();
    for v in saved_lex_vals {
        rt.root(v)?;
    }
    let ctx_lex_vals: Vec<JsValue> = crate::node::node_state(&rt)
        .and_then(|n| n.vm_lex_env(sandbox_ref))
        .map(|m| {
            m.values()
                .filter_map(|&(v, _)| v.as_gc_root().map(|_| v))
                .collect()
        })
        .unwrap_or_default();
    for v in ctx_lex_vals {
        rt.root(v)?;
    }

    let bridge = rt.alloc_object_with_proto(orig_proto);
    rt.root(JsValue::from_object(bridge))?;
    // Copy standard ECMA-262 intrinsic references (non-enumerable) onto `bridge`
    // so `Math`, `JSON`, `Array`, `Object`, `Error`, `Promise`, `console`, etc.
    // work inside the VM context without exposing host globals as own keys of `sandbox`.
    const STD_GLOBALS: &[&str] = &[
        "Object",
        "Function",
        "Array",
        "String",
        "Number",
        "Boolean",
        "Symbol",
        "BigInt",
        "Math",
        "Date",
        "RegExp",
        "Error",
        "TypeError",
        "RangeError",
        "SyntaxError",
        "ReferenceError",
        "URIError",
        "EvalError",
        "AggregateError",
        "JSON",
        "Promise",
        "Map",
        "Set",
        "WeakMap",
        "WeakSet",
        "Proxy",
        "Reflect",
        "ArrayBuffer",
        "SharedArrayBuffer",
        "DataView",
        "Int8Array",
        "Uint8Array",
        "Uint8ClampedArray",
        "Int16Array",
        "Uint16Array",
        "Int32Array",
        "Uint32Array",
        "Float32Array",
        "Float64Array",
        "BigInt64Array",
        "BigUint64Array",
        "parseInt",
        "parseFloat",
        "isNaN",
        "isFinite",
        "encodeURI",
        "encodeURIComponent",
        "decodeURI",
        "decodeURIComponent",
        "undefined",
        "NaN",
        "Infinity",
        "eval",
        "globalThis",
    ];
    for &name in STD_GLOBALS {
        let sym = rt.interner.intern(name);
        if name == "globalThis" {
            rt.define_own_data_property(bridge, sym, sandbox_val, PropertyAttrs::METHOD_DEFAULT);
        } else if let Ok(v) = rt.get_property_sym(JsValue::from_object(saved_global), sym)
            && !v.is_undefined()
        {
            rt.define_own_data_property(bridge, sym, v, PropertyAttrs::METHOD_DEFAULT);
        }
    }

    let saved_lex = rt.vm_active_lex.take();
    let ctx_lex = crate::node::node_state_mut(&mut rt)
        .and_then(|n| n.take_vm_lex_env(sandbox_ref))
        .unwrap_or_default();

    rt.set_object_proto(sandbox_ref, Some(bridge));
    rt.global_obj = sandbox_ref;
    rt.vm_active_lex = Some(ctx_lex);
    rt.sync_global_lex_header();
    let saved_fast_math = rt.fast_math_valid;
    rt.fast_math_valid = 0;
    let res = crate::compiler::eval_script_source(&mut rt, &src, false);
    if saved_fast_math != 0 && rt.math_intact {
        rt.fast_math_valid = 1;
    }
    let updated_lex = std::mem::replace(&mut rt.vm_active_lex, saved_lex).unwrap_or_default();
    rt.sync_global_lex_header();
    rt.global_obj = saved_global;
    rt.set_object_proto(sandbox_ref, orig_proto);
    if let Some(node) = crate::node::node_state_mut(&mut rt) {
        node.set_vm_lex_env(sandbox_ref, updated_lex);
    }
    res
}

pub(super) fn b_resolve_module(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let request = arg_str(rt, args, 0)?;
    let parent_dir = match args.get(1).copied() {
        Some(v) if !v.is_undefined() && !v.is_null() => rt.to_string_rust(v)?,
        _ => String::new(),
    };
    let is_esm = arg_bool(rt, args, 2);
    match crate::node::loader::resolve_module(rt, &request, &parent_dir, is_esm) {
        Ok(resolved) => Ok(rt.alloc_string(resolved)),
        Err(err) => {
            let mut rt = rt.shadow_scope();
            let proto = rt.intrinsics.error_proto;
            let err_val = rt.alloc_error(proto, "Error", &err.message);
            rt.root(err_val)?;
            let code_val = rt.alloc_string(err.code);
            if let Some(er) = err_val.as_object_ref() {
                set_prop(&mut rt, er, "code", code_val);
            }
            rt.pending_exception = err_val;
            Err(JsThrow)
        }
    }
}

pub(super) fn b_node_manifest(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    crate::node::manifest::build_js_manifest(rt)
}

pub(super) fn b_builtin_modules(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    let mut vals = Vec::with_capacity(crate::node::loader::BUILTIN_MODULES.len());
    for &name in crate::node::loader::BUILTIN_MODULES {
        let s = rt.alloc_string(name);
        rt.root(s)?;
        vals.push(s);
    }
    Ok(rt.alloc_array(vals))
}

pub(super) fn b_ensure_bundle_loaded(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let bundle_id = arg_u32(rt, args, 0, 0)?;
    crate::node::ensure_bundle_loaded(rt, bundle_id)?;
    Ok(JsValue::UNDEFINED)
}
