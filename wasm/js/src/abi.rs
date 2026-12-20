//! Exported C-ABI runtime helpers (`js_rt_*`) imported under `"env"` by
//! dynamically compiled JS-to-WASM modules, plus the `eval_ipc` guest entrypoint.

use crate::compiler::eval_script_source;
use crate::gc::{
    GenResumeKind, JsEnv, JsFunction, JsObject, ObjectKind, PrivateKind, PropertyAttrs, SuspendKind,
};
use crate::host::{host_ipc_recv, host_ipc_send};
use crate::intern::{
    SYM_DONE, SYM_LENGTH, SYM_PROTOTYPE, SYM_RETURN, SYM_THROW, SYM_VALUE, SYM_WK_ITERATOR,
};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, ShapeId, SymId};

/// Shared unary operator tags between `compiler.rs` and `abi.rs`.
pub const UNOP_NEG: u32 = 0;
pub const UNOP_POS: u32 = 1;
pub const UNOP_NOT: u32 = 2;
pub const UNOP_BIT_NOT: u32 = 3;
pub const UNOP_TYPEOF: u32 = 4;
pub const UNOP_VOID: u32 = 5;

/// Shared intrinsic unary `Math.*` operator tags between `compiler` and `abi.rs`.
pub const MATH_UNOP_SQRT: u32 = 0;
pub const MATH_UNOP_ABS: u32 = 1;
pub const MATH_UNOP_FLOOR: u32 = 2;
pub const MATH_UNOP_CEIL: u32 = 3;
pub const MATH_UNOP_TRUNC: u32 = 4;

/// Shared binary operator tags between `compiler.rs` and `abi.rs`.
pub const BINOP_ADD: u32 = 0;
pub const BINOP_SUB: u32 = 1;
pub const BINOP_MUL: u32 = 2;
pub const BINOP_DIV: u32 = 3;
pub const BINOP_MOD: u32 = 4;
pub const BINOP_POW: u32 = 5;
pub const BINOP_EQ: u32 = 6;
pub const BINOP_NEQ: u32 = 7;
pub const BINOP_STRICT_EQ: u32 = 8;
pub const BINOP_STRICT_NEQ: u32 = 9;
pub const BINOP_LT: u32 = 10;
pub const BINOP_LE: u32 = 11;
pub const BINOP_GT: u32 = 12;
pub const BINOP_GE: u32 = 13;
pub const BINOP_BIT_AND: u32 = 14;
pub const BINOP_BIT_OR: u32 = 15;
pub const BINOP_BIT_XOR: u32 = 16;
pub const BINOP_SHL: u32 = 17;
pub const BINOP_SHR: u32 = 18;
pub const BINOP_USHR: u32 = 19;
pub const BINOP_IN: u32 = 20;
pub const BINOP_INSTANCEOF: u32 = 21;

/// Reborrows `&mut Runtime` from the `rt_ptr` passed through `invoke_compiled`
/// for the strictly bounded duration of a single ABI callback.
#[inline]
fn with_rt<R>(rt_ptr: u32, f: impl FnOnce(&mut Runtime) -> R) -> R {
    // SAFETY: `rt_ptr` is the linear-memory address of the active `Runtime`
    // passed by `Runtime::invoke_compiled` into compiled JS code. The outer
    // `Runtime` reference is dormant while compiled JS executes, so creating a
    // short-lived child `&mut Runtime` here forms a strict LIFO reborrow chain.
    let rt = unsafe { &mut *(rt_ptr as usize as *mut Runtime) };
    f(rt)
}

#[inline]
fn to_status(res: JsResult<()>) -> i32 {
    if res.is_ok() { 0 } else { 1 }
}

// ---------------------------------------------------------------------------
// Frame & Shadow Stack
// ---------------------------------------------------------------------------

/// Cold helper invoked by compiled JS prologues when the inline
/// `ShadowStack` capacity check fails.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_stack_overflow(rt_ptr: u32) {
    with_rt(rt_ptr, |rt| {
        rt.throw_range_error("Maximum call stack size exceeded");
    });
}

// ---------------------------------------------------------------------------
// Environments & Closures
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_set_meta(
    rt_ptr: u32,
    env_ref: u32,
    script_id: u32,
    meta_idx: u32,
    is_var_env: u32,
) {
    with_rt(rt_ptr, |rt| {
        if env_ref == u32::MAX {
            return;
        }
        let names = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .env_metas[meta_idx as usize]
            .clone();
        let env = rt.heap.get_env_mut(GcRef(env_ref));
        env.names = names;
        env.is_var_env = is_var_env != 0;
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_add_var(rt_ptr: u32, env_ref: u32, sym_id: u32) {
    with_rt(rt_ptr, |rt| {
        let sym = SymId(sym_id);
        let mut cur = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        let mut target_var_env = None;
        while let Some(er) = cur {
            let env = rt.heap.get_env(er);
            if env.is_var_env {
                target_var_env = Some(er);
                break;
            }
            cur = env.parent;
        }
        let Some(target) = target_var_env else {
            if !rt.has_own_property(rt.global_obj, sym) {
                rt.define_own_data_property(
                    rt.global_obj,
                    sym,
                    JsValue::UNDEFINED,
                    PropertyAttrs::new(true, true, true),
                );
            }
            return;
        };
        let env = rt.heap.get_env_mut(target);
        if !env.names.iter().any(|&(s, _)| s == sym) {
            env.names.push((sym, false));
            env.slots.push(JsValue::UNDEFINED);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_or_global_typeof(
    rt_ptr: u32,
    env_ref: u32,
    sym_id: u32,
    dst: u32,
) -> i32 {
    let r = with_rt(rt_ptr, |rt| {
        let sym = SymId(sym_id);
        let mut cur = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        while let Some(er) = cur {
            let env = rt.heap.get_env(er);
            if let Some(pos) = env.names.iter().position(|&(s, _)| s == sym) {
                let val = env.slots[pos];
                if val.is_empty() {
                    rt.throw_reference_error("Cannot access lexical binding before initialization");
                    return 1;
                }
                let ty = rt.typeof_str(val).to_owned();
                let s = rt.alloc_string(ty);
                rt.shadow.set(dst as usize, s);
                return 0;
            }
            cur = env.parent;
        }
        -1
    });
    if r < 0 {
        js_rt_global_typeof(rt_ptr, sym_id, dst)
    } else {
        r
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_or_global_get(rt_ptr: u32, env_ref: u32, sym_id: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let sym = SymId(sym_id);
        let mut cur = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        while let Some(er) = cur {
            let env = rt.heap.get_env(er);
            if let Some(pos) = env.names.iter().position(|&(s, _)| s == sym) {
                let val = env.slots[pos];
                if val.is_empty() {
                    rt.throw_reference_error("Cannot access lexical binding before initialization");
                    return 1;
                }
                rt.shadow.set(dst as usize, val);
                return 0;
            }
            cur = env.parent;
        }
        match rt.get_global_binding(sym) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_or_global_set(
    rt_ptr: u32,
    env_ref: u32,
    sym_id: u32,
    src: u32,
    strict: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let sym = SymId(sym_id);
        let val = rt.shadow.get(src as usize);
        let mut cur = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        while let Some(er) = cur {
            let found = {
                let env = rt.heap.get_env(er);
                env.names
                    .iter()
                    .position(|&(s, _)| s == sym)
                    .map(|pos| (pos, env.names[pos].1, env.slots[pos].is_empty()))
            };
            if let Some((pos, is_const, is_tdz)) = found {
                if is_tdz {
                    rt.throw_reference_error("Cannot access lexical binding before initialization");
                    return 1;
                }
                if is_const {
                    rt.throw_type_error("Assignment to constant variable");
                    return 1;
                }
                rt.heap.get_env_mut(er).slots[pos] = val;
                return 0;
            }
            cur = rt.heap.get_env(er).parent;
        }
        match rt.set_global_binding(sym, val, strict != 0) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_new_target(rt_ptr: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let nt = rt
            .new_target_stack
            .last()
            .copied()
            .unwrap_or(JsValue::UNDEFINED);
        rt.shadow.set(dst as usize, nt);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_template_obj(rt_ptr: u32, script_id: u32, site_idx: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        if let Some(cached) = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .template_sites[site_idx as usize]
            .2
        {
            rt.shadow.set(dst as usize, JsValue::from_object(cached));
            return;
        }
        let (cooked_refs, raw_refs) = {
            let site = &rt.scripts[script_id as usize]
                .as_ref()
                .expect("script registered")
                .template_sites[site_idx as usize];
            (site.0.clone(), site.1.clone())
        };
        let cooked_elems: Vec<JsValue> = cooked_refs
            .into_iter()
            .map(|o| o.map_or(JsValue::UNDEFINED, JsValue::from_string))
            .collect();
        let raw_elems: Vec<JsValue> = raw_refs.into_iter().map(JsValue::from_string).collect();
        let cooked_arr = {
            let mut rt = rt.inhibit_gc();
            let raw_arr = rt.alloc_array(raw_elems);
            let raw_ref = raw_arr.as_object_ref().unwrap();
            let raw_obj = rt.heap.get_object_mut(raw_ref);
            raw_obj.extensible = false;
            raw_obj.sealed_elements = true;
            raw_obj.frozen_elements = true;
            let cooked_arr = rt.alloc_array(cooked_elems);
            let cooked_ref = cooked_arr.as_object_ref().unwrap();
            let sym_raw = rt.interner.intern("raw");
            rt.define_own_data_property(cooked_ref, sym_raw, raw_arr, PropertyAttrs::CONST_HIDDEN);
            let cooked_obj = rt.heap.get_object_mut(cooked_ref);
            cooked_obj.extensible = false;
            cooked_obj.sealed_elements = true;
            cooked_obj.frozen_elements = true;
            if let Some(script) = rt.scripts[script_id as usize].as_mut() {
                script.template_sites[site_idx as usize].2 = Some(cooked_ref);
            }
            cooked_arr
        };
        rt.shadow.set(dst as usize, cooked_arr);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_direct_eval(
    rt_ptr: u32,
    callee_slot: u32,
    this_slot: u32,
    args_arr_slot: u32,
    env_ref: u32,
    caller_strict: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee = rt.shadow.get(callee_slot as usize);
        let this_val = rt.shadow.get(this_slot as usize);
        let args_arr = rt.shadow.get(args_arr_slot as usize);
        let args: Vec<JsValue> = if let Some(r) = args_arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            elems.to_vec()
        } else {
            Vec::new()
        };
        // If `eval` was shadowed or replaced, invoke it as an ordinary function call!
        if callee.to_bits() != JsValue::from_object(rt.intrinsics.eval_fn).to_bits() {
            return match rt.call_value(callee, JsValue::UNDEFINED, &args) {
                Ok(v) => {
                    rt.shadow.set(dst as usize, v);
                    0
                }
                Err(JsThrow) => 1,
            };
        }
        let arg0 = args.first().copied().unwrap_or(JsValue::UNDEFINED);
        let Some(s_ref) = arg0.as_string_ref() else {
            rt.shadow.set(dst as usize, arg0);
            return 0;
        };
        let src = rt.heap.get_string(s_ref).to_rust_string_lossy();
        let cur_env = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        let Some(compiler) = rt.direct_eval_compiler else {
            rt.throw_type_error("direct eval compiler not initialized");
            return 1;
        };
        match compiler(rt, &src, cur_env, caller_strict != 0, this_val) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_module_import_get(
    rt_ptr: u32,
    script_id: u32,
    import_idx: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let (env_ref, slot) = rt.scripts[script_id as usize]
            .as_ref()
            .expect("module script registered")
            .import_cells[import_idx as usize];
        let val = rt.heap.get_env(env_ref).slots[slot as usize];
        if val.is_empty() {
            rt.throw_reference_error("Cannot access imported binding before initialization");
            return 1;
        }
        rt.shadow.set(dst as usize, val);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_module_ns_get(rt_ptr: u32, script_id: u32, ns_idx: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let ns_ref = rt.scripts[script_id as usize]
            .as_ref()
            .expect("module script registered")
            .import_namespaces[ns_idx as usize];
        rt.shadow.set(dst as usize, JsValue::from_object(ns_ref));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_module_meta(rt_ptr: u32, script_id: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let meta = rt.scripts[script_id as usize]
            .as_ref()
            .expect("module script registered")
            .module_meta
            .map_or(JsValue::UNDEFINED, JsValue::from_object);
        rt.shadow.set(dst as usize, meta);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_dynamic_import(
    rt_ptr: u32,
    script_id: u32,
    spec_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let spec_val = rt.shadow.get(spec_slot as usize);
        let spec_str = match rt.to_string_rust(spec_val) {
            Ok(s) => s,
            Err(JsThrow) => {
                // Dynamic `import(expr)` rejects its returned Promise on ToString throw!
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let p = rt.alloc_promise(rt.intrinsics.promise_proto);
                rt.reject_promise(p, exc);
                rt.shadow.set(dst as usize, JsValue::from_object(p));
                return 0;
            }
        };
        let referrer = rt
            .scripts
            .get(script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.module_specifier.clone());
        match crate::modules::dynamic_import(rt, referrer.as_deref(), &spec_str) {
            Ok(prom) => {
                rt.shadow.set(dst as usize, prom);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_new(rt_ptr: u32, parent_env: u32, n_slots: u32, root_slot: u32) -> u32 {
    with_rt(rt_ptr, |rt| {
        let parent = if parent_env == u32::MAX {
            None
        } else {
            Some(GcRef(parent_env))
        };
        let env_ref = rt.alloc_env(parent, n_slots as usize);
        rt.shadow
            .set(root_slot as usize, JsValue::from_env(env_ref));
        env_ref.0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_clone(rt_ptr: u32, env_ref: u32, root_slot: u32) -> u32 {
    with_rt(rt_ptr, |rt| {
        let cloned = rt.heap.get_env(GcRef(env_ref)).clone();
        rt.maybe_gc();
        let new_ref = rt.heap.alloc_env(cloned);
        rt.shadow
            .set(root_slot as usize, JsValue::from_env(new_ref));
        new_ref.0
    })
}

fn walk_env(rt: &Runtime, mut env_ref: u32, hops: u32) -> &JsEnv {
    for _ in 0..hops {
        env_ref = rt
            .heap
            .get_env(GcRef(env_ref))
            .parent
            .expect("valid outer env chain")
            .0;
    }
    rt.heap.get_env(GcRef(env_ref))
}

fn walk_env_ref(rt: &Runtime, mut env_ref: u32, hops: u32) -> GcRef {
    for _ in 0..hops {
        env_ref = rt
            .heap
            .get_env(GcRef(env_ref))
            .parent
            .expect("valid outer env chain")
            .0;
    }
    GcRef(env_ref)
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_init(rt_ptr: u32, env_ref: u32, slot: u32, src: u32) {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        rt.heap.get_env_mut(GcRef(env_ref)).slots[slot as usize] = val;
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_get(rt_ptr: u32, env_ref: u32, hops: u32, slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = walk_env(rt, env_ref, hops).slots[slot as usize];
        if val.is_empty() {
            rt.throw_reference_error("Cannot access lexical binding before initialization");
            return 1;
        }
        rt.shadow.set(dst as usize, val);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_set(
    rt_ptr: u32,
    env_ref: u32,
    hops_slot: u64,
    src: u32,
    is_const: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let hops = hops_slot as u32;
        let slot = (hops_slot >> 32) as u32;
        let target = walk_env_ref(rt, env_ref, hops);
        let cur = rt.heap.get_env(target).slots[slot as usize];
        if cur.is_empty() {
            rt.throw_reference_error("Cannot access lexical binding before initialization");
            return 1;
        }
        if is_const != 0 {
            rt.throw_type_error("Assignment to constant variable");
            return 1;
        }
        let val = rt.shadow.get(src as usize);
        rt.heap.get_env_mut(target).slots[slot as usize] = val;
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_make_closure(
    rt_ptr: u32,
    script_id: u32,
    fn_idx: u32,
    env_ref: u32,
    dst: u32,
) {
    with_rt(rt_ptr, |rt| {
        let meta = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .funcs[fn_idx as usize];
        let env = if env_ref == u32::MAX {
            None
        } else {
            Some(GcRef(env_ref))
        };
        let fn_ref = rt.alloc_compiled_fn_meta(script_id, meta, env);
        rt.shadow.set(dst as usize, JsValue::from_object(fn_ref));
    });
}

// ---------------------------------------------------------------------------
// Constants & Globals
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_const_str(rt_ptr: u32, script_id: u32, str_idx: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let r = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .const_strings[str_idx as usize];
        rt.shadow.set(dst as usize, JsValue::from_string(r));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_script_sym(rt_ptr: u32, script_id: u32, sym_idx: u32) -> u32 {
    with_rt(rt_ptr, |rt| {
        rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .const_syms[sym_idx as usize]
            .0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_script_shape(rt_ptr: u32, script_id: u32, shape_idx: u32) -> u32 {
    with_rt(rt_ptr, |rt| {
        rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .const_shapes[shape_idx as usize]
            .0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_const_bigint(rt_ptr: u32, script_id: u32, bi_idx: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let r = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered")
            .const_bigints[bi_idx as usize];
        rt.shadow.set(dst as usize, JsValue::from_bigint(r));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_new_regexp(
    rt_ptr: u32,
    script_id: u32,
    pat_idx: u32,
    flags_idx: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let script = rt.scripts[script_id as usize]
            .as_ref()
            .expect("script registered");
        let pat_ref = script.const_strings[pat_idx as usize];
        let flags_ref = script.const_strings[flags_idx as usize];
        let pattern = rt.heap.get_string(pat_ref).to_rust_string_lossy();
        let flags = rt.heap.get_string(flags_ref).to_rust_string_lossy();
        to_status((|| {
            let re_ref = rt.alloc_regexp(&pattern, &flags, None)?;
            rt.shadow.set(dst as usize, JsValue::from_object(re_ref));
            Ok(())
        })())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_lex_decl(rt_ptr: u32, sym: u32, is_const: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let name = SymId(sym);
        rt.define_global_lex(name, JsValue::EMPTY, is_const != 0);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_lex_init(rt_ptr: u32, sym: u32, src: u32, is_const: u32) {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        rt.define_global_lex(SymId(sym), val, is_const != 0);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_var_decl(rt_ptr: u32, sym: u32) {
    with_rt(rt_ptr, |rt| {
        let key = SymId(sym);
        if !rt.has_own_property(rt.global_obj, key) {
            rt.define_own_data_property(
                rt.global_obj,
                key,
                JsValue::UNDEFINED,
                PropertyAttrs::DATA_DEFAULT,
            );
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_var_set(rt_ptr: u32, sym: u32, src: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        let global = JsValue::from_object(rt.global_obj);
        to_status(
            rt.set_property_sym(global, SymId(sym), val, false)
                .map(|_| ()),
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_get(rt_ptr: u32, sym: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| match rt.get_global_binding(SymId(sym)) {
        Ok(v) => {
            rt.shadow.set(dst as usize, v);
            0
        }
        Err(JsThrow) => 1,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_typeof(rt_ptr: u32, sym: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let name = SymId(sym);
        if let Some((val, _)) = rt.get_global_lex_entry(name) {
            if val.is_empty() {
                let s = rt.interner.get(name).into_owned();
                rt.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return 1;
            }
            let t = rt.typeof_str(val).to_owned();
            let s = rt.alloc_string(t);
            rt.shadow.set(dst as usize, s);
            return 0;
        }
        let val = if rt.has_property_sym(rt.global_obj, name) {
            match rt.get_property_sym(JsValue::from_object(rt.global_obj), name) {
                Ok(v) => v,
                Err(JsThrow) => return 1,
            }
        } else {
            JsValue::UNDEFINED
        };
        let t = rt.typeof_str(val).to_owned();
        let s = rt.alloc_string(t);
        rt.shadow.set(dst as usize, s);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_global_set(rt_ptr: u32, sym: u32, src: u32, strict: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        to_status(rt.set_global_binding(SymId(sym), val, strict != 0))
    })
}

// ---------------------------------------------------------------------------
// Operators & Coercions
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_to_bool(rt_ptr: u32, src: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        i32::from(rt.to_boolean(val))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_inc_dec(rt_ptr: u32, old_slot: u32, new_slot: u32, delta_sign: i32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(old_slot as usize);
        match rt.to_numeric(val) {
            Ok(num) => {
                rt.shadow.set(old_slot as usize, num);
                if let Some(br) = num.as_bigint_ref() {
                    let one = crate::bigint::JsBigInt::one();
                    let next = if delta_sign >= 0 {
                        rt.heap.get_bigint(br).add(&one)
                    } else {
                        rt.heap.get_bigint(br).sub(&one)
                    };
                    let next_v = rt.alloc_bigint(next);
                    rt.shadow.set(new_slot as usize, next_v);
                } else {
                    let n = num.as_number().unwrap();
                    let delta = if delta_sign >= 0 { 1.0 } else { -1.0 };
                    rt.shadow
                        .set(new_slot as usize, JsValue::from_number(n + delta));
                }
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_concat_str(rt_ptr: u32, lhs: u32, rhs: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let a = rt.shadow.get(lhs as usize);
        let b = rt.shadow.get(rhs as usize);
        let Ok(sa) = rt.to_js_string(a) else {
            return 1;
        };
        let Ok(sb) = rt.to_js_string(b) else {
            return 1;
        };
        let s = rt.alloc_string(sa.concat(&sb));
        rt.shadow.set(dst as usize, s);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_unary(rt_ptr: u32, op: u32, src: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(src as usize);
        let res: JsResult<JsValue> = match op {
            UNOP_NEG => rt.op_neg(val),
            UNOP_POS => rt.to_number(val).map(JsValue::from_number),
            UNOP_NOT => Ok(JsValue::from_bool(!rt.to_boolean(val))),
            UNOP_BIT_NOT => rt.op_bit_not(val),
            UNOP_TYPEOF => {
                let s = rt.typeof_str(val).to_owned();
                Ok(rt.alloc_string(s))
            }
            UNOP_VOID => Ok(JsValue::UNDEFINED),
            _ => Ok(JsValue::UNDEFINED),
        };
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_binop(rt_ptr: u32, op: u32, lhs: u32, rhs: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let a = rt.shadow.get(lhs as usize);
        let b = rt.shadow.get(rhs as usize);
        let res: JsResult<JsValue> = match op {
            BINOP_ADD => rt.op_add(a, b),
            BINOP_SUB => rt.op_sub(a, b),
            BINOP_MUL => rt.op_mul(a, b),
            BINOP_DIV => rt.op_div(a, b),
            BINOP_MOD => rt.op_mod(a, b),
            BINOP_POW => rt.op_pow(a, b),
            BINOP_EQ => rt.abstract_eq(a, b).map(JsValue::from_bool),
            BINOP_NEQ => rt.abstract_eq(a, b).map(|v| JsValue::from_bool(!v)),
            BINOP_STRICT_EQ => Ok(JsValue::from_bool(rt.strict_eq(a, b))),
            BINOP_STRICT_NEQ => Ok(JsValue::from_bool(!rt.strict_eq(a, b))),
            BINOP_LT => rt.op_lt(a, b).map(JsValue::from_bool),
            BINOP_LE => rt.op_le(a, b).map(JsValue::from_bool),
            BINOP_GT => rt.op_gt(a, b).map(JsValue::from_bool),
            BINOP_GE => rt.op_ge(a, b).map(JsValue::from_bool),
            BINOP_BIT_AND => rt.op_bit_and(a, b),
            BINOP_BIT_OR => rt.op_bit_or(a, b),
            BINOP_BIT_XOR => rt.op_bit_xor(a, b),
            BINOP_SHL => rt.op_shl(a, b),
            BINOP_SHR => rt.op_shr(a, b),
            BINOP_USHR => rt.op_ushr(a, b),
            BINOP_IN => rt.in_op(a, b).map(JsValue::from_bool),
            BINOP_INSTANCEOF => rt.instanceof_op(a, b).map(JsValue::from_bool),
            _ => Ok(JsValue::UNDEFINED),
        };
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

// ---------------------------------------------------------------------------
// Objects, Arrays, Properties, Classes, Iteration
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_new_object(rt_ptr: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let obj = rt.alloc_ordinary_object();
        rt.shadow.set(dst as usize, obj);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_new_object_shape(
    rt_ptr: u32,
    shape_id: u32,
    vals_base: u32,
    count: u32,
    dst: u32,
) {
    with_rt(rt_ptr, |rt| {
        rt.maybe_gc();
        let n = count as usize;
        let base = vals_base as usize;
        let slots = if n <= crate::gc::INLINE_PROP_SLOTS {
            let mut data = [JsValue::EMPTY; crate::gc::INLINE_PROP_SLOTS];
            for (i, dst_slot) in data.iter_mut().enumerate().take(n) {
                *dst_slot = rt.shadow.get(base + i);
            }
            crate::gc::PropSlots::from_inline_array(n as u32, data)
        } else {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                v.push(rt.shadow.get(base + i));
            }
            crate::gc::PropSlots::from_vec(v)
        };
        let shape = ShapeId(shape_id);
        let cached = rt.shapes.get(shape).has_index_props;
        let has_index_props = if cached != 0 {
            cached == 2
        } else {
            let has = rt.shapes.get(shape).props.iter().any(|p| {
                rt.interner
                    .try_get(p.key)
                    .is_some_and(|s| crate::value::parse_array_index_str(s).is_some())
            });
            rt.shapes.get_mut(shape).has_index_props = if has { 2 } else { 1 };
            has
        };
        let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
        obj.shape = shape;
        obj.slots = slots;
        obj.has_index_props = has_index_props;
        let r = rt.heap.alloc_object(obj);
        rt.shadow.set(dst as usize, JsValue::from_object(r));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_define_prop_sym(rt_ptr: u32, obj_slot: u32, sym: u32, val_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        if let Some(obj_ref) = obj.as_object_ref() {
            rt.define_own_data_property(obj_ref, SymId(sym), val, PropertyAttrs::DATA_DEFAULT);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_new_array(rt_ptr: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let arr = rt.alloc_array(Vec::new());
        rt.shadow.set(dst as usize, arr);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_push(rt_ptr: u32, arr_slot: u32, val_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        if let Some(r) = arr.as_object_ref()
            && let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind
        {
            elems.push(val);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_push_hole(rt_ptr: u32, arr_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        if let Some(r) = arr.as_object_ref()
            && let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind
        {
            elems.push(JsValue::EMPTY);
        }
    });
}

/// Intrinsic `Array.prototype.push` single-argument helper invoked by the inline
/// `arr.push(x)` fast path on capacity growth or post-arg array freeze/seal.
/// Direct register-passing fast helpers for `Map.prototype.{get,set,has,delete}`
/// and `Set.prototype.{add,has,delete}` when the receiver is a plain `Map`/`Set`
/// inheriting an unmutated intrinsic prototype (zero `ShadowStack` spills).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_map_get_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) -> u64 {
    with_rt(rt_ptr, |rt| {
        crate::builtins::map_get(rt, GcRef(obj_ref), JsValue::from_bits(key_bits))
            .unwrap_or(JsValue::UNDEFINED)
            .to_bits()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_map_set_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64, val_bits: u64) {
    with_rt(rt_ptr, |rt| {
        crate::builtins::map_set(
            rt,
            GcRef(obj_ref),
            JsValue::from_bits(key_bits),
            JsValue::from_bits(val_bits),
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_map_has_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) -> i32 {
    with_rt(rt_ptr, |rt| {
        i32::from(crate::builtins::map_has(
            rt,
            GcRef(obj_ref),
            JsValue::from_bits(key_bits),
        ))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_map_delete_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) -> i32 {
    with_rt(rt_ptr, |rt| {
        i32::from(crate::builtins::map_delete(
            rt,
            GcRef(obj_ref),
            JsValue::from_bits(key_bits),
        ))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_add_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) {
    with_rt(rt_ptr, |rt| {
        crate::builtins::set_add(rt, GcRef(obj_ref), JsValue::from_bits(key_bits));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_has_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) -> i32 {
    with_rt(rt_ptr, |rt| {
        i32::from(crate::builtins::set_has(
            rt,
            GcRef(obj_ref),
            JsValue::from_bits(key_bits),
        ))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_delete_fast(rt_ptr: u32, obj_ref: u32, key_bits: u64) -> i32 {
    with_rt(rt_ptr, |rt| {
        i32::from(crate::builtins::set_delete(
            rt,
            GcRef(obj_ref),
            JsValue::from_bits(key_bits),
        ))
    })
}

/// Direct register-passing fast helper for `Promise.prototype.then(onFul, onRej)`
/// when receiver is a plain `%Promise%` inheriting an intact prototype.
/// Returns the child `Promise` `JsValue` bits, or `V_EMPTY` on pending exception.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_promise_then_fast(
    rt_ptr: u32,
    p_ref: u32,
    on_ful_bits: u64,
    on_rej_bits: u64,
) -> u64 {
    with_rt(rt_ptr, |rt| {
        let p_ref = GcRef(p_ref);
        let on_ful = JsValue::from_bits(on_ful_bits);
        let on_rej = JsValue::from_bits(on_rej_bits);
        let is_fast = {
            let obj = rt.heap.get_object(p_ref);
            matches!(obj.kind, ObjectKind::Promise(_))
                && obj.shape == crate::gc::ShapeTable::EMPTY
                && obj.proto_raw == rt.fast_promise_proto
        };
        if is_fast {
            let proto = rt.intrinsics.promise_proto;
            rt.maybe_gc_with_extra(
                &[on_ful, on_rej],
                &[
                    crate::value::GcRoot::Object(p_ref),
                    crate::value::GcRoot::Object(proto),
                ],
            );
            let mut obj = JsObject::new_ordinary(Some(proto));
            obj.kind = ObjectKind::Promise(rt.heap.take_promise_data());
            let child_ref = rt.heap.alloc_object(obj);
            rt.perform_promise_then_target(
                p_ref,
                on_ful,
                on_rej,
                crate::gc::PromiseTarget::Direct(child_ref),
            );
            return JsValue::from_object(child_ref).to_bits();
        }
        // Root receiver and both callbacks across the fallback `call_native`,
        // which may invoke user `Symbol.species` / subclass constructors and GC.
        let saved_sp = rt.shadow.sp();
        let p_val = JsValue::from_object(p_ref);
        if rt.shadow.push(p_val).is_none()
            || rt.shadow.push(on_ful).is_none()
            || rt.shadow.push(on_rej).is_none()
        {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return crate::value::V_EMPTY;
        }
        let res = crate::builtins::call_native(
            rt,
            crate::gc::NativeFn::PromiseProtoThen,
            p_val,
            &[on_ful, on_rej],
            false,
        );
        rt.shadow.pop_to(saved_sp);
        match res {
            Ok(v) => v.to_bits(),
            Err(JsThrow) => crate::value::V_EMPTY,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_push_intrinsic(
    rt_ptr: u32,
    arr_slot: u32,
    val_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        if let Some(r) = arr.as_object_ref() {
            let obj = rt.heap.get_object_mut(r);
            if obj.extensible
                && !obj.is_proto
                && !obj.sealed_elements
                && !obj.frozen_elements
                && obj.shape == crate::gc::ShapeTable::EMPTY
                && obj.proto_raw == rt.fast_array_proto
                && let ObjectKind::Array(elems) = &mut obj.kind
            {
                elems.push(val);
                rt.shadow
                    .set(dst as usize, JsValue::from_number(elems.len() as f64));
                return 0;
            }
        }
        match crate::builtins::call_native(
            rt,
            crate::gc::NativeFn::ArrayProtoPush,
            arr,
            &[val],
            false,
        ) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Intrinsic `String.prototype.charCodeAt` fallback for out-of-bounds or
/// non-integer indices on string primitives.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_str_char_code_at(rt_ptr: u32, s_slot: u32, idx_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let s = rt.shadow.get(s_slot as usize);
        let idx = rt.shadow.get(idx_slot as usize);
        match crate::builtins::call_native(
            rt,
            crate::gc::NativeFn::StringProtoCharCodeAt,
            s,
            &[idx],
            false,
        ) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Direct intrinsic `String.prototype.slice(start, end)` helper bypassing
/// property lookup and `call_value` overhead when `String.prototype` is intact.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_str_slice(
    rt_ptr: u32,
    s_slot: u32,
    start_slot: u32,
    end_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let s = rt.shadow.get(s_slot as usize);
        let start = rt.shadow.get(start_slot as usize);
        let end = rt.shadow.get(end_slot as usize);
        if let (Some(s_ref), Some(a_i), Some(b_i)) =
            (s.as_string_ref(), start.as_int(), end.as_int())
        {
            let js_str = rt.heap.get_string(s_ref);
            let len = js_str.utf16_len() as i64;
            let norm = |idx: i64| -> usize {
                if idx < 0 {
                    (len + idx).max(0) as usize
                } else {
                    idx.min(len) as usize
                }
            };
            let a = norm(a_i);
            let b = norm(b_i);
            let sliced = js_str.slice_u16(a, b);
            let out = rt.alloc_string(sliced);
            rt.shadow.set(dst as usize, out);
            return 0;
        }
        match crate::builtins::call_native(
            rt,
            crate::gc::NativeFn::StringProtoSlice,
            s,
            &[start, end],
            false,
        ) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Direct intrinsic `String.prototype.indexOf(needle)` helper bypassing
/// property lookup and `call_value` overhead when `String.prototype` is intact.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_str_index_of(rt_ptr: u32, s_slot: u32, needle_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let s = rt.shadow.get(s_slot as usize);
        let needle = rt.shadow.get(needle_slot as usize);
        if let (Some(s_ref), Some(n_ref)) = (s.as_string_ref(), needle.as_string_ref()) {
            let pos = rt
                .heap
                .get_string(s_ref)
                .index_of_u16(rt.heap.get_string(n_ref), 0);
            rt.shadow.set(
                dst as usize,
                JsValue::from_i64(pos.map_or(-1, |i| i as i64)),
            );
            return 0;
        }
        match crate::builtins::call_native(
            rt,
            crate::gc::NativeFn::StringProtoIndexOf,
            s,
            &[needle],
            false,
        ) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Appends all elements of `iter_val` directly into the GC-rooted destination
/// array `dst_arr_ref` via the real ES6 iterator protocol (`Symbol.iterator`).
fn append_iterable_into_rooted_array(
    rt: &mut Runtime,
    iter_val: JsValue,
    dst_arr_ref: GcRef,
) -> JsResult<()> {
    let saved_sp = rt.shadow.sp();
    let (iter, next_fn) = rt.get_iterator(iter_val)?;
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let mut count = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                rt.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let Some(val) = step else {
            break;
        };
        if count >= MAX_ITER_ELEMS {
            rt.throw_range_error("Invalid array length");
            let _ = rt.iterator_close(iter, true);
            rt.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        count += 1;
        if let ObjectKind::Array(dst) = &mut rt.heap.get_object_mut(dst_arr_ref).kind {
            dst.push(val);
        }
    }
    rt.shadow.pop_to(saved_sp);
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_spread(rt_ptr: u32, arr_slot: u32, iter_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        let iter_val = rt.shadow.get(iter_slot as usize);
        let Some(dst_ref) = arr.as_object_ref() else {
            return 0;
        };
        to_status(append_iterable_into_rooted_array(rt, iter_val, dst_ref))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_object_spread(rt_ptr: u32, dst_slot: u32, src_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let dst = rt.shadow.get(dst_slot as usize);
        let src = rt.shadow.get(src_slot as usize);
        if src.is_nullish() {
            return 0;
        }
        let Some(dst_ref) = dst.as_object_ref() else {
            return 0;
        };
        let Some(src_ref) = src.as_object_ref() else {
            return 0;
        };
        let Ok(keys) = rt.own_enumerable_property_keys(src_ref) else {
            return 1;
        };
        for key in keys {
            let Ok(v) = rt.get_property_sym(src, key) else {
                return 1;
            };
            rt.define_own_data_property(dst_ref, key, v, PropertyAttrs::DATA_DEFAULT);
        }
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_define_accessor(
    rt_ptr: u32,
    obj_slot: u32,
    key_slot: u32,
    fn_slot: u32,
    is_getter: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key_val = rt.shadow.get(key_slot as usize);
        let fn_val = rt.shadow.get(fn_slot as usize);
        let Some(obj_ref) = obj.as_object_ref() else {
            return 0;
        };
        let Ok(sym) = rt.to_property_key(key_val) else {
            return 1;
        };
        // Preserve any paired getter/setter already defined on this object.
        let (mut getter, mut setter) = (JsValue::UNDEFINED, JsValue::UNDEFINED);
        if let Some(prop) = rt.heap.get_object(obj_ref).lookup_prop(&rt.shapes, sym) {
            if !prop.attrs.configurable() {
                rt.throw_type_error("Cannot redefine non-configurable property");
                return 1;
            }
            if let Some(acc_ref) =
                rt.heap.get_object(obj_ref).slots[prop.slot as usize].as_accessor_ref()
            {
                (getter, setter) = rt.heap.get_accessor(acc_ref);
            }
        } else if !rt.heap.get_object(obj_ref).extensible {
            rt.throw_type_error("Cannot define property on non-extensible object");
            return 1;
        }
        if is_getter != 0 {
            getter = fn_val;
        } else {
            setter = fn_val;
        }
        rt.define_own_accessor_property(
            obj_ref,
            sym,
            getter,
            setter,
            PropertyAttrs::accessor(true, true),
        );
        0
    })
}

#[cold]
#[inline(never)]
fn js_rt_get_prop_ic_slow(
    rt: &mut Runtime,
    script_id: usize,
    ic_idx: usize,
    obj_val: JsValue,
    sym: u32,
    dst: u32,
) -> i32 {
    let key = SymId(sym);
    match rt.get_property_sym(obj_val, key) {
        Ok(v) => {
            rt.shadow.set(dst as usize, v);
            if let Some(obj_ref) = obj_val.as_object_ref() {
                let obj = rt.heap.get_object(obj_ref);
                let shape_id = obj.shape.0;
                if matches!(obj.kind, ObjectKind::Ordinary)
                    && shape_id >= 2
                    && let Some(prop) = rt.shapes.lookup(obj.shape, key)
                {
                    if !prop.attrs.is_accessor() {
                        let entry = crate::runtime::PropIcEntry {
                            shape_id,
                            slot: prop.slot,
                            holder_ref: crate::runtime::PROP_IC_NO_HOLDER,
                            proto_ref: crate::runtime::PROP_IC_NO_PROTO,
                            proto_epoch: 0,
                        };
                        let script = rt.scripts[script_id].as_mut().expect("script registered");
                        script.prop_ics[ic_idx].insert(entry);
                        script.fast_ics[ic_idx].insert_own(shape_id, prop.slot);
                    }
                    return 0;
                }
                let proto_cacheable_kind = matches!(obj.kind, ObjectKind::Ordinary)
                    || (matches!(
                        obj.kind,
                        ObjectKind::Array(_)
                            | ObjectKind::Map(_)
                            | ObjectKind::Set(_)
                            | ObjectKind::Promise(_)
                            | ObjectKind::Function(_)
                    ) && key != crate::intern::SYM_LENGTH
                        && !rt
                            .interner
                            .try_get(key)
                            .is_some_and(|s| crate::value::parse_array_index_str(s).is_some()));
                if proto_cacheable_kind
                    && !obj.is_dict()
                    && obj.lookup_prop(&rt.shapes, key).is_none()
                    && let Some(first_proto) = obj.proto()
                {
                    let mut cur = Some(first_proto);
                    let mut hops = 0usize;
                    while let Some(p_ref) = cur {
                        if hops > 16 {
                            break;
                        }
                        hops += 1;
                        let pobj = rt.heap.get_object_mut(p_ref);
                        if !pobj.is_proto {
                            pobj.is_proto = true;
                        }
                        if !matches!(
                            pobj.kind,
                            ObjectKind::Ordinary | ObjectKind::Array(_) | ObjectKind::Function(_)
                        ) {
                            break;
                        }
                        if matches!(pobj.kind, ObjectKind::Array(_))
                            && key == crate::intern::SYM_LENGTH
                        {
                            break;
                        }
                        if let Some(prop) = pobj.lookup_prop(&rt.shapes, key) {
                            if !pobj.is_dict() {
                                if !prop.attrs.is_accessor() {
                                    let entry = crate::runtime::PropIcEntry {
                                        shape_id,
                                        slot: prop.slot,
                                        holder_ref: p_ref.0,
                                        proto_ref: first_proto.0,
                                        proto_epoch: rt.proto_epoch,
                                    };
                                    let epoch = rt.proto_epoch;
                                    let script =
                                        rt.scripts[script_id].as_mut().expect("script registered");
                                    script.prop_ics[ic_idx].insert(entry);
                                    if prop.slot <= u16::MAX as u32 {
                                        script.fast_ics[ic_idx].insert_proto(
                                            epoch,
                                            shape_id,
                                            first_proto.0,
                                            p_ref.0,
                                            (crate::gc::FAST_IC_KIND_PROTO_DATA << 16) | prop.slot,
                                        );
                                    }
                                } else {
                                    let acc_opt = pobj.slots[prop.slot as usize].as_accessor_ref();
                                    if let Some(acc_ref) = acc_opt {
                                        let getter_val = rt.heap.get_accessor(acc_ref).0;
                                        if let Some(getter_ref) = getter_val.as_object_ref()
                                            && let ObjectKind::Function(JsFunction::Compiled(cf)) =
                                                rt.heap.get_object(getter_ref).kind
                                            && cf.script_id == script_id as u32
                                            && (cf.flags
                                                & crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK)
                                                == 0
                                        {
                                            let epoch = rt.proto_epoch;
                                            rt.scripts[script_id]
                                                .as_mut()
                                                .expect("script registered")
                                                .fast_ics[ic_idx]
                                                .insert_proto(
                                                    epoch,
                                                    shape_id,
                                                    first_proto.0,
                                                    getter_ref.0,
                                                    crate::gc::FAST_IC_KIND_PROTO_GETTER << 16,
                                                );
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        cur = pobj.proto();
                    }
                }
            }
            0
        }
        Err(JsThrow) => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_prop_ic(
    rt_ptr: u32,
    ic_packed: u64,
    obj_slot: u32,
    sym: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let script_id = (ic_packed >> 32) as usize;
        let ic_idx = (ic_packed as u32) as usize;
        let obj_val = rt.shadow.get(obj_slot as usize);
        if let Some(obj_ref) = obj_val.as_object_ref() {
            let obj = rt.heap.get_object(obj_ref);
            let shape_id = obj.shape.0;
            let is_ordinary = matches!(obj.kind, ObjectKind::Ordinary);
            if let Some(script) = rt.scripts.get(script_id).and_then(Option::as_ref)
                && let Some(ic) = script.prop_ics.get(ic_idx)
            {
                if is_ordinary && shape_id >= 2 {
                    // Ultra-fast monomorphic check on entry 0 (zero loop overhead).
                    let e0 = &ic.entries[0];
                    if e0.shape_id == shape_id && e0.holder_ref == crate::runtime::PROP_IC_NO_HOLDER
                    {
                        let val = obj.slots[e0.slot as usize];
                        rt.shadow.set(dst as usize, val);
                        return 0;
                    }
                    for e in &ic.entries[1..] {
                        if e.shape_id == shape_id
                            && e.holder_ref == crate::runtime::PROP_IC_NO_HOLDER
                        {
                            let val = obj.slots[e.slot as usize];
                            rt.shadow.set(dst as usize, val);
                            return 0;
                        }
                    }
                }
                if sym == crate::intern::SYM_LENGTH.0
                    && let ObjectKind::Array(elems) = &obj.kind
                {
                    rt.shadow
                        .set(dst as usize, JsValue::from_number(elems.len() as f64));
                    return 0;
                }
                if matches!(
                    obj.kind,
                    ObjectKind::Ordinary
                        | ObjectKind::Array(_)
                        | ObjectKind::Map(_)
                        | ObjectKind::Set(_)
                        | ObjectKind::Promise(_)
                        | ObjectKind::Function(_)
                ) && let Some(proto_ref) = obj.proto()
                {
                    let cur_epoch = rt.proto_epoch;
                    let proto_raw = proto_ref.0;
                    for e in &ic.entries {
                        if e.holder_ref != crate::runtime::PROP_IC_NO_HOLDER
                            && e.proto_epoch == cur_epoch
                            && e.shape_id == shape_id
                            && e.proto_ref == proto_raw
                        {
                            let val =
                                rt.heap.get_object(GcRef(e.holder_ref)).slots[e.slot as usize];
                            rt.shadow.set(dst as usize, val);
                            return 0;
                        }
                    }
                }
            }
        }
        js_rt_get_prop_ic_slow(rt, script_id, ic_idx, obj_val, sym, dst)
    })
}

#[cold]
#[inline(never)]
fn js_rt_set_prop_ic_slow(
    rt: &mut Runtime,
    script_id: usize,
    ic_idx: usize,
    obj_val: JsValue,
    sym: u32,
    val: JsValue,
    strict: bool,
) -> i32 {
    let key = SymId(sym);
    let before = obj_val.as_object_ref().map(|r| {
        let o = rt.heap.get_object(r);
        (
            r,
            o.shape.0,
            matches!(o.kind, ObjectKind::Ordinary),
            o.is_proto,
            o.extensible,
            o.proto_raw,
        )
    });
    match rt.set_property_sym(obj_val, key, val, strict) {
        Ok(true) => {
            if let Some((obj_ref, old_shape, is_ord, is_proto, extensible, proto_raw)) = before
                && is_ord
                && !is_proto
                && key != crate::intern::SYM_PROTO
            {
                let (new_shape, cur_proto, cur_shape_id) = {
                    let obj = rt.heap.get_object(obj_ref);
                    (obj.shape.0, obj.proto(), obj.shape)
                };
                if new_shape >= 2
                    && let Some(prop) = rt.shapes.lookup(cur_shape_id, key)
                    && prop.attrs.writable()
                    && !prop.attrs.is_accessor()
                {
                    if new_shape == old_shape {
                        let entry = crate::runtime::PropIcEntry {
                            shape_id: new_shape,
                            slot: prop.slot,
                            holder_ref: crate::runtime::PROP_IC_NO_HOLDER,
                            proto_ref: crate::runtime::PROP_IC_NO_PROTO,
                            proto_epoch: 0,
                        };
                        let script = rt.scripts[script_id].as_mut().expect("script registered");
                        script.prop_ics[ic_idx].insert(entry);
                        script.fast_ics[ic_idx].insert_own(new_shape, prop.slot);
                    } else if extensible
                        && cur_proto.map_or(crate::runtime::PROP_IC_NO_PROTO, |p| p.0) == proto_raw
                        && !rt
                            .interner
                            .try_get(key)
                            .is_some_and(|s| crate::value::parse_array_index_str(s).is_some())
                    {
                        // Validate that no prototype on the chain is exotic (e.g. Proxy /
                        // HostObject) or defines an accessor / non-writable property for `key`.
                        let mut chain_safe = true;
                        let mut cur = cur_proto;
                        let mut hops = 0usize;
                        while let Some(p_ref) = cur {
                            if hops >= 16 {
                                chain_safe = false;
                                break;
                            }
                            hops += 1;
                            let pobj = rt.heap.get_object_mut(p_ref);
                            if !pobj.is_proto {
                                pobj.is_proto = true;
                            }
                            if !matches!(
                                pobj.kind,
                                ObjectKind::Ordinary
                                    | ObjectKind::Array(_)
                                    | ObjectKind::Function(_)
                            ) {
                                chain_safe = false;
                                break;
                            }
                            if matches!(pobj.kind, ObjectKind::Array(_))
                                && key == crate::intern::SYM_LENGTH
                            {
                                chain_safe = false;
                                break;
                            }
                            if let Some(pprop) = pobj.lookup_prop(&rt.shapes, key)
                                && (pprop.attrs.is_accessor() || !pprop.attrs.writable())
                            {
                                chain_safe = false;
                                break;
                            }
                            cur = pobj.proto();
                        }
                        if chain_safe {
                            let entry = crate::runtime::PropIcEntry {
                                shape_id: old_shape,
                                slot: prop.slot,
                                holder_ref: new_shape,
                                proto_ref: proto_raw,
                                proto_epoch: rt.proto_epoch,
                            };
                            rt.scripts[script_id]
                                .as_mut()
                                .expect("script registered")
                                .prop_ics[ic_idx]
                                .insert(entry);
                        }
                    }
                }
            }
            0
        }
        Ok(false) => 0,
        Err(JsThrow) => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_prop_ic(
    rt_ptr: u32,
    ic_packed: u64,
    obj_slot: u32,
    sym_strict: u64,
    val_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let script_id = (ic_packed >> 32) as usize;
        let ic_idx = (ic_packed as u32) as usize;
        let sym = sym_strict as u32;
        let strict = (sym_strict >> 32) != 0;
        let obj_val = rt.shadow.get(obj_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        if let Some(obj_ref) = obj_val.as_object_ref() {
            let (shape_id, is_ordinary, is_proto, extensible, proto_raw) = {
                let obj = rt.heap.get_object(obj_ref);
                (
                    obj.shape.0,
                    matches!(obj.kind, ObjectKind::Ordinary),
                    obj.is_proto,
                    obj.extensible,
                    obj.proto_raw,
                )
            };
            if is_ordinary && !is_proto {
                let hit = rt
                    .scripts
                    .get(script_id)
                    .and_then(Option::as_ref)
                    .and_then(|s| s.prop_ics.get(ic_idx))
                    .and_then(|ic| {
                        if shape_id >= 2 {
                            let e0 = &ic.entries[0];
                            if e0.shape_id == shape_id
                                && e0.holder_ref == crate::runtime::PROP_IC_NO_HOLDER
                            {
                                return Some((crate::runtime::PROP_IC_NO_HOLDER, e0.slot));
                            }
                            for e in &ic.entries[1..] {
                                if e.shape_id == shape_id
                                    && e.holder_ref == crate::runtime::PROP_IC_NO_HOLDER
                                {
                                    return Some((crate::runtime::PROP_IC_NO_HOLDER, e.slot));
                                }
                            }
                        }
                        if extensible {
                            let cur_epoch = rt.proto_epoch;
                            for e in &ic.entries {
                                if e.holder_ref != crate::runtime::PROP_IC_NO_HOLDER
                                    && e.proto_epoch == cur_epoch
                                    && e.shape_id == shape_id
                                    && e.proto_ref == proto_raw
                                {
                                    return Some((e.holder_ref, e.slot));
                                }
                            }
                        }
                        None
                    });
                if let Some((new_shape, slot)) = hit {
                    let obj = rt.heap.get_object_mut(obj_ref);
                    if new_shape == crate::runtime::PROP_IC_NO_HOLDER {
                        obj.slots[slot as usize] = val;
                    } else {
                        obj.shape = ShapeId(new_shape);
                        let s = slot as usize;
                        if s == obj.slots.len() {
                            obj.slots.push(val);
                        } else {
                            if s >= obj.slots.len() {
                                obj.slots.resize(s + 1, JsValue::EMPTY);
                            }
                            obj.slots[s] = val;
                        }
                    }
                    return 0;
                }
            }
        }
        js_rt_set_prop_ic_slow(rt, script_id, ic_idx, obj_val, sym, val, strict)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_prop(rt_ptr: u32, obj_slot: u32, sym: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        match rt.get_property_sym(obj, SymId(sym)) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_prop(
    rt_ptr: u32,
    obj_slot: u32,
    sym: u32,
    val_slot: u32,
    strict: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        to_status(
            rt.set_property_sym(obj, SymId(sym), val, strict != 0)
                .map(|_| ()),
        )
    })
}

/// Cold fallback for inline intrinsic `Math.{sqrt,abs,floor,ceil,trunc}(arg)`
/// when `arg` is non-numeric (e.g. string, object with `valueOf`, or `Symbol`).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_math_unary(rt_ptr: u32, op: u32, arg_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let arg = rt.shadow.get(arg_slot as usize);
        let Ok(n) = rt.to_number(arg) else {
            return 1;
        };
        let out = match op {
            MATH_UNOP_SQRT => n.sqrt(),
            MATH_UNOP_ABS => n.abs(),
            MATH_UNOP_FLOOR => n.floor(),
            MATH_UNOP_CEIL => n.ceil(),
            MATH_UNOP_TRUNC => n.trunc(),
            _ => f64::NAN,
        };
        rt.shadow.set(dst as usize, JsValue::from_number(out));
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_elem(rt_ptr: u32, obj_slot: u32, key_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        if let Some(i) = key.as_int()
            && let Some(obj_ref) = obj.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(obj_ref).kind
            && (i as u64) < (elems.len() as u64)
            && let Some(v) = elems.get_val(i as usize)
            && !v.is_empty()
        {
            rt.shadow.set(dst as usize, v);
            return 0;
        }
        match rt.get_property_val(obj, key) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_elem(
    rt_ptr: u32,
    obj_slot: u32,
    key_slot: u32,
    val_slot: u32,
    strict: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        if let Some(i) = key.as_int()
            && let Some(obj_ref) = obj.as_object_ref()
        {
            let o = rt.heap.get_object_mut(obj_ref);
            if !o.frozen_elements
                && !o.is_proto
                && let ObjectKind::Array(elems) = &mut o.kind
                && (i as u64) < (elems.len() as u64)
                && elems.get_val(i as usize).is_some_and(|v| !v.is_empty())
            {
                elems.set_val(i as usize, val);
                return 0;
            }
        }
        to_status(rt.set_property_val(obj, key, val, strict != 0).map(|_| ()))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_delete_elem(
    rt_ptr: u32,
    obj_slot: u32,
    key_slot: u32,
    dst: u32,
    strict: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        match rt.delete_property_val(obj, key, strict != 0) {
            Ok(ok) => {
                rt.shadow.set(dst as usize, JsValue::from_bool(ok));
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_setup_class(
    rt_ptr: u32,
    ctor_slot: u32,
    super_slot: u32,
    has_super: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let ctor = rt.shadow.get(ctor_slot as usize);
        let Some(ctor_ref) = ctor.as_object_ref() else {
            return 0;
        };
        let Ok(ctor_proto_val) = rt.get_property_sym(ctor, SYM_PROTOTYPE) else {
            return 1;
        };
        // Per ECMA-262 15.7.14, class `C.prototype` is non-writable, non-enumerable, non-configurable.
        rt.define_own_data_property(
            ctor_ref,
            SYM_PROTOTYPE,
            ctor_proto_val,
            PropertyAttrs::CONST_HIDDEN,
        );
        if has_super != 0 {
            let sup = rt.shadow.get(super_slot as usize);
            if !sup.is_null() {
                let Some(sup_ref) = sup.as_object_ref() else {
                    rt.throw_type_error("Class extends value is not a constructor or null");
                    return 1;
                };
                if !rt.heap.get_object(sup_ref).is_callable() {
                    rt.throw_type_error("Class extends value is not a constructor or null");
                    return 1;
                }
                let Ok(sup_proto_val) = rt.get_property_sym(sup, SYM_PROTOTYPE) else {
                    return 1;
                };
                let sup_proto_ref = sup_proto_val.as_object_ref();
                let Ok(ctor_proto_val) = rt.get_property_sym(ctor, SYM_PROTOTYPE) else {
                    return 1;
                };
                if let Some(ctor_proto_ref) = ctor_proto_val.as_object_ref() {
                    rt.set_object_proto(ctor_proto_ref, sup_proto_ref);
                }
                rt.set_object_proto(ctor_ref, Some(sup_ref));
            } else {
                let Ok(ctor_proto_val) = rt.get_property_sym(ctor, SYM_PROTOTYPE) else {
                    return 1;
                };
                if let Some(ctor_proto_ref) = ctor_proto_val.as_object_ref() {
                    rt.set_object_proto(ctor_proto_ref, None);
                }
            }
        }
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_super_prop(
    rt_ptr: u32,
    super_ctor_slot: u32,
    this_slot: u32,
    key_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let sup_ctor = rt.shadow.get(super_ctor_slot as usize);
        let this_val = rt.shadow.get(this_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        let Ok(sup_proto) = rt.get_property_sym(sup_ctor, SYM_PROTOTYPE) else {
            return 1;
        };
        let saved_sp = rt.shadow.sp();
        if rt.shadow.push(sup_proto).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return 1;
        }
        let res = rt
            .to_property_key(key)
            .and_then(|sym| rt.get_property_sym_with_receiver(sup_proto, sym, this_val));
        rt.shadow.pop_to(saved_sp);
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_get_super_prop_static(
    rt_ptr: u32,
    super_ctor_slot: u32,
    this_slot: u32,
    key_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let sup_ctor = rt.shadow.get(super_ctor_slot as usize);
        let this_val = rt.shadow.get(this_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        let res = rt
            .to_property_key(key)
            .and_then(|sym| rt.get_property_sym_with_receiver(sup_ctor, sym, this_val));
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_alloc_private_brand(rt_ptr: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let id = rt.alloc_private_brand();
        rt.shadow
            .set(dst as usize, JsValue::from_number(f64::from(id)));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_new_private_name(
    rt_ptr: u32,
    brand_slot: u32,
    is_static: u32,
    kind_tag: u32,
    owner_slot: u32,
    dst: u32,
) {
    with_rt(rt_ptr, |rt| {
        let brand_val = rt.shadow.get(brand_slot as usize);
        let brand_id = brand_val.as_number().map_or(0, |n| n as u32);
        let owner_ctor = if is_static != 0 {
            rt.shadow.get(owner_slot as usize).as_object_ref()
        } else {
            None
        };
        let kind = match kind_tag {
            0 => PrivateKind::Field,
            1 => PrivateKind::Method(JsValue::UNDEFINED),
            _ => PrivateKind::Accessor {
                get: None,
                set: None,
            },
        };
        let pn = rt.alloc_private_name(brand_id, is_static != 0, owner_ctor, kind);
        rt.shadow.set(dst as usize, pn);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_private_elem_fn(
    rt_ptr: u32,
    priv_slot: u32,
    fn_slot: u32,
    role_tag: u32,
) {
    with_rt(rt_ptr, |rt| {
        let priv_val = rt.shadow.get(priv_slot as usize);
        let fn_val = rt.shadow.get(fn_slot as usize);
        if let Some(priv_ref) = priv_val.as_object_ref()
            && let ObjectKind::PrivateName(pn) = &mut rt.heap.get_object_mut(priv_ref).kind
        {
            match role_tag {
                0 => pn.kind = PrivateKind::Method(fn_val),
                1 => match &mut pn.kind {
                    PrivateKind::Accessor { get, .. } => *get = Some(fn_val),
                    _ => {
                        pn.kind = PrivateKind::Accessor {
                            get: Some(fn_val),
                            set: None,
                        };
                    }
                },
                _ => match &mut pn.kind {
                    PrivateKind::Accessor { set, .. } => *set = Some(fn_val),
                    _ => {
                        pn.kind = PrivateKind::Accessor {
                            get: None,
                            set: Some(fn_val),
                        };
                    }
                },
            }
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_private_brand_add(rt_ptr: u32, obj_slot: u32, brand_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let brand_id = rt
            .shadow
            .get(brand_slot as usize)
            .as_number()
            .map_or(0, |n| n as u32);
        match rt.private_brand_add(obj, brand_id) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_private_field_add(
    rt_ptr: u32,
    obj_slot: u32,
    priv_slot: u32,
    val_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let priv_val = rt.shadow.get(priv_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        match rt.private_field_add(obj, priv_val, val) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_private_get(rt_ptr: u32, obj_slot: u32, priv_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let priv_val = rt.shadow.get(priv_slot as usize);
        match rt.private_get(obj, priv_val) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_private_set(
    rt_ptr: u32,
    obj_slot: u32,
    priv_slot: u32,
    val_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let priv_val = rt.shadow.get(priv_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        match rt.private_set(obj, priv_val, val) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_private_has(rt_ptr: u32, obj_slot: u32, priv_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let priv_val = rt.shadow.get(priv_slot as usize);
        match rt.private_has(obj, priv_val) {
            Ok(b) => {
                rt.shadow.set(dst as usize, JsValue::from_bool(b));
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_define_data_prop(
    rt_ptr: u32,
    obj_slot: u32,
    key_slot: u32,
    val_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        let val = rt.shadow.get(val_slot as usize);
        match rt.create_data_property_or_throw(obj, key, val) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_define_class_method(
    rt_ptr: u32,
    obj_slot: u32,
    key_slot: u32,
    fn_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let obj = rt.shadow.get(obj_slot as usize);
        let key = rt.shadow.get(key_slot as usize);
        let fn_val = rt.shadow.get(fn_slot as usize);
        match rt.define_class_method(obj, key, fn_val) {
            Ok(()) => 0,
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_to_prop_key_val(rt_ptr: u32, key_slot: u32, dst: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let key = rt.shadow.get(key_slot as usize);
        let prim = match rt.to_primitive_hint(key, crate::runtime::ToPrimitiveHint::String) {
            Ok(v) => v,
            Err(JsThrow) => return 1,
        };
        if prim.is_symbol() {
            rt.shadow.set(dst as usize, prim);
            return 0;
        }
        match rt.to_js_string(prim) {
            Ok(s) => {
                let sv = rt.alloc_string(s);
                rt.shadow.set(dst as usize, sv);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_for_in_keys(rt_ptr: u32, obj_slot: u32, dst_arr: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(obj_slot as usize);
        let Ok(keys) = rt.for_in_keys(val) else {
            return 1;
        };
        // Root the destination array in `dst_arr` BEFORE allocating key strings.
        let arr = rt.alloc_array(Vec::new());
        let arr_ref = arr.as_object_ref().unwrap();
        rt.shadow.set(dst_arr as usize, arr);
        for key_str in keys {
            let s = rt.alloc_string(key_str);
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(s);
            }
        }
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_iter_open(
    rt_ptr: u32,
    iterable_slot: u32,
    iter_slot: u32,
    next_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iterable = rt.shadow.get(iterable_slot as usize);
        match rt.get_iterator(iterable) {
            Ok((iter, next_fn)) => {
                rt.shadow.set(iter_slot as usize, iter);
                rt.shadow.set(next_slot as usize, next_fn);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Steps an open ES6 iterator:
/// - `0`: yielded value stored in `val_slot`
/// - `1`: iterator completed (`done: true`)
/// - `2`: threw an exception (stored in `pending_exception`)
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_iter_step(
    rt_ptr: u32,
    iter_slot: u32,
    next_slot: u32,
    val_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        let next_fn = rt.shadow.get(next_slot as usize);
        match rt.iterator_step(iter, next_fn) {
            Ok(Some(v)) => {
                rt.shadow.set(val_slot as usize, v);
                0
            }
            Ok(None) => 1,
            Err(JsThrow) => 2,
        }
    })
}

/// Drains all remaining elements from an open iterator into a fresh array in `dst_slot`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_iter_drain(
    rt_ptr: u32,
    iter_slot: u32,
    next_slot: u32,
    dst_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let arr = rt.alloc_array(Vec::new());
        let arr_ref = arr.as_object_ref().unwrap();
        rt.shadow.set(dst_slot as usize, arr);
        let mut count = 0usize;
        loop {
            let iter = rt.shadow.get(iter_slot as usize);
            let next_fn = rt.shadow.get(next_slot as usize);
            match rt.iterator_step(iter, next_fn) {
                Ok(Some(v)) => {
                    if count >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Invalid array length");
                        let _ = rt.iterator_close(iter, true);
                        return 1;
                    }
                    count += 1;
                    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                        elems.push(v);
                    }
                }
                Ok(None) => return 0,
                Err(JsThrow) => return 1,
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_iter_close(rt_ptr: u32, iter_slot: u32, is_throw: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        to_status(rt.iterator_close(iter, is_throw != 0))
    })
}

// ---------------------------------------------------------------------------
// Compiled ES6 Generator State-Machine Runtime Helpers
// ---------------------------------------------------------------------------

/// Enters or resumes a compiled ES6 Generator state machine.
///
/// Returns packed `u64`: `lo32 = next basic-block PC` (`0` on initial start;
/// `>= 1` on resume), `hi32 = saved JsEnv GcRef.0` (`u32::MAX` if `None`).
/// When `pc > 0`, restores the generator's saved shadow-stack frame directly
/// into `shadow[f_base .. f_base + num_slots]` without intermediate allocation.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gen_enter(rt_ptr: u32, gen_slot: u32, f_base: u32, num_slots: u32) -> u64 {
    with_rt(rt_ptr, |rt| {
        let gen_val = rt.shadow.get(gen_slot as usize);
        let Some(gen_ref) = gen_val.as_object_ref() else {
            return (u64::from(u32::MAX)) << 32;
        };
        let gen_data = match &rt.heap.get_object(gen_ref).kind {
            ObjectKind::Generator(g) => Some(g.as_ref()),
            ObjectKind::AsyncFrame(f) => Some(&f.frame),
            ObjectKind::AsyncGenerator(ag) => Some(&ag.frame),
            _ => None,
        };
        let Some(g) = gen_data else {
            return (u64::from(u32::MAX)) << 32;
        };
        let pc = g.pc;
        let saved_env = g.saved_env.map_or(u32::MAX, |r| r.0);
        if pc > 0 {
            let n = g.saved_slots.len().min(num_slots as usize);
            rt.shadow
                .copy_from_slice(f_base as usize, &g.saved_slots[..n]);
        }
        u64::from(pc) | (u64::from(saved_env) << 32)
    })
}

/// Copies the original receiver `this` captured at call time into `dst_slot`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gen_get_this(rt_ptr: u32, gen_slot: u32, dst_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let gen_val = rt.shadow.get(gen_slot as usize);
        let this_v = gen_val
            .as_object_ref()
            .and_then(|r| rt.gen_data(r).map(|g| g.this_val))
            .unwrap_or(JsValue::UNDEFINED);
        rt.shadow.set(dst_slot as usize, this_v);
    });
}

/// Suspends a compiled state machine (`yield` or `await`): snapshots the active
/// shadow frame and `cur_env` into `GeneratorData` and records `resume_pc`,
/// `yield_val`, and `suspend_kind` (`0` = Yield, `1` = YieldRaw, `2` = Await).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn js_rt_gen_yield(
    rt_ptr: u32,
    gen_slot: u32,
    f_base: u32,
    num_slots: u32,
    resume_pc: u32,
    val_slot: u32,
    cur_env: u32,
    suspend_kind: u32,
) {
    with_rt(rt_ptr, |rt| {
        let gen_val = rt.shadow.get(gen_slot as usize);
        let yield_val = rt.shadow.get(val_slot as usize);
        let Some(gen_ref) = gen_val.as_object_ref() else {
            return;
        };
        let saved_env = if cur_env == u32::MAX {
            None
        } else {
            Some(GcRef(cur_env))
        };
        // Snapshot the shadow-stack range directly into `g.saved_slots` in place,
        // reusing its existing capacity across repeated `yield` suspensions.
        let shadow = &rt.shadow;
        let gen_data = match &mut rt.heap.get_object_mut(gen_ref).kind {
            ObjectKind::Generator(g) => Some(&mut **g),
            ObjectKind::AsyncFrame(f) => Some(&mut f.frame),
            ObjectKind::AsyncGenerator(ag) => Some(&mut ag.frame),
            _ => None,
        };
        if let Some(g) = gen_data {
            g.pc = resume_pc;
            shadow.copy_range_into(f_base as usize, num_slots as usize, &mut g.saved_slots);
            g.saved_env = saved_env;
            g.yield_val = yield_val;
            g.did_yield = true;
            g.suspend_kind = SuspendKind::from_u32(suspend_kind);
        }
    });
}

/// Reads the incoming resume kind (`0` = Next, `1` = Return, `2` = Throw) and
/// writes the resume argument into `dst_slot` (and `pending_exception` on Throw).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gen_resume_info(rt_ptr: u32, gen_slot: u32, dst_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let gen_val = rt.shadow.get(gen_slot as usize);
        let Some(gen_ref) = gen_val.as_object_ref() else {
            return 0;
        };
        let Some((kind, val)) = rt.gen_data(gen_ref).map(|g| (g.resume_kind, g.resume_val)) else {
            return 0;
        };
        rt.shadow.set(dst_slot as usize, val);
        if kind == GenResumeKind::Throw {
            rt.pending_exception = val;
        }
        kind as i32
    })
}

/// Marks a state machine as normally completed with `val_slot`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gen_complete(rt_ptr: u32, gen_slot: u32, val_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let gen_val = rt.shadow.get(gen_slot as usize);
        let ret_val = rt.shadow.get(val_slot as usize);
        let Some(gen_ref) = gen_val.as_object_ref() else {
            return;
        };
        if let Some(g) = rt.gen_data_mut(gen_ref) {
            g.did_yield = false;
            g.yield_val = ret_val;
        }
    });
}

/// Saves a `cur_env` handle (`u32::MAX` for `None`) into a GC-rooted shadow slot.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_save_slot(rt_ptr: u32, env_ref: u32, dst_slot: u32) {
    with_rt(rt_ptr, |rt| {
        let v = if env_ref == u32::MAX {
            JsValue::UNDEFINED
        } else {
            JsValue::from_env(GcRef(env_ref))
        };
        rt.shadow.set(dst_slot as usize, v);
    });
}

/// Loads a `cur_env` handle (`u32::MAX` for `None`) from a GC-rooted shadow slot.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_env_load_slot(rt_ptr: u32, src_slot: u32) -> u32 {
    with_rt(rt_ptr, |rt| {
        rt.shadow
            .get(src_slot as usize)
            .as_env_ref()
            .map_or(u32::MAX, |r| r.0)
    })
}

/// Executes one ECMA-262 14.4.14 `yield*` delegation step against `(iter_slot, next_slot)`.
///
/// `kind`: `0` = Next, `1` = Return, `2` = Throw.
/// Returns:
/// - `0`: delegate yielded a raw IteratorResult object (written verbatim to `out_slot`) -> outer generator must suspend with `raw_result = 1`
/// - `1`: delegate finished normally (final `.value` in `out_slot`) -> `yield*` expression evaluates to `out_slot`
/// - `2`: threw an exception (`pending_exception` set) -> unwind outer generator
/// - `3`: delegate completed via `.return()` (final return value in `out_slot`) -> outer generator must return `out_slot`
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gen_delegate_step(
    rt_ptr: u32,
    iter_slot: u32,
    next_slot: u32,
    kind: u32,
    send_slot: u32,
    out_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        let next_fn = rt.shadow.get(next_slot as usize);
        let send_val = rt.shadow.get(send_slot as usize);
        let saved_sp = rt.shadow.sp();
        let step_res: JsResult<i32> = (|| {
            if kind == GenResumeKind::Next as u32 {
                let res = rt.call_value(next_fn, iter, &[send_val])?;
                if !res.is_object() {
                    rt.throw_type_error("Iterator result is not an object");
                    return Err(JsThrow);
                }
                if rt.shadow.push(res).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let done_v = rt.get_property_sym(res, SYM_DONE)?;
                if rt.to_boolean(done_v) {
                    let val = rt.get_property_sym(res, SYM_VALUE)?;
                    rt.shadow.set(out_slot as usize, val);
                    return Ok(1);
                }
                rt.shadow.set(out_slot as usize, res);
                return Ok(0);
            }
            if kind == GenResumeKind::Throw as u32 {
                // Clear pending_exception before invoking inner .throw()
                rt.pending_exception = JsValue::UNDEFINED;
                let throw_method = rt.get_method(iter, SYM_THROW)?;
                if let Some(throw_fn) = throw_method {
                    let res = rt.call_value(throw_fn, iter, &[send_val])?;
                    if !res.is_object() {
                        rt.throw_type_error("Iterator result is not an object");
                        return Err(JsThrow);
                    }
                    if rt.shadow.push(res).is_none() {
                        rt.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let done_v = rt.get_property_sym(res, SYM_DONE)?;
                    if rt.to_boolean(done_v) {
                        let val = rt.get_property_sym(res, SYM_VALUE)?;
                        rt.shadow.set(out_slot as usize, val);
                        return Ok(1);
                    }
                    rt.shadow.set(out_slot as usize, res);
                    return Ok(0);
                }
                rt.iterator_close(iter, false)?;
                rt.throw_type_error("The iterator does not provide a 'throw' method");
                return Err(JsThrow);
            }
            // GenResumeKind::Return
            let ret_method = rt.get_method(iter, SYM_RETURN)?;
            let Some(ret_fn) = ret_method else {
                rt.shadow.set(out_slot as usize, send_val);
                return Ok(3);
            };
            let res = rt.call_value(ret_fn, iter, &[send_val])?;
            if !res.is_object() {
                rt.throw_type_error("Iterator result is not an object");
                return Err(JsThrow);
            }
            if rt.shadow.push(res).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let done_v = rt.get_property_sym(res, SYM_DONE)?;
            if rt.to_boolean(done_v) {
                let val = rt.get_property_sym(res, SYM_VALUE)?;
                rt.shadow.set(out_slot as usize, val);
                return Ok(3);
            }
            rt.shadow.set(out_slot as usize, res);
            Ok(0)
        })();
        rt.shadow.pop_to(saved_sp);
        step_res.unwrap_or(2)
    })
}

/// Opens an ES2018 async iterator (`GetIterator(obj, async)`).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_async_iter_open(
    rt_ptr: u32,
    iterable_slot: u32,
    iter_slot: u32,
    next_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iterable = rt.shadow.get(iterable_slot as usize);
        match rt.get_async_iterator(iterable) {
            Ok((iter, next_fn)) => {
                rt.shadow.set(iter_slot as usize, iter);
                rt.shadow.set(next_slot as usize, next_fn);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Calls `next_fn.call(iter)` without awaiting; stores raw return value in `res_slot`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_async_iter_call_next(
    rt_ptr: u32,
    iter_slot: u32,
    next_slot: u32,
    res_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        let next_fn = rt.shadow.get(next_slot as usize);
        match rt.call_value(next_fn, iter, &[]) {
            Ok(v) => {
                rt.shadow.set(res_slot as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

/// Unpacks an awaited IteratorResult object in `res_slot`.
///
/// Returns:
/// - `0`: not done (`.value` written to `out_slot`)
/// - `1`: done (`.value` written to `out_slot` only when `read_val_on_done != 0`)
/// - `2`: threw (not an object or getter threw; `pending_exception` set)
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_iter_unpack(
    rt_ptr: u32,
    res_slot: u32,
    out_slot: u32,
    read_val_on_done: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let res = rt.shadow.get(res_slot as usize);
        if !res.is_object() {
            rt.throw_type_error("Iterator result is not an object");
            return 2;
        }
        let Ok(done_v) = rt.get_property_sym(res, SYM_DONE) else {
            return 2;
        };
        let done = rt.to_boolean(done_v);
        if done {
            if read_val_on_done != 0 {
                match rt.get_property_sym(res, SYM_VALUE) {
                    Ok(v) => rt.shadow.set(out_slot as usize, v),
                    Err(JsThrow) => return 2,
                }
            }
            1
        } else {
            match rt.get_property_sym(res, SYM_VALUE) {
                Ok(v) => {
                    rt.shadow.set(out_slot as usize, v);
                    0
                }
                Err(JsThrow) => 2,
            }
        }
    })
}

/// Starts ECMA-262 7.4.7 `AsyncIteratorClose`: looks up and invokes `iter.return()`.
///
/// Returns:
/// - `0`: no `return` method (`undefined`/`null`)
/// - `1`: invoked `return()`; raw result stored in `res_slot` (caller must `await`)
/// - `2`: `GetMethod` or `return()` threw synchronously (`pending_exception` set)
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_async_iter_close_start(rt_ptr: u32, iter_slot: u32, res_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        match rt.get_method(iter, SYM_RETURN) {
            Err(JsThrow) => 2,
            Ok(None) => 0,
            Ok(Some(ret_fn)) => match rt.call_value(ret_fn, iter, &[]) {
                Ok(v) => {
                    rt.shadow.set(res_slot as usize, v);
                    1
                }
                Err(JsThrow) => 2,
            },
        }
    })
}

/// Validates that `val_slot` holds an object; otherwise throws `TypeError` and returns `1`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_check_is_object(rt_ptr: u32, val_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        if rt.shadow.get(val_slot as usize).is_object() {
            0
        } else {
            rt.throw_type_error("Iterator result is not an object");
            1
        }
    })
}

/// Throws `TypeError` when a delegated async iterator lacks a `throw` method.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_throw_no_iter_throw(rt_ptr: u32) {
    with_rt(rt_ptr, |rt| {
        rt.throw_type_error("The iterator does not provide a 'throw' method");
    });
}

/// Performs the synchronous call phase of an ES2018 async `yield*` delegation step.
///
/// Returns:
/// - `0`: invoked `next`/`throw`; caller must await `res_slot` and handle as Next/Throw
/// - `1`: invoked `return`; caller must await `res_slot` and handle as Return
/// - `2`: threw synchronously (`pending_exception` set)
/// - `3`: `Return` and inner iterator has no `return` method (caller must await `send_slot` and return)
/// - `4`: `Throw` with no inner `throw`, started `AsyncIteratorClose` (`res_slot` to await, then throw TypeError)
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_async_delegate_call(
    rt_ptr: u32,
    iter_slot: u32,
    next_slot: u32,
    kind: u32,
    send_slot: u32,
    res_slot: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let iter = rt.shadow.get(iter_slot as usize);
        let next_fn = rt.shadow.get(next_slot as usize);
        let send_val = rt.shadow.get(send_slot as usize);
        if kind == GenResumeKind::Next as u32 {
            return match rt.call_value(next_fn, iter, &[send_val]) {
                Ok(v) => {
                    rt.shadow.set(res_slot as usize, v);
                    0
                }
                Err(JsThrow) => 2,
            };
        }
        if kind == GenResumeKind::Throw as u32 {
            rt.pending_exception = JsValue::UNDEFINED;
            return match rt.get_method(iter, SYM_THROW) {
                Err(JsThrow) => 2,
                Ok(Some(throw_fn)) => match rt.call_value(throw_fn, iter, &[send_val]) {
                    Ok(v) => {
                        rt.shadow.set(res_slot as usize, v);
                        0
                    }
                    Err(JsThrow) => 2,
                },
                Ok(None) => match rt.get_method(iter, SYM_RETURN) {
                    Err(JsThrow) => 2,
                    Ok(Some(ret_fn)) => match rt.call_value(ret_fn, iter, &[]) {
                        Ok(v) => {
                            rt.shadow.set(res_slot as usize, v);
                            4
                        }
                        Err(JsThrow) => 2,
                    },
                    Ok(None) => {
                        rt.throw_type_error("The iterator does not provide a 'throw' method");
                        2
                    }
                },
            };
        }
        // GenResumeKind::Return
        match rt.get_method(iter, SYM_RETURN) {
            Err(JsThrow) => 2,
            Ok(Some(ret_fn)) => match rt.call_value(ret_fn, iter, &[send_val]) {
                Ok(v) => {
                    rt.shadow.set(res_slot as usize, v);
                    1
                }
                Err(JsThrow) => 2,
            },
            Ok(None) => 3,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_len(rt_ptr: u32, arr_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        if let Some(r) = arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            return elems.len() as i32;
        }
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_array_get_unchecked(rt_ptr: u32, arr_slot: u32, idx: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let arr = rt.shadow.get(arr_slot as usize);
        let val = if let Some(r) = arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            elems.get_val(idx as usize).unwrap_or(JsValue::UNDEFINED)
        } else {
            JsValue::UNDEFINED
        };
        rt.shadow.set(dst as usize, val);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_object_rest(
    rt_ptr: u32,
    src_slot: u32,
    excluded_arr_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let src = rt.shadow.get(src_slot as usize);
        let excl = rt.shadow.get(excluded_arr_slot as usize);
        if src.is_nullish() {
            rt.throw_type_error("Cannot destructure null or undefined");
            return 1;
        }
        let mut excluded_syms = Vec::new();
        if let Some(er) = excl.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(er).kind
        {
            let elems_copy = elems.to_vec();
            for e in elems_copy {
                if let Ok(sym) = rt.to_property_key(e) {
                    excluded_syms.push(sym);
                }
            }
        }
        let out_obj = rt.alloc_ordinary_object();
        let out_ref = out_obj.as_object_ref().unwrap();
        rt.shadow.set(dst as usize, out_obj);
        if let Some(src_ref) = src.as_object_ref() {
            let Ok(keys) = rt.own_enumerable_property_keys(src_ref) else {
                return 1;
            };
            for k in keys {
                if excluded_syms.contains(&k) {
                    continue;
                }
                let Ok(v) = rt.get_property_sym(src, k) else {
                    return 1;
                };
                rt.define_own_data_property(out_ref, k, v, PropertyAttrs::DATA_DEFAULT);
            }
        }
        0
    })
}

// ---------------------------------------------------------------------------
// Calls, Constructors, Arguments, Exceptions
// ---------------------------------------------------------------------------

#[cold]
#[inline(never)]
fn js_rt_call_slow(
    rt: &mut Runtime,
    callee: JsValue,
    this_arg: JsValue,
    args_base: u32,
    argc: u32,
    dst: u32,
) -> i32 {
    let n = argc as usize;
    let res = if n <= 8 {
        let mut stack_args = [JsValue::UNDEFINED; 8];
        for (i, slot) in stack_args.iter_mut().enumerate().take(n) {
            *slot = rt.shadow.get(args_base as usize + i);
        }
        rt.call_value(callee, this_arg, &stack_args[..n])
    } else {
        let mut args = Vec::with_capacity(n);
        for i in 0..n {
            args.push(rt.shadow.get(args_base as usize + i));
        }
        rt.call_value(callee, this_arg, &args)
    };
    match res {
        Ok(v) => {
            rt.shadow.set(dst as usize, v);
            0
        }
        Err(JsThrow) => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_call(
    rt_ptr: u32,
    callee_this: u64,
    args_base: u32,
    argc: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee_slot = callee_this as u32;
        let this_slot = (callee_this >> 32) as u32;
        let callee = rt.shadow.get(callee_slot as usize);
        let this_arg = rt.shadow.get(this_slot as usize);
        if let Some(fn_ref) = callee.as_object_ref()
            && let ObjectKind::Function(JsFunction::Compiled(cf)) = rt.heap.get_object(fn_ref).kind
            && !cf.is_generator()
            && !cf.is_async()
            && !cf.is_lazy()
        {
            return rt.call_compiled_from_shadow(
                cf.script_id,
                cf.table_slot,
                cf.env(),
                cf.is_strict(),
                cf.is_arrow(),
                callee_slot,
                this_slot,
                this_arg,
                args_base,
                argc,
                dst,
            );
        }
        js_rt_call_slow(rt, callee, this_arg, args_base, argc, dst)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_call_spread(
    rt_ptr: u32,
    callee_slot: u32,
    this_slot: u32,
    args_arr_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee = rt.shadow.get(callee_slot as usize);
        let this_arg = rt.shadow.get(this_slot as usize);
        let args_arr = rt.shadow.get(args_arr_slot as usize);
        let args = if let Some(r) = args_arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            elems.to_vec()
        } else {
            Vec::new()
        };
        match rt.call_value(callee, this_arg, &args) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_super_call(
    rt_ptr: u32,
    callee_nt: u64,
    args_base: u32,
    argc: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee_slot = callee_nt as u32;
        let new_target_slot = (callee_nt >> 32) as u32;
        let callee = rt.shadow.get(callee_slot as usize);
        let passed_nt = rt.shadow.get(new_target_slot as usize);
        let new_target = if passed_nt.is_undefined() {
            rt.new_target_stack.last().copied().unwrap_or(callee)
        } else {
            passed_nt
        };
        let n = argc as usize;
        let res = if n <= 8 {
            let mut stack_args = [JsValue::UNDEFINED; 8];
            for (i, slot) in stack_args.iter_mut().enumerate().take(n) {
                *slot = rt.shadow.get(args_base as usize + i);
            }
            rt.construct_value_with_new_target(callee, &stack_args[..n], new_target)
        } else {
            let mut args = Vec::with_capacity(n);
            for i in 0..n {
                args.push(rt.shadow.get(args_base as usize + i));
            }
            rt.construct_value_with_new_target(callee, &args, new_target)
        };
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_super_call_spread(
    rt_ptr: u32,
    callee_slot: u32,
    new_target_slot: u32,
    args_arr_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee = rt.shadow.get(callee_slot as usize);
        let args_arr = rt.shadow.get(args_arr_slot as usize);
        let args = if let Some(r) = args_arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            elems.to_vec()
        } else {
            Vec::new()
        };
        let passed_nt = rt.shadow.get(new_target_slot as usize);
        let new_target = if passed_nt.is_undefined() {
            rt.new_target_stack.last().copied().unwrap_or(callee)
        } else {
            passed_nt
        };
        let res = rt.construct_value_with_new_target(callee, &args, new_target);
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_construct(
    rt_ptr: u32,
    callee_slot: u32,
    args_base: u32,
    argc: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee = rt.shadow.get(callee_slot as usize);
        let n = argc as usize;
        let res = if n <= 8 {
            let mut stack_args = [JsValue::UNDEFINED; 8];
            for (i, slot) in stack_args.iter_mut().enumerate().take(n) {
                *slot = rt.shadow.get(args_base as usize + i);
            }
            rt.construct_value(callee, &stack_args[..n])
        } else {
            let mut args = Vec::with_capacity(n);
            for i in 0..n {
                args.push(rt.shadow.get(args_base as usize + i));
            }
            rt.construct_value(callee, &args)
        };
        match res {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_construct_spread(
    rt_ptr: u32,
    callee_slot: u32,
    args_arr_slot: u32,
    dst: u32,
) -> i32 {
    with_rt(rt_ptr, |rt| {
        let callee = rt.shadow.get(callee_slot as usize);
        let args_arr = rt.shadow.get(args_arr_slot as usize);
        let args = if let Some(r) = args_arr.as_object_ref()
            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        {
            elems.to_vec()
        } else {
            Vec::new()
        };
        match rt.construct_value(callee, &args) {
            Ok(v) => {
                rt.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_args_rest(rt_ptr: u32, args_base: u32, argc: u32, start: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let mut elems = Vec::new();
        for i in start..argc {
            elems.push(rt.shadow.get((args_base + i) as usize));
        }
        let arr = rt.alloc_array(elems);
        rt.shadow.set(dst as usize, arr);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_make_arguments(rt_ptr: u32, args_base: u32, argc: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let obj = rt.alloc_ordinary_object();
        let obj_ref = obj.as_object_ref().unwrap();
        rt.heap.get_object_mut(obj_ref).kind = ObjectKind::Arguments;
        rt.shadow.set(dst as usize, obj);
        for i in 0..argc {
            let val = rt.shadow.get((args_base + i) as usize);
            let sym = rt.interner.intern(&i.to_string());
            rt.define_own_data_property(obj_ref, sym, val, PropertyAttrs::DATA_DEFAULT);
        }
        rt.define_own_data_property(
            obj_ref,
            SYM_LENGTH,
            JsValue::from_number(f64::from(argc)),
            PropertyAttrs::METHOD_DEFAULT,
        );
        rt.define_own_data_property(
            obj_ref,
            SYM_WK_ITERATOR,
            JsValue::from_object(rt.intrinsics.array_proto_values),
            PropertyAttrs::METHOD_DEFAULT,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_require_object_coercible(rt_ptr: u32, val_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(val_slot as usize);
        if val.is_nullish() {
            rt.throw_type_error("Cannot destructure undefined or null");
            1
        } else {
            0
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_fn_name(rt_ptr: u32, fn_slot: u32, sym_id: u32) {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(fn_slot as usize);
        let Some(fn_ref) = val.as_object_ref() else {
            return;
        };
        if !matches!(rt.heap.get_object(fn_ref).kind, ObjectKind::Function(_)) {
            return;
        }
        // Only name anonymous functions/classes (do not clobber explicit `static name`).
        if let Some(prop) = rt
            .heap
            .get_object(fn_ref)
            .lookup_prop(&rt.shapes, crate::intern::SYM_NAME)
        {
            let cur = rt.heap.get_object(fn_ref).slots[prop.slot as usize];
            if let Some(s_ref) = cur.as_string_ref() {
                if !rt.heap.get_string(s_ref).is_empty() {
                    return;
                }
            } else {
                return;
            }
        }
        let name_str = rt.interner.get(SymId(sym_id)).into_owned();
        let name_val = rt.alloc_string(name_str);
        rt.define_own_data_property(
            fn_ref,
            crate::intern::SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_to_property_key(rt_ptr: u32, key_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let key_val = rt.shadow.get(key_slot as usize);
        if key_val.is_string() || key_val.is_symbol() {
            return 0;
        }
        let prim = match rt.to_primitive_hint(key_val, crate::runtime::ToPrimitiveHint::String) {
            Ok(p) => p,
            Err(JsThrow) => return 1,
        };
        if prim.is_symbol() {
            rt.shadow.set(key_slot as usize, prim);
            return 0;
        }
        let s = match rt.to_js_string(prim) {
            Ok(s) => s,
            Err(JsThrow) => return 1,
        };
        let str_val = rt.alloc_string(s);
        rt.shadow.set(key_slot as usize, str_val);
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_set_fn_name_val(rt_ptr: u32, fn_slot: u32, key_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let val = rt.shadow.get(fn_slot as usize);
        let Some(fn_ref) = val.as_object_ref() else {
            return 0;
        };
        if !matches!(rt.heap.get_object(fn_ref).kind, ObjectKind::Function(_)) {
            return 0;
        }
        if let Some(prop) = rt
            .heap
            .get_object(fn_ref)
            .lookup_prop(&rt.shapes, crate::intern::SYM_NAME)
        {
            let cur = rt.heap.get_object(fn_ref).slots[prop.slot as usize];
            if let Some(s_ref) = cur.as_string_ref() {
                if !rt.heap.get_string(s_ref).is_empty() {
                    return 0;
                }
            } else {
                return 0;
            }
        }
        let key_val = rt.shadow.get(key_slot as usize);
        let name_str = if let Some(sym_id) = key_val.as_symbol_id() {
            match rt
                .symbol_descriptions
                .get(sym_id as usize)
                .and_then(|o| o.as_deref())
            {
                Some(desc) => format!("[{desc}]"),
                None => String::new(),
            }
        } else {
            match rt.to_string_rust(key_val) {
                Ok(s) => s,
                Err(JsThrow) => return 1,
            }
        };
        let name_val = rt.alloc_string(name_str);
        rt.define_own_data_property(
            fn_ref,
            crate::intern::SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_throw(rt_ptr: u32, val_slot: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        rt.pending_exception = rt.shadow.get(val_slot as usize);
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_throw_tdz(rt_ptr: u32, sym: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        let name = rt.interner.get(SymId(sym)).into_owned();
        rt.throw_reference_error(&format!("Cannot access '{name}' before initialization"));
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_throw_const(rt_ptr: u32) -> i32 {
    with_rt(rt_ptr, |rt| {
        rt.throw_type_error("Assignment to constant variable");
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_take_exception(rt_ptr: u32, dst: u32) {
    with_rt(rt_ptr, |rt| {
        let exc = rt.pending_exception;
        rt.pending_exception = JsValue::UNDEFINED;
        rt.shadow.set(dst as usize, exc);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_restore_exception(rt_ptr: u32, src: u32) {
    with_rt(rt_ptr, |rt| {
        rt.pending_exception = rt.shadow.get(src as usize);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_is_exiting(rt_ptr: u32) -> i32 {
    with_rt(rt_ptr, |rt| i32::from(rt.is_exiting()))
}

// ---------------------------------------------------------------------------
// Guest IPC Entrypoint (`eval_ipc`)
// ---------------------------------------------------------------------------

/// Realm eval hook registered on `Runtime::eval_compiler` for indirect `eval(...)` and `Function(...)`.
pub fn runtime_eval_hook(rt: &mut Runtime, src: &str, force_strict: bool) -> JsResult<JsValue> {
    eval_script_source(rt, src, force_strict)
}

/// Realm direct-eval hook registered on `Runtime::direct_eval_compiler` for lexical-scope `eval(...)`.
pub fn runtime_direct_eval_hook(
    rt: &mut Runtime,
    src: &str,
    cur_env: Option<GcRef>,
    caller_strict: bool,
    this_val: JsValue,
) -> JsResult<JsValue> {
    crate::compiler::eval_direct_source(rt, src, cur_env, caller_strict, this_val)
}

/// Guest WASM entrypoint invoked by `shoken` domains (`shojs` and integration tests).
///
/// Loops reading UTF-8 JavaScript source messages from `in_handle`, compiling
/// each script directly to WebAssembly, loading it dynamically through
/// `sho.ring_enter`, executing natively on `shoken`'s x86-64-v3 backend, and
/// replying with the formatted result or `"Error: ..."` on `out_handle`.
#[unsafe(no_mangle)]
pub extern "C" fn eval_ipc(in_handle: i32, out_handle: i32) -> i32 {
    let mut rt = Box::new(Runtime::new());
    rt.eval_compiler = Some(runtime_eval_hook);
    rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
    let mut buf = vec![0u8; 4096];

    loop {
        let n = host_ipc_recv(in_handle, &mut buf);
        if n < 0 {
            // Peer closed input channel cleanly -> shutdown domain.
            return 0;
        }
        let script = match std::str::from_utf8(&buf[..n as usize]) {
            Ok(s) => s,
            Err(_) => {
                let _ = host_ipc_send(out_handle, b"Error: invalid UTF-8 script");
                continue;
            }
        };

        // Control envelopes:
        // - `\0RESET\n` / `\0RESET_TEST262\n`: drop & recreate a clean `Runtime`
        //   inside this worker domain (unloading prior dynamic modules).
        // - `\0TEST262_HOST\n`: install the opt-in `$262` host object.
        // - `\0MOD\n<specifier>\n<source>`: register an ES module source.
        // - `\0RUN_MOD\n<specifier>`: link and evaluate an ES module entrypoint.
        if script == "\0LAZY_FORCE\n" {
            rt.lazy_parse_config = crate::parser::LazyParseConfig::FORCE_ALL;
            let _ = host_ipc_send(out_handle, b"ok");
            continue;
        }
        if script == "\0LAZY_DISABLE\n" {
            rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
            let _ = host_ipc_send(out_handle, b"ok");
            continue;
        }
        if script == "\0RESET\n" || script == "\0RESET_TEST262\n" {
            let install_262 = script == "\0RESET_TEST262\n";
            drop(rt);
            rt = Box::new(Runtime::new());
            rt.eval_compiler = Some(runtime_eval_hook);
            rt.direct_eval_compiler = Some(runtime_direct_eval_hook);
            if install_262 {
                crate::builtins::install_test262_host(&mut rt);
            }
            let _ = host_ipc_send(out_handle, b"ok");
            continue;
        }
        if script == "\0TEST262_HOST\n" {
            crate::builtins::install_test262_host(&mut rt);
            let _ = host_ipc_send(out_handle, b"ok");
            continue;
        }
        if let Some(rest) = script.strip_prefix("\0NODE_HOST\n") {
            let boot = crate::node::NodeBootConfig::parse(rest);
            let reply = match crate::node::install_node_host(&mut rt, boot) {
                Ok(()) => "ok".to_owned(),
                Err(JsThrow) => {
                    if rt.is_exiting() {
                        let code = rt.node.as_ref().and_then(|n| n.exit_code).unwrap_or(0);
                        format!("\0EXIT{code}")
                    } else {
                        let exc = rt.pending_exception;
                        rt.pending_exception = JsValue::UNDEFINED;
                        format!("Error: {}", rt.format_display(exc))
                    }
                }
            };
            let _ = host_ipc_send(out_handle, reply.as_bytes());
            continue;
        }
        if let Some(rest) = script.strip_prefix("\0BASE\n") {
            let spec = rest.trim();
            rt.script_base_spec = if spec.is_empty() {
                None
            } else {
                Some(spec.to_owned())
            };
            let _ = host_ipc_send(out_handle, b"ok");
            continue;
        }
        if let Some(rest) = script.strip_prefix("\0MOD\n") {
            let reply = if let Some((spec, src)) = rest.split_once('\n') {
                let clean = if rt.node.is_some() {
                    crate::node::strip_shebang(src)
                } else {
                    src
                };
                rt.module_sources.insert(spec.to_owned(), clean.to_owned());
                "ok".to_owned()
            } else {
                "Error: malformed module registration envelope".to_owned()
            };
            let _ = host_ipc_send(out_handle, reply.as_bytes());
            continue;
        }
        if let Some(entry_spec) = script.strip_prefix("\0RUN_MOD\n") {
            let reply = match crate::modules::evaluate_module_entry(&mut rt, entry_spec.trim()) {
                Ok(_ns) => match rt.run_event_loop() {
                    Ok(()) => {
                        if let Some(code) = rt.node.as_ref().and_then(|n| n.exit_code) {
                            format!("\0EXIT{code}\nundefined")
                        } else {
                            "undefined".to_owned()
                        }
                    }
                    Err(JsThrow) => {
                        if let Some(code) = rt
                            .node
                            .as_ref()
                            .filter(|n| n.exited)
                            .map(|n| n.exit_code.unwrap_or(0))
                        {
                            rt.pending_exception = JsValue::UNDEFINED;
                            format!("\0EXIT{code}\nundefined")
                        } else {
                            let exc = rt.pending_exception;
                            rt.pending_exception = JsValue::UNDEFINED;
                            format!("Error: {}", rt.format_display(exc))
                        }
                    }
                },
                Err(JsThrow) => {
                    if let Some(code) = rt
                        .node
                        .as_ref()
                        .filter(|n| n.exited)
                        .map(|n| n.exit_code.unwrap_or(0))
                    {
                        rt.pending_exception = JsValue::UNDEFINED;
                        format!("\0EXIT{code}\nundefined")
                    } else {
                        let exc = rt.pending_exception;
                        rt.pending_exception = JsValue::UNDEFINED;
                        let saved_sp = rt.shadow.sp();
                        let pushed = rt.shadow.push(exc).is_some();
                        let _ = rt.run_event_loop();
                        rt.pending_exception = JsValue::UNDEFINED;
                        let s = format!("Error: {}", rt.format_display(exc));
                        if pushed {
                            rt.shadow.pop_to(saved_sp);
                        }
                        s
                    }
                }
            };
            let _ = host_ipc_send(out_handle, reply.as_bytes());
            continue;
        }

        let exec_src = if rt.node.is_some() {
            crate::node::strip_shebang(script)
        } else {
            script
        };
        let eval_res = if rt.node.is_some() {
            match crate::node::try_run_cjs_entry(&mut rt, exec_src) {
                Ok(Some(v)) => Ok(v),
                Ok(None) => eval_script_source(&mut rt, exec_src, false),
                Err(JsThrow) => Err(JsThrow),
            }
        } else {
            eval_script_source(&mut rt, exec_src, false)
        };
        let reply = match eval_res {
            Ok(val) => {
                let saved_sp = rt.shadow.sp();
                let pushed = rt.shadow.push(val).is_some();
                let s = match rt.run_event_loop() {
                    Ok(()) => {
                        let formatted = rt.format_display(val);
                        if let Some(code) = rt.node.as_ref().and_then(|n| n.exit_code) {
                            format!("\0EXIT{code}\n{formatted}")
                        } else {
                            formatted
                        }
                    }
                    Err(JsThrow) => {
                        if let Some(code) = rt
                            .node
                            .as_ref()
                            .filter(|n| n.exited)
                            .map(|n| n.exit_code.unwrap_or(0))
                        {
                            rt.pending_exception = JsValue::UNDEFINED;
                            format!("\0EXIT{code}\nundefined")
                        } else {
                            let exc = rt.pending_exception;
                            rt.pending_exception = JsValue::UNDEFINED;
                            format!("Error: {}", rt.format_display(exc))
                        }
                    }
                };
                if pushed {
                    rt.shadow.pop_to(saved_sp);
                }
                s
            }
            Err(JsThrow) => {
                if let Some(code) = rt
                    .node
                    .as_ref()
                    .filter(|n| n.exited)
                    .map(|n| n.exit_code.unwrap_or(0))
                {
                    rt.pending_exception = JsValue::UNDEFINED;
                    format!("\0EXIT{code}\nundefined")
                } else {
                    let exc = rt.pending_exception;
                    rt.pending_exception = JsValue::UNDEFINED;
                    let saved_sp = rt.shadow.sp();
                    let pushed = rt.shadow.push(exc).is_some();
                    let _ = rt.run_event_loop();
                    rt.pending_exception = JsValue::UNDEFINED;
                    let s = format!("Error: {}", rt.format_display(exc));
                    if pushed {
                        rt.shadow.pop_to(saved_sp);
                    }
                    s
                }
            }
        };
        let _ = host_ipc_send(out_handle, reply.as_bytes());
    }
}

/// Allocates a temporary byte buffer inside `wasm/js` linear memory for
/// re-entrant host -> JS `WebAssembly.Instance` import trampolines.
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_alloc(len: u32) -> u32 {
    let cap = (len as usize).max(1);
    let mut buf = Vec::<u8>::with_capacity(cap);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr as usize as u32
}

/// Frees a buffer previously returned by [`__sho_wasm_alloc`].
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_free(ptr: u32, len: u32) {
    if ptr == 0 {
        return;
    }
    let cap = (len as usize).max(1);
    // SAFETY: `ptr` and `cap` came directly from `__sho_wasm_alloc(len)`.
    unsafe {
        let _ = Vec::<u8>::from_raw_parts(ptr as usize as *mut u8, 0, cap);
    }
}

/// Re-entrant trampoline invoked by `shoken` when user WebAssembly calls an
/// imported JavaScript function from `WebAssembly.Instance(..., importObject)`.
#[unsafe(no_mangle)]
pub extern "C" fn __sho_wasm_js_import(cb_id: u32, buf_ptr: u32, buf_len: u32) -> i32 {
    crate::wasm_api::invoke_js_import_trampoline(cb_id, buf_ptr, buf_len)
}
