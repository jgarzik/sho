//! `Function`, `Symbol`, `eval`, timers, IPC, and generator built-in dispatch.

use crate::gc::{
    FunctionSymbolFn, GenResumeKind, JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs,
};
use crate::host::{host_ipc_recv, host_ipc_send, host_log};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_DESCRIPTION, SYM_LENGTH, SYM_NAME, SYM_PROTOTYPE, SYM_WK_HAS_INSTANCE,
    SYM_WK_TO_PRIMITIVE, WELL_KNOWN_SYMBOLS,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_int32};

use super::array::{alloc_rooted_empty_array, bounded_alloc_len, push_array_elem};
use super::{
    define_data, define_to_string_tag, extract_array_elems, install_global_ctor, install_method,
    install_methods, install_sym_getter, install_sym_method,
};

pub(super) fn install_global_host_fns(rt: &mut Runtime, global: GcRef) {
    let eval_fn = rt.alloc_native_builtin(FunctionSymbolFn::Eval);
    rt.intrinsics.eval_fn = eval_fn;
    define_data(
        rt,
        global,
        "eval",
        JsValue::from_object(eval_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let console = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    install_method(rt, console, FunctionSymbolFn::ConsoleLog);
    define_data(
        rt,
        global,
        "console",
        JsValue::from_object(console),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let ipc = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    install_methods(
        rt,
        ipc,
        &[FunctionSymbolFn::IpcSend, FunctionSymbolFn::IpcRecv],
    );
    define_data(
        rt,
        global,
        "ipc",
        JsValue::from_object(ipc),
        PropertyAttrs::METHOD_DEFAULT,
    );

    install_methods(
        rt,
        global,
        &[
            FunctionSymbolFn::SetTimeout,
            FunctionSymbolFn::ClearTimeout,
            FunctionSymbolFn::SetInterval,
            FunctionSymbolFn::ClearInterval,
            FunctionSymbolFn::QueueMicrotask,
        ],
    );
}

pub(super) fn install_function_builtins(rt: &mut Runtime, global: GcRef) -> GcRef {
    let fn_proto = rt.intrinsics.function_proto;
    let fn_ctor = install_global_ctor(rt, global, FunctionSymbolFn::FunctionCtor, fn_proto);
    rt.intrinsics.function_ctor = fn_ctor;
    install_methods(
        rt,
        fn_proto,
        &[
            FunctionSymbolFn::FunctionProtoCall,
            FunctionSymbolFn::FunctionProtoApply,
            FunctionSymbolFn::FunctionProtoBind,
            FunctionSymbolFn::FunctionProtoToString,
        ],
    );
    // %ThrowTypeError% intrinsic installed as `{ get, set }` for `caller` & `arguments`
    let throw_te = rt.heap.alloc_object(JsObject::new_function(
        Some(fn_proto),
        JsFunction::Native {
            func: NativeFn::FunctionSymbol(FunctionSymbolFn::ThrowTypeError),
            arity: 0,
            is_constructor: false,
            name: crate::intern::SYM_EMPTY,
        },
    ));
    let throw_te_val = JsValue::from_object(throw_te);
    for prop in ["caller", "arguments"] {
        let sym = rt.interner.intern(prop);
        rt.define_own_accessor_property(
            fn_proto,
            sym,
            throw_te_val,
            throw_te_val,
            PropertyAttrs::accessor(false, true),
        );
    }
    let empty_s = rt.alloc_string(String::new());
    rt.define_own_data_property(
        throw_te,
        SYM_LENGTH,
        JsValue::from_number(0.0),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(throw_te, SYM_NAME, empty_s, PropertyAttrs::CONST_HIDDEN);
    rt.heap.get_object_mut(throw_te).extensible = false;
    install_sym_method(
        rt,
        fn_proto,
        SYM_WK_HAS_INSTANCE,
        FunctionSymbolFn::FunctionProtoHasInstance,
        PropertyAttrs::CONST_HIDDEN,
    );
    fn_ctor
}

pub(super) fn install_generator_async_and_symbol_builtins(
    rt: &mut Runtime,
    global: GcRef,
    fn_ctor: GcRef,
) {
    // `%GeneratorFunction%`, `%GeneratorFunction.prototype%`, `%GeneratorPrototype%`
    let gen_fn_proto = rt.intrinsics.generator_function_proto;
    let gen_proto = rt.intrinsics.generator_proto;
    let gen_fn_ctor = rt.alloc_native_builtin(FunctionSymbolFn::GeneratorFunctionCtor);
    rt.set_object_proto(gen_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        gen_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(gen_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        gen_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(gen_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        gen_fn_proto,
        SYM_PROTOTYPE,
        JsValue::from_object(gen_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, gen_fn_proto, "GeneratorFunction");
    rt.define_own_data_property(
        gen_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(gen_fn_proto),
        PropertyAttrs::new(false, false, true),
    );
    install_methods(
        rt,
        gen_proto,
        &[
            FunctionSymbolFn::GeneratorProtoNext,
            FunctionSymbolFn::GeneratorProtoReturn,
            FunctionSymbolFn::GeneratorProtoThrow,
        ],
    );
    define_to_string_tag(rt, gen_proto, "Generator");

    // `%AsyncFunction%`, `%AsyncFunction.prototype%` (ECMA-262 27.7)
    let async_fn_proto = rt.intrinsics.async_function_proto;
    let async_fn_ctor = rt.alloc_native_builtin(FunctionSymbolFn::AsyncFunctionCtor);
    rt.set_object_proto(async_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        async_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(async_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        async_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, async_fn_proto, "AsyncFunction");

    // `%AsyncFromSyncIteratorPrototype%` (ECMA-262 27.1.4.2)
    install_methods(
        rt,
        rt.intrinsics.async_from_sync_iterator_proto,
        &[
            FunctionSymbolFn::AsyncFromSyncIteratorProtoNext,
            FunctionSymbolFn::AsyncFromSyncIteratorProtoReturn,
            FunctionSymbolFn::AsyncFromSyncIteratorProtoThrow,
        ],
    );

    // `%AsyncGeneratorFunction%`, `%AsyncGeneratorFunction.prototype%`, `%AsyncGeneratorPrototype%`
    let async_gen_fn_proto = rt.intrinsics.async_generator_function_proto;
    let async_gen_proto = rt.intrinsics.async_generator_proto;
    let async_gen_fn_ctor = rt.alloc_native_builtin(FunctionSymbolFn::AsyncGeneratorFunctionCtor);
    rt.set_object_proto(async_gen_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        async_gen_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(async_gen_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        async_gen_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_gen_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        async_gen_fn_proto,
        SYM_PROTOTYPE,
        JsValue::from_object(async_gen_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, async_gen_fn_proto, "AsyncGeneratorFunction");
    rt.define_own_data_property(
        async_gen_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_gen_fn_proto),
        PropertyAttrs::new(false, false, true),
    );
    install_methods(
        rt,
        async_gen_proto,
        &[
            FunctionSymbolFn::AsyncGeneratorProtoNext,
            FunctionSymbolFn::AsyncGeneratorProtoReturn,
            FunctionSymbolFn::AsyncGeneratorProtoThrow,
        ],
    );
    define_to_string_tag(rt, async_gen_proto, "AsyncGenerator");

    // `Symbol` & `Symbol.prototype`
    let sym_proto = rt.intrinsics.symbol_proto;
    let sym_ctor = install_global_ctor(rt, global, FunctionSymbolFn::SymbolCtor, sym_proto);
    install_methods(
        rt,
        sym_ctor,
        &[FunctionSymbolFn::SymbolFor, FunctionSymbolFn::SymbolKeyFor],
    );
    for &(id, prop_name, _) in WELL_KNOWN_SYMBOLS {
        define_data(
            rt,
            sym_ctor,
            prop_name,
            JsValue::from_symbol(id),
            PropertyAttrs::CONST_HIDDEN,
        );
    }
    install_methods(
        rt,
        sym_proto,
        &[
            FunctionSymbolFn::SymbolProtoToString,
            FunctionSymbolFn::SymbolProtoValueOf,
        ],
    );
    install_sym_method(
        rt,
        sym_proto,
        SYM_WK_TO_PRIMITIVE,
        FunctionSymbolFn::SymbolProtoToPrimitive,
        PropertyAttrs::new(false, false, true),
    );
    install_sym_getter(
        rt,
        sym_proto,
        SYM_DESCRIPTION,
        FunctionSymbolFn::SymbolProtoDescription,
    );
    define_to_string_tag(rt, sym_proto, "Symbol");
}

pub(super) fn call_function_symbol_native(
    rt: &mut Runtime,
    func: FunctionSymbolFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        FunctionSymbolFn::Eval => {
            let v = arg(0);
            let Some(s_ref) = v.as_string_ref() else {
                return Ok(v);
            };
            let src = rt.heap.get_string(s_ref).to_rust_string_lossy();
            if let Some(compiler) = rt.eval_compiler {
                compiler(rt, &src, false)
            } else {
                rt.throw_type_error("eval compiler not initialized");
                Err(JsThrow)
            }
        }
        FunctionSymbolFn::FunctionCtor
        | FunctionSymbolFn::GeneratorFunctionCtor
        | FunctionSymbolFn::AsyncFunctionCtor
        | FunctionSymbolFn::AsyncGeneratorFunctionCtor => {
            let mut params = Vec::new();
            let body = if args.is_empty() {
                String::new()
            } else {
                for a in &args[..args.len() - 1] {
                    params.push(rt.to_string_rust(*a)?);
                }
                rt.to_string_rust(*args.last().unwrap())?
            };
            let kw = match func {
                FunctionSymbolFn::GeneratorFunctionCtor => "function*",
                FunctionSymbolFn::AsyncFunctionCtor => "async function",
                FunctionSymbolFn::AsyncGeneratorFunctionCtor => "async function*",
                _ => "function",
            };
            let params_src = params.join(", ");
            // Validate parameter list independently to reject injected `){...}` payloads.
            let param_check = format!("({kw}({params_src}\n) {{}})");
            if let Err(err) = crate::parser::parse_program(&param_check, false) {
                rt.throw_compile_error(&err);
                return Err(JsThrow);
            }
            let src = format!("({kw}({params_src}\n) {{\n{body}\n}})");
            if let Some(compiler) = rt.eval_compiler {
                let fn_val = compiler(rt, &src, false)?;
                if let Some(fn_ref) = fn_val.as_object_ref() {
                    rt.root_push(fn_val)?;
                    let anon = rt.alloc_string("anonymous".to_owned());
                    rt.define_own_data_property(
                        fn_ref,
                        SYM_NAME,
                        anon,
                        PropertyAttrs::new(false, false, true),
                    );
                }
                Ok(fn_val)
            } else {
                rt.throw_type_error("Function compiler not initialized");
                Err(JsThrow)
            }
        }
        FunctionSymbolFn::ConsoleLog => {
            let mut parts = Vec::with_capacity(args.len());
            for &a in args {
                parts.push(rt.format_display(a));
            }
            host_log(&parts.join(" "));
            Ok(JsValue::UNDEFINED)
        }
        FunctionSymbolFn::IpcSend => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let msg = if args.len() > 1 {
                rt.to_string_rust(arg(1))?
            } else {
                String::new()
            };
            let rc = host_ipc_send(handle, msg.as_bytes());
            Ok(JsValue::from_number(f64::from(rc)))
        }
        FunctionSymbolFn::IpcRecv => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let mut buf = vec![0u8; 4096];
            let n = host_ipc_recv(handle, &mut buf);
            if n < 0 {
                return Ok(JsValue::NULL);
            }
            let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
            Ok(rt.alloc_string(s))
        }
        FunctionSymbolFn::SetTimeout | FunctionSymbolFn::SetInterval => {
            let is_interval = func == FunctionSymbolFn::SetInterval;
            let cb = arg(0);
            let delay_ms = if args.len() > 1 && !arg(1).is_undefined() {
                let n = rt.to_number(arg(1))?;
                if !n.is_finite() || n <= 0.0 {
                    0i64
                } else {
                    n.trunc().min(f64::from(i32::MAX)) as i64
                }
            } else {
                0i64
            };
            let cb_args: Vec<JsValue> = if args.len() > 2 {
                args[2..].to_vec()
            } else {
                Vec::new()
            };
            let id = rt.schedule_timer(
                cb,
                cb_args,
                delay_ms,
                if is_interval { Some(delay_ms) } else { None },
                true,
            );
            Ok(JsValue::from_i32(id as i32))
        }
        FunctionSymbolFn::ClearTimeout | FunctionSymbolFn::ClearInterval => {
            if !arg(0).is_undefined() {
                let id = to_int32(rt.to_number(arg(0))?);
                if id > 0 {
                    rt.timers.retain(|t| t.id != id as u32);
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        FunctionSymbolFn::QueueMicrotask => {
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("queueMicrotask callback must be a function");
                return Err(JsThrow);
            }
            rt.queue_microtask_cb(cb);
            Ok(JsValue::UNDEFINED)
        }
        FunctionSymbolFn::FunctionProtoCall => {
            let call_this = arg(0);
            let call_args = if args.len() > 1 { &args[1..] } else { &[] };
            rt.call_value(this_arg, call_this, call_args)
        }
        FunctionSymbolFn::FunctionProtoApply => {
            let call_this = arg(0);
            let arg_arr = arg(1);
            let (_args_val, args_ref) = alloc_rooted_empty_array(rt)?;
            if !arg_arr.is_nullish() {
                if let Some(arr_ref) = arg_arr.as_object_ref() {
                    if let ObjectKind::Array(elems) = &rt.heap.get_object(arr_ref).kind {
                        let cloned: Vec<JsValue> = elems
                            .iter_vals()
                            .map(|v| if v.is_empty() { JsValue::UNDEFINED } else { v })
                            .collect();
                        if let ObjectKind::Array(dst) = &mut rt.heap.get_object_mut(args_ref).kind {
                            *dst = cloned.into();
                        }
                    } else {
                        let len_val = rt.get_property_sym(arg_arr, crate::intern::SYM_LENGTH)?;
                        let len_f = rt.to_number(len_val)?;
                        let len = bounded_alloc_len(rt, len_f)?;
                        for i in 0..len {
                            let elem =
                                rt.get_property_val(arg_arr, JsValue::from_number(i as f64))?;
                            push_array_elem(rt, args_ref, elem);
                        }
                    }
                } else {
                    rt.throw_type_error("CreateListFromArrayLike called on non-object");
                    return Err(JsThrow);
                }
            }
            let call_args = extract_array_elems(rt, JsValue::from_object(args_ref));
            rt.call_value(this_arg, call_this, &call_args)
        }
        FunctionSymbolFn::FunctionProtoBind => {
            let Some(target) = this_arg.as_object_ref() else {
                rt.throw_type_error("Function.prototype.bind called on non-function");
                return Err(JsThrow);
            };
            if !rt.heap.get_object(target).is_callable() {
                rt.throw_type_error("Function.prototype.bind called on non-function");
                return Err(JsThrow);
            }
            let bound_this = arg(0);
            let bound_args = if args.len() > 1 {
                args[1..].to_vec()
            } else {
                Vec::new()
            };
            let bound = rt.heap.alloc_object(JsObject::new_function(
                Some(rt.intrinsics.function_proto),
                JsFunction::Bound(Box::new(crate::gc::BoundFnData {
                    target,
                    bound_this,
                    bound_args,
                })),
            ));
            Ok(JsValue::from_object(bound))
        }
        FunctionSymbolFn::FunctionProtoToString => {
            let text = arrow_source(rt, this_arg)
                .unwrap_or("function () { [compiled] }")
                .to_owned();
            Ok(rt.alloc_string(text))
        }
        FunctionSymbolFn::FunctionProtoHasInstance => Ok(JsValue::from_bool(
            rt.ordinary_has_instance(this_arg, arg(0))?,
        )),
        FunctionSymbolFn::GeneratorProtoNext => {
            rt.resume_generator(this_arg, GenResumeKind::Next, arg(0))
        }
        FunctionSymbolFn::GeneratorProtoReturn => {
            rt.resume_generator(this_arg, GenResumeKind::Return, arg(0))
        }
        FunctionSymbolFn::GeneratorProtoThrow => {
            rt.resume_generator(this_arg, GenResumeKind::Throw, arg(0))
        }
        FunctionSymbolFn::AsyncGeneratorProtoNext => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Next, arg(0))
        }
        FunctionSymbolFn::AsyncGeneratorProtoReturn => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Return, arg(0))
        }
        FunctionSymbolFn::AsyncGeneratorProtoThrow => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Throw, arg(0))
        }
        FunctionSymbolFn::AsyncFromSyncIteratorProtoNext => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Next, args)
        }
        FunctionSymbolFn::AsyncFromSyncIteratorProtoReturn => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Return, args)
        }
        FunctionSymbolFn::AsyncFromSyncIteratorProtoThrow => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Throw, args)
        }
        FunctionSymbolFn::Test262EvalScript => {
            let src = rt.to_string_rust(arg(0))?;
            let Some(hook) = rt.eval_compiler else {
                rt.throw_type_error("$262.evalScript unavailable");
                return Err(JsThrow);
            };
            hook(rt, &src, false)
        }
        FunctionSymbolFn::Test262DetachArrayBuffer => {
            let ab_val = arg(0);
            let Some(r) = ab_val.as_object_ref() else {
                rt.throw_type_error("$262.detachArrayBuffer requires an ArrayBuffer");
                return Err(JsThrow);
            };
            if let ObjectKind::ArrayBuffer(ab) = &mut rt.heap.get_object_mut(r).kind {
                if ab.wasm_memory.is_some() {
                    rt.throw_type_error("Cannot detach a WebAssembly.Memory ArrayBuffer");
                    return Err(JsThrow);
                }
                ab.detached = true;
                ab.data = crate::gc::AbBytes::Owned(Vec::new());
                rt.heap.sync_typed_array_views(r);
                Ok(JsValue::UNDEFINED)
            } else {
                rt.throw_type_error("$262.detachArrayBuffer requires a non-shared ArrayBuffer");
                Err(JsThrow)
            }
        }
        FunctionSymbolFn::Test262Gc => {
            rt.gc_collect();
            Ok(JsValue::UNDEFINED)
        }
        FunctionSymbolFn::ThrowTypeError => {
            rt.throw_type_error("'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them");
            Err(JsThrow)
        }
        FunctionSymbolFn::FunctionProtoNoop => Ok(JsValue::UNDEFINED),
        FunctionSymbolFn::SymbolCtor => {
            if is_construct {
                rt.throw_type_error("Symbol is not a constructor");
                return Err(JsThrow);
            }
            let desc = if arg(0).is_undefined() {
                None
            } else {
                Some(rt.to_string_rust(arg(0))?)
            };
            let id = rt.alloc_symbol(desc)?;
            Ok(JsValue::from_symbol(id))
        }
        FunctionSymbolFn::SymbolFor => {
            let key = rt.to_string_rust(arg(0))?;
            if let Some(&id) = rt.symbol_registry.get(&key) {
                return Ok(JsValue::from_symbol(id));
            }
            let id = rt.alloc_symbol(Some(key.clone()))?;
            rt.symbol_registry.insert(key.clone(), id);
            rt.symbol_registry_rev.insert(id, key);
            Ok(JsValue::from_symbol(id))
        }
        FunctionSymbolFn::SymbolKeyFor => {
            let Some(sym_id) = arg(0).as_symbol_id() else {
                rt.throw_type_error("Symbol.keyFor requires a Symbol argument");
                return Err(JsThrow);
            };
            if let Some(key) = rt.symbol_registry_rev.get(&sym_id).cloned() {
                Ok(rt.alloc_string(key))
            } else {
                Ok(JsValue::UNDEFINED)
            }
        }
        FunctionSymbolFn::SymbolProtoToString => {
            let id = unbox_symbol(rt, this_arg)?;
            let s = rt.symbol_descriptive_string(id);
            Ok(rt.alloc_string(s))
        }
        FunctionSymbolFn::SymbolProtoValueOf | FunctionSymbolFn::SymbolProtoToPrimitive => {
            let id = unbox_symbol(rt, this_arg)?;
            Ok(JsValue::from_symbol(id))
        }
        FunctionSymbolFn::SymbolProtoDescription => {
            let id = unbox_symbol(rt, this_arg)?;
            match rt
                .symbol_descriptions
                .get(id as usize)
                .and_then(|d| d.as_ref())
                .cloned()
            {
                Some(s) => Ok(rt.alloc_string(s)),
                None => Ok(JsValue::UNDEFINED),
            }
        }
    }
}

fn unbox_symbol(rt: &mut Runtime, val: JsValue) -> JsResult<u32> {
    if let Some(id) = val.as_symbol_id() {
        return Ok(id);
    }
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
        && let Some(id) = v.as_symbol_id()
    {
        return Ok(id);
    }
    rt.throw_type_error("Symbol.prototype method requires a Symbol");
    Err(JsThrow)
}

// For synchronous arrows the parameter span starts at the first token
// of the function. Other forms need an earlier start to include the
// function keyword, method name or async modifier.
fn arrow_source(rt: &Runtime, value: JsValue) -> Option<&str> {
    let (id, index) = match &rt.heap.get_object(value.as_object_ref()?).kind {
        ObjectKind::Function(JsFunction::Bytecode(f)) => f.parent_lazy?,
        ObjectKind::Function(JsFunction::Compiled(f)) if f.is_lazy() => (f.script_id, f.table_slot),
        ObjectKind::Function(JsFunction::Compiled(f)) => {
            let script = rt.scripts.get(f.script_id as usize)?.as_ref()?;
            let meta = script.funcs.iter().find(|m| m.table_slot == f.table_slot)?;
            let (start, end) = meta.arrow_span?;
            return script
                .lazy_source
                .as_ref()?
                .get(start as usize..end as usize);
        }
        _ => return None,
    };
    let script = rt.scripts.get(id as usize)?.as_ref()?;
    let entry = script.lazy_funcs.get(index as usize)?;
    if !entry.ctx.is_arrow || entry.ctx.is_async {
        return None;
    }
    script
        .lazy_source
        .as_ref()?
        .get(entry.params_start as usize..entry.body_end as usize)
}
