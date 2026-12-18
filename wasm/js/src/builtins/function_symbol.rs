//! `Function`, `Symbol`, `eval`, timers, IPC, and generator built-in dispatch.

use crate::gc::{GenResumeKind, JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::host::{host_ipc_recv, host_ipc_send, host_log};
use crate::intern::SYM_NAME;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue, to_int32};

use super::array::{alloc_rooted_empty_array, bounded_alloc_len, push_array_elem};
use super::{extract_array_elems, root_value};

pub(super) fn call_function_symbol_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::Eval => {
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
        NativeFn::FunctionCtor
        | NativeFn::GeneratorFunctionCtor
        | NativeFn::AsyncFunctionCtor
        | NativeFn::AsyncGeneratorFunctionCtor => {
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
                NativeFn::GeneratorFunctionCtor => "function*",
                NativeFn::AsyncFunctionCtor => "async function",
                NativeFn::AsyncGeneratorFunctionCtor => "async function*",
                _ => "function",
            };
            let params_src = params.join(", ");
            // Validate parameter list independently to reject injected `){...}` payloads.
            let param_check = format!("({kw}({params_src}\n) {{}})");
            if let Err(msg) = crate::parser::parse_program(&param_check, false) {
                let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
                rt.throw_syntax_error(clean);
                return Err(JsThrow);
            }
            let src = format!("({kw}({params_src}\n) {{\n{body}\n}})");
            if let Some(compiler) = rt.eval_compiler {
                let fn_val = compiler(rt, &src, false)?;
                if let Some(fn_ref) = fn_val.as_object_ref() {
                    let saved = root_value(rt, fn_val)?;
                    let anon = rt.alloc_string("anonymous".to_owned());
                    rt.define_own_data_property(
                        fn_ref,
                        SYM_NAME,
                        anon,
                        PropertyAttrs::new(false, false, true),
                    );
                    rt.shadow.pop_to(saved);
                }
                Ok(fn_val)
            } else {
                rt.throw_type_error("Function compiler not initialized");
                Err(JsThrow)
            }
        }
        NativeFn::ConsoleLog => {
            let mut parts = Vec::with_capacity(args.len());
            for &a in args {
                parts.push(rt.format_display(a));
            }
            host_log(&parts.join(" "));
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::IpcSend => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let msg = if args.len() > 1 {
                rt.to_string_rust(arg(1))?
            } else {
                String::new()
            };
            let rc = host_ipc_send(handle, msg.as_bytes());
            Ok(JsValue::from_number(f64::from(rc)))
        }
        NativeFn::IpcRecv => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let mut buf = vec![0u8; 4096];
            let n = host_ipc_recv(handle, &mut buf);
            if n < 0 {
                return Ok(JsValue::NULL);
            }
            let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
            Ok(rt.alloc_string(s))
        }
        NativeFn::SetTimeout | NativeFn::SetInterval => {
            let is_interval = func == NativeFn::SetInterval;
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
            let id = rt.next_timer_id;
            rt.next_timer_id = rt.next_timer_id.wrapping_add(1).max(1);
            let now = crate::host::host_clock_now_ms();
            rt.timers.push(crate::runtime::TimerEntry {
                id,
                callback: cb,
                args: cb_args,
                due_ms: now.saturating_add(delay_ms),
                interval_ms: if is_interval { Some(delay_ms) } else { None },
                refed: true,
            });
            Ok(JsValue::from_i32(id as i32))
        }
        NativeFn::ClearTimeout | NativeFn::ClearInterval => {
            if !arg(0).is_undefined() {
                let id = to_int32(rt.to_number(arg(0))?);
                if id > 0 {
                    rt.timers.retain(|t| t.id != id as u32);
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::QueueMicrotask => {
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("queueMicrotask callback must be a function");
                return Err(JsThrow);
            }
            rt.microtasks
                .push_back(crate::runtime::Microtask::Callback(cb));
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::FunctionProtoCall => {
            let call_this = arg(0);
            let call_args = if args.len() > 1 { &args[1..] } else { &[] };
            rt.call_value(this_arg, call_this, call_args)
        }
        NativeFn::FunctionProtoApply => {
            let call_this = arg(0);
            let arg_arr = arg(1);
            let (saved_sp, _args_val, args_ref) = alloc_rooted_empty_array(rt)?;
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
                        let len_val = match rt.get_property_sym(arg_arr, crate::intern::SYM_LENGTH)
                        {
                            Ok(v) => v,
                            Err(JsThrow) => {
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        };
                        let len_f = match rt.to_number(len_val) {
                            Ok(n) => n,
                            Err(JsThrow) => {
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        };
                        let len = match bounded_alloc_len(rt, len_f) {
                            Ok(n) => n,
                            Err(JsThrow) => {
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        };
                        for i in 0..len {
                            let elem = match rt
                                .get_property_val(arg_arr, JsValue::from_number(i as f64))
                            {
                                Ok(v) => v,
                                Err(JsThrow) => {
                                    rt.shadow.pop_to(saved_sp);
                                    return Err(JsThrow);
                                }
                            };
                            push_array_elem(rt, args_ref, elem);
                        }
                    }
                } else {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_type_error("CreateListFromArrayLike called on non-object");
                    return Err(JsThrow);
                }
            }
            let call_args = extract_array_elems(rt, JsValue::from_object(args_ref));
            let res = rt.call_value(this_arg, call_this, &call_args);
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::FunctionProtoBind => {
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
        NativeFn::FunctionProtoToString => {
            Ok(rt.alloc_string("function () { [compiled] }".to_owned()))
        }
        NativeFn::FunctionProtoHasInstance => Ok(JsValue::from_bool(
            rt.ordinary_has_instance(this_arg, arg(0))?,
        )),
        NativeFn::GeneratorProtoNext => rt.resume_generator(this_arg, GenResumeKind::Next, arg(0)),
        NativeFn::GeneratorProtoReturn => {
            rt.resume_generator(this_arg, GenResumeKind::Return, arg(0))
        }
        NativeFn::GeneratorProtoThrow => {
            rt.resume_generator(this_arg, GenResumeKind::Throw, arg(0))
        }
        NativeFn::AsyncGeneratorProtoNext => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Next, arg(0))
        }
        NativeFn::AsyncGeneratorProtoReturn => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Return, arg(0))
        }
        NativeFn::AsyncGeneratorProtoThrow => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Throw, arg(0))
        }
        NativeFn::AsyncFromSyncIteratorProtoNext => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Next, args)
        }
        NativeFn::AsyncFromSyncIteratorProtoReturn => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Return, args)
        }
        NativeFn::AsyncFromSyncIteratorProtoThrow => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Throw, args)
        }
        NativeFn::Test262EvalScript => {
            let src = rt.to_string_rust(arg(0))?;
            let Some(hook) = rt.eval_compiler else {
                rt.throw_type_error("$262.evalScript unavailable");
                return Err(JsThrow);
            };
            hook(rt, &src, false)
        }
        NativeFn::Test262DetachArrayBuffer => {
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
                ab.data = Vec::new();
                Ok(JsValue::UNDEFINED)
            } else {
                rt.throw_type_error("$262.detachArrayBuffer requires a non-shared ArrayBuffer");
                Err(JsThrow)
            }
        }
        NativeFn::Test262Gc => {
            rt.gc_collect();
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::ThrowTypeError => {
            rt.throw_type_error("'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them");
            Err(JsThrow)
        }
        NativeFn::FunctionProtoNoop => Ok(JsValue::UNDEFINED),
        NativeFn::SymbolCtor => {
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
        NativeFn::SymbolFor => {
            let key = rt.to_string_rust(arg(0))?;
            if let Some(&id) = rt.symbol_registry.get(&key) {
                return Ok(JsValue::from_symbol(id));
            }
            let id = rt.alloc_symbol(Some(key.clone()))?;
            rt.symbol_registry.insert(key.clone(), id);
            rt.symbol_registry_rev.insert(id, key);
            Ok(JsValue::from_symbol(id))
        }
        NativeFn::SymbolKeyFor => {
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
        NativeFn::SymbolProtoToString => {
            let id = unbox_symbol(rt, this_arg)?;
            let s = rt.symbol_descriptive_string(id);
            Ok(rt.alloc_string(s))
        }
        NativeFn::SymbolProtoValueOf | NativeFn::SymbolProtoToPrimitive => {
            let id = unbox_symbol(rt, this_arg)?;
            Ok(JsValue::from_symbol(id))
        }
        NativeFn::SymbolProtoDescription => {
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

        _ => unreachable!("unexpected NativeFn in function_symbol"),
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
