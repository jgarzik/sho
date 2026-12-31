//! Stack-based Tier-0 bytecode interpreter executing directly on `Runtime::vm_stack`
//! with precise GC rooting at every safepoint.

use std::rc::Rc;

use crate::gc::{
    CompiledFnData, JsEnv, JsFunction, JsObject, ObjectKind, PropSlots, PropertyAttrs,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

use super::bytecode::{BytecodeFnData, BytecodeModule, Op, TIER0_CALL_WEIGHT};

/// Maximum VM operand + local stack depth (prevents unbounded recursion/stack growth).
const MAX_VM_STACK: usize = 65_536;

/// Executes function `func_idx` in `module` with `this_val`, `args`, and `outer_env`.
pub(crate) fn exec_bytecode(
    rt: &mut Runtime,
    module: &Rc<BytecodeModule>,
    func_idx: u32,
    this_val: JsValue,
    args: &[JsValue],
    outer_env: Option<GcRef>,
) -> JsResult<JsValue> {
    let func = &module.funcs[func_idx as usize];
    func.hotness
        .set(func.hotness.get().saturating_add(TIER0_CALL_WEIGHT));

    let num_locals = func.num_locals as usize;
    let base = rt.vm_stack.len();
    if base + num_locals + 64 > MAX_VM_STACK {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    // Push module onto `vm_active_modules` so `const_strings` stay GC-rooted.
    rt.vm_active_modules.push(Rc::clone(module));
    // Root `this_val` and `outer_env` on `vm_stack` (before frame locals).
    let this_slot = base;
    let env_slot = base + 1;
    let locals_base = base + 2;
    rt.vm_stack.push(this_val);
    rt.vm_stack.push(match outer_env {
        Some(e) => JsValue::from_env(e),
        None => JsValue::UNDEFINED,
    });
    for &is_tdz in &func.local_tdz {
        rt.vm_stack.push(if is_tdz {
            JsValue::EMPTY
        } else {
            JsValue::UNDEFINED
        });
    }
    // Root incoming args before any potential GC during `JsEnv` allocation.
    let args_root_start = rt.vm_stack.len();
    rt.vm_stack.extend_from_slice(args);

    let res = run_frame(
        rt,
        module,
        func_idx,
        this_slot,
        env_slot,
        locals_base,
        args_root_start,
        args.len(),
    );

    rt.vm_stack.truncate(base);
    rt.vm_active_modules.pop();
    res
}

#[allow(clippy::too_many_arguments)]
fn run_frame(
    rt: &mut Runtime,
    module: &Rc<BytecodeModule>,
    func_idx: u32,
    this_slot: usize,
    env_slot: usize,
    locals_base: usize,
    args_root_start: usize,
    argc: usize,
) -> JsResult<JsValue> {
    let func = &module.funcs[func_idx as usize];

    // ECMA-262 OrdinaryCallBindThis: coerce sloppy non-arrow `this` (nullish ->
    // globalThis, primitive -> ToObject) after args and outer_env are GC-rooted.
    if !func.is_strict && !func.is_arrow && !func.is_script_entry {
        let raw_this = rt.vm_stack[this_slot];
        if !raw_this.is_object() {
            let bound = rt.bind_sloppy_this(raw_this);
            rt.vm_stack[this_slot] = bound;
        }
    }

    // Allocate lexical `JsEnv` if this function has captured bindings.
    let cur_env: Option<GcRef> = if func.has_own_env {
        let meta = &module.env_metas[func.env_meta_idx as usize];
        rt.maybe_gc();
        let parent_after_gc = rt.vm_stack[env_slot].as_env_ref();
        let mut env = JsEnv::new(parent_after_gc, vec![JsValue::EMPTY; meta.len()]);
        env.names.extend_from_slice(meta);
        let er = rt.heap.alloc_env(env);
        rt.vm_stack[env_slot] = JsValue::from_env(er);
        // Bind captured parameters into the new `JsEnv`.
        for &(pidx, eslot) in &func.captured_params {
            let v = if (pidx as usize) < argc {
                rt.vm_stack[args_root_start + pidx as usize]
            } else {
                JsValue::UNDEFINED
            };
            rt.heap.get_env_mut(er).slots[eslot as usize] = v;
        }
        Some(er)
    } else {
        rt.vm_stack[env_slot].as_env_ref()
    };

    // Bind uncaptured parameters into local slots.
    for &(pidx, lslot) in &func.local_params {
        let v = if (pidx as usize) < argc {
            rt.vm_stack[args_root_start + pidx as usize]
        } else {
            JsValue::UNDEFINED
        };
        rt.vm_stack[locals_base + lslot as usize] = v;
    }

    // Sample parameter types into Tier-0 feedback during warmup profiling.
    let profile_active = {
        let mut fb = func.feedback.borrow_mut();
        let slice = &rt.vm_stack[args_root_start..args_root_start + argc];
        fb.observe_entry(rt, rt.vm_stack[this_slot], slice);
        fb.call_count <= crate::feedback::PROFILE_CALL_LIMIT
    };

    // Pop temporary argument roots; operand stack starts right after locals.
    rt.vm_stack.truncate(args_root_start);

    let strict = func.is_strict;
    let code = &func.code;
    let mut pc: usize = 0;

    while pc < code.len() {
        let op = code[pc];
        pc += 1;

        match op {
            Op::Undef => rt.vm_stack.push(JsValue::UNDEFINED),
            Op::Null => rt.vm_stack.push(JsValue::NULL),
            Op::True => rt.vm_stack.push(JsValue::from_bool(true)),
            Op::False => rt.vm_stack.push(JsValue::from_bool(false)),
            Op::Int(n) => rt.vm_stack.push(JsValue::from_i32(n)),
            Op::ConstVal(idx) => rt.vm_stack.push(module.const_vals[idx as usize]),
            Op::ConstStr(idx) => {
                rt.vm_stack
                    .push(JsValue::from_string(module.const_strings[idx as usize]));
            }
            Op::Pop => {
                rt.vm_stack.pop();
            }
            Op::Dup => {
                let v = *rt.vm_stack.last().unwrap();
                rt.vm_stack.push(v);
            }
            Op::Dup2 => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                rt.vm_stack.push(a);
                rt.vm_stack.push(b);
            }
            Op::Swap => {
                let len = rt.vm_stack.len();
                rt.vm_stack.swap(len - 2, len - 1);
            }

            Op::GetLocal(slot) => {
                let v = rt.vm_stack[locals_base + slot as usize];
                if v.is_empty() {
                    rt.throw_reference_error("Cannot access variable before initialization");
                    return Err(JsThrow);
                }
                rt.vm_stack.push(v);
            }
            Op::SetLocal(slot) => {
                let idx = locals_base + slot as usize;
                if rt.vm_stack[idx].is_empty() {
                    rt.throw_reference_error("Cannot access variable before initialization");
                    return Err(JsThrow);
                }
                let v = *rt.vm_stack.last().unwrap();
                rt.vm_stack[idx] = v;
            }
            Op::InitLocal(slot) => {
                let v = *rt.vm_stack.last().unwrap();
                rt.vm_stack[locals_base + slot as usize] = v;
            }
            Op::ResetLocalTdz(slot) => {
                rt.vm_stack[locals_base + slot as usize] = JsValue::EMPTY;
            }
            Op::GetThis => {
                let v = rt.vm_stack[this_slot];
                rt.vm_stack.push(v);
            }

            Op::GetEnv { hops, slot } => {
                let Some(mut er) = cur_env else {
                    rt.throw_reference_error("Missing lexical environment");
                    return Err(JsThrow);
                };
                for _ in 0..hops {
                    let Some(p) = rt.heap.get_env(er).parent else {
                        rt.throw_reference_error("Missing outer lexical environment");
                        return Err(JsThrow);
                    };
                    er = p;
                }
                let v = rt.heap.get_env(er).slots[slot as usize];
                if v.is_empty() {
                    rt.throw_reference_error("Cannot access variable before initialization");
                    return Err(JsThrow);
                }
                rt.vm_stack.push(v);
            }
            Op::SetEnv {
                hops,
                slot,
                is_const,
            } => {
                let Some(mut er) = cur_env else {
                    rt.throw_reference_error("Missing lexical environment");
                    return Err(JsThrow);
                };
                for _ in 0..hops {
                    let Some(p) = rt.heap.get_env(er).parent else {
                        rt.throw_reference_error("Missing outer lexical environment");
                        return Err(JsThrow);
                    };
                    er = p;
                }
                let old = rt.heap.get_env(er).slots[slot as usize];
                if old.is_empty() {
                    rt.throw_reference_error("Cannot access variable before initialization");
                    return Err(JsThrow);
                }
                if is_const {
                    rt.throw_type_error("Assignment to constant variable");
                    return Err(JsThrow);
                }
                let v = *rt.vm_stack.last().unwrap();
                rt.heap.get_env_mut(er).slots[slot as usize] = v;
            }
            Op::InitEnv(slot) => {
                let er = cur_env.expect("InitEnv requires own env");
                let v = *rt.vm_stack.last().unwrap();
                rt.heap.get_env_mut(er).slots[slot as usize] = v;
            }

            Op::EnvOrGlobalGet(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = env_or_global_get(rt, cur_env, sym)?;
                rt.vm_stack.push(v);
            }
            Op::EnvOrGlobalSet(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = *rt.vm_stack.last().unwrap();
                env_or_global_set(rt, cur_env, sym, v, strict)?;
            }
            Op::EnvOrGlobalTypeof(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = env_or_global_typeof(rt, cur_env, sym)?;
                rt.vm_stack.push(v);
            }

            Op::GetGlobal(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = rt.get_global_binding(sym)?;
                rt.vm_stack.push(v);
            }
            Op::SetGlobal(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = *rt.vm_stack.last().unwrap();
                rt.set_global_binding(sym, v, strict)?;
            }
            Op::DeclareGlobalLex { sym, is_const } => {
                let sym_id = module.const_syms[sym as usize];
                rt.define_global_lex(sym_id, JsValue::EMPTY, is_const);
            }
            Op::InitGlobalLex { sym, is_const } => {
                let sym_id = module.const_syms[sym as usize];
                let v = *rt.vm_stack.last().unwrap();
                rt.define_global_lex(sym_id, v, is_const);
            }
            Op::DeclareGlobalVar { sym, configurable } => {
                let sym_id = module.const_syms[sym as usize];
                let g = rt.global_obj;
                if !rt.has_own_property(g, sym_id) {
                    let attrs = PropertyAttrs::new(true, true, configurable);
                    rt.define_own_data_property(g, sym_id, JsValue::UNDEFINED, attrs);
                }
            }
            Op::TypeofGlobal(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let v = if let Some((lv, _)) = rt.get_global_lex_entry(sym) {
                    if lv.is_empty() {
                        let s = rt.interner.get(sym).into_owned();
                        rt.throw_reference_error(&format!(
                            "Cannot access '{s}' before initialization"
                        ));
                        return Err(JsThrow);
                    }
                    lv
                } else if rt.has_property_sym(rt.global_obj, sym) {
                    rt.get_property_sym(JsValue::from_object(rt.global_obj), sym)?
                } else {
                    JsValue::UNDEFINED
                };
                let s = rt.typeof_str(v);
                let sv = rt.alloc_string(s);
                rt.vm_stack.push(sv);
            }

            Op::MakeClosure(fidx) => {
                let parent_lazy = module.funcs[fidx as usize].parent_lazy;
                let fn_ref = alloc_bytecode_fn(rt, module, fidx as u32, cur_env, parent_lazy);
                rt.vm_stack.push(JsValue::from_object(fn_ref));
            }
            Op::MakeLazyClosure(desc_idx) => {
                let d = module.lazy_descs[desc_idx as usize];
                let name_str = module.const_strings[d.name_str_idx as usize];
                let meta = crate::runtime::CompiledFuncMeta {
                    table_slot: d.lazy_idx,
                    fast_table_slot: u32::MAX,
                    fast_arity: 0xFF,
                    arity: u32::from(d.arity),
                    is_arrow: (d.flags & CompiledFnData::FLAG_ARROW) != 0,
                    is_constructor: (d.flags & CompiledFnData::FLAG_CONSTRUCTOR) != 0,
                    is_strict: (d.flags & CompiledFnData::FLAG_STRICT) != 0,
                    is_generator: (d.flags & CompiledFnData::FLAG_GENERATOR) != 0,
                    is_async: (d.flags & CompiledFnData::FLAG_ASYNC) != 0,
                    has_direct_eval: (d.flags & CompiledFnData::FLAG_HAS_DIRECT_EVAL) != 0,
                    uses_new_target: (d.flags & CompiledFnData::FLAG_USES_NEW_TARGET) != 0,
                    needs_outer_env: true,
                    is_immutable_self_fn: false,
                    lazy_idx: d.lazy_idx,
                    arrow_span: None,
                    name_sym: d.name_sym,
                    name_str,
                };
                rt.maybe_gc();
                let fn_ref = {
                    let mut guard = rt.inhibit_gc();
                    guard.alloc_compiled_fn_meta(d.script_id, meta, cur_env)
                };
                rt.vm_stack.push(JsValue::from_object(fn_ref));
            }
            Op::SetFnName(sym_idx) => {
                let sym = module.const_syms[sym_idx as usize];
                let val = *rt.vm_stack.last().unwrap();
                rt.set_fn_name_sym(val, sym);
            }

            Op::NewObject => {
                let obj = rt.alloc_ordinary_object();
                rt.vm_stack.push(obj);
            }
            Op::NewObjectShape { shape_idx, count } => {
                let n = count as usize;
                let sid = module.const_shapes[shape_idx as usize];
                rt.maybe_gc();
                let start = rt.vm_stack.len() - n;
                let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
                obj.shape = sid;
                let mut slots = PropSlots::new();
                for i in 0..n {
                    slots.push(rt.vm_stack[start + i]);
                }
                obj.slots = slots;
                let obj_ref = rt.heap.alloc_object(obj);
                rt.vm_stack.truncate(start);
                rt.vm_stack.push(JsValue::from_object(obj_ref));
            }
            Op::NewArray(count) => {
                let n = count as usize;
                rt.maybe_gc();
                let start = rt.vm_stack.len() - n;
                let elems: Vec<JsValue> = rt.vm_stack[start..].to_vec();
                rt.vm_stack.truncate(start);
                let arr_val = rt.alloc_array(elems);
                rt.vm_stack.push(arr_val);
            }
            Op::GetProp(sym_idx) => {
                let site_pc = (pc - 1) as u32;
                let sym = module.const_syms[sym_idx as usize];
                let obj = *rt.vm_stack.last().unwrap();
                if profile_active && let Some(oref) = obj.as_object_ref() {
                    let o = rt.heap.get_object(oref);
                    if let Some(p) = o.lookup_prop(&rt.shapes, sym)
                        && !p.attrs.is_accessor()
                    {
                        let is_inline = (p.slot as usize) < crate::gc::INLINE_PROP_SLOTS;
                        func.feedback
                            .borrow_mut()
                            .prop_sites
                            .entry(site_pc)
                            .or_default()
                            .observe_own(o.shape, p.slot as u16, is_inline);
                    }
                }
                let val = fast_get_prop_sym(rt, obj, sym)?;
                *rt.vm_stack.last_mut().unwrap() = val;
            }
            Op::SetProp(sym_idx) => {
                let site_pc = (pc - 1) as u32;
                let sym = module.const_syms[sym_idx as usize];
                let len = rt.vm_stack.len();
                let obj = rt.vm_stack[len - 2];
                let val = rt.vm_stack[len - 1];
                fast_set_prop_sym(rt, obj, sym, val, strict)?;
                if profile_active && let Some(oref) = obj.as_object_ref() {
                    let o = rt.heap.get_object(oref);
                    if let Some(p) = o.lookup_prop(&rt.shapes, sym)
                        && !p.attrs.is_accessor()
                    {
                        let is_inline = (p.slot as usize) < crate::gc::INLINE_PROP_SLOTS;
                        func.feedback
                            .borrow_mut()
                            .prop_sites
                            .entry(site_pc)
                            .or_default()
                            .observe_own(o.shape, p.slot as u16, is_inline);
                    }
                }
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = val;
            }
            Op::GetElem => {
                let site_pc = (pc - 1) as u32;
                let len = rt.vm_stack.len();
                let obj = rt.vm_stack[len - 2];
                let key = rt.vm_stack[len - 1];
                if profile_active && let Some(oref) = obj.as_object_ref() {
                    func.feedback
                        .borrow_mut()
                        .elem_sites
                        .entry(site_pc)
                        .or_default()
                        .observe_obj(rt, oref, false);
                }
                let val = fast_get_elem(rt, obj, key)?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = val;
            }
            Op::SetElem => {
                let site_pc = (pc - 1) as u32;
                let len = rt.vm_stack.len();
                let obj = rt.vm_stack[len - 3];
                let key = rt.vm_stack[len - 2];
                let val = rt.vm_stack[len - 1];
                if profile_active && let Some(oref) = obj.as_object_ref() {
                    func.feedback
                        .borrow_mut()
                        .elem_sites
                        .entry(site_pc)
                        .or_default()
                        .observe_obj(rt, oref, false);
                }
                rt.set_property_val(obj, key, val, strict)?;
                rt.vm_stack.truncate(len - 2);
                *rt.vm_stack.last_mut().unwrap() = val;
            }

            // --- Operators (fast inline Int50 / number paths before Runtime fallback) ---
            Op::Add => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i64(x + y)
                } else {
                    rt.op_add(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Sub => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i64(x - y)
                } else {
                    rt.op_sub(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Mul => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    if let Some(p) = x.checked_mul(y)
                        && (p != 0 || (x >= 0 && y >= 0))
                    {
                        JsValue::from_i64(p)
                    } else {
                        JsValue::from_number((x as f64) * (y as f64))
                    }
                } else {
                    rt.op_mul(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Div => {
                let len = rt.vm_stack.len();
                let r = rt.op_div(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Mod => {
                let len = rt.vm_stack.len();
                let r = rt.op_mod(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Pow => {
                let len = rt.vm_stack.len();
                let r = rt.op_pow(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::BitAnd => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i32((x as i32) & (y as i32))
                } else {
                    rt.op_bit_and(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::BitOr => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i32((x as i32) | (y as i32))
                } else {
                    rt.op_bit_or(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::BitXor => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i32((x as i32) ^ (y as i32))
                } else {
                    rt.op_bit_xor(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Shl => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i32((x as i32).wrapping_shl((y as u32) & 0x1f))
                } else {
                    rt.op_shl(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Shr => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    JsValue::from_i32((x as i32).wrapping_shr((y as u32) & 0x1f))
                } else {
                    rt.op_shr(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::UShr => {
                let len = rt.vm_stack.len();
                let r = rt.op_ushr(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Eq => {
                let len = rt.vm_stack.len();
                let b = rt.abstract_eq(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::Neq => {
                let len = rt.vm_stack.len();
                let b = !rt.abstract_eq(rt.vm_stack[len - 2], rt.vm_stack[len - 1])?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::StrictEq => {
                let len = rt.vm_stack.len();
                let b = rt.strict_eq(rt.vm_stack[len - 2], rt.vm_stack[len - 1]);
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::StrictNeq => {
                let len = rt.vm_stack.len();
                let b = !rt.strict_eq(rt.vm_stack[len - 2], rt.vm_stack[len - 1]);
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::Lt => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    x < y
                } else {
                    rt.op_lt(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(r);
            }
            Op::Le => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    x <= y
                } else {
                    rt.op_le(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(r);
            }
            Op::Gt => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    x > y
                } else {
                    rt.op_gt(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(r);
            }
            Op::Ge => {
                let len = rt.vm_stack.len();
                let a = rt.vm_stack[len - 2];
                let b = rt.vm_stack[len - 1];
                let r = if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
                    x >= y
                } else {
                    rt.op_ge(a, b)?
                };
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(r);
            }
            Op::In => {
                let len = rt.vm_stack.len();
                let key = rt.vm_stack[len - 2];
                let obj = rt.vm_stack[len - 1];
                let b = rt.in_op(key, obj)?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::Instanceof => {
                let len = rt.vm_stack.len();
                let lhs = rt.vm_stack[len - 2];
                let rhs = rt.vm_stack[len - 1];
                let b = rt.instanceof_op(lhs, rhs)?;
                rt.vm_stack.pop();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(b);
            }
            Op::Neg => {
                let v = *rt.vm_stack.last().unwrap();
                let r = rt.op_neg(v)?;
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Pos => {
                let v = *rt.vm_stack.last().unwrap();
                let n = rt.to_number(v)?;
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_number(n);
            }
            Op::Not => {
                let v = *rt.vm_stack.last().unwrap();
                *rt.vm_stack.last_mut().unwrap() = JsValue::from_bool(!rt.to_boolean(v));
            }
            Op::BitNot => {
                let v = *rt.vm_stack.last().unwrap();
                let r = rt.op_bit_not(v)?;
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::Typeof => {
                let v = *rt.vm_stack.last().unwrap();
                let s = rt.typeof_str(v);
                let sv = rt.alloc_string(s);
                *rt.vm_stack.last_mut().unwrap() = sv;
            }
            Op::Void => {
                *rt.vm_stack.last_mut().unwrap() = JsValue::UNDEFINED;
            }
            Op::ToNumeric => {
                let v = *rt.vm_stack.last().unwrap();
                let r = rt.to_numeric(v)?;
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::IncNum => {
                let v = *rt.vm_stack.last().unwrap();
                let r = if let Some(x) = v.as_int() {
                    JsValue::from_i64(x + 1)
                } else if let Some(br) = v.as_bigint_ref() {
                    let sum = rt
                        .heap
                        .get_bigint(br)
                        .add(&crate::bigint::JsBigInt::from_i64(1));
                    rt.alloc_bigint(sum)
                } else {
                    JsValue::from_number(v.as_number().unwrap() + 1.0)
                };
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::DecNum => {
                let v = *rt.vm_stack.last().unwrap();
                let r = if let Some(x) = v.as_int() {
                    JsValue::from_i64(x - 1)
                } else if let Some(br) = v.as_bigint_ref() {
                    let diff = rt
                        .heap
                        .get_bigint(br)
                        .sub(&crate::bigint::JsBigInt::from_i64(1));
                    rt.alloc_bigint(diff)
                } else {
                    JsValue::from_number(v.as_number().unwrap() - 1.0)
                };
                *rt.vm_stack.last_mut().unwrap() = r;
            }
            Op::ConcatStrings(count) => {
                let n = count as usize;
                let start = rt.vm_stack.len() - n;
                let mut acc = crate::js_string::JsString::empty();
                for i in 0..n {
                    let v = rt.vm_stack[start + i];
                    let part = rt.to_js_string(v)?;
                    acc = acc.concat(&part);
                }
                rt.vm_stack.truncate(start);
                let sv = rt.alloc_string(acc);
                rt.vm_stack.push(sv);
            }

            // --- Control flow ---
            Op::Jump(target) => pc = target as usize,
            Op::JumpIfFalse(target) => {
                let v = rt.vm_stack.pop().unwrap();
                if !rt.to_boolean(v) {
                    pc = target as usize;
                }
            }
            Op::JumpIfTrue(target) => {
                let v = rt.vm_stack.pop().unwrap();
                if rt.to_boolean(v) {
                    pc = target as usize;
                }
            }
            Op::JumpIfFalseKeep(target) => {
                let v = *rt.vm_stack.last().unwrap();
                if !rt.to_boolean(v) {
                    pc = target as usize;
                }
            }
            Op::JumpIfTrueKeep(target) => {
                let v = *rt.vm_stack.last().unwrap();
                if rt.to_boolean(v) {
                    pc = target as usize;
                }
            }
            Op::JumpIfNotNullishKeep(target) => {
                let v = *rt.vm_stack.last().unwrap();
                if !v.is_null() && !v.is_undefined() {
                    pc = target as usize;
                }
            }
            Op::Backedge(target) => {
                func.hotness.set(func.hotness.get().saturating_add(1));
                if profile_active {
                    let mut fb = func.feedback.borrow_mut();
                    fb.loop_backedges = fb.loop_backedges.saturating_add(1);
                }
                rt.check_loop_interrupt(1)?;
                pc = target as usize;
            }
            Op::Return => {
                return Ok(rt.vm_stack.pop().unwrap_or(JsValue::UNDEFINED));
            }

            // --- Calls ---
            Op::Call(argc_u16) => {
                let site_pc = (pc - 1) as u32;
                let argc = argc_u16 as usize;
                let callee_idx = rt.vm_stack.len() - 1 - argc;
                let callee = rt.vm_stack[callee_idx];
                if profile_active {
                    record_call_site_feedback(rt, &func.feedback, site_pc, callee);
                }
                let call_args: Vec<JsValue> = rt.vm_stack[callee_idx + 1..].to_vec();
                let ret = rt.call_value(callee, JsValue::UNDEFINED, &call_args)?;
                rt.vm_stack.truncate(callee_idx);
                rt.vm_stack.push(ret);
            }
            Op::CallWithThis(argc_u16) => {
                let site_pc = (pc - 1) as u32;
                let n = argc_u16 as usize;
                let recv_idx = rt.vm_stack.len() - 2 - n;
                let recv = rt.vm_stack[recv_idx];
                let callee = rt.vm_stack[recv_idx + 1];
                if profile_active {
                    record_call_site_feedback(rt, &func.feedback, site_pc, callee);
                }
                let call_args: Vec<JsValue> = rt.vm_stack[recv_idx + 2..].to_vec();
                let ret = rt.call_value(callee, recv, &call_args)?;
                rt.vm_stack.truncate(recv_idx);
                rt.vm_stack.push(ret);
            }
            Op::New(argc_u16) => {
                let argc = argc_u16 as usize;
                let callee_idx = rt.vm_stack.len() - 1 - argc;
                let callee = rt.vm_stack[callee_idx];
                let call_args: Vec<JsValue> = rt.vm_stack[callee_idx + 1..].to_vec();
                let ret = rt.construct_value(callee, &call_args)?;
                rt.vm_stack.truncate(callee_idx);
                rt.vm_stack.push(ret);
            }
        }
    }

    Ok(JsValue::UNDEFINED)
}

/// Allocates a [`JsObject`] backed by [`JsFunction::Bytecode`].
pub(crate) fn alloc_bytecode_fn(
    rt: &mut Runtime,
    module: &Rc<BytecodeModule>,
    func_idx: u32,
    env: Option<GcRef>,
    parent_lazy: Option<(u32, u32)>,
) -> GcRef {
    rt.maybe_gc();
    let f = &module.funcs[func_idx as usize];
    let name_str = module.const_strings[f.name_str_idx as usize];
    let len_val = JsValue::from_i32(i32::from(f.arity));
    let name_val = JsValue::from_string(name_str);
    let data = BytecodeFnData {
        module: Rc::clone(module),
        func_idx,
        env,
        parent_lazy,
        name: f.name_sym,
        arity: f.arity,
        is_strict: f.is_strict,
        is_arrow: f.is_arrow,
        is_constructor: f.is_constructor,
    };
    let mut rt = rt.inhibit_gc();
    let mut fn_obj = JsObject::new_ordinary(Some(rt.intrinsics.function_proto));
    fn_obj.kind = ObjectKind::Function(JsFunction::Bytecode(Box::new(data)));
    if f.is_constructor {
        fn_obj.shape = rt.intrinsics.fn_len_name_proto_shape;
        fn_obj.slots = PropSlots::from_inline3(len_val, name_val, JsValue::UNDEFINED);
        let fn_ref = rt.heap.alloc_object(fn_obj);
        let mut proto_obj = JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
        proto_obj.shape = rt.intrinsics.proto_ctor_shape;
        proto_obj.slots = PropSlots::from_inline1(JsValue::from_object(fn_ref));
        let proto_ref = rt.heap.alloc_object(proto_obj);
        rt.heap.get_object_mut(fn_ref).slots[2] = JsValue::from_object(proto_ref);
        fn_ref
    } else {
        fn_obj.shape = rt.intrinsics.fn_len_name_shape;
        fn_obj.slots = PropSlots::from_inline2(len_val, name_val);
        rt.heap.alloc_object(fn_obj)
    }
}

#[inline]
fn fast_get_prop_sym(rt: &mut Runtime, obj: JsValue, sym: SymId) -> JsResult<JsValue> {
    if let Some(r) = obj.as_object_ref() {
        let o = rt.heap.get_object(r);
        match &o.kind {
            ObjectKind::Ordinary => {
                if let Some(prop) = o.lookup_prop(&rt.shapes, sym)
                    && !prop.attrs.is_accessor()
                {
                    let val = o.slots[prop.slot as usize];
                    if !val.is_special_slot() {
                        return Ok(val);
                    }
                }
            }
            ObjectKind::Array(arr) if sym == crate::intern::SYM_LENGTH => {
                return Ok(JsValue::from_i64(arr.len() as i64));
            }
            _ => {}
        }
    } else if let Some(sr) = obj.as_string_ref()
        && sym == crate::intern::SYM_LENGTH
    {
        return Ok(JsValue::from_i32(rt.heap.get_string(sr).utf16_len() as i32));
    }
    rt.get_property_sym(obj, sym)
}

#[inline]
fn fast_set_prop_sym(
    rt: &mut Runtime,
    obj: JsValue,
    sym: SymId,
    val: JsValue,
    strict: bool,
) -> JsResult<()> {
    if let Some(r) = obj.as_object_ref() {
        let o = rt.heap.get_object(r);
        if matches!(o.kind, ObjectKind::Ordinary)
            && !o.is_proto
            && let Some(prop) = o.lookup_prop(&rt.shapes, sym)
            && !prop.attrs.is_accessor()
            && prop.attrs.writable()
        {
            let slot = prop.slot as usize;
            if !o.slots[slot].is_special_slot() {
                rt.heap.get_object_mut(r).slots[slot] = val;
                return Ok(());
            }
        }
    }
    rt.set_property_sym(obj, sym, val, strict)?;
    Ok(())
}

#[inline]
fn fast_get_elem(rt: &mut Runtime, obj: JsValue, key: JsValue) -> JsResult<JsValue> {
    if let (Some(r), Some(idx)) = (obj.as_object_ref(), key.as_int())
        && idx >= 0
        && let ObjectKind::Array(arr) = &rt.heap.get_object(r).kind
        && (idx as usize) < arr.len()
        && let Some(v) = arr.get_val(idx as usize)
    {
        return Ok(v);
    }
    rt.get_property_val(obj, key)
}

fn env_or_global_get(rt: &mut Runtime, cur_env: Option<GcRef>, sym: SymId) -> JsResult<JsValue> {
    let mut cur = cur_env;
    while let Some(er) = cur {
        let env = rt.heap.get_env(er);
        for (idx, &(name, _)) in env.names.iter().enumerate() {
            if name == sym {
                let v = env.slots[idx];
                if v.is_empty() {
                    let s = rt.interner.get(sym).into_owned();
                    rt.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                    return Err(JsThrow);
                }
                return Ok(v);
            }
        }
        cur = env.parent;
    }
    rt.get_global_binding(sym)
}

fn env_or_global_set(
    rt: &mut Runtime,
    cur_env: Option<GcRef>,
    sym: SymId,
    val: JsValue,
    strict: bool,
) -> JsResult<()> {
    let mut cur = cur_env;
    while let Some(er) = cur {
        let env = rt.heap.get_env(er);
        let found = env
            .names
            .iter()
            .enumerate()
            .find(|&(_, &(name, _))| name == sym)
            .map(|(idx, &(_, is_const))| (idx, is_const, env.slots[idx]));
        if let Some((idx, is_const, old)) = found {
            if old.is_empty() {
                let s = rt.interner.get(sym).into_owned();
                rt.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            if is_const {
                let s = rt.interner.get(sym).into_owned();
                rt.throw_type_error(&format!("Assignment to constant variable '{s}'"));
                return Err(JsThrow);
            }
            rt.heap.get_env_mut(er).slots[idx] = val;
            return Ok(());
        }
        cur = env.parent;
    }
    rt.set_global_binding(sym, val, strict)
}

fn env_or_global_typeof(rt: &mut Runtime, cur_env: Option<GcRef>, sym: SymId) -> JsResult<JsValue> {
    let mut cur = cur_env;
    while let Some(er) = cur {
        let env = rt.heap.get_env(er);
        for (idx, &(name, _)) in env.names.iter().enumerate() {
            if name == sym {
                let v = env.slots[idx];
                if v.is_empty() {
                    let s = rt.interner.get(sym).into_owned();
                    rt.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                    return Err(JsThrow);
                }
                let ty = rt.typeof_str(v);
                return Ok(rt.alloc_string(ty));
            }
        }
        cur = env.parent;
    }
    let v = if let Some((lv, _)) = rt.get_global_lex_entry(sym) {
        if lv.is_empty() {
            let s = rt.interner.get(sym).into_owned();
            rt.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
            return Err(JsThrow);
        }
        lv
    } else if rt.has_property_sym(rt.global_obj, sym) {
        rt.get_property_sym(JsValue::from_object(rt.global_obj), sym)?
    } else {
        JsValue::UNDEFINED
    };
    let ty = rt.typeof_str(v);
    Ok(rt.alloc_string(ty))
}

fn record_call_site_feedback(
    rt: &Runtime,
    fb_cell: &std::cell::RefCell<crate::feedback::FunctionFeedback>,
    site_pc: u32,
    callee: JsValue,
) {
    let mut fb = fb_cell.borrow_mut();
    let entry = fb.call_sites.entry(site_pc).or_default();
    if let Some(oref) = callee.as_object_ref()
        && let ObjectKind::Function(JsFunction::Compiled(cf)) = &rt.heap.get_object(oref).kind
    {
        let func_idx = rt
            .scripts
            .get(cf.script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.funcs.iter().position(|f| f.table_slot == cf.table_slot))
            .map_or(u32::MAX, |i| i as u32);
        entry.observe_compiled(cf.script_id, func_idx, cf.table_slot, cf.fast_table_slot);
    } else {
        entry.observe_non_compiled();
    }
}
