//! Selective Tier-0 Bytecode VM for `wasm/js`.
//!
//! Executes cold/1-shot scripts, direct `eval()`, and cold lazily-parsed
//! functions directly inside `shomado_js.wasm` with zero WASM emission or
//! host W^X `OP_MODULE_COMPILE` / `OP_MODULE_INSTANTIATE` overhead, falling
//! back cleanly to the WASM compiler for unsupported constructs or hot loops
//! and promoting hot lazy bytecode functions to WASM on demand.

mod analysis;
mod bytecode;
mod compile;
mod exec;

pub use self::bytecode::{
    BytecodeFn, BytecodeFnData, BytecodeModule, TIER0_CALL_WEIGHT, TIER0_TIERUP_HOTNESS,
};
pub(crate) use self::compile::CompiledBytecode;

use std::rc::Rc;

use crate::ast::Program;
use crate::intern::SYM_PROTOTYPE;
use crate::runtime::{CompiledScript, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

/// Attempts to compile a top-level script into Tier-0 bytecode.
/// Must be called outside (or with paused) compile scratch so the resulting
/// `BytecodeModule` lives on the regular heap.
pub(crate) fn compile_script_tier0(
    rt: &mut Runtime,
    script_id: u32,
    prog: &Program,
) -> Option<CompiledBytecode> {
    compile::try_compile_program(rt, script_id, prog, false, Vec::new())
}

/// Executes a precompiled Tier-0 top-level script (registering a lightweight
/// bytecode-backed `CompiledScript` for lazy functions or module stacks).
pub(crate) fn run_script_tier0(
    rt: &mut Runtime,
    script_id: u32,
    src: &str,
    mut compiled: CompiledBytecode,
    module_specifier: Option<String>,
) -> JsResult<JsValue> {
    let has_lazy = !compiled.lazy_entries.is_empty();
    let register = has_lazy || module_specifier.is_some();
    if register {
        // Even an eager CommonJS wrapper needs its module name after return.
        Rc::get_mut(&mut compiled.module)
            .expect("freshly compiled bytecode")
            .lazy_owner_script_id = Some(script_id);
        rt.register_script(
            script_id,
            CompiledScript {
                mod_id: u32::MAX,
                funcs: Vec::new(),
                const_strings: Vec::new(),
                const_syms: Vec::new(),
                const_shapes: Vec::new(),
                prop_ics: Vec::new(),
                fast_ics: Vec::new(),
                const_bigints: Vec::new(),
                template_sites: Vec::new(),
                env_metas: Vec::new(),
                import_cells: Vec::new(),
                import_names: Vec::new(),
                import_namespaces: Vec::new(),
                import_ns_names: Vec::new(),
                module_meta: None,
                module_entry: module_specifier
                    .as_ref()
                    .and_then(|_| CompiledScript::cjs_entry(src)),
                module_specifier,
                hotness: u32::MAX,
                tier_up_threshold: u32::MAX,
                wasm_bytes: 0,
                lazy_source: has_lazy.then(|| Rc::<str>::from(src)),
                lazy_funcs: compiled.lazy_entries,
                is_delazified: false,
                native_code: None,
                retired_arenas: Vec::new(),
                clif_module: None,
                export_slots: Vec::new(),
                tier2_pending: None,
                feedback: crate::feedback::ScriptFeedback::default(),
            },
        );
        rt.push_active_script(script_id);
    }

    let global_this = JsValue::from_object(rt.global_obj);
    let res = exec::exec_bytecode(rt, &compiled.module, 0, global_this, &[], None);

    if register {
        rt.pop_active_script();
    }
    res
}

/// Attempts to compile a direct `eval(src)` into Tier-0 bytecode.
pub(crate) fn compile_direct_tier0(
    rt: &mut Runtime,
    script_id: u32,
    prog: &Program,
    cur_env: Option<GcRef>,
) -> Option<CompiledBytecode> {
    let mut outer_env_specs: Vec<Vec<(String, u32, bool)>> = Vec::new();
    let mut env_cur = cur_env;
    while let Some(er) = env_cur {
        let env = rt.heap.get_env(er);
        let mut frame = Vec::with_capacity(env.names.len());
        for (slot_idx, &(sym, is_const)) in env.names.iter().enumerate() {
            frame.push((rt.interner.get(sym).into_owned(), slot_idx as u32, is_const));
        }
        outer_env_specs.push(frame);
        env_cur = env.parent;
    }
    outer_env_specs.reverse();

    compile::try_compile_program(rt, script_id, prog, true, outer_env_specs)
}

/// Executes a cached single-entry direct-`eval` Tier-0 [`BytecodeModule`].
#[inline]
pub(crate) fn exec_cached_direct_tier0(
    rt: &mut Runtime,
    module: &Rc<BytecodeModule>,
    cur_env: Option<GcRef>,
    this_val: JsValue,
) -> JsResult<JsValue> {
    exec::exec_bytecode(rt, module, 0, this_val, &[], cur_env)
}

/// Executes a precompiled Tier-0 direct `eval`.
pub(crate) fn run_direct_tier0(
    rt: &mut Runtime,
    script_id: u32,
    src: &str,
    compiled: CompiledBytecode,
    cur_env: Option<GcRef>,
    this_val: JsValue,
) -> JsResult<JsValue> {
    let has_lazy = !compiled.lazy_entries.is_empty();
    if has_lazy {
        rt.register_script(
            script_id,
            CompiledScript {
                mod_id: u32::MAX,
                funcs: Vec::new(),
                const_strings: Vec::new(),
                const_syms: Vec::new(),
                const_shapes: Vec::new(),
                prop_ics: Vec::new(),
                fast_ics: Vec::new(),
                const_bigints: Vec::new(),
                template_sites: Vec::new(),
                env_metas: Vec::new(),
                import_cells: Vec::new(),
                import_names: Vec::new(),
                import_namespaces: Vec::new(),
                import_ns_names: Vec::new(),
                module_meta: None,
                module_specifier: None,
                module_entry: None,
                hotness: u32::MAX,
                tier_up_threshold: u32::MAX,
                wasm_bytes: 0,
                lazy_source: Some(Rc::<str>::from(src)),
                lazy_funcs: compiled.lazy_entries,
                is_delazified: false,
                native_code: None,
                retired_arenas: Vec::new(),
                clif_module: None,
                export_slots: Vec::new(),
                tier2_pending: None,
                feedback: crate::feedback::ScriptFeedback::default(),
            },
        );
        rt.push_active_script(script_id);
    }

    let res = exec::exec_bytecode(rt, &compiled.module, 0, this_val, &[], cur_env);
    if has_lazy {
        rt.pop_active_script();
    }
    res
}

/// Attempts to delazify a pre-parsed lazy function into a Tier-0 [`BytecodeModule`].
/// Returns `None` if the function uses unsupported features or looks hot (caller
/// falls back to full WASM `delazify_function`).
pub(crate) fn try_compile_lazy_entry(
    rt: &mut Runtime,
    parent_script_id: u32,
    lazy_idx: u32,
) -> Option<JsResult<Rc<BytecodeModule>>> {
    let (src, entry, base_lazy_idx) = {
        let parent = rt
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())?;
        let src = parent.lazy_source.clone()?;
        let entry = parent.lazy_funcs.get(lazy_idx as usize)?.clone();
        // Skip Tier-0 for module-import closures, named function expressions, or
        // static class members so WASM handles them with full fidelity.
        if !entry.module_imports.is_empty()
            || !entry.module_ns_imports.is_empty()
            || entry.self_expr_name.is_some()
            || entry.in_static_class_member
            || entry.ctx.in_method
            || entry.ctx.in_derived_ctor
            || entry.ctx.is_generator
            || entry.ctx.is_async
            || (entry.body_end.saturating_sub(entry.body_start) as usize) >= 4096
        {
            return None;
        }
        let base_lazy_idx = u32::try_from(parent.lazy_funcs.len()).ok()?;
        (src, entry, base_lazy_idx)
    };

    let compiled_opt = {
        match crate::parser::parse_lazy_func_slice(
            &src,
            entry.params_start,
            entry.body_start,
            entry.body_end,
            &entry.ctx,
            crate::parser::LazyParseConfig::DISABLED,
        ) {
            Ok(func) => compile::try_compile_lazy_func(
                rt,
                parent_script_id,
                base_lazy_idx,
                &func,
                entry.outer_envs.clone(),
                entry.ctx.parent_strict,
            )
            .map(Ok),
            Err(err) => Some(Err(err)),
        }
    };

    match compiled_opt {
        None => None,
        Some(Err(err)) => {
            rt.throw_compile_error(&err);
            Some(Err(JsThrow))
        }
        Some(Ok(compiled)) => {
            if let Some(parent) = rt
                .scripts
                .get_mut(parent_script_id as usize)
                .and_then(|s| s.as_mut())
            {
                if parent.lazy_funcs.len() != base_lazy_idx as usize {
                    return None;
                }
                parent.lazy_funcs.extend(compiled.lazy_entries);
                if let Some(slot) = parent.lazy_funcs.get_mut(lazy_idx as usize) {
                    slot.bytecode = Some(Rc::clone(&compiled.module));
                }
            }
            Some(Ok(compiled.module))
        }
    }
}

/// Executes a [`BytecodeFnData`] call from `Runtime::call_value`.
pub(crate) fn call_bytecode_fn(
    rt: &mut Runtime,
    bf: &BytecodeFnData,
    this_arg: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let effective_this = if !bf.is_strict && !bf.is_arrow && !this_arg.is_object() {
        rt.bind_sloppy_this(this_arg)
    } else {
        this_arg
    };
    let pushed_nt = !bf.is_arrow;
    if pushed_nt {
        rt.new_target_stack.push(JsValue::UNDEFINED);
    }
    let res = exec_function(rt, bf, effective_this, args);
    if pushed_nt {
        rt.new_target_stack.pop();
    }
    res
}

fn exec_function(
    rt: &mut Runtime,
    bf: &BytecodeFnData,
    receiver: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let owner = bf
        .parent_lazy
        .map(|p| p.0)
        .or(bf.module.lazy_owner_script_id);
    let enter = owner.filter(|id| rt.active_scripts.last() != Some(id));
    if let Some(id) = enter {
        rt.push_active_script(id);
    }
    let result = exec::exec_bytecode(rt, &bf.module, bf.func_idx, receiver, args, bf.env);
    if enter.is_some() {
        rt.pop_active_script();
    }
    result
}

/// Executes a [`BytecodeFnData`] `new` construction from `Runtime::construct_value_with_new_target`.
pub(crate) fn construct_bytecode_fn(
    rt: &mut Runtime,
    bf: &BytecodeFnData,
    new_target: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !bf.is_constructor {
        rt.throw_type_error("Function is not a constructor");
        return Err(JsThrow);
    }
    let saved_sp = rt.shadow.sp();
    for &a in args {
        if rt.root_push(a).is_err() {
            rt.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
    }
    let proto_val = match rt.get_property_sym(new_target, SYM_PROTOTYPE) {
        Ok(v) => v,
        Err(JsThrow) => {
            rt.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
    };
    let proto_ref = proto_val
        .as_object_ref()
        .unwrap_or(rt.intrinsics.object_proto);
    let instance = JsValue::from_object(rt.alloc_object_with_proto(Some(proto_ref)));
    let Ok(inst_slot) = rt.root_push(instance) else {
        rt.shadow.pop_to(saved_sp);
        return Err(JsThrow);
    };
    rt.new_target_stack.push(new_target);
    let ret = exec_function(rt, bf, instance, args);
    rt.new_target_stack.pop();
    let final_this = rt.shadow.get(inst_slot);
    rt.shadow.pop_to(saved_sp);
    match ret {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Ok(final_this),
        Err(JsThrow) => Err(JsThrow),
    }
}

#[cfg(test)]
mod tests {
    use crate::parser::{LazyParseConfig, parse_eval_program_with_lazy, parse_program_with_lazy};
    use crate::runtime::Runtime;
    use crate::value::JsValue;

    use super::{compile_direct_tier0, compile_script_tier0, run_direct_tier0, run_script_tier0};

    fn eval_tier0(rt: &mut Runtime, src: &str) -> JsValue {
        let prog = parse_program_with_lazy(src, false, LazyParseConfig::DEFAULT)
            .unwrap_or_else(|e| panic!("parse failed: {e}"));
        let bc = compile_script_tier0(rt, 0, &prog).expect("expected Tier-0 bytecode compilation");
        run_script_tier0(rt, 0, src, bc, None).expect("Tier-0 execution failed")
    }

    #[test]
    fn tier0_evaluates_expressions_closures_objects_and_tdz_under_gc() {
        let mut rt = Runtime::new();
        assert_eq!(eval_tier0(&mut rt, "1 + 2 * 3").as_int(), Some(7));
        assert_eq!(
            eval_tier0(
                &mut rt,
                "(() => { const base = 10; const o = { a: base + 1, b: 2 }; \
                 function add(x) { return o.a + o.b + x; } \
                 o.a = 20; return add(5); })()"
            )
            .as_int(),
            Some(27)
        );
        // Top-level global `const` TDZ check (`typeof` throws ReferenceError).
        let prog = parse_program_with_lazy(
            "typeof late; const late = 1;",
            false,
            LazyParseConfig::DEFAULT,
        )
        .expect("parse");
        let bc = compile_script_tier0(&mut rt, 1, &prog).expect("tier0");
        assert!(run_script_tier0(&mut rt, 1, "typeof late; const late = 1;", bc, None).is_err());

        // Direct eval reading an outer closure `JsEnv` variable.
        let mut env = crate::gc::JsEnv::new(None, vec![JsValue::from_i32(41)]);
        let sym_x = rt.interner.intern("x");
        env.names.push((sym_x, false));
        let env_ref = rt.heap.alloc_env(env);
        let eprog = parse_eval_program_with_lazy("x + 1", false, false, LazyParseConfig::DEFAULT)
            .expect("parse eval");
        let ebc = compile_direct_tier0(&mut rt, 2, &eprog, Some(env_ref)).expect("tier0 eval");
        let v = run_direct_tier0(&mut rt, 2, "x + 1", ebc, Some(env_ref), JsValue::UNDEFINED)
            .expect("eval ok");
        assert_eq!(v.as_int(), Some(42));

        // Computed member call preserves `this` binding (`[][Symbol.iterator]()`)
        // and evaluates callee lookup before arguments per ECMA-262 13.3.6.1.
        assert_eq!(
            eval_tier0(
                &mut rt,
                "(() => { \
                   const it = [10, 20][Symbol.iterator](); \
                   const first = it.next().value; \
                   const o = { v: 100, f: function(x) { return this.v + x; } }; \
                   const second = o.f((o.f = () => -1, 5)); \
                   const k = 'g'; \
                   o.g = function(y) { return this.v + y; }; \
                   const third = o[k]((o.g = () => -2, 7)); \
                   return first + second + third; \
                 })()"
            )
            .as_int(),
            Some(222)
        );
    }

    #[test]
    fn tier0_bails_out_cleanly_for_loops_and_unsupported_syntax() {
        let mut rt = Runtime::new();
        let loop_prog = parse_program_with_lazy(
            "let s = 0; for (let i = 0; i < 1000; i++) s += i; s;",
            false,
            LazyParseConfig::DEFAULT,
        )
        .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &loop_prog).is_none());

        let gen_prog = parse_program_with_lazy(
            "function* g() { yield 1; }",
            false,
            LazyParseConfig::DISABLED,
        )
        .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &gen_prog).is_none());

        let rec_prog = parse_program_with_lazy(
            "(() => { function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } return fib(10); })()",
            false,
            LazyParseConfig::DISABLED,
        )
        .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &rec_prog).is_none());

        // Block-scoped `let`/`const` captured by a closure in script entry bails to WASM.
        let cap_block = parse_program_with_lazy(
            "if (true) { const el = { n: 1 }; globalThis.f = () => el.n; } f();",
            false,
            LazyParseConfig::DEFAULT,
        )
        .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &cap_block).is_none());

        // Direct-eval top-level `let` captured by a closure bails to WASM.
        let cap_eval = parse_eval_program_with_lazy(
            "let k = 3; [1].map(x => x + k)",
            false,
            false,
            LazyParseConfig::DEFAULT,
        )
        .expect("parse eval");
        assert!(compile_direct_tier0(&mut rt, 0, &cap_eval, None).is_none());

        // Lazy child with direct `eval` inside a function bails the parent out of Tier-0.
        let lazy_eval_src = "(function () { var secret = 1; function peek() { let a=1,b=2,c=3,d=4; return eval('secret'); } return peek(); })()";
        let lazy_eval_prog =
            parse_program_with_lazy(lazy_eval_src, false, LazyParseConfig::FORCE_ALL)
                .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &lazy_eval_prog).is_none());

        // Lazy arrow using `arguments` inside a function bails out of Tier-0.
        let lazy_args_src = "(function () { const g = () => { let a=1,b=2,c=3,d=4; return arguments[0]; }; return g(); })(9)";
        let lazy_args_prog =
            parse_program_with_lazy(lazy_args_src, false, LazyParseConfig::FORCE_ALL)
                .expect("parse");
        assert!(compile_script_tier0(&mut rt, 0, &lazy_args_prog).is_none());
    }

    #[test]
    fn tier0_template_single_expr_named_eval_small_loops_and_lazy_promotion_metadata() {
        let mut rt = Runtime::new();

        // Single-interpolation template literal converts non-strings to string.
        assert_eq!(
            eval_tier0(&mut rt, "typeof `${5}` === 'string'").as_bool(),
            Some(true)
        );
        assert_eq!(
            eval_tier0(&mut rt, "(`${1}` + 1) === '11'").as_bool(),
            Some(true)
        );

        // ES6 NamedEvaluation for var decls, assignments, and object literals.
        assert_eq!(
            eval_tier0(
                &mut rt,
                "(() => { \
                   const add = (a, b) => a + b; \
                   let fn2; fn2 = function() {}; \
                   let fn3 = null; fn3 ??= () => 1; \
                   const obj = { m: function() {}, a: () => 2 }; \
                   return add.name + ':' + fn2.name + ':' + fn3.name + ':' + obj.m.name + ':' + obj.a.name; \
                 })()"
            )
            .as_string_ref()
            .map(|r| rt.heap.get_string(r).to_rust_string_lossy()),
            Some("add:fn2:fn3:m:a".to_owned())
        );

        // Eager Tier-0 closures record `parent_lazy` entries so hot closures can promote to WASM.
        let fib_src = "const fib = (n) => (n < 2 ? n : fib(n - 1) + fib(n - 2)); fib(6);";
        let fib_prog =
            parse_program_with_lazy(fib_src, false, LazyParseConfig::DEFAULT).expect("parse");
        let fib_bc = compile_script_tier0(&mut rt, 10, &fib_prog).expect("tier0");
        assert!(
            !fib_bc.lazy_entries.is_empty(),
            "expected MakeClosure function to register a LazyFuncEntry for hot tier-up"
        );
        assert!(fib_bc.module.funcs[1].parent_lazy.is_some());
        assert_eq!(
            run_script_tier0(&mut rt, 10, fib_src, fib_bc, None)
                .unwrap()
                .as_int(),
            Some(8)
        );

        // Lazy functions with variable-bound loops (`i < n`) bail out of Tier-0 to WASM/OSR,
        // while provably small loops (`r < 4` or unmutated const array `.length`) stay in Tier-0.
        let var_loop_src =
            "function main(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }";
        let var_prog =
            parse_program_with_lazy(var_loop_src, false, LazyParseConfig::DISABLED).expect("parse");
        let crate::ast::Stmt::FuncDecl(var_fn) = &var_prog.body[0] else {
            panic!("expected FuncDecl");
        };
        assert!(
            super::compile::try_compile_lazy_func(&mut rt, 11, 0, var_fn, Vec::new(), false)
                .is_none(),
            "variable-bound loop must bypass Tier-0 so WASM/OSR compiles it on call 1"
        );

        let small_loop_src = "function small(x) { const items = [1, 2, 3, x]; let s = 0; for (let i = 0; i < items.length; i++) s += items[i]; for (let r = 0; r < 4; r++) s += r; return s; }";
        let small_prog = parse_program_with_lazy(small_loop_src, false, LazyParseConfig::DISABLED)
            .expect("parse");
        let crate::ast::Stmt::FuncDecl(small_fn) = &small_prog.body[0] else {
            panic!("expected FuncDecl");
        };
        assert!(
            super::compile::try_compile_lazy_func(&mut rt, 12, 0, small_fn, Vec::new(), false)
                .is_some(),
            "provably small loops should remain eligible for Tier-0 bytecode"
        );

        // Global var/function declarations in Tier-0 match WASM configurability (`delete` succeeds).
        assert_eq!(
            eval_tier0(
                &mut rt,
                "var tier0_cfg_var = 1; function tier0_cfg_fn() { return 2; } \
                 Object.getOwnPropertyDescriptor(globalThis, 'tier0_cfg_var').configurable && \
                 Object.getOwnPropertyDescriptor(globalThis, 'tier0_cfg_fn').configurable"
            )
            .as_bool(),
            Some(true)
        );

        // Lazy function `.length` stops at the first default parameter per ECMA-262 15.2.4.
        let def_src = "function withDefaults(a, b = 1, c) { let x = 1; let y = 2; let z = 3; return a + b + x + y + z; } withDefaults.length;";
        let def_prog =
            parse_program_with_lazy(def_src, false, LazyParseConfig::FORCE_ALL).expect("parse");
        let def_bc = compile_script_tier0(&mut rt, 13, &def_prog).expect("tier0");
        assert_eq!(
            run_script_tier0(
                &mut rt,
                13,
                def_src,
                def_bc,
                Some("/tmp/lib/big.cjs".to_owned()),
            )
            .unwrap()
            .as_int(),
            Some(1)
        );
        assert_eq!(
            rt.scripts[13]
                .as_ref()
                .and_then(|s| s.module_specifier.as_deref()),
            Some("/tmp/lib/big.cjs")
        );
    }

    #[test]
    fn direct_eval_cache_respects_strictness_env_layout_and_gc_stress() {
        let mut rt = Runtime::new();
        rt.eval_compiler = Some(crate::abi::runtime_eval_hook);
        rt.direct_eval_compiler = Some(crate::abi::runtime_direct_eval_hook);
        rt.heap.gc_stress = true;
        let out = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function envA(x) { let pad = 100; return eval('x + 1'); }
            function envB(y, x) { return eval('x + 1'); }
            function sloppyEval() { return eval('typeof this'); }
            function strictEval() { 'use strict'; return eval('typeof this'); }
            let sum = 0;
            for (let r = 0; r < 3; r++) {
                for (let i = 0; i < 20; i++) {
                    sum += eval(i + ' + 1');
                }
            }
            const a1 = envA(10), a2 = envA(20);
            const b1 = envB(999, 30), b2 = envB(888, 40);
            const s1 = sloppyEval(), s2 = strictEval();
            sum + '|' + a1 + ',' + a2 + '|' + b1 + ',' + b2 + '|' + s1 + ',' + s2;
            "#,
            false,
        )
        .unwrap_or_else(|_| {
            let exc = rt.format_display(rt.pending_exception);
            panic!("eval cache test threw: {exc}");
        });
        assert_eq!(rt.format_display(out), "630|11,21|31,41|object,undefined");
    }
}
