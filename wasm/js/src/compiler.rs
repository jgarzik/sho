//! Direct JS-to-WASM compiler.
//!
//! Compiles parsed ES6+ ASTs directly into validated WebAssembly modules
//! targeting `shoken`'s x86-64-v3 backend, with:
//! - Compile-time lexical scope and closure capture resolution.
//! - Direct inline WASM fast paths over 8-byte NaN-boxed `ShadowStack` slots for
//!   50-bit integer and `f64` arithmetic, comparisons, bitwise ops, literal stores,
//!   slot copies, and truthiness.
//! - Structured `try` / `catch` / `finally` / `return` / `break` / `continue`
//!   unwinding that preserves GC rooting and shadow-stack invariants on every path.
//! - Dynamic module compilation, linking, and automatic unloading over
//!   `sho.ring_enter`.

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::abi::{
    BINOP_ADD, BINOP_BIT_AND, BINOP_BIT_OR, BINOP_BIT_XOR, BINOP_DIV, BINOP_EQ, BINOP_GE, BINOP_GT,
    BINOP_IN, BINOP_INSTANCEOF, BINOP_LE, BINOP_LT, BINOP_MOD, BINOP_MUL, BINOP_NEQ, BINOP_POW,
    BINOP_SHL, BINOP_SHR, BINOP_STRICT_EQ, BINOP_STRICT_NEQ, BINOP_SUB, BINOP_USHR, UNOP_BIT_NOT,
    UNOP_NEG, UNOP_NOT, UNOP_POS, UNOP_TYPEOF, UNOP_VOID,
};
use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, ClassElem, ClassElemKind, ClassNode,
    ExportDefaultKind, Expr, ForEachLeft, ForInit, FuncNode, LogicOp, MemberProp, ObjProp, Pattern,
    Program, PropKey, Stmt, SwitchCase, UnaryOp, UpdateOp, VarDeclarator, VarKind,
};
use crate::gc::{PropertyAttrs, ShapeTable, SuspendKind};
use crate::host::{host_module_compile, host_module_instantiate, host_module_unload};
use crate::js_string::JsString;
use crate::parser::{parse_eval_program, parse_program};
use crate::runtime::{CompiledFuncMeta, CompiledScript, Runtime, TemplateSiteEntry};
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, SymId, TAG_EMPTY, TAG_INTERNAL_I32, TAG_UNDEFINED,
    V_BOOL_FALSE, V_BOOL_TRUE, V_EMPTY, V_INT_BIAS, V_INT_LO, V_NULL, V_TAG_BASE, V_UNDEFINED,
};
use crate::wasm_emit::{FuncBody, FuncSig, WasmModuleBuilder, WasmType};

/// Fixed parameter indices of every compiled JS-to-WASM function:
/// `(rt_ptr, ret_slot, this_slot, args_base, argc, env_ref) -> i32`.
const P_RT: u32 = 0;
const P_RET: u32 = 1;
const P_THIS: u32 = 2;
const P_ARGS: u32 = 3;
const P_ARGC: u32 = 4;
const P_ENV: u32 = 5;
const JS_PARAM_COUNT: u32 = 6;

const ABRUPT_NORMAL: i32 = 0;
const ABRUPT_THROW: i32 = 1;
const ABRUPT_RETURN: i32 = 2;

/// Metadata for one compiled function before table-slot assignment.
#[derive(Clone, Debug)]
pub struct PendingFuncMeta {
    pub arity: u32,
    pub is_arrow: bool,
    pub is_constructor: bool,
    pub is_strict: bool,
    pub is_generator: bool,
    pub is_async: bool,
    pub name: String,
}

/// Self-contained compiled WebAssembly module produced from a JS [`Program`].
pub struct CompiledProgram {
    pub wasm: Vec<u8>,
    pub funcs: Vec<PendingFuncMeta>,
    pub const_strings: Vec<JsString>,
    pub const_bigints: Vec<crate::bigint::JsBigInt>,
    pub template_sites: Vec<(Vec<Option<JsString>>, Vec<JsString>)>,
    pub env_metas: Vec<Vec<(String, bool)>>,
}

fn reserve_script_id(rt: &mut Runtime) -> u32 {
    if let Some(pos) = rt.scripts.iter().position(Option::is_none) {
        pos as u32
    } else {
        let id = rt.scripts.len() as u32;
        rt.scripts.push(None);
        id
    }
}

#[derive(Default)]
struct ScriptModuleContext {
    import_cells: Vec<(GcRef, u32)>,
    import_names: Vec<String>,
    import_namespaces: Vec<GcRef>,
    import_ns_names: Vec<String>,
    module_meta: Option<GcRef>,
    module_specifier: Option<String>,
}

fn instantiate_and_run_compiled(
    rt: &mut Runtime,
    script_id: u32,
    compiled: CompiledProgram,
    this_val: JsValue,
    env: Option<GcRef>,
    mod_ctx: ScriptModuleContext,
) -> JsResult<JsValue> {
    let mod_id = match host_module_compile(&compiled.wasm) {
        Ok(id) => id,
        Err(rc) => {
            rt.throw_range_error(&format!(
                "Failed to compile generated WebAssembly module (status {rc})"
            ));
            return Err(JsThrow);
        }
    };

    let mut table_slots = vec![0u32; compiled.funcs.len()];
    if let Err(rc) = host_module_instantiate(mod_id, &mut table_slots) {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error(&format!(
            "Failed to instantiate generated WebAssembly module (status {rc})"
        ));
        return Err(JsThrow);
    }

    let funcs: Vec<CompiledFuncMeta> = compiled
        .funcs
        .into_iter()
        .zip(table_slots.iter().copied())
        .map(|(m, table_slot)| CompiledFuncMeta {
            table_slot,
            arity: m.arity,
            is_arrow: m.is_arrow,
            is_constructor: m.is_constructor,
            is_strict: m.is_strict,
            is_generator: m.is_generator,
            is_async: m.is_async,
            name: m.name,
        })
        .collect();
    let const_strings: Vec<GcRef> = compiled
        .const_strings
        .into_iter()
        .map(|s| rt.heap.alloc_string(s))
        .collect();
    let const_bigints: Vec<GcRef> = compiled
        .const_bigints
        .into_iter()
        .map(|b| rt.heap.alloc_bigint(b))
        .collect();
    let template_sites: Vec<TemplateSiteEntry> = compiled
        .template_sites
        .into_iter()
        .map(|(cooked, raw)| {
            let c = cooked
                .into_iter()
                .map(|o| o.map(|s| rt.heap.alloc_string(s)))
                .collect();
            let r = raw.into_iter().map(|s| rt.heap.alloc_string(s)).collect();
            (c, r, None)
        })
        .collect();
    let env_metas: Vec<Vec<(SymId, bool)>> = compiled
        .env_metas
        .into_iter()
        .map(|entries| {
            entries
                .into_iter()
                .map(|(name, is_const)| (rt.interner.intern(&name), is_const))
                .collect()
        })
        .collect();
    let single_func_only = funcs.len() == 1;
    let entry_slot = funcs[0].table_slot;
    rt.scripts[script_id as usize] = Some(CompiledScript {
        mod_id,
        funcs,
        const_strings,
        const_bigints,
        template_sites,
        env_metas,
        import_cells: mod_ctx.import_cells,
        import_names: mod_ctx.import_names,
        import_namespaces: mod_ctx.import_namespaces,
        import_ns_names: mod_ctx.import_ns_names,
        module_meta: mod_ctx.module_meta,
        module_specifier: mod_ctx.module_specifier,
    });

    let res = rt.invoke_compiled(script_id, entry_slot, this_val, &[], env);

    // If the script defined zero nested functions/closures, its entry function
    // can never escape; unload immediately to recycle table slots & quotas.
    if single_func_only {
        let _ = host_module_unload(mod_id);
        rt.scripts[script_id as usize] = None;
    }

    res
}

/// Parses, compiles to WebAssembly, loads dynamically via `sho.ring_enter`,
/// executes natively on `shoken`'s x86-64-v3 backend, and returns the completion value.
pub fn eval_script_source(rt: &mut Runtime, src: &str, force_strict: bool) -> JsResult<JsValue> {
    let prog = match parse_program(src, force_strict) {
        Ok(p) => p,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    let script_id = reserve_script_id(rt);
    let compiled = match compile_program_to_wasm(rt, script_id, &prog) {
        Ok(c) => c,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    let global_this = JsValue::from_object(rt.global_obj);
    instantiate_and_run_compiled(
        rt,
        script_id,
        compiled,
        global_this,
        None,
        ScriptModuleContext::default(),
    )
}

/// Evaluates a direct `eval(src)` call in the caller's lexical environment,
/// strictness, and `this` binding (ECMA-262 19.2.1.1 PerformEval direct=true).
pub fn eval_direct_source(
    rt: &mut Runtime,
    src: &str,
    cur_env: Option<GcRef>,
    caller_strict: bool,
    this_val: JsValue,
) -> JsResult<JsValue> {
    let allow_new_target = !rt.new_target_stack.is_empty();
    let prog = match parse_eval_program(src, caller_strict, allow_new_target) {
        Ok(p) => p,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    // Reconstruct outer closure environment metadata from `cur_env` chain.
    let mut outer_envs: Vec<Vec<EnvVarInfo>> = Vec::new();
    let mut cur = cur_env;
    let mut root_env: Option<GcRef> = None;
    while let Some(er) = cur {
        root_env = Some(er);
        let env = rt.heap.get_env(er);
        let mut infos = Vec::with_capacity(env.names.len());
        for (slot_idx, &(sym, is_const)) in env.names.iter().enumerate() {
            infos.push(EnvVarInfo {
                name: rt.interner.get(sym).into_owned(),
                slot: slot_idx as u32,
                is_const,
            });
        }
        outer_envs.push(infos);
        cur = env.parent;
    }
    outer_envs.reverse();

    // If direct `eval` runs inside an ES module, inherit its live imports,
    // namespace imports, `import.meta`, and lexical specifier for `import()`.
    let mod_ctx = root_env
        .and_then(|re| {
            rt.module_records
                .values()
                .find(|rec| rec.env == Some(re))
                .map(|rec| (rec.specifier.clone(), rec.script_id, rec.meta_obj))
        })
        .map(|(specifier, mod_sid, meta_obj)| {
            let (import_cells, import_names, import_namespaces, import_ns_names) = mod_sid
                .and_then(|sid| rt.scripts.get(sid as usize).and_then(|s| s.as_ref()))
                .map(|s| {
                    (
                        s.import_cells.clone(),
                        s.import_names.clone(),
                        s.import_namespaces.clone(),
                        s.import_ns_names.clone(),
                    )
                })
                .unwrap_or_default();
            ScriptModuleContext {
                import_cells,
                import_names,
                import_namespaces,
                import_ns_names,
                module_meta: meta_obj,
                module_specifier: Some(specifier),
            }
        })
        .unwrap_or_default();

    let script_id = reserve_script_id(rt);
    let compiled = {
        let mut mc = ModuleCompiler::new(rt, script_id);
        mc.module_imports = mod_ctx.import_names.clone();
        mc.module_ns_imports = mod_ctx.import_ns_names.clone();
        match mc.compile_direct_eval(&prog, &outer_envs) {
            Ok(()) => mc.finish(),
            Err(msg) => {
                let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
                rt.throw_syntax_error(clean);
                return Err(JsThrow);
            }
        }
    };

    instantiate_and_run_compiled(rt, script_id, compiled, this_val, cur_env, mod_ctx)
}

/// Compiles and instantiates an ES module into two table slots `(init_funcs_slot, entry_slot)`.
pub fn compile_and_instantiate_module(
    rt: &mut Runtime,
    specifier: &str,
    prog: &Program,
    locals: &[crate::modules::ModuleLocalBinding],
    live_imports: &[crate::modules::ModuleImportBinding],
    ns_imports: &[crate::modules::ModuleNsImport],
    meta_obj: Option<GcRef>,
) -> JsResult<(u32, u32, u32)> {
    let script_id = reserve_script_id(rt);
    let import_names: Vec<String> = live_imports.iter().map(|i| i.local_name.clone()).collect();
    let ns_names: Vec<String> = ns_imports.iter().map(|i| i.local_name.clone()).collect();
    let outer_envs = vec![
        locals
            .iter()
            .map(|lb| EnvVarInfo {
                name: lb.name.clone(),
                slot: lb.slot,
                is_const: lb.is_const,
            })
            .collect::<Vec<_>>(),
    ];

    let compiled = {
        let mut mc = ModuleCompiler::new(rt, script_id);
        mc.module_imports = import_names;
        mc.module_ns_imports = ns_names;
        match mc.compile_module(prog, &outer_envs) {
            Ok(()) => mc.finish(),
            Err(msg) => {
                let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
                rt.throw_syntax_error(clean);
                return Err(JsThrow);
            }
        }
    };

    let mod_id = match host_module_compile(&compiled.wasm) {
        Ok(id) => id,
        Err(rc) => {
            rt.throw_range_error(&format!(
                "Failed to compile generated WebAssembly module (status {rc})"
            ));
            return Err(JsThrow);
        }
    };
    let mut table_slots = vec![0u32; compiled.funcs.len()];
    if let Err(rc) = host_module_instantiate(mod_id, &mut table_slots) {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error(&format!(
            "Failed to instantiate generated WebAssembly module (status {rc})"
        ));
        return Err(JsThrow);
    }

    let funcs: Vec<CompiledFuncMeta> = compiled
        .funcs
        .into_iter()
        .zip(table_slots.iter().copied())
        .map(|(m, table_slot)| CompiledFuncMeta {
            table_slot,
            arity: m.arity,
            is_arrow: m.is_arrow,
            is_constructor: m.is_constructor,
            is_strict: m.is_strict,
            is_generator: m.is_generator,
            is_async: m.is_async,
            name: m.name,
        })
        .collect();
    let const_strings: Vec<GcRef> = compiled
        .const_strings
        .into_iter()
        .map(|s| rt.heap.alloc_string(s))
        .collect();
    let const_bigints: Vec<GcRef> = compiled
        .const_bigints
        .into_iter()
        .map(|b| rt.heap.alloc_bigint(b))
        .collect();
    let template_sites: Vec<TemplateSiteEntry> = compiled
        .template_sites
        .into_iter()
        .map(|(cooked, raw)| {
            let c = cooked
                .into_iter()
                .map(|o| o.map(|s| rt.heap.alloc_string(s)))
                .collect();
            let r = raw.into_iter().map(|s| rt.heap.alloc_string(s)).collect();
            (c, r, None)
        })
        .collect();
    let env_metas: Vec<Vec<(SymId, bool)>> = compiled
        .env_metas
        .into_iter()
        .map(|entries| {
            entries
                .into_iter()
                .map(|(name, is_const)| (rt.interner.intern(&name), is_const))
                .collect()
        })
        .collect();
    let init_slot = funcs[0].table_slot;
    let entry_slot = funcs[1].table_slot;
    rt.scripts[script_id as usize] = Some(CompiledScript {
        mod_id,
        funcs,
        const_strings,
        const_bigints,
        template_sites,
        env_metas,
        import_cells: live_imports
            .iter()
            .map(|i| (i.target_env, i.target_slot))
            .collect(),
        import_names: live_imports.iter().map(|i| i.local_name.clone()).collect(),
        import_namespaces: ns_imports.iter().map(|i| i.ns_obj).collect(),
        import_ns_names: ns_imports.iter().map(|i| i.local_name.clone()).collect(),
        module_meta: meta_obj,
        module_specifier: Some(specifier.to_owned()),
    });
    Ok((script_id, init_slot, entry_slot))
}

/// Compiles a parsed [`Program`] directly into a validated WebAssembly binary
/// module without invoking host loader opcodes (testable on host & wasm32).
pub fn compile_program_to_wasm(
    rt: &mut Runtime,
    script_id: u32,
    prog: &Program,
) -> Result<CompiledProgram, String> {
    let mut mc = ModuleCompiler::new(rt, script_id);
    mc.compile_script(prog)?;
    Ok(mc.finish())
}

// ---------------------------------------------------------------------------
// Module-level compiler state
// ---------------------------------------------------------------------------

struct ModuleCompiler<'a> {
    rt: &'a mut Runtime,
    script_id: u32,
    wasm: WasmModuleBuilder,
    js_fn_type: u32,
    funcs: Vec<PendingFuncMeta>,
    const_strings: Vec<JsString>,
    const_strings_map: crate::fxhash::FxHashMap<JsString, u32>,
    const_bigints: Vec<crate::bigint::JsBigInt>,
    const_bigints_map: crate::fxhash::FxHashMap<crate::bigint::JsBigInt, u32>,
    template_sites: Vec<(Vec<Option<JsString>>, Vec<JsString>)>,
    env_metas: Vec<Vec<(String, bool)>>,
    module_imports: Vec<String>,
    module_ns_imports: Vec<String>,
}

impl<'a> ModuleCompiler<'a> {
    fn new(rt: &'a mut Runtime, script_id: u32) -> Self {
        let mut wasm = WasmModuleBuilder::new();
        let js_fn_type = wasm.intern_type(FuncSig {
            params: vec![WasmType::I32; JS_PARAM_COUNT as usize],
            results: vec![WasmType::I32],
        });
        Self {
            rt,
            script_id,
            wasm,
            js_fn_type,
            funcs: Vec::new(),
            const_strings: Vec::new(),
            const_strings_map: Default::default(),
            const_bigints: Vec::new(),
            const_bigints_map: Default::default(),
            template_sites: Vec::new(),
            env_metas: Vec::new(),
            module_imports: Vec::new(),
            module_ns_imports: Vec::new(),
        }
    }

    fn finish(self) -> CompiledProgram {
        CompiledProgram {
            wasm: self.wasm.finish(),
            funcs: self.funcs,
            const_strings: self.const_strings,
            const_bigints: self.const_bigints,
            template_sites: self.template_sites,
            env_metas: self.env_metas,
        }
    }

    fn import_fn(&mut self, name: &str, n_i32_params: usize, has_i32_result: bool) -> u32 {
        self.wasm.import_func(
            name,
            FuncSig {
                params: vec![WasmType::I32; n_i32_params],
                results: if has_i32_result {
                    vec![WasmType::I32]
                } else {
                    Vec::new()
                },
            },
        )
    }

    fn intern_sym(&mut self, name: &str) -> u32 {
        self.rt.interner.intern(name).0
    }

    fn intern_str_const(&mut self, s: &str) -> u32 {
        self.intern_js_str_const(&JsString::from_str_slice(s))
    }

    fn intern_js_str_const(&mut self, s: &JsString) -> u32 {
        if let Some(&idx) = self.const_strings_map.get(s) {
            return idx;
        }
        let idx = self.const_strings.len() as u32;
        self.const_strings.push(s.clone());
        self.const_strings_map.insert(s.clone(), idx);
        idx
    }

    fn intern_bigint_const(&mut self, b: crate::bigint::JsBigInt) -> u32 {
        if let Some(&idx) = self.const_bigints_map.get(&b) {
            return idx;
        }
        let idx = self.const_bigints.len() as u32;
        self.const_bigints.push(b.clone());
        self.const_bigints_map.insert(b, idx);
        idx
    }

    fn intern_template_site(&mut self, cooked: Vec<Option<JsString>>, raw: Vec<JsString>) -> u32 {
        let idx = self.template_sites.len() as u32;
        self.template_sites.push((cooked, raw));
        idx
    }

    fn intern_env_meta(&mut self, entries: Vec<(String, bool)>) -> u32 {
        let idx = self.env_metas.len() as u32;
        self.env_metas.push(entries);
        idx
    }

    fn compile_script(&mut self, prog: &Program) -> Result<(), String> {
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: prog.strict,
            is_generator: false,
            is_async: false,
            name: String::new(),
        });
        let slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);
        let body = self.compile_function_body(
            fn_idx,
            &[],
            None,
            &prog.body,
            prog.strict,
            true,
            false,
            false,
            false,
            false,
            None,
            &[],
        )?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(())
    }

    fn compile_direct_eval(
        &mut self,
        prog: &Program,
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<(), String> {
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: prog.strict,
            is_generator: false,
            is_async: false,
            name: String::new(),
        });
        let slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);
        let body = self.compile_function_body(
            fn_idx,
            &[],
            None,
            &prog.body,
            prog.strict,
            false,
            true,
            false,
            false,
            false,
            None,
            outer_envs,
        )?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(())
    }

    fn compile_module(
        &mut self,
        prog: &Program,
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<(), String> {
        // f0: Hoisted function declaration initializer (runs at link time before any module body).
        let init_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            name: String::new(),
        });
        let init_slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{init_idx}"), self.js_fn_type);

        // f1: Module body evaluator (runs at evaluation time with `this = undefined`, `P_ENV = module.env`).
        let entry_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            name: String::new(),
        });
        let entry_slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{entry_idx}"), self.js_fn_type);

        let init_body = self.compile_module_init_funcs(init_idx, &prog.body, outer_envs)?;
        self.wasm.set_defined_func_body(init_slot_idx, init_body);

        let entry_body = self.compile_module_entry(entry_idx, &prog.body, outer_envs)?;
        self.wasm.set_defined_func_body(entry_slot_idx, entry_body);
        Ok(())
    }

    fn compile_module_init_funcs(
        &mut self,
        fn_idx: u32,
        stmts: &[Stmt],
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<FuncBody, String> {
        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            HashSet::default(),
            outer_envs.to_vec(),
        );
        fc.ret_tmp_slot = fc.alloc_slot();
        fc.body.local_get(P_ENV);
        fc.body.local_set(fc.l_cur_env);
        fc.body.i32_const(ABRUPT_NORMAL);
        fc.body.local_set(fc.l_abrupt);
        fc.body.block_void();
        fc.wasm_depth += 1;
        fc.targets.push(CtrlTarget::FuncExit {
            wasm_depth: fc.wasm_depth,
        });

        let env_snap = fc.all_envs_snapshot();
        for stmt in stmts {
            let func_opt = match stmt {
                Stmt::FuncDecl(f) => Some(f),
                Stmt::ExportNamed { decl: Some(d), .. } => match d.as_ref() {
                    Stmt::FuncDecl(f) => Some(f),
                    _ => None,
                },
                Stmt::ExportDefault(kind) => match kind.as_ref() {
                    ExportDefaultKind::Func(f) if f.name.is_some() => Some(f),
                    _ => None,
                },
                _ => None,
            };
            if let Some(f) = func_opt
                && let Some(fname) = &f.name
            {
                let child = fc.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = fc.alloc_slot();
                let f_mk = fc.mc.import_fn("js_rt_make_closure", 5, false);
                fc.body.local_get(P_RT);
                fc.body.i32_const(fc.mc.script_id as i32);
                fc.body.i32_const(child as i32);
                fc.body.local_get(fc.l_cur_env);
                fc.emit_abs_slot(tmp);
                fc.body.call(f_mk);
                fc.emit_var_init(fname, tmp)?;
            }
        }

        fc.body.end();
        fc.wasm_depth -= 1;
        fc.targets.pop();
        fc.body.local_get(P_RT);
        fc.body.local_get(fc.l_frame_base);
        fc.body.i32_store(2, 0);
        fc.body.local_get(fc.l_abrupt);
        fc.body.i32_const(ABRUPT_THROW);
        fc.body.i32_eq();
        fc.finish()
    }

    fn compile_module_entry(
        &mut self,
        fn_idx: u32,
        stmts: &[Stmt],
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<FuncBody, String> {
        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for s in stmts {
            collect_captures_in_stmt(s, false, &mut captured_names, &mut arrow_uses_this);
        }
        let has_direct_eval = stmts_have_direct_eval(stmts);
        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            true,
            false,
            false,
            has_direct_eval,
            false,
            false,
            false,
            captured_names,
            outer_envs.to_vec(),
        );
        fc.ret_tmp_slot = fc.alloc_slot();
        fc.body.local_get(P_ENV);
        fc.body.local_set(fc.l_cur_env);
        fc.body.i32_const(ABRUPT_NORMAL);
        fc.body.local_set(fc.l_abrupt);
        fc.body.block_void();
        fc.wasm_depth += 1;
        fc.targets.push(CtrlTarget::FuncExit {
            wasm_depth: fc.wasm_depth,
        });
        for s in stmts {
            fc.compile_stmt(s)?;
        }
        fc.body.end();
        fc.wasm_depth -= 1;
        fc.targets.pop();
        fc.body.local_get(P_RT);
        fc.body.local_get(fc.l_frame_base);
        fc.body.i32_store(2, 0);
        fc.body.local_get(fc.l_abrupt);
        fc.body.i32_const(ABRUPT_THROW);
        fc.body.i32_eq();
        fc.finish()
    }

    fn reserve_func(&mut self, meta: PendingFuncMeta) -> u32 {
        let idx = self.funcs.len() as u32;
        self.funcs.push(meta);
        idx
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_nested_function(
        &mut self,
        func: &FuncNode,
        outer_envs: &[Vec<EnvVarInfo>],
        is_constructor: bool,
        is_fn_expr: bool,
    ) -> Result<u32, String> {
        self.compile_nested_function_ex(func, outer_envs, is_constructor, is_fn_expr, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_nested_function_ex(
        &mut self,
        func: &FuncNode,
        outer_envs: &[Vec<EnvVarInfo>],
        is_constructor: bool,
        is_fn_expr: bool,
        in_static_class_member: bool,
        base_ctor_init_fields: bool,
    ) -> Result<u32, String> {
        // ECMA-262 ExpectedArgumentCount: count params before the first default initializer.
        let arity = func
            .params
            .iter()
            .take_while(|p| !matches!(p, Pattern::Default { .. }))
            .count() as u32;
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity,
            is_arrow: func.is_arrow,
            is_constructor: is_constructor && !func.is_generator && !func.is_async,
            is_strict: func.is_strict,
            is_generator: func.is_generator,
            is_async: func.is_async,
            name: func.name.clone().unwrap_or_default(),
        });
        let slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);
        let body = self.compile_function_body_ex(
            fn_idx,
            &func.params,
            func.rest.as_deref(),
            &func.body,
            func.is_strict,
            false,
            false,
            func.is_arrow,
            func.is_generator,
            func.is_async,
            if is_fn_expr && !func.is_arrow && !func.is_method {
                func.name.as_deref()
            } else {
                None
            },
            outer_envs,
            in_static_class_member,
            base_ctor_init_fields,
        )?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(fn_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_instance_init_function(
        &mut self,
        has_instance_brand: bool,
        instance_fields: &[(Option<usize>, &PropKey, Option<&Expr>, bool)],
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<u32, String> {
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            name: String::new(),
        });
        let slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);

        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for &(_, _, init, _) in instance_fields {
            if let Some(expr) = init {
                collect_captures_in_expr(expr, false, &mut captured_names, &mut arrow_uses_this);
            }
        }
        if arrow_uses_this {
            captured_names.insert("$this".to_owned());
        }
        let has_direct_eval = instance_fields
            .iter()
            .any(|&(_, _, init, _)| init.is_some_and(expr_has_direct_eval));

        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            true,
            false,
            false,
            has_direct_eval,
            false,
            false,
            false,
            captured_names,
            outer_envs.to_vec(),
        );
        fc.ret_tmp_slot = fc.alloc_slot();
        fc.body.local_get(P_ENV);
        fc.body.local_set(fc.l_cur_env);
        fc.body.i32_const(ABRUPT_NORMAL);
        fc.body.local_set(fc.l_abrupt);
        fc.body.block_void();
        fc.wasm_depth += 1;
        fc.targets.push(CtrlTarget::FuncExit {
            wasm_depth: fc.wasm_depth,
        });

        let mut env_vars = Vec::new();
        if arrow_uses_this {
            env_vars.push(("$this".to_owned(), false));
        }
        fc.push_scope_ex(env_vars, has_direct_eval, true);
        if arrow_uses_this {
            let tmp = fc.alloc_slot();
            fc.emit_copy_abs_param_to_rel(P_THIS, tmp);
            fc.emit_var_init("$this", tmp)?;
        }

        let this_slot = fc.alloc_slot();
        fc.emit_copy_abs_param_to_rel(P_THIS, this_slot);

        if has_instance_brand {
            let brand_slot = fc.alloc_slot();
            fc.emit_var_get("\0brand", brand_slot)?;
            let f_brand = fc.mc.import_fn("js_rt_private_brand_add", 3, true);
            fc.body.local_get(P_RT);
            fc.emit_abs_slot(this_slot);
            fc.emit_abs_slot(brand_slot);
            fc.body.call(f_brand);
            fc.emit_check_throw();
        }

        let key_slot = fc.alloc_slot();
        let val_slot = fc.alloc_slot();
        for &(fkey_idx, key, init, is_private) in instance_fields {
            if let Some(expr) = init {
                fc.compile_expr(expr, val_slot)?;
            } else {
                fc.emit_store_undefined(val_slot);
            }
            if is_private {
                if let PropKey::Private(pname) = key {
                    let pvar = format!("\0priv:{pname}");
                    fc.emit_var_get(&pvar, key_slot)?;
                    let f_add = fc.mc.import_fn("js_rt_private_field_add", 4, true);
                    fc.body.local_get(P_RT);
                    fc.emit_abs_slot(this_slot);
                    fc.emit_abs_slot(key_slot);
                    fc.emit_abs_slot(val_slot);
                    fc.body.call(f_add);
                    fc.emit_check_throw();
                }
            } else {
                if let Some(idx) = fkey_idx {
                    let fvar = format!("\0fkey_{idx}");
                    fc.emit_var_get(&fvar, key_slot)?;
                } else {
                    fc.compile_prop_key_to_slot(key, key_slot)?;
                }
                let f_def = fc.mc.import_fn("js_rt_define_data_prop", 4, true);
                fc.body.local_get(P_RT);
                fc.emit_abs_slot(this_slot);
                fc.emit_abs_slot(key_slot);
                fc.emit_abs_slot(val_slot);
                fc.body.call(f_def);
                fc.emit_check_throw();
            }
        }

        fc.emit_store_undefined(fc.ret_tmp_slot);
        fc.pop_scope();
        fc.body.end();
        fc.wasm_depth -= 1;
        fc.targets.pop();
        fc.emit_copy_rel_to_abs_param(fc.ret_tmp_slot, P_RET);
        fc.body.local_get(P_RT);
        fc.body.local_get(fc.l_frame_base);
        fc.body.i32_store(2, 0);
        fc.body.local_get(fc.l_abrupt);
        fc.body.i32_const(ABRUPT_THROW);
        fc.body.i32_eq();
        let body = fc.finish()?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(fn_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_function_body(
        &mut self,
        fn_idx: u32,
        params: &[Pattern],
        rest: Option<&Pattern>,
        stmts: &[Stmt],
        is_strict: bool,
        is_script: bool,
        is_direct_eval: bool,
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
        self_expr_name: Option<&str>,
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<FuncBody, String> {
        self.compile_function_body_ex(
            fn_idx,
            params,
            rest,
            stmts,
            is_strict,
            is_script,
            is_direct_eval,
            is_arrow,
            is_generator,
            is_async,
            self_expr_name,
            outer_envs,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_function_body_ex(
        &mut self,
        fn_idx: u32,
        params: &[Pattern],
        rest: Option<&Pattern>,
        stmts: &[Stmt],
        is_strict: bool,
        is_script: bool,
        is_direct_eval: bool,
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
        self_expr_name: Option<&str>,
        outer_envs: &[Vec<EnvVarInfo>],
        in_static_class_member: bool,
        base_ctor_init_fields: bool,
    ) -> Result<FuncBody, String> {
        // Analyze names referenced inside nested functions to decide which
        // bindings must be heap-allocated in a `JsEnv` vs shadow-stack locals.
        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for p in params {
            collect_captures_in_pattern(p, false, &mut captured_names, &mut arrow_uses_this);
        }
        if let Some(r) = rest {
            collect_captures_in_pattern(r, false, &mut captured_names, &mut arrow_uses_this);
        }
        for s in stmts {
            collect_captures_in_stmt(s, false, &mut captured_names, &mut arrow_uses_this);
        }
        if arrow_uses_this && !is_arrow {
            captured_names.insert("$this".to_owned());
        }

        let has_direct_eval = params.iter().any(pattern_has_direct_eval)
            || rest.is_some_and(pattern_has_direct_eval)
            || stmts_have_direct_eval(stmts);
        let uses_arguments = !is_arrow
            && !is_script
            && !is_direct_eval
            && (has_direct_eval || stmts_reference_ident(stmts, "arguments"));

        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            is_strict,
            is_script,
            is_direct_eval,
            has_direct_eval,
            is_arrow,
            is_generator,
            is_async,
            captured_names,
            outer_envs.to_vec(),
        );
        fc.in_static_class_member = in_static_class_member;
        fc.base_ctor_init_fields = base_ctor_init_fields;

        fc.compile_body(
            params,
            rest,
            stmts,
            self_expr_name,
            uses_arguments,
            arrow_uses_this,
        )?;
        fc.finish()
    }
}

// ---------------------------------------------------------------------------
// Capture & Hoisting Analysis
// ---------------------------------------------------------------------------

fn collect_captures_in_stmt(
    stmt: &Stmt,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Expr(e) | Stmt::Throw(e) => {
            collect_captures_in_expr(e, in_nested, out, arrow_this);
        }
        Stmt::Return(e) => {
            if let Some(e) = e {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Stmt::Block(list) => {
            for s in list {
                collect_captures_in_stmt(s, in_nested, out, arrow_this);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                collect_captures_in_pattern(&d.pat, in_nested, out, arrow_this);
                if let Some(e) = &d.init {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::If { test, cons, alt } => {
            collect_captures_in_expr(test, in_nested, out, arrow_this);
            collect_captures_in_stmt(cons, in_nested, out, arrow_this);
            if let Some(a) = alt {
                collect_captures_in_stmt(a, in_nested, out, arrow_this);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            collect_captures_in_expr(test, in_nested, out, arrow_this);
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(init) = init {
                match init.as_ref() {
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            collect_captures_in_pattern(&d.pat, in_nested, out, arrow_this);
                            if let Some(e) = &d.init {
                                collect_captures_in_expr(e, in_nested, out, arrow_this);
                            }
                        }
                    }
                    ForInit::Expr(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
                }
            }
            if let Some(t) = test {
                collect_captures_in_expr(t, in_nested, out, arrow_this);
            }
            if let Some(u) = update {
                collect_captures_in_expr(u, in_nested, out, arrow_this);
            }
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            match left {
                ForEachLeft::Var(_, p) => {
                    collect_captures_in_pattern(p, in_nested, out, arrow_this);
                }
                ForEachLeft::Target(t) => collect_captures_in_target(t, in_nested, out, arrow_this),
            }
            collect_captures_in_expr(right, in_nested, out, arrow_this);
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
        }
        Stmt::Switch { disc, cases } => {
            collect_captures_in_expr(disc, in_nested, out, arrow_this);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_captures_in_expr(t, in_nested, out, arrow_this);
                }
                for s in &c.body {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::Labeled { body, .. } => collect_captures_in_stmt(body, in_nested, out, arrow_this),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                collect_captures_in_stmt(s, in_nested, out, arrow_this);
            }
            if let Some((pat, cbody)) = catch {
                if let Some(p) = pat {
                    collect_captures_in_pattern(p, in_nested, out, arrow_this);
                }
                for s in cbody {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
            if let Some(fbody) = finally {
                for s in fbody {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::FuncDecl(f) => collect_captures_in_func(f, out, arrow_this),
        Stmt::ClassDecl(c) => collect_captures_in_class(c, in_nested, out, arrow_this),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => {}
        Stmt::ExportNamed { decl, .. } => {
            if let Some(d) = decl {
                collect_captures_in_stmt(d, in_nested, out, arrow_this);
            }
        }
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => collect_captures_in_func(f, out, arrow_this),
            ExportDefaultKind::Class(c) => collect_captures_in_class(c, in_nested, out, arrow_this),
            ExportDefaultKind::Expr(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
        },
    }
}

fn collect_captures_in_func(f: &FuncNode, out: &mut HashSet<String>, arrow_this: &mut bool) {
    let mut inner_this = false;
    for p in &f.params {
        collect_captures_in_pattern_nested(p, out, &mut inner_this);
    }
    if let Some(r) = &f.rest {
        collect_captures_in_pattern_nested(r, out, &mut inner_this);
    }
    for s in &f.body {
        collect_captures_in_stmt(s, true, out, &mut inner_this);
    }
    if f.is_arrow && inner_this {
        *arrow_this = true;
    }
}

fn collect_captures_in_class(
    c: &ClassNode,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    if let Some(sup) = &c.super_class {
        collect_captures_in_expr(sup, in_nested, out, arrow_this);
        out.insert("$super".to_owned());
    }
    if let Some(ctor) = &c.constructor {
        collect_captures_in_func(ctor, out, arrow_this);
    }
    for el in &c.elems {
        match el {
            ClassElem::Method { key, func, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                collect_captures_in_func(func, out, arrow_this);
            }
            ClassElem::Field { key, init, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                if let Some(expr) = init {
                    let mut dummy_this = false;
                    collect_captures_in_expr(expr, true, out, &mut dummy_this);
                }
            }
            ClassElem::StaticBlock(stmts) => {
                let mut dummy_this = false;
                for s in stmts {
                    collect_captures_in_stmt(s, true, out, &mut dummy_this);
                }
            }
        }
    }
}

fn collect_captures_in_pattern(
    pat: &Pattern,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match pat {
        Pattern::Ident(_) => {}
        Pattern::Member { obj, prop } => {
            collect_captures_in_expr(obj, in_nested, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_captures_in_pattern(p, in_nested, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern(r, in_nested, out, arrow_this);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                if let PropKey::Computed(e) = k {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                collect_captures_in_pattern(p, in_nested, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern(r, in_nested, out, arrow_this);
            }
        }
        Pattern::Default { pat, default } => {
            collect_captures_in_pattern(pat, in_nested, out, arrow_this);
            collect_captures_in_expr(default, in_nested, out, arrow_this);
        }
    }
}

fn collect_captures_in_pattern_nested(
    pat: &Pattern,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match pat {
        Pattern::Ident(n) => {
            out.insert(n.clone());
        }
        Pattern::Member { obj, prop } => {
            collect_captures_in_expr(obj, true, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, true, out, arrow_this);
            }
        }
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_captures_in_pattern_nested(p, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern_nested(r, out, arrow_this);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                if let PropKey::Computed(e) = k {
                    collect_captures_in_expr(e, true, out, arrow_this);
                }
                collect_captures_in_pattern_nested(p, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern_nested(r, out, arrow_this);
            }
        }
        Pattern::Default { pat, default } => {
            collect_captures_in_pattern_nested(pat, out, arrow_this);
            collect_captures_in_expr(default, true, out, arrow_this);
        }
    }
}

fn collect_captures_in_target(
    target: &AssignTarget,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match target {
        AssignTarget::Ident(n) => {
            if in_nested {
                out.insert(n.clone());
            }
        }
        AssignTarget::Member { obj, prop } => {
            collect_captures_in_expr(obj, in_nested, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        AssignTarget::Pattern(p) => {
            if in_nested {
                collect_captures_in_pattern_nested(p, out, arrow_this);
            } else {
                collect_captures_in_pattern(p, false, out, arrow_this);
            }
        }
    }
}

fn collect_captures_in_expr(
    expr: &Expr,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match expr {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::ImportMeta => {}
        Expr::DynamicImport(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
        Expr::This => {
            if in_nested {
                *arrow_this = true;
            }
        }
        Expr::NewTarget => {
            if in_nested {
                out.insert("$new_target".to_owned());
            }
        }
        Expr::Ident(n) => {
            if in_nested {
                out.insert(n.clone());
            }
        }
        Expr::Array(elems) => {
            for el in elems {
                match el {
                    ArrayElem::Expr(e) | ArrayElem::Spread(e) => {
                        collect_captures_in_expr(e, in_nested, out, arrow_this);
                    }
                    ArrayElem::Hole => {}
                }
            }
        }
        Expr::Object(props) => {
            for p in props {
                match p {
                    ObjProp::Prop(k, v) => {
                        if let PropKey::Computed(e) = k {
                            collect_captures_in_expr(e, in_nested, out, arrow_this);
                        }
                        collect_captures_in_expr(v, in_nested, out, arrow_this);
                    }
                    ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                        if let PropKey::Computed(e) = k {
                            collect_captures_in_expr(e, in_nested, out, arrow_this);
                        }
                        collect_captures_in_func(f, out, arrow_this);
                    }
                    ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => {
                        collect_captures_in_expr(e, in_nested, out, arrow_this)
                    }
                }
            }
        }
        Expr::Template { exprs, .. } => {
            for e in exprs {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            collect_captures_in_expr(tag, in_nested, out, arrow_this);
            for e in exprs {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Expr::Function(f) | Expr::Arrow(f) => collect_captures_in_func(f, out, arrow_this),
        Expr::Class(c) => collect_captures_in_class(c, in_nested, out, arrow_this),
        Expr::Unary(_, e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
        Expr::Update { target, .. } => {
            collect_captures_in_target(target, in_nested, out, arrow_this);
        }
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            collect_captures_in_expr(a, in_nested, out, arrow_this);
            collect_captures_in_expr(b, in_nested, out, arrow_this);
        }
        Expr::Assign { left, right, .. } => {
            collect_captures_in_target(left, in_nested, out, arrow_this);
            collect_captures_in_expr(right, in_nested, out, arrow_this);
        }
        Expr::Conditional { test, cons, alt } => {
            collect_captures_in_expr(test, in_nested, out, arrow_this);
            collect_captures_in_expr(cons, in_nested, out, arrow_this);
            collect_captures_in_expr(alt, in_nested, out, arrow_this);
        }
        Expr::Sequence(list) => {
            for e in list {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_captures_in_expr(obj, in_nested, out, arrow_this);
            match prop {
                MemberProp::Computed(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
                MemberProp::Private(name) => {
                    out.insert(format!("\0priv:{name}"));
                }
                MemberProp::Named(_) => {}
            }
        }
        Expr::PrivateIn { name, rhs } => {
            out.insert(format!("\0priv:{name}"));
            collect_captures_in_expr(rhs, in_nested, out, arrow_this);
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            collect_captures_in_expr(callee, in_nested, out, arrow_this);
            for a in args {
                match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => {
                        collect_captures_in_expr(e, in_nested, out, arrow_this);
                    }
                }
            }
        }
        Expr::SuperCall(args) => {
            out.insert("$super".to_owned());
            if in_nested {
                *arrow_this = true;
                out.insert("$new_target".to_owned());
            }
            for a in args {
                match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => {
                        collect_captures_in_expr(e, in_nested, out, arrow_this);
                    }
                }
            }
        }
        Expr::SuperMember(prop) => {
            out.insert("$super".to_owned());
            if in_nested {
                *arrow_this = true;
            }
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Expr::Yield { arg, .. } => {
            if let Some(e) = arg {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Expr::Await(e) => {
            collect_captures_in_expr(e, in_nested, out, arrow_this);
        }
    }
}

fn pattern_references_ident(pat: &Pattern, target: &str) -> bool {
    match pat {
        Pattern::Ident(n) => n == target,
        Pattern::Member { obj, prop } => {
            expr_references_ident(obj, target)
                || matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target))
        }
        Pattern::Default { pat, default } => {
            pattern_references_ident(pat, target) || expr_references_ident(default, target)
        }
        Pattern::Array { elems, rest } => {
            elems
                .iter()
                .flatten()
                .any(|p| pattern_references_ident(p, target))
                || rest
                    .as_deref()
                    .is_some_and(|p| pattern_references_ident(p, target))
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, p)| {
                matches!(k, PropKey::Computed(e) if expr_references_ident(e, target))
                    || pattern_references_ident(p, target)
            }) || rest
                .as_deref()
                .is_some_and(|p| pattern_references_ident(p, target))
        }
    }
}

fn assign_target_references_ident(t: &AssignTarget, target: &str) -> bool {
    match t {
        AssignTarget::Ident(n) => n == target,
        AssignTarget::Member { obj, prop } => {
            expr_references_ident(obj, target)
                || matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target))
        }
        AssignTarget::Pattern(p) => pattern_references_ident(p, target),
    }
}

fn stmts_reference_ident(stmts: &[Stmt], target: &str) -> bool {
    stmts.iter().any(|s| stmt_references_ident(s, target))
}

fn stmt_references_ident(stmt: &Stmt, target: &str) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::FuncDecl(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_references_ident(e, target),
        Stmt::Return(e) => e.as_ref().is_some_and(|e| expr_references_ident(e, target)),
        Stmt::Block(list) => stmts_reference_ident(list, target),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_references_ident(&d.pat, target)
                || d.init
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
        }),
        Stmt::If { test, cons, alt } => {
            expr_references_ident(test, target)
                || stmt_references_ident(cons, target)
                || alt
                    .as_ref()
                    .is_some_and(|a| stmt_references_ident(a, target))
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_references_ident(test, target) || stmt_references_ident(body, target)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_hit = match init.as_deref() {
                Some(ForInit::Var(_, ds)) => ds.iter().any(|d| {
                    pattern_references_ident(&d.pat, target)
                        || d.init
                            .as_ref()
                            .is_some_and(|e| expr_references_ident(e, target))
                }),
                Some(ForInit::Expr(e)) => expr_references_ident(e, target),
                None => false,
            };
            init_hit
                || test
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
                || update
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
                || stmt_references_ident(body, target)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            let left_hit = match left {
                ForEachLeft::Var(_, p) => pattern_references_ident(p, target),
                ForEachLeft::Target(t) => assign_target_references_ident(t, target),
            };
            left_hit || expr_references_ident(right, target) || stmt_references_ident(body, target)
        }
        Stmt::Switch { disc, cases } => {
            expr_references_ident(disc, target)
                || cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_references_ident(e, target))
                        || stmts_reference_ident(&c.body, target)
                })
        }
        Stmt::Labeled { body, .. } => stmt_references_ident(body, target),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmts_reference_ident(body, target)
                || catch
                    .as_ref()
                    .is_some_and(|(_, b)| stmts_reference_ident(b, target))
                || finally
                    .as_ref()
                    .is_some_and(|b| stmts_reference_ident(b, target))
        }
        Stmt::ClassDecl(c) => c
            .super_class
            .as_ref()
            .is_some_and(|e| expr_references_ident(e, target)),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => false,
        Stmt::ExportNamed { decl, .. } => decl
            .as_deref()
            .is_some_and(|d| stmt_references_ident(d, target)),
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(_) => false,
            ExportDefaultKind::Class(c) => c
                .super_class
                .as_ref()
                .is_some_and(|e| expr_references_ident(e, target)),
            ExportDefaultKind::Expr(e) => expr_references_ident(e, target),
        },
    }
}

fn expr_references_ident(expr: &Expr, target: &str) -> bool {
    match expr {
        Expr::Ident(n) => n == target,
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::This
        | Expr::NewTarget
        | Expr::ImportMeta => false,
        Expr::DynamicImport(e) => expr_references_ident(e, target),
        Expr::Function(_) => false,
        Expr::Arrow(f) => stmts_reference_ident(&f.body, target),
        Expr::Class(c) => c
            .super_class
            .as_ref()
            .is_some_and(|e| expr_references_ident(e, target)),
        Expr::Array(es) => es.iter().any(|el| match el {
            ArrayElem::Expr(e) | ArrayElem::Spread(e) => expr_references_ident(e, target),
            ArrayElem::Hole => false,
        }),
        Expr::Object(ps) => ps.iter().any(|p| match p {
            ObjProp::Prop(k, e) => {
                matches!(k, PropKey::Computed(ke) if expr_references_ident(ke, target))
                    || expr_references_ident(e, target)
            }
            ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                matches!(k, PropKey::Computed(ke) if expr_references_ident(ke, target))
            }
            ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => expr_references_ident(e, target),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
            exprs.iter().any(|e| expr_references_ident(e, target))
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            expr_references_ident(tag, target)
                || exprs.iter().any(|e| expr_references_ident(e, target))
        }
        Expr::Unary(_, e) => expr_references_ident(e, target),
        Expr::Update { target: t, .. } => assign_target_references_ident(t, target),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            expr_references_ident(a, target) || expr_references_ident(b, target)
        }
        Expr::PrivateIn { rhs, .. } => expr_references_ident(rhs, target),
        Expr::Assign { left, right, .. } => {
            assign_target_references_ident(left, target) || expr_references_ident(right, target)
        }
        Expr::Conditional { test, cons, alt } => {
            expr_references_ident(test, target)
                || expr_references_ident(cons, target)
                || expr_references_ident(alt, target)
        }
        Expr::Member { obj, prop, .. } => {
            expr_references_ident(obj, target)
                || matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target))
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_references_ident(callee, target)
                || args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_references_ident(e, target),
                })
        }
        Expr::SuperCall(args) => args.iter().any(|a| match a {
            CallArg::Expr(e) | CallArg::Spread(e) => expr_references_ident(e, target),
        }),
        Expr::SuperMember(MemberProp::Computed(e)) => expr_references_ident(e, target),
        Expr::SuperMember(MemberProp::Named(_) | MemberProp::Private(_)) => false,
        Expr::Yield { arg, .. } => arg
            .as_deref()
            .is_some_and(|e| expr_references_ident(e, target)),
        Expr::Await(e) => expr_references_ident(e, target),
    }
}

fn stmts_have_direct_eval(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_direct_eval)
}

fn pattern_has_direct_eval(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Member { obj, prop } => {
            expr_has_direct_eval(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e))
        }
        Pattern::Default { pat, default } => {
            pattern_has_direct_eval(pat) || expr_has_direct_eval(default)
        }
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pattern_has_direct_eval)
                || rest.as_deref().is_some_and(pattern_has_direct_eval)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, p)| {
                matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || pattern_has_direct_eval(p)
            }) || rest.as_deref().is_some_and(pattern_has_direct_eval)
        }
    }
}

fn target_has_direct_eval(t: &AssignTarget) -> bool {
    match t {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { obj, prop } => {
            expr_has_direct_eval(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e))
        }
        AssignTarget::Pattern(p) => pattern_has_direct_eval(p),
    }
}

fn func_has_direct_eval(f: &FuncNode) -> bool {
    f.params.iter().any(pattern_has_direct_eval)
        || f.rest.as_deref().is_some_and(pattern_has_direct_eval)
        || stmts_have_direct_eval(&f.body)
}

fn class_has_direct_eval(c: &ClassNode) -> bool {
    c.super_class.as_deref().is_some_and(expr_has_direct_eval)
        || c.constructor.as_ref().is_some_and(func_has_direct_eval)
        || c.elems.iter().any(|el| match el {
            ClassElem::Method { key, func, .. } => {
                matches!(key, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || func_has_direct_eval(func)
            }
            ClassElem::Field { key, init, .. } => {
                matches!(key, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || init.as_ref().is_some_and(expr_has_direct_eval)
            }
            ClassElem::StaticBlock(stmts) => stmts_have_direct_eval(stmts),
        })
}

fn stmt_has_direct_eval(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_has_direct_eval(e),
        Stmt::Return(e) => e.as_ref().is_some_and(expr_has_direct_eval),
        Stmt::Block(ss) => stmts_have_direct_eval(ss),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_has_direct_eval(&d.pat) || d.init.as_ref().is_some_and(expr_has_direct_eval)
        }),
        Stmt::If { test, cons, alt } => {
            expr_has_direct_eval(test)
                || stmt_has_direct_eval(cons)
                || alt.as_deref().is_some_and(stmt_has_direct_eval)
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_has_direct_eval(test) || stmt_has_direct_eval(body)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_hit = match init.as_deref() {
                Some(ForInit::Var(_, ds)) => ds.iter().any(|d| {
                    pattern_has_direct_eval(&d.pat)
                        || d.init.as_ref().is_some_and(expr_has_direct_eval)
                }),
                Some(ForInit::Expr(e)) => expr_has_direct_eval(e),
                None => false,
            };
            init_hit
                || test.as_deref().is_some_and(expr_has_direct_eval)
                || update.as_deref().is_some_and(expr_has_direct_eval)
                || stmt_has_direct_eval(body)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            let left_hit = match left {
                ForEachLeft::Var(_, p) => pattern_has_direct_eval(p),
                ForEachLeft::Target(t) => target_has_direct_eval(t),
            };
            left_hit || expr_has_direct_eval(right) || stmt_has_direct_eval(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_has_direct_eval(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_direct_eval)
                        || stmts_have_direct_eval(&c.body)
                })
        }
        Stmt::Labeled { body, .. } => stmt_has_direct_eval(body),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmts_have_direct_eval(body)
                || catch.as_ref().is_some_and(|(p, b)| {
                    p.as_ref().is_some_and(pattern_has_direct_eval) || stmts_have_direct_eval(b)
                })
                || finally.as_deref().is_some_and(stmts_have_direct_eval)
        }
        Stmt::FuncDecl(f) => func_has_direct_eval(f),
        Stmt::ClassDecl(c) => class_has_direct_eval(c),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => false,
        Stmt::ExportNamed { decl, .. } => decl.as_deref().is_some_and(stmt_has_direct_eval),
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => func_has_direct_eval(f),
            ExportDefaultKind::Class(c) => class_has_direct_eval(c),
            ExportDefaultKind::Expr(e) => expr_has_direct_eval(e),
        },
    }
}

fn expr_has_direct_eval(expr: &Expr) -> bool {
    match expr {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::This
        | Expr::NewTarget
        | Expr::ImportMeta
        | Expr::Ident(_) => false,
        Expr::DynamicImport(e) => expr_has_direct_eval(e),
        Expr::Function(f) | Expr::Arrow(f) => func_has_direct_eval(f),
        Expr::Class(c) => class_has_direct_eval(c),
        Expr::Array(es) => es.iter().any(|el| match el {
            ArrayElem::Expr(e) | ArrayElem::Spread(e) => expr_has_direct_eval(e),
            ArrayElem::Hole => false,
        }),
        Expr::Object(ps) => ps.iter().any(|p| match p {
            ObjProp::Prop(k, v) => {
                matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || expr_has_direct_eval(v)
            }
            ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || func_has_direct_eval(f)
            }
            ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => expr_has_direct_eval(e),
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
            exprs.iter().any(expr_has_direct_eval)
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            expr_has_direct_eval(tag) || exprs.iter().any(expr_has_direct_eval)
        }
        Expr::Unary(_, e) | Expr::Await(e) => expr_has_direct_eval(e),
        Expr::Update { target, .. } => target_has_direct_eval(target),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            expr_has_direct_eval(a) || expr_has_direct_eval(b)
        }
        Expr::PrivateIn { rhs, .. } => expr_has_direct_eval(rhs),
        Expr::Assign { left, right, .. } => {
            target_has_direct_eval(left) || expr_has_direct_eval(right)
        }
        Expr::Conditional { test, cons, alt } => {
            expr_has_direct_eval(test) || expr_has_direct_eval(cons) || expr_has_direct_eval(alt)
        }
        Expr::Member { obj, prop, .. } => {
            expr_has_direct_eval(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e))
        }
        Expr::Call {
            callee,
            args,
            optional,
        } => {
            if !*optional && matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") {
                return true;
            }
            expr_has_direct_eval(callee)
                || args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
                })
        }
        Expr::New { callee, args } => {
            expr_has_direct_eval(callee)
                || args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
                })
        }
        Expr::SuperCall(args) => args.iter().any(|a| match a {
            CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
        }),
        Expr::SuperMember(MemberProp::Computed(e)) => expr_has_direct_eval(e),
        Expr::SuperMember(MemberProp::Named(_) | MemberProp::Private(_)) => false,
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_direct_eval),
    }
}

fn collect_pattern_names(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member { .. } => {}
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_pattern_names(p, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (_, p) in props {
                collect_pattern_names(p, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Default { pat, .. } => collect_pattern_names(pat, out),
    }
}

fn is_anonymous_fn_def(expr: &Expr) -> bool {
    match expr {
        Expr::Arrow(_) => true,
        Expr::Function(f) => f.name.is_none(),
        Expr::Class(c) => c.name.is_none(),
        _ => false,
    }
}

fn pattern_has_default(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) | Pattern::Member { .. } => false,
        Pattern::Default { .. } => true,
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pattern_has_default)
                || rest.as_deref().is_some_and(pattern_has_default)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(_, p)| pattern_has_default(p))
                || rest.as_deref().is_some_and(pattern_has_default)
        }
    }
}

fn collect_hoisted_vars_in_stmts(
    stmts: &[Stmt],
    vars: &mut Vec<String>,
    funcs: &mut Vec<FuncNode>,
) {
    for s in stmts {
        collect_hoisted_vars(s, vars, funcs, true);
    }
}

fn collect_hoisted_vars(
    stmt: &Stmt,
    vars: &mut Vec<String>,
    funcs: &mut Vec<FuncNode>,
    top_level_of_fn: bool,
) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls,
        } => {
            for d in decls {
                collect_pattern_names(&d.pat, vars);
            }
        }
        Stmt::FuncDecl(f) if top_level_of_fn => {
            if let Some(name) = &f.name {
                vars.push(name.clone());
            }
            funcs.push(f.clone());
        }
        Stmt::Block(list) => {
            for s in list {
                collect_hoisted_vars(s, vars, funcs, false);
            }
        }
        Stmt::If { cons, alt, .. } => {
            collect_hoisted_vars(cons, vars, funcs, false);
            if let Some(a) = alt {
                collect_hoisted_vars(a, vars, funcs, false);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => {
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::For { init, body, .. } => {
            if let Some(ForInit::Var(VarKind::Var, decls)) = init.as_deref() {
                for d in decls {
                    collect_pattern_names(&d.pat, vars);
                }
            }
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::ForIn { left, body, .. } | Stmt::ForOf { left, body, .. } => {
            if let ForEachLeft::Var(VarKind::Var, pat) = left {
                collect_pattern_names(pat, vars);
            }
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
        }
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                collect_hoisted_vars(s, vars, funcs, false);
            }
            if let Some((_, cbody)) = catch {
                for s in cbody {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
            if let Some(fbody) = finally {
                for s in fbody {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
        }
        _ => {}
    }
}

fn collect_block_lex_names(stmts: &[Stmt]) -> Vec<(String, bool, bool)> {
    // Returns (name, is_const, is_func_decl)
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: VarKind::Let,
                decls,
            } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pat, &mut names);
                    for n in names {
                        out.push((n, false, false));
                    }
                }
            }
            Stmt::VarDecl {
                kind: VarKind::Const,
                decls,
            } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pat, &mut names);
                    for n in names {
                        out.push((n, true, false));
                    }
                }
            }
            Stmt::ClassDecl(c) => {
                if let Some(name) = &c.name {
                    out.push((name.clone(), false, false));
                }
            }
            Stmt::FuncDecl(f) => {
                if let Some(name) = &f.name {
                    out.push((name.clone(), false, true));
                }
            }
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Per-Function Compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct EnvVarInfo {
    name: String,
    slot: u32,
    is_const: bool,
}

#[derive(Clone, Debug)]
enum VarStorage {
    /// Local slot on `ShadowStack` (`frame_base + slot`).
    Local {
        slot: u32,
        is_const: bool,
        tdz: bool,
    },
    /// Captured variable stored in `JsEnv` (`env_depth_from_top` hops from `cur_env`).
    Env {
        env_idx: usize,
        slot: u32,
        is_const: bool,
    },
    /// Top-level script lexical binding (`Runtime::global_lex`).
    GlobalLex { sym: u32, is_const: bool },
    /// Top-level script `var` / hoisted function on `globalThis`.
    GlobalVar { sym: u32 },
    /// Live ES module import binding (`CompiledScript::import_cells[idx]`).
    ModuleImport { idx: u32 },
    /// ES module namespace import (`CompiledScript::import_namespaces[idx]`).
    ModuleNamespace { idx: u32 },
}

struct ScopeFrame {
    vars: HashMap<String, VarStorage>,
    /// If this scope allocated a `JsEnv`, index into `env_stack` and saved outer env local/slot.
    env_idx: Option<usize>,
    saved_env_local: Option<u32>,
    saved_env_slot: Option<u32>,
    env_root_slot: Option<u32>,
}

enum GenCtrlTarget {
    FuncExit {
        exit_pc: u32,
    },
    Unwind {
        unwind_pc: u32,
    },
    Loop {
        label: Option<String>,
        break_pc: u32,
        continue_pc: u32,
        break_id: i32,
        continue_id: i32,
    },
    Switch {
        label: Option<String>,
        break_pc: u32,
        break_id: i32,
    },
    LabeledBlock {
        label: String,
        break_pc: u32,
        break_id: i32,
    },
}

enum CtrlTarget {
    FuncExit {
        wasm_depth: u32,
    },
    TryBody {
        wasm_depth: u32,
    },
    CatchBody {
        wasm_depth: u32,
    },
    FinallyBody {
        wasm_depth: u32,
    },
    Loop {
        label: Option<String>,
        break_depth: u32,
        continue_depth: u32,
        break_id: i32,
        continue_id: i32,
    },
    Switch {
        label: Option<String>,
        break_depth: u32,
        break_id: i32,
    },
    LabeledBlock {
        label: String,
        break_depth: u32,
        break_id: i32,
    },
}

struct FuncCompiler<'a, 'b> {
    mc: &'a mut ModuleCompiler<'b>,
    fn_idx: u32,
    is_strict: bool,
    is_script: bool,
    is_direct_eval: bool,
    has_direct_eval: bool,
    is_arrow: bool,
    is_generator: bool,
    is_async: bool,
    captured_names: HashSet<String>,
    /// Outer function `JsEnv` layers (index 0 = outermost, last = immediate parent `P_ENV`).
    outer_envs: Vec<Vec<EnvVarInfo>>,
    /// Active `JsEnv` layers allocated INSIDE this function (appended after `outer_envs`).
    local_envs: Vec<Vec<EnvVarInfo>>,
    scopes: Vec<ScopeFrame>,

    // WASM builder & fixed locals
    body: FuncBody,
    l_frame_base: u32,
    l_sbase: u32,
    l_faddr: u32,
    l_cur_env: u32,
    l_abrupt: u32,
    l_tmp_i32_a: u32,
    l_tmp_i32_b: u32,
    l_tmp_i64_a: u32,
    l_tmp_i64_b: u32,
    l_tmp_f64_a: u32,
    l_gen_pc: u32,
    l_gen_num_slots: u32,

    // Shadow-stack slot allocator (linear bump within function frame; peak size patched in prologue)
    next_slot: u32,
    max_slots: u32,
    /// Dedicated shadow-stack slot staging `return` values so `finally` `break`/
    /// `continue`/`throw` overrides cannot leak an abandoned return value into `P_RET`.
    ret_tmp_slot: u32,

    // Control-flow nesting
    wasm_depth: u32,
    targets: Vec<CtrlTarget>,
    next_jump_id: i32,
    pending_label: Option<String>,

    // Compiled suspendable state-machine CFG (`is_generator || is_async`)
    gen_blocks: Vec<Vec<u8>>,
    gen_cur_bb: usize,
    gen_targets: Vec<GenCtrlTarget>,
    gen_this_slot: u32,
    gen_abrupt_slot: u32,
    gen_exit_pc: u32,
    /// True when compiling a static class method, static field initializer, or `static { ... }` block.
    in_static_class_member: bool,
    /// True when compiling a base class constructor that must invoke `"\0init_fields"` on `this` at entry.
    base_ctor_init_fields: bool,
    /// True when this function reads/writes `this` via the lexically captured `$this` env slot
    /// (either an arrow inheriting `$this`, or a non-arrow function that itself bound `$this`).
    uses_captured_this: bool,
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    #[inline]
    fn is_suspendable(&self) -> bool {
        self.is_generator || self.is_async
    }

    #[inline]
    fn needs_env_capture(&self, name: &str) -> bool {
        self.has_direct_eval || self.captured_names.contains(name)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        mc: &'a mut ModuleCompiler<'b>,
        fn_idx: u32,
        is_strict: bool,
        is_script: bool,
        is_direct_eval: bool,
        has_direct_eval: bool,
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
        captured_names: HashSet<String>,
        outer_envs: Vec<Vec<EnvVarInfo>>,
    ) -> Self {
        let mut body = FuncBody::new();
        let l_frame_base = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_sbase = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_faddr = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_cur_env = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_abrupt = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_tmp_i32_a = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_tmp_i32_b = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_tmp_i64_a = body.add_local(JS_PARAM_COUNT, WasmType::I64);
        let l_tmp_i64_b = body.add_local(JS_PARAM_COUNT, WasmType::I64);
        let l_tmp_f64_a = body.add_local(JS_PARAM_COUNT, WasmType::F64);
        let l_gen_pc = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_gen_num_slots = body.add_local(JS_PARAM_COUNT, WasmType::I32);
        let is_suspendable = is_generator || is_async;

        Self {
            mc,
            fn_idx,
            is_strict,
            is_script,
            is_direct_eval,
            has_direct_eval,
            is_arrow,
            is_generator,
            is_async,
            captured_names,
            outer_envs,
            local_envs: Vec::new(),
            scopes: Vec::new(),
            body,
            l_frame_base,
            l_sbase,
            l_faddr,
            l_cur_env,
            l_abrupt,
            l_tmp_i32_a,
            l_tmp_i32_b,
            l_tmp_i64_a,
            l_tmp_i64_b,
            l_tmp_f64_a,
            l_gen_pc,
            l_gen_num_slots,
            next_slot: 0,
            max_slots: 0,
            ret_tmp_slot: 0,
            wasm_depth: 0,
            targets: Vec::new(),
            next_jump_id: 3,
            pending_label: None,
            gen_blocks: if is_suspendable {
                vec![Vec::new()]
            } else {
                Vec::new()
            },
            gen_cur_bb: 0,
            gen_targets: Vec::new(),
            gen_this_slot: 0,
            gen_abrupt_slot: 0,
            gen_exit_pc: 0,
            in_static_class_member: false,
            base_ctor_init_fields: false,
            uses_captured_this: false,
        }
    }

    fn alloc_slot(&mut self) -> u32 {
        let s = self.next_slot;
        self.next_slot += 1;
        if self.next_slot > self.max_slots {
            self.max_slots = self.next_slot;
        }
        s
    }

    fn alloc_temp_block(&mut self, n: u32) -> u32 {
        let base = self.next_slot;
        self.next_slot += n;
        if self.next_slot > self.max_slots {
            self.max_slots = self.next_slot;
        }
        base
    }

    fn save_temps(&self) -> u32 {
        self.next_slot
    }

    fn restore_temps(&mut self, mark: u32) {
        if !self.is_suspendable() {
            self.next_slot = mark;
        }
    }

    // -----------------------------------------------------------------------
    // Compiled Generator State-Machine CFG Helpers
    // -----------------------------------------------------------------------

    fn new_gen_block(&mut self) -> u32 {
        let id = self.gen_blocks.len() as u32;
        self.gen_blocks.push(Vec::new());
        id
    }

    fn switch_gen_block(&mut self, bb: u32) {
        self.body.swap_code(&mut self.gen_blocks[self.gen_cur_bb]);
        self.gen_cur_bb = bb as usize;
        self.body.swap_code(&mut self.gen_blocks[self.gen_cur_bb]);
    }

    /// Stores an internal `i32` state value in a non-GC NaN-boxed slot
    /// (`hi32 = TAG_INTERNAL_I32`, `lo32 = v`), preserved across generator suspensions.
    fn emit_slot_i32_set_const(&mut self, slot: u32, v: i32) {
        let off = slot * 8;
        let bits = ((TAG_INTERNAL_I32 as u64) << 32) | (v as u32 as u64);
        self.body.local_get(self.l_faddr);
        self.body.i64_const(bits as i64);
        self.body.i64_store(3, off);
    }

    /// Stores `i32` currently in `val_local` into a non-GC internal `i32` slot.
    fn emit_slot_i32_set_local(&mut self, slot: u32, val_local: u32) {
        let off = slot * 8;
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_local);
        self.body.i32_store(2, off);
        self.body.local_get(self.l_faddr);
        self.body.i32_const(TAG_INTERNAL_I32 as i32);
        self.body.i32_store(2, off + 4);
    }

    /// Pushes the `i32` stored in an internal `i32` slot onto the WASM stack.
    fn emit_slot_i32_get(&mut self, slot: u32) {
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, slot * 8);
    }

    fn emit_gen_save_env(&mut self, slot: u32) {
        let f = self.mc.import_fn("js_rt_env_save_slot", 3, false);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.emit_abs_slot(slot);
        self.body.call(f);
    }

    fn emit_gen_restore_env(&mut self, slot: u32) {
        let f = self.mc.import_fn("js_rt_env_load_slot", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(slot);
        self.body.call(f);
        self.body.local_set(self.l_cur_env);
    }

    fn nearest_gen_unwind_pc(&self) -> u32 {
        for t in self.gen_targets.iter().rev() {
            match *t {
                GenCtrlTarget::Unwind { unwind_pc } => return unwind_pc,
                GenCtrlTarget::FuncExit { exit_pc } => return exit_pc,
                _ => {}
            }
        }
        self.gen_exit_pc
    }

    /// Jumps to generator basic block `target_pc` via the outer `br_table` loop.
    fn emit_gen_goto(&mut self, target_pc: u32) {
        self.body.i32_const(target_pc as i32);
        self.body.local_set(self.l_gen_pc);
        self.body.br(self.wasm_depth);
    }

    /// Suspends the state machine with `val_slot` and sets `resume_pc` for the next resumption.
    fn emit_gen_suspend(&mut self, val_slot: u32, resume_pc: u32, kind: SuspendKind) {
        let f_yield = self.mc.import_fn("js_rt_gen_yield", 8, false);
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.body.local_get(self.l_frame_base);
        self.body.local_get(self.l_gen_num_slots);
        self.body.i32_const(resume_pc as i32);
        self.emit_abs_slot(val_slot);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(kind as i32);
        self.body.call(f_yield);
        // Inline shadow-stack frame exit: `rt.shadow.sp = l_frame_base`.
        self.body.local_get(P_RT);
        self.body.local_get(self.l_frame_base);
        self.body.i32_store(2, 0);
        self.body.i32_const(0);
        self.body.return_op();
    }

    /// Awaits the value in `val_slot`, writing the fulfilled value to `dst` or
    /// unwinding with `ABRUPT_THROW` if the awaited promise rejects.
    fn emit_await_slot(&mut self, val_slot: u32, dst: u32) {
        let resume_bb = self.new_gen_block();
        self.emit_gen_suspend(val_slot, resume_bb, SuspendKind::Await);

        self.switch_gen_block(resume_bb);
        let f_info = self.mc.import_fn("js_rt_gen_resume_info", 3, true);
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.emit_abs_slot(dst);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);

        // kind == 2 => rejected promise (`pending_exception` already set by `js_rt_gen_resume_info`)
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;
    }

    fn add_i32_local(&mut self) -> u32 {
        self.body.add_local(JS_PARAM_COUNT, WasmType::I32)
    }

    fn fresh_jump_id(&mut self) -> i32 {
        let id = self.next_jump_id;
        self.next_jump_id += 1;
        id
    }

    /// Emits the absolute shadow-stack index `frame_base + rel_slot`.
    fn emit_abs_slot(&mut self, rel_slot: u32) {
        self.body.local_get(self.l_frame_base);
        if rel_slot > 0 {
            self.body.i32_const(rel_slot as i32);
            self.body.i32_add();
        }
    }

    /// Emits the linear-memory byte address for absolute shadow-stack slot index on stack.
    fn emit_abs_slot_addr_from_local(&mut self, abs_slot_local: u32) {
        self.body.local_get(self.l_sbase);
        self.body.local_get(abs_slot_local);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
    }

    // Inline 8-byte NaN-boxed slot operations (zero runtime calls!)

    fn emit_const_str(&mut self, s: &str, dst: u32) {
        let idx = self.mc.intern_str_const(s);
        let f = self.mc.import_fn("js_rt_const_str", 4, false);
        self.body.local_get(P_RT);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_const(idx as i32);
        self.emit_abs_slot(dst);
        self.body.call(f);
    }

    fn emit_const_js_str(&mut self, s: &JsString, dst: u32) {
        let idx = self.mc.intern_js_str_const(s);
        let f = self.mc.import_fn("js_rt_const_str", 4, false);
        self.body.local_get(P_RT);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_const(idx as i32);
        self.emit_abs_slot(dst);
        self.body.call(f);
    }

    fn emit_store_undefined(&mut self, rel_slot: u32) {
        self.body.local_get(self.l_faddr);
        self.body.i64_const(V_UNDEFINED as i64);
        self.body.i64_store(3, rel_slot * 8);
    }

    fn emit_store_empty(&mut self, rel_slot: u32) {
        self.body.local_get(self.l_faddr);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_store(3, rel_slot * 8);
    }

    fn emit_store_null(&mut self, rel_slot: u32) {
        self.body.local_get(self.l_faddr);
        self.body.i64_const(V_NULL as i64);
        self.body.i64_store(3, rel_slot * 8);
    }

    fn emit_store_bool(&mut self, rel_slot: u32, v: bool) {
        self.body.local_get(self.l_faddr);
        self.body
            .i64_const(if v { V_BOOL_TRUE } else { V_BOOL_FALSE } as i64);
        self.body.i64_store(3, rel_slot * 8);
    }

    fn emit_store_number(&mut self, rel_slot: u32, n: f64) {
        let bits = JsValue::from_number(n).to_bits();
        self.body.local_get(self.l_faddr);
        self.body.i64_const(bits as i64);
        self.body.i64_store(3, rel_slot * 8);
    }

    fn emit_copy_rel_to_rel(&mut self, src: u32, dst: u32) {
        if src == dst {
            return;
        }
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, src * 8);
        self.body.i64_store(3, dst * 8);
    }

    fn emit_copy_rel_to_abs_param(&mut self, src_rel: u32, dst_abs_param: u32) {
        self.emit_abs_slot_addr_from_local(dst_abs_param);
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, src_rel * 8);
        self.body.i64_store(3, 0);
    }

    fn emit_copy_abs_param_to_rel(&mut self, src_abs_param: u32, dst_rel: u32) {
        self.emit_abs_slot_addr_from_local(src_abs_param);
        self.body.local_set(self.l_tmp_i32_a);
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i64_load(3, 0);
        self.body.i64_store(3, dst_rel * 8);
    }

    /// Pushes `1` onto the WASM stack iff `rel_slot` is `undefined` or `null`, else `0`.
    fn emit_is_nullish_i32(&mut self, rel_slot: u32) {
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, rel_slot * 8 + 4);
        self.body.i32_const(TAG_UNDEFINED as i32);
        self.body.i32_sub();
        self.body.i32_const(1);
        self.body.i32_le_u();
    }

    fn emit_load_arg_into_rel(&mut self, arg_idx: u32, dst_rel: u32) {
        self.body.i32_const(arg_idx as i32);
        self.body.local_get(P_ARGC);
        self.body.i32_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        // abs_slot = P_ARGS + arg_idx
        self.body.local_get(P_ARGS);
        if arg_idx > 0 {
            self.body.i32_const(arg_idx as i32);
            self.body.i32_add();
        }
        self.body.local_set(self.l_tmp_i32_b);
        self.emit_copy_abs_param_to_rel(self.l_tmp_i32_b, dst_rel);
        self.body.else_op();
        self.emit_store_undefined(dst_rel);
        self.body.end();
        self.wasm_depth -= 1;
    }

    // -----------------------------------------------------------------------
    // Control-flow & exception helpers
    // -----------------------------------------------------------------------

    fn nearest_unwind_depth(&self) -> u32 {
        for t in self.targets.iter().rev() {
            match *t {
                CtrlTarget::TryBody { wasm_depth }
                | CtrlTarget::CatchBody { wasm_depth }
                | CtrlTarget::FinallyBody { wasm_depth }
                | CtrlTarget::FuncExit { wasm_depth } => return wasm_depth,
                _ => {}
            }
        }
        0
    }

    /// Checks an `i32` status on top of the WASM stack (`0 = ok`, `!= 0 = throw`).
    fn emit_check_throw(&mut self) {
        self.body.if_void();
        self.wasm_depth += 1;
        if self.is_suspendable() {
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
            let target_pc = self.nearest_gen_unwind_pc();
            self.emit_gen_goto(target_pc);
        } else {
            self.body.i32_const(ABRUPT_THROW);
            self.body.local_set(self.l_abrupt);
            let target = self.nearest_unwind_depth();
            self.body.br(self.wasm_depth - target);
        }
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Inline fast truthiness evaluation pushing `i32` (`0` or `1`) onto WASM stack.
    fn emit_to_bool_i32(&mut self, src_rel: u32) {
        let off = src_rel * 8;
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, off);
        self.body.local_tee(self.l_tmp_i64_a);
        // Fast path 1: Int50 -> truthy iff != 0 (V_INT_BIAS)
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ne();
        self.body.else_op();
        // Fast path 2: V_BOOL_TRUE -> 1
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_BOOL_TRUE as i64);
        self.body.i64_eq();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.i32_const(1);
        self.body.else_op();
        // Fast path 3: f64 -> n != 0.0 && n == n
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.f64_load(3, off);
        self.body.local_tee(self.l_tmp_f64_a);
        self.body.f64_const(0.0);
        self.body.f64_ne();
        self.body.local_get(self.l_tmp_f64_a);
        self.body.local_get(self.l_tmp_f64_a);
        self.body.f64_eq();
        self.body.i32_and();
        self.body.else_op();
        // Fast path 4: UNDEFINED / NULL / FALSE -> 0
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_BOOL_FALSE as i64);
        self.body.i64_le_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.i32_const(0);
        self.body.else_op();
        // Slow path: string / object / symbol
        let f_to_bool = self.mc.import_fn("js_rt_to_bool", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(src_rel);
        self.body.call(f_to_bool);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    // -----------------------------------------------------------------------
    // Scope & Binding Management
    // -----------------------------------------------------------------------

    fn all_envs_snapshot(&self) -> Vec<Vec<EnvVarInfo>> {
        let mut all = self.outer_envs.clone();
        all.extend(self.local_envs.iter().cloned());
        all
    }

    fn push_scope(&mut self, env_vars: Vec<(String, bool)>) -> Option<(usize, u32)> {
        self.push_scope_ex(env_vars, false, false)
    }

    fn push_scope_ex(
        &mut self,
        env_vars: Vec<(String, bool)>,
        force_env: bool,
        is_var_env: bool,
    ) -> Option<(usize, u32)> {
        if env_vars.is_empty() && !force_env {
            self.scopes.push(ScopeFrame {
                vars: HashMap::default(),
                env_idx: None,
                saved_env_local: None,
                saved_env_slot: None,
                env_root_slot: None,
            });
            return None;
        }
        let (saved_env_local, saved_env_slot) = if self.is_suspendable() {
            let slot = self.alloc_slot();
            self.emit_gen_save_env(slot);
            (None, Some(slot))
        } else {
            let saved_env = self.add_i32_local();
            self.body.local_get(self.l_cur_env);
            self.body.local_set(saved_env);
            (Some(saved_env), None)
        };

        let root_slot = self.alloc_slot();
        let n_slots = env_vars.len() as u32;
        let f_env_new = self.mc.import_fn("js_rt_env_new", 4, true);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(n_slots as i32);
        self.emit_abs_slot(root_slot);
        self.body.call(f_env_new);
        self.body.local_set(self.l_cur_env);

        if self.has_direct_eval || force_env {
            let meta_idx = self.mc.intern_env_meta(env_vars.clone());
            let f_meta = self.mc.import_fn("js_rt_env_set_meta", 5, false);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_cur_env);
            self.body.i32_const(self.mc.script_id as i32);
            self.body.i32_const(meta_idx as i32);
            self.body.i32_const(i32::from(is_var_env));
            self.body.call(f_meta);
        }

        let env_idx = self.outer_envs.len() + self.local_envs.len();
        let mut infos = Vec::with_capacity(env_vars.len());
        let mut vars = HashMap::default();
        for (i, (name, is_const)) in env_vars.into_iter().enumerate() {
            infos.push(EnvVarInfo {
                name: name.clone(),
                slot: i as u32,
                is_const,
            });
            vars.insert(
                name,
                VarStorage::Env {
                    env_idx,
                    slot: i as u32,
                    is_const,
                },
            );
        }
        self.local_envs.push(infos);
        self.scopes.push(ScopeFrame {
            vars,
            env_idx: Some(env_idx),
            saved_env_local,
            saved_env_slot,
            env_root_slot: Some(root_slot),
        });
        Some((env_idx, root_slot))
    }

    fn pop_scope(&mut self) {
        if let Some(frame) = self.scopes.pop() {
            if frame.env_idx.is_some() {
                self.local_envs.pop();
            }
            if let Some(slot) = frame.saved_env_slot {
                self.emit_gen_restore_env(slot);
            } else if let Some(saved) = frame.saved_env_local {
                self.body.local_get(saved);
                self.body.local_set(self.l_cur_env);
            }
            if let Some(root_slot) = frame.env_root_slot {
                self.emit_store_undefined(root_slot);
            }
        }
    }

    fn declare_in_current_scope(&mut self, name: String, storage: VarStorage) {
        if let Some(top) = self.scopes.last_mut() {
            top.vars.insert(name, storage);
        }
    }

    fn resolve_var(&self, name: &str) -> Option<VarStorage> {
        for scope in self.scopes.iter().rev() {
            if let Some(s) = scope.vars.get(name) {
                return Some(s.clone());
            }
        }
        // Search outer closure environments (innermost first).
        for (env_idx, layer) in self.outer_envs.iter().enumerate().rev() {
            if let Some(info) = layer.iter().find(|v| v.name == name) {
                return Some(VarStorage::Env {
                    env_idx,
                    slot: info.slot,
                    is_const: info.is_const,
                });
            }
        }
        if let Some(pos) = self.mc.module_imports.iter().position(|n| n == name) {
            return Some(VarStorage::ModuleImport { idx: pos as u32 });
        }
        if let Some(pos) = self.mc.module_ns_imports.iter().position(|n| n == name) {
            return Some(VarStorage::ModuleNamespace { idx: pos as u32 });
        }
        None
    }

    fn env_hops(&self, env_idx: usize) -> u32 {
        let total_envs = self.outer_envs.len() + self.local_envs.len();
        (total_envs - 1 - env_idx) as u32
    }

    fn emit_var_init(&mut self, name: &str, src_rel: u32) -> Result<(), String> {
        let Some(storage) = self.resolve_var(name) else {
            let sym = self.mc.intern_sym(name);
            if self.has_direct_eval || self.is_direct_eval {
                let f = self.mc.import_fn("js_rt_env_or_global_set", 5, true);
                self.body.local_get(P_RT);
                self.body.local_get(self.l_cur_env);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(0);
                self.body.call(f);
                self.emit_check_throw();
                return Ok(());
            }
            // Fallback to global var
            let f = self.mc.import_fn("js_rt_global_var_set", 3, true);
            self.body.local_get(P_RT);
            self.body.i32_const(sym as i32);
            self.emit_abs_slot(src_rel);
            self.body.call(f);
            self.emit_check_throw();
            return Ok(());
        };
        match storage {
            VarStorage::Local { slot, .. } => {
                self.emit_copy_rel_to_rel(src_rel, slot);
            }
            VarStorage::Env { env_idx, slot, .. } => {
                let hops = self.env_hops(env_idx);
                if hops == 0 {
                    let f = self.mc.import_fn("js_rt_env_init", 4, false);
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_cur_env);
                    self.body.i32_const(slot as i32);
                    self.emit_abs_slot(src_rel);
                    self.body.call(f);
                } else {
                    let f = self.mc.import_fn("js_rt_env_set", 6, true);
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_cur_env);
                    self.body.i32_const(hops as i32);
                    self.body.i32_const(slot as i32);
                    self.emit_abs_slot(src_rel);
                    self.body.i32_const(0);
                    self.body.call(f);
                    self.emit_check_throw();
                }
            }
            VarStorage::GlobalLex { sym, is_const } => {
                let f = self.mc.import_fn("js_rt_global_lex_init", 4, false);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(i32::from(is_const));
                self.body.call(f);
            }
            VarStorage::GlobalVar { sym } => {
                let f = self.mc.import_fn("js_rt_global_var_set", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(src_rel);
                self.body.call(f);
                self.emit_check_throw();
            }
            VarStorage::ModuleImport { .. } | VarStorage::ModuleNamespace { .. } => {
                let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                self.body.local_get(P_RT);
                self.body.call(f);
                self.emit_check_throw();
            }
        }
        Ok(())
    }

    fn emit_var_get(&mut self, name: &str, dst_rel: u32) -> Result<(), String> {
        if let Some(storage) = self.resolve_var(name) {
            match storage {
                VarStorage::Local { slot, tdz, .. } => {
                    if tdz {
                        self.body.local_get(self.l_faddr);
                        self.body.i32_load(2, slot * 8 + 4);
                        self.body.i32_const(TAG_EMPTY as i32);
                        self.body.i32_eq();
                        self.body.if_void();
                        self.wasm_depth += 1;
                        let sym = self.mc.intern_sym(name);
                        let f = self.mc.import_fn("js_rt_throw_tdz", 2, true);
                        self.body.local_get(P_RT);
                        self.body.i32_const(sym as i32);
                        self.body.call(f);
                        self.emit_check_throw();
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    self.emit_copy_rel_to_rel(slot, dst_rel);
                }
                VarStorage::Env { env_idx, slot, .. } => {
                    let hops = self.env_hops(env_idx);
                    let f = self.mc.import_fn("js_rt_env_get", 5, true);
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_cur_env);
                    self.body.i32_const(hops as i32);
                    self.body.i32_const(slot as i32);
                    self.emit_abs_slot(dst_rel);
                    self.body.call(f);
                    self.emit_check_throw();
                }
                VarStorage::GlobalLex { sym, .. } | VarStorage::GlobalVar { sym } => {
                    let f = self.mc.import_fn("js_rt_global_get", 3, true);
                    self.body.local_get(P_RT);
                    self.body.i32_const(sym as i32);
                    self.emit_abs_slot(dst_rel);
                    self.body.call(f);
                    self.emit_check_throw();
                }
                VarStorage::ModuleImport { idx } => {
                    let f = self.mc.import_fn("js_rt_module_import_get", 4, true);
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(idx as i32);
                    self.emit_abs_slot(dst_rel);
                    self.body.call(f);
                    self.emit_check_throw();
                }
                VarStorage::ModuleNamespace { idx } => {
                    let f = self.mc.import_fn("js_rt_module_ns_get", 4, false);
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(idx as i32);
                    self.emit_abs_slot(dst_rel);
                    self.body.call(f);
                }
            }
        } else {
            let sym = self.mc.intern_sym(name);
            if self.has_direct_eval || self.is_direct_eval {
                let f = self.mc.import_fn("js_rt_env_or_global_get", 4, true);
                self.body.local_get(P_RT);
                self.body.local_get(self.l_cur_env);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(dst_rel);
                self.body.call(f);
                self.emit_check_throw();
            } else {
                let f = self.mc.import_fn("js_rt_global_get", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(dst_rel);
                self.body.call(f);
                self.emit_check_throw();
            }
        }
        Ok(())
    }

    fn emit_var_set(&mut self, name: &str, src_rel: u32) -> Result<(), String> {
        if let Some(storage) = self.resolve_var(name) {
            match storage {
                VarStorage::Local {
                    slot,
                    is_const,
                    tdz,
                } => {
                    if tdz {
                        self.body.local_get(self.l_faddr);
                        self.body.i32_load(2, slot * 8 + 4);
                        self.body.i32_const(TAG_EMPTY as i32);
                        self.body.i32_eq();
                        self.body.if_void();
                        self.wasm_depth += 1;
                        let sym = self.mc.intern_sym(name);
                        let f = self.mc.import_fn("js_rt_throw_tdz", 2, true);
                        self.body.local_get(P_RT);
                        self.body.i32_const(sym as i32);
                        self.body.call(f);
                        self.emit_check_throw();
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    if is_const {
                        let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                        self.body.local_get(P_RT);
                        self.body.call(f);
                        self.emit_check_throw();
                    } else {
                        self.emit_copy_rel_to_rel(src_rel, slot);
                    }
                }
                VarStorage::Env {
                    env_idx,
                    slot,
                    is_const,
                } => {
                    let hops = self.env_hops(env_idx);
                    let f = self.mc.import_fn("js_rt_env_set", 6, true);
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_cur_env);
                    self.body.i32_const(hops as i32);
                    self.body.i32_const(slot as i32);
                    self.emit_abs_slot(src_rel);
                    self.body.i32_const(i32::from(is_const));
                    self.body.call(f);
                    self.emit_check_throw();
                }
                VarStorage::GlobalLex { sym, .. } | VarStorage::GlobalVar { sym } => {
                    let f = self.mc.import_fn("js_rt_global_set", 4, true);
                    self.body.local_get(P_RT);
                    self.body.i32_const(sym as i32);
                    self.emit_abs_slot(src_rel);
                    self.body.i32_const(i32::from(self.is_strict));
                    self.body.call(f);
                    self.emit_check_throw();
                }
                VarStorage::ModuleImport { .. } | VarStorage::ModuleNamespace { .. } => {
                    let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                    self.body.local_get(P_RT);
                    self.body.call(f);
                    self.emit_check_throw();
                }
            }
        } else {
            let sym = self.mc.intern_sym(name);
            if self.has_direct_eval || self.is_direct_eval {
                let f = self.mc.import_fn("js_rt_env_or_global_set", 5, true);
                self.body.local_get(P_RT);
                self.body.local_get(self.l_cur_env);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(i32::from(self.is_strict));
                self.body.call(f);
                self.emit_check_throw();
            } else {
                let f = self.mc.import_fn("js_rt_global_set", 4, true);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(i32::from(self.is_strict));
                self.body.call(f);
                self.emit_check_throw();
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Function Body Prologue / Epilogue & Compilation
    // -----------------------------------------------------------------------

    fn compile_body(
        &mut self,
        params: &[Pattern],
        rest: Option<&Pattern>,
        stmts: &[Stmt],
        self_expr_name: Option<&str>,
        uses_arguments: bool,
        arrow_uses_this: bool,
    ) -> Result<(), String> {
        // Reserve the prologue placeholder by compiling the body into `self.body`
        // and prepending the exact inline shadow-stack prologue in `finish()`.
        self.ret_tmp_slot = self.alloc_slot();
        if self.is_suspendable() {
            self.gen_this_slot = self.alloc_slot();
            self.gen_abrupt_slot = self.alloc_slot();
            self.gen_exit_pc = self.new_gen_block();
            self.gen_targets.push(GenCtrlTarget::FuncExit {
                exit_pc: self.gen_exit_pc,
            });
            // Block 0: initialize `gen_this_slot` from `GeneratorData.this_val` and abrupt = NORMAL.
            let f_this = self.mc.import_fn("js_rt_gen_get_this", 3, false);
            self.body.local_get(P_RT);
            self.body.local_get(P_THIS);
            self.emit_abs_slot(self.gen_this_slot);
            self.body.call(f_this);
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);
        } else {
            self.body.local_get(P_ENV);
            self.body.local_set(self.l_cur_env);
            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);

            // Outer function exit block (target of `return` and uncaught `throw`).
            self.body.block_void();
            self.wasm_depth += 1;
            self.targets.push(CtrlTarget::FuncExit {
                wasm_depth: self.wasm_depth,
            });
        }

        // Collect all function-scoped variables (params, hoisted `var`, hoisted `function`,
        // optional `arguments`, optional named-fn-expr self binding, optional captured `$this`).
        let mut var_names = Vec::new();
        let mut hoisted_funcs = Vec::new();
        for p in params {
            collect_pattern_names(p, &mut var_names);
        }
        if let Some(r) = rest {
            collect_pattern_names(r, &mut var_names);
        }
        collect_hoisted_vars_in_stmts(stmts, &mut var_names, &mut hoisted_funcs);
        if uses_arguments && !var_names.iter().any(|n| n == "arguments") {
            var_names.push("arguments".to_owned());
        }
        if let Some(sn) = self_expr_name
            && !var_names.iter().any(|n| n == sn)
        {
            var_names.push(sn.to_owned());
        }

        // Deduplicate while preserving order.
        let mut seen = HashSet::default();
        var_names.retain(|n| seen.insert(n.clone()));

        // Top-level script lexical declarations (`let`/`const`/`class`) live in `global_lex`
        // so REPL lines share top-level `let`/`const` state.
        let top_lex = collect_block_lex_names(stmts);

        // Partition function-scope bindings into captured (JsEnv) vs non-captured (ShadowStack).
        let is_direct_eval_sloppy = self.is_direct_eval && !self.is_strict;
        let capture_new_target = !self.is_arrow
            && !self.is_script
            && !self.is_direct_eval
            && self.captured_names.contains("$new_target");
        let mut env_vars: Vec<(String, bool)> = Vec::new();
        if arrow_uses_this && !self.is_arrow {
            env_vars.push(("$this".to_owned(), false));
        }
        if capture_new_target {
            env_vars.push(("$new_target".to_owned(), false));
        }
        if !self.is_script {
            if !is_direct_eval_sloppy {
                for n in &var_names {
                    if self.needs_env_capture(n) {
                        let is_const = self_expr_name == Some(n.as_str())
                            && !params.iter().any(|p| {
                                let mut pn = Vec::new();
                                collect_pattern_names(p, &mut pn);
                                pn.contains(n)
                            });
                        env_vars.push((n.clone(), is_const));
                    }
                }
            }
            for (n, is_const, is_fn) in &top_lex {
                if !*is_fn && self.needs_env_capture(n) && !env_vars.iter().any(|(e, _)| e == n) {
                    env_vars.push((n.clone(), *is_const));
                }
            }
        }

        let force_env = self.has_direct_eval && !self.is_script && !is_direct_eval_sloppy;
        let is_var_env = !self.is_script && !is_direct_eval_sloppy;
        self.push_scope_ex(env_vars, force_env, is_var_env);

        // Bind captured `$this` if any inner arrow function uses `this`.
        let mut func_this_env_local: Option<u32> = None;
        if arrow_uses_this && !self.is_arrow {
            let tmp = self.alloc_slot();
            if self.is_suspendable() {
                self.emit_copy_rel_to_rel(self.gen_this_slot, tmp);
            } else {
                self.emit_copy_abs_param_to_rel(P_THIS, tmp);
            }
            self.emit_var_init("$this", tmp)?;
            self.uses_captured_this = true;
            if !self.is_script && !self.is_direct_eval && !self.is_suspendable() {
                let loc = self.body.add_local(JS_PARAM_COUNT, WasmType::I32);
                self.body.local_get(self.l_cur_env);
                self.body.local_set(loc);
                func_this_env_local = Some(loc);
            }
        } else if self.is_arrow && self.resolve_var("$this").is_some() {
            self.uses_captured_this = true;
        }

        // Bind captured `$new_target` if any inner arrow function uses `new.target`.
        // Generators, async functions, and async generators are never constructible,
        // so their `new.target` is always `undefined` (even when resumed inside a constructor).
        if capture_new_target {
            let tmp = self.alloc_slot();
            if self.is_suspendable() {
                self.emit_store_undefined(tmp);
            } else {
                let f_nt = self.mc.import_fn("js_rt_get_new_target", 2, false);
                self.body.local_get(P_RT);
                self.emit_abs_slot(tmp);
                self.body.call(f_nt);
            }
            self.emit_var_init("$new_target", tmp)?;
        }

        // Base class constructor: initialize instance fields & private brands on `this`
        // before parameter defaults and constructor body per ECMA-262 [[Construct]].
        if self.base_ctor_init_fields && self.resolve_var("\0init_fields").is_some() {
            let init_fn_slot = self.alloc_slot();
            let this_copy = self.alloc_slot();
            let dummy_dst = self.alloc_slot();
            self.emit_var_get("\0init_fields", init_fn_slot)?;
            self.emit_copy_abs_param_to_rel(P_THIS, this_copy);
            self.emit_is_nullish_i32(init_fn_slot);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_call = self.mc.import_fn("js_rt_call", 6, true);
            self.body.local_get(P_RT);
            self.emit_abs_slot(init_fn_slot);
            self.emit_abs_slot(this_copy);
            self.emit_abs_slot(dummy_dst);
            self.body.i32_const(0);
            self.emit_abs_slot(dummy_dst);
            self.body.call(f_call);
            self.emit_check_throw();
            self.body.end();
            self.wasm_depth -= 1;
        }

        // Allocate remaining non-captured function bindings.
        let has_param_defaults = params.iter().any(pattern_has_default);
        let mut param_names_set = HashSet::default();
        if has_param_defaults {
            let mut pnames = Vec::new();
            for p in params {
                collect_pattern_names(p, &mut pnames);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, &mut pnames);
            }
            param_names_set.extend(pnames);
        }
        for n in &var_names {
            if is_direct_eval_sloppy {
                if self.resolve_var(n).is_none() {
                    let sym = self.mc.intern_sym(n);
                    let f = self.mc.import_fn("js_rt_env_add_var", 3, false);
                    self.body.local_get(P_RT);
                    self.body.local_get(P_ENV);
                    self.body.i32_const(sym as i32);
                    self.body.call(f);
                }
                continue;
            }
            let is_tdz_param = param_names_set.contains(n);
            if self.scopes.last().unwrap().vars.contains_key(n) {
                // Already in JsEnv; keep default-bearing params in TDZ until bound left-to-right.
                if !is_tdz_param {
                    let tmp = self.alloc_slot();
                    self.emit_store_undefined(tmp);
                    self.emit_var_init(n, tmp)?;
                }
                continue;
            }
            if self.is_script {
                let sym = self.mc.intern_sym(n);
                let f = self.mc.import_fn("js_rt_global_var_decl", 2, false);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.body.call(f);
                self.declare_in_current_scope(n.clone(), VarStorage::GlobalVar { sym });
            } else {
                let slot = self.alloc_slot();
                if is_tdz_param {
                    self.emit_store_empty(slot);
                } else {
                    self.emit_store_undefined(slot);
                }
                let shadowed_by_param = params.iter().any(|p| {
                    let mut pn = Vec::new();
                    collect_pattern_names(p, &mut pn);
                    pn.contains(n)
                });
                let is_const =
                    self_expr_name == Some(n.as_str()) && !shadowed_by_param && self.is_strict;
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::Local {
                        slot,
                        is_const,
                        tdz: is_tdz_param,
                    },
                );
            }
        }

        // Allocate top-level lexical bindings (`let`/`const`/`class`) in TDZ.
        let mut lex_seen = HashSet::default();
        for (n, is_const, is_fn) in &top_lex {
            if *is_fn {
                continue;
            }
            if !lex_seen.insert(n.clone()) {
                return Err(format!(
                    "SyntaxError: Identifier '{n}' has already been declared"
                ));
            }
            if self.is_script {
                let sym = self.mc.intern_sym(n);
                let f = self.mc.import_fn("js_rt_global_lex_decl", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.body.i32_const(i32::from(*is_const));
                self.body.call(f);
                self.emit_check_throw();
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::GlobalLex {
                        sym,
                        is_const: *is_const,
                    },
                );
            } else if !self.scopes.last().unwrap().vars.contains_key(n) {
                let slot = self.alloc_slot();
                self.emit_store_empty(slot);
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::Local {
                        slot,
                        is_const: *is_const,
                        tdz: true,
                    },
                );
            }
        }

        // Initialize named function expression self-binding before params (so params can shadow it).
        if let Some(sn) = self_expr_name {
            let tmp = self.alloc_slot();
            let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
            self.body.local_get(P_RT);
            self.body.i32_const(self.mc.script_id as i32);
            self.body.i32_const(self.fn_idx as i32);
            self.body.local_get(P_ENV);
            self.emit_abs_slot(tmp);
            self.body.call(f_mk);
            self.emit_var_init(sn, tmp)?;
        }

        // Initialize `arguments` object if referenced.
        if uses_arguments {
            let tmp = self.alloc_slot();
            let f_args = self.mc.import_fn("js_rt_make_arguments", 4, false);
            self.body.local_get(P_RT);
            self.body.local_get(P_ARGS);
            self.body.local_get(P_ARGC);
            self.emit_abs_slot(tmp);
            self.body.call(f_args);
            self.emit_var_init("arguments", tmp)?;
        }

        // Bind formal parameters and optional rest parameter.
        let param_tmp = self.alloc_slot();
        for (idx, pat) in params.iter().enumerate() {
            self.emit_load_arg_into_rel(idx as u32, param_tmp);
            self.compile_pattern_bind(pat, param_tmp, true)?;
        }
        if let Some(rest_pat) = rest {
            let f_rest = self.mc.import_fn("js_rt_args_rest", 5, false);
            self.body.local_get(P_RT);
            self.body.local_get(P_ARGS);
            self.body.local_get(P_ARGC);
            self.body.i32_const(params.len() as i32);
            self.emit_abs_slot(param_tmp);
            self.body.call(f_rest);
            self.compile_pattern_bind(rest_pat, param_tmp, true)?;
        }

        // Hoist top-level `function` declarations before executing body statements!
        for hf in &hoisted_funcs {
            if let Some(name) = &hf.name {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self
                    .mc
                    .compile_nested_function(hf, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        // ECMA-262 15.5.4 / 15.6.4: suspend generators at `SuspendedStart` right after
        // synchronous formal-parameter binding, before executing any body statement.
        if self.is_generator {
            let body_start_bb = self.new_gen_block();
            let dummy = self.alloc_slot();
            self.emit_store_undefined(dummy);
            self.emit_gen_suspend(dummy, body_start_bb, SuspendKind::InitialStart);
            self.switch_gen_block(body_start_bb);
        }

        // Emit body statements.
        for s in stmts {
            self.compile_stmt(s)?;
        }

        self.pop_scope();
        if self.is_suspendable() {
            self.gen_targets.pop();
            // Normal fallthrough completes the generator with `undefined`.
            self.emit_store_undefined(self.ret_tmp_slot);
            self.emit_gen_goto(self.gen_exit_pc);

            // Emit the generator exit block (`gen_exit_pc`).
            self.switch_gen_block(self.gen_exit_pc);
            let f_complete = self.mc.import_fn("js_rt_gen_complete", 3, false);
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_frame_base);
            self.body.i32_store(2, 0);
            self.body.i32_const(1);
            self.body.return_op();
            self.body.end();

            // If we fell through normally without `return`, `ret_tmp_slot` is `undefined`.
            self.body.local_get(P_RT);
            self.body.local_get(P_THIS);
            self.emit_abs_slot(self.ret_tmp_slot);
            self.body.call(f_complete);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_frame_base);
            self.body.i32_store(2, 0);
            self.body.i32_const(0);
            self.body.return_op();
            return Ok(());
        }

        self.targets.pop();
        self.body.end(); // FuncExit block
        self.wasm_depth -= 1;

        // If this non-arrow function captured `$this` for inner arrows (e.g. `() => super()`
        // inside a derived constructor), sync `$this` back to `P_THIS` on non-throw exit so
        // `construct_compiled` observes any object returned by `super()`.
        if let Some(env_loc) = func_this_env_local {
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_ne();
            self.body.if_void();
            let sync_slot = self.alloc_slot();
            let f_get = self.mc.import_fn("js_rt_env_get", 5, true);
            self.body.local_get(P_RT);
            self.body.local_get(env_loc);
            self.body.i32_const(0); // hops = 0
            self.body.i32_const(0); // `$this` is always slot 0 of the function env
            self.emit_abs_slot(sync_slot);
            self.body.call(f_get);
            self.body.op(0x1A); // drop
            self.emit_copy_rel_to_abs_param(sync_slot, P_THIS);
            self.body.end();
        }

        // Copy staged `return` value into `P_RET` ONLY when the function exited via `return`,
        // preventing `finally` overrides (`break`/`continue`/`throw`) from leaking stale values.
        if !self.is_script && !self.is_direct_eval {
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_RETURN);
            self.body.i32_eq();
            self.body.if_void();
            self.emit_copy_rel_to_abs_param(self.ret_tmp_slot, P_RET);
            self.body.end();
        }

        // Inline epilogue: `rt.shadow.sp = l_frame_base`, return `abrupt == ABRUPT_THROW ? 1 : 0`.
        self.body.local_get(P_RT);
        self.body.local_get(self.l_frame_base);
        self.body.i32_store(2, 0);

        self.body.local_get(self.l_abrupt);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();

        Ok(())
    }

    /// Prepends the exact inline shadow-stack frame prologue using `self.max_slots`.
    fn finish(self) -> Result<FuncBody, String> {
        if self.is_suspendable() {
            return self.finish_generator();
        }
        let mut full = FuncBody::new();
        // Recreate exact same local declarations in identical order!
        let l_frame_base = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_sbase = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_faddr = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let _l_cur_env = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let _l_abrupt = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_tmp_i32_a = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let l_tmp_i32_b = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let _l_tmp_i64_a = full.add_local(JS_PARAM_COUNT, WasmType::I64);
        let _l_tmp_i64_b = full.add_local(JS_PARAM_COUNT, WasmType::I64);
        let _l_tmp_f64_a = full.add_local(JS_PARAM_COUNT, WasmType::F64);
        let _l_gen_pc = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        let _l_gen_num_slots = full.add_local(JS_PARAM_COUNT, WasmType::I32);
        // Any extra i32 locals added during body compilation:
        let body_encoded = self.body.encode();

        let f_overflow = self.mc.import_fn("js_rt_stack_overflow", 1, false);
        let num_slots = self.max_slots.max(1);
        emit_inline_frame_enter(
            &mut full,
            f_overflow,
            num_slots,
            l_frame_base,
            l_sbase,
            l_faddr,
            l_tmp_i32_a,
            l_tmp_i32_b,
        );

        // Splice prologue before `self.body` preserving all extra locals from `self.body`.
        Ok(splice_prologue_and_body(full, body_encoded))
    }

    /// Assembles a compiled ES6 Generator state machine as a `loop` + `br_table`
    /// basic-block dispatcher with shadow-frame snapshot/restore prologue.
    fn finish_generator(mut self) -> Result<FuncBody, String> {
        // Flush active basic block back into `self.gen_blocks`.
        self.body.swap_code(&mut self.gen_blocks[self.gen_cur_bb]);
        let n = self.gen_blocks.len();
        if n > 900 {
            return Err("SyntaxError: generator or async function too complex".to_owned());
        }

        let f_overflow = self.mc.import_fn("js_rt_stack_overflow", 1, false);
        let f_gen_enter = self.mc.import_fn("js_rt_gen_enter", 4, true);
        let f_gen_env = self.mc.import_fn("js_rt_gen_saved_env", 2, true);

        let num_slots = self.max_slots.max(1);
        // Assemble directly into `self.body` (which already carries all local declarations!).
        self.body.i32_const(num_slots as i32);
        self.body.local_set(self.l_gen_num_slots);

        emit_inline_frame_enter(
            &mut self.body,
            f_overflow,
            num_slots,
            self.l_frame_base,
            self.l_sbase,
            self.l_faddr,
            self.l_tmp_i32_a,
            self.l_tmp_i32_b,
        );

        // pc = js_rt_gen_enter(rt, gen_slot, f_base, num_slots)
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.body.local_get(self.l_frame_base);
        self.body.local_get(self.l_gen_num_slots);
        self.body.call(f_gen_enter);
        self.body.local_set(self.l_gen_pc);

        // Restore `l_cur_env`: on resume (`pc > 0`) load saved env, on initial start use `P_ENV`.
        self.body.local_get(self.l_gen_pc);
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.body.call(f_gen_env);
        self.body.local_set(self.l_cur_env);
        self.body.else_op();
        self.body.local_get(P_ENV);
        self.body.local_set(self.l_cur_env);
        self.body.end();

        // Emit `loop $dispatch { block $step { block $b_{n-1} ... block $b_0 { br_table } end ... } end br 0 } end`.
        self.body.loop_void();
        self.body.block_void(); // $step
        for _ in 0..n {
            self.body.block_void();
        }
        let targets: Vec<u32> = (0..n as u32).collect();
        let default_target = (n - 1) as u32;
        self.body.local_get(self.l_gen_pc);
        self.body.br_table(&targets, default_target);
        for (k, block_code) in self.gen_blocks.iter().enumerate() {
            self.body.end(); // ends $b_k
            self.body.block_void(); // $bb_k (depth 0 inside block_code)
            self.body.append_raw(block_code);
            self.body.end(); // ends $bb_k
            // Jump to end of $step -> loops to $dispatch.
            self.body.br((n - 1 - k) as u32);
        }
        self.body.end(); // ends $step
        self.body.br(0); // back to $dispatch
        self.body.end(); // ends $dispatch
        self.body.i32_const(0);
        Ok(self.body)
    }

    // -----------------------------------------------------------------------
    // Statement Compilation
    // -----------------------------------------------------------------------

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        let mark = self.save_temps();
        let res = self.compile_stmt_inner(stmt);
        self.restore_temps(mark);
        res
    }

    fn compile_stmt_inner(&mut self, stmt: &Stmt) -> Result<(), String> {
        if self.is_suspendable() {
            return self.compile_gen_stmt_inner(stmt);
        }
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::FuncDecl(_) => {
                // Already hoisted in function/block prologue!
                Ok(())
            }
            Stmt::Expr(expr) => {
                let dst = self.alloc_slot();
                self.compile_expr(expr, dst)?;
                if self.is_script || self.is_direct_eval {
                    self.emit_copy_rel_to_abs_param(dst, P_RET);
                }
                Ok(())
            }
            Stmt::Block(stmts) => self.compile_block_stmts(stmts),
            Stmt::VarDecl { kind, decls } => self.compile_var_decl(*kind, decls),
            Stmt::If { test, cons, alt } => {
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.compile_stmt(cons)?;
                if let Some(alt_stmt) = alt {
                    self.body.else_op();
                    self.compile_stmt(alt_stmt)?;
                }
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            Stmt::While { test, body } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env = self.add_i32_local();
                self.body.local_get(self.l_cur_env);
                self.body.local_set(saved_env);

                self.body.block_void(); // break target
                self.wasm_depth += 1;
                let break_depth = self.wasm_depth;

                self.body.loop_void(); // loop header
                self.wasm_depth += 1;
                let loop_depth = self.wasm_depth;

                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.i32_eqz();
                self.body.br_if(self.wasm_depth - break_depth);

                self.body.block_void(); // continue target
                self.wasm_depth += 1;
                let continue_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::Loop {
                    label,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                });

                self.compile_stmt(body)?;

                self.targets.pop();
                self.body.end(); // continue block
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);

                self.body.br(self.wasm_depth - loop_depth);
                self.body.end(); // loop
                self.wasm_depth -= 1;
                self.body.end(); // break block
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);
                Ok(())
            }
            Stmt::DoWhile { body, test } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env = self.add_i32_local();
                self.body.local_get(self.l_cur_env);
                self.body.local_set(saved_env);

                self.body.block_void();
                self.wasm_depth += 1;
                let break_depth = self.wasm_depth;

                self.body.loop_void();
                self.wasm_depth += 1;
                let loop_depth = self.wasm_depth;

                self.body.block_void();
                self.wasm_depth += 1;
                let continue_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::Loop {
                    label,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                });

                self.compile_stmt(body)?;

                self.targets.pop();
                self.body.end();
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);

                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.br_if(self.wasm_depth - loop_depth);

                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);
                Ok(())
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => self.compile_for(init.as_deref(), test.as_deref(), update.as_deref(), body),
            Stmt::ForIn { left, right, body } => self.compile_for_in(left, right, body),
            Stmt::ForOf {
                left,
                right,
                body,
                is_await,
            } => {
                if *is_await {
                    return Err(
                        "SyntaxError: for await...of is only valid in async functions".to_owned(),
                    );
                }
                self.compile_for_of(left, right, body)
            }
            Stmt::Switch { disc, cases } => self.compile_switch(disc, cases),
            Stmt::Labeled { label, body } => {
                if matches!(
                    body.as_ref(),
                    Stmt::While { .. }
                        | Stmt::DoWhile { .. }
                        | Stmt::For { .. }
                        | Stmt::ForIn { .. }
                        | Stmt::ForOf { .. }
                        | Stmt::Switch { .. }
                ) {
                    self.pending_label = Some(label.clone());
                    let res = self.compile_stmt(body);
                    self.pending_label = None;
                    res
                } else {
                    let break_id = self.fresh_jump_id();
                    let saved_env = self.add_i32_local();
                    self.body.local_get(self.l_cur_env);
                    self.body.local_set(saved_env);
                    self.body.block_void();
                    self.wasm_depth += 1;
                    let break_depth = self.wasm_depth;
                    self.targets.push(CtrlTarget::LabeledBlock {
                        label: label.clone(),
                        break_depth,
                        break_id,
                    });
                    let res = self.compile_stmt(body);
                    self.targets.pop();
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.local_get(saved_env);
                    self.body.local_set(self.l_cur_env);
                    res
                }
            }
            Stmt::Break(label) => self.compile_break_continue(label.as_deref(), true),
            Stmt::Continue(label) => self.compile_break_continue(label.as_deref(), false),
            Stmt::Return(arg) => {
                if let Some(expr) = arg {
                    self.compile_expr(expr, self.ret_tmp_slot)?;
                } else {
                    self.emit_store_undefined(self.ret_tmp_slot);
                }
                self.body.i32_const(ABRUPT_RETURN);
                self.body.local_set(self.l_abrupt);
                let target = self.nearest_unwind_depth();
                self.body.br(self.wasm_depth - target);
                Ok(())
            }
            Stmt::Throw(expr) => {
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                let f = self.mc.import_fn("js_rt_throw", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(tmp);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => self.compile_try(body, catch.as_ref(), finally.as_deref()),
            Stmt::ClassDecl(class) => {
                let tmp = self.alloc_slot();
                self.compile_class(class, tmp)?;
                if let Some(name) = &class.name {
                    self.emit_var_init(name, tmp)?;
                }
                Ok(())
            }
            Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => Ok(()),
            Stmt::ExportNamed { decl, .. } => {
                if let Some(d) = decl {
                    self.compile_stmt(d)?;
                }
                Ok(())
            }
            Stmt::ExportDefault(kind) => match kind.as_ref() {
                ExportDefaultKind::Func(f) => {
                    if f.name.is_some() {
                        // Already hoisted in `compile_module_init_funcs`!
                        Ok(())
                    } else {
                        let tmp = self.alloc_slot();
                        let env_snap = self.all_envs_snapshot();
                        let child = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                        let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                        self.body.local_get(P_RT);
                        self.body.i32_const(self.mc.script_id as i32);
                        self.body.i32_const(child as i32);
                        self.body.local_get(self.l_cur_env);
                        self.emit_abs_slot(tmp);
                        self.body.call(f_mk);
                        self.emit_var_init("*default*", tmp)
                    }
                }
                ExportDefaultKind::Class(c) => {
                    let tmp = self.alloc_slot();
                    self.compile_class(c, tmp)?;
                    let target = c.name.as_deref().unwrap_or("*default*");
                    self.emit_var_init(target, tmp)
                }
                ExportDefaultKind::Expr(e) => {
                    let tmp = self.alloc_slot();
                    self.compile_expr(e, tmp)?;
                    self.emit_var_init("*default*", tmp)
                }
            },
        }
    }

    fn compile_block_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let lex = collect_block_lex_names(stmts);
        let mut lex_seen = HashSet::default();
        let mut env_vars = Vec::new();
        for (n, is_const, _) in &lex {
            if !lex_seen.insert(n.clone()) {
                return Err(format!(
                    "SyntaxError: Identifier '{n}' has already been declared"
                ));
            }
            if self.needs_env_capture(n) {
                env_vars.push((n.clone(), *is_const));
            }
        }
        self.push_scope(env_vars);

        for (n, is_const, is_fn) in &lex {
            if self.scopes.last().unwrap().vars.contains_key(n) {
                continue;
            }
            let slot = self.alloc_slot();
            if *is_fn {
                self.emit_store_undefined(slot);
            } else {
                self.emit_store_empty(slot);
            }
            self.declare_in_current_scope(
                n.clone(),
                VarStorage::Local {
                    slot,
                    is_const: *is_const,
                    tdz: !*is_fn,
                },
            );
        }

        // Hoist block-level function declarations inside the block scope.
        for s in stmts {
            if let Stmt::FuncDecl(f) = s
                && let Some(name) = &f.name
            {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        for s in stmts {
            self.compile_stmt(s)?;
        }
        self.pop_scope();
        Ok(())
    }

    fn compile_var_decl(&mut self, kind: VarKind, decls: &[VarDeclarator]) -> Result<(), String> {
        let tmp = self.alloc_slot();
        for d in decls {
            if let Some(init) = &d.init {
                if let Pattern::Ident(name) = &d.pat {
                    self.compile_expr_named(init, tmp, name)?;
                } else {
                    self.compile_expr(init, tmp)?;
                }
                self.compile_pattern_bind(&d.pat, tmp, true)?;
            } else if kind == VarKind::Let {
                self.emit_store_undefined(tmp);
                self.compile_pattern_bind(&d.pat, tmp, true)?;
            }
        }
        Ok(())
    }

    fn compile_for(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let mut env_root_for_clone = None;
        let has_lex_init = matches!(init, Some(ForInit::Var(VarKind::Let | VarKind::Const, _)));
        if let Some(ForInit::Var(kind @ (VarKind::Let | VarKind::Const), decls)) = init {
            let mut names = Vec::new();
            for d in decls {
                collect_pattern_names(&d.pat, &mut names);
            }
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            if let Some((_, root_slot)) = self.push_scope(env_vars) {
                env_root_for_clone = Some(root_slot);
            }
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_var_decl(*kind, decls)?;
        } else if let Some(ForInit::Var(VarKind::Var, decls)) = init {
            self.compile_var_decl(VarKind::Var, decls)?;
        } else if let Some(ForInit::Expr(e)) = init {
            let tmp = self.alloc_slot();
            self.compile_expr(e, tmp)?;
        }

        let saved_loop_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_loop_env);

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // Snapshot iteration env (may have been cloned on prior iteration) so
        // `continue` past inner block scopes restores the exact iteration env!
        let iter_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(iter_env);

        if let Some(t) = test {
            let cond = self.alloc_slot();
            self.compile_expr(t, cond)?;
            self.emit_to_bool_i32(cond);
            self.body.i32_eqz();
            self.body.br_if(self.wasm_depth - break_depth);
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(iter_env);
        self.body.local_set(self.l_cur_env);

        // Per-iteration env clone BEFORE update so closures captured during this
        // iteration keep this iteration's binding values (ES6 14.7.4.3).
        if let Some(root_slot) = env_root_for_clone {
            let f_clone = self.mc.import_fn("js_rt_env_clone", 3, true);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_cur_env);
            self.emit_abs_slot(root_slot);
            self.body.call(f_clone);
            self.body.local_set(self.l_cur_env);
        }

        if let Some(u) = update {
            let tmp = self.alloc_slot();
            self.compile_expr(u, tmp)?;
        }

        self.body.br(self.wasm_depth - loop_depth);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(saved_loop_env);
        self.body.local_set(self.l_cur_env);

        if has_lex_init {
            self.pop_scope();
        }
        Ok(())
    }

    fn compile_for_in(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let arr_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_iter = self.mc.import_fn("js_rt_for_in_keys", 3, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_iter);
        self.emit_check_throw();

        let l_len = self.add_i32_local();
        let l_idx = self.add_i32_local();
        let f_len = self.mc.import_fn("js_rt_array_len", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_len);
        self.body.local_set(l_len);
        self.body.i32_const(0);
        self.body.local_set(l_idx);

        let saved_outer_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_outer_env);

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // if (idx >= len) break;
        self.body.local_get(l_idx);
        self.body.local_get(l_len);
        self.body.i32_lt_u();
        self.body.i32_eqz();
        self.body.br_if(self.wasm_depth - break_depth);

        let f_get = self.mc.import_fn("js_rt_array_get_unchecked", 4, false);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.local_get(l_idx);
        self.emit_abs_slot(item_slot);
        self.body.call(f_get);

        // Fresh lexical scope per iteration for `for (let/const x of/in ...)`!
        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        if has_lex {
            self.pop_scope();
        }
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);

        self.body.local_get(l_idx);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.local_set(l_idx);
        self.body.br(self.wasm_depth - loop_depth);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Restore outer env even when `break` exited past an iteration or inner block `JsEnv`!
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);
        Ok(())
    }

    fn compile_for_of(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_fn("js_rt_iter_open", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        let l_iter_open = self.add_i32_local();
        let l_step_status = self.add_i32_local();
        self.body.i32_const(1);
        self.body.local_set(l_iter_open);

        let saved_outer_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_outer_env);

        // Outer unwind block intercepts any return, throw, or outer-label jump so `IteratorClose` runs.
        self.body.block_void();
        self.wasm_depth += 1;
        let unwind_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::TryBody {
            wasm_depth: unwind_depth,
        });

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // Step iterator: 0 = value, 1 = done, 2 = next() threw (do NOT close iterator).
        let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_step);
        self.body.local_set(l_step_status);

        // status != 0 => iterator is no longer open
        self.body.local_get(l_step_status);
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(0);
        self.body.local_set(l_iter_open);
        // status == 2 => throw without closing
        self.body.local_get(l_step_status);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        self.body.br(self.wasm_depth - unwind_depth);
        self.body.end();
        self.wasm_depth -= 1;
        // status == 1 => normal completion
        self.body.br(self.wasm_depth - break_depth);
        self.body.end();
        self.wasm_depth -= 1;

        // Fresh lexical scope per iteration for `for (let/const x of ...)`.
        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        if has_lex {
            self.pop_scope();
        }
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);
        self.body.br(self.wasm_depth - loop_depth);

        self.body.end(); // end loop
        self.wasm_depth -= 1;
        self.body.end(); // end break_block
        self.wasm_depth -= 1;

        self.targets.pop(); // pop TryBody
        self.body.end(); // end unwind_depth
        self.wasm_depth -= 1;

        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);

        self.emit_iter_close_if_open(iter_slot, l_iter_open);
        self.emit_propagate_abrupt();
        Ok(())
    }

    fn emit_iter_close_if_open(&mut self, iter_slot: u32, l_iter_open: u32) {
        let l_is_throw = self.add_i32_local();
        let l_close_status = self.add_i32_local();
        let f_close = self.mc.import_fn("js_rt_iter_close", 3, true);

        self.body.local_get(l_iter_open);
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_abrupt);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(l_is_throw);

        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.body.local_get(l_is_throw);
        self.body.call(f_close);
        self.body.local_set(l_close_status);

        // If iterator.return() threw during a non-throw exit (e.g. break/return),
        // convert abrupt completion to ABRUPT_THROW.
        self.body.local_get(l_is_throw);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(l_close_status);
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        self.body.end();
        self.wasm_depth -= 1;
    }

    fn emit_propagate_abrupt(&mut self) {
        self.body.local_get(self.l_abrupt);
        self.body.if_void();
        self.wasm_depth += 1;

        let mut outer_unwind = 0u32;
        let mut direct_jumps: Vec<(i32, u32)> = Vec::new();
        for t in self.targets.iter().rev() {
            match *t {
                CtrlTarget::TryBody { wasm_depth }
                | CtrlTarget::CatchBody { wasm_depth }
                | CtrlTarget::FinallyBody { wasm_depth }
                | CtrlTarget::FuncExit { wasm_depth } => {
                    outer_unwind = wasm_depth;
                    break;
                }
                CtrlTarget::Loop {
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_depth));
                    direct_jumps.push((continue_id, continue_depth));
                }
                CtrlTarget::Switch {
                    break_depth,
                    break_id,
                    ..
                }
                | CtrlTarget::LabeledBlock {
                    break_depth,
                    break_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_depth));
                }
            }
        }
        for (jid, jdepth) in direct_jumps {
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(jid);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);
            self.body.br(self.wasm_depth - jdepth);
            self.body.end();
            self.wasm_depth -= 1;
        }
        self.body.br(self.wasm_depth - outer_unwind);
        self.body.end();
        self.wasm_depth -= 1;
    }

    fn compile_switch(&mut self, disc: &Expr, cases: &[SwitchCase]) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let disc_slot = self.alloc_slot();
        self.compile_expr(disc, disc_slot)?;

        // Match flag: 0 = searching, 1 = matched (fallthrough active).
        let l_matched = self.add_i32_local();
        self.body.i32_const(0);
        self.body.local_set(l_matched);

        // Create single lexical scope shared across all `case`/`default` clauses (ECMA-262 14.12.2).
        let mut all_case_stmts: Vec<&Stmt> = Vec::new();
        for c in cases {
            for s in &c.body {
                all_case_stmts.push(s);
            }
        }
        let mut lex = Vec::new();
        for c in cases {
            lex.extend(collect_block_lex_names(&c.body));
        }
        let mut lex_seen = HashSet::default();
        let mut env_vars = Vec::new();
        for (n, is_const, _) in &lex {
            if !lex_seen.insert(n.clone()) {
                return Err(format!(
                    "SyntaxError: Identifier '{n}' has already been declared"
                ));
            }
            if self.needs_env_capture(n) {
                env_vars.push((n.clone(), *is_const));
            }
        }
        let saved_switch_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_switch_env);
        self.push_scope(env_vars);
        for (n, is_const, is_fn) in &lex {
            if self.scopes.last().unwrap().vars.contains_key(n) {
                continue;
            }
            let slot = self.alloc_slot();
            if *is_fn {
                self.emit_store_undefined(slot);
            } else {
                self.emit_store_empty(slot);
            }
            self.declare_in_current_scope(
                n.clone(),
                VarStorage::Local {
                    slot,
                    is_const: *is_const,
                    tdz: !*is_fn,
                },
            );
        }
        for s in all_case_stmts {
            if let Stmt::FuncDecl(f) = s
                && let Some(name) = &f.name
            {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        // Two-pass evaluation: first locate matching case index (ECMA-262 evaluates case tests in order,
        // falling back to `default` only if NO case strictly matched).
        let l_target_case = self.add_i32_local();
        let default_pos = cases.iter().position(|c| c.test.is_none());
        self.body.i32_const(default_pos.map_or(-1, |i| i as i32));
        self.body.local_set(l_target_case);

        let test_slot = self.alloc_slot();
        let cmp_slot = self.alloc_slot();
        self.body.block_void();
        self.wasm_depth += 1;
        let find_done = self.wasm_depth;
        for (i, c) in cases.iter().enumerate() {
            if let Some(test_expr) = &c.test {
                self.compile_expr(test_expr, test_slot)?;
                self.emit_binop(BinOp::StrictEq, disc_slot, test_slot, cmp_slot)?;
                self.emit_to_bool_i32(cmp_slot);
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.i32_const(i as i32);
                self.body.local_set(l_target_case);
                self.body.br(self.wasm_depth - find_done);
                self.body.end();
                self.wasm_depth -= 1;
            }
        }
        self.body.end();
        self.wasm_depth -= 1;

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Switch {
            label,
            break_depth,
            break_id,
        });

        for (i, c) in cases.iter().enumerate() {
            self.body.local_get(l_matched);
            self.body.local_get(l_target_case);
            self.body.i32_const(i as i32);
            self.body.i32_eq();
            self.body.i32_or();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.i32_const(1);
            self.body.local_set(l_matched);
            for s in &c.body {
                self.compile_stmt(s)?;
            }
            self.body.end();
            self.wasm_depth -= 1;
        }

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.pop_scope();
        self.body.local_get(saved_switch_env);
        self.body.local_set(self.l_cur_env);
        Ok(())
    }

    fn compile_break_continue(
        &mut self,
        label: Option<&str>,
        is_break: bool,
    ) -> Result<(), String> {
        let mut crossed_try_depth: Option<u32> = None;
        for t in self.targets.iter().rev() {
            match t {
                CtrlTarget::TryBody { wasm_depth }
                | CtrlTarget::CatchBody { wasm_depth }
                | CtrlTarget::FinallyBody { wasm_depth } => {
                    if crossed_try_depth.is_none() {
                        crossed_try_depth = Some(*wasm_depth);
                    }
                }
                CtrlTarget::Loop {
                    label: tlabel,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                } => {
                    if label.is_none() || tlabel.as_deref() == label {
                        let (depth, id) = if is_break {
                            (*break_depth, *break_id)
                        } else {
                            (*continue_depth, *continue_id)
                        };
                        if let Some(try_d) = crossed_try_depth {
                            self.body.i32_const(id);
                            self.body.local_set(self.l_abrupt);
                            self.body.br(self.wasm_depth - try_d);
                        } else {
                            self.body.br(self.wasm_depth - depth);
                        }
                        return Ok(());
                    }
                }
                CtrlTarget::Switch {
                    label: tlabel,
                    break_depth,
                    break_id,
                } if is_break => {
                    if label.is_none() || tlabel.as_deref() == label {
                        if let Some(try_d) = crossed_try_depth {
                            self.body.i32_const(*break_id);
                            self.body.local_set(self.l_abrupt);
                            self.body.br(self.wasm_depth - try_d);
                        } else {
                            self.body.br(self.wasm_depth - *break_depth);
                        }
                        return Ok(());
                    }
                }
                CtrlTarget::LabeledBlock {
                    label: tlabel,
                    break_depth,
                    break_id,
                } if is_break && label == Some(tlabel.as_str()) => {
                    if let Some(try_d) = crossed_try_depth {
                        self.body.i32_const(*break_id);
                        self.body.local_set(self.l_abrupt);
                        self.body.br(self.wasm_depth - try_d);
                    } else {
                        self.body.br(self.wasm_depth - *break_depth);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        Err("SyntaxError: illegal break/continue target".to_owned())
    }

    fn compile_try(
        &mut self,
        try_body: &[Stmt],
        catch: Option<&(Option<Pattern>, Vec<Stmt>)>,
        finally: Option<&[Stmt]>,
    ) -> Result<(), String> {
        // Save cur_env in case `try` exits abruptly from inside a nested block scope!
        let saved_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_env);

        // 1. Try block
        self.body.block_void();
        self.wasm_depth += 1;
        self.targets.push(CtrlTarget::TryBody {
            wasm_depth: self.wasm_depth,
        });
        self.compile_block_stmts(try_body)?;
        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(saved_env);
        self.body.local_set(self.l_cur_env);

        // 2. Catch block (if present, `$abrupt == ABRUPT_THROW`, and not exiting via `process.exit`)
        if let Some((pat, cbody)) = catch {
            let f_exiting = self.mc.import_fn("js_rt_is_exiting", 1, true);
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;

            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);

            let exc_slot = self.alloc_slot();
            let f_take = self.mc.import_fn("js_rt_take_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(exc_slot);
            self.body.call(f_take);

            self.body.block_void();
            self.wasm_depth += 1;
            self.targets.push(CtrlTarget::CatchBody {
                wasm_depth: self.wasm_depth,
            });

            if let Some(p) = pat {
                let mut names = Vec::new();
                collect_pattern_names(p, &mut names);
                let mut env_vars = Vec::new();
                for n in &names {
                    if self.needs_env_capture(n) {
                        env_vars.push((n.clone(), false));
                    }
                }
                self.push_scope(env_vars);
                for n in names {
                    if !self.scopes.last().unwrap().vars.contains_key(&n) {
                        let slot = self.alloc_slot();
                        self.emit_store_undefined(slot);
                        self.declare_in_current_scope(
                            n,
                            VarStorage::Local {
                                slot,
                                is_const: false,
                                tdz: false,
                            },
                        );
                    }
                }
                self.compile_pattern_bind(p, exc_slot, true)?;
                self.compile_block_stmts(cbody)?;
                self.pop_scope();
            } else {
                self.compile_block_stmts(cbody)?;
            }

            self.targets.pop();
            self.body.end();
            self.wasm_depth -= 1;

            self.body.local_get(saved_env);
            self.body.local_set(self.l_cur_env);

            self.body.end();
            self.wasm_depth -= 1;
        }

        // 3. Finally block (skipped when unwinding an uncatchable `process.exit()`)
        if let Some(fbody) = finally {
            let f_exiting = self.mc.import_fn("js_rt_is_exiting", 1, true);
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_ne();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_or();
            self.body.if_void();
            self.wasm_depth += 1;

            let l_saved_abrupt = self.add_i32_local();
            let saved_exc_slot = self.alloc_slot();
            self.body.local_get(self.l_abrupt);
            self.body.local_set(l_saved_abrupt);

            self.body.local_get(l_saved_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_take = self.mc.import_fn("js_rt_take_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_take);
            self.body.end();
            self.wasm_depth -= 1;

            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);

            self.body.block_void();
            self.wasm_depth += 1;
            self.targets.push(CtrlTarget::FinallyBody {
                wasm_depth: self.wasm_depth,
            });
            self.compile_block_stmts(fbody)?;
            self.targets.pop();
            self.body.end();
            self.wasm_depth -= 1;

            self.body.local_get(saved_env);
            self.body.local_set(self.l_cur_env);

            // If finally completed normally, restore previous abrupt completion.
            self.body.local_get(self.l_abrupt);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(l_saved_abrupt);
            self.body.local_set(self.l_abrupt);
            self.body.local_get(l_saved_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_restore = self.mc.import_fn("js_rt_restore_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_restore);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.end();
            self.wasm_depth -= 1;

            self.body.end();
            self.wasm_depth -= 1;
        }

        // 4. Propagate any pending abrupt completion outward!
        self.emit_propagate_abrupt();
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Generator State-Machine Statement Lowering (Flat CFG Basic Blocks)
    // -----------------------------------------------------------------------

    fn compile_gen_stmt_inner(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Empty
            | Stmt::FuncDecl(_)
            | Stmt::ImportDecl { .. }
            | Stmt::ExportNamed { .. }
            | Stmt::ExportDefault(_)
            | Stmt::ExportAll { .. } => Ok(()),
            Stmt::Expr(expr) => {
                let dst = self.alloc_slot();
                self.compile_expr(expr, dst)
            }
            Stmt::Block(stmts) => self.compile_block_stmts(stmts),
            Stmt::VarDecl { kind, decls } => self.compile_var_decl(*kind, decls),
            Stmt::ClassDecl(class) => {
                let tmp = self.alloc_slot();
                self.compile_class(class, tmp)?;
                if let Some(name) = &class.name {
                    self.emit_var_init(name, tmp)?;
                }
                Ok(())
            }
            Stmt::If { test, cons, alt } => {
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                let then_bb = self.new_gen_block();
                let else_bb = alt.as_ref().map(|_| self.new_gen_block());
                let join_bb = self.new_gen_block();

                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(then_bb);
                self.body.else_op();
                self.emit_gen_goto(else_bb.unwrap_or(join_bb));
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(then_bb);
                self.compile_stmt(cons)?;
                self.emit_gen_goto(join_bb);

                if let (Some(alt_stmt), Some(ebb)) = (alt, else_bb) {
                    self.switch_gen_block(ebb);
                    self.compile_stmt(alt_stmt)?;
                    self.emit_gen_goto(join_bb);
                }

                self.switch_gen_block(join_bb);
                Ok(())
            }
            Stmt::While { test, body } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env_slot = self.alloc_slot();
                self.emit_gen_save_env(saved_env_slot);

                let cond_bb = self.new_gen_block();
                let body_bb = self.new_gen_block();
                let cont_bb = self.new_gen_block();
                let break_bb = self.new_gen_block();

                self.emit_gen_goto(cond_bb);

                self.switch_gen_block(cond_bb);
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(body_bb);
                self.body.else_op();
                self.emit_gen_goto(break_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(body_bb);
                self.gen_targets.push(GenCtrlTarget::Loop {
                    label,
                    break_pc: break_bb,
                    continue_pc: cont_bb,
                    break_id,
                    continue_id,
                });
                self.compile_stmt(body)?;
                self.gen_targets.pop();
                self.emit_gen_goto(cont_bb);

                self.switch_gen_block(cont_bb);
                self.emit_gen_restore_env(saved_env_slot);
                self.emit_gen_goto(cond_bb);

                self.switch_gen_block(break_bb);
                self.emit_gen_restore_env(saved_env_slot);
                Ok(())
            }
            Stmt::DoWhile { body, test } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env_slot = self.alloc_slot();
                self.emit_gen_save_env(saved_env_slot);

                let body_bb = self.new_gen_block();
                let cont_bb = self.new_gen_block();
                let break_bb = self.new_gen_block();

                self.emit_gen_goto(body_bb);

                self.switch_gen_block(body_bb);
                self.gen_targets.push(GenCtrlTarget::Loop {
                    label,
                    break_pc: break_bb,
                    continue_pc: cont_bb,
                    break_id,
                    continue_id,
                });
                self.compile_stmt(body)?;
                self.gen_targets.pop();
                self.emit_gen_goto(cont_bb);

                self.switch_gen_block(cont_bb);
                self.emit_gen_restore_env(saved_env_slot);
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(body_bb);
                self.body.else_op();
                self.emit_gen_goto(break_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(break_bb);
                self.emit_gen_restore_env(saved_env_slot);
                Ok(())
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => self.compile_gen_for(init.as_deref(), test.as_deref(), update.as_deref(), body),
            Stmt::ForIn { left, right, body } => self.compile_gen_for_in(left, right, body),
            Stmt::ForOf {
                left,
                right,
                body,
                is_await,
            } => {
                if *is_await {
                    self.compile_gen_for_await_of(left, right, body)
                } else {
                    self.compile_gen_for_of(left, right, body)
                }
            }
            Stmt::Switch { disc, cases } => self.compile_gen_switch(disc, cases),
            Stmt::Labeled { label, body } => {
                if matches!(
                    body.as_ref(),
                    Stmt::While { .. }
                        | Stmt::DoWhile { .. }
                        | Stmt::For { .. }
                        | Stmt::ForIn { .. }
                        | Stmt::ForOf { .. }
                        | Stmt::Switch { .. }
                ) {
                    self.pending_label = Some(label.clone());
                    let res = self.compile_stmt(body);
                    self.pending_label = None;
                    res
                } else {
                    let break_id = self.fresh_jump_id();
                    let saved_env_slot = self.alloc_slot();
                    self.emit_gen_save_env(saved_env_slot);
                    let break_bb = self.new_gen_block();
                    self.gen_targets.push(GenCtrlTarget::LabeledBlock {
                        label: label.clone(),
                        break_pc: break_bb,
                        break_id,
                    });
                    self.compile_stmt(body)?;
                    self.gen_targets.pop();
                    self.emit_gen_goto(break_bb);
                    self.switch_gen_block(break_bb);
                    self.emit_gen_restore_env(saved_env_slot);
                    Ok(())
                }
            }
            Stmt::Break(label) => self.compile_gen_break_continue(label.as_deref(), true),
            Stmt::Continue(label) => self.compile_gen_break_continue(label.as_deref(), false),
            Stmt::Return(arg) => {
                if let Some(expr) = arg {
                    let tmp = self.alloc_slot();
                    self.compile_expr(expr, tmp)?;
                    if self.is_async && self.is_generator {
                        self.emit_await_slot(tmp, self.ret_tmp_slot);
                    } else {
                        self.emit_copy_rel_to_rel(tmp, self.ret_tmp_slot);
                    }
                } else {
                    self.emit_store_undefined(self.ret_tmp_slot);
                }
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let target_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(target_pc);
                Ok(())
            }
            Stmt::Throw(expr) => {
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                let f = self.mc.import_fn("js_rt_throw", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(tmp);
                self.body.call(f);
                self.body.op(0x1A); // drop
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let target_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(target_pc);
                Ok(())
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => self.compile_gen_try(
                body,
                catch.as_ref().map(|(p, b)| (p.as_ref(), b.as_slice())),
                finally.as_deref(),
            ),
        }
    }

    fn compile_gen_for(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let mut env_root_for_clone = None;
        let has_lex_init = matches!(init, Some(ForInit::Var(VarKind::Let | VarKind::Const, _)));
        if let Some(ForInit::Var(kind @ (VarKind::Let | VarKind::Const), decls)) = init {
            let mut names = Vec::new();
            for d in decls {
                collect_pattern_names(&d.pat, &mut names);
            }
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            if let Some((_, root_slot)) = self.push_scope(env_vars) {
                env_root_for_clone = Some(root_slot);
            }
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_var_decl(*kind, decls)?;
        } else if let Some(ForInit::Var(VarKind::Var, decls)) = init {
            self.compile_var_decl(VarKind::Var, decls)?;
        } else if let Some(ForInit::Expr(e)) = init {
            let tmp = self.alloc_slot();
            self.compile_expr(e, tmp)?;
        }

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);
        let iter_env_slot = self.alloc_slot();

        let cond_bb = self.new_gen_block();
        let body_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let break_bb = self.new_gen_block();

        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(cond_bb);
        self.emit_gen_save_env(iter_env_slot);
        if let Some(t) = test {
            let cond = self.alloc_slot();
            self.compile_expr(t, cond)?;
            self.emit_to_bool_i32(cond);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(body_bb);
            self.body.else_op();
            self.emit_gen_goto(break_bb);
            self.body.end();
            self.wasm_depth -= 1;
        } else {
            self.emit_gen_goto(body_bb);
        }

        self.switch_gen_block(body_bb);
        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: break_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(iter_env_slot);
        // Per-iteration env clone BEFORE update so closures captured during this
        // iteration keep this iteration's binding values (ES6 14.7.4.3).
        if let Some(root_slot) = env_root_for_clone {
            let f_clone = self.mc.import_fn("js_rt_env_clone", 3, true);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_cur_env);
            self.emit_abs_slot(root_slot);
            self.body.call(f_clone);
            self.body.local_set(self.l_cur_env);
        }
        if let Some(u) = update {
            let tmp = self.alloc_slot();
            self.compile_expr(u, tmp)?;
        }
        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        if has_lex_init {
            self.pop_scope();
        }
        Ok(())
    }

    fn compile_gen_for_in(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let arr_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        let idx_slot = self.alloc_slot();
        let len_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_iter = self.mc.import_fn("js_rt_for_in_keys", 3, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_iter);
        self.emit_check_throw();

        let f_len = self.mc.import_fn("js_rt_array_len", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_len);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(len_slot, self.l_tmp_i32_a);
        self.emit_slot_i32_set_const(idx_slot, 0);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let cond_bb = self.new_gen_block();
        let body_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let break_bb = self.new_gen_block();

        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(cond_bb);
        self.emit_slot_i32_get(idx_slot);
        self.emit_slot_i32_get(len_slot);
        self.body.i32_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(body_bb);
        self.body.else_op();
        self.emit_gen_goto(break_bb);
        self.body.end();
        self.wasm_depth -= 1;

        self.switch_gen_block(body_bb);
        let f_get = self.mc.import_fn("js_rt_array_get_unchecked", 4, false);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.emit_slot_i32_get(idx_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_get);

        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: break_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_slot_i32_get(idx_slot);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(idx_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        Ok(())
    }

    fn compile_gen_for_of(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        let open_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_fn("js_rt_iter_open", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();
        self.emit_slot_i32_set_const(open_slot, 1);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let step_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let unwind_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: unwind_bb,
        });

        let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_step);
        self.body.local_set(self.l_tmp_i32_a);

        self.body.local_get(self.l_tmp_i32_a);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(open_slot, 0);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: unwind_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_goto(step_bb);

        self.gen_targets.pop(); // pop Unwind

        self.switch_gen_block(unwind_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_iter_close_if_open(iter_slot, open_slot);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    fn emit_gen_iter_close_if_open(&mut self, iter_slot: u32, open_slot: u32) {
        let f_close = self.mc.import_fn("js_rt_iter_close", 3, true);
        self.emit_slot_i32_get(open_slot);
        self.body.if_void();
        self.wasm_depth += 1;

        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(self.l_tmp_i32_a);

        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.call(f_close);
        self.body.local_set(self.l_tmp_i32_b);

        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_tmp_i32_b);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        self.body.end();
        self.wasm_depth -= 1;
    }

    fn compile_gen_for_await_of(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        if !self.is_async {
            return Err("SyntaxError: for-await-of is only valid in async functions".to_owned());
        }
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let res_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        let open_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_fn("js_rt_async_iter_open", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();
        self.emit_slot_i32_set_const(open_slot, 0);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let step_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let unwind_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: unwind_bb,
        });

        // Iterator is NOT closed if next() / await / done / value throws (ECMA-262 14.7.5.6).
        self.emit_slot_i32_set_const(open_slot, 0);
        let f_call_next = self.mc.import_fn("js_rt_async_iter_call_next", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(res_slot);
        self.body.call(f_call_next);
        self.emit_check_throw();

        self.emit_await_slot(res_slot, res_slot);

        // Unpack IteratorResult without reading `.value` when `done == true`.
        let f_unpack = self.mc.import_fn("js_rt_iter_unpack", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.emit_abs_slot(item_slot);
        self.body.i32_const(0); // read_val_on_done = 0
        self.body.call(f_unpack);
        self.body.local_set(self.l_tmp_i32_a);

        // 2 => threw
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => done
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // From here through LHS binding & body execution, abrupt exits must close the iterator.
        self.emit_slot_i32_set_const(open_slot, 1);

        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: unwind_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_goto(step_bb);

        self.gen_targets.pop(); // pop Unwind

        self.switch_gen_block(unwind_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_async_iter_close_if_open(iter_slot, open_slot);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    /// Emits ECMA-262 7.4.7 `AsyncIteratorClose(iter, completion)` across basic blocks.
    fn emit_gen_async_iter_close_if_open(&mut self, iter_slot: u32, open_slot: u32) {
        let do_close_bb = self.new_gen_block();
        let await_close_bb = self.new_gen_block();
        let after_close_bb = self.new_gen_block();

        self.emit_slot_i32_get(open_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(do_close_bb);
        self.body.else_op();
        self.emit_gen_goto(after_close_bb);
        self.body.end();
        self.wasm_depth -= 1;

        self.switch_gen_block(do_close_bb);
        let was_throw_slot = self.alloc_slot();
        let saved_exc_slot = self.alloc_slot();
        let close_res_slot = self.alloc_slot();
        let close_threw_slot = self.alloc_slot();
        self.emit_slot_i32_set_const(close_threw_slot, 0);

        // Save whether we entered close with an active throw, and stash `pending_exception`.
        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(was_throw_slot, self.l_tmp_i32_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_take = self.mc.import_fn("js_rt_take_exception", 2, false);
        self.body.local_get(P_RT);
        self.emit_abs_slot(saved_exc_slot);
        self.body.call(f_take);
        self.body.end();
        self.wasm_depth -= 1;

        let f_close_start = self.mc.import_fn("js_rt_async_iter_close_start", 3, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_close_start);
        self.body.local_set(self.l_tmp_i32_a);

        // 1 => invoked return(); suspend & await `close_res_slot`
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_suspend(close_res_slot, await_close_bb, SuspendKind::Await);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => GetMethod or return() threw synchronously
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.end();
        self.wasm_depth -= 1;

        // Reconcile for the synchronous 0/2 paths.
        let reconcile_bb = self.new_gen_block();
        self.emit_gen_goto(reconcile_bb);

        // Resumed after awaiting `iter.return()` result.
        self.switch_gen_block(await_close_bb);
        let f_info = self.mc.import_fn("js_rt_gen_resume_info", 3, true);
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);

        // If rejected (`kind == 2`), mark close_threw = 1.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.else_op();
        // Fulfilled: validate result is an Object (only matters if `!was_throw`, checked in reconcile).
        let f_check_obj = self.mc.import_fn("js_rt_check_is_object", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_check_obj);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(reconcile_bb);

        // Reconcile original completion vs AsyncIteratorClose completion (ECMA-262 7.4.7).
        self.switch_gen_block(reconcile_bb);
        self.emit_slot_i32_get(was_throw_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_restore = self.mc.import_fn("js_rt_restore_exception", 2, false);
        self.body.local_get(P_RT);
        self.emit_abs_slot(saved_exc_slot);
        self.body.call(f_restore);
        self.body.else_op();
        self.emit_slot_i32_get(close_threw_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(after_close_bb);

        self.switch_gen_block(after_close_bb);
    }

    fn compile_gen_switch(&mut self, disc: &Expr, cases: &[SwitchCase]) -> Result<(), String> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let disc_slot = self.alloc_slot();
        self.compile_expr(disc, disc_slot)?;

        let mut all_case_stmts: Vec<&Stmt> = Vec::new();
        let mut lex_decls = Vec::new();
        for c in cases {
            for s in &c.body {
                all_case_stmts.push(s);
            }
            lex_decls.extend(collect_block_lex_names(&c.body));
        }
        let mut lex_seen = HashSet::default();
        let mut env_vars: Vec<(String, bool)> = Vec::new();
        for (n, is_const, _) in &lex_decls {
            if !lex_seen.insert(n.clone()) {
                return Err(format!(
                    "SyntaxError: Identifier '{n}' has already been declared"
                ));
            }
            if self.needs_env_capture(n) {
                env_vars.push((n.clone(), *is_const));
            }
        }
        self.push_scope(env_vars);
        for (n, is_const, is_fn) in &lex_decls {
            if !self.scopes.last().unwrap().vars.contains_key(n) {
                let slot = self.alloc_slot();
                if *is_fn {
                    self.emit_store_undefined(slot);
                } else {
                    self.emit_store_empty(slot);
                }
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::Local {
                        slot,
                        is_const: *is_const,
                        tdz: !*is_fn,
                    },
                );
            }
        }
        for s in all_case_stmts {
            if let Stmt::FuncDecl(f) = s
                && let Some(name) = &f.name
            {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);
        let break_bb = self.new_gen_block();

        let case_bbs: Vec<u32> = (0..cases.len()).map(|_| self.new_gen_block()).collect();
        let default_idx = cases.iter().position(|c| c.test.is_none());

        // Evaluate case tests sequentially in source order, jumping to matching case body.
        let test_slot = self.alloc_slot();
        let cmp_slot = self.alloc_slot();
        for (i, c) in cases.iter().enumerate() {
            if let Some(t) = &c.test {
                self.compile_expr(t, test_slot)?;
                let next_test_bb = self.new_gen_block();
                self.emit_binop(BinOp::StrictEq, disc_slot, test_slot, cmp_slot)?;
                self.emit_to_bool_i32(cmp_slot);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(case_bbs[i]);
                self.body.else_op();
                self.emit_gen_goto(next_test_bb);
                self.body.end();
                self.wasm_depth -= 1;
                self.switch_gen_block(next_test_bb);
            }
        }
        if let Some(def_i) = default_idx {
            self.emit_gen_goto(case_bbs[def_i]);
        } else {
            self.emit_gen_goto(break_bb);
        }

        self.gen_targets.push(GenCtrlTarget::Switch {
            label,
            break_pc: break_bb,
            break_id,
        });
        for (i, c) in cases.iter().enumerate() {
            self.switch_gen_block(case_bbs[i]);
            for s in &c.body {
                self.compile_stmt(s)?;
            }
            let next_bb = if i + 1 < case_bbs.len() {
                case_bbs[i + 1]
            } else {
                break_bb
            };
            self.emit_gen_goto(next_bb);
        }
        self.gen_targets.pop();

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.pop_scope();
        Ok(())
    }

    fn compile_gen_try(
        &mut self,
        try_body: &[Stmt],
        catch: Option<(Option<&Pattern>, &[Stmt])>,
        finally: Option<&[Stmt]>,
    ) -> Result<(), String> {
        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let catch_bb = catch.map(|_| self.new_gen_block());
        let finally_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        let try_unwind = catch_bb.unwrap_or(finally_bb);

        // 1. Try body
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: try_unwind,
        });
        self.compile_block_stmts(try_body)?;
        self.gen_targets.pop();
        self.emit_gen_goto(try_unwind);

        // 2. Catch block
        if let (Some((pat, cbody)), Some(cbb)) = (catch, catch_bb) {
            self.switch_gen_block(cbb);
            self.emit_gen_restore_env(saved_env_slot);

            let catch_run_bb = self.new_gen_block();
            let f_exiting = self.mc.import_fn("js_rt_is_exiting", 1, true);
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(catch_run_bb);
            self.body.else_op();
            self.emit_gen_goto(finally_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(catch_run_bb);
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);

            let exc_slot = self.alloc_slot();
            let f_take = self.mc.import_fn("js_rt_take_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(exc_slot);
            self.body.call(f_take);

            self.gen_targets.push(GenCtrlTarget::Unwind {
                unwind_pc: finally_bb,
            });
            if let Some(p) = pat {
                let mut names = Vec::new();
                collect_pattern_names(p, &mut names);
                let mut env_vars = Vec::new();
                for n in &names {
                    if self.needs_env_capture(n) {
                        env_vars.push((n.clone(), false));
                    }
                }
                self.push_scope(env_vars);
                for n in names {
                    if !self.scopes.last().unwrap().vars.contains_key(&n) {
                        let slot = self.alloc_slot();
                        self.emit_store_undefined(slot);
                        self.declare_in_current_scope(
                            n,
                            VarStorage::Local {
                                slot,
                                is_const: false,
                                tdz: false,
                            },
                        );
                    }
                }
                self.compile_pattern_bind(p, exc_slot, true)?;
                self.compile_block_stmts(cbody)?;
                self.pop_scope();
            } else {
                self.compile_block_stmts(cbody)?;
            }
            self.gen_targets.pop();
            self.emit_gen_goto(finally_bb);
        }

        // 3. Finally block (skipped on uncatchable `process.exit()`)
        self.switch_gen_block(finally_bb);
        self.emit_gen_restore_env(saved_env_slot);
        let fin_prop_bb = self.new_gen_block();
        if let Some(fbody) = finally {
            let fin_run_bb = self.new_gen_block();
            let f_exiting = self.mc.import_fn("js_rt_is_exiting", 1, true);
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(fin_prop_bb);
            self.body.else_op();
            self.emit_gen_goto(fin_run_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(fin_run_bb);
            let saved_abrupt_slot = self.alloc_slot();
            let saved_exc_slot = self.alloc_slot();
            let saved_ret_slot = self.alloc_slot();

            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.local_set(self.l_tmp_i32_a);
            self.emit_slot_i32_set_local(saved_abrupt_slot, self.l_tmp_i32_a);
            self.emit_copy_rel_to_rel(self.ret_tmp_slot, saved_ret_slot);

            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_take = self.mc.import_fn("js_rt_take_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_take);
            self.body.end();
            self.wasm_depth -= 1;

            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);

            let fin_end_bb = self.new_gen_block();
            self.gen_targets.push(GenCtrlTarget::Unwind {
                unwind_pc: fin_end_bb,
            });
            self.compile_block_stmts(fbody)?;
            self.gen_targets.pop();
            self.emit_gen_goto(fin_end_bb);

            self.switch_gen_block(fin_end_bb);
            self.emit_gen_restore_env(saved_env_slot);

            // If finally completed normally, restore previous abrupt completion + ret/exception.
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_slot_i32_get(saved_abrupt_slot);
            self.body.local_set(self.l_tmp_i32_a);
            self.emit_slot_i32_set_local(self.gen_abrupt_slot, self.l_tmp_i32_a);
            self.emit_copy_rel_to_rel(saved_ret_slot, self.ret_tmp_slot);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_restore = self.mc.import_fn("js_rt_restore_exception", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_restore);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.end();
            self.wasm_depth -= 1;
            self.emit_gen_goto(fin_prop_bb);
        } else {
            self.emit_gen_goto(fin_prop_bb);
        }

        self.switch_gen_block(fin_prop_bb);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    fn compile_gen_break_continue(
        &mut self,
        label: Option<&str>,
        is_break: bool,
    ) -> Result<(), String> {
        let mut first_unwind: Option<u32> = None;
        for t in self.gen_targets.iter().rev() {
            match t {
                GenCtrlTarget::Unwind { unwind_pc } => {
                    if first_unwind.is_none() {
                        first_unwind = Some(*unwind_pc);
                    }
                }
                GenCtrlTarget::Loop {
                    label: t_label,
                    break_pc,
                    continue_pc,
                    break_id,
                    continue_id,
                } => {
                    let matches = match label {
                        Some(l) => t_label.as_deref() == Some(l),
                        None => true,
                    };
                    if matches {
                        let (pc, jid) = if is_break {
                            (*break_pc, *break_id)
                        } else {
                            (*continue_pc, *continue_id)
                        };
                        if let Some(u_pc) = first_unwind {
                            self.emit_slot_i32_set_const(self.gen_abrupt_slot, jid);
                            self.emit_gen_goto(u_pc);
                        } else {
                            self.emit_gen_goto(pc);
                        }
                        return Ok(());
                    }
                }
                GenCtrlTarget::Switch {
                    label: t_label,
                    break_pc,
                    break_id,
                } if is_break => {
                    let matches = match label {
                        Some(l) => t_label.as_deref() == Some(l),
                        None => true,
                    };
                    if matches {
                        if let Some(u_pc) = first_unwind {
                            self.emit_slot_i32_set_const(self.gen_abrupt_slot, *break_id);
                            self.emit_gen_goto(u_pc);
                        } else {
                            self.emit_gen_goto(*break_pc);
                        }
                        return Ok(());
                    }
                }
                GenCtrlTarget::LabeledBlock {
                    label: t_label,
                    break_pc,
                    break_id,
                } if is_break && label == Some(t_label.as_str()) => {
                    if let Some(u_pc) = first_unwind {
                        self.emit_slot_i32_set_const(self.gen_abrupt_slot, *break_id);
                        self.emit_gen_goto(u_pc);
                    } else {
                        self.emit_gen_goto(*break_pc);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        Err("SyntaxError: illegal break/continue target".to_owned())
    }

    fn emit_gen_propagate_abrupt(&mut self) {
        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.if_void();
        self.wasm_depth += 1;

        let mut outer_unwind = self.gen_exit_pc;
        let mut direct_jumps: Vec<(i32, u32)> = Vec::new();
        for t in self.gen_targets.iter().rev() {
            match *t {
                GenCtrlTarget::Unwind { unwind_pc } => {
                    outer_unwind = unwind_pc;
                    break;
                }
                GenCtrlTarget::FuncExit { exit_pc } => {
                    outer_unwind = exit_pc;
                    break;
                }
                GenCtrlTarget::Loop {
                    break_pc,
                    continue_pc,
                    break_id,
                    continue_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_pc));
                    direct_jumps.push((continue_id, continue_pc));
                }
                GenCtrlTarget::Switch {
                    break_pc, break_id, ..
                }
                | GenCtrlTarget::LabeledBlock {
                    break_pc, break_id, ..
                } => {
                    direct_jumps.push((break_id, break_pc));
                }
            }
        }
        for (jid, jpc) in direct_jumps {
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(jid);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);
            self.emit_gen_goto(jpc);
            self.body.end();
            self.wasm_depth -= 1;
        }
        self.emit_gen_goto(outer_unwind);
        self.body.end();
        self.wasm_depth -= 1;
    }

    // -----------------------------------------------------------------------
    // ES6 NamedEvaluation & Destructuring Pattern Binding
    // -----------------------------------------------------------------------

    fn compile_expr_named(&mut self, expr: &Expr, dst: u32, name: &str) -> Result<(), String> {
        if is_anonymous_fn_def(expr) {
            let sym = self.mc.intern_sym(name);
            self.compile_expr_named_sym(expr, dst, sym)
        } else {
            self.compile_expr(expr, dst)
        }
    }

    fn compile_expr_named_sym(&mut self, expr: &Expr, dst: u32, sym: u32) -> Result<(), String> {
        self.compile_expr(expr, dst)?;
        if is_anonymous_fn_def(expr) {
            let f = self.mc.import_fn("js_rt_set_fn_name", 3, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(dst);
            self.body.i32_const(sym as i32);
            self.body.call(f);
        }
        Ok(())
    }

    fn emit_default_if_undefined(
        &mut self,
        effective: u32,
        default: &Expr,
        name_hint: Option<&str>,
    ) -> Result<(), String> {
        if self.is_suspendable() {
            let eval_bb = self.new_gen_block();
            let join_bb = self.new_gen_block();
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, effective * 8 + 4);
            self.body.i32_const(TAG_UNDEFINED as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(eval_bb);
            self.body.else_op();
            self.emit_gen_goto(join_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(eval_bb);
            if let Some(name) = name_hint {
                self.compile_expr_named(default, effective, name)?;
            } else {
                self.compile_expr(default, effective)?;
            }
            self.emit_gen_goto(join_bb);

            self.switch_gen_block(join_bb);
        } else {
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, effective * 8 + 4);
            self.body.i32_const(TAG_UNDEFINED as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            if let Some(name) = name_hint {
                self.compile_expr_named(default, effective, name)?;
            } else {
                self.compile_expr(default, effective)?;
            }
            self.body.end();
            self.wasm_depth -= 1;
        }
        Ok(())
    }

    fn compile_pattern_bind(
        &mut self,
        pat: &Pattern,
        val_slot: u32,
        is_init: bool,
    ) -> Result<(), String> {
        match pat {
            Pattern::Ident(name) => {
                if is_init {
                    self.emit_var_init(name, val_slot)
                } else {
                    self.emit_var_set(name, val_slot)
                }
            }
            Pattern::Member { obj, prop } => self.compile_assign_target_store(
                &AssignTarget::Member {
                    obj: obj.clone(),
                    prop: prop.clone(),
                },
                val_slot,
            ),
            Pattern::Default { pat, default } => {
                // For `Pattern::Member`, evaluate target base/key BEFORE evaluating default.
                if let Pattern::Member { obj, prop } = pat.as_ref() {
                    let obj_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    let key_or_priv = match prop {
                        MemberProp::Computed(key_expr) => {
                            let ks = self.alloc_slot();
                            self.compile_expr(key_expr, ks)?;
                            Some(ks)
                        }
                        MemberProp::Private(name) => {
                            let ps = self.alloc_slot();
                            self.emit_var_get(&format!("\0priv:{name}"), ps)?;
                            Some(ps)
                        }
                        MemberProp::Named(_) => None,
                    };
                    let effective = self.alloc_slot();
                    self.emit_copy_rel_to_rel(val_slot, effective);
                    self.emit_default_if_undefined(effective, default, None)?;
                    match prop {
                        MemberProp::Named(name) => {
                            let sym = self.mc.intern_sym(name);
                            let f = self.mc.import_fn("js_rt_set_prop", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.body.i32_const(sym as i32);
                            self.emit_abs_slot(effective);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Computed(_) => {
                            let ks = key_or_priv.unwrap();
                            let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(ks);
                            self.emit_abs_slot(effective);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Private(_) => {
                            let ps = key_or_priv.unwrap();
                            let f = self.mc.import_fn("js_rt_private_set", 4, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(ps);
                            self.emit_abs_slot(effective);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                    return Ok(());
                }
                let effective = self.alloc_slot();
                self.emit_copy_rel_to_rel(val_slot, effective);
                let name_hint = match pat.as_ref() {
                    Pattern::Ident(name) => Some(name.as_str()),
                    _ => None,
                };
                self.emit_default_if_undefined(effective, default, name_hint)?;
                self.compile_pattern_bind(pat, effective, is_init)
            }
            Pattern::Array { elems, rest } => {
                let iter_slot = self.alloc_slot();
                let next_slot = self.alloc_slot();
                let elem_slot = self.alloc_slot();

                let f_open = self.mc.import_fn("js_rt_iter_open", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(val_slot);
                self.emit_abs_slot(iter_slot);
                self.emit_abs_slot(next_slot);
                self.body.call(f_open);
                self.emit_check_throw();

                if self.is_suspendable() {
                    let open_slot = self.alloc_slot();
                    self.emit_slot_i32_set_const(open_slot, 1);
                    let unwind_bb = self.new_gen_block();
                    let after_bb = self.new_gen_block();
                    self.gen_targets.push(GenCtrlTarget::Unwind {
                        unwind_pc: unwind_bb,
                    });

                    let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
                    for opt_pat in elems {
                        self.emit_store_undefined(elem_slot);
                        self.emit_slot_i32_get(open_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(iter_slot);
                        self.emit_abs_slot(next_slot);
                        self.emit_abs_slot(elem_slot);
                        self.body.call(f_step);
                        self.body.local_set(self.l_tmp_i32_a);
                        self.body.local_get(self.l_tmp_i32_a);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_slot_i32_set_const(open_slot, 0);
                        self.body.local_get(self.l_tmp_i32_a);
                        self.body.i32_const(2);
                        self.body.i32_eq();
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                        self.emit_gen_goto(unwind_bb);
                        self.body.end();
                        self.wasm_depth -= 1;
                        self.emit_store_undefined(elem_slot);
                        self.body.end();
                        self.wasm_depth -= 1;
                        self.body.end();
                        self.wasm_depth -= 1;

                        if let Some(sub) = opt_pat {
                            self.compile_pattern_bind(sub, elem_slot, is_init)?;
                        }
                    }
                    if let Some(rest_pat) = rest {
                        let f_new_arr = self.mc.import_fn("js_rt_new_array", 2, false);
                        let f_drain = self.mc.import_fn("js_rt_iter_drain", 4, true);
                        self.emit_slot_i32_get(open_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_slot_i32_set_const(open_slot, 0);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(iter_slot);
                        self.emit_abs_slot(next_slot);
                        self.emit_abs_slot(elem_slot);
                        self.body.call(f_drain);
                        self.emit_check_throw();
                        self.body.else_op();
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(elem_slot);
                        self.body.call(f_new_arr);
                        self.body.end();
                        self.wasm_depth -= 1;
                        self.compile_pattern_bind(rest_pat, elem_slot, is_init)?;
                    }

                    self.gen_targets.pop();
                    self.emit_gen_goto(unwind_bb);
                    self.switch_gen_block(unwind_bb);
                    self.emit_gen_iter_close_if_open(iter_slot, open_slot);
                    self.emit_gen_propagate_abrupt();
                    self.emit_gen_goto(after_bb);
                    self.switch_gen_block(after_bb);
                    return Ok(());
                }

                let l_iter_open = self.add_i32_local();
                let l_step_status = self.add_i32_local();
                self.body.i32_const(1);
                self.body.local_set(l_iter_open);

                self.body.block_void();
                self.wasm_depth += 1;
                let unwind_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::TryBody {
                    wasm_depth: unwind_depth,
                });

                let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
                for opt_pat in elems {
                    self.emit_store_undefined(elem_slot);
                    self.body.local_get(l_iter_open);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(iter_slot);
                    self.emit_abs_slot(next_slot);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_step);
                    self.body.local_set(l_step_status);
                    self.body.local_get(l_step_status);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.i32_const(0);
                    self.body.local_set(l_iter_open);
                    self.body.local_get(l_step_status);
                    self.body.i32_const(2);
                    self.body.i32_eq();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.i32_const(ABRUPT_THROW);
                    self.body.local_set(self.l_abrupt);
                    self.body.br(self.wasm_depth - unwind_depth);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.emit_store_undefined(elem_slot);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.end();
                    self.wasm_depth -= 1;

                    if let Some(sub) = opt_pat {
                        self.compile_pattern_bind(sub, elem_slot, is_init)?;
                    }
                }
                if let Some(rest_pat) = rest {
                    let f_new_arr = self.mc.import_fn("js_rt_new_array", 2, false);
                    let f_drain = self.mc.import_fn("js_rt_iter_drain", 4, true);
                    self.body.local_get(l_iter_open);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.i32_const(0);
                    self.body.local_set(l_iter_open);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(iter_slot);
                    self.emit_abs_slot(next_slot);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_drain);
                    self.emit_check_throw();
                    self.body.else_op();
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_new_arr);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.compile_pattern_bind(rest_pat, elem_slot, is_init)?;
                }

                self.targets.pop();
                self.body.end();
                self.wasm_depth -= 1;

                self.emit_iter_close_if_open(iter_slot, l_iter_open);
                self.emit_propagate_abrupt();
                Ok(())
            }
            Pattern::Object { props, rest } => {
                let f_req = self.mc.import_fn("js_rt_require_object_coercible", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(val_slot);
                self.body.call(f_req);
                self.emit_check_throw();

                let excl_slot = if rest.is_some() {
                    let s = self.alloc_slot();
                    let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(s);
                    self.body.call(f_new);
                    Some(s)
                } else {
                    None
                };
                let prop_val = self.alloc_slot();
                let key_slot = self.alloc_slot();
                for (k, sub) in props {
                    self.compile_prop_key_to_slot(k, key_slot)?;
                    if let Some(es) = excl_slot {
                        let f_push = self.mc.import_fn("js_rt_array_push", 3, false);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(es);
                        self.emit_abs_slot(key_slot);
                        self.body.call(f_push);
                    }
                    let f_get = self.mc.import_fn("js_rt_get_elem", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(val_slot);
                    self.emit_abs_slot(key_slot);
                    self.emit_abs_slot(prop_val);
                    self.body.call(f_get);
                    self.emit_check_throw();
                    self.compile_pattern_bind(sub, prop_val, is_init)?;
                }
                if let (Some(rest_pat), Some(es)) = (rest, excl_slot) {
                    let rest_slot = self.alloc_slot();
                    let f_rest = self.mc.import_fn("js_rt_object_rest", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(val_slot);
                    self.emit_abs_slot(es);
                    self.emit_abs_slot(rest_slot);
                    self.body.call(f_rest);
                    self.emit_check_throw();
                    self.compile_pattern_bind(rest_pat, rest_slot, is_init)?;
                }
                Ok(())
            }
        }
    }

    fn compile_prop_key_to_slot(&mut self, key: &PropKey, dst: u32) -> Result<(), String> {
        match key {
            PropKey::Ident(s) => {
                self.emit_const_str(s, dst);
                Ok(())
            }
            PropKey::Str(s) => {
                self.emit_const_js_str(s, dst);
                Ok(())
            }
            PropKey::Num(n) => {
                self.emit_store_number(dst, *n);
                Ok(())
            }
            PropKey::Computed(e) => {
                self.compile_expr(e, dst)?;
                let f = self.mc.import_fn("js_rt_to_property_key", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            PropKey::Private(s) => Err(format!("SyntaxError: unexpected private name `{s}`")),
        }
    }

    // -----------------------------------------------------------------------
    // Expression Compilation
    // -----------------------------------------------------------------------

    fn compile_expr(&mut self, expr: &Expr, dst: u32) -> Result<(), String> {
        let mark = self.save_temps();
        let res = self.compile_expr_inner(expr, dst);
        self.restore_temps(mark);
        res
    }

    fn compile_expr_inner(&mut self, expr: &Expr, dst: u32) -> Result<(), String> {
        match expr {
            Expr::Null => {
                self.emit_store_null(dst);
                Ok(())
            }
            Expr::Bool(b) => {
                self.emit_store_bool(dst, *b);
                Ok(())
            }
            Expr::Number(n) => {
                self.emit_store_number(dst, *n);
                Ok(())
            }
            Expr::BigInt(raw) => {
                let bi = crate::bigint::JsBigInt::parse_literal(raw)
                    .ok_or_else(|| format!("SyntaxError: invalid BigInt literal `{raw}n`"))?;
                let idx = self.mc.intern_bigint_const(bi);
                let f = self.mc.import_fn("js_rt_const_bigint", 4, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                Ok(())
            }
            Expr::Str(s) => {
                self.emit_const_js_str(s, dst);
                Ok(())
            }
            Expr::RegExp { pattern, flags } => {
                let pat_idx = self.mc.intern_str_const(pattern);
                let flags_idx = self.mc.intern_str_const(flags);
                let f = self.mc.import_fn("js_rt_new_regexp", 5, true);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(pat_idx as i32);
                self.body.i32_const(flags_idx as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::This => {
                if self.uses_captured_this {
                    self.emit_var_get("$this", dst)
                } else if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(self.gen_this_slot, dst);
                    Ok(())
                } else {
                    self.emit_copy_abs_param_to_rel(P_THIS, dst);
                    Ok(())
                }
            }
            Expr::NewTarget => {
                if self.is_arrow && self.resolve_var("$new_target").is_some() {
                    self.emit_var_get("$new_target", dst)
                } else if self.is_suspendable() {
                    self.emit_store_undefined(dst);
                    Ok(())
                } else {
                    let f = self.mc.import_fn("js_rt_get_new_target", 2, false);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                    Ok(())
                }
            }
            Expr::ImportMeta => {
                let f = self.mc.import_fn("js_rt_module_meta", 3, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                Ok(())
            }
            Expr::DynamicImport(spec_expr) => {
                let spec_slot = self.alloc_slot();
                self.compile_expr(spec_expr, spec_slot)?;
                let f = self.mc.import_fn("js_rt_dynamic_import", 4, true);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.emit_abs_slot(spec_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Ident(name) => self.emit_var_get(name, dst),
            Expr::Array(elems) => {
                let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f_new);
                let elem_tmp = self.alloc_slot();
                for el in elems {
                    match el {
                        ArrayElem::Hole => {
                            let f = self.mc.import_fn("js_rt_array_push_hole", 2, false);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.body.call(f);
                        }
                        ArrayElem::Expr(e) => {
                            self.compile_expr(e, elem_tmp)?;
                            let f = self.mc.import_fn("js_rt_array_push", 3, false);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(elem_tmp);
                            self.body.call(f);
                        }
                        ArrayElem::Spread(e) => {
                            self.compile_expr(e, elem_tmp)?;
                            let f = self.mc.import_fn("js_rt_array_spread", 3, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(elem_tmp);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                }
                Ok(())
            }
            Expr::Object(props) => {
                // Fast path: when every property is a distinct static non-`__proto__`
                // key, pre-compute the exact final `ShapeId` at compile time and
                // allocate the object with pre-sized `slots` in one runtime call.
                let mut static_keys: Option<Vec<SymId>> = if props.is_empty() {
                    None
                } else {
                    Some(Vec::with_capacity(props.len()))
                };
                if let Some(keys) = &mut static_keys {
                    let mut seen: HashSet<SymId> =
                        HashSet::with_capacity_and_hasher(props.len(), Default::default());
                    for p in props {
                        match p {
                            ObjProp::Prop(PropKey::Ident(k), _) if k != "__proto__" => {
                                let sym = self.mc.rt.interner.intern(k);
                                if seen.insert(sym) {
                                    keys.push(sym);
                                } else {
                                    static_keys = None;
                                    break;
                                }
                            }
                            ObjProp::Prop(PropKey::Str(k), _)
                                if k.as_ascii_str() != Some("__proto__") =>
                            {
                                let sym = self.mc.rt.interner.intern_js_string(k);
                                if seen.insert(sym) {
                                    keys.push(sym);
                                } else {
                                    static_keys = None;
                                    break;
                                }
                            }
                            _ => {
                                static_keys = None;
                                break;
                            }
                        }
                    }
                }
                if let Some(keys) = static_keys {
                    let mut shape_id = ShapeTable::EMPTY;
                    for &sym in &keys {
                        shape_id = self
                            .mc
                            .rt
                            .shapes
                            .transition_add(shape_id, sym, PropertyAttrs::DATA_DEFAULT)
                            .0;
                    }
                    let vals_base = self.alloc_temp_block(props.len() as u32);
                    for (idx, p) in props.iter().enumerate() {
                        if let ObjProp::Prop(_, v) = p {
                            self.compile_expr_named_sym(v, vals_base + idx as u32, keys[idx].0)?;
                        }
                    }
                    let f_new = self.mc.import_fn("js_rt_new_object_shape", 5, false);
                    self.body.local_get(P_RT);
                    self.body.i32_const(shape_id.0 as i32);
                    self.emit_abs_slot(vals_base);
                    self.body.i32_const(props.len() as i32);
                    self.emit_abs_slot(dst);
                    self.body.call(f_new);
                    return Ok(());
                }

                let f_new = self.mc.import_fn("js_rt_new_object", 2, false);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f_new);
                let key_slot = self.alloc_slot();
                let val_slot = self.alloc_slot();
                for p in props {
                    match p {
                        ObjProp::Prop(PropKey::Ident(k), v) if k != "__proto__" => {
                            let sym = self.mc.intern_sym(k);
                            self.compile_expr_named_sym(v, val_slot, sym)?;
                            let f = self.mc.import_fn("js_rt_define_prop_sym", 4, false);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.body.i32_const(sym as i32);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                        }
                        ObjProp::Prop(PropKey::Str(k), v)
                            if k.as_ascii_str() != Some("__proto__") =>
                        {
                            let sym = self.mc.rt.interner.intern_js_string(k).0;
                            self.compile_expr_named_sym(v, val_slot, sym)?;
                            let f = self.mc.import_fn("js_rt_define_prop_sym", 4, false);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.body.i32_const(sym as i32);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                        }
                        ObjProp::Prop(k, v) => {
                            let is_proto_lit = matches!(k, PropKey::Ident(s) if s == "__proto__")
                                || matches!(k, PropKey::Str(s) if s.as_ascii_str() == Some("__proto__"));
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            self.compile_expr(v, val_slot)?;
                            if !is_proto_lit && is_anonymous_fn_def(v) {
                                let f_nm = self.mc.import_fn("js_rt_set_fn_name_val", 3, true);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(val_slot);
                                self.emit_abs_slot(key_slot);
                                self.body.call(f_nm);
                                self.emit_check_throw();
                            }
                            let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(0);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Method(k, func) => {
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            let env_snap = self.all_envs_snapshot();
                            let child = self
                                .mc
                                .compile_nested_function(func, &env_snap, false, false)?;
                            let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                            self.body.local_get(P_RT);
                            self.body.i32_const(self.mc.script_id as i32);
                            self.body.i32_const(child as i32);
                            self.body.local_get(self.l_cur_env);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_mk);
                            let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(0);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Getter(k, func) | ObjProp::Setter(k, func) => {
                            let is_get = matches!(p, ObjProp::Getter(_, _));
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            let env_snap = self.all_envs_snapshot();
                            let child = self
                                .mc
                                .compile_nested_function(func, &env_snap, false, false)?;
                            let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                            self.body.local_get(P_RT);
                            self.body.i32_const(self.mc.script_id as i32);
                            self.body.i32_const(child as i32);
                            self.body.local_get(self.l_cur_env);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_mk);
                            let f = self.mc.import_fn("js_rt_define_accessor", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(i32::from(is_get));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Spread(e) => {
                            self.compile_expr(e, val_slot)?;
                            let f = self.mc.import_fn("js_rt_object_spread", 3, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::CoverInit(..) => {
                            return Err(
                                "SyntaxError: invalid shorthand property initializer".to_owned()
                            );
                        }
                    }
                }
                Ok(())
            }
            Expr::Template { quasis, exprs } => {
                self.emit_const_js_str(&quasis[0], dst);
                let f_cat = self.mc.import_fn("js_rt_concat_str", 4, true);
                let tmp = self.alloc_slot();
                for (i, e) in exprs.iter().enumerate() {
                    self.compile_expr(e, tmp)?;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(dst);
                    self.emit_abs_slot(tmp);
                    self.emit_abs_slot(dst);
                    self.body.call(f_cat);
                    self.emit_check_throw();
                    if !quasis[i + 1].is_empty() {
                        self.emit_const_js_str(&quasis[i + 1], tmp);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(dst);
                        self.emit_abs_slot(tmp);
                        self.emit_abs_slot(dst);
                        self.body.call(f_cat);
                        self.emit_check_throw();
                    }
                }
                Ok(())
            }
            Expr::TaggedTemplate {
                tag,
                cooked,
                raw,
                exprs,
            } => {
                let callee_slot = self.alloc_slot();
                let this_slot = self.alloc_slot();
                match tag.as_ref() {
                    Expr::Member { obj, prop, .. } => {
                        self.compile_expr(obj, this_slot)?;
                        self.emit_member_get(this_slot, prop, callee_slot)?;
                    }
                    Expr::SuperMember(prop) => {
                        if self.uses_captured_this {
                            self.emit_var_get("$this", this_slot)?;
                        } else if self.is_suspendable() {
                            self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
                        } else {
                            self.emit_copy_abs_param_to_rel(P_THIS, this_slot);
                        }
                        self.compile_expr(&Expr::SuperMember(prop.clone()), callee_slot)?;
                    }
                    other => {
                        self.emit_store_undefined(this_slot);
                        self.compile_expr(other, callee_slot)?;
                    }
                }
                let site_idx = self.mc.intern_template_site(cooked.clone(), raw.clone());
                let arr_slot = self.alloc_slot();
                let elem_tmp = self.alloc_slot();
                let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
                self.body.local_get(P_RT);
                self.emit_abs_slot(arr_slot);
                self.body.call(f_new);

                let f_tpl = self.mc.import_fn("js_rt_get_template_obj", 4, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(site_idx as i32);
                self.emit_abs_slot(elem_tmp);
                self.body.call(f_tpl);

                let f_push = self.mc.import_fn("js_rt_array_push", 3, false);
                self.body.local_get(P_RT);
                self.emit_abs_slot(arr_slot);
                self.emit_abs_slot(elem_tmp);
                self.body.call(f_push);

                for e in exprs {
                    self.compile_expr(e, elem_tmp)?;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(elem_tmp);
                    self.body.call(f_push);
                }

                let f_call = self.mc.import_fn("js_rt_call_spread", 5, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(callee_slot);
                self.emit_abs_slot(this_slot);
                self.emit_abs_slot(arr_slot);
                self.emit_abs_slot(dst);
                self.body.call(f_call);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Function(func) => {
                let env_snap = self.all_envs_snapshot();
                let child = self
                    .mc
                    .compile_nested_function(func, &env_snap, true, true)?;
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(dst);
                self.body.call(f_mk);
                Ok(())
            }
            Expr::Arrow(func) => {
                let env_snap = self.all_envs_snapshot();
                let child = self.mc.compile_nested_function_ex(
                    func,
                    &env_snap,
                    false,
                    false,
                    self.in_static_class_member,
                    false,
                )?;
                let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(dst);
                self.body.call(f_mk);
                Ok(())
            }
            Expr::Class(class) => self.compile_class(class, dst),
            Expr::Unary(op, arg) => self.compile_unary(*op, arg, dst),
            Expr::Update { op, prefix, target } => self.compile_update(*op, *prefix, target, dst),
            Expr::Binary(op, lhs, rhs) => {
                let l = self.alloc_slot();
                let r = self.alloc_slot();
                self.compile_expr(lhs, l)?;
                self.compile_expr(rhs, r)?;
                self.emit_binop(*op, l, r, dst)
            }
            Expr::PrivateIn { name, rhs } => {
                let priv_slot = self.alloc_slot();
                let obj_slot = self.alloc_slot();
                let pvar = format!("\0priv:{name}");
                self.emit_var_get(&pvar, priv_slot)?;
                self.compile_expr(rhs, obj_slot)?;
                let f = self.mc.import_fn("js_rt_private_has", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(priv_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Logical(op, lhs, rhs) => {
                self.compile_expr(lhs, dst)?;
                if self.is_suspendable() {
                    let rhs_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    match op {
                        LogicOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        LogicOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        LogicOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(rhs_bb);
                    self.body.else_op();
                    self.emit_gen_goto(join_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(rhs_bb);
                    self.compile_expr(rhs, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                    return Ok(());
                }
                match op {
                    LogicOp::And => {
                        self.emit_to_bool_i32(dst);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    LogicOp::Or => {
                        self.emit_to_bool_i32(dst);
                        self.body.i32_eqz();
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    LogicOp::Nullish => {
                        // Evaluate rhs iff dst is undefined or null.
                        self.emit_is_nullish_i32(dst);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                }
                Ok(())
            }
            Expr::Assign { op, left, right } => self.compile_assign(*op, left, right, dst),
            Expr::Conditional { test, cons, alt } => {
                let c = self.alloc_slot();
                self.compile_expr(test, c)?;
                if self.is_suspendable() {
                    let then_bb = self.new_gen_block();
                    let else_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    self.emit_to_bool_i32(c);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(then_bb);
                    self.body.else_op();
                    self.emit_gen_goto(else_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(then_bb);
                    self.compile_expr(cons, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(else_bb);
                    self.compile_expr(alt, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                    return Ok(());
                }
                self.emit_to_bool_i32(c);
                self.body.if_void();
                self.wasm_depth += 1;
                self.compile_expr(cons, dst)?;
                self.body.else_op();
                self.compile_expr(alt, dst)?;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            Expr::Sequence(list) => {
                for e in list {
                    self.compile_expr(e, dst)?;
                }
                Ok(())
            }
            Expr::Member {
                obj,
                prop,
                optional,
            } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                if *optional {
                    if self.is_suspendable() {
                        let non_null_bb = self.new_gen_block();
                        let join_bb = self.new_gen_block();
                        self.emit_is_nullish_i32(obj_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_store_undefined(dst);
                        self.emit_gen_goto(join_bb);
                        self.body.else_op();
                        self.emit_gen_goto(non_null_bb);
                        self.body.end();
                        self.wasm_depth -= 1;

                        self.switch_gen_block(non_null_bb);
                        self.emit_member_get(obj_slot, prop, dst)?;
                        self.emit_gen_goto(join_bb);

                        self.switch_gen_block(join_bb);
                        return Ok(());
                    }
                    self.emit_is_nullish_i32(obj_slot);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_store_undefined(dst);
                    self.body.else_op();
                    self.emit_member_get(obj_slot, prop, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                    Ok(())
                } else {
                    self.emit_member_get(obj_slot, prop, dst)
                }
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => self.compile_call(callee, args, *optional, dst),
            Expr::New { callee, args } => self.compile_new(callee, args, dst),
            Expr::SuperCall(args) => {
                let sup_slot = self.alloc_slot();
                self.emit_var_get("$super", sup_slot)?;
                let nt_slot = self.alloc_slot();
                if self.is_arrow && self.resolve_var("$new_target").is_some() {
                    self.emit_var_get("$new_target", nt_slot)?;
                } else {
                    let f_nt = self.mc.import_fn("js_rt_get_new_target", 2, false);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(nt_slot);
                    self.body.call(f_nt);
                }
                self.emit_invoke_with_args(sup_slot, nt_slot, args, dst, InvokeKind::SuperCall)?;
                // Update active `this` binding from `super()` result.
                if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(dst, self.gen_this_slot);
                } else {
                    self.emit_copy_rel_to_abs_param(dst, P_THIS);
                }
                if self.uses_captured_this {
                    self.emit_var_set("$this", dst)?;
                }
                // Derived class: initialize instance fields & private brands right after `super(...)`.
                if self.resolve_var("\0init_fields").is_some() {
                    let init_fn_slot = self.alloc_slot();
                    let dummy_dst = self.alloc_slot();
                    self.emit_var_get("\0init_fields", init_fn_slot)?;
                    self.emit_is_nullish_i32(init_fn_slot);
                    self.body.i32_eqz();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    let f_call = self.mc.import_fn("js_rt_call", 6, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(init_fn_slot);
                    self.emit_abs_slot(dst);
                    self.emit_abs_slot(dummy_dst);
                    self.body.i32_const(0);
                    self.emit_abs_slot(dummy_dst);
                    self.body.call(f_call);
                    self.emit_check_throw();
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                Ok(())
            }
            Expr::SuperMember(prop) => {
                let sup_slot = self.alloc_slot();
                self.emit_var_get("$super", sup_slot)?;
                let key_slot = self.alloc_slot();
                match prop {
                    MemberProp::Named(s) => {
                        self.emit_const_str(s, key_slot);
                    }
                    MemberProp::Computed(e) => self.compile_expr(e, key_slot)?,
                    MemberProp::Private(s) => {
                        return Err(format!(
                            "SyntaxError: Private field `{s}` cannot be accessed on `super`"
                        ));
                    }
                }
                let helper_name = if self.in_static_class_member {
                    "js_rt_get_super_prop_static"
                } else {
                    "js_rt_get_super_prop"
                };
                let f = self.mc.import_fn(helper_name, 5, true);
                let arrow_this_slot = if self.uses_captured_this {
                    let s = self.alloc_slot();
                    self.emit_var_get("$this", s)?;
                    Some(s)
                } else {
                    None
                };
                self.body.local_get(P_RT);
                self.emit_abs_slot(sup_slot);
                if let Some(s) = arrow_this_slot {
                    self.emit_abs_slot(s);
                } else if self.is_suspendable() {
                    self.emit_abs_slot(self.gen_this_slot);
                } else {
                    self.body.local_get(P_THIS);
                }
                self.emit_abs_slot(key_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Yield { arg, delegate } => self.compile_yield(arg.as_deref(), *delegate, dst),
            Expr::Await(expr) => self.compile_await(expr, dst),
        }
    }

    fn compile_await(&mut self, expr: &Expr, dst: u32) -> Result<(), String> {
        if !self.is_async {
            return Err(
                "SyntaxError: await expression is only valid inside an async function".to_owned(),
            );
        }
        let val_slot = self.alloc_slot();
        self.compile_expr(expr, val_slot)?;
        self.emit_await_slot(val_slot, dst);
        Ok(())
    }

    fn compile_yield(
        &mut self,
        arg: Option<&Expr>,
        delegate: bool,
        dst: u32,
    ) -> Result<(), String> {
        if !self.is_generator {
            return Err(
                "SyntaxError: yield expression is only valid inside a generator".to_owned(),
            );
        }
        if !delegate {
            let val_slot = self.alloc_slot();
            if let Some(e) = arg {
                self.compile_expr(e, val_slot)?;
            } else {
                self.emit_store_undefined(val_slot);
            }
            // Per ECMA-262 15.6.5, `yield expr` in `async function*` awaits `expr` before yielding.
            if self.is_async {
                self.emit_await_slot(val_slot, val_slot);
            }
            let resume_bb = self.new_gen_block();
            self.emit_gen_suspend(val_slot, resume_bb, SuspendKind::Yield);

            self.switch_gen_block(resume_bb);
            let f_info = self.mc.import_fn("js_rt_gen_resume_info", 3, true);
            self.body.local_get(P_RT);
            self.body.local_get(P_THIS);
            self.emit_abs_slot(dst);
            self.body.call(f_info);
            self.body.local_set(self.l_tmp_i32_a);

            // kind == 1 => Return(v)
            if self.is_async {
                // AsyncGeneratorUnwrapYieldResumption: await the `.return(v)` argument BEFORE
                // unwinding `finally` blocks (if it rejects, throws into enclosing try/catch!).
                let return_bb = self.new_gen_block();
                let check_throw_bb = self.new_gen_block();
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(1);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(return_bb);
                self.body.else_op();
                self.emit_gen_goto(check_throw_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(return_bb);
                self.emit_await_slot(dst, self.ret_tmp_slot);
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);

                self.switch_gen_block(check_throw_bb);
                self.body.local_get(P_RT);
                self.body.local_get(P_THIS);
                self.emit_abs_slot(dst);
                self.body.call(f_info);
                self.body.i32_const(2);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;
            } else {
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(1);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_copy_rel_to_rel(dst, self.ret_tmp_slot);
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;

                // kind == 2 => Throw(e) (`pending_exception` already set by `js_rt_gen_resume_info`)
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(2);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;
            }
            return Ok(());
        }

        // `yield* expr` (ECMA-262 15.5.5)
        let expr = arg.ok_or_else(|| "SyntaxError: yield* requires an expression".to_owned())?;
        if self.is_async {
            return self.compile_async_yield_star(expr, dst);
        }
        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let send_slot = self.alloc_slot();
        let kind_slot = self.alloc_slot();
        let out_slot = self.alloc_slot();
        self.compile_expr(expr, rhs_slot)?;

        let f_open = self.mc.import_fn("js_rt_iter_open", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        self.emit_store_undefined(send_slot);
        self.emit_slot_i32_set_const(kind_slot, 0);

        let step_bb = self.new_gen_block();
        let resume_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        let f_dstep = self.mc.import_fn("js_rt_gen_delegate_step", 6, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_slot_i32_get(kind_slot);
        self.emit_abs_slot(send_slot);
        self.emit_abs_slot(out_slot);
        self.body.call(f_dstep);
        self.body.local_set(self.l_tmp_i32_a);

        // 0 => delegate yielded -> suspend outer generator with raw IteratorResult
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_suspend(out_slot, resume_bb, SuspendKind::YieldRaw);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => delegate completed normally -> `yield*` expression result is `out_slot`
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_copy_rel_to_rel(out_slot, dst);
        self.emit_gen_goto(after_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => threw -> unwind outer generator
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 3 => delegate completed via `.return()` -> outer generator returns `out_slot`
        self.emit_copy_rel_to_rel(out_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        self.switch_gen_block(resume_bb);
        let f_info = self.mc.import_fn("js_rt_gen_resume_info", 3, true);
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.emit_abs_slot(send_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(kind_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    /// Compiles ES2018 `yield* expr` inside an `async function*` (ECMA-262 15.5.5).
    fn compile_async_yield_star(&mut self, expr: &Expr, dst: u32) -> Result<(), String> {
        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let send_slot = self.alloc_slot();
        let kind_slot = self.alloc_slot();
        let res_slot = self.alloc_slot();
        let out_slot = self.alloc_slot();
        let is_ret_slot = self.alloc_slot();
        self.compile_expr(expr, rhs_slot)?;

        let f_open = self.mc.import_fn("js_rt_async_iter_open", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        self.emit_store_undefined(send_slot);
        self.emit_slot_i32_set_const(kind_slot, 0);

        let step_bb = self.new_gen_block();
        let await_res_bb = self.new_gen_block();
        let await_send_ret_bb = self.new_gen_block();
        let await_close_throw_bb = self.new_gen_block();
        let resume_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        let f_dcall = self.mc.import_fn("js_rt_async_delegate_call", 6, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_slot_i32_get(kind_slot);
        self.emit_abs_slot(send_slot);
        self.emit_abs_slot(res_slot);
        self.body.call(f_dcall);
        self.body.local_set(self.l_tmp_i32_a);

        // 0 => Next/Throw called -> await res_slot (is_ret = 0)
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(is_ret_slot, 0);
        self.emit_gen_goto(await_res_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => Return called -> await res_slot (is_ret = 1)
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(is_ret_slot, 1);
        self.emit_gen_goto(await_res_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => threw synchronously -> unwind outer generator
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 3 => Return with no inner `return` method -> await send_slot and return
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(3);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(await_send_ret_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 4 => Throw with no inner `throw`, started AsyncIteratorClose -> await res_slot then throw TypeError
        self.emit_gen_goto(await_close_throw_bb);

        // Path 0/1: await inner result, unpack done/value, either finish or yield value.
        self.switch_gen_block(await_res_bb);
        self.emit_await_slot(res_slot, res_slot);
        let f_unpack = self.mc.import_fn("js_rt_iter_unpack", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.emit_abs_slot(out_slot);
        self.body.i32_const(1); // read_val_on_done = 1
        self.body.call(f_unpack);
        self.body.local_set(self.l_tmp_i32_a);

        // 2 => unpack threw
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => done
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_get(is_ret_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_copy_rel_to_rel(out_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.else_op();
        self.emit_copy_rel_to_rel(out_slot, dst);
        self.emit_gen_goto(after_bb);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // 0 => not done -> yield `out_slot` directly (ES2019+: no extra await on inner value)
        self.emit_gen_suspend(out_slot, resume_bb, SuspendKind::Yield);

        // Path 3: inner iterator lacks `.return()` -> await `send_slot` and return from outer generator.
        self.switch_gen_block(await_send_ret_bb);
        self.emit_await_slot(send_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        // Path 4: inner iterator lacks `.throw()` -> finish AsyncIteratorClose then throw TypeError.
        self.switch_gen_block(await_close_throw_bb);
        self.emit_await_slot(res_slot, res_slot);
        let f_check_obj = self.mc.import_fn("js_rt_check_is_object", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.body.call(f_check_obj);
        self.emit_check_throw();
        let f_no_throw = self.mc.import_fn("js_rt_throw_no_iter_throw", 1, false);
        self.body.local_get(P_RT);
        self.body.call(f_no_throw);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        // Resumed after yielding a delegated value.
        self.switch_gen_block(resume_bb);
        let f_info = self.mc.import_fn("js_rt_gen_resume_info", 3, true);
        self.body.local_get(P_RT);
        self.body.local_get(P_THIS);
        self.emit_abs_slot(send_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(kind_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    fn compile_class(&mut self, class: &ClassNode, dst: u32) -> Result<(), String> {
        let sup_slot = self.alloc_slot();
        let has_super = class.super_class.is_some();
        if let Some(sup) = &class.super_class {
            self.compile_expr(sup, sup_slot)?;
        } else {
            self.emit_store_undefined(sup_slot);
        }

        // Collect all class-scoped lexical bindings:
        // - `$super` (if derived)
        // - class inner binding (if named)
        // - `\0init_fields` (instance field/brand initializer closure or undefined)
        // - `\0brand` (unique instance private brand id, if class has instance private methods/accessors)
        // - `\0priv:#name` for every declared private element
        // - `\0fkey_k` for every computed public field key (evaluated once in source order)
        let mut has_instance_brand = false;
        let mut has_instance_fields = false;
        let mut priv_specs: Vec<(String, bool, u32)> = Vec::new(); // (name, is_static, kind_tag: 0=Field, 1=Method, 2=Accessor)
        let mut computed_field_indices: Vec<Option<usize>> = Vec::with_capacity(class.elems.len());
        let mut next_fkey = 0usize;

        for el in &class.elems {
            match el {
                ClassElem::Method {
                    key,
                    kind,
                    is_static,
                    is_private,
                    ..
                } => {
                    computed_field_indices.push(None);
                    if *is_private && let PropKey::Private(pname) = key {
                        if !*is_static {
                            has_instance_brand = true;
                        }
                        if !priv_specs.iter().any(|(n, _, _)| n == pname) {
                            let kind_tag = if *kind == ClassElemKind::Method { 1 } else { 2 };
                            priv_specs.push((pname.clone(), *is_static, kind_tag));
                        }
                    }
                }
                ClassElem::Field {
                    key,
                    is_static,
                    is_private,
                    ..
                } => {
                    if !*is_static {
                        has_instance_fields = true;
                    }
                    if *is_private {
                        computed_field_indices.push(None);
                        if let PropKey::Private(pname) = key
                            && !priv_specs.iter().any(|(n, _, _)| n == pname)
                        {
                            priv_specs.push((pname.clone(), *is_static, 0));
                        }
                    } else if matches!(key, PropKey::Computed(_)) {
                        computed_field_indices.push(Some(next_fkey));
                        next_fkey += 1;
                    } else {
                        computed_field_indices.push(None);
                    }
                }
                ClassElem::StaticBlock(_) => {
                    computed_field_indices.push(None);
                }
            }
        }

        let needs_instance_init = has_instance_brand || has_instance_fields;

        let mut scope_vars: Vec<(String, bool)> = Vec::new();
        if has_super {
            scope_vars.push(("$super".to_owned(), true));
        }
        if let Some(name) = &class.name {
            scope_vars.push((name.clone(), true));
        }
        scope_vars.push(("\0init_fields".to_owned(), false));
        if has_instance_brand {
            scope_vars.push(("\0brand".to_owned(), false));
        }
        for (pname, _, _) in &priv_specs {
            scope_vars.push((format!("\0priv:{pname}"), false));
        }
        for idx in 0..next_fkey {
            scope_vars.push((format!("\0fkey_{idx}"), false));
        }
        self.push_scope(scope_vars);

        if has_super {
            self.emit_var_init("$super", sup_slot)?;
        }
        let undef_slot = self.alloc_slot();
        self.emit_store_undefined(undef_slot);
        self.emit_var_init("\0init_fields", undef_slot)?;

        let brand_slot = self.alloc_slot();
        if has_instance_brand {
            let f_brand = self.mc.import_fn("js_rt_alloc_private_brand", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(brand_slot);
            self.body.call(f_brand);
            self.emit_var_init("\0brand", brand_slot)?;
        } else {
            self.emit_store_number(brand_slot, 0.0);
        }

        let default_ctor;
        let ctor_node = if let Some(c) = &class.constructor {
            c
        } else {
            default_ctor = FuncNode {
                name: class.name.clone(),
                params: Vec::new(),
                rest: if has_super {
                    Some(Box::new(Pattern::Ident("$args".to_owned())))
                } else {
                    None
                },
                body: if has_super {
                    vec![Stmt::Expr(Expr::SuperCall(vec![CallArg::Spread(
                        Expr::Ident("$args".to_owned()),
                    )]))]
                } else {
                    Vec::new()
                },
                is_arrow: false,
                is_strict: true,
                is_method: false,
                is_generator: false,
                is_async: false,
            };
            &default_ctor
        };
        let env_snap = self.all_envs_snapshot();
        let ctor_idx = self.mc.compile_nested_function_ex(
            ctor_node,
            &env_snap,
            true,
            false,
            false,
            !has_super && needs_instance_init,
        )?;
        let f_mk = self.mc.import_fn("js_rt_make_closure", 5, false);
        self.body.local_get(P_RT);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_const(ctor_idx as i32);
        self.body.local_get(self.l_cur_env);
        self.emit_abs_slot(dst);
        self.body.call(f_mk);

        let f_setup = self.mc.import_fn("js_rt_setup_class", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(dst);
        self.emit_abs_slot(sup_slot);
        self.body.i32_const(i32::from(has_super));
        self.body.call(f_setup);
        self.emit_check_throw();

        // Allocate PrivateName records for all declared private elements.
        let priv_tmp = self.alloc_slot();
        if !priv_specs.is_empty() {
            let f_pn = self.mc.import_fn("js_rt_new_private_name", 6, false);
            for (pname, is_static, kind_tag) in &priv_specs {
                self.body.local_get(P_RT);
                self.emit_abs_slot(brand_slot);
                self.body.i32_const(i32::from(*is_static));
                self.body.i32_const(*kind_tag as i32);
                self.emit_abs_slot(dst);
                self.emit_abs_slot(priv_tmp);
                self.body.call(f_pn);
                self.emit_var_init(&format!("\0priv:{pname}"), priv_tmp)?;
            }
        }

        let proto_slot = self.alloc_slot();
        let sym_proto = self.mc.intern_sym("prototype");
        let f_get_prop = self.mc.import_fn("js_rt_get_prop", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(dst);
        self.body.i32_const(sym_proto as i32);
        self.emit_abs_slot(proto_slot);
        self.body.call(f_get_prop);
        self.emit_check_throw();

        // Phase A: In source order, evaluate computed property keys (for methods & fields)
        // and install methods/accessors (public & private).
        let key_slot = self.alloc_slot();
        let fn_slot = self.alloc_slot();
        let mut instance_fields: Vec<(Option<usize>, &PropKey, Option<&Expr>, bool)> = Vec::new();
        for (el_idx, el) in class.elems.iter().enumerate() {
            match el {
                ClassElem::Method {
                    key,
                    func,
                    kind,
                    is_static,
                    is_private,
                } => {
                    if !*is_private {
                        self.compile_prop_key_to_slot(key, key_slot)?;
                    }
                    let env_snap = self.all_envs_snapshot();
                    let child = self.mc.compile_nested_function_ex(
                        func, &env_snap, false, false, *is_static, false,
                    )?;
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(child as i32);
                    self.body.local_get(self.l_cur_env);
                    self.emit_abs_slot(fn_slot);
                    self.body.call(f_mk);

                    if *is_private {
                        if let PropKey::Private(pname) = key {
                            self.emit_var_get(&format!("\0priv:{pname}"), key_slot)?;
                            let role_tag: i32 = match kind {
                                ClassElemKind::Method => 0,
                                ClassElemKind::Getter => 1,
                                ClassElemKind::Setter => 2,
                            };
                            let f_set_priv =
                                self.mc.import_fn("js_rt_set_private_elem_fn", 4, false);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(fn_slot);
                            self.body.i32_const(role_tag);
                            self.body.call(f_set_priv);
                        }
                    } else {
                        let target_slot = if *is_static { dst } else { proto_slot };
                        match kind {
                            ClassElemKind::Method => {
                                let f_def = self.mc.import_fn("js_rt_define_class_method", 4, true);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(target_slot);
                                self.emit_abs_slot(key_slot);
                                self.emit_abs_slot(fn_slot);
                                self.body.call(f_def);
                                self.emit_check_throw();
                            }
                            ClassElemKind::Getter | ClassElemKind::Setter => {
                                let f_acc = self.mc.import_fn("js_rt_define_accessor", 5, true);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(target_slot);
                                self.emit_abs_slot(key_slot);
                                self.emit_abs_slot(fn_slot);
                                self.body
                                    .i32_const(i32::from(*kind == ClassElemKind::Getter));
                                self.body.call(f_acc);
                                self.emit_check_throw();
                            }
                        }
                    }
                }
                ClassElem::Field {
                    key,
                    init,
                    is_static,
                    is_private,
                } => {
                    let fkey_idx = computed_field_indices[el_idx];
                    if let Some(idx) = fkey_idx
                        && let PropKey::Computed(key_expr) = key
                    {
                        self.compile_expr(key_expr, key_slot)?;
                        let f_pk = self.mc.import_fn("js_rt_to_prop_key_val", 3, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(key_slot);
                        self.body.call(f_pk);
                        self.emit_check_throw();
                        self.emit_var_init(&format!("\0fkey_{idx}"), key_slot)?;
                    }
                    if !*is_static {
                        instance_fields.push((fkey_idx, key, init.as_ref(), *is_private));
                    }
                }
                ClassElem::StaticBlock(_) => {}
            }
        }

        // Initialize the inner class name binding AFTER computed keys have been evaluated
        // so `[C]` in computed class element keys observes TDZ per ECMA-262 15.7.14.
        if let Some(name) = &class.name {
            self.emit_var_init(name, dst)?;
        }

        // Phase B: Compile instance field/brand initializer closure if needed.
        if needs_instance_init {
            let env_snap = self.all_envs_snapshot();
            let init_idx = self.mc.compile_instance_init_function(
                has_instance_brand,
                &instance_fields,
                &env_snap,
            )?;
            let init_slot = self.alloc_slot();
            self.body.local_get(P_RT);
            self.body.i32_const(self.mc.script_id as i32);
            self.body.i32_const(init_idx as i32);
            self.body.local_get(self.l_cur_env);
            self.emit_abs_slot(init_slot);
            self.body.call(f_mk);
            self.emit_var_set("\0init_fields", init_slot)?;
        }

        // Phase C: Execute static fields and `static { ... }` blocks in exact source order
        // with `this === C` and `new.target === undefined`.
        let val_slot = self.alloc_slot();
        let dummy_args = self.alloc_slot();
        for (el_idx, el) in class.elems.iter().enumerate() {
            match el {
                ClassElem::Field {
                    key,
                    init,
                    is_static: true,
                    is_private,
                } => {
                    if let Some(init_expr) = init {
                        let thunk = FuncNode {
                            name: None,
                            params: Vec::new(),
                            rest: None,
                            body: vec![Stmt::Return(Some(init_expr.clone()))],
                            is_arrow: false,
                            is_strict: true,
                            is_method: true,
                            is_generator: false,
                            is_async: false,
                        };
                        let env_snap = self.all_envs_snapshot();
                        let thunk_idx = self.mc.compile_nested_function_ex(
                            &thunk, &env_snap, false, false, true, false,
                        )?;
                        self.body.local_get(P_RT);
                        self.body.i32_const(self.mc.script_id as i32);
                        self.body.i32_const(thunk_idx as i32);
                        self.body.local_get(self.l_cur_env);
                        self.emit_abs_slot(fn_slot);
                        self.body.call(f_mk);

                        let f_call = self.mc.import_fn("js_rt_call", 6, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(fn_slot);
                        self.emit_abs_slot(dst);
                        self.emit_abs_slot(dummy_args);
                        self.body.i32_const(0);
                        self.emit_abs_slot(val_slot);
                        self.body.call(f_call);
                        self.emit_check_throw();
                    } else {
                        self.emit_store_undefined(val_slot);
                    }
                    if *is_private {
                        if let PropKey::Private(pname) = key {
                            self.emit_var_get(&format!("\0priv:{pname}"), key_slot)?;
                            let f_add = self.mc.import_fn("js_rt_private_field_add", 4, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_add);
                            self.emit_check_throw();
                        }
                    } else {
                        if let Some(idx) = computed_field_indices[el_idx] {
                            self.emit_var_get(&format!("\0fkey_{idx}"), key_slot)?;
                        } else {
                            self.compile_prop_key_to_slot(key, key_slot)?;
                        }
                        let f_def = self.mc.import_fn("js_rt_define_data_prop", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(dst);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(val_slot);
                        self.body.call(f_def);
                        self.emit_check_throw();
                    }
                }
                ClassElem::StaticBlock(stmts) => {
                    let thunk = FuncNode {
                        name: None,
                        params: Vec::new(),
                        rest: None,
                        body: stmts.clone(),
                        is_arrow: false,
                        is_strict: true,
                        is_method: true,
                        is_generator: false,
                        is_async: false,
                    };
                    let env_snap = self.all_envs_snapshot();
                    let thunk_idx = self
                        .mc
                        .compile_nested_function_ex(&thunk, &env_snap, false, false, true, false)?;
                    self.body.local_get(P_RT);
                    self.body.i32_const(self.mc.script_id as i32);
                    self.body.i32_const(thunk_idx as i32);
                    self.body.local_get(self.l_cur_env);
                    self.emit_abs_slot(fn_slot);
                    self.body.call(f_mk);

                    let f_call = self.mc.import_fn("js_rt_call", 6, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(fn_slot);
                    self.emit_abs_slot(dst);
                    self.emit_abs_slot(dummy_args);
                    self.body.i32_const(0);
                    self.emit_abs_slot(val_slot);
                    self.body.call(f_call);
                    self.emit_check_throw();
                }
                _ => {}
            }
        }

        self.pop_scope();
        Ok(())
    }

    fn emit_member_get(
        &mut self,
        obj_slot: u32,
        prop: &MemberProp,
        dst: u32,
    ) -> Result<(), String> {
        match prop {
            MemberProp::Named(name) => {
                let sym = self.mc.intern_sym(name);
                let f = self.mc.import_fn("js_rt_get_prop", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            MemberProp::Computed(key_expr) => {
                let key_slot = self.alloc_slot();
                self.compile_expr(key_expr, key_slot)?;
                let f = self.mc.import_fn("js_rt_get_elem", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(key_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            MemberProp::Private(name) => {
                let priv_slot = self.alloc_slot();
                self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                let f = self.mc.import_fn("js_rt_private_get", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(priv_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
        }
    }

    fn compile_unary(&mut self, op: UnaryOp, arg: &Expr, dst: u32) -> Result<(), String> {
        // Special cases: `typeof undeclaredIdent` never throws ReferenceError!
        if op == UnaryOp::Typeof
            && let Expr::Ident(name) = arg
            && self.resolve_var(name).is_none()
        {
            let sym = self.mc.intern_sym(name);
            if self.has_direct_eval || self.is_direct_eval {
                let f = self.mc.import_fn("js_rt_env_or_global_typeof", 4, true);
                self.body.local_get(P_RT);
                self.body.local_get(self.l_cur_env);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            } else {
                let f = self.mc.import_fn("js_rt_global_typeof", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(sym as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            }
            return Ok(());
        }
        if op == UnaryOp::Delete {
            match arg {
                Expr::Member { obj, prop, .. } => {
                    let obj_slot = self.alloc_slot();
                    let key_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    match prop {
                        MemberProp::Named(s) => {
                            self.emit_const_str(s, key_slot);
                        }
                        MemberProp::Computed(e) => self.compile_expr(e, key_slot)?,
                        MemberProp::Private(_) => {
                            return Err("SyntaxError: Private fields can not be deleted".to_owned());
                        }
                    }
                    let f = self.mc.import_fn("js_rt_delete_elem", 5, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(obj_slot);
                    self.emit_abs_slot(key_slot);
                    self.emit_abs_slot(dst);
                    self.body.i32_const(i32::from(self.is_strict));
                    self.body.call(f);
                    self.emit_check_throw();
                    return Ok(());
                }
                Expr::Ident(_) => {
                    self.emit_store_bool(dst, false);
                    return Ok(());
                }
                other => {
                    let tmp = self.alloc_slot();
                    self.compile_expr(other, tmp)?;
                    self.emit_store_bool(dst, true);
                    return Ok(());
                }
            }
        }
        if op == UnaryOp::Void {
            let tmp = self.alloc_slot();
            self.compile_expr(arg, tmp)?;
            self.emit_store_undefined(dst);
            return Ok(());
        }

        let src = self.alloc_slot();
        self.compile_expr(arg, src)?;
        match op {
            UnaryOp::Not => {
                let d_off = dst * 8;
                self.body.local_get(self.l_faddr);
                self.emit_to_bool_i32(src);
                self.body.i32_eqz();
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
                self.body.i64_store(3, d_off);
                Ok(())
            }
            UnaryOp::Neg => {
                let s_off = src * 8;
                let d_off = dst * 8;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, s_off);
                self.body.local_tee(self.l_tmp_i64_a);
                // Fast path 1: Int50 with n != 0 and n != INT50_MIN
                self.body.i64_const(V_INT_LO as i64);
                self.body.i64_gt_u();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_ne();
                self.body.i32_and();
                self.body.if_void();
                self.wasm_depth += 1;
                // -n + BIAS = (2 * BIAS) - val = 0xFFFC_0000_0000_0000 - val
                self.body.local_get(self.l_faddr);
                self.body.i64_const(V_INT_LO as i64);
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_sub();
                self.body.i64_store(3, d_off);
                self.body.else_op();
                // Fast path 2: unbiased f64
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.local_get(self.l_faddr);
                self.body.local_get(self.l_faddr);
                self.body.f64_load(3, s_off);
                self.body.f64_neg();
                self.body.f64_store(3, d_off);
                self.body.else_op();
                let f = self.mc.import_fn("js_rt_unary", 4, true);
                self.body.local_get(P_RT);
                self.body.i32_const(UNOP_NEG as i32);
                self.emit_abs_slot(src);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            _ => {
                let code = match op {
                    UnaryOp::Pos => UNOP_POS,
                    UnaryOp::BitNot => UNOP_BIT_NOT,
                    UnaryOp::Typeof => UNOP_TYPEOF,
                    UnaryOp::Void => UNOP_VOID,
                    UnaryOp::Not => UNOP_NOT,
                    UnaryOp::Neg => UNOP_NEG,
                    UnaryOp::Delete => unreachable!(),
                };
                let f = self.mc.import_fn("js_rt_unary", 4, true);
                self.body.local_get(P_RT);
                self.body.i32_const(code as i32);
                self.emit_abs_slot(src);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
        }
    }

    /// Emits binary operation with inline native x86-64 `Int50` and `f64` fast
    /// paths on 64-bit NaN-boxed slots, falling back to `js_rt_binop` otherwise.
    fn emit_binop(&mut self, op: BinOp, lhs: u32, rhs: u32, dst: u32) -> Result<(), String> {
        let l_off = lhs * 8;
        let r_off = rhs * 8;
        let d_off = dst * 8;
        let code = binop_code(op);

        let fast_arith = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div);
        let fast_cmp = matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::StrictEq | BinOp::StrictNeq
        );
        let fast_bit = matches!(
            op,
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr
        );

        if fast_arith || fast_cmp || fast_bit {
            // Load both 64-bit NaN-boxed words once.
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, l_off);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, r_off);
            self.body.local_tee(self.l_tmp_i64_b);
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;

            // ---- Fast path 1: Both operands are Int50 ----
            match op {
                BinOp::Add => {
                    // u = (a + b) - 0xFFFA_0000_0000_0000; valid Int50 iff u < 2^50
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_add();
                    self.body.i64_const(0xFFFA_0000_0000_0000u64 as i64);
                    self.body.i64_sub();
                    self.body.i64_const(0x0004_0000_0000_0000u64 as i64);
                    self.body.i64_lt_u();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_add();
                    self.body.i64_const(0x0002_0000_0000_0000u64 as i64);
                    self.body.i64_add();
                    self.body.i64_store(3, d_off);
                    self.body.else_op();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.f64_add();
                    self.body.f64_store(3, d_off);
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                BinOp::Sub => {
                    // u = (a - b) + 2^49; valid Int50 iff u < 2^50
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_sub();
                    self.body.i64_const(0x0002_0000_0000_0000u64 as i64);
                    self.body.i64_add();
                    self.body.i64_const(0x0004_0000_0000_0000u64 as i64);
                    self.body.i64_lt_u();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_sub();
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_add();
                    self.body.i64_store(3, d_off);
                    self.body.else_op();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.f64_sub();
                    self.body.f64_store(3, d_off);
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                BinOp::Mul => {
                    // Unbias into da (l_tmp_i64_a), db (l_tmp_i64_b).
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.local_tee(self.l_tmp_i64_a);
                    self.body.i64_const(1i64 << 24);
                    self.body.i64_add();
                    self.body.i64_const(1i64 << 25);
                    self.body.i64_lt_u();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.local_tee(self.l_tmp_i64_b);
                    self.body.i64_const(1i64 << 24);
                    self.body.i64_add();
                    self.body.i64_const(1i64 << 25);
                    self.body.i64_lt_u();
                    self.body.i32_and();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    // prod = da * db (guaranteed |prod| <= 2^48 < 2^49).
                    // Check -0.0: (prod == 0) & ((da | db) < 0).
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_mul();
                    self.body.i64_const(0);
                    self.body.i64_eq();
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_or();
                    self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                    self.body.i64_ge_u();
                    self.body.i32_and();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    // Store -0.0 as raw f64 bits
                    self.body.local_get(self.l_faddr);
                    self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                    self.body.i64_store(3, d_off);
                    self.body.else_op();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_mul();
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_add();
                    self.body.i64_store(3, d_off);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.else_op();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.f64_convert_i64_s();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.f64_convert_i64_s();
                    self.body.f64_mul();
                    self.body.f64_store(3, d_off);
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                BinOp::Div => {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_sub();
                    self.body.f64_convert_i64_s();
                    self.body.f64_div();
                    self.body.f64_store(3, d_off);
                }
                BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::StrictEq
                | BinOp::StrictNeq => {
                    // Biased Int50 preserves signed ordering under raw u64 comparison!
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.local_get(self.l_tmp_i64_b);
                    match op {
                        BinOp::Lt => self.body.i64_lt_u(),
                        BinOp::Le => self.body.i64_le_u(),
                        BinOp::Gt => self.body.i64_gt_u(),
                        BinOp::Ge => self.body.i64_ge_u(),
                        BinOp::StrictEq => self.body.i64_eq(),
                        BinOp::StrictNeq => self.body.i64_ne(),
                        _ => unreachable!(),
                    }
                    self.body.i64_extend_i32_u();
                    self.body.i64_const(V_BOOL_FALSE as i64);
                    self.body.i64_or();
                    self.body.i64_store(3, d_off);
                }
                BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr => {
                    // Low 32 bits of biased Int50 are already JS ToInt32!
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i32_wrap_i64();
                    self.body.local_get(self.l_tmp_i64_b);
                    self.body.i32_wrap_i64();
                    match op {
                        BinOp::BitAnd => self.body.i32_and(),
                        BinOp::BitOr => self.body.i32_or(),
                        BinOp::BitXor => self.body.i32_xor(),
                        BinOp::Shl => self.body.i32_shl(),
                        BinOp::Shr => self.body.i32_shr_s(),
                        BinOp::UShr => self.body.i32_shr_u(),
                        _ => unreachable!(),
                    }
                    if op == BinOp::UShr {
                        self.body.i64_extend_i32_u();
                        self.body.i64_const(V_INT_BIAS as i64);
                        self.body.i64_or();
                    } else {
                        self.body.i64_extend_i32_s();
                        self.body.i64_const(V_INT_BIAS as i64);
                        self.body.i64_add();
                    }
                    self.body.i64_store(3, d_off);
                }
                _ => unreachable!(),
            }

            self.body.else_op();

            if fast_arith || fast_cmp {
                // ---- Fast path 2: Both operands are unbiased f64 ----
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.i32_and();
                self.body.if_void();
                self.wasm_depth += 1;

                if fast_arith {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_faddr);
                    self.body.f64_load(3, l_off);
                    self.body.local_get(self.l_faddr);
                    self.body.f64_load(3, r_off);
                    match op {
                        BinOp::Add => self.body.f64_add(),
                        BinOp::Sub => self.body.f64_sub(),
                        BinOp::Mul => self.body.f64_mul(),
                        BinOp::Div => self.body.f64_div(),
                        _ => unreachable!(),
                    }
                    self.body.f64_store(3, d_off);
                } else {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_faddr);
                    self.body.f64_load(3, l_off);
                    self.body.local_get(self.l_faddr);
                    self.body.f64_load(3, r_off);
                    match op {
                        BinOp::Lt => self.body.f64_lt(),
                        BinOp::Le => self.body.f64_le(),
                        BinOp::Gt => self.body.f64_gt(),
                        BinOp::Ge => self.body.f64_ge(),
                        BinOp::StrictEq => self.body.f64_eq(),
                        BinOp::StrictNeq => self.body.f64_ne(),
                        _ => unreachable!(),
                    }
                    self.body.i64_extend_i32_u();
                    self.body.i64_const(V_BOOL_FALSE as i64);
                    self.body.i64_or();
                    self.body.i64_store(3, d_off);
                }

                self.body.else_op();
                let f = self.mc.import_fn("js_rt_binop", 5, true);
                self.body.local_get(P_RT);
                self.body.i32_const(code as i32);
                self.emit_abs_slot(lhs);
                self.emit_abs_slot(rhs);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                self.body.end();
                self.wasm_depth -= 1;
            } else {
                let f = self.mc.import_fn("js_rt_binop", 5, true);
                self.body.local_get(P_RT);
                self.body.i32_const(code as i32);
                self.emit_abs_slot(lhs);
                self.emit_abs_slot(rhs);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            }

            self.body.end();
            self.wasm_depth -= 1;
        } else {
            let f = self.mc.import_fn("js_rt_binop", 5, true);
            self.body.local_get(P_RT);
            self.body.i32_const(code as i32);
            self.emit_abs_slot(lhs);
            self.emit_abs_slot(rhs);
            self.emit_abs_slot(dst);
            self.body.call(f);
            self.emit_check_throw();
        }
        Ok(())
    }

    fn compile_update(
        &mut self,
        op: UpdateOp,
        prefix: bool,
        target: &AssignTarget,
        dst: u32,
    ) -> Result<(), String> {
        let delta = if op == UpdateOp::Inc { 1.0 } else { -1.0 };
        let old_num = self.alloc_slot();
        let new_num = self.alloc_slot();

        match target {
            AssignTarget::Ident(name) => {
                self.emit_var_get(name, old_num)?;
                self.emit_to_number_and_add(old_num, new_num, delta);
                self.emit_var_set(name, new_num)?;
                self.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst);
            }
            AssignTarget::Member { obj, prop } => {
                // Evaluate obj and key ONCE (single-eval LHS per ECMA-262).
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        let f_get = self.mc.import_fn("js_rt_get_prop", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.body.i32_const(sym as i32);
                        self.emit_abs_slot(old_num);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_to_number_and_add(old_num, new_num, delta);

                        let f_set = self.mc.import_fn("js_rt_set_prop", 5, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.body.i32_const(sym as i32);
                        self.emit_abs_slot(new_num);
                        self.body.i32_const(i32::from(self.is_strict));
                        self.body.call(f_set);
                        self.emit_check_throw();
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;

                        let f_get = self.mc.import_fn("js_rt_get_elem", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(old_num);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_to_number_and_add(old_num, new_num, delta);

                        let f_set = self.mc.import_fn("js_rt_set_elem", 5, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(new_num);
                        self.body.i32_const(i32::from(self.is_strict));
                        self.body.call(f_set);
                        self.emit_check_throw();
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f_get = self.mc.import_fn("js_rt_private_get", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(old_num);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_to_number_and_add(old_num, new_num, delta);

                        let f_set = self.mc.import_fn("js_rt_private_set", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(new_num);
                        self.body.call(f_set);
                        self.emit_check_throw();
                    }
                }
                self.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst);
            }
            AssignTarget::Pattern(_) => {
                return Err("SyntaxError: invalid update target".to_owned());
            }
        }
        Ok(())
    }

    fn emit_to_number_and_add(&mut self, old_slot: u32, new_slot: u32, delta: f64) {
        let o_off = old_slot * 8;
        let n_off = new_slot * 8;
        let is_inc = delta > 0.0;
        let limit = if is_inc { u64::MAX } else { V_INT_LO };

        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, o_off);
        self.body.local_tee(self.l_tmp_i64_a);
        // Fast path 1: Int50 not at boundary -> raw bits ± 1!
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(limit as i64);
        self.body.i64_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(if is_inc { 1 } else { -1 });
        self.body.i64_add();
        self.body.i64_store(3, n_off);
        self.body.else_op();
        // Fast path 2: unbiased f64
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_faddr);
        self.body.f64_load(3, o_off);
        self.body.f64_const(delta);
        self.body.f64_add();
        self.body.f64_store(3, n_off);
        self.body.else_op();
        // Slow path: coerce non-number or handle Int50 boundary overflow
        let f_inc = self.mc.import_fn("js_rt_inc_dec", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(old_slot);
        self.emit_abs_slot(new_slot);
        self.body.i32_const(if is_inc { 1 } else { -1 });
        self.body.call(f_inc);
        self.emit_check_throw();
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    fn compile_assign(
        &mut self,
        op: AssignOp,
        left: &AssignTarget,
        right: &Expr,
        dst: u32,
    ) -> Result<(), String> {
        if op == AssignOp::Assign {
            match left {
                AssignTarget::Ident(name) => {
                    self.compile_expr_named(right, dst, name)?;
                    self.emit_var_set(name, dst)?;
                }
                AssignTarget::Pattern(pat) => {
                    self.compile_expr(right, dst)?;
                    self.compile_pattern_bind(pat, dst, false)?;
                }
                AssignTarget::Member { obj, prop } => {
                    let obj_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    match prop {
                        MemberProp::Named(name) => {
                            self.compile_expr(right, dst)?;
                            let sym = self.mc.intern_sym(name);
                            let f = self.mc.import_fn("js_rt_set_prop", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.body.i32_const(sym as i32);
                            self.emit_abs_slot(dst);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Computed(key_expr) => {
                            let key_slot = self.alloc_slot();
                            self.compile_expr(key_expr, key_slot)?;
                            self.compile_expr(right, dst)?;
                            let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(dst);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Private(name) => {
                            let priv_slot = self.alloc_slot();
                            self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                            self.compile_expr(right, dst)?;
                            let f = self.mc.import_fn("js_rt_private_set", 4, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(priv_slot);
                            self.emit_abs_slot(dst);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                }
            }
            return Ok(());
        }

        // Compound or logical assignment: evaluate LHS once!
        let cur_slot = self.alloc_slot();
        let rhs_slot = self.alloc_slot();
        match left {
            AssignTarget::Ident(name) => {
                self.emit_var_get(name, cur_slot)?;
                self.emit_compound_rhs(op, cur_slot, right, rhs_slot, dst, |this, val_slot| {
                    this.emit_var_set(name, val_slot)
                })?;
            }
            AssignTarget::Member { obj, prop } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        let f_get = self.mc.import_fn("js_rt_get_prop", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.body.i32_const(sym as i32);
                        self.emit_abs_slot(cur_slot);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                let f_set = this.mc.import_fn("js_rt_set_prop", 5, true);
                                this.body.local_get(P_RT);
                                this.emit_abs_slot(obj_slot);
                                this.body.i32_const(sym as i32);
                                this.emit_abs_slot(val_slot);
                                this.body.i32_const(i32::from(this.is_strict));
                                this.body.call(f_set);
                                this.emit_check_throw();
                                Ok(())
                            },
                        )?;
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;
                        let f_get = self.mc.import_fn("js_rt_get_elem", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(cur_slot);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                let f_set = this.mc.import_fn("js_rt_set_elem", 5, true);
                                this.body.local_get(P_RT);
                                this.emit_abs_slot(obj_slot);
                                this.emit_abs_slot(key_slot);
                                this.emit_abs_slot(val_slot);
                                this.body.i32_const(i32::from(this.is_strict));
                                this.body.call(f_set);
                                this.emit_check_throw();
                                Ok(())
                            },
                        )?;
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f_get = self.mc.import_fn("js_rt_private_get", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(cur_slot);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                let f_set = this.mc.import_fn("js_rt_private_set", 4, true);
                                this.body.local_get(P_RT);
                                this.emit_abs_slot(obj_slot);
                                this.emit_abs_slot(priv_slot);
                                this.emit_abs_slot(val_slot);
                                this.body.call(f_set);
                                this.emit_check_throw();
                                Ok(())
                            },
                        )?;
                    }
                }
            }
            AssignTarget::Pattern(_) => {
                return Err("SyntaxError: invalid compound assignment target".to_owned());
            }
        }
        Ok(())
    }

    fn emit_compound_rhs<F>(
        &mut self,
        op: AssignOp,
        cur_slot: u32,
        right: &Expr,
        rhs_slot: u32,
        dst: u32,
        mut store: F,
    ) -> Result<(), String>
    where
        F: FnMut(&mut Self, u32) -> Result<(), String>,
    {
        match op {
            AssignOp::And | AssignOp::Or | AssignOp::Nullish => {
                self.emit_copy_rel_to_rel(cur_slot, dst);
                if self.is_suspendable() {
                    let rhs_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(rhs_bb);
                    self.body.else_op();
                    self.emit_gen_goto(join_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(rhs_bb);
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                } else {
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                }
            }
            other => {
                let bin = match other {
                    AssignOp::Add => BinOp::Add,
                    AssignOp::Sub => BinOp::Sub,
                    AssignOp::Mul => BinOp::Mul,
                    AssignOp::Div => BinOp::Div,
                    AssignOp::Mod => BinOp::Mod,
                    AssignOp::Pow => BinOp::Pow,
                    AssignOp::BitAnd => BinOp::BitAnd,
                    AssignOp::BitOr => BinOp::BitOr,
                    AssignOp::BitXor => BinOp::BitXor,
                    AssignOp::Shl => BinOp::Shl,
                    AssignOp::Shr => BinOp::Shr,
                    AssignOp::UShr => BinOp::UShr,
                    _ => unreachable!(),
                };
                self.compile_expr(right, rhs_slot)?;
                self.emit_binop(bin, cur_slot, rhs_slot, dst)?;
                store(self, dst)?;
            }
        }
        Ok(())
    }

    fn compile_assign_target_store(
        &mut self,
        target: &AssignTarget,
        src: u32,
    ) -> Result<(), String> {
        match target {
            AssignTarget::Ident(name) => self.emit_var_set(name, src),
            AssignTarget::Pattern(pat) => self.compile_pattern_bind(pat, src, false),
            AssignTarget::Member { obj, prop } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        let f = self.mc.import_fn("js_rt_set_prop", 5, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.body.i32_const(sym as i32);
                        self.emit_abs_slot(src);
                        self.body.i32_const(i32::from(self.is_strict));
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;
                        let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(key_slot);
                        self.emit_abs_slot(src);
                        self.body.i32_const(i32::from(self.is_strict));
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f = self.mc.import_fn("js_rt_private_set", 4, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(src);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
                Ok(())
            }
        }
    }

    fn compile_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        dst: u32,
    ) -> Result<(), String> {
        let callee_slot = self.alloc_slot();
        let this_slot = self.alloc_slot();

        // Direct `eval(...)` call (ECMA-262 13.3.6.1): callee is bare identifier `eval`
        // and not optional-chained. Evaluates in the caller's lexical environment if
        // `eval` resolves to the intrinsic `eval` function.
        if !optional && matches!(callee, Expr::Ident(n) if n == "eval") {
            self.compile_expr(callee, callee_slot)?;
            if self.is_arrow && self.resolve_var("$this").is_some() {
                self.emit_var_get("$this", this_slot)?;
            } else if self.is_suspendable() {
                self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
            } else {
                self.emit_copy_abs_param_to_rel(P_THIS, this_slot);
            }
            let arr_slot = self.alloc_slot();
            let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(arr_slot);
            self.body.call(f_new);
            let elem_tmp = self.alloc_slot();
            for a in args {
                match a {
                    CallArg::Expr(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_fn("js_rt_array_push", 3, false);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                    }
                    CallArg::Spread(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_fn("js_rt_array_spread", 3, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
            }
            let f_eval = self.mc.import_fn("js_rt_direct_eval", 7, true);
            self.body.local_get(P_RT);
            self.emit_abs_slot(callee_slot);
            self.emit_abs_slot(this_slot);
            self.emit_abs_slot(arr_slot);
            self.body.local_get(self.l_cur_env);
            self.body.i32_const(i32::from(self.is_strict));
            self.emit_abs_slot(dst);
            self.body.call(f_eval);
            self.emit_check_throw();
            return Ok(());
        }

        // Method call preserves receiver `this`!
        match callee {
            Expr::Member {
                obj,
                prop,
                optional: mem_opt,
            } => {
                self.compile_expr(obj, this_slot)?;
                if *mem_opt {
                    if self.is_suspendable() {
                        let non_null_bb = self.new_gen_block();
                        let join_bb = self.new_gen_block();
                        self.emit_is_nullish_i32(this_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_store_undefined(dst);
                        self.emit_gen_goto(join_bb);
                        self.body.else_op();
                        self.emit_gen_goto(non_null_bb);
                        self.body.end();
                        self.wasm_depth -= 1;

                        self.switch_gen_block(non_null_bb);
                        self.emit_member_get(this_slot, prop, callee_slot)?;
                        self.emit_invoke_maybe_optional(
                            callee_slot,
                            this_slot,
                            args,
                            optional,
                            dst,
                        )?;
                        self.emit_gen_goto(join_bb);

                        self.switch_gen_block(join_bb);
                        return Ok(());
                    }
                    self.emit_is_nullish_i32(this_slot);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_store_undefined(dst);
                    self.body.else_op();
                    self.emit_member_get(this_slot, prop, callee_slot)?;
                    self.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                    return Ok(());
                }
                self.emit_member_get(this_slot, prop, callee_slot)?;
            }
            Expr::SuperMember(prop) => {
                if self.uses_captured_this {
                    self.emit_var_get("$this", this_slot)?;
                } else if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
                } else {
                    self.emit_copy_abs_param_to_rel(P_THIS, this_slot);
                }
                self.compile_expr(&Expr::SuperMember(prop.clone()), callee_slot)?;
            }
            other => {
                self.emit_store_undefined(this_slot);
                self.compile_expr(other, callee_slot)?;
            }
        }

        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)
    }

    fn emit_invoke_maybe_optional(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        args: &[CallArg],
        optional: bool,
        dst: u32,
    ) -> Result<(), String> {
        if optional {
            if self.is_suspendable() {
                let call_bb = self.new_gen_block();
                let join_bb = self.new_gen_block();
                self.emit_is_nullish_i32(callee_slot);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_store_undefined(dst);
                self.emit_gen_goto(join_bb);
                self.body.else_op();
                self.emit_gen_goto(call_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(call_bb);
                self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)?;
                self.emit_gen_goto(join_bb);

                self.switch_gen_block(join_bb);
                return Ok(());
            }
            self.emit_is_nullish_i32(callee_slot);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_store_undefined(dst);
            self.body.else_op();
            self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)?;
            self.body.end();
            self.wasm_depth -= 1;
            Ok(())
        } else {
            self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)
        }
    }

    fn compile_new(&mut self, callee: &Expr, args: &[CallArg], dst: u32) -> Result<(), String> {
        let callee_slot = self.alloc_slot();
        self.compile_expr(callee, callee_slot)?;
        let dummy_this = self.alloc_slot();
        self.emit_invoke_with_args(callee_slot, dummy_this, args, dst, InvokeKind::Construct)
    }

    fn emit_invoke_with_args(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        args: &[CallArg],
        dst: u32,
        kind: InvokeKind,
    ) -> Result<(), String> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if has_spread {
            let arr_slot = self.alloc_slot();
            let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(arr_slot);
            self.body.call(f_new);
            let elem_tmp = self.alloc_slot();
            for a in args {
                match a {
                    CallArg::Expr(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_fn("js_rt_array_push", 3, false);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                    }
                    CallArg::Spread(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_fn("js_rt_array_spread", 3, true);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
            }
            match kind {
                InvokeKind::Construct => {
                    let f = self.mc.import_fn("js_rt_construct_spread", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(callee_slot);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                }
                InvokeKind::Call | InvokeKind::SuperCall => {
                    let name = if matches!(kind, InvokeKind::SuperCall) {
                        "js_rt_super_call_spread"
                    } else {
                        "js_rt_call_spread"
                    };
                    let f = self.mc.import_fn(name, 5, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(callee_slot);
                    self.emit_abs_slot(this_slot);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                }
            }
            self.emit_check_throw();
            return Ok(());
        }

        let argc = args.len() as u32;
        let args_base = self.alloc_temp_block(argc.max(1));
        for (i, a) in args.iter().enumerate() {
            let CallArg::Expr(e) = a else { unreachable!() };
            self.compile_expr(e, args_base + i as u32)?;
        }
        match kind {
            InvokeKind::Construct => {
                let f = self.mc.import_fn("js_rt_construct", 5, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(callee_slot);
                self.emit_abs_slot(args_base);
                self.body.i32_const(argc as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
            }
            InvokeKind::Call | InvokeKind::SuperCall => {
                let name = if matches!(kind, InvokeKind::SuperCall) {
                    "js_rt_super_call"
                } else {
                    "js_rt_call"
                };
                let f = self.mc.import_fn(name, 6, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(callee_slot);
                self.emit_abs_slot(this_slot);
                self.emit_abs_slot(args_base);
                self.body.i32_const(argc as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
            }
        }
        self.emit_check_throw();
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum InvokeKind {
    Call,
    Construct,
    SuperCall,
}

fn binop_code(op: BinOp) -> u32 {
    match op {
        BinOp::Add => BINOP_ADD,
        BinOp::Sub => BINOP_SUB,
        BinOp::Mul => BINOP_MUL,
        BinOp::Div => BINOP_DIV,
        BinOp::Mod => BINOP_MOD,
        BinOp::Pow => BINOP_POW,
        BinOp::Eq => BINOP_EQ,
        BinOp::Neq => BINOP_NEQ,
        BinOp::StrictEq => BINOP_STRICT_EQ,
        BinOp::StrictNeq => BINOP_STRICT_NEQ,
        BinOp::Lt => BINOP_LT,
        BinOp::Le => BINOP_LE,
        BinOp::Gt => BINOP_GT,
        BinOp::Ge => BINOP_GE,
        BinOp::BitAnd => BINOP_BIT_AND,
        BinOp::BitOr => BINOP_BIT_OR,
        BinOp::BitXor => BINOP_BIT_XOR,
        BinOp::Shl => BINOP_SHL,
        BinOp::Shr => BINOP_SHR,
        BinOp::UShr => BINOP_USHR,
        BinOp::In => BINOP_IN,
        BinOp::Instanceof => BINOP_INSTANCEOF,
    }
}

/// Splices the encoded prologue instructions before the encoded body instructions
/// while keeping the full local declarations header from `body_encoded`.
/// Emits an inline `ShadowStack` frame reservation directly off `P_RT`
/// (`sp` at +0, `cap` at +4, `ptr` at +8), falling back to `js_rt_stack_overflow`
/// only when `sp + num_slots > cap`.
#[allow(clippy::too_many_arguments)]
fn emit_inline_frame_enter(
    body: &mut FuncBody,
    f_overflow: u32,
    num_slots: u32,
    l_frame_base: u32,
    l_sbase: u32,
    l_faddr: u32,
    l_tmp_a: u32,
    l_tmp_b: u32,
) {
    body.local_get(P_RT);
    body.i32_load(2, 0);
    body.local_tee(l_frame_base);
    body.i32_const(num_slots as i32);
    body.i32_add();
    body.local_set(l_tmp_a);
    // Overflow if `rt.shadow.cap <u new_sp` OR `new_sp <u frame_base` (u32 wrap).
    body.local_get(P_RT);
    body.i32_load(2, 4);
    body.local_get(l_tmp_a);
    body.i32_lt_u();
    body.local_get(l_tmp_a);
    body.local_get(l_frame_base);
    body.i32_lt_u();
    body.i32_or();
    body.if_void();
    body.local_get(P_RT);
    body.call(f_overflow);
    body.i32_const(1);
    body.return_op();
    body.end();

    // rt.shadow.sp = frame_base + num_slots
    body.local_get(P_RT);
    body.local_get(l_tmp_a);
    body.i32_store(2, 0);

    // sbase = rt.shadow.ptr; faddr = sbase + (frame_base << 3)
    body.local_get(P_RT);
    body.i32_load(2, 8);
    body.local_tee(l_sbase);
    body.local_get(l_frame_base);
    body.i32_const(3);
    body.i32_shl();
    body.i32_add();
    body.local_set(l_faddr);

    // Initialize reserved slots to `V_UNDEFINED` before any GC safepoint.
    if num_slots <= 12 {
        for i in 0..num_slots {
            body.local_get(l_faddr);
            body.i64_const(V_UNDEFINED as i64);
            body.i64_store(3, i * 8);
        }
    } else {
        body.local_get(l_faddr);
        body.local_tee(l_tmp_a);
        body.i32_const((num_slots * 8) as i32);
        body.i32_add();
        body.local_set(l_tmp_b);
        body.loop_void();
        body.local_get(l_tmp_a);
        body.i64_const(V_UNDEFINED as i64);
        body.i64_store(3, 0);
        body.local_get(l_tmp_a);
        body.i32_const(8);
        body.i32_add();
        body.local_tee(l_tmp_a);
        body.local_get(l_tmp_b);
        body.i32_lt_u();
        body.br_if(0);
        body.end();
    }
}

fn splice_prologue_and_body(prologue_fb: FuncBody, body_encoded: Vec<u8>) -> FuncBody {
    // Parse local declaration prefix length in both `prologue_encoded` and `body_encoded`.
    let pro_encoded = prologue_fb.encode();
    let pro_code_start = skip_locals_prefix(&pro_encoded);
    let body_code_start = skip_locals_prefix(&body_encoded);

    // Reconstruct a single `FuncBody` carrying the exact local declarations from
    // `body_encoded` and `pro_code + body_code`.
    let mut combined = FuncBody::new();
    // Replay local declarations from `body_encoded` into `combined` so `combined.encode()`
    // emits the exact same local types.
    let mut pos = 0usize;
    let run_count = read_uleb32(&body_encoded, &mut pos);
    for _ in 0..run_count {
        let count = read_uleb32(&body_encoded, &mut pos);
        let ty = match body_encoded[pos] {
            0x7F => WasmType::I32,
            0x7E => WasmType::I64,
            0x7C => WasmType::F64,
            _ => unreachable!("known local type"),
        };
        pos += 1;
        for _ in 0..count {
            combined.add_local(JS_PARAM_COUNT, ty);
        }
    }
    // Append prologue instructions (excluding trailing function `0x0B` end byte).
    for &b in &pro_encoded[pro_code_start..pro_encoded.len() - 1] {
        combined.op(b);
    }
    // Append body instructions (excluding trailing function `0x0B` end byte).
    for &b in &body_encoded[body_code_start..body_encoded.len() - 1] {
        combined.op(b);
    }
    combined
}

fn skip_locals_prefix(encoded: &[u8]) -> usize {
    let mut pos = 0usize;
    let run_count = read_uleb32(encoded, &mut pos);
    for _ in 0..run_count {
        let _ = read_uleb32(encoded, &mut pos);
        pos += 1;
    }
    pos
}

fn read_uleb32(bytes: &[u8], pos: &mut usize) -> u32 {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        result |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return result;
        }
        shift += 7;
    }
}
