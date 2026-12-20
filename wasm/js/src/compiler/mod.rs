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

mod aot_meta;
mod capture;
mod expr;
mod fast_val;
mod gen_cfg;
mod num_analysis;
mod pattern;
mod prop_cse;
mod stmt;

pub use aot_meta::{DecodedProgramMeta, decode_program_meta, encode_program_meta};

use capture::{
    analyze_fast_func, collect_block_lex_names, collect_captures_in_expr,
    collect_captures_in_pattern, collect_captures_in_stmt, collect_hoisted_vars_in_stmts,
    collect_mutated_idents, collect_pattern_names, expr_has_direct_eval, pattern_has_default,
    pattern_has_direct_eval, stmts_have_direct_eval, stmts_reference_ident,
};

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::ast::{ExportDefaultKind, Expr, FuncNode, Pattern, Program, PropKey, Stmt};
use crate::gc::SuspendKind;
use crate::host::{host_module_compile, host_module_instantiate, host_module_unload};
use crate::js_string::JsString;
use crate::parser::{parse_eval_program_with_lazy, parse_lazy_func_slice, parse_program_with_lazy};
use crate::runtime::{
    CompiledFuncMeta, CompiledScript, LazyFuncCompiled, LazyFuncEntry, Runtime, TemplateSiteEntry,
};
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, SymId, TAG_EMPTY, TAG_INTERNAL_I32, TAG_OBJECT, TAG_STRING,
    TAG_UNDEFINED, V_BOOL_FALSE, V_BOOL_TRUE, V_EMPTY, V_INT_BIAS, V_INT_LO, V_TAG_BASE,
    V_UNDEFINED,
};
use crate::wasm_emit::{FuncBody, FuncSig, WasmModuleBuilder, WasmType};

/// Fixed 5-parameter register-only ABI indices of every compiled JS-to-WASM function:
/// `(rt_ptr: i32, ret_this: i64, args_base: i32, argc: i32, env_ref: i32) -> i32`,
/// where `ret_this = (ret_slot as u64) | ((this_slot as u64) << 32)`.
const P_RT: u32 = 0;
const P_RET_THIS: u32 = 1;
const P_ARGS: u32 = 2;
const P_ARGC: u32 = 3;
const P_ENV: u32 = 4;
const JS_PARAM_COUNT: u32 = 5;

/// Fast register-ABI parameter indices for eligible synchronous functions
/// `(rt: i32, env: i32, this_val: i64, a0..a_{k-1}: i64) -> i64`
/// returning the JS value in `RAX` (or `V_EMPTY` on pending exception).
const P_FAST_ENV: u32 = 1;
const P_FAST_THIS: u32 = 2;
const P_FAST_ARG0: u32 = 3;
/// Number of `ShadowStack` slots reserved on demand by `$__lazy_enter` when a
/// lazy-frame fast function hits a cold slow path.
const LAZY_FRAME_SLOTS: u32 = 16;
/// Internal sentinel returned by `$__ic_get_poly` when a compiled getter threw
/// (distinct from any valid JS value and from `V_EMPTY` which signals IC miss).
pub(super) const V_POLY_THROW: u64 = ((TAG_INTERNAL_I32 as u64) << 32) | 1;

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
    pub has_direct_eval: bool,
    pub fast_arity: u8,
    pub export_idx: u32,
    pub fast_export_idx: u32,
    /// Index into `CompiledProgram::lazy_funcs`, or `u32::MAX` if eagerly compiled.
    pub lazy_idx: u32,
    pub name: String,
}

/// Number of reserved `Runtime::scripts` slots (`0..NUM_AOT_NODE_BUNDLES`)
/// dedicated to build-time AOT-compiled Node/Web JS bundles so their baked-in
/// `script_id` never collides with dynamically compiled user scripts.
pub const NUM_AOT_NODE_BUNDLES: u32 = crate::node::NODE_BUNDLE_SOURCES.len() as u32;

/// Self-contained compiled WebAssembly module produced from a JS [`Program`].
pub struct CompiledProgram {
    pub wasm: Vec<u8>,
    pub funcs: Vec<PendingFuncMeta>,
    pub lazy_funcs: Vec<LazyFuncEntry>,
    pub num_exports: u32,
    pub const_strings: Vec<JsString>,
    pub const_syms: Vec<JsString>,
    pub const_shapes: Vec<Vec<u32>>,
    pub const_bigints: Vec<crate::bigint::JsBigInt>,
    pub template_sites: Vec<(Vec<Option<JsString>>, Vec<JsString>)>,
    pub env_metas: Vec<Vec<(String, bool)>>,
    pub prop_ic_count: u32,
}

fn reserve_script_id(rt: &mut Runtime) -> u32 {
    let base = NUM_AOT_NODE_BUNDLES as usize;
    if rt.scripts.len() < base {
        rt.scripts.resize(base, None);
    }
    if let Some(rel) = rt.scripts[base..].iter().position(Option::is_none) {
        (base + rel) as u32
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

fn compute_tier_up_threshold(num_funcs: usize, wasm_bytes: usize) -> u32 {
    if num_funcs <= 8 && wasm_bytes <= 64 * 1024 {
        262_144
    } else {
        let scale = (num_funcs / 8).max(wasm_bytes / (64 * 1024)).max(1) as u32;
        scale.saturating_mul(262_144)
    }
}

fn host_module_compile_with_gc_retry(rt: &mut Runtime, wasm: &[u8]) -> Result<u32, i32> {
    match host_module_compile(wasm) {
        Ok(id) => Ok(id),
        // `RING_ELIMIT` (-4): sweep unreachable dynamic scripts once and retry.
        Err(-4) => {
            rt.gc_collect();
            host_module_compile(wasm)
        }
        Err(rc) => Err(rc),
    }
}

fn instantiate_and_run_compiled(
    rt: &mut Runtime,
    script_id: u32,
    compiled: CompiledProgram,
    lazy_source: Option<std::rc::Rc<str>>,
    this_val: JsValue,
    env: Option<GcRef>,
    mod_ctx: ScriptModuleContext,
) -> JsResult<JsValue> {
    let mod_id = match host_module_compile_with_gc_retry(rt, &compiled.wasm) {
        Ok(id) => id,
        Err(rc) => {
            rt.throw_range_error(&format!(
                "Failed to compile generated WebAssembly module (status {rc})"
            ));
            return Err(JsThrow);
        }
    };

    let mut table_slots = vec![0u32; compiled.num_exports as usize];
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
        .map(|m| {
            let table_slot = if m.export_idx != u32::MAX {
                table_slots[m.export_idx as usize]
            } else {
                u32::MAX
            };
            let fast_table_slot = if m.fast_export_idx != u32::MAX {
                table_slots[m.fast_export_idx as usize]
            } else {
                u32::MAX
            };
            let name_sym = rt.interner.intern(&m.name);
            let name_str = rt.heap.alloc_string(m.name);
            CompiledFuncMeta {
                table_slot,
                fast_table_slot,
                fast_arity: m.fast_arity,
                arity: m.arity,
                is_arrow: m.is_arrow,
                is_constructor: m.is_constructor,
                is_strict: m.is_strict,
                is_generator: m.is_generator,
                is_async: m.is_async,
                has_direct_eval: m.has_direct_eval,
                lazy_idx: m.lazy_idx,
                name_sym,
                name_str,
            }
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
    let const_syms: Vec<SymId> = compiled
        .const_syms
        .into_iter()
        .map(|s| rt.interner.intern_js_string(&s))
        .collect();
    let const_shapes: Vec<crate::value::ShapeId> = compiled
        .const_shapes
        .into_iter()
        .map(|keys| {
            let mut sid = crate::gc::ShapeTable::EMPTY;
            for sym_idx in keys {
                sid = rt
                    .shapes
                    .transition_add(
                        sid,
                        const_syms[sym_idx as usize],
                        crate::gc::PropertyAttrs::DATA_DEFAULT,
                    )
                    .0;
            }
            sid
        })
        .collect();
    let single_func_only = funcs.len() == 1 && compiled.lazy_funcs.is_empty();
    let lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        lazy_source
    };
    let wasm_bytes = compiled.wasm.len().min(u32::MAX as usize) as u32;
    let (hotness, tier_up_threshold) = if single_func_only {
        (u32::MAX, u32::MAX)
    } else {
        rt.inc_unoptimized_scripts();
        (
            0,
            compute_tier_up_threshold(funcs.len(), compiled.wasm.len()),
        )
    };
    let entry_slot = funcs[0].table_slot;
    let ic_count = compiled.prop_ic_count as usize;
    rt.register_script(
        script_id,
        CompiledScript {
            mod_id,
            funcs,
            const_strings,
            const_syms,
            const_shapes,
            prop_ics: vec![crate::runtime::PropIc::default(); ic_count],
            fast_ics: vec![crate::runtime::FastIc::default(); ic_count],
            const_bigints,
            template_sites,
            env_metas,
            import_cells: mod_ctx.import_cells,
            import_names: mod_ctx.import_names,
            import_namespaces: mod_ctx.import_namespaces,
            import_ns_names: mod_ctx.import_ns_names,
            module_meta: mod_ctx.module_meta,
            module_specifier: mod_ctx.module_specifier,
            hotness,
            tier_up_threshold,
            wasm_bytes,
            lazy_source,
            lazy_funcs: compiled.lazy_funcs,
            is_delazified: false,
        },
    );

    let res = rt.invoke_compiled(script_id, entry_slot, this_val, &[], env);

    // If the script defined zero nested functions/closures, its entry function
    // can never escape; unload immediately to recycle table slots & quotas.
    if single_func_only {
        let _ = host_module_unload(mod_id);
        let _ = rt.unregister_script(script_id);
    }

    res
}

/// Parses, compiles to WebAssembly, loads dynamically via `sho.ring_enter`,
/// executes natively on `shoken`'s x86-64-v3 backend, and returns the completion value.
pub fn eval_script_source(rt: &mut Runtime, src: &str, force_strict: bool) -> JsResult<JsValue> {
    let script_id = reserve_script_id(rt);
    let lazy_cfg = rt.lazy_parse_config;
    let compiled = crate::slab_alloc::with_compile_scratch(|| {
        let prog = parse_program_with_lazy(src, force_strict, lazy_cfg)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;
        compile_program_to_wasm(rt, script_id, &prog)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))
    });
    let compiled = match compiled {
        Ok(c) => c,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };
    let lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        Some(std::rc::Rc::<str>::from(src))
    };

    let global_this = JsValue::from_object(rt.global_obj);
    instantiate_and_run_compiled(
        rt,
        script_id,
        compiled,
        lazy_source,
        global_this,
        None,
        ScriptModuleContext::default(),
    )
}

/// Delazifies a single pre-parsed function (`parent_script_id`, `lazy_idx`) on
/// first invocation into its own dynamic WebAssembly module, caching the
/// compiled target on the parent script and dropping `lazy_source` once all
/// lazy functions of the parent script have been compiled.
pub fn delazify_function(
    rt: &mut Runtime,
    parent_script_id: u32,
    lazy_idx: u32,
) -> JsResult<LazyFuncCompiled> {
    let (src, entry, mod_ctx) = {
        let Some(parent) = rt
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())
        else {
            rt.throw_type_error("Parent script for lazy function was unloaded");
            return Err(JsThrow);
        };
        let Some(src) = parent.lazy_source.clone() else {
            rt.throw_type_error("Missing source text for lazy function");
            return Err(JsThrow);
        };
        let Some(entry) = parent.lazy_funcs.get(lazy_idx as usize).cloned() else {
            rt.throw_type_error("Invalid lazy function index");
            return Err(JsThrow);
        };
        let mod_ctx = ScriptModuleContext {
            import_cells: parent.import_cells.clone(),
            import_names: parent.import_names.clone(),
            import_namespaces: parent.import_namespaces.clone(),
            import_ns_names: parent.import_ns_names.clone(),
            module_meta: parent.module_meta,
            module_specifier: parent.module_specifier.clone(),
        };
        (src, entry, mod_ctx)
    };

    let child_script_id = reserve_script_id(rt);
    let lazy_cfg = rt.lazy_parse_config;
    // When delazifying a small/medium function (< 4 KiB), compile its inner
    // helpers eagerly into the same module so they get direct static WASM calls
    // and avoid extra module compiles/cross-entry tier-ups. Large outer
    // functions (>= 4 KiB) keep recursive laziness active, and `FORCE_ALL`
    // always stays recursively lazy for tests.
    let inner_lazy_cfg = if lazy_cfg == crate::parser::LazyParseConfig::FORCE_ALL
        || (entry.body_end.saturating_sub(entry.body_start) as usize) >= 4096
    {
        lazy_cfg
    } else {
        crate::parser::LazyParseConfig::DISABLED
    };
    let compiled: Result<CompiledProgram, String> = crate::slab_alloc::with_compile_scratch(|| {
        let func = parse_lazy_func_slice(
            &src,
            entry.params_start,
            entry.body_start,
            entry.body_end,
            &entry.ctx,
            inner_lazy_cfg,
        )
        .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;
        let outer_envs: Vec<Vec<EnvVarInfo>> = entry
            .outer_envs
            .iter()
            .map(|frame| {
                frame
                    .iter()
                    .map(|(name, slot, is_const)| EnvVarInfo {
                        name: name.clone(),
                        slot: *slot,
                        is_const: *is_const,
                    })
                    .collect()
            })
            .collect();
        let mut mc = ModuleCompiler::new(rt, child_script_id);
        mc.module_imports = entry.module_imports.clone();
        mc.module_ns_imports = entry.module_ns_imports.clone();
        mc.compile_nested_function_full(
            &func,
            &outer_envs,
            &HashMap::default(),
            entry.is_constructor,
            entry.self_expr_name.is_some(),
            entry.in_static_class_member,
            false,
            false,
            None,
        )
        .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;
        Ok(mc.finish())
    });
    let compiled = match compiled {
        Ok(c) => c,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    let mod_id = match host_module_compile_with_gc_retry(rt, &compiled.wasm) {
        Ok(id) => id,
        Err(rc) => {
            rt.throw_range_error(&format!(
                "Failed to compile delazified WebAssembly module (status {rc})"
            ));
            return Err(JsThrow);
        }
    };

    let mut table_slots = vec![0u32; compiled.num_exports as usize];
    if let Err(rc) = host_module_instantiate(mod_id, &mut table_slots) {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error(&format!(
            "Failed to instantiate delazified WebAssembly module (status {rc})"
        ));
        return Err(JsThrow);
    }

    let funcs: Vec<CompiledFuncMeta> = compiled
        .funcs
        .into_iter()
        .map(|m| {
            let table_slot = if m.export_idx != u32::MAX {
                table_slots[m.export_idx as usize]
            } else {
                u32::MAX
            };
            let fast_table_slot = if m.fast_export_idx != u32::MAX {
                table_slots[m.fast_export_idx as usize]
            } else {
                u32::MAX
            };
            let name_sym = rt.interner.intern(&m.name);
            let name_str = rt.heap.alloc_string(m.name);
            CompiledFuncMeta {
                table_slot,
                fast_table_slot,
                fast_arity: m.fast_arity,
                arity: m.arity,
                is_arrow: m.is_arrow,
                is_constructor: m.is_constructor,
                is_strict: m.is_strict,
                is_generator: m.is_generator,
                is_async: m.is_async,
                has_direct_eval: m.has_direct_eval,
                lazy_idx: m.lazy_idx,
                name_sym,
                name_str,
            }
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

    let result = LazyFuncCompiled {
        child_script_id,
        mod_id,
        table_slot: funcs[0].table_slot,
        fast_table_slot: funcs[0].fast_table_slot,
        fast_arity: funcs[0].fast_arity,
        has_direct_eval: funcs[0].has_direct_eval,
    };

    let child_lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        Some(src)
    };
    let wasm_bytes = compiled.wasm.len().min(u32::MAX as usize) as u32;
    let tier_up_threshold = compute_tier_up_threshold(funcs.len(), compiled.wasm.len());
    rt.inc_unoptimized_scripts();
    let ic_count = compiled.prop_ic_count as usize;
    rt.register_script(
        child_script_id,
        CompiledScript {
            mod_id,
            funcs,
            const_strings,
            const_syms: Vec::new(),
            const_shapes: Vec::new(),
            prop_ics: vec![crate::runtime::PropIc::default(); ic_count],
            fast_ics: vec![crate::runtime::FastIc::default(); ic_count],
            const_bigints,
            template_sites,
            env_metas,
            import_cells: mod_ctx.import_cells,
            import_names: mod_ctx.import_names,
            import_namespaces: mod_ctx.import_namespaces,
            import_ns_names: mod_ctx.import_ns_names,
            module_meta: mod_ctx.module_meta,
            module_specifier: mod_ctx.module_specifier,
            hotness: 0,
            tier_up_threshold,
            wasm_bytes,
            lazy_source: child_lazy_source,
            lazy_funcs: compiled.lazy_funcs,
            is_delazified: true,
        },
    );

    if let Some(parent) = rt
        .scripts
        .get_mut(parent_script_id as usize)
        .and_then(|s| s.as_mut())
        && let Some(slot) = parent.lazy_funcs.get_mut(lazy_idx as usize)
    {
        slot.compiled = Some(result);
    }

    Ok(result)
}

/// Instantiates and executes a host-provided precompiled AOT script bundle
/// (`mod_id`, `meta_bytes`) at its fixed reserved `script_id` (`0..NUM_AOT_NODE_BUNDLES`).
pub fn eval_precompiled_script(
    rt: &mut Runtime,
    script_id: u32,
    mod_id: u32,
    meta_bytes: &[u8],
) -> JsResult<JsValue> {
    if script_id >= NUM_AOT_NODE_BUNDLES {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error("Invalid precompiled AOT bundle script ID");
        return Err(JsThrow);
    }
    let Some(meta) = decode_program_meta(meta_bytes) else {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error("Invalid precompiled AOT bundle metadata");
        return Err(JsThrow);
    };
    let mut table_slots = vec![0u32; meta.num_exports as usize];
    if let Err(rc) = host_module_instantiate(mod_id, &mut table_slots) {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error(&format!(
            "Failed to instantiate precompiled AOT module (status {rc})"
        ));
        return Err(JsThrow);
    }

    let funcs: Vec<CompiledFuncMeta> = meta
        .funcs
        .into_iter()
        .map(|m| {
            let table_slot = table_slots[m.export_idx as usize];
            let fast_table_slot = if m.fast_export_idx != u32::MAX {
                table_slots[m.fast_export_idx as usize]
            } else {
                u32::MAX
            };
            let name_sym = rt.interner.intern(&m.name);
            let name_str = rt.heap.alloc_string(m.name);
            CompiledFuncMeta {
                table_slot,
                fast_table_slot,
                fast_arity: m.fast_arity,
                arity: m.arity,
                is_arrow: m.is_arrow,
                is_constructor: m.is_constructor,
                is_strict: m.is_strict,
                is_generator: m.is_generator,
                is_async: m.is_async,
                has_direct_eval: m.has_direct_eval,
                lazy_idx: u32::MAX,
                name_sym,
                name_str,
            }
        })
        .collect();
    let const_strings: Vec<GcRef> = meta
        .const_strings
        .into_iter()
        .map(|s| rt.heap.alloc_string(s))
        .collect();
    let const_syms: Vec<SymId> = meta
        .const_syms
        .into_iter()
        .map(|s| rt.interner.intern_js_string(&s))
        .collect();
    let const_shapes: Vec<crate::value::ShapeId> = meta
        .const_shapes
        .into_iter()
        .map(|keys| {
            let mut sid = crate::gc::ShapeTable::EMPTY;
            for sym_idx in keys {
                sid = rt
                    .shapes
                    .transition_add(
                        sid,
                        const_syms[sym_idx as usize],
                        crate::gc::PropertyAttrs::DATA_DEFAULT,
                    )
                    .0;
            }
            sid
        })
        .collect();
    let const_bigints: Vec<GcRef> = meta
        .const_bigints
        .into_iter()
        .map(|b| rt.heap.alloc_bigint(b))
        .collect();
    let template_sites: Vec<TemplateSiteEntry> = meta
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
    let env_metas: Vec<Vec<(SymId, bool)>> = meta
        .env_metas
        .into_iter()
        .map(|entries| {
            entries
                .into_iter()
                .map(|(name, is_const)| (rt.interner.intern(&name), is_const))
                .collect()
        })
        .collect();

    if let Some(prev) = rt.unregister_script(script_id) {
        if prev.hotness < prev.tier_up_threshold {
            rt.dec_unoptimized_scripts();
        }
        let _ = host_module_unload(prev.mod_id);
    }
    let entry_slot = funcs[0].table_slot;
    let ic_count = meta.prop_ic_count as usize;
    rt.register_script(
        script_id,
        CompiledScript {
            mod_id,
            funcs,
            const_strings,
            const_syms,
            const_shapes,
            prop_ics: vec![crate::runtime::PropIc::default(); ic_count],
            fast_ics: vec![crate::runtime::FastIc::default(); ic_count],
            const_bigints,
            template_sites,
            env_metas,
            import_cells: Vec::new(),
            import_names: Vec::new(),
            import_namespaces: Vec::new(),
            import_ns_names: Vec::new(),
            module_meta: None,
            module_specifier: None,
            hotness: u32::MAX,
            tier_up_threshold: u32::MAX,
            wasm_bytes: 0,
            lazy_source: None,
            lazy_funcs: Vec::new(),
            is_delazified: false,
        },
    );

    let global_this = JsValue::from_object(rt.global_obj);
    rt.invoke_compiled(script_id, entry_slot, global_this, &[], None)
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

    // Find root env outside scratch so `mod_ctx` escapes on regular heap.
    let mut root_env: Option<GcRef> = None;
    let mut cur = cur_env;
    while let Some(er) = cur {
        root_env = Some(er);
        cur = rt.heap.get_env(er).parent;
    }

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
    let lazy_cfg = rt.lazy_parse_config;
    let compiled = crate::slab_alloc::with_compile_scratch(|| {
        let prog = parse_eval_program_with_lazy(src, caller_strict, allow_new_target, lazy_cfg)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;

        // Reconstruct outer closure environment metadata from `cur_env` chain.
        let mut outer_envs: Vec<Vec<EnvVarInfo>> = Vec::new();
        let mut env_cur = cur_env;
        while let Some(er) = env_cur {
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
            env_cur = env.parent;
        }
        outer_envs.reverse();

        let mut mc = ModuleCompiler::new(rt, script_id);
        mc.module_imports = mod_ctx.import_names.clone();
        mc.module_ns_imports = mod_ctx.import_ns_names.clone();
        match mc.compile_direct_eval(&prog, &outer_envs) {
            Ok(()) => Ok(mc.finish()),
            Err(msg) => Err(crate::slab_alloc::with_scratch_paused(|| msg.clone())),
        }
    });
    let compiled = match compiled {
        Ok(c) => c,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    let lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        Some(std::rc::Rc::<str>::from(src))
    };
    instantiate_and_run_compiled(
        rt,
        script_id,
        compiled,
        lazy_source,
        this_val,
        cur_env,
        mod_ctx,
    )
}

/// Compiles and instantiates an ES module into two table slots `(init_funcs_slot, entry_slot)`.
#[allow(clippy::too_many_arguments)]
pub fn compile_and_instantiate_module(
    rt: &mut Runtime,
    specifier: &str,
    source: Option<std::rc::Rc<str>>,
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

    let compiled = crate::slab_alloc::with_compile_scratch(|| {
        let mut mc = ModuleCompiler::new(rt, script_id);
        mc.module_imports = import_names;
        mc.module_ns_imports = ns_names;
        match mc.compile_module(prog, &outer_envs) {
            Ok(()) => Ok(mc.finish()),
            Err(msg) => Err(crate::slab_alloc::with_scratch_paused(|| msg.clone())),
        }
    });
    let compiled = match compiled {
        Ok(c) => c,
        Err(msg) => {
            let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
            rt.throw_syntax_error(clean);
            return Err(JsThrow);
        }
    };

    let mod_id = match host_module_compile_with_gc_retry(rt, &compiled.wasm) {
        Ok(id) => id,
        Err(rc) => {
            rt.throw_range_error(&format!(
                "Failed to compile generated WebAssembly module (status {rc})"
            ));
            return Err(JsThrow);
        }
    };
    let mut table_slots = vec![0u32; compiled.num_exports as usize];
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
        .map(|m| {
            let table_slot = if m.export_idx != u32::MAX {
                table_slots[m.export_idx as usize]
            } else {
                u32::MAX
            };
            let fast_table_slot = if m.fast_export_idx != u32::MAX {
                table_slots[m.fast_export_idx as usize]
            } else {
                u32::MAX
            };
            let name_sym = rt.interner.intern(&m.name);
            let name_str = rt.heap.alloc_string(m.name);
            CompiledFuncMeta {
                table_slot,
                fast_table_slot,
                fast_arity: m.fast_arity,
                arity: m.arity,
                is_arrow: m.is_arrow,
                is_constructor: m.is_constructor,
                is_strict: m.is_strict,
                is_generator: m.is_generator,
                is_async: m.is_async,
                has_direct_eval: m.has_direct_eval,
                lazy_idx: m.lazy_idx,
                name_sym,
                name_str,
            }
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
    let wasm_bytes = compiled.wasm.len().min(u32::MAX as usize) as u32;
    let tier_up_threshold = compute_tier_up_threshold(funcs.len(), compiled.wasm.len());
    rt.inc_unoptimized_scripts();
    let ic_count = compiled.prop_ic_count as usize;
    rt.register_script(
        script_id,
        CompiledScript {
            mod_id,
            funcs,
            const_strings,
            const_syms: Vec::new(),
            const_shapes: Vec::new(),
            prop_ics: vec![crate::runtime::PropIc::default(); ic_count],
            fast_ics: vec![crate::runtime::FastIc::default(); ic_count],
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
            hotness: 0,
            tier_up_threshold,
            wasm_bytes,
            lazy_source: if compiled.lazy_funcs.is_empty() {
                None
            } else {
                source
            },
            lazy_funcs: compiled.lazy_funcs,
            is_delazified: false,
        },
    );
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

/// Compiles a parsed [`Program`] into a runtime-independent portable WebAssembly
/// module suitable for build-time AOT compilation (`shoken::aot`). All symbols
/// and object-literal shapes are resolved via per-script runtime tables
/// (`js_rt_script_sym` / `js_rt_script_shape`) at load time.
pub fn compile_program_portable(script_id: u32, prog: &Program) -> Result<CompiledProgram, String> {
    let mut mc = ModuleCompiler::new_portable(script_id);
    mc.compile_script(prog)?;
    Ok(mc.finish())
}

/// Reference to a JS property/identifier symbol emitted by the compiler.
#[derive(Clone, Copy, Debug)]
pub(super) enum SymRef {
    /// Runtime-bound `SymId` baked directly as an `i32.const` (dynamic JIT).
    Direct(u32),
    /// Index into `CompiledScript::const_syms` resolved via `js_rt_script_sym` (portable AOT).
    Portable(u32),
}

// ---------------------------------------------------------------------------
// Module-level compiler state
// ---------------------------------------------------------------------------

struct ModuleCompiler<'a> {
    rt: Option<&'a mut Runtime>,
    script_id: u32,
    wasm: WasmModuleBuilder,
    js_fn_type: u32,
    /// WASM type indices for fast register-ABI functions `(rt, env, this, a0..a_{k-1}) -> i64`.
    fast_reg_types: [u32; 4],
    funcs: Vec<PendingFuncMeta>,
    lazy_funcs: Vec<LazyFuncEntry>,
    /// Optional `(defined_func_idx, fast_arity)` per `fn_idx` for direct static calls.
    fast_wasm_fns: Vec<Option<(usize, u8)>>,
    const_strings: Vec<JsString>,
    const_strings_map: crate::fxhash::FxHashMap<JsString, u32>,
    const_syms: Vec<JsString>,
    const_syms_map: crate::fxhash::FxHashMap<JsString, u32>,
    const_shapes: Vec<Vec<u32>>,
    const_bigints: Vec<crate::bigint::JsBigInt>,
    const_bigints_map: crate::fxhash::FxHashMap<crate::bigint::JsBigInt, u32>,
    template_sites: Vec<(Vec<Option<JsString>>, Vec<JsString>)>,
    env_metas: Vec<Vec<(String, bool)>>,
    prop_ic_count: u32,
    ic_get_poly_fn: Option<usize>,
    ic_set_poly_fn: Option<usize>,
    lazy_enter_fn: Option<usize>,
    module_imports: Vec<String>,
    module_ns_imports: Vec<String>,
}

impl<'a> ModuleCompiler<'a> {
    fn new(rt: &'a mut Runtime, script_id: u32) -> Self {
        Self::new_inner(Some(rt), script_id)
    }

    fn new_portable(script_id: u32) -> Self {
        Self::new_inner(None, script_id)
    }

    fn new_inner(rt: Option<&'a mut Runtime>, script_id: u32) -> Self {
        let mut wasm = WasmModuleBuilder::new();
        let js_fn_type = wasm.intern_type(FuncSig {
            params: vec![
                WasmType::I32,
                WasmType::I64,
                WasmType::I32,
                WasmType::I32,
                WasmType::I32,
            ],
            results: vec![WasmType::I32],
        });
        let fast_reg_types = [
            wasm.intern_type(FuncSig {
                params: vec![WasmType::I32, WasmType::I32, WasmType::I64],
                results: vec![WasmType::I64],
            }),
            wasm.intern_type(FuncSig {
                params: vec![WasmType::I32, WasmType::I32, WasmType::I64, WasmType::I64],
                results: vec![WasmType::I64],
            }),
            wasm.intern_type(FuncSig {
                params: vec![
                    WasmType::I32,
                    WasmType::I32,
                    WasmType::I64,
                    WasmType::I64,
                    WasmType::I64,
                ],
                results: vec![WasmType::I64],
            }),
            wasm.intern_type(FuncSig {
                params: vec![
                    WasmType::I32,
                    WasmType::I32,
                    WasmType::I64,
                    WasmType::I64,
                    WasmType::I64,
                    WasmType::I64,
                ],
                results: vec![WasmType::I64],
            }),
        ];
        Self {
            rt,
            script_id,
            wasm,
            js_fn_type,
            fast_reg_types,
            funcs: Vec::new(),
            lazy_funcs: Vec::new(),
            fast_wasm_fns: Vec::new(),
            const_strings: Vec::new(),
            const_strings_map: Default::default(),
            const_syms: Vec::new(),
            const_syms_map: Default::default(),
            const_shapes: Vec::new(),
            const_bigints: Vec::new(),
            const_bigints_map: Default::default(),
            template_sites: Vec::new(),
            env_metas: Vec::new(),
            prop_ic_count: 0,
            ic_get_poly_fn: None,
            ic_set_poly_fn: None,
            lazy_enter_fn: None,
            module_imports: Vec::new(),
            module_ns_imports: Vec::new(),
        }
    }

    fn finish(mut self) -> CompiledProgram {
        if let Some(def_idx) = self.ic_get_poly_fn {
            let body = self.build_ic_get_poly_body();
            self.wasm.set_defined_func_body(def_idx, body);
        }
        if let Some(def_idx) = self.ic_set_poly_fn {
            let body = self.build_ic_set_poly_body();
            self.wasm.set_defined_func_body(def_idx, body);
        }
        if let Some(def_idx) = self.lazy_enter_fn {
            let f_overflow = self.import_fn("js_rt_stack_overflow", 1, false);
            let body = build_lazy_enter_body(f_overflow);
            self.wasm.set_defined_func_body(def_idx, body);
        }
        let num_exports = self.wasm.export_count();
        crate::slab_alloc::with_scratch_paused(|| CompiledProgram {
            wasm: self.wasm.finish(),
            funcs: self.funcs.clone(),
            lazy_funcs: self.lazy_funcs.clone(),
            num_exports,
            const_strings: self.const_strings.clone(),
            const_syms: self.const_syms.clone(),
            const_shapes: self.const_shapes.clone(),
            const_bigints: self.const_bigints.clone(),
            template_sites: self.template_sites.clone(),
            env_metas: self.env_metas.clone(),
            prop_ic_count: self.prop_ic_count,
        })
    }

    pub(super) fn ensure_lazy_enter(&mut self) -> usize {
        if let Some(idx) = self.lazy_enter_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.lazy_enter_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_ic_get_poly(&mut self) -> usize {
        if let Some(idx) = self.ic_get_poly_fn {
            return idx;
        }
        self.wasm.enable_table_import();
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32, WasmType::I64],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ic_get_poly_fn = Some(idx);
        idx
    }

    pub(super) fn ensure_ic_set_poly(&mut self) -> usize {
        if let Some(idx) = self.ic_set_poly_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I32, WasmType::I32, WasmType::I32, WasmType::I32],
            results: vec![WasmType::I32],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.ic_set_poly_fn = Some(idx);
        idx
    }

    /// Builds the per-module shared 4-way polymorphic + prototype-chain +
    /// compiled-getter property GET helper `(rt: i32, ic_ptr: i32, obj_val: i64) -> i64`:
    /// - valid `JsValue`: hit (own data, proto data, or compiled getter result)
    /// - `V_EMPTY`: miss (caller falls back to `js_rt_get_prop_ic`)
    /// - `V_POLY_THROW`: compiled getter threw (`rt.pending_exception` set)
    fn build_ic_get_poly_body(&self) -> FuncBody {
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_VAL: u32 = 2;

        let mut b = FuncBody::new();
        let l_shadow_ptr = b.add_local(3, WasmType::I32);
        let l_objs_ptr = b.add_local(3, WasmType::I32);
        let l_obj_ptr = b.add_local(3, WasmType::I32);
        let l_shape = b.add_local(3, WasmType::I32);
        let l_proto_shape = b.add_local(3, WasmType::I32);
        let l_kind_tag = b.add_local(3, WasmType::I32);
        let l_proto_ok = b.add_local(3, WasmType::I32);
        let l_proto_raw = b.add_local(3, WasmType::I32);
        let l_cur = b.add_local(3, WasmType::I32);
        let l_end = b.add_local(3, WasmType::I32);
        let l_sk = b.add_local(3, WasmType::I32);
        let l_entry_shape = b.add_local(3, WasmType::I32);
        let l_tmp = b.add_local(3, WasmType::I32);
        let l_tmp2 = b.add_local(3, WasmType::I32);
        let l_sp = b.add_local(3, WasmType::I32);
        let l_depth = b.add_local(3, WasmType::I32);
        let l_val = b.add_local(3, WasmType::I64);

        // l_objs_ptr = *(u32*)(rt + RT_OFF_OBJECTS_PTR)
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_tee(l_objs_ptr);

        // l_obj_ptr = l_objs_ptr + ((P_OBJ_VAL as i32) << OBJ_SLOT_SHIFT)
        b.local_get(P_OBJ_VAL);
        b.i32_wrap_i64();
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_obj_ptr);

        b.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_tee(l_shape);
        b.i32_const(crate::gc::FAST_IC_SHAPE_PROTO_BIT as i32);
        b.i32_or();
        b.local_set(l_proto_shape);

        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_tee(l_kind_tag);
        b.i32_const(crate::gc::OBJ_KIND_MAX_PROTO_CACHEABLE as i32);
        b.i32_le_u();
        b.local_get(P_IC);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_EPOCH);
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_PROTO_EPOCH);
        b.i32_eq();
        b.i32_and();
        b.local_set(l_proto_ok);

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        b.local_set(l_proto_raw);

        b.local_get(P_IC);
        b.local_set(l_cur);
        b.local_get(P_IC);
        b.i32_const(crate::gc::FAST_IC_ENTRIES_BYTES as i32);
        b.i32_add();
        b.local_set(l_end);

        b.loop_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SHAPE);
        b.local_tee(l_entry_shape);
        b.local_get(l_shape);
        b.i32_eq();
        b.if_void();
        // Own data (high bit 0): requires Ordinary (l_kind_tag == 0).
        b.local_get(l_kind_tag);
        b.i32_eqz();
        b.if_void();
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp);
        b.select();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.return_op();
        b.end();
        b.else_op();
        // Proto data or proto getter (high bit 1).
        b.local_get(l_entry_shape);
        b.local_get(l_proto_shape);
        b.i32_eq();
        b.local_get(l_proto_ok);
        b.i32_and();
        b.local_get(l_proto_raw);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_PROTO_REF);
        b.i32_eq();
        b.i32_and();
        b.if_void();

        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.local_tee(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.local_tee(l_entry_shape); // reuse for kind
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_DATA as i32);
        b.i32_eq();
        b.if_void();
        // Proto data: return holder.slots[l_sk & 0xFFFF] directly in RAX.
        b.local_get(l_objs_ptr);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_set(l_tmp);

        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp2);
        b.local_get(l_tmp);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp2);
        b.select();
        b.local_get(l_sk);
        b.i32_const(0xFFFF);
        b.i32_and();
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.return_op();
        b.else_op();
        // Proto compiled getter (`kind == FAST_IC_KIND_PROTO_GETTER`).
        b.local_get(l_entry_shape);
        b.i32_const(crate::gc::FAST_IC_KIND_PROTO_GETTER as i32);
        b.i32_eq();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        // l_tmp = fn_ptr for getter_ref
        b.local_get(l_objs_ptr);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp);

        // Verify same-script non-slow compiled function.
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        b.i32_eq();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        b.i32_eqz();
        b.i32_and();
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        b.i32_const(self.script_id as i32);
        b.i32_eq();
        b.i32_and();
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        b.i32_const(crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK as i32);
        b.i32_and();
        b.i32_eqz();
        b.i32_and();
        b.if_void();

        // Fast register-ABI getter dispatch (`fast_arity == 0 && env_raw == u32::MAX`):
        // zero ShadowStack push/pop while still checking/bumping `rt.call_depth` so
        // infinitely recursive leaf getters throw catchable `RangeError`.
        b.local_get(l_tmp);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FAST_ARITY);
        b.i32_eqz();
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.i32_const(-1);
        b.i32_eq();
        b.i32_and();
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.i32_and();
        b.if_void();
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(P_RT_H);
        b.i32_const(-1);
        b.local_get(P_OBJ_VAL);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_FAST_TABLE_SLOT);
        b.call_indirect(self.fast_reg_types[0], 0);
        b.local_set(l_val);
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_get(l_val);
        b.i64_const(V_EMPTY as i64);
        b.i64_eq();
        b.if_void();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();
        b.end();
        b.local_get(l_val);
        b.return_op();
        b.end();

        // Standard ABI getter fallback: verify call_depth and 3 ShadowStack slots.
        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        b.i32_lt_u();
        b.local_get(P_RT_H);
        b.i32_load(2, 0); // shadow.sp
        b.local_tee(l_sp);
        b.i32_const(3);
        b.i32_add();
        b.local_get(P_RT_H);
        b.i32_load(2, 4); // shadow.cap
        b.i32_le_u();
        b.i32_and();
        b.if_void();

        // Root getter at shadow[l_sp], ret = V_UNDEFINED at [l_sp+1], this = obj_val at [l_sp+2].
        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_tee(l_shadow_ptr);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_tmp2);
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_HOLDER_REF);
        b.i64_extend_i32_u();
        b.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        b.i64_or();
        b.i64_store(3, 0);

        b.local_get(l_tmp2);
        b.i64_const(V_UNDEFINED as i64);
        b.i64_store(3, 8);

        b.local_get(l_tmp2);
        b.local_get(P_OBJ_VAL);
        b.i64_store(3, 16);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_const(3);
        b.i32_add();
        b.i32_store(2, 0);

        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_add();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        // call_indirect(rt, (l_sp + 1) | ((l_sp + 2) << 32), 0, 0, env_raw, table_slot)
        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_const(1);
        b.i32_add();
        b.i64_extend_i32_u();
        b.local_get(l_sp);
        b.i32_const(2);
        b.i32_add();
        b.i64_extend_i32_u();
        b.i64_const(32);
        b.i64_shl();
        b.i64_or();
        b.i32_const(0);
        b.i32_const(0);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        b.local_get(l_tmp);
        b.i32_load(2, crate::gc::OBJ_OFF_FN_TABLE_SLOT);
        b.call_indirect(self.js_fn_type, 0);
        b.local_set(l_sk); // reuse l_sk for call status

        // Restore call_depth, read ret val, restore shadow.sp.
        b.local_get(P_RT_H);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        b.local_get(l_tmp2);
        b.i64_load(3, 8);
        b.local_set(l_val);

        b.local_get(P_RT_H);
        b.local_get(l_sp);
        b.i32_store(2, 0);

        b.local_get(l_sk);
        b.i32_eqz();
        b.if_void();
        b.local_get(l_val);
        b.return_op();
        b.end();
        b.i64_const(V_POLY_THROW as i64);
        b.return_op();

        b.end(); // standard getter depth/shadow guard
        b.end(); // fn valid
        b.end(); // proto getter guard
        b.end(); // proto data vs getter
        b.end(); // proto match
        b.end(); // own vs proto

        b.local_get(l_cur);
        b.i32_const(crate::gc::FAST_IC_ENTRY_STRIDE as i32);
        b.i32_add();
        b.local_tee(l_cur);
        b.local_get(l_end);
        b.i32_lt_u();
        b.br_if(0);
        b.end(); // loop

        b.i64_const(V_EMPTY as i64); // miss
        b
    }

    /// Builds the per-module shared 4-way polymorphic own-writable property SET
    /// helper `(rt, ic_ptr, obj_slot, val_slot) -> i32`:
    /// - `0`: hit (stored `shadow[val_slot]` into `obj.slots[slot]`)
    /// - `2`: miss (caller falls back to `js_rt_set_prop_ic`)
    fn build_ic_set_poly_body(&self) -> FuncBody {
        const P_RT_H: u32 = 0;
        const P_IC: u32 = 1;
        const P_OBJ_SLOT: u32 = 2;
        const P_VAL_SLOT: u32 = 3;

        let mut b = FuncBody::new();
        let l_shadow_ptr = b.add_local(4, WasmType::I32);
        let l_obj_ptr = b.add_local(4, WasmType::I32);
        let l_shape = b.add_local(4, WasmType::I32);
        let l_cur = b.add_local(4, WasmType::I32);
        let l_end = b.add_local(4, WasmType::I32);
        let l_sk = b.add_local(4, WasmType::I32);
        let l_tmp = b.add_local(4, WasmType::I32);

        b.local_get(P_RT_H);
        b.i32_load(2, 8);
        b.local_set(l_shadow_ptr);

        b.local_get(P_RT_H);
        b.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        b.local_get(l_shadow_ptr);
        b.local_get(P_OBJ_SLOT);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i32_load(2, 0);
        b.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        b.i32_shl();
        b.i32_add();
        b.local_tee(l_obj_ptr);

        // Must be Ordinary and not a prototype.
        b.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        b.local_get(l_obj_ptr);
        b.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        b.i32_or();
        b.if_void();
        b.i32_const(2);
        b.return_op();
        b.end();

        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        b.local_set(l_shape);

        b.local_get(P_IC);
        b.local_set(l_cur);
        b.local_get(P_IC);
        b.i32_const(crate::gc::FAST_IC_ENTRIES_BYTES as i32);
        b.i32_add();
        b.local_set(l_end);

        b.loop_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SHAPE);
        b.local_get(l_shape);
        b.i32_eq();
        b.if_void();
        b.local_get(l_cur);
        b.i32_load(2, crate::gc::FAST_IC_OFF_SLOT_KIND);
        b.local_tee(l_sk);
        b.i32_const(16);
        b.i32_shr_u();
        b.i32_eqz();
        b.if_void();
        b.local_get(l_obj_ptr);
        b.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        b.local_tee(l_tmp);
        b.local_get(l_obj_ptr);
        b.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        b.i32_add();
        b.local_get(l_tmp);
        b.select();
        b.local_get(l_sk);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.local_get(l_shadow_ptr);
        b.local_get(P_VAL_SLOT);
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.i64_store(3, 0);
        b.i32_const(0);
        b.return_op();
        b.end();
        b.end();

        b.local_get(l_cur);
        b.i32_const(crate::gc::FAST_IC_ENTRY_STRIDE as i32);
        b.i32_add();
        b.local_tee(l_cur);
        b.local_get(l_end);
        b.i32_lt_u();
        b.br_if(0);
        b.end();

        b.i32_const(2);
        b
    }

    pub(super) fn alloc_prop_ic(&mut self) -> u32 {
        let idx = self.prop_ic_count;
        self.prop_ic_count += 1;
        idx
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

    fn import_fn_sig(&mut self, name: &str, params: &[WasmType], has_i32_result: bool) -> u32 {
        self.wasm.import_func(
            name,
            FuncSig {
                params: params.to_vec(),
                results: if has_i32_result {
                    vec![WasmType::I32]
                } else {
                    Vec::new()
                },
            },
        )
    }

    fn import_fn_sig_ret(&mut self, name: &str, params: &[WasmType], results: &[WasmType]) -> u32 {
        self.wasm.import_func(
            name,
            FuncSig {
                params: params.to_vec(),
                results: results.to_vec(),
            },
        )
    }

    fn intern_portable_sym(&mut self, s: &JsString) -> u32 {
        if let Some(&idx) = self.const_syms_map.get(s) {
            return idx;
        }
        let idx = self.const_syms.len() as u32;
        self.const_syms.push(s.clone());
        self.const_syms_map.insert(s.clone(), idx);
        idx
    }

    fn intern_sym(&mut self, name: &str) -> SymRef {
        if name == "length" {
            return SymRef::Direct(crate::intern::SYM_LENGTH.0);
        }
        if let Some(rt) = self.rt.as_mut() {
            let id = crate::slab_alloc::with_scratch_paused(|| rt.interner.intern(name).0);
            SymRef::Direct(id)
        } else {
            let s = JsString::from_str_slice(name);
            SymRef::Portable(self.intern_portable_sym(&s))
        }
    }

    fn intern_js_sym(&mut self, s: &JsString) -> SymRef {
        if let Some(rt) = self.rt.as_mut() {
            let id = crate::slab_alloc::with_scratch_paused(|| rt.interner.intern_js_string(s).0);
            SymRef::Direct(id)
        } else {
            SymRef::Portable(self.intern_portable_sym(s))
        }
    }

    fn ensure_global_lex_cell(&mut self, sym: SymRef) -> Option<u32> {
        if let (Some(rt), SymRef::Direct(sym_id)) = (self.rt.as_deref_mut(), sym) {
            let idx = crate::slab_alloc::with_scratch_paused(|| {
                rt.ensure_global_lex_cell(crate::value::SymId(sym_id))
            });
            (idx < (1 << 24)).then_some(idx)
        } else {
            None
        }
    }

    fn lookup_global_lex_cell(&self, name: &str) -> Option<(SymRef, u32)> {
        let rt = self.rt.as_deref()?;
        let sym_id = rt.interner.lookup(name)?;
        let idx = rt.lookup_global_lex_cell_idx(sym_id)?;
        (idx < (1 << 24)).then_some((SymRef::Direct(sym_id.0), idx))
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
        let export_idx = self.wasm.export_count();
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: prog.strict,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            fast_arity: 0xFF,
            export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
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
            FuncCompileFlags {
                is_strict: prog.strict,
                is_script: true,
                ..FuncCompileFlags::default()
            },
            None,
            &[],
            &HashMap::default(),
            None,
        )?;
        self.wasm.set_defined_func_body(slot_idx, body);
        Ok(())
    }

    fn compile_direct_eval(
        &mut self,
        prog: &Program,
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<(), String> {
        let export_idx = self.wasm.export_count();
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: prog.strict,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            fast_arity: 0xFF,
            export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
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
            FuncCompileFlags {
                is_strict: prog.strict,
                is_direct_eval: true,
                ..FuncCompileFlags::default()
            },
            None,
            outer_envs,
            &HashMap::default(),
            None,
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
        let init_export_idx = self.wasm.export_count();
        let init_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            fast_arity: 0xFF,
            export_idx: init_export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
            name: String::new(),
        });
        let init_slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{init_idx}"), self.js_fn_type);

        // f1: Module body evaluator (runs at evaluation time with `this = undefined`, `P_ENV = module.env`).
        let entry_export_idx = self.wasm.export_count();
        let entry_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            fast_arity: 0xFF,
            export_idx: entry_export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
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
            FuncCompileFlags {
                is_strict: true,
                ..FuncCompileFlags::default()
            },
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
            FuncCompileFlags {
                is_strict: true,
                has_direct_eval,
                ..FuncCompileFlags::default()
            },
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
        self.fast_wasm_fns.push(None);
        idx
    }

    /// Pre-analyzes whether a nested function is eligible for a fast register-ABI
    /// entry point `(rt, env, this_val, a0..a_{k-1}) -> i64` and returns its
    /// `(param_count, analysis, captured_names, unboxed_locals)` when eligible.
    fn check_fast_reg_eligibility(
        func: &FuncNode,
        is_fn_expr: bool,
        base_ctor_init_fields: bool,
        disallow_fast_reg: bool,
    ) -> Option<(u8, capture::FastFuncAnalysis)> {
        if disallow_fast_reg
            || base_ctor_init_fields
            || func.lazy.is_some()
            || func.is_generator
            || func.is_async
            || func.rest.is_some()
            || func.params.len() > 3
            || (is_fn_expr && !func.is_arrow && !func.is_method && func.name.is_some())
        {
            return None;
        }
        // Require distinct simple identifier parameters (no defaults/destructuring/duplicates).
        let mut pnames = HashSet::default();
        for p in &func.params {
            let Pattern::Ident(name) = p else {
                return None;
            };
            if !pnames.insert(name.as_str()) {
                return None;
            }
        }
        if func.params.iter().any(pattern_has_direct_eval) || stmts_have_direct_eval(&func.body) {
            return None;
        }
        if !func.is_arrow && stmts_reference_ident(&func.body, "arguments") {
            return None;
        }
        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for s in &func.body {
            collect_captures_in_stmt(s, false, &mut captured_names, &mut arrow_uses_this);
        }
        if arrow_uses_this && !func.is_arrow {
            return None;
        }
        let unboxed_locals = num_analysis::infer_local_numeric_kinds(
            &func.params,
            None,
            &func.body,
            &captured_names,
        );
        let analysis = analyze_fast_func(&func.body, &unboxed_locals);
        if analysis.uses_new_target_or_super {
            return None;
        }
        if analysis.uses_this && !func.is_strict && !func.is_arrow {
            return None;
        }
        Some((func.params.len() as u8, analysis))
    }

    /// Pre-reserves `(fn_idx, abi_slot_idx, fast_slot_idx, fast_arity)` for an
    /// eligible hoisted `function` declaration so recursive and sibling calls
    /// can emit direct static WASM `call_defined`.
    fn pre_reserve_fast_nested_function(
        &mut self,
        func: &FuncNode,
        is_constructor: bool,
    ) -> Option<(u32, usize, usize, u8)> {
        let (fast_arity, _) = Self::check_fast_reg_eligibility(func, false, false, false)?;
        let arity = func.params.len() as u32;
        let export_idx = self.wasm.export_count();
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity,
            is_arrow: func.is_arrow,
            is_constructor: is_constructor && !func.is_generator && !func.is_async,
            is_strict: func.is_strict,
            is_generator: func.is_generator,
            is_async: func.is_async,
            has_direct_eval: false,
            fast_arity,
            export_idx,
            fast_export_idx: export_idx + 1,
            lazy_idx: u32::MAX,
            name: func.name.clone().unwrap_or_default(),
        });
        let abi_slot_idx = self
            .wasm
            .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);
        let fast_slot_idx = self.wasm.reserve_defined_func(
            format!("r{fn_idx}"),
            self.fast_reg_types[fast_arity as usize],
        );
        self.fast_wasm_fns[fn_idx as usize] = Some((fast_slot_idx, fast_arity));
        Some((fn_idx, abi_slot_idx, fast_slot_idx, fast_arity))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_nested_function(
        &mut self,
        func: &FuncNode,
        outer_envs: &[Vec<EnvVarInfo>],
        is_constructor: bool,
        is_fn_expr: bool,
    ) -> Result<u32, String> {
        self.compile_nested_function_full(
            func,
            outer_envs,
            &HashMap::default(),
            is_constructor,
            is_fn_expr,
            false,
            false,
            false,
            None,
        )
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
        self.compile_nested_function_full(
            func,
            outer_envs,
            &HashMap::default(),
            is_constructor,
            is_fn_expr,
            in_static_class_member,
            base_ctor_init_fields,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_nested_function_full(
        &mut self,
        func: &FuncNode,
        outer_envs: &[Vec<EnvVarInfo>],
        outer_direct_fns: &HashMap<String, DirectFnInfo>,
        is_constructor: bool,
        is_fn_expr: bool,
        in_static_class_member: bool,
        base_ctor_init_fields: bool,
        disallow_fast_reg: bool,
        pre_reserved: Option<(u32, usize, usize, u8)>,
    ) -> Result<u32, String> {
        // ECMA-262 ExpectedArgumentCount: count params before the first default initializer.
        let arity = func
            .params
            .iter()
            .take_while(|p| !matches!(p, Pattern::Default { .. }))
            .count() as u32;

        // Deferred lazy function: emit zero WASM code upfront and record a
        // compact descriptor on `self.lazy_funcs` for on-demand delazification.
        if let Some(lazy) = &func.lazy {
            debug_assert!(pre_reserved.is_none());
            let lazy_idx = self.lazy_funcs.len() as u32;
            let fn_idx = self.reserve_func(PendingFuncMeta {
                arity,
                is_arrow: func.is_arrow,
                is_constructor: is_constructor && !func.is_generator && !func.is_async,
                is_strict: func.is_strict,
                is_generator: func.is_generator,
                is_async: func.is_async,
                has_direct_eval: lazy.has_direct_eval,
                fast_arity: 0xFF,
                export_idx: u32::MAX,
                fast_export_idx: u32::MAX,
                lazy_idx,
                name: func.name.clone().unwrap_or_default(),
            });
            let outer_snap: Vec<Vec<(String, u32, bool)>> = outer_envs
                .iter()
                .map(|frame| {
                    frame
                        .iter()
                        .map(|v| (v.name.clone(), v.slot, v.is_const))
                        .collect()
                })
                .collect();
            self.lazy_funcs.push(LazyFuncEntry {
                func_idx: fn_idx,
                params_start: lazy.params_start,
                body_start: lazy.body_start,
                body_end: lazy.body_end,
                ctx: crate::parser::LazyFuncContext {
                    name: func.name.clone(),
                    is_arrow: func.is_arrow,
                    is_method: func.is_method,
                    is_generator: func.is_generator,
                    is_async: func.is_async,
                    parent_strict: lazy.parent_strict,
                    is_module: lazy.is_module,
                    in_method: lazy.in_method,
                    in_derived_ctor: lazy.in_derived_ctor,
                    allow_new_target: lazy.allow_new_target,
                },
                outer_envs: outer_snap,
                module_imports: self.module_imports.clone(),
                module_ns_imports: self.module_ns_imports.clone(),
                self_expr_name: if is_fn_expr && !func.is_arrow && !func.is_method {
                    func.name.clone()
                } else {
                    None
                },
                is_constructor,
                in_static_class_member,
                compiled: None,
            });
            return Ok(fn_idx);
        }

        let fast_elig = Self::check_fast_reg_eligibility(
            func,
            is_fn_expr,
            base_ctor_init_fields,
            disallow_fast_reg,
        );
        let (fn_idx, abi_slot_idx, fast_info) = if let Some((fidx, abi_s, fast_s, farity)) =
            pre_reserved
        {
            let (_, analysis) = fast_elig.expect("pre-reserved fast function must be eligible");
            (fidx, abi_s, Some((fast_s, farity, analysis)))
        } else {
            let export_idx = self.wasm.export_count();
            let (fast_arity, fast_export_idx) = match fast_elig {
                Some((k, _)) => (k, export_idx + 1),
                None => (0xFF, u32::MAX),
            };
            let fn_idx = self.reserve_func(PendingFuncMeta {
                arity,
                is_arrow: func.is_arrow,
                is_constructor: is_constructor && !func.is_generator && !func.is_async,
                is_strict: func.is_strict,
                is_generator: func.is_generator,
                is_async: func.is_async,
                has_direct_eval: false,
                fast_arity,
                export_idx,
                fast_export_idx,
                lazy_idx: u32::MAX,
                name: func.name.clone().unwrap_or_default(),
            });
            let abi_slot_idx = self
                .wasm
                .reserve_defined_func(format!("f{fn_idx}"), self.js_fn_type);
            let fast_info = if let Some((k, analysis)) = fast_elig {
                let fast_slot_idx = self
                    .wasm
                    .reserve_defined_func(format!("r{fn_idx}"), self.fast_reg_types[k as usize]);
                self.fast_wasm_fns[fn_idx as usize] = Some((fast_slot_idx, k));
                Some((fast_slot_idx, k, analysis))
            } else {
                None
            };
            (fn_idx, abi_slot_idx, fast_info)
        };

        if let Some((fast_slot_idx, fast_arity, analysis)) = fast_info {
            let is_leaf = !analysis.has_calls;
            let fast_body = self.compile_function_body(
                fn_idx,
                &func.params,
                None,
                &func.body,
                FuncCompileFlags {
                    is_strict: func.is_strict,
                    is_arrow: func.is_arrow,
                    is_generator: false,
                    is_async: false,
                    in_static_class_member,
                    base_ctor_init_fields: false,
                    ..FuncCompileFlags::default()
                },
                None,
                outer_envs,
                outer_direct_fns,
                Some((fast_arity, analysis)),
            )?;
            self.wasm.set_defined_func_body(fast_slot_idx, fast_body);
            let thunk = build_fast_abi_thunk(fast_slot_idx, fast_arity, is_leaf);
            self.wasm.set_defined_func_body(abi_slot_idx, thunk);
            return Ok(fn_idx);
        }

        let body = self.compile_function_body(
            fn_idx,
            &func.params,
            func.rest.as_deref(),
            &func.body,
            FuncCompileFlags {
                is_strict: func.is_strict,
                is_arrow: func.is_arrow,
                is_generator: func.is_generator,
                is_async: func.is_async,
                in_static_class_member,
                base_ctor_init_fields,
                ..FuncCompileFlags::default()
            },
            if is_fn_expr && !func.is_arrow && !func.is_method {
                func.name.as_deref()
            } else {
                None
            },
            outer_envs,
            outer_direct_fns,
            None,
        )?;
        self.wasm.set_defined_func_body(abi_slot_idx, body);
        Ok(fn_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_instance_init_function(
        &mut self,
        has_instance_brand: bool,
        instance_fields: &[(Option<usize>, &PropKey, Option<&Expr>, bool)],
        outer_envs: &[Vec<EnvVarInfo>],
    ) -> Result<u32, String> {
        let export_idx = self.wasm.export_count();
        let fn_idx = self.reserve_func(PendingFuncMeta {
            arity: 0,
            is_arrow: false,
            is_constructor: false,
            is_strict: true,
            is_generator: false,
            is_async: false,
            has_direct_eval: false,
            fast_arity: 0xFF,
            export_idx,
            fast_export_idx: u32::MAX,
            lazy_idx: u32::MAX,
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
        self.funcs[fn_idx as usize].has_direct_eval = has_direct_eval;

        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            FuncCompileFlags {
                is_strict: true,
                has_direct_eval,
                ..FuncCompileFlags::default()
            },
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
            fc.emit_copy_this_to_rel(tmp);
            fc.emit_var_init("$this", tmp)?;
        }

        let this_slot = fc.alloc_slot();
        fc.emit_copy_this_to_rel(this_slot);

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
        fc.emit_copy_rel_to_ret(fc.ret_tmp_slot);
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
        mut flags: FuncCompileFlags,
        self_expr_name: Option<&str>,
        outer_envs: &[Vec<EnvVarInfo>],
        outer_direct_fns: &HashMap<String, DirectFnInfo>,
        fast_reg: Option<(u8, capture::FastFuncAnalysis)>,
    ) -> Result<FuncBody, String> {
        crate::slab_alloc::with_scratch_checkpoint(|| {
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
            if arrow_uses_this && !flags.is_arrow {
                captured_names.insert("$this".to_owned());
            }

            flags.has_direct_eval = params.iter().any(pattern_has_direct_eval)
                || rest.is_some_and(pattern_has_direct_eval)
                || stmts_have_direct_eval(stmts);
            self.funcs[fn_idx as usize].has_direct_eval = flags.has_direct_eval;
            let uses_arguments = !flags.is_arrow
                && !flags.is_script
                && !flags.is_direct_eval
                && (flags.has_direct_eval || stmts_reference_ident(stmts, "arguments"));

            let unboxed_locals = if !flags.is_generator
                && !flags.is_async
                && !flags.has_direct_eval
                && !flags.is_direct_eval
                && !flags.is_script
            {
                num_analysis::infer_local_numeric_kinds(params, rest, stmts, &captured_names)
            } else {
                HashMap::default()
            };
            let mut fc = FuncCompiler::new_with_fast(
                self,
                fn_idx,
                flags,
                captured_names,
                outer_envs.to_vec(),
                outer_direct_fns.clone(),
                fast_reg,
            );
            fc.unboxed_locals = unboxed_locals;

            fc.compile_body(
                params,
                rest,
                stmts,
                self_expr_name,
                uses_arguments,
                arrow_uses_this,
            )?;
            crate::slab_alloc::with_scratch_paused(|| fc.finish())
        })
    }
}

/// Statically resolved direct-call target for a non-reassigned same-script
/// function declaration or `const` function binding.
#[derive(Clone, Copy, Debug)]
pub(super) struct DirectFnInfo {
    /// Defined-function index in `ModuleCompiler::wasm` for direct `call_defined`.
    pub fast_wasm_fn_idx: usize,
    /// Number of formal parameters (`0..=3`) accepted by the fast register entry.
    pub param_count: u8,
    /// Active `JsEnv` nesting depth (`outer_envs.len() + local_envs.len()`) when
    /// the closure is created (`0` = no env, `env_raw = u32::MAX`).
    pub env_depth: usize,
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
    /// Local slot on `ShadowStack` (`frame_base + slot`), optionally shadowed
    /// in a WASM `i64` local register (`wasm_local`) for zero-load reads and
    /// Cranelift SSA promotion on synchronous non-eval functions.
    Local {
        slot: u32,
        wasm_local: Option<u32>,
        is_const: bool,
        tdz: bool,
    },
    /// Formal parameter of a lazy-frame fast register-ABI function: lives in
    /// WASM parameter `wasm_local` (`i64`) and is rooted at `ShadowStack[root_slot]`
    /// on demand whenever a lazy frame is materialized.
    FastParam { wasm_local: u32, root_slot: u32 },
    /// Proven unboxed signed integer local guaranteed in `[-2^48, 2^48]`
    /// (raw WASM `i64` register, zero `ShadowStack` slot, zero GC root).
    UnboxedInt { wasm_local: u32, is_const: bool },
    /// Proven unboxed IEEE-754 JS Number local (raw WASM `f64` register,
    /// zero `ShadowStack` slot, zero GC root).
    UnboxedF64 { wasm_local: u32, is_const: bool },
    /// Captured variable stored in `JsEnv` (`env_depth_from_top` hops from `cur_env`).
    Env {
        env_idx: usize,
        slot: u32,
        is_const: bool,
    },
    /// Top-level script lexical binding (`Runtime::global_lex_cells`).
    GlobalLex {
        sym: SymRef,
        cell_idx: Option<u32>,
        is_const: bool,
    },
    /// Top-level script `var` / hoisted function on `globalThis`.
    GlobalVar { sym: SymRef },
    /// Live ES module import binding (`CompiledScript::import_cells[idx]`).
    ModuleImport { idx: u32 },
    /// ES module namespace import (`CompiledScript::import_namespaces[idx]`).
    ModuleNamespace { idx: u32 },
}

struct ScopeFrame {
    vars: HashMap<String, VarStorage>,
    /// Statically resolved direct-call targets declared in this scope.
    direct_fns: HashMap<String, DirectFnInfo>,
    /// True for a `switch` shared case scope (prevents cross-case `const` TDZ bypass).
    is_switch_scope: bool,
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

/// Compilation mode flags configuring a single [`FuncCompiler`] invocation.
#[derive(Clone, Copy, Debug, Default)]
struct FuncCompileFlags {
    is_strict: bool,
    is_script: bool,
    is_direct_eval: bool,
    has_direct_eval: bool,
    is_arrow: bool,
    is_generator: bool,
    is_async: bool,
    in_static_class_member: bool,
    base_ctor_init_fields: bool,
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
    /// Statically resolved direct-call targets inherited from enclosing scopes.
    outer_direct_fns: HashMap<String, DirectFnInfo>,
    /// Active `JsEnv` layers allocated INSIDE this function (appended after `outer_envs`).
    local_envs: Vec<Vec<EnvVarInfo>>,
    scopes: Vec<ScopeFrame>,

    // Fast register-ABI mode (`(rt, env, this_val, a0..a_{k-1}) -> i64`)
    is_fast_reg: bool,
    param_count: u32,
    fast_param_count: u32,
    is_leaf: bool,
    lazy_frame: bool,
    used_lazy_frame: bool,
    has_try: bool,
    fast_uses_this: bool,
    fast_has_member_access: bool,
    this_only_as_sole_member_recv: bool,
    l_ret_val: u32,
    l_saved_depth: u32,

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
    l_ic_base: u32,
    used_prop_ic: bool,
    /// Pool of reusable scratch WASM `i32` locals for address/shape CSE lowering.
    free_i32_locals: Vec<u32>,
    /// Pool of reusable scratch WASM `i64` locals for register-based value lowering.
    free_i64_locals: Vec<u32>,
    /// Pool of reusable scratch WASM `f64` locals for unboxed FP expression lowering.
    free_f64_locals: Vec<u32>,
    /// Active loop-invariant and basic-block property-shape/slot caches keyed by `var_local`.
    prop_cse: HashMap<u32, prop_cse::CachedObjInfo>,
    /// Statically inferred unboxed numeric locals keyed by `VarDeclarator` AST pointer.
    unboxed_locals: HashMap<usize, num_analysis::LocalNumKind>,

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

    fn new(
        mc: &'a mut ModuleCompiler<'b>,
        fn_idx: u32,
        flags: FuncCompileFlags,
        captured_names: HashSet<String>,
        outer_envs: Vec<Vec<EnvVarInfo>>,
    ) -> Self {
        Self::new_with_fast(
            mc,
            fn_idx,
            flags,
            captured_names,
            outer_envs,
            HashMap::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_fast(
        mc: &'a mut ModuleCompiler<'b>,
        fn_idx: u32,
        flags: FuncCompileFlags,
        captured_names: HashSet<String>,
        outer_envs: Vec<Vec<EnvVarInfo>>,
        outer_direct_fns: HashMap<String, DirectFnInfo>,
        fast_reg: Option<(u8, capture::FastFuncAnalysis)>,
    ) -> Self {
        let (
            is_fast_reg,
            param_count,
            fast_param_count,
            is_leaf,
            lazy_frame,
            has_try,
            fast_uses_this,
            fast_has_member_access,
            this_only_as_sole_member_recv,
        ) = if let Some((k, analysis)) = fast_reg {
            let can_lazy = captured_names.is_empty()
                && !analysis.has_try
                && !analysis.has_boxed_local_or_nested_fn;
            let leaf = !analysis.has_calls;
            let sole_this = leaf
                && !analysis.has_loop
                && analysis.member_access_count == 1
                && analysis.this_ref_count == 1
                && analysis.sole_member_obj_is_this;
            (
                true,
                3 + u32::from(k),
                u32::from(k),
                leaf,
                can_lazy,
                analysis.has_try,
                analysis.uses_this,
                analysis.member_access_count > 0,
                sole_this,
            )
        } else {
            (
                false,
                JS_PARAM_COUNT,
                0,
                false,
                false,
                true,
                false,
                false,
                false,
            )
        };
        let mut body = FuncBody::new();
        let l_frame_base = body.add_local(param_count, WasmType::I32);
        let l_sbase = body.add_local(param_count, WasmType::I32);
        let l_faddr = body.add_local(param_count, WasmType::I32);
        let l_cur_env = body.add_local(param_count, WasmType::I32);
        let l_abrupt = body.add_local(param_count, WasmType::I32);
        let l_tmp_i32_a = body.add_local(param_count, WasmType::I32);
        let l_tmp_i32_b = body.add_local(param_count, WasmType::I32);
        let l_tmp_i64_a = body.add_local(param_count, WasmType::I64);
        let l_tmp_i64_b = body.add_local(param_count, WasmType::I64);
        let l_tmp_f64_a = body.add_local(param_count, WasmType::F64);
        let l_gen_pc = body.add_local(param_count, WasmType::I32);
        let l_gen_num_slots = body.add_local(param_count, WasmType::I32);
        let l_ic_base = body.add_local(param_count, WasmType::I32);
        let l_ret_val = body.add_local(param_count, WasmType::I64);
        let l_saved_depth = body.add_local(param_count, WasmType::I32);
        let is_suspendable = flags.is_generator || flags.is_async;

        Self {
            mc,
            fn_idx,
            is_strict: flags.is_strict,
            is_script: flags.is_script,
            is_direct_eval: flags.is_direct_eval,
            has_direct_eval: flags.has_direct_eval,
            is_arrow: flags.is_arrow,
            is_generator: flags.is_generator,
            is_async: flags.is_async,
            captured_names,
            outer_envs,
            outer_direct_fns,
            local_envs: Vec::new(),
            scopes: Vec::new(),
            is_fast_reg,
            param_count,
            fast_param_count,
            is_leaf,
            lazy_frame,
            used_lazy_frame: false,
            has_try,
            fast_uses_this,
            fast_has_member_access,
            this_only_as_sole_member_recv,
            l_ret_val,
            l_saved_depth,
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
            l_ic_base,
            used_prop_ic: false,
            free_i32_locals: Vec::new(),
            free_i64_locals: Vec::new(),
            free_f64_locals: Vec::new(),
            prop_cse: HashMap::default(),
            unboxed_locals: HashMap::default(),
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
            in_static_class_member: flags.in_static_class_member,
            base_ctor_init_fields: flags.base_ctor_init_fields,
            uses_captured_this: false,
        }
    }

    /// Allocates a `ShadowStack` slot index WITHOUT emitting lazy-frame entry code.
    pub(super) fn alloc_raw_slot(&mut self) -> u32 {
        let s = self.next_slot;
        self.next_slot += 1;
        if self.next_slot > self.max_slots {
            self.max_slots = self.next_slot;
        }
        s
    }

    /// Materializes the `ShadowStack` frame on demand when `self.lazy_frame` is
    /// active and a cold slow path or GC-ref rooting path needs `self.l_faddr`.
    pub(super) fn emit_ensure_lazy_frame(&mut self) {
        if !self.lazy_frame {
            return;
        }
        self.used_lazy_frame = true;
        let lazy_fn = self.mc.ensure_lazy_enter();
        self.body.local_get(self.l_faddr);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(P_RT);
        self.body.i32_load(2, 0);
        self.body.local_set(self.l_frame_base);
        self.body.local_get(P_RT);
        self.body.i32_const(LAZY_FRAME_SLOTS as i32);
        self.body.call_defined(lazy_fn);
        self.body.local_tee(self.l_faddr);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        let target = self.nearest_unwind_depth();
        self.body.br(self.wasm_depth - target);
        self.body.end();
        self.wasm_depth -= 1;
        // Root `this_val` and all formal parameters in slots `0..=fast_param_count`.
        self.body.local_get(self.l_faddr);
        self.body.local_get(P_FAST_THIS);
        self.body.i64_store(3, 0);
        for i in 0..self.fast_param_count {
            self.body.local_get(self.l_faddr);
            self.body.local_get(P_FAST_ARG0 + i);
            self.body.i64_store(3, (i + 1) * 8);
        }
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Roots an `i64` register `loc` onto `ShadowStack` across a subsequent
    /// GC-capable evaluation. In `lazy_frame` mode, skips `ShadowStack` entirely
    /// when `loc` is an Int50 or f64 (`(loc - V_TAG_BASE) >=u (V_INT_LO - V_TAG_BASE)`).
    pub(super) fn emit_root_i64_across_gc(&mut self, loc: u32) {
        if self.lazy_frame {
            let root = self.alloc_raw_slot();
            self.body.local_get(loc);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_sub();
            self.body.i64_const((V_INT_LO - V_TAG_BASE) as i64);
            self.body.i64_lt_u();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_ensure_lazy_frame();
            self.body.local_get(self.l_faddr);
            self.body.local_get(loc);
            self.body.i64_store(3, root * 8);
            self.body.end();
            self.wasm_depth -= 1;
        } else {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(loc);
            self.body.i64_store(3, root * 8);
        }
    }

    fn alloc_slot(&mut self) -> u32 {
        if self.lazy_frame {
            self.emit_ensure_lazy_frame();
        }
        self.alloc_raw_slot()
    }

    fn alloc_temp_block(&mut self, n: u32) -> u32 {
        if self.lazy_frame {
            self.emit_ensure_lazy_frame();
        }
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
        self.emit_p_this();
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
        self.emit_p_this();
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
        self.body.add_local(self.param_count, WasmType::I32)
    }

    pub(super) fn alloc_i32_temp(&mut self) -> u32 {
        if let Some(loc) = self.free_i32_locals.pop() {
            loc
        } else {
            self.body.add_local(self.param_count, WasmType::I32)
        }
    }

    pub(super) fn free_i32_temp(&mut self, loc: u32) {
        self.free_i32_locals.push(loc);
    }

    pub(super) fn alloc_i64_temp(&mut self) -> u32 {
        if let Some(loc) = self.free_i64_locals.pop() {
            loc
        } else {
            self.body.add_local(self.param_count, WasmType::I64)
        }
    }

    pub(super) fn free_i64_temp(&mut self, loc: u32) {
        self.free_i64_locals.push(loc);
    }

    pub(super) fn alloc_f64_temp(&mut self) -> u32 {
        if let Some(loc) = self.free_f64_locals.pop() {
            loc
        } else {
            self.body.add_local(self.param_count, WasmType::F64)
        }
    }

    pub(super) fn free_f64_temp(&mut self, loc: u32) {
        self.free_f64_locals.push(loc);
    }

    /// Allocates an unboxed numeric local (`UnboxedInt`/`UnboxedF64`) when
    /// proven safe by `num_analysis`, otherwise falls back to `alloc_local_var`.
    pub(super) fn alloc_local_var_for_decl(
        &mut self,
        is_const: bool,
        tdz: bool,
        decl_id_opt: Option<usize>,
    ) -> VarStorage {
        if let Some(id) = decl_id_opt
            && let Some(&kind) = self.unboxed_locals.get(&id)
        {
            return match kind {
                num_analysis::LocalNumKind::Int => {
                    let wasm_local = self.body.add_local(self.param_count, WasmType::I64);
                    VarStorage::UnboxedInt {
                        wasm_local,
                        is_const,
                    }
                }
                num_analysis::LocalNumKind::F64 => {
                    let wasm_local = self.body.add_local(self.param_count, WasmType::F64);
                    VarStorage::UnboxedF64 {
                        wasm_local,
                        is_const,
                    }
                }
            };
        }
        self.alloc_local_var(is_const, tdz)
    }

    /// Allocates a local variable backed by a GC-rooted `ShadowStack` slot and,
    /// for synchronous functions without direct `eval`, a shadow WASM `i64`
    /// local register initialized to the same value (`V_EMPTY` or `V_UNDEFINED`).
    pub(super) fn alloc_local_var(&mut self, is_const: bool, tdz: bool) -> VarStorage {
        let slot = self.alloc_slot();
        if tdz {
            self.emit_store_empty(slot);
        } else {
            self.emit_store_undefined(slot);
        }
        let wasm_local = if !self.is_suspendable() && !self.has_direct_eval && !self.is_direct_eval
        {
            let loc = self.body.add_local(self.param_count, WasmType::I64);
            self.body
                .i64_const(if tdz { V_EMPTY } else { V_UNDEFINED } as i64);
            self.body.local_set(loc);
            Some(loc)
        } else {
            None
        };
        VarStorage::Local {
            slot,
            wasm_local,
            is_const,
            tdz,
        }
    }

    /// Pops an `i64` NaN-boxed value from the WASM stack and writes it to both
    /// `wasm_local` (if present) and its GC-rooted `ShadowStack` `slot`.
    pub(super) fn emit_write_local_from_stack(&mut self, slot: u32, wasm_local: Option<u32>) {
        if let Some(loc) = wasm_local {
            self.body.local_set(loc);
            self.body.local_get(self.l_faddr);
            self.body.local_get(loc);
            self.body.i64_store(3, slot * 8);
        } else {
            self.body.local_set(self.l_tmp_i64_a);
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_store(3, slot * 8);
        }
    }

    /// Emits a TDZ check directly against WASM register `loc == V_EMPTY` so
    /// Cranelift's dominator-tree analysis eliminates post-init checks.
    pub(super) fn emit_tdz_check_local(&mut self, name: &str, loc: u32) {
        self.body.local_get(loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        let sym = self.mc.intern_sym(name);
        let f = self.mc.import_fn("js_rt_throw_tdz", 2, true);
        self.body.local_get(P_RT);
        self.emit_sym_ref(sym);
        self.body.call(f);
        self.emit_check_throw();
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Reads a local variable onto the WASM stack (checking TDZ if needed),
    /// using its WASM `i64` local register with zero memory loads when present.
    pub(super) fn emit_read_local_to_stack(
        &mut self,
        name: &str,
        slot: u32,
        wasm_local: Option<u32>,
        tdz: bool,
    ) {
        if let Some(loc) = wasm_local {
            if tdz {
                self.emit_tdz_check_local(name, loc);
            }
            self.body.local_get(loc);
        } else {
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
                self.emit_sym_ref(sym);
                self.body.call(f);
                self.emit_check_throw();
                self.body.end();
                self.wasm_depth -= 1;
            }
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, slot * 8);
        }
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

    /// Extracts `ret_slot: i32` (low 32 bits) from packed `P_RET_THIS`.
    pub(super) fn emit_p_ret(&mut self) {
        self.body.local_get(P_RET_THIS);
        self.body.i32_wrap_i64();
    }

    /// Extracts `this_slot: i32` (high 32 bits) from packed `P_RET_THIS`.
    pub(super) fn emit_p_this(&mut self) {
        self.body.local_get(P_RET_THIS);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
    }

    /// Packs `(frame_base + lo_rel) | ((frame_base + hi_rel) << 32)` into an `i64`.
    pub(super) fn emit_pack_abs_pair(&mut self, lo_rel: u32, hi_rel: u32) {
        self.emit_abs_slot(lo_rel);
        self.body.i64_extend_i32_u();
        self.emit_abs_slot(hi_rel);
        self.body.i64_extend_i32_u();
        self.body.i64_const(32);
        self.body.i64_shl();
        self.body.i64_or();
    }

    /// Calls `js_rt_call` or `js_rt_super_call` via its 5-parameter register-only ABI.
    pub(super) fn emit_call_helper(
        &mut self,
        name: &str,
        callee_slot: u32,
        this_or_nt_slot: u32,
        args_base: u32,
        argc: u32,
        dst: u32,
    ) {
        let f = self.mc.import_fn_sig(
            name,
            &[
                WasmType::I32,
                WasmType::I64,
                WasmType::I32,
                WasmType::I32,
                WasmType::I32,
            ],
            true,
        );
        self.body.local_get(P_RT);
        self.emit_pack_abs_pair(callee_slot, this_or_nt_slot);
        self.emit_abs_slot(args_base);
        self.body.i32_const(argc as i32);
        self.emit_abs_slot(dst);
        self.body.call(f);
    }

    pub(super) fn emit_copy_rel_to_ret(&mut self, src_rel: u32) {
        self.body.local_get(self.l_sbase);
        self.emit_p_ret();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, src_rel * 8);
        self.body.i64_store(3, 0);
    }

    pub(super) fn emit_copy_rel_to_this(&mut self, src_rel: u32) {
        self.body.local_get(self.l_sbase);
        self.emit_p_this();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, src_rel * 8);
        self.body.i64_store(3, 0);
    }

    pub(super) fn emit_copy_this_to_rel(&mut self, dst_rel: u32) {
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_sbase);
        self.emit_p_this();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i64_load(3, 0);
        self.body.i64_store(3, dst_rel * 8);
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
                direct_fns: HashMap::default(),
                is_switch_scope: false,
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
            direct_fns: HashMap::default(),
            is_switch_scope: false,
            env_idx: Some(env_idx),
            saved_env_local,
            saved_env_slot,
            env_root_slot: Some(root_slot),
        });
        Some((env_idx, root_slot))
    }

    /// Resolves `name` to a statically known, non-reassigned same-script direct
    /// call target (`DirectFnInfo`), stopping at any shadowing lexical binding.
    pub(super) fn resolve_direct_fn(&self, name: &str) -> Option<DirectFnInfo> {
        if self.has_direct_eval || self.is_direct_eval || self.is_suspendable() {
            return None;
        }
        for scope in self.scopes.iter().rev() {
            if let Some(&info) = scope.direct_fns.get(name) {
                return Some(info);
            }
            if scope.vars.contains_key(name) {
                return None;
            }
        }
        self.outer_direct_fns.get(name).copied()
    }

    /// Snapshots all visible non-shadowed direct-call targets for passing into a
    /// nested function compilation.
    pub(super) fn all_direct_fns_snapshot(&self) -> HashMap<String, DirectFnInfo> {
        if self.has_direct_eval || self.is_direct_eval {
            return HashMap::default();
        }
        let mut out = self.outer_direct_fns.clone();
        for scope in &self.scopes {
            for name in scope.vars.keys() {
                if !scope.direct_fns.contains_key(name) {
                    out.remove(name);
                }
            }
            for (name, &info) in &scope.direct_fns {
                out.insert(name.clone(), info);
            }
        }
        out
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

    pub(super) fn emit_sym_ref(&mut self, sym: SymRef) {
        match sym {
            SymRef::Direct(id) => self.body.i32_const(id as i32),
            SymRef::Portable(idx) => {
                let f = self.mc.import_fn("js_rt_script_sym", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.body.call(f);
            }
        }
    }

    /// Emits an inline monomorphic own-data-property GET fast path directly in
    /// WASM, falling back to `js_rt_get_prop_ic` only on cache miss, exotic
    /// receiver, or prototype-chain lookup.
    pub(super) fn emit_get_prop_ic(&mut self, obj_slot: u32, sym: SymRef, dst_slot: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let f = self.mc.import_fn_sig(
            "js_rt_get_prop_ic",
            &[
                WasmType::I32,
                WasmType::I64,
                WasmType::I32,
                WasmType::I32,
                WasmType::I32,
            ],
            true,
        );

        self.body.block_void();
        self.wasm_depth += 1;

        // 0. Fast inline `String.length` when property key is statically `"length"`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, obj_slot * 8 + 4);
            self.body.i32_const(TAG_STRING as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_STRINGS_PTR);
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, obj_slot * 8);
            self.body.i32_const(crate::gc::STR_SLOT_SHIFT as i32);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.i32_load(2, crate::gc::STR_OFF_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(1);
            self.body.end();
        }

        // 1. Tag check: `hi32(shadow[obj_slot]) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);

        // 2b. Fast inline `Array.length` when property key is statically `"length"`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(2);
            self.body.end();
        }

        // 3. Monomorphic Entry 0 own-data hit (proto entries set high bit on shape):
        //    `obj.shape == fast_ic[ic].entries[0].shape && obj.kind_tag == 0`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: select inline vs heap slot base and load `slots[slot]`.
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i64_load(3, 0);
        self.body.i64_store(3, dst_slot * 8);
        self.body.br(2);
        self.body.end(); // inner if

        // 4b. Polymorphic / prototype-chain / compiled-getter helper.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_get_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, obj_slot * 8);
            self.body.call_defined(poly_fn);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(V_POLY_THROW as i64);
            self.body.i64_eq();
            self.emit_check_throw();
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_store(3, dst_slot * 8);
            self.body.br(2); // exits inner if (0), outer if (1), $done (2)
            self.body.end();
        }

        self.body.end(); // outer if
        self.wasm_depth -= 1;

        // 5. Cold miss path.
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline 4-way own-writable-data-property SET fast path directly
    /// in WASM (Entry 0 inline + shared `$__ic_set_poly` on miss), falling back
    /// to `js_rt_set_prop_ic` on cache miss, shape transition, prototype
    /// mutation, or non-ordinary receiver.
    pub(super) fn emit_set_prop_ic(&mut self, obj_slot: u32, sym: SymRef, val_slot: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let strict_hi = if self.is_strict { 1u64 << 32 } else { 0u64 };
        let f = self.mc.import_fn_sig(
            "js_rt_set_prop_ic",
            &[
                WasmType::I32,
                WasmType::I64,
                WasmType::I32,
                WasmType::I64,
                WasmType::I32,
            ],
            true,
        );

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Tag check: `hi32(shadow[obj_slot]) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. Monomorphic Entry 0 own-writable hit (proto entries set high bit on shape):
        //    `obj.shape == fast_ic[ic].entries[0].shape && (obj.kind_tag | obj.is_proto) == 0`.
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: select inline vs heap slot base and store `shadow[val_slot]`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, val_slot * 8);
        self.body.i64_store(3, 0);
        self.body.br(2);
        self.body.end(); // inner if

        // 4b. Polymorphic own-writable SET helper.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_set_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.emit_abs_slot(obj_slot);
            self.emit_abs_slot(val_slot);
            self.body.call_defined(poly_fn);
            self.body.i32_eqz();
            self.body.br_if(1);
        }

        self.body.end(); // outer if

        // 5. Cold miss path.
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
        match sym {
            SymRef::Direct(id) => {
                self.body.i64_const((strict_hi | (id as u64)) as i64);
            }
            SymRef::Portable(idx) => {
                let fs = self.mc.import_fn("js_rt_script_sym", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.body.call(fs);
                self.body.i64_extend_i32_u();
                if strict_hi != 0 {
                    self.body.i64_const(strict_hi as i64);
                    self.body.i64_or();
                }
            }
        }
        self.emit_abs_slot(val_slot);
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline dense-array element GET fast path directly in WASM for
    /// non-negative `Int50` indices (`0 <= i < arr.len`) on non-hole elements,
    /// falling back to `js_rt_get_elem` on non-arrays, holes, or out-of-bounds.
    pub(super) fn emit_get_elem_fast(&mut self, obj_slot: u32, key_slot: u32, dst_slot: u32) {
        let f = self.mc.import_fn("js_rt_get_elem", 4, true);

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. `key >=u V_INT_BIAS` (non-negative Int50) && `hi32(obj) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, key_slot * 8);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. `obj.kind_tag == OBJ_KIND_ARRAY && (key - V_INT_BIAS) <u (arr.len as u64)`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        // 4. Load element (`ARRAY_ELEM_I32` 4-byte or `BOXED`/`F64` 8-byte + non-hole check).
        self.emit_dense_array_get_body(self.l_tmp_i64_a, None, Some(dst_slot));

        self.body.end();
        self.body.end();

        // 5. Cold fallback.
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline dense-array element SET fast path directly in WASM for
    /// non-negative `Int50` indices (`0 <= i < arr.len`) overwriting an existing
    /// non-hole element on a non-frozen, non-prototype array.
    pub(super) fn emit_set_elem_fast(&mut self, obj_slot: u32, key_slot: u32, val_slot: u32) {
        let f = self.mc.import_fn("js_rt_set_elem", 5, true);

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. `key >=u V_INT_BIAS` (non-negative Int50) && `hi32(obj) == TAG_OBJECT`.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, key_slot * 8);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, obj_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. `kind_tag == ARRAY && (is_proto | frozen_elements) == 0 && idx <u arr.len`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FROZEN_ELEMENTS);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        // 4. Store element (`ARRAY_ELEM_I32`, `BOXED`, or `F64`), falling back on holes/transitions.
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, val_slot * 8);
        self.body.local_set(self.l_tmp_i64_b);
        self.emit_dense_array_set_body(self.l_tmp_i64_a, self.l_tmp_i64_b);

        self.body.end();
        self.body.end();

        // 5. Cold fallback.
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(val_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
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
                self.emit_sym_ref(sym);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(0);
                self.body.call(f);
                self.emit_check_throw();
                return Ok(());
            }
            // Fallback to global var
            let f = self.mc.import_fn("js_rt_global_var_set", 3, true);
            self.body.local_get(P_RT);
            self.emit_sym_ref(sym);
            self.emit_abs_slot(src_rel);
            self.body.call(f);
            self.emit_check_throw();
            return Ok(());
        };
        match storage {
            VarStorage::Local {
                slot, wasm_local, ..
            } => {
                if let Some(loc) = wasm_local {
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, src_rel * 8);
                    self.emit_write_local_from_stack(slot, Some(loc));
                } else {
                    self.emit_copy_rel_to_rel(src_rel, slot);
                }
            }
            VarStorage::FastParam {
                wasm_local,
                root_slot,
            } => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, src_rel * 8);
                self.body.local_set(wasm_local);
                self.body.local_get(self.l_faddr);
                self.body.local_get(wasm_local);
                self.body.i64_store(3, root_slot * 8);
            }
            VarStorage::UnboxedInt { wasm_local, .. } => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, src_rel * 8);
                self.emit_any_i64_to_unboxed_int();
                self.body.local_set(wasm_local);
            }
            VarStorage::UnboxedF64 { wasm_local, .. } => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, src_rel * 8);
                self.emit_any_i64_to_f64();
                self.body.local_set(wasm_local);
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
                    let f = self.mc.import_fn_sig(
                        "js_rt_env_set",
                        &[
                            WasmType::I32,
                            WasmType::I32,
                            WasmType::I64,
                            WasmType::I32,
                            WasmType::I32,
                        ],
                        true,
                    );
                    let hops_slot = u64::from(hops) | (u64::from(slot) << 32);
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_cur_env);
                    self.body.i64_const(hops_slot as i64);
                    self.emit_abs_slot(src_rel);
                    self.body.i32_const(0);
                    self.body.call(f);
                    self.emit_check_throw();
                }
            }
            VarStorage::GlobalLex { sym, is_const, .. } => {
                let f = self.mc.import_fn("js_rt_global_lex_init", 4, false);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(i32::from(is_const));
                self.body.call(f);
            }
            VarStorage::GlobalVar { sym } => {
                let f = self.mc.import_fn("js_rt_global_var_set", 3, true);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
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
                VarStorage::Local {
                    slot,
                    wasm_local,
                    tdz,
                    ..
                } => {
                    if let Some(loc) = wasm_local {
                        if tdz {
                            self.emit_tdz_check_local(name, loc);
                        }
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(loc);
                        self.body.i64_store(3, dst_rel * 8);
                    } else {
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
                            self.emit_sym_ref(sym);
                            self.body.call(f);
                            self.emit_check_throw();
                            self.body.end();
                            self.wasm_depth -= 1;
                        }
                        self.emit_copy_rel_to_rel(slot, dst_rel);
                    }
                }
                VarStorage::FastParam { wasm_local, .. } => {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(wasm_local);
                    self.body.i64_store(3, dst_rel * 8);
                }
                VarStorage::UnboxedInt { wasm_local, .. } => {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(wasm_local);
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_add();
                    self.body.i64_store(3, dst_rel * 8);
                }
                VarStorage::UnboxedF64 { wasm_local, .. } => {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(wasm_local);
                    self.body.i64_reinterpret_f64();
                    self.body.i64_store(3, dst_rel * 8);
                }
                VarStorage::Env { env_idx, slot, .. } => {
                    let hops = self.env_hops(env_idx);
                    if hops == 0 && !self.is_suspendable() {
                        let res_loc = self.alloc_i64_temp();
                        self.emit_env_get_hop0_val(slot, res_loc);
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(res_loc);
                        self.body.i64_store(3, dst_rel * 8);
                        self.free_i64_temp(res_loc);
                    } else {
                        let f = self.mc.import_fn("js_rt_env_get", 5, true);
                        self.body.local_get(P_RT);
                        self.body.local_get(self.l_cur_env);
                        self.body.i32_const(hops as i32);
                        self.body.i32_const(slot as i32);
                        self.emit_abs_slot(dst_rel);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
                VarStorage::GlobalLex {
                    sym,
                    cell_idx: Some(idx),
                    ..
                } if !self.is_suspendable() => {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_global_lex_get_val(sym, idx, res_loc);
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(res_loc);
                    self.body.i64_store(3, dst_rel * 8);
                    self.free_i64_temp(res_loc);
                }
                VarStorage::GlobalLex { sym, .. } | VarStorage::GlobalVar { sym } => {
                    let f = self.mc.import_fn("js_rt_global_get", 3, true);
                    self.body.local_get(P_RT);
                    self.emit_sym_ref(sym);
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
                self.emit_sym_ref(sym);
                self.emit_abs_slot(dst_rel);
                self.body.call(f);
                self.emit_check_throw();
            } else if !self.is_suspendable()
                && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
            {
                let res_loc = self.alloc_i64_temp();
                self.emit_global_lex_get_val(lex_sym, idx, res_loc);
                self.body.local_get(self.l_faddr);
                self.body.local_get(res_loc);
                self.body.i64_store(3, dst_rel * 8);
                self.free_i64_temp(res_loc);
            } else {
                let f = self.mc.import_fn("js_rt_global_get", 3, true);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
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
                    wasm_local,
                    is_const,
                    tdz,
                } => {
                    if tdz {
                        if let Some(loc) = wasm_local {
                            self.emit_tdz_check_local(name, loc);
                        } else {
                            self.body.local_get(self.l_faddr);
                            self.body.i32_load(2, slot * 8 + 4);
                            self.body.i32_const(TAG_EMPTY as i32);
                            self.body.i32_eq();
                            self.body.if_void();
                            self.wasm_depth += 1;
                            let sym = self.mc.intern_sym(name);
                            let f = self.mc.import_fn("js_rt_throw_tdz", 2, true);
                            self.body.local_get(P_RT);
                            self.emit_sym_ref(sym);
                            self.body.call(f);
                            self.emit_check_throw();
                            self.body.end();
                            self.wasm_depth -= 1;
                        }
                    }
                    if is_const {
                        let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                        self.body.local_get(P_RT);
                        self.body.call(f);
                        self.emit_check_throw();
                    } else if let Some(loc) = wasm_local {
                        self.body.local_get(self.l_faddr);
                        self.body.i64_load(3, src_rel * 8);
                        self.emit_write_local_from_stack(slot, Some(loc));
                    } else {
                        self.emit_copy_rel_to_rel(src_rel, slot);
                    }
                }
                VarStorage::FastParam {
                    wasm_local,
                    root_slot,
                } => {
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, src_rel * 8);
                    self.body.local_set(wasm_local);
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(wasm_local);
                    self.body.i64_store(3, root_slot * 8);
                }
                VarStorage::UnboxedInt {
                    wasm_local,
                    is_const,
                } => {
                    if is_const {
                        let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                        self.body.local_get(P_RT);
                        self.body.call(f);
                        self.emit_check_throw();
                    } else {
                        self.body.local_get(self.l_faddr);
                        self.body.i64_load(3, src_rel * 8);
                        self.emit_any_i64_to_unboxed_int();
                        self.body.local_set(wasm_local);
                    }
                }
                VarStorage::UnboxedF64 {
                    wasm_local,
                    is_const,
                } => {
                    if is_const {
                        let f = self.mc.import_fn("js_rt_throw_const", 1, true);
                        self.body.local_get(P_RT);
                        self.body.call(f);
                        self.emit_check_throw();
                    } else {
                        self.body.local_get(self.l_faddr);
                        self.body.i64_load(3, src_rel * 8);
                        self.emit_any_i64_to_f64();
                        self.body.local_set(wasm_local);
                    }
                }
                VarStorage::Env {
                    env_idx,
                    slot,
                    is_const,
                } => {
                    let hops = self.env_hops(env_idx);
                    if hops == 0 && !is_const && !self.is_suspendable() {
                        let val_loc = self.alloc_i64_temp();
                        self.body.local_get(self.l_faddr);
                        self.body.i64_load(3, src_rel * 8);
                        self.body.local_set(val_loc);
                        self.emit_env_set_hop0_val(slot, val_loc);
                        self.free_i64_temp(val_loc);
                    } else {
                        let f = self.mc.import_fn_sig(
                            "js_rt_env_set",
                            &[
                                WasmType::I32,
                                WasmType::I32,
                                WasmType::I64,
                                WasmType::I32,
                                WasmType::I32,
                            ],
                            true,
                        );
                        let hops_slot = u64::from(hops) | (u64::from(slot) << 32);
                        self.body.local_get(P_RT);
                        self.body.local_get(self.l_cur_env);
                        self.body.i64_const(hops_slot as i64);
                        self.emit_abs_slot(src_rel);
                        self.body.i32_const(i32::from(is_const));
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
                VarStorage::GlobalLex {
                    sym,
                    cell_idx: Some(idx),
                    is_const: false,
                } if !self.is_suspendable() => {
                    let val_loc = self.alloc_i64_temp();
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, src_rel * 8);
                    self.body.local_set(val_loc);
                    self.emit_global_lex_set_val(sym, idx, val_loc);
                    self.free_i64_temp(val_loc);
                }
                VarStorage::GlobalLex { sym, .. } | VarStorage::GlobalVar { sym } => {
                    let f = self.mc.import_fn("js_rt_global_set", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_sym_ref(sym);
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
                self.emit_sym_ref(sym);
                self.emit_abs_slot(src_rel);
                self.body.i32_const(i32::from(self.is_strict));
                self.body.call(f);
                self.emit_check_throw();
            } else if !self.is_suspendable()
                && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
            {
                let val_loc = self.alloc_i64_temp();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, src_rel * 8);
                self.body.local_set(val_loc);
                self.emit_global_lex_set_val(lex_sym, idx, val_loc);
                self.free_i64_temp(val_loc);
            } else {
                let f = self.mc.import_fn("js_rt_global_set", 4, true);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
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
        if !self.is_fast_reg || self.has_try {
            self.ret_tmp_slot = self.alloc_slot();
        }
        if self.lazy_frame {
            // Reserve slots `0..=fast_param_count` for on-demand rooting of
            // `this_val` and formal parameters without materializing a frame yet.
            self.next_slot = self.fast_param_count + 1;
            self.max_slots = self.next_slot;
        }
        if self.is_fast_reg && !self.is_leaf {
            let f_overflow = self.mc.import_fn("js_rt_stack_overflow", 1, false);
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
            self.body.local_tee(self.l_saved_depth);
            self.body.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
            self.body.i32_ge_u();
            self.body.if_void();
            self.body.local_get(P_RT);
            self.body.call(f_overflow);
            self.body.i64_const(V_EMPTY as i64);
            self.body.return_op();
            self.body.end();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_saved_depth);
            self.body.i32_const(1);
            self.body.i32_add();
            self.body.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        }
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
            self.emit_p_this();
            self.emit_abs_slot(self.gen_this_slot);
            self.body.call(f_this);
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);
        } else {
            self.body
                .local_get(if self.is_fast_reg { P_FAST_ENV } else { P_ENV });
            self.body.local_set(self.l_cur_env);
            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);
            if self.is_fast_reg {
                self.body.i64_const(V_UNDEFINED as i64);
                self.body.local_set(self.l_ret_val);
            }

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
            for (n, is_const, is_fn, _) in &top_lex {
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
                self.emit_copy_this_to_rel(tmp);
            }
            self.emit_var_init("$this", tmp)?;
            self.uses_captured_this = true;
            if !self.is_script && !self.is_direct_eval && !self.is_suspendable() {
                let loc = self.add_i32_local();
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
            self.emit_copy_this_to_rel(this_copy);
            self.emit_is_nullish_i32(init_fn_slot);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_call_helper(
                "js_rt_call",
                init_fn_slot,
                this_copy,
                dummy_dst,
                0,
                dummy_dst,
            );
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
                    self.emit_sym_ref(sym);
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
                self.emit_sym_ref(sym);
                self.body.call(f);
                self.declare_in_current_scope(n.clone(), VarStorage::GlobalVar { sym });
            } else {
                let shadowed_by_param = params.iter().any(|p| {
                    let mut pn = Vec::new();
                    collect_pattern_names(p, &mut pn);
                    pn.contains(n)
                });
                if self.is_fast_reg
                    && let Some(param_idx) = params
                        .iter()
                        .position(|p| matches!(p, Pattern::Ident(pn) if pn == n))
                {
                    let wasm_local = P_FAST_ARG0 + param_idx as u32;
                    let storage = if self.lazy_frame {
                        VarStorage::FastParam {
                            wasm_local,
                            root_slot: param_idx as u32 + 1,
                        }
                    } else {
                        let slot = self.alloc_slot();
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(wasm_local);
                        self.body.i64_store(3, slot * 8);
                        VarStorage::Local {
                            slot,
                            wasm_local: Some(wasm_local),
                            is_const: false,
                            tdz: false,
                        }
                    };
                    self.declare_in_current_scope(n.clone(), storage);
                    continue;
                }
                let is_const =
                    self_expr_name == Some(n.as_str()) && !shadowed_by_param && self.is_strict;
                let storage = self.alloc_local_var(is_const, is_tdz_param);
                self.declare_in_current_scope(n.clone(), storage);
            }
        }

        // Allocate top-level lexical bindings (`let`/`const`/`class`) in TDZ.
        let mut lex_seen = HashSet::default();
        for (n, is_const, is_fn, decl_id_opt) in &top_lex {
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
                let cell_idx = self.mc.ensure_global_lex_cell(sym);
                let f = self.mc.import_fn("js_rt_global_lex_decl", 3, true);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
                self.body.i32_const(i32::from(*is_const));
                self.body.call(f);
                self.emit_check_throw();
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::GlobalLex {
                        sym,
                        cell_idx,
                        is_const: *is_const,
                    },
                );
            } else if !self.scopes.last().unwrap().vars.contains_key(n) {
                let storage = self.alloc_local_var_for_decl(*is_const, true, *decl_id_opt);
                self.declare_in_current_scope(n.clone(), storage);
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
        if self.is_fast_reg {
            // Non-captured fast params are already bound directly to `P_FAST_ARG0 + idx`;
            // copy any captured params into their `JsEnv` slot and root GC-ref params on
            // non-leaf lazy-frame functions.
            for (idx, pat) in params.iter().enumerate() {
                if let Pattern::Ident(name) = pat
                    && matches!(
                        self.scopes.last().unwrap().vars.get(name),
                        Some(VarStorage::Env { .. })
                    )
                {
                    let tmp = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(P_FAST_ARG0 + idx as u32);
                    self.body.i64_store(3, tmp * 8);
                    self.emit_var_init(name, tmp)?;
                }
            }
            if self.lazy_frame && (!self.is_leaf || self.fast_has_member_access) {
                let mut any_check = false;
                if self.fast_uses_this && !self.this_only_as_sole_member_recv {
                    self.body.local_get(P_FAST_THIS);
                    self.body.i64_const(V_TAG_BASE as i64);
                    self.body.i64_sub();
                    self.body.i64_const((V_INT_LO - V_TAG_BASE) as i64);
                    self.body.i64_lt_u();
                    any_check = true;
                }
                for i in 0..self.fast_param_count {
                    self.body.local_get(P_FAST_ARG0 + i);
                    self.body.i64_const(V_TAG_BASE as i64);
                    self.body.i64_sub();
                    self.body.i64_const((V_INT_LO - V_TAG_BASE) as i64);
                    self.body.i64_lt_u();
                    if any_check {
                        self.body.i32_or();
                    }
                    any_check = true;
                }
                if any_check {
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_ensure_lazy_frame();
                    self.body.end();
                    self.wasm_depth -= 1;
                }
            }
        } else {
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
        }

        // Pre-reserve eligible non-reassigned top-level hoisted `function` declarations
        // inside non-script functions so self-recursive and sibling calls emit direct
        // static WASM `call_defined`.
        let mut pre_reserved_hoisted: Vec<Option<(u32, usize, usize, u8)>> =
            vec![None; hoisted_funcs.len()];
        if !self.is_script
            && !self.has_direct_eval
            && !self.is_direct_eval
            && !self.is_suspendable()
            && !hoisted_funcs.is_empty()
        {
            let mut mutated = HashSet::default();
            collect_mutated_idents(stmts, &mut mutated);
            let mut param_names_all = HashSet::default();
            for p in params {
                let mut pn = Vec::new();
                collect_pattern_names(p, &mut pn);
                param_names_all.extend(pn);
            }
            if let Some(r) = rest {
                let mut pn = Vec::new();
                collect_pattern_names(r, &mut pn);
                param_names_all.extend(pn);
            }
            let mut name_counts: HashMap<&str, usize> = HashMap::default();
            for hf in &hoisted_funcs {
                if let Some(name) = hf.name.as_deref() {
                    *name_counts.entry(name).or_insert(0) += 1;
                }
            }
            let cur_env_depth = self.outer_envs.len() + self.local_envs.len();
            for (idx, hf) in hoisted_funcs.iter().enumerate() {
                let Some(name) = hf.name.as_deref() else {
                    continue;
                };
                let is_top_stmt = stmts
                    .iter()
                    .any(|s| matches!(s, Stmt::FuncDecl(f) if f.name.as_deref() == Some(name)));
                if !is_top_stmt
                    || name_counts.get(name).copied().unwrap_or(0) != 1
                    || param_names_all.contains(name)
                    || mutated.contains(name)
                {
                    continue;
                }
                if let Some(res) = self.mc.pre_reserve_fast_nested_function(hf, true) {
                    let (_, _, fast_slot_idx, fast_arity) = res;
                    self.scopes.last_mut().unwrap().direct_fns.insert(
                        name.to_owned(),
                        DirectFnInfo {
                            fast_wasm_fn_idx: fast_slot_idx,
                            param_count: fast_arity,
                            env_depth: cur_env_depth,
                        },
                    );
                    pre_reserved_hoisted[idx] = Some(res);
                }
            }
        }

        // Hoist top-level `function` declarations before executing body statements!
        for (idx, hf) in hoisted_funcs.iter().enumerate() {
            if let Some(name) = &hf.name {
                let env_snap = self.all_envs_snapshot();
                let direct_snap = self.all_direct_fns_snapshot();
                let child_idx = self.mc.compile_nested_function_full(
                    hf,
                    &env_snap,
                    &direct_snap,
                    true,
                    false,
                    false,
                    false,
                    false,
                    pre_reserved_hoisted[idx],
                )?;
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
            self.emit_p_this();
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
            self.emit_copy_rel_to_this(sync_slot);
            self.body.end();
        }

        if self.is_fast_reg {
            // Fast register-ABI epilogue: restore `call_depth` (if non-leaf),
            // restore `shadow.sp` (only if a frame was entered), and return `i64`
            // directly in `RAX` (`V_EMPTY` signals pending exception).
            if self.has_try {
                self.body.local_get(self.l_abrupt);
                self.body.i32_const(ABRUPT_RETURN);
                self.body.i32_eq();
                self.body.if_void();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, self.ret_tmp_slot * 8);
                self.body.local_set(self.l_ret_val);
                self.body.else_op();
                self.body.i64_const(V_UNDEFINED as i64);
                self.body.local_set(self.l_ret_val);
                self.body.end();
            }
            if !self.is_leaf {
                self.body.local_get(P_RT);
                self.body.local_get(self.l_saved_depth);
                self.body.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
            }
            if self.lazy_frame {
                if self.used_lazy_frame || self.max_slots > LAZY_FRAME_SLOTS {
                    self.body.local_get(self.l_faddr);
                    self.body.if_void();
                    self.body.local_get(P_RT);
                    self.body.local_get(self.l_frame_base);
                    self.body.i32_store(2, 0);
                    self.body.end();
                }
            } else {
                self.body.local_get(P_RT);
                self.body.local_get(self.l_frame_base);
                self.body.i32_store(2, 0);
            }
            // Return `V_EMPTY` on throw, else `l_ret_val`.
            self.body.i64_const(V_EMPTY as i64);
            self.body.local_get(self.l_ret_val);
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.select();
            return Ok(());
        }

        // Copy staged `return` value into `ret_slot` ONLY when the function exited via `return`,
        // preventing `finally` overrides (`break`/`continue`/`throw`) from leaking stale values.
        if !self.is_script && !self.is_direct_eval {
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_RETURN);
            self.body.i32_eq();
            self.body.if_void();
            self.emit_copy_rel_to_ret(self.ret_tmp_slot);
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
        let pc = self.param_count;
        let l_frame_base = full.add_local(pc, WasmType::I32);
        let l_sbase = full.add_local(pc, WasmType::I32);
        let l_faddr = full.add_local(pc, WasmType::I32);
        let _l_cur_env = full.add_local(pc, WasmType::I32);
        let _l_abrupt = full.add_local(pc, WasmType::I32);
        let l_tmp_i32_a = full.add_local(pc, WasmType::I32);
        let l_tmp_i32_b = full.add_local(pc, WasmType::I32);
        let _l_tmp_i64_a = full.add_local(pc, WasmType::I64);
        let _l_tmp_i64_b = full.add_local(pc, WasmType::I64);
        let _l_tmp_f64_a = full.add_local(pc, WasmType::F64);
        let _l_gen_pc = full.add_local(pc, WasmType::I32);
        let _l_gen_num_slots = full.add_local(pc, WasmType::I32);
        let l_ic_base = full.add_local(pc, WasmType::I32);
        let _l_ret_val = full.add_local(pc, WasmType::I64);
        let _l_saved_depth = full.add_local(pc, WasmType::I32);

        let needs_eager_frame = !self.lazy_frame || self.max_slots > LAZY_FRAME_SLOTS;
        if needs_eager_frame {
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
                self.is_fast_reg,
            );
            if self.lazy_frame {
                full.local_get(l_faddr);
                full.local_get(P_FAST_THIS);
                full.i64_store(3, 0);
                for i in 0..self.fast_param_count {
                    full.local_get(l_faddr);
                    full.local_get(P_FAST_ARG0 + i);
                    full.i64_store(3, (i + 1) * 8);
                }
            }
        }
        if self.used_prop_ic {
            full.local_get(P_RT);
            full.i32_load(2, crate::gc::RT_OFF_IC_TABLE_PTR);
            full.i32_load(2, self.mc.script_id * 4);
            full.local_set(l_ic_base);
        }

        // Prepend prologue before `self.body` preserving all locals and shifting
        // any module-internal `call_defined` patch offsets.
        Ok(FuncBody::prepend_prologue(full, self.body))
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
        let f_gen_enter = self.mc.import_fn_sig_ret(
            "js_rt_gen_enter",
            &[WasmType::I32, WasmType::I32, WasmType::I32, WasmType::I32],
            &[WasmType::I64],
        );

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
            false,
        );
        if self.used_prop_ic {
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_IC_TABLE_PTR);
            self.body.i32_load(2, self.mc.script_id * 4);
            self.body.local_set(self.l_ic_base);
        }

        // packed = js_rt_gen_enter(rt, gen_slot, f_base, num_slots)
        // lo32 = pc, hi32 = saved_env
        self.body.local_get(P_RT);
        self.emit_p_this();
        self.body.local_get(self.l_frame_base);
        self.body.local_get(self.l_gen_num_slots);
        self.body.call(f_gen_enter);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.i32_wrap_i64();
        self.body.local_tee(self.l_gen_pc);

        // Restore `l_cur_env`: on resume (`pc > 0`) unpack hi32(packed), on initial start use `P_ENV`.
        self.body.if_void();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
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
    is_fast_reg: bool,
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
    if is_fast_reg {
        body.i64_const(V_EMPTY as i64);
    } else {
        body.i32_const(1);
    }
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

/// Builds the per-module shared `$__lazy_enter(rt: i32, num_slots: i32) -> i32`
/// helper invoked on demand by lazy-frame fast functions on cold slow paths.
/// Returns non-zero `faddr` on success, or `0` on `ShadowStack` overflow.
fn build_lazy_enter_body(f_overflow: u32) -> FuncBody {
    let mut b = FuncBody::new();
    let l_base = b.add_local(2, WasmType::I32);
    let l_new_sp = b.add_local(2, WasmType::I32);
    let l_faddr = b.add_local(2, WasmType::I32);
    let l_cur = b.add_local(2, WasmType::I32);
    let l_end = b.add_local(2, WasmType::I32);

    b.local_get(0);
    b.i32_load(2, 0);
    b.local_tee(l_base);
    b.local_get(1);
    b.i32_add();
    b.local_set(l_new_sp);

    b.local_get(0);
    b.i32_load(2, 4);
    b.local_get(l_new_sp);
    b.i32_lt_u();
    b.local_get(l_new_sp);
    b.local_get(l_base);
    b.i32_lt_u();
    b.i32_or();
    b.if_void();
    b.local_get(0);
    b.call(f_overflow);
    b.i32_const(0);
    b.return_op();
    b.end();

    b.local_get(0);
    b.local_get(l_new_sp);
    b.i32_store(2, 0);

    b.local_get(0);
    b.i32_load(2, 8);
    b.local_get(l_base);
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_tee(l_faddr);
    b.local_tee(l_cur);
    b.local_get(1);
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_set(l_end);

    b.loop_void();
    b.local_get(l_cur);
    b.i64_const(V_UNDEFINED as i64);
    b.i64_store(3, 0);
    b.local_get(l_cur);
    b.i32_const(8);
    b.i32_add();
    b.local_tee(l_cur);
    b.local_get(l_end);
    b.i32_lt_u();
    b.br_if(0);
    b.end();

    b.local_get(l_faddr);
    b
}

/// Builds the thin standard-ABI wrapper thunk `f<N>(rt, ret_this, args, argc, env) -> i32`
/// that forwards into the fast register-ABI entry `r<N>(rt, env, this, a0..a_{k-1}) -> i64`
/// without duplicating function body code or double-counting `rt.call_depth`.
fn build_fast_abi_thunk(fast_slot_idx: usize, fast_arity: u8, is_leaf: bool) -> FuncBody {
    let mut b = FuncBody::new();
    let l_sbase = b.add_local(JS_PARAM_COUNT, WasmType::I32);
    let l_res = b.add_local(JS_PARAM_COUNT, WasmType::I64);
    let l_depth = b.add_local(JS_PARAM_COUNT, WasmType::I32);

    // Load `sbase = rt.shadow.ptr`.
    b.local_get(P_RT);
    b.i32_load(2, 8);
    b.local_set(l_sbase);

    // Standard ABI callers already incremented `rt.call_depth`; undo 1 unit
    // around non-leaf `$fn_fast` so depth is never double-counted.
    if !is_leaf {
        b.local_get(P_RT);
        b.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.local_tee(l_depth);
        b.if_void();
        b.local_get(P_RT);
        b.local_get(l_depth);
        b.i32_const(1);
        b.i32_sub();
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        b.end();
    }

    // Call `$fn_fast(rt, env, this_val, a0..a_{k-1})`.
    b.local_get(P_RT);
    b.local_get(P_ENV);
    b.local_get(l_sbase);
    b.local_get(P_RET_THIS);
    b.i64_const(32);
    b.i64_shr_u();
    b.i32_wrap_i64();
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.i64_load(3, 0);

    for i in 0..u32::from(fast_arity) {
        b.local_get(P_ARGC);
        b.i32_const(i as i32);
        b.i32_gt_u();
        b.op(0x04); // if (result i64)
        b.op(0x7E);
        b.local_get(l_sbase);
        b.local_get(P_ARGS);
        if i > 0 {
            b.i32_const(i as i32);
            b.i32_add();
        }
        b.i32_const(3);
        b.i32_shl();
        b.i32_add();
        b.i64_load(3, 0);
        b.else_op();
        b.i64_const(V_UNDEFINED as i64);
        b.end();
    }

    b.call_defined(fast_slot_idx);
    b.local_set(l_res);

    if !is_leaf {
        b.local_get(P_RT);
        b.local_get(l_depth);
        b.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
    }

    b.local_get(l_res);
    b.i64_const(V_EMPTY as i64);
    b.i64_eq();
    b.if_void();
    b.i32_const(1);
    b.return_op();
    b.end();

    b.local_get(l_sbase);
    b.local_get(P_RET_THIS);
    b.i32_wrap_i64();
    b.i32_const(3);
    b.i32_shl();
    b.i32_add();
    b.local_get(l_res);
    b.i64_store(3, 0);
    b.i32_const(0);
    b
}
