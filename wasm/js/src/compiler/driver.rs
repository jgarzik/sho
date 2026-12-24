//! Runtime compilation drivers: script evaluation, direct `eval`, ES module
//! compilation/instantiation, AOT precompiled script registration, lazy
//! function delazification, and host module GC-retry loading.

use crate::ast::Program;
use crate::fxhash::FxHashMap as HashMap;
#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
use crate::host::host_module_compile;
use crate::host::{host_module_instantiate, host_module_unload};
use crate::parser::{parse_eval_program_with_lazy, parse_lazy_func_slice, parse_program_with_lazy};
use crate::runtime::{
    CompiledFuncMeta, CompiledScript, LazyFuncCompiled, Runtime, TemplateSiteEntry,
};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

use super::aot_meta::decode_program_meta;
use super::{CompiledProgram, EnvVarInfo, ModuleCompiler, compile_program_to_wasm};

#[cfg(test)]
pub(crate) fn compile_module_to_wasm(
    rt: &mut Runtime,
    script_id: u32,
    prog: &Program,
    local_bindings: &[crate::modules::ModuleLocalBinding],
) -> crate::error::CompileResult<CompiledProgram> {
    let mut mc = ModuleCompiler::new(rt, script_id);
    let env_vars: Vec<EnvVarInfo> = local_bindings
        .iter()
        .map(|b| EnvVarInfo {
            name: b.name.clone(),
            slot: b.slot,
            is_const: b.is_const,
        })
        .collect();
    mc.compile_module(prog, &[env_vars])?;
    Ok(mc.finish())
}

fn reserve_script_id(rt: &mut Runtime) -> u32 {
    let base = rt.reserved_aot_scripts as usize;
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

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
fn host_module_compile_with_gc_retry(rt: &mut Runtime, wasm: &[u8]) -> Result<u32, i32> {
    match host_module_compile(wasm) {
        Ok(id) => Ok(id),
        // Sweep unreachable dynamic scripts once and retry on `RING_ELIMIT`.
        Err(sho_abi::ring::RING_ELIMIT) => {
            rt.gc_collect();
            host_module_compile(wasm)
        }
        Err(rc) => Err(rc),
    }
}

#[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
fn next_native_mod_id() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(1);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        if id != 0 && id != u32::MAX {
            return id;
        }
    }
}

struct InstantiatedProgram {
    mod_id: u32,
    table_slots: Vec<u32>,
    #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
    native_code: Option<std::sync::Arc<shoken::jit::CodeArena>>,
    #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
    clif_module: Option<std::sync::Arc<crate::clif_ir::ClifModule>>,
}

fn instantiate_compiled_program(
    rt: &mut Runtime,
    compiled: &CompiledProgram,
    keep_clif: bool,
) -> JsResult<InstantiatedProgram> {
    #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
    {
        let _ = keep_clif;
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
        Ok(InstantiatedProgram {
            mod_id,
            table_slots,
        })
    }
    #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
    {
        let native = match crate::clif_emit::compile_clif_module(&compiled.clif, false) {
            Ok(m) => m,
            Err(msg) => {
                rt.throw_range_error(&format!("Failed to compile native JS module: {msg}"));
                return Err(JsThrow);
            }
        };
        let base = native.arena.base();
        let mut table_slots = Vec::with_capacity(native.export_offsets.len());
        for &off in &native.export_offsets {
            // SAFETY: `off.0` is an in-bounds function entry offset returned by `compile_clif_module`.
            let ptr = unsafe { base.add(off.0) };
            table_slots.push(rt.alloc_func_table_slot(ptr));
        }
        Ok(InstantiatedProgram {
            mod_id: next_native_mod_id(),
            table_slots,
            native_code: Some(native.arena),
            clif_module: keep_clif.then(|| compiled.clif.clone()),
        })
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
    let single_func_only = compiled.funcs.len() == 1 && compiled.lazy_funcs.is_empty();
    let code_size = compiled.code_size();
    let inst = instantiate_compiled_program(rt, &compiled, !single_func_only)?;
    let mod_id = inst.mod_id;
    let table_slots = inst.table_slots;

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
                uses_new_target: m.uses_new_target,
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
    let lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        lazy_source
    };
    let wasm_bytes = code_size.min(u32::MAX as usize) as u32;
    let (hotness, tier_up_threshold) = if single_func_only {
        (u32::MAX, u32::MAX)
    } else {
        rt.inc_unoptimized_scripts();
        (0, compute_tier_up_threshold(funcs.len(), code_size))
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
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            native_code: inst.native_code,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            retired_arenas: Vec::new(),
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            clif_module: inst.clif_module,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            export_slots: table_slots,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            tier2_pending: None,
        },
    );

    let res = rt.invoke_compiled(script_id, entry_slot, this_val, &[], env);

    // If the script defined zero nested functions/closures, its entry function
    // can never escape; unload immediately to recycle table slots & quotas.
    if single_func_only {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        let _ = host_module_unload(mod_id);
        let _ = rt.unregister_script(script_id);
    }

    res
}

/// Parses, compiles to WebAssembly, loads dynamically via `sho.ring_enter`,
/// executes natively on `shoken`'s x86-64-v3 backend, and returns the completion value.
pub fn eval_script_source(rt: &mut Runtime, src: &str, force_strict: bool) -> JsResult<JsValue> {
    eval_script_source_inner(rt, src, force_strict, false, None)
}

/// Parses, verifies CommonJS wrapper containment (a single top-level function
/// expression, preventing `}); ... (function(){` breakout), compiles, and
/// returns the compiled CommonJS wrapper closure in a single parse pass.
/// Sets `module_specifier` on both Tier-0 and WASM script records so relative
/// dynamic `import()` inside lazily delazified functions resolves against the
/// CommonJS file path.
pub fn eval_cjs_wrapper_source(
    rt: &mut Runtime,
    wrapped: &str,
    module_specifier: Option<String>,
) -> JsResult<JsValue> {
    eval_script_source_inner(rt, wrapped, false, true, module_specifier)
}

fn eval_script_source_inner(
    rt: &mut Runtime,
    src: &str,
    force_strict: bool,
    require_cjs_wrapper: bool,
    module_specifier: Option<String>,
) -> JsResult<JsValue> {
    let script_id = reserve_script_id(rt);
    let lazy_cfg = rt.lazy_parse_config;
    enum ScriptPlan {
        Tier0(crate::vm::CompiledBytecode),
        Wasm(CompiledProgram),
    }
    let plan = crate::slab_alloc::with_compile_scratch(|| {
        let prog = parse_program_with_lazy(src, force_strict, lazy_cfg)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;
        if require_cjs_wrapper
            && !(prog.body.len() == 1
                && matches!(
                    &prog.body[0],
                    crate::ast::Stmt::Expr(crate::ast::Expr::Function(_))
                ))
        {
            return Err(crate::slab_alloc::with_scratch_paused(|| {
                crate::error::CompileError::syntax("Unexpected token '}'")
            }));
        }
        if let Some(bc) = crate::slab_alloc::with_scratch_paused(|| {
            crate::vm::compile_script_tier0(rt, script_id, &prog)
        }) {
            return Ok(ScriptPlan::Tier0(bc));
        }
        compile_program_to_wasm(rt, script_id, &prog)
            .map(ScriptPlan::Wasm)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))
    });
    let compiled = match plan {
        Ok(ScriptPlan::Tier0(bc)) => {
            return crate::vm::run_script_tier0(rt, script_id, src, bc, module_specifier);
        }
        Ok(ScriptPlan::Wasm(c)) => c,
        Err(err) => {
            rt.throw_compile_error(&err);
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
        ScriptModuleContext {
            module_specifier,
            ..ScriptModuleContext::default()
        },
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
    let compiled: crate::error::CompileResult<CompiledProgram> =
        crate::slab_alloc::with_compile_scratch(|| {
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
        Err(err) => {
            rt.throw_compile_error(&err);
            return Err(JsThrow);
        }
    };

    let code_size = compiled.code_size();
    let inst = instantiate_compiled_program(rt, &compiled, true)?;
    let mod_id = inst.mod_id;
    let table_slots = inst.table_slots;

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
                uses_new_target: m.uses_new_target,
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
        uses_new_target: funcs[0].uses_new_target,
    };

    let child_lazy_source = if compiled.lazy_funcs.is_empty() {
        None
    } else {
        Some(src)
    };
    let wasm_bytes = code_size.min(u32::MAX as usize) as u32;
    let tier_up_threshold = compute_tier_up_threshold(funcs.len(), code_size);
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
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            native_code: inst.native_code,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            retired_arenas: Vec::new(),
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            clif_module: inst.clif_module,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            export_slots: table_slots,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            tier2_pending: None,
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
/// (`mod_id`, `meta_bytes`) at its fixed reserved `script_id` (`0..rt.reserved_aot_scripts`).
pub fn eval_precompiled_script(
    rt: &mut Runtime,
    script_id: u32,
    mod_id: u32,
    meta_bytes: &[u8],
) -> JsResult<JsValue> {
    if script_id >= rt.reserved_aot_scripts {
        let _ = host_module_unload(mod_id);
        rt.throw_range_error("Invalid precompiled AOT bundle script ID");
        return Err(JsThrow);
    }
    // Never unload a live reserved AOT bundle module on retry: closures
    // published before an earlier partial failure may still reference its
    // function-table slots. Drop the newly loaded duplicate and re-invoke
    // the already-registered entrypoint instead.
    if let Some(entry_slot) = rt
        .scripts
        .get(script_id as usize)
        .and_then(|s| s.as_ref())
        .and_then(|s| s.funcs.first())
        .map(|f| f.table_slot)
    {
        let _ = host_module_unload(mod_id);
        let global_this = JsValue::from_object(rt.global_obj);
        return rt.invoke_compiled(script_id, entry_slot, global_this, &[], None);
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
                uses_new_target: m.uses_new_target,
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
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            native_code: None,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            retired_arenas: Vec::new(),
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            clif_module: None,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            export_slots: Vec::new(),
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            tier2_pending: None,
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
    let can_tier0 = mod_ctx.import_names.is_empty()
        && mod_ctx.import_ns_names.is_empty()
        && mod_ctx.module_meta.is_none();
    enum DirectPlan {
        Tier0(crate::vm::CompiledBytecode),
        Wasm(CompiledProgram),
    }
    let plan = crate::slab_alloc::with_compile_scratch(|| {
        let prog = parse_eval_program_with_lazy(src, caller_strict, allow_new_target, lazy_cfg)
            .map_err(|msg| crate::slab_alloc::with_scratch_paused(|| msg.clone()))?;

        if can_tier0
            && let Some(bc) = crate::slab_alloc::with_scratch_paused(|| {
                crate::vm::compile_direct_tier0(rt, script_id, &prog, cur_env)
            })
        {
            return Ok(DirectPlan::Tier0(bc));
        }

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
            Ok(()) => Ok(DirectPlan::Wasm(mc.finish())),
            Err(msg) => Err(crate::slab_alloc::with_scratch_paused(|| msg.clone())),
        }
    });
    let compiled = match plan {
        Ok(DirectPlan::Tier0(bc)) => {
            return crate::vm::run_direct_tier0(rt, script_id, src, bc, cur_env, this_val);
        }
        Ok(DirectPlan::Wasm(c)) => c,
        Err(err) => {
            rt.throw_compile_error(&err);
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
        Err(err) => {
            rt.throw_compile_error(&err);
            return Err(JsThrow);
        }
    };

    let code_size = compiled.code_size();
    let inst = instantiate_compiled_program(rt, &compiled, true)?;
    let mod_id = inst.mod_id;
    let table_slots = inst.table_slots;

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
                uses_new_target: m.uses_new_target,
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
    let wasm_bytes = code_size.min(u32::MAX as usize) as u32;
    let tier_up_threshold = compute_tier_up_threshold(funcs.len(), code_size);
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
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            native_code: inst.native_code,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            retired_arenas: Vec::new(),
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            clif_module: inst.clif_module,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            export_slots: table_slots,
            #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
            tier2_pending: None,
        },
    );
    Ok((script_id, init_slot, entry_slot))
}
