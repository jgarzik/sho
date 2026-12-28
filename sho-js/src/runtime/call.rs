//! Function invocation, constructor dispatch, compiled-WASM trampolines,
//! lazy delazification, and tail/fast-ABI call helpers.

use std::collections::VecDeque;

use crate::builtins;
use crate::gc::{
    AsyncGenState, AsyncGeneratorData, GenResumeKind, GenStatus, GeneratorData, JsFunction,
    JsObject, ObjectKind, PromiseFinallyThunkData, PropertyAttrs, SuspendKind,
};
use crate::intern::{SYM_PROTOTYPE, SYM_THEN};
use crate::runtime::{MAX_CALL_DEPTH, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

impl Runtime {
    // -----------------------------------------------------------------------
    // Function Call & Construct
    // -----------------------------------------------------------------------

    /// Returns `true` when the host has requested an immediate exit and the
    /// current execution must unwind without running catch/finally/microtasks.
    #[inline]
    pub fn is_exiting(&self) -> bool {
        self.exiting
            || self
                .external_cancel
                .as_ref()
                .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Attempts to delazify a cold lazy function to Tier-0 bytecode first,
    /// patching `fn_ref` in place to [`JsFunction::Bytecode`]. Returns `Ok(Some(bf))`
    /// if handled in Tier-0, `Ok(None)` if it should compile straight to WASM, or
    /// `Err(JsThrow)` on parse/compile error.
    fn try_delazify_fn_to_bytecode(
        &mut self,
        fn_ref: GcRef,
        cf: crate::gc::CompiledFnData,
    ) -> JsResult<Option<Box<crate::vm::BytecodeFnData>>> {
        let parent_script_id = cf.script_id;
        let lazy_idx = cf.table_slot;

        // If a sibling already promoted this lazy entry to WASM, stay on WASM.
        let existing_wasm = self
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.lazy_funcs.get(lazy_idx as usize))
            .and_then(|e| e.compiled)
            .is_some_and(|c| {
                self.scripts
                    .get(c.child_script_id as usize)
                    .and_then(|s| s.as_ref())
                    .is_some_and(|s| s.mod_id == c.mod_id)
            });
        if existing_wasm {
            return Ok(None);
        }

        // Reuse cached Tier-0 bytecode if still cold; if already hot, promote to WASM.
        let cached_bm = self
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.lazy_funcs.get(lazy_idx as usize))
            .and_then(|e| e.bytecode.clone());

        let module = if let Some(bm) = cached_bm {
            if !bm.funcs[0].promotion_failed.get()
                && bm.funcs[0].hotness.get() >= crate::vm::TIER0_TIERUP_HOTNESS
            {
                return Ok(None);
            }
            bm
        } else {
            let saved_sp = self.shadow.sp();
            self.root_push(JsValue::from_object(fn_ref))?;
            self.push_active_script(parent_script_id);
            let res = crate::vm::try_compile_lazy_entry(self, parent_script_id, lazy_idx);
            self.pop_active_script();
            self.shadow.pop_to(saved_sp);
            match res {
                None => return Ok(None),
                Some(Err(JsThrow)) => return Err(JsThrow),
                Some(Ok(bm)) => bm,
            }
        };

        let bf = Box::new(crate::vm::BytecodeFnData {
            module,
            func_idx: 0,
            env: cf.env(),
            parent_lazy: Some((parent_script_id, lazy_idx)),
            name: cf.name,
            arity: cf.arity,
            is_strict: cf.is_strict(),
            is_arrow: cf.is_arrow(),
            is_constructor: cf.is_constructor(),
        });
        if let ObjectKind::Function(slot) = &mut self.heap.get_object_mut(fn_ref).kind {
            *slot = JsFunction::Bytecode(bf.clone());
        }
        Ok(Some(bf))
    }

    /// ES6 `SetFunctionName` for anonymous functions/classes without clobbering
    /// an already non-empty `name` property.
    pub(crate) fn set_fn_name_sym(&mut self, val: JsValue, sym: crate::value::SymId) {
        let Some(fn_ref) = val.as_object_ref() else {
            return;
        };
        if !matches!(self.heap.get_object(fn_ref).kind, ObjectKind::Function(_)) {
            return;
        }
        if let Some(prop) = self
            .heap
            .get_object(fn_ref)
            .lookup_prop(&self.shapes, crate::intern::SYM_NAME)
        {
            let cur = self.heap.get_object(fn_ref).slots[prop.slot as usize];
            if let Some(s_ref) = cur.as_string_ref() {
                if !self.heap.get_string(s_ref).is_empty() {
                    return;
                }
            } else {
                return;
            }
        }
        let name_str = self.interner.get(sym).into_owned();
        let name_val = self.alloc_string(name_str);
        self.define_own_data_property(
            fn_ref,
            crate::intern::SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
    }

    /// Promotes a hot [`JsFunction::Bytecode`] closure (with `parent_lazy`) to
    /// compiled WASM and patches `fn_ref` in place to [`JsFunction::Compiled`].
    pub(crate) fn promote_bytecode_fn(
        &mut self,
        fn_ref: GcRef,
        bf: &crate::vm::BytecodeFnData,
        parent_script_id: u32,
        lazy_idx: u32,
    ) -> JsResult<crate::gc::CompiledFnData> {
        let mut flags = crate::gc::CompiledFnData::FLAG_LAZY;
        if bf.is_strict {
            flags |= crate::gc::CompiledFnData::FLAG_STRICT;
        }
        if bf.is_arrow {
            flags |= crate::gc::CompiledFnData::FLAG_ARROW;
        }
        if bf.is_constructor {
            flags |= crate::gc::CompiledFnData::FLAG_CONSTRUCTOR;
        }
        let synthetic = crate::gc::CompiledFnData {
            script_id: parent_script_id,
            table_slot: lazy_idx,
            env_raw: bf.env.map_or(u32::MAX, |e| e.0),
            fast_table_slot: u32::MAX,
            arity: bf.arity,
            fast_arity: 0xFF,
            flags,
            name: bf.name,
        };
        let compiled = self.ensure_compiled_fn(fn_ref, synthetic)?;
        if let ObjectKind::Function(slot) = &mut self.heap.get_object_mut(fn_ref).kind {
            *slot = JsFunction::Compiled(compiled);
        }
        Ok(compiled)
    }

    /// Eagerly delazifies a global helper function referenced by a hot Tier-2
    /// SSA caller so its AST and compiled `table_slot` are available for
    /// speculative inlining (never leaves a pending exception on failure).
    /// Returns `true` if `name` on `globalThis` resolves to a lazily compiled
    /// or bytecode-backed function that has not been delazified yet.
    pub(crate) fn has_lazy_global_callee(&self, name: &str) -> bool {
        let Some(sym) = self.interner.lookup(name) else {
            return false;
        };
        let gobj = self.heap.get_object(self.global_obj);
        let prop = if let Some(dict) = gobj.dict.as_deref() {
            dict.lookup(sym)
        } else {
            self.shapes.lookup(gobj.shape, sym)
        };
        let Some(gp) = prop else {
            return false;
        };
        if gp.attrs.is_accessor() {
            return false;
        }
        let Some(fn_ref) = gobj
            .slots
            .get(gp.slot as usize)
            .and_then(|v| v.as_object_ref())
        else {
            return false;
        };
        match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(JsFunction::Bytecode(bf)) => bf.parent_lazy.is_some(),
            ObjectKind::Function(JsFunction::Compiled(cf)) => cf.is_lazy(),
            _ => false,
        }
    }

    pub(crate) fn eagerly_delazify_global_callee(&mut self, name: &str) {
        let Some(sym) = self.interner.lookup(name) else {
            return;
        };
        let gobj = self.heap.get_object(self.global_obj);
        let prop = if let Some(dict) = gobj.dict.as_deref() {
            dict.lookup(sym)
        } else {
            self.shapes.lookup(gobj.shape, sym)
        };
        let Some(gp) = prop else {
            return;
        };
        if gp.attrs.is_accessor() {
            return;
        }
        let Some(val) = gobj.slots.get(gp.slot as usize).copied() else {
            return;
        };
        let Some(fn_ref) = val.as_object_ref() else {
            return;
        };
        enum Action {
            Bytecode(Box<crate::vm::BytecodeFnData>, u32, u32),
            LazyCompiled(crate::gc::CompiledFnData),
        }
        let action = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(JsFunction::Bytecode(bf)) => {
                if let Some((parent_sid, lazy_idx)) = bf.parent_lazy {
                    Some(Action::Bytecode(bf.clone(), parent_sid, lazy_idx))
                } else {
                    None
                }
            }
            ObjectKind::Function(JsFunction::Compiled(cf)) if cf.is_lazy() => {
                Some(Action::LazyCompiled(*cf))
            }
            _ => None,
        };
        if let Some(act) = action {
            let saved_exc = self.pending_exception;
            match act {
                Action::Bytecode(bf, parent_sid, lazy_idx) => {
                    let _ = self.promote_bytecode_fn(fn_ref, &bf, parent_sid, lazy_idx);
                }
                Action::LazyCompiled(cf) => {
                    let _ = self.ensure_compiled_fn(fn_ref, cf);
                }
            }
            self.pending_exception = saved_exc;
        }
    }

    /// Compiles a lazily pre-parsed function on first invocation (or reuses a
    /// live compilation already triggered by a sibling closure) and patches
    /// `fn_ref`'s [`CompiledFnData`] in place.
    pub fn ensure_compiled_fn(
        &mut self,
        fn_ref: GcRef,
        cf: crate::gc::CompiledFnData,
    ) -> JsResult<crate::gc::CompiledFnData> {
        if !cf.is_lazy() {
            return Ok(cf);
        }
        let parent_script_id = cf.script_id;
        let lazy_idx = cf.table_slot;

        // Fast cache hit if a sibling closure already compiled this lazy entry
        // and its child dynamic module is still live (ABA-checked via `mod_id`).
        let cached = self
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.lazy_funcs.get(lazy_idx as usize))
            .and_then(|e| e.compiled)
            .filter(|c| {
                self.scripts
                    .get(c.child_script_id as usize)
                    .and_then(|s| s.as_ref())
                    .is_some_and(|s| s.mod_id == c.mod_id)
            });

        let compiled = if let Some(c) = cached {
            c
        } else {
            let Some(hook) = self.delazify_compiler else {
                self.throw_type_error("Lazy function compiler is not configured");
                return Err(JsThrow);
            };
            // Pin `fn_ref` and `parent_script_id` across compilation/GC retry.
            let saved_sp = self.shadow.sp();
            self.root_push(JsValue::from_object(fn_ref))?;
            self.push_active_script(parent_script_id);
            let res = hook(self, parent_script_id, lazy_idx);
            self.pop_active_script();
            self.shadow.pop_to(saved_sp);
            let compiled = res?;
            // Preserve parameter/site feedback already collected while this lazy
            // function executed in Tier-0 bytecode so the very first Tier-1
            // loop tick sees exact `TypedArray` / `Array` / `Int32` types!
            let tier0_fb = self
                .scripts
                .get(parent_script_id as usize)
                .and_then(|s| s.as_ref())
                .and_then(|s| s.lazy_funcs.get(lazy_idx as usize))
                .and_then(|e| e.bytecode.as_ref())
                .and_then(|bm| bm.funcs.first())
                .map(|f| f.feedback.borrow().clone());
            if let Some(t0) = tier0_fb
                && let Some(Some(child)) = self.scripts.get_mut(compiled.child_script_id as usize)
                && let Some(dst) = child.feedback.funcs.first_mut()
            {
                dst.merge_from(&t0);
            }
            compiled
        };

        let mut patched = cf;
        patched.script_id = compiled.child_script_id;
        patched.table_slot = compiled.table_slot;
        patched.fast_table_slot = compiled.fast_table_slot;
        patched.fast_arity = compiled.fast_arity;
        patched.flags &= !crate::gc::CompiledFnData::FLAG_LAZY;
        if compiled.has_direct_eval {
            patched.flags |= crate::gc::CompiledFnData::FLAG_HAS_DIRECT_EVAL;
        }
        if compiled.uses_new_target {
            patched.flags |= crate::gc::CompiledFnData::FLAG_USES_NEW_TARGET;
        }
        if let ObjectKind::Function(JsFunction::Compiled(slot)) =
            &mut self.heap.get_object_mut(fn_ref).kind
        {
            *slot = patched;
        }
        Ok(patched)
    }

    pub fn call_value(
        &mut self,
        callee: JsValue,
        this_arg: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if self.is_exiting() {
            self.pending_exception = JsValue::UNDEFINED;
            return Err(JsThrow);
        }
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a function");
            return Err(JsThrow);
        };
        if let ObjectKind::Proxy(p) = &self.heap.get_object(fn_ref).kind {
            if !p.is_callable {
                self.throw_type_error("Proxy target is not callable");
                return Err(JsThrow);
            }
            if self.call_depth >= MAX_CALL_DEPTH {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            self.call_depth += 1;
            let res = crate::proxy::proxy_call(self, fn_ref, this_arg, args);
            self.call_depth -= 1;
            return res;
        }
        // Direct register-ABI fast path for compiled JS callbacks invoked from
        // native builtins (e.g. `Array.prototype.{map,filter,forEach,reduce}`,
        // `Promise` microtask reactions) once Tier-2 promotion has completed.
        if self.fast_call_disabled == 0
            && self.call_depth < MAX_CALL_DEPTH
            && let ObjectKind::Function(JsFunction::Compiled(cf)) =
                &self.heap.get_object(fn_ref).kind
            && cf.fast_table_slot != u32::MAX
            && cf.fast_arity <= 3
            && (cf.flags & crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK) == 0
            && self.is_script_fast_ok(cf.script_id)
        {
            let script_id = cf.script_id;
            let fast_table_slot = cf.fast_table_slot;
            let fast_arity = cf.fast_arity;
            let env_raw = cf.env_raw;
            if !self.pending_tier2_scripts.is_empty() {
                self.poll_pending_tier2();
            }
            let saved_sp = self.shadow.sp();
            self.root_push(callee)?;
            let a0 = args
                .first()
                .copied()
                .unwrap_or(JsValue::UNDEFINED)
                .to_bits();
            let a1 = args.get(1).copied().unwrap_or(JsValue::UNDEFINED).to_bits();
            let a2 = args.get(2).copied().unwrap_or(JsValue::UNDEFINED).to_bits();
            self.push_active_script(script_id);
            self.call_depth += 1;
            let rt_ptr = self as *mut Runtime as usize;
            // SAFETY: `fast_table_slot` was produced by the compiler for `fast_arity`,
            // `script_id` is pinned on `active_scripts`, `callee` is rooted on
            // `shadow`, and `rt_ptr` points to this live `Runtime`.
            let raw = unsafe {
                crate::host::call_compiled_fast(
                    fast_table_slot,
                    fast_arity,
                    rt_ptr,
                    env_raw,
                    this_arg.to_bits(),
                    a0,
                    a1,
                    a2,
                )
            };
            self.call_depth -= 1;
            self.pop_active_script();
            self.shadow.pop_to(saved_sp);
            if raw == crate::value::V_EMPTY {
                return Err(JsThrow);
            }
            return Ok(JsValue::from_bits(raw));
        }
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a function");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let call_saved_sp = self.shadow.sp();
        let _callee_slot = self.root_push(callee)?;
        let Ok(this_slot) = self.root_push(this_arg) else {
            self.shadow.pop_to(call_saved_sp);
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp();
        for &a in args {
            if self.root_push(a).is_err() {
                self.shadow.pop_to(call_saved_sp);
                return Err(JsThrow);
            }
        }
        self.call_depth += 1;
        let res = (|| -> JsResult<JsValue> {
            match func {
                JsFunction::Native { func, .. } => {
                    builtins::call_native(self, func, this_arg, args, false)
                }
                JsFunction::HostExt { fn_id, .. } => {
                    if let Some(&cb) = self.host_fns.get(fn_id.0 as usize) {
                        cb(self, this_arg, args, false)
                    } else {
                        self.throw_type_error("Invalid host extension function");
                        Err(JsThrow)
                    }
                }
                JsFunction::Bound(b) => {
                    let mut combined = Vec::with_capacity(b.bound_args.len() + args.len());
                    combined.extend_from_slice(&b.bound_args);
                    combined.extend_from_slice(args);
                    self.call_value(JsValue::from_object(b.target), b.bound_this, &combined)
                }
                JsFunction::Compiled(cf) => {
                    if cf.is_lazy()
                        && let Some(bf) = self.try_delazify_fn_to_bytecode(fn_ref, cf)?
                    {
                        return crate::vm::call_bytecode_fn(self, &bf, this_arg, args);
                    }
                    let cf = if cf.is_lazy() {
                        self.ensure_compiled_fn(fn_ref, cf)?
                    } else {
                        cf
                    };
                    let script_id = cf.script_id;
                    let table_slot = cf.table_slot;
                    let env = cf.env();
                    let is_arrow = cf.is_arrow();
                    let is_strict = cf.is_strict();
                    let is_generator = cf.is_generator();
                    let is_async = cf.is_async();
                    let effective_this = if !is_strict && !is_arrow && !this_arg.is_object() {
                        self.bind_sloppy_this(this_arg)
                    } else {
                        this_arg
                    };
                    let pushed_nt = !is_arrow;
                    if pushed_nt {
                        self.new_target_stack.push(JsValue::UNDEFINED);
                    }
                    let call_res = if is_async && !is_generator {
                        self.start_async_function(script_id, table_slot, env, effective_this, args)
                    } else if is_async && is_generator {
                        let env_rooted = env
                            .is_none_or(|e| self.try_root_push(JsValue::from_env(e)).is_some())
                            && self.try_root_push(effective_this).is_some();
                        if !env_rooted {
                            self.throw_range_error("Maximum call stack size exceeded");
                            Err(JsThrow)
                        } else {
                            match self.get_property_sym(callee, SYM_PROTOTYPE) {
                                Ok(proto_val) => {
                                    let gen_proto = proto_val
                                        .as_object_ref()
                                        .unwrap_or(self.intrinsics.async_generator_proto);
                                    let mut obj = JsObject::new_ordinary(Some(gen_proto));
                                    obj.kind =
                                        ObjectKind::AsyncGenerator(Box::new(AsyncGeneratorData {
                                            frame: GeneratorData {
                                                script_id,
                                                table_slot,
                                                status: GenStatus::Executing,
                                                pc: 0,
                                                saved_env: env,
                                                saved_slots: Vec::new(),
                                                this_val: effective_this,
                                                args: Vec::new(),
                                                outer_env: env,
                                                resume_kind: GenResumeKind::Next,
                                                resume_val: JsValue::UNDEFINED,
                                                yield_val: JsValue::UNDEFINED,
                                                did_yield: false,
                                                suspend_kind: SuspendKind::InitialStart,
                                            },
                                            state: AsyncGenState::Executing,
                                            queue: VecDeque::new(),
                                        }));
                                    let gen_ref = self.heap.alloc_object(obj);
                                    let gen_val = JsValue::from_object(gen_ref);
                                    if self.try_root_push(gen_val).is_none() {
                                        self.throw_range_error("Maximum call stack size exceeded");
                                        Err(JsThrow)
                                    } else {
                                        // ECMA-262 15.6.4: evaluate formal parameters synchronously before SuspendedStart.
                                        match self.invoke_compiled(
                                            script_id, table_slot, gen_val, args, env,
                                        ) {
                                            Err(JsThrow) => Err(JsThrow),
                                            Ok(_) => {
                                                if let ObjectKind::AsyncGenerator(ag) =
                                                    &mut self.heap.get_object_mut(gen_ref).kind
                                                {
                                                    ag.state = AsyncGenState::SuspendedStart;
                                                    ag.frame.status = GenStatus::SuspendedStart;
                                                    ag.frame.did_yield = false;
                                                    ag.frame.yield_val = JsValue::UNDEFINED;
                                                }
                                                Ok(gen_val)
                                            }
                                        }
                                    }
                                }
                                Err(JsThrow) => Err(JsThrow),
                            }
                        }
                    } else if is_generator {
                        let env_rooted = env
                            .is_none_or(|e| self.try_root_push(JsValue::from_env(e)).is_some())
                            && self.try_root_push(effective_this).is_some();
                        if !env_rooted {
                            self.throw_range_error("Maximum call stack size exceeded");
                            Err(JsThrow)
                        } else {
                            match self.get_property_sym(callee, SYM_PROTOTYPE) {
                                Ok(proto_val) => {
                                    let gen_proto = proto_val
                                        .as_object_ref()
                                        .unwrap_or(self.intrinsics.generator_proto);
                                    let mut obj = JsObject::new_ordinary(Some(gen_proto));
                                    obj.kind = ObjectKind::Generator(Box::new(GeneratorData {
                                        script_id,
                                        table_slot,
                                        status: GenStatus::Executing,
                                        pc: 0,
                                        saved_env: env,
                                        saved_slots: Vec::new(),
                                        this_val: effective_this,
                                        args: Vec::new(),
                                        outer_env: env,
                                        resume_kind: GenResumeKind::Next,
                                        resume_val: JsValue::UNDEFINED,
                                        yield_val: JsValue::UNDEFINED,
                                        did_yield: false,
                                        suspend_kind: SuspendKind::InitialStart,
                                    }));
                                    let gen_ref = self.heap.alloc_object(obj);
                                    let gen_val = JsValue::from_object(gen_ref);
                                    if self.try_root_push(gen_val).is_none() {
                                        self.throw_range_error("Maximum call stack size exceeded");
                                        Err(JsThrow)
                                    } else {
                                        // ECMA-262 15.5.4: evaluate formal parameters synchronously before SuspendedStart.
                                        match self.invoke_compiled(
                                            script_id, table_slot, gen_val, args, env,
                                        ) {
                                            Err(JsThrow) => Err(JsThrow),
                                            Ok(_) => {
                                                if let ObjectKind::Generator(g) =
                                                    &mut self.heap.get_object_mut(gen_ref).kind
                                                {
                                                    g.status = GenStatus::SuspendedStart;
                                                    g.did_yield = false;
                                                    g.yield_val = JsValue::UNDEFINED;
                                                }
                                                Ok(gen_val)
                                            }
                                        }
                                    }
                                }
                                Err(JsThrow) => Err(JsThrow),
                            }
                        }
                    } else {
                        if !is_strict && !is_arrow && !this_arg.is_object() {
                            self.shadow.set(this_slot, effective_this);
                        }
                        self.invoke_compiled_rooted(
                            script_id,
                            table_slot,
                            this_slot as u32,
                            args_base as u32,
                            args.len() as u32,
                            env,
                        )
                    };
                    if pushed_nt {
                        self.new_target_stack.pop();
                    }
                    call_res
                }
                JsFunction::PromiseResolve {
                    promise,
                    cell,
                    is_reject,
                } => {
                    let already = match self.heap.get_object(cell).kind {
                        ObjectKind::BoolCell(b) => b,
                        _ => true,
                    };
                    if !already {
                        if let ObjectKind::BoolCell(b) = &mut self.heap.get_object_mut(cell).kind {
                            *b = true;
                        }
                        let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                        if is_reject {
                            self.reject_promise(promise, val);
                        } else {
                            self.resolve_promise(promise, val);
                        }
                    }
                    Ok(JsValue::UNDEFINED)
                }
                JsFunction::PromiseAllElement(d) => {
                    let crate::gc::PromiseAllElementData {
                        values,
                        remaining_cell,
                        index,
                        resolve,
                        already_called,
                        mode,
                    } = *d;
                    let called = match self.heap.get_object(already_called).kind {
                        ObjectKind::BoolCell(b) => b,
                        _ => true,
                    };
                    if called {
                        Ok(JsValue::UNDEFINED)
                    } else {
                        if let ObjectKind::BoolCell(b) =
                            &mut self.heap.get_object_mut(already_called).kind
                        {
                            *b = true;
                        }
                        let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                        let stored_val = match mode {
                            crate::gc::PromiseCombinatorMode::All
                            | crate::gc::PromiseCombinatorMode::AnyReject => val,
                            crate::gc::PromiseCombinatorMode::AllSettledFulfill => {
                                let mut rt = self.inhibit_gc();
                                let entry = rt.alloc_ordinary_object();
                                let entry_ref = entry.as_object_ref().unwrap();
                                let sym_status = rt.interner.intern("status");
                                let sym_value = rt.interner.intern("value");
                                let st = rt.alloc_string("fulfilled");
                                rt.define_own_data_property(
                                    entry_ref,
                                    sym_status,
                                    st,
                                    PropertyAttrs::DATA_DEFAULT,
                                );
                                rt.define_own_data_property(
                                    entry_ref,
                                    sym_value,
                                    val,
                                    PropertyAttrs::DATA_DEFAULT,
                                );
                                entry
                            }
                            crate::gc::PromiseCombinatorMode::AllSettledReject => {
                                let mut rt = self.inhibit_gc();
                                let entry = rt.alloc_ordinary_object();
                                let entry_ref = entry.as_object_ref().unwrap();
                                let sym_status = rt.interner.intern("status");
                                let sym_reason = rt.interner.intern("reason");
                                let st = rt.alloc_string("rejected");
                                rt.define_own_data_property(
                                    entry_ref,
                                    sym_status,
                                    st,
                                    PropertyAttrs::DATA_DEFAULT,
                                );
                                rt.define_own_data_property(
                                    entry_ref,
                                    sym_reason,
                                    val,
                                    PropertyAttrs::DATA_DEFAULT,
                                );
                                entry
                            }
                        };
                        if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(values).kind
                        {
                            if index >= elems.len() {
                                elems.resize(index + 1, JsValue::UNDEFINED);
                            }
                            elems.set_val(index, stored_val);
                        }
                        let rem = match &mut self.heap.get_object_mut(remaining_cell).kind {
                            ObjectKind::PromiseAllCounter(c) => {
                                *c = c.saturating_sub(1);
                                *c
                            }
                            _ => 1,
                        };
                        if rem == 0 {
                            let out_arg = if mode == crate::gc::PromiseCombinatorMode::AnyReject {
                                self.alloc_aggregate_error(
                                    JsValue::from_object(values),
                                    "All promises were rejected",
                                )
                            } else {
                                JsValue::from_object(values)
                            };
                            self.call_value(resolve, JsValue::UNDEFINED, &[out_arg])
                                .map(|_| JsValue::UNDEFINED)
                        } else {
                            Ok(JsValue::UNDEFINED)
                        }
                    }
                }
                JsFunction::PromiseFinallyThunk(d) => {
                    let PromiseFinallyThunkData {
                        on_finally,
                        ctor,
                        is_throw,
                    } = *d;
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    if self.try_root_push(on_finally).is_none()
                        || self.try_root_push(ctor).is_none()
                    {
                        self.throw_range_error("Maximum call stack size exceeded");
                        Err(JsThrow)
                    } else {
                        match self.call_value(on_finally, JsValue::UNDEFINED, &[]) {
                            Err(JsThrow) => Err(JsThrow),
                            Ok(fin_res) => {
                                if self.try_root_push(fin_res).is_none() {
                                    self.throw_range_error("Maximum call stack size exceeded");
                                    Err(JsThrow)
                                } else {
                                    match self.promise_resolve_ctor(ctor, fin_res) {
                                        Err(JsThrow) => Err(JsThrow),
                                        Ok(resolved) => {
                                            if self.try_root_push(resolved).is_none() {
                                                self.throw_range_error(
                                                    "Maximum call stack size exceeded",
                                                );
                                                Err(JsThrow)
                                            } else {
                                                let thunk =
                                                    self.alloc_promise_value_thunk(val, is_throw);
                                                let thunk_val = JsValue::from_object(thunk);
                                                if self.try_root_push(thunk_val).is_none() {
                                                    self.throw_range_error(
                                                        "Maximum call stack size exceeded",
                                                    );
                                                    Err(JsThrow)
                                                } else {
                                                    match self.get_property_sym(resolved, SYM_THEN)
                                                    {
                                                        Err(JsThrow) => Err(JsThrow),
                                                        Ok(then_fn) => self.call_value(
                                                            then_fn,
                                                            resolved,
                                                            &[thunk_val],
                                                        ),
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                JsFunction::PromiseValueThunk { value, is_throw } => {
                    if is_throw {
                        self.pending_exception = value;
                        Err(JsThrow)
                    } else {
                        Ok(value)
                    }
                }
                JsFunction::PromiseCapabilityExecutor { cap_arr } => {
                    let res_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    let rej_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
                    let already_set = match &self.heap.get_object(cap_arr).kind {
                        ObjectKind::Array(e) => {
                            !e.get_val(0).unwrap_or(JsValue::UNDEFINED).is_undefined()
                                || !e.get_val(1).unwrap_or(JsValue::UNDEFINED).is_undefined()
                        }
                        _ => true,
                    };
                    if already_set {
                        self.throw_type_error("Promise capability executor already called");
                        Err(JsThrow)
                    } else {
                        if let ObjectKind::Array(e) = &mut self.heap.get_object_mut(cap_arr).kind {
                            e.set_val(0, res_arg);
                            e.set_val(1, rej_arg);
                        }
                        Ok(JsValue::UNDEFINED)
                    }
                }
                JsFunction::AsyncResume { frame, is_throw } => {
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    self.resume_async_frame(frame, is_throw, val);
                    Ok(JsValue::UNDEFINED)
                }
                JsFunction::AsyncGenAwaitResume { gen_ref, is_throw } => {
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    self.resume_async_generator_await(gen_ref, is_throw, val);
                    Ok(JsValue::UNDEFINED)
                }
                JsFunction::AsyncGenAwaitReturnResume { gen_ref, is_throw } => {
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    self.complete_async_generator_await_return(gen_ref, is_throw, val);
                    Ok(JsValue::UNDEFINED)
                }
                JsFunction::AsyncFromSyncContinuation { done } => {
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    self.alloc_iter_result(val, done)
                }
                JsFunction::AsyncFromSyncCloseOnReject { sync_iter } => {
                    let err = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    self.pending_exception = err;
                    let _ = self.iterator_close(sync_iter, true);
                    self.pending_exception = err;
                    Err(JsThrow)
                }
                JsFunction::ProxyRevoke { proxy } => {
                    if let ObjectKind::Proxy(p) = &mut self.heap.get_object_mut(proxy).kind {
                        p.target = None;
                        p.handler = None;
                    }
                    Ok(JsValue::UNDEFINED)
                }
                JsFunction::ModuleGetter { env, slot } => {
                    let val = self.heap.get_env(env).slots[slot as usize];
                    if val.is_empty() {
                        self.throw_reference_error(
                            "Cannot access uninitialized module binding before initialization",
                        );
                        Err(JsThrow)
                    } else {
                        Ok(val)
                    }
                }
                JsFunction::WrappedRealmFn {
                    realm_obj,
                    realm_id,
                    export_slot,
                } => crate::shadow_realm::call_wrapped_child_fn(
                    self,
                    realm_obj,
                    realm_id,
                    export_slot,
                    args,
                ),
                JsFunction::ParentRealmFn { export_slot } => {
                    crate::shadow_realm::call_wrapped_parent_fn(self, export_slot, args)
                }
                JsFunction::WasmExportFn(w) => {
                    crate::wasm_api::call_wasm_export_fn(self, w.table_slot, &w.sig, args)
                }
                JsFunction::Bytecode(bf) => {
                    let bfn = &bf.module.funcs[bf.func_idx as usize];
                    if let Some((parent_script_id, lazy_idx)) = bf.parent_lazy
                        && !bfn.promotion_failed.get()
                        && bfn.hotness.get() >= crate::vm::TIER0_TIERUP_HOTNESS
                    {
                        match self.promote_bytecode_fn(fn_ref, &bf, parent_script_id, lazy_idx) {
                            Ok(cf) => {
                                let effective_this =
                                    if !cf.is_strict() && !cf.is_arrow() && !this_arg.is_object() {
                                        self.bind_sloppy_this(this_arg)
                                    } else {
                                        this_arg
                                    };
                                let pushed_nt = !cf.is_arrow();
                                if pushed_nt {
                                    self.new_target_stack.push(JsValue::UNDEFINED);
                                }
                                let call_res = self.invoke_compiled(
                                    cf.script_id,
                                    cf.table_slot,
                                    effective_this,
                                    args,
                                    cf.env(),
                                );
                                if pushed_nt {
                                    self.new_target_stack.pop();
                                }
                                call_res
                            }
                            Err(JsThrow) => {
                                let _ = self.take_exception();
                                bfn.promotion_failed.set(true);
                                crate::vm::call_bytecode_fn(self, &bf, this_arg, args)
                            }
                        }
                    } else {
                        crate::vm::call_bytecode_fn(self, &bf, this_arg, args)
                    }
                }
            }
        })();
        self.shadow.pop_to(call_saved_sp);
        self.call_depth -= 1;
        res
    }

    pub fn construct_value(&mut self, callee: JsValue, args: &[JsValue]) -> JsResult<JsValue> {
        self.construct_value_with_new_target(callee, args, callee)
    }

    pub fn construct_value_with_new_target(
        &mut self,
        callee: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> JsResult<JsValue> {
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a constructor");
            return Err(JsThrow);
        };
        if let ObjectKind::Proxy(p) = &self.heap.get_object(fn_ref).kind {
            if !p.is_constructor {
                self.throw_type_error("Proxy target is not a constructor");
                return Err(JsThrow);
            }
            if self.call_depth >= MAX_CALL_DEPTH {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            self.call_depth += 1;
            let res = crate::proxy::proxy_construct(self, fn_ref, args, new_target);
            self.call_depth -= 1;
            return res;
        }
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a constructor");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let ctor_saved_sp = self.shadow.sp();
        let mut root_ok =
            self.try_root_push(callee).is_some() && self.try_root_push(new_target).is_some();
        for &a in args {
            root_ok = root_ok && self.try_root_push(a).is_some();
        }
        if !root_ok {
            self.shadow.pop_to(ctor_saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.call_depth += 1;
        let res = (|| -> JsResult<JsValue> {
            match func {
                JsFunction::Native {
                    func,
                    is_constructor,
                    ..
                } => {
                    if !is_constructor {
                        self.throw_type_error("Function is not a constructor");
                        Err(JsThrow)
                    } else {
                        let custom_nt = new_target.to_bits() != callee.to_bits();
                        let pushed_nt = custom_nt
                            || matches!(
                                func,
                                crate::gc::NativeFn::Iterator(crate::gc::IteratorFn::Ctor)
                            );
                        if pushed_nt {
                            self.new_target_stack.push(new_target);
                        }
                        let res = builtins::call_native(self, func, JsValue::UNDEFINED, args, true);
                        if pushed_nt {
                            self.new_target_stack.pop();
                        }
                        // Honor custom `newTarget.prototype` when `newTarget !== callee` (e.g., `Reflect.construct`),
                        // propagating any abrupt completion from reading `newTarget.prototype`.
                        // Root `v` on `self.shadow` across the `prototype` property lookup (popped by `ctor_saved_sp`).
                        if let Ok(v) = res {
                            if custom_nt && let Some(obj_ref) = v.as_object_ref() {
                                if self.try_root_push(v).is_none() {
                                    self.throw_range_error("Maximum call stack size exceeded");
                                    Err(JsThrow)
                                } else {
                                    match self.get_property_sym(new_target, SYM_PROTOTYPE) {
                                        Ok(nt_proto) => {
                                            if let Some(p_ref) = nt_proto.as_object_ref() {
                                                self.set_object_proto(obj_ref, Some(p_ref));
                                            }
                                            Ok(v)
                                        }
                                        Err(JsThrow) => Err(JsThrow),
                                    }
                                }
                            } else {
                                Ok(v)
                            }
                        } else {
                            res
                        }
                    }
                }
                JsFunction::HostExt {
                    fn_id,
                    is_constructor,
                    ..
                } => {
                    if !is_constructor {
                        self.throw_type_error("Host function is not a constructor");
                        Err(JsThrow)
                    } else if let Some(&cb) = self.host_fns.get(fn_id.0 as usize) {
                        let custom_nt = new_target.to_bits() != callee.to_bits();
                        self.new_target_stack.push(new_target);
                        let res = cb(self, JsValue::UNDEFINED, args, true);
                        self.new_target_stack.pop();
                        if let Ok(v) = res {
                            if custom_nt && let Some(obj_ref) = v.as_object_ref() {
                                if self.try_root_push(v).is_none() {
                                    self.throw_range_error("Maximum call stack size exceeded");
                                    Err(JsThrow)
                                } else {
                                    match self.get_property_sym(new_target, SYM_PROTOTYPE) {
                                        Ok(nt_proto) => {
                                            if let Some(p_ref) = nt_proto.as_object_ref() {
                                                self.set_object_proto(obj_ref, Some(p_ref));
                                            }
                                            Ok(v)
                                        }
                                        Err(JsThrow) => Err(JsThrow),
                                    }
                                }
                            } else {
                                Ok(v)
                            }
                        } else {
                            res
                        }
                    } else {
                        self.throw_type_error("Invalid host extension constructor");
                        Err(JsThrow)
                    }
                }
                JsFunction::Bound(b) => {
                    let mut combined = Vec::with_capacity(b.bound_args.len() + args.len());
                    combined.extend_from_slice(&b.bound_args);
                    combined.extend_from_slice(args);
                    let target_val = JsValue::from_object(b.target);
                    let next_nt = if new_target.to_bits() == callee.to_bits() {
                        target_val
                    } else {
                        new_target
                    };
                    self.construct_value_with_new_target(target_val, &combined, next_nt)
                }
                JsFunction::Compiled(cf) => {
                    if cf.is_lazy()
                        && let Some(bf) = self.try_delazify_fn_to_bytecode(fn_ref, cf)?
                    {
                        return crate::vm::construct_bytecode_fn(self, &bf, new_target, args);
                    }
                    let cf = if cf.is_lazy() {
                        self.ensure_compiled_fn(fn_ref, cf)?
                    } else {
                        cf
                    };
                    self.construct_compiled(
                        new_target,
                        cf.script_id,
                        cf.table_slot,
                        cf.env(),
                        cf.is_constructor(),
                        args,
                    )
                }
                JsFunction::Bytecode(bf) => {
                    let bfn = &bf.module.funcs[bf.func_idx as usize];
                    if let Some((parent_script_id, lazy_idx)) = bf.parent_lazy
                        && !bfn.promotion_failed.get()
                        && bfn.hotness.get() >= crate::vm::TIER0_TIERUP_HOTNESS
                    {
                        match self.promote_bytecode_fn(fn_ref, &bf, parent_script_id, lazy_idx) {
                            Ok(cf) => self.construct_compiled(
                                new_target,
                                cf.script_id,
                                cf.table_slot,
                                cf.env(),
                                cf.is_constructor(),
                                args,
                            ),
                            Err(JsThrow) => {
                                let _ = self.take_exception();
                                bfn.promotion_failed.set(true);
                                crate::vm::construct_bytecode_fn(self, &bf, new_target, args)
                            }
                        }
                    } else {
                        crate::vm::construct_bytecode_fn(self, &bf, new_target, args)
                    }
                }
                JsFunction::PromiseResolve { .. }
                | JsFunction::PromiseAllElement(_)
                | JsFunction::PromiseFinallyThunk(_)
                | JsFunction::PromiseValueThunk { .. }
                | JsFunction::PromiseCapabilityExecutor { .. }
                | JsFunction::AsyncResume { .. }
                | JsFunction::AsyncGenAwaitResume { .. }
                | JsFunction::AsyncGenAwaitReturnResume { .. }
                | JsFunction::AsyncFromSyncContinuation { .. }
                | JsFunction::AsyncFromSyncCloseOnReject { .. }
                | JsFunction::ProxyRevoke { .. }
                | JsFunction::ModuleGetter { .. }
                | JsFunction::WrappedRealmFn { .. }
                | JsFunction::ParentRealmFn { .. }
                | JsFunction::WasmExportFn(_) => {
                    self.throw_type_error("Function is not a constructor");
                    Err(JsThrow)
                }
            }
        })();
        self.shadow.pop_to(ctor_saved_sp);
        self.call_depth -= 1;
        res
    }

    fn construct_compiled(
        &mut self,
        callee: JsValue,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        is_constructor: bool,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if !is_constructor {
            self.throw_type_error("Function is not a constructor");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        // Root `args` across the `prototype` property lookup and instance allocation.
        for &a in args {
            if self.root_push(a).is_err() {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        }
        let proto_val = match self.get_property_sym(callee, SYM_PROTOTYPE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let proto_ref = proto_val
            .as_object_ref()
            .unwrap_or(self.intrinsics.object_proto);
        let instance = JsValue::from_object(self.alloc_object_with_proto(Some(proto_ref)));
        let Ok(inst_slot) = self.root_push(instance) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp() as u32;
        for &a in args {
            if self.root_push(a).is_err() {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        }
        self.new_target_stack.push(callee);
        let ret = self.invoke_compiled_rooted(
            script_id,
            table_slot,
            inst_slot as u32,
            args_base,
            args.len() as u32,
            env,
        );
        self.new_target_stack.pop();
        let final_this = self.shadow.get(inst_slot);
        self.shadow.pop_to(saved_sp);
        match ret {
            Ok(v) if v.is_object() => Ok(v),
            Ok(_) => Ok(final_this),
            Err(JsThrow) => Err(JsThrow),
        }
    }

    /// Zero-copy fast constructor path used by `js_rt_construct` when `callee_slot`
    /// is a compiled JS function whose `callee` and `args_base..args_base+argc`
    /// are already rooted in the caller's `ShadowStack` frame.
    pub fn construct_compiled_from_shadow(
        &mut self,
        callee_slot: u32,
        args_base: u32,
        argc: u32,
        dst: u32,
    ) -> i32 {
        if self.is_exiting() {
            self.pending_exception = JsValue::UNDEFINED;
            return 1;
        }
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return 1;
        }
        let callee = self.shadow.get(callee_slot as usize);
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a constructor");
            return 1;
        };
        let ObjectKind::Function(JsFunction::Compiled(mut cf)) = self.heap.get_object(fn_ref).kind
        else {
            self.throw_type_error("Value is not a constructor");
            return 1;
        };
        if !cf.is_constructor() {
            self.throw_type_error("Function is not a constructor");
            return 1;
        }
        if cf.is_lazy() {
            match self.ensure_compiled_fn(fn_ref, cf) {
                Ok(patched) => cf = patched,
                Err(JsThrow) => return 1,
            }
        }
        // Fast own-property lookup for `callee.prototype` (avoids prototype walk).
        let proto_val = {
            let fn_obj = self.heap.get_object(fn_ref);
            if let Some(prop) = fn_obj.lookup_prop(&self.shapes, SYM_PROTOTYPE)
                && !prop.attrs.is_accessor()
            {
                Some(fn_obj.slots[prop.slot as usize])
            } else {
                None
            }
        };
        let proto_val = match proto_val {
            Some(v) => v,
            None => match self.get_property_sym(callee, SYM_PROTOTYPE) {
                Ok(v) => v,
                Err(JsThrow) => return 1,
            },
        };
        let proto_ref = proto_val
            .as_object_ref()
            .unwrap_or(self.intrinsics.object_proto);
        let instance = JsValue::from_object(self.alloc_object_with_proto(Some(proto_ref)));

        let pushed_script = self.active_scripts.last().copied() != Some(cf.script_id);
        if self.unoptimized_scripts != 0 && cf.script_id >= self.reserved_aot_scripts {
            if pushed_script {
                let is_cross_entry = self.active_scripts.last().is_some_and(|&caller_sid| {
                    caller_sid >= self.reserved_aot_scripts && !self.is_script_active(cf.script_id)
                });
                self.maybe_tier_up_script(cf.script_id, is_cross_entry, 1);
            } else {
                let sample = self.tier_up_sample.wrapping_add(1);
                self.tier_up_sample = sample;
                if (sample & 255) == 0 {
                    self.maybe_tier_up_script(cf.script_id, false, 256);
                }
            }
        }

        let saved_sp = self.shadow.sp();
        let Some(inst_slot) = self.try_root_push(instance) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return 1;
        };

        if self.fast_call_disabled == 0
            && cf.fast_table_slot != u32::MAX
            && cf.fast_arity <= 3
            && argc <= 3
            && (cf.flags & crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK) == 0
            && self.is_script_fast_ok(cf.script_id)
        {
            if !self.pending_tier2_scripts.is_empty() {
                self.poll_pending_tier2();
            }
            let a0 = if argc >= 1 {
                self.shadow.get(args_base as usize).to_bits()
            } else {
                crate::value::V_UNDEFINED
            };
            let a1 = if argc >= 2 {
                self.shadow.get(args_base as usize + 1).to_bits()
            } else {
                crate::value::V_UNDEFINED
            };
            let a2 = if argc >= 3 {
                self.shadow.get(args_base as usize + 2).to_bits()
            } else {
                crate::value::V_UNDEFINED
            };
            self.new_target_stack.push(callee);
            if pushed_script {
                self.push_active_script(cf.script_id);
            }
            self.call_depth += 1;
            let rt_ptr = (self as *mut Runtime) as usize;
            // SAFETY: `cf.fast_table_slot` is a validated fast-ABI slot with arity
            // `cf.fast_arity`, `callee_slot`, `inst_slot`, and `args_base..+argc` are
            // rooted on `self.shadow`, and `rt_ptr` points to this live `Runtime`.
            let raw = unsafe {
                crate::host::call_compiled_fast(
                    cf.fast_table_slot,
                    cf.fast_arity,
                    rt_ptr,
                    cf.env_raw,
                    instance.to_bits(),
                    a0,
                    a1,
                    a2,
                )
            };
            self.call_depth -= 1;
            if pushed_script {
                self.pop_active_script();
            }
            self.new_target_stack.pop();
            let final_this = self.shadow.get(inst_slot);
            self.shadow.pop_to(saved_sp);
            if raw == crate::value::V_EMPTY {
                return 1;
            }
            let ret = JsValue::from_bits(raw);
            self.shadow
                .set(dst as usize, if ret.is_object() { ret } else { final_this });
            return 0;
        }

        let Some(ret_slot) = self.try_root_push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return 1;
        };
        self.new_target_stack.push(callee);
        if pushed_script {
            self.push_active_script(cf.script_id);
        }
        self.call_depth += 1;
        let rt_ptr = (self as *mut Runtime) as usize;
        // SAFETY: `rt_ptr` points to this live `Runtime`, `cf.table_slot` is a
        // validated compiled JS function, and `callee_slot` (plus its captured `env`),
        // `inst_slot`, `ret_slot`, and `args_base..args_base+argc` are all rooted on
        // `self.shadow`.
        let status = unsafe {
            crate::host::call_compiled_js(
                cf.table_slot,
                rt_ptr,
                ret_slot as u32,
                inst_slot as u32,
                args_base,
                argc,
                cf.env_raw,
            )
        };
        self.call_depth -= 1;
        if pushed_script {
            self.pop_active_script();
        }
        self.new_target_stack.pop();
        let ret = self.shadow.get(ret_slot);
        let final_this = self.shadow.get(inst_slot);
        self.shadow.pop_to(saved_sp);
        if status != 0 {
            return 1;
        }
        self.shadow
            .set(dst as usize, if ret.is_object() { ret } else { final_this });
        0
    }
}

#[cfg(test)]
mod tests {
    use crate::gc::{JsEnv, JsFunction, JsObject};
    use crate::runtime::Runtime;
    use crate::value::JsValue;

    #[test]
    fn call_depth_unwinds_on_early_errors() {
        let mut rt = Runtime::new();
        let env = rt.heap.alloc_env(JsEnv::new(None, vec![JsValue::EMPTY]));
        let getter = rt.heap.alloc_object(JsObject::new_function(
            Some(rt.intrinsics.function_proto),
            JsFunction::ModuleGetter { env, slot: 0 },
        ));
        let getter_val = JsValue::from_object(getter);

        // 250 TDZ errors exceed MAX_CALL_DEPTH (192); call_depth & shadow stack
        // must unwind on every error so subsequent calls keep working.
        for _ in 0..250 {
            let err = rt.call_value(getter_val, JsValue::UNDEFINED, &[]);
            assert!(err.is_err());
            rt.pending_exception = JsValue::UNDEFINED;
        }
        assert_eq!(rt.call_depth, 0);
        assert_eq!(rt.shadow.sp(), 0);

        // Now initialize slot 0 and verify a normal call succeeds.
        rt.heap.get_env_mut(env).slots[0] = JsValue::from_i32(42);
        let got = rt
            .call_value(getter_val, JsValue::UNDEFINED, &[])
            .expect("call after TDZ errors should succeed");
        assert_eq!(got.as_int(), Some(42));
    }
}
