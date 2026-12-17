//! ES2017 `AsyncFunction`, ES2018 `AsyncGenerator`, and `AsyncFromSyncIterator` drivers on [`Runtime`].

use crate::gc::{
    AsyncFrameData, AsyncFromSyncIterData, AsyncGenRequest, AsyncGenState, GenResumeKind,
    GenStatus, GeneratorData, JsFunction, JsObject, ObjectKind, SuspendKind,
};
use crate::intern::{
    SYM_DONE, SYM_NEXT, SYM_RETURN, SYM_THROW, SYM_VALUE, SYM_WK_ASYNC_ITERATOR, SYM_WK_ITERATOR,
};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

use super::Runtime;

impl Runtime {
    // -----------------------------------------------------------------------
    // ES2017 AsyncFunction Driver (ECMA-262 27.7)
    // -----------------------------------------------------------------------

    pub(super) fn start_async_function(
        &mut self,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        effective_this: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if env.is_some_and(|e| self.shadow.push(JsValue::from_env(e)).is_none())
            || self.shadow.push(effective_this).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let promise_ref = self.alloc_promise(self.intrinsics.promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        if self.shadow.push(promise_val).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let (resolve, reject) = self.create_resolving_functions(promise_ref);
        if self.shadow.push(resolve).is_none() || self.shadow.push(reject).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut frame_obj = JsObject::new_ordinary(None);
        frame_obj.kind = ObjectKind::AsyncFrame(Box::new(AsyncFrameData {
            frame: GeneratorData {
                script_id,
                table_slot,
                status: GenStatus::SuspendedStart,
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
                suspend_kind: SuspendKind::Await,
            },
            resolve,
            reject,
        }));
        let frame_ref = self.heap.alloc_object(frame_obj);
        if self.shadow.push(JsValue::from_object(frame_ref)).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.step_async_frame(frame_ref, args);
        self.shadow.pop_to(saved_sp);
        Ok(promise_val)
    }

    pub(super) fn resume_async_frame(&mut self, frame_ref: GcRef, is_throw: bool, val: JsValue) {
        if let ObjectKind::AsyncFrame(f) = &mut self.heap.get_object_mut(frame_ref).kind {
            if f.frame.status == GenStatus::Completed {
                return;
            }
            f.frame.resume_kind = if is_throw {
                GenResumeKind::Throw
            } else {
                GenResumeKind::Next
            };
            f.frame.resume_val = val;
            f.frame.did_yield = false;
            f.frame.yield_val = JsValue::UNDEFINED;
        }
        self.step_async_frame(frame_ref, &[]);
    }

    fn step_async_frame(&mut self, frame_ref: GcRef, first_args: &[JsValue]) {
        let saved_sp = self.shadow.sp();
        let frame_val = JsValue::from_object(frame_ref);
        if self.shadow.push(frame_val).is_none() {
            return;
        }
        let loop_sp = self.shadow.sp();
        let mut init_args = first_args;
        loop {
            self.shadow.pop_to(loop_sp);
            let (script_id, table_slot, outer_env) =
                match &mut self.heap.get_object_mut(frame_ref).kind {
                    ObjectKind::AsyncFrame(f) => {
                        if f.frame.status == GenStatus::Completed {
                            break;
                        }
                        f.frame.status = GenStatus::Executing;
                        f.frame.did_yield = false;
                        f.frame.yield_val = JsValue::UNDEFINED;
                        (f.frame.script_id, f.frame.table_slot, f.frame.outer_env)
                    }
                    _ => break,
                };

            self.new_target_stack.push(JsValue::UNDEFINED);
            let call_res =
                self.invoke_compiled(script_id, table_slot, frame_val, init_args, outer_env);
            self.new_target_stack.pop();
            init_args = &[];
            match call_res {
                Err(JsThrow) => {
                    if self.is_exiting() {
                        break;
                    }
                    let exc = self.pending_exception;
                    self.pending_exception = JsValue::UNDEFINED;
                    let reject = match &mut self.heap.get_object_mut(frame_ref).kind {
                        ObjectKind::AsyncFrame(f) => {
                            Self::complete_generator(&mut f.frame);
                            let rej = f.reject;
                            f.resolve = JsValue::UNDEFINED;
                            f.reject = JsValue::UNDEFINED;
                            rej
                        }
                        _ => JsValue::UNDEFINED,
                    };
                    if !reject.is_undefined()
                        && self.shadow.push(exc).is_some()
                        && self.shadow.push(reject).is_some()
                    {
                        let _ = self.call_value(reject, JsValue::UNDEFINED, &[exc]);
                    }
                    break;
                }
                Ok(_) => {
                    let (did_yield, out_val, resolve) =
                        match &mut self.heap.get_object_mut(frame_ref).kind {
                            ObjectKind::AsyncFrame(f) => {
                                let dy = f.frame.did_yield;
                                let val = f.frame.yield_val;
                                f.frame.args.clear();
                                f.frame.resume_val = JsValue::UNDEFINED;
                                f.frame.yield_val = JsValue::UNDEFINED;
                                if dy {
                                    f.frame.status = GenStatus::SuspendedYield;
                                    (true, val, JsValue::UNDEFINED)
                                } else {
                                    Self::complete_generator(&mut f.frame);
                                    let res = f.resolve;
                                    f.resolve = JsValue::UNDEFINED;
                                    f.reject = JsValue::UNDEFINED;
                                    (false, val, res)
                                }
                            }
                            _ => break,
                        };
                    if !did_yield {
                        if !resolve.is_undefined()
                            && self.shadow.push(out_val).is_some()
                            && self.shadow.push(resolve).is_some()
                        {
                            let _ = self.call_value(resolve, JsValue::UNDEFINED, &[out_val]);
                        }
                        break;
                    }
                    // ES2019 `Await(out_val)`: `PromiseResolve(%Promise%, out_val)` + `PerformPromiseThen`.
                    if self.shadow.push(out_val).is_none() {
                        break;
                    }
                    let prom_ctor = JsValue::from_object(self.intrinsics.promise_ctor);
                    match self.promise_resolve_ctor(prom_ctor, out_val) {
                        Err(JsThrow) => {
                            // Per ECMA-262 27.7.5.3 `Await` step 2, a synchronous throw from
                            // `PromiseResolve(%Promise%, value)` throws into the async body's `try/catch`
                            // iteratively (without Rust call-stack or ShadowStack growth).
                            let exc = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            if let ObjectKind::AsyncFrame(f) =
                                &mut self.heap.get_object_mut(frame_ref).kind
                            {
                                f.frame.resume_kind = GenResumeKind::Throw;
                                f.frame.resume_val = exc;
                                f.frame.did_yield = false;
                                f.frame.yield_val = JsValue::UNDEFINED;
                            }
                            continue;
                        }
                        Ok(awaited_prom) => {
                            let mut rt = self.inhibit_gc();
                            let fn_proto = rt.intrinsics.function_proto;
                            let on_ful = rt.heap.alloc_object(JsObject::new_function(
                                Some(fn_proto),
                                JsFunction::AsyncResume {
                                    frame: frame_ref,
                                    is_throw: false,
                                },
                            ));
                            let on_ful_val = JsValue::from_object(on_ful);
                            let on_rej = rt.heap.alloc_object(JsObject::new_function(
                                Some(fn_proto),
                                JsFunction::AsyncResume {
                                    frame: frame_ref,
                                    is_throw: true,
                                },
                            ));
                            let on_rej_val = JsValue::from_object(on_rej);
                            if let Some(p_ref) = awaited_prom.as_object_ref() {
                                rt.perform_promise_then(
                                    p_ref,
                                    on_ful_val,
                                    on_rej_val,
                                    JsValue::UNDEFINED,
                                    JsValue::UNDEFINED,
                                );
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.shadow.pop_to(saved_sp);
    }

    // -----------------------------------------------------------------------
    // ES2018 AsyncGenerator Driver (ECMA-262 27.6.3)
    // -----------------------------------------------------------------------

    /// Enqueues a `.next(v)` / `.return(v)` / `.throw(e)` request onto an AsyncGenerator,
    /// returning a fresh `%Promise%` (rejecting with TypeError if receiver is invalid).
    pub fn async_generator_enqueue(
        &mut self,
        this_arg: JsValue,
        kind: GenResumeKind,
        value: JsValue,
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(this_arg).is_none() || self.shadow.push(value).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let promise_ref = self.alloc_promise(self.intrinsics.promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        if self.shadow.push(promise_val).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let (resolve, reject) = self.create_resolving_functions(promise_ref);
        if self.shadow.push(resolve).is_none() || self.shadow.push(reject).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }

        let Some(gen_ref) = this_arg.as_object_ref() else {
            let err = self.alloc_error(
                self.intrinsics.type_error_proto,
                "TypeError",
                "AsyncGenerator.prototype method requires an AsyncGenerator",
            );
            let _ = self.call_value(reject, JsValue::UNDEFINED, &[err]);
            self.shadow.pop_to(saved_sp);
            return Ok(promise_val);
        };
        let should_resume = match &mut self.heap.get_object_mut(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => {
                ag.queue.push_back(AsyncGenRequest {
                    kind,
                    value,
                    resolve,
                    reject,
                });
                ag.state != AsyncGenState::Executing
            }
            _ => {
                let err = self.alloc_error(
                    self.intrinsics.type_error_proto,
                    "TypeError",
                    "AsyncGenerator.prototype method requires an AsyncGenerator",
                );
                let _ = self.call_value(reject, JsValue::UNDEFINED, &[err]);
                self.shadow.pop_to(saved_sp);
                return Ok(promise_val);
            }
        };
        if should_resume {
            self.async_generator_resume_next(gen_ref);
        }
        self.shadow.pop_to(saved_sp);
        Ok(promise_val)
    }

    /// Roots a popped `AsyncGenRequest`'s `resolve`, `reject`, and `value` across allocations
    /// and resolves it with `{ value, done }`.
    fn resolve_async_gen_request(&mut self, req: AsyncGenRequest, value: JsValue, done: bool) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(req.resolve).is_none() || rt.shadow.push(value).is_none() {
            return;
        }
        if let Ok(iter_res) = rt.alloc_iter_result(value, done)
            && rt.shadow.push(iter_res).is_some()
        {
            let _ = rt.call_value(req.resolve, JsValue::UNDEFINED, &[iter_res]);
        }
    }

    /// Roots a popped `AsyncGenRequest`'s `reject` and `reason` across `call_value`.
    fn reject_async_gen_request(&mut self, req: AsyncGenRequest, reason: JsValue) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(req.reject).is_none() || rt.shadow.push(reason).is_none() {
            return;
        }
        let _ = rt.call_value(req.reject, JsValue::UNDEFINED, &[reason]);
    }

    /// ECMA-262 27.6.3.5 `AsyncGeneratorResumeNext(generator)`.
    fn async_generator_resume_next(&mut self, gen_ref: GcRef) {
        let saved_sp = self.shadow.sp();
        let gen_val = JsValue::from_object(gen_ref);
        if self.shadow.push(gen_val).is_none() {
            return;
        }
        let loop_sp = self.shadow.sp();
        while let Some((state, front)) = match &self.heap.get_object(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => Some((ag.state, ag.queue.front().copied())),
            _ => None,
        } {
            self.shadow.pop_to(loop_sp);
            if matches!(
                state,
                AsyncGenState::Executing | AsyncGenState::AwaitingReturn
            ) {
                break;
            }
            let Some(req) = front else {
                break;
            };
            if req.kind != GenResumeKind::Next {
                let eff_state = if state == AsyncGenState::SuspendedStart {
                    if let ObjectKind::AsyncGenerator(ag) =
                        &mut self.heap.get_object_mut(gen_ref).kind
                    {
                        ag.state = AsyncGenState::Completed;
                        Self::complete_generator(&mut ag.frame);
                    }
                    AsyncGenState::Completed
                } else {
                    state
                };
                if eff_state == AsyncGenState::Completed {
                    if req.kind == GenResumeKind::Return {
                        if !self.async_generator_await_return(gen_ref, req.value) {
                            // Synchronous error rejected front request; continue draining queue.
                            continue;
                        }
                        break;
                    }
                    // Throw on Completed / SuspendedStart
                    let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                        ObjectKind::AsyncGenerator(ag) => ag.queue.pop_front(),
                        _ => None,
                    };
                    if let Some(p) = popped {
                        self.reject_async_gen_request(p, p.value);
                    }
                    continue;
                }
            } else if state == AsyncGenState::Completed {
                let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                    ObjectKind::AsyncGenerator(ag) => ag.queue.pop_front(),
                    _ => None,
                };
                if let Some(p) = popped {
                    self.resolve_async_gen_request(p, JsValue::UNDEFINED, true);
                }
                continue;
            }

            // Start or resume execution of the async generator state machine.
            if let ObjectKind::AsyncGenerator(ag) = &mut self.heap.get_object_mut(gen_ref).kind {
                ag.state = AsyncGenState::Executing;
                ag.frame.status = GenStatus::Executing;
                ag.frame.resume_kind = req.kind;
                ag.frame.resume_val = req.value;
                ag.frame.did_yield = false;
                ag.frame.suspend_kind = SuspendKind::Yield;
                ag.frame.yield_val = JsValue::UNDEFINED;
            } else {
                break;
            }
            if !self.step_async_generator(gen_ref) {
                break;
            }
        }
        self.shadow.pop_to(saved_sp);
    }

    /// ECMA-262 27.6.3.6 `AsyncGeneratorAwaitReturn(generator)`.
    /// Returns `true` if awaiting asynchronously, or `false` if rejected synchronously.
    fn async_generator_await_return(&mut self, gen_ref: GcRef, ret_val: JsValue) -> bool {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(JsValue::from_object(gen_ref)).is_none()
            || rt.shadow.push(ret_val).is_none()
        {
            return false;
        }
        if let ObjectKind::AsyncGenerator(ag) = &mut rt.heap.get_object_mut(gen_ref).kind {
            ag.state = AsyncGenState::AwaitingReturn;
        }
        let prom_ctor = JsValue::from_object(rt.intrinsics.promise_ctor);
        match rt.promise_resolve_ctor(prom_ctor, ret_val) {
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return false;
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let popped = match &mut rt.heap.get_object_mut(gen_ref).kind {
                    ObjectKind::AsyncGenerator(ag) => {
                        ag.state = AsyncGenState::Completed;
                        ag.queue.pop_front()
                    }
                    _ => None,
                };
                if let Some(req) = popped {
                    rt.reject_async_gen_request(req, err);
                }
                false
            }
            Ok(prom) => {
                let mut rt = rt.inhibit_gc();
                let fn_proto = rt.intrinsics.function_proto;
                let on_ful = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncGenAwaitReturnResume {
                        gen_ref,
                        is_throw: false,
                    },
                ));
                let on_ful_val = JsValue::from_object(on_ful);
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncGenAwaitReturnResume {
                        gen_ref,
                        is_throw: true,
                    },
                ));
                let on_rej_val = JsValue::from_object(on_rej);
                if let Some(p_ref) = prom.as_object_ref() {
                    rt.perform_promise_then(
                        p_ref,
                        on_ful_val,
                        on_rej_val,
                        JsValue::UNDEFINED,
                        JsValue::UNDEFINED,
                    );
                }
                true
            }
        }
    }

    pub(super) fn complete_async_generator_await_return(
        &mut self,
        gen_ref: GcRef,
        is_throw: bool,
        val: JsValue,
    ) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(JsValue::from_object(gen_ref)).is_none() || rt.shadow.push(val).is_none()
        {
            return;
        }
        let popped = match &mut rt.heap.get_object_mut(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => {
                ag.state = AsyncGenState::Completed;
                ag.queue.pop_front()
            }
            _ => None,
        };
        if let Some(req) = popped {
            if is_throw {
                rt.reject_async_gen_request(req, val);
            } else {
                rt.resolve_async_gen_request(req, val, true);
            }
        }
        rt.async_generator_resume_next(gen_ref);
    }

    pub(super) fn resume_async_generator_await(
        &mut self,
        gen_ref: GcRef,
        is_throw: bool,
        val: JsValue,
    ) {
        if let ObjectKind::AsyncGenerator(ag) = &mut self.heap.get_object_mut(gen_ref).kind {
            if ag.state == AsyncGenState::Completed {
                return;
            }
            ag.frame.status = GenStatus::Executing;
            ag.frame.resume_kind = if is_throw {
                GenResumeKind::Throw
            } else {
                GenResumeKind::Next
            };
            ag.frame.resume_val = val;
            ag.frame.did_yield = false;
            ag.frame.yield_val = JsValue::UNDEFINED;
        }
        if self.step_async_generator(gen_ref) {
            self.async_generator_resume_next(gen_ref);
        }
    }

    /// Runs the compiled async generator state machine until it suspends on an async
    /// `await`, yields a value, or completes. Returns `true` if the caller should
    /// continue draining `[[AsyncGeneratorQueue]]` via `async_generator_resume_next`.
    fn step_async_generator(&mut self, gen_ref: GcRef) -> bool {
        let saved_sp = self.shadow.sp();
        let gen_val = JsValue::from_object(gen_ref);
        if self.shadow.push(gen_val).is_none() {
            return false;
        }
        let loop_sp = self.shadow.sp();
        let should_resume_next = loop {
            self.shadow.pop_to(loop_sp);
            let (script_id, table_slot, outer_env) = match &self.heap.get_object(gen_ref).kind {
                ObjectKind::AsyncGenerator(ag) => {
                    (ag.frame.script_id, ag.frame.table_slot, ag.frame.outer_env)
                }
                _ => break false,
            };

            self.new_target_stack.push(JsValue::UNDEFINED);
            let call_res = self.invoke_compiled(script_id, table_slot, gen_val, &[], outer_env);
            self.new_target_stack.pop();
            match call_res {
                Err(JsThrow) => {
                    if self.is_exiting() {
                        break false;
                    }
                    let exc = self.pending_exception;
                    self.pending_exception = JsValue::UNDEFINED;
                    let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                        ObjectKind::AsyncGenerator(ag) => {
                            ag.state = AsyncGenState::Completed;
                            Self::complete_generator(&mut ag.frame);
                            ag.queue.pop_front()
                        }
                        _ => None,
                    };
                    if let Some(req) = popped {
                        self.reject_async_gen_request(req, exc);
                    }
                    break true;
                }
                Ok(_) => {
                    let (did_yield, suspend_kind, out_val) =
                        match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                let dy = ag.frame.did_yield;
                                let sk = ag.frame.suspend_kind;
                                let val = ag.frame.yield_val;
                                ag.frame.args.clear();
                                ag.frame.resume_val = JsValue::UNDEFINED;
                                ag.frame.yield_val = JsValue::UNDEFINED;
                                ag.frame.suspend_kind = SuspendKind::Yield;
                                (dy, sk, val)
                            }
                            _ => break false,
                        };
                    if self.shadow.push(out_val).is_none() {
                        break false;
                    }
                    if !did_yield {
                        let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                ag.state = AsyncGenState::Completed;
                                Self::complete_generator(&mut ag.frame);
                                ag.queue.pop_front()
                            }
                            _ => None,
                        };
                        if let Some(req) = popped {
                            self.resolve_async_gen_request(req, out_val, true);
                        }
                        break true;
                    } else if suspend_kind == SuspendKind::Await {
                        // Stay in `AsyncGenState::Executing` while awaiting the internal Promise!
                        if let ObjectKind::AsyncGenerator(ag) =
                            &mut self.heap.get_object_mut(gen_ref).kind
                        {
                            ag.frame.status = GenStatus::SuspendedYield;
                        }
                        let prom_ctor = JsValue::from_object(self.intrinsics.promise_ctor);
                        match self.promise_resolve_ctor(prom_ctor, out_val) {
                            Err(JsThrow) => {
                                // Per ECMA-262 `Await` step 2, a synchronous throw from
                                // `PromiseResolve` throws back into the async generator's
                                // `try/catch` iteratively without stack/ShadowStack growth!
                                let exc = self.pending_exception;
                                self.pending_exception = JsValue::UNDEFINED;
                                if let ObjectKind::AsyncGenerator(ag) =
                                    &mut self.heap.get_object_mut(gen_ref).kind
                                {
                                    ag.frame.status = GenStatus::Executing;
                                    ag.frame.resume_kind = GenResumeKind::Throw;
                                    ag.frame.resume_val = exc;
                                    ag.frame.did_yield = false;
                                    ag.frame.yield_val = JsValue::UNDEFINED;
                                }
                                continue;
                            }
                            Ok(awaited_prom) => {
                                let mut rt = self.inhibit_gc();
                                let fn_proto = rt.intrinsics.function_proto;
                                let on_ful = rt.heap.alloc_object(JsObject::new_function(
                                    Some(fn_proto),
                                    JsFunction::AsyncGenAwaitResume {
                                        gen_ref,
                                        is_throw: false,
                                    },
                                ));
                                let on_ful_val = JsValue::from_object(on_ful);
                                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                                    Some(fn_proto),
                                    JsFunction::AsyncGenAwaitResume {
                                        gen_ref,
                                        is_throw: true,
                                    },
                                ));
                                let on_rej_val = JsValue::from_object(on_rej);
                                if let Some(p_ref) = awaited_prom.as_object_ref() {
                                    rt.perform_promise_then(
                                        p_ref,
                                        on_ful_val,
                                        on_rej_val,
                                        JsValue::UNDEFINED,
                                        JsValue::UNDEFINED,
                                    );
                                }
                                break false;
                            }
                        }
                    } else {
                        // `SuspendKind::Yield`: yield `out_val` to the front queued request.
                        let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                ag.state = AsyncGenState::SuspendedYield;
                                ag.frame.status = GenStatus::SuspendedYield;
                                ag.queue.pop_front()
                            }
                            _ => None,
                        };
                        if let Some(req) = popped {
                            self.resolve_async_gen_request(req, out_val, false);
                        }
                        break true;
                    }
                }
            }
        };
        self.shadow.pop_to(saved_sp);
        should_resume_next
    }

    // -----------------------------------------------------------------------
    // ES2018 GetIterator(obj, async) & CreateAsyncFromSyncIterator (ECMA-262 27.1.4)
    // -----------------------------------------------------------------------

    /// ECMA-262 7.4.1 `GetIterator(obj, async)`.
    pub fn get_async_iterator(&mut self, obj: JsValue) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(obj).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let method = match self.get_method(obj, SYM_WK_ASYNC_ITERATOR) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(m) = method {
            let iter = match self.call_value(m, obj, &[]) {
                Ok(it) => it,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if !iter.is_object() {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Async iterator must be an object");
                return Err(JsThrow);
            }
            if self.shadow.push(iter).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let next_fn = self.get_property_sym(iter, SYM_NEXT);
            self.shadow.pop_to(saved_sp);
            return Ok((iter, next_fn?));
        }

        // Fall back to sync `[Symbol.iterator]` wrapped in `CreateAsyncFromSyncIterator`.
        let sync_method = match self.get_method(obj, SYM_WK_ITERATOR) {
            Ok(Some(m)) => m,
            Ok(None) => {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Object is not async iterable");
                return Err(JsThrow);
            }
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let sync_iter = match self.call_value(sync_method, obj, &[]) {
            Ok(it) => it,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !sync_iter.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Iterator must be an object");
            return Err(JsThrow);
        }
        if self.shadow.push(sync_iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let sync_next = match self.get_property_sym(sync_iter, SYM_NEXT) {
            Ok(n) => n,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.shadow.push(sync_next).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let async_iter = self.create_async_from_sync_iterator(sync_iter, sync_next);
        if self.shadow.push(async_iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let next_fn = self.get_property_sym(async_iter, SYM_NEXT);
        self.shadow.pop_to(saved_sp);
        Ok((async_iter, next_fn?))
    }

    pub fn create_async_from_sync_iterator(
        &mut self,
        sync_iter: JsValue,
        sync_next: JsValue,
    ) -> JsValue {
        self.maybe_gc_with_extra(&[sync_iter, sync_next], &[]);
        let mut obj = JsObject::new_ordinary(Some(self.intrinsics.async_from_sync_iterator_proto));
        obj.kind = ObjectKind::AsyncFromSyncIterator(AsyncFromSyncIterData {
            sync_iter,
            sync_next,
        });
        JsValue::from_object(self.heap.alloc_object(obj))
    }

    /// Implements `%AsyncFromSyncIteratorPrototype%.{next, return, throw}` (ECMA-262 27.1.4.2).
    pub fn async_from_sync_iterator_method(
        &mut self,
        this_arg: JsValue,
        kind: GenResumeKind,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let mut rt = self.shadow_scope();
        rt.root(this_arg)?;
        let promise_proto = rt.intrinsics.promise_proto;
        let type_err_proto = rt.intrinsics.type_error_proto;
        let promise_ref = rt.alloc_promise(promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        rt.root(promise_val)?;
        let (resolve, reject) = rt.create_resolving_functions(promise_ref);
        rt.root(resolve)?;
        rt.root(reject)?;

        let (sync_iter, sync_next) = match this_arg
            .as_object_ref()
            .map(|r| &rt.heap.get_object(r).kind)
        {
            Some(ObjectKind::AsyncFromSyncIterator(it)) => (it.sync_iter, it.sync_next),
            _ => {
                let err = rt.alloc_error(
                    type_err_proto,
                    "TypeError",
                    "AsyncFromSyncIterator method requires an AsyncFromSyncIterator",
                );
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        rt.root(sync_iter)?;
        rt.root(sync_next)?;

        let step_result = match kind {
            GenResumeKind::Next => {
                if args.is_empty() {
                    rt.call_value(sync_next, sync_iter, &[])
                } else {
                    rt.call_value(sync_next, sync_iter, &[args[0]])
                }
            }
            GenResumeKind::Return => match rt.get_method(sync_iter, SYM_RETURN) {
                Err(JsThrow) => Err(JsThrow),
                Ok(None) => {
                    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    if let Ok(iter_res) = rt.alloc_iter_result(v, true) {
                        let _ = rt.call_value(resolve, JsValue::UNDEFINED, &[iter_res]);
                    }
                    return Ok(promise_val);
                }
                Ok(Some(ret_fn)) => {
                    if args.is_empty() {
                        rt.call_value(ret_fn, sync_iter, &[])
                    } else {
                        rt.call_value(ret_fn, sync_iter, &[args[0]])
                    }
                }
            },
            GenResumeKind::Throw => match rt.get_method(sync_iter, SYM_THROW) {
                Err(JsThrow) => Err(JsThrow),
                Ok(None) => {
                    if rt.iterator_close(sync_iter, false).is_err() {
                        let err = rt.pending_exception;
                        rt.pending_exception = JsValue::UNDEFINED;
                        let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                    } else {
                        let err = rt.alloc_error(
                            type_err_proto,
                            "TypeError",
                            "The iterator does not provide a 'throw' method",
                        );
                        let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                    }
                    return Ok(promise_val);
                }
                Ok(Some(throw_fn)) => {
                    if args.is_empty() {
                        rt.call_value(throw_fn, sync_iter, &[])
                    } else {
                        rt.call_value(throw_fn, sync_iter, &[args[0]])
                    }
                }
            },
        };

        let result = match step_result {
            Ok(r) => r,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };

        if !result.is_object() {
            let err = rt.alloc_error(
                type_err_proto,
                "TypeError",
                "Iterator result is not an object",
            );
            let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
            return Ok(promise_val);
        }
        rt.root(result)?;

        // ECMA-262 27.1.4.4 `AsyncFromSyncIteratorContinuation(result, promiseCapability, syncIteratorRecord, closeOnRejection)`.
        let done_val = match rt.get_property_sym(result, SYM_DONE) {
            Ok(v) => v,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        let done = rt.to_boolean(done_val);
        let value = match rt.get_property_sym(result, SYM_VALUE) {
            Ok(v) => v,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        rt.root(value)?;

        let prom_ctor = JsValue::from_object(rt.intrinsics.promise_ctor);
        let value_wrapper = match rt.promise_resolve_ctor(prom_ctor, value) {
            Ok(p) => p,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if rt.shadow.push(err).is_some() {
                    if !done {
                        let _ = rt.iterator_close(sync_iter, true);
                        rt.pending_exception = JsValue::UNDEFINED;
                    }
                    let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                }
                return Ok(promise_val);
            }
        };
        {
            let mut rt = rt.inhibit_gc();
            let fn_proto = rt.intrinsics.function_proto;
            let on_ful = rt.heap.alloc_object(JsObject::new_function(
                Some(fn_proto),
                JsFunction::AsyncFromSyncContinuation { done },
            ));
            let on_ful_val = JsValue::from_object(on_ful);
            let on_rej_val = if !done {
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncFromSyncCloseOnReject { sync_iter },
                ));
                JsValue::from_object(on_rej)
            } else {
                JsValue::UNDEFINED
            };
            if let Some(vw_ref) = value_wrapper.as_object_ref() {
                rt.perform_promise_then(vw_ref, on_ful_val, on_rej_val, resolve, reject);
            }
        }
        Ok(promise_val)
    }
}
