//! ES6 `Promise`, microtask job queue, and host timer scheduling on [`Runtime`].

use crate::gc::{
    AsyncContextSnapshot, JsFunction, JsObject, ObjectKind, PromiseFinallyThunkData,
    PromiseReaction, PromiseState, PromiseTarget, PropertyAttrs, WeakKey,
};
use crate::intern::{SYM_CONSTRUCTOR, SYM_LENGTH, SYM_THEN, SYM_WK_SPECIES};
use crate::value::{GcRef, GcRoot, JsResult, JsThrow, JsValue};

use super::{MAX_MICROTASKS_PER_TURN, Microtask, Runtime, TimerEntry};

impl Runtime {
    // -----------------------------------------------------------------------
    // VM Async Context Register (V8 AsyncContextFrame / TC39 AsyncContext)
    // -----------------------------------------------------------------------

    /// Returns the active opaque async context value (`UNDEFINED` when empty).
    #[inline]
    pub fn async_context(&self) -> JsValue {
        self.async_ctx.current.context
    }

    /// Replaces the active opaque async context value and returns the previous value.
    #[inline]
    pub fn set_async_context(&mut self, ctx: JsValue) -> JsValue {
        std::mem::replace(&mut self.async_ctx.current.context, ctx)
    }

    /// Returns the active causal execution async ID (top-level = `1`).
    #[inline]
    pub fn execution_async_id(&self) -> u64 {
        self.async_ctx.current.async_id
    }

    /// Returns the active causal trigger async ID (top-level = `0`).
    #[inline]
    pub fn trigger_async_id(&self) -> u64 {
        self.async_ctx.current.trigger_async_id
    }

    /// Allocates a fresh monotonic async resource ID (`>= 2`).
    #[inline]
    pub fn alloc_async_id(&mut self) -> u64 {
        self.async_ctx.alloc_id()
    }

    /// Captures the active async context for a newly scheduled continuation,
    /// stamping a fresh child `async_id` triggered by the current `async_id`.
    #[inline]
    pub fn capture_async_context(&mut self) -> AsyncContextSnapshot {
        let cur = self.async_ctx.current;
        let child_id = self.async_ctx.alloc_id();
        AsyncContextSnapshot {
            context: cur.context,
            async_id: child_id,
            trigger_async_id: cur.async_id,
        }
    }

    /// Enters `snap` as the active async execution context, pushing the prior
    /// snapshot onto the GC-rooted `async_ctx.saved` stack so a GC during the
    /// callback can never sweep the outer context before [`Self::pop_async_context`].
    #[inline]
    pub fn push_async_context(&mut self, snap: AsyncContextSnapshot) {
        let prev = std::mem::replace(&mut self.async_ctx.current, snap);
        self.async_ctx.saved.push(prev);
    }

    /// Restores the async execution context pushed by [`Self::push_async_context`].
    #[inline]
    pub fn pop_async_context(&mut self) {
        if let Some(prev) = self.async_ctx.saved.pop() {
            self.async_ctx.current = prev;
        }
    }

    /// Swaps `snap` into the active async execution context and returns the
    /// prior snapshot for callers that immediately return it into JS (e.g.
    /// `AsyncLocalStorage.run` / `AsyncResource.runInAsyncScope`).
    #[inline]
    pub fn enter_async_context(&mut self, snap: AsyncContextSnapshot) -> AsyncContextSnapshot {
        std::mem::replace(&mut self.async_ctx.current, snap)
    }

    /// Enqueues a `queueMicrotask` callback capturing the current async context.
    #[inline]
    pub fn queue_microtask_cb(&mut self, cb: JsValue) {
        let async_ctx = self.capture_async_context();
        self.microtasks
            .push_back(Microtask::Callback { cb, async_ctx });
    }

    /// Schedules a `setTimeout`/`setInterval` timer capturing the current async context.
    pub fn schedule_timer(
        &mut self,
        callback: JsValue,
        args: Vec<JsValue>,
        delay_ms: i64,
        interval_ms: Option<i64>,
        refed: bool,
    ) -> u32 {
        let id = self.next_timer_id;
        self.next_timer_id = self.next_timer_id.wrapping_add(1).max(1);
        let now = crate::host::host_clock_now_ms();
        let async_ctx = self.capture_async_context();
        self.timers.push(TimerEntry {
            id,
            callback,
            args,
            due_ms: now.saturating_add(delay_ms),
            interval_ms,
            refed,
            async_ctx,
        });
        id
    }

    /// Collects GC roots for active and saved async contexts, microtask queue, and timers.
    pub(super) fn collect_async_roots(&self, roots: &mut Vec<GcRoot>) {
        if let Some(r) = self.async_ctx.current.context.as_gc_root() {
            roots.push(r);
        }
        for saved in &self.async_ctx.saved {
            if let Some(r) = saved.context.as_gc_root() {
                roots.push(r);
            }
        }
        for job in &self.microtasks {
            match job {
                Microtask::Reaction { reaction, argument } => {
                    match reaction.target {
                        PromiseTarget::Direct(child) => {
                            roots.push(GcRoot::Object(child));
                        }
                        PromiseTarget::Capability { resolve, reject } => {
                            if let Some(r) = resolve.as_gc_root() {
                                roots.push(r);
                            }
                            if let Some(r) = reject.as_gc_root() {
                                roots.push(r);
                            }
                        }
                    }
                    if let Some(r) = reaction.handler.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = reaction.async_ctx.context.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = argument.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::ThenableJob {
                    promise,
                    thenable,
                    then_fn,
                    async_ctx,
                } => {
                    roots.push(GcRoot::Object(*promise));
                    if let Some(r) = thenable.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = then_fn.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = async_ctx.context.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::Callback { cb, async_ctx } => {
                    if let Some(r) = cb.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = async_ctx.context.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::FinalizationCleanup(fr) => {
                    roots.push(GcRoot::Object(*fr));
                }
            }
        }
        for t in &self.timers {
            if let Some(r) = t.callback.as_gc_root() {
                roots.push(r);
            }
            for &a in &t.args {
                if let Some(r) = a.as_gc_root() {
                    roots.push(r);
                }
            }
            if let Some(r) = t.async_ctx.context.as_gc_root() {
                roots.push(r);
            }
        }
    }

    // -----------------------------------------------------------------------
    // ES6 Promise & Microtask Job Queue (ECMA-262 25.4)
    // -----------------------------------------------------------------------

    pub fn alloc_promise(&mut self, proto: GcRef) -> GcRef {
        self.maybe_gc_with_extra(&[], &[GcRoot::Object(proto)]);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Promise(self.heap.take_promise_data());
        self.heap.alloc_object(obj)
    }

    pub fn alloc_bool_cell(&mut self, initial: bool) -> GcRef {
        let mut obj = JsObject::new_ordinary(None);
        obj.kind = ObjectKind::BoolCell(initial);
        self.heap.alloc_object(obj)
    }

    pub fn alloc_promise_all_counter(&mut self, initial: usize) -> GcRef {
        let mut obj = JsObject::new_ordinary(None);
        obj.kind = ObjectKind::PromiseAllCounter(initial);
        self.heap.alloc_object(obj)
    }

    pub fn alloc_promise_value_thunk(&mut self, value: JsValue, is_throw: bool) -> GcRef {
        self.maybe_gc_with_extra(&[value], &[]);
        self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseValueThunk { value, is_throw },
        ))
    }

    pub fn alloc_promise_finally_thunk(
        &mut self,
        on_finally: JsValue,
        ctor: JsValue,
        is_throw: bool,
    ) -> GcRef {
        self.maybe_gc_with_extra(&[on_finally, ctor], &[]);
        self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseFinallyThunk(Box::new(PromiseFinallyThunkData {
                on_finally,
                ctor,
                is_throw,
            })),
        ))
    }

    /// ECMA-262 `CreateResolvingFunctions(promise)`.
    pub fn create_resolving_functions(&mut self, promise: GcRef) -> (JsValue, JsValue) {
        let cell = self.alloc_bool_cell(false);
        let resolve_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseResolve {
                promise,
                cell,
                is_reject: false,
            },
        ));
        self.define_own_data_property(
            resolve_ref,
            SYM_LENGTH,
            JsValue::from_number(1.0),
            PropertyAttrs::new(false, false, true),
        );
        let reject_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseResolve {
                promise,
                cell,
                is_reject: true,
            },
        ));
        self.define_own_data_property(
            reject_ref,
            SYM_LENGTH,
            JsValue::from_number(1.0),
            PropertyAttrs::new(false, false, true),
        );
        (
            JsValue::from_object(resolve_ref),
            JsValue::from_object(reject_ref),
        )
    }

    /// ECMA-262 `FulfillPromise(promise, value)`.
    pub fn fulfill_promise(&mut self, promise: GcRef, value: JsValue) {
        let (first, rest) = match &mut self.heap.get_object_mut(promise).kind {
            ObjectKind::Promise(p) if p.state == PromiseState::Pending => {
                p.state = PromiseState::Fulfilled;
                p.result = value;
                p.first_reject = None;
                p.reject_reactions.clear();
                let first = p.first_fulfill.take();
                let rest = if p.fulfill_reactions.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut p.fulfill_reactions)
                };
                (first, rest)
            }
            _ => return,
        };
        if let Some(reaction) = first {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: value,
            });
        }
        for reaction in rest {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: value,
            });
        }
    }

    /// ECMA-262 `RejectPromise(promise, reason)`.
    pub fn reject_promise(&mut self, promise: GcRef, reason: JsValue) {
        let (first, rest, was_handled) = match &mut self.heap.get_object_mut(promise).kind {
            ObjectKind::Promise(p) if p.state == PromiseState::Pending => {
                p.state = PromiseState::Rejected;
                p.result = reason;
                p.first_fulfill = None;
                p.fulfill_reactions.clear();
                let first = p.first_reject.take();
                let rest = if p.reject_reactions.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut p.reject_reactions)
                };
                if first.is_some() || !rest.is_empty() {
                    p.handled = true;
                }
                (first, rest, p.handled)
            }
            _ => return,
        };
        if !was_handled && let Some(hook) = self.host_hooks.on_unhandled_rejection {
            hook(self, promise);
        }
        if let Some(reaction) = first {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: reason,
            });
        }
        for reaction in rest {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: reason,
            });
        }
    }

    /// ECMA-262 Promise Resolution Procedure (self-check + thenable assimilation).
    pub fn resolve_promise(&mut self, promise: GcRef, resolution: JsValue) {
        if resolution.as_object_ref() == Some(promise) {
            let err = self.alloc_error(
                self.intrinsics.type_error_proto,
                "TypeError",
                "Chaining cycle detected for promise",
            );
            self.reject_promise(promise, err);
            return;
        }
        if !resolution.is_object() {
            self.fulfill_promise(promise, resolution);
            return;
        }
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.try_root_push(JsValue::from_object(promise)).is_none()
            || self.try_root_push(resolution).is_none()
            || self.try_root_push(saved_exc).is_none()
        {
            self.shadow.pop_to(saved_sp);
            let err = self.alloc_error(
                self.intrinsics.range_error_proto,
                "RangeError",
                "Maximum call stack size exceeded",
            );
            self.reject_promise(promise, err);
            return;
        }
        self.pending_exception = JsValue::UNDEFINED;
        let then_res = self.get_property_sym(resolution, SYM_THEN);
        match then_res {
            Err(JsThrow) => {
                if self.is_exiting() {
                    self.pending_exception = JsValue::UNDEFINED;
                    self.shadow.pop_to(saved_sp);
                    return;
                }
                let err = self.pending_exception;
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                self.reject_promise(promise, err);
            }
            Ok(then_val) => {
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                if !self.is_callable(then_val) {
                    self.fulfill_promise(promise, resolution);
                } else {
                    let async_ctx = self.capture_async_context();
                    self.microtasks.push_back(Microtask::ThenableJob {
                        promise,
                        thenable: resolution,
                        then_fn: then_val,
                        async_ctx,
                    });
                }
            }
        }
    }

    /// ECMA-262 `SpeciesConstructor(O, defaultConstructor)`.
    pub fn species_constructor(&mut self, obj: JsValue, default_ctor: GcRef) -> JsResult<JsValue> {
        let ctor = self.get_property_sym(obj, SYM_CONSTRUCTOR)?;
        if ctor.is_undefined() {
            return Ok(JsValue::from_object(default_ctor));
        }
        if !ctor.is_object() {
            self.throw_type_error("Constructor is not an object");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        self.root_push(ctor)?;
        let species = self.get_property_sym(ctor, SYM_WK_SPECIES);
        self.shadow.pop_to(saved_sp);
        let species = species?;
        if species.is_nullish() {
            return Ok(JsValue::from_object(default_ctor));
        }
        if !self.is_callable(species) {
            self.throw_type_error("Symbol.species is not a constructor");
            return Err(JsThrow);
        }
        Ok(species)
    }

    /// ECMA-262 `NewPromiseCapability(C)` returning `(promise, resolve, reject)`.
    pub fn new_promise_capability(
        &mut self,
        ctor: JsValue,
    ) -> JsResult<(JsValue, JsValue, JsValue)> {
        if !self.is_callable(ctor) {
            self.throw_type_error("Promise constructor is not callable");
            return Err(JsThrow);
        }
        // Fast path for the built-in `Promise` constructor.
        if ctor.as_object_ref() == Some(self.intrinsics.promise_ctor) {
            let p = self.alloc_promise(self.intrinsics.promise_proto);
            let (resolve, reject) = self.create_resolving_functions(p);
            return Ok((JsValue::from_object(p), resolve, reject));
        }
        let saved_sp = self.shadow.sp();
        self.root_push(ctor)?;
        let cap_arr = self.alloc_array(vec![JsValue::UNDEFINED, JsValue::UNDEFINED]);
        let cap_ref = cap_arr.as_object_ref().unwrap();
        if self.root_push(cap_arr).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        let exec_fn = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseCapabilityExecutor { cap_arr: cap_ref },
        ));
        let exec_val = JsValue::from_object(exec_fn);
        if self.root_push(exec_val).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        let promise = match self.construct_value(ctor, &[exec_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let (resolve, reject) = match &self.heap.get_object(cap_ref).kind {
            ObjectKind::Array(e) => (
                e.get_val(0).unwrap_or(JsValue::UNDEFINED),
                e.get_val(1).unwrap_or(JsValue::UNDEFINED),
            ),
            _ => (JsValue::UNDEFINED, JsValue::UNDEFINED),
        };
        self.shadow.pop_to(saved_sp);
        if !self.is_callable(resolve) || !self.is_callable(reject) {
            self.throw_type_error("Promise resolve or reject function is not callable");
            return Err(JsThrow);
        }
        Ok((promise, resolve, reject))
    }

    /// ECMA-262 `PromiseResolve(C, x)`.
    pub fn promise_resolve_ctor(&mut self, ctor: JsValue, x: JsValue) -> JsResult<JsValue> {
        if !ctor.is_object() {
            self.throw_type_error("Promise.resolve called on non-object");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        if self.root_push_all(&[ctor, x]).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        if let Some(x_ref) = x.as_object_ref()
            && matches!(self.heap.get_object(x_ref).kind, ObjectKind::Promise(_))
        {
            let x_ctor = match self.get_property_sym(x, SYM_CONSTRUCTOR) {
                Ok(c) => c,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if self.same_value(x_ctor, ctor) {
                self.shadow.pop_to(saved_sp);
                return Ok(x);
            }
        }
        let (promise, resolve, _reject) = match self.new_promise_capability(ctor) {
            Ok(cap) => cap,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.root_push_all(&[promise, resolve]).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        let res = self.call_value(resolve, JsValue::UNDEFINED, &[x]);
        self.shadow.pop_to(saved_sp);
        res?;
        Ok(promise)
    }

    /// ECMA-262 `PerformPromiseThen(promise, onFulfilled, onRejected, resultCapability)`.
    pub fn perform_promise_then(
        &mut self,
        promise_ref: GcRef,
        on_fulfilled: JsValue,
        on_rejected: JsValue,
        resolve: JsValue,
        reject: JsValue,
    ) {
        self.perform_promise_then_target(
            promise_ref,
            on_fulfilled,
            on_rejected,
            PromiseTarget::Capability { resolve, reject },
        );
    }

    /// Attaches a fulfillment/rejection reaction pair targeting either a direct
    /// built-in child `Promise` or a generic `(resolve, reject)` capability.
    pub fn perform_promise_then_target(
        &mut self,
        promise_ref: GcRef,
        on_fulfilled: JsValue,
        on_rejected: JsValue,
        target: PromiseTarget,
    ) {
        let on_ful = if self.is_callable(on_fulfilled) {
            on_fulfilled
        } else {
            JsValue::UNDEFINED
        };
        let on_rej = if self.is_callable(on_rejected) {
            on_rejected
        } else {
            JsValue::UNDEFINED
        };
        let async_ctx = self.capture_async_context();
        let ful_rx = PromiseReaction {
            target,
            handler: on_ful,
            is_fulfill: true,
            async_ctx,
        };
        let rej_rx = PromiseReaction {
            target,
            handler: on_rej,
            is_fulfill: false,
            async_ctx,
        };
        let (state, result) = match &mut self.heap.get_object_mut(promise_ref).kind {
            ObjectKind::Promise(p) => match p.state {
                PromiseState::Pending => {
                    p.push_fulfill(ful_rx);
                    p.push_reject(rej_rx);
                    p.handled = true;
                    return;
                }
                st => {
                    p.handled = true;
                    (st, p.result)
                }
            },
            _ => return,
        };
        if state == PromiseState::Rejected
            && let Some(hook) = self.host_hooks.on_rejection_handled
        {
            hook(self, promise_ref);
        }
        let reaction = if state == PromiseState::Fulfilled {
            ful_rx
        } else {
            rej_rx
        };
        self.microtasks.push_back(Microtask::Reaction {
            reaction,
            argument: result,
        });
    }

    /// Drains all queued ECMAScript Promise microtask jobs in FIFO order, bounded
    /// by `MAX_MICROTASKS_PER_TURN` to prevent infinite Promise self-requeue or
    /// looping checkpoint DoS without adding recursive stack frames.
    pub fn drain_microtasks(&mut self) {
        let mut executed = 0usize;
        loop {
            while let Some(job) = self.microtasks.pop_front() {
                if self.is_exiting() {
                    self.microtasks.clear();
                    return;
                }
                if executed >= MAX_MICROTASKS_PER_TURN {
                    self.microtasks.clear();
                    break;
                }
                executed += 1;
                let saved_sp = self.shadow.sp();
                let saved_exc = self.pending_exception;
                if self.try_root_push(saved_exc).is_none() {
                    self.shadow.pop_to(saved_sp);
                    break;
                }
                self.pending_exception = JsValue::UNDEFINED;
                match job {
                    Microtask::ThenableJob {
                        promise,
                        thenable,
                        then_fn,
                        async_ctx,
                    } => {
                        if self.try_root_push(JsValue::from_object(promise)).is_none()
                            || self.try_root_push(thenable).is_none()
                            || self.try_root_push(then_fn).is_none()
                            || self.try_root_push(async_ctx.context).is_none()
                        {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        let (res_fn, rej_fn) = self.create_resolving_functions(promise);
                        if self.try_root_push(res_fn).is_none()
                            || self.try_root_push(rej_fn).is_none()
                        {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        self.push_async_context(async_ctx);
                        let call_res = self.call_value(then_fn, thenable, &[res_fn, rej_fn]);
                        if call_res.is_err() {
                            if self.is_exiting() {
                                self.pop_async_context();
                                self.shadow.pop_to(saved_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                return;
                            }
                            let err = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            let _ = self.call_value(rej_fn, JsValue::UNDEFINED, &[err]);
                        }
                        self.pop_async_context();
                    }
                    Microtask::Reaction { reaction, argument } => {
                        let root_ok = self.try_root_push(argument).is_some()
                            && self.try_root_push(reaction.handler).is_some()
                            && self.try_root_push(reaction.async_ctx.context).is_some()
                            && match reaction.target {
                                PromiseTarget::Direct(child) => {
                                    self.try_root_push(JsValue::from_object(child)).is_some()
                                }
                                PromiseTarget::Capability { resolve, reject } => {
                                    self.try_root_push(resolve).is_some()
                                        && self.try_root_push(reject).is_some()
                                }
                            };
                        if !root_ok {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        self.push_async_context(reaction.async_ctx);
                        let (is_reject_out, out_val) = if reaction.handler.is_undefined() {
                            (!reaction.is_fulfill, argument)
                        } else {
                            match self.call_value(reaction.handler, JsValue::UNDEFINED, &[argument])
                            {
                                Ok(v) => (false, v),
                                Err(JsThrow) => {
                                    if self.is_exiting() {
                                        self.pop_async_context();
                                        self.shadow.pop_to(saved_sp);
                                        self.pending_exception = JsValue::UNDEFINED;
                                        return;
                                    }
                                    let err = self.pending_exception;
                                    self.pending_exception = JsValue::UNDEFINED;
                                    (true, err)
                                }
                            }
                        };
                        match reaction.target {
                            PromiseTarget::Direct(child) => {
                                if is_reject_out {
                                    self.reject_promise(child, out_val);
                                } else if !out_val.is_object() {
                                    self.fulfill_promise(child, out_val);
                                } else {
                                    self.resolve_promise(child, out_val);
                                }
                            }
                            PromiseTarget::Capability { resolve, reject } => {
                                if is_reject_out {
                                    if !reject.is_undefined() {
                                        let _ =
                                            self.call_value(reject, JsValue::UNDEFINED, &[out_val]);
                                    }
                                } else if !resolve.is_undefined() {
                                    let _ =
                                        self.call_value(resolve, JsValue::UNDEFINED, &[out_val]);
                                }
                            }
                        }
                        self.pop_async_context();
                    }
                    Microtask::Callback { cb, async_ctx } => {
                        if self.try_root_push(cb).is_none()
                            || self.try_root_push(async_ctx.context).is_none()
                        {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        self.push_async_context(async_ctx);
                        if self.call_value(cb, JsValue::UNDEFINED, &[]).is_err() {
                            if self.is_exiting() {
                                self.pop_async_context();
                                self.shadow.pop_to(saved_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                return;
                            }
                            let exc = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            if let Some(hook) = self.host_hooks.on_uncaught_error {
                                hook(self, exc);
                            }
                        }
                        self.pop_async_context();
                        self.pending_exception = JsValue::UNDEFINED;
                    }
                    Microtask::FinalizationCleanup(fr_ref) => {
                        if self.try_root_push(JsValue::from_object(fr_ref)).is_none() {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        loop {
                            let next_item = if let ObjectKind::FinalizationRegistry(fr) =
                                &mut self.heap.get_object_mut(fr_ref).kind
                            {
                                if let Some(pos) = fr.cells.iter().position(|c| c.target.is_none())
                                {
                                    let cell = fr.cells.remove(pos);
                                    Some((fr.cleanup_callback, cell.held_value))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let Some((cb, held_val)) = next_item else {
                                break;
                            };
                            let cell_sp = self.shadow.sp();
                            if self.try_root_push(cb).is_none()
                                || self.try_root_push(held_val).is_none()
                            {
                                self.shadow.pop_to(cell_sp);
                                break;
                            }
                            let res = self.call_value(cb, JsValue::UNDEFINED, &[held_val]);
                            self.shadow.pop_to(cell_sp);
                            if res.is_err() {
                                let exc = self.pending_exception;
                                self.pending_exception = JsValue::UNDEFINED;
                                let exc_sp = self.shadow.sp();
                                let msg = if self.try_root_push(exc).is_some() {
                                    self.to_string_rust(exc).unwrap_or_else(|_| {
                                        "Uncaught FinalizationRegistry error".to_owned()
                                    })
                                } else {
                                    "Uncaught FinalizationRegistry error".to_owned()
                                };
                                self.shadow.pop_to(exc_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                crate::host::host_log(&format!(
                                    "Uncaught in FinalizationRegistry: {msg}"
                                ));
                                let has_more = matches!(
                                    &self.heap.get_object(fr_ref).kind,
                                    ObjectKind::FinalizationRegistry(fr)
                                        if fr.cells.iter().any(|c| c.target.is_none())
                                );
                                if has_more {
                                    self.microtasks
                                        .push_back(Microtask::FinalizationCleanup(fr_ref));
                                }
                                break;
                            }
                        }
                    }
                }
                self.shadow.pop_to(saved_sp);
                self.pending_exception = saved_exc;
                if self.is_exiting() {
                    self.microtasks.clear();
                    return;
                }
            }
            if let Some(drain_ticks) = self.host_hooks.on_drain_host_ticks {
                let saved_exc = self.pending_exception;
                let saved_sp = self.shadow.sp();
                let pushed = self.try_root_push(saved_exc).is_some();
                self.pending_exception = JsValue::UNDEFINED;
                match drain_ticks(self) {
                    Ok(ran) => {
                        if pushed {
                            self.shadow.pop_to(saved_sp);
                        }
                        self.pending_exception = saved_exc;
                        if self.is_exiting() {
                            return;
                        }
                        if ran && !self.microtasks.is_empty() && executed < MAX_MICROTASKS_PER_TURN
                        {
                            continue;
                        }
                    }
                    Err(JsThrow) => {
                        if !self.is_exiting() {
                            let exc = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            if let Some(hook) = self.host_hooks.on_uncaught_error {
                                hook(self, exc);
                            }
                        } else {
                            self.pending_exception = JsValue::UNDEFINED;
                        }
                        if pushed {
                            self.shadow.pop_to(saved_sp);
                        }
                        self.pending_exception = saved_exc;
                        break;
                    }
                }
            }
            if executed >= MAX_MICROTASKS_PER_TURN
                || self.host_hooks.on_checkpoint.is_none()
                || self.in_checkpoint
            {
                break;
            }
            executed += 1;
            let saved_sp = self.shadow.sp();
            let saved_exc = self.pending_exception;
            if self.try_root_push(saved_exc).is_none() {
                self.shadow.pop_to(saved_sp);
                break;
            }
            self.pending_exception = JsValue::UNDEFINED;
            if self.run_checkpoint().is_err() {
                let exc = self.pending_exception;
                self.pending_exception = JsValue::UNDEFINED;
                let exc_sp = self.shadow.sp();
                let msg = if self.try_root_push(exc).is_some() {
                    self.to_string_rust(exc)
                        .unwrap_or_else(|_| "Uncaught host checkpoint error".to_owned())
                } else {
                    "Uncaught host checkpoint error".to_owned()
                };
                self.shadow.pop_to(exc_sp);
                self.pending_exception = JsValue::UNDEFINED;
                crate::host::host_log(&format!("Uncaught in host checkpoint: {msg}"));
            }
            self.pending_exception = saved_exc;
            self.shadow.pop_to(saved_sp);
            if self.microtasks.is_empty() {
                break;
            }
        }
        // ECMA-262 ClearKeptObjects at end of execution turn / job drain.
        if !self.kept_objects.is_empty() {
            self.kept_objects.clear();
            self.heap.mark_weak_dirty();
        }
    }

    #[inline]
    pub fn add_to_kept_objects(&mut self, key: WeakKey) {
        if !self.kept_objects.contains(&key) {
            self.kept_objects.push(key);
        }
    }

    /// Runs the guest event loop until all queued microtasks and active
    /// `setTimeout`/`setInterval` timers have completed, parking via kernel
    /// `OP_TIMEOUT` (`io_uring` `IORING_OP_TIMEOUT`) between timer expirations.
    pub fn run_event_loop(&mut self) -> JsResult<()> {
        if let Some(drive) = self.host_hooks.on_drive_event_loop {
            return drive(self);
        }
        const MAX_TIMER_TICKS: usize = 100_000;
        self.drain_microtasks();
        let mut ticks = 0usize;
        while !self.timers.is_empty() && ticks < MAX_TIMER_TICKS {
            ticks += 1;
            // Pick earliest due timer (FIFO tie-break by timer `id`).
            let mut best_idx = 0usize;
            for i in 1..self.timers.len() {
                let a = &self.timers[i];
                let b = &self.timers[best_idx];
                if a.due_ms < b.due_ms || (a.due_ms == b.due_ms && a.id < b.id) {
                    best_idx = i;
                }
            }
            let due_ms = self.timers[best_idx].due_ms;
            let mut now = crate::host::host_clock_now_ms();
            if due_ms > now {
                let wait_ms = (due_ms - now) as u64;
                let _ = crate::host::host_timeout_ns(wait_ms.saturating_mul(1_000_000));
                now = crate::host::host_clock_now_ms().max(due_ms);
            }
            let entry = self.timers.remove(best_idx);
            self.async_waiters.retain(|w| w.timer_id != Some(entry.id));
            // Reschedule interval BEFORE invoking callback so `clearInterval(id)`
            // inside the callback cancels future firings cleanly.
            if let Some(iv) = entry.interval_ms {
                self.timers.push(TimerEntry {
                    id: entry.id,
                    callback: entry.callback,
                    args: entry.args.clone(),
                    due_ms: now.saturating_add(iv),
                    interval_ms: Some(iv),
                    refed: entry.refed,
                    async_ctx: entry.async_ctx,
                });
            }
            let saved_sp = self.shadow.sp();
            let saved_exc = self.pending_exception;
            let mut root_ok = self.try_root_push(saved_exc).is_some()
                && self.try_root_push(entry.callback).is_some()
                && self.try_root_push(entry.async_ctx.context).is_some();
            if root_ok {
                for &a in &entry.args {
                    if self.try_root_push(a).is_none() {
                        root_ok = false;
                        break;
                    }
                }
            }
            let mut cb_res: JsResult<()> = Ok(());
            if root_ok {
                self.push_async_context(entry.async_ctx);
                self.pending_exception = JsValue::UNDEFINED;
                if self.is_callable(entry.callback) {
                    let global_this = JsValue::from_object(self.global_obj);
                    if self
                        .call_value(entry.callback, global_this, &entry.args)
                        .is_err()
                    {
                        cb_res = Err(JsThrow);
                    }
                } else if let Some(eval_fn) = self.eval_compiler {
                    match self.to_string_rust(entry.callback) {
                        Ok(src) => {
                            if eval_fn(self, &src, false).is_err() {
                                cb_res = Err(JsThrow);
                            }
                        }
                        Err(JsThrow) => cb_res = Err(JsThrow),
                    }
                }
                self.pop_async_context();
            }
            self.shadow.pop_to(saved_sp);
            if cb_res.is_err() {
                // Propagate uncaught timer callback exception to host/CLI.
                self.timers.clear();
                return Err(JsThrow);
            }
            self.pending_exception = saved_exc;
            self.drain_microtasks();
        }
        Ok(())
    }
}
