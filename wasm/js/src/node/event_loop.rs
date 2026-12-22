//! Unified Node.js event loop over `sho.ring_enter`: `process.nextTick`,
//! Promise microtasks, timers, `setImmediate`, batched async SQE submission,
//! and CQE completion dispatch.

use std::collections::VecDeque;

use crate::ext::{AsyncContextSnapshot, HostTracer};
use crate::fxhash::FxHashMap;
use crate::gc::{ObjectKind, PromiseState};
use crate::host::{
    GuestCqe, GuestSqe, OP_CANCEL, OP_IPC_RECV, OP_TIMEOUT, RING_MORE, host_clock_now_ms,
    host_drain_stashed_cqes, host_ring_enter, host_ring_submit_one, host_stash_cqes,
    host_unstash_cqes_front,
};
use crate::node::state::{node_state, node_state_mut};
use crate::runtime::{Runtime, TimerEntry};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

/// Callback invoked when an async `sho.ring_enter` operation completes.
pub type AsyncIoCallback = fn(&mut Runtime, u64, GuestCqe, &mut PendingAsyncOp) -> JsResult<()>;

/// Heap-pinned buffers and JS callback state for an in-flight `sho.ring_enter` op.
pub struct PendingAsyncOp {
    pub user_data: u64,
    /// When `true`, keeps the Node event loop alive (unref'd handles do not).
    pub refed: bool,
    /// When `true`, remains registered across `RING_MORE` CQEs (multishot accept).
    pub multishot: bool,
    /// Primary pinned byte buffer (e.g., recv/read/stat/dns output or send payload).
    pub buf: Vec<u8>,
    /// Secondary pinned byte buffer (kept alive for kernel DMA until CQE).
    #[allow(dead_code)]
    pub aux_buf: Box<[u8]>,
    /// Optional 16-byte descriptor buffer (kept pinned for kernel DMA until CQE).
    #[allow(dead_code)]
    pub desc: Box<[u8]>,
    /// Associated JS callback/target object (GC-rooted).
    pub js_cb: JsValue,
    /// Associated JS auxiliary value (e.g. socket/server/promise resolve/reject, GC-rooted).
    pub js_aux: JsValue,
    /// Associated JS extra value (GC-rooted).
    pub js_extra: JsValue,
    /// Numeric tag (fd handle, worker id, etc.).
    pub tag: u64,
    pub on_complete: AsyncIoCallback,
}

/// Scheduled `setImmediate` callback entry.
pub struct ImmediateEntry {
    pub id: u32,
    pub callback: JsValue,
    pub args: Vec<JsValue>,
    pub refed: bool,
    pub async_ctx: AsyncContextSnapshot,
}

/// Private event-loop queues, timer arming state, and pending async ring ops
/// owned by [`crate::node::state::NodeState`].
pub(super) struct EventLoopState {
    next_tick_queue: VecDeque<(JsValue, Vec<JsValue>, AsyncContextSnapshot)>,
    immediate_queue: VecDeque<ImmediateEntry>,
    next_immediate_id: u32,
    next_async_ud: u64,
    async_ops: FxHashMap<u64, (PendingAsyncOp, AsyncContextSnapshot)>,
    queued_sqes: Vec<GuestSqe>,
    armed_timer_ud: Option<u64>,
    armed_timer_due_ms: Option<i64>,
    uncaught_error: Option<JsValue>,
    unhandled_rejections: VecDeque<GcRef>,
}

impl EventLoopState {
    pub(super) fn new() -> Self {
        Self {
            next_tick_queue: VecDeque::new(),
            immediate_queue: VecDeque::new(),
            next_immediate_id: 1,
            next_async_ud: 1,
            async_ops: FxHashMap::default(),
            queued_sqes: Vec::with_capacity(32),
            armed_timer_ud: None,
            armed_timer_due_ms: None,
            uncaught_error: None,
            unhandled_rejections: VecDeque::new(),
        }
    }

    fn alloc_async_ud(&mut self) -> u64 {
        let id = self.next_async_ud;
        self.next_async_ud = self.next_async_ud.wrapping_add(1).max(1);
        id
    }

    pub(super) fn push_next_tick(
        &mut self,
        cb: JsValue,
        args: Vec<JsValue>,
        async_ctx: AsyncContextSnapshot,
    ) {
        self.next_tick_queue.push_back((cb, args, async_ctx));
    }

    pub(super) fn schedule_immediate(
        &mut self,
        callback: JsValue,
        args: Vec<JsValue>,
        async_ctx: AsyncContextSnapshot,
    ) -> u32 {
        let id = self.next_immediate_id;
        self.next_immediate_id = self.next_immediate_id.wrapping_add(1).max(1);
        self.immediate_queue.push_back(ImmediateEntry {
            id,
            callback,
            args,
            refed: true,
            async_ctx,
        });
        id
    }

    pub(super) fn clear_immediate(&mut self, id: u32) {
        self.immediate_queue.retain(|im| im.id != id);
    }

    pub(super) fn set_immediate_ref(&mut self, id: u32, refed: bool) {
        for im in &mut self.immediate_queue {
            if im.id == id {
                im.refed = refed;
            }
        }
    }

    pub(super) fn set_async_op_ref(&mut self, ud: u64, refed: bool) {
        if let Some((op, _)) = self.async_ops.get_mut(&ud) {
            op.refed = refed;
        }
    }

    /// If `ud` is still queued in `queued_sqes`, removes the SQE and returns
    /// its owned read buffer for recycling. Otherwise disarms the in-flight op
    /// (`refed = false`, `multishot = false`) and returns `None`.
    pub(super) fn cancel_or_disarm_op(&mut self, ud: u64) -> Option<Vec<u8>> {
        if let Some(pos) = self.queued_sqes.iter().position(|s| s.user_data == ud) {
            self.queued_sqes.remove(pos);
            let buf = self
                .async_ops
                .remove(&ud)
                .map(|(op, _)| op.buf)
                .unwrap_or_default();
            return Some(buf);
        }
        if let Some((op, ctx)) = self.async_ops.get_mut(&ud) {
            op.refed = false;
            op.multishot = false;
            op.js_cb = JsValue::UNDEFINED;
            op.js_aux = JsValue::UNDEFINED;
            op.js_extra = JsValue::UNDEFINED;
            ctx.context = JsValue::UNDEFINED;
        }
        None
    }

    fn has_refed_async_ops(&self) -> bool {
        self.async_ops.values().any(|(op, _)| op.refed)
    }

    fn has_refed_immediates(&self) -> bool {
        self.immediate_queue.iter().any(|im| im.refed)
    }

    pub(super) fn trace_roots(&self, tracer: &mut HostTracer<'_>) {
        for (cb, args, ctx) in &self.next_tick_queue {
            tracer.mark_value(*cb);
            for &a in args {
                tracer.mark_value(a);
            }
            tracer.mark_value(ctx.context);
        }
        for imm in &self.immediate_queue {
            tracer.mark_value(imm.callback);
            for &a in &imm.args {
                tracer.mark_value(a);
            }
            tracer.mark_value(imm.async_ctx.context);
        }
        for (op, ctx) in self.async_ops.values() {
            tracer.mark_value(op.js_cb);
            tracer.mark_value(op.js_aux);
            tracer.mark_value(op.js_extra);
            tracer.mark_value(ctx.context);
        }
        if let Some(exc) = self.uncaught_error {
            tracer.mark_value(exc);
        }
        for &prom_ref in &self.unhandled_rejections {
            tracer.mark_ref(prom_ref);
        }
    }
}

pub(super) fn drain_node_next_ticks_hook(rt: &mut Runtime) -> JsResult<bool> {
    if rt.is_exiting()
        || !node_state(rt).is_some_and(|n| !n.event_loop().next_tick_queue.is_empty())
    {
        return Ok(false);
    }
    drain_next_ticks(rt)?;
    Ok(true)
}

pub(super) fn record_node_unhandled_rejection(rt: &mut Runtime, promise: GcRef) {
    if !rt.is_exiting()
        && let Some(node) = node_state_mut(rt)
    {
        node.event_loop_mut()
            .unhandled_rejections
            .push_back(promise);
    }
}

pub(super) fn clear_node_unhandled_rejection(rt: &mut Runtime, promise: GcRef) {
    if let Some(node) = node_state_mut(rt) {
        node.event_loop_mut()
            .unhandled_rejections
            .retain(|&r| r != promise);
    }
}

pub(super) fn record_node_uncaught_error(rt: &mut Runtime, exc: JsValue) {
    if let Some(node) = node_state_mut(rt) {
        let el = node.event_loop_mut();
        if el.uncaught_error.is_none() {
            el.uncaught_error = Some(exc);
        }
    }
}

/// Invokes a zero-arg Node lifecycle hook (`emitBeforeExit` / `emitExit`).
fn invoke_node_lifecycle_hook(rt: &mut Runtime, name: &str) -> JsResult<()> {
    if node_state(rt).is_none_or(|n| !n.globals_loaded()) {
        return Ok(());
    }
    let cb = node_state(rt)
        .and_then(|n| n.root(name))
        .unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(cb) {
        return Ok(());
    }
    rt.call_value(cb, JsValue::UNDEFINED, &[]).map(|_| ())
}

/// Drains `process.nextTick` callbacks before Promise microtasks.
pub fn drain_next_ticks(rt: &mut Runtime) -> JsResult<()> {
    const MAX_TICKS: usize = 100_000;
    let mut count = 0usize;
    while count < MAX_TICKS {
        if rt.is_exiting() {
            break;
        }
        let next = node_state_mut(rt).and_then(|n| n.event_loop_mut().next_tick_queue.pop_front());
        let Some((cb, args, async_ctx)) = next else {
            break;
        };
        count += 1;
        let saved_sp = rt.shadow.sp();
        let mut ok =
            rt.try_root_push(cb).is_some() && rt.try_root_push(async_ctx.context).is_some();
        if ok {
            for &a in &args {
                if rt.try_root_push(a).is_none() {
                    ok = false;
                    break;
                }
            }
        }
        let res = if ok {
            let prev_ctx = rt.enter_async_context(async_ctx);
            let r = rt.call_value(cb, JsValue::UNDEFINED, &args).map(|_| ());
            rt.restore_async_context(prev_ctx);
            r
        } else {
            Ok(())
        };
        rt.shadow.pop_to(saved_sp);
        res?;
    }
    Ok(())
}

/// Invokes a boolean-returning Node lifecycle hook registered via `b.setNodeHook`.
fn invoke_node_bool_hook(rt: &mut Runtime, name: &str, args: &[JsValue]) -> JsResult<bool> {
    if node_state(rt).is_none_or(|n| !n.globals_loaded()) {
        return Ok(false);
    }
    let Some(fn_val) = node_state(rt).and_then(|n| n.root(name)) else {
        return Ok(false);
    };
    let saved_sp = rt.shadow.sp();
    let mut ok = rt.try_root_push(fn_val).is_some();
    if ok {
        for &a in args {
            if rt.try_root_push(a).is_none() {
                ok = false;
                break;
            }
        }
    }
    if !ok {
        rt.shadow.pop_to(saved_sp);
        return Ok(false);
    }
    let res = rt.call_value(fn_val, JsValue::UNDEFINED, args);
    rt.shadow.pop_to(saved_sp);
    res.map(|v| rt.to_boolean(v))
}

/// Drains `process.nextTick`, microtasks, deferred uncaught microtask/`nextTick`
/// errors, and unhandled promise rejections in a unified turn loop.
fn drain_turn_queues(rt: &mut Runtime) -> JsResult<()> {
    loop {
        if rt.is_exiting() {
            return Ok(());
        }
        if let Err(JsThrow) = drain_next_ticks(rt) {
            if rt.is_exiting() {
                return Ok(());
            }
            let err = rt.take_exception();
            if let Some(node) = node_state_mut(rt) {
                let el = node.event_loop_mut();
                if el.uncaught_error.is_none() {
                    el.uncaught_error = Some(err);
                }
            }
        }
        rt.drain_microtasks();
        if rt.is_exiting() {
            return Ok(());
        }
        if let Some(err) = node_state_mut(rt).and_then(|n| n.event_loop_mut().uncaught_error.take())
        {
            let handled = rt.with_shadow_scope(|rt| {
                rt.root_push(err)?;
                invoke_node_bool_hook(rt, "emitUncaughtException", &[err])
            });
            if rt.is_exiting() {
                return Ok(());
            }
            if !handled? {
                rt.pending_exception = err;
                return Err(JsThrow);
            }
            continue;
        }
        // Pop one rejected promise at a time so any remaining entries stay
        // GC-rooted in `unhandled_rejections` while JS listeners run.
        let next_prom =
            node_state_mut(rt).and_then(|n| n.event_loop_mut().unhandled_rejections.pop_front());
        if let Some(prom_ref) = next_prom {
            let reason_opt = match &mut rt.heap.get_object_mut(prom_ref).kind {
                ObjectKind::Promise(p) if p.state == PromiseState::Rejected && !p.handled => {
                    p.handled = true;
                    Some(p.result)
                }
                _ => None,
            };
            if let Some(reason) = reason_opt {
                let prom_val = JsValue::from_object(prom_ref);
                let handled = rt.with_shadow_scope(|rt| {
                    rt.root_push(reason)?;
                    rt.root_push(prom_val)?;
                    invoke_node_bool_hook(rt, "emitUnhandledRejection", &[reason, prom_val])
                });
                if rt.is_exiting() {
                    return Ok(());
                }
                if !handled? {
                    rt.pending_exception = reason;
                    return Err(JsThrow);
                }
            }
            continue;
        }
        let has_more = node_state(rt).is_some_and(|n| {
            let el = n.event_loop();
            !el.next_tick_queue.is_empty()
                || el.uncaught_error.is_some()
                || !el.unhandled_rejections.is_empty()
        }) || !rt.microtasks.is_empty();
        if !has_more {
            break;
        }
    }
    Ok(())
}

/// Unified Node.js event loop over `sho.ring_enter`:
/// 1. Drains `process.nextTick` + microtasks + unhandled rejections.
/// 2. Fires due timers (`setTimeout`/`setInterval`).
/// 3. Polls non-blocking `sho.ring_enter` completions (plus stashed CQEs).
/// 4. Fires `setImmediate` callbacks.
/// 5. Exits when `process.exit()` fired or when no ref'd timers, immediates,
///    or async I/O operations remain; otherwise parks in `sho.ring_enter` with
///    the earliest ref'd timer's `OP_TIMEOUT` armed alongside active I/O.
pub fn drive_node_event_loop(rt: &mut Runtime) -> JsResult<()> {
    let mut cqes = [GuestCqe::default(); 64];
    let mut stashed = Vec::new();

    loop {
        if rt.is_exiting() {
            break;
        }
        drain_turn_queues(rt)?;
        if rt.is_exiting() {
            break;
        }

        // 1. Fire all currently due timers (skip `OP_CLOCK_NOW` when no timers exist).
        let mut fired_timer = false;
        if !rt.timers.is_empty() {
            let now = host_clock_now_ms();
            while let Some(idx) = find_earliest_due_timer(&rt.timers, now) {
                fired_timer = true;
                let entry = rt.timers.remove(idx);
                rt.async_waiters.retain(|w| w.timer_id != Some(entry.id));
                if let Some(iv) = entry.interval_ms {
                    rt.timers.push(TimerEntry {
                        id: entry.id,
                        callback: entry.callback,
                        args: entry.args.clone(),
                        due_ms: now.saturating_add(iv),
                        interval_ms: Some(iv),
                        refed: entry.refed,
                        async_ctx: entry.async_ctx,
                    });
                }
                let res = invoke_timer_entry(rt, &entry);
                capture_callback_result(rt, res)?;
                drain_turn_queues(rt)?;
                if rt.is_exiting() {
                    return Ok(());
                }
            }
        }

        // 2. Drain any stashed CQEs; when timers or immediates will keep this
        //    turn busy, flush queued SQEs or perform a non-blocking poll so
        //    ready I/O completions are never starved by `setImmediate`/0ms timer loops.
        stashed.clear();
        host_drain_stashed_cqes(&mut stashed);
        let (has_immediates, has_queued, has_inflight_io) =
            node_state(rt).map_or((false, false, false), |n| {
                let el = n.event_loop();
                (
                    !el.immediate_queue.is_empty(),
                    !el.queued_sqes.is_empty(),
                    !el.async_ops.is_empty() || el.armed_timer_ud.is_some(),
                )
            });
        if stashed.is_empty() && (fired_timer || has_immediates) {
            if has_queued {
                flush_queued_sqes_nonblocking(rt);
                host_drain_stashed_cqes(&mut stashed);
            } else if has_inflight_io {
                let n = host_ring_enter(&[], &mut cqes, 0);
                if n > 0 {
                    let count = (n as usize).min(cqes.len());
                    stashed.extend_from_slice(&cqes[..count]);
                }
            }
        }
        let mut dispatched_cqe = false;
        if !stashed.is_empty() {
            for i in 0..stashed.len() {
                let cqe = stashed[i];
                if let Some(node) = node_state_mut(rt) {
                    let el = node.event_loop_mut();
                    if el.armed_timer_ud == Some(cqe.user_data) {
                        el.armed_timer_ud = None;
                        el.armed_timer_due_ms = None;
                        continue;
                    }
                }
                if cqe.user_data == 0 {
                    continue;
                }
                dispatched_cqe = true;
                let res = dispatch_async_cqe(rt, cqe);
                let step = capture_callback_result(rt, res).and_then(|()| drain_turn_queues(rt));
                if step.is_err() || rt.is_exiting() {
                    if i + 1 < stashed.len() {
                        host_unstash_cqes_front(&stashed[i + 1..]);
                    }
                    step?;
                    return Ok(());
                }
            }
            stashed.clear();
        }

        // 3. Fire one batch of `setImmediate` callbacks, popping one entry at a
        //    time so remaining queued entries stay GC-rooted in `immediate_queue`.
        let imm_batch = node_state(rt).map_or(0, |n| n.event_loop().immediate_queue.len());
        if imm_batch > 0 {
            for _ in 0..imm_batch {
                let Some(imm) =
                    node_state_mut(rt).and_then(|n| n.event_loop_mut().immediate_queue.pop_front())
                else {
                    break;
                };
                let saved_sp = rt.shadow.sp();
                let mut ok = rt.try_root_push(imm.callback).is_some()
                    && rt.try_root_push(imm.async_ctx.context).is_some();
                if ok {
                    for &a in &imm.args {
                        if rt.try_root_push(a).is_none() {
                            ok = false;
                            break;
                        }
                    }
                }
                let res = if ok {
                    let prev_ctx = rt.enter_async_context(imm.async_ctx);
                    let global_this = JsValue::from_object(rt.global_obj);
                    let r = rt
                        .call_value(imm.callback, global_this, &imm.args)
                        .map(|_| ());
                    rt.restore_async_context(prev_ctx);
                    r
                } else {
                    Ok(())
                };
                rt.shadow.pop_to(saved_sp);
                capture_callback_result(rt, res)?;
                drain_turn_queues(rt)?;
                if rt.is_exiting() {
                    return Ok(());
                }
            }
            continue;
        }

        if fired_timer || dispatched_cqe {
            continue;
        }

        // 4. Determine whether any ref'd work keeps the event loop alive.
        let has_refed_timers = rt.timers.iter().any(|t| t.refed);
        let (has_refed_io, has_next_ticks) = node_state(rt).map_or((false, false), |n| {
            let el = n.event_loop();
            (
                el.has_refed_async_ops() || el.has_refed_immediates(),
                !el.next_tick_queue.is_empty(),
            )
        });
        if has_next_ticks {
            continue;
        }
        if !has_refed_timers && !has_refed_io {
            // Flush any trailing fire-and-forget SQEs (e.g. `OP_IO_CLOSE`) before
            // firing lifecycle hooks or returning to REPL/exit.
            flush_queued_sqes_nonblocking(rt);
            // Fire `process.emit('beforeExit')` once when the loop empties; if
            // listeners schedule new work, continue looping.
            let is_repl = node_state(rt).is_some_and(|n| n.boot().mode == "repl");
            if !is_repl {
                invoke_node_lifecycle_hook(rt, "emitBeforeExit")?;
                drain_turn_queues(rt)?;
                if rt.is_exiting() {
                    break;
                }
                let more_work = rt.timers.iter().any(|t| t.refed)
                    || node_state(rt).is_some_and(|n| {
                        let el = n.event_loop();
                        el.has_refed_async_ops()
                            || el.has_refed_immediates()
                            || !el.next_tick_queue.is_empty()
                    });
                if more_work {
                    continue;
                }
                invoke_node_lifecycle_hook(rt, "emitExit")?;
            }
            if let Some(node) = node_state_mut(rt) {
                let el = node.event_loop_mut();
                if let Some(prev) = el.armed_timer_ud.take() {
                    el.armed_timer_due_ms = None;
                    el.queued_sqes.push(GuestSqe {
                        opcode: OP_CANCEL,
                        arg: prev,
                        user_data: 0,
                        ..GuestSqe::default()
                    });
                }
            }
            flush_queued_sqes_nonblocking(rt);
            break;
        }

        // 5. Park in `sho.ring_enter(..., min_complete=1)`, flushing all queued
        //    async SQEs and keeping any matching `OP_TIMEOUT` armed persistently
        //    across turns (only cancelling/re-arming when the earliest deadline
        //    changes, and flushing synchronous `OP_CANCEL` SQEs non-blockingly
        //    before parking so `user_data == 0` completions never spin the loop).
        let mut sqes = node_state_mut(rt)
            .map(|n| std::mem::take(&mut n.event_loop_mut().queued_sqes))
            .unwrap_or_default();
        let next_due = rt.timers.iter().map(|t| t.due_ms).min();
        if let Some(due_ms) = next_due {
            let now2 = host_clock_now_ms();
            if due_ms <= now2 {
                if let Some(node) = node_state_mut(rt) {
                    node.event_loop_mut().queued_sqes = sqes;
                }
                continue;
            }
            let already_armed = node_state(rt).is_some_and(|n| {
                let el = n.event_loop();
                el.armed_timer_ud.is_some() && el.armed_timer_due_ms == Some(due_ms)
            });
            if !already_armed {
                let wait_ns = ((due_ms - now2) as u64).saturating_mul(1_000_000);
                if let Some(node) = node_state_mut(rt) {
                    let el = node.event_loop_mut();
                    if let Some(prev) = el.armed_timer_ud.take() {
                        el.armed_timer_due_ms = None;
                        sqes.push(GuestSqe {
                            opcode: OP_CANCEL,
                            arg: prev,
                            user_data: 0,
                            ..GuestSqe::default()
                        });
                    }
                    let ud = el.alloc_async_ud();
                    el.armed_timer_ud = Some(ud);
                    el.armed_timer_due_ms = Some(due_ms);
                    sqes.push(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: wait_ns,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                }
            }
        } else if let Some(node) = node_state_mut(rt) {
            let el = node.event_loop_mut();
            if let Some(prev) = el.armed_timer_ud.take() {
                el.armed_timer_due_ms = None;
                sqes.push(GuestSqe {
                    opcode: OP_CANCEL,
                    arg: prev,
                    user_data: 0,
                    ..GuestSqe::default()
                });
            }
        }
        // Flush synchronous fire-and-forget `OP_CANCEL` SQEs non-blockingly so
        // their immediate `user_data == 0` CQE never short-circuits `min_complete=1`.
        if sqes
            .iter()
            .any(|s| s.opcode == OP_CANCEL && s.user_data == 0)
        {
            let mut cancels = Vec::new();
            let mut remaining = Vec::with_capacity(sqes.len());
            for s in sqes {
                if s.opcode == OP_CANCEL && s.user_data == 0 {
                    cancels.push(s);
                } else {
                    remaining.push(s);
                }
            }
            sqes = remaining;
            let cn = host_ring_enter(&cancels, &mut cqes, 0);
            if cn > 0 {
                let ccount = (cn as usize).min(cqes.len());
                let keep: Vec<GuestCqe> = cqes[..ccount]
                    .iter()
                    .copied()
                    .filter(|c| c.user_data != 0)
                    .collect();
                if !keep.is_empty() {
                    host_stash_cqes(&keep);
                    if let Some(node) = node_state_mut(rt) {
                        node.event_loop_mut().queued_sqes = sqes;
                    }
                    continue;
                }
            }
        }
        let cur_armed_ud = node_state(rt).and_then(|n| n.event_loop().armed_timer_ud);
        let n = host_ring_enter(&sqes, &mut cqes, 1);
        if n < 0 {
            if !sqes.is_empty() {
                let synth: Vec<GuestCqe> = sqes
                    .iter()
                    .filter(|s| s.user_data != 0 && cur_armed_ud != Some(s.user_data))
                    .map(|s| GuestCqe {
                        user_data: s.user_data,
                        status: n,
                        aux: 0,
                    })
                    .collect();
                if !synth.is_empty() {
                    host_stash_cqes(&synth);
                }
            }
            break;
        }
        let count = (n as usize).min(cqes.len());
        for (i, &cqe) in cqes[..count].iter().enumerate() {
            if cur_armed_ud == Some(cqe.user_data) {
                if let Some(node) = node_state_mut(rt) {
                    let el = node.event_loop_mut();
                    if el.armed_timer_ud == cur_armed_ud {
                        el.armed_timer_ud = None;
                        el.armed_timer_due_ms = None;
                    }
                }
                continue;
            }
            if cqe.user_data == 0 {
                continue;
            }
            let res = dispatch_async_cqe(rt, cqe);
            let step = capture_callback_result(rt, res).and_then(|()| drain_turn_queues(rt));
            if step.is_err() || rt.is_exiting() {
                if i + 1 < count {
                    host_unstash_cqes_front(&cqes[i + 1..count]);
                }
                if let Some(node) = node_state_mut(rt) {
                    let el = node.event_loop_mut();
                    if let Some(ud) = el.armed_timer_ud.take() {
                        el.armed_timer_due_ms = None;
                        let _ = host_ring_submit_one(GuestSqe {
                            opcode: OP_CANCEL,
                            arg: ud,
                            ..GuestSqe::default()
                        });
                    }
                }
                step?;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn capture_callback_result(rt: &mut Runtime, res: JsResult<()>) -> JsResult<()> {
    if res.is_err() {
        if rt.is_exiting() {
            return Ok(());
        }
        let err = rt.take_exception();
        if let Some(node) = node_state_mut(rt) {
            let el = node.event_loop_mut();
            if el.uncaught_error.is_none() {
                el.uncaught_error = Some(err);
            }
        }
    }
    Ok(())
}

fn find_earliest_due_timer(timers: &[TimerEntry], now: i64) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, t) in timers.iter().enumerate() {
        if t.due_ms <= now {
            match best {
                None => best = Some(i),
                Some(b) => {
                    let bt = &timers[b];
                    if t.due_ms < bt.due_ms || (t.due_ms == bt.due_ms && t.id < bt.id) {
                        best = Some(i);
                    }
                }
            }
        }
    }
    best
}

fn invoke_timer_entry(rt: &mut Runtime, entry: &TimerEntry) -> JsResult<()> {
    let saved_sp = rt.shadow.sp();
    let saved_exc = rt.pending_exception;
    let mut root_ok = rt.try_root_push(saved_exc).is_some()
        && rt.try_root_push(entry.callback).is_some()
        && rt.try_root_push(entry.async_ctx.context).is_some();
    if root_ok {
        for &a in &entry.args {
            if rt.try_root_push(a).is_none() {
                root_ok = false;
                break;
            }
        }
    }
    let mut cb_res: JsResult<()> = Ok(());
    if root_ok {
        let prev_ctx = rt.enter_async_context(entry.async_ctx);
        rt.pending_exception = JsValue::UNDEFINED;
        if rt.is_callable(entry.callback) {
            let global_this = JsValue::from_object(rt.global_obj);
            if rt
                .call_value(entry.callback, global_this, &entry.args)
                .is_err()
            {
                cb_res = Err(JsThrow);
            }
        } else if let Some(eval_fn) = rt.eval_compiler {
            match rt.to_string_rust(entry.callback) {
                Ok(src) => {
                    if eval_fn(rt, &src, false).is_err() {
                        cb_res = Err(JsThrow);
                    }
                }
                Err(JsThrow) => cb_res = Err(JsThrow),
            }
        }
        rt.restore_async_context(prev_ctx);
    }
    rt.shadow.pop_to(saved_sp);
    if cb_res.is_err() {
        return Err(JsThrow);
    }
    rt.pending_exception = saved_exc;
    Ok(())
}

fn dispatch_async_cqe(rt: &mut Runtime, cqe: GuestCqe) -> JsResult<()> {
    let is_more = cqe.status == RING_MORE;
    let op_opt = node_state_mut(rt).and_then(|n| {
        let el = n.event_loop_mut();
        if let Some((op, _)) = el.async_ops.get(&cqe.user_data)
            && op.multishot
            && is_more
        {
            // Temporarily remove while invoking callback, then re-insert!
            return el.async_ops.remove(&cqe.user_data);
        }
        el.async_ops.remove(&cqe.user_data)
    });
    let Some((mut op, async_ctx)) = op_opt else {
        return Ok(());
    };
    let keep = op.multishot && is_more;
    let cb = op.on_complete;
    // Root all JS references owned by `op` across allocations inside `cb` so
    // GC triggered by `cb` cannot sweep `js_cb`/`js_aux`/`js_extra` or
    // `async_ctx.context` before invocation or multishot re-insertion.
    let res = {
        let mut rt = rt.shadow_scope();
        rt.root(op.js_cb)?;
        rt.root(op.js_aux)?;
        rt.root(op.js_extra)?;
        rt.root(async_ctx.context)?;
        let prev_ctx = rt.enter_async_context(async_ctx);
        let r = cb(&mut rt, cqe.user_data, cqe, &mut op);
        rt.restore_async_context(prev_ctx);
        r
    };
    if keep && let Some(node) = node_state_mut(rt) {
        node.event_loop_mut()
            .async_ops
            .insert(cqe.user_data, (op, async_ctx));
    }
    res
}

/// Flushes all queued async SQEs non-blockingly (`min_complete = 0`), stashing
/// any ready completions (or synthetic error CQEs on negative `ring_enter` return).
pub fn flush_queued_sqes_nonblocking(rt: &mut Runtime) {
    let sqes = match node_state_mut(rt) {
        Some(node) if !node.event_loop().queued_sqes.is_empty() => {
            std::mem::take(&mut node.event_loop_mut().queued_sqes)
        }
        _ => return,
    };
    let mut cqes = [GuestCqe::default(); 64];
    let n = host_ring_enter(&sqes, &mut cqes, 0);
    if n < 0 {
        let synth: Vec<GuestCqe> = sqes
            .iter()
            .filter(|s| s.user_data != 0)
            .map(|s| GuestCqe {
                user_data: s.user_data,
                status: n,
                aux: 0,
            })
            .collect();
        if !synth.is_empty() {
            host_stash_cqes(&synth);
        }
        return;
    }
    if n > 0 {
        host_stash_cqes(&cqes[..(n as usize).min(cqes.len())]);
    }
}

/// Queues an async `sho.ring_enter` SQE and registers `op` in `EventLoopState`.
/// Flushes early once 128 SQEs are buffered so batches stay comfortably below
/// `MAX_BATCH_SQES` (256).
pub fn submit_async_op(rt: &mut Runtime, mut sqe: GuestSqe, mut op: PendingAsyncOp) -> u64 {
    let async_ctx = rt.capture_async_context();
    let Some(node) = node_state_mut(rt) else {
        return 0;
    };
    let el = node.event_loop_mut();
    let ud = el.alloc_async_ud();
    sqe.user_data = ud;
    op.user_data = ud;
    el.async_ops.insert(ud, (op, async_ctx));
    el.queued_sqes.push(sqe);
    if el.queued_sqes.len() >= 128 {
        flush_queued_sqes_nonblocking(rt);
    }
    ud
}

/// Queues a fire-and-forget SQE (`user_data = 0`, e.g., `OP_IO_CLOSE` or
/// `OP_CANCEL`).
pub fn queue_fire_and_forget_sqe(rt: &mut Runtime, mut sqe: GuestSqe) {
    let Some(node) = node_state_mut(rt) else {
        return;
    };
    let el = node.event_loop_mut();
    sqe.user_data = 0;
    el.queued_sqes.push(sqe);
    if el.queued_sqes.len() >= 128 {
        flush_queued_sqes_nonblocking(rt);
    }
}

/// Arms an async `OP_IPC_RECV` on `ipc_handle` with a configurable initial buffer size.
pub fn arm_ipc_recv_with_size(
    rt: &mut Runtime,
    ipc_handle: u32,
    refed: bool,
    buf_size: usize,
    on_complete: AsyncIoCallback,
) -> u64 {
    let cap = buf_size.clamp(4096, 16 * 1024 * 1024);
    let mut buf = vec![0u8; cap];
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let op = PendingAsyncOp {
        user_data: 0,
        refed,
        multishot: false,
        buf,
        aux_buf: Box::new([]),
        desc: Box::new([]),
        js_cb: JsValue::UNDEFINED,
        js_aux: JsValue::UNDEFINED,
        js_extra: JsValue::UNDEFINED,
        tag: u64::from(ipc_handle),
        on_complete,
    };
    submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_IPC_RECV,
            handle: ipc_handle,
            ptr,
            len,
            ..GuestSqe::default()
        },
        op,
    )
}

/// Arms an async `OP_IPC_RECV` on `ipc_handle` with the default 64 KiB buffer.
pub fn arm_ipc_recv(
    rt: &mut Runtime,
    ipc_handle: u32,
    refed: bool,
    on_complete: AsyncIoCallback,
) -> u64 {
    arm_ipc_recv_with_size(rt, ipc_handle, refed, 64 * 1024, on_complete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::RING_ECLOSED;
    use crate::node::state::{NodeBootConfig, NodeState};

    fn noop_callback(
        _rt: &mut Runtime,
        _ud: u64,
        _cqe: GuestCqe,
        _op: &mut PendingAsyncOp,
    ) -> JsResult<()> {
        Ok(())
    }

    #[test]
    fn submit_async_op_stashes_synthetic_error_cqe_on_negative_ring_enter() {
        // Drain any leftover stashed CQEs from prior tests on this thread.
        let mut drained = Vec::new();
        host_drain_stashed_cqes(&mut drained);

        let mut rt = Runtime::new();
        rt.set_host_state(Box::new(NodeState::from_boot(NodeBootConfig::default())));

        let op = PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: Vec::new(),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: JsValue::UNDEFINED,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: 0,
            on_complete: noop_callback,
        };

        // On non-wasm32 host tests, `host_ring_enter` returns `RING_ECLOSED` (< 0).
        let ud = submit_async_op(&mut rt, GuestSqe::default(), op);
        assert_ne!(ud, 0, "submit_async_op must return the allocated user_data");
        flush_queued_sqes_nonblocking(&mut rt);
        assert!(
            node_state(&rt)
                .expect("node state present")
                .event_loop()
                .async_ops
                .contains_key(&ud),
            "pending op must remain registered so the synthetic error CQE can dispatch it"
        );

        let mut stashed = Vec::new();
        host_drain_stashed_cqes(&mut stashed);
        assert_eq!(stashed.len(), 1);
        assert_eq!(stashed[0].user_data, ud);
        assert_eq!(stashed[0].status, RING_ECLOSED);
        assert_eq!(stashed[0].aux, 0);
    }
}
