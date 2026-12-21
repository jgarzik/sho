//! Cooperative Component Model Async task scheduler, `sho.ring_enter`
//! multiplexer, stackful sub-fiber runner, and component plan entrypoint
//! (`wasm32` only).

use crate::async_abi::{
    AsyncTask, CALLBACK_EXIT, CALLBACK_POLL, CALLBACK_WAIT, CALLBACK_YIELD, EVENT_NONE,
    EVENT_TASK_CANCELLED, SUBTASK_RETURN_CANCELLED, SUBTASK_RETURNED, SUBTASK_START_CANCELLED,
    SUBTASK_STARTED, TaskExecMode, TaskWaitState, YIELD_TAG_SYNC_SUBTASK_CANCEL,
    YIELD_TAG_SYNC_SUBTASK_WAIT, YIELD_TAG_WAIT_SET, YIELD_TAG_YIELD, execute_deferred_lower,
    unpack_callback_code,
};
use crate::canon::{CanonVal, LowerCtx, lower_lifted_call_params, lower_lowered_call_result};
use crate::component::ResolvedRunEntry;
use crate::host::{
    CoreVal, FiberStep, fiber_drop, fiber_resume, fiber_spawn, guest_mem_write, module_call,
};
use crate::preview1::PreopenSpec;
use crate::rt_ctx::{component_status, with_component, with_component_mut};
use crate::trampoline::instantiate_component_plan;

/// Dedicated WASM linear-memory shadow stack size per cooperative sub-fiber
/// (matches `shoken`'s 256 KiB native sub-fiber stack budget).
const SUB_FIBER_SHADOW_STACK_BYTES: usize = 256 * 1024;
/// 64-byte guard canary written at the bottom (`[0..64]`) of every
/// sub-fiber's shadow stack and verified on every yield/resume/finish.
const SHADOW_STACK_CANARY: [u8; 64] = [0xA5; 64];

/// Flushes all deferred Canonical ABI lowers queued while `ACTIVE` was borrowed.
pub fn flush_deferred_lowers() -> Result<(), String> {
    loop {
        let next = with_component_mut(|rt| rt.async_state.deferred_lowers.pop_front())
            .ok()
            .flatten();
        let Some(item) = next else {
            return Ok(());
        };
        execute_deferred_lower(&item)?;
    }
}

enum NextTaskStep {
    None,
    CallbackStart {
        task_id: u32,
        slot: u32,
        lower_ctx: LowerCtx,
        sig: crate::canon::ResolvedFuncType,
        args: Vec<CanonVal>,
    },
    CallbackInvoke {
        task_id: u32,
        callback_slot: u32,
        event_code: u32,
        p1: u32,
        p2: u32,
    },
    StackfulStart {
        task_id: u32,
        slot: u32,
        lower_ctx: LowerCtx,
        sig: crate::canon::ResolvedFuncType,
        args: Vec<CanonVal>,
    },
    StackfulResume {
        task_id: u32,
        fiber_id: u32,
        payload: [u32; 4],
    },
}

fn pick_next_task_step() -> Result<NextTaskStep, String> {
    with_component_mut(|rt| {
        let st = &mut rt.async_state;
        // Drain FIFO runnable queue first, then fall back to any remaining
        // non-exited tasks so ready waitable sets or backpressure wakeups
        // are never missed while still rotating fairly across tasks.
        let mut candidates = std::collections::VecDeque::new();
        while let Some(tid) = st.task_queue.pop_front() {
            if !candidates.contains(&tid) {
                candidates.push_back(tid);
            }
        }
        for &tid in st.tasks.keys() {
            if !candidates.contains(&tid) {
                candidates.push_back(tid);
            }
        }

        let mut deferred = Vec::new();
        while let Some(tid) = candidates.pop_front() {
            if st.active_task_stack.contains(&tid) {
                continue;
            }
            let Some(task) = st.tasks.get(&tid) else {
                continue;
            };
            if task.is_exited() {
                continue;
            }
            let scope_idx = task.target.scope_idx;
            let bp = st.scope_backpressure.get(&scope_idx).copied().unwrap_or(0);
            match (task.mode, task.wait_state) {
                (TaskExecMode::Callback { started: false, .. }, _) => {
                    if bp > 0 {
                        if let Some(t) = st.tasks.get_mut(&tid) {
                            t.wait_state = TaskWaitState::WaitingBackpressure;
                        }
                        continue;
                    }
                    let t = st.tasks.get_mut(&tid).unwrap();
                    let args = t.pending_args.take().unwrap_or_default();
                    let slot = t.target.core_func_slot;
                    let lower_ctx = LowerCtx {
                        mem_id: t.target.mem_id,
                        realloc_slot: t.target.realloc_slot,
                        encoding: t.target.encoding,
                    };
                    let sig = t.target.sig.clone();
                    let parent_sub = t.parent_subtask;
                    let need_notify = t.begin_start();
                    if let TaskExecMode::Callback { started, .. } = &mut t.mode {
                        *started = true;
                    }
                    t.wait_state = TaskWaitState::Runnable;
                    if need_notify && let Some(sub_h) = parent_sub {
                        st.transition_subtask(sub_h, SUBTASK_STARTED);
                    }
                    for r in candidates {
                        st.enqueue_task(r);
                    }
                    for d in deferred {
                        st.enqueue_task(d);
                    }
                    st.active_task_stack.push(tid);
                    return Ok(NextTaskStep::CallbackStart {
                        task_id: tid,
                        slot,
                        lower_ctx,
                        sig,
                        args,
                    });
                }
                (
                    TaskExecMode::Callback {
                        started: true,
                        callback_slot,
                    },
                    ws,
                ) => {
                    let ev_opt = if task.has_pending_cancel() {
                        Some((EVENT_TASK_CANCELLED, 0u32, 0u32))
                    } else {
                        match ws {
                            TaskWaitState::Yielded | TaskWaitState::Runnable => {
                                Some((EVENT_NONE, 0, 0))
                            }
                            TaskWaitState::WaitingSet(wsh) => st
                                .pop_waitable_set_event(wsh)?
                                .map(|e| (e.code, e.handle, e.payload)),
                            TaskWaitState::PollingSet(wsh) => {
                                let ev = st.pop_waitable_set_event(wsh)?;
                                Some(match ev {
                                    Some(e) => (e.code, e.handle, e.payload),
                                    None => (EVENT_NONE, 0, 0),
                                })
                            }
                            _ => None,
                        }
                    };
                    if let Some((event_code, p1, p2)) = ev_opt {
                        if let Some(t) = st.tasks.get_mut(&tid) {
                            if event_code == EVENT_TASK_CANCELLED {
                                t.consume_cancel_request();
                            }
                            t.wait_state = TaskWaitState::Runnable;
                        }
                        for r in candidates {
                            st.enqueue_task(r);
                        }
                        for d in deferred {
                            st.enqueue_task(d);
                        }
                        st.active_task_stack.push(tid);
                        return Ok(NextTaskStep::CallbackInvoke {
                            task_id: tid,
                            callback_slot,
                            event_code,
                            p1,
                            p2,
                        });
                    }
                }
                (TaskExecMode::Stackful { fiber_id: None }, _) => {
                    if bp > 0 {
                        if let Some(t) = st.tasks.get_mut(&tid) {
                            t.wait_state = TaskWaitState::WaitingBackpressure;
                        }
                        continue;
                    }
                    let t = st.tasks.get_mut(&tid).unwrap();
                    let args = t.pending_args.take().unwrap_or_default();
                    let slot = t.target.core_func_slot;
                    let lower_ctx = LowerCtx {
                        mem_id: t.target.mem_id,
                        realloc_slot: t.target.realloc_slot,
                        encoding: t.target.encoding,
                    };
                    let sig = t.target.sig.clone();
                    let parent_sub = t.parent_subtask;
                    let need_notify = t.begin_start();
                    t.wait_state = TaskWaitState::Runnable;
                    if need_notify && let Some(sub_h) = parent_sub {
                        st.transition_subtask(sub_h, SUBTASK_STARTED);
                    }
                    for r in candidates {
                        st.enqueue_task(r);
                    }
                    for d in deferred {
                        st.enqueue_task(d);
                    }
                    st.active_task_stack.push(tid);
                    return Ok(NextTaskStep::StackfulStart {
                        task_id: tid,
                        slot,
                        lower_ctx,
                        sig,
                        args,
                    });
                }
                (
                    TaskExecMode::Stackful {
                        fiber_id: Some(fid),
                    },
                    ws,
                ) => {
                    let resume_opt = if task.has_pending_cancel()
                        && matches!(ws, TaskWaitState::WaitingSet(_) | TaskWaitState::Yielded)
                    {
                        Some([EVENT_TASK_CANCELLED, 0, 0, 0])
                    } else {
                        match ws {
                            TaskWaitState::Yielded | TaskWaitState::Runnable => Some([0, 0, 0, 0]),
                            TaskWaitState::WaitingSet(wsh) => st
                                .pop_waitable_set_event(wsh)?
                                .map(|e| [e.code, e.handle, e.payload, 0]),
                            TaskWaitState::SyncWait { tag, handle } => {
                                if tag == YIELD_TAG_SYNC_SUBTASK_WAIT
                                    || tag == YIELD_TAG_SYNC_SUBTASK_CANCEL
                                {
                                    let done_st = st.subtasks.get(&handle).and_then(|s| {
                                        matches!(
                                            s.state,
                                            SUBTASK_RETURNED
                                                | SUBTASK_START_CANCELLED
                                                | SUBTASK_RETURN_CANCELLED
                                        )
                                        .then_some(s.state)
                                    });
                                    done_st.map(|s| {
                                        let _ = st.take_stashed_event(handle);
                                        if tag == YIELD_TAG_SYNC_SUBTASK_WAIT {
                                            let _ = st.subtask_drop(handle);
                                        }
                                        [s, 0, 0, 0]
                                    })
                                } else {
                                    st.take_stashed_event(handle).map(|p| [p, 0, 0, 0])
                                }
                            }
                            _ => None,
                        }
                    };
                    if let Some(payload) = resume_opt {
                        if let Some(t) = st.tasks.get_mut(&tid) {
                            if payload[0] == EVENT_TASK_CANCELLED {
                                t.consume_cancel_request();
                            }
                            t.wait_state = TaskWaitState::Runnable;
                        }
                        for r in candidates {
                            st.enqueue_task(r);
                        }
                        for d in deferred {
                            st.enqueue_task(d);
                        }
                        st.active_task_stack.push(tid);
                        return Ok(NextTaskStep::StackfulResume {
                            task_id: tid,
                            fiber_id: fid,
                            payload,
                        });
                    }
                    deferred.push(tid);
                }
            }
        }
        Ok(NextTaskStep::None)
    })?
}

fn verify_shadow_stack_canary(task: &AsyncTask) -> Result<(), String> {
    if !task.shadow_stack.is_empty()
        && (task.shadow_stack.len() < SHADOW_STACK_CANARY.len()
            || task.shadow_stack[..SHADOW_STACK_CANARY.len()] != SHADOW_STACK_CANARY)
    {
        return Err("sub-fiber WASM shadow stack overflow detected".to_owned());
    }
    Ok(())
}

fn apply_callback_return(task_id: u32, raw_code: u32) -> Result<(), String> {
    let (code, ws) = unpack_callback_code(raw_code);
    with_component_mut(|rt| {
        let st = &mut rt.async_state;
        let Some(task) = st.tasks.get_mut(&task_id) else {
            return Ok(());
        };
        match code {
            CALLBACK_EXIT => {
                let (returned, borrows) = task.mark_exited();
                st.reap_if_detached(task_id);
                if !borrows.is_empty() {
                    rt.release_borrows(&borrows);
                }
                if !returned {
                    return Err(
                        "async callback task returned EXIT without calling task.return or task.cancel"
                            .to_owned(),
                    );
                }
            }
            CALLBACK_YIELD => {
                task.wait_state = TaskWaitState::Yielded;
                st.enqueue_task(task_id);
            }
            CALLBACK_WAIT => {
                if !st.waitable_sets.contains_key(&ws) {
                    return Err(format!("callback WAIT on invalid waitable-set {ws}"));
                }
                task.wait_state = TaskWaitState::WaitingSet(ws);
                if st.waitable_sets[&ws].ready.front().is_some() {
                    st.enqueue_task(task_id);
                }
            }
            CALLBACK_POLL => {
                if !st.waitable_sets.contains_key(&ws) {
                    return Err(format!("callback POLL on invalid waitable-set {ws}"));
                }
                task.wait_state = TaskWaitState::PollingSet(ws);
                st.enqueue_task(task_id);
            }
            other => {
                return Err(format!("invalid async callback return code {other}"));
            }
        }
        Ok(())
    })?
}

fn apply_stackful_step(task_id: u32, fiber_id: u32, step: FiberStep) -> Result<(), String> {
    match step {
        FiberStep::Yielded(words) => with_component_mut(|rt| {
            let st = &mut rt.async_state;
            if let Some(t) = st.tasks.get(&task_id) {
                verify_shadow_stack_canary(t)?;
            }
            let tag = words[0];
            let handle = words[1];
            match tag {
                YIELD_TAG_YIELD => {
                    if let Some(t) = st.tasks.get_mut(&task_id) {
                        t.wait_state = TaskWaitState::Yielded;
                    }
                    st.enqueue_task(task_id);
                }
                YIELD_TAG_WAIT_SET => {
                    if !st.waitable_sets.contains_key(&handle) {
                        return Err(format!("stackful wait on invalid waitable-set {handle}"));
                    }
                    if let Some(t) = st.tasks.get_mut(&task_id) {
                        t.wait_state = TaskWaitState::WaitingSet(handle);
                    }
                    if st.waitable_sets[&handle].ready.front().is_some() {
                        st.enqueue_task(task_id);
                    }
                }
                sync_tag => {
                    if let Some(t) = st.tasks.get_mut(&task_id) {
                        t.wait_state = TaskWaitState::SyncWait {
                            tag: sync_tag,
                            handle,
                        };
                    }
                    let already_done = if sync_tag == YIELD_TAG_SYNC_SUBTASK_WAIT
                        || sync_tag == YIELD_TAG_SYNC_SUBTASK_CANCEL
                    {
                        st.subtasks.get(&handle).is_some_and(|s| {
                            matches!(
                                s.state,
                                SUBTASK_RETURNED
                                    | SUBTASK_START_CANCELLED
                                    | SUBTASK_RETURN_CANCELLED
                            )
                        })
                    } else {
                        false
                    };
                    if already_done {
                        st.enqueue_task(task_id);
                    }
                }
            }
            Ok(())
        })?,
        FiberStep::Finished(_) => {
            fiber_drop(fiber_id);
            with_component_mut(|rt| {
                let mut borrows = Vec::new();
                let mut returned = true;
                if let Some(task) = rt.async_state.tasks.get_mut(&task_id) {
                    verify_shadow_stack_canary(task)?;
                    task.mode = TaskExecMode::Stackful { fiber_id: None };
                    task.shadow_stack = Vec::new();
                    (returned, borrows) = task.mark_exited();
                }
                rt.async_state.reap_if_detached(task_id);
                if !borrows.is_empty() {
                    rt.release_borrows(&borrows);
                }
                if !returned {
                    return Err(
                        "stackful async task exited without calling task.return or task.cancel"
                            .to_owned(),
                    );
                }
                Ok(())
            })?
        }
    }
}

fn pop_active_task() {
    let _ = with_component_mut(|rt| {
        let _ = rt.async_state.active_task_stack.pop();
    });
}

fn clear_stackful_fiber(task_id: u32, fiber_id: u32) {
    let _ = with_component_mut(|rt| {
        if let Some(t) = rt.async_state.tasks.get_mut(&task_id) {
            t.mode = TaskExecMode::Stackful { fiber_id: None };
            t.shadow_stack = Vec::new();
        }
    });
    fiber_drop(fiber_id);
}

/// Steps one runnable async task (callback or stackful sub-fiber), returning
/// `Ok(true)` if a task ran or `Ok(false)` if none are currently runnable.
pub fn step_one_async_task() -> Result<bool, String> {
    flush_deferred_lowers()?;
    let step = pick_next_task_step()?;
    match step {
        NextTaskStep::None => Ok(false),
        NextTaskStep::CallbackStart {
            task_id,
            slot,
            lower_ctx,
            sig,
            args,
        } => {
            let core_args = lower_lifted_call_params(lower_ctx, &sig, &args);
            let res = core_args.and_then(|ca| {
                module_call(slot, &ca).map_err(|cqe| {
                    format!(
                        "async task entry trapped (status={}, aux={})",
                        cqe.status, cqe.aux
                    )
                })
            });
            pop_active_task();
            flush_deferred_lowers()?;
            let vals = res?;
            let raw = vals.first().map_or(0u32, |v| v.as_i32() as u32);
            apply_callback_return(task_id, raw)?;
            Ok(true)
        }
        NextTaskStep::CallbackInvoke {
            task_id,
            callback_slot,
            event_code,
            p1,
            p2,
        } => {
            let res = module_call(
                callback_slot,
                &[
                    CoreVal::I32(event_code as i32),
                    CoreVal::I32(p1 as i32),
                    CoreVal::I32(p2 as i32),
                ],
            )
            .map_err(|cqe| {
                format!(
                    "async callback trapped (status={}, aux={})",
                    cqe.status, cqe.aux
                )
            });
            pop_active_task();
            flush_deferred_lowers()?;
            let vals = res?;
            let raw = vals.first().map_or(0u32, |v| v.as_i32() as u32);
            apply_callback_return(task_id, raw)?;
            Ok(true)
        }
        NextTaskStep::StackfulStart {
            task_id,
            slot,
            lower_ctx,
            sig,
            args,
        } => {
            let core_args = match lower_lifted_call_params(lower_ctx, &sig, &args) {
                Ok(ca) => ca,
                Err(e) => {
                    pop_active_task();
                    return Err(e);
                }
            };
            // Allocate a dedicated 256 KiB WASM shadow stack with a 64-byte
            // guard canary at the bottom so concurrent sub-fibers never
            // overlap on global 0 (`__stack_pointer`) and stack overflow is
            // caught deterministically.
            let shadow_sp_top = with_component_mut(|rt| {
                if let Some(t) = rt.async_state.tasks.get_mut(&task_id) {
                    let mut stack = vec![0u8; SUB_FIBER_SHADOW_STACK_BYTES];
                    stack[..SHADOW_STACK_CANARY.len()].copy_from_slice(&SHADOW_STACK_CANARY);
                    let top = (stack.as_ptr() as usize + stack.len()) & !15;
                    t.shadow_stack = stack;
                    top as u32
                } else {
                    0
                }
            })
            .unwrap_or(0);
            let fid = match fiber_spawn(slot, &core_args, shadow_sp_top) {
                Ok(id) => id,
                Err(cqe) => {
                    pop_active_task();
                    return Err(format!("sub-fiber spawn failed ({})", cqe.status));
                }
            };
            let _ = with_component_mut(|rt| {
                if let Some(t) = rt.async_state.tasks.get_mut(&task_id) {
                    t.mode = TaskExecMode::Stackful {
                        fiber_id: Some(fid),
                    };
                }
            });
            let res = fiber_resume(fid, [0; 4], 0).map_err(|cqe| {
                format!(
                    "stackful async task trapped (status={}, aux={})",
                    cqe.status, cqe.aux
                )
            });
            pop_active_task();
            flush_deferred_lowers()?;
            let fstep = match res {
                Ok(s) => s,
                Err(e) => {
                    clear_stackful_fiber(task_id, fid);
                    return Err(e);
                }
            };
            apply_stackful_step(task_id, fid, fstep)?;
            Ok(true)
        }
        NextTaskStep::StackfulResume {
            task_id,
            fiber_id,
            payload,
        } => {
            let res = fiber_resume(fiber_id, payload, 0).map_err(|cqe| {
                format!(
                    "stackful async task trapped (status={}, aux={})",
                    cqe.status, cqe.aux
                )
            });
            pop_active_task();
            flush_deferred_lowers()?;
            let fstep = match res {
                Ok(s) => s,
                Err(e) => {
                    clear_stackful_fiber(task_id, fiber_id);
                    return Err(e);
                }
            };
            apply_stackful_step(task_id, fiber_id, fstep)?;
            Ok(true)
        }
    }
}

/// Polls pending kernel `sho.ring_enter` operations and flushes deferred lowers.
pub fn poll_async_ring(block: bool) -> Result<bool, String> {
    let progressed = with_component_mut(|rt| rt.async_state.poll_ring(block, &mut rt.resources))??;
    flush_deferred_lowers()?;
    Ok(progressed)
}

pub fn drive_poll_once(ws_h: u32, mem_id: u32, retptr: u32) -> Result<Vec<CoreVal>, String> {
    let _ = step_one_async_task()?;
    let _ = poll_async_ring(false)?;
    let ev = with_component_mut(|rt| rt.async_state.pop_waitable_set_event(ws_h))??;
    let (code, p1, p2) = match ev {
        Some(e) => (e.code, e.handle, e.payload),
        None => (EVENT_NONE, 0, 0),
    };
    let mut pair = [0u8; 8];
    pair[0..4].copy_from_slice(&p1.to_le_bytes());
    pair[4..8].copy_from_slice(&p2.to_le_bytes());
    if !guest_mem_write(mem_id, retptr, &pair) {
        return Err("guest memory write fault in waitable-set.poll".to_owned());
    }
    Ok(vec![CoreVal::I32(code as i32)])
}

pub fn drive_until_waitable_set(
    ws_h: u32,
    mem_id: u32,
    retptr: u32,
) -> Result<Vec<CoreVal>, String> {
    loop {
        let ev = with_component_mut(|rt| rt.async_state.pop_waitable_set_event(ws_h))??;
        if let Some(e) = ev {
            let mut pair = [0u8; 8];
            pair[0..4].copy_from_slice(&e.handle.to_le_bytes());
            pair[4..8].copy_from_slice(&e.payload.to_le_bytes());
            if !guest_mem_write(mem_id, retptr, &pair) {
                return Err("guest memory write fault in waitable-set.wait".to_owned());
            }
            return Ok(vec![CoreVal::I32(e.code as i32)]);
        }
        if step_one_async_task()? {
            continue;
        }
        if poll_async_ring(true)? {
            continue;
        }
        return Err(format!(
            "async deadlock: waitable-set {ws_h} has no runnable tasks or pending host I/O"
        ));
    }
}

pub fn drive_until_sync_wait(
    tag: u32,
    handle: u32,
    caller_lower: Option<LowerCtx>,
    result_ty: Option<crate::canon::ResolvedType>,
    caller_retptr: Option<u32>,
) -> Result<Vec<CoreVal>, String> {
    loop {
        if tag == YIELD_TAG_SYNC_SUBTASK_WAIT || tag == YIELD_TAG_SYNC_SUBTASK_CANCEL {
            let done = with_component_mut(|rt| {
                let st = &mut rt.async_state;
                let sub_state = st.subtasks.get(&handle).map(|s| (s.state, s.child_task_id));
                match sub_state {
                    Some((
                        s @ (SUBTASK_RETURNED | SUBTASK_START_CANCELLED | SUBTASK_RETURN_CANCELLED),
                        child_tid,
                    )) => {
                        let val = child_tid
                            .and_then(|tid| st.tasks.get(&tid))
                            .and_then(|t| t.return_val.clone())
                            .or_else(|| {
                                st.subtasks
                                    .get_mut(&handle)
                                    .and_then(|sub| sub.host_result.take())
                            });
                        if tag == YIELD_TAG_SYNC_SUBTASK_WAIT {
                            let _ = st.subtask_drop(handle);
                        }
                        Ok(Some((s, val)))
                    }
                    Some(_) => Ok(None),
                    None => Err(format!("invalid subtask handle {handle}")),
                }
            })??;
            if let Some((state, val)) = done {
                if let Some(cl) = caller_lower {
                    return lower_lowered_call_result(
                        cl,
                        result_ty.as_ref(),
                        val.as_ref(),
                        caller_retptr,
                    );
                }
                return Ok(vec![CoreVal::I32(state as i32)]);
            }
        } else {
            let ready = with_component_mut(|rt| rt.async_state.take_stashed_event(handle))
                .ok()
                .flatten();
            if let Some(code) = ready {
                return Ok(vec![CoreVal::I32(code as i32)]);
            }
        }

        if step_one_async_task()? {
            continue;
        }
        if poll_async_ring(true)? {
            continue;
        }
        return Err(
            "async deadlock: synchronous wait has no runnable tasks or pending I/O".to_owned(),
        );
    }
}

/// Runs a Component Model `SHCP` plan (`wasi:cli/run` or custom export).
pub fn run_component_plan(
    export_name: &str,
    preopens: Vec<PreopenSpec>,
    svc_handle: u32,
    plan_bytes: &[u8],
) -> Result<i32, String> {
    let (_rt_guard, early_exit) = instantiate_component_plan(preopens, svc_handle, plan_bytes)?;
    if let Some(code) = early_exit {
        return Ok(code);
    }

    let entry = with_component(|rt| rt.resolve_run_entry(export_name))??;
    match entry {
        ResolvedRunEntry::Sync {
            slot: run_slot,
            post_return_slot,
            returns_result,
        } => {
            let call_res = module_call(run_slot, &[]);
            if let Some(pr_slot) = post_return_slot
                && let Ok(ref vals) = call_res
            {
                let _ = module_call(pr_slot, vals);
            }
            let (exit_code, trap_err) = component_status();
            if let Some(code) = exit_code {
                return Ok(code);
            }
            if let Some(err) = trap_err {
                return Err(err);
            }
            match call_res {
                Ok(vals) => {
                    let code = if returns_result {
                        match vals.first() {
                            Some(CoreVal::I32(0)) | None => 0,
                            Some(CoreVal::I32(_)) => 1,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    Ok(code)
                }
                Err(cqe) => Err(format!(
                    "component execution trapped (ring status {}, aux {})",
                    cqe.status, cqe.aux
                )),
            }
        }
        ResolvedRunEntry::Async {
            target,
            returns_result,
        } => {
            let root_tid = with_component_mut(|rt| {
                rt.async_state
                    .spawn_async_task(target, Vec::new(), None, false)
                    .map(|(tid, _, _)| tid)
            })??;

            let run_err = loop {
                let (done, exit_now) = with_component(|rt| {
                    let exited = rt
                        .async_state
                        .tasks
                        .get(&root_tid)
                        .is_none_or(AsyncTask::is_exited);
                    (exited, rt.exit_code)
                })
                .unwrap_or((true, None));
                if done || exit_now.is_some() {
                    break Ok(());
                }
                match step_one_async_task() {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(e) => break Err(e),
                }
                match poll_async_ring(true) {
                    Ok(true) => continue,
                    Ok(false) => {
                        break Err(
                            "async deadlock: root task blocked with no pending host I/O".to_owned()
                        );
                    }
                    Err(e) => break Err(e),
                }
            };

            let (exit_code, trap_err) = component_status();
            let ret_val = with_component(|rt| {
                rt.async_state
                    .tasks
                    .get(&root_tid)
                    .and_then(|t| t.return_val.clone())
            })
            .ok()
            .flatten();

            if let Some(code) = exit_code {
                return Ok(code);
            }
            if let Some(err) = trap_err {
                return Err(err);
            }
            run_err?;
            let code = if returns_result {
                match ret_val {
                    Some(CanonVal::Result(Err(_))) => 1,
                    _ => 0,
                }
            } else {
                0
            };
            Ok(code)
        }
    }
}
