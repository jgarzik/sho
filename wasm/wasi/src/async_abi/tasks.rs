//! Component Model async tasks, subtasks, and timer/poll subtask spawning.

use crate::canon::CanonVal;
use crate::host::{GuestCqe, GuestSqe, OP_CANCEL, OP_IO_POLL, OP_TIMEOUT, ring_enter};

use super::{
    AsyncLiftedTarget, AsyncState, AsyncTask, BLOCKED, CallerResultSink, DeferredLowerResult,
    EVENT_SUBTASK, HostPollAction, MAX_TASKS, PendingRingOp, SUBTASK_RETURN_CANCELLED,
    SUBTASK_RETURNED, SUBTASK_START_CANCELLED, SUBTASK_STARTED, SUBTASK_STARTING, SubtaskEntry,
    TaskExecMode, TaskPhase, TaskWaitState, WaitEvent,
};

impl AsyncState {
    pub fn enqueue_task(&mut self, task_id: u32) {
        if !self.task_queue.contains(&task_id) {
            self.task_queue.push_back(task_id);
        }
    }

    /// Spawns a new async task (callback-mode or stackful sub-fiber) and
    /// optionally attaches it to a newly allocated waitable subtask handle.
    pub fn spawn_async_task(
        &mut self,
        target: AsyncLiftedTarget,
        args: Vec<CanonVal>,
        caller_sink: Option<CallerResultSink>,
        create_subtask: bool,
    ) -> Result<(u32, Option<u32>, u32), String> {
        if self.tasks.len() >= MAX_TASKS {
            return Err("async task limit exceeded".to_owned());
        }
        let task_id = self.next_task_id;
        self.next_task_id += 1;

        let bp = self
            .scope_backpressure
            .get(&target.scope_idx)
            .copied()
            .unwrap_or(0);
        let initial_wait = if bp > 0 {
            TaskWaitState::WaitingBackpressure
        } else {
            TaskWaitState::Runnable
        };
        let initial_subtask_state = if bp > 0 {
            SUBTASK_STARTING
        } else {
            SUBTASK_STARTED
        };

        let subtask_h = if create_subtask {
            let h = self.alloc_handle()?;
            self.subtasks.insert(
                h,
                SubtaskEntry {
                    handle: h,
                    child_task_id: Some(task_id),
                    state: initial_subtask_state,
                    waitable_set: None,
                    pending_event: None,
                    dropped: false,
                    caller_sink: caller_sink.clone(),
                    host_result: None,
                    ring_user_data: None,
                },
            );
            Some(h)
        } else {
            None
        };

        let mode = match target.callback_slot {
            Some(cb) => TaskExecMode::Callback {
                started: false,
                callback_slot: cb,
            },
            None => TaskExecMode::Stackful { fiber_id: None },
        };

        let initial_phase = if initial_subtask_state == SUBTASK_STARTED {
            TaskPhase::Running
        } else {
            TaskPhase::Starting
        };

        self.tasks.insert(
            task_id,
            AsyncTask {
                id: task_id,
                target,
                mode,
                wait_state: initial_wait,
                shadow_stack: Vec::new(),
                context_slots: Vec::new(),
                pending_args: Some(args),
                phase: initial_phase,
                return_val: None,
                is_root: !create_subtask,
                parent_subtask: subtask_h,
                caller_sink,
                borrowed_handles: Vec::new(),
            },
        );
        if initial_wait == TaskWaitState::Runnable {
            self.enqueue_task(task_id);
        }
        Ok((task_id, subtask_h, initial_subtask_state))
    }

    /// Submits an async `OP_TIMEOUT` SQE for `duration_ns` backed by a waitable
    /// subtask (`wasi:clocks/monotonic-clock@0.3.wait-for` / `wait-until`).
    pub fn spawn_timer_subtask(&mut self, duration_ns: u64) -> Result<u32, String> {
        let ud = self.alloc_ring_ud();
        let h = self.alloc_handle()?;
        let sqe = GuestSqe {
            opcode: OP_TIMEOUT,
            arg: duration_ns,
            user_data: ud,
            ..GuestSqe::default()
        };
        let mut cqes = [GuestCqe::default(); 8];
        let n = ring_enter(&[sqe], &mut cqes, 0);
        if n < 0 {
            return Err(format!("OP_TIMEOUT submission failed ({n})"));
        }
        self.subtasks.insert(
            h,
            SubtaskEntry {
                handle: h,
                child_task_id: None,
                state: SUBTASK_STARTED,
                waitable_set: None,
                pending_event: None,
                dropped: false,
                caller_sink: None,
                host_result: None,
                ring_user_data: Some(ud),
            },
        );
        self.pending_ring_ops
            .insert(ud, PendingRingOp::SubtaskTimeout { subtask_handle: h });
        let mut count = (n as usize).min(cqes.len());
        loop {
            for cqe in &cqes[..count] {
                self.process_ring_cqe(*cqe, None)?;
            }
            if count < cqes.len() {
                break;
            }
            let more = ring_enter(&[], &mut cqes, 0);
            if more <= 0 {
                break;
            }
            count = (more as usize).min(cqes.len());
        }
        Ok(h)
    }

    /// Submits an async `OP_IO_POLL` SQE for `fd_cap` with `poll_flags`.
    pub fn spawn_io_poll_subtask(
        &mut self,
        fd_cap: u32,
        poll_flags: u16,
        caller_sink: Option<CallerResultSink>,
        on_ready: HostPollAction,
    ) -> Result<u32, String> {
        let ud = self.alloc_ring_ud();
        let h = self.alloc_handle()?;
        let sqe = GuestSqe {
            opcode: OP_IO_POLL,
            flags: poll_flags,
            handle: fd_cap,
            user_data: ud,
            ..GuestSqe::default()
        };
        let mut cqes = [GuestCqe::default(); 8];
        let n = ring_enter(&[sqe], &mut cqes, 0);
        if n < 0 {
            return Err(format!("OP_IO_POLL submission failed ({n})"));
        }
        self.subtasks.insert(
            h,
            SubtaskEntry {
                handle: h,
                child_task_id: None,
                state: SUBTASK_STARTED,
                waitable_set: None,
                pending_event: None,
                dropped: false,
                caller_sink,
                host_result: None,
                ring_user_data: Some(ud),
            },
        );
        self.pending_ring_ops.insert(
            ud,
            PendingRingOp::SubtaskIoPoll {
                subtask_handle: h,
                on_ready,
            },
        );
        for cqe in &cqes[..(n as usize).min(cqes.len())] {
            self.process_ring_cqe(*cqe, None)?;
        }
        Ok(h)
    }

    /// Arms a non-blocking `OP_IO_POLL` on `listener_cap` for multiplexed
    /// `shojs --serve` WASI 0.3 HTTP acceptance.
    pub fn arm_http_listener_poll(&mut self, listener_cap: u32) -> Result<u64, String> {
        let ud = self.alloc_ring_ud();
        let sqe = GuestSqe {
            opcode: OP_IO_POLL,
            flags: crate::host::IO_POLL_IN,
            handle: listener_cap,
            user_data: ud,
            ..GuestSqe::default()
        };
        let mut cqes = [GuestCqe::default(); 8];
        let n = ring_enter(&[sqe], &mut cqes, 0);
        if n < 0 {
            return Err(format!("HTTP listener OP_IO_POLL failed ({n})"));
        }
        self.pending_ring_ops
            .insert(ud, PendingRingOp::HttpListenerPoll { listener_cap });
        for cqe in &cqes[..(n as usize).min(cqes.len())] {
            self.process_ring_cqe(*cqe, None)?;
        }
        Ok(ud)
    }

    pub fn task_return(
        &mut self,
        val: Option<CanonVal>,
    ) -> Result<Vec<crate::canon::BorrowGuard>, String> {
        let tid = self
            .current_task_id()
            .ok_or_else(|| "task.return called outside an async task".to_owned())?;
        let (parent_sub, sink, borrows) = {
            let task = self
                .tasks
                .get_mut(&tid)
                .ok_or_else(|| format!("missing active task {tid}"))?;
            let borrows = task.mark_returned(val.clone())?;
            (task.parent_subtask, task.caller_sink.clone(), borrows)
        };

        if let (Some(s), Some(v)) = (sink, val) {
            self.deferred_lowers
                .push_back(DeferredLowerResult { sink: s, val: v });
        }

        if let Some(sub_h) = parent_sub {
            self.transition_subtask(sub_h, SUBTASK_RETURNED);
        }
        Ok(borrows)
    }

    pub fn task_cancel(&mut self) -> Result<Vec<crate::canon::BorrowGuard>, String> {
        let tid = self
            .current_task_id()
            .ok_or_else(|| "task.cancel called outside an async task".to_owned())?;
        let (parent_sub, borrows) = {
            let task = self
                .tasks
                .get_mut(&tid)
                .ok_or_else(|| format!("missing active task {tid}"))?;
            let borrows = task.mark_cancelled()?;
            (task.parent_subtask, borrows)
        };
        if let Some(sub_h) = parent_sub {
            self.transition_subtask(sub_h, SUBTASK_RETURN_CANCELLED);
        }
        Ok(borrows)
    }

    pub fn transition_subtask(&mut self, sub_h: u32, new_state: u32) {
        let ws = {
            let Some(sub) = self.subtasks.get_mut(&sub_h) else {
                return;
            };
            if sub.state == new_state {
                return;
            }
            sub.state = new_state;
            sub.waitable_set
        };
        self.emit_waitable_event(
            ws,
            WaitEvent {
                code: EVENT_SUBTASK,
                handle: sub_h,
                payload: new_state,
            },
        );
    }

    /// Removes a completed non-root child task once its parent subtask has
    /// already been dropped, closing the post-drop exit leak window.
    pub fn reap_if_detached(&mut self, task_id: u32) {
        if self
            .tasks
            .get(&task_id)
            .is_some_and(|t| t.is_exited() && !t.is_root && t.parent_subtask.is_none())
        {
            self.tasks.remove(&task_id);
        }
    }

    pub fn subtask_cancel(
        &mut self,
        sub_h: u32,
    ) -> Result<(u32, Vec<crate::canon::BorrowGuard>), String> {
        let (child_tid, ring_ud, cur_state) = {
            let sub = self
                .subtasks
                .get(&sub_h)
                .ok_or_else(|| format!("invalid subtask handle {sub_h}"))?;
            (sub.child_task_id, sub.ring_user_data, sub.state)
        };
        if matches!(
            cur_state,
            SUBTASK_RETURNED | SUBTASK_START_CANCELLED | SUBTASK_RETURN_CANCELLED
        ) {
            return Ok((cur_state, Vec::new()));
        }
        if self.cancel_http_client_subtask(sub_h) {
            if let Some(sub) = self.subtasks.get_mut(&sub_h) {
                sub.state = SUBTASK_RETURN_CANCELLED;
                sub.ring_user_data = None;
            }
            return Ok((SUBTASK_RETURN_CANCELLED, Vec::new()));
        }
        if let Some(ud) = ring_ud {
            self.pending_ring_ops.remove(&ud);
            let _ = crate::host::ring_submit_one(GuestSqe {
                opcode: OP_CANCEL,
                arg: ud,
                ..GuestSqe::default()
            });
            if let Some(sub) = self.subtasks.get_mut(&sub_h) {
                sub.state = SUBTASK_RETURN_CANCELLED;
                sub.ring_user_data = None;
            }
            return Ok((SUBTASK_RETURN_CANCELLED, Vec::new()));
        }
        if let Some(tid) = child_tid {
            if cur_state == SUBTASK_STARTING {
                let borrows = self
                    .tasks
                    .get_mut(&tid)
                    .map_or_else(Vec::new, AsyncTask::cancel_before_start);
                if let Some(sub) = self.subtasks.get_mut(&sub_h) {
                    sub.state = SUBTASK_START_CANCELLED;
                }
                return Ok((SUBTASK_START_CANCELLED, borrows));
            }
            if let Some(t) = self.tasks.get_mut(&tid) {
                t.request_cancel();
                if matches!(
                    t.wait_state,
                    TaskWaitState::WaitingSet(_) | TaskWaitState::PollingSet(_)
                ) {
                    self.enqueue_task(tid);
                }
            }
            return Ok((BLOCKED, Vec::new()));
        }
        Ok((SUBTASK_RETURN_CANCELLED, Vec::new()))
    }

    pub fn subtask_drop(&mut self, sub_h: u32) -> Result<(), String> {
        let sub = self
            .subtasks
            .remove(&sub_h)
            .ok_or_else(|| format!("invalid subtask handle {sub_h}"))?;
        if !matches!(
            sub.state,
            SUBTASK_RETURNED | SUBTASK_START_CANCELLED | SUBTASK_RETURN_CANCELLED
        ) {
            self.subtasks.insert(sub_h, sub);
            return Err(format!(
                "cannot drop unfinished subtask {sub_h} (state {})",
                self.subtasks[&sub_h].state
            ));
        }
        self.detach_from_waitable_set(sub.waitable_set, sub_h);
        if let Some(tid) = sub.child_task_id
            && let Some(t) = self.tasks.get_mut(&tid)
        {
            t.parent_subtask = None;
            if t.is_exited() {
                self.tasks.remove(&tid);
            }
        }
        Ok(())
    }
}
