//! Waitable sets, error contexts, task-local context slots, and backpressure.

use std::collections::VecDeque;

use super::{
    AsyncState, EVENT_FUTURE_READ, EVENT_FUTURE_WRITE, EVENT_STREAM_READ, EVENT_STREAM_WRITE,
    EVENT_SUBTASK, MAX_CONTEXT_SLOTS, MAX_ERROR_CONTEXTS, TaskWaitState, WaitEvent, WaitableSet,
};

impl AsyncState {
    pub fn error_context_new(&mut self, message: String) -> Result<u32, String> {
        if self.error_contexts.len() >= MAX_ERROR_CONTEXTS {
            return Err("error-context limit exceeded".to_owned());
        }
        let h = self.alloc_handle()?;
        self.error_contexts.insert(h, message);
        Ok(h)
    }

    pub fn error_context_message(&self, handle: u32) -> Result<&str, String> {
        self.error_contexts
            .get(&handle)
            .map(String::as_str)
            .ok_or_else(|| format!("invalid error-context handle {handle}"))
    }

    pub fn error_context_drop(&mut self, handle: u32) -> Result<(), String> {
        self.error_contexts
            .remove(&handle)
            .map(|_| ())
            .ok_or_else(|| format!("invalid error-context handle {handle}"))
    }

    // -----------------------------------------------------------------------
    // Task-local context slots & instance backpressure
    // -----------------------------------------------------------------------

    pub fn context_get(&self, slot: u32) -> Result<u32, String> {
        let idx = slot as usize;
        if idx >= MAX_CONTEXT_SLOTS {
            return Err(format!("context slot {slot} out of bounds"));
        }
        let Some(tid) = self.current_task_id() else {
            return Ok(0);
        };
        let val = self
            .tasks
            .get(&tid)
            .and_then(|t| t.context_slots.get(idx).copied())
            .unwrap_or(0);
        Ok(val)
    }

    pub fn context_set(&mut self, slot: u32, val: u32) -> Result<(), String> {
        let idx = slot as usize;
        if idx >= MAX_CONTEXT_SLOTS {
            return Err(format!("context slot {slot} out of bounds"));
        }
        let Some(tid) = self.current_task_id() else {
            return Ok(());
        };
        if let Some(task) = self.tasks.get_mut(&tid) {
            if task.context_slots.len() <= idx {
                task.context_slots.resize(idx + 1, 0);
            }
            task.context_slots[idx] = val;
        }
        Ok(())
    }

    pub fn backpressure_inc(&mut self, scope_idx: usize) -> Result<(), String> {
        let count = self.scope_backpressure.entry(scope_idx).or_insert(0);
        *count = count
            .checked_add(1)
            .ok_or_else(|| "backpressure counter overflow".to_owned())?;
        Ok(())
    }

    pub fn backpressure_dec(&mut self, scope_idx: usize) -> Result<(), String> {
        let count = self.scope_backpressure.entry(scope_idx).or_insert(0);
        if *count == 0 {
            return Err("backpressure.dec called when backpressure count is 0".to_owned());
        }
        *count -= 1;
        if *count == 0 {
            // Wake any tasks waiting to enter `scope_idx`.
            let waiting: Vec<u32> = self
                .tasks
                .values()
                .filter(|t| {
                    !t.is_exited()
                        && t.target.scope_idx == scope_idx
                        && t.wait_state == TaskWaitState::WaitingBackpressure
                })
                .map(|t| t.id)
                .collect();
            for tid in waiting {
                if let Some(t) = self.tasks.get_mut(&tid) {
                    t.wait_state = TaskWaitState::Runnable;
                }
                self.enqueue_task(tid);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Waitable sets & event delivery
    // -----------------------------------------------------------------------

    pub fn waitable_set_new(&mut self) -> Result<u32, String> {
        let h = self.alloc_handle()?;
        self.waitable_sets.insert(h, WaitableSet::default());
        Ok(h)
    }

    pub fn waitable_set_drop(&mut self, ws_h: u32) -> Result<(), String> {
        let Some(ws) = self.waitable_sets.get(&ws_h) else {
            return Err(format!("invalid waitable-set handle {ws_h}"));
        };
        if !ws.members.is_empty() {
            return Err(format!(
                "cannot drop waitable-set {ws_h} while {} member(s) are still joined",
                ws.members.len()
            ));
        }
        self.waitable_sets.remove(&ws_h);
        Ok(())
    }

    pub fn waitable_join(&mut self, waitable_h: u32, new_ws: u32) -> Result<(), String> {
        let target_ws = if new_ws == 0 {
            None
        } else {
            if !self.waitable_sets.contains_key(&new_ws) {
                return Err(format!("invalid waitable-set handle {new_ws}"));
            }
            Some(new_ws)
        };

        let (old_ws, stashed_event) = self.reassign_waitable_set(waitable_h, target_ws)?;
        let mut carried_events = Vec::new();
        if let Some(prev) = old_ws
            && let Some(ws) = self.waitable_sets.get_mut(&prev)
        {
            ws.members.remove(&waitable_h);
            let mut keep = VecDeque::with_capacity(ws.ready.len());
            while let Some(ev) = ws.ready.pop_front() {
                if ev.handle == waitable_h {
                    carried_events.push(ev);
                } else {
                    keep.push_back(ev);
                }
            }
            ws.ready = keep;
        }
        if let Some(ev) = stashed_event {
            carried_events.push(ev);
        }

        if let Some(ws_id) = target_ws {
            if let Some(ws) = self.waitable_sets.get_mut(&ws_id) {
                ws.members.insert(waitable_h);
                for ev in carried_events {
                    ws.ready.push_back(ev);
                }
            }
            if self
                .waitable_sets
                .get(&ws_id)
                .is_some_and(|w| !w.ready.is_empty())
            {
                self.wake_tasks_waiting_on_set(ws_id);
            }
        } else if let Some(last) = carried_events.pop() {
            // Re-stash undelivered event if detached from all sets.
            self.stash_waitable_event(last);
        }
        Ok(())
    }

    pub(super) fn reassign_waitable_set(
        &mut self,
        waitable_h: u32,
        target_ws: Option<u32>,
    ) -> Result<(Option<u32>, Option<WaitEvent>), String> {
        if let Some(sub) = self.subtasks.get_mut(&waitable_h) {
            let old = sub.waitable_set;
            sub.waitable_set = target_ws;
            let stashed = sub.pending_event.take().map(|p| WaitEvent {
                code: EVENT_SUBTASK,
                handle: waitable_h,
                payload: p,
            });
            return Ok((old, stashed));
        }
        if let Some(&(pair_id, is_readable)) = self.stream_end_to_pair.get(&waitable_h)
            && let Some(pair) = self.streams.get_mut(&pair_id)
        {
            if is_readable {
                let old = pair.read_ws;
                pair.read_ws = target_ws;
                let stashed = pair.read_event.take().map(|p| WaitEvent {
                    code: EVENT_STREAM_READ,
                    handle: waitable_h,
                    payload: p,
                });
                return Ok((old, stashed));
            } else {
                let old = pair.write_ws;
                pair.write_ws = target_ws;
                let stashed = pair.write_event.take().map(|p| WaitEvent {
                    code: EVENT_STREAM_WRITE,
                    handle: waitable_h,
                    payload: p,
                });
                return Ok((old, stashed));
            }
        }
        if let Some(&(pair_id, is_readable)) = self.future_end_to_pair.get(&waitable_h)
            && let Some(pair) = self.futures.get_mut(&pair_id)
        {
            if is_readable {
                let old = pair.read_ws;
                pair.read_ws = target_ws;
                let stashed = pair.read_event.take().map(|p| WaitEvent {
                    code: EVENT_FUTURE_READ,
                    handle: waitable_h,
                    payload: p,
                });
                return Ok((old, stashed));
            } else {
                let old = pair.write_ws;
                pair.write_ws = target_ws;
                let stashed = pair.write_event.take().map(|p| WaitEvent {
                    code: EVENT_FUTURE_WRITE,
                    handle: waitable_h,
                    payload: p,
                });
                return Ok((old, stashed));
            }
        }
        Err(format!("invalid waitable handle {waitable_h}"))
    }

    pub(super) fn stash_waitable_event(&mut self, ev: WaitEvent) {
        if let Some(sub) = self.subtasks.get_mut(&ev.handle) {
            sub.pending_event = Some(ev.payload);
        } else if let Some(&(pair_id, is_readable)) = self.stream_end_to_pair.get(&ev.handle)
            && let Some(pair) = self.streams.get_mut(&pair_id)
        {
            if is_readable {
                pair.read_event = Some(ev.payload);
            } else {
                pair.write_event = Some(ev.payload);
            }
        } else if let Some(&(pair_id, is_readable)) = self.future_end_to_pair.get(&ev.handle)
            && let Some(pair) = self.futures.get_mut(&pair_id)
        {
            if is_readable {
                pair.read_event = Some(ev.payload);
            } else {
                pair.write_event = Some(ev.payload);
            }
        }
    }

    pub fn emit_waitable_event(&mut self, ws_opt: Option<u32>, ev: WaitEvent) {
        // First wake any stackful fiber synchronously blocked directly on `ev.handle`.
        let sync_waiter = self
            .tasks
            .values()
            .find(|t| {
                !t.is_exited()
                    && matches!(
                        t.wait_state,
                        TaskWaitState::SyncWait { handle, .. } if handle == ev.handle
                    )
            })
            .map(|t| t.id);
        if let Some(tid) = sync_waiter {
            // Keep `TaskWaitState::SyncWait` intact and stash the exact return
            // code so `pick_next_task_step` delivers it when resuming `tid`.
            self.stash_waitable_event(ev);
            self.enqueue_task(tid);
            return;
        }

        if let Some(ws_h) = ws_opt
            && let Some(ws) = self.waitable_sets.get_mut(&ws_h)
        {
            ws.ready.push_back(ev);
            self.wake_tasks_waiting_on_set(ws_h);
            return;
        }
        self.stash_waitable_event(ev);
    }

    pub fn pop_waitable_set_event(&mut self, ws_h: u32) -> Result<Option<WaitEvent>, String> {
        let Some(ws) = self.waitable_sets.get_mut(&ws_h) else {
            return Err(format!("invalid waitable-set handle {ws_h}"));
        };
        Ok(ws.ready.pop_front())
    }

    /// Removes and returns the first queued event matching `(handle, code)` from
    /// `ws_opt`, so `stream.cancel-*` / `future.cancel-*` returns already-completed
    /// events instead of discarding transferred data and leaking stale events.
    pub(super) fn take_waitable_set_event(
        &mut self,
        ws_opt: Option<u32>,
        handle: u32,
        code: u32,
    ) -> Option<u32> {
        let ws_h = ws_opt?;
        let ws = self.waitable_sets.get_mut(&ws_h)?;
        let idx = ws
            .ready
            .iter()
            .position(|ev| ev.handle == handle && ev.code == code)?;
        ws.ready.remove(idx).map(|ev| ev.payload)
    }

    pub fn take_stashed_event(&mut self, waitable_h: u32) -> Option<u32> {
        if let Some(sub) = self.subtasks.get_mut(&waitable_h) {
            return sub.pending_event.take();
        }
        if let Some(&(pair_id, is_readable)) = self.stream_end_to_pair.get(&waitable_h)
            && let Some(pair) = self.streams.get_mut(&pair_id)
        {
            return if is_readable {
                pair.read_event.take()
            } else {
                pair.write_event.take()
            };
        }
        if let Some(&(pair_id, is_readable)) = self.future_end_to_pair.get(&waitable_h)
            && let Some(pair) = self.futures.get_mut(&pair_id)
        {
            return if is_readable {
                pair.read_event.take()
            } else {
                pair.write_event.take()
            };
        }
        None
    }

    pub(super) fn wake_tasks_waiting_on_set(&mut self, ws_h: u32) {
        let waiters: Vec<u32> = self
            .tasks
            .values()
            .filter(|t| {
                !t.is_exited()
                    && matches!(
                        t.wait_state,
                        TaskWaitState::WaitingSet(w) | TaskWaitState::PollingSet(w) if w == ws_h
                    )
            })
            .map(|t| t.id)
            .collect();
        for tid in waiters {
            self.enqueue_task(tid);
        }
    }

    pub(super) fn detach_from_waitable_set(&mut self, ws_opt: Option<u32>, waitable_h: u32) {
        if let Some(ws_h) = ws_opt
            && let Some(ws) = self.waitable_sets.get_mut(&ws_h)
        {
            ws.members.remove(&waitable_h);
            ws.ready.retain(|ev| ev.handle != waitable_h);
        }
    }

    // -----------------------------------------------------------------------
    // Streams (`stream<T?>`)
    // -----------------------------------------------------------------------
}
