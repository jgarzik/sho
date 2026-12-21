//! Component Model Async ABI runtime (`streams`, `futures`, `error-context`,
//! `waitable-set`, `subtask`, `backpressure`, `context`, and cooperative
//! callback + stackful sub-fiber scheduling) over `sho.ring_enter`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::canon::{
    CanonVal, LiftCtx, LowerCtx, ResolvedFuncType, ResolvedType, lift_value_from_mem,
    lower_value_to_mem, size_align, write_cabi_string,
};
use crate::host::{
    GuestCqe, GuestSqe, OP_CANCEL, OP_IO_POLL, OP_TIMEOUT, RING_OK, guest_mem_read,
    guest_mem_write, ring_enter,
};
use crate::plan::{PlanPrim, StringEncoding};

/// Sentinel returned by async `stream.*`, `future.*`, and `subtask.cancel` when
/// the operation cannot complete immediately and will report via a waitable set.
pub const BLOCKED: u32 = 0xffff_ffff;

/// Low 4-bit status codes packed into stream/future results (`(count << 4) | code`).
pub const RETURN_COMPLETED: u32 = 0;
pub const RETURN_DROPPED: u32 = 1;
pub const RETURN_CANCELLED: u32 = 2;

/// Low 4-bit callback return codes (`(ws << 4) | code`).
pub const CALLBACK_EXIT: u32 = 0;
pub const CALLBACK_YIELD: u32 = 1;
pub const CALLBACK_WAIT: u32 = 2;
pub const CALLBACK_POLL: u32 = 3;

/// Event codes delivered to async callbacks and `waitable-set.{wait,poll}`.
pub const EVENT_NONE: u32 = 0;
pub const EVENT_SUBTASK: u32 = 1;
pub const EVENT_STREAM_READ: u32 = 2;
pub const EVENT_STREAM_WRITE: u32 = 3;
pub const EVENT_FUTURE_READ: u32 = 4;
pub const EVENT_FUTURE_WRITE: u32 = 5;
pub const EVENT_TASK_CANCELLED: u32 = 6;

/// Subtask lifecycle states (returned in low 4 bits of async `canon lower` and
/// as `p2` of `EVENT_SUBTASK`).
pub const SUBTASK_STARTING: u32 = 0;
pub const SUBTASK_STARTED: u32 = 1;
pub const SUBTASK_RETURNED: u32 = 2;
pub const SUBTASK_START_CANCELLED: u32 = 3;
pub const SUBTASK_RETURN_CANCELLED: u32 = 4;

/// Internal `WASM_CTL_FIBER_YIELD` tags exchanged between a stackful sub-fiber
/// and the cooperative scheduler running on the main domain fiber.
pub const YIELD_TAG_YIELD: u32 = 1;
pub const YIELD_TAG_WAIT_SET: u32 = 2;
pub const YIELD_TAG_SYNC_STREAM_READ: u32 = 3;
pub const YIELD_TAG_SYNC_STREAM_WRITE: u32 = 4;
pub const YIELD_TAG_SYNC_FUTURE_READ: u32 = 5;
pub const YIELD_TAG_SYNC_FUTURE_WRITE: u32 = 6;
pub const YIELD_TAG_SYNC_SUBTASK_WAIT: u32 = 7;
pub const YIELD_TAG_SYNC_SUBTASK_CANCEL: u32 = 8;

const MAX_ASYNC_HANDLES: usize = 16_384;
const MAX_PACKED_28BIT: u32 = 0x0FFF_FFFF;
const MAX_ERROR_CONTEXTS: usize = 4_096;
const MAX_TASKS: usize = 512;
const MAX_CONTEXT_SLOTS: usize = 64;
const STREAM_COPY_CHUNK: usize = 64 * 1024;
const MAX_HOST_DRAIN_BYTES: usize = 32 * 1024 * 1024;

#[inline]
pub const fn pack_stream_result(code: u32, count: u32) -> u32 {
    (count << 4) | (code & 0xF)
}

#[inline]
pub const fn pack_subtask_start(state: u32, handle: u32) -> u32 {
    (handle << 4) | (state & 0xF)
}

#[inline]
pub const fn unpack_callback_code(raw: u32) -> (u32, u32) {
    (raw & 0xF, raw >> 4)
}

/// Event queued on a [`WaitableSet`] and delivered as `(code, handle, payload)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitEvent {
    pub code: u32,
    pub handle: u32,
    pub payload: u32,
}

#[derive(Default)]
pub struct WaitableSet {
    pub members: BTreeSet<u32>,
    pub ready: VecDeque<WaitEvent>,
}

/// Guest buffer descriptor for an in-flight stream/future read or write.
#[derive(Clone, Copy, Debug)]
pub struct GuestIoBuf {
    pub mem_id: Option<u32>,
    pub realloc_slot: Option<u32>,
    pub encoding: StringEncoding,
    pub ptr: u32,
    pub len: u32,
}

/// Host-produced readable stream backing (used by WASI 0.3 `cli`, `fs`,
/// `sockets`, and `http`).
#[derive(Debug)]
pub enum HostStreamSource {
    /// In-memory byte queue with explicit EOF marker.
    Bytes { buf: VecDeque<u8>, eof: bool },
    /// Pre-queued Canonical ABI items (e.g., `stream<directory-entry>` or
    /// `stream<tcp-socket>`).
    Values {
        items: VecDeque<CanonVal>,
        eof: bool,
    },
}

/// Paired readable/writable ends of a Component Model `stream<T?>`.
pub struct StreamPair {
    pub readable_h: u32,
    pub writable_h: u32,
    pub elem_ty: Option<ResolvedType>,
    pub readable_dropped: bool,
    pub writable_dropped: bool,
    pub pending_read: Option<GuestIoBuf>,
    pub pending_write: Option<GuestIoBuf>,
    pub host_source: Option<HostStreamSource>,
    pub read_ws: Option<u32>,
    pub write_ws: Option<u32>,
    pub read_event: Option<u32>,
    pub write_event: Option<u32>,
}

/// Paired readable/writable ends of a Component Model `future<T?>`.
pub struct FuturePair {
    pub readable_h: u32,
    pub writable_h: u32,
    pub elem_ty: Option<ResolvedType>,
    pub readable_dropped: bool,
    pub writable_dropped: bool,
    pub completed: bool,
    pub pending_read: Option<GuestIoBuf>,
    pub pending_write: Option<GuestIoBuf>,
    /// Pre-resolved or host-resolved value (`Some(None)` for unit future,
    /// `Some(Some(val))` for typed future).
    pub host_value: Option<Option<CanonVal>>,
    pub read_ws: Option<u32>,
    pub write_ws: Option<u32>,
    pub read_event: Option<u32>,
    pub write_event: Option<u32>,
}

/// Where an async callee lowers its `task.return` value into the caller's memory.
#[derive(Clone, Debug)]
pub struct CallerResultSink {
    pub mem_id: Option<u32>,
    pub realloc_slot: Option<u32>,
    pub encoding: StringEncoding,
    pub retptr: u32,
    pub result_ty: Option<ResolvedType>,
}

/// Execution wait state of an [`AsyncTask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskWaitState {
    Runnable,
    Yielded,
    WaitingBackpressure,
    WaitingSet(u32),
    PollingSet(u32),
    SyncWait { tag: u32, handle: u32 },
}

/// Whether an [`AsyncTask`] runs in callback mode or on a kernel sub-fiber.
#[derive(Clone, Copy, Debug)]
pub enum TaskExecMode {
    Callback { started: bool, callback_slot: u32 },
    Stackful { fiber_id: Option<u32> },
}

/// Lifted async function metadata captured at `canon lift`.
#[derive(Clone, Debug)]
pub struct AsyncLiftedTarget {
    pub scope_idx: usize,
    pub core_func_slot: u32,
    pub callback_slot: Option<u32>,
    pub mem_id: Option<u32>,
    pub realloc_slot: Option<u32>,
    pub post_return_slot: Option<u32>,
    pub encoding: StringEncoding,
    pub sig: ResolvedFuncType,
}

/// One live Component Model Async task (root export or cross-component subtask).
pub struct AsyncTask {
    pub id: u32,
    pub target: AsyncLiftedTarget,
    pub mode: TaskExecMode,
    pub wait_state: TaskWaitState,
    /// Private WASM linear-memory shadow stack for this task's `shomado-wasi`
    /// trampoline frames while suspended on a `shoken` cooperative sub-fiber.
    pub shadow_stack: Vec<u8>,
    pub context_slots: Vec<u32>,
    pub pending_args: Option<Vec<CanonVal>>,
    pub returned: bool,
    pub return_val: Option<CanonVal>,
    pub cancel_requested: bool,
    pub cancelled: bool,
    pub exited: bool,
    pub parent_subtask: Option<u32>,
    pub caller_sink: Option<CallerResultSink>,
    /// Borrowed resource guards held for the lifetime of this async task and
    /// released when the task exits (or is cancelled before exit).
    pub borrowed_handles: Vec<crate::canon::BorrowGuard>,
    /// Tracks whether `SUBTASK_STARTED` was already notified to parent.
    pub notified_started: bool,
}

/// Waitable subtask handle returned to a caller from `canon lower ... async`.
pub struct SubtaskEntry {
    pub handle: u32,
    pub child_task_id: Option<u32>,
    pub state: u32,
    pub waitable_set: Option<u32>,
    pub pending_event: Option<u32>,
    pub dropped: bool,
    pub caller_sink: Option<CallerResultSink>,
    /// Optional host result captured before lowering into `caller_sink`.
    pub host_result: Option<CanonVal>,
    /// Optional kernel `sho.ring_enter` `user_data` if backed by an async host op.
    pub ring_user_data: Option<u64>,
}

/// Kind of in-flight kernel `sho.ring_enter` operation multiplexed by the async scheduler.
#[derive(Debug)]
pub enum PendingRingOp {
    /// `wasi:clocks/monotonic-clock@0.3.{wait-for,wait-until}` timer waking `subtask_handle`.
    SubtaskTimeout { subtask_handle: u32 },
    /// `OP_IO_POLL` readiness wakeup for an async socket/HTTP subtask.
    SubtaskIoPoll {
        subtask_handle: u32,
        on_ready: HostPollAction,
    },
    /// Background listener `OP_IO_POLL` for multiplexed `shojs --serve` WASI 0.3 HTTP.
    HttpListenerPoll { listener_cap: u32 },
}

/// Deferred host action executed once an `OP_IO_POLL` readiness event fires.
#[derive(Debug)]
pub enum HostPollAction {
    TcpConnect { sock_cap: u32 },
}

/// Deferred Canonical ABI transfer executed outside `ACTIVE`'s `RefCell` borrow
/// when `realloc` may run guest code.
#[derive(Clone, Debug)]
pub struct DeferredLowerResult {
    pub sink: CallerResultSink,
    pub val: CanonVal,
}

/// Central Component Model Async state owned by `ComponentRuntime`.
pub struct AsyncState {
    next_handle: u32,
    next_task_id: u32,
    next_ring_ud: u64,
    pub active_task_stack: Vec<u32>,
    pub scope_backpressure: BTreeMap<usize, u32>,
    pub error_contexts: BTreeMap<u32, String>,
    pub waitable_sets: BTreeMap<u32, WaitableSet>,
    pub streams: BTreeMap<u32, StreamPair>,
    pub stream_end_to_pair: BTreeMap<u32, (u32, bool)>, // handle -> (pair_id, is_readable)
    pub futures: BTreeMap<u32, FuturePair>,
    pub future_end_to_pair: BTreeMap<u32, (u32, bool)>, // handle -> (pair_id, is_readable)
    pub subtasks: BTreeMap<u32, SubtaskEntry>,
    pub tasks: BTreeMap<u32, AsyncTask>,
    pub task_queue: VecDeque<u32>,
    pub pending_ring_ops: BTreeMap<u64, PendingRingOp>,
    /// Deferred `task.return` / stream / future / host-subtask lowers awaiting
    /// execution outside `ACTIVE`'s `RefCell` borrow.
    pub deferred_lowers: VecDeque<DeferredLowerResult>,
    /// Signals that the WASI 0.3 HTTP listener became readable during a ring wait.
    pub http_listener_ready: bool,
}

impl Default for AsyncState {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncState {
    pub fn new() -> Self {
        Self {
            next_handle: 1,
            next_task_id: 1,
            next_ring_ud: 0x5348_4133_0000_0001, // "SHA3" namespace avoiding WASI 0.2 poll IDs
            active_task_stack: Vec::new(),
            scope_backpressure: BTreeMap::new(),
            error_contexts: BTreeMap::new(),
            waitable_sets: BTreeMap::new(),
            streams: BTreeMap::new(),
            stream_end_to_pair: BTreeMap::new(),
            futures: BTreeMap::new(),
            future_end_to_pair: BTreeMap::new(),
            subtasks: BTreeMap::new(),
            tasks: BTreeMap::new(),
            task_queue: VecDeque::new(),
            pending_ring_ops: BTreeMap::new(),
            deferred_lowers: VecDeque::new(),
            http_listener_ready: false,
        }
    }

    fn is_handle_live(&self, h: u32) -> bool {
        self.waitable_sets.contains_key(&h)
            || self.stream_end_to_pair.contains_key(&h)
            || self.future_end_to_pair.contains_key(&h)
            || self.subtasks.contains_key(&h)
    }

    fn alloc_handle(&mut self) -> Result<u32, String> {
        let live = self.waitable_sets.len()
            + self.stream_end_to_pair.len()
            + self.future_end_to_pair.len()
            + self.subtasks.len();
        if live >= MAX_ASYNC_HANDLES {
            return Err("async handle table limit exceeded".to_owned());
        }
        // Keep handles within 28 bits (`<= MAX_PACKED_28BIT`) so `(handle << 4)`
        // packing in `pack_subtask_start` and callback return codes never truncates.
        let mut h = self.next_handle.clamp(1, MAX_PACKED_28BIT);
        for _ in 0..=MAX_ASYNC_HANDLES {
            if !self.is_handle_live(h) {
                self.next_handle = if h >= MAX_PACKED_28BIT { 1 } else { h + 1 };
                return Ok(h);
            }
            h = if h >= MAX_PACKED_28BIT { 1 } else { h + 1 };
        }
        Err("async handle space exhausted".to_owned())
    }

    pub fn alloc_ring_ud(&mut self) -> u64 {
        let ud = self.next_ring_ud;
        self.next_ring_ud = self.next_ring_ud.wrapping_add(1);
        ud
    }

    pub fn current_task_id(&self) -> Option<u32> {
        self.active_task_stack.last().copied()
    }

    pub fn is_in_stackful_sub_fiber(&self) -> bool {
        let Some(tid) = self.current_task_id() else {
            return false;
        };
        matches!(
            self.tasks.get(&tid).map(|t| t.mode),
            Some(TaskExecMode::Stackful { fiber_id: Some(_) })
        )
    }

    // -----------------------------------------------------------------------
    // Error contexts
    // -----------------------------------------------------------------------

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
                    !t.exited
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

    fn reassign_waitable_set(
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

    fn stash_waitable_event(&mut self, ev: WaitEvent) {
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
                !t.exited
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

    fn wake_tasks_waiting_on_set(&mut self, ws_h: u32) {
        let waiters: Vec<u32> = self
            .tasks
            .values()
            .filter(|t| {
                !t.exited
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

    fn detach_from_waitable_set(&mut self, ws_opt: Option<u32>, waitable_h: u32) {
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

    pub fn stream_new(&mut self, elem_ty: Option<ResolvedType>) -> Result<(u32, u32), String> {
        let readable_h = self.alloc_handle()?;
        let writable_h = self.alloc_handle()?;
        let pair_id = readable_h;
        self.streams.insert(
            pair_id,
            StreamPair {
                readable_h,
                writable_h,
                elem_ty,
                readable_dropped: false,
                writable_dropped: false,
                pending_read: None,
                pending_write: None,
                host_source: None,
                read_ws: None,
                write_ws: None,
                read_event: None,
                write_event: None,
            },
        );
        self.stream_end_to_pair.insert(readable_h, (pair_id, true));
        self.stream_end_to_pair.insert(writable_h, (pair_id, false));
        Ok((readable_h, writable_h))
    }

    /// Creates a readable-only host-backed `stream<u8>` pre-populated with bytes.
    pub fn stream_from_host_bytes(&mut self, data: Vec<u8>, eof: bool) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(ResolvedType::Prim(PlanPrim::U8)))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::Bytes {
                buf: data.into(),
                eof,
            });
            pair.writable_dropped = eof;
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Creates a readable-only host-backed `stream<T>` pre-populated with Canonical ABI values.
    pub fn stream_from_host_values(
        &mut self,
        elem_ty: ResolvedType,
        items: Vec<CanonVal>,
    ) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(elem_ty))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::Values {
                items: items.into(),
                eof: true,
            });
            pair.writable_dropped = true;
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Drains currently readable bytes from a guest-owned readable `stream<u8>`
    /// (capped at `MAX_HOST_DRAIN_BYTES` and read in bounded chunks).
    pub fn drain_host_bytes_from_readable(&mut self, readable_h: u32) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let _ = self.drain_host_bytes_step(readable_h, &mut out, MAX_HOST_DRAIN_BYTES)?;
        Ok(out)
    }

    /// Incrementally drains readable bytes from a guest-owned `stream<u8>` into
    /// `dst` (capped at `max_bytes`), waking any blocked writer, and returns
    /// `Ok((progressed, eof))` once the writable end closes or `max_bytes` is hit.
    pub fn drain_host_bytes_step(
        &mut self,
        readable_h: u32,
        dst: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(bool, bool), String> {
        let Some(&(pair_id, true)) = self.stream_end_to_pair.get(&readable_h) else {
            return Ok((false, true));
        };
        let mut progressed = false;
        let mut wake_writer: Option<(Option<u32>, WaitEvent)> = None;
        let mut eof = false;
        let writable_closed;
        if let Some(pair) = self.streams.get_mut(&pair_id) {
            if let Some(HostStreamSource::Bytes { buf, eof: src_eof }) = &mut pair.host_source {
                let room = max_bytes.saturating_sub(dst.len());
                let take = room.min(buf.len());
                for _ in 0..take {
                    if let Some(b) = buf.pop_front() {
                        dst.push(b);
                    }
                }
                if take > 0 {
                    progressed = true;
                }
                if *src_eof && buf.is_empty() {
                    eof = true;
                }
            }
            if let Some(w) = pair.pending_write.take() {
                let room = max_bytes.saturating_sub(dst.len());
                let n = (w.len as usize).min(room).min(MAX_PACKED_28BIT as usize);
                if n > 0 {
                    let mem = w
                        .mem_id
                        .ok_or_else(|| "stream writer missing memory".to_owned())?;
                    let mut copied = 0usize;
                    let mut tmp = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                    while copied < n {
                        let chunk = (n - copied).min(tmp.len());
                        let sp = w
                            .ptr
                            .checked_add(copied as u32)
                            .ok_or("stream writer pointer overflow")?;
                        if !guest_mem_read(mem, sp, &mut tmp[..chunk]) {
                            return Err("guest memory read fault on stream write".to_owned());
                        }
                        dst.extend_from_slice(&tmp[..chunk]);
                        copied += chunk;
                    }
                }
                progressed = true;
                let status = if n < w.len as usize {
                    RETURN_DROPPED
                } else {
                    RETURN_COMPLETED
                };
                wake_writer = Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(status, n as u32),
                    },
                ));
            }
            writable_closed =
                pair.writable_dropped || !self.stream_end_to_pair.contains_key(&pair.writable_h);
            if writable_closed || dst.len() >= max_bytes {
                eof = true;
            }
        }
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        Ok((progressed, eof))
    }

    pub fn stream_read(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_read.is_some() {
            return Err(format!("concurrent stream.read on handle {handle}"));
        }

        // 1. Host-backed source (bytes or typed values).
        if let Some(src) = &mut pair.host_source {
            match src {
                HostStreamSource::Bytes { buf: q, eof } => {
                    if !q.is_empty() {
                        let n = (buf.len as usize)
                            .min(q.len())
                            .min(MAX_PACKED_28BIT as usize);
                        if n > 0 {
                            let mem = buf
                                .mem_id
                                .ok_or_else(|| "stream.read requires memory option".to_owned())?;
                            let mut copied = 0usize;
                            let mut chunk = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                            while copied < n {
                                let step = (n - copied).min(chunk.len());
                                for b in &mut chunk[..step] {
                                    *b = q.pop_front().unwrap();
                                }
                                let dp = buf
                                    .ptr
                                    .checked_add(copied as u32)
                                    .ok_or("stream.read dst pointer overflow")?;
                                if !guest_mem_write(mem, dp, &chunk[..step]) {
                                    return Err(
                                        "guest memory write fault in stream.read".to_owned()
                                    );
                                }
                                copied += step;
                            }
                        }
                        return Ok(pack_stream_result(RETURN_COMPLETED, n as u32));
                    } else if *eof || pair.writable_dropped {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    } else {
                        pair.pending_read = Some(buf);
                        return Ok(BLOCKED);
                    }
                }
                HostStreamSource::Values { items, eof } => {
                    if !items.is_empty() {
                        let n = (buf.len as usize)
                            .min(items.len())
                            .min(MAX_PACKED_28BIT as usize);
                        let mut queued: Vec<DeferredLowerResult> = Vec::new();
                        if n > 0 {
                            let elem_ty = pair
                                .elem_ty
                                .clone()
                                .ok_or_else(|| "missing stream element type".to_owned())?;
                            let (elem_sz, elem_align) = size_align(&elem_ty)?;
                            if !buf.ptr.is_multiple_of(elem_align) {
                                return Err("misaligned stream.read destination pointer".to_owned());
                            }
                            // Pre-validate all destination offsets before popping items.
                            for i in 0..n {
                                let off = (i as u32)
                                    .checked_mul(elem_sz)
                                    .ok_or("stream.read offset overflow")?;
                                buf.ptr
                                    .checked_add(off)
                                    .ok_or("stream.read dst pointer overflow")?;
                            }
                            queued.reserve(n);
                            for i in 0..n {
                                let val = items.pop_front().unwrap();
                                let dst = buf.ptr + (i as u32) * elem_sz;
                                queued.push(DeferredLowerResult {
                                    sink: CallerResultSink {
                                        mem_id: buf.mem_id,
                                        realloc_slot: buf.realloc_slot,
                                        encoding: buf.encoding,
                                        retptr: dst,
                                        result_ty: Some(elem_ty.clone()),
                                    },
                                    val,
                                });
                            }
                        }
                        for item in queued {
                            self.deferred_lowers.push_back(item);
                        }
                        return Ok(pack_stream_result(RETURN_COMPLETED, n as u32));
                    } else if *eof || pair.writable_dropped {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    } else {
                        pair.pending_read = Some(buf);
                        return Ok(BLOCKED);
                    }
                }
            }
        }

        // 2. Rendezvous with an already-waiting guest writer.
        if let Some(writer) = pair.pending_write.take() {
            let elem_ty = pair.elem_ty.clone();
            let mut deferred = Vec::new();
            let count = transfer_stream_items(elem_ty.as_ref(), &writer, &buf, &mut deferred)?;
            let write_ws = pair.write_ws;
            let writable_h = pair.writable_h;
            for item in deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                write_ws,
                WaitEvent {
                    code: EVENT_STREAM_WRITE,
                    handle: writable_h,
                    payload: pack_stream_result(RETURN_COMPLETED, count),
                },
            );
            return Ok(pack_stream_result(RETURN_COMPLETED, count));
        }

        // 3. Peer already dropped.
        if pair.writable_dropped {
            return Ok(pack_stream_result(RETURN_DROPPED, 0));
        }

        // 4. Otherwise block until a writer arrives or drops.
        pair.pending_read = Some(buf);
        Ok(BLOCKED)
    }

    pub fn stream_write(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_write.is_some() {
            return Err(format!("concurrent stream.write on handle {handle}"));
        }

        if let Some(reader) = pair.pending_read.take() {
            let elem_ty = pair.elem_ty.clone();
            let mut deferred = Vec::new();
            let count = transfer_stream_items(elem_ty.as_ref(), &buf, &reader, &mut deferred)?;
            let read_ws = pair.read_ws;
            let readable_h = pair.readable_h;
            for item in deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                read_ws,
                WaitEvent {
                    code: EVENT_STREAM_READ,
                    handle: readable_h,
                    payload: pack_stream_result(RETURN_COMPLETED, count),
                },
            );
            Ok(pack_stream_result(RETURN_COMPLETED, count))
        } else if pair.readable_dropped {
            Ok(pack_stream_result(RETURN_DROPPED, 0))
        } else {
            pair.pending_write = Some(buf);
            Ok(BLOCKED)
        }
    }

    pub fn stream_cancel_read(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_read.take().is_some() {
            Ok(pack_stream_result(RETURN_CANCELLED, 0))
        } else if let Some(ev) = pair.read_event.take() {
            Ok(ev)
        } else {
            Ok(pack_stream_result(RETURN_CANCELLED, 0))
        }
    }

    pub fn stream_cancel_write(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_write.take().is_some() {
            Ok(pack_stream_result(RETURN_CANCELLED, 0))
        } else if let Some(ev) = pair.write_event.take() {
            Ok(ev)
        } else {
            Ok(pack_stream_result(RETURN_CANCELLED, 0))
        }
    }

    pub fn stream_drop_readable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            self.stream_end_to_pair.insert(handle, (pair_id, false));
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let (read_ws, wake_writer, should_remove) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            pair.readable_dropped = true;
            pair.pending_read = None;
            let wake = if pair.pending_write.take().is_some() {
                Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(RETURN_DROPPED, 0),
                    },
                ))
            } else {
                None
            };
            (pair.read_ws.take(), wake, pair.writable_dropped)
        };
        self.detach_from_waitable_set(read_ws, handle);
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.streams.remove(&pair_id);
        }
        Ok(())
    }

    pub fn stream_drop_writable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            self.stream_end_to_pair.insert(handle, (pair_id, true));
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let (write_ws, wake_reader, should_remove) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            pair.writable_dropped = true;
            pair.pending_write = None;
            let wake = if pair.pending_read.take().is_some() {
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_STREAM_READ,
                        handle: pair.readable_h,
                        payload: pack_stream_result(RETURN_DROPPED, 0),
                    },
                ))
            } else {
                None
            };
            let remove =
                pair.readable_dropped || !self.stream_end_to_pair.contains_key(&pair.readable_h);
            (pair.write_ws.take(), wake, remove)
        };
        self.detach_from_waitable_set(write_ws, handle);
        if let Some((ws, ev)) = wake_reader {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.streams.remove(&pair_id);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Futures (`future<T?>`)
    // -----------------------------------------------------------------------

    pub fn future_new(&mut self, elem_ty: Option<ResolvedType>) -> Result<(u32, u32), String> {
        let readable_h = self.alloc_handle()?;
        let writable_h = self.alloc_handle()?;
        let pair_id = readable_h;
        self.futures.insert(
            pair_id,
            FuturePair {
                readable_h,
                writable_h,
                elem_ty,
                readable_dropped: false,
                writable_dropped: false,
                completed: false,
                pending_read: None,
                pending_write: None,
                host_value: None,
                read_ws: None,
                write_ws: None,
                read_event: None,
                write_event: None,
            },
        );
        self.future_end_to_pair.insert(readable_h, (pair_id, true));
        self.future_end_to_pair.insert(writable_h, (pair_id, false));
        Ok((readable_h, writable_h))
    }

    /// Creates a host-backed readable future (either already resolved or pending).
    pub fn future_from_host(
        &mut self,
        elem_ty: Option<ResolvedType>,
        initial_val: Option<Option<CanonVal>>,
    ) -> Result<u32, String> {
        let (rh, wh) = self.future_new(elem_ty)?;
        if let Some(pair) = self.futures.get_mut(&rh) {
            pair.host_value = initial_val;
        }
        self.future_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Resolves a host-backed readable future, waking any waiting reader immediately.
    pub fn resolve_host_future(
        &mut self,
        readable_h: u32,
        val: Option<CanonVal>,
    ) -> Result<(), String> {
        let Some(&(pair_id, true)) = self.future_end_to_pair.get(&readable_h) else {
            return Ok(());
        };
        let mut deferred_item: Option<DeferredLowerResult> = None;
        let wake = {
            let Some(pair) = self.futures.get_mut(&pair_id) else {
                return Ok(());
            };
            if pair.completed || pair.readable_dropped {
                return Ok(());
            }
            if let Some(reader) = pair.pending_read.take() {
                if let (Some(ty), Some(v)) = (pair.elem_ty.as_ref(), val) {
                    let (_, align) = size_align(ty)?;
                    if !reader.ptr.is_multiple_of(align) {
                        return Err("misaligned future.read destination pointer".to_owned());
                    }
                    deferred_item = Some(DeferredLowerResult {
                        sink: CallerResultSink {
                            mem_id: reader.mem_id,
                            realloc_slot: reader.realloc_slot,
                            encoding: reader.encoding,
                            retptr: reader.ptr,
                            result_ty: Some(ty.clone()),
                        },
                        val: v,
                    });
                }
                pair.completed = true;
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_READ,
                        handle: readable_h,
                        payload: RETURN_COMPLETED,
                    },
                ))
            } else {
                pair.host_value = Some(val);
                None
            }
        };
        if let Some(item) = deferred_item {
            self.deferred_lowers.push_back(item);
        }
        if let Some((ws, ev)) = wake {
            self.emit_waitable_event(ws, ev);
        }
        Ok(())
    }

    pub fn future_read(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        self.future_read_typed(handle, buf, None)
    }

    pub fn future_read_typed(
        &mut self,
        handle: u32,
        buf: GuestIoBuf,
        reader_elem_ty: Option<&ResolvedType>,
    ) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.completed {
            return Err(format!("future.read on already-completed handle {handle}"));
        }
        if pair.pending_read.is_some() {
            return Err(format!("concurrent future.read on handle {handle}"));
        }

        // 1. Pre-resolved host value.
        if pair.host_value.is_some() {
            let ty_opt = reader_elem_ty.or(pair.elem_ty.as_ref()).cloned();
            if let Some(ref ty) = ty_opt {
                let (_, align) = size_align(ty)?;
                if !buf.ptr.is_multiple_of(align) {
                    return Err("misaligned future.read destination pointer".to_owned());
                }
            }
            let val_opt = pair.host_value.take().unwrap();
            pair.completed = true;
            if let (Some(ty), Some(v)) = (ty_opt, val_opt) {
                self.deferred_lowers.push_back(DeferredLowerResult {
                    sink: CallerResultSink {
                        mem_id: buf.mem_id,
                        realloc_slot: buf.realloc_slot,
                        encoding: buf.encoding,
                        retptr: buf.ptr,
                        result_ty: Some(ty),
                    },
                    val: v,
                });
            }
            return Ok(RETURN_COMPLETED);
        }

        // 2. Rendezvous with an already-waiting guest writer.
        if let Some(writer) = pair.pending_write.take() {
            let elem_ty = pair.elem_ty.clone();
            let deferred = transfer_future_item(elem_ty.as_ref(), &writer, &buf)?;
            pair.completed = true;
            let write_ws = pair.write_ws;
            let writable_h = pair.writable_h;
            if let Some(item) = deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                write_ws,
                WaitEvent {
                    code: EVENT_FUTURE_WRITE,
                    handle: writable_h,
                    payload: RETURN_COMPLETED,
                },
            );
            return Ok(RETURN_COMPLETED);
        }

        if pair.writable_dropped {
            return Ok(RETURN_DROPPED);
        }

        pair.pending_read = Some(buf);
        Ok(BLOCKED)
    }

    pub fn future_write(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.completed {
            return Err(format!("future.write on already-completed handle {handle}"));
        }
        if pair.pending_write.is_some() {
            return Err(format!("concurrent future.write on handle {handle}"));
        }

        if let Some(reader) = pair.pending_read.take() {
            let elem_ty = pair.elem_ty.clone();
            let deferred = transfer_future_item(elem_ty.as_ref(), &buf, &reader)?;
            pair.completed = true;
            let read_ws = pair.read_ws;
            let readable_h = pair.readable_h;
            if let Some(item) = deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                read_ws,
                WaitEvent {
                    code: EVENT_FUTURE_READ,
                    handle: readable_h,
                    payload: RETURN_COMPLETED,
                },
            );
            return Ok(RETURN_COMPLETED);
        }

        if pair.readable_dropped {
            return Ok(RETURN_DROPPED);
        }

        pair.pending_write = Some(buf);
        Ok(BLOCKED)
    }

    pub fn future_cancel_read(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.pending_read.take().is_some() {
            Ok(RETURN_CANCELLED)
        } else if let Some(ev) = pair.read_event.take() {
            Ok(ev)
        } else {
            Ok(RETURN_CANCELLED)
        }
    }

    pub fn future_cancel_write(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.pending_write.take().is_some() {
            Ok(RETURN_CANCELLED)
        } else if let Some(ev) = pair.write_event.take() {
            Ok(ev)
        } else {
            Ok(RETURN_CANCELLED)
        }
    }

    pub fn future_drop_readable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .future_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            self.future_end_to_pair.insert(handle, (pair_id, false));
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let (read_ws, wake_writer, should_remove) = {
            let pair = self
                .futures
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing future {pair_id}"))?;
            pair.readable_dropped = true;
            pair.pending_read = None;
            let wake = if pair.pending_write.take().is_some() {
                Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_WRITE,
                        handle: pair.writable_h,
                        payload: RETURN_DROPPED,
                    },
                ))
            } else {
                None
            };
            let remove =
                pair.writable_dropped || !self.future_end_to_pair.contains_key(&pair.writable_h);
            (pair.read_ws.take(), wake, remove)
        };
        self.detach_from_waitable_set(read_ws, handle);
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.futures.remove(&pair_id);
        }
        Ok(())
    }

    pub fn future_drop_writable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .future_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            self.future_end_to_pair.insert(handle, (pair_id, true));
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let (write_ws, wake_reader, should_remove) = {
            let pair = self
                .futures
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing future {pair_id}"))?;
            pair.writable_dropped = true;
            pair.pending_write = None;
            let wake = if pair.pending_read.take().is_some() {
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_READ,
                        handle: pair.readable_h,
                        payload: RETURN_DROPPED,
                    },
                ))
            } else {
                None
            };
            (pair.write_ws.take(), wake, pair.readable_dropped)
        };
        self.detach_from_waitable_set(write_ws, handle);
        if let Some((ws, ev)) = wake_reader {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.futures.remove(&pair_id);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Tasks & Subtasks
    // -----------------------------------------------------------------------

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
                returned: false,
                return_val: None,
                cancel_requested: false,
                cancelled: false,
                exited: false,
                parent_subtask: subtask_h,
                caller_sink,
                borrowed_handles: Vec::new(),
                notified_started: initial_subtask_state == SUBTASK_STARTED,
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
        for cqe in &cqes[..(n as usize).min(cqes.len())] {
            self.process_ring_cqe(*cqe)?;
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
            self.process_ring_cqe(*cqe)?;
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
            self.process_ring_cqe(*cqe)?;
        }
        Ok(ud)
    }

    pub fn task_return(&mut self, val: Option<CanonVal>) -> Result<(), String> {
        let tid = self
            .current_task_id()
            .ok_or_else(|| "task.return called outside an async task".to_owned())?;
        let (parent_sub, sink) = {
            let task = self
                .tasks
                .get_mut(&tid)
                .ok_or_else(|| format!("missing active task {tid}"))?;
            if task.returned {
                return Err("task.return called more than once for the same task".to_owned());
            }
            task.returned = true;
            task.return_val = val.clone();
            (task.parent_subtask, task.caller_sink.clone())
        };

        if let (Some(s), Some(v)) = (sink, val) {
            self.deferred_lowers
                .push_back(DeferredLowerResult { sink: s, val: v });
        }

        if let Some(sub_h) = parent_sub {
            self.transition_subtask(sub_h, SUBTASK_RETURNED);
        }
        Ok(())
    }

    pub fn task_cancel(&mut self) -> Result<(), String> {
        let tid = self
            .current_task_id()
            .ok_or_else(|| "task.cancel called outside an async task".to_owned())?;
        let parent_sub = {
            let task = self
                .tasks
                .get_mut(&tid)
                .ok_or_else(|| format!("missing active task {tid}"))?;
            if task.returned || task.cancelled {
                return Err("task.cancel called after task already returned/cancelled".to_owned());
            }
            task.cancelled = true;
            task.returned = true;
            task.parent_subtask
        };
        if let Some(sub_h) = parent_sub {
            self.transition_subtask(sub_h, SUBTASK_RETURN_CANCELLED);
        }
        Ok(())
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

    pub fn subtask_cancel(&mut self, sub_h: u32, is_async: bool) -> Result<u32, String> {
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
            return Ok(cur_state);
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
            return Ok(SUBTASK_RETURN_CANCELLED);
        }
        if let Some(tid) = child_tid {
            if cur_state == SUBTASK_STARTING {
                if let Some(t) = self.tasks.get_mut(&tid) {
                    t.exited = true;
                    t.cancelled = true;
                }
                if let Some(sub) = self.subtasks.get_mut(&sub_h) {
                    sub.state = SUBTASK_START_CANCELLED;
                }
                return Ok(SUBTASK_START_CANCELLED);
            }
            if let Some(t) = self.tasks.get_mut(&tid) {
                t.cancel_requested = true;
                if matches!(
                    t.wait_state,
                    TaskWaitState::WaitingSet(_) | TaskWaitState::PollingSet(_)
                ) {
                    self.enqueue_task(tid);
                }
            }
            if is_async {
                return Ok(BLOCKED);
            }
            return Ok(BLOCKED);
        }
        Ok(SUBTASK_RETURN_CANCELLED)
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
            if t.exited {
                self.tasks.remove(&tid);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Kernel `sho.ring_enter` polling & completion dispatch
    // -----------------------------------------------------------------------

    /// Polls or blocks on `sho.ring_enter` for pending host async operations.
    pub fn poll_ring(&mut self, block: bool) -> Result<bool, String> {
        let stashed = crate::host::drain_stashed_cqes();
        if !stashed.is_empty() {
            for cqe in stashed {
                self.process_ring_cqe(cqe)?;
            }
            return Ok(true);
        }
        if self.pending_ring_ops.is_empty() {
            return Ok(false);
        }
        let mut cqes = [GuestCqe::default(); 32];
        let min_complete = u32::from(block);
        let n = ring_enter(&[], &mut cqes, min_complete);
        if n < 0 {
            return Err(format!("async ring_enter failed ({n})"));
        }
        let count = (n as usize).min(cqes.len());
        for cqe in &cqes[..count] {
            self.process_ring_cqe(*cqe)?;
        }
        Ok(count > 0)
    }

    pub fn process_ring_cqe(&mut self, cqe: GuestCqe) -> Result<(), String> {
        let Some(op) = self.pending_ring_ops.remove(&cqe.user_data) else {
            return Ok(());
        };
        match op {
            PendingRingOp::SubtaskTimeout { subtask_handle } => {
                if let Some(sub) = self.subtasks.get_mut(&subtask_handle) {
                    sub.ring_user_data = None;
                }
                self.transition_subtask(subtask_handle, SUBTASK_RETURNED);
            }
            PendingRingOp::SubtaskIoPoll {
                subtask_handle,
                on_ready,
            } => {
                let result_val = match on_ready {
                    HostPollAction::TcpConnect { sock_cap } => {
                        let mut err_buf = [0u8; 4];
                        let so_cqe = crate::host::ring_submit_one(GuestSqe {
                            opcode: crate::host::OP_NET_SOCKOPT,
                            flags: crate::host::NET_SOCKOPT_GET,
                            handle: sock_cap,
                            ptr: err_buf.as_mut_ptr() as u32,
                            len: 4,
                            arg: crate::host::NET_OPT_SO_ERROR,
                            user_data: 0,
                        });
                        let so_err = if so_cqe.status == RING_OK {
                            i32::from_le_bytes(err_buf)
                        } else {
                            so_cqe.aux as i32
                        };
                        if so_err == 0 && cqe.status >= 0 {
                            CanonVal::Result(Ok(None))
                        } else {
                            let code =
                                crate::sockets::linux_errno_to_sock_error(so_err.max(1) as u32);
                            CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(u32::from(code))))))
                        }
                    }
                };
                let sink = self.subtasks.get_mut(&subtask_handle).and_then(|s| {
                    s.ring_user_data = None;
                    s.host_result = Some(result_val.clone());
                    s.caller_sink.clone()
                });
                if let Some(s) = sink {
                    self.deferred_lowers.push_back(DeferredLowerResult {
                        sink: s,
                        val: result_val,
                    });
                }
                self.transition_subtask(subtask_handle, SUBTASK_RETURNED);
            }
            PendingRingOp::HttpListenerPoll { .. } => {
                self.http_listener_ready = true;
            }
        }
        Ok(())
    }

    /// Cancels all in-flight kernel ring ops when tearing down the runtime.
    pub fn cancel_all_ring_ops(&mut self) {
        let uds: Vec<u64> = self.pending_ring_ops.keys().copied().collect();
        self.pending_ring_ops.clear();
        for ud in uds {
            let _ = crate::host::ring_submit_one(GuestSqe {
                opcode: OP_CANCEL,
                arg: ud,
                ..GuestSqe::default()
            });
        }
    }
}

/// Transfers `min(reader.len, writer.len)` items between two guest memories,
/// deferring typed Canonical ABI lowers into `deferred` so `realloc` runs
/// outside `ACTIVE`'s `RefCell` borrow.
fn transfer_stream_items(
    elem_ty: Option<&ResolvedType>,
    writer: &GuestIoBuf,
    reader: &GuestIoBuf,
    deferred: &mut Vec<DeferredLowerResult>,
) -> Result<u32, String> {
    let count = reader.len.min(writer.len).min(MAX_PACKED_28BIT);
    if count == 0 {
        return Ok(0);
    }
    let Some(ty) = elem_ty else {
        // Unit stream (`stream`): synchronization count only, zero bytes copied.
        return Ok(count);
    };

    // Fast bulk-byte path for `stream<u8>`.
    if matches!(ty, ResolvedType::Prim(PlanPrim::U8)) {
        let src_mem = writer
            .mem_id
            .ok_or_else(|| "stream.write requires memory option".to_owned())?;
        let dst_mem = reader
            .mem_id
            .ok_or_else(|| "stream.read requires memory option".to_owned())?;
        let total = count as usize;
        let mut copied = 0usize;
        let mut tmp = vec![0u8; total.min(STREAM_COPY_CHUNK)];
        while copied < total {
            let chunk_len = (total - copied).min(tmp.len());
            let sp = writer
                .ptr
                .checked_add(copied as u32)
                .ok_or("stream.write pointer overflow")?;
            let dp = reader
                .ptr
                .checked_add(copied as u32)
                .ok_or("stream.read pointer overflow")?;
            if !guest_mem_read(src_mem, sp, &mut tmp[..chunk_len]) {
                return Err("guest memory read fault in stream<u8> copy".to_owned());
            }
            if !guest_mem_write(dst_mem, dp, &tmp[..chunk_len]) {
                return Err("guest memory write fault in stream<u8> copy".to_owned());
            }
            copied += chunk_len;
        }
        return Ok(count);
    }

    // General Canonical ABI element lift + deferred lower.
    let (elem_sz, elem_align) = size_align(ty)?;
    if elem_sz == 0 {
        // Zero-sized Canonical ABI type carries no payload bytes; O(1) transfer.
        return Ok(count);
    }
    if !writer.ptr.is_multiple_of(elem_align) || !reader.ptr.is_multiple_of(elem_align) {
        return Err("misaligned stream buffer pointer".to_owned());
    }
    let lift_ctx = LiftCtx {
        mem_id: writer.mem_id,
        encoding: writer.encoding,
    };
    let mut budget = 16 * 1024 * 1024usize;
    for i in 0..count {
        let off = i
            .checked_mul(elem_sz)
            .ok_or("stream element offset overflow")?;
        let sp = writer
            .ptr
            .checked_add(off)
            .ok_or("stream.write pointer overflow")?;
        let dp = reader
            .ptr
            .checked_add(off)
            .ok_or("stream.read pointer overflow")?;
        let val = lift_value_from_mem(lift_ctx, ty, sp, 0, &mut budget)?;
        deferred.push(DeferredLowerResult {
            sink: CallerResultSink {
                mem_id: reader.mem_id,
                realloc_slot: reader.realloc_slot,
                encoding: reader.encoding,
                retptr: dp,
                result_ty: Some(ty.clone()),
            },
            val,
        });
    }
    Ok(count)
}

/// Transfers one item between a guest future writer and guest future reader,
/// returning a deferred lower executed outside `ACTIVE`'s `RefCell` borrow.
fn transfer_future_item(
    elem_ty: Option<&ResolvedType>,
    writer: &GuestIoBuf,
    reader: &GuestIoBuf,
) -> Result<Option<DeferredLowerResult>, String> {
    let Some(ty) = elem_ty else {
        return Ok(None);
    };
    let (elem_sz, elem_align) = size_align(ty)?;
    if elem_sz == 0 {
        return Ok(None);
    }
    if !writer.ptr.is_multiple_of(elem_align) || !reader.ptr.is_multiple_of(elem_align) {
        return Err("misaligned future buffer pointer".to_owned());
    }
    let lift_ctx = LiftCtx {
        mem_id: writer.mem_id,
        encoding: writer.encoding,
    };
    let mut budget = 16 * 1024 * 1024usize;
    let val = lift_value_from_mem(lift_ctx, ty, writer.ptr, 0, &mut budget)?;
    Ok(Some(DeferredLowerResult {
        sink: CallerResultSink {
            mem_id: reader.mem_id,
            realloc_slot: reader.realloc_slot,
            encoding: reader.encoding,
            retptr: reader.ptr,
            result_ty: Some(ty.clone()),
        },
        val,
    }))
}

/// Encodes `msg` into guest memory via `realloc` and writes `(ptr, len)` at `retptr`.
pub fn lower_error_context_debug_message(
    mem_id: u32,
    realloc_slot: Option<u32>,
    encoding: StringEncoding,
    retptr: u32,
    msg: &str,
) -> Result<(), String> {
    let (ptr, len) = write_cabi_string(mem_id, realloc_slot, encoding, msg)?;
    let mut pair = [0u8; 8];
    pair[0..4].copy_from_slice(&ptr.to_le_bytes());
    pair[4..8].copy_from_slice(&len.to_le_bytes());
    if !guest_mem_write(mem_id, retptr, &pair) {
        return Err("guest memory write fault in error-context.debug-message".to_owned());
    }
    Ok(())
}

/// Flushes a deferred [`DeferredLowerResult`] outside any `RefCell` borrow.
pub fn execute_deferred_lower(item: &DeferredLowerResult) -> Result<(), String> {
    let Some(ty) = item.sink.result_ty.as_ref() else {
        return Ok(());
    };
    let lctx = LowerCtx {
        mem_id: item.sink.mem_id,
        realloc_slot: item.sink.realloc_slot,
        encoding: item.sink.encoding,
    };
    lower_value_to_mem(lctx, ty, &item.val, item.sink.retptr, 0)
}
