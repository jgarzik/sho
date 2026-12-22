//! Component Model Async ABI runtime (`streams`, `futures`, `error-context`,
//! `waitable-set`, `subtask`, `backpressure`, `context`, and cooperative
//! callback + stackful sub-fiber scheduling) over `sho.ring_enter`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::canon::{CanonVal, LowerCtx, ResolvedFuncType, ResolvedType, lower_value_to_mem};
use crate::plan::StringEncoding;
use crate::resources::PendingHttpRequest;

mod futures;
mod host_streams;
mod http_client;
mod ring_poll;
mod streams;
mod tasks;
mod waitables;

pub use http_client::AsyncHttpClientOp;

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

pub(super) const MAX_ASYNC_HANDLES: usize = 16_384;
pub(super) const MAX_PACKED_28BIT: u32 = 0x0FFF_FFFF;
pub(super) const MAX_ERROR_CONTEXTS: usize = 4_096;
pub(super) const MAX_TASKS: usize = 512;
pub(super) const MAX_CONTEXT_SLOTS: usize = 64;
pub(super) const STREAM_COPY_CHUNK: usize = 64 * 1024;
pub(super) const MAX_HOST_DRAIN_BYTES: usize = 32 * 1024 * 1024;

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

/// Error-code enum mapping for live host-backed WASI 0.3 streams/sinks.
#[derive(Clone, Copy, Debug)]
pub enum HostErrStyle {
    IoError,
    FsError,
    SockError,
}

/// Host-produced readable stream backing (used by WASI 0.3 `cli`, `fs`,
/// `sockets`, and `http`).
#[derive(Debug)]
pub enum HostStreamSource {
    /// In-memory byte queue with explicit EOF marker.
    Bytes { buf: VecDeque<u8>, eof: bool },
    /// Live incremental OS fd / socket / stdin byte stream driven on demand
    /// (plus kernel `OP_IO_POLL` readiness multiplexing for sockets & stdin).
    FdRead {
        fd_cap: u32,
        offset: Option<u64>,
        is_socket: bool,
        is_stream_fd: bool,
        done_future: Option<u32>,
        err_style: HostErrStyle,
        eof: bool,
    },
    /// Live incremental directory entry stream (`descriptor.read-directory`)
    /// refilling via `read_next_dir_batch` on demand with no entry cap.
    DirRead {
        fd_cap: u32,
        cookie: u64,
        buffered: VecDeque<CanonVal>,
        done_future: Option<u32>,
        eof: bool,
    },
    /// Live non-blocking TCP listener accept stream (`tcp-socket.listen`)
    /// driven via `OP_IO_POLL(IO_POLL_IN)` + `OP_NET_ACCEPT`.
    TcpAccept {
        listener_cap: u32,
        family: u8,
        eof: bool,
    },
}

/// Live host-side consumer attached to a guest-written `stream<u8>` until the
/// guest closes (drops) the writable end, then resolving `subtask_handle`.
#[derive(Debug)]
pub enum HostStreamConsumer {
    /// Streams all chunks to an open OS fd or TCP socket (`stdout`, `stderr`,
    /// `descriptor.{write,append}-via-stream`, `tcp-socket.send`).
    FdWrite {
        fd_cap: u32,
        offset: Option<u64>,
        append: bool,
        is_socket: bool,
        subtask_handle: u32,
        failed_errno: Option<u8>,
        err_style: HostErrStyle,
    },
    /// Accumulates outgoing `wasi:http/client@0.3.send` body chunks (bounded at
    /// `max_bytes`), executing the HTTP/1.1+TLS request once the stream closes.
    HttpClientSend {
        svc_handle: u32,
        pending: Box<PendingHttpRequest>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        body: Vec<u8>,
        max_bytes: usize,
        overflowed: bool,
        subtask_handle: u32,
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
    pub host_consumer: Option<HostStreamConsumer>,
    pub poll_ring_ud: Option<u64>,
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

/// Explicit lifecycle phase of an [`AsyncTask`], making invalid combinations
/// of started/returned/cancelled/exited states unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskPhase {
    /// Spawned under backpressure; parent subtask has not yet received
    /// `SUBTASK_STARTED`.
    Starting,
    /// Active task (or spawned without backpressure so caller already observed
    /// `SUBTASK_STARTED`).
    Running,
    /// Running with a pending cancellation delivery (`EVENT_TASK_CANCELLED`).
    CancelRequested,
    /// Task invoked `task.return` and is completing post-return execution.
    ReturnedRunning,
    /// Task invoked `task.cancel` and is completing post-cancel execution.
    CancelledRunning,
    /// Task finished executing (callback `EXIT`, stackful fiber finished, or
    /// cancelled before starting).
    Exited { returned_or_cancelled: bool },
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
    pub phase: TaskPhase,
    pub return_val: Option<CanonVal>,
    /// `true` for root component/server entry tasks whose return value is
    /// inspected by the host driver; `false` for child subtask tasks reaped
    /// automatically once both exited and detached from their parent subtask.
    pub is_root: bool,
    pub parent_subtask: Option<u32>,
    pub caller_sink: Option<CallerResultSink>,
    /// Borrowed resource guards held for the lifetime of this async task and
    /// released when the task exits (or is cancelled before exit).
    pub borrowed_handles: Vec<crate::canon::BorrowGuard>,
}

impl AsyncTask {
    #[inline]
    pub const fn is_exited(&self) -> bool {
        matches!(self.phase, TaskPhase::Exited { .. })
    }

    #[inline]
    pub const fn has_returned(&self) -> bool {
        matches!(
            self.phase,
            TaskPhase::ReturnedRunning
                | TaskPhase::CancelledRunning
                | TaskPhase::Exited {
                    returned_or_cancelled: true
                }
        )
    }

    #[inline]
    pub const fn has_pending_cancel(&self) -> bool {
        matches!(self.phase, TaskPhase::CancelRequested)
    }

    /// Transitions `Starting -> Running` and returns `true` when the parent
    /// subtask still needs a `SUBTASK_STARTED` notification.
    pub fn begin_start(&mut self) -> bool {
        if self.phase == TaskPhase::Starting {
            self.phase = TaskPhase::Running;
            true
        } else {
            false
        }
    }

    /// Records a cancellation request when the task is still running.
    pub fn request_cancel(&mut self) {
        if self.phase == TaskPhase::Running {
            self.phase = TaskPhase::CancelRequested;
        }
    }

    /// Clears a pending cancellation once `EVENT_TASK_CANCELLED` is delivered.
    pub fn consume_cancel_request(&mut self) {
        if self.phase == TaskPhase::CancelRequested {
            self.phase = TaskPhase::Running;
        }
    }

    /// Cancels a task before it ever entered guest code (`SUBTASK_STARTING`).
    pub fn cancel_before_start(&mut self) -> Vec<crate::canon::BorrowGuard> {
        self.phase = TaskPhase::Exited {
            returned_or_cancelled: true,
        };
        core::mem::take(&mut self.borrowed_handles)
    }

    /// Marks the task as having called `task.return`.
    pub fn mark_returned(
        &mut self,
        val: Option<CanonVal>,
    ) -> Result<Vec<crate::canon::BorrowGuard>, String> {
        if self.has_returned() || self.is_exited() {
            return Err("task.return called more than once for the same task".to_owned());
        }
        self.phase = TaskPhase::ReturnedRunning;
        self.return_val = val;
        Ok(core::mem::take(&mut self.borrowed_handles))
    }

    /// Marks the task as having called `task.cancel`.
    pub fn mark_cancelled(&mut self) -> Result<Vec<crate::canon::BorrowGuard>, String> {
        if self.has_returned() || self.is_exited() {
            return Err("task.cancel called after task already returned/cancelled".to_owned());
        }
        self.phase = TaskPhase::CancelledRunning;
        Ok(core::mem::take(&mut self.borrowed_handles))
    }

    /// Transitions the task to `Exited`, returning `(returned_or_cancelled, borrows)`.
    pub fn mark_exited(&mut self) -> (bool, Vec<crate::canon::BorrowGuard>) {
        let returned_or_cancelled = self.has_returned();
        self.phase = TaskPhase::Exited {
            returned_or_cancelled,
        };
        (
            returned_or_cancelled,
            core::mem::take(&mut self.borrowed_handles),
        )
    }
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
    /// `OP_IO_POLL(IO_POLL_IN)` wakeup for a live `HostStreamSource::FdRead`.
    StreamFdReadable { pair_id: u32 },
    /// `OP_IO_POLL(IO_POLL_IN)` wakeup for a live `HostStreamSource::TcpAccept`.
    StreamTcpAccept { pair_id: u32 },
    /// Non-blocking I/O step (`OP_DNS_RESOLVE`, `OP_NET_CONNECT`, `OP_IO_POLL`)
    /// for an in-flight WASI 0.3 outbound HTTP client subtask.
    HttpClientIo { subtask_handle: u32 },
    /// Timeout watchdog (`OP_TIMEOUT`) for an in-flight WASI 0.3 outbound HTTP subtask.
    HttpClientTimeout { subtask_handle: u32 },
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
    /// Active non-blocking WASI 0.3 outbound HTTP client operations keyed by subtask handle.
    pub http_client_ops: BTreeMap<u32, AsyncHttpClientOp>,
    /// Cancelled in-flight DNS output buffers kept alive until their late CQE settles.
    pub orphaned_dns_bufs: BTreeMap<u64, Box<[u8; 4096]>>,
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
            http_client_ops: BTreeMap::new(),
            orphaned_dns_bufs: BTreeMap::new(),
            deferred_lowers: VecDeque::new(),
            http_listener_ready: false,
        }
    }

    pub(super) fn is_handle_live(&self, h: u32) -> bool {
        self.waitable_sets.contains_key(&h)
            || self.stream_end_to_pair.contains_key(&h)
            || self.future_end_to_pair.contains_key(&h)
            || self.subtasks.contains_key(&h)
    }

    pub(super) fn alloc_handle(&mut self) -> Result<u32, String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canon::ResolvedFuncType;

    fn dummy_target() -> AsyncLiftedTarget {
        AsyncLiftedTarget {
            scope_idx: 0,
            core_func_slot: 1,
            callback_slot: Some(2),
            mem_id: Some(0),
            realloc_slot: None,
            post_return_slot: None,
            encoding: StringEncoding::Utf8,
            sig: ResolvedFuncType {
                is_async: true,
                params: Vec::new(),
                result: None,
            },
        }
    }

    #[test]
    fn task_phase_lifecycle_normal_return_and_double_return_rejection() {
        let mut st = AsyncState::new();
        let (tid, sub_h, state) = st
            .spawn_async_task(dummy_target(), Vec::new(), None, true)
            .unwrap();
        assert_eq!(state, SUBTASK_STARTED);
        let sub_h = sub_h.unwrap();
        let task = st.tasks.get_mut(&tid).unwrap();
        assert_eq!(task.phase, TaskPhase::Running);
        assert!(!task.begin_start()); // already started (no backpressure)
        assert!(!task.has_returned());
        assert!(!task.is_exited());

        st.active_task_stack.push(tid);
        st.task_return(Some(CanonVal::U32(7))).unwrap();
        assert_eq!(st.tasks[&tid].phase, TaskPhase::ReturnedRunning);
        assert!(st.tasks[&tid].has_returned());
        assert!(st.task_return(None).is_err());
        assert!(st.task_cancel().is_err());
        st.active_task_stack.pop();

        // Drop parent subtask before exit, then exit -> detached child reaped.
        st.subtask_drop(sub_h).unwrap();
        assert!(st.tasks.contains_key(&tid));
        let (returned, _) = st.tasks.get_mut(&tid).unwrap().mark_exited();
        assert!(returned);
        st.reap_if_detached(tid);
        assert!(!st.tasks.contains_key(&tid));
    }

    #[test]
    fn task_phase_backpressure_start_cancel_and_exit_without_return() {
        let mut st = AsyncState::new();
        st.backpressure_inc(0).unwrap();
        let (tid1, sub1, state1) = st
            .spawn_async_task(dummy_target(), Vec::new(), None, true)
            .unwrap();
        assert_eq!(state1, SUBTASK_STARTING);
        assert_eq!(st.tasks[&tid1].phase, TaskPhase::Starting);

        // Cancel before start transitions directly to Exited { returned_or_cancelled: true }.
        let (cstate, _) = st.subtask_cancel(sub1.unwrap()).unwrap();
        assert_eq!(cstate, SUBTASK_START_CANCELLED);
        assert_eq!(
            st.tasks[&tid1].phase,
            TaskPhase::Exited {
                returned_or_cancelled: true
            }
        );

        // Second task starts after backpressure clears, receives cancel request, then cancels.
        let (tid2, sub2, _) = st
            .spawn_async_task(dummy_target(), Vec::new(), None, true)
            .unwrap();
        st.backpressure_dec(0).unwrap();
        assert!(st.tasks.get_mut(&tid2).unwrap().begin_start());
        assert_eq!(st.tasks[&tid2].phase, TaskPhase::Running);
        st.transition_subtask(sub2.unwrap(), SUBTASK_STARTED);

        let (c2, _) = st.subtask_cancel(sub2.unwrap()).unwrap();
        assert_eq!(c2, BLOCKED);
        assert!(st.tasks[&tid2].has_pending_cancel());
        st.tasks.get_mut(&tid2).unwrap().consume_cancel_request();
        assert!(!st.tasks[&tid2].has_pending_cancel());

        // Exiting without task.return / task.cancel reports `returned_or_cancelled == false`.
        let (returned, _) = st.tasks.get_mut(&tid2).unwrap().mark_exited();
        assert!(!returned);
        assert_eq!(
            st.tasks[&tid2].phase,
            TaskPhase::Exited {
                returned_or_cancelled: false
            }
        );
    }
}
