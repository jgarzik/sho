//! Bounded cooperative sub-fibers (`WASM_CTL_FIBER_*`) for stackful
//! Component Model Async subtasks within a `shoken` domain.
//!
//! Each sub-fiber executes a validated dynamic `__indirect_function_table`
//! function on its own guard-page-protected [`FiberStack`], sharing the
//! domain's `Store`, fuel budget, and cancellation flag while isolating
//! `TrapFrame` recovery registers, `StackBounds`, and WasmGC `active_jit_chains`.

use super::dynamic::{DomainDynamicCodeState, decode_wire_val, encode_wire_val};
use super::io_ctx::read_guest_u32s;
use super::ring::validate_guest_range;
use super::{
    FIBER_STATUS_FINISHED, FIBER_STATUS_YIELDED, GuestCqe, GuestSqe, MAX_MODULE_CALL_ARGS,
    RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_ENOENT, RING_ETRAP,
};
use crate::fiber::{FiberStack, FiberStackPool, fiber_switch};
use crate::ipc::lock_unpoisoned;
use crate::runtime::{FiberExecSnapshot, Store};
use crate::runtime::{HostCaller, Val};
use crate::trap::{Trap, TrapCode};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubFiberState {
    Ready,
    Running,
    Suspended,
    Finished,
}

/// Heap-pinned cooperative sub-fiber owned by [`DomainDynamicCodeState`].
pub(super) struct SubFiberExec {
    stack: Option<FiberStack>,
    stack_pool: Arc<FiberStackPool>,
    state: SubFiberState,
    saved_rsp: usize,
    parent_rsp: usize,
    func_addr: u32,
    args: Vec<Val>,
    ret_count: usize,
    store_ptr: *mut Store,
    saved_ctx: Option<FiberExecSnapshot>,
    shadow_sp_global: Option<u32>,
    shadow_sp_val: i32,
    yield_payload: [u32; 4],
    resume_payload: [u32; 4],
    aborting: bool,
    outcome: Option<Result<Vec<Val>, Trap>>,
}

// SAFETY: A `SubFiberExec` is only accessed on the single worker thread
// currently running its owning domain (`DomainExec`), and `store_ptr` is
// cleared before yielding or parking the domain across workers.
unsafe impl Send for SubFiberExec {}

impl Drop for SubFiberExec {
    fn drop(&mut self) {
        if let Some(stack) = self.stack.take() {
            self.stack_pool.release(stack);
        }
    }
}

/// Heap-pinned raw owner for [`SubFiberExec`] (`Box::into_raw` + `Drop`),
/// preserving stable pointer provenance across `HashMap` moves and fiber
/// switches under Stacked/Tree Borrows (matching `RawDomainExec`).
pub(super) struct RawSubFiberExec(std::ptr::NonNull<SubFiberExec>);

// SAFETY: Same single-worker exclusive ownership invariant as `SubFiberExec`.
unsafe impl Send for RawSubFiberExec {}

impl RawSubFiberExec {
    fn new(val: SubFiberExec) -> Self {
        let ptr = Box::into_raw(Box::new(val));
        // SAFETY: `Box::into_raw` never returns null.
        Self(unsafe { std::ptr::NonNull::new_unchecked(ptr) })
    }

    #[inline]
    fn as_ptr(&self) -> *mut SubFiberExec {
        self.0.as_ptr()
    }
}

impl Drop for RawSubFiberExec {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `Box::into_raw` in `RawSubFiberExec::new`
        // and no fiber stack frame remains active on it when dropped.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}

#[inline(never)]
unsafe fn run_sub_fiber_body(sf_ptr: *mut SubFiberExec) {
    // SAFETY: While `SubFiberState::Running`, this sub-fiber has exclusive
    // access to its own fields and to `store_ptr` until it yields or exits.
    let (store_ptr, func_addr, args, ret_count) = unsafe {
        let store_ptr = (*sf_ptr).store_ptr;
        let func_addr = (*sf_ptr).func_addr;
        let args = std::mem::take(&mut (*sf_ptr).args);
        let ret_count = (*sf_ptr).ret_count;
        (store_ptr, func_addr, args, ret_count)
    };
    // SAFETY: `store_ptr` is the live domain `Store` exclusively owned by this worker fiber.
    let res = unsafe { (*store_ptr).exec_sub_fiber_func(func_addr, &args, ret_count) };
    // SAFETY: `sf_ptr` points to the heap-boxed `SubFiber` exclusively accessed by this active sub-fiber.
    unsafe {
        (*sf_ptr).outcome = Some(res);
        (*sf_ptr).state = SubFiberState::Finished;
        (*sf_ptr).store_ptr = std::ptr::null_mut();
    }
}

extern "C" fn sub_fiber_entry(arg: *mut u8) -> ! {
    let sf_ptr = arg.cast::<SubFiberExec>();
    // SAFETY: `sf_ptr` points to a heap-pinned `Box<SubFiberExec>` owned by
    // `DomainDynamicCodeState` for the entire lifetime of this stack.
    unsafe { run_sub_fiber_body(sf_ptr) };
    // SAFETY: Return permanently to parent's `parent_rsp`; never resumed again.
    unsafe {
        let mut dead_rsp = 0usize;
        fiber_switch(&raw mut dead_rsp, (*sf_ptr).parent_rsp);
    }
    unreachable!("finished sub-fiber resumed")
}

fn read_u32_quad(caller: &HostCaller<'_>, ptr: u32) -> Result<[u32; 4], i32> {
    let bytes = caller.read_bytes(ptr, 16).map_err(|_| RING_EFAULT)?;
    Ok([
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
    ])
}

fn write_u32_quad(caller: &mut HostCaller<'_>, ptr: u32, words: [u32; 4]) -> Result<(), i32> {
    let mut out = [0u8; 16];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    caller.write_bytes(ptr, &out).map_err(|_| RING_EFAULT)
}

pub(super) fn handle_wasm_ctl_fiber_spawn(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));
    let (max_fibers, live_fibers, stack_bytes, stack_pool) = {
        let dc = lock_unpoisoned(dynamic_code);
        (
            dc.fibers.max_fibers,
            dc.fibers.fibers.len(),
            dc.fibers.stack_bytes,
            Arc::clone(&dc.fibers.stack_pool),
        )
    };
    if live_fibers >= max_fibers {
        return err(RING_ELIMIT, 0);
    }

    let Some((func_addr, result_count)) = caller.resolve_caller_table_func(sqe.handle) else {
        return err(RING_ENOENT, 0);
    };

    let args = if sqe.len == 0 {
        Vec::new()
    } else {
        let buf_len = sqe.len as usize;
        if buf_len < 8 {
            return err(RING_EINVAL, 0);
        }
        if !validate_guest_range(caller, sqe.ptr, buf_len) {
            return err(RING_EFAULT, 0);
        }
        let Some([argc_u32, reserved]) = read_guest_u32s::<2>(caller, sqe.ptr) else {
            return err(RING_EFAULT, 0);
        };
        let argc = argc_u32 as usize;
        if reserved != 0 || argc > MAX_MODULE_CALL_ARGS {
            return err(RING_EINVAL, 0);
        }
        let Some(in_bytes) = argc.checked_mul(16).and_then(|n| n.checked_add(8)) else {
            return err(RING_EINVAL, 0);
        };
        if buf_len < in_bytes {
            return err(RING_EINVAL, 0);
        }
        let mut parsed = Vec::with_capacity(argc);
        if argc > 0 {
            let Some(args_ptr) = sqe.ptr.checked_add(8) else {
                return err(RING_EFAULT, 0);
            };
            let Ok(raw) = caller.read_bytes(args_ptr, argc * 16) else {
                return err(RING_EFAULT, 0);
            };
            for i in 0..argc {
                match decode_wire_val(caller, &raw[i * 16..(i + 1) * 16], None) {
                    Ok(v) => parsed.push(v),
                    Err(st) => return err(st, 0),
                }
            }
        }
        parsed
    };

    let validated_rets = match caller.validate_func_args_for_fiber(func_addr, &args) {
        Ok(rc) if rc == result_count => rc,
        _ => return err(RING_EINVAL, 0),
    };

    caller.consume_fuel(32u64.saturating_add(args.len() as u64))?;

    let shadow_sp_global = if sqe.arg != 0 {
        let Ok(sp) = u32::try_from(sqe.arg) else {
            return err(RING_EINVAL, 0);
        };
        if sp == 0 || !sp.is_multiple_of(16) {
            return err(RING_EINVAL, 0);
        }
        caller.caller_shadow_sp_global()
    } else {
        None
    };

    let stack = match stack_pool.acquire(stack_bytes) {
        Ok(s) => s,
        Err(_) => return err(RING_ELIMIT, 0),
    };

    let sf = RawSubFiberExec::new(SubFiberExec {
        stack: Some(stack),
        stack_pool,
        state: SubFiberState::Ready,
        saved_rsp: 0,
        parent_rsp: 0,
        func_addr,
        args,
        ret_count: validated_rets,
        store_ptr: std::ptr::null_mut(),
        saved_ctx: None,
        shadow_sp_global,
        shadow_sp_val: sqe.arg as u32 as i32,
        yield_payload: [0; 4],
        resume_payload: [0; 4],
        aborting: false,
        outcome: None,
    });
    let sf_raw = sf.as_ptr();
    // SAFETY: `sf_raw` is heap-pinned via `Box::into_raw` and uniquely owned here.
    unsafe {
        (*sf_raw).saved_rsp = (*sf_raw)
            .stack
            .as_mut()
            .expect("live sub-fiber stack")
            .init_frame(sub_fiber_entry, sf_raw.cast::<u8>());
    }

    let fiber_id = {
        let mut dc = lock_unpoisoned(dynamic_code);
        if dc.fibers.fibers.len() >= dc.fibers.max_fibers || dc.fibers.next_fiber_id == u32::MAX {
            return err(RING_ELIMIT, 0);
        }
        let id = dc.fibers.next_fiber_id;
        dc.fibers.next_fiber_id += 1;
        dc.fibers.fibers.insert(id, sf);
        id
    };

    Ok(GuestCqe::ok(sqe.user_data, fiber_id))
}

pub(super) fn handle_wasm_ctl_fiber_resume(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));
    let fiber_id = sqe.handle;
    let buf_len = sqe.len as usize;

    // Charge fuel BEFORE mutating sub-fiber state or `active_sub_fibers` so
    // `OutOfFuel` / `Cancelled` leaves the fiber cleanly in its prior state.
    caller.consume_fuel(8)?;

    let (sf_ptr, initial_state, ret_count, parent_key) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let parent_key = dc.fibers.active_stack.last().copied().unwrap_or(0);
        let Some(sf_raw) = dc.fibers.fibers.get(&fiber_id).map(RawSubFiberExec::as_ptr) else {
            return err(RING_ENOENT, 0);
        };
        // SAFETY: Domain runs single-threaded; `sf_raw` is pinned in `dc.fibers.fibers`.
        let (state, ret_count) = unsafe { ((*sf_raw).state, (*sf_raw).ret_count) };
        if !matches!(state, SubFiberState::Ready | SubFiberState::Suspended) {
            return err(RING_EINVAL, 0);
        }
        let needed = 16usize.max(8usize.saturating_add(ret_count.saturating_mul(16)));
        if buf_len < needed {
            return err(RING_EBUFFER_TOO_SMALL, needed as u32);
        }
        if !validate_guest_range(caller, sqe.ptr, buf_len) {
            return err(RING_EFAULT, 0);
        }
        let resume_payload = match read_u32_quad(caller, sqe.ptr) {
            Ok(w) => w,
            Err(st) => return err(st, 0),
        };
        // SAFETY: `sf_raw` is pinned in `dc.fibers.fibers`, verified `Ready` or `Suspended`
        // above, and the domain executes single-threaded with no concurrent sub-fiber access.
        unsafe {
            (*sf_raw).state = SubFiberState::Running;
            (*sf_raw).resume_payload = resume_payload;
        }
        dc.fibers.active_stack.push(fiber_id);
        (sf_raw, state, ret_count, parent_key)
    };

    let parent_snap = caller.snapshot_fiber_ctx();
    caller.suspend_active_jit_chain(parent_key);
    // SAFETY: `sf_ptr` is the live `SubFiber` being resumed exclusively on this worker thread.
    let shadow_sp_saved = unsafe { (*sf_ptr).shadow_sp_global }.map(|g| {
        let prev = caller.read_i32_global_raw(g);
        // SAFETY: `sf_ptr` is exclusively accessed by this resume transition before switching stacks.
        let child_sp = unsafe { (*sf_ptr).shadow_sp_val };
        caller.write_i32_global_raw(g, child_sp);
        (g, prev)
    });

    match initial_state {
        SubFiberState::Ready => {
            // SAFETY: `sf_ptr` is heap-pinned in `dc.fibers.fibers` and exclusively
            // owned by this resume call while in `SubFiberState::Running`.
            let bounds = unsafe {
                (*sf_ptr)
                    .stack
                    .as_ref()
                    .expect("live sub-fiber stack")
                    .bounds()
            };
            caller.enter_fresh_sub_fiber_ctx(bounds);
            caller.resume_active_jit_chain(fiber_id);
        }
        SubFiberState::Suspended => {
            // SAFETY: `sf_ptr` is exclusively owned by this resume transition on the worker thread.
            let child_snap = unsafe { (*sf_ptr).saved_ctx.take() }
                .expect("suspended sub-fiber must hold saved context");
            caller.restore_fiber_ctx(child_snap);
            caller.resume_active_jit_chain(fiber_id);
        }
        _ => unreachable!(),
    }

    // Derive `store_ptr` immediately before `fiber_switch` (after all `caller.*`
    // mutations) so its mutable provenance stays valid for the sub-fiber slice.
    let store_ptr: *mut Store = caller.store_mut();

    // SAFETY: Switch into `sf_ptr`'s pinned `FiberStack`. `store_ptr` stays
    // exclusively used by the sub-fiber until it yields or finishes.
    unsafe {
        (*sf_ptr).store_ptr = store_ptr;
        fiber_switch(&raw mut (*sf_ptr).parent_rsp, (*sf_ptr).saved_rsp);
    }

    {
        let mut dc = lock_unpoisoned(dynamic_code);
        let popped = dc.fibers.active_stack.pop();
        debug_assert_eq!(popped, Some(fiber_id));
    }

    caller.resume_active_jit_chain(parent_key);
    caller.restore_fiber_ctx(parent_snap);
    if let Some((g, prev)) = shadow_sp_saved {
        caller.write_i32_global_raw(g, prev);
    }

    // SAFETY: Sub-fiber is no longer running (`Suspended` or `Finished`).
    let post_state = unsafe { (*sf_ptr).state };
    match post_state {
        SubFiberState::Suspended => {
            // SAFETY: Child sub-fiber has yielded back to this parent and is not running.
            let y = unsafe { (*sf_ptr).yield_payload };
            if let Err(st) = write_u32_quad(caller, sqe.ptr, y) {
                return err(st, 0);
            }
            Ok(GuestCqe::ok(sqe.user_data, FIBER_STATUS_YIELDED))
        }
        SubFiberState::Finished => {
            caller.drop_suspended_jit_chain(fiber_id);
            // SAFETY: Child sub-fiber has finished and is no longer executing.
            let outcome = unsafe { (*sf_ptr).outcome.take() }
                .unwrap_or_else(|| Err(Trap::HostError("missing sub-fiber outcome".to_owned())));
            match outcome {
                Ok(results) => {
                    debug_assert_eq!(results.len(), ret_count);
                    let mut out = Vec::with_capacity(8 + results.len() * 16);
                    out.extend_from_slice(&(results.len() as u32).to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    for val in results {
                        let slot = match encode_wire_val(caller, dynamic_code, val, None) {
                            Ok(s) => s,
                            Err(st) => return err(st, 0),
                        };
                        out.extend_from_slice(&slot);
                    }
                    if caller.write_bytes(sqe.ptr, &out).is_err() {
                        return err(RING_EFAULT, 0);
                    }
                    Ok(GuestCqe::ok(sqe.user_data, FIBER_STATUS_FINISHED))
                }
                Err(Trap::OutOfFuel) => {
                    caller.set_pending_trap(TrapCode::OutOfFuel);
                    Err(Trap::OutOfFuel)
                }
                Err(Trap::Cancelled) => {
                    caller.mark_cancelled();
                    caller.set_pending_trap(TrapCode::Cancelled);
                    Err(Trap::Cancelled)
                }
                Err(trap) if caller.is_cancelled() => {
                    caller.set_pending_trap(trap.code());
                    Err(trap)
                }
                Err(trap) => Ok(GuestCqe::new(sqe.user_data, RING_ETRAP, trap.code() as u32)),
            }
        }
        _ => err(RING_EINVAL, 0),
    }
}

pub(super) fn handle_wasm_ctl_fiber_yield(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));
    if (sqe.len as usize) < 16 {
        return err(RING_EINVAL, 0);
    }
    if !validate_guest_range(caller, sqe.ptr, 16) {
        return err(RING_EFAULT, 0);
    }
    let yield_payload = match read_u32_quad(caller, sqe.ptr) {
        Ok(w) => w,
        Err(st) => return err(st, 0),
    };

    let (fiber_id, sf_ptr, already_aborting) = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some(&fid) = dc.fibers.active_stack.last() else {
            return err(RING_EINVAL, 0);
        };
        let Some(sf_raw) = dc.fibers.fibers.get(&fid).map(RawSubFiberExec::as_ptr) else {
            return err(RING_ENOENT, 0);
        };
        // SAFETY: `sf_raw` is pinned and uniquely running on this worker.
        let aborting = unsafe { (*sf_raw).aborting };
        if !aborting {
            // SAFETY: `sf_raw` is the active sub-fiber currently executing on this worker thread.
            unsafe {
                (*sf_raw).yield_payload = yield_payload;
                (*sf_raw).state = SubFiberState::Suspended;
                (*sf_raw).store_ptr = std::ptr::null_mut();
            }
        }
        (fid, sf_raw, aborting)
    };
    if already_aborting {
        caller.set_pending_trap(TrapCode::Cancelled);
        return Err(Trap::Cancelled);
    }

    let child_snap = caller.snapshot_fiber_ctx();
    caller.suspend_active_jit_chain(fiber_id);
    // SAFETY: `sf_ptr` is exclusively accessed by this active sub-fiber before yielding.
    if let Some(g) = unsafe { (*sf_ptr).shadow_sp_global } {
        let sp_now = caller.read_i32_global_raw(g);
        // SAFETY: `sf_ptr` is exclusively accessed by this active sub-fiber before yielding.
        unsafe { (*sf_ptr).shadow_sp_val = sp_now };
    }
    // SAFETY: `sf_ptr` is exclusively accessed by this active sub-fiber.
    unsafe {
        (*sf_ptr).saved_ctx = Some(child_snap);
        fiber_switch(&raw mut (*sf_ptr).saved_rsp, (*sf_ptr).parent_rsp);
    }

    // Resumed! Check whether we were woken solely to unwind on drop/teardown.
    // SAFETY: Parent resumed this sub-fiber and transferred exclusive access back to us.
    let aborting = unsafe { (*sf_ptr).aborting };
    if aborting {
        caller.set_pending_trap(TrapCode::Cancelled);
        return Err(Trap::Cancelled);
    }

    // SAFETY: Parent wrote `resume_payload` before resuming this sub-fiber.
    let resume_payload = unsafe { (*sf_ptr).resume_payload };
    if let Err(st) = write_u32_quad(caller, sqe.ptr, resume_payload) {
        return err(st, 0);
    }
    Ok(GuestCqe::ok(sqe.user_data, 0))
}

fn unwind_suspended_sub_fiber_on_store(
    store: &mut Store,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    fiber_id: u32,
    sf_ptr: *mut SubFiberExec,
) {
    let parent_key = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let pk = dc.fibers.active_stack.last().copied().unwrap_or(0);
        dc.fibers.active_stack.push(fiber_id);
        pk
    };
    let parent_snap = store.snapshot_fiber_ctx();
    store.suspend_active_jit_chain(parent_key);
    // SAFETY: `sf_ptr` is a suspended sub-fiber being aborted exclusively on this worker thread.
    let shadow_sp_saved = unsafe { (*sf_ptr).shadow_sp_global }.map(|g| {
        let prev = store.read_i32_global_raw(g);
        // SAFETY: `sf_ptr` is exclusively accessed during abort unwind setup.
        let child_sp = unsafe { (*sf_ptr).shadow_sp_val };
        store.write_i32_global_raw(g, child_sp);
        (g, prev)
    });
    // SAFETY: `sf_ptr` is suspended and exclusively accessed during abort unwind.
    let child_snap =
        unsafe { (*sf_ptr).saved_ctx.take() }.expect("suspended sub-fiber must hold saved context");
    store.restore_fiber_ctx(child_snap);
    store.resume_active_jit_chain(fiber_id);
    let store_ptr: *mut Store = &raw mut *store;
    // SAFETY: Wake the suspended sub-fiber with `aborting = true`; its
    // `handle_wasm_ctl_fiber_yield` returns `Err(Trap::Cancelled)` (and rejects
    // any subsequent yield attempt while `aborting` is set), unwinding every
    // Rust frame cleanly until `sub_fiber_entry` marks `SubFiberState::Finished`.
    unsafe {
        (*sf_ptr).aborting = true;
        (*sf_ptr).state = SubFiberState::Running;
        (*sf_ptr).store_ptr = store_ptr;
        fiber_switch(&raw mut (*sf_ptr).parent_rsp, (*sf_ptr).saved_rsp);
        assert_eq!(
            (*sf_ptr).state,
            SubFiberState::Finished,
            "aborting sub-fiber must reach Finished before stack unmap"
        );
    }
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        let popped = dc.fibers.active_stack.pop();
        debug_assert_eq!(popped, Some(fiber_id));
    }
    store.drop_suspended_jit_chain(fiber_id);
    store.resume_active_jit_chain(parent_key);
    store.restore_fiber_ctx(parent_snap);
    if let Some((g, prev)) = shadow_sp_saved {
        store.write_i32_global_raw(g, prev);
    }
}

pub(super) fn handle_wasm_ctl_fiber_drop(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));
    let fiber_id = sqe.handle;
    let (needs_unwind, sf_ptr) = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some(sf_raw) = dc.fibers.fibers.get(&fiber_id).map(RawSubFiberExec::as_ptr) else {
            return err(RING_ENOENT, 0);
        };
        // SAFETY: `sf_raw` is pinned in `dc.fibers.fibers` on this single worker.
        let state = unsafe { (*sf_raw).state };
        if state == SubFiberState::Running {
            return err(RING_EINVAL, 0);
        }
        (state == SubFiberState::Suspended, sf_raw)
    };

    if needs_unwind {
        let store = caller.store_mut();
        unwind_suspended_sub_fiber_on_store(store, dynamic_code, fiber_id, sf_ptr);
    } else {
        caller.drop_suspended_jit_chain(fiber_id);
    }

    let removed = lock_unpoisoned(dynamic_code)
        .fibers
        .fibers
        .remove(&fiber_id);
    // Drop outside `dynamic_code` lock so stack scrubbing (`MADV_DONTNEED`) runs unlocked.
    drop(removed);
    Ok(GuestCqe::ok(sqe.user_data, 0))
}

/// Unwinds and frees any remaining cooperative sub-fibers when a domain exits
/// or is cancelled, while `store` is still live.
pub(super) fn abort_all_sub_fibers(
    store: &mut Store,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
) {
    let mut drained = Vec::new();
    loop {
        let next = {
            let mut dc = lock_unpoisoned(dynamic_code);
            let suspended_id = dc
                .fibers
                .fibers
                .iter()
                // SAFETY: `sub_fibers` mutex is held on the domain's single worker thread; reading `state` cannot race.
                .find(|(_, sf)| unsafe { (*sf.as_ptr()).state } == SubFiberState::Suspended)
                .map(|(&id, _)| id);
            match suspended_id {
                Some(id) => {
                    let sf_ptr = dc.fibers.fibers[&id].as_ptr();
                    Some((id, sf_ptr))
                }
                None => {
                    drained.extend(dc.fibers.fibers.drain().map(|(_, sf)| sf));
                    dc.fibers.active_stack.clear();
                    None
                }
            }
        };
        let Some((fid, sf_ptr)) = next else {
            break;
        };
        unwind_suspended_sub_fiber_on_store(store, dynamic_code, fid, sf_ptr);
        let removed = lock_unpoisoned(dynamic_code).fibers.fibers.remove(&fid);
        drop(removed);
    }
    drop(drained);
}
