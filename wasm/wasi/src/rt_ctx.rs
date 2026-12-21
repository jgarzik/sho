//! Scoped thread-local runtime context and RAII cleanup guard for `wasm32`
//! guest execution inside `shomado-wasi`.

use core::cell::RefCell;

use crate::async_abi::TaskExecMode;
use crate::component::ComponentRuntime;
use crate::host::fiber_drop;
use crate::preview1::WasiPreview1Ctx;

/// Active WASI guest runtime installed for the duration of a single `wasi_run`.
pub enum ActiveRuntime {
    None,
    Preview1(WasiPreview1Ctx),
    Component(Box<ComponentRuntime>),
}

thread_local! {
    static ACTIVE: RefCell<ActiveRuntime> = const { RefCell::new(ActiveRuntime::None) };
}

/// Cancels any outstanding async ring operations, drops live sub-fibers, and
/// drains stashed CQEs from the active component runtime (if any).
pub fn cleanup_async_runtime() {
    let fids: Vec<u32> = ACTIVE.with(|c| {
        let mut g = c.borrow_mut();
        let ActiveRuntime::Component(rt) = &mut *g else {
            return Vec::new();
        };
        rt.async_state.cancel_all_ring_ops();
        rt.async_state
            .tasks
            .values_mut()
            .filter_map(|t| match &mut t.mode {
                TaskExecMode::Stackful { fiber_id } => fiber_id.take(),
                _ => None,
            })
            .collect()
    });
    for fid in fids {
        fiber_drop(fid);
    }
    let _ = crate::host::drain_stashed_cqes();
}

/// RAII guard that installs an [`ActiveRuntime`] and guarantees async cleanup
/// plus clearing `ACTIVE = ActiveRuntime::None` on every return path.
pub struct ActiveRuntimeGuard;

impl ActiveRuntimeGuard {
    pub fn install(rt: ActiveRuntime) -> Self {
        ACTIVE.with(|c| *c.borrow_mut() = rt);
        Self
    }
}

impl Drop for ActiveRuntimeGuard {
    fn drop(&mut self) {
        cleanup_async_runtime();
        ACTIVE.with(|c| *c.borrow_mut() = ActiveRuntime::None);
    }
}

/// Borrows the active `ComponentRuntime` immutably.
pub fn with_component<R>(f: impl FnOnce(&ComponentRuntime) -> R) -> Result<R, String> {
    ACTIVE.with(|c| {
        let g = c.borrow();
        match &*g {
            ActiveRuntime::Component(rt) => Ok(f(rt)),
            _ => Err("component runtime unavailable".to_owned()),
        }
    })
}

/// Borrows the active `ComponentRuntime` mutably.
pub fn with_component_mut<R>(f: impl FnOnce(&mut ComponentRuntime) -> R) -> Result<R, String> {
    ACTIVE.with(|c| {
        let mut g = c.borrow_mut();
        match &mut *g {
            ActiveRuntime::Component(rt) => Ok(f(rt)),
            _ => Err("component runtime unavailable".to_owned()),
        }
    })
}

/// Non-panicking re-entrancy-checked mutable borrow of the active `ComponentRuntime`.
pub fn try_with_component_mut<R>(
    f: impl FnOnce(&mut ComponentRuntime) -> Result<R, String>,
) -> Result<R, String> {
    ACTIVE.with(|c| {
        let Ok(mut g) = c.try_borrow_mut() else {
            return Err("re-entrant component runtime borrow".to_owned());
        };
        match &mut *g {
            ActiveRuntime::Component(rt) => f(rt),
            _ => Err("component runtime unavailable".to_owned()),
        }
    })
}

/// Runs `f` if the active runtime is a `ComponentRuntime` and is not already borrowed.
pub fn try_with_component_mut_if_present(f: impl FnOnce(&mut ComponentRuntime)) {
    ACTIVE.with(|c| {
        if let Ok(mut g) = c.try_borrow_mut()
            && let ActiveRuntime::Component(rt) = &mut *g
        {
            f(rt);
        }
    });
}

/// Borrows the active `WasiPreview1Ctx` mutably (non-panicking).
pub fn try_with_preview1_mut<R>(f: impl FnOnce(&mut WasiPreview1Ctx) -> R) -> Option<R> {
    ACTIVE.with(|c| {
        let Ok(mut g) = c.try_borrow_mut() else {
            return None;
        };
        match &mut *g {
            ActiveRuntime::Preview1(ctx) => Some(f(ctx)),
            _ => None,
        }
    })
}

/// Reads the Preview1 `exit_code` if a Preview1 runtime is installed.
pub fn preview1_exit_code() -> Option<i32> {
    ACTIVE.with(|c| match &*c.borrow() {
        ActiveRuntime::Preview1(ctx) => ctx.exit_code,
        _ => None,
    })
}

/// Reads `(exit_code, trap_error)` from the active `ComponentRuntime`.
pub fn component_status() -> (Option<i32>, Option<String>) {
    ACTIVE.with(|c| match &*c.borrow() {
        ActiveRuntime::Component(rt) => (rt.exit_code, rt.trap_error.clone()),
        _ => (None, None),
    })
}
