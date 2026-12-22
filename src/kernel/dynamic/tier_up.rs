//! Thin `WASM_CTL_OPTIMIZE_MODULE{,_ASYNC}` CQE adapters delegating to
//! `Store`'s unified [`crate::runtime::tier::TierManager`].

use crate::kernel::{GuestCqe, GuestSqe, RING_EINVAL, RING_ELIMIT, RING_ENOENT};
use crate::runtime::{HostCaller, TierAsyncOutcome, TierSyncOutcome};
use crate::trap::Trap;

pub(super) fn handle_guest_wasm_ctl_optimize_async(
    caller: &mut HostCaller<'_>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let cqe = match caller.tier_optimize_module_async(sqe.handle)? {
        TierAsyncOutcome::NotFound => GuestCqe::err(sqe.user_data, RING_ENOENT),
        TierAsyncOutcome::Ineligible => GuestCqe::ok(sqe.user_data, 0),
        TierAsyncOutcome::Optimized => GuestCqe::ok(sqe.user_data, 1),
        TierAsyncOutcome::QueuedOrOptimizing => GuestCqe::ok(sqe.user_data, 2),
        TierAsyncOutcome::Busy => GuestCqe::ok(sqe.user_data, 3),
        TierAsyncOutcome::QuotaExceeded => GuestCqe::err(sqe.user_data, RING_ELIMIT),
    };
    Ok(cqe)
}

pub(super) fn handle_guest_wasm_ctl_optimize(
    caller: &mut HostCaller<'_>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let cqe = match caller.tier_optimize_module_sync(sqe.handle)? {
        TierSyncOutcome::NotFound => GuestCqe::err(sqe.user_data, RING_ENOENT),
        TierSyncOutcome::Ineligible => GuestCqe::ok(sqe.user_data, 0),
        TierSyncOutcome::Optimized => GuestCqe::ok(sqe.user_data, 1),
        TierSyncOutcome::QuotaExceeded => GuestCqe::err(sqe.user_data, RING_ELIMIT),
        TierSyncOutcome::Invalid => GuestCqe::err(sqe.user_data, RING_EINVAL),
    };
    Ok(cqe)
}
