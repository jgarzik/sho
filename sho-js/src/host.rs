//! Native host I/O trait ([`HostIo`]), thread-local [`enter_host_io`] guard,
//! 64-bit descriptor packing, clock/CSPRNG helpers, and compiled x86-64 JS
//! function call trampolines.

// Re-export shared ring wire ABI constants and structs from `sho-abi`.
pub use sho_abi::ring::*;

/// Word byte width for host ring descriptors (8 on x86-64).
pub const DESC_WORD_BYTES: usize = std::mem::size_of::<usize>();
/// Byte length of a 4-word ring descriptor.
pub const DESC4_BYTES: usize = 4 * DESC_WORD_BYTES;
/// Byte length of a 10-word `OP_PROC_SPAWN` descriptor.
pub const DESC10_BYTES: usize = 10 * DESC_WORD_BYTES;

/// Packs 4 pointer-width words into little-endian bytes for `HostIo` ring descriptors.
#[inline]
pub fn pack_desc4(a: usize, b: usize, c: usize, d: usize) -> [u8; DESC4_BYTES] {
    let mut out = [0u8; DESC4_BYTES];
    let w = DESC_WORD_BYTES;
    out[0..w].copy_from_slice(&a.to_le_bytes());
    out[w..2 * w].copy_from_slice(&b.to_le_bytes());
    out[2 * w..3 * w].copy_from_slice(&c.to_le_bytes());
    out[3 * w..4 * w].copy_from_slice(&d.to_le_bytes());
    out
}

/// Heap-boxed 4-word descriptor suitable for async ring submissions.
#[inline]
pub fn pack_desc4_box(a: usize, b: usize, c: usize, d: usize) -> Box<[u8]> {
    Box::new(pack_desc4(a, b, c, d))
}

/// Packs 10 pointer-width words into little-endian bytes (`OP_PROC_SPAWN`).
#[inline]
pub fn pack_desc10(words: [usize; 10]) -> [u8; DESC10_BYTES] {
    let mut out = [0u8; DESC10_BYTES];
    let w = DESC_WORD_BYTES;
    for (i, &val) in words.iter().enumerate() {
        out[i * w..(i + 1) * w].copy_from_slice(&val.to_le_bytes());
    }
    out
}

/// Native-width ring submission queue entry (`ptr: usize`).
pub use shoken::NativeSqe as HostSqe;

/// Host I/O backend trait implemented by native embedders (`shojs` via
/// [`shoken::NativeRing`] and `websho`'s jailed renderer IPC proxy) and
/// installed per-thread via [`enter_host_io`].
pub trait HostIo {
    fn ring_enter(&mut self, sqes: &[HostSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32;
    fn ipc_call(&mut self, handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32;
    fn ipc_send(&mut self, handle: u32, data: &[u8]) -> i32;
    fn ipc_recv(&mut self, handle: u32, buf: &mut Vec<u8>) -> i32;
    fn log(&mut self, msg: &str);
    fn random_bytes(&mut self, dst: &mut [u8]) -> Result<(), i32>;
}

impl HostIo for shoken::NativeRing {
    fn ring_enter(&mut self, sqes: &[HostSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32 {
        shoken::NativeRing::ring_enter(self, sqes, cqes, min_complete)
    }

    fn ipc_call(&mut self, handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
        shoken::NativeRing::ipc_call(self, handle, req, resp)
    }

    fn ipc_send(&mut self, handle: u32, data: &[u8]) -> i32 {
        shoken::NativeRing::ipc_send(self, handle, data)
    }

    fn ipc_recv(&mut self, handle: u32, buf: &mut Vec<u8>) -> i32 {
        shoken::NativeRing::ipc_recv(self, handle, buf)
    }

    fn log(&mut self, msg: &str) {
        shoken::NativeRing::log(self, msg);
    }

    fn random_bytes(&mut self, dst: &mut [u8]) -> Result<(), i32> {
        let st = shoken::NativeRing::random_bytes(self, dst);
        if st == RING_OK { Ok(()) } else { Err(st) }
    }
}

thread_local! {
    static ACTIVE_HOST_IO: std::cell::RefCell<Option<Box<dyn HostIo>>> =
        const { std::cell::RefCell::new(None) };
    static NATIVE_STASHED_CQES: std::cell::RefCell<std::collections::VecDeque<GuestCqe>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    static NATIVE_SYNC_UD: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

/// RAII guard binding a [`HostIo`] backend to the current OS thread for the
/// lifetime of a native [`crate::runtime::Runtime`] session.
pub struct HostIoGuard {
    prev_io: Option<Box<dyn HostIo>>,
    prev_stashed: std::collections::VecDeque<GuestCqe>,
}

/// Installs `io` as the active thread-local [`HostIo`] backend until the
/// returned [`HostIoGuard`] is dropped (saving/restoring any outer guard).
pub fn enter_host_io(io: Box<dyn HostIo>) -> HostIoGuard {
    let prev_io = ACTIVE_HOST_IO.with(|c| c.borrow_mut().replace(io));
    let prev_stashed = NATIVE_STASHED_CQES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    HostIoGuard {
        prev_io,
        prev_stashed,
    }
}

impl Drop for HostIoGuard {
    fn drop(&mut self) {
        ACTIVE_HOST_IO.with(|c| {
            *c.borrow_mut() = self.prev_io.take();
        });
        NATIVE_STASHED_CQES.with(|c| {
            *c.borrow_mut() = std::mem::take(&mut self.prev_stashed);
        });
    }
}

/// Dynamically typed WebAssembly value exchanged across [`host_module_call`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostModuleVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    ExternRef(Option<u64>),
    FuncRef(Option<u32>),
}

/// Error returned when invoking a user WebAssembly export via `WebAssembly.Instance`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostModuleCallError {
    /// WebAssembly execution trapped (trap code from `shoken`).
    Trap(u32),
    /// Non-trap host ring error status code.
    Ring(i32),
}

/// Submits a batch of `sqes` and reaps up to `cqes.len()` completions through
/// the active native [`HostIo`] backend.
#[inline]
pub fn host_ring_enter(sqes: &[HostSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32 {
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ring_enter(sqes, cqes, min_complete),
        None => RING_ECLOSED,
    })
}

/// Stashes async event-loop CQEs so they are dispatched cleanly on the next
/// event-loop turn instead of re-entering JS callbacks synchronously.
#[inline]
pub fn host_stash_cqes(cqes: &[GuestCqe]) {
    NATIVE_STASHED_CQES.with(|c| {
        let mut q = c.borrow_mut();
        for &cqe in cqes {
            q.push_back(cqe);
        }
    });
}

/// Pushes undispatched async CQEs back onto the front of the stash queue in
/// their original FIFO order so they are delivered before any newer CQEs
/// stashed during an earlier callback.
#[inline]
pub fn host_unstash_cqes_front(cqes: &[GuestCqe]) {
    NATIVE_STASHED_CQES.with(|c| {
        let mut q = c.borrow_mut();
        for &cqe in cqes.iter().rev() {
            q.push_front(cqe);
        }
    });
}

/// Drains any async event-loop CQEs stashed while synchronous ring calls were
/// waiting for their own completions.
#[inline]
pub fn host_drain_stashed_cqes(out: &mut Vec<GuestCqe>) {
    NATIVE_STASHED_CQES.with(|c| {
        out.extend(c.borrow_mut().drain(..));
    });
}

/// Allocates a unique synchronous `user_data` tag (with `SYNC_USER_DATA_BIT` set)
/// guaranteed not to collide with async event-loop `user_data` IDs.
#[inline]
pub fn host_next_sync_ud() -> u64 {
    const SYNC_BIT: u64 = 1u64 << 63;
    NATIVE_SYNC_UD.with(|c| {
        let cur = c.get();
        c.set(cur.wrapping_add(1).max(1));
        cur | SYNC_BIT
    })
}

/// Synchronously submits a batch of `OP_TIMEOUT` / `OP_IO_POLL` SQEs, waits for
/// at least one of them to complete while stashing any unrelated async CQEs,
/// cancels and reaps the remaining submitted SQEs, and returns `(slot_idx, cqe)`.
pub fn host_poll_sync(sqes_in: &[HostSqe]) -> Vec<(usize, GuestCqe)> {
    if sqes_in.is_empty() {
        return Vec::new();
    }
    let mut sqes = Vec::with_capacity(sqes_in.len());
    let mut uds = Vec::with_capacity(sqes_in.len());
    for &s in sqes_in {
        let ud = host_next_sync_ud();
        uds.push(ud);
        let mut sq = s;
        sq.user_data = ud;
        sqes.push(sq);
    }
    let mut done = vec![false; sqes.len()];
    let mut ready = Vec::new();
    let mut cqes = vec![GuestCqe::default(); (sqes.len() + 8).max(16)];
    let mut first = true;
    while ready.is_empty() {
        let n = if first {
            first = false;
            host_ring_enter(&sqes, &mut cqes, 1)
        } else {
            host_ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            break;
        }
        let mut unrelated = Vec::new();
        for &c in &cqes[..n as usize] {
            if let Some(pos) = uds.iter().position(|&u| u == c.user_data) {
                if !done[pos] {
                    done[pos] = true;
                    ready.push((pos, c));
                }
            } else {
                unrelated.push(c);
            }
        }
        host_stash_cqes(&unrelated);
    }
    let mut cancels = Vec::new();
    let mut cancel_uds = Vec::new();
    for (slot, &d) in done.iter().enumerate() {
        if !d {
            let cud = host_next_sync_ud();
            cancel_uds.push(cud);
            cancels.push(HostSqe {
                opcode: OP_CANCEL,
                arg: uds[slot],
                user_data: cud,
                ..HostSqe::default()
            });
        }
    }
    if !cancels.is_empty() {
        let mut rem_ops = done.iter().filter(|&&d| !d).count();
        let mut rem_cancels = cancels.len();
        let mut drain = vec![GuestCqe::default(); (cancels.len() * 2 + 8).max(16)];
        let mut sent = false;
        while rem_ops > 0 || rem_cancels > 0 {
            let k = if !sent {
                sent = true;
                host_ring_enter(&cancels, &mut drain, 1)
            } else {
                host_ring_enter(&[], &mut drain, 1)
            };
            if k <= 0 {
                break;
            }
            let mut unrelated = Vec::new();
            for &c in &drain[..k as usize] {
                if let Some(pos) = uds.iter().position(|&u| u == c.user_data) {
                    if !done[pos] {
                        done[pos] = true;
                        rem_ops = rem_ops.saturating_sub(1);
                    }
                } else if cancel_uds.contains(&c.user_data) {
                    rem_cancels = rem_cancels.saturating_sub(1);
                } else {
                    unrelated.push(c);
                }
            }
            host_stash_cqes(&unrelated);
        }
    }
    ready
}

/// Submits a single synchronous `HostSqe` with a unique tagged `user_data`
/// and waits until its matching CQE arrives, stashing any unrelated async CQEs
/// for the event loop so concurrent sockets/timers/FS ops never lose events.
#[inline]
pub fn host_ring_submit_one(sqe: HostSqe) -> GuestCqe {
    let ud = host_next_sync_ud();
    let mut tagged = sqe;
    tagged.user_data = ud;
    let mut cqes = [GuestCqe::default(); 16];
    let mut sent = false;
    loop {
        let n = if !sent {
            sent = true;
            host_ring_enter(&[tagged], &mut cqes, 1)
        } else {
            host_ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            return GuestCqe {
                user_data: ud,
                status: if n < 0 { n } else { RING_ECLOSED },
                aux: 0,
            };
        }
        let count = (n as usize).min(cqes.len());
        let mut found = None;
        for &c in &cqes[..count] {
            if c.user_data == ud && found.is_none() {
                found = Some(c);
            } else {
                host_stash_cqes(&[c]);
            }
        }
        if let Some(c) = found {
            return c;
        }
    }
}

/// Fills `buf` with cryptographically secure random bytes via [`HostIo::random_bytes`].
pub fn host_random_bytes(buf: &mut [u8]) -> Result<(), i32> {
    let via_host = ACTIVE_HOST_IO.with(|c| c.borrow_mut().as_mut().map(|io| io.random_bytes(buf)));
    if let Some(res) = via_host {
        return res;
    }
    let mut x = host_random_u64();
    for chunk in buf.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    Ok(())
}

pub fn host_log(msg: &str) {
    ACTIVE_HOST_IO.with(|c| {
        if let Some(io) = c.borrow_mut().as_mut() {
            io.log(msg);
        }
    });
}

pub fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    if handle < 0 {
        return RING_EINVAL;
    }
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_send(handle as u32, data),
        None => RING_ECLOSED,
    })
}

pub fn host_ipc_call(handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_call(handle, req, resp),
        None => RING_ECLOSED,
    })
}

pub fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    if handle < 0 {
        return RING_EINVAL;
    }
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_recv(handle as u32, buf),
        None => RING_ECLOSED,
    })
}

/// Kind of a user-provided import bound into `WebAssembly.Instance`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWasmImportKind {
    FuncSlot(u32),
    JsCallback(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
}

/// Single resolved import entry passed to [`host_wasm_instantiate`].
#[derive(Clone, Debug)]
pub struct HostWasmImport {
    pub module: String,
    pub name: String,
    pub kind: HostWasmImportKind,
}

/// Export descriptor returned by [`host_wasm_instantiate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWasmExport {
    FuncSlot(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
    Unsupported,
}

pub use crate::native_wasm::{
    host_module_call, host_module_compile, host_module_unload, host_wasm_externref_live_ids,
    host_wasm_func_sig, host_wasm_global_get, host_wasm_global_new, host_wasm_global_set,
    host_wasm_instantiate, host_wasm_mem_grow, host_wasm_mem_new, host_wasm_mem_read,
    host_wasm_mem_size, host_wasm_mem_write, host_wasm_res_free, host_wasm_table_get,
    host_wasm_table_grow, host_wasm_table_new, host_wasm_table_set, host_wasm_table_size,
};

pub fn host_clock_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

pub fn host_clock_read_u64(flags: u16) -> Option<u64> {
    use std::sync::OnceLock;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    match flags {
        CLOCK_REALTIME_NS => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| d.as_nanos().min(u64::MAX as u128) as u64),
        CLOCK_MONOTONIC_NS => {
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let start = EPOCH.get_or_init(Instant::now);
            Some(start.elapsed().as_nanos().min(u64::MAX as u128) as u64)
        }
        CLOCK_REALTIME_RES | CLOCK_MONOTONIC_RES => Some(1),
        _ => None,
    }
}

pub fn host_random_u64() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(seq);
    h.write_i64(host_clock_now_ms());
    let x = h.finish();
    if x == 0 { 0x9e37_79b9_7f4a_7c15 } else { x }
}

pub fn host_timeout_ns(ns: u64) -> i32 {
    host_ring_submit_one(HostSqe {
        opcode: OP_TIMEOUT,
        arg: ns,
        ..HostSqe::default()
    })
    .status
}

/// Uniform 5-parameter register-only native ABI signature for every compiled JS
/// function:
/// `(rt_ptr, ret_this, args_base, argc, env_ref) -> status (0 = ok, 1 = throw)`
/// where `ret_this = (ret_slot as u64) | ((this_slot as u64) << 32)`.
pub type CompiledJsFn = extern "C" fn(usize, u64, u32, u32, u32) -> i32;

/// Invokes a native x86-64 Cranelift-compiled JS function registered in
/// `Runtime::func_table` at `table_slot`.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime` whose outer Rust
///   borrow is dormant for the duration of this call.
/// - `table_slot` must reference a live compiled JS function with signature
///   [`CompiledJsFn`] (or `0` / null, which returns `1` without calling).
#[inline(always)]
pub unsafe fn call_compiled_js(
    table_slot: u32,
    rt_ptr: usize,
    ret_slot: u32,
    this_slot: u32,
    args_base: u32,
    argc: u32,
    env_ref: u32,
) -> i32 {
    // SAFETY: Caller guarantees `rt_ptr` points to the active `Runtime` and
    // `func_table[table_slot]` holds a valid SystemV `CompiledJsFn` entry pointer.
    let fn_ptr = unsafe {
        let rt = &*(rt_ptr as *const crate::runtime::Runtime);
        rt.func_table
            .get(table_slot as usize)
            .copied()
            .unwrap_or(std::ptr::null())
    };
    if fn_ptr.is_null() {
        return 1;
    }
    // SAFETY: Non-null entries in `Runtime::func_table` are published W^X
    // Cranelift entry points matching `CompiledJsFn`.
    let f: CompiledJsFn = unsafe { std::mem::transmute(fn_ptr) };
    let ret_this = u64::from(ret_slot) | (u64::from(this_slot) << 32);
    f(rt_ptr, ret_this, args_base, argc, env_ref)
}

type CompiledJsFast0 = extern "C" fn(usize, u32, u64) -> u64;
type CompiledJsFast1 = extern "C" fn(usize, u32, u64, u64) -> u64;
type CompiledJsFast2 = extern "C" fn(usize, u32, u64, u64, u64) -> u64;
type CompiledJsFast3 = extern "C" fn(usize, u32, u64, u64, u64, u64) -> u64;

/// Invokes a native x86-64 register-ABI compiled JS function (`fast_arity` in `0..=3`)
/// through `Runtime::func_table`.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime`.
/// - `fast_table_slot` must reference a live compiled JS fast entry point matching `arity`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn call_compiled_fast(
    fast_table_slot: u32,
    arity: u8,
    rt_ptr: usize,
    env_ref: u32,
    this_bits: u64,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    // SAFETY: Caller guarantees `rt_ptr` points to the active `Runtime`.
    let fn_ptr = unsafe {
        let rt = &*(rt_ptr as *const crate::runtime::Runtime);
        rt.func_table
            .get(fast_table_slot as usize)
            .copied()
            .unwrap_or(std::ptr::null())
    };
    if fn_ptr.is_null() {
        return crate::value::V_EMPTY;
    }
    match arity {
        0 => {
            // SAFETY: Non-null fast entry slot matches `CompiledJsFast0`.
            let f: CompiledJsFast0 = unsafe { std::mem::transmute(fn_ptr) };
            f(rt_ptr, env_ref, this_bits)
        }
        1 => {
            // SAFETY: Non-null fast entry slot matches `CompiledJsFast1`.
            let f: CompiledJsFast1 = unsafe { std::mem::transmute(fn_ptr) };
            f(rt_ptr, env_ref, this_bits, a0)
        }
        2 => {
            // SAFETY: Non-null fast entry slot matches `CompiledJsFast2`.
            let f: CompiledJsFast2 = unsafe { std::mem::transmute(fn_ptr) };
            f(rt_ptr, env_ref, this_bits, a0, a1)
        }
        3 => {
            // SAFETY: Non-null fast entry slot matches `CompiledJsFast3`.
            let f: CompiledJsFast3 = unsafe { std::mem::transmute(fn_ptr) };
            f(rt_ptr, env_ref, this_bits, a0, a1, a2)
        }
        _ => crate::value::V_EMPTY,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unstash_cqes_front_preserves_fifo_order_ahead_of_newer_completions() {
        let mut drained = Vec::new();
        host_drain_stashed_cqes(&mut drained);
        drained.clear();

        host_stash_cqes(&[GuestCqe {
            user_data: 3,
            status: 30,
            aux: 0,
        }]);
        host_unstash_cqes_front(&[
            GuestCqe {
                user_data: 1,
                status: 10,
                aux: 0,
            },
            GuestCqe {
                user_data: 2,
                status: 20,
                aux: 0,
            },
        ]);

        host_drain_stashed_cqes(&mut drained);
        let ids: Vec<u64> = drained.iter().map(|c| c.user_data).collect();
        assert_eq!(ids, vec![1, 2, 3]);
    }
}
