//! Guest-side `sho.ring_enter` completion-ring bindings for `shomado_js.wasm`.
//!
//! All kernel interactions (logging, bounded IPC, and capability-gated dynamic
//! WebAssembly loading) flow through the single `sho.ring_enter` import.

pub use sho_abi::ring::*;

/// Word size in bytes for native-width descriptor buffers (`4` on `wasm32`, `8` on `x86_64`).
pub const DESC_WORD_BYTES: usize = std::mem::size_of::<usize>();
/// Byte size of a 4-word descriptor (`[ptr_a, len_a, ptr_b, len_b]`).
pub const DESC4_BYTES: usize = 4 * DESC_WORD_BYTES;
/// Byte size of a 10-word `OP_PROC_SPAWN` descriptor.
pub const DESC10_BYTES: usize = 10 * DESC_WORD_BYTES;

/// Packs 4 pointer/length words in native endianness (16 bytes on `wasm32`, 32 bytes on `x86_64`).
#[inline]
pub fn pack_desc4(a: usize, b: usize, c: usize, d: usize) -> [u8; DESC4_BYTES] {
    let mut out = [0u8; DESC4_BYTES];
    let w = DESC_WORD_BYTES;
    out[0..w].copy_from_slice(&a.to_ne_bytes());
    out[w..2 * w].copy_from_slice(&b.to_ne_bytes());
    out[2 * w..3 * w].copy_from_slice(&c.to_ne_bytes());
    out[3 * w..4 * w].copy_from_slice(&d.to_ne_bytes());
    out
}

/// Packs 4 pointer/length words into a heap-pinned `Box<[u8]>` for async ring ops.
#[inline]
pub fn pack_desc4_box(a: usize, b: usize, c: usize, d: usize) -> Box<[u8]> {
    Box::new(pack_desc4(a, b, c, d))
}

/// Packs 10 pointer/length words for `OP_PROC_SPAWN` (40 bytes on `wasm32`, 80 bytes on `x86_64`).
#[inline]
pub fn pack_desc10(words: [usize; 10]) -> [u8; DESC10_BYTES] {
    let mut out = [0u8; DESC10_BYTES];
    let w = DESC_WORD_BYTES;
    for (i, val) in words.into_iter().enumerate() {
        out[i * w..(i + 1) * w].copy_from_slice(&val.to_ne_bytes());
    }
    out
}

/// Native-width ring submission queue entry (`ptr: usize`).
#[cfg(not(target_arch = "wasm32"))]
pub use shoken::NativeSqe as HostSqe;

/// `wasm32` ring submission queue entry mirroring [`shoken::NativeSqe`].
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSqe {
    pub opcode: u16,
    pub flags: u16,
    pub handle: u32,
    pub ptr: usize,
    pub len: u32,
    pub arg: u64,
    pub user_data: u64,
}

/// Host I/O backend trait implemented by native embedders (`shojs` via
/// [`shoken::NativeRing`]) and installed per-thread via [`enter_host_io`].
#[cfg(not(target_arch = "wasm32"))]
pub trait HostIo {
    fn ring_enter(&mut self, sqes: &[HostSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32;
    fn ipc_call(&mut self, handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32;
    fn ipc_send(&mut self, handle: u32, data: &[u8]) -> i32;
    fn ipc_recv(&mut self, handle: u32, buf: &mut Vec<u8>) -> i32;
    fn log(&mut self, msg: &str);
    fn random_bytes(&mut self, dst: &mut [u8]) -> Result<(), i32>;
}

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static ACTIVE_HOST_IO: std::cell::RefCell<Option<Box<dyn HostIo>>> =
        const { std::cell::RefCell::new(None) };
    static NATIVE_STASHED_CQES: std::cell::RefCell<std::collections::VecDeque<GuestCqe>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    static NATIVE_SYNC_UD: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

/// RAII guard binding a [`HostIo`] backend to the current OS thread for the
/// lifetime of a native [`crate::runtime::Runtime`] session.
#[cfg(not(target_arch = "wasm32"))]
pub struct HostIoGuard {
    prev_io: Option<Box<dyn HostIo>>,
    prev_stashed: std::collections::VecDeque<GuestCqe>,
}

/// Installs `io` as the active thread-local [`HostIo`] backend until the
/// returned [`HostIoGuard`] is dropped (saving/restoring any outer guard).
#[cfg(not(target_arch = "wasm32"))]
pub fn enter_host_io(io: Box<dyn HostIo>) -> HostIoGuard {
    let prev_io = ACTIVE_HOST_IO.with(|c| c.borrow_mut().replace(io));
    let prev_stashed = NATIVE_STASHED_CQES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    HostIoGuard {
        prev_io,
        prev_stashed,
    }
}

#[cfg(not(target_arch = "wasm32"))]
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

/// Failure returned by [`host_module_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostModuleCallError {
    /// Callee trapped during execution (`TrapCode` in payload).
    Trap(u32),
    /// Kernel ring error status (e.g. `RING_ENOENT`, `RING_EINVAL`, `RING_EPERM`).
    Ring(i32),
}

/// Submits a batch of `sqes` and reaps up to `cqes.len()` completions (blocking
/// until at least `min_complete` CQEs are ready or no pending SQEs remain).
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn host_ring_enter(sqes: &[HostSqe], cqes: &mut [GuestCqe], min_complete: usize) -> i32 {
    let mut gsqes = Vec::with_capacity(sqes.len());
    for &s in sqes {
        gsqes.push(GuestSqe {
            opcode: s.opcode,
            flags: s.flags,
            handle: s.handle,
            ptr: s.ptr as u32,
            len: s.len,
            arg: s.arg,
            user_data: s.user_data,
        });
    }
    sho_guest::ring::ring_enter(&gsqes, cqes, min_complete)
}

/// Submits a batch of `sqes` and reaps up to `cqes.len()` completions through
/// the active native [`HostIo`] backend.
#[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(target_arch = "wasm32")]
    sho_guest::ring::stash_cqes(cqes);
    #[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(target_arch = "wasm32")]
    sho_guest::ring::unstash_cqes_front(cqes);
    #[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(target_arch = "wasm32")]
    sho_guest::ring::drain_stashed_cqes(out);
    #[cfg(not(target_arch = "wasm32"))]
    NATIVE_STASHED_CQES.with(|c| {
        out.extend(c.borrow_mut().drain(..));
    });
}

/// Allocates a unique synchronous `user_data` tag (with `SYNC_USER_DATA_BIT` set)
/// guaranteed not to collide with async event-loop `user_data` IDs.
#[inline]
pub fn host_next_sync_ud() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        sho_guest::ring::next_sync_ud()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        const SYNC_BIT: u64 = 1u64 << 63;
        NATIVE_SYNC_UD.with(|c| {
            let cur = c.get();
            c.set(cur.wrapping_add(1).max(1));
            cur | SYNC_BIT
        })
    }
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
    #[cfg(target_arch = "wasm32")]
    {
        sho_guest::ring::ring_submit_one_sync(GuestSqe {
            opcode: sqe.opcode,
            flags: sqe.flags,
            handle: sqe.handle,
            ptr: sqe.ptr as u32,
            len: sqe.len,
            arg: sqe.arg,
            user_data: sqe.user_data,
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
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
}

#[cfg(target_arch = "wasm32")]
fn ring_submit_one(sqe: GuestSqe) -> GuestCqe {
    sho_guest::ring::ring_submit_one_sync(sqe)
}

/// Fills `buf` with cryptographically secure random bytes via `OP_RANDOM_BYTES`
/// (chunking at `MAX_RANDOM_BYTES` = 64 KiB).
pub fn host_random_bytes(buf: &mut [u8]) -> Result<(), i32> {
    #[cfg(target_arch = "wasm32")]
    {
        let mut off = 0usize;
        while off < buf.len() {
            let chunk = (buf.len() - off).min(MAX_RANDOM_BYTES);
            let cqe = host_ring_submit_one(HostSqe {
                opcode: OP_RANDOM_BYTES,
                ptr: buf[off..].as_mut_ptr() as usize,
                len: chunk as u32,
                ..HostSqe::default()
            });
            if cqe.status != RING_OK {
                return Err(cqe.status);
            }
            off += chunk;
        }
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let via_host =
            ACTIVE_HOST_IO.with(|c| c.borrow_mut().as_mut().map(|io| io.random_bytes(buf)));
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
}

#[cfg(target_arch = "wasm32")]
pub fn host_log(msg: &str) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_LOG,
        ptr: msg.as_ptr() as u32,
        len: msg.len() as u32,
        ..GuestSqe::default()
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_log(msg: &str) {
    ACTIVE_HOST_IO.with(|c| {
        if let Some(io) = c.borrow_mut().as_mut() {
            io.log(msg);
        }
    });
}

#[cfg(target_arch = "wasm32")]
pub fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    sho_guest::ring::ipc_send(handle as u32, data)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_send(handle as u32, data),
        None => -1,
    })
}

/// Executes a synchronous request-reply `OP_IPC_CALL` on a host service
/// capability `handle`, transparently growing `resp` and issuing
/// `IPC_CALL_DRAIN_REPLY` on `RING_EBUFFER_TOO_SMALL` (`-5`).
#[cfg(target_arch = "wasm32")]
pub fn host_ipc_call(handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
    sho_guest::ring::ipc_call(handle, req, resp, 16 * 1024 * 1024)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_call(handle: u32, req: &[u8], resp: &mut Vec<u8>) -> i32 {
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_call(handle, req, resp),
        None => RING_ECLOSED,
    })
}

/// Receives one complete IPC message into `buf`, transparently growing `buf`
/// on `RING_EBUFFER_TOO_SMALL` (`-5`) using the exact required length reported in `cqe.aux`.
#[cfg(target_arch = "wasm32")]
pub fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    sho_guest::ring::ipc_recv(handle as u32, buf, 16 * 1024 * 1024)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    ACTIVE_HOST_IO.with(|c| match c.borrow_mut().as_mut() {
        Some(io) => io.ipc_recv(handle as u32, buf),
        None => -1,
    })
}

/// Compiles a generated WebAssembly binary via `sho.ring_enter` (`OP_MODULE_COMPILE`),
/// returning its opaque module handle on success.
#[cfg(target_arch = "wasm32")]
pub fn host_module_compile(wasm: &[u8]) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_COMPILE,
        ptr: wasm.as_ptr() as u32,
        len: wasm.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_compile(wasm: &[u8]) -> Result<u32, i32> {
    crate::native_wasm::host_module_compile(wasm)
}

/// Enqueues a non-blocking background Cranelift Tier-2 compilation for `mod_id`
/// via `WASM_CTL_OPTIMIZE_MODULE_ASYNC`.
///
/// Returns `Ok(1)` if already optimized, `Ok(2)` if queued/in-flight,
/// `Ok(3)` if backpressured (caller may retry later), or `Ok(0)` if ineligible.
#[cfg(target_arch = "wasm32")]
pub fn host_module_optimize_async(mod_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_OPTIMIZE_MODULE_ASYNC,
        handle: mod_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_optimize_async(_mod_id: u32) -> Result<u32, i32> {
    Ok(0)
}

/// Loads a host-provided precompiled AOT bundle (`bundle_id`) via
/// `WASM_CTL_LOAD_PRECOMPILED`, returning `(mod_id, metadata_bytes)` if present
/// or `None` if the host did not attach a precompiled bundle for this ID.
#[cfg(target_arch = "wasm32")]
pub fn host_load_precompiled(bundle_id: u32) -> Option<(u32, Vec<u8>)> {
    const MAX_META_BYTES: usize = 8 * 1024 * 1024;
    let mut buf = vec![0u8; 32 * 1024];
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_LOAD_PRECOMPILED,
            handle: bundle_id,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let need = cqe.aux as usize;
            if need == 0 || need > MAX_META_BYTES || need <= buf.len() {
                return None;
            }
            buf.resize(need, 0);
            continue;
        }
        if cqe.status == RING_OK {
            return Some((cqe.aux, buf));
        }
        return None;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_load_precompiled(_bundle_id: u32) -> Option<(u32, Vec<u8>)> {
    None
}

/// Instantiates a compiled module into this domain's `Store` linked against
/// `"env"` (this module's exports), registering all exported functions into
/// `__indirect_function_table` and writing their table slot indices into `out_slots`.
#[cfg(target_arch = "wasm32")]
pub fn host_module_instantiate(mod_id: u32, out_slots: &mut [u32]) -> Result<usize, i32> {
    let byte_len = out_slots.len() * 4;
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_INSTANTIATE,
        handle: mod_id,
        ptr: out_slots.as_mut_ptr() as u32,
        len: byte_len as u32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        if out_slots.is_empty() {
            Ok(0)
        } else {
            Ok(cqe.aux as usize)
        }
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_instantiate(_mod_id: u32, _out_slots: &mut [u32]) -> Result<usize, i32> {
    Err(-1)
}

/// Unloads a dynamically compiled module, nulling its table slots so stale calls trap.
#[cfg(target_arch = "wasm32")]
pub fn host_module_unload(mod_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_UNLOAD,
        handle: mod_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_unload(mod_id: u32) -> Result<(), i32> {
    crate::native_wasm::host_module_unload(mod_id)
}

/// Invokes a live `funcref` slot in `__indirect_function_table` via
/// `sho.ring_enter` (`OP_MODULE_CALL`), supporting arbitrary signatures,
/// `externref`, `funcref`, multi-value results, and catchable traps.
#[cfg(target_arch = "wasm32")]
pub fn host_module_call(
    table_slot: u32,
    args: &[HostModuleVal],
    expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    let slot_cap = args.len().max(expected_results);
    let mut buf = vec![0u8; 8 + slot_cap * 16];
    let encode_args = |b: &mut [u8]| {
        b[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
        b[4..8].copy_from_slice(&0u32.to_le_bytes());
        for (i, &arg) in args.iter().enumerate() {
            let off = 8 + i * 16;
            b[off..off + 16].copy_from_slice(&encode_host_module_val(arg));
        }
    };
    encode_args(&mut buf);
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_CALL,
        handle: table_slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 8 + 4096 * 16 {
            return Err(HostModuleCallError::Ring(RING_EBUFFER_TOO_SMALL));
        }
        buf.resize(needed, 0);
        encode_args(&mut buf);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_MODULE_CALL,
            handle: table_slot,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status == RING_ETRAP {
        return Err(HostModuleCallError::Trap(cqe.aux));
    }
    if cqe.status != 0 {
        return Err(HostModuleCallError::Ring(cqe.status));
    }
    let ret_count = cqe.aux as usize;
    let Some(end_off) = ret_count.checked_mul(16).and_then(|n| n.checked_add(8)) else {
        return Err(HostModuleCallError::Ring(RING_EIO));
    };
    if end_off > buf.len() {
        return Err(HostModuleCallError::Ring(RING_EIO));
    }
    let mut results = Vec::with_capacity(ret_count);
    for i in 0..ret_count {
        let off = 8 + i * 16;
        let val = decode_host_module_val(&buf[off..off + 16])
            .ok_or(HostModuleCallError::Ring(RING_EINVAL))?;
        results.push(val);
    }
    Ok(results)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_call(
    table_slot: u32,
    args: &[HostModuleVal],
    expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    crate::native_wasm::host_module_call(table_slot, args, expected_results)
}

// ---------------------------------------------------------------------------
// `OP_WASM_CTL` host resource & dynamic importObject bridge
// ---------------------------------------------------------------------------

/// Import binding passed to `WASM_CTL_INSTANTIATE`.
#[derive(Clone, Debug)]
pub enum HostWasmImportKind {
    FuncSlot(u32),
    JsCallback(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
}

#[derive(Clone, Debug)]
pub struct HostWasmImport {
    pub module: String,
    pub name: String,
    pub kind: HostWasmImportKind,
}

/// Export descriptor returned by `WASM_CTL_INSTANTIATE` in module export order.
#[derive(Clone, Copy, Debug)]
pub enum HostWasmExport {
    FuncSlot(u32),
    Memory(u32),
    Table(u32),
    Global(u32),
    Unsupported,
}

pub fn encode_host_module_val(val: HostModuleVal) -> [u8; 16] {
    let mut b = [0u8; 16];
    match val {
        HostModuleVal::I32(v) => {
            b[0] = MODULE_CALL_TAG_I32;
            b[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
        }
        HostModuleVal::I64(v) => {
            b[0] = MODULE_CALL_TAG_I64;
            b[8..16].copy_from_slice(&(v as u64).to_le_bytes());
        }
        HostModuleVal::F32(v) => {
            b[0] = MODULE_CALL_TAG_F32;
            b[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
        }
        HostModuleVal::F64(v) => {
            b[0] = MODULE_CALL_TAG_F64;
            b[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        HostModuleVal::ExternRef(None) => {
            b[0] = MODULE_CALL_TAG_EXTERNREF;
        }
        HostModuleVal::ExternRef(Some(v)) => {
            b[0] = MODULE_CALL_TAG_EXTERNREF;
            b[1] = 1;
            b[8..16].copy_from_slice(&v.to_le_bytes());
        }
        HostModuleVal::FuncRef(None) => {
            b[0] = MODULE_CALL_TAG_FUNCREF;
        }
        HostModuleVal::FuncRef(Some(slot)) => {
            b[0] = MODULE_CALL_TAG_FUNCREF;
            b[1] = 1;
            b[8..16].copy_from_slice(&u64::from(slot).to_le_bytes());
        }
    }
    b
}

pub fn decode_host_module_val(slot: &[u8]) -> Option<HostModuleVal> {
    if slot.len() < 16 {
        return None;
    }
    let tag = slot[0];
    let flags = slot[1];
    let payload = u64::from_le_bytes(slot[8..16].try_into().ok()?);
    match tag {
        MODULE_CALL_TAG_I32 => Some(HostModuleVal::I32(payload as u32 as i32)),
        MODULE_CALL_TAG_I64 => Some(HostModuleVal::I64(payload as i64)),
        MODULE_CALL_TAG_F32 => Some(HostModuleVal::F32(f32::from_bits(payload as u32))),
        MODULE_CALL_TAG_F64 => Some(HostModuleVal::F64(f64::from_bits(payload))),
        MODULE_CALL_TAG_EXTERNREF => Some(HostModuleVal::ExternRef(if flags == 0 {
            None
        } else {
            Some(payload)
        })),
        MODULE_CALL_TAG_FUNCREF => Some(HostModuleVal::FuncRef(if flags == 0 {
            None
        } else {
            Some(payload as u32)
        })),
        _ => None,
    }
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_new(initial: u32, max: Option<u32>) -> Result<u32, i32> {
    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(&initial.to_le_bytes());
    buf[4..8].copy_from_slice(&u32::from(max.is_some()).to_le_bytes());
    buf[8..12].copy_from_slice(&max.unwrap_or(0).to_le_bytes());
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_NEW,
        ptr: buf.as_ptr() as u32,
        len: 12,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_new(initial: u32, max: Option<u32>) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_mem_new(initial, max)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_grow(mem_id: u32, delta: u32) -> Result<u32, i32> {
    let buf = delta.to_le_bytes();
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_GROW,
        handle: mem_id,
        ptr: buf.as_ptr() as u32,
        len: 4,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_grow(mem_id: u32, delta: u32) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_mem_grow(mem_id, delta)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_size(mem_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_SIZE,
        handle: mem_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_size(mem_id: u32) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_mem_size(mem_id)
}

/// Maximum bytes per `WASM_CTL_MEM_READ` / `WASM_CTL_MEM_WRITE` ring request
/// (matches `src/kernel/dynamic/resources.rs` per-SQE limit).
#[cfg(target_arch = "wasm32")]
const MAX_WASM_MEM_XFER: usize = 64 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_read(mem_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), i32> {
    let mut done = 0usize;
    while done < dst.len() {
        let chunk = (dst.len() - done).min(MAX_WASM_MEM_XFER);
        let Some(off) = offset.checked_add(done) else {
            return Err(sho_abi::ring::RING_EFAULT);
        };
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_MEM_READ,
            handle: mem_id,
            ptr: dst[done..].as_mut_ptr() as u32,
            len: chunk as u32,
            arg: off as u64,
            user_data: 11,
        });
        if cqe.status != 0 {
            return Err(cqe.status);
        }
        done += chunk;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_read(mem_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), i32> {
    crate::native_wasm::host_wasm_mem_read(mem_id, offset, dst)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_write(mem_id: u32, offset: usize, src: &[u8]) -> Result<(), i32> {
    let mut done = 0usize;
    while done < src.len() {
        let chunk = (src.len() - done).min(MAX_WASM_MEM_XFER);
        let Some(off) = offset.checked_add(done) else {
            return Err(sho_abi::ring::RING_EFAULT);
        };
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_MEM_WRITE,
            handle: mem_id,
            ptr: src[done..].as_ptr() as u32,
            len: chunk as u32,
            arg: off as u64,
            user_data: 11,
        });
        if cqe.status != 0 {
            return Err(cqe.status);
        }
        done += chunk;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_write(mem_id: u32, offset: usize, src: &[u8]) -> Result<(), i32> {
    crate::native_wasm::host_wasm_mem_write(mem_id, offset, src)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_new(
    elem_tag: u8,
    initial: u32,
    max: Option<u32>,
    init: HostModuleVal,
) -> Result<u32, i32> {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&u32::from(elem_tag).to_le_bytes());
    buf[4..8].copy_from_slice(&initial.to_le_bytes());
    buf[8..12].copy_from_slice(&u32::from(max.is_some()).to_le_bytes());
    buf[12..16].copy_from_slice(&max.unwrap_or(0).to_le_bytes());
    buf[16..32].copy_from_slice(&encode_host_module_val(init));
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_NEW,
        ptr: buf.as_ptr() as u32,
        len: 32,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_new(
    elem_tag: u8,
    initial: u32,
    max: Option<u32>,
    init: HostModuleVal,
) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_table_new(elem_tag, initial, max, init)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_get(table_id: u32, index: u32) -> Result<HostModuleVal, i32> {
    let mut buf = [0u8; 16];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_GET,
        handle: table_id,
        ptr: buf.as_mut_ptr() as u32,
        len: 16,
        arg: u64::from(index),
        user_data: 11,
    });
    if cqe.status == 0 {
        decode_host_module_val(&buf).ok_or(-6)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_get(table_id: u32, index: u32) -> Result<HostModuleVal, i32> {
    crate::native_wasm::host_wasm_table_get(table_id, index)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_set(table_id: u32, index: u32, val: HostModuleVal) -> Result<(), i32> {
    let buf = encode_host_module_val(val);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_SET,
        handle: table_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        arg: u64::from(index),
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_set(table_id: u32, index: u32, val: HostModuleVal) -> Result<(), i32> {
    crate::native_wasm::host_wasm_table_set(table_id, index, val)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_grow(table_id: u32, delta: u32, init: HostModuleVal) -> Result<u32, i32> {
    let buf = encode_host_module_val(init);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_GROW,
        handle: table_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        arg: u64::from(delta),
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_grow(table_id: u32, delta: u32, init: HostModuleVal) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_table_grow(table_id, delta, init)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_size(table_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_SIZE,
        handle: table_id,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_size(table_id: u32) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_table_size(table_id)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_new(val_tag: u8, mutable: bool, init: HostModuleVal) -> Result<u32, i32> {
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&u32::from(val_tag).to_le_bytes());
    buf[4..8].copy_from_slice(&u32::from(mutable).to_le_bytes());
    buf[8..24].copy_from_slice(&encode_host_module_val(init));
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_NEW,
        ptr: buf.as_ptr() as u32,
        len: 24,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_new(val_tag: u8, mutable: bool, init: HostModuleVal) -> Result<u32, i32> {
    crate::native_wasm::host_wasm_global_new(val_tag, mutable, init)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_get(global_id: u32) -> Result<HostModuleVal, i32> {
    let mut buf = [0u8; 16];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_GET,
        handle: global_id,
        ptr: buf.as_mut_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        decode_host_module_val(&buf).ok_or(-6)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_get(global_id: u32) -> Result<HostModuleVal, i32> {
    crate::native_wasm::host_wasm_global_get(global_id)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_global_set(global_id: u32, val: HostModuleVal) -> Result<(), i32> {
    let buf = encode_host_module_val(val);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_GLOBAL_SET,
        handle: global_id,
        ptr: buf.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_set(global_id: u32, val: HostModuleVal) -> Result<(), i32> {
    crate::native_wasm::host_wasm_global_set(global_id, val)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_func_sig(table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    let mut buf = vec![0u8; 64];
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_FUNC_SIG,
        handle: table_slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 65536 {
            return Err(RING_EBUFFER_TOO_SMALL);
        }
        buf.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_FUNC_SIG,
            handle: table_slot,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status != 0 {
        return Err(cqe.status);
    }
    let np = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let nr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let owning_mod_id = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if 12 + np + nr > buf.len() {
        return Err(-6);
    }
    Ok((
        owning_mod_id,
        buf[12..12 + np].to_vec(),
        buf[12 + np..12 + np + nr].to_vec(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_func_sig(table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    crate::native_wasm::host_wasm_func_sig(table_slot)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    let mut buf = vec![0u8; 8 + 256 * 8];
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_EXTERNREF_LIVE_IDS,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= buf.len() || needed > 8 + 131_072 * 8 {
            return Err(RING_EBUFFER_TOO_SMALL);
        }
        buf.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_EXTERNREF_LIVE_IDS,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
    }
    if cqe.status != 0 {
        return Err(cqe.status);
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let off = 8 + i * 8;
        if off + 8 > buf.len() {
            break;
        }
        ids.push(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
    }
    Ok(ids)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    crate::native_wasm::host_wasm_externref_live_ids()
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_res_free(kind: u64, res_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_RES_FREE,
        handle: res_id,
        arg: kind,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_res_free(kind: u64, res_id: u32) -> Result<(), i32> {
    crate::native_wasm::host_wasm_res_free(kind, res_id)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_instantiate(
    mod_id: u32,
    imports: &[HostWasmImport],
    expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
    let mut req = Vec::new();
    req.extend_from_slice(&(imports.len() as u32).to_le_bytes());
    for imp in imports {
        let mb = imp.module.as_bytes();
        let nb = imp.name.as_bytes();
        req.extend_from_slice(&(mb.len() as u32).to_le_bytes());
        req.extend_from_slice(mb);
        req.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        req.extend_from_slice(nb);
        let (kind_b, val_u32) = match imp.kind {
            HostWasmImportKind::FuncSlot(s) => (0u8, s),
            HostWasmImportKind::JsCallback(id) => (1u8, id),
            HostWasmImportKind::Memory(id) => (2u8, id),
            HostWasmImportKind::Table(id) => (3u8, id),
            HostWasmImportKind::Global(id) => (4u8, id),
        };
        req.extend_from_slice(&[kind_b, 0, 0, 0]);
        req.extend_from_slice(&val_u32.to_le_bytes());
    }
    let req_len = req.len();
    let out_min = 4 + expected_exports * 8;
    if req.len() < out_min {
        req.resize(out_min, 0);
    }
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_INSTANTIATE,
        handle: mod_id,
        ptr: req.as_mut_ptr() as u32,
        len: req.len() as u32,
        arg: req_len as u64,
        user_data: 11,
    });
    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = cqe.aux as usize;
        if needed <= req.len() || needed > 4 * 1024 * 1024 {
            return Err(HostModuleCallError::Ring(RING_EBUFFER_TOO_SMALL));
        }
        req.resize(needed, 0);
        cqe = ring_submit_one(GuestSqe {
            opcode: OP_WASM_CTL,
            flags: WASM_CTL_INSTANTIATE,
            handle: mod_id,
            ptr: req.as_mut_ptr() as u32,
            len: req.len() as u32,
            arg: req_len as u64,
            user_data: 11,
        });
    }
    if cqe.status == RING_ETRAP {
        return Err(HostModuleCallError::Trap(cqe.aux));
    }
    if cqe.status != 0 {
        return Err(HostModuleCallError::Ring(cqe.status));
    }
    let count = u32::from_le_bytes(req[0..4].try_into().unwrap()) as usize;
    let mut exports = Vec::with_capacity(count);
    for i in 0..count {
        let off = 4 + i * 8;
        if off + 8 > req.len() {
            return Err(HostModuleCallError::Ring(-6));
        }
        let kind = req[off];
        let val = u32::from_le_bytes(req[off + 4..off + 8].try_into().unwrap());
        exports.push(match kind {
            0 => HostWasmExport::FuncSlot(val),
            1 => HostWasmExport::Memory(val),
            2 => HostWasmExport::Table(val),
            3 => HostWasmExport::Global(val),
            _ => HostWasmExport::Unsupported,
        });
    }
    Ok(exports)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_instantiate(
    mod_id: u32,
    imports: &[HostWasmImport],
    expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
    crate::native_wasm::host_wasm_instantiate(mod_id, imports, expected_exports)
}

/// Reads current UTC wall-clock epoch milliseconds via `sho.ring_enter` (`OP_CLOCK_NOW`).
#[cfg(target_arch = "wasm32")]
pub fn host_clock_now_ms() -> i64 {
    let mut buf = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_CLOCK_NOW,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        i64::from_le_bytes(buf)
    } else {
        0
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_clock_now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
        Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
    }
}

/// Reads a nanosecond wall-clock or monotonic clock / resolution via `OP_CLOCK_NOW`.
#[cfg(target_arch = "wasm32")]
pub fn host_clock_read_u64(flags: u16) -> Option<u64> {
    let mut buf = [0u8; 8];
    let cqe = host_ring_submit_one(HostSqe {
        opcode: OP_CLOCK_NOW,
        flags,
        ptr: buf.as_mut_ptr() as usize,
        len: 8,
        ..HostSqe::default()
    });
    (cqe.status == RING_OK).then(|| u64::from_le_bytes(buf))
}

#[cfg(not(target_arch = "wasm32"))]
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

/// Reads a 64-bit entropy seed from the host kernel (`OP_RANDOM_BYTES`),
/// falling back to a monotonic counter mixed with wall-clock time if unavailable.
#[cfg(target_arch = "wasm32")]
pub fn host_random_u64() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut buf = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_RANDOM_BYTES,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        ..GuestSqe::default()
    });
    let mut x = if cqe.status == 0 {
        u64::from_le_bytes(buf) ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    } else {
        (host_clock_now_ms() as u64).wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    };
    // SplitMix64 finalizer guarantees high-entropy non-zero xorshift64* state.
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    if x == 0 { 0x9e37_79b9_7f4a_7c15 } else { x }
}

#[cfg(not(target_arch = "wasm32"))]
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

/// Parks the domain fiber for `ns` nanoseconds via `sho.ring_enter` (`OP_TIMEOUT`).
#[cfg(target_arch = "wasm32")]
pub fn host_timeout_ns(ns: u64) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_TIMEOUT,
        arg: ns,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_timeout_ns(_ns: u64) -> i32 {
    0
}

/// Uniform 5-parameter register-only native ABI signature for every compiled JS
/// function:
/// `(rt_ptr, ret_this, args_base, argc, env_ref) -> status (0 = ok, 1 = throw)`
/// where `ret_this = (ret_slot as u64) | ((this_slot as u64) << 32)`.
pub type CompiledJsFn = extern "C" fn(usize, u64, u32, u32, u32) -> i32;

/// Invokes a dynamically loaded JS-to-WASM function registered in
/// `__indirect_function_table` at `table_slot` via a single `call_indirect`.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime` whose outer Rust
///   borrow is dormant for the duration of this call.
/// - `table_slot` must reference a validated compiled JS function with
///   signature [`CompiledJsFn`] (or `0`, which returns `1` without calling).
#[cfg(target_arch = "wasm32")]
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
    // SAFETY: Transmuting to `Option<CompiledJsFn>` respects the non-null niche
    // validity invariant (`0` -> `None`), and any non-zero index dispatches
    // through `__indirect_function_table` with WASM signature verification.
    let Some(f): Option<CompiledJsFn> = (unsafe { std::mem::transmute(table_slot as usize) })
    else {
        return 1;
    };
    let ret_this = u64::from(ret_slot) | (u64::from(this_slot) << 32);
    f(rt_ptr, ret_this, args_base, argc, env_ref)
}

/// Invokes a native x86-64 Cranelift-compiled JS function registered in
/// `Runtime::func_table` at `table_slot`.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime` whose outer Rust
///   borrow is dormant for the duration of this call.
/// - `table_slot` must reference a live compiled JS function with signature
///   [`CompiledJsFn`] (or `0` / null, which returns `1` without calling).
#[cfg(not(target_arch = "wasm32"))]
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

/// Invokes a register-ABI compiled JS function (`fast_arity` in `0..=3`) directly
/// without `ShadowStack` argument/return marshaling.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime`.
/// - `fast_table_slot` must reference a validated compiled JS fast entry point matching `arity`.
#[cfg(target_arch = "wasm32")]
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
    match arity {
        0 => {
            // SAFETY: Caller guarantees `fast_table_slot` is a live `CompiledJsFast0`
            // entry in `__indirect_function_table` (or 0, yielding `None`).
            let Some(f): Option<CompiledJsFast0> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits)
        }
        1 => {
            // SAFETY: Caller guarantees `fast_table_slot` is a live `CompiledJsFast1`
            // entry in `__indirect_function_table` (or 0, yielding `None`).
            let Some(f): Option<CompiledJsFast1> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0)
        }
        2 => {
            // SAFETY: Caller guarantees `fast_table_slot` is a live `CompiledJsFast2`
            // entry in `__indirect_function_table` (or 0, yielding `None`).
            let Some(f): Option<CompiledJsFast2> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0, a1)
        }
        3 => {
            // SAFETY: Caller guarantees `fast_table_slot` is a live `CompiledJsFast3`
            // entry in `__indirect_function_table` (or 0, yielding `None`).
            let Some(f): Option<CompiledJsFast3> =
                (unsafe { std::mem::transmute(fast_table_slot as usize) })
            else {
                return crate::value::V_EMPTY;
            };
            f(rt_ptr, env_ref, this_bits, a0, a1, a2)
        }
        _ => crate::value::V_EMPTY,
    }
}

/// Invokes a native x86-64 register-ABI compiled JS function (`fast_arity` in `0..=3`)
/// through `Runtime::func_table`.
///
/// # Safety
/// - `rt_ptr` must be the valid address of the active `Runtime`.
/// - `fast_table_slot` must reference a live compiled JS fast entry point matching `arity`.
#[cfg(not(target_arch = "wasm32"))]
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

        // Newer completion C stashed during callback A.
        host_stash_cqes(&[GuestCqe {
            user_data: 3,
            status: 30,
            aux: 0,
        }]);
        // Undispatched remainder [B1, B2] re-stashed at front on early exit.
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
