//! Guest-side `sho.ring_enter` completion-ring bindings for `sho_js.wasm`.
//!
//! All kernel interactions (logging, bounded IPC, and capability-gated dynamic
//! WebAssembly loading) flow through the single `sho.ring_enter` import.

#[cfg(target_arch = "wasm32")]
const OP_LOG: u16 = 1;
#[cfg(target_arch = "wasm32")]
const OP_IPC_SEND: u16 = 2;
#[cfg(target_arch = "wasm32")]
const OP_IPC_RECV: u16 = 3;
#[cfg(target_arch = "wasm32")]
const OP_TIMEOUT: u16 = 4;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_COMPILE: u16 = 6;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_INSTANTIATE: u16 = 7;
#[cfg(target_arch = "wasm32")]
const MODULE_INSTANTIATE_NO_ENV: u16 = 1;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_UNLOAD: u16 = 8;
#[cfg(target_arch = "wasm32")]
const OP_CLOCK_NOW: u16 = 9;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_CALL: u16 = 10;

#[cfg(target_arch = "wasm32")]
const RING_EBUFFER_TOO_SMALL: i32 = -5;
#[cfg(target_arch = "wasm32")]
const RING_ETRAP: i32 = -9;

#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_I32: u8 = 0;
#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_I64: u8 = 1;
#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_F32: u8 = 2;
#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_F64: u8 = 3;
#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_EXTERNREF: u8 = 4;
#[cfg(target_arch = "wasm32")]
const MODULE_CALL_TAG_FUNCREF: u8 = 5;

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

#[cfg(target_arch = "wasm32")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GuestSqe {
    opcode: u16,
    flags: u16,
    handle: u32,
    ptr: u32,
    len: u32,
    arg: u64,
    user_data: u64,
}

#[cfg(target_arch = "wasm32")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GuestCqe {
    user_data: u64,
    status: i32,
    aux: u32,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "sho")]
unsafe extern "C" {
    fn ring_enter(sq_ptr: i32, sq_len: i32, cq_ptr: i32, cq_cap: i32, min_complete: i32) -> i32;
}

#[cfg(target_arch = "wasm32")]
fn ring_submit_one(sqe: GuestSqe) -> GuestCqe {
    let mut cqe = GuestCqe::default();
    let rc = unsafe { ring_enter((&raw const sqe) as i32, 1, (&raw mut cqe) as i32, 1, 1) };
    if rc < 0 {
        GuestCqe {
            user_data: sqe.user_data,
            status: rc,
            aux: 0,
        }
    } else {
        cqe
    }
}

#[cfg(target_arch = "wasm32")]
pub fn host_log(msg: &str) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_LOG,
        ptr: msg.as_ptr() as u32,
        len: msg.len() as u32,
        user_data: 1,
        ..GuestSqe::default()
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_log(_msg: &str) {}

#[cfg(target_arch = "wasm32")]
pub fn host_ipc_send(handle: i32, data: &[u8]) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_IPC_SEND,
        handle: handle as u32,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        user_data: 2,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_send(_handle: i32, _data: &[u8]) -> i32 {
    -1
}

/// Receives one complete IPC message into `buf`, transparently growing `buf`
/// on `RING_EBUFFER_TOO_SMALL` (`-5`) using the exact required length reported in `cqe.aux`.
#[cfg(target_arch = "wasm32")]
pub fn host_ipc_recv(handle: i32, buf: &mut Vec<u8>) -> i32 {
    const MAX_RECV_GROW_BYTES: usize = 16 * 1024 * 1024;
    if buf.is_empty() {
        buf.resize(4096, 0);
    }
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_IPC_RECV,
            handle: handle as u32,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            user_data: 3,
            ..GuestSqe::default()
        });
        if cqe.status == -5 {
            let needed = cqe.aux as usize;
            if needed == 0 || needed > MAX_RECV_GROW_BYTES || needed <= buf.len() {
                return -5;
            }
            buf.resize(needed, 0);
            continue;
        }
        return cqe.status;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_ipc_recv(_handle: i32, _buf: &mut Vec<u8>) -> i32 {
    -1
}

/// Compiles a generated WebAssembly binary via `sho.ring_enter` (`OP_MODULE_COMPILE`),
/// returning its opaque module handle on success.
#[cfg(target_arch = "wasm32")]
pub fn host_module_compile(wasm: &[u8]) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_COMPILE,
        ptr: wasm.as_ptr() as u32,
        len: wasm.len() as u32,
        user_data: 6,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_compile(_wasm: &[u8]) -> Result<u32, i32> {
    Err(-1)
}

/// Instantiates a compiled module into this domain's `Store` linked against
/// `"env"` (this module's exports), registering all exported functions into
/// `__indirect_function_table` and writing their table slot indices into `out_slots`.
#[cfg(target_arch = "wasm32")]
pub fn host_module_instantiate(mod_id: u32, out_slots: &mut [u32]) -> Result<usize, i32> {
    host_module_instantiate_flags(mod_id, out_slots, 0)
}

/// Instantiates an untrusted user `WebAssembly.Module` with empty imports
/// (`MODULE_INSTANTIATE_NO_ENV`), preventing access to the JS engine's `"env"`
/// memory or internal runtime helpers.
#[cfg(target_arch = "wasm32")]
pub fn host_module_instantiate_isolated(mod_id: u32, out_slots: &mut [u32]) -> Result<usize, i32> {
    host_module_instantiate_flags(mod_id, out_slots, MODULE_INSTANTIATE_NO_ENV)
}

#[cfg(target_arch = "wasm32")]
fn host_module_instantiate_flags(
    mod_id: u32,
    out_slots: &mut [u32],
    flags: u16,
) -> Result<usize, i32> {
    let byte_len = out_slots.len() * 4;
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_INSTANTIATE,
        flags,
        handle: mod_id,
        ptr: out_slots.as_mut_ptr() as u32,
        len: byte_len as u32,
        user_data: 7,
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

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_instantiate_isolated(
    _mod_id: u32,
    _out_slots: &mut [u32],
) -> Result<usize, i32> {
    Err(-1)
}

/// Unloads a dynamically compiled module, nulling its table slots so stale calls trap.
#[cfg(target_arch = "wasm32")]
pub fn host_module_unload(mod_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_UNLOAD,
        handle: mod_id,
        user_data: 8,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_unload(_mod_id: u32) -> Result<(), i32> {
    Err(-1)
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
            b[off..off + 16].fill(0);
            match arg {
                HostModuleVal::I32(v) => {
                    b[off] = MODULE_CALL_TAG_I32;
                    b[off + 8..off + 16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
                }
                HostModuleVal::I64(v) => {
                    b[off] = MODULE_CALL_TAG_I64;
                    b[off + 8..off + 16].copy_from_slice(&(v as u64).to_le_bytes());
                }
                HostModuleVal::F32(v) => {
                    b[off] = MODULE_CALL_TAG_F32;
                    b[off + 8..off + 16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
                }
                HostModuleVal::F64(v) => {
                    b[off] = MODULE_CALL_TAG_F64;
                    b[off + 8..off + 16].copy_from_slice(&v.to_bits().to_le_bytes());
                }
                HostModuleVal::ExternRef(None) => {
                    b[off] = MODULE_CALL_TAG_EXTERNREF;
                    b[off + 1] = 0;
                }
                HostModuleVal::ExternRef(Some(v)) => {
                    b[off] = MODULE_CALL_TAG_EXTERNREF;
                    b[off + 1] = 1;
                    b[off + 8..off + 16].copy_from_slice(&v.to_le_bytes());
                }
                HostModuleVal::FuncRef(None) => {
                    b[off] = MODULE_CALL_TAG_FUNCREF;
                    b[off + 1] = 0;
                }
                HostModuleVal::FuncRef(Some(slot)) => {
                    b[off] = MODULE_CALL_TAG_FUNCREF;
                    b[off + 1] = 1;
                    b[off + 8..off + 16].copy_from_slice(&u64::from(slot).to_le_bytes());
                }
            }
        }
    };
    encode_args(&mut buf);
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_CALL,
        handle: table_slot,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        user_data: 10,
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
            user_data: 10,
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
    let mut results = Vec::with_capacity(ret_count);
    for i in 0..ret_count {
        let off = 8 + i * 16;
        let tag = buf[off];
        let flags = buf[off + 1];
        let payload = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
        let val = match tag {
            MODULE_CALL_TAG_I32 => HostModuleVal::I32(payload as u32 as i32),
            MODULE_CALL_TAG_I64 => HostModuleVal::I64(payload as i64),
            MODULE_CALL_TAG_F32 => HostModuleVal::F32(f32::from_bits(payload as u32)),
            MODULE_CALL_TAG_F64 => HostModuleVal::F64(f64::from_bits(payload)),
            MODULE_CALL_TAG_EXTERNREF => {
                HostModuleVal::ExternRef(if flags == 0 { None } else { Some(payload) })
            }
            MODULE_CALL_TAG_FUNCREF => HostModuleVal::FuncRef(if flags == 0 {
                None
            } else {
                Some(payload as u32)
            }),
            _ => return Err(HostModuleCallError::Ring(-6)),
        };
        results.push(val);
    }
    Ok(results)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_module_call(
    _table_slot: u32,
    _args: &[HostModuleVal],
    _expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    Err(HostModuleCallError::Ring(-1))
}

/// Reads current UTC wall-clock epoch milliseconds via `sho.ring_enter` (`OP_CLOCK_NOW`).
#[cfg(target_arch = "wasm32")]
pub fn host_clock_now_ms() -> i64 {
    let mut buf = [0u8; 8];
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_CLOCK_NOW,
        ptr: buf.as_mut_ptr() as u32,
        len: 8,
        user_data: 9,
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

/// Parks the domain fiber for `ns` nanoseconds via `sho.ring_enter` (`OP_TIMEOUT`).
#[cfg(target_arch = "wasm32")]
pub fn host_timeout_ns(ns: u64) -> i32 {
    ring_submit_one(GuestSqe {
        opcode: OP_TIMEOUT,
        arg: ns,
        user_data: 4,
        ..GuestSqe::default()
    })
    .status
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_timeout_ns(_ns: u64) -> i32 {
    0
}

/// Uniform native ABI signature for every JS-to-WASM compiled function:
/// `(rt_ptr, ret_slot, this_slot, args_base, argc, env_ref) -> status (0 = ok, 1 = throw)`.
pub type CompiledJsFn = extern "C" fn(u32, u32, u32, u32, u32, u32) -> i32;

/// Invokes a dynamically loaded JS-to-WASM function registered in
/// `__indirect_function_table` at `table_slot` via a single `call_indirect`.
///
/// # Safety
/// - `rt_ptr` must be the valid linear-memory address of the active `Runtime`
///   whose outer Rust borrow is dormant for the duration of this call.
/// - `table_slot` must reference a validated compiled JS function with
///   signature [`CompiledJsFn`] (or `0`, which returns `1` without calling).
#[cfg(target_arch = "wasm32")]
#[inline]
pub unsafe fn call_compiled_js(
    table_slot: u32,
    rt_ptr: u32,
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
    f(rt_ptr, ret_slot, this_slot, args_base, argc, env_ref)
}

/// Host-target stub for [`call_compiled_js`].
///
/// # Safety
/// Matches the `wasm32` signature; never invokes indirect code on host targets.
#[cfg(not(target_arch = "wasm32"))]
pub unsafe fn call_compiled_js(
    _table_slot: u32,
    _rt_ptr: u32,
    _ret_slot: u32,
    _this_slot: u32,
    _args_base: u32,
    _argc: u32,
    _env_ref: u32,
) -> i32 {
    1
}
