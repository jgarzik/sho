//! Guest-side `sho.ring_enter` completion-ring bindings for `shomado_js.wasm`.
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
const OP_MODULE_UNLOAD: u16 = 8;
#[cfg(target_arch = "wasm32")]
const OP_CLOCK_NOW: u16 = 9;
#[cfg(target_arch = "wasm32")]
const OP_MODULE_CALL: u16 = 10;
#[cfg(target_arch = "wasm32")]
const OP_WASM_CTL: u16 = 11;
#[cfg(target_arch = "wasm32")]
const OP_RANDOM_BYTES: u16 = 12;

#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_NEW: u16 = 1;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_GROW: u16 = 2;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_READ: u16 = 3;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_WRITE: u16 = 4;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_MEM_SIZE: u16 = 5;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_NEW: u16 = 6;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_GET: u16 = 7;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_SET: u16 = 8;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_GROW: u16 = 9;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_TABLE_SIZE: u16 = 10;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_NEW: u16 = 11;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_GET: u16 = 12;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_GLOBAL_SET: u16 = 13;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_FUNC_SIG: u16 = 14;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_EXTERNREF_LIVE_IDS: u16 = 15;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_INSTANTIATE: u16 = 16;
#[cfg(target_arch = "wasm32")]
const WASM_CTL_RES_FREE: u16 = 17;

#[cfg(target_arch = "wasm32")]
const RING_EBUFFER_TOO_SMALL: i32 = -5;
#[cfg(target_arch = "wasm32")]
const RING_ETRAP: i32 = -9;

const MODULE_CALL_TAG_I32: u8 = 0;
const MODULE_CALL_TAG_I64: u8 = 1;
const MODULE_CALL_TAG_F32: u8 = 2;
const MODULE_CALL_TAG_F64: u8 = 3;
const MODULE_CALL_TAG_EXTERNREF: u8 = 4;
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
    let byte_len = out_slots.len() * 4;
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_MODULE_INSTANTIATE,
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
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_new(_initial: u32, _max: Option<u32>) -> Result<u32, i32> {
    Err(-1)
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
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_grow(_mem_id: u32, _delta: u32) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_size(mem_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_SIZE,
        handle: mem_id,
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_size(_mem_id: u32) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_read(mem_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_READ,
        handle: mem_id,
        ptr: dst.as_mut_ptr() as u32,
        len: dst.len() as u32,
        arg: offset as u64,
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_read(_mem_id: u32, _offset: usize, _dst: &mut [u8]) -> Result<(), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_mem_write(mem_id: u32, offset: usize, src: &[u8]) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_MEM_WRITE,
        handle: mem_id,
        ptr: src.as_ptr() as u32,
        len: src.len() as u32,
        arg: offset as u64,
        user_data: 11,
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_mem_write(_mem_id: u32, _offset: usize, _src: &[u8]) -> Result<(), i32> {
    Err(-1)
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
        user_data: 11,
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
    _elem_tag: u8,
    _initial: u32,
    _max: Option<u32>,
    _init: HostModuleVal,
) -> Result<u32, i32> {
    Err(-1)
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
pub fn host_wasm_table_get(_table_id: u32, _index: u32) -> Result<HostModuleVal, i32> {
    Err(-1)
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
pub fn host_wasm_table_set(_table_id: u32, _index: u32, _val: HostModuleVal) -> Result<(), i32> {
    Err(-1)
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
pub fn host_wasm_table_grow(_table_id: u32, _delta: u32, _init: HostModuleVal) -> Result<u32, i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_table_size(table_id: u32) -> Result<u32, i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_TABLE_SIZE,
        handle: table_id,
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_table_size(_table_id: u32) -> Result<u32, i32> {
    Err(-1)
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
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(cqe.aux)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_new(
    _val_tag: u8,
    _mutable: bool,
    _init: HostModuleVal,
) -> Result<u32, i32> {
    Err(-1)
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
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        decode_host_module_val(&buf).ok_or(-6)
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_get(_global_id: u32) -> Result<HostModuleVal, i32> {
    Err(-1)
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
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_global_set(_global_id: u32, _val: HostModuleVal) -> Result<(), i32> {
    Err(-1)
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
        user_data: 11,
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
            user_data: 11,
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
pub fn host_wasm_func_sig(_table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    let mut buf = vec![0u8; 8 + 256 * 8];
    let mut cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_EXTERNREF_LIVE_IDS,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        user_data: 11,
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
            user_data: 11,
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
    Err(-1)
}

#[cfg(target_arch = "wasm32")]
pub fn host_wasm_res_free(kind: u64, res_id: u32) -> Result<(), i32> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_WASM_CTL,
        flags: WASM_CTL_RES_FREE,
        handle: res_id,
        arg: kind,
        user_data: 11,
        ..GuestSqe::default()
    });
    if cqe.status == 0 {
        Ok(())
    } else {
        Err(cqe.status)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn host_wasm_res_free(_kind: u64, _res_id: u32) -> Result<(), i32> {
    Ok(())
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
    _mod_id: u32,
    _imports: &[HostWasmImport],
    _expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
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
        user_data: 12,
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
