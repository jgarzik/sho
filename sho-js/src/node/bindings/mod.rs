//! Native Rust host bindings for the opt-in `shojs` Node.js / Web runtime.
//!
//! All capabilities flow through `sho.ring_enter` (`OP_FS_*`, `OP_NET_*`,
//! `OP_DNS_RESOLVE`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`, `OP_TIMEOUT`)
//! and the `shojs` pure-Rust `HostServiceBroker` IPC channel. Nothing here adds
//! external crate dependencies or ambient authority.

mod encoding;
mod fs;
mod http;
mod net;
mod proc;
mod svc;
mod vm;

use encoding::{
    b_buf_alloc, b_buf_concat, b_buf_index_of, b_byte_length, b_decode_bytes, b_encode_string,
    b_random_bytes, b_random_fill,
};
use fs::{
    b_fs_chmod_sync, b_fs_close_sync, b_fs_fchmod_sync, b_fs_fstat_sync, b_fs_fsync_sync,
    b_fs_link_at_sync, b_fs_link_sync, b_fs_mkdir_at_sync, b_fs_mkdir_sync, b_fs_open_at_sync,
    b_fs_open_dir_sync, b_fs_open_sync, b_fs_read_async, b_fs_read_file_async, b_fs_read_file_sync,
    b_fs_read_sync, b_fs_readdir_fd_sync, b_fs_readdir_sync, b_fs_readlink_at_sync,
    b_fs_readlink_sync, b_fs_rename_at_sync, b_fs_rename_sync, b_fs_stat_async, b_fs_stat_at_sync,
    b_fs_stat_sync, b_fs_symlink_at_sync, b_fs_symlink_sync, b_fs_truncate_fd_sync,
    b_fs_unlink_at_sync, b_fs_unlink_sync, b_fs_utimens_sync, b_fs_utimes_sync, b_fs_write_async,
    b_fs_write_file_sync, b_fs_write_nonblock, b_fs_write_sync,
};
use http::{
    b_http_collect_headers, b_http_format_head, b_http_frame_chunk, b_http_parse_chunked,
    b_http_parse_head, b_http_validate_header, b_ws_decode_frame, b_ws_encode_frame,
};
use net::{
    b_dgram_bind, b_dgram_connect, b_dgram_recv, b_dgram_send, b_dgram_socket, b_dgram_sockopt,
    b_dns_resolve, b_io_cancel, b_io_set_ref, b_net_accept_start, b_net_addr, b_net_connect,
    b_net_listen, b_net_recv, b_net_send, b_net_set_opt, b_net_shutdown, decode_sockaddr_wire_one,
    format_decoded_addr,
};
use proc::{b_proc_kill, b_proc_run_sync, b_proc_spawn, b_proc_wait_async, b_proc_wait_sync};
use svc::{
    b_crypto_cipher, b_crypto_dh, b_crypto_hash, b_crypto_hkdf, b_crypto_hmac, b_crypto_keygen,
    b_crypto_pbkdf2, b_crypto_scrypt, b_crypto_sign, b_crypto_verify, b_fs_is_dir_writable,
    b_fs_realpath_sync, b_os_info, b_tls_client_new, b_tls_close, b_tls_feed, b_tls_server_new,
    b_tty_info, b_tty_set_raw, b_tty_watch_resize, b_worker_parent_post, b_worker_post,
    b_worker_set_handler, b_worker_set_ref, b_worker_spawn, b_worker_terminate, b_zlib_close,
    b_zlib_feed, b_zlib_op, b_zlib_open,
};
use vm::{
    b_builtin_modules, b_capture_stack_files, b_compile_cjs_wrapper, b_ensure_bundle_loaded,
    b_is_file_esm, b_node_manifest, b_require_esm_sync, b_resolve_module, b_set_node_hooks,
    b_vm_run_in_context, b_vm_run_in_this_context,
};

use crate::ext::{AsyncContextSnapshot, HostClassOps, HostPropDescriptor, HostPropResult};
use crate::gc::{ArrayBufferData, JsObject, ObjectKind, PropertyAttrs, TypedArrayKind};
use crate::host::{
    CLOCK_MONOTONIC_NS, GuestCqe, HostSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT,
    IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, OP_FS_READ, OP_IO_POLL, OP_TIMEOUT, RING_EBUFFER_TOO_SMALL,
    RING_ECANCELED, RING_ECLOSED, RING_EINVAL, RING_EIO, RING_ENOENT, RING_EPERM, RING_MORE,
    host_clock_now_ms, host_clock_read_u64, host_poll_sync, host_ring_submit_one,
};
use crate::node::{
    EVT_TTY_RESIZE, EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, PendingAsyncOp, SVC_CHDIR,
    StatRecord, arm_ipc_recv_with_size, normalize_posix_path,
};
use crate::runtime::Runtime;
use crate::typed_array::typed_array_live_len;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

// ---------------------------------------------------------------------------
// Helpers: Byte views, Uint8Array allocation, error creation
// ---------------------------------------------------------------------------

pub(crate) fn alloc_uint8_array(rt: &mut Runtime, data: Vec<u8>) -> JsResult<JsValue> {
    alloc_u8_with_proto(
        rt,
        data,
        rt.intrinsics.typed_array_protos[TypedArrayKind::Uint8.intrinsic_index()],
    )
}

/// Allocates a Node `Buffer` (backed by an owned `ArrayBuffer`) directly with
/// `Buffer.prototype` when initialized, avoiding an extra JS `new Buffer(...)`
/// wrapper allocation.
pub(crate) fn alloc_buffer(rt: &mut Runtime, data: Vec<u8>) -> JsResult<JsValue> {
    let proto = crate::node::node_state(rt)
        .and_then(|n| n.root("bufferProto"))
        .and_then(|v| v.as_object_ref())
        .unwrap_or(rt.intrinsics.typed_array_protos[TypedArrayKind::Uint8.intrinsic_index()]);
    alloc_u8_with_proto(rt, data, proto)
}

fn alloc_u8_with_proto(rt: &mut Runtime, data: Vec<u8>, proto: GcRef) -> JsResult<JsValue> {
    let len = data.len();
    let mut ab_obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    ab_obj.kind = ObjectKind::ArrayBuffer(Box::new(ArrayBufferData {
        data: crate::gc::AbBytes::Owned(data),
        max_byte_length: len,
        resizable: false,
        detached: false,
        wasm_memory: None,
    }));
    let ab_ref = rt.heap.alloc_object(ab_obj);
    let saved = rt.shadow.sp();
    rt.root_push(JsValue::from_object(ab_ref))?;
    let mut ta_obj = JsObject::new_ordinary(Some(proto));
    ta_obj.kind = ObjectKind::TypedArray(rt.heap.make_typed_array_data(
        ab_ref,
        TypedArrayKind::Uint8,
        0,
        len,
        false,
    ));
    let ta_ref = rt.heap.alloc_object(ta_obj);
    rt.heap.get_object_mut(proto).is_proto = true;
    if rt.fast_ta_valid != 0
        && proto != rt.intrinsics.typed_array_protos[TypedArrayKind::Uint8.intrinsic_index()]
        && rt.has_own_property(proto, crate::intern::SYM_LENGTH)
    {
        rt.fast_ta_valid = 0;
    }
    rt.shadow.pop_to(saved);
    Ok(JsValue::from_object(ta_ref))
}

/// Zero-copy slice reference into a JS `TypedArray`, `DataView`, `ArrayBuffer`,
/// or `SharedArrayBuffer` backing storage: `(buffer_gc_ref, start, end)`.
pub(super) fn borrow_js_bytes(rt: &Runtime, val: JsValue) -> Option<(GcRef, usize, usize)> {
    let r = val.as_object_ref()?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::TypedArray(ta) => {
            let ta = *ta;
            let len = typed_array_live_len(&rt.heap, ta)?;
            let byte_len = len * ta.kind.elem_size();
            let start = ta.byte_offset;
            let end = start + byte_len;
            match &rt.heap.get_object(ta.buffer).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached && end <= ab.data.len() => {
                    Some((ta.buffer, start, end))
                }
                ObjectKind::SharedArrayBuffer(sab) if end <= sab.data.len() => {
                    Some((ta.buffer, start, end))
                }
                _ => None,
            }
        }
        ObjectKind::DataView(dv) => {
            let dv = **dv;
            match &rt.heap.get_object(dv.buffer).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                    let end = if dv.auto_length {
                        ab.data.len()
                    } else {
                        (dv.byte_offset + dv.byte_length).min(ab.data.len())
                    };
                    Some((dv.buffer, dv.byte_offset.min(end), end))
                }
                ObjectKind::SharedArrayBuffer(sab) => {
                    let end = if dv.auto_length {
                        sab.data.len()
                    } else {
                        (dv.byte_offset + dv.byte_length).min(sab.data.len())
                    };
                    Some((dv.buffer, dv.byte_offset.min(end), end))
                }
                _ => None,
            }
        }
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some((r, 0, ab.data.len())),
        ObjectKind::SharedArrayBuffer(sab) => Some((r, 0, sab.data.len())),
        _ => None,
    }
}

/// Borrows the raw byte slice of `buf_ref` at `[start..end]`.
#[inline]
pub(super) fn js_buf_slice(rt: &Runtime, buf_ref: GcRef, start: usize, end: usize) -> &[u8] {
    match &rt.heap.get_object(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) => &ab.data[start..end],
        ObjectKind::SharedArrayBuffer(sab) => &sab.data[start..end],
        _ => &[],
    }
}

/// Borrows a mutable byte slice of `buf_ref` at `[start..end]`.
#[inline]
pub(super) fn js_buf_slice_mut(
    rt: &mut Runtime,
    buf_ref: GcRef,
    start: usize,
    end: usize,
) -> &mut [u8] {
    match &mut rt.heap.get_object_mut(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) => &mut ab.data[start..end],
        ObjectKind::SharedArrayBuffer(sab) => &mut sab.data[start..end],
        _ => &mut [],
    }
}

/// Extracts a byte slice copy from a `TypedArray`, `DataView`, `ArrayBuffer`,
/// `SharedArrayBuffer`, or UTF-8 string.
pub(crate) fn extract_bytes(rt: &mut Runtime, val: JsValue) -> JsResult<Vec<u8>> {
    if let Some(r) = val.as_object_ref() {
        match &rt.heap.get_object(r).kind {
            ObjectKind::TypedArray(ta) => {
                let ta = *ta;
                let Some(len) = typed_array_live_len(&rt.heap, ta) else {
                    return Ok(Vec::new());
                };
                let byte_len = len * ta.kind.elem_size();
                let start = ta.byte_offset;
                let end = start + byte_len;
                let bytes = match &rt.heap.get_object(ta.buffer).kind {
                    ObjectKind::ArrayBuffer(ab) if !ab.detached && end <= ab.data.len() => {
                        ab.data[start..end].to_vec()
                    }
                    ObjectKind::SharedArrayBuffer(sab) if end <= sab.data.len() => {
                        sab.data[start..end].to_vec()
                    }
                    _ => Vec::new(),
                };
                return Ok(bytes);
            }
            ObjectKind::DataView(dv) => {
                let dv = **dv;
                let bytes = match &rt.heap.get_object(dv.buffer).kind {
                    ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                        let end = if dv.auto_length {
                            ab.data.len()
                        } else {
                            (dv.byte_offset + dv.byte_length).min(ab.data.len())
                        };
                        ab.data[dv.byte_offset.min(end)..end].to_vec()
                    }
                    ObjectKind::SharedArrayBuffer(sab) => {
                        let end = if dv.auto_length {
                            sab.data.len()
                        } else {
                            (dv.byte_offset + dv.byte_length).min(sab.data.len())
                        };
                        sab.data[dv.byte_offset.min(end)..end].to_vec()
                    }
                    _ => Vec::new(),
                };
                return Ok(bytes);
            }
            ObjectKind::ArrayBuffer(ab) if !ab.detached => return Ok(ab.data.to_vec()),
            ObjectKind::SharedArrayBuffer(sab) => return Ok(sab.data.clone()),
            _ => {}
        }
    }
    if val.is_string() {
        return Ok(rt.to_string_rust(val)?.into_bytes());
    }
    rt.throw_type_error("Expected Buffer, TypedArray, ArrayBuffer, or string");
    Err(JsThrow)
}

/// Copies `src` bytes into a JS `TypedArray`/`ArrayBuffer` starting at `offset`.
pub(super) fn write_into_js_bytes(
    rt: &mut Runtime,
    target: JsValue,
    offset: usize,
    src: &[u8],
) -> JsResult<usize> {
    let Some(r) = target.as_object_ref() else {
        rt.throw_type_error("Expected Uint8Array or Buffer");
        return Err(JsThrow);
    };
    let (buf_ref, base, cap) = match &rt.heap.get_object(r).kind {
        ObjectKind::TypedArray(ta) => {
            let ta = *ta;
            let len = typed_array_live_len(&rt.heap, ta).unwrap_or(0);
            (ta.buffer, ta.byte_offset, len * ta.kind.elem_size())
        }
        ObjectKind::ArrayBuffer(ab) if !ab.detached => (r, 0, ab.data.len()),
        ObjectKind::SharedArrayBuffer(sab) => (r, 0, sab.data.len()),
        _ => {
            rt.throw_type_error("Expected Uint8Array or Buffer");
            return Err(JsThrow);
        }
    };
    if offset >= cap {
        return Ok(0);
    }
    let n = src.len().min(cap - offset);
    let start = base + offset;
    match &mut rt.heap.get_object_mut(buf_ref).kind {
        ObjectKind::ArrayBuffer(ab) if !ab.detached && start + n <= ab.data.len() => {
            ab.data[start..start + n].copy_from_slice(&src[..n]);
        }
        ObjectKind::SharedArrayBuffer(sab) if start + n <= sab.data.len() => {
            sab.data[start..start + n].copy_from_slice(&src[..n]);
        }
        _ => {}
    }
    Ok(n)
}

/// Extracts the real positive Linux `errno` from `cqe.aux` when present,
/// preserving synthetic negative `RING_*` status codes when `cqe.aux == 0`
/// (such as capability sandbox denials).
#[inline]
pub(super) fn cqe_err(cqe: GuestCqe) -> i32 {
    if cqe.aux > 0
        && matches!(
            cqe.status,
            RING_EIO | RING_EPERM | RING_ECLOSED | RING_EINVAL | RING_ECANCELED | RING_ENOENT
        )
    {
        cqe.aux as i32
    } else {
        cqe.status
    }
}

pub(crate) fn ring_status_to_code(status: i32) -> (&'static str, &'static str) {
    crate::node::manifest::lookup_ring_errno(status)
}

pub(super) fn make_sys_error(
    rt: &mut Runtime,
    status: i32,
    syscall: &str,
    path: Option<&str>,
) -> JsResult<JsValue> {
    let (code, desc) = ring_status_to_code(status);
    let msg = match path {
        Some(p) => format!("{code}: {desc}, {syscall} '{p}'"),
        None => format!("{code}: {desc}, {syscall}"),
    };
    let err_val = rt.alloc_error(rt.intrinsics.error_proto, "Error", &msg);
    let err_ref = err_val.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    rt.root_push(err_val)?;
    let sym_code = rt.interner.intern("code");
    let code_val = rt.alloc_string(code.to_owned());
    rt.define_own_data_property(err_ref, sym_code, code_val, PropertyAttrs::DATA_DEFAULT);
    let sym_errno = rt.interner.intern("errno");
    rt.define_own_data_property(
        err_ref,
        sym_errno,
        JsValue::from_i32(status),
        PropertyAttrs::DATA_DEFAULT,
    );
    let sym_sys = rt.interner.intern("syscall");
    let sys_val = rt.alloc_string(syscall.to_owned());
    rt.define_own_data_property(err_ref, sym_sys, sys_val, PropertyAttrs::DATA_DEFAULT);
    if let Some(p) = path {
        let sym_path = rt.interner.intern("path");
        let p_val = rt.alloc_string(p.to_owned());
        rt.define_own_data_property(err_ref, sym_path, p_val, PropertyAttrs::DATA_DEFAULT);
    }
    rt.shadow.pop_to(saved);
    Ok(err_val)
}

pub(super) fn throw_sys_error(
    rt: &mut Runtime,
    status: i32,
    syscall: &str,
    path: Option<&str>,
) -> JsThrow {
    if let Ok(err) = make_sys_error(rt, status, syscall, path) {
        rt.pending_exception = err;
    }
    JsThrow
}

pub(super) fn throw_msg_error(rt: &mut Runtime, msg: &str) -> JsThrow {
    let err_val = rt.alloc_error(rt.intrinsics.error_proto, "Error", msg);
    rt.pending_exception = err_val;
    JsThrow
}

pub(super) fn set_prop(rt: &mut Runtime, obj: GcRef, name: &str, val: JsValue) {
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(obj, sym, val, PropertyAttrs::DATA_DEFAULT);
}

pub(super) fn stat_to_js_object(rt: &mut Runtime, st: StatRecord) -> JsResult<JsValue> {
    let proto = crate::node::node_state(rt)
        .and_then(|n| n.root("statsProto"))
        .and_then(|v| v.as_object_ref())
        .unwrap_or(rt.intrinsics.object_proto);
    let r = rt.alloc_object_with_proto(Some(proto));
    let obj = JsValue::from_object(r);
    let saved = rt.shadow.sp();
    rt.root_push(obj)?;
    let atime_ms = (st.atime_sec as f64) * 1000.0 + f64::from(st.atime_nsec) / 1e6;
    let mtime_ms = (st.mtime_sec as f64) * 1000.0 + f64::from(st.mtime_nsec) / 1e6;
    let btime_ms = if st.btime_sec > 0 {
        (st.btime_sec as f64) * 1000.0 + f64::from(st.btime_nsec) / 1e6
    } else {
        mtime_ms
    };
    // Reuse a cached hidden-class shape for all 14 Stats fields so every
    // statSync/fstatSync fills slots directly with zero interning/transitions.
    let stats_shape =
        if let Some(cached) = crate::node::node_state(rt).and_then(|n| n.stats_shape()) {
            cached
        } else {
            let mut s = crate::gc::ShapeTable::EMPTY;
            for name in [
                "dev",
                "ino",
                "mode",
                "nlink",
                "uid",
                "gid",
                "rdev",
                "size",
                "blksize",
                "blocks",
                "atimeMs",
                "mtimeMs",
                "ctimeMs",
                "birthtimeMs",
            ] {
                let sym = rt.interner.intern(name);
                let (next, _) = rt
                    .shapes
                    .transition_add(s, sym, PropertyAttrs::DATA_DEFAULT);
                s = next;
            }
            if let Some(node) = crate::node::node_state_mut(rt) {
                node.set_stats_shape(s);
            }
            s
        };
    let o = rt.heap.get_object_mut(r);
    o.shape = stats_shape;
    o.slots.resize(14, JsValue::UNDEFINED);
    o.slots[0] = JsValue::from_number(st.dev as f64);
    o.slots[1] = JsValue::from_number(st.ino as f64);
    o.slots[2] = JsValue::from_number(f64::from(st.mode));
    o.slots[3] = JsValue::from_number(f64::from(st.nlink));
    o.slots[4] = JsValue::from_number(f64::from(st.uid));
    o.slots[5] = JsValue::from_number(f64::from(st.gid));
    o.slots[6] = JsValue::from_i32(0);
    o.slots[7] = JsValue::from_number(st.size as f64);
    o.slots[8] = JsValue::from_number(f64::from(st.blksize));
    o.slots[9] = JsValue::from_number(st.blocks as f64);
    o.slots[10] = JsValue::from_number(atime_ms);
    o.slots[11] = JsValue::from_number(mtime_ms);
    o.slots[12] = JsValue::from_number(mtime_ms);
    o.slots[13] = JsValue::from_number(btime_ms);
    rt.shadow.pop_to(saved);
    Ok(obj)
}

pub(super) fn arg_str(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<String> {
    rt.to_string_rust(args.get(idx).copied().unwrap_or(JsValue::UNDEFINED))
}

pub(super) fn arg_f64(
    rt: &mut Runtime,
    args: &[JsValue],
    idx: usize,
    default: f64,
) -> JsResult<f64> {
    match args.get(idx).copied() {
        None => Ok(default),
        Some(v) if v.is_undefined() => Ok(default),
        Some(v) => rt.to_number(v),
    }
}

pub(super) fn arg_u32(
    rt: &mut Runtime,
    args: &[JsValue],
    idx: usize,
    default: u32,
) -> JsResult<u32> {
    let n = arg_f64(rt, args, idx, f64::from(default))?;
    if !n.is_finite() || n < 0.0 {
        Ok(default)
    } else {
        Ok(n as u32)
    }
}

pub(super) fn arg_bool(rt: &Runtime, args: &[JsValue], idx: usize) -> bool {
    args.get(idx).copied().is_some_and(|v| rt.to_boolean(v))
}

pub(super) fn resolve_abs_path(rt: &Runtime, raw: &str) -> String {
    let cwd = crate::node::node_state(rt).map_or("/", |n| n.cwd());
    if raw.starts_with('/') {
        normalize_posix_path(raw)
    } else if cwd == "/" {
        normalize_posix_path(&format!("/{raw}"))
    } else {
        normalize_posix_path(&format!("{cwd}/{raw}"))
    }
}

pub(super) fn resolve_cap_for_js(
    rt: &mut Runtime,
    raw: &str,
    syscall: &str,
) -> JsResult<(u32, String, String)> {
    let res = match crate::node::node_state(&*rt) {
        Some(node) => node.resolve_dir_cap(raw),
        None => Err(RING_EPERM),
    };
    match res {
        Ok((dir_h, rel)) => Ok((dir_h, rel, String::new())),
        Err(code) => Err(throw_sys_error(rt, code, syscall, Some(raw))),
    }
}

// ---------------------------------------------------------------------------
// HostObject `process.env` live proxy (exercises `HostClassOps::get_own_property`)
// ---------------------------------------------------------------------------

fn env_hook_get(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    _receiver: JsValue,
) -> JsResult<HostPropResult<JsValue>> {
    let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
        return Ok(HostPropResult::NotHandled);
    };
    let val = crate::node::node_state_mut(rt).and_then(|n| n.env().get(&k).cloned());
    match val {
        Some(v) => Ok(HostPropResult::Handled(rt.alloc_string(v))),
        None => Ok(HostPropResult::NotHandled),
    }
}

fn env_hook_set(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    value: JsValue,
    _receiver: JsValue,
    _strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
        return Ok(HostPropResult::NotHandled);
    };
    let v = rt.to_string_rust(value)?;
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.env_mut().insert(k, v);
    }
    Ok(HostPropResult::Handled(true))
}

fn env_hook_has(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<bool>> {
    let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
        return Ok(HostPropResult::NotHandled);
    };
    let present = crate::node::node_state_mut(rt).is_some_and(|n| n.env().contains_key(&k));
    if present {
        Ok(HostPropResult::Handled(true))
    } else {
        Ok(HostPropResult::NotHandled)
    }
}

fn env_hook_delete(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
    _strict: bool,
) -> JsResult<HostPropResult<bool>> {
    let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
        return Ok(HostPropResult::NotHandled);
    };
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.env_mut().remove(&k);
    }
    Ok(HostPropResult::Handled(true))
}

fn env_hook_get_own_property(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<Option<HostPropDescriptor>>> {
    let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
        return Ok(HostPropResult::NotHandled);
    };
    let val = crate::node::node_state_mut(rt).and_then(|n| n.env().get(&k).cloned());
    match val {
        Some(v) => {
            let s = rt.alloc_string(v);
            Ok(HostPropResult::Handled(Some(HostPropDescriptor {
                value: s,
                writable: true,
                enumerable: true,
                configurable: true,
            })))
        }
        None => Ok(HostPropResult::NotHandled),
    }
}

fn env_hook_own_keys(rt: &mut Runtime, _obj: GcRef, _payload: u64) -> JsResult<Vec<SymId>> {
    let keys: Vec<String> = crate::node::node_state_mut(rt)
        .map(|n| n.env().keys().cloned().collect())
        .unwrap_or_default();
    Ok(keys.iter().map(|k| rt.interner.intern(k)).collect())
}

// ---------------------------------------------------------------------------
// Async ring completion callbacks (bridge CQE -> JS callback)
// ---------------------------------------------------------------------------

pub(super) fn invoke_js_cb(rt: &mut Runtime, cb: JsValue, args: &[JsValue]) -> JsResult<()> {
    if !rt.is_callable(cb) {
        return Ok(());
    }
    let saved = rt.shadow.sp();
    if rt.try_root_push(cb).is_none() {
        return Ok(());
    }
    for &a in args {
        if rt.try_root_push(a).is_none() {
            rt.shadow.pop_to(saved);
            return Ok(());
        }
    }
    let res = rt.call_value(cb, JsValue::UNDEFINED, args).map(|_| ());
    rt.shadow.pop_to(saved);
    res
}

pub(super) fn on_async_status_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if !op.buf.is_empty() {
        let buf = std::mem::take(&mut op.buf);
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_send_buf(buf);
        }
    }
    let second = if cqe.status < 0 {
        JsValue::from_i32(cqe_err(cqe))
    } else {
        JsValue::from_number(f64::from(cqe.aux))
    };
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(cqe.status), second])
}

pub(super) fn on_async_read_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status < 0 {
        let buf = std::mem::take(&mut op.buf);
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_read_buf(buf);
        }
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[
                JsValue::from_i32(cqe.status),
                JsValue::NULL,
                JsValue::from_i32(cqe_err(cqe)),
            ],
        );
    }
    let n = (cqe.status as usize).min(op.buf.len());
    let data = if n == 0 {
        let buf = std::mem::take(&mut op.buf);
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_read_buf(buf);
        }
        Vec::new()
    } else if n.saturating_mul(2) >= op.buf.capacity() {
        // Zero-copy handoff: move the filled Vec directly into JS Buffer storage!
        let mut buf = std::mem::take(&mut op.buf);
        buf.truncate(n);
        buf
    } else {
        // Small packet (e.g. 64 B ping-pong or small HTTP header): copy only `n`
        // bytes so we don't pin a 64 KiB ArrayBuffer, and recycle `op.buf` to the pool!
        let out = op.buf[..n].to_vec();
        let buf = std::mem::take(&mut op.buf);
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_read_buf(buf);
        }
        out
    };
    let chunk = alloc_buffer(rt, data)?;
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(n as i32), chunk])
}

pub(super) fn on_async_stat_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status < 0 {
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[
                JsValue::from_i32(cqe.status),
                JsValue::NULL,
                JsValue::from_i32(cqe_err(cqe)),
            ],
        );
    }
    let Some(st) = StatRecord::from_le_bytes(&op.buf) else {
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[
                JsValue::from_i32(RING_EIO),
                JsValue::NULL,
                JsValue::from_i32(RING_EIO),
            ],
        );
    };
    let obj = stat_to_js_object(rt, st)?;
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(0), obj])
}

pub(super) fn on_async_accept_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status < 0 {
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[
                JsValue::from_i32(cqe.status),
                JsValue::from_i32(0),
                JsValue::from_bool(false),
                JsValue::from_i32(cqe_err(cqe)),
            ],
        );
    }
    let client_fd = cqe.aux;
    let more = cqe.status == RING_MORE;
    invoke_js_cb(
        rt,
        op.js_cb,
        &[
            JsValue::from_i32(0),
            JsValue::from_number(f64::from(client_fd)),
            JsValue::from_bool(more),
        ],
    )
}

pub(super) fn on_async_dns_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status < 0 {
        return invoke_js_cb(
            rt,
            op.js_cb,
            &[JsValue::from_i32(cqe.status), JsValue::NULL],
        );
    }
    let total = (cqe.status as usize).min(op.buf.len());
    let mut pos = 0usize;
    let mut items = Vec::new();
    let saved = rt.shadow.sp();
    while pos < total {
        let Some((addr, _port, fam, scope_id, step)) =
            decode_sockaddr_wire_one(&op.buf[pos..total])
        else {
            break;
        };
        pos += step;
        let rec = rt.alloc_ordinary_object();
        let rec_ref = rec.as_object_ref().unwrap();
        if rt.try_root_push(rec).is_none() {
            break;
        }
        let formatted_addr = format_decoded_addr(rt, addr, fam, scope_id);
        let s = rt.alloc_string(formatted_addr);
        set_prop(rt, rec_ref, "address", s);
        set_prop(
            rt,
            rec_ref,
            "family",
            JsValue::from_i32(if fam == "IPv6" { 6 } else { 4 }),
        );
        items.push(rec);
    }
    let arr = rt.alloc_array(items);
    rt.shadow.pop_to(saved);
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(0), arr])
}

pub(super) fn on_worker_evt_ipc(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    let handle = op.tag as u32;
    let is_parent_rx = crate::node::node_state(rt)
        .is_some_and(|n| n.boot().parent_rx != 0 && n.boot().parent_rx == handle);
    if is_parent_rx {
        if let Some(n) = crate::node::node_state_mut(rt) {
            n.set_parent_rx_ud(None);
        }
    } else if let Some(n) = crate::node::node_state_mut(rt) {
        n.set_evt_rx_ud(None);
    }

    let rearm = |rt: &mut Runtime, buf_size: usize| {
        if let Some(node) = crate::node::node_state(rt) {
            let keep_refed = if is_parent_rx {
                node.parent_port_refed()
            } else {
                node.active_refed_workers() > 0
            };
            if keep_refed || !is_parent_rx {
                let new_ud =
                    arm_ipc_recv_with_size(rt, handle, keep_refed, buf_size, on_worker_evt_ipc);
                if let Some(node) = crate::node::node_state_mut(rt) {
                    if is_parent_rx {
                        node.set_parent_rx_ud(Some(new_ud));
                    } else {
                        node.set_evt_rx_ud(Some(new_ud));
                    }
                }
            }
        }
    };

    if cqe.status == RING_EBUFFER_TOO_SMALL {
        let needed = (cqe.aux as usize)
            .max(op.buf.len().saturating_mul(2))
            .min(16 * 1024 * 1024);
        rearm(rt, needed);
        return Ok(());
    }
    if cqe.status < 0 {
        if cqe.status != RING_ECLOSED && cqe.status != RING_ECANCELED {
            rearm(rt, 64 * 1024);
        }
        return Ok(());
    }
    let n = (cqe.status as usize).min(op.buf.len());
    let payload = op.buf[..n].to_vec();

    // Re-arm BEFORE dispatching so nested worker/resize events stay live.
    rearm(rt, 64 * 1024);

    if !is_parent_rx && payload.len() >= 5 && payload[0] == EVT_TTY_RESIZE {
        let resize_cb = crate::node::node_state(rt)
            .and_then(|n| n.root("ttyResizeHandler"))
            .unwrap_or(JsValue::UNDEFINED);
        if rt.is_callable(resize_cb) {
            return invoke_js_cb(rt, resize_cb, &[]);
        }
        return Ok(());
    }

    let handler = crate::node::node_state(rt)
        .and_then(|n| n.root("workerEventHandler"))
        .unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(handler) {
        return Ok(());
    }

    if is_parent_rx {
        let s = rt.alloc_string(String::from_utf8_lossy(&payload).into_owned());
        return invoke_js_cb(
            rt,
            handler,
            &[
                JsValue::from_i32(0), // parent_rx tag
                JsValue::from_i32(0),
                s,
            ],
        );
    }

    if payload.len() < 5 {
        return Ok(());
    }
    let tag = payload[0];
    let wid = u32::from_le_bytes(payload[1..5].try_into().unwrap());
    match tag {
        EVT_WORKER_MSG | EVT_WORKER_ERR => {
            let text = String::from_utf8_lossy(&payload[5..]).into_owned();
            let s = rt.alloc_string(text);
            invoke_js_cb(
                rt,
                handler,
                &[
                    JsValue::from_i32(i32::from(tag)),
                    JsValue::from_number(f64::from(wid)),
                    s,
                ],
            )
        }
        EVT_WORKER_EXIT => {
            let code = if payload.len() >= 9 {
                i32::from_le_bytes(payload[5..9].try_into().unwrap())
            } else {
                0
            };
            invoke_js_cb(
                rt,
                handler,
                &[
                    JsValue::from_i32(i32::from(EVT_WORKER_EXIT)),
                    JsValue::from_number(f64::from(wid)),
                    JsValue::from_i32(code),
                ],
            )
        }
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Host Binding Functions
// ---------------------------------------------------------------------------

fn b_boot_config(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let Some(boot) = crate::node::node_state(rt).map(|n| n.boot().clone()) else {
        return Ok(JsValue::UNDEFINED);
    };
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    rt.root_push(obj)?;
    let version = rt.alloc_string(shoken::version());
    set_prop(rt, r, "version", version);
    let mode_s = rt.alloc_string(boot.mode);
    set_prop(rt, r, "mode", mode_s);
    let entry_v = match boot.entry_path {
        Some(p) => rt.alloc_string(p),
        None => JsValue::NULL,
    };
    set_prop(rt, r, "entryPath", entry_v);
    let pat_v = match boot.test_name_pattern {
        Some(p) => rt.alloc_string(p),
        None => JsValue::NULL,
    };
    set_prop(rt, r, "testNamePattern", pat_v);
    set_prop(
        rt,
        r,
        "workerId",
        JsValue::from_number(f64::from(boot.worker_id)),
    );
    set_prop(
        rt,
        r,
        "isMainThread",
        JsValue::from_bool(boot.worker_id == 0),
    );
    set_prop(rt, r, "printResult", JsValue::from_bool(boot.print_result));
    let stdin_h = crate::node::node_state(rt).map_or(0, |n| n.stdin_handle());
    set_prop(
        rt,
        r,
        "stdinHandle",
        JsValue::from_number(f64::from(stdin_h)),
    );
    set_prop(rt, r, "ipcFd", JsValue::from_number(f64::from(boot.ipc_fd)));
    let ipc_ser = rt.alloc_string(if boot.ipc_serialization.is_empty() {
        "json".to_owned()
    } else {
        boot.ipc_serialization
    });
    set_prop(rt, r, "ipcSerialization", ipc_ser);
    let wd_v = match boot.worker_data_json {
        Some(s) => rt.alloc_string(s),
        None => JsValue::NULL,
    };
    set_prop(rt, r, "workerDataJson", wd_v);

    let mut cond_vals = Vec::with_capacity(boot.conditions.len());
    for c in &boot.conditions {
        let s = rt.alloc_string(c.clone());
        rt.root_push(s)?;
        cond_vals.push(s);
    }
    let conds = rt.alloc_array(cond_vals);
    set_prop(rt, r, "conditions", conds);

    let mut preload_vals = Vec::with_capacity(boot.preloads.len());
    for p in &boot.preloads {
        let s = rt.alloc_string(p.clone());
        rt.root_push(s)?;
        preload_vals.push(s);
    }
    let preloads = rt.alloc_array(preload_vals);
    set_prop(rt, r, "preloads", preloads);
    set_prop(
        rt,
        r,
        "memoryLimit",
        JsValue::from_number(rt.max_memory_bytes as f64),
    );

    let mut exec_vals = Vec::with_capacity(boot.exec_argv.len());
    for a in &boot.exec_argv {
        let s = rt.alloc_string(a.clone());
        rt.root_push(s)?;
        exec_vals.push(s);
    }
    let exec_argv = rt.alloc_array(exec_vals);
    set_prop(rt, r, "execArgv", exec_argv);

    let mut sandbox_vals = Vec::with_capacity(boot.sandbox_argv.len());
    for a in &boot.sandbox_argv {
        let s = rt.alloc_string(a.clone());
        rt.root_push(s)?;
        sandbox_vals.push(s);
    }
    let sandbox_argv = rt.alloc_array(sandbox_vals);
    set_prop(rt, r, "sandboxArgv", sandbox_argv);

    Ok(obj)
}

fn b_argv(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let argv = crate::node::node_state_mut(rt)
        .map(|n| n.argv().to_vec())
        .unwrap_or_default();
    let mut vals = Vec::with_capacity(argv.len());
    for a in argv {
        let s = rt.alloc_string(a);
        rt.root_push(s)?;
        vals.push(s);
    }
    Ok(rt.alloc_array(vals))
}

fn b_cwd(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let cwd = crate::node::node_state(rt).map_or_else(|| "/".to_owned(), |n| n.cwd().to_owned());
    Ok(rt.alloc_string(cwd))
}

fn b_chdir(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let target = arg_str(rt, args, 0)?;
    let abs = resolve_abs_path(rt, &target);
    let st_res = match crate::node::node_state(&*rt) {
        Some(node) => node.fs_stat_sync(&abs, false),
        None => Err(RING_EPERM),
    };
    let st = match st_res {
        Ok(s) => s,
        Err(code) => return Err(throw_sys_error(rt, code, "chdir", Some(&target))),
    };
    if !st.is_dir() {
        return Err(throw_sys_error(rt, RING_EINVAL, "chdir", Some(&target)));
    }
    if let Some(node) = crate::node::node_state(&*rt) {
        let _ = node.service_call(SVC_CHDIR, abs.as_bytes());
    }
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_cwd(abs);
    }
    Ok(JsValue::UNDEFINED)
}

fn b_create_env_proxy(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let class_id = rt.register_host_class(HostClassOps {
        get: Some(env_hook_get),
        set: Some(env_hook_set),
        has: Some(env_hook_has),
        delete: Some(env_hook_delete),
        get_own_property: Some(env_hook_get_own_property),
        own_keys: Some(env_hook_own_keys),
        trace: None,
        finalize: None,
    });
    let proto = rt.intrinsics.object_proto;
    let obj_ref = rt.alloc_host_object(class_id, 0, Some(proto));
    Ok(JsValue::from_object(obj_ref))
}

fn b_exit(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let code = arg_f64(rt, args, 0, 0.0)? as i32;
    // Flush any queued nonblocking async I/O SQEs (e.g. `socket.write('bye')`
    // immediately before `process.exit(0)`) before tearing down the event loop.
    crate::node::flush_queued_sqes_nonblocking(rt);
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_exit_code(Some(code));
    }
    rt.request_exit();
    rt.pending_exception = JsValue::UNDEFINED;
    Err(JsThrow)
}

fn b_set_exit_code(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    if args.first().is_none_or(|v| v.is_undefined()) {
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_exit_code(None);
        }
    } else {
        let code = arg_f64(rt, args, 0, 0.0)? as i32;
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_exit_code(Some(code));
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn b_get_exit_code(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    match crate::node::node_state(rt).and_then(|n| n.exit_code()) {
        Some(c) => Ok(JsValue::from_i32(c)),
        None => Ok(JsValue::UNDEFINED),
    }
}

fn b_write_stdio(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 1)?;
    let bytes = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    if let Some(node) = crate::node::node_state(&*rt) {
        node.write_stdio(fd == 2, &bytes);
    } else {
        crate::host::host_log(&String::from_utf8_lossy(&bytes));
    }
    Ok(JsValue::from_number(bytes.len() as f64))
}

fn b_read_stdin_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let max_bytes = (arg_u32(rt, args, 0, 65536)? as usize).clamp(1, MAX_IO_CHUNK_BYTES);
    let handle = crate::node::node_state(rt).map_or(0, |n| n.stdin_handle());
    if handle == 0 {
        return alloc_uint8_array(rt, Vec::new());
    }
    let mut buf = vec![0u8; max_bytes];
    let cqe = host_ring_submit_one(HostSqe {
        opcode: OP_FS_READ,
        handle,
        ptr: buf.as_mut_ptr() as usize,
        len: buf.len() as u32,
        arg: u64::MAX,
        ..HostSqe::default()
    });
    if cqe.status <= 0 {
        return alloc_uint8_array(rt, Vec::new());
    }
    buf.truncate((cqe.status as usize).min(buf.len()));
    alloc_uint8_array(rt, buf)
}

fn b_hrtime_ns(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let ns = host_clock_read_u64(CLOCK_MONOTONIC_NS)
        .unwrap_or_else(|| (host_clock_now_ms().max(0) as u64).saturating_mul(1_000_000));
    let bi = crate::bigint::JsBigInt::from_u64(ns);
    let r = rt.heap.alloc_bigint(bi);
    Ok(JsValue::from_bigint(r))
}

fn b_clock_read_ns(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let flags = arg_u32(rt, args, 0, u32::from(CLOCK_MONOTONIC_NS))? as u16;
    let Some(ns) = host_clock_read_u64(flags) else {
        return Err(throw_sys_error(rt, RING_EINVAL, "clock_gettime", None));
    };
    let bi = crate::bigint::JsBigInt::from_u64(ns);
    let r = rt.heap.alloc_bigint(bi);
    Ok(JsValue::from_bigint(r))
}

fn b_stdio_handles(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let (h0, h1, h2) = crate::node::node_state(rt).map_or((0, 0, 0), |n| n.stdio_handles());
    Ok(rt.alloc_array(vec![
        JsValue::from_number(f64::from(h0)),
        JsValue::from_number(f64::from(h1)),
        JsValue::from_number(f64::from(h2)),
    ]))
}

/// Synchronous multiplexed `OP_TIMEOUT` + `OP_IO_POLL` wait for `node:wasi` `poll_oneoff`.
/// Input: `Array<{ kind: 0|1|2, handle?: u32, relNs?: BigInt|number }>`.
/// Output: `Array<{ index: number, status: number, aux: number }>`.
fn b_wasi_poll_oneoff(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let arr_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(arr_ref) = arr_val.as_object_ref() else {
        return Ok(rt.alloc_array(Vec::new()));
    };
    let elems: Vec<JsValue> = match &rt.heap.get_object(arr_ref).kind {
        ObjectKind::Array(a) => (0..a.len())
            .map(|i| a.get_val(i).unwrap_or(JsValue::UNDEFINED))
            .collect(),
        _ => return Ok(rt.alloc_array(Vec::new())),
    };
    let mut sqes = Vec::with_capacity(elems.len());
    for item in elems {
        let Some(obj_ref) = item.as_object_ref() else {
            continue;
        };
        let kind_sym = rt.interner.intern("kind");
        let kind = rt
            .get_property_sym(JsValue::from_object(obj_ref), kind_sym)
            .ok()
            .and_then(|v| rt.to_number(v).ok())
            .unwrap_or(0.0) as u32;
        if kind == 0 {
            let rel_sym = rt.interner.intern("relNs");
            let rel_v = rt
                .get_property_sym(JsValue::from_object(obj_ref), rel_sym)
                .unwrap_or(JsValue::from_i32(0));
            let rel_ns = if let Some(bi) = rel_v.as_bigint_ref() {
                rt.heap.get_bigint(bi).to_u64_wrapping()
            } else {
                rt.to_number(rel_v).unwrap_or(0.0).max(0.0) as u64
            };
            sqes.push(HostSqe {
                opcode: OP_TIMEOUT,
                arg: rel_ns,
                ..HostSqe::default()
            });
        } else {
            let h_sym = rt.interner.intern("handle");
            let handle = rt
                .get_property_sym(JsValue::from_object(obj_ref), h_sym)
                .ok()
                .and_then(|v| rt.to_number(v).ok())
                .unwrap_or(0.0) as u32;
            let mask = if kind == 1 {
                IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR
            } else {
                IO_POLL_OUT | IO_POLL_HUP | IO_POLL_ERR
            };
            sqes.push(HostSqe {
                opcode: OP_IO_POLL,
                flags: mask,
                handle,
                ..HostSqe::default()
            });
        }
    }
    let ready = host_poll_sync(&sqes);
    let mut rt = rt.shadow_scope();
    let out = rt.alloc_array(Vec::with_capacity(ready.len()));
    rt.root(out)?;
    let out_ref = out.as_object_ref().expect("array");
    for (idx, cqe) in ready {
        let o_ref = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(o_ref);
        if let ObjectKind::Array(a) = &mut rt.heap.get_object_mut(out_ref).kind {
            a.push(o);
        }
        set_prop(&mut rt, o_ref, "index", JsValue::from_i32(idx as i32));
        set_prop(&mut rt, o_ref, "status", JsValue::from_i32(cqe.status));
        set_prop(
            &mut rt,
            o_ref,
            "aux",
            JsValue::from_number(f64::from(cqe.aux)),
        );
    }
    Ok(out)
}

fn b_perf_now(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    if let Some(now_ns) = host_clock_read_u64(CLOCK_MONOTONIC_NS) {
        let origin_ns = crate::node::node_state(rt).map_or(now_ns, |n| n.boot_mono_ns());
        return Ok(JsValue::from_number(
            now_ns.saturating_sub(origin_ns) as f64 / 1_000_000.0,
        ));
    }
    let now = host_clock_now_ms() as f64;
    let origin = crate::node::node_state(rt).map_or(now, |n| n.boot_ms());
    Ok(JsValue::from_number((now - origin).max(0.0)))
}

fn b_time_origin(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let origin = crate::node::node_state(rt).map_or(0.0, |n| n.boot_ms());
    Ok(JsValue::from_number(origin))
}

fn b_next_tick(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(cb) {
        rt.throw_type_error("Callback must be a function");
        return Err(JsThrow);
    }
    let rest = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        Vec::new()
    };
    let async_ctx = rt.capture_async_context();
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.push_next_tick(cb, rest, async_ctx);
    }
    Ok(JsValue::UNDEFINED)
}

fn b_queue_microtask(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(cb) {
        rt.throw_type_error("Callback must be a function");
        return Err(JsThrow);
    }
    rt.queue_microtask_cb(cb);
    Ok(JsValue::UNDEFINED)
}

fn b_set_timer(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let delay = arg_f64(rt, args, 1, 0.0)?;
    let delay_ms = if delay.is_finite() && delay > 0.0 {
        (delay as i64).min(2_147_483_647)
    } else {
        0
    };
    let is_interval = arg_bool(rt, args, 2);
    let cb_args: Vec<JsValue> = if let Some(arr_v) = args.get(3).copied()
        && let Some(r) = arr_v.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
    {
        elems.to_vec()
    } else {
        Vec::new()
    };
    let iv = if is_interval {
        Some(delay_ms.max(1))
    } else {
        None
    };
    let id = rt.schedule_timer(cb, cb_args, delay_ms, iv, true);
    Ok(JsValue::from_number(f64::from(id)))
}

fn b_clear_timer(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    rt.timers.retain(|t| t.id != id);
    rt.async_waiters.retain(|w| w.timer_id != Some(id));
    Ok(JsValue::UNDEFINED)
}

fn b_set_timer_ref(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let refed = arg_bool(rt, args, 1);
    for t in &mut rt.timers {
        if t.id == id {
            t.refed = refed;
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn b_set_immediate(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !rt.is_callable(cb) {
        rt.throw_type_error("Callback must be a function");
        return Err(JsThrow);
    }
    let cb_args: Vec<JsValue> = if let Some(arr_v) = args.get(1).copied()
        && let Some(r) = arr_v.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
    {
        elems.to_vec()
    } else {
        Vec::new()
    };
    let async_ctx = rt.capture_async_context();
    let id =
        crate::node::node_state_mut(rt).map_or(0, |n| n.schedule_immediate(cb, cb_args, async_ctx));
    Ok(JsValue::from_number(f64::from(id)))
}

fn b_async_ctx_get(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    Ok(rt.async_context())
}

fn b_async_ctx_set(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    Ok(rt.set_async_context(val))
}

fn b_async_exec_id(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    Ok(JsValue::from_number(rt.execution_async_id() as f64))
}

fn b_async_trigger_id(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    Ok(JsValue::from_number(rt.trigger_async_id() as f64))
}

fn b_async_next_id(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    Ok(JsValue::from_number(rt.alloc_async_id() as f64))
}

fn b_async_scope_swap(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let ctx = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let async_id = arg_f64(rt, args, 1, 1.0)?.max(0.0) as u64;
    let trigger_async_id = arg_f64(rt, args, 2, 0.0)?.max(0.0) as u64;
    let prev = rt.enter_async_context(AsyncContextSnapshot {
        context: ctx,
        async_id,
        trigger_async_id,
    });
    let mut rt = rt.shadow_scope();
    rt.root(prev.context)?;
    Ok(rt.alloc_array(vec![
        prev.context,
        JsValue::from_number(prev.async_id as f64),
        JsValue::from_number(prev.trigger_async_id as f64),
    ]))
}

fn b_clear_immediate(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.clear_immediate(id);
    }
    Ok(JsValue::UNDEFINED)
}

fn b_set_immediate_ref(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let refed = arg_bool(rt, args, 1);
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_immediate_ref(id, refed);
    }
    Ok(JsValue::UNDEFINED)
}

// ---------------------------------------------------------------------------
// Binding Object Construction
// ---------------------------------------------------------------------------

fn register_binding_fn(
    rt: &mut Runtime,
    obj: GcRef,
    name: &str,
    cb: crate::ext::HostFnCallback,
    arity: u32,
) {
    let id = rt.register_host_fn(cb);
    let f_ref = rt.alloc_host_fn(name, id, arity, false);
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(
        obj,
        sym,
        JsValue::from_object(f_ref),
        PropertyAttrs::DATA_DEFAULT,
    );
}

/// Allocates the internal native binding object passed exclusively to the
/// Node.js JS runtime bootstrap (`globals.js` and lazy per-module bundles).
pub fn create_internal_binding_object(rt: &mut Runtime) -> JsResult<JsValue> {
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    rt.root_push(obj)?;

    // Boot / Process / Timers / Stdio
    register_binding_fn(rt, r, "bootConfig", b_boot_config, 0);
    register_binding_fn(rt, r, "nodeManifest", b_node_manifest, 0);
    register_binding_fn(rt, r, "argv", b_argv, 0);
    register_binding_fn(rt, r, "cwd", b_cwd, 0);
    register_binding_fn(rt, r, "chdir", b_chdir, 1);
    register_binding_fn(rt, r, "createEnvProxy", b_create_env_proxy, 0);
    register_binding_fn(rt, r, "exit", b_exit, 1);
    register_binding_fn(rt, r, "setExitCode", b_set_exit_code, 1);
    register_binding_fn(rt, r, "getExitCode", b_get_exit_code, 0);
    register_binding_fn(rt, r, "writeStdio", b_write_stdio, 2);
    register_binding_fn(rt, r, "readStdinSync", b_read_stdin_sync, 1);
    register_binding_fn(rt, r, "hrtimeNs", b_hrtime_ns, 0);
    register_binding_fn(rt, r, "clockReadNs", b_clock_read_ns, 1);
    register_binding_fn(rt, r, "stdioHandles", b_stdio_handles, 0);
    register_binding_fn(rt, r, "wasiPollOneoff", b_wasi_poll_oneoff, 1);
    register_binding_fn(rt, r, "perfNow", b_perf_now, 0);
    register_binding_fn(rt, r, "timeOrigin", b_time_origin, 0);
    register_binding_fn(rt, r, "nextTick", b_next_tick, 1);
    register_binding_fn(rt, r, "queueMicrotask", b_queue_microtask, 1);
    register_binding_fn(rt, r, "setTimer", b_set_timer, 4);
    register_binding_fn(rt, r, "clearTimer", b_clear_timer, 1);
    register_binding_fn(rt, r, "setTimerRef", b_set_timer_ref, 2);
    register_binding_fn(rt, r, "setImmediate", b_set_immediate, 2);
    register_binding_fn(rt, r, "clearImmediate", b_clear_immediate, 1);
    register_binding_fn(rt, r, "setImmediateRef", b_set_immediate_ref, 2);
    register_binding_fn(rt, r, "asyncCtxGet", b_async_ctx_get, 0);
    register_binding_fn(rt, r, "asyncCtxSet", b_async_ctx_set, 1);
    register_binding_fn(rt, r, "asyncExecId", b_async_exec_id, 0);
    register_binding_fn(rt, r, "asyncTriggerId", b_async_trigger_id, 0);
    register_binding_fn(rt, r, "asyncNextId", b_async_next_id, 0);
    register_binding_fn(rt, r, "asyncScopeSwap", b_async_scope_swap, 3);

    // Encoding / Buffer / Random
    register_binding_fn(rt, r, "encodeString", b_encode_string, 2);
    register_binding_fn(rt, r, "byteLength", b_byte_length, 2);
    register_binding_fn(rt, r, "decodeBytes", b_decode_bytes, 4);
    register_binding_fn(rt, r, "bufIndexOf", b_buf_index_of, 4);
    register_binding_fn(rt, r, "bufConcat", b_buf_concat, 2);
    register_binding_fn(rt, r, "bufAlloc", b_buf_alloc, 1);
    register_binding_fn(rt, r, "randomBytes", b_random_bytes, 1);
    register_binding_fn(rt, r, "randomFill", b_random_fill, 3);

    // Filesystem
    register_binding_fn(rt, r, "fsOpenSync", b_fs_open_sync, 3);
    register_binding_fn(rt, r, "fsCloseSync", b_fs_close_sync, 1);
    register_binding_fn(rt, r, "fsReadSync", b_fs_read_sync, 5);
    register_binding_fn(rt, r, "fsWriteSync", b_fs_write_sync, 5);
    register_binding_fn(rt, r, "fsWriteNonblock", b_fs_write_nonblock, 2);
    register_binding_fn(rt, r, "fsReadFileSync", b_fs_read_file_sync, 1);
    register_binding_fn(rt, r, "fsWriteFileSync", b_fs_write_file_sync, 4);
    register_binding_fn(rt, r, "fsStatSync", b_fs_stat_sync, 2);
    register_binding_fn(rt, r, "fsFstatSync", b_fs_fstat_sync, 1);
    register_binding_fn(rt, r, "fsReaddirSync", b_fs_readdir_sync, 1);
    register_binding_fn(rt, r, "fsMkdirSync", b_fs_mkdir_sync, 2);
    register_binding_fn(rt, r, "fsUnlinkSync", b_fs_unlink_sync, 2);
    register_binding_fn(rt, r, "fsRenameSync", b_fs_rename_sync, 2);
    register_binding_fn(rt, r, "fsFsyncSync", b_fs_fsync_sync, 2);
    register_binding_fn(rt, r, "fsSymlinkSync", b_fs_symlink_sync, 2);
    register_binding_fn(rt, r, "fsReadlinkSync", b_fs_readlink_sync, 1);
    register_binding_fn(rt, r, "fsLinkSync", b_fs_link_sync, 2);
    register_binding_fn(rt, r, "fsUtimesSync", b_fs_utimes_sync, 6);
    register_binding_fn(rt, r, "fsChmodSync", b_fs_chmod_sync, 2);
    register_binding_fn(rt, r, "fsFchmodSync", b_fs_fchmod_sync, 2);
    register_binding_fn(rt, r, "fsOpenDirSync", b_fs_open_dir_sync, 1);
    register_binding_fn(rt, r, "fsOpenAtSync", b_fs_open_at_sync, 4);
    register_binding_fn(rt, r, "fsStatAtSync", b_fs_stat_at_sync, 3);
    register_binding_fn(rt, r, "fsReaddirFdSync", b_fs_readdir_fd_sync, 2);
    register_binding_fn(rt, r, "fsMkdirAtSync", b_fs_mkdir_at_sync, 3);
    register_binding_fn(rt, r, "fsUnlinkAtSync", b_fs_unlink_at_sync, 3);
    register_binding_fn(rt, r, "fsRenameAtSync", b_fs_rename_at_sync, 4);
    register_binding_fn(rt, r, "fsTruncateFdSync", b_fs_truncate_fd_sync, 2);
    register_binding_fn(rt, r, "fsUtimensSync", b_fs_utimens_sync, 7);
    register_binding_fn(rt, r, "fsLinkAtSync", b_fs_link_at_sync, 5);
    register_binding_fn(rt, r, "fsSymlinkAtSync", b_fs_symlink_at_sync, 3);
    register_binding_fn(rt, r, "fsReadlinkAtSync", b_fs_readlink_at_sync, 3);
    register_binding_fn(rt, r, "fsRealpathSync", b_fs_realpath_sync, 1);
    register_binding_fn(rt, r, "fsIsDirWritable", b_fs_is_dir_writable, 1);
    register_binding_fn(rt, r, "fsReadAsync", b_fs_read_async, 5);
    register_binding_fn(rt, r, "fsReadFileAsync", b_fs_read_file_async, 3);
    register_binding_fn(rt, r, "fsWriteAsync", b_fs_write_async, 4);
    register_binding_fn(rt, r, "fsStatAsync", b_fs_stat_async, 3);

    // Net / DNS
    register_binding_fn(rt, r, "netListen", b_net_listen, 4);
    register_binding_fn(rt, r, "netAddr", b_net_addr, 2);
    register_binding_fn(rt, r, "netAcceptStart", b_net_accept_start, 3);
    register_binding_fn(rt, r, "netConnect", b_net_connect, 4);
    register_binding_fn(rt, r, "netRecv", b_net_recv, 4);
    register_binding_fn(rt, r, "netSend", b_net_send, 3);
    register_binding_fn(rt, r, "netShutdown", b_net_shutdown, 3);
    register_binding_fn(rt, r, "netSetOpt", b_net_set_opt, 3);
    register_binding_fn(rt, r, "ioCancel", b_io_cancel, 1);
    register_binding_fn(rt, r, "ioSetRef", b_io_set_ref, 2);
    register_binding_fn(rt, r, "dnsResolve", b_dns_resolve, 3);
    register_binding_fn(rt, r, "dgramSocket", b_dgram_socket, 5);
    register_binding_fn(rt, r, "dgramBind", b_dgram_bind, 4);
    register_binding_fn(rt, r, "dgramConnect", b_dgram_connect, 5);
    register_binding_fn(rt, r, "dgramSend", b_dgram_send, 6);
    register_binding_fn(rt, r, "dgramRecv", b_dgram_recv, 4);
    register_binding_fn(rt, r, "dgramSockopt", b_dgram_sockopt, 5);

    // HTTP/1.1 native parser & wire framing + RFC 6455 WebSocket frames
    register_binding_fn(rt, r, "httpValidateHeader", b_http_validate_header, 2);
    register_binding_fn(rt, r, "httpCollectHeaders", b_http_collect_headers, 1);
    register_binding_fn(rt, r, "httpParseHead", b_http_parse_head, 3);
    register_binding_fn(rt, r, "httpParseChunked", b_http_parse_chunked, 2);
    register_binding_fn(rt, r, "httpFormatHead", b_http_format_head, 5);
    register_binding_fn(rt, r, "httpFrameChunk", b_http_frame_chunk, 3);
    register_binding_fn(rt, r, "wsEncodeFrame", b_ws_encode_frame, 4);
    register_binding_fn(rt, r, "wsDecodeFrame", b_ws_decode_frame, 3);

    // Subprocess
    register_binding_fn(rt, r, "procSpawn", b_proc_spawn, 8);
    register_binding_fn(rt, r, "procWaitAsync", b_proc_wait_async, 3);
    register_binding_fn(rt, r, "procWaitSync", b_proc_wait_sync, 1);
    register_binding_fn(rt, r, "procKill", b_proc_kill, 2);
    register_binding_fn(rt, r, "procRunSync", b_proc_run_sync, 5);

    // Service Broker: OS / Zlib / Crypto / TLS / Workers
    register_binding_fn(rt, r, "osInfo", b_os_info, 0);
    register_binding_fn(rt, r, "ttyInfo", b_tty_info, 1);
    register_binding_fn(rt, r, "ttySetRaw", b_tty_set_raw, 2);
    register_binding_fn(rt, r, "ttyWatchResize", b_tty_watch_resize, 0);
    register_binding_fn(rt, r, "zlibOp", b_zlib_op, 3);
    register_binding_fn(rt, r, "zlibOpen", b_zlib_open, 2);
    register_binding_fn(rt, r, "zlibFeed", b_zlib_feed, 3);
    register_binding_fn(rt, r, "zlibClose", b_zlib_close, 1);
    register_binding_fn(rt, r, "cryptoHash", b_crypto_hash, 2);
    register_binding_fn(rt, r, "cryptoHmac", b_crypto_hmac, 3);
    register_binding_fn(rt, r, "cryptoPbkdf2", b_crypto_pbkdf2, 5);
    register_binding_fn(rt, r, "cryptoHkdf", b_crypto_hkdf, 5);
    register_binding_fn(rt, r, "cryptoScrypt", b_crypto_scrypt, 6);
    register_binding_fn(rt, r, "cryptoCipher", b_crypto_cipher, 7);
    register_binding_fn(rt, r, "cryptoKeygen", b_crypto_keygen, 1);
    register_binding_fn(rt, r, "cryptoSign", b_crypto_sign, 3);
    register_binding_fn(rt, r, "cryptoVerify", b_crypto_verify, 4);
    register_binding_fn(rt, r, "cryptoDh", b_crypto_dh, 2);
    register_binding_fn(rt, r, "tlsClientNew", b_tls_client_new, 4);
    register_binding_fn(rt, r, "tlsServerNew", b_tls_server_new, 3);
    register_binding_fn(rt, r, "tlsFeed", b_tls_feed, 3);
    register_binding_fn(rt, r, "tlsClose", b_tls_close, 1);
    register_binding_fn(rt, r, "workerSpawn", b_worker_spawn, 3);
    register_binding_fn(rt, r, "workerPost", b_worker_post, 2);
    register_binding_fn(rt, r, "workerTerminate", b_worker_terminate, 1);
    register_binding_fn(rt, r, "workerParentPost", b_worker_parent_post, 1);
    register_binding_fn(rt, r, "workerSetRef", b_worker_set_ref, 2);
    register_binding_fn(rt, r, "workerSetHandler", b_worker_set_handler, 1);

    // Loader / VM
    register_binding_fn(rt, r, "resolveModule", b_resolve_module, 3);
    register_binding_fn(rt, r, "builtinModules", b_builtin_modules, 0);
    register_binding_fn(rt, r, "captureStackFiles", b_capture_stack_files, 0);
    register_binding_fn(rt, r, "compileCjsWrapper", b_compile_cjs_wrapper, 2);
    register_binding_fn(rt, r, "isFileEsm", b_is_file_esm, 1);
    register_binding_fn(rt, r, "requireEsmSync", b_require_esm_sync, 1);
    register_binding_fn(rt, r, "setNodeHook", b_set_node_hooks, 2);
    register_binding_fn(rt, r, "vmRunInThisContext", b_vm_run_in_this_context, 2);
    register_binding_fn(rt, r, "vmRunInContext", b_vm_run_in_context, 3);
    register_binding_fn(rt, r, "ensureBundleLoaded", b_ensure_bundle_loaded, 1);

    rt.shadow.pop_to(saved);
    Ok(obj)
}
