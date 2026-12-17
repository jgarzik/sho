//! Native Rust host bindings for the opt-in `shojs` Node.js / Web runtime.
//!
//! All capabilities flow through `sho.ring_enter` (`OP_FS_*`, `OP_NET_*`,
//! `OP_DNS_RESOLVE`, `OP_PROC_*`, `OP_IO_CLOSE`, `OP_RANDOM_BYTES`, `OP_TIMEOUT`)
//! and the `shojs` pure-Rust `HostServiceBroker` IPC channel. Nothing here adds
//! external crate dependencies or ambient authority.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::ext::{HostClassOps, HostPropDescriptor, HostPropResult};
use crate::gc::{
    ArrayBufferData, JsObject, ObjectKind, PropertyAttrs, TypedArrayData, TypedArrayKind,
};
use crate::host::{
    FS_FSYNC_DATA, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL, FS_OPEN_READ,
    FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, GuestCqe,
    GuestSqe, MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, NET_ACCEPT_MULTISHOT, NET_AF_INET,
    NET_AF_INET6, NET_OPT_KEEPALIVE, NET_OPT_NODELAY, NET_OPT_REUSEADDR, NET_SHUT_RD,
    NET_SHUT_RDWR, NET_SHUT_WR, NET_SOCK_STREAM, NET_SOCKOPT_LOCAL_ADDR, NET_SOCKOPT_PEER_ADDR,
    NET_SOCKOPT_SET, OP_CANCEL, OP_DNS_RESOLVE, OP_FS_FSYNC, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ,
    OP_FS_READDIR, OP_FS_RENAME, OP_FS_STAT, OP_FS_UNLINK, OP_FS_WRITE, OP_IO_CLOSE, OP_NET_ACCEPT,
    OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND, OP_NET_SHUTDOWN,
    OP_NET_SOCKET, OP_NET_SOCKOPT, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT,
    PROC_SPAWN_INHERIT_ENV, PROC_SPAWN_PIPE_STDERR, PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT,
    RING_EBUFFER_TOO_SMALL, RING_ECANCELED, RING_ECLOSED, RING_EFAULT, RING_EINVAL, RING_EIO,
    RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_MORE, RING_OK, host_clock_now_ms, host_ipc_send,
    host_next_sync_ud, host_random_bytes, host_ring_enter, host_ring_submit_one, host_stash_cqes,
};
use crate::node::{
    EVT_WORKER_ERR, EVT_WORKER_EXIT, EVT_WORKER_MSG, ImmediateEntry, PendingAsyncOp, SVC_CHDIR,
    SVC_CRYPTO_CIPHER, SVC_CRYPTO_DH, SVC_CRYPTO_HASH, SVC_CRYPTO_HKDF, SVC_CRYPTO_HMAC,
    SVC_CRYPTO_KEYGEN, SVC_CRYPTO_PBKDF2, SVC_CRYPTO_SCRYPT, SVC_CRYPTO_SIGN, SVC_CRYPTO_VERIFY,
    SVC_OS_INFO, SVC_REALPATH, SVC_TLS_CLIENT_NEW, SVC_TLS_CLOSE, SVC_TLS_FEED, SVC_TLS_SERVER_NEW,
    SVC_WORKER_POST, SVC_WORKER_SPAWN, SVC_WORKER_TERMINATE, SVC_ZLIB_CLOSE, SVC_ZLIB_FEED,
    SVC_ZLIB_OP, SVC_ZLIB_OPEN, StatRecord, arm_ipc_recv, arm_ipc_recv_with_size,
    normalize_posix_path, submit_async_op,
};
use crate::runtime::{Runtime, TimerEntry};
use crate::typed_array::typed_array_live_len;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId};

// ---------------------------------------------------------------------------
// Helpers: Byte views, Uint8Array allocation, error creation
// ---------------------------------------------------------------------------

pub(crate) fn alloc_uint8_array(rt: &mut Runtime, data: Vec<u8>) -> JsResult<JsValue> {
    let len = data.len();
    let mut ab_obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    ab_obj.kind = ObjectKind::ArrayBuffer(Box::new(ArrayBufferData {
        data,
        max_byte_length: len,
        resizable: false,
        detached: false,
        wasm_memory: None,
    }));
    let ab_ref = rt.heap.alloc_object(ab_obj);
    let saved = rt.shadow.sp();
    if rt.shadow.push(JsValue::from_object(ab_ref)).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let proto = rt.intrinsics.typed_array_protos[TypedArrayKind::Uint8.intrinsic_index()];
    let mut ta_obj = JsObject::new_ordinary(Some(proto));
    ta_obj.kind = ObjectKind::TypedArray(Box::new(TypedArrayData {
        buffer: ab_ref,
        kind: TypedArrayKind::Uint8,
        byte_offset: 0,
        length: len,
        auto_length: false,
    }));
    let ta_ref = rt.heap.alloc_object(ta_obj);
    rt.shadow.pop_to(saved);
    Ok(JsValue::from_object(ta_ref))
}

/// Extracts a byte slice copy from a `TypedArray`, `DataView`, `ArrayBuffer`,
/// `SharedArrayBuffer`, or UTF-8 string.
pub(crate) fn extract_bytes(rt: &mut Runtime, val: JsValue) -> JsResult<Vec<u8>> {
    if let Some(r) = val.as_object_ref() {
        match &rt.heap.get_object(r).kind {
            ObjectKind::TypedArray(ta) => {
                let ta = **ta;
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
            ObjectKind::ArrayBuffer(ab) if !ab.detached => return Ok(ab.data.clone()),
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
fn write_into_js_bytes(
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
            let ta = **ta;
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
fn cqe_err(cqe: GuestCqe) -> i32 {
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
    match status {
        // Negative `sho.ring_enter` status codes
        RING_ENOENT => ("ENOENT", "no such file or directory"),
        RING_EPERM => ("EACCES", "permission denied"),
        RING_EINVAL => ("EINVAL", "invalid argument"),
        RING_ECLOSED => ("EBADF", "bad file descriptor"),
        RING_ECANCELED => ("ECANCELED", "operation canceled"),
        RING_ELIMIT => ("EMFILE", "resource limit exceeded"),
        RING_EFAULT => ("EFAULT", "bad address"),
        RING_EBUFFER_TOO_SMALL => ("ERANGE", "buffer too small"),
        RING_EIO => ("EIO", "i/o error"),
        // Positive Linux errnos returned by `cqe_err` / `cqe_to_errno` / `NodeState::fs_*`
        1 => ("EPERM", "operation not permitted"),
        2 => ("ENOENT", "no such file or directory"),
        4 => ("EINTR", "interrupted system call"),
        5 => ("EIO", "i/o error"),
        9 => ("EBADF", "bad file descriptor"),
        11 => ("EAGAIN", "resource temporarily unavailable"),
        12 => ("ENOMEM", "not enough memory"),
        13 => ("EACCES", "permission denied"),
        14 => ("EFAULT", "bad address"),
        17 => ("EEXIST", "file already exists"),
        18 => ("EXDEV", "cross-device link not permitted"),
        20 => ("ENOTDIR", "not a directory"),
        21 => ("EISDIR", "illegal operation on a directory"),
        22 => ("EINVAL", "invalid argument"),
        24 => ("EMFILE", "too many open files"),
        28 => ("ENOSPC", "no space left on device"),
        32 => ("EPIPE", "broken pipe"),
        36 => ("ENAMETOOLONG", "name too long"),
        39 => ("ENOTEMPTY", "directory not empty"),
        40 => ("ELOOP", "too many symbolic links encountered"),
        98 => ("EADDRINUSE", "address already in use"),
        99 => ("EADDRNOTAVAIL", "address not available"),
        103 => ("ECONNABORTED", "software caused connection abort"),
        104 => ("ECONNRESET", "connection reset by peer"),
        107 => ("ENOTCONN", "socket is not connected"),
        110 => ("ETIMEDOUT", "connection timed out"),
        111 => ("ECONNREFUSED", "connection refused"),
        113 => ("EHOSTUNREACH", "host is unreachable"),
        125 => ("ECANCELED", "operation canceled"),
        _ => ("EIO", "i/o error"),
    }
}

fn make_sys_error(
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
    if rt.shadow.push(err_val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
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

fn throw_sys_error(rt: &mut Runtime, status: i32, syscall: &str, path: Option<&str>) -> JsThrow {
    if let Ok(err) = make_sys_error(rt, status, syscall, path) {
        rt.pending_exception = err;
    }
    JsThrow
}

fn throw_msg_error(rt: &mut Runtime, msg: &str) -> JsThrow {
    let err_val = rt.alloc_error(rt.intrinsics.error_proto, "Error", msg);
    rt.pending_exception = err_val;
    JsThrow
}

fn set_prop(rt: &mut Runtime, obj: GcRef, name: &str, val: JsValue) {
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(obj, sym, val, PropertyAttrs::DATA_DEFAULT);
}

fn stat_to_js_object(rt: &mut Runtime, st: StatRecord) -> JsResult<JsValue> {
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(obj).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    set_prop(rt, r, "dev", JsValue::from_number(st.dev as f64));
    set_prop(rt, r, "ino", JsValue::from_number(st.ino as f64));
    set_prop(rt, r, "mode", JsValue::from_number(f64::from(st.mode)));
    set_prop(rt, r, "nlink", JsValue::from_number(f64::from(st.nlink)));
    set_prop(rt, r, "uid", JsValue::from_number(f64::from(st.uid)));
    set_prop(rt, r, "gid", JsValue::from_number(f64::from(st.gid)));
    set_prop(rt, r, "size", JsValue::from_number(st.size as f64));
    set_prop(
        rt,
        r,
        "blksize",
        JsValue::from_number(f64::from(st.blksize)),
    );
    set_prop(rt, r, "blocks", JsValue::from_number(st.blocks as f64));
    let atime_ms = (st.atime_sec as f64) * 1000.0 + f64::from(st.atime_nsec) / 1e6;
    let mtime_ms = (st.mtime_sec as f64) * 1000.0 + f64::from(st.mtime_nsec) / 1e6;
    let btime_ms = if st.btime_sec > 0 {
        (st.btime_sec as f64) * 1000.0 + f64::from(st.btime_nsec) / 1e6
    } else {
        mtime_ms
    };
    set_prop(rt, r, "atimeMs", JsValue::from_number(atime_ms));
    set_prop(rt, r, "mtimeMs", JsValue::from_number(mtime_ms));
    set_prop(rt, r, "ctimeMs", JsValue::from_number(mtime_ms));
    set_prop(rt, r, "birthtimeMs", JsValue::from_number(btime_ms));
    rt.shadow.pop_to(saved);
    Ok(obj)
}

fn arg_str(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<String> {
    rt.to_string_rust(args.get(idx).copied().unwrap_or(JsValue::UNDEFINED))
}

fn arg_f64(rt: &mut Runtime, args: &[JsValue], idx: usize, default: f64) -> JsResult<f64> {
    match args.get(idx).copied() {
        None => Ok(default),
        Some(v) if v.is_undefined() => Ok(default),
        Some(v) => rt.to_number(v),
    }
}

fn arg_u32(rt: &mut Runtime, args: &[JsValue], idx: usize, default: u32) -> JsResult<u32> {
    let n = arg_f64(rt, args, idx, f64::from(default))?;
    if !n.is_finite() || n < 0.0 {
        Ok(default)
    } else {
        Ok(n as u32)
    }
}

fn arg_bool(rt: &Runtime, args: &[JsValue], idx: usize) -> bool {
    args.get(idx).copied().is_some_and(|v| rt.to_boolean(v))
}

fn resolve_abs_path(rt: &Runtime, raw: &str) -> String {
    let cwd = rt.node.as_ref().map_or("/", |n| n.cwd.as_str());
    if raw.starts_with('/') {
        normalize_posix_path(raw)
    } else if cwd == "/" {
        normalize_posix_path(&format!("/{raw}"))
    } else {
        normalize_posix_path(&format!("{cwd}/{raw}"))
    }
}

fn resolve_cap_for_js(
    rt: &mut Runtime,
    raw: &str,
    syscall: &str,
) -> JsResult<(u32, String, String)> {
    let abs = resolve_abs_path(rt, raw);
    let res = match rt.node.as_ref() {
        Some(node) => node.resolve_dir_cap(&abs),
        None => Err(RING_EPERM),
    };
    match res {
        Ok((dir_h, rel)) => Ok((dir_h, rel, abs)),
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
    let val = rt.node.as_ref().and_then(|n| {
        n.env
            .iter()
            .find(|(ek, _)| ek == &k)
            .map(|(_, v)| v.clone())
    });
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
    if let Some(node) = rt.node.as_mut() {
        if let Some((_, slot)) = node.env.iter_mut().find(|(ek, _)| ek == &k) {
            *slot = v;
        } else {
            node.env.push((k, v));
        }
    }
    Ok(HostPropResult::Handled(true))
}

fn env_hook_has(
    rt: &mut Runtime,
    _obj: GcRef,
    _payload: u64,
    key: SymId,
) -> JsResult<HostPropResult<bool>> {
    let Some(k) = rt.interner.try_get(key) else {
        return Ok(HostPropResult::NotHandled);
    };
    let present = rt
        .node
        .as_ref()
        .is_some_and(|n| n.env.iter().any(|(ek, _)| ek == k));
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
    if let Some(node) = rt.node.as_mut() {
        node.env.retain(|(ek, _)| ek != &k);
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
    let val = rt.node.as_ref().and_then(|n| {
        n.env
            .iter()
            .find(|(ek, _)| ek == &k)
            .map(|(_, v)| v.clone())
    });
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
    let keys: Vec<String> = rt
        .node
        .as_ref()
        .map(|n| n.env.iter().map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    Ok(keys.iter().map(|k| rt.interner.intern(k)).collect())
}

// ---------------------------------------------------------------------------
// Fast Encoding / Decoding (UTF-8, hex, base64, base64url, latin1, ascii, utf16le)
// ---------------------------------------------------------------------------

fn normalize_encoding(raw: &str) -> &'static str {
    match raw.to_ascii_lowercase().as_str() {
        "" | "utf8" | "utf-8" => "utf8",
        "hex" => "hex",
        "base64" => "base64",
        "base64url" => "base64url",
        "latin1" | "binary" => "latin1",
        "ascii" => "ascii",
        "utf16le" | "utf-16le" | "ucs2" | "ucs-2" => "utf16le",
        _ => "unknown",
    }
}

fn encode_base64(data: &[u8], url_safe: bool) -> String {
    const STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let tbl = if url_safe { URL } else { STD };
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= data.len() {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8) | u32::from(data[i + 2]);
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        out.push(tbl[((n >> 6) & 63) as usize] as char);
        out.push(tbl[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = u32::from(data[i]) << 16;
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        if !url_safe {
            out.push('=');
            out.push('=');
        }
    } else if rem == 2 {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8);
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        out.push(tbl[((n >> 6) & 63) as usize] as char);
        if !url_safe {
            out.push('=');
        }
    }
    out
}

fn decode_base64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64(input: &str) -> Vec<u8> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b == b'=' {
            break;
        }
        if let Some(v) = decode_base64_val(b) {
            vals.push(v);
        }
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = (u32::from(vals[i]) << 18)
            | (u32::from(vals[i + 1]) << 12)
            | (u32::from(vals[i + 2]) << 6)
            | u32::from(vals[i + 3]);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = (u32::from(vals[i]) << 18) | (u32::from(vals[i + 1]) << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let n = (u32::from(vals[i]) << 18)
            | (u32::from(vals[i + 1]) << 12)
            | (u32::from(vals[i + 2]) << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    }
    out
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn encode_string_bytes(s: &str, enc: &str) -> Result<Vec<u8>, &'static str> {
    match normalize_encoding(enc) {
        "utf8" => Ok(s.as_bytes().to_vec()),
        "latin1" | "ascii" => Ok(s.encode_utf16().map(|u| (u & 0xff) as u8).collect()),
        "utf16le" => {
            let mut out = Vec::with_capacity(s.len() * 2);
            for u in s.encode_utf16() {
                out.extend_from_slice(&u.to_le_bytes());
            }
            Ok(out)
        }
        "hex" => {
            let bs = s.as_bytes();
            let mut out = Vec::with_capacity(bs.len() / 2);
            let mut i = 0;
            while i + 1 < bs.len() {
                let (Some(hi), Some(lo)) = (decode_hex_nibble(bs[i]), decode_hex_nibble(bs[i + 1]))
                else {
                    break;
                };
                out.push((hi << 4) | lo);
                i += 2;
            }
            Ok(out)
        }
        "base64" | "base64url" => Ok(decode_base64(s)),
        _ => Err("Unknown encoding"),
    }
}

fn decode_bytes_to_string(data: &[u8], enc: &str) -> Result<String, &'static str> {
    match normalize_encoding(enc) {
        "utf8" => Ok(String::from_utf8_lossy(data).into_owned()),
        "latin1" => Ok(data.iter().map(|&b| b as char).collect()),
        "ascii" => Ok(data.iter().map(|&b| (b & 0x7f) as char).collect()),
        "hex" => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut out = String::with_capacity(data.len() * 2);
            for &b in data {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            Ok(out)
        }
        "base64" => Ok(encode_base64(data, false)),
        "base64url" => Ok(encode_base64(data, true)),
        "utf16le" => {
            let units: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(String::from_utf16_lossy(&units))
        }
        _ => Err("Unknown encoding"),
    }
}

// ---------------------------------------------------------------------------
// Sockaddr wire helpers matching `src/io.rs`
// ---------------------------------------------------------------------------

fn encode_sockaddr_wire(kind: u8, host: &str, port: u16) -> Result<Vec<u8>, String> {
    match kind {
        1 => {
            let ip: Ipv4Addr = if host.is_empty() || host == "0.0.0.0" {
                Ipv4Addr::UNSPECIFIED
            } else if host == "localhost" {
                Ipv4Addr::LOCALHOST
            } else {
                host.parse::<Ipv4Addr>()
                    .map_err(|_| format!("invalid IPv4 address: {host}"))?
            };
            let mut out = Vec::with_capacity(8);
            out.push(1);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&ip.octets());
            Ok(out)
        }
        2 => {
            let ip: Ipv6Addr = if host.is_empty() || host == "::" {
                Ipv6Addr::UNSPECIFIED
            } else if host == "localhost" {
                Ipv6Addr::LOCALHOST
            } else {
                host.parse::<Ipv6Addr>()
                    .map_err(|_| format!("invalid IPv6 address: {host}"))?
            };
            let mut out = Vec::with_capacity(20);
            out.push(2);
            out.push(0);
            out.extend_from_slice(&port.to_le_bytes());
            out.extend_from_slice(&ip.octets());
            Ok(out)
        }
        3 => {
            let pb = host.as_bytes();
            if pb.is_empty() || pb.len() > 107 {
                return Err("invalid Unix socket path length".to_owned());
            }
            let mut out = Vec::with_capacity(4 + pb.len());
            out.push(3);
            out.push(0);
            out.extend_from_slice(&(pb.len() as u16).to_le_bytes());
            out.extend_from_slice(pb);
            Ok(out)
        }
        _ => Err("unknown socket family".to_owned()),
    }
}

fn decode_sockaddr_wire_one(buf: &[u8]) -> Option<(String, u16, &'static str, usize)> {
    if buf.len() < 4 {
        return None;
    }
    match buf[0] {
        1 if buf.len() >= 8 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let ip = Ipv4Addr::new(buf[4], buf[5], buf[6], buf[7]);
            Some((ip.to_string(), port, "IPv4", 8))
        }
        2 if buf.len() >= 20 => {
            let port = u16::from_le_bytes([buf[2], buf[3]]);
            let octets: [u8; 16] = buf[4..20].try_into().ok()?;
            let ip = Ipv6Addr::from(octets);
            let step = if buf.len() >= 28 { 28 } else { 20 };
            Some((ip.to_string(), port, "IPv6", step))
        }
        3 => {
            let plen = u16::from_le_bytes([buf[2], buf[3]]) as usize;
            if buf.len() < 4 + plen {
                return None;
            }
            let s = String::from_utf8_lossy(&buf[4..4 + plen]).into_owned();
            Some((s, 0, "Unix", 4 + plen))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Async ring completion callbacks (bridge CQE -> JS callback)
// ---------------------------------------------------------------------------

fn invoke_js_cb(rt: &mut Runtime, cb: JsValue, args: &[JsValue]) -> JsResult<()> {
    if !rt.is_callable(cb) {
        return Ok(());
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(cb).is_none() {
        return Ok(());
    }
    for &a in args {
        if rt.shadow.push(a).is_none() {
            rt.shadow.pop_to(saved);
            return Ok(());
        }
    }
    let res = rt.call_value(cb, JsValue::UNDEFINED, args).map(|_| ());
    rt.shadow.pop_to(saved);
    res
}

fn on_async_status_cb(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    let second = if cqe.status < 0 {
        JsValue::from_i32(cqe_err(cqe))
    } else {
        JsValue::from_number(f64::from(cqe.aux))
    };
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(cqe.status), second])
}

fn on_async_read_cb(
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
    let n = (cqe.status as usize).min(op.buf.len());
    let chunk = alloc_uint8_array(rt, op.buf[..n].to_vec())?;
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(n as i32), chunk])
}

fn on_async_stat_cb(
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

fn on_async_accept_cb(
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

fn on_async_dns_cb(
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
        let Some((addr, _port, fam, step)) = decode_sockaddr_wire_one(&op.buf[pos..total]) else {
            break;
        };
        pos += step;
        let rec = rt.alloc_ordinary_object();
        let rec_ref = rec.as_object_ref().unwrap();
        if rt.shadow.push(rec).is_none() {
            break;
        }
        let s = rt.alloc_string(addr);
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

fn on_worker_evt_ipc(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    let handle = op.tag as u32;
    let is_parent_rx = rt
        .node
        .as_ref()
        .is_some_and(|n| n.boot.parent_rx != 0 && n.boot.parent_rx == handle);
    if is_parent_rx {
        if let Some(n) = rt.node.as_mut() {
            n.parent_rx_ud = None;
        }
    } else if let Some(n) = rt.node.as_mut() {
        n.evt_rx_ud = None;
    }

    let rearm = |rt: &mut Runtime, buf_size: usize| {
        if let Some(node) = rt.node.as_ref() {
            let keep_refed = if is_parent_rx {
                node.parent_port_refed
            } else {
                node.active_refed_workers > 0
            };
            if keep_refed || !is_parent_rx {
                let new_ud =
                    arm_ipc_recv_with_size(rt, handle, keep_refed, buf_size, on_worker_evt_ipc);
                if let Some(node) = rt.node.as_mut() {
                    if is_parent_rx {
                        node.parent_rx_ud = Some(new_ud);
                    } else {
                        node.evt_rx_ud = Some(new_ud);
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

    // Re-arm BEFORE dispatching so nested worker calls stay live.
    rearm(rt, 64 * 1024);

    let handler = rt
        .node
        .as_ref()
        .and_then(|n| n.roots.get("workerEventHandler").copied())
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
    let Some(boot) = rt.node.as_ref().map(|n| n.boot.clone()) else {
        return Ok(JsValue::UNDEFINED);
    };
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(obj).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let mode_s = rt.alloc_string(boot.mode);
    set_prop(rt, r, "mode", mode_s);
    let entry_v = match boot.entry_path {
        Some(p) => rt.alloc_string(p),
        None => JsValue::NULL,
    };
    set_prop(rt, r, "entryPath", entry_v);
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
    let stdin_h = rt.node.as_ref().map_or(0, |n| n.stdin_handle);
    set_prop(
        rt,
        r,
        "stdinHandle",
        JsValue::from_number(f64::from(stdin_h)),
    );
    let wd_v = match boot.worker_data_json {
        Some(s) => rt.alloc_string(s),
        None => JsValue::NULL,
    };
    set_prop(rt, r, "workerDataJson", wd_v);

    let mut cond_vals = Vec::with_capacity(boot.conditions.len());
    for c in &boot.conditions {
        let s = rt.alloc_string(c.clone());
        let _ = rt.shadow.push(s);
        cond_vals.push(s);
    }
    let conds = rt.alloc_array(cond_vals);
    set_prop(rt, r, "conditions", conds);

    let mut preload_vals = Vec::with_capacity(boot.preloads.len());
    for p in &boot.preloads {
        let s = rt.alloc_string(p.clone());
        let _ = rt.shadow.push(s);
        preload_vals.push(s);
    }
    let preloads = rt.alloc_array(preload_vals);
    set_prop(rt, r, "preloads", preloads);

    rt.shadow.pop_to(saved);
    Ok(obj)
}

fn b_argv(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let argv = rt.node.as_ref().map(|n| n.argv.clone()).unwrap_or_default();
    let saved = rt.shadow.sp();
    let mut vals = Vec::with_capacity(argv.len());
    for a in argv {
        let s = rt.alloc_string(a);
        if rt.shadow.push(s).is_none() {
            rt.shadow.pop_to(saved);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        vals.push(s);
    }
    let arr = rt.alloc_array(vals);
    rt.shadow.pop_to(saved);
    Ok(arr)
}

fn b_cwd(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let cwd = rt
        .node
        .as_ref()
        .map_or_else(|| "/".to_owned(), |n| n.cwd.clone());
    Ok(rt.alloc_string(cwd))
}

fn b_chdir(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let target = arg_str(rt, args, 0)?;
    let abs = resolve_abs_path(rt, &target);
    let st_res = match rt.node.as_ref() {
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
    if let Some(node) = rt.node.as_ref() {
        let _ = node.service_call(SVC_CHDIR, abs.as_bytes());
    }
    if let Some(node) = rt.node.as_mut() {
        node.cwd = abs;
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
    if let Some(node) = rt.node.as_mut() {
        node.exit_code = Some(code);
        node.exited = true;
    }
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
        if let Some(node) = rt.node.as_mut() {
            node.exit_code = None;
        }
    } else {
        let code = arg_f64(rt, args, 0, 0.0)? as i32;
        if let Some(node) = rt.node.as_mut() {
            node.exit_code = Some(code);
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
    match rt.node.as_ref().and_then(|n| n.exit_code) {
        Some(c) => Ok(JsValue::from_i32(c)),
        None => Ok(JsValue::UNDEFINED),
    }
}

fn b_write_stdio(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 1)?;
    let bytes = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    if let Some(node) = rt.node.as_ref() {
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
    let handle = rt.node.as_ref().map_or(0, |n| n.stdin_handle);
    if handle == 0 {
        return alloc_uint8_array(rt, Vec::new());
    }
    let mut buf = vec![0u8; max_bytes];
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_READ,
        handle,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        arg: u64::MAX,
        ..GuestSqe::default()
    });
    if cqe.status <= 0 {
        return alloc_uint8_array(rt, Vec::new());
    }
    buf.truncate((cqe.status as usize).min(buf.len()));
    alloc_uint8_array(rt, buf)
}

fn b_hrtime_ns(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let ms = host_clock_now_ms();
    let ns = i128::from(ms).saturating_mul(1_000_000);
    let bi = crate::bigint::JsBigInt::from_i128(ns);
    let r = rt.heap.alloc_bigint(bi);
    Ok(JsValue::from_bigint(r))
}

fn b_perf_now(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let now = host_clock_now_ms() as f64;
    let origin = rt.node.as_ref().map_or(now, |n| n.boot_ms);
    Ok(JsValue::from_number((now - origin).max(0.0)))
}

fn b_time_origin(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let origin = rt.node.as_ref().map_or(0.0, |n| n.boot_ms);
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
    if let Some(node) = rt.node.as_mut() {
        node.next_tick_queue.push_back((cb, rest));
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
    rt.microtasks
        .push_back(crate::runtime::Microtask::Callback(cb));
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
        elems.clone()
    } else {
        Vec::new()
    };
    let id = rt.next_timer_id;
    rt.next_timer_id = rt.next_timer_id.wrapping_add(1).max(1);
    let now = host_clock_now_ms();
    let iv = if is_interval {
        Some(delay_ms.max(1))
    } else {
        None
    };
    rt.timers.push(TimerEntry {
        id,
        callback: cb,
        args: cb_args,
        due_ms: now.saturating_add(delay_ms),
        interval_ms: iv,
        refed: true,
    });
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
        elems.clone()
    } else {
        Vec::new()
    };
    let id = if let Some(node) = rt.node.as_mut() {
        let id = node.next_immediate_id;
        node.next_immediate_id = node.next_immediate_id.wrapping_add(1).max(1);
        node.immediate_queue.push_back(ImmediateEntry {
            id,
            callback: cb,
            args: cb_args,
            refed: true,
        });
        id
    } else {
        0
    };
    Ok(JsValue::from_number(f64::from(id)))
}

fn b_clear_immediate(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    if let Some(node) = rt.node.as_mut() {
        node.immediate_queue.retain(|e| e.id != id);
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
    if let Some(node) = rt.node.as_mut() {
        for e in &mut node.immediate_queue {
            if e.id == id {
                e.refed = refed;
            }
        }
    }
    Ok(JsValue::UNDEFINED)
}

// ---------------------------------------------------------------------------
// Buffer / Encoding / Random Bindings
// ---------------------------------------------------------------------------

fn b_encode_string(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let s = arg_str(rt, args, 0)?;
    let enc = if args.get(1).is_none_or(|v| v.is_undefined()) {
        "utf8".to_owned()
    } else {
        arg_str(rt, args, 1)?
    };
    let bytes = encode_string_bytes(&s, &enc).map_err(|e| throw_msg_error(rt, e))?;
    alloc_uint8_array(rt, bytes)
}

fn b_decode_bytes(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let bytes = extract_bytes(rt, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let start = (arg_f64(rt, args, 1, 0.0)? as isize).max(0) as usize;
    let end = if args.get(2).is_none_or(|v| v.is_undefined()) {
        bytes.len()
    } else {
        (arg_f64(rt, args, 2, bytes.len() as f64)? as isize).max(0) as usize
    };
    let enc = if args.get(3).is_none_or(|v| v.is_undefined()) {
        "utf8".to_owned()
    } else {
        arg_str(rt, args, 3)?
    };
    let lo = start.min(bytes.len());
    let hi = end.min(bytes.len()).max(lo);
    let s = decode_bytes_to_string(&bytes[lo..hi], &enc).map_err(|e| throw_msg_error(rt, e))?;
    Ok(rt.alloc_string(s))
}

fn b_random_bytes(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let len = arg_f64(rt, args, 0, 0.0)?;
    if !len.is_finite() || len < 0.0 || len > 16.0 * 1024.0 * 1024.0 {
        rt.throw_range_error("Invalid randomBytes length");
        return Err(JsThrow);
    }
    let total = len as usize;
    let mut out = vec![0u8; total];
    let mut off = 0usize;
    while off < total {
        let chunk = (total - off).min(MAX_RANDOM_BYTES);
        if let Err(code) = host_random_bytes(&mut out[off..off + chunk]) {
            return Err(throw_sys_error(rt, code, "randomBytes", None));
        }
        off += chunk;
    }
    alloc_uint8_array(rt, out)
}

fn target_js_byte_len(rt: &Runtime, target: JsValue) -> Option<usize> {
    let r = target.as_object_ref()?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::TypedArray(ta) => {
            let ta = **ta;
            Some(typed_array_live_len(&rt.heap, ta).unwrap_or(0) * ta.kind.elem_size())
        }
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(ab.data.len()),
        ObjectKind::SharedArrayBuffer(sab) => Some(sab.data.len()),
        _ => None,
    }
}

fn b_random_fill(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(cap) = target_js_byte_len(rt, target) else {
        rt.throw_type_error("Expected Uint8Array, Buffer, or ArrayBuffer");
        return Err(JsThrow);
    };
    let offset = arg_u32(rt, args, 1, 0)? as usize;
    let req_len = arg_u32(rt, args, 2, 0)? as usize;
    if offset > cap || req_len > cap - offset || req_len > 16 * 1024 * 1024 {
        rt.throw_range_error("Invalid randomFill offset or length");
        return Err(JsThrow);
    }
    let mut tmp = vec![0u8; req_len];
    let mut off = 0usize;
    while off < req_len {
        let chunk = (req_len - off).min(MAX_RANDOM_BYTES);
        if let Err(code) = host_random_bytes(&mut tmp[off..off + chunk]) {
            return Err(throw_sys_error(rt, code, "randomFill", None));
        }
        off += chunk;
    }
    let _ = write_into_js_bytes(rt, target, offset, &tmp)?;
    Ok(target)
}

// ---------------------------------------------------------------------------
// Filesystem Bindings (`OP_FS_*` sync + async)
// ---------------------------------------------------------------------------

fn parse_fs_open_flags(flags: &str) -> u16 {
    match flags {
        "r" | "rs" | "sr" => FS_OPEN_READ,
        "r+" | "rs+" | "sr+" => FS_OPEN_READ | FS_OPEN_WRITE,
        "w" => FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_TRUNC,
        "wx" | "xw" => FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_EXCL,
        "w+" => FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_TRUNC,
        "wx+" | "xw+" => FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_EXCL,
        "a" => FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_APPEND,
        "ax" | "xa" => FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_APPEND | FS_OPEN_EXCL,
        "a+" => FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_APPEND,
        "ax+" | "xa+" => {
            FS_OPEN_READ | FS_OPEN_WRITE | FS_OPEN_CREATE | FS_OPEN_APPEND | FS_OPEN_EXCL
        }
        _ => FS_OPEN_READ,
    }
}

fn b_fs_open_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let flags_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let flags = if flags_val.is_undefined() {
        FS_OPEN_READ
    } else if flags_val.is_number() {
        flags_val.as_number().unwrap_or(0.0) as u16
    } else {
        let s = rt.to_string_rust(flags_val)?;
        parse_fs_open_flags(&s)
    };
    let mode = u64::from(arg_u32(rt, args, 2, 0o666)?);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "open")?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags,
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "open", Some(&raw)));
    }
    Ok(JsValue::from_number(f64::from(cqe.aux)))
}

fn b_fs_close_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    if fd == 0 {
        return Ok(JsValue::UNDEFINED);
    }
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: fd,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "close", None));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_read_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let target = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let offset = arg_u32(rt, args, 2, 0)? as usize;
    let len = (arg_u32(rt, args, 3, 0)? as usize).min(MAX_IO_CHUNK_BYTES);
    let pos_v = args.get(4).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    if len == 0 {
        return Ok(JsValue::from_i32(0));
    }
    let mut tmp = vec![0u8; len];
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_READ,
        handle: fd,
        ptr: tmp.as_mut_ptr() as u32,
        len: tmp.len() as u32,
        arg: file_off,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Err(throw_sys_error(rt, cqe_err(cqe), "read", None));
    }
    let n = (cqe.status as usize).min(tmp.len());
    let written = write_into_js_bytes(rt, target, offset, &tmp[..n])?;
    Ok(JsValue::from_number(written as f64))
}

fn b_fs_write_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let bytes = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let offset = (arg_u32(rt, args, 2, 0)? as usize).min(bytes.len());
    let req_len = if args.get(3).is_none_or(|v| v.is_undefined() || v.is_null()) {
        bytes.len() - offset
    } else {
        (arg_u32(rt, args, 3, 0)? as usize).min(bytes.len() - offset)
    };
    let pos_v = args.get(4).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    let slice = &bytes[offset..offset + req_len];
    let mut total = 0usize;
    let mut cur_off = file_off;
    while total < slice.len() {
        let chunk = (slice.len() - total).min(MAX_IO_CHUNK_BYTES);
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_WRITE,
            handle: fd,
            ptr: slice[total..].as_ptr() as u32,
            len: chunk as u32,
            arg: cur_off,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return Err(throw_sys_error(rt, cqe_err(cqe), "write", None));
        }
        let n = cqe.status as usize;
        if n == 0 {
            break;
        }
        total += n;
        if cur_off != u64::MAX {
            cur_off = cur_off.saturating_add(n as u64);
        }
    }
    Ok(JsValue::from_number(total as f64))
}

fn b_fs_read_file_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let res = match rt.node.as_ref() {
        Some(node) => node.fs_read_file_sync(&raw),
        None => Err(RING_EPERM),
    };
    let data = match res {
        Ok(b) => b,
        Err(code) => return Err(throw_sys_error(rt, code, "open", Some(&raw))),
    };
    alloc_uint8_array(rt, data)
}

fn b_fs_write_file_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let data = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let flags_str = if args.get(2).is_none_or(|v| v.is_undefined()) {
        "w".to_owned()
    } else {
        arg_str(rt, args, 2)?
    };
    let mode = u64::from(arg_u32(rt, args, 3, 0o666)?);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "open")?;
    let open_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags: parse_fs_open_flags(&flags_str),
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if open_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(open_cqe), "open", Some(&raw)));
    }
    let fd = open_cqe.aux;
    let mut off = 0usize;
    let mut err_code = None;
    while off < data.len() {
        let chunk = (data.len() - off).min(MAX_IO_CHUNK_BYTES);
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_WRITE,
            handle: fd,
            ptr: data[off..].as_ptr() as u32,
            len: chunk as u32,
            arg: u64::MAX,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            err_code = Some(cqe_err(cqe));
            break;
        }
        let n = cqe.status as usize;
        if n == 0 {
            break;
        }
        off += n;
    }
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: fd,
        ..GuestSqe::default()
    });
    if let Some(code) = err_code {
        return Err(throw_sys_error(rt, code, "write", Some(&raw)));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_stat_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let nofollow = arg_bool(rt, args, 1);
    let res = match rt.node.as_ref() {
        Some(node) => node.fs_stat_sync(&raw, nofollow),
        None => Err(RING_EPERM),
    };
    let st = match res {
        Ok(s) => s,
        Err(code) => return Err(throw_sys_error(rt, code, "stat", Some(&raw))),
    };
    stat_to_js_object(rt, st)
}

fn b_fs_fstat_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let mut out = [0u8; FS_STAT_RECORD_SIZE];
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&0u32.to_le_bytes());
    desc[4..8].copy_from_slice(&0u32.to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_STAT,
        handle: fd,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "fstat", None));
    }
    let Some(st) = StatRecord::from_le_bytes(&out) else {
        return Err(throw_sys_error(rt, RING_EIO, "fstat", None));
    };
    stat_to_js_object(rt, st)
}

fn b_fs_readdir_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "scandir")?;
    let open_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags: FS_OPEN_READ | FS_OPEN_DIRECTORY,
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: 0,
        ..GuestSqe::default()
    });
    if open_cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(open_cqe),
            "scandir",
            Some(&raw),
        ));
    }
    let fd = open_cqe.aux;
    let mut entries: Vec<(String, u8)> = Vec::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut cookie: u64 = 0;
    let mut err_code = None;
    loop {
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_READDIR,
            handle: fd,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            arg: cookie,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            err_code = Some(cqe_err(cqe));
            break;
        }
        let n = (cqe.status as usize).min(buf.len());
        if n == 0 || cqe.aux == 0 {
            break;
        }
        let mut pos = 0usize;
        let mut last_off = cookie;
        while pos + 20 <= n {
            let d_type = buf[pos];
            let name_len = u16::from_le_bytes([buf[pos + 2], buf[pos + 3]]) as usize;
            let d_off = u64::from_le_bytes(buf[pos + 12..pos + 20].try_into().unwrap());
            pos += 20;
            if pos + name_len > n {
                break;
            }
            let name = String::from_utf8_lossy(&buf[pos..pos + name_len]).into_owned();
            pos += name_len;
            last_off = d_off;
            entries.push((name, d_type));
        }
        if last_off == cookie || last_off == 0 {
            break;
        }
        cookie = last_off;
    }
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: fd,
        ..GuestSqe::default()
    });
    if let Some(code) = err_code {
        return Err(throw_sys_error(rt, code, "scandir", Some(&raw)));
    }
    let saved = rt.shadow.sp();
    let mut vals = Vec::with_capacity(entries.len());
    for (name, d_type) in entries {
        let o = rt.alloc_ordinary_object();
        let o_ref = o.as_object_ref().unwrap();
        if rt.shadow.push(o).is_none() {
            rt.shadow.pop_to(saved);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let ns = rt.alloc_string(name);
        set_prop(rt, o_ref, "name", ns);
        set_prop(rt, o_ref, "type", JsValue::from_i32(i32::from(d_type)));
        vals.push(o);
    }
    let arr = rt.alloc_array(vals);
    rt.shadow.pop_to(saved);
    Ok(arr)
}

fn b_fs_mkdir_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let mode = u64::from(arg_u32(rt, args, 1, 0o777)?);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "mkdir")?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_MKDIR,
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "mkdir", Some(&raw)));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_unlink_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let is_dir = arg_bool(rt, args, 1);
    let syscall = if is_dir { "rmdir" } else { "unlink" };
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, syscall)?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_UNLINK,
        flags: if is_dir { FS_UNLINK_DIR } else { 0 },
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), syscall, Some(&raw)));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_rename_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let old_raw = arg_str(rt, args, 0)?;
    let new_raw = arg_str(rt, args, 1)?;
    let (old_dir, old_rel, _) = resolve_cap_for_js(rt, &old_raw, "rename")?;
    let (new_dir, new_rel, _) = resolve_cap_for_js(rt, &new_raw, "rename")?;
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(old_rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(old_rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(new_rel.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(new_rel.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_RENAME,
        handle: old_dir,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(new_dir),
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "rename", Some(&old_raw)));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_fsync_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let datasync = arg_bool(rt, args, 1);
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_FSYNC,
        flags: if datasync { FS_FSYNC_DATA } else { 0 },
        handle: fd,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "fsync", None));
    }
    Ok(JsValue::UNDEFINED)
}

fn b_fs_read_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let max_len = (arg_u32(rt, args, 1, 65536)? as usize).clamp(1, MAX_IO_CHUNK_BYTES);
    let pos_v = args.get(2).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    let cb = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(4)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let mut buf = vec![0u8; max_len].into_boxed_slice();
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_FS_READ,
            handle: fd,
            ptr,
            len,
            arg: file_off,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_read_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_fs_write_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let data = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let pos_v = args.get(2).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    let cb = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let buf = data.into_boxed_slice();
    let ptr = buf.as_ptr() as u32;
    let len = buf.len().min(MAX_IO_CHUNK_BYTES) as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_FS_WRITE,
            handle: fd,
            ptr,
            len,
            arg: file_off,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_fs_stat_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let follow = !arg_bool(rt, args, 1);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "stat")?;
    let mut out = vec![0u8; FS_STAT_RECORD_SIZE].into_boxed_slice();
    let path_box = rel.into_bytes().into_boxed_slice();
    let mut desc = vec![0u8; 16].into_boxed_slice();
    desc[0..4].copy_from_slice(&(path_box.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(path_box.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let desc_ptr = desc.as_ptr() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_FS_STAT,
            flags: if follow { 0 } else { FS_STAT_NOFOLLOW },
            handle: dir_h,
            ptr: desc_ptr,
            len: 16,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: out,
            aux_buf: path_box,
            desc,
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: 0,
            on_complete: on_async_stat_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

// ---------------------------------------------------------------------------
// Networking & DNS Bindings (`OP_NET_*`, `OP_DNS_RESOLVE`)
// ---------------------------------------------------------------------------

fn arg_port(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<u16> {
    let Some(v) = args.get(idx).copied() else {
        return Ok(0);
    };
    if v.is_undefined() || v.is_null() {
        return Ok(0);
    }
    let n = rt.to_number(v)?;
    if !n.is_finite() || n < 0.0 || n > 65535.0 || n.fract() != 0.0 {
        let err = rt.alloc_error(
            rt.intrinsics.range_error_proto,
            "RangeError",
            &format!("Port should be >= 0 and < 65536. Received {n}."),
        );
        if let Some(r) = err.as_object_ref() {
            let saved = rt.shadow.sp();
            let _ = rt.shadow.push(err);
            let code = rt.alloc_string("ERR_SOCKET_BAD_PORT".to_owned());
            set_prop(rt, r, "code", code);
            rt.shadow.pop_to(saved);
        }
        rt.pending_exception = err;
        return Err(JsThrow);
    }
    Ok(n as u16)
}

fn b_net_listen(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let family = arg_u32(rt, args, 0, 1)? as u16; // 1=IPv4, 2=IPv6, 3=Unix
    let host = arg_str(rt, args, 1)?;
    let port = if family == 3 {
        0
    } else {
        arg_port(rt, args, 2)?
    };
    let backlog = u64::from(arg_u32(rt, args, 3, 511)?);

    // Encode address BEFORE creating the socket fd so invalid addresses cannot leak an fd.
    let addr_wire =
        encode_sockaddr_wire(family as u8, &host, port).map_err(|e| throw_msg_error(rt, &e))?;

    let sock_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: family | NET_SOCK_STREAM,
        ..GuestSqe::default()
    });
    if sock_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(sock_cqe), "socket", None));
    }
    let fd = sock_cqe.aux;

    // Enable SO_REUSEADDR on TCP listeners.
    if family == NET_AF_INET || family == NET_AF_INET6 {
        let one = 1i32.to_le_bytes();
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_NET_SOCKOPT,
            flags: NET_SOCKOPT_SET,
            handle: fd,
            ptr: one.as_ptr() as u32,
            len: 4,
            arg: NET_OPT_REUSEADDR,
            ..GuestSqe::default()
        });
    }

    let bind_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_BIND,
        handle: fd,
        ptr: addr_wire.as_ptr() as u32,
        len: addr_wire.len() as u32,
        ..GuestSqe::default()
    });
    if bind_cqe.status != RING_OK {
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: fd,
            ..GuestSqe::default()
        });
        return Err(throw_sys_error(rt, cqe_err(bind_cqe), "bind", None));
    }

    let listen_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_LISTEN,
        handle: fd,
        arg: backlog,
        ..GuestSqe::default()
    });
    if listen_cqe.status != RING_OK {
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: fd,
            ..GuestSqe::default()
        });
        return Err(throw_sys_error(rt, cqe_err(listen_cqe), "listen", None));
    }
    Ok(JsValue::from_number(f64::from(fd)))
}

fn b_net_addr(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let peer = arg_bool(rt, args, 1);
    let mut buf = [0u8; 128];
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: if peer {
            NET_SOCKOPT_PEER_ADDR
        } else {
            NET_SOCKOPT_LOCAL_ADDR
        },
        handle: fd,
        ptr: buf.as_mut_ptr() as u32,
        len: buf.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Ok(JsValue::NULL);
    }
    let n = (cqe.aux as usize).min(buf.len());
    let Some((addr, port, fam, _)) = decode_sockaddr_wire_one(&buf[..n]) else {
        return Ok(JsValue::NULL);
    };
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    if rt.shadow.push(obj).is_none() {
        return Ok(JsValue::NULL);
    }
    let s_addr = rt.alloc_string(addr);
    set_prop(rt, r, "address", s_addr);
    let s_fam = rt.alloc_string(fam.to_owned());
    set_prop(rt, r, "family", s_fam);
    set_prop(rt, r, "port", JsValue::from_i32(i32::from(port)));
    rt.shadow.pop_to(saved);
    Ok(obj)
}

fn b_net_accept_start(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let listen_fd = arg_u32(rt, args, 0, 0)?;
    let cb = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(2)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_ACCEPT,
            flags: NET_ACCEPT_MULTISHOT,
            handle: listen_fd,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: true,
            buf: Box::new([]),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(listen_fd),
            on_complete: on_async_accept_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_net_connect(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let family = arg_u32(rt, args, 0, 1)? as u16;
    let host = arg_str(rt, args, 1)?;
    let port = if family == 3 {
        0
    } else {
        arg_port(rt, args, 2)?
    };
    let cb = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);

    // Encode address BEFORE creating the socket fd so invalid addresses cannot leak an fd.
    let addr_wire =
        encode_sockaddr_wire(family as u8, &host, port).map_err(|e| throw_msg_error(rt, &e))?;

    let sock_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: family | NET_SOCK_STREAM,
        ..GuestSqe::default()
    });
    if sock_cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(sock_cqe), "socket", None));
    }
    let fd = sock_cqe.aux;
    let buf = addr_wire.into_boxed_slice();
    let ptr = buf.as_ptr() as u32;
    let len = buf.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_CONNECT,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    set_prop(rt, r, "fd", JsValue::from_number(f64::from(fd)));
    set_prop(rt, r, "ud", JsValue::from_number(ud as f64));
    Ok(obj)
}

fn b_net_recv(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let max_len = (arg_u32(rt, args, 1, 65536)? as usize).clamp(1, MAX_IO_CHUNK_BYTES);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(3)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let mut buf = vec![0u8; max_len].into_boxed_slice();
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_RECV,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_read_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_net_send(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let data = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let buf = data.into_boxed_slice();
    let ptr = buf.as_ptr() as u32;
    let len = buf.len().min(MAX_IO_CHUNK_BYTES) as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_SEND,
            handle: fd,
            ptr,
            len,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf,
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_net_shutdown(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let how = match arg_u32(rt, args, 1, 1)? {
        0 => NET_SHUT_RD,
        2 => NET_SHUT_RDWR,
        _ => NET_SHUT_WR,
    };
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_NET_SHUTDOWN,
            flags: how,
            handle: fd,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: false,
            multishot: false,
            buf: Box::new([]),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(fd),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_net_set_opt(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let opt = match arg_str(rt, args, 1)?.as_str() {
        "nodelay" => NET_OPT_NODELAY,
        "keepalive" => NET_OPT_KEEPALIVE,
        "reuseaddr" => NET_OPT_REUSEADDR,
        _ => return Ok(JsValue::UNDEFINED),
    };
    let val = if arg_bool(rt, args, 2) { 1i32 } else { 0i32 }.to_le_bytes();
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: NET_SOCKOPT_SET,
        handle: fd,
        ptr: val.as_ptr() as u32,
        len: 4,
        arg: opt,
        ..GuestSqe::default()
    });
    Ok(JsValue::UNDEFINED)
}

fn b_io_cancel(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let ud = arg_f64(rt, args, 0, 0.0)? as u64;
    if ud == 0 {
        return Ok(JsValue::UNDEFINED);
    }
    // Disarm the JS callback and unref the op WITHOUT dropping `op.buf` yet so
    // any in-flight kernel `io_uring` completion cannot write into freed linear
    // memory; `dispatch_async_cqe` reclaims `op` once the terminal CQE arrives.
    if let Some(node) = rt.node.as_mut()
        && let Some(op) = node.async_ops.get_mut(&ud)
    {
        op.refed = false;
        op.multishot = false;
        op.js_cb = JsValue::UNDEFINED;
        op.js_aux = JsValue::UNDEFINED;
        op.js_extra = JsValue::UNDEFINED;
    }
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_CANCEL,
        arg: ud,
        ..GuestSqe::default()
    });
    Ok(JsValue::UNDEFINED)
}

fn b_io_set_ref(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let ud = arg_f64(rt, args, 0, 0.0)? as u64;
    let refed = arg_bool(rt, args, 1);
    if let Some(node) = rt.node.as_mut()
        && let Some(op) = node.async_ops.get_mut(&ud)
    {
        op.refed = refed;
    }
    Ok(JsValue::UNDEFINED)
}

fn b_dns_resolve(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let host = arg_str(rt, args, 0)?;
    let family = arg_u32(rt, args, 1, 0)? as u16; // 0=any, 1=IPv4, 2=IPv6
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let host_box = host.into_bytes().into_boxed_slice();
    let mut out = vec![0u8; 4096].into_boxed_slice();
    let mut desc = vec![0u8; 16].into_boxed_slice();
    desc[0..4].copy_from_slice(&(host_box.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(host_box.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let desc_ptr = desc.as_ptr() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_DNS_RESOLVE,
            flags: family,
            ptr: desc_ptr,
            len: 16,
            arg: 0,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: out,
            aux_buf: host_box,
            desc,
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: 0,
            on_complete: on_async_dns_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

// ---------------------------------------------------------------------------
// Subprocess Bindings (`OP_PROC_*`)
// ---------------------------------------------------------------------------

fn encode_nul_string_array(rt: &mut Runtime, val: JsValue) -> JsResult<Vec<u8>> {
    let mut out = Vec::new();
    let Some(r) = val.as_object_ref() else {
        return Ok(out);
    };
    let elems: Vec<JsValue> = match &rt.heap.get_object(r).kind {
        ObjectKind::Array(v) => v.clone(),
        _ => return Ok(out),
    };
    for e in elems {
        let s = rt.to_string_rust(e)?;
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }
    Ok(out)
}

fn b_proc_spawn(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let prog = arg_str(rt, args, 0)?;
    let argv_bytes =
        encode_nul_string_array(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let env_val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let inherit_env = env_val.is_undefined() || env_val.is_null();
    let env_bytes = if inherit_env {
        Vec::new()
    } else {
        encode_nul_string_array(rt, env_val)?
    };
    let cwd_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let cwd_str_opt = if cwd_val.is_undefined() || cwd_val.is_null() {
        rt.node.as_ref().map(|n| n.cwd.clone())
    } else {
        Some(rt.to_string_rust(cwd_val)?)
    };
    let cwd_handle = match cwd_str_opt {
        None => 0u32,
        Some(ref cwd_str) if cwd_str.is_empty() => 0u32,
        Some(ref cwd_str) => {
            if let Ok((dir_h, rel, _)) = resolve_cap_for_js(rt, cwd_str, "spawn") {
                if rel == "." {
                    dir_h
                } else {
                    let cqe = host_ring_submit_one(GuestSqe {
                        opcode: OP_FS_OPENAT,
                        flags: FS_OPEN_READ | FS_OPEN_DIRECTORY,
                        handle: dir_h,
                        ptr: rel.as_ptr() as u32,
                        len: rel.len() as u32,
                        ..GuestSqe::default()
                    });
                    if cqe.status != RING_OK {
                        return Err(throw_sys_error(rt, cqe_err(cqe), "spawn", Some(cwd_str)));
                    }
                    cqe.aux
                }
            } else if cwd_val.is_undefined() || cwd_val.is_null() {
                // Under `--deny-fs` / restricted read roots, keep default handle 0
                // when the caller did not explicitly specify `opts.cwd`.
                rt.pending_exception = JsValue::UNDEFINED;
                0u32
            } else {
                return Err(JsThrow);
            }
        }
    };
    let opened_cwd = cwd_handle != 0
        && rt
            .node
            .as_ref()
            .is_none_or(|n| !n.boot.dirs.iter().any(|(h, _)| *h == cwd_handle));

    let pipe_in = arg_bool(rt, args, 4);
    let pipe_out = arg_bool(rt, args, 5);
    let pipe_err = arg_bool(rt, args, 6);
    let mut flags: u16 = 0;
    if pipe_in {
        flags |= PROC_SPAWN_PIPE_STDIN;
    }
    if pipe_out {
        flags |= PROC_SPAWN_PIPE_STDOUT;
    }
    if pipe_err {
        flags |= PROC_SPAWN_PIPE_STDERR;
    }
    if inherit_env {
        flags |= PROC_SPAWN_INHERIT_ENV;
    }

    let mut out = [0u8; 20];
    let mut desc = [0u8; 40];
    desc[0..4].copy_from_slice(&(prog.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(prog.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(argv_bytes.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(argv_bytes.len() as u32).to_le_bytes());
    desc[16..20].copy_from_slice(&(env_bytes.as_ptr() as u32).to_le_bytes());
    desc[20..24].copy_from_slice(&(env_bytes.len() as u32).to_le_bytes());
    desc[24..28].copy_from_slice(&0u32.to_le_bytes());
    desc[28..32].copy_from_slice(&0u32.to_le_bytes());
    desc[32..36].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[36..40].copy_from_slice(&20u32.to_le_bytes());

    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_SPAWN,
        flags,
        handle: cwd_handle,
        ptr: desc.as_ptr() as u32,
        len: 40,
        ..GuestSqe::default()
    });
    if opened_cwd {
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: cwd_handle,
            ..GuestSqe::default()
        });
    }
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "spawn", Some(&prog)));
    }
    let proc_h = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let pid = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let stdin_fd = u32::from_le_bytes(out[8..12].try_into().unwrap());
    let stdout_fd = u32::from_le_bytes(out[12..16].try_into().unwrap());
    let stderr_fd = u32::from_le_bytes(out[16..20].try_into().unwrap());

    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    set_prop(rt, r, "handle", JsValue::from_number(f64::from(proc_h)));
    set_prop(rt, r, "pid", JsValue::from_number(f64::from(pid)));
    set_prop(rt, r, "stdinFd", JsValue::from_number(f64::from(stdin_fd)));
    set_prop(
        rt,
        r,
        "stdoutFd",
        JsValue::from_number(f64::from(stdout_fd)),
    );
    set_prop(
        rt,
        r,
        "stderrFd",
        JsValue::from_number(f64::from(stderr_fd)),
    );
    Ok(obj)
}

fn b_proc_wait_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let proc_h = arg_u32(rt, args, 0, 0)?;
    let cb = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let refed = args
        .get(2)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_PROC_WAIT,
            handle: proc_h,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed,
            multishot: false,
            buf: Box::new([]),
            aux_buf: Box::new([]),
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(proc_h),
            on_complete: on_async_status_cb,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

fn b_proc_wait_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let proc_h = arg_u32(rt, args, 0, 0)?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_WAIT,
        handle: proc_h,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "waitpid", None));
    }
    Ok(JsValue::from_number(f64::from(cqe.aux)))
}

fn b_proc_kill(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let proc_h = arg_u32(rt, args, 0, 0)?;
    let sig = u64::from(arg_u32(rt, args, 1, 15)?);
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_KILL,
        handle: proc_h,
        arg: sig,
        ..GuestSqe::default()
    });
    Ok(JsValue::from_bool(cqe.status == RING_OK))
}

/// Deadlock-free synchronous child process runner (`spawnSync` / `execSync` /
/// `execFileSync`): concurrently drives stdin writes, stdout reads, stderr
/// reads, and `OP_PROC_WAIT` on `sho.ring_enter` so large stderr/stdin pipes
/// (>64 KiB) never deadlock.
fn b_proc_run_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let prog = arg_str(rt, args, 0)?;
    let argv_bytes =
        encode_nul_string_array(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let (env_bytes, inherit_env) = match args.get(2).copied() {
        Some(v) if !v.is_undefined() && !v.is_null() => (encode_nul_string_array(rt, v)?, false),
        _ => (Vec::new(), true),
    };
    let explicit_cwd = matches!(args.get(3).copied(), Some(v) if !v.is_undefined() && !v.is_null());
    let cwd_opt = match args.get(3).copied() {
        Some(v) if !v.is_undefined() && !v.is_null() => Some(rt.to_string_rust(v)?),
        _ => rt.node.as_ref().map(|n| n.cwd.clone()),
    };
    let input_bytes = match args.get(4).copied() {
        Some(v) if !v.is_undefined() && !v.is_null() => extract_bytes(rt, v)?,
        _ => Vec::new(),
    };

    let cwd_handle = match cwd_opt {
        None => 0u32,
        Some(ref cwd_str) if cwd_str.is_empty() => 0u32,
        Some(ref cwd_str) => {
            if let Ok((dir_h, rel, _)) = resolve_cap_for_js(rt, cwd_str, "spawn") {
                if rel == "." {
                    dir_h
                } else {
                    let cqe = host_ring_submit_one(GuestSqe {
                        opcode: OP_FS_OPENAT,
                        flags: FS_OPEN_READ | FS_OPEN_DIRECTORY,
                        handle: dir_h,
                        ptr: rel.as_ptr() as u32,
                        len: rel.len() as u32,
                        ..GuestSqe::default()
                    });
                    if cqe.status != RING_OK {
                        return Err(throw_sys_error(rt, cqe_err(cqe), "spawn", Some(cwd_str)));
                    }
                    cqe.aux
                }
            } else if !explicit_cwd {
                rt.pending_exception = JsValue::UNDEFINED;
                0u32
            } else {
                return Err(JsThrow);
            }
        }
    };
    let opened_cwd = cwd_handle != 0
        && rt
            .node
            .as_ref()
            .is_none_or(|n| !n.boot.dirs.iter().any(|(h, _)| *h == cwd_handle));

    let mut flags: u16 = PROC_SPAWN_PIPE_STDOUT | PROC_SPAWN_PIPE_STDERR;
    if !input_bytes.is_empty() {
        flags |= PROC_SPAWN_PIPE_STDIN;
    }
    if inherit_env {
        flags |= PROC_SPAWN_INHERIT_ENV;
    }

    let mut out = [0u8; 20];
    let mut desc = [0u8; 40];
    desc[0..4].copy_from_slice(&(prog.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(prog.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(argv_bytes.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(argv_bytes.len() as u32).to_le_bytes());
    desc[16..20].copy_from_slice(&(env_bytes.as_ptr() as u32).to_le_bytes());
    desc[20..24].copy_from_slice(&(env_bytes.len() as u32).to_le_bytes());
    desc[24..28].copy_from_slice(&0u32.to_le_bytes());
    desc[28..32].copy_from_slice(&0u32.to_le_bytes());
    desc[32..36].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[36..40].copy_from_slice(&20u32.to_le_bytes());

    let spawn_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_SPAWN,
        flags,
        handle: cwd_handle,
        ptr: desc.as_ptr() as u32,
        len: 40,
        ..GuestSqe::default()
    });
    if opened_cwd {
        let _ = host_ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: cwd_handle,
            ..GuestSqe::default()
        });
    }
    if spawn_cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(spawn_cqe),
            "spawn",
            Some(&prog),
        ));
    }
    let proc_h = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let pid = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let mut stdin_fd = u32::from_le_bytes(out[8..12].try_into().unwrap());
    let mut stdout_fd = u32::from_le_bytes(out[12..16].try_into().unwrap());
    let mut stderr_fd = u32::from_le_bytes(out[16..20].try_into().unwrap());

    let mut out_chunk = vec![0u8; 64 * 1024];
    let mut err_chunk = vec![0u8; 64 * 1024];
    let mut stdout_acc: Vec<u8> = Vec::new();
    let mut stderr_acc: Vec<u8> = Vec::new();

    let mut in_off = 0usize;
    let mut ud_in: Option<u64> = None;
    let mut ud_out: Option<u64> = None;
    let mut ud_err: Option<u64> = None;
    let mut ud_wait = Some(host_next_sync_ud());
    let mut wait_status = 0u32;
    let mut wait_done = false;

    let mut pending_sqes: Vec<GuestSqe> = Vec::with_capacity(4);
    if stdin_fd != 0 {
        if input_bytes.is_empty() {
            let _ = host_ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: stdin_fd,
                ..GuestSqe::default()
            });
            stdin_fd = 0;
        } else {
            let ud = host_next_sync_ud();
            ud_in = Some(ud);
            let n = input_bytes.len().min(MAX_IO_CHUNK_BYTES);
            pending_sqes.push(GuestSqe {
                opcode: OP_FS_WRITE,
                handle: stdin_fd,
                ptr: input_bytes.as_ptr() as u32,
                len: n as u32,
                arg: u64::MAX,
                user_data: ud,
                ..GuestSqe::default()
            });
        }
    }
    if stdout_fd != 0 {
        let ud = host_next_sync_ud();
        ud_out = Some(ud);
        pending_sqes.push(GuestSqe {
            opcode: OP_FS_READ,
            handle: stdout_fd,
            ptr: out_chunk.as_mut_ptr() as u32,
            len: out_chunk.len() as u32,
            arg: u64::MAX,
            user_data: ud,
            ..GuestSqe::default()
        });
    }
    if stderr_fd != 0 {
        let ud = host_next_sync_ud();
        ud_err = Some(ud);
        pending_sqes.push(GuestSqe {
            opcode: OP_FS_READ,
            handle: stderr_fd,
            ptr: err_chunk.as_mut_ptr() as u32,
            len: err_chunk.len() as u32,
            arg: u64::MAX,
            user_data: ud,
            ..GuestSqe::default()
        });
    }
    if let Some(ud) = ud_wait {
        pending_sqes.push(GuestSqe {
            opcode: OP_PROC_WAIT,
            handle: proc_h,
            user_data: ud,
            ..GuestSqe::default()
        });
    }

    let mut cqes = [GuestCqe::default(); 16];
    let mut unrelated = Vec::new();
    let mut close_uds: Vec<u64> = Vec::new();
    let queue_close = |fd: &mut u32, pending: &mut Vec<GuestSqe>, close_uds: &mut Vec<u64>| {
        if *fd != 0 {
            let h = *fd;
            *fd = 0;
            let ud = host_next_sync_ud();
            close_uds.push(ud);
            pending.push(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: h,
                user_data: ud,
                ..GuestSqe::default()
            });
        }
    };

    while ud_in.is_some()
        || ud_out.is_some()
        || ud_err.is_some()
        || !wait_done
        || !close_uds.is_empty()
    {
        let rc = host_ring_enter(&pending_sqes, &mut cqes, 1);
        pending_sqes.clear();
        if rc < 0 {
            break;
        }
        let cnt = (rc as usize).min(cqes.len());
        unrelated.clear();
        for &cqe in &cqes[..cnt] {
            if let Some(pos) = close_uds.iter().position(|&u| u == cqe.user_data) {
                close_uds.swap_remove(pos);
            } else if ud_in == Some(cqe.user_data) {
                ud_in = None;
                if cqe.status > 0 {
                    in_off += cqe.status as usize;
                    if in_off < input_bytes.len() && stdin_fd != 0 {
                        let ud = host_next_sync_ud();
                        ud_in = Some(ud);
                        let rem = input_bytes.len() - in_off;
                        let n = rem.min(MAX_IO_CHUNK_BYTES);
                        pending_sqes.push(GuestSqe {
                            opcode: OP_FS_WRITE,
                            handle: stdin_fd,
                            ptr: unsafe { input_bytes.as_ptr().add(in_off) } as u32,
                            len: n as u32,
                            arg: u64::MAX,
                            user_data: ud,
                            ..GuestSqe::default()
                        });
                        continue;
                    }
                }
                queue_close(&mut stdin_fd, &mut pending_sqes, &mut close_uds);
            } else if ud_out == Some(cqe.user_data) {
                ud_out = None;
                if cqe.status > 0 {
                    let n = (cqe.status as usize).min(out_chunk.len());
                    stdout_acc.extend_from_slice(&out_chunk[..n]);
                    let ud = host_next_sync_ud();
                    ud_out = Some(ud);
                    pending_sqes.push(GuestSqe {
                        opcode: OP_FS_READ,
                        handle: stdout_fd,
                        ptr: out_chunk.as_mut_ptr() as u32,
                        len: out_chunk.len() as u32,
                        arg: u64::MAX,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                } else {
                    queue_close(&mut stdout_fd, &mut pending_sqes, &mut close_uds);
                }
            } else if ud_err == Some(cqe.user_data) {
                ud_err = None;
                if cqe.status > 0 {
                    let n = (cqe.status as usize).min(err_chunk.len());
                    stderr_acc.extend_from_slice(&err_chunk[..n]);
                    let ud = host_next_sync_ud();
                    ud_err = Some(ud);
                    pending_sqes.push(GuestSqe {
                        opcode: OP_FS_READ,
                        handle: stderr_fd,
                        ptr: err_chunk.as_mut_ptr() as u32,
                        len: err_chunk.len() as u32,
                        arg: u64::MAX,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                } else {
                    queue_close(&mut stderr_fd, &mut pending_sqes, &mut close_uds);
                }
            } else if ud_wait == Some(cqe.user_data) {
                ud_wait = None;
                wait_done = true;
                if cqe.status == RING_OK {
                    wait_status = cqe.aux;
                }
            } else {
                unrelated.push(cqe);
            }
        }
        if !unrelated.is_empty() {
            host_stash_cqes(&unrelated);
        }
    }
    for fd in [stdin_fd, stdout_fd, stderr_fd] {
        if fd != 0 {
            let _ = host_ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: fd,
                ..GuestSqe::default()
            });
        }
    }
    let _ = host_ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: proc_h,
        ..GuestSqe::default()
    });

    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    let _ = rt.shadow.push(obj);
    set_prop(rt, r, "pid", JsValue::from_number(f64::from(pid)));
    set_prop(
        rt,
        r,
        "status",
        JsValue::from_number(f64::from(wait_status)),
    );
    let out_arr = alloc_uint8_array(rt, stdout_acc)?;
    let _ = rt.shadow.push(out_arr);
    set_prop(rt, r, "stdout", out_arr);
    let err_arr = alloc_uint8_array(rt, stderr_acc)?;
    set_prop(rt, r, "stderr", err_arr);
    rt.shadow.pop_to(saved);
    Ok(obj)
}

// ---------------------------------------------------------------------------
// Service Broker Bindings (`SVC_*`: zlib, crypto, tls, os, worker_threads)
// ---------------------------------------------------------------------------

fn call_svc(rt: &mut Runtime, op: u16, body: &[u8]) -> JsResult<Vec<u8>> {
    let res = match rt.node.as_ref() {
        Some(n) => n.service_call(op, body),
        None => Err("node host service unavailable".to_owned()),
    };
    res.map_err(|e| throw_msg_error(rt, &e))
}

fn push_len32(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn b_os_info(rt: &mut Runtime, _this: JsValue, _args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let bytes = call_svc(rt, SVC_OS_INFO, &[])?;
    let json_s = String::from_utf8_lossy(&bytes).into_owned();
    Ok(rt.alloc_string(json_s))
}

fn b_zlib_op(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let op_kind = arg_u32(rt, args, 0, 0)? as u8;
    let level = arg_f64(rt, args, 1, 6.0)? as i8;
    let data = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(2 + data.len());
    body.push(op_kind);
    body.push(level as u8);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_ZLIB_OP, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_zlib_open(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let op_kind = arg_u32(rt, args, 0, 0)? as u8;
    let level = arg_f64(rt, args, 1, 6.0)? as i8;
    let out = call_svc(rt, SVC_ZLIB_OPEN, &[op_kind, level as u8])?;
    if out.len() < 4 {
        return Err(throw_msg_error(rt, "invalid zlib open response"));
    }
    Ok(JsValue::from_number(f64::from(u32::from_le_bytes(
        out[0..4].try_into().unwrap(),
    ))))
}

fn b_zlib_feed(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let finish = u8::from(arg_bool(rt, args, 1));
    let chunk = match args.get(2).copied() {
        Some(v) if !v.is_undefined() && !v.is_null() => extract_bytes(rt, v)?,
        _ => Vec::new(),
    };
    let mut body = Vec::with_capacity(5 + chunk.len());
    body.extend_from_slice(&id.to_le_bytes());
    body.push(finish);
    body.extend_from_slice(&chunk);
    let out = call_svc(rt, SVC_ZLIB_FEED, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_zlib_close(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_ZLIB_CLOSE, &id.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

fn b_fs_realpath_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let abs = if raw.starts_with('/') {
        normalize_posix_path(&raw)
    } else {
        let cwd = rt.node.as_ref().map(|n| n.cwd.as_str()).unwrap_or("/");
        let joined = if cwd == "/" {
            format!("/{raw}")
        } else {
            format!("{cwd}/{raw}")
        };
        normalize_posix_path(&joined)
    };
    let out = call_svc(rt, SVC_REALPATH, abs.as_bytes()).map_err(|_| {
        let msg = rt
            .to_string_rust(rt.pending_exception)
            .unwrap_or_else(|_| "ENOENT: realpath failed".to_owned());
        let status = if msg.contains("EACCES") || msg.contains("EPERM") {
            RING_EPERM
        } else {
            RING_ENOENT
        };
        throw_sys_error(rt, status, "realpath", Some(&raw))
    })?;
    let s = String::from_utf8_lossy(&out).into_owned();
    Ok(rt.alloc_string(s))
}

fn b_fs_is_dir_writable(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let Ok((dir_h, _, _)) = resolve_cap_for_js(rt, &raw, "access") else {
        rt.pending_exception = JsValue::UNDEFINED;
        return Ok(JsValue::from_bool(false));
    };
    let ro = rt
        .node
        .as_ref()
        .is_some_and(|n| n.boot.ro_dirs.contains(&dir_h));
    Ok(JsValue::from_bool(!ro))
}

fn push_len8_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.push(b.len().min(255) as u8);
    out.extend_from_slice(&b[..b.len().min(255)]);
}

fn b_crypto_hash(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let data = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(1 + alg.len() + data.len());
    push_len8_str(&mut body, &alg);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_CRYPTO_HASH, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_hmac(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let key = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let data = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(5 + alg.len() + key.len() + data.len());
    push_len8_str(&mut body, &alg);
    push_len32(&mut body, &key);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_CRYPTO_HMAC, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_pbkdf2(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let pass = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let salt = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let iter = arg_u32(rt, args, 3, 1000)?;
    let keylen = arg_u32(rt, args, 4, 32)?;
    let mut body = Vec::new();
    push_len8_str(&mut body, &alg);
    body.extend_from_slice(&iter.to_le_bytes());
    body.extend_from_slice(&keylen.to_le_bytes());
    push_len32(&mut body, &pass);
    body.extend_from_slice(&salt);
    let out = call_svc(rt, SVC_CRYPTO_PBKDF2, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_hkdf(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let ikm = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let salt = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let info = extract_bytes(rt, args.get(3).copied().unwrap_or(JsValue::UNDEFINED))?;
    let keylen = arg_u32(rt, args, 4, 32)?;
    let mut body = Vec::new();
    push_len8_str(&mut body, &alg);
    body.extend_from_slice(&keylen.to_le_bytes());
    push_len32(&mut body, &ikm);
    push_len32(&mut body, &salt);
    body.extend_from_slice(&info);
    let out = call_svc(rt, SVC_CRYPTO_HKDF, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_scrypt(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let pass = extract_bytes(rt, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let salt = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let keylen = arg_u32(rt, args, 2, 32)?;
    let cost_n = arg_u32(rt, args, 3, 16384)?;
    let block_r = arg_u32(rt, args, 4, 8)?;
    let parallel_p = arg_u32(rt, args, 5, 1)?;
    let mut body = Vec::new();
    body.extend_from_slice(&keylen.to_le_bytes());
    body.extend_from_slice(&cost_n.to_le_bytes());
    body.extend_from_slice(&block_r.to_le_bytes());
    body.extend_from_slice(&parallel_p.to_le_bytes());
    push_len32(&mut body, &pass);
    body.extend_from_slice(&salt);
    let out = call_svc(rt, SVC_CRYPTO_SCRYPT, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_cipher(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let encrypt = if arg_bool(rt, args, 0) { 1u8 } else { 0u8 };
    let alg = arg_str(rt, args, 1)?;
    let key = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let iv = extract_bytes(rt, args.get(3).copied().unwrap_or(JsValue::UNDEFINED))?;
    let aad = if args.get(4).is_none_or(|v| v.is_undefined() || v.is_null()) {
        Vec::new()
    } else {
        extract_bytes(rt, args[4])?
    };
    let tag = if args.get(5).is_none_or(|v| v.is_undefined() || v.is_null()) {
        Vec::new()
    } else {
        extract_bytes(rt, args[5])?
    };
    let data = extract_bytes(rt, args.get(6).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::new();
    body.push(encrypt);
    push_len8_str(&mut body, &alg);
    push_len32(&mut body, &key);
    push_len32(&mut body, &iv);
    push_len32(&mut body, &aad);
    push_len32(&mut body, &tag);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_CRYPTO_CIPHER, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_keygen(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let kind = arg_u32(rt, args, 0, 0)? as u8; // 0=ed25519, 1=x25519
    let out = call_svc(rt, SVC_CRYPTO_KEYGEN, &[kind])?;
    if out.len() < 8 {
        return Err(throw_msg_error(rt, "malformed keygen response"));
    }
    let priv_len = u32::from_le_bytes(out[0..4].try_into().unwrap()) as usize;
    if 8 + priv_len > out.len() {
        return Err(throw_msg_error(rt, "truncated keygen response"));
    }
    let priv_bytes = out[4..4 + priv_len].to_vec();
    let pub_len = u32::from_le_bytes(out[4 + priv_len..8 + priv_len].try_into().unwrap()) as usize;
    if 8 + priv_len + pub_len > out.len() {
        return Err(throw_msg_error(rt, "truncated keygen response"));
    }
    let pub_bytes = out[8 + priv_len..8 + priv_len + pub_len].to_vec();
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    let _ = rt.shadow.push(obj);
    let res = (|| -> JsResult<JsValue> {
        let pub_u8 = alloc_uint8_array(rt, pub_bytes)?;
        let _ = rt.shadow.push(pub_u8);
        let priv_u8 = alloc_uint8_array(rt, priv_bytes)?;
        set_prop(rt, r, "publicKey", pub_u8);
        set_prop(rt, r, "privateKey", priv_u8);
        Ok(obj)
    })();
    rt.shadow.pop_to(saved);
    res
}

fn b_crypto_sign(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let kind = arg_u32(rt, args, 0, 0)? as u8;
    let priv_key = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let msg = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::new();
    body.push(kind);
    push_len32(&mut body, &priv_key);
    body.extend_from_slice(&msg);
    let out = call_svc(rt, SVC_CRYPTO_SIGN, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_crypto_verify(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let kind = arg_u32(rt, args, 0, 0)? as u8;
    let pub_key = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let msg = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let sig = extract_bytes(rt, args.get(3).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::new();
    body.push(kind);
    push_len32(&mut body, &pub_key);
    push_len32(&mut body, &sig);
    body.extend_from_slice(&msg);
    let out = call_svc(rt, SVC_CRYPTO_VERIFY, &body)?;
    Ok(JsValue::from_bool(out.first().copied() == Some(1)))
}

fn b_crypto_dh(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let priv_key = extract_bytes(rt, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let peer_pub = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::new();
    body.push(1u8); // X25519
    push_len32(&mut body, &priv_key);
    body.extend_from_slice(&peer_pub);
    let out = call_svc(rt, SVC_CRYPTO_DH, &body)?;
    alloc_uint8_array(rt, out)
}

fn b_tls_client_new(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let server_name = arg_str(rt, args, 0)?;
    let reject_unauth = args
        .get(1)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
    let alpn = if args.get(2).is_none_or(|v| v.is_undefined() || v.is_null()) {
        String::new()
    } else {
        arg_str(rt, args, 2)?
    };
    let ca_pem = if args.get(3).is_none_or(|v| v.is_undefined() || v.is_null()) {
        Vec::new()
    } else {
        extract_bytes(rt, args[3])?
    };
    let mut body = Vec::new();
    body.push(u8::from(reject_unauth));
    body.extend_from_slice(&(server_name.len() as u16).to_le_bytes());
    body.extend_from_slice(server_name.as_bytes());
    push_len32(&mut body, &ca_pem);
    body.extend_from_slice(&(alpn.len() as u16).to_le_bytes());
    body.extend_from_slice(alpn.as_bytes());
    let out = call_svc(rt, SVC_TLS_CLIENT_NEW, &body)?;
    if out.len() < 4 {
        return Err(throw_msg_error(rt, "invalid TLS client response"));
    }
    let id = u32::from_le_bytes(out[0..4].try_into().unwrap());
    Ok(JsValue::from_number(f64::from(id)))
}

fn b_tls_server_new(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let cert_pem = extract_bytes(rt, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let key_pem = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let alpn = if args.get(2).is_none_or(|v| v.is_undefined() || v.is_null()) {
        String::new()
    } else {
        arg_str(rt, args, 2)?
    };
    let mut body = Vec::new();
    push_len32(&mut body, &cert_pem);
    push_len32(&mut body, &key_pem);
    body.extend_from_slice(&(alpn.len() as u16).to_le_bytes());
    body.extend_from_slice(alpn.as_bytes());
    let out = call_svc(rt, SVC_TLS_SERVER_NEW, &body)?;
    if out.len() < 4 {
        return Err(throw_msg_error(rt, "invalid TLS server response"));
    }
    let id = u32::from_le_bytes(out[0..4].try_into().unwrap());
    Ok(JsValue::from_number(f64::from(id)))
}

fn b_tls_feed(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let net_in = if args.get(1).is_none_or(|v| v.is_undefined() || v.is_null()) {
        Vec::new()
    } else {
        extract_bytes(rt, args[1])?
    };
    let app_in = if args.get(2).is_none_or(|v| v.is_undefined() || v.is_null()) {
        Vec::new()
    } else {
        extract_bytes(rt, args[2])?
    };
    let mut body = Vec::with_capacity(12 + net_in.len() + app_in.len());
    body.extend_from_slice(&id.to_le_bytes());
    push_len32(&mut body, &app_in);
    push_len32(&mut body, &net_in);
    let out = call_svc(rt, SVC_TLS_FEED, &body)?;
    if out.len() < 10 {
        return Err(throw_msg_error(rt, "malformed TLS feed response"));
    }
    let handshake_done = out[0] != 0;
    let peer_eof = out[1] != 0;
    let app_len = u32::from_le_bytes(out[2..6].try_into().unwrap()) as usize;
    if 10 + app_len > out.len() {
        return Err(throw_msg_error(rt, "truncated TLS feed response"));
    }
    let app_out = out[6..6 + app_len].to_vec();
    let net_len = u32::from_le_bytes(out[6 + app_len..10 + app_len].try_into().unwrap()) as usize;
    if 10 + app_len + net_len > out.len() {
        return Err(throw_msg_error(rt, "truncated TLS feed net response"));
    }
    let net_out = out[10 + app_len..10 + app_len + net_len].to_vec();
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    let saved = rt.shadow.sp();
    let _ = rt.shadow.push(obj);
    let res = (|| -> JsResult<JsValue> {
        let net_u8 = alloc_uint8_array(rt, net_out)?;
        let _ = rt.shadow.push(net_u8);
        let app_u8 = alloc_uint8_array(rt, app_out)?;
        set_prop(rt, r, "handshakeDone", JsValue::from_bool(handshake_done));
        set_prop(rt, r, "eof", JsValue::from_bool(peer_eof));
        set_prop(rt, r, "netOut", net_u8);
        set_prop(rt, r, "appOut", app_u8);
        Ok(obj)
    })();
    rt.shadow.pop_to(saved);
    res
}

fn b_tls_close(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_TLS_CLOSE, &id.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

fn b_worker_spawn(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let is_eval = arg_bool(rt, args, 0);
    let code_or_path = arg_str(rt, args, 1)?;
    let wd_json = if args.get(2).is_none_or(|v| v.is_undefined() || v.is_null()) {
        "null".to_owned()
    } else {
        arg_str(rt, args, 2)?
    };
    let worker_cwd = rt.node.as_ref().map(|n| n.cwd.clone()).unwrap_or_default();
    let mut body = Vec::new();
    body.push(u8::from(is_eval));
    push_len32(&mut body, code_or_path.as_bytes());
    push_len32(&mut body, wd_json.as_bytes());
    push_len32(&mut body, worker_cwd.as_bytes());
    let out = call_svc(rt, SVC_WORKER_SPAWN, &body)?;
    if out.len() < 4 {
        return Err(throw_msg_error(rt, "invalid worker spawn response"));
    }
    let wid = u32::from_le_bytes(out[0..4].try_into().unwrap());
    // Ensure evt_rx async IPC reader is armed and refed.
    let (evt_rx, already_armed) = rt
        .node
        .as_ref()
        .map_or((0, true), |n| (n.boot.evt_rx, n.evt_rx_ud.is_some()));
    if let Some(node) = rt.node.as_mut() {
        node.active_refed_workers = node.active_refed_workers.saturating_add(1);
    }
    if evt_rx != 0 && !already_armed {
        let ud = arm_ipc_recv(rt, evt_rx, true, on_worker_evt_ipc);
        if let Some(node) = rt.node.as_mut() {
            node.evt_rx_ud = Some(ud);
        }
    } else if let Some(node) = rt.node.as_mut()
        && let Some(ud) = node.evt_rx_ud
        && let Some(op) = node.async_ops.get_mut(&ud)
    {
        op.refed = true;
    }
    Ok(JsValue::from_number(f64::from(wid)))
}

fn b_worker_post(rt: &mut Runtime, _this: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let wid = arg_u32(rt, args, 0, 0)?;
    let msg = arg_str(rt, args, 1)?;
    let mut body = Vec::with_capacity(4 + msg.len());
    body.extend_from_slice(&wid.to_le_bytes());
    body.extend_from_slice(msg.as_bytes());
    let _ = call_svc(rt, SVC_WORKER_POST, &body)?;
    Ok(JsValue::UNDEFINED)
}

fn b_worker_terminate(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let wid = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_WORKER_TERMINATE, &wid.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

fn b_worker_parent_post(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let msg = arg_str(rt, args, 0)?;
    let tx = rt.node.as_ref().map_or(0, |n| n.boot.parent_tx);
    if tx != 0 {
        let _ = host_ipc_send(tx as i32, msg.as_bytes());
    }
    Ok(JsValue::UNDEFINED)
}

fn b_worker_set_ref(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let is_parent = arg_bool(rt, args, 0);
    let delta_or_flag = arg_f64(rt, args, 1, 0.0)? as i32;
    if is_parent {
        let refed = delta_or_flag != 0;
        let (parent_rx, armed) = rt
            .node
            .as_ref()
            .map_or((0, true), |n| (n.boot.parent_rx, n.parent_rx_ud.is_some()));
        if let Some(node) = rt.node.as_mut() {
            node.parent_port_refed = refed;
            if let Some(ud) = node.parent_rx_ud
                && let Some(op) = node.async_ops.get_mut(&ud)
            {
                op.refed = refed;
            }
        }
        if refed && parent_rx != 0 && !armed {
            let ud = arm_ipc_recv(rt, parent_rx, true, on_worker_evt_ipc);
            if let Some(node) = rt.node.as_mut() {
                node.parent_rx_ud = Some(ud);
            }
        }
    } else if let Some(node) = rt.node.as_mut() {
        if delta_or_flag < 0 {
            node.active_refed_workers = node
                .active_refed_workers
                .saturating_sub(delta_or_flag.unsigned_abs());
        } else {
            node.active_refed_workers = node
                .active_refed_workers
                .saturating_add(delta_or_flag as u32);
        }
        if let Some(ud) = node.evt_rx_ud
            && let Some(op) = node.async_ops.get_mut(&ud)
        {
            op.refed = node.active_refed_workers > 0;
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn b_worker_set_handler(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(node) = rt.node.as_mut() {
        node.roots.insert("workerEventHandler".to_owned(), cb);
    }
    // Arm parent_rx in worker domains when handler is installed (unrefed until listener added).
    let (parent_rx, armed) = rt
        .node
        .as_ref()
        .map_or((0, true), |n| (n.boot.parent_rx, n.parent_rx_ud.is_some()));
    if parent_rx != 0 && !armed {
        let ud = arm_ipc_recv(rt, parent_rx, false, on_worker_evt_ipc);
        if let Some(node) = rt.node.as_mut() {
            node.parent_rx_ud = Some(ud);
        }
    }
    Ok(JsValue::UNDEFINED)
}

// ---------------------------------------------------------------------------
// Loader, CommonJS Wrapper, WebAssembly, and `node:vm` Bindings
// ---------------------------------------------------------------------------

fn b_compile_cjs_wrapper(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw_src = arg_str(rt, args, 0)?;
    let clean = crate::node::strip_shebang(&raw_src);
    let wrapped =
        format!("(function(exports, require, module, __filename, __dirname) {{\n{clean}\n}})");
    crate::compiler::eval_script_source(rt, &wrapped, false)
}

fn b_set_node_hooks(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let name = arg_str(rt, args, 0)?;
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(node) = rt.node.as_mut() {
        node.roots.insert(name, val);
    }
    Ok(JsValue::UNDEFINED)
}

fn b_vm_run_in_this_context(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let src = arg_str(rt, args, 0)?;
    crate::compiler::eval_script_source(rt, &src, false)
}

/// Runs `src` with `sandbox_obj` acting as the global object while standard
/// built-in intrinsics remain accessible through a realm-scoped fallback proxy.
fn b_vm_run_in_context(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let src = arg_str(rt, args, 0)?;
    let sandbox_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let Some(sandbox_ref) = sandbox_val.as_object_ref() else {
        rt.throw_type_error("contextifiedObject must be an object");
        return Err(JsThrow);
    };

    // Build a temporary realm-global wrapper object whose prototype delegates
    // to standard JS built-ins while own lookups/writes target `sandbox_ref`.
    let saved_global = rt.global_obj;
    let saved_lex = std::mem::take(&mut rt.global_lex);
    let saved_sp = rt.shadow.sp();
    let _ = rt.shadow.push(sandbox_val);
    // Root `saved_global` and every value inside `saved_lex` across GC while
    // `rt.global_obj` / `rt.global_lex` are temporarily swapped.
    let _ = rt.shadow.push(JsValue::from_object(saved_global));
    for &(v, _) in saved_lex.values() {
        if v.as_gc_root().is_some() {
            let _ = rt.shadow.push(v);
        }
    }

    // Load per-context persistent lexical bindings stored in `rt.node.vm_lex_envs`.
    let ctx_lex = rt
        .node
        .as_mut()
        .and_then(|n| n.vm_lex_envs.remove(&sandbox_ref))
        .unwrap_or_default();

    // Temporarily link `sandbox_ref`'s prototype chain through standard globals
    // only if `sandbox_ref` currently inherits directly from `Object.prototype`.
    let orig_proto = rt.heap.get_object(sandbox_ref).proto;
    let bridge = rt.alloc_object_with_proto(orig_proto);
    let _ = rt.shadow.push(JsValue::from_object(bridge));
    // Copy standard ECMA-262 intrinsic references (non-enumerable) onto `bridge`
    // so `Math`, `JSON`, `Array`, `Object`, `Error`, `Promise`, `console`, etc.
    // work inside the VM context without exposing host globals as own keys of `sandbox`.
    const STD_GLOBALS: &[&str] = &[
        "Object",
        "Function",
        "Array",
        "String",
        "Number",
        "Boolean",
        "Symbol",
        "BigInt",
        "Math",
        "Date",
        "RegExp",
        "Error",
        "TypeError",
        "RangeError",
        "SyntaxError",
        "ReferenceError",
        "URIError",
        "EvalError",
        "AggregateError",
        "JSON",
        "Promise",
        "Map",
        "Set",
        "WeakMap",
        "WeakSet",
        "Proxy",
        "Reflect",
        "ArrayBuffer",
        "SharedArrayBuffer",
        "DataView",
        "Int8Array",
        "Uint8Array",
        "Uint8ClampedArray",
        "Int16Array",
        "Uint16Array",
        "Int32Array",
        "Uint32Array",
        "Float32Array",
        "Float64Array",
        "BigInt64Array",
        "BigUint64Array",
        "parseInt",
        "parseFloat",
        "isNaN",
        "isFinite",
        "encodeURI",
        "encodeURIComponent",
        "decodeURI",
        "decodeURIComponent",
        "undefined",
        "NaN",
        "Infinity",
        "eval",
        "globalThis",
    ];
    for &name in STD_GLOBALS {
        let sym = rt.interner.intern(name);
        if name == "globalThis" {
            rt.define_own_data_property(bridge, sym, sandbox_val, PropertyAttrs::METHOD_DEFAULT);
        } else if let Ok(v) = rt.get_property_sym(JsValue::from_object(saved_global), sym)
            && !v.is_undefined()
        {
            rt.define_own_data_property(bridge, sym, v, PropertyAttrs::METHOD_DEFAULT);
        }
    }

    rt.heap.get_object_mut(sandbox_ref).proto = Some(bridge);
    rt.global_obj = sandbox_ref;
    rt.global_lex = ctx_lex;
    let res = crate::compiler::eval_script_source(rt, &src, false);
    let updated_lex = std::mem::replace(&mut rt.global_lex, saved_lex);
    rt.global_obj = saved_global;
    rt.heap.get_object_mut(sandbox_ref).proto = orig_proto;
    if let Some(node) = rt.node.as_mut() {
        node.vm_lex_envs.insert(sandbox_ref, updated_lex);
    }
    rt.shadow.pop_to(saved_sp);
    res
}

fn b_ensure_bundle_loaded(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let bundle_id = arg_u32(rt, args, 0, 0)?;
    crate::node::ensure_bundle_loaded(rt, bundle_id)?;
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
    if rt.shadow.push(obj).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    // Boot / Process / Timers / Stdio
    register_binding_fn(rt, r, "bootConfig", b_boot_config, 0);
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

    // Encoding / Random
    register_binding_fn(rt, r, "encodeString", b_encode_string, 2);
    register_binding_fn(rt, r, "decodeBytes", b_decode_bytes, 4);
    register_binding_fn(rt, r, "randomBytes", b_random_bytes, 1);
    register_binding_fn(rt, r, "randomFill", b_random_fill, 3);

    // Filesystem
    register_binding_fn(rt, r, "fsOpenSync", b_fs_open_sync, 3);
    register_binding_fn(rt, r, "fsCloseSync", b_fs_close_sync, 1);
    register_binding_fn(rt, r, "fsReadSync", b_fs_read_sync, 5);
    register_binding_fn(rt, r, "fsWriteSync", b_fs_write_sync, 5);
    register_binding_fn(rt, r, "fsReadFileSync", b_fs_read_file_sync, 1);
    register_binding_fn(rt, r, "fsWriteFileSync", b_fs_write_file_sync, 4);
    register_binding_fn(rt, r, "fsStatSync", b_fs_stat_sync, 2);
    register_binding_fn(rt, r, "fsFstatSync", b_fs_fstat_sync, 1);
    register_binding_fn(rt, r, "fsReaddirSync", b_fs_readdir_sync, 1);
    register_binding_fn(rt, r, "fsMkdirSync", b_fs_mkdir_sync, 2);
    register_binding_fn(rt, r, "fsUnlinkSync", b_fs_unlink_sync, 2);
    register_binding_fn(rt, r, "fsRenameSync", b_fs_rename_sync, 2);
    register_binding_fn(rt, r, "fsFsyncSync", b_fs_fsync_sync, 2);
    register_binding_fn(rt, r, "fsRealpathSync", b_fs_realpath_sync, 1);
    register_binding_fn(rt, r, "fsIsDirWritable", b_fs_is_dir_writable, 1);
    register_binding_fn(rt, r, "fsReadAsync", b_fs_read_async, 5);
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

    // Subprocess
    register_binding_fn(rt, r, "procSpawn", b_proc_spawn, 7);
    register_binding_fn(rt, r, "procWaitAsync", b_proc_wait_async, 3);
    register_binding_fn(rt, r, "procWaitSync", b_proc_wait_sync, 1);
    register_binding_fn(rt, r, "procKill", b_proc_kill, 2);
    register_binding_fn(rt, r, "procRunSync", b_proc_run_sync, 5);

    // Service Broker: OS / Zlib / Crypto / TLS / Workers
    register_binding_fn(rt, r, "osInfo", b_os_info, 0);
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
    register_binding_fn(rt, r, "compileCjsWrapper", b_compile_cjs_wrapper, 2);
    register_binding_fn(rt, r, "setNodeHook", b_set_node_hooks, 2);
    register_binding_fn(rt, r, "vmRunInThisContext", b_vm_run_in_this_context, 2);
    register_binding_fn(rt, r, "vmRunInContext", b_vm_run_in_context, 3);
    register_binding_fn(rt, r, "ensureBundleLoaded", b_ensure_bundle_loaded, 1);

    rt.shadow.pop_to(saved);
    Ok(obj)
}
