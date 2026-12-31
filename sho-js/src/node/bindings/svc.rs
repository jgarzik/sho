//! Host service broker bindings (`SVC_*`: zlib, crypto, TLS, OS, realpath, worker_threads).

use crate::host::{RING_ENOENT, RING_EPERM, host_ipc_send};
use crate::node::{
    SVC_CRYPTO_CIPHER, SVC_CRYPTO_DH, SVC_CRYPTO_HASH, SVC_CRYPTO_HKDF, SVC_CRYPTO_HMAC,
    SVC_CRYPTO_KEYGEN, SVC_CRYPTO_PBKDF2, SVC_CRYPTO_SCRYPT, SVC_CRYPTO_SIGN, SVC_CRYPTO_VERIFY,
    SVC_OS_INFO, SVC_REALPATH, SVC_TLS_CLIENT_NEW, SVC_TLS_CLOSE, SVC_TLS_FEED, SVC_TLS_SERVER_NEW,
    SVC_TTY_INFO, SVC_TTY_SET_RAW, SVC_TTY_WATCH_RESIZE, SVC_WORKER_POST, SVC_WORKER_SPAWN,
    SVC_WORKER_TERMINATE, SVC_ZLIB_CLOSE, SVC_ZLIB_FEED, SVC_ZLIB_OP, SVC_ZLIB_OPEN, WireReader,
    WireWriter, arm_ipc_recv, normalize_posix_path,
};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue};

use super::{
    alloc_buffer, alloc_uint8_array, arg_bool, arg_f64, arg_str, arg_u32, borrow_js_bytes,
    extract_bytes, js_buf_slice, on_worker_evt_ipc, resolve_cap_for_js, set_prop, throw_msg_error,
    throw_sys_error,
};

// ---------------------------------------------------------------------------
// Service Broker Bindings (`SVC_*`: zlib, crypto, tls, os, worker_threads)
// ---------------------------------------------------------------------------

fn call_svc(rt: &mut Runtime, op: u16, body: &[u8]) -> JsResult<Vec<u8>> {
    let res = match crate::node::node_state(&*rt) {
        Some(n) => n.service_call(op, body),
        None => Err("node host service unavailable".to_owned()),
    };
    res.map_err(|e| throw_msg_error(rt, &e))
}

fn push_len32(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

pub(super) fn b_os_info(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let bytes = call_svc(rt, SVC_OS_INFO, &[])?;
    let json_s = String::from_utf8_lossy(&bytes).into_owned();
    Ok(rt.alloc_string(json_s))
}

pub(super) fn b_tty_info(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd_f = arg_f64(rt, args, 0, -1.0)?;
    let (is_tty, cols, rows) = if fd_f.is_finite()
        && fd_f.fract() == 0.0
        && (0.0..=2.0).contains(&fd_f)
        && let Ok(bytes) = call_svc(rt, SVC_TTY_INFO, &(fd_f as u32).to_le_bytes())
        && bytes.len() >= 5
    {
        (
            bytes[0] != 0,
            u16::from_le_bytes([bytes[1], bytes[2]]),
            u16::from_le_bytes([bytes[3], bytes[4]]),
        )
    } else {
        (false, 0, 0)
    };
    let obj = rt.alloc_ordinary_object();
    let r = obj.as_object_ref().unwrap();
    set_prop(rt, r, "isTTY", JsValue::from_bool(is_tty));
    set_prop(rt, r, "columns", JsValue::from_i32(i32::from(cols)));
    set_prop(rt, r, "rows", JsValue::from_i32(i32::from(rows)));
    Ok(obj)
}

pub(super) fn b_tty_set_raw(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let enable = arg_bool(rt, args, 1);
    let mut body = [0u8; 5];
    body[0..4].copy_from_slice(&fd.to_le_bytes());
    body[4] = u8::from(enable);
    let _ = call_svc(rt, SVC_TTY_SET_RAW, &body)?;
    Ok(JsValue::from_bool(enable))
}

pub(super) fn b_tty_watch_resize(
    rt: &mut Runtime,
    _this: JsValue,
    _args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let _ = call_svc(rt, SVC_TTY_WATCH_RESIZE, &[]);
    // Ensure `evt_rx` is armed (unrefed unless workers are active) so `EVT_TTY_RESIZE`
    // wakes the event loop without keeping the process alive on its own.
    let (evt_rx, already_armed, refed) =
        crate::node::node_state(rt).map_or((0, true, false), |n| {
            (
                n.boot().evt_rx,
                n.evt_rx_ud().is_some(),
                n.active_refed_workers() > 0,
            )
        });
    if evt_rx != 0 && !already_armed {
        let ud = arm_ipc_recv(rt, evt_rx, refed, on_worker_evt_ipc);
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_evt_rx_ud(Some(ud));
        }
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_zlib_op(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let op_kind = arg_u32(rt, args, 0, 0)? as u8;
    let level = arg_f64(rt, args, 1, 6.0)? as i8;
    let data = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(2 + data.len());
    body.push(op_kind);
    body.push(level as u8);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_ZLIB_OP, &body)?;
    alloc_buffer(rt, out)
}

pub(super) fn b_zlib_open(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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

pub(super) fn b_zlib_feed(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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
    alloc_buffer(rt, out)
}

pub(super) fn b_zlib_close(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_ZLIB_CLOSE, &id.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_realpath_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let abs = if raw.starts_with('/') {
        normalize_posix_path(&raw)
    } else {
        let cwd = crate::node::node_state(rt).map(|n| n.cwd()).unwrap_or("/");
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

pub(super) fn b_fs_is_dir_writable(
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
    let ro = crate::node::node_state(rt).is_some_and(|n| n.boot().ro_dirs.contains(&dir_h));
    Ok(JsValue::from_bool(!ro))
}

fn push_len8_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.push(b.len().min(255) as u8);
    out.extend_from_slice(&b[..b.len().min(255)]);
}

pub(super) fn b_crypto_hash(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let data = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(1 + alg.len() + data.len());
    push_len8_str(&mut body, &alg);
    if let Some(default) = match alg.to_ascii_lowercase().replace('-', "").as_str() {
        "shake128" => Some(16),
        "shake256" => Some(32),
        _ => None,
    } {
        body.extend_from_slice(&arg_u32(rt, args, 2, default)?.to_le_bytes());
    }
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_CRYPTO_HASH, &body)?;
    alloc_buffer(rt, out)
}

pub(super) fn b_crypto_hmac(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let alg = arg_str(rt, args, 0)?;
    let key = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let data = extract_bytes(rt, args.get(2).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::with_capacity(5 + alg.len() + key.len() + data.len());
    push_len8_str(&mut body, &alg);
    push_len32(&mut body, &key);
    body.extend_from_slice(&data);
    let out = call_svc(rt, SVC_CRYPTO_HMAC, &body)?;
    alloc_buffer(rt, out)
}

pub(super) fn b_crypto_pbkdf2(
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

pub(super) fn b_crypto_hkdf(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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

pub(super) fn b_crypto_scrypt(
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

pub(super) fn b_crypto_cipher(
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

pub(super) fn b_crypto_keygen(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let kind = arg_u32(rt, args, 0, 0)? as u8;
    let mut request = vec![kind];
    if let Some(bytes) = args.get(1) {
        request.extend_from_slice(&extract_bytes(rt, *bytes)?);
    }
    let out = call_svc(rt, SVC_CRYPTO_KEYGEN, &request)?;
    let mut rd = WireReader::new(&out);
    let priv_bytes = rd
        .read_len32_bytes()
        .ok_or_else(|| throw_msg_error(rt, "truncated keygen response"))?
        .to_vec();
    let pub_bytes = rd
        .read_len32_bytes()
        .ok_or_else(|| throw_msg_error(rt, "truncated keygen response"))?
        .to_vec();
    let mut rt = rt.shadow_scope();
    let r = rt.alloc_ordinary_ref();
    let obj = JsValue::from_object(r);
    rt.root(obj)?;
    let pub_u8 = alloc_uint8_array(&mut rt, pub_bytes)?;
    rt.root(pub_u8)?;
    let priv_u8 = alloc_uint8_array(&mut rt, priv_bytes)?;
    set_prop(&mut rt, r, "publicKey", pub_u8);
    set_prop(&mut rt, r, "privateKey", priv_u8);
    Ok(obj)
}

pub(super) fn b_crypto_sign(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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

pub(super) fn b_crypto_verify(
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

pub(super) fn b_crypto_dh(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let priv_key = extract_bytes(rt, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let peer_pub = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut body = Vec::new();
    body.push(1u8); // X25519
    push_len32(&mut body, &priv_key);
    body.extend_from_slice(&peer_pub);
    let out = call_svc(rt, SVC_CRYPTO_DH, &body)?;
    alloc_uint8_array(rt, out)
}

pub(super) fn b_tls_client_new(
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
    let mut wr = WireWriter::new();
    wr.push_u8(u8::from(reject_unauth));
    wr.push_len16_str(&server_name);
    wr.push_len32_bytes(&ca_pem);
    wr.push_len16_str(&alpn);
    let out = call_svc(rt, SVC_TLS_CLIENT_NEW, wr.as_slice())?;
    let id = WireReader::new(&out)
        .read_u32()
        .ok_or_else(|| throw_msg_error(rt, "invalid TLS client response"))?;
    Ok(JsValue::from_number(f64::from(id)))
}

pub(super) fn b_tls_server_new(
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
    let mut wr = WireWriter::new();
    wr.push_len32_bytes(&cert_pem);
    wr.push_len32_bytes(&key_pem);
    wr.push_len16_str(&alpn);
    let out = call_svc(rt, SVC_TLS_SERVER_NEW, wr.as_slice())?;
    let id = WireReader::new(&out)
        .read_u32()
        .ok_or_else(|| throw_msg_error(rt, "invalid TLS server response"))?;
    Ok(JsValue::from_number(f64::from(id)))
}

pub(super) fn b_tls_feed(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let net_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let app_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);

    // Borrow Buffer/TypedArray bytes directly without per-call Vec cloning;
    // fall back to `extract_bytes` only for string/coercible inputs. If
    // `app_arg` triggers user JS coercion (`toString()`/`valueOf()`), re-verify
    // `net_arg` so a re-entrant ArrayBuffer detach/resize cannot yield a stale span.
    let net_present = !net_arg.is_undefined() && !net_arg.is_null();
    let app_present = !app_arg.is_undefined() && !app_arg.is_null();
    let mut net_borrow = if net_present {
        borrow_js_bytes(rt, net_arg)
    } else {
        None
    };
    let net_owned = if net_present && net_borrow.is_none() {
        Some(extract_bytes(rt, net_arg)?)
    } else {
        None
    };
    let app_borrow = if app_present {
        borrow_js_bytes(rt, app_arg)
    } else {
        None
    };
    let app_owned = if app_present && app_borrow.is_none() {
        let bytes = extract_bytes(rt, app_arg)?;
        if net_borrow.is_some() {
            net_borrow = borrow_js_bytes(rt, net_arg);
        }
        Some(bytes)
    } else {
        None
    };

    struct TlsFeedReply {
        handshake_done: bool,
        peer_eof: bool,
        app_out: Option<Vec<u8>>,
        net_out: Option<Vec<u8>>,
    }

    let parsed = {
        let Some(node) = crate::node::node_state(&*rt) else {
            return Err(throw_msg_error(rt, "node host service unavailable"));
        };
        let net_slice: &[u8] = if let Some((bref, start, end)) = net_borrow {
            js_buf_slice(rt, bref, start, end)
        } else if let Some(ref v) = net_owned {
            v.as_slice()
        } else {
            &[]
        };
        let app_slice: &[u8] = if let Some((bref, start, end)) = app_borrow {
            js_buf_slice(rt, bref, start, end)
        } else if let Some(ref v) = app_owned {
            v.as_slice()
        } else {
            &[]
        };
        node.service_call_with(
            SVC_TLS_FEED,
            |buf| {
                buf.reserve(12 + app_slice.len() + net_slice.len());
                buf.extend_from_slice(&id.to_le_bytes());
                buf.extend_from_slice(&(app_slice.len() as u32).to_le_bytes());
                buf.extend_from_slice(app_slice);
                buf.extend_from_slice(&(net_slice.len() as u32).to_le_bytes());
                buf.extend_from_slice(net_slice);
            },
            |out| -> Result<TlsFeedReply, &'static str> {
                let mut rd = WireReader::new(out);
                let handshake_done = rd.read_u8().ok_or("malformed TLS feed response")? != 0;
                let peer_eof = rd.read_u8().ok_or("malformed TLS feed response")? != 0;
                let app_bytes = rd.read_len32_bytes().ok_or("truncated TLS feed response")?;
                let net_bytes = rd
                    .read_len32_bytes()
                    .ok_or("truncated TLS feed net response")?;
                let app_out = (!app_bytes.is_empty()).then(|| app_bytes.to_vec());
                let net_out = (!net_bytes.is_empty()).then(|| net_bytes.to_vec());
                Ok(TlsFeedReply {
                    handshake_done,
                    peer_eof,
                    app_out,
                    net_out,
                })
            },
        )
    };
    let TlsFeedReply {
        handshake_done,
        peer_eof,
        app_out,
        net_out,
    } = match parsed {
        Ok(Ok(v)) => v,
        Ok(Err(msg)) => return Err(throw_msg_error(rt, msg)),
        Err(err) => return Err(throw_msg_error(rt, &err)),
    };

    let mut rt = rt.shadow_scope();
    let r = rt.alloc_ordinary_ref();
    let obj = JsValue::from_object(r);
    rt.root(obj)?;
    let net_buf = match net_out {
        Some(v) => {
            let b = alloc_buffer(&mut rt, v)?;
            rt.root(b)?;
            b
        }
        None => JsValue::NULL,
    };
    let app_buf = match app_out {
        Some(v) => {
            let b = alloc_buffer(&mut rt, v)?;
            rt.root(b)?;
            b
        }
        None => JsValue::NULL,
    };
    let shape = if let Some(cached) = crate::node::node_state(&rt).and_then(|n| n.tls_feed_shape())
    {
        cached
    } else {
        let mut s = crate::gc::ShapeTable::EMPTY;
        for name in ["handshakeDone", "eof", "netOut", "appOut"] {
            let sym = rt.interner.intern(name);
            let (next, _) =
                rt.shapes
                    .transition_add(s, sym, crate::gc::PropertyAttrs::DATA_DEFAULT);
            s = next;
        }
        if let Some(node) = crate::node::node_state_mut(&mut rt) {
            node.set_tls_feed_shape(s);
        }
        s
    };
    let o = rt.heap.get_object_mut(r);
    o.shape = shape;
    o.slots.resize(4, JsValue::UNDEFINED);
    o.slots[0] = JsValue::from_bool(handshake_done);
    o.slots[1] = JsValue::from_bool(peer_eof);
    o.slots[2] = net_buf;
    o.slots[3] = app_buf;
    Ok(obj)
}

pub(super) fn b_tls_close(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let id = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_TLS_CLOSE, &id.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_worker_spawn(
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
    let worker_cwd = crate::node::node_state(rt)
        .map(|n| n.cwd().to_owned())
        .unwrap_or_default();
    let mut wr = WireWriter::new();
    wr.push_u8(u8::from(is_eval));
    wr.push_len32_bytes(code_or_path.as_bytes());
    wr.push_len32_bytes(wd_json.as_bytes());
    wr.push_len32_bytes(worker_cwd.as_bytes());
    let out = call_svc(rt, SVC_WORKER_SPAWN, wr.as_slice())?;
    let wid = WireReader::new(&out)
        .read_u32()
        .ok_or_else(|| throw_msg_error(rt, "invalid worker spawn response"))?;
    // Ensure evt_rx async IPC reader is armed and refed.
    let (evt_rx, already_armed) = crate::node::node_state(rt)
        .map_or((0, true), |n| (n.boot().evt_rx, n.evt_rx_ud().is_some()));
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.adjust_refed_workers(1);
    }
    if evt_rx != 0 && !already_armed {
        let ud = arm_ipc_recv(rt, evt_rx, true, on_worker_evt_ipc);
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_evt_rx_ud(Some(ud));
        }
    }
    Ok(JsValue::from_number(f64::from(wid)))
}

pub(super) fn b_worker_post(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let wid = arg_u32(rt, args, 0, 0)?;
    let msg = arg_str(rt, args, 1)?;
    let mut body = Vec::with_capacity(4 + msg.len());
    body.extend_from_slice(&wid.to_le_bytes());
    body.extend_from_slice(msg.as_bytes());
    let _ = call_svc(rt, SVC_WORKER_POST, &body)?;
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_worker_terminate(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let wid = arg_u32(rt, args, 0, 0)?;
    let _ = call_svc(rt, SVC_WORKER_TERMINATE, &wid.to_le_bytes());
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_worker_parent_post(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let msg = arg_str(rt, args, 0)?;
    let tx = crate::node::node_state(rt).map_or(0, |n| n.boot().parent_tx);
    if tx != 0 {
        let _ = host_ipc_send(tx as i32, msg.as_bytes());
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_worker_set_ref(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let is_parent = arg_bool(rt, args, 0);
    let delta_or_flag = arg_f64(rt, args, 1, 0.0)? as i32;
    if is_parent {
        let refed = delta_or_flag != 0;
        let (parent_rx, armed) = crate::node::node_state(rt).map_or((0, true), |n| {
            (n.boot().parent_rx, n.parent_rx_ud().is_some())
        });
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_parent_port_refed(refed);
        }
        if refed && parent_rx != 0 && !armed {
            let ud = arm_ipc_recv(rt, parent_rx, true, on_worker_evt_ipc);
            if let Some(node) = crate::node::node_state_mut(rt) {
                node.set_parent_rx_ud(Some(ud));
            }
        }
    } else if let Some(node) = crate::node::node_state_mut(rt) {
        node.adjust_refed_workers(delta_or_flag);
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_worker_set_handler(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.set_root("workerEventHandler", cb);
    }
    // Arm parent_rx in worker domains when handler is installed (unrefed until listener added).
    let (parent_rx, armed) = crate::node::node_state(rt).map_or((0, true), |n| {
        (n.boot().parent_rx, n.parent_rx_ud().is_some())
    });
    if parent_rx != 0 && !armed {
        let ud = arm_ipc_recv(rt, parent_rx, false, on_worker_evt_ipc);
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_parent_rx_ud(Some(ud));
        }
    }
    Ok(JsValue::UNDEFINED)
}
