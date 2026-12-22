//! Capability-based filesystem bindings (`OP_FS_*` sync + async).

use crate::gc::ObjectKind;
use crate::host::{
    FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL,
    FS_OPEN_READ, FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE,
    FS_UNLINK_DIR, FS_WRITE_NONBLOCK, GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES, OP_FS_CHMOD,
    OP_FS_FSYNC, OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR, OP_FS_READLINK,
    OP_FS_RENAME, OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE, OP_FS_UNLINK, OP_FS_UTIMENS,
    OP_FS_WRITE, OP_IO_CLOSE, RING_EBUFFER_TOO_SMALL, RING_EIO, RING_EPERM, RING_OK,
    host_ring_submit_one,
};
use crate::node::{
    PendingAsyncOp, RingFd, StatRecord, flush_queued_sqes_nonblocking, queue_fire_and_forget_sqe,
    submit_async_op,
};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    alloc_buffer, arg_bool, arg_str, arg_u32, borrow_js_bytes, cqe_err, extract_bytes,
    invoke_js_cb, js_buf_slice, js_buf_slice_mut, on_async_read_cb, on_async_stat_cb,
    on_async_status_cb, resolve_cap_for_js, set_prop, stat_to_js_object, throw_sys_error,
};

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

pub(super) fn b_fs_open_sync(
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

pub(super) fn b_fs_close_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    if fd == 0 {
        return Ok(JsValue::UNDEFINED);
    }
    // Flush any queued async SQEs (e.g. `OP_CANCEL` or `OP_NET_SHUTDOWN` on
    // this descriptor) before synchronously closing `fd` so ordering is exact.
    flush_queued_sqes_nonblocking(rt);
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

pub(super) fn b_fs_read_sync(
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
    let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target) else {
        rt.throw_type_error("Expected Uint8Array or Buffer");
        return Err(JsThrow);
    };
    let cap = base_end - base;
    if len == 0 || offset >= cap {
        return Ok(JsValue::from_i32(0));
    }
    let read_len = len.min(cap - offset);
    // Zero-copy direct DMA into the target JS Buffer / TypedArray backing store.
    // `host_ring_submit_one` is synchronous and cannot re-enter JS or trigger GC.
    let cqe = {
        let slice = js_buf_slice_mut(rt, buf_ref, base + offset, base + offset + read_len);
        host_ring_submit_one(GuestSqe {
            opcode: OP_FS_READ,
            handle: fd,
            ptr: slice.as_mut_ptr() as u32,
            len: slice.len() as u32,
            arg: file_off,
            ..GuestSqe::default()
        })
    };
    if cqe.status < 0 {
        return Err(throw_sys_error(rt, cqe_err(cqe), "read", None));
    }
    let n = (cqe.status as usize).min(read_len);
    Ok(JsValue::from_number(n as f64))
}

pub(super) fn b_fs_write_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let data_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    // Coerce all numeric arguments BEFORE borrowing `data_val` so hostile
    // `valueOf()` hooks cannot detach/resize `data_val`'s backing ArrayBuffer.
    let raw_offset = arg_u32(rt, args, 2, 0)? as usize;
    let raw_req_len = if args.get(3).is_none_or(|v| v.is_undefined() || v.is_null()) {
        None
    } else {
        Some(arg_u32(rt, args, 3, 0)? as usize)
    };
    let pos_v = args.get(4).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    let borrowed = borrow_js_bytes(rt, data_val);
    let owned: Vec<u8>;
    let total_len = if let Some((_, base, end)) = borrowed {
        owned = Vec::new();
        end - base
    } else {
        owned = extract_bytes(rt, data_val)?;
        owned.len()
    };
    let offset = raw_offset.min(total_len);
    let req_len = raw_req_len.map_or(total_len - offset, |r| r.min(total_len - offset));
    let write_res: Result<usize, GuestCqe> = (|| {
        let slice = if let Some((buf_ref, base, _)) = borrowed {
            js_buf_slice(rt, buf_ref, base + offset, base + offset + req_len)
        } else {
            &owned[offset..offset + req_len]
        };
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
                return Err(cqe);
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
        Ok(total)
    })();
    match write_res {
        Ok(total) => Ok(JsValue::from_number(total as f64)),
        Err(cqe) => Err(throw_sys_error(rt, cqe_err(cqe), "write", None)),
    }
}

/// Non-blocking stream write (`OP_FS_WRITE` with `FS_WRITE_NONBLOCK`).
/// Returns bytes written (`>= 0`), `-1` on `EAGAIN`/`EINTR`, or throws on
/// fatal errors (`EPIPE`, `ECONNRESET`, `EBADF`, etc.).
pub(super) fn b_fs_write_nonblock(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let buf_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let owned: Vec<u8>;
    let slice: &[u8] = if let Some((bref, base, base_end)) = borrow_js_bytes(rt, buf_val) {
        js_buf_slice(rt, bref, base, base_end)
    } else {
        owned = extract_bytes(rt, buf_val)?;
        &owned
    };
    if slice.is_empty() {
        return Ok(JsValue::from_i32(0));
    }
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_WRITE,
        flags: FS_WRITE_NONBLOCK,
        handle: fd,
        ptr: slice.as_ptr() as u32,
        len: slice.len().min(MAX_IO_CHUNK_BYTES) as u32,
        arg: u64::MAX,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        let err = cqe_err(cqe);
        if err == 11 || err == 4 {
            // Linux EAGAIN (11) / EINTR (4): caller should enqueue async write.
            return Ok(JsValue::from_i32(-1));
        }
        return Err(throw_sys_error(rt, err, "write", None));
    }
    Ok(JsValue::from_i32(cqe.status))
}

pub(super) fn b_fs_read_file_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let enc_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let want_utf8 = if let Some(sref) = enc_val.as_string_ref() {
        rt.heap
            .get_string(sref)
            .as_ascii_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("utf8") || s.eq_ignore_ascii_case("utf-8"))
    } else {
        false
    };
    let res = match crate::node::node_state(&*rt) {
        Some(node) => node.fs_read_file_sync(&raw),
        None => Err(RING_EPERM),
    };
    let data = match res {
        Ok(b) => b,
        Err(code) => return Err(throw_sys_error(rt, code, "open", Some(&raw))),
    };
    if want_utf8 {
        let s = match String::from_utf8(data) {
            Ok(valid) => valid,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        };
        return Ok(rt.alloc_string(s));
    }
    alloc_buffer(rt, data)
}

pub(super) fn b_fs_write_file_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let data_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let flags_str = if args.get(2).is_none_or(|v| v.is_undefined()) {
        "w".to_owned()
    } else {
        arg_str(rt, args, 2)?
    };
    let mode = u64::from(arg_u32(rt, args, 3, 0o666)?);
    // Validate and convert `data_val` BEFORE opening/truncating the target file
    // so invalid data throws TypeError without clobbering existing files.
    let borrowed = borrow_js_bytes(rt, data_val);
    let ascii_sref: Option<crate::value::GcRef>;
    let owned_buf: Vec<u8>;
    if borrowed.is_some() {
        ascii_sref = None;
        owned_buf = Vec::new();
    } else if let Some(sref) = data_val.as_string_ref()
        && rt.heap.get_string(sref).as_ascii_str().is_some()
    {
        ascii_sref = Some(sref);
        owned_buf = Vec::new();
    } else {
        ascii_sref = None;
        owned_buf = extract_bytes(rt, data_val)?;
    }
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
    let fd = RingFd::new(open_cqe.aux);
    // Zero-copy fast path for Buffers/TypedArrays and pure-ASCII strings.
    let slice: &[u8] = if let Some((buf_ref, start, end)) = borrowed {
        js_buf_slice(rt, buf_ref, start, end)
    } else if let Some(sref) = ascii_sref {
        rt.heap
            .get_string(sref)
            .as_ascii_str()
            .expect("verified ascii string")
            .as_bytes()
    } else {
        &owned_buf
    };
    let mut off = 0usize;
    while off < slice.len() {
        let chunk = (slice.len() - off).min(MAX_IO_CHUNK_BYTES);
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_WRITE,
            handle: fd.raw(),
            ptr: slice[off..].as_ptr() as u32,
            len: chunk as u32,
            arg: u64::MAX,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            return Err(throw_sys_error(rt, cqe_err(cqe), "write", Some(&raw)));
        }
        let n = cqe.status as usize;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_stat_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let nofollow = arg_bool(rt, args, 1);
    let res = match crate::node::node_state(&*rt) {
        Some(node) => node.fs_stat_sync(&raw, nofollow),
        None => Err(RING_EPERM),
    };
    let st = match res {
        Ok(s) => s,
        Err(code) => return Err(throw_sys_error(rt, code, "stat", Some(&raw))),
    };
    stat_to_js_object(rt, st)
}

pub(super) fn b_fs_fstat_sync(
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

pub(super) fn b_fs_readdir_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    // Defaults to `true` (returning `{name, type}` objects) when omitted;
    // `false` skips object allocation and returns a sorted `Array<string>`.
    let with_types = args
        .get(1)
        .is_none_or(|v| v.is_undefined() || rt.to_boolean(*v));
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
    let fd = RingFd::new(open_cqe.aux);
    let mut buf = crate::node::node_state_mut(rt)
        .map(|n| n.take_readdir_scratch())
        .unwrap_or_default();
    if buf.len() < 64 * 1024 {
        buf.resize(64 * 1024, 0);
    }
    let mut entries: Vec<(String, u8)> = Vec::new();
    let mut names_only: Vec<String> = Vec::new();
    let mut cookie: u64 = 0;
    let mut read_err: Option<GuestCqe> = None;
    loop {
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_READDIR,
            handle: fd.raw(),
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            arg: cookie,
            ..GuestSqe::default()
        });
        if cqe.status < 0 {
            read_err = Some(cqe);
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
            if with_types {
                entries.push((name, d_type));
            } else {
                names_only.push(name);
            }
        }
        if last_off == cookie || last_off == 0 {
            break;
        }
        cookie = last_off;
    }
    if let Some(node) = crate::node::node_state_mut(rt) {
        node.return_readdir_scratch(buf);
    }
    drop(fd);
    if let Some(cqe) = read_err {
        return Err(throw_sys_error(rt, cqe_err(cqe), "scandir", Some(&raw)));
    }
    let mut rt = rt.shadow_scope();
    if !with_types {
        names_only.sort_unstable();
        let arr_val = rt.alloc_array(Vec::with_capacity(names_only.len()));
        rt.root(arr_val)?;
        let arr_ref = arr_val.as_object_ref().expect("array");
        for name in names_only {
            let ns = rt.alloc_string(name);
            if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
                arr.push(ns);
            }
        }
        return Ok(arr_val);
    }
    let arr_val = rt.alloc_array(Vec::with_capacity(entries.len()));
    rt.root(arr_val)?;
    let arr_ref = arr_val.as_object_ref().expect("array");
    for (name, d_type) in entries {
        let o_ref = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(o_ref);
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
            arr.push(o);
        }
        let ns = rt.alloc_string(name);
        set_prop(&mut rt, o_ref, "name", ns);
        set_prop(&mut rt, o_ref, "type", JsValue::from_i32(i32::from(d_type)));
    }
    Ok(arr_val)
}

pub(super) fn b_fs_mkdir_sync(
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

pub(super) fn b_fs_unlink_sync(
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

pub(super) fn b_fs_rename_sync(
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

pub(super) fn b_fs_fsync_sync(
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

pub(super) fn b_fs_symlink_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let target = arg_str(rt, args, 0)?;
    let link_raw = arg_str(rt, args, 1)?;
    let (dir_h, link_rel, _) = resolve_cap_for_js(rt, &link_raw, "symlink")?;
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(target.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(target.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(link_rel.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(link_rel.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_SYMLINK,
        handle: dir_h,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(cqe),
            "symlink",
            Some(&link_raw),
        ));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_readlink_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "readlink")?;
    let max_cap = 4096usize;
    let mut out = vec![0u8; max_cap];
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(max_cap as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_READLINK,
        handle: dir_h,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Err(throw_sys_error(rt, cqe_err(cqe), "readlink", Some(&raw)));
    }
    out.truncate((cqe.status as usize).min(max_cap));
    alloc_buffer(rt, out)
}

pub(super) fn b_fs_link_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let old_raw = arg_str(rt, args, 0)?;
    let new_raw = arg_str(rt, args, 1)?;
    let (old_dir, old_rel, _) = resolve_cap_for_js(rt, &old_raw, "link")?;
    let (new_dir, new_rel, _) = resolve_cap_for_js(rt, &new_raw, "link")?;
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(old_rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(old_rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(new_rel.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(new_rel.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_LINK,
        flags: 0,
        handle: old_dir,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(new_dir),
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "link", Some(&old_raw)));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_utimes_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let a_sec = arg_i64_val(rt, args, 1, 0)?;
    let a_ns = arg_i64_val(rt, args, 2, 0)?;
    let m_sec = arg_i64_val(rt, args, 3, 0)?;
    let m_ns = arg_i64_val(rt, args, 4, 0)?;
    let nofollow = arg_bool(rt, args, 5);
    let syscall = if nofollow { "lutimes" } else { "utimes" };
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, syscall)?;
    let mut payload = Vec::with_capacity(32 + rel.len());
    payload.extend_from_slice(&a_sec.to_le_bytes());
    payload.extend_from_slice(&a_ns.to_le_bytes());
    payload.extend_from_slice(&m_sec.to_le_bytes());
    payload.extend_from_slice(&m_ns.to_le_bytes());
    payload.extend_from_slice(rel.as_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_UTIMENS,
        flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
        handle: dir_h,
        ptr: payload.as_ptr() as u32,
        len: payload.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), syscall, Some(&raw)));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_chmod_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let mode = u64::from(arg_u32(rt, args, 1, 0o644)? & 0o7777);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "chmod")?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_CHMOD,
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "chmod", Some(&raw)));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_fchmod_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let mode = u64::from(arg_u32(rt, args, 1, 0o644)? & 0o7777);
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_CHMOD,
        handle: fd,
        ptr: 0,
        len: 0,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "fchmod", None));
    }
    Ok(JsValue::UNDEFINED)
}

/// Opens a directory capability handle (`CapResource::Dir`) confined via
/// `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)` for `node:wasi` preopens.
pub(super) fn b_fs_open_dir_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "open")?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags: FS_OPEN_READ | FS_OPEN_DIRECTORY,
        handle: dir_h,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: 0,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "open", Some(&raw)));
    }
    Ok(JsValue::from_number(f64::from(cqe.aux)))
}

/// Directory-handle-relative `OP_FS_OPENAT` with explicit `FS_OPEN_*` bitmask.
pub(super) fn b_fs_open_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let rel = arg_str(rt, args, 1)?;
    let flags = arg_u32(rt, args, 2, u32::from(FS_OPEN_READ))? as u16;
    let mode = u64::from(arg_u32(rt, args, 3, 0o666)?);
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags,
        handle: dir_cap,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "open", Some(&rel)));
    }
    Ok(JsValue::from_number(f64::from(cqe.aux)))
}

/// Directory-handle-relative `OP_FS_STAT` confined beneath `dir_cap`.
pub(super) fn b_fs_stat_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let rel = arg_str(rt, args, 1)?;
    let nofollow = arg_bool(rt, args, 2);
    let mut out = [0u8; FS_STAT_RECORD_SIZE];
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(out.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_STAT,
        flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
        handle: dir_cap,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "stat", Some(&rel)));
    }
    let Some(st) = StatRecord::from_le_bytes(&out) else {
        return Err(throw_sys_error(rt, RING_EIO, "stat", Some(&rel)));
    };
    stat_to_js_object(rt, st)
}

fn arg_u64_val(rt: &mut Runtime, args: &[JsValue], idx: usize, default: u64) -> JsResult<u64> {
    let Some(&v) = args.get(idx) else {
        return Ok(default);
    };
    if v.is_undefined() || v.is_null() {
        return Ok(default);
    }
    if let Some(bi) = v.as_bigint_ref() {
        return Ok(rt.heap.get_bigint(bi).to_u64_wrapping());
    }
    Ok(rt.to_number(v)?.max(0.0) as u64)
}

fn arg_i64_val(rt: &mut Runtime, args: &[JsValue], idx: usize, default: i64) -> JsResult<i64> {
    let Some(&v) = args.get(idx) else {
        return Ok(default);
    };
    if v.is_undefined() || v.is_null() {
        return Ok(default);
    }
    if let Some(bi) = v.as_bigint_ref() {
        return Ok(rt.heap.get_bigint(bi).to_i64_wrapping());
    }
    Ok(rt.to_number(v)? as i64)
}

/// Directory-handle-relative `OP_FS_READDIR` directly against an open `dir_cap`,
/// starting at kernel directory cookie `start_cookie` and preserving each entry's
/// `(name, type, cookie, ino)`.
pub(super) fn b_fs_readdir_fd_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let start_cookie = arg_u64_val(rt, args, 1, 0)?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut entries: Vec<(String, u8, u64, u64)> = Vec::new();
    let mut cookie: u64 = start_cookie;
    loop {
        let cqe = host_ring_submit_one(GuestSqe {
            opcode: OP_FS_READDIR,
            handle: dir_cap,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            arg: cookie,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = (cqe.aux as usize).max(buf.len().saturating_mul(2));
            if needed > MAX_IO_CHUNK_BYTES || buf.len() >= MAX_IO_CHUNK_BYTES {
                return Err(throw_sys_error(rt, cqe_err(cqe), "scandir", None));
            }
            buf.resize(needed.min(MAX_IO_CHUNK_BYTES), 0);
            continue;
        }
        if cqe.status < 0 {
            return Err(throw_sys_error(rt, cqe_err(cqe), "scandir", None));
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
            let ino = u64::from_le_bytes(buf[pos + 4..pos + 12].try_into().unwrap());
            let d_off = u64::from_le_bytes(buf[pos + 12..pos + 20].try_into().unwrap());
            pos += 20;
            if pos + name_len > n {
                break;
            }
            let name = String::from_utf8_lossy(&buf[pos..pos + name_len]).into_owned();
            pos += name_len;
            last_off = d_off;
            entries.push((name, d_type, d_off, ino));
        }
        if last_off == cookie || last_off == 0 {
            break;
        }
        cookie = last_off;
    }
    let mut rt = rt.shadow_scope();
    let arr_val = rt.alloc_array(Vec::with_capacity(entries.len()));
    rt.root(arr_val)?;
    let arr_ref = arr_val.as_object_ref().expect("array");
    for (name, d_type, d_off, ino) in entries {
        let o_ref = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(o_ref);
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
            arr.push(o);
        }
        let ns = rt.alloc_string(name);
        set_prop(&mut rt, o_ref, "name", ns);
        set_prop(&mut rt, o_ref, "type", JsValue::from_i32(i32::from(d_type)));
        let ck_bi = rt
            .heap
            .alloc_bigint(crate::bigint::JsBigInt::from_u64(d_off));
        set_prop(&mut rt, o_ref, "cookie", JsValue::from_bigint(ck_bi));
        let ino_bi = rt.heap.alloc_bigint(crate::bigint::JsBigInt::from_u64(ino));
        set_prop(&mut rt, o_ref, "ino", JsValue::from_bigint(ino_bi));
    }
    Ok(arr_val)
}

/// File-descriptor `OP_FS_TRUNCATE` for `node:wasi` `fd_filestat_set_size`.
pub(super) fn b_fs_truncate_fd_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let size = arg_u64_val(rt, args, 1, 0)?;
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_TRUNCATE,
        handle: fd,
        arg: size,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "ftruncate", None));
    }
    Ok(JsValue::UNDEFINED)
}

/// Descriptor- or directory-relative `OP_FS_UTIMENS` for `node:wasi`.
pub(super) fn b_fs_utimens_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let handle = arg_u32(rt, args, 0, 0)?;
    let rel_opt = match args.get(1).copied() {
        Some(v) if !v.is_null() && !v.is_undefined() => Some(rt.to_string_rust(v)?),
        _ => None,
    };
    let a_sec = arg_i64_val(rt, args, 2, 0)?;
    let a_ns = arg_i64_val(rt, args, 3, 0)?;
    let m_sec = arg_i64_val(rt, args, 4, 0)?;
    let m_ns = arg_i64_val(rt, args, 5, 0)?;
    let nofollow = arg_bool(rt, args, 6);
    let mut payload = Vec::with_capacity(32 + rel_opt.as_ref().map_or(0, String::len));
    payload.extend_from_slice(&a_sec.to_le_bytes());
    payload.extend_from_slice(&a_ns.to_le_bytes());
    payload.extend_from_slice(&m_sec.to_le_bytes());
    payload.extend_from_slice(&m_ns.to_le_bytes());
    if let Some(ref rel) = rel_opt {
        payload.extend_from_slice(rel.as_bytes());
    }
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_UTIMENS,
        flags: if nofollow && rel_opt.is_some() {
            FS_STAT_NOFOLLOW
        } else {
            0
        },
        handle,
        ptr: payload.as_ptr() as u32,
        len: payload.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(cqe),
            "utimens",
            rel_opt.as_deref(),
        ));
    }
    Ok(JsValue::UNDEFINED)
}

/// Directory-handle-relative `OP_FS_LINK` confined beneath `old_dir`/`new_dir`.
pub(super) fn b_fs_link_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let old_dir = arg_u32(rt, args, 0, 0)?;
    let old_rel = arg_str(rt, args, 1)?;
    let new_dir = arg_u32(rt, args, 2, 0)?;
    let new_rel = arg_str(rt, args, 3)?;
    let follow = arg_bool(rt, args, 4);
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(old_rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(old_rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(new_rel.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(new_rel.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_LINK,
        flags: if follow { FS_LINK_FOLLOW } else { 0 },
        handle: old_dir,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(new_dir),
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "link", Some(&old_rel)));
    }
    Ok(JsValue::UNDEFINED)
}

/// Directory-handle-relative `OP_FS_SYMLINK` confined beneath `dir_cap`.
pub(super) fn b_fs_symlink_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let target = arg_str(rt, args, 0)?;
    let dir_cap = arg_u32(rt, args, 1, 0)?;
    let link_rel = arg_str(rt, args, 2)?;
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(target.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(target.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(link_rel.as_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(link_rel.len() as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_SYMLINK,
        handle: dir_cap,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(cqe),
            "symlink",
            Some(&link_rel),
        ));
    }
    Ok(JsValue::UNDEFINED)
}

/// Directory-handle-relative `OP_FS_READLINK` confined beneath `dir_cap`.
pub(super) fn b_fs_readlink_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let rel = arg_str(rt, args, 1)?;
    let max_cap = (arg_u32(rt, args, 2, 4096)? as usize).clamp(1, 4096);
    let mut out = vec![0u8; max_cap];
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&(rel.as_ptr() as u32).to_le_bytes());
    desc[4..8].copy_from_slice(&(rel.len() as u32).to_le_bytes());
    desc[8..12].copy_from_slice(&(out.as_mut_ptr() as u32).to_le_bytes());
    desc[12..16].copy_from_slice(&(max_cap as u32).to_le_bytes());
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_READLINK,
        handle: dir_cap,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        return Err(throw_sys_error(rt, cqe_err(cqe), "readlink", Some(&rel)));
    }
    out.truncate((cqe.status as usize).min(max_cap));
    alloc_buffer(rt, out)
}

/// Directory-handle-relative `OP_FS_MKDIR` confined beneath `dir_cap`.
pub(super) fn b_fs_mkdir_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let rel = arg_str(rt, args, 1)?;
    let mode = u64::from(arg_u32(rt, args, 2, 0o777)?);
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_MKDIR,
        handle: dir_cap,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "mkdir", Some(&rel)));
    }
    Ok(JsValue::UNDEFINED)
}

/// Directory-handle-relative `OP_FS_UNLINK` confined beneath `dir_cap`.
pub(super) fn b_fs_unlink_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let dir_cap = arg_u32(rt, args, 0, 0)?;
    let rel = arg_str(rt, args, 1)?;
    let is_dir = arg_bool(rt, args, 2);
    let syscall = if is_dir { "rmdir" } else { "unlink" };
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_FS_UNLINK,
        flags: if is_dir { FS_UNLINK_DIR } else { 0 },
        handle: dir_cap,
        ptr: rel.as_ptr() as u32,
        len: rel.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), syscall, Some(&rel)));
    }
    Ok(JsValue::UNDEFINED)
}

/// Directory-handle-relative `OP_FS_RENAME` confined beneath `old_dir_cap`/`new_dir_cap`.
pub(super) fn b_fs_rename_at_sync(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let old_dir = arg_u32(rt, args, 0, 0)?;
    let old_rel = arg_str(rt, args, 1)?;
    let new_dir = arg_u32(rt, args, 2, 0)?;
    let new_rel = arg_str(rt, args, 3)?;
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
        return Err(throw_sys_error(rt, cqe_err(cqe), "rename", Some(&old_rel)));
    }
    Ok(JsValue::UNDEFINED)
}

pub(super) fn b_fs_read_async(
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
    let mut buf = crate::node::node_state_mut(&mut *rt)
        .map_or_else(|| vec![0u8; max_len], |n| n.take_read_buf(max_len));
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

#[inline]
fn pack_read_file_tag(fd: u32, total: usize, want_utf8: bool) -> u64 {
    u64::from(fd) | (((total as u64) & 0x7FFF_FFFF) << 32) | (u64::from(want_utf8) << 63)
}

#[inline]
fn unpack_read_file_tag(tag: u64) -> (u32, usize, bool) {
    let fd = (tag & 0xFFFF_FFFF) as u32;
    let total = ((tag >> 32) & 0x7FFF_FFFF) as usize;
    let want_utf8 = ((tag >> 63) & 1) != 0;
    (fd, total, want_utf8)
}

fn on_async_read_file_open(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    if cqe.status != RING_OK {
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
    let fd = cqe.aux;
    let want_utf8 = op.tag != 0;
    // Start with a 32 KiB pooled buffer: reads <= 32 KiB files in a single read
    // + EOF check while staying comfortably within MAX_DOMAIN_INFLIGHT_IO_BYTES
    // under 128+ concurrent `fs.promises.readFile` fan-outs.
    let mut buf = crate::node::node_state_mut(&mut *rt)
        .map_or_else(|| vec![0u8; 32 * 1024], |n| n.take_read_buf(32 * 1024));
    let ptr = buf.as_mut_ptr() as u32;
    let len = buf.len() as u32;
    let cb = op.js_cb;
    submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_FS_READ,
            handle: fd,
            ptr,
            len,
            arg: u64::MAX,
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
            tag: pack_read_file_tag(fd, 0, want_utf8),
            on_complete: on_async_read_file_chunk,
        },
    );
    Ok(())
}

fn on_async_read_file_chunk(
    rt: &mut Runtime,
    _ud: u64,
    cqe: GuestCqe,
    op: &mut PendingAsyncOp,
) -> JsResult<()> {
    let (fd, mut total, want_utf8) = unpack_read_file_tag(op.tag);
    if cqe.status < 0 {
        queue_fire_and_forget_sqe(
            rt,
            GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: fd,
                ..GuestSqe::default()
            },
        );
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
    let n = (cqe.status as usize).min(op.buf.len().saturating_sub(total));
    if n > 0 {
        total += n;
        let mut buf = std::mem::take(&mut op.buf);
        if total == buf.len() {
            let grow = buf.len().clamp(64 * 1024, MAX_IO_CHUNK_BYTES);
            buf.resize(total + grow, 0);
        }
        let rem = (buf.len() - total).min(MAX_IO_CHUNK_BYTES);
        let ptr = buf[total..].as_mut_ptr() as u32;
        let cb = op.js_cb;
        submit_async_op(
            rt,
            GuestSqe {
                opcode: OP_FS_READ,
                handle: fd,
                ptr,
                len: rem as u32,
                arg: u64::MAX,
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
                tag: pack_read_file_tag(fd, total, want_utf8),
                on_complete: on_async_read_file_chunk,
            },
        );
        return Ok(());
    }

    // EOF reached: queue fire-and-forget close and deliver Buffer or UTF-8 string.
    queue_fire_and_forget_sqe(
        rt,
        GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: fd,
            ..GuestSqe::default()
        },
    );
    let mut buf = std::mem::take(&mut op.buf);
    let result_val = if want_utf8 {
        if total == 0 {
            if let Some(node) = crate::node::node_state_mut(&mut *rt) {
                node.recycle_read_buf(buf);
            }
            rt.alloc_string(String::new())
        } else if total.saturating_mul(2) >= buf.capacity() {
            buf.truncate(total);
            let s = match String::from_utf8(buf) {
                Ok(valid) => valid,
                Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            };
            rt.alloc_string(s)
        } else {
            let s = String::from_utf8_lossy(&buf[..total]).into_owned();
            if let Some(node) = crate::node::node_state_mut(&mut *rt) {
                node.recycle_read_buf(buf);
            }
            rt.alloc_string(s)
        }
    } else if total == 0 {
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_read_buf(buf);
        }
        alloc_buffer(rt, Vec::new())?
    } else if total.saturating_mul(2) >= buf.capacity() {
        buf.truncate(total);
        alloc_buffer(rt, buf)?
    } else {
        let out = buf[..total].to_vec();
        if let Some(node) = crate::node::node_state_mut(&mut *rt) {
            node.recycle_read_buf(buf);
        }
        alloc_buffer(rt, out)?
    };
    invoke_js_cb(rt, op.js_cb, &[JsValue::from_i32(0), result_val])
}

/// Fully batched async `fs.promises.readFile`: queues `OP_FS_OPENAT` ->
/// `OP_FS_READ` (into a single pooled `Vec<u8>`) -> fire-and-forget
/// `OP_IO_CLOSE` with zero sync syscalls and zero per-chunk JS Promises.
pub(super) fn b_fs_read_file_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let want_utf8 = arg_bool(rt, args, 1);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "open")?;
    let path_box = rel.into_bytes().into_boxed_slice();
    let ptr = path_box.as_ptr() as u32;
    let len = path_box.len() as u32;
    let ud = submit_async_op(
        rt,
        GuestSqe {
            opcode: OP_FS_OPENAT,
            flags: FS_OPEN_READ,
            handle: dir_h,
            ptr,
            len,
            arg: 0o666,
            ..GuestSqe::default()
        },
        PendingAsyncOp {
            user_data: 0,
            refed: true,
            multishot: false,
            buf: Vec::new(),
            aux_buf: path_box,
            desc: Box::new([]),
            js_cb: cb,
            js_aux: JsValue::UNDEFINED,
            js_extra: JsValue::UNDEFINED,
            tag: u64::from(want_utf8),
            on_complete: on_async_read_file_open,
        },
    );
    Ok(JsValue::from_number(ud as f64))
}

pub(super) fn b_fs_write_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let fd = arg_u32(rt, args, 0, 0)?;
    let buf = extract_bytes(rt, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let pos_v = args.get(2).copied().unwrap_or(JsValue::NULL);
    let file_off = if pos_v.is_null() || pos_v.is_undefined() {
        u64::MAX
    } else {
        rt.to_number(pos_v)?.max(0.0) as u64
    };
    let cb = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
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

pub(super) fn b_fs_stat_async(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let raw = arg_str(rt, args, 0)?;
    let follow = !arg_bool(rt, args, 1);
    let cb = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let (dir_h, rel, _) = resolve_cap_for_js(rt, &raw, "stat")?;
    let mut out = vec![0u8; FS_STAT_RECORD_SIZE];
    let is_dot = rel == ".";
    let path_box = if is_dot {
        Box::new([])
    } else {
        rel.into_bytes().into_boxed_slice()
    };
    let mut desc = vec![0u8; 16].into_boxed_slice();
    if is_dot {
        desc[0..4].copy_from_slice(&0u32.to_le_bytes());
        desc[4..8].copy_from_slice(&0u32.to_le_bytes());
    } else {
        desc[0..4].copy_from_slice(&(path_box.as_ptr() as u32).to_le_bytes());
        desc[4..8].copy_from_slice(&(path_box.len() as u32).to_le_bytes());
    }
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
