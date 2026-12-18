//! Capability-based filesystem bindings (`OP_FS_*` sync + async).

use crate::host::{
    FS_FSYNC_DATA, FS_OPEN_APPEND, FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL, FS_OPEN_READ,
    FS_OPEN_TRUNC, FS_OPEN_WRITE, FS_STAT_NOFOLLOW, FS_STAT_RECORD_SIZE, FS_UNLINK_DIR, GuestSqe,
    MAX_IO_CHUNK_BYTES, OP_FS_FSYNC, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ, OP_FS_READDIR,
    OP_FS_RENAME, OP_FS_STAT, OP_FS_UNLINK, OP_FS_WRITE, OP_IO_CLOSE, RING_EIO, RING_EPERM,
    RING_OK, host_ring_submit_one,
};
use crate::node::{PendingAsyncOp, RingFd, StatRecord, submit_async_op};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::encoding::target_js_byte_len;
use super::{
    alloc_buffer, arg_bool, arg_str, arg_u32, cqe_err, extract_bytes, on_async_read_cb,
    on_async_stat_cb, on_async_status_cb, resolve_cap_for_js, set_prop, stat_to_js_object,
    throw_sys_error, write_into_js_bytes,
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
    let Some(cap) = target_js_byte_len(rt, target) else {
        rt.throw_type_error("Expected Uint8Array or Buffer");
        return Err(JsThrow);
    };
    if len == 0 || offset >= cap {
        return Ok(JsValue::from_i32(0));
    }
    let read_len = len.min(cap - offset);
    let mut tmp = vec![0u8; read_len];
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

pub(super) fn b_fs_write_sync(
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
    let res = match rt.node.as_ref() {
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
    let ascii_sref: Option<crate::value::GcRef>;
    let owned_buf: Vec<u8>;
    if let Some(sref) = data_val.as_string_ref()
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
    // Zero-copy fast path for pure-ASCII strings (no intermediate Vec/Uint8Array).
    let slice: &[u8] = if let Some(sref) = ascii_sref {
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
    let mut entries: Vec<(String, u8)> = Vec::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut cookie: u64 = 0;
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
            return Err(throw_sys_error(rt, cqe_err(cqe), "scandir", Some(&raw)));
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
    drop(fd);
    let mut rt = rt.shadow_scope();
    let mut vals = Vec::with_capacity(entries.len());
    for (name, d_type) in entries {
        let o_ref = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(o_ref);
        rt.root(o)?;
        let ns = rt.alloc_string(name);
        set_prop(&mut rt, o_ref, "name", ns);
        set_prop(&mut rt, o_ref, "type", JsValue::from_i32(i32::from(d_type)));
        vals.push(o);
    }
    Ok(rt.alloc_array(vals))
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

pub(super) fn b_fs_write_async(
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
    let mut out = vec![0u8; FS_STAT_RECORD_SIZE].into_boxed_slice();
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
