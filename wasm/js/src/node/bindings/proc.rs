//! Subprocess spawn, wait, kill, and synchronous stdio multiplexing bindings (`OP_PROC_*`).

use crate::gc::ObjectKind;
use crate::host::{
    FS_OPEN_DIRECTORY, FS_OPEN_READ, GuestCqe, GuestSqe, MAX_IO_CHUNK_BYTES, OP_FS_OPENAT,
    OP_FS_READ, OP_FS_WRITE, OP_IO_CLOSE, OP_PROC_KILL, OP_PROC_SPAWN, OP_PROC_WAIT,
    PROC_SPAWN_INHERIT_ENV, PROC_SPAWN_INHERIT_STDERR, PROC_SPAWN_INHERIT_STDIN,
    PROC_SPAWN_INHERIT_STDOUT, PROC_SPAWN_IPC_CHANNEL, PROC_SPAWN_PIPE_STDERR,
    PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT, RING_OK, host_next_sync_ud, host_ring_enter,
    host_ring_submit_one, host_stash_cqes,
};
use crate::node::{PendingAsyncOp, RingFd, submit_async_op};
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    alloc_uint8_array, arg_bool, arg_str, arg_u32, cqe_err, extract_bytes, on_async_status_cb,
    resolve_cap_for_js, set_prop, throw_sys_error,
};

// ---------------------------------------------------------------------------
// Subprocess Bindings (`OP_PROC_*`)
// ---------------------------------------------------------------------------

fn encode_nul_string_array(rt: &mut Runtime, val: JsValue) -> JsResult<Vec<u8>> {
    let mut out = Vec::new();
    let Some(r) = val.as_object_ref() else {
        return Ok(out);
    };
    let elems: Vec<JsValue> = match &rt.heap.get_object(r).kind {
        ObjectKind::Array(v) => v.to_vec(),
        _ => return Ok(out),
    };
    for e in elems {
        let s = rt.to_string_rust(e)?;
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }
    Ok(out)
}

pub(super) fn b_proc_spawn(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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
        crate::node::node_state(rt).map(|n| n.cwd().to_owned())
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
        && crate::node::node_state(rt)
            .is_none_or(|n| !n.boot().dirs.iter().any(|(h, _)| *h == cwd_handle));

    let parse_stdio = |rt: &mut Runtime, idx: usize| -> JsResult<u8> {
        let Some(&v) = args.get(idx) else {
            return Ok(0);
        };
        if v.is_undefined() || v.is_null() {
            return Ok(0);
        }
        if v.is_bool() {
            return Ok(u8::from(rt.to_boolean(v)));
        }
        Ok(rt.to_number(v)?.clamp(0.0, 2.0) as u8)
    };
    let stdio_in = parse_stdio(rt, 4)?;
    let stdio_out = parse_stdio(rt, 5)?;
    let stdio_err = parse_stdio(rt, 6)?;
    let ipc_channel = arg_bool(rt, args, 7);
    let mut flags: u16 = 0;
    if stdio_in == 1 {
        flags |= PROC_SPAWN_PIPE_STDIN;
    } else if stdio_in == 2 {
        flags |= PROC_SPAWN_INHERIT_STDIN;
    }
    if stdio_out == 1 {
        flags |= PROC_SPAWN_PIPE_STDOUT;
    } else if stdio_out == 2 {
        flags |= PROC_SPAWN_INHERIT_STDOUT;
    }
    if stdio_err == 1 {
        flags |= PROC_SPAWN_PIPE_STDERR;
    } else if stdio_err == 2 {
        flags |= PROC_SPAWN_INHERIT_STDERR;
    }
    if inherit_env {
        flags |= PROC_SPAWN_INHERIT_ENV;
    }
    if ipc_channel {
        flags |= PROC_SPAWN_IPC_CHANNEL;
    }

    let out_size: u32 = if ipc_channel { 24 } else { 20 };
    let mut out = [0u8; 24];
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
    desc[36..40].copy_from_slice(&out_size.to_le_bytes());

    let _cwd_guard = opened_cwd.then(|| RingFd::new(cwd_handle));
    let cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_SPAWN,
        flags,
        handle: cwd_handle,
        ptr: desc.as_ptr() as u32,
        len: 40,
        ..GuestSqe::default()
    });
    drop(_cwd_guard);
    if cqe.status != RING_OK {
        return Err(throw_sys_error(rt, cqe_err(cqe), "spawn", Some(&prog)));
    }
    let proc_h = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let pid = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let stdin_fd = u32::from_le_bytes(out[8..12].try_into().unwrap());
    let stdout_fd = u32::from_le_bytes(out[12..16].try_into().unwrap());
    let stderr_fd = u32::from_le_bytes(out[16..20].try_into().unwrap());
    let ipc_fd = if ipc_channel {
        u32::from_le_bytes(out[20..24].try_into().unwrap())
    } else {
        0
    };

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
    set_prop(rt, r, "ipcFd", JsValue::from_number(f64::from(ipc_fd)));
    Ok(obj)
}

pub(super) fn b_proc_wait_async(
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
            buf: Vec::new(),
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

pub(super) fn b_proc_wait_sync(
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

pub(super) fn b_proc_kill(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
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
pub(super) fn b_proc_run_sync(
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
        _ => crate::node::node_state(rt).map(|n| n.cwd().to_owned()),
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
        && crate::node::node_state(rt)
            .is_none_or(|n| !n.boot().dirs.iter().any(|(h, _)| *h == cwd_handle));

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

    let _cwd_guard = opened_cwd.then(|| RingFd::new(cwd_handle));
    let spawn_cqe = host_ring_submit_one(GuestSqe {
        opcode: OP_PROC_SPAWN,
        flags,
        handle: cwd_handle,
        ptr: desc.as_ptr() as u32,
        len: 40,
        ..GuestSqe::default()
    });
    drop(_cwd_guard);
    if spawn_cqe.status != RING_OK {
        return Err(throw_sys_error(
            rt,
            cqe_err(spawn_cqe),
            "spawn",
            Some(&prog),
        ));
    }
    let proc_guard = RingFd::new(u32::from_le_bytes(out[0..4].try_into().unwrap()));
    let proc_h = proc_guard.raw();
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
        if rc <= 0 {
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
                            ptr: input_bytes[in_off..].as_ptr() as u32,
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
        drop(RingFd::new(fd));
    }
    drop(proc_guard);

    let mut rt = rt.shadow_scope();
    let r = rt.alloc_ordinary_ref();
    let obj = JsValue::from_object(r);
    rt.root(obj)?;
    set_prop(&mut rt, r, "pid", JsValue::from_number(f64::from(pid)));
    set_prop(
        &mut rt,
        r,
        "status",
        JsValue::from_number(f64::from(wait_status)),
    );
    let out_arr = alloc_uint8_array(&mut rt, stdout_acc)?;
    rt.root(out_arr)?;
    set_prop(&mut rt, r, "stdout", out_arr);
    let err_arr = alloc_uint8_array(&mut rt, stderr_acc)?;
    set_prop(&mut rt, r, "stderr", err_arr);
    Ok(obj)
}
