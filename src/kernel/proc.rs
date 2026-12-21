use super::abi::{cap_err_to_status, os_errno_to_cqe};
use super::io_ctx::{DomainRingState, IoOpResources, read_guest_bytes_checked, submit_worker_io};
use super::ring::validate_guest_range;
use super::{
    GuestCqe, GuestSqe, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, PROC_INFO_STDIO,
    PROC_SPAWN_INHERIT_ENV, PROC_SPAWN_PIPE_STDERR, PROC_SPAWN_PIPE_STDIN, PROC_SPAWN_PIPE_STDOUT,
    RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_EPERM, RING_OK,
};
use crate::io::{
    kill_and_reap_pidfd, pidfd_send_signal, reap_pidfd_nonblocking, spawn_child_with_pidfd,
};
use crate::ipc::{CapError, CapHandle, CapTable, Rights, lock_unpoisoned};
use crate::runtime::{FUEL_BYTES_PER_UNIT, HostCaller};
use crate::trap::Trap;
use std::ffi::CString;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub(super) fn handle_guest_proc_info(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let table = lock_unpoisoned(caps);
    match sqe.flags {
        PROC_INFO_ARGV => {
            let Some(argv) = table.argv() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let mut buf = Vec::new();
            for a in argv {
                buf.extend_from_slice(a.as_bytes());
                buf.push(0);
            }
            let count = argv.len() as u32;
            drop(table);
            caller.consume_fuel(buf.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if buf.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: buf.len() as u32,
                });
            }
            if !buf.is_empty() && caller.write_bytes(sqe.ptr, &buf).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: buf.len() as i32,
                aux: count,
            })
        }
        PROC_INFO_ENV => {
            let Some(env) = table.env() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let mut buf = Vec::new();
            for (k, v) in env {
                buf.extend_from_slice(k.as_bytes());
                buf.push(b'=');
                buf.extend_from_slice(v.as_bytes());
                buf.push(0);
            }
            let count = env.len() as u32;
            drop(table);
            caller.consume_fuel(buf.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if buf.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: buf.len() as u32,
                });
            }
            if !buf.is_empty() && caller.write_bytes(sqe.ptr, &buf).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: buf.len() as i32,
                aux: count,
            })
        }
        PROC_INFO_CWD => {
            let Some(cwd) = table.cwd() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EPERM,
                    aux: 0,
                });
            };
            let bytes = cwd.as_bytes().to_vec();
            drop(table);
            caller.consume_fuel(bytes.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
            if bytes.len() > sqe.len as usize {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: bytes.len() as u32,
                });
            }
            if !bytes.is_empty() && caller.write_bytes(sqe.ptr, &bytes).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: bytes.len() as i32,
                aux: bytes.len() as u32,
            })
        }
        PROC_INFO_STDIO => {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(
                &table
                    .stdin_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            out[4..8].copy_from_slice(
                &table
                    .stdout_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            out[8..12].copy_from_slice(
                &table
                    .stderr_handle()
                    .map_or(0u32, CapHandle::raw)
                    .to_le_bytes(),
            );
            drop(table);
            if sqe.len < 12 {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EBUFFER_TOO_SMALL,
                    aux: 12,
                });
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EFAULT,
                    aux: 0,
                });
            }
            Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_OK,
                aux: 12,
            })
        }
        _ => Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        }),
    }
}

pub(super) fn parse_nul_cstrings(bytes: &[u8], max_items: usize) -> Result<Vec<CString>, ()> {
    let mut items = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let end = bytes[start..]
            .iter()
            .position(|&b| b == 0)
            .map_or(bytes.len(), |p| start + p);
        let slice = &bytes[start..end];
        if items.len() >= max_items {
            return Err(());
        }
        items.push(CString::new(slice).map_err(|_| ())?);
        start = end + 1;
    }
    Ok(items)
}

pub(super) fn handle_guest_proc_spawn(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if sqe.len != 40 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let Some(desc) = read_guest_bytes_checked(caller, sqe.ptr, 40) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let prog_ptr = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let prog_len = u32::from_le_bytes(desc[4..8].try_into().unwrap()) as usize;
    let argv_ptr = u32::from_le_bytes(desc[8..12].try_into().unwrap());
    let argv_len = u32::from_le_bytes(desc[12..16].try_into().unwrap()) as usize;
    let env_ptr = u32::from_le_bytes(desc[16..20].try_into().unwrap());
    let env_len = u32::from_le_bytes(desc[20..24].try_into().unwrap()) as usize;
    let _cwd_ptr = u32::from_le_bytes(desc[24..28].try_into().unwrap());
    let cwd_len = u32::from_le_bytes(desc[28..32].try_into().unwrap()) as usize;
    let out_ptr = u32::from_le_bytes(desc[32..36].try_into().unwrap());
    let out_len = u32::from_le_bytes(desc[36..40].try_into().unwrap()) as usize;

    if prog_len == 0 || prog_len > 4096 || argv_len > 65_536 || env_len > 65_536 || cwd_len != 0 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    if out_len < 20 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: 20,
        });
    }
    if !validate_guest_range(caller, out_ptr, 20) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let total_copy = prog_len.saturating_add(argv_len).saturating_add(env_len);
    caller.consume_fuel(total_copy.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64)?;
    let Some(prog_bytes) = read_guest_bytes_checked(caller, prog_ptr, prog_len) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    };
    let Ok(prog_str) = std::str::from_utf8(&prog_bytes) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };
    let Ok(prog_cstr) = CString::new(prog_bytes.as_slice()) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    };

    let pipe_stdin = (sqe.flags & PROC_SPAWN_PIPE_STDIN) != 0;
    let pipe_stdout = (sqe.flags & PROC_SPAWN_PIPE_STDOUT) != 0;
    let pipe_stderr = (sqe.flags & PROC_SPAWN_PIPE_STDERR) != 0;
    let inherit_env = (sqe.flags & PROC_SPAWN_INHERIT_ENV) != 0;
    let needed_fds =
        1 + usize::from(pipe_stdin) + usize::from(pipe_stdout) + usize::from(pipe_stderr);

    let (cwd_fd, domain_env) = {
        let table = lock_unpoisoned(caps);
        if !table
            .proc_policy()
            .allows_program(std::path::Path::new(prog_str))
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EPERM,
                aux: 0,
            });
        }
        if table.active_child_count() >= table.proc_policy().max_children
            || table.open_fd_count().saturating_add(needed_fds) > table.max_open_fds()
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let cwd_fd = if sqe.handle != 0 {
            match table.get_dir_fd(CapHandle::from_raw(sqe.handle), Rights::FS_OPEN) {
                Ok((fd, _, _)) => Some(fd),
                Err(e) => return Ok(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
            }
        } else {
            None
        };
        let dom_env = if env_len == 0 && inherit_env {
            table.env().map(|s| s.to_vec())
        } else {
            None
        };
        (cwd_fd, dom_env)
    };

    let args = if argv_len > 0 {
        let Some(argv_bytes) = read_guest_bytes_checked(caller, argv_ptr, argv_len) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        };
        match parse_nul_cstrings(&argv_bytes, 256) {
            Ok(v) => v,
            Err(()) => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        }
    } else {
        Vec::new()
    };

    let env = if env_len > 0 {
        let Some(env_bytes) = read_guest_bytes_checked(caller, env_ptr, env_len) else {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        };
        let parsed = match parse_nul_cstrings(&env_bytes, 256) {
            Ok(v) => v,
            Err(()) => {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
        };
        // Enforce `ProcPolicy::allows_env_key` on every guest-supplied `KEY=VAL` entry
        // so dynamic-loader and command-hook variables (`LD_PRELOAD`, `BASH_ENV`, `PATH`,
        // `GIT_SSH_COMMAND`, etc.) cannot defeat `allowed_programs`.
        let table = lock_unpoisoned(caps);
        for entry in &parsed {
            let Ok(s) = entry.to_str() else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            };
            let Some((key, val)) = s.split_once('=') else {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            };
            if key.is_empty() {
                return Ok(GuestCqe {
                    user_data: sqe.user_data,
                    status: RING_EINVAL,
                    aux: 0,
                });
            }
            if !table.proc_policy().allows_env_key(key) {
                let inherited_exact = table
                    .env()
                    .is_some_and(|env_list| env_list.iter().any(|(k, v)| k == key && v == val));
                if !inherited_exact {
                    return Ok(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EPERM,
                        aux: 0,
                    });
                }
            }
        }
        parsed
    } else if let Some(pairs) = domain_env {
        let mut out = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            if let Ok(cs) = CString::new(format!("{k}={v}")) {
                out.push(cs);
            }
        }
        out
    } else {
        Vec::new()
    };

    let spawned = match spawn_child_with_pidfd(
        &prog_cstr,
        &args,
        &env,
        cwd_fd.as_ref().map(|f| f.as_raw_fd()),
        pipe_stdin,
        pipe_stdout,
        pipe_stderr,
    ) {
        Ok(s) => s,
        Err(errno) => return Ok(os_errno_to_cqe(sqe.user_data, errno)),
    };

    /// RAII rollback guard revoking newly inserted child process and pipe
    /// capability handles in reverse order unless explicitly committed.
    struct CapRollbackGuard<'a> {
        caps: &'a Mutex<CapTable>,
        handles: [Option<CapHandle>; 4],
        len: usize,
    }
    impl<'a> CapRollbackGuard<'a> {
        fn new(caps: &'a Mutex<CapTable>) -> Self {
            Self {
                caps,
                handles: [None; 4],
                len: 0,
            }
        }
        fn push(&mut self, h: CapHandle) {
            self.handles[self.len] = Some(h);
            self.len += 1;
        }
        fn commit(mut self) {
            self.len = 0;
        }
    }
    impl Drop for CapRollbackGuard<'_> {
        fn drop(&mut self) {
            if self.len == 0 {
                return;
            }
            let mut table = lock_unpoisoned(self.caps);
            for h in self.handles[..self.len].iter().rev().flatten() {
                let _ = table.revoke(*h);
            }
        }
    }

    let mut rollback = CapRollbackGuard::new(caps);
    let (proc_h, stdin_h, stdout_h, stderr_h) = {
        let mut table = lock_unpoisoned(caps);
        let proc_h =
            match table.insert_process_fd_or_return(spawned.pidfd, spawned.pid, Rights::PROC_ALL) {
                Ok(h) => h,
                Err((e, pidfd)) => {
                    drop(table);
                    // `pidfd` stays live through `kill_and_reap_pidfd` so the fd
                    // cannot be closed and reused before the child is terminated.
                    kill_and_reap_pidfd(pidfd.as_raw_fd());
                    return Ok(GuestCqe::err(sqe.user_data, cap_err_to_status(e)));
                }
            };
        rollback.push(proc_h);
        let mut insert_pipe = |opt_fd: Option<OwnedFd>, rights: Rights| -> Result<u32, CapError> {
            match opt_fd {
                Some(fd) => {
                    let h = table.insert_pipe_fd(fd, rights)?;
                    rollback.push(h);
                    Ok(h.raw())
                }
                None => Ok(0),
            }
        };
        let pipes_res = (|| -> Result<(u32, u32, u32), CapError> {
            let i = insert_pipe(spawned.stdin_pipe, Rights::FS_WRITE)?;
            let o = insert_pipe(spawned.stdout_pipe, Rights::FS_READ)?;
            let e = insert_pipe(spawned.stderr_pipe, Rights::FS_READ)?;
            Ok((i, o, e))
        })();
        drop(table);
        match pipes_res {
            Ok((i, o, e)) => (proc_h, i, o, e),
            Err(e) => return Ok(GuestCqe::err(sqe.user_data, cap_err_to_status(e))),
        }
    };

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&proc_h.raw().to_le_bytes());
    out[4..8].copy_from_slice(&(spawned.pid as u32).to_le_bytes());
    out[8..12].copy_from_slice(&stdin_h.to_le_bytes());
    out[12..16].copy_from_slice(&stdout_h.to_le_bytes());
    out[16..20].copy_from_slice(&stderr_h.to_le_bytes());
    if caller.write_bytes(out_ptr, &out).is_err() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    rollback.commit();
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: proc_h.raw(),
    })
}

pub(super) fn handle_guest_proc_wait(
    caps: &Arc<Mutex<CapTable>>,
    ring_state: &Arc<Mutex<DomainRingState>>,
    sqe: &GuestSqe,
) -> Option<GuestCqe> {
    let handle = CapHandle::from_raw(sqe.handle);
    let (pidfd, _pid, reaped) = match lock_unpoisoned(caps).get_process(handle, Rights::PROC_WAIT) {
        Ok(v) => v,
        Err(e) => {
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            });
        }
    };
    // Fast path: already exited.
    match reap_pidfd_nonblocking(pidfd.as_raw_fd()) {
        Ok(Some(wait_status)) => {
            reaped.store(true, Ordering::SeqCst);
            return Some(GuestCqe {
                user_data: sqe.user_data,
                status: RING_OK,
                aux: wait_status as u32,
            });
        }
        Err(errno) => return Some(os_errno_to_cqe(sqe.user_data, errno)),
        Ok(None) => {}
    }
    let raw_pidfd = pidfd.as_raw_fd();
    submit_worker_io(
        ring_state,
        caps,
        sqe.user_data,
        Some(handle),
        None,
        IoOpResources::ProcWait { pidfd, reaped },
        |ring, _, io_id| ring.push_poll_add(raw_pidfd, libc::POLLIN as u32, io_id),
    )
    .err()
}

pub(super) fn handle_guest_proc_kill(caps: &Arc<Mutex<CapTable>>, sqe: &GuestSqe) -> GuestCqe {
    let sig = sqe.arg;
    if sig == 0 || sig > 64 {
        return GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        };
    }
    let (pidfd, _pid, _reaped) = match lock_unpoisoned(caps)
        .get_process(CapHandle::from_raw(sqe.handle), Rights::PROC_KILL)
    {
        Ok(v) => v,
        Err(e) => {
            return GuestCqe {
                user_data: sqe.user_data,
                status: cap_err_to_status(e),
                aux: 0,
            };
        }
    };
    match pidfd_send_signal(pidfd.as_raw_fd(), sig as i32) {
        Ok(()) => GuestCqe {
            user_data: sqe.user_data,
            status: RING_OK,
            aux: 0,
        },
        Err(errno) => os_errno_to_cqe(sqe.user_data, errno),
    }
}
