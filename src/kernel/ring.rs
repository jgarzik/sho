use super::*;

// ---------------------------------------------------------------------------
// Sole persistent guest kernel ABI: `sho.ring_enter`
// ---------------------------------------------------------------------------

pub(super) fn validate_guest_range(caller: &HostCaller<'_>, ptr: u32, len: usize) -> bool {
    let Some(mem) = caller.memory(0) else {
        return false;
    };
    let Some(end) = (ptr as usize).checked_add(len) else {
        return false;
    };
    end <= mem.len()
}

pub(super) fn handle_guest_log(
    caller: &mut HostCaller<'_>,
    caps: &Arc<Mutex<CapTable>>,
    logs: &Arc<Mutex<LogBuffer>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_log() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let byte_len = sqe.len as usize;
    {
        let buf = lock_unpoisoned(logs);
        if buf.entry_count >= buf.max_entries
            || byte_len > buf.max_message_bytes
            || buf
                .total_bytes
                .checked_add(byte_len)
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    }
    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    let owned = match caller.read_str(sqe.ptr, sqe.len) {
        Ok(msg) => msg.to_owned(),
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EFAULT,
                aux: 0,
            });
        }
    };
    let maybe_sink = {
        let mut buf = lock_unpoisoned(logs);
        if buf.entry_count >= buf.max_entries
            || buf
                .total_bytes
                .checked_add(owned.len())
                .is_none_or(|t| t > buf.max_total_bytes)
        {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        buf.entry_count += 1;
        buf.total_bytes += owned.len();
        if let Some(sink) = &buf.sink {
            Some((Arc::clone(sink), owned))
        } else {
            buf.entries.push(owned);
            None
        }
    };
    if let Some((sink, msg)) = maybe_sink {
        sink(&msg);
    }
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: 0,
    })
}

pub(super) fn finish_guest_recv_copy(
    caller: &mut HostCaller<'_>,
    user_data: u64,
    ptr: u32,
    msg: Vec<u8>,
) -> Result<GuestCqe, Trap> {
    let fuel_units = msg.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
    caller.consume_fuel(fuel_units)?;
    if caller.write_bytes(ptr, &msg).is_err() {
        return Ok(GuestCqe {
            user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }
    Ok(GuestCqe {
        user_data,
        status: msg.len() as i32,
        aux: msg.len() as u32,
    })
}

/// Registers the sole default-deny `"sho"` kernel capability ABI import:
/// `sho.ring_enter(sq_ptr, sq_len, cq_ptr, cq_cap, min_complete) -> i32`.
pub(super) fn register_kernel_abi(
    imports: &mut Imports,
    caps: Arc<Mutex<CapTable>>,
    logs: Arc<Mutex<LogBuffer>>,
    ring_state: Arc<Mutex<DomainRingState>>,
    dynamic_code: Arc<Mutex<DomainDynamicCodeState>>,
) {
    imports.add_func(
        "sho",
        "ring_enter",
        vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        vec![ValType::I32],
        move |caller, args, rets| {
            let sq_ptr = args[0].as_i32().unwrap() as u32;
            let sq_len_i = args[1].as_i32().unwrap();
            let cq_ptr = args[2].as_i32().unwrap() as u32;
            let cq_cap_i = args[3].as_i32().unwrap();
            let min_complete_i = args[4].as_i32().unwrap();

            if sq_len_i < 0
                || cq_cap_i < 0
                || min_complete_i < 0
                || min_complete_i > cq_cap_i
                || (sq_len_i as usize) > MAX_BATCH_SQES
            {
                rets[0] = Val::I32(RING_EINVAL);
                return Ok(());
            }
            let sq_len = sq_len_i as usize;
            let cq_cap = cq_cap_i as usize;
            let min_complete = min_complete_i as usize;

            let sq_bytes_len = match sq_len.checked_mul(std::mem::size_of::<GuestSqe>()) {
                Some(n) => n,
                None => {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            };
            let cq_bytes_len = match cq_cap.checked_mul(std::mem::size_of::<GuestCqe>()) {
                Some(n) => n,
                None => {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            };
            if (sq_len > 0 && !validate_guest_range(caller, sq_ptr, sq_bytes_len))
                || (cq_cap > 0 && !validate_guest_range(caller, cq_ptr, cq_bytes_len))
            {
                rets[0] = Val::I32(RING_EFAULT);
                return Ok(());
            }

            // Cap unreaped CQEs before accepting new submissions so a guest calling
            // `ring_enter(..., cq_cap=0, min_complete=0)` in a loop cannot OOM the host.
            if sq_len > 0 {
                let rs = lock_unpoisoned(&ring_state);
                if rs.ready_cqes.len().saturating_add(sq_len.saturating_mul(2))
                    > MAX_READY_GUEST_CQES
                {
                    rets[0] = Val::I32(RING_ELIMIT);
                    return Ok(());
                }
            }

            // Charge base fuel proportional to batch size and abort immediately on trap.
            if caller.consume_fuel(sq_len.max(1) as u64).is_err() {
                rets[0] = Val::I32(RING_ECLOSED);
                return Ok(());
            }

            // Copy all submitted SQEs from guest linear memory upfront without
            // heap allocation for the common `<= 32` batch size.
            let mut stack_batch = [GuestSqe::default(); 32];
            let mut heap_batch: Vec<GuestSqe> = Vec::new();
            if sq_len > 0 {
                let mut raw_buf_stack = [0u8; 32 * std::mem::size_of::<GuestSqe>()];
                if sq_len <= stack_batch.len() {
                    if caller
                        .read_bytes_into(sq_ptr, &mut raw_buf_stack[..sq_bytes_len])
                        .is_err()
                    {
                        rets[0] = Val::I32(RING_EFAULT);
                        return Ok(());
                    }
                    for (dst, chunk) in stack_batch[..sq_len].iter_mut().zip(
                        raw_buf_stack[..sq_bytes_len]
                            .as_chunks::<{ std::mem::size_of::<GuestSqe>() }>()
                            .0,
                    ) {
                        *dst = GuestSqe::from_le_bytes(chunk);
                    }
                } else {
                    let Ok(bytes) = caller.read_bytes(sq_ptr, sq_bytes_len) else {
                        rets[0] = Val::I32(RING_EFAULT);
                        return Ok(());
                    };
                    heap_batch.reserve(sq_len);
                    for chunk in bytes.as_chunks::<{ std::mem::size_of::<GuestSqe>() }>().0 {
                        heap_batch.push(GuestSqe::from_le_bytes(chunk));
                    }
                }
            }
            let batch_slice: &[GuestSqe] = if sq_len <= stack_batch.len() {
                &stack_batch[..sq_len]
            } else {
                &heap_batch
            };

            // 1. Process newly submitted SQEs immediately (arming unfinished ones persistently).
            let sync_direct = sq_len == 1 && min_complete >= 1;
            let mut submitted_uring_ops = false;
            for &sqe in batch_slice {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }
                let flags_ok = sqe.flags == 0
                    || (sqe.opcode == OP_MODULE_COMPILE
                        && (sqe.flags & !MODULE_COMPILE_OPTIMIZE) == 0)
                    || (sqe.opcode == OP_MODULE_INSTANTIATE
                        && sqe.flags == MODULE_INSTANTIATE_NO_ENV)
                    || (sqe.opcode == OP_WASM_CTL
                        && (WASM_CTL_MEM_NEW..=WASM_CTL_LOAD_PRECOMPILED).contains(&sqe.flags))
                    || (sqe.opcode == OP_FS_OPENAT && (sqe.flags & !FS_OPEN_ALL_FLAGS) == 0)
                    || (sqe.opcode == OP_FS_STAT && (sqe.flags & !FS_STAT_NOFOLLOW) == 0)
                    || (sqe.opcode == OP_FS_UNLINK && (sqe.flags & !FS_UNLINK_DIR) == 0)
                    || (sqe.opcode == OP_FS_FSYNC && (sqe.flags & !FS_FSYNC_DATA) == 0)
                    || sqe.opcode == OP_NET_SOCKET
                    || (sqe.opcode == OP_NET_ACCEPT && (sqe.flags & !NET_ACCEPT_MULTISHOT) == 0)
                    || ((sqe.opcode == OP_NET_SEND || sqe.opcode == OP_NET_RECV)
                        && (sqe.flags & !NET_MSG_ADDR) == 0)
                    || (sqe.opcode == OP_NET_SHUTDOWN && sqe.flags <= NET_SHUT_RDWR)
                    || (sqe.opcode == OP_NET_SOCKOPT
                        && (NET_SOCKOPT_SET..=NET_SOCKOPT_PEER_ADDR).contains(&sqe.flags))
                    || (sqe.opcode == OP_DNS_RESOLVE && sqe.flags <= NET_AF_INET6)
                    || (sqe.opcode == OP_PROC_INFO
                        && (PROC_INFO_ARGV..=PROC_INFO_STDIO).contains(&sqe.flags))
                    || (sqe.opcode == OP_PROC_SPAWN && (sqe.flags & !PROC_SPAWN_ALL_FLAGS) == 0);
                if !flags_ok {
                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                        user_data: sqe.user_data,
                        status: RING_EINVAL,
                        aux: 0,
                    });
                    continue;
                }
                match sqe.opcode {
                    OP_LOG => {
                        let Ok(cqe) = handle_guest_log(caller, &caps, &logs, &sqe) else {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_IPC_SEND => {
                        let handle = CapHandle::from_raw(sqe.handle);
                        let byte_len = sqe.len as usize;
                        // Admission check BEFORE copying guest memory.
                        let ch = {
                            let table = lock_unpoisoned(&caps);
                            match table.get(handle, Rights::SEND) {
                                Ok(ep) if !ep.is_closed() => {
                                    let ChannelTransport::InProcess(ch) = ep.transport();
                                    Arc::clone(ch)
                                }
                                Ok(_) => {
                                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ECLOSED,
                                        aux: 0,
                                    });
                                    continue;
                                }
                                Err(_) => {
                                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        if byte_len > ch.max_bytes()
                            || !validate_guest_range(caller, sqe.ptr, byte_len)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            });
                            continue;
                        }
                        let fuel_units = byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                        if caller.consume_fuel(fuel_units).is_err() {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                        let payload = {
                            let Some(mem) = caller.memory(0) else {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                                continue;
                            };
                            let start = sqe.ptr as usize;
                            match mem.get(start..start + byte_len) {
                                Some(slice) => slice.to_vec(),
                                None => {
                                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        match ch.try_send(payload, None) {
                            Ok(()) => {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 0,
                                });
                            }
                            Err((ChannelError::Full, payload)) => {
                                let mut rs = lock_unpoisoned(&ring_state);
                                if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ELIMIT,
                                        aux: 0,
                                    });
                                } else {
                                    rs.pending.push(PendingGuestSqe::IpcSend {
                                        user_data: sqe.user_data,
                                        handle,
                                        channel: ch,
                                        payload,
                                    });
                                }
                            }
                            Err((ChannelError::Closed, _)) => {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ECLOSED,
                                    aux: 0,
                                });
                            }
                            Err(_) => {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                            }
                        }
                    }
                    OP_IPC_RECV => {
                        let handle = CapHandle::from_raw(sqe.handle);
                        let ch = {
                            let table = lock_unpoisoned(&caps);
                            match table.get(handle, Rights::RECV) {
                                Ok(ep) if !ep.is_closed() => {
                                    let ChannelTransport::InProcess(ch) = ep.transport();
                                    Arc::clone(ch)
                                }
                                Ok(_) => {
                                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ECLOSED,
                                        aux: 0,
                                    });
                                    continue;
                                }
                                Err(_) => {
                                    lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    continue;
                                }
                            }
                        };
                        if sqe.len > i32::MAX as u32
                            || !validate_guest_range(caller, sqe.ptr, sqe.len as usize)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            });
                            continue;
                        }
                        match ch.try_recv_bounded(sqe.len as usize, None) {
                            Ok(msg) => {
                                let Ok(cqe) =
                                    finish_guest_recv_copy(caller, sqe.user_data, sqe.ptr, msg)
                                else {
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                };
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                            }
                            Err(ChannelError::BufferTooSmall(needed)) => {
                                let cqe = if needed > i32::MAX as usize {
                                    GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_EBUFFER_TOO_SMALL,
                                        aux: needed as u32,
                                    }
                                };
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                            }
                            Err(ChannelError::Empty) => {
                                let mut rs = lock_unpoisoned(&ring_state);
                                if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data: sqe.user_data,
                                        status: RING_ELIMIT,
                                        aux: 0,
                                    });
                                } else {
                                    rs.pending.push(PendingGuestSqe::IpcRecv {
                                        user_data: sqe.user_data,
                                        handle,
                                        channel: ch,
                                        ptr: sqe.ptr,
                                        cap: sqe.len,
                                    });
                                }
                            }
                            Err(ChannelError::Closed) => {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ECLOSED,
                                    aux: 0,
                                });
                            }
                            Err(_) => {
                                lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                });
                            }
                        }
                    }
                    OP_TIMEOUT => {
                        if sqe.arg == 0 {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_OK,
                                aux: 0,
                            });
                        } else {
                            let mut rs = lock_unpoisoned(&ring_state);
                            if rs.pending.len() >= MAX_PENDING_GUEST_SQES {
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ELIMIT,
                                    aux: 0,
                                });
                            } else {
                                rs.pending.push(PendingGuestSqe::Timeout {
                                    user_data: sqe.user_data,
                                    deadline: Instant::now() + Duration::from_nanos(sqe.arg),
                                    armed_in_kernel: false,
                                });
                            }
                        }
                    }
                    OP_CANCEL => {
                        let target = sqe.arg;
                        let dom_id = current_domain_id();
                        let mut cancel_io: Option<(usize, u64)> = None;
                        {
                            let mut rs = lock_unpoisoned(&ring_state);
                            if let Some(pos) =
                                rs.pending.iter().position(|p| p.user_data() == target)
                            {
                                let removed = rs.pending.remove(pos);
                                match removed {
                                    PendingGuestSqe::IpcSend { channel, .. }
                                    | PendingGuestSqe::IpcRecv { channel, .. } => {
                                        if let Some(id) = dom_id {
                                            channel.remove_waiter(id);
                                        }
                                    }
                                    PendingGuestSqe::Timeout { .. } => {}
                                    PendingGuestSqe::AsyncIo {
                                        io_id,
                                        owner_worker,
                                        cancelled,
                                        ..
                                    } => {
                                        cancelled.store(true, Ordering::SeqCst);
                                        cancel_io = Some((owner_worker, io_id));
                                    }
                                    PendingGuestSqe::BlockingIo { cancelled, .. } => {
                                        cancelled.store(true, Ordering::SeqCst);
                                    }
                                }
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: target,
                                    status: RING_ECANCELED,
                                    aux: 0,
                                });
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 0,
                                });
                            } else {
                                rs.ready_cqes.push_back(GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_ENOENT,
                                    aux: 0,
                                });
                            }
                        }
                        if let Some((owner_worker, io_id)) = cancel_io {
                            cancel_worker_io(owner_worker, io_id);
                        }
                    }
                    OP_MODULE_COMPILE => {
                        let cqe =
                            match handle_guest_module_compile(caller, &caps, &dynamic_code, &sqe) {
                                Ok(cqe) => cqe,
                                Err(trap) => {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                            };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_INSTANTIATE => {
                        let cqe = match handle_guest_module_instantiate(
                            caller,
                            &caps,
                            &dynamic_code,
                            &sqe,
                        ) {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_UNLOAD => {
                        let cqe =
                            match handle_guest_module_unload(caller, &caps, &dynamic_code, &sqe) {
                                Ok(cqe) => cqe,
                                Err(trap) => {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                            };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_MODULE_CALL => {
                        let cqe = match handle_guest_module_call(caller, &caps, &dynamic_code, &sqe)
                        {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_WASM_CTL => {
                        let cqe = match handle_guest_wasm_ctl(caller, &caps, &dynamic_code, &sqe) {
                            Ok(cqe) => cqe,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_CLOCK_NOW => {
                        let cqe = if sqe.len < 8 {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EINVAL,
                                aux: 0,
                            }
                        } else if !validate_guest_range(caller, sqe.ptr, 8) {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            }
                        } else {
                            let ms: i64 = match SystemTime::now().duration_since(UNIX_EPOCH) {
                                Ok(d) => d.as_millis().min(i64::MAX as u128) as i64,
                                Err(e) => -(e.duration().as_millis().min(i64::MAX as u128) as i64),
                            };
                            if let Some(mem) = caller.memory_mut(0) {
                                let start = sqe.ptr as usize;
                                mem[start..start + 8].copy_from_slice(&ms.to_le_bytes());
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: 8,
                                }
                            } else {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                }
                            }
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_RANDOM_BYTES => {
                        let req_len = sqe.len as usize;
                        let cqe = if !lock_unpoisoned(&caps).allows_random() {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EPERM,
                                aux: 0,
                            }
                        } else if req_len == 0 || req_len > MAX_RANDOM_BYTES {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EINVAL,
                                aux: 0,
                            }
                        } else if !validate_guest_range(caller, sqe.ptr, req_len) {
                            GuestCqe {
                                user_data: sqe.user_data,
                                status: RING_EFAULT,
                                aux: 0,
                            }
                        } else {
                            let fuel = 1u64.saturating_add(
                                (req_len as u64).div_ceil(FUEL_BYTES_PER_UNIT as u64),
                            );
                            if let Err(trap) = caller.consume_fuel(fuel) {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                            let mut buf = vec![0u8; req_len];
                            let mut filled = 0usize;
                            let mut err_code: Option<i32> = None;
                            while filled < req_len {
                                // SAFETY: `buf[filled..req_len]` is valid writable memory.
                                let n = unsafe {
                                    libc::getrandom(
                                        buf.as_mut_ptr().add(filled).cast::<libc::c_void>(),
                                        req_len - filled,
                                        0,
                                    )
                                };
                                if n > 0 {
                                    filled += n as usize;
                                } else if n == 0 {
                                    err_code = Some(libc::EIO);
                                    break;
                                } else {
                                    // SAFETY: `__errno_location` returns thread-local errno pointer.
                                    let err = unsafe { *libc::__errno_location() };
                                    if err == libc::EINTR {
                                        continue;
                                    }
                                    err_code = Some(err);
                                    break;
                                }
                            }
                            if let Some(errno) = err_code {
                                os_errno_to_cqe(sqe.user_data, errno)
                            } else if caller.write_bytes(sqe.ptr, &buf).is_ok() {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_OK,
                                    aux: req_len as u32,
                                }
                            } else {
                                GuestCqe {
                                    user_data: sqe.user_data,
                                    status: RING_EFAULT,
                                    aux: 0,
                                }
                            }
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_IO_CLOSE => {
                        if let Some(cqe) =
                            handle_guest_io_close(&caps, &ring_state, &sqe, sync_direct)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_FS_OPENAT => {
                        match handle_guest_fs_openat(caller, &caps, &ring_state, &sqe, sync_direct)
                        {
                            Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_READ => {
                        match handle_guest_fs_read(caller, &caps, &ring_state, &sqe, sync_direct) {
                            Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_WRITE => {
                        match handle_guest_fs_write(caller, &caps, &ring_state, &sqe, sync_direct) {
                            Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_STAT => match handle_guest_fs_stat(caller, &caps, &sqe) {
                        Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_READDIR => match handle_guest_fs_readdir(caller, &caps, &sqe) {
                        Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Ok(None) => {}
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_MKDIR => match handle_guest_fs_mkdir(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_FS_RENAME => {
                        match handle_guest_fs_rename(caller, &caps, &ring_state, &sqe) {
                            Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_UNLINK => {
                        match handle_guest_fs_unlink(caller, &caps, &ring_state, &sqe, sync_direct)
                        {
                            Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                            Ok(None) => submitted_uring_ops = true,
                            Err(trap) => {
                                caller.set_pending_trap(trap.code());
                                rets[0] = Val::I32(RING_ECLOSED);
                                return Ok(());
                            }
                        }
                    }
                    OP_FS_FSYNC => {
                        if let Some(cqe) = handle_guest_fs_fsync(&caps, &ring_state, &sqe) {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SOCKET => {
                        if let Some(cqe) = handle_guest_net_socket(&caps, &ring_state, &sqe) {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_BIND => {
                        let cqe = handle_guest_net_bind(caller, &caps, &sqe);
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_NET_LISTEN => {
                        let cqe = handle_guest_net_listen(&caps, &sqe);
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_NET_ACCEPT => {
                        if let Some(cqe) = handle_guest_net_accept(caller, &caps, &ring_state, &sqe)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_CONNECT => {
                        if let Some(cqe) =
                            handle_guest_net_connect(caller, &caps, &ring_state, &sqe)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SEND => match handle_guest_net_send(caller, &caps, &ring_state, &sqe) {
                        Ok(Some(cqe)) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Ok(None) => submitted_uring_ops = true,
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_NET_RECV => {
                        if let Some(cqe) = handle_guest_net_recv(caller, &caps, &ring_state, &sqe) {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SHUTDOWN => {
                        if let Some(cqe) = handle_guest_net_shutdown(&caps, &ring_state, &sqe) {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_NET_SOCKOPT => {
                        let cqe = handle_guest_net_sockopt(caller, &caps, &sqe);
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    OP_DNS_RESOLVE => {
                        if let Some(cqe) =
                            handle_guest_dns_resolve(caller, &caps, &ring_state, &sqe)
                        {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        }
                    }
                    OP_PROC_INFO => match handle_guest_proc_info(caller, &caps, &sqe) {
                        Ok(cqe) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_PROC_SPAWN => match handle_guest_proc_spawn(caller, &caps, &sqe) {
                        Ok(cqe) => lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe),
                        Err(trap) => {
                            caller.set_pending_trap(trap.code());
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                    },
                    OP_PROC_WAIT => {
                        if let Some(cqe) = handle_guest_proc_wait(&caps, &ring_state, &sqe) {
                            lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                        } else {
                            submitted_uring_ops = true;
                        }
                    }
                    OP_PROC_KILL => {
                        let cqe = handle_guest_proc_kill(&caps, &sqe);
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                    _ => {
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(GuestCqe {
                            user_data: sqe.user_data,
                            status: RING_EINVAL,
                            aux: 0,
                        });
                    }
                }
            }

            // 2. Poll persistent pending SQEs once (even when min_complete == 0) and
            //    wait until `ready_cqes.len() >= min_complete` or no pending SQEs remain.
            let mut need_io_poll = submitted_uring_ops;
            loop {
                if caller.is_cancelled() {
                    caller.mark_cancelled();
                    rets[0] = Val::I32(RING_ECLOSED);
                    return Ok(());
                }

                // Fast path: when blocking (`min_complete > 0`) on a solo worker with
                // only worker-local `AsyncIo` pending, submit staged SQEs AND wait in a
                // single `io_uring_enter(to_submit, 1, GETEVENTS)` with zero fiber switches!
                let solo_waited = if min_complete > 0
                    && try_solo_wait_current_worker_io(&ring_state, min_complete)
                {
                    need_io_poll = false;
                    true
                } else {
                    false
                };

                // Otherwise poll current worker `io_uring` once when new ops were submitted
                // or when existing pending ops may have completions ready.
                if !solo_waited
                    && (need_io_poll || !lock_unpoisoned(&ring_state).pending.is_empty())
                {
                    poll_current_worker_io();
                    need_io_poll = false;
                }

                // Drain any completed async/blocking I/O into guest linear memory before deciding to block.
                let drained_io: Vec<CompletedIo> = {
                    let mut rs = lock_unpoisoned(&ring_state);
                    if rs.completed_io.is_empty() {
                        Vec::new()
                    } else {
                        rs.completed_io.drain(..).collect()
                    }
                };
                if !drained_io.is_empty() {
                    let mut new_cqes_stack = [GuestCqe::default(); 32];
                    let mut new_cqes_len = 0usize;
                    let mut new_cqes_heap: Vec<GuestCqe> = Vec::new();
                    for item in drained_io {
                        let cqe = match item {
                            CompletedIo::Cqe(cqe) => cqe,
                            CompletedIo::DirectCqe { cqe, fuel_bytes } => {
                                if fuel_bytes > 0 {
                                    let fuel_units =
                                        fuel_bytes.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                                    if let Err(trap) = caller.consume_fuel(fuel_units) {
                                        caller.set_pending_trap(trap.code());
                                        rets[0] = Val::I32(RING_ECLOSED);
                                        return Ok(());
                                    }
                                }
                                cqe
                            }
                            CompletedIo::CopyBytes {
                                user_data,
                                dst_ptr,
                                data,
                                status,
                                aux,
                                ..
                            } => {
                                let fuel_units =
                                    data.len().div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                                if let Err(trap) = caller.consume_fuel(fuel_units) {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                                if caller.write_bytes(dst_ptr, &data).is_err() {
                                    GuestCqe {
                                        user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data,
                                        status,
                                        aux,
                                    }
                                }
                            }
                            CompletedIo::CopyTwo {
                                user_data,
                                first_ptr,
                                first,
                                second_ptr,
                                second,
                                status,
                                aux,
                                ..
                            } => {
                                let total = first.len().saturating_add(second.len());
                                let fuel_units = total.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64;
                                if let Err(trap) = caller.consume_fuel(fuel_units) {
                                    caller.set_pending_trap(trap.code());
                                    rets[0] = Val::I32(RING_ECLOSED);
                                    return Ok(());
                                }
                                if caller.write_bytes(first_ptr, &first).is_err()
                                    || caller.write_bytes(second_ptr, &second).is_err()
                                {
                                    GuestCqe {
                                        user_data,
                                        status: RING_EFAULT,
                                        aux: 0,
                                    }
                                } else {
                                    GuestCqe {
                                        user_data,
                                        status,
                                        aux,
                                    }
                                }
                            }
                        };
                        if new_cqes_len < new_cqes_stack.len() {
                            new_cqes_stack[new_cqes_len] = cqe;
                            new_cqes_len += 1;
                        } else {
                            new_cqes_heap.push(cqe);
                        }
                    }
                    let mut rs = lock_unpoisoned(&ring_state);
                    rs.ready_cqes
                        .extend(new_cqes_stack[..new_cqes_len].iter().copied());
                    if !new_cqes_heap.is_empty() {
                        rs.ready_cqes.extend(new_cqes_heap);
                    }
                }

                let (need_block, has_non_io_pending, ready_ok_or_done) = {
                    let rs = lock_unpoisoned(&ring_state);
                    let non_io = rs.pending.iter().any(|op| {
                        !matches!(
                            op,
                            PendingGuestSqe::AsyncIo { .. } | PendingGuestSqe::BlockingIo { .. }
                        )
                    });
                    let done = (rs.pending.is_empty() && rs.completed_io.is_empty())
                        || rs.ready_cqes.len() >= min_complete;
                    let nb = if rs.pending.is_empty() && rs.completed_io.is_empty() {
                        false
                    } else {
                        rs.ready_cqes.len() < min_complete
                    };
                    (nb, non_io, done)
                };

                // Fast exit when no IPC/Timer pending ops need polling and we don't need to block.
                if !has_non_io_pending && (!need_block || ready_ok_or_done) {
                    break;
                }
                // If we only have worker-local AsyncIo pending and still need more CQEs,
                // loop straight back to the solo direct-wait fast path when eligible!
                if !has_non_io_pending && solo_waited {
                    continue;
                }

                // If `min_complete == 0`, still do a single non-blocking poll of any
                // previously armed persistent SQEs so ready completions surface immediately!
                let (mut block_guard, waiter, active_slot_shared) = if need_block {
                    match prepare_block_waiter() {
                        BlockPrep::Ready(guard, wake, slot, shared) => {
                            let id = guard.dom_id();
                            (Some(guard), Some((id, wake)), Some((slot, shared)))
                        }
                        BlockPrep::Cancelled => {
                            caller.mark_cancelled();
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        }
                        BlockPrep::NoActiveFiber => {
                            return Err(HostError::from(
                                "blocking sho.ring_enter requires an active kernel fiber",
                            ));
                        }
                    }
                } else {
                    (None, None, None)
                };

                let mut completed_recvs: Vec<(u64, u32, Vec<u8>)> = Vec::new();
                let mut made_progress = false;
                let now = Instant::now();
                {
                    let mut rs = lock_unpoisoned(&ring_state);
                    let pending = std::mem::take(&mut rs.pending);
                    let mut still_pending = Vec::with_capacity(pending.len());
                    for op in pending {
                        match op {
                            PendingGuestSqe::IpcSend {
                                user_data,
                                handle,
                                channel,
                                payload,
                            } => {
                                let permitted =
                                    lock_unpoisoned(&caps).get(handle, Rights::SEND).is_ok();
                                if !permitted {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                    continue;
                                }
                                match channel.try_send(payload, waiter.clone()) {
                                    Ok(()) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_OK,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err((ChannelError::Full, payload)) => {
                                        still_pending.push(PendingGuestSqe::IpcSend {
                                            user_data,
                                            handle,
                                            channel,
                                            payload,
                                        });
                                    }
                                    Err((ChannelError::Closed, _)) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_ECLOSED,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err(_) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_EFAULT,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                }
                            }
                            PendingGuestSqe::IpcRecv {
                                user_data,
                                handle,
                                channel,
                                ptr,
                                cap,
                            } => {
                                let permitted =
                                    lock_unpoisoned(&caps).get(handle, Rights::RECV).is_ok();
                                if !permitted {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_EPERM,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                    continue;
                                }
                                match channel.try_recv_bounded(cap as usize, waiter.clone()) {
                                    Ok(msg) => {
                                        completed_recvs.push((user_data, ptr, msg));
                                        made_progress = true;
                                    }
                                    Err(ChannelError::BufferTooSmall(needed)) => {
                                        let cqe = if needed > i32::MAX as usize {
                                            GuestCqe {
                                                user_data,
                                                status: RING_EFAULT,
                                                aux: 0,
                                            }
                                        } else {
                                            GuestCqe {
                                                user_data,
                                                status: RING_EBUFFER_TOO_SMALL,
                                                aux: needed as u32,
                                            }
                                        };
                                        rs.ready_cqes.push_back(cqe);
                                        made_progress = true;
                                    }
                                    Err(ChannelError::Empty) => {
                                        still_pending.push(PendingGuestSqe::IpcRecv {
                                            user_data,
                                            handle,
                                            channel,
                                            ptr,
                                            cap,
                                        });
                                    }
                                    Err(ChannelError::Closed) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_ECLOSED,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                    Err(_) => {
                                        rs.ready_cqes.push_back(GuestCqe {
                                            user_data,
                                            status: RING_EFAULT,
                                            aux: 0,
                                        });
                                        made_progress = true;
                                    }
                                }
                            }
                            PendingGuestSqe::Timeout {
                                user_data,
                                deadline,
                                mut armed_in_kernel,
                            } => {
                                if now >= deadline {
                                    rs.ready_cqes.push_back(GuestCqe {
                                        user_data,
                                        status: RING_OK,
                                        aux: 0,
                                    });
                                    made_progress = true;
                                } else {
                                    if !armed_in_kernel
                                        && let Some((slot, shared)) = &active_slot_shared
                                    {
                                        shared.arm_timer(deadline, slot);
                                        armed_in_kernel = true;
                                    }
                                    still_pending.push(PendingGuestSqe::Timeout {
                                        user_data,
                                        deadline,
                                        armed_in_kernel,
                                    });
                                }
                            }
                            PendingGuestSqe::AsyncIo { .. }
                            | PendingGuestSqe::BlockingIo { .. } => {
                                still_pending.push(op);
                            }
                        }
                    }
                    rs.pending = still_pending;
                    if !rs.completed_io.is_empty() {
                        made_progress = true;
                    }
                }

                // Finish recv copies AFTER dropping `block_guard` so `consume_fuel`
                // never yields while `SchedState::Blocking` is active!
                if !completed_recvs.is_empty() {
                    drop(block_guard.take());
                    for (user_data, ptr, msg) in completed_recvs {
                        let Ok(cqe) = finish_guest_recv_copy(caller, user_data, ptr, msg) else {
                            rets[0] = Val::I32(RING_ECLOSED);
                            return Ok(());
                        };
                        lock_unpoisoned(&ring_state).ready_cqes.push_back(cqe);
                    }
                }

                let (ready_len, pending_empty, completed_empty) = {
                    let rs = lock_unpoisoned(&ring_state);
                    (
                        rs.ready_cqes.len(),
                        rs.pending.is_empty(),
                        rs.completed_io.is_empty(),
                    )
                };
                if !completed_empty {
                    drop(block_guard.take());
                    continue;
                }
                if ready_len >= min_complete || pending_empty || !need_block {
                    drop(block_guard.take());
                    break;
                }
                if made_progress {
                    drop(block_guard.take());
                    continue;
                }

                // Park fiber until any armed channel, `io_uring` timer, or cancellation wakes it.
                let Some(guard) = block_guard.take() else {
                    break;
                };
                if !guard.commit_and_yield() {
                    return Err(HostError::from(
                        "blocking sho.ring_enter requires an active kernel fiber",
                    ));
                }
            }

            // 3. Reap up to `cq_cap` ready CQEs into guest linear memory without heap
            //    allocation for the common `<= 64` completion batch.
            let mut stack_cqes = [0u8; 64 * std::mem::size_of::<GuestCqe>()];
            let mut heap_cqes: Vec<u8> = Vec::new();
            let count = {
                let mut rs = lock_unpoisoned(&ring_state);
                let count = rs.ready_cqes.len().min(cq_cap);
                if count <= 64 {
                    for i in 0..count {
                        let cqe = rs.ready_cqes.pop_front().expect("checked len");
                        let off = i * std::mem::size_of::<GuestCqe>();
                        stack_cqes[off..off + std::mem::size_of::<GuestCqe>()]
                            .copy_from_slice(&cqe.to_le_bytes());
                    }
                } else {
                    heap_cqes.reserve(count * std::mem::size_of::<GuestCqe>());
                    for _ in 0..count {
                        let cqe = rs.ready_cqes.pop_front().expect("checked len");
                        heap_cqes.extend_from_slice(&cqe.to_le_bytes());
                    }
                }
                count
            };
            if count > 0 {
                let bytes = if count <= 64 {
                    &stack_cqes[..count * std::mem::size_of::<GuestCqe>()]
                } else {
                    &heap_cqes
                };
                if caller.write_bytes(cq_ptr, bytes).is_err() {
                    rets[0] = Val::I32(RING_EFAULT);
                    return Ok(());
                }
            }
            rets[0] = Val::I32(count as i32);
            Ok(())
        },
    );
}
