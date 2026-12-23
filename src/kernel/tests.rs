use super::*;
use crate::binary::ValType;
use crate::binary::{
    BlockType, Export, ExportKind, FuncBody, FuncType, Import, ImportDesc, Instr, Limits, MemArg,
    MemType, Module,
};
use crate::compile::{CompileConfig, CompiledModule};
use crate::ipc::{CapTable, ChannelError, Rights};
use crate::runtime::{Imports, Instance, InstanceConfig, LinkError, Val};
use crate::trap::{Trap, TrapCode};
use crate::validate::validate_module_with_config;
use sho_abi::ring::RING_EIO;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn compile(m: Module) -> Arc<CompiledModule> {
    CompiledModule::compile(
        validate_module_with_config(m, crate::binary::DecodeConfig::default()).unwrap(),
    )
    .unwrap()
}

fn ma(offset: u64) -> MemArg {
    MemArg {
        align: 0,
        offset,
        mem_idx: 0,
    }
}

/// Emits WASM instructions to write one 32-byte `GuestSqe` at `sq_addr`
/// where `handle_instr` pushes the `i32` capability handle.
#[allow(clippy::too_many_arguments)]
fn push_sqe_instrs(
    out: &mut Vec<Instr>,
    sq_addr: i32,
    opcode: u16,
    handle_instr: Instr,
    ptr: i32,
    len: i32,
    arg: u64,
    user_data: u64,
) {
    // opcode (u16) + flags=0 (u16) packed into u32 at +0
    out.extend([
        Instr::I32Const(sq_addr),
        Instr::I32Const(i32::from(opcode)),
        Instr::I32Store(ma(0)),
        // handle at +4
        Instr::I32Const(sq_addr),
        handle_instr,
        Instr::I32Store(ma(4)),
        // ptr at +8
        Instr::I32Const(sq_addr),
        Instr::I32Const(ptr),
        Instr::I32Store(ma(8)),
        // len at +12
        Instr::I32Const(sq_addr),
        Instr::I32Const(len),
        Instr::I32Store(ma(12)),
        // arg (u64) at +16
        Instr::I32Const(sq_addr),
        Instr::I64Const(arg as i64),
        Instr::I64Store(ma(16)),
        // user_data (u64) at +24
        Instr::I32Const(sq_addr),
        Instr::I64Const(user_data as i64),
        Instr::I64Store(ma(24)),
    ]);
}

fn add_ring_enter_import(m: &mut Module) -> u32 {
    let ty = m.types.len() as u32;
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        results: vec![ValType::I32],
    }));
    m.imports.push(Import {
        module: "sho".to_owned(),
        name: "ring_enter".to_owned(),
        desc: ImportDesc::Func(ty),
    });
    ty
}

#[test]
fn preemptive_scheduler_runs_peer_while_sibling_spins_infinitely() {
    let kernel = Kernel::new(1);

    let mut spin_mod = Module::default();
    spin_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    spin_mod.functions.push(0);
    spin_mod.exports.push(Export {
        name: "spin".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    spin_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::Br(0),
            Instr::End,
            Instr::End,
        ],
    });

    let mut work_mod = Module::default();
    work_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    work_mod.functions.push(0);
    work_mod.exports.push(Export {
        name: "inc".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    work_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::End,
        ],
    });

    let mut spin_spec = DomainSpec::new(compile(spin_mod), "spin");
    spin_spec.config.fuel_budget = 200;
    spin_spec.config.fuel_slice = 25;

    let mut work_spec = DomainSpec::new(compile(work_mod), "inc");
    work_spec.args = vec![Val::I32(41)];

    let h_spin = kernel.spawn(spin_spec).unwrap();
    let h_work = kernel.spawn(work_spec).unwrap();

    let work_out = h_work.join();
    assert_eq!(work_out.result, Ok(vec![Val::I32(42)]));

    let spin_out = h_spin.join();
    assert_eq!(spin_out.result, Err(Trap::OutOfFuel));
    assert!(spin_out.yields >= 5, "expected multiple preemptive slices");
}

#[test]
fn enqueue_preempted_preserves_smp_fairness_and_wakes_idle_workers_when_queued() {
    let kernel = Kernel::new(4);

    let mut spin_mod = Module::default();
    spin_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    spin_mod.functions.push(0);
    spin_mod.exports.push(Export {
        name: "spin".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    spin_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::Br(0),
            Instr::End,
            Instr::End,
        ],
    });
    let compiled_spin = compile(spin_mod);

    let mut work_mod = Module::default();
    work_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    work_mod.functions.push(0);
    work_mod.exports.push(Export {
        name: "inc".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    work_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::End,
        ],
    });
    let compiled_work = compile(work_mod);

    // 1. Single preempting domain completes cleanly without waking idle siblings.
    let mut solo_spec = DomainSpec::new(Arc::clone(&compiled_spin), "spin");
    solo_spec.config.fuel_budget = 2_000;
    solo_spec.config.fuel_slice = 50;
    let solo_out = kernel.spawn(solo_spec).unwrap().join();
    assert_eq!(solo_out.result, Err(Trap::OutOfFuel));
    assert!(solo_out.yields >= 20);

    // 2. Multiple CPU-bound domains preempt across all 4 workers while short
    //    peer tasks make prompt progress without starvation.
    let mut spinners = Vec::new();
    for _ in 0..8 {
        let mut spec = DomainSpec::new(Arc::clone(&compiled_spin), "spin");
        spec.config.fuel_budget = 4_000;
        spec.config.fuel_slice = 50;
        spinners.push(kernel.spawn(spec).unwrap());
    }
    let mut peers = Vec::new();
    for i in 0..8 {
        let mut spec = DomainSpec::new(Arc::clone(&compiled_work), "inc");
        spec.args = vec![Val::I32(i)];
        peers.push((i, kernel.spawn(spec).unwrap()));
    }
    for (i, h) in peers {
        assert_eq!(h.join().result, Ok(vec![Val::I32(i + 1)]));
    }
    for h in spinners {
        let out = h.join();
        assert_eq!(out.result, Err(Trap::OutOfFuel));
        assert!(out.yields >= 20, "expected preemptive yields across SMP");
    }
}

#[test]
fn smp_domains_exchange_messages_over_capability_channels() {
    let kernel = Kernel::new(4);
    let (tx, rx) = kernel.create_channel(2, 64);

    // Sender: writes 0x1122_3344 at mem[0..4], submits OP_IPC_SEND via ring_enter, returns CQE status.
    let mut sender_mod = Module::default();
    add_ring_enter_import(&mut sender_mod);
    sender_mod
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
    sender_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    sender_mod.functions.push(1);
    sender_mod.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut sbody = vec![
        Instr::I32Const(0),
        Instr::I32Const(0x1122_3344),
        Instr::I32Store(ma(0)),
    ];
    push_sqe_instrs(&mut sbody, 64, OP_IPC_SEND, Instr::LocalGet(0), 0, 4, 0, 1);
    sbody.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(128),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(128),
        Instr::I32Load(ma(8)), // cqe.status
        Instr::End,
    ]);
    sender_mod.codes.push(FuncBody {
        locals: vec![],
        body: sbody,
    });

    // Receiver: submits blocking OP_IPC_RECV via ring_enter into mem[0..16], returns mem[0].
    let mut recv_mod = Module::default();
    add_ring_enter_import(&mut recv_mod);
    recv_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    recv_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    recv_mod.functions.push(1);
    recv_mod.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut rbody = Vec::new();
    push_sqe_instrs(&mut rbody, 64, OP_IPC_RECV, Instr::LocalGet(0), 0, 16, 0, 2);
    rbody.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(128),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(0),
        Instr::I32Load(ma(0)),
        Instr::End,
    ]);
    recv_mod.codes.push(FuncBody {
        locals: vec![],
        body: rbody,
    });

    let mut recv_caps = CapTable::new();
    let h_rx = recv_caps.insert(rx).unwrap();
    let mut recv_spec = DomainSpec::new(compile(recv_mod), "run");
    recv_spec.caps = recv_caps;
    recv_spec.args = vec![Val::I32(h_rx.raw() as i32)];

    let mut send_caps = CapTable::new();
    let h_tx = send_caps.insert(tx).unwrap();
    let mut send_spec = DomainSpec::new(compile(sender_mod), "run");
    send_spec.caps = send_caps;
    send_spec.args = vec![Val::I32(h_tx.raw() as i32)];

    let r_handle = kernel.spawn(recv_spec).unwrap();
    let s_handle = kernel.spawn(send_spec).unwrap();

    assert_eq!(s_handle.join().result, Ok(vec![Val::I32(0)]));
    assert_eq!(r_handle.join().result, Ok(vec![Val::I32(0x1122_3344)]));
}

#[test]
fn fault_isolation_contains_oob_and_stack_overflow_without_affecting_peers() {
    let kernel = Kernel::new(2);

    let mut rec_mod = Module::default();
    rec_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    rec_mod.functions.push(0);
    rec_mod.exports.push(Export {
        name: "boom".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    rec_mod.codes.push(FuncBody {
        locals: vec![ValType::I64; 16],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::Call(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::End,
        ],
    });

    let mut ok_mod = Module::default();
    ok_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    ok_mod.functions.push(0);
    ok_mod.exports.push(Export {
        name: "ok".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    ok_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(99), Instr::End],
    });

    let mut rec_spec = DomainSpec::new(compile(rec_mod), "boom");
    rec_spec.args = vec![Val::I32(0)];
    rec_spec.stack_bytes = 64 * 1024;
    let h_rec = kernel.spawn(rec_spec).unwrap();
    let h_ok = kernel
        .spawn(DomainSpec::new(compile(ok_mod), "ok"))
        .unwrap();

    assert_eq!(h_rec.join().result, Err(Trap::CallStackExhausted));
    assert_eq!(h_ok.join().result, Ok(vec![Val::I32(99)]));
}

#[test]
fn recursive_sho_ring_enter_stack_overflow_never_deadlocks_kernel() {
    let kernel = Kernel::new(1);
    for num_locals in [0usize, 1, 5, 17, 63, 255] {
        let mut m = Module::default();
        add_ring_enter_import(&mut m);
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        m.functions.push(1);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        push_sqe_instrs(&mut body, 4096, OP_LOG, Instr::I32Const(0), 0, 3000, 0, 1);
        body.extend([
            Instr::I32Const(4096),
            Instr::I32Const(1),
            Instr::I32Const(4200),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::Drop,
            Instr::Call(1),
            Instr::End,
        ]);
        m.codes.push(FuncBody {
            locals: vec![ValType::I64; num_locals],
            body,
        });
        let mut spec = DomainSpec::new(compile(m), "run");
        spec.caps.set_allow_log(true);
        spec.stack_bytes = 64 * 1024;
        let outcome = kernel.spawn(spec).unwrap().join();
        assert_eq!(
            outcome.result,
            Err(Trap::CallStackExhausted),
            "expected clean CallStackExhausted for num_locals={num_locals}"
        );
    }
}

#[test]
fn bulk_memory_fill_yields_and_cannot_starve_peer_on_single_worker() {
    let kernel = Kernel::new(1);

    let mut bully = Module::default();
    bully.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    bully.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 64,
            max: Some(64),
        },
    });
    bully.functions.push(0);
    bully.exports.push(Export {
        name: "fill_loop".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    bully.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::I32Const(0),
            Instr::I32Const(0x55),
            Instr::I32Const(4 * 1024 * 1024),
            Instr::MemoryFill(0),
            Instr::Br(0),
            Instr::End,
            Instr::End,
        ],
    });

    let mut peer = Module::default();
    peer.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    peer.functions.push(0);
    peer.exports.push(Export {
        name: "ok".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    peer.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(7), Instr::End],
    });

    let mut bully_spec = DomainSpec::new(compile(bully), "fill_loop");
    bully_spec.config.fuel_budget = 200_000;
    bully_spec.config.fuel_slice = 5_000;
    let h_bully = kernel.spawn(bully_spec).unwrap();
    let h_peer = kernel.spawn(DomainSpec::new(compile(peer), "ok")).unwrap();

    assert_eq!(h_peer.join().result, Ok(vec![Val::I32(7)]));
    let bully_out = h_bully.join();
    assert_eq!(bully_out.result, Err(Trap::OutOfFuel));
    assert!(
        bully_out.yields >= 10,
        "expected chunked bulk yields, got {}",
        bully_out.yields
    );
}

#[test]
fn start_runs_on_domain_fiber_for_blocking_ipc_infinite_loop_and_traps() {
    let kernel = Kernel::new(2);

    // 1. Blocking `OP_IPC_RECV` inside `start` parks cleanly, resumes on delivery, then runs export.
    let (tx, rx) = kernel.create_channel(2, 64);
    let mut caps = CapTable::new();
    let h_rx = caps.insert(rx).unwrap();

    let mut start_ipc = Module::default();
    add_ring_enter_import(&mut start_ipc);
    start_ipc.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    start_ipc.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    start_ipc.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    start_ipc.functions.extend([1, 2]);
    start_ipc.start = Some(1);
    start_ipc.exports.push(Export {
        name: "read".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });
    let mut start_body = Vec::new();
    push_sqe_instrs(
        &mut start_body,
        64,
        OP_IPC_RECV,
        Instr::I32Const(h_rx.raw() as i32),
        0,
        16,
        0,
        1,
    );
    start_body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(128),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::End,
    ]);
    start_ipc.codes.extend([
        FuncBody {
            locals: vec![],
            body: start_body,
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(0), Instr::I32Load(ma(0)), Instr::End],
        },
    ]);
    let mut spec = DomainSpec::new(compile(start_ipc), "read");
    spec.caps = caps;
    let handle = kernel.spawn(spec).unwrap();
    tx.send_host(0x1234_5678u32.to_le_bytes().to_vec()).unwrap();
    let out = handle.join();
    assert_eq!(out.result, Ok(vec![Val::I32(0x1234_5678)]));

    // 2. Infinite-loop `start` with unlimited fuel: `cancel()` stops it cleanly.
    let mut start_spin = Module::default();
    start_spin
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
    start_spin.functions.extend([0, 0]);
    start_spin.start = Some(0);
    start_spin.exports.push(Export {
        name: "entry".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    start_spin.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::End],
        },
    ]);
    let h_spin = kernel
        .spawn(DomainSpec::new(compile(start_spin), "entry"))
        .unwrap();
    let h_spin = h_spin
        .join_timeout(Duration::from_millis(5))
        .expect_err("infinite loop must time out");
    h_spin.cancel();
    assert_eq!(h_spin.join().result, Err(Trap::Cancelled));

    // 3. Trapping `start` skips entry export and closes owned channel endpoints.
    let (peer_tx, peer_rx) = kernel.create_channel(2, 64);
    let mut trap_caps = CapTable::new();
    let _h_tx = trap_caps.insert(peer_tx).unwrap();
    let mut start_trap = Module::default();
    start_trap
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
    start_trap
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
    start_trap.functions.extend([0, 1]);
    start_trap.start = Some(0);
    start_trap.exports.push(Export {
        name: "entry".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    start_trap.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![Instr::Unreachable, Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(99), Instr::End],
        },
    ]);
    let mut trap_spec = DomainSpec::new(compile(start_trap), "entry");
    trap_spec.caps = trap_caps;
    let trap_out = kernel.spawn(trap_spec).unwrap().join();
    assert_eq!(trap_out.result, Err(Trap::Unreachable));
    assert_eq!(peer_rx.recv_host(), Err(ChannelError::Closed));
}

#[test]
fn kernel_drop_cancels_runnable_and_parked_domains_and_releases_endpoints() {
    for workers in [1usize, 3] {
        let kernel = Kernel::new(workers);

        let mut spin_mod = Module::default();
        spin_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        spin_mod.functions.push(0);
        spin_mod.exports.push(Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        spin_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });

        let (host_tx, dom_rx) = kernel.create_channel(2, 64);
        let mut recv_caps = CapTable::new();
        let h_rx = recv_caps.insert(dom_rx).unwrap();
        let mut recv_mod = Module::default();
        add_ring_enter_import(&mut recv_mod);
        recv_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        recv_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        recv_mod.functions.push(1);
        recv_mod.exports.push(Export {
            name: "wait".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        let mut body = Vec::new();
        push_sqe_instrs(
            &mut body,
            64,
            OP_IPC_RECV,
            Instr::I32Const(h_rx.raw() as i32),
            0,
            16,
            0,
            1,
        );
        body.extend([
            Instr::I32Const(64),
            Instr::I32Const(1),
            Instr::I32Const(128),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::Call(0),
            Instr::End,
        ]);
        recv_mod.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let mut done_mod = Module::default();
        done_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        done_mod.functions.push(0);
        done_mod.exports.push(Export {
            name: "ok".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        done_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(77), Instr::End],
        });

        let h_done = kernel
            .spawn(DomainSpec::new(compile(done_mod), "ok"))
            .unwrap();
        assert_eq!(h_done.join().result, Ok(vec![Val::I32(77)]));

        let mut recv_spec = DomainSpec::new(compile(recv_mod), "wait");
        recv_spec.caps = recv_caps;
        let h_parked = kernel.spawn(recv_spec).unwrap();
        let h_spin = kernel
            .spawn(DomainSpec::new(compile(spin_mod), "spin"))
            .unwrap();

        thread::sleep(Duration::from_millis(10));
        drop(kernel);

        assert_eq!(h_spin.join().result, Err(Trap::Cancelled));
        assert_eq!(h_parked.join().result, Err(Trap::Cancelled));
        assert_eq!(host_tx.send_host(b"x".to_vec()), Err(ChannelError::Closed));
    }
}

#[test]
fn zircon_ring_recv_short_buffer_preserves_message_and_reports_exact_len() {
    let kernel = Kernel::new(1);
    let (tx, rx) = kernel.create_channel(4, 64);
    tx.send_host(b"hello_sho!".to_vec()).unwrap(); // 10 bytes
    drop(tx);

    let mut caps = CapTable::new();
    let h_rx = caps.insert(rx).unwrap();

    let mut m = Module::default();
    add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    m.functions.push(1);
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = Vec::new();
    // Batch 3 SQEs at once:
    // SQE 0: OOB buffer -> status -3, message preserved
    push_sqe_instrs(
        &mut body,
        64,
        OP_IPC_RECV,
        Instr::I32Const(h_rx.raw() as i32),
        0x20000,
        16,
        0,
        1,
    );
    // SQE 1: short buffer (cap 4) -> status -5, aux = 10, message preserved
    push_sqe_instrs(
        &mut body,
        96,
        OP_IPC_RECV,
        Instr::I32Const(h_rx.raw() as i32),
        0,
        4,
        0,
        2,
    );
    // SQE 2: sufficient buffer (cap 16) -> status 10, aux = 10, mem[0..10] = "hello_sho!"
    push_sqe_instrs(
        &mut body,
        128,
        OP_IPC_RECV,
        Instr::I32Const(h_rx.raw() as i32),
        0,
        16,
        0,
        3,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(3),
        Instr::I32Const(256),
        Instr::I32Const(3),
        Instr::I32Const(3),
        Instr::Call(0), // returns 3 CQEs
        // CQE 0 status (-3)
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        // CQE 1 status (-5)
        Instr::I32Const(272),
        Instr::I32Load(ma(8)),
        // CQE 1 aux (10)
        Instr::I32Const(272),
        Instr::I32Load(ma(12)),
        // CQE 2 status (10)
        Instr::I32Const(288),
        Instr::I32Load(ma(8)),
        // mem[0..4] ("hell")
        Instr::I32Const(0),
        Instr::I32Load(ma(0)),
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });

    let mut spec = DomainSpec::new(compile(m), "run");
    spec.caps = caps;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(
        out.result,
        Ok(vec![
            Val::I32(3),
            Val::I32(RING_EFAULT),
            Val::I32(RING_EBUFFER_TOO_SMALL),
            Val::I32(10),
            Val::I32(10),
            Val::I32(u32::from_le_bytes(*b"hell") as i32),
        ])
    );
}

#[test]
fn log_limits_fuel_metering_and_ipc_send_admission_before_copy() {
    let kernel = Kernel::new(1);

    // 1. Batched OP_LOG enforces per-message and per-domain total byte caps (-4).
    let mut log_mod = Module::default();
    add_ring_enter_import(&mut log_mod);
    log_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
    }));
    log_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    log_mod.functions.push(1);
    log_mod.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = vec![
        Instr::I32Const(0),
        Instr::I32Const(b'a' as i32),
        Instr::I32Const(100),
        Instr::MemoryFill(0),
    ];
    push_sqe_instrs(&mut body, 256, OP_LOG, Instr::I32Const(0), 0, 40, 0, 1);
    push_sqe_instrs(&mut body, 288, OP_LOG, Instr::I32Const(0), 0, 30, 0, 2);
    push_sqe_instrs(&mut body, 320, OP_LOG, Instr::I32Const(0), 0, 30, 0, 3);
    push_sqe_instrs(&mut body, 352, OP_LOG, Instr::I32Const(0), 0, 10, 0, 4);
    body.extend([
        Instr::I32Const(256),
        Instr::I32Const(4),
        Instr::I32Const(512),
        Instr::I32Const(4),
        Instr::I32Const(4),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(512),
        Instr::I32Load(ma(8)),
        Instr::I32Const(528),
        Instr::I32Load(ma(8)),
        Instr::I32Const(544),
        Instr::I32Load(ma(8)),
        Instr::I32Const(560),
        Instr::I32Load(ma(8)),
        Instr::End,
    ]);
    log_mod.codes.push(FuncBody {
        locals: vec![],
        body,
    });

    let mut spec = DomainSpec::new(compile(log_mod), "run");
    spec.caps.set_allow_log(true);
    spec.max_log_message_bytes = 32;
    spec.max_log_total_bytes = 64;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(
        out.result,
        Ok(vec![
            Val::I32(RING_ELIMIT),
            Val::I32(RING_OK),
            Val::I32(RING_OK),
            Val::I32(RING_ELIMIT),
        ])
    );
    assert_eq!(out.logs.len(), 2);

    // 2. Large OP_LOG with tiny fuel budget traps OutOfFuel.
    let mut fuel_log = Module::default();
    add_ring_enter_import(&mut fuel_log);
    fuel_log.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    fuel_log.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    fuel_log.functions.push(1);
    fuel_log.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut fbody = Vec::new();
    push_sqe_instrs(&mut fbody, 5000, OP_LOG, Instr::I32Const(0), 0, 4096, 0, 1);
    fbody.extend([
        Instr::I32Const(5000),
        Instr::I32Const(1),
        Instr::I32Const(5100),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::End,
    ]);
    fuel_log.codes.push(FuncBody {
        locals: vec![],
        body: fbody,
    });
    let mut fspec = DomainSpec::new(compile(fuel_log), "run");
    fspec.caps.set_allow_log(true);
    fspec.config.fuel_budget = 10;
    let fout = kernel.spawn(fspec).unwrap().join();
    assert_eq!(fout.result, Err(Trap::OutOfFuel));
    assert!(fout.logs.is_empty());

    // 3. OP_IPC_SEND checks capability rights and channel `max_bytes` BEFORE copy.
    let (tx, _rx) = kernel.create_channel(2, 16);
    let mut scaps = CapTable::new();
    let h_tx = scaps.insert(tx).unwrap();
    let mut send_mod = Module::default();
    add_ring_enter_import(&mut send_mod);
    send_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32, ValType::I32],
    }));
    send_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    send_mod.functions.push(1);
    send_mod.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut sbody = Vec::new();
    push_sqe_instrs(
        &mut sbody,
        64,
        OP_IPC_SEND,
        Instr::I32Const(9999),
        0,
        64 * 1024 * 1024,
        0,
        1,
    );
    push_sqe_instrs(
        &mut sbody,
        96,
        OP_IPC_SEND,
        Instr::I32Const(h_tx.raw() as i32),
        0,
        32,
        0,
        2,
    );
    sbody.extend([
        Instr::I32Const(64),
        Instr::I32Const(2),
        Instr::I32Const(256),
        Instr::I32Const(2),
        Instr::I32Const(2),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::I32Const(272),
        Instr::I32Load(ma(8)),
        Instr::End,
    ]);
    send_mod.codes.push(FuncBody {
        locals: vec![],
        body: sbody,
    });
    let mut sspec = DomainSpec::new(compile(send_mod), "run");
    sspec.caps = scaps;
    let sout = kernel.spawn(sspec).unwrap().join();
    assert_eq!(
        sout.result,
        Ok(vec![Val::I32(RING_EPERM), Val::I32(RING_EFAULT)])
    );

    // 4. Empty OP_LOG calls bounded by `max_log_entries`.
    let mut empty_log_mod = Module::default();
    add_ring_enter_import(&mut empty_log_mod);
    empty_log_mod
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32, ValType::I32],
        }));
    empty_log_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    empty_log_mod.functions.push(1);
    empty_log_mod.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut ebody = Vec::new();
    push_sqe_instrs(&mut ebody, 64, OP_LOG, Instr::I32Const(0), 0, 0, 0, 1);
    push_sqe_instrs(&mut ebody, 96, OP_LOG, Instr::I32Const(0), 0, 0, 0, 2);
    push_sqe_instrs(&mut ebody, 128, OP_LOG, Instr::I32Const(0), 0, 0, 0, 3);
    ebody.extend([
        Instr::I32Const(64),
        Instr::I32Const(3),
        Instr::I32Const(256),
        Instr::I32Const(3),
        Instr::I32Const(3),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::I32Const(272),
        Instr::I32Load(ma(8)),
        Instr::I32Const(288),
        Instr::I32Load(ma(8)),
        Instr::End,
    ]);
    empty_log_mod.codes.push(FuncBody {
        locals: vec![],
        body: ebody,
    });
    let mut espec = DomainSpec::new(compile(empty_log_mod), "run");
    espec.caps.set_allow_log(true);
    espec.max_log_entries = 2;
    let eout = kernel.spawn(espec).unwrap().join();
    assert_eq!(
        eout.result,
        Ok(vec![
            Val::I32(RING_OK),
            Val::I32(RING_OK),
            Val::I32(RING_ELIMIT),
        ])
    );
    assert_eq!(eout.logs.len(), 2);
}

#[test]
fn guest_ring_persistent_timeout_and_cancel_across_calls() {
    // Arms an OP_IPC_RECV (on empty channel) + 10ms OP_TIMEOUT in call #1 with
    // min_complete=1: timeout wins while OP_IPC_RECV stays persistently armed!
    // Call #2 submits OP_CANCEL targeting the still-armed OP_IPC_RECV and
    // reaps both the canceled RECV (-7) and cancel OK (0).
    let kernel = Kernel::new(2);
    let (_tx, rx) = kernel.create_channel(2, 64);
    let mut caps = CapTable::new();
    let h_rx = caps.insert(rx).unwrap();

    let mut m = Module::default();
    add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    m.functions.push(1);
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = Vec::new();
    // Call #1: SQE 0 = OP_IPC_RECV (ud=101), SQE 1 = OP_TIMEOUT 10ms (ud=202), min_complete=1
    push_sqe_instrs(
        &mut body,
        64,
        OP_IPC_RECV,
        Instr::I32Const(h_rx.raw() as i32),
        0,
        16,
        0,
        101,
    );
    push_sqe_instrs(
        &mut body,
        96,
        OP_TIMEOUT,
        Instr::I32Const(0),
        0,
        0,
        10_000_000,
        202,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(2),
        Instr::I32Const(256),
        Instr::I32Const(2),
        Instr::I32Const(1),
        Instr::Call(0), // -> n1 == 1
        // ud1 = mem[256] (202)
        Instr::I32Const(256),
        Instr::I32Load(ma(0)),
    ]);
    // Call #2: cancel persistently armed ud=101 (ud=303), min_complete=2
    push_sqe_instrs(&mut body, 64, OP_CANCEL, Instr::I32Const(0), 0, 0, 101, 303);
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(320),
        Instr::I32Const(2),
        Instr::I32Const(2),
        Instr::Call(0), // -> n2 == 2
        // cqe0 status (RING_ECANCELED == -7)
        Instr::I32Const(320),
        Instr::I32Load(ma(8)),
        // cqe1 status (RING_OK == 0)
        Instr::I32Const(336),
        Instr::I32Load(ma(8)),
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });

    let mut spec = DomainSpec::new(compile(m), "run");
    spec.caps = caps;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(
        out.result,
        Ok(vec![
            Val::I32(1),
            Val::I32(202),
            Val::I32(2),
            Val::I32(RING_ECANCELED),
            Val::I32(RING_OK),
        ])
    );
}

#[test]
fn host_completion_ring_multiplexes_channels_domains_timers_and_cancel() {
    let kernel = Kernel::new(2);
    let mut ring = CompletionRing::new().expect("create CompletionRing");
    assert!(ring.as_raw_fd() >= 0);
    let _borrowed = ring.as_fd();

    // Spawn a tiny domain that echoes one IPC message back.
    let (in_tx, in_rx) = kernel.create_channel(4, 64);
    let (out_tx, out_rx) = kernel.create_channel(4, 64);
    let mut caps = CapTable::new();
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut m = Module::default();
    add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    m.functions.push(1);
    m.exports.push(Export {
        name: "echo".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = Vec::new();
    push_sqe_instrs(
        &mut body,
        64,
        OP_IPC_RECV,
        Instr::I32Const(h_in.raw() as i32),
        0,
        16,
        0,
        1,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(128),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
    ]);
    push_sqe_instrs(
        &mut body,
        64,
        OP_IPC_SEND,
        Instr::I32Const(h_out.raw() as i32),
        0,
        4,
        0,
        2,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(128),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(99),
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });
    let mut spec = DomainSpec::new(compile(m), "echo");
    spec.caps = caps;
    let dom_handle = kernel.spawn(spec).unwrap();

    // Submit RecvChannel + JoinDomain + long Timeout + SendChannel onto one CompletionRing!
    ring.submit(Sqe::RecvChannel {
        user_data: 10,
        endpoint: out_rx,
    })
    .unwrap();
    ring.submit(Sqe::JoinDomain {
        user_data: 20,
        handle: dom_handle,
    })
    .unwrap();
    ring.submit(Sqe::Timeout {
        user_data: 30,
        duration: Duration::from_secs(30),
    })
    .unwrap();
    ring.submit(Sqe::SendChannel {
        user_data: 40,
        endpoint: in_tx,
        data: b"ping".to_vec(),
    })
    .unwrap();

    let mut got_send = false;
    let mut got_recv = None;
    let mut got_join = None;
    while !(got_send && got_recv.is_some() && got_join.is_some()) {
        for cqe in ring.submit_and_wait(1).unwrap() {
            match (cqe.user_data, cqe.result) {
                (40, CqeResult::Sent(Ok(()))) => got_send = true,
                (10, CqeResult::Received(Ok(bytes))) => got_recv = Some(bytes),
                (20, CqeResult::DomainJoined(out)) => got_join = Some(out.result),
                other => panic!("unexpected cqe: {other:?}"),
            }
        }
    }
    assert_eq!(got_recv, Some(b"ping".to_vec()));
    assert_eq!(got_join, Some(Ok(vec![Val::I32(99)])));

    // Cancel the 30s timeout and verify both Canceled + CancelResult(true) arrive cleanly.
    ring.submit(Sqe::Cancel {
        user_data: 50,
        target_user_data: 30,
    })
    .unwrap();
    let cqes = ring.submit_and_wait(2).unwrap();
    assert_eq!(cqes.len(), 2);
    assert!(
        cqes.iter()
            .any(|c| c.user_data == 30 && matches!(c.result, CqeResult::Canceled))
    );
    assert!(
        cqes.iter()
            .any(|c| c.user_data == 50 && matches!(c.result, CqeResult::CancelResult(true)))
    );

    // Also test a short 5ms Linux io_uring timeout completes naturally.
    ring.submit(Sqe::Timeout {
        user_data: 60,
        duration: Duration::from_millis(5),
    })
    .unwrap();
    let t_cqes = ring.submit_and_wait(1).unwrap();
    assert_eq!(t_cqes.len(), 1);
    assert_eq!(t_cqes[0].user_data, 60);
    assert!(matches!(t_cqes[0].result, CqeResult::Timeout));
}

#[test]
fn ring_enter_caps_unreaped_cqes_and_aborts_immediately_on_fuel_trap() {
    let kernel = Kernel::new(1);

    // 1. Submitting with cq_cap=0 repeatedly hits MAX_READY_GUEST_CQES -> RING_ELIMIT (-4).
    let mut flood = Module::default();
    add_ring_enter_import(&mut flood);
    flood.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    flood.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    flood.functions.push(1);
    flood.exports.push(Export {
        name: "flood".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = Vec::new();
    // Write 1 OP_TIMEOUT(0) SQE at mem[0..32]
    push_sqe_instrs(&mut body, 0, OP_TIMEOUT, Instr::I32Const(0), 0, 0, 0, 1);
    // Loop calling ring_enter(0, 1, 0, 0, 0) until rc < 0, return rc.
    body.extend([
        Instr::Loop(BlockType::Empty),
        Instr::I32Const(0),
        Instr::I32Const(1),
        Instr::I32Const(0),
        Instr::I32Const(0),
        Instr::I32Const(0),
        Instr::Call(0),
        Instr::LocalTee(0),
        Instr::I32Const(0),
        Instr::I32GeS,
        Instr::BrIf(0),
        Instr::End,
        Instr::LocalGet(0),
        Instr::End,
    ]);
    flood.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body,
    });
    let out = kernel
        .spawn(DomainSpec::new(compile(flood), "flood"))
        .unwrap()
        .join();
    assert_eq!(out.result, Ok(vec![Val::I32(RING_ELIMIT)]));

    // 2. Fuel exhaustion on SQE 0 aborts immediately without parking on SQE 1 (long timeout).
    let mut mid_fuel = Module::default();
    add_ring_enter_import(&mut mid_fuel);
    mid_fuel.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    mid_fuel.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    mid_fuel.functions.push(1);
    mid_fuel.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut mbody = Vec::new();
    // SQE 0: large OP_LOG exceeding tiny fuel budget
    push_sqe_instrs(&mut mbody, 5000, OP_LOG, Instr::I32Const(0), 0, 4096, 0, 1);
    // SQE 1: 60-second OP_TIMEOUT (would hang test if SQE 0 did not abort immediately!)
    push_sqe_instrs(
        &mut mbody,
        5032,
        OP_TIMEOUT,
        Instr::I32Const(0),
        0,
        0,
        60_000_000_000,
        2,
    );
    mbody.extend([
        Instr::I32Const(5000),
        Instr::I32Const(2),
        Instr::I32Const(6000),
        Instr::I32Const(2),
        Instr::I32Const(2),
        Instr::Call(0),
        Instr::End,
    ]);
    mid_fuel.codes.push(FuncBody {
        locals: vec![],
        body: mbody,
    });
    let mut fspec = DomainSpec::new(compile(mid_fuel), "run");
    fspec.caps.set_allow_log(true);
    fspec.config.fuel_budget = 10;
    let fout = kernel.spawn(fspec).unwrap().join();
    assert_eq!(fout.result, Err(Trap::OutOfFuel));
}

#[test]
fn completion_ring_try_reap_flushes_defer_taskrun_timer_and_handles_max_duration() {
    let mut ring = CompletionRing::new().expect("create CompletionRing");
    ring.submit(Sqe::Timeout {
        user_data: 1,
        duration: Duration::from_millis(5),
    })
    .unwrap();

    // Wait via external POSIX `poll()` on `as_raw_fd()`, then reap strictly via `try_reap()`.
    let mut pfd = libc::pollfd {
        fd: ring.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: Valid pointer to single `pollfd`.
    let ready = unsafe { libc::poll(&raw mut pfd, 1, 2000) };
    assert!(
        ready > 0,
        "CompletionRing fd must signal POLLIN on timer expiry"
    );
    let cqe = ring
        .try_reap()
        .expect("try_reap must flush DEFER_TASKRUN timer completion without livelock");
    assert_eq!(cqe.user_data, 1);
    assert!(matches!(cqe.result, CqeResult::Timeout));

    // Duration::MAX must clamp cleanly (no negative tv_sec / EINVAL deadlock) and cancel cleanly.
    ring.submit(Sqe::Timeout {
        user_data: 2,
        duration: Duration::MAX,
    })
    .unwrap();
    ring.submit(Sqe::Cancel {
        user_data: 3,
        target_user_data: 2,
    })
    .unwrap();
    let cqes = ring.submit_and_wait(2).unwrap();
    assert!(
        cqes.iter()
            .any(|c| c.user_data == 2 && matches!(c.result, CqeResult::Canceled))
    );

    // DomainHandle::join_timeout(Duration::MAX) must not panic on Instant overflow.
    let kernel = Kernel::new(1);
    let mut ok_mod = Module::default();
    ok_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    ok_mod.functions.push(0);
    ok_mod.exports.push(Export {
        name: "ok".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    ok_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(123), Instr::End],
    });
    let h = kernel
        .spawn(DomainSpec::new(compile(ok_mod), "ok"))
        .unwrap();
    let out = h.join_timeout(Duration::MAX).expect("join_timeout MAX");
    assert_eq!(out.result, Ok(vec![Val::I32(123)]));
}

#[test]
fn domain_log_sink_streams_live_and_enforces_quotas() {
    let kernel = Kernel::new(1);
    let mut m = Module::default();
    add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32, ValType::I32],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    m.functions.push(1);
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let mut body = vec![
        Instr::I32Const(0),
        Instr::I32Const(b'x' as i32),
        Instr::I32Const(3),
        Instr::MemoryFill(0),
    ];
    push_sqe_instrs(&mut body, 64, OP_LOG, Instr::I32Const(0), 0, 3, 0, 1);
    push_sqe_instrs(&mut body, 96, OP_LOG, Instr::I32Const(0), 0, 3, 0, 2);
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(2),
        Instr::I32Const(256),
        Instr::I32Const(2),
        Instr::I32Const(2),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::I32Const(272),
        Instr::I32Load(ma(8)),
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });

    let streamed = Arc::new(Mutex::new(Vec::new()));
    let streamed_cb = Arc::clone(&streamed);
    let mut spec = DomainSpec::new(compile(m), "run");
    spec.caps.set_allow_log(true);
    spec.max_log_entries = 1;
    spec.log_sink = Some(Arc::new(move |line: &str| {
        streamed_cb.lock().unwrap().push(line.to_owned());
    }));
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(
        out.result,
        Ok(vec![Val::I32(RING_OK), Val::I32(RING_ELIMIT)])
    );
    assert!(out.logs.is_empty(), "streamed logs must not double-buffer");
    assert_eq!(*streamed.lock().unwrap(), vec!["xxx".to_owned()]);
}

/// Minimal valid dynamic WASM binary:
///   (import "env" "memory" (memory 1))
///   (import "env" "add_ten" (func (param i32) (result i32)))
///   (func (export "entry") (param i32) (result i32)
///     ;; mem[0x204] = add_ten(mem[0x200] + param0)
///     i32.const 0x204
///     i32.const 0x200
///     i32.load
///     local.get 0
///     i32.add
///     call 0
///     local.tee 0
///     i32.store
///     local.get 0)
fn sample_dynamic_child_wasm() -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let push_sec = |dst: &mut Vec<u8>, id: u8, payload: &[u8]| {
        dst.push(id);
        dst.push(payload.len() as u8);
        dst.extend_from_slice(payload);
    };
    // Type 0: (i32) -> (i32)
    push_sec(&mut out, 1, &[1, 0x60, 1, 0x7f, 1, 0x7f]);
    // Imports: env.memory (min 1), env.add_ten (type 0)
    push_sec(
        &mut out,
        2,
        &[
            2, 3, b'e', b'n', b'v', 6, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, 1, 3, b'e',
            b'n', b'v', 7, b'a', b'd', b'd', b'_', b't', b'e', b'n', 0x00, 0,
        ],
    );
    // Func 1: type 0
    push_sec(&mut out, 3, &[1, 0]);
    // Export "entry" -> func 1
    push_sec(&mut out, 7, &[1, 5, b'e', b'n', b't', b'r', b'y', 0x00, 1]);
    // Code for func 1
    let body: &[u8] = &[
        0, // 0 local decls
        0x41, 0x84, 0x04, // i32.const 0x204
        0x41, 0x80, 0x04, // i32.const 0x200
        0x28, 0x02, 0x00, // i32.load align=2 off=0
        0x20, 0x00, // local.get 0
        0x6a, // i32.add
        0x10, 0x00, // call 0 (env.add_ten)
        0x22, 0x00, // local.tee 0
        0x36, 0x02, 0x00, // i32.store align=2 off=0
        0x20, 0x00, // local.get 0
        0x0b, // end
    ];
    let mut code_sec = vec![1, body.len() as u8];
    code_sec.extend_from_slice(body);
    push_sec(&mut out, 10, &code_sec);
    out
}

#[test]
fn dynamic_wasm_loader_capability_linking_unload_and_quotas() {
    use crate::binary::{DataMode, DataSegment, RefType, TableDef, TableType};

    let kernel = Kernel::new(2);
    let child_wasm = sample_dynamic_child_wasm();
    let child_len = child_wasm.len() as i32;

    // Build host-guest module that:
    //   - imports sho.ring_enter (func 0)
    //   - exports memory, __indirect_function_table, add_ten (func 1)
    //   - func 2 `run(mode: i32) -> i32`:
    //       mode 0: compile + instantiate + call_indirect(5) + check mem[0x204] + unload -> return result
    //       mode 1: compile + instantiate + unload + stale call_indirect -> traps UninitializedElement
    //       mode 2: attempt compile without CODE_LOAD -> returns RING_EPERM
    //       mode 3: compile malformed bytes -> returns RING_EINVAL
    //       mode 4: compile/instantiate/unload loop 4 times (verifies table slot recycling + quota)
    let mut m = Module::default();
    let _ring_fn = add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // type 1
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(2),
        },
    });
    m.tables.push(TableDef {
        ty: TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits::new(0, Some(8)),
        },
        init: None,
    });
    m.functions.extend([1, 1]); // func 1 = add_ten, func 2 = run
    m.exports.extend([
        Export {
            name: "memory".to_owned(),
            kind: ExportKind::Memory,
            index: 0,
        },
        Export {
            name: "__indirect_function_table".to_owned(),
            kind: ExportKind::Table,
            index: 0,
        },
        Export {
            name: "add_ten".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        },
        Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        },
    ]);
    // Place valid child WASM at 0x1000, malformed bytes at 0x2000, initial i32(30) at 0x200.
    m.data.extend([
        DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x1000), Instr::End],
            },
            data: child_wasm,
        },
        DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x2000), Instr::End],
            },
            data: vec![0xde, 0xad, 0xbe, 0xef],
        },
        DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(0x200), Instr::End],
            },
            data: 30i32.to_le_bytes().to_vec(),
        },
    ]);

    // Func 1: add_ten(x) -> x + 10
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(10),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // Func 2: run(mode: i32) -> i32
    // Locals: 0=mode, 1=mod_id, 2=slot_idx, 3=ret, 4=iter
    let mut body = Vec::new();
    // mode == 3: malformed compile -> return CQE.status
    body.extend([
        Instr::LocalGet(0),
        Instr::I32Const(3),
        Instr::I32Eq,
        Instr::If(BlockType::Empty),
    ]);
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_COMPILE,
        Instr::I32Const(0),
        0x2000,
        4,
        0,
        10,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::Return,
        Instr::End,
    ]);

    // mode == 4: loop 4 times compile -> instantiate -> call_indirect(1) -> unload
    body.extend([
        Instr::LocalGet(0),
        Instr::I32Const(4),
        Instr::I32Eq,
        Instr::If(BlockType::Empty),
        Instr::I32Const(4),
        Instr::LocalSet(4),
        Instr::Loop(BlockType::Empty),
    ]);
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_COMPILE,
        Instr::I32Const(0),
        0x1000,
        child_len,
        0,
        20,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::I32Const(0),
        Instr::I32Ne,
        Instr::If(BlockType::Empty),
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::Return,
        Instr::End,
        Instr::I32Const(256),
        Instr::I32Load(ma(12)),
        Instr::LocalSet(1),
    ]);
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_INSTANTIATE,
        Instr::LocalGet(1),
        0,
        0,
        0,
        21,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(12)),
        Instr::LocalSet(2),
        // call_indirect(1, slot) -> writes 30+1+10=41
        Instr::I32Const(1),
        Instr::LocalGet(2),
        Instr::CallIndirect {
            type_idx: 1,
            table_idx: 0,
        },
        Instr::LocalSet(3),
    ]);
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_UNLOAD,
        Instr::LocalGet(1),
        0,
        0,
        0,
        22,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::LocalGet(4),
        Instr::I32Const(1),
        Instr::I32Sub,
        Instr::LocalTee(4),
        Instr::BrIf(0),
        Instr::End, // loop
        Instr::LocalGet(3),
        Instr::Return,
        Instr::End, // if mode == 4
    ]);

    // Modes 0, 1, 2: compile valid child WASM
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_COMPILE,
        Instr::I32Const(0),
        0x1000,
        child_len,
        0,
        1,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(8)), // status
        Instr::I32Const(0),
        Instr::I32Ne,
        Instr::If(BlockType::Empty),
        Instr::I32Const(256),
        Instr::I32Load(ma(8)),
        Instr::Return,
        Instr::End,
        Instr::I32Const(256),
        Instr::I32Load(ma(12)), // aux = mod_id
        Instr::LocalSet(1),
    ]);
    // Instantiate with output buffer at 0x300 (len=4)
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_INSTANTIATE,
        Instr::LocalGet(1),
        0x300,
        4,
        0,
        2,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(0x300),
        Instr::I32Load(ma(0)),
        Instr::LocalSet(2), // slot_idx
        // Invoke dynamically loaded native code: 30 + 5 + 10 = 45
        Instr::I32Const(5),
        Instr::LocalGet(2),
        Instr::CallIndirect {
            type_idx: 1,
            table_idx: 0,
        },
        Instr::LocalSet(3),
    ]);
    // Unload module (clears slot to null)
    push_sqe_instrs(
        &mut body,
        64,
        OP_MODULE_UNLOAD,
        Instr::LocalGet(1),
        0,
        0,
        0,
        3,
    );
    body.extend([
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        // If mode == 1, call stale slot -> MUST trap UninitializedElement
        Instr::LocalGet(0),
        Instr::I32Const(1),
        Instr::I32Eq,
        Instr::If(BlockType::Empty),
        Instr::I32Const(1),
        Instr::LocalGet(2),
        Instr::CallIndirect {
            type_idx: 1,
            table_idx: 0,
        },
        Instr::Return,
        Instr::End,
        // Return ret + mem[0x204] (45 + 45 = 90)
        Instr::LocalGet(3),
        Instr::I32Const(0x204),
        Instr::I32Load(ma(0)),
        Instr::I32Add,
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32; 4],
        body,
    });
    let compiled = compile(m);

    // 1. Default-deny: without `allow_code_load`, OP_MODULE_COMPILE returns RING_EPERM.
    let mut spec_denied = DomainSpec::new(Arc::clone(&compiled), "run");
    spec_denied.args = vec![Val::I32(2)];
    assert_eq!(
        kernel.spawn(spec_denied).unwrap().join().result,
        Ok(vec![Val::I32(RING_EPERM)])
    );

    // 2. Authorized compile -> instantiate -> native call_indirect -> shared mem & callback -> unload.
    let mut spec_ok = DomainSpec::new(Arc::clone(&compiled), "run");
    spec_ok.args = vec![Val::I32(0)];
    spec_ok.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec_ok).unwrap().join().result,
        Ok(vec![Val::I32(90)])
    );

    // 3. Stale call_indirect after OP_MODULE_UNLOAD traps cleanly with UninitializedElement.
    let mut spec_stale = DomainSpec::new(Arc::clone(&compiled), "run");
    spec_stale.args = vec![Val::I32(1)];
    spec_stale.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec_stale).unwrap().join().result,
        Err(Trap::UninitializedElement)
    );

    // 4. Malformed WASM binary returns RING_EINVAL cleanly without trapping domain.
    let mut spec_bad = DomainSpec::new(Arc::clone(&compiled), "run");
    spec_bad.args = vec![Val::I32(3)];
    spec_bad.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec_bad).unwrap().join().result,
        Ok(vec![Val::I32(RING_EINVAL)])
    );

    // 5. Repeated compile/instantiate/unload recycles table slots and enforces cumulative code quota.
    let mut spec_loop = DomainSpec::new(Arc::clone(&compiled), "run");
    spec_loop.args = vec![Val::I32(4)];
    spec_loop.caps.set_allow_code_load(true);
    spec_loop.max_dynamic_modules = 1; // only 1 active at a time, unloaded each iteration!
    assert_eq!(
        kernel.spawn(spec_loop).unwrap().join().result,
        Ok(vec![Val::I32(41)])
    );

    // 6. Tight cumulative native code quota rejects excess compilation with RING_ELIMIT.
    let mut spec_quota = DomainSpec::new(compiled, "run");
    spec_quota.args = vec![Val::I32(4)];
    spec_quota.caps.set_allow_code_load(true);
    spec_quota.max_dynamic_code_bytes = 64; // too small for even 1 compiled module
    assert_eq!(
        kernel.spawn(spec_quota).unwrap().join().result,
        Ok(vec![Val::I32(RING_ELIMIT)])
    );
}

#[test]
fn dynamic_wasm_start_preserves_trap_frame_and_enforces_mapped_quotas() {
    let kernel = Kernel::new(1);

    // Child A: valid module with a `start` function that writes 77 into mem[0x300].
    // Type 0: () -> ()
    // Import 0: "env"."memory" (min 1)
    // Func 0: start -> i32.const 0x300; i32.const 77; i32.store 0
    let child_with_start: Vec<u8> = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00,
        0x00, // type 0: () -> ()
        0x02, 0x0f, 0x01, // import section
        0x03, b'e', b'n', b'v', 0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, 0x01, 0x03,
        0x02, 0x01, 0x00, // func 0: type 0
        0x08, 0x01, 0x00, // start section: func 0
        0x0a, 0x0d, 0x01, 0x0b, 0x00, // code: 0 locals
        0x41, 0x80, 0x06, // i32.const 0x300 (768)
        0x41, 0xcd, 0x00, // i32.const 77
        0x36, 0x02, 0x00, // i32.store align=2 offset=0
        0x0b,
    ];

    // Child B: `start` spins in an infinite loop -> must unwind outer domain with OutOfFuel.
    let child_spin_start: Vec<u8> = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00, 0x08, 0x01, 0x00, // start func 0
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40, // loop
        0x0c, 0x00, // br 0
        0x0b, // end loop
        0x0b,
    ];

    // Child C: minimal empty 8-byte `(module)` (0 code bytes, still charges >= 4096 mapped bytes).
    let child_empty: Vec<u8> = b"\0asm\x01\x00\x00\x00".to_vec();

    // Build host guest module accepting `mode: i32`:
    //   0 = compile + instantiate child_with_start, verify mem[0x300]==77, then OOB load -> MemoryOutOfBounds
    //   1 = compile + instantiate child_with_start, then `unreachable` -> Unreachable
    //   2 = compile + instantiate child_spin_start -> OutOfFuel
    //   3 = compile child_empty 3 times under max_dynamic_code_bytes = 8192 -> 3rd returns RING_ELIMIT
    use crate::binary::{DataMode, DataSegment, Limits, MemType};
    let mut m = Module::default();
    add_ring_enter_import(&mut m);
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // type 1
    m.functions.push(1);
    m.memories.push(MemType {
        limits: Limits {
            min: 1,
            max: Some(2),
            is_64: false,
        },
    });
    m.exports.push(Export {
        name: "memory".to_owned(),
        kind: ExportKind::Memory,
        index: 0,
    });
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.data.push(DataSegment {
        mode: DataMode::Active {
            mem_idx: 0,
            offset: vec![Instr::I32Const(0x1000), Instr::End],
        },
        data: child_with_start.clone(),
    });
    m.data.push(DataSegment {
        mode: DataMode::Active {
            mem_idx: 0,
            offset: vec![Instr::I32Const(0x2000), Instr::End],
        },
        data: child_spin_start.clone(),
    });
    m.data.push(DataSegment {
        mode: DataMode::Active {
            mem_idx: 0,
            offset: vec![Instr::I32Const(0x3000), Instr::End],
        },
        data: child_empty.clone(),
    });

    let mut body = Vec::new();
    // mode == 3: compile empty module 3 times, return 3rd status.
    body.extend([
        Instr::LocalGet(0),
        Instr::I32Const(3),
        Instr::I32Eq,
        Instr::If(BlockType::Empty),
        Instr::I32Const(0),
        Instr::LocalSet(1), // i = 0
        Instr::Loop(BlockType::Empty),
    ]);
    push_sqe_instrs(
        &mut body,
        0,
        OP_MODULE_COMPILE,
        Instr::I32Const(0),
        0x3000,
        child_empty.len() as i32,
        0,
        10,
    );
    body.extend([
        Instr::I32Const(0),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256 + 8),
        Instr::I32Load(ma(0)),
        Instr::LocalTee(2),
        Instr::I32Const(0),
        Instr::I32LtS,
        Instr::If(BlockType::Empty),
        Instr::LocalGet(2),
        Instr::Return,
        Instr::End,
        Instr::LocalGet(1),
        Instr::I32Const(1),
        Instr::I32Add,
        Instr::LocalTee(1),
        Instr::I32Const(3),
        Instr::I32LtU,
        Instr::BrIf(0),
        Instr::End,
        Instr::I32Const(0),
        Instr::Return,
        Instr::End,
    ]);

    // Select child ptr/len: mode == 2 -> child_spin_start, else child_with_start
    body.extend([
        Instr::LocalGet(0),
        Instr::I32Const(2),
        Instr::I32Eq,
        Instr::If(BlockType::Empty),
        Instr::I32Const(0x2000),
        Instr::LocalSet(1),
        Instr::I32Const(child_spin_start.len() as i32),
        Instr::LocalSet(2),
        Instr::Else,
        Instr::I32Const(0x1000),
        Instr::LocalSet(1),
        Instr::I32Const(child_with_start.len() as i32),
        Instr::LocalSet(2),
        Instr::End,
    ]);

    // Compile selected child (write ptr & len dynamically into SQE at 0)
    push_sqe_instrs(
        &mut body,
        0,
        OP_MODULE_COMPILE,
        Instr::I32Const(0),
        0,
        0,
        0,
        1,
    );
    body.extend([
        Instr::I32Const(8),
        Instr::LocalGet(1),
        Instr::I32Store(ma(0)),
        Instr::I32Const(12),
        Instr::LocalGet(2),
        Instr::I32Store(ma(0)),
        Instr::I32Const(0),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256 + 12),
        Instr::I32Load(ma(0)),
        Instr::LocalSet(3), // mod_id
    ]);

    // Instantiate child (runs `start` re-entrantly!)
    push_sqe_instrs(
        &mut body,
        0,
        OP_MODULE_INSTANTIATE,
        Instr::LocalGet(3),
        0,
        0,
        0,
        2,
    );
    body.extend([
        Instr::I32Const(0),
        Instr::I32Const(1),
        Instr::I32Const(256),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        // Verify `start` ran (mem[0x300] == 77)
        Instr::I32Const(0x300),
        Instr::I32Load(ma(0)),
        Instr::I32Const(77),
        Instr::I32Ne,
        Instr::If(BlockType::Empty),
        Instr::I32Const(-99),
        Instr::Return,
        Instr::End,
        // mode == 0 -> hardware SIGSEGV OOB load (proves outer TrapFrame still active!)
        Instr::LocalGet(0),
        Instr::I32Eqz,
        Instr::If(BlockType::Empty),
        Instr::I32Const(0x20000), // beyond 1-page memory
        Instr::I32Load(ma(0)),
        Instr::Return,
        Instr::End,
        // mode == 1 -> software trap (`unreachable`)
        Instr::Unreachable,
        Instr::End,
    ]);

    m.codes.push(FuncBody {
        locals: vec![ValType::I32; 4],
        body,
    });
    let compiled = compile(m);

    // 1. Hardware SIGSEGV after re-entrant `start` recovers cleanly as MemoryOutOfBounds!
    let mut s0 = DomainSpec::new(Arc::clone(&compiled), "run");
    s0.args = vec![Val::I32(0)];
    s0.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(s0).unwrap().join().result,
        Err(Trap::MemoryOutOfBounds)
    );

    // 2. Software trap after re-entrant `start` unwinds cleanly as Unreachable!
    let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
    s1.args = vec![Val::I32(1)];
    s1.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(s1).unwrap().join().result,
        Err(Trap::Unreachable)
    );

    // 3. Re-entrant `start` spinning infinitely unwinds cleanly as OutOfFuel!
    let mut s2 = DomainSpec::new(Arc::clone(&compiled), "run");
    s2.args = vec![Val::I32(2)];
    s2.caps.set_allow_code_load(true);
    s2.config.fuel_budget = 50_000;
    assert_eq!(
        kernel.spawn(s2).unwrap().join().result,
        Err(Trap::OutOfFuel)
    );

    // 4. Empty 0-byte-code modules still charge 4096 mapped bytes each against code quota.
    let mut s3 = DomainSpec::new(compiled, "run");
    s3.args = vec![Val::I32(3)];
    s3.caps.set_allow_code_load(true);
    s3.max_dynamic_code_bytes = 8192; // fits 2 pages, 3rd hits RING_ELIMIT
    let outcome = kernel.spawn(s3).unwrap().join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(RING_ELIMIT)]));
    assert_eq!(outcome.stats.dynamic_compiles, 2);
    assert!(outcome.stats.dynamic_wasm_bytes > 0);
    assert!(outcome.stats.fuel_consumed > 0);
}

#[test]
fn linked_modules_share_store_and_fuel_with_isolated_memories_and_ordered_start() {
    let kernel = Kernel::new(1);

    // Library A ("lib_a"): own 1-page memory, `start` writes 10 to mem[0],
    // exports `get_a() -> i32`, `set_a(i32)`, and `spin()`.
    let mut lib_a = Module::default();
    lib_a.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    })); // 0: () -> ()
    lib_a.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 1: () -> i32
    lib_a.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![],
    })); // 2: (i32) -> ()
    lib_a.functions = vec![0, 1, 2, 0];
    lib_a.memories.push(MemType {
        limits: Limits {
            min: 1,
            max: Some(1),
            is_64: false,
        },
    });
    lib_a.start = Some(0);
    lib_a.exports.push(Export {
        name: "get_a".into(),
        kind: ExportKind::Func,
        index: 1,
    });
    lib_a.exports.push(Export {
        name: "set_a".into(),
        kind: ExportKind::Func,
        index: 2,
    });
    lib_a.exports.push(Export {
        name: "spin".into(),
        kind: ExportKind::Func,
        index: 3,
    });
    // fn 0 (start): mem[0] = 10
    lib_a.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Const(10),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });
    // fn 1 (get_a): return mem[0]
    lib_a.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });
    // fn 2 (set_a): mem[0] = param 0
    lib_a.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::LocalGet(0),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });
    // fn 3 (spin): infinite loop to verify shared fuel metering
    lib_a.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::Br(0),
            Instr::End,
            Instr::End,
        ],
    });
    let compiled_a = compile(lib_a);

    // Library B ("lib_b"): imports lib_a.get_a and lib_a.set_a; `start`
    // multiplies lib_a's mem[0] by 3 (10 -> 30), proving lib_a.start ran
    // before lib_b.start. Exports `read_b() -> i32` reading its own mem[0].
    let mut lib_b = Module::default();
    lib_b.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 0: () -> i32
    lib_b.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![],
    })); // 1: (i32) -> ()
    lib_b.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    })); // 2: () -> ()
    lib_b.imports.push(Import {
        module: "lib_a".into(),
        name: "get_a".into(),
        desc: ImportDesc::Func(0),
    }); // func 0
    lib_b.imports.push(Import {
        module: "lib_a".into(),
        name: "set_a".into(),
        desc: ImportDesc::Func(1),
    }); // func 1
    lib_b.functions = vec![2, 0]; // func 2 (start), func 3 (read_b)
    lib_b.memories.push(MemType {
        limits: Limits {
            min: 1,
            max: Some(1),
            is_64: false,
        },
    });
    lib_b.start = Some(2);
    lib_b.exports.push(Export {
        name: "read_b".into(),
        kind: ExportKind::Func,
        index: 3,
    });
    // func 2 (start): lib_a.set_a(lib_a.get_a() * 3); own mem[0] = 7
    lib_b.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Call(0),
            Instr::I32Const(3),
            Instr::I32Mul,
            Instr::Call(1),
            Instr::I32Const(0),
            Instr::I32Const(7),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });
    // func 3 (read_b): return own mem[0]
    lib_b.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });
    let compiled_b = compile(lib_b);

    // Primary module: own 1-page memory, imports lib_a.{get_a, set_a, spin}
    // and lib_b.read_b. `start` writes 5 to its own mem[0] and adds 2 to lib_a (30 -> 32).
    // `run(mode)`:
    //   mode == 0 -> returns own_mem[0] + lib_b.read_b() + lib_a.get_a() = 5 + 7 + 32 = 44
    //   mode == 1 -> calls lib_a.spin()
    let mut primary = Module::default();
    primary.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 0: () -> i32
    primary.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![],
    })); // 1: (i32) -> ()
    primary.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    })); // 2: () -> ()
    primary.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 3: (i32) -> i32
    primary.imports.push(Import {
        module: "lib_a".into(),
        name: "get_a".into(),
        desc: ImportDesc::Func(0),
    }); // 0
    primary.imports.push(Import {
        module: "lib_a".into(),
        name: "set_a".into(),
        desc: ImportDesc::Func(1),
    }); // 1
    primary.imports.push(Import {
        module: "lib_a".into(),
        name: "spin".into(),
        desc: ImportDesc::Func(2),
    }); // 2
    primary.imports.push(Import {
        module: "lib_b".into(),
        name: "read_b".into(),
        desc: ImportDesc::Func(0),
    }); // 3
    primary.functions = vec![2, 3]; // 4 = start, 5 = run
    primary.memories.push(MemType {
        limits: Limits {
            min: 1,
            max: Some(1),
            is_64: false,
        },
    });
    primary.start = Some(4);
    primary.exports.push(Export {
        name: "run".into(),
        kind: ExportKind::Func,
        index: 5,
    });
    // func 4 (start): own mem[0] = 5; lib_a.set_a(lib_a.get_a() + 2)
    primary.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Const(5),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::Call(0),
            Instr::I32Const(2),
            Instr::I32Add,
            Instr::Call(1),
            Instr::End,
        ],
    });
    // func 5 (run)
    primary.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::If(BlockType::Empty),
            Instr::Call(2),
            Instr::End,
            Instr::I32Const(0),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::Call(3),
            Instr::I32Add,
            Instr::Call(0),
            Instr::I32Add,
            Instr::End,
        ],
    });
    let compiled_primary = compile(primary);

    // 1. Happy path: ordered `start` + 3 separate linear memories at offset 0.
    let mut spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
        .with_linked_module("lib_a", Arc::clone(&compiled_a))
        .with_linked_module("lib_b", Arc::clone(&compiled_b));
    spec.args = vec![Val::I32(0)];
    let outcome = kernel.spawn(spec).unwrap().join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(44)]));

    // 2. Shared fuel budget: infinite loop inside linked library traps OutOfFuel.
    let mut fuel_spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
        .with_linked_module("lib_a", Arc::clone(&compiled_a))
        .with_linked_module("lib_b", Arc::clone(&compiled_b));
    fuel_spec.args = vec![Val::I32(1)];
    fuel_spec.config.fuel_budget = 2_000;
    let fuel_outcome = kernel.spawn(fuel_spec).unwrap().join();
    assert_eq!(fuel_outcome.result, Err(Trap::OutOfFuel));

    // 3. Reserved module name "sho" is rejected explicitly.
    let bad_name_spec = DomainSpec::new(Arc::clone(&compiled_primary), "run")
        .with_linked_module("sho", Arc::clone(&compiled_a));
    assert!(matches!(
        kernel.spawn(bad_name_spec),
        Err(LinkError::ReservedModuleName(ref name)) if name == "sho"
    ));

    // 4. Missing linked library fails fast with LinkError::MissingImport.
    let missing_spec = DomainSpec::new(compiled_primary, "run");
    assert!(matches!(
        kernel.spawn(missing_spec),
        Err(LinkError::MissingImport { ref module, .. }) if module == "lib_a"
    ));
}

#[test]
fn ring_enter_op_clock_now_writes_utc_epoch_ms_and_validates_bounds() {
    let kernel = Kernel::new(1);
    let mut m = Module::default();
    let ring_fn = add_ring_enter_import(&mut m);
    let run_ty = m.types.len() as u32;
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32], // (ptr, len) -> status
        results: vec![ValType::I64],
    }));
    m.functions.push(run_ty);
    m.memories.push(MemType {
        limits: Limits {
            min: 1,
            max: Some(1),
            is_64: false,
        },
    });
    m.exports.push(Export {
        name: "memory".to_owned(),
        kind: ExportKind::Memory,
        index: 0,
    });
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    // SQE at 0..32, CQE at 64..80, timestamp written to (local0, local1)
    let mut body = Vec::new();
    push_sqe_instrs_with_ptr_len(
        &mut body,
        0,
        OP_CLOCK_NOW,
        Instr::I32Const(0),
        Instr::LocalGet(0),
        Instr::LocalGet(1),
        0,
        77,
    );
    body.extend([
        Instr::I32Const(0),
        Instr::I32Const(1),
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(1),
        Instr::Call(ring_fn),
        Instr::Drop,
        // If CQE status == 0, load i64 from local0; else return status as i64.
        Instr::I32Const(64 + 8),
        Instr::I32Load(MemArg {
            align: 2,
            offset: 0,
            mem_idx: 0,
        }),
        Instr::I32Eqz,
        Instr::If(BlockType::Val(ValType::I64)),
        Instr::LocalGet(0),
        Instr::I64Load(MemArg {
            align: 3,
            offset: 0,
            mem_idx: 0,
        }),
        Instr::Else,
        Instr::I32Const(64 + 8),
        Instr::I32Load(MemArg {
            align: 2,
            offset: 0,
            mem_idx: 0,
        }),
        Instr::I64ExtendI32S,
        Instr::End,
        Instr::End,
    ]);
    m.codes.push(FuncBody {
        locals: vec![],
        body,
    });
    let compiled = compile(m);

    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let mut ok_spec = DomainSpec::new(Arc::clone(&compiled), "run");
    ok_spec.args = vec![Val::I32(128), Val::I32(8)];
    let outcome = kernel.spawn(ok_spec).unwrap().join();
    let after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let Val::I64(ts) = outcome.result.unwrap()[0] else {
        panic!("expected i64");
    };
    assert!(
        ts >= before - 10 && ts <= after + 10,
        "ts={ts} before={before} after={after}"
    );

    // Short buffer returns RING_EINVAL.
    let mut short_spec = DomainSpec::new(Arc::clone(&compiled), "run");
    short_spec.args = vec![Val::I32(128), Val::I32(4)];
    assert_eq!(
        kernel.spawn(short_spec).unwrap().join().result.unwrap(),
        vec![Val::I64(i64::from(RING_EINVAL))]
    );

    // Out-of-bounds buffer returns RING_EFAULT.
    let mut oob_spec = DomainSpec::new(compiled, "run");
    oob_spec.args = vec![Val::I32(65532), Val::I32(8)];
    assert_eq!(
        kernel.spawn(oob_spec).unwrap().join().result.unwrap(),
        vec![Val::I64(i64::from(RING_EFAULT))]
    );
}

#[allow(clippy::too_many_arguments)]
fn push_sqe_instrs_with_ptr_len(
    body: &mut Vec<Instr>,
    sqe_addr: u32,
    opcode: u16,
    handle: Instr,
    ptr: Instr,
    len: Instr,
    arg: u64,
    user_data: u64,
) {
    body.extend([
        Instr::I32Const(sqe_addr as i32),
        Instr::I32Const(i32::from(opcode)),
        Instr::I32Store(MemArg {
            align: 2,
            offset: 0,
            mem_idx: 0,
        }),
        Instr::I32Const(sqe_addr as i32),
        handle,
        Instr::I32Store(MemArg {
            align: 2,
            offset: 4,
            mem_idx: 0,
        }),
        Instr::I32Const(sqe_addr as i32),
        ptr,
        Instr::I32Store(MemArg {
            align: 2,
            offset: 8,
            mem_idx: 0,
        }),
        Instr::I32Const(sqe_addr as i32),
        len,
        Instr::I32Store(MemArg {
            align: 2,
            offset: 12,
            mem_idx: 0,
        }),
        Instr::I32Const(sqe_addr as i32),
        Instr::I64Const(arg as i64),
        Instr::I64Store(MemArg {
            align: 3,
            offset: 16,
            mem_idx: 0,
        }),
        Instr::I32Const(sqe_addr as i32),
        Instr::I64Const(user_data as i64),
        Instr::I64Store(MemArg {
            align: 3,
            offset: 24,
            mem_idx: 0,
        }),
    ]);
}

fn wat_bytes(src: &str) -> Vec<u8> {
    let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
    let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
    wat.encode().expect("encode wat")
}

#[test]
fn domain_spec_dynamic_instance_caps_are_configurable() {
    let kernel = Kernel::new(1);
    let child_wasm =
        wat_bytes(r#"(module (func (export "id") (param i32) (result i32) (local.get 0)))"#);
    let child_len = child_wasm.len() as i32;
    let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

    // Guest: compile child once, then attempt `count` OP_MODULE_INSTANTIATE calls.
    // Returns the CQE status of the last attempt.
    let host_wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 0 16 funcref)
          (data (i32.const 0x1000) "{child_hex}")
          (func (export "run") (param $count i32) (result i32)
            (local $mod_id i32)
            (local $i i32)
            (local $status i32)
            ;; SQE @ 0x100: OP_MODULE_COMPILE(ptr=0x1000, len=child_len)
            (i32.store (i32.const 0x100) (i32.const {OP_MODULE_COMPILE}))
            (i32.store (i32.const 0x104) (i32.const 0))
            (i32.store (i32.const 0x108) (i32.const 0x1000))
            (i32.store (i32.const 0x10c) (i32.const {child_len}))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (local.set $mod_id (i32.load (i32.const 0x20c)))
            (loop $lp
              (i32.store (i32.const 0x100) (i32.const {OP_MODULE_INSTANTIATE}))
              (i32.store (i32.const 0x104) (local.get $mod_id))
              (i32.store (i32.const 0x108) (i32.const 0))
              (i32.store (i32.const 0x10c) (i32.const 0))
              (i64.store (i32.const 0x110) (i64.const 0))
              (i64.store (i32.const 0x118) (i64.const 2))
              (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
              (local.set $status (i32.load (i32.const 0x208)))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $lp (i32.lt_u (local.get $i) (local.get $count)))
            )
            (local.get $status)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();

    // Cap of 2 rejects the 3rd instantiation with RING_ELIMIT.
    let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
    s1.caps.set_allow_code_load(true);
    s1.max_dynamic_instances = 2;
    s1.args = vec![Val::I32(3)];
    assert_eq!(
        kernel.spawn(s1).unwrap().join().result.unwrap(),
        vec![Val::I32(RING_ELIMIT)]
    );

    // Cap of 5 allows 3 instantiations.
    let mut s2 = DomainSpec::new(Arc::clone(&compiled), "run");
    s2.caps.set_allow_code_load(true);
    s2.max_dynamic_instances = 5;
    s2.args = vec![Val::I32(3)];
    assert_eq!(
        kernel.spawn(s2).unwrap().join().result.unwrap(),
        vec![Val::I32(RING_OK)]
    );

    // Byte cap of 0 rejects even the 1st instantiation with RING_ELIMIT.
    let mut s3 = DomainSpec::new(compiled, "run");
    s3.caps.set_allow_code_load(true);
    s3.max_dynamic_instance_bytes = 0;
    s3.args = vec![Val::I32(1)];
    assert_eq!(
        kernel.spawn(s3).unwrap().join().result.unwrap(),
        vec![Val::I32(RING_ELIMIT)]
    );
}

#[test]
fn op_module_call_handles_arbitrary_signatures_externref_funcref_traps_and_limits() {
    let kernel = Kernel::new(1);
    let child_wasm = wat_bytes(
        r#"(module
          (func $mix (export "mix")
            (param $a i32) (param $b i64) (param $c f32) (param $d f64)
            (param $e externref) (param $f funcref)
            (result externref i64 funcref)
            (local.get $e)
            (i64.add
              (i64.add (i64.extend_i32_s (local.get $a)) (local.get $b))
              (i64.add (i64.trunc_f32_s (local.get $c)) (i64.trunc_f64_s (local.get $d))))
            (local.get $f)
          )
          (func (export "boom") (unreachable))
          (func (export "spin") (loop $l (br $l)))
          (func (export "three") (result i32 i32 i32)
            (i32.const 1) (i32.const 2) (i32.const 3))
        )"#,
    );
    let child_len = child_wasm.len() as i32;
    let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

    // Guest helper exercises all modes:
    // mode 0: default-deny OP_MODULE_CALL without allow_code_load -> RING_EPERM
    // mode 1: full multi-type + externref + funcref round-trip, null refs,
    //         buffer-too-small check, caught trap + recovery, and unload -> RING_ENOENT
    // mode 2: OutOfFuel propagation inside OP_MODULE_CALL callee
    let host_wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 0 16 funcref)
          (data (i32.const 0x2000) "{child_hex}")

          (func $submit (param $op i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func (export "run") (param $mode i32) (result i32)
            (local $mod_id i32)
            (local $slot_mix i32)
            (local $slot_boom i32)
            (local $slot_spin i32)
            (local $slot_three i32)
            (local $st i32)

            ;; mode 0: direct OP_MODULE_CALL without capability
            (if (i32.eq (local.get $mode) (i32.const 0))
              (then
                (i32.store (i32.const 0x400) (i32.const 0))
                (i32.store (i32.const 0x404) (i32.const 0))
                (return (call $submit (i32.const {OP_MODULE_CALL}) (i32.const 0) (i32.const 0x400) (i32.const 8)))
              )
            )

            ;; Compile + instantiate child (4 exported functions -> slots at 0x300)
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0x2000) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -100))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))

            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 16)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -101))))
            (local.set $slot_mix (i32.load (i32.const 0x300)))
            (local.set $slot_boom (i32.load (i32.const 0x304)))
            (local.set $slot_spin (i32.load (i32.const 0x308)))
            (local.set $slot_three (i32.load (i32.const 0x30c)))

            ;; mode 2: OutOfFuel inside spin()
            (if (i32.eq (local.get $mode) (i32.const 2))
              (then
                (i32.store (i32.const 0x400) (i32.const 0))
                (i32.store (i32.const 0x404) (i32.const 0))
                (return (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_spin) (i32.const 0x400) (i32.const 8)))
              )
            )

            ;; 1) Call mix(10, 20, 3.0, 4.0, externref(0x1122334455667788), funcref(slot_mix))
            ;; Buffer at 0x400, len = 8 + 6*16 = 104
            (i32.store (i32.const 0x400) (i32.const 6))
            (i32.store (i32.const 0x404) (i32.const 0))
            ;; arg 0: i32(10)
            (i64.store (i32.const 0x408) (i64.const {MODULE_CALL_TAG_I32}))
            (i64.store (i32.const 0x410) (i64.const 10))
            ;; arg 1: i64(20)
            (i64.store (i32.const 0x418) (i64.const {MODULE_CALL_TAG_I64}))
            (i64.store (i32.const 0x420) (i64.const 20))
            ;; arg 2: f32(3.0) = 0x40400000
            (i64.store (i32.const 0x428) (i64.const {MODULE_CALL_TAG_F32}))
            (i64.store (i32.const 0x430) (i64.const 0x40400000))
            ;; arg 3: f64(4.0) = 0x4010000000000000
            (i64.store (i32.const 0x438) (i64.const {MODULE_CALL_TAG_F64}))
            (i64.store (i32.const 0x440) (i64.const 0x4010000000000000))
            ;; arg 4: externref(Some(0x1122334455667788)) -> tag=4, flags=1 -> 0x0104
            (i64.store (i32.const 0x448) (i64.const 0x0104))
            (i64.store (i32.const 0x450) (i64.const 0x1122334455667788))
            ;; arg 5: funcref(Some(slot_mix)) -> tag=5, flags=1 -> 0x0105
            (i64.store (i32.const 0x458) (i64.const 0x0105))
            (i64.store (i32.const 0x460) (i64.extend_i32_u (local.get $slot_mix)))

            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_mix) (i32.const 0x400) (i32.const 104)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -102))))
            ;; aux == 3 results
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 3)) (then (return (i32.const -103))))
            ;; res 0: externref Some(0x1122334455667788)
            (if (i64.ne (i64.load (i32.const 0x408)) (i64.const 0x0104)) (then (return (i32.const -104))))
            (if (i64.ne (i64.load (i32.const 0x410)) (i64.const 0x1122334455667788)) (then (return (i32.const -105))))
            ;; res 1: i64(10 + 20 + 3 + 4 = 37)
            (if (i64.ne (i64.load (i32.const 0x418)) (i64.const {MODULE_CALL_TAG_I64})) (then (return (i32.const -106))))
            (if (i64.ne (i64.load (i32.const 0x420)) (i64.const 37)) (then (return (i32.const -107))))
            ;; res 2: funcref Some(slot_mix)
            (if (i64.ne (i64.load (i32.const 0x428)) (i64.const 0x0105)) (then (return (i32.const -108))))
            (if (i64.ne (i64.load (i32.const 0x430)) (i64.extend_i32_u (local.get $slot_mix))) (then (return (i32.const -109))))

            ;; 2) Buffer-too-small check on three() -> RING_EBUFFER_TOO_SMALL, aux = 56
            (i32.store (i32.const 0x400) (i32.const 0))
            (i32.store (i32.const 0x404) (i32.const 0))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_three) (i32.const 0x400) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_EBUFFER_TOO_SMALL})) (then (return (i32.const -110))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 56)) (then (return (i32.const -111))))

            ;; 3) Caught trap on boom() -> RING_ETRAP, aux = TrapCode::Unreachable (1)
            (i32.store (i32.const 0x400) (i32.const 0))
            (i32.store (i32.const 0x404) (i32.const 0))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_boom) (i32.const 0x400) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_ETRAP})) (then (return (i32.const -112))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -113))))

            ;; 4) Caller survived trap: call mix with null externref & null funcref
            (i32.store (i32.const 0x400) (i32.const 6))
            (i32.store (i32.const 0x404) (i32.const 0))
            (i64.store (i32.const 0x408) (i64.const {MODULE_CALL_TAG_I32}))
            (i64.store (i32.const 0x410) (i64.const 1))
            (i64.store (i32.const 0x418) (i64.const {MODULE_CALL_TAG_I64}))
            (i64.store (i32.const 0x420) (i64.const 2))
            (i64.store (i32.const 0x428) (i64.const {MODULE_CALL_TAG_F32}))
            (i64.store (i32.const 0x430) (i64.const 0))
            (i64.store (i32.const 0x438) (i64.const {MODULE_CALL_TAG_F64}))
            (i64.store (i32.const 0x440) (i64.const 0))
            (i64.store (i32.const 0x448) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
            (i64.store (i32.const 0x450) (i64.const 0))
            (i64.store (i32.const 0x458) (i64.const {MODULE_CALL_TAG_FUNCREF}))
            (i64.store (i32.const 0x460) (i64.const 0))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_mix) (i32.const 0x400) (i32.const 104)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -114))))
            (if (i64.ne (i64.load (i32.const 0x408)) (i64.const {MODULE_CALL_TAG_EXTERNREF})) (then (return (i32.const -115))))
            (if (i64.ne (i64.load (i32.const 0x428)) (i64.const {MODULE_CALL_TAG_FUNCREF})) (then (return (i32.const -116))))

            ;; 5) Unload module -> calling unloaded slot returns RING_ENOENT
            (local.set $st (call $submit (i32.const {OP_MODULE_UNLOAD}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -117))))
            (i32.store (i32.const 0x400) (i32.const 0))
            (i32.store (i32.const 0x404) (i32.const 0))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot_three) (i32.const 0x400) (i32.const 56)))
            (if (i32.ne (local.get $st) (i32.const {RING_ENOENT})) (then (return (i32.const -118))))

            (i32.const 42)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();

    // Mode 0: default-deny without allow_code_load
    let mut s0 = DomainSpec::new(Arc::clone(&compiled), "run");
    s0.args = vec![Val::I32(0)];
    assert_eq!(
        kernel.spawn(s0).unwrap().join().result.unwrap(),
        vec![Val::I32(RING_EPERM)]
    );

    // Mode 1: full success across all checks
    let mut s1 = DomainSpec::new(Arc::clone(&compiled), "run");
    s1.caps.set_allow_code_load(true);
    s1.args = vec![Val::I32(1)];
    assert_eq!(
        kernel.spawn(s1).unwrap().join().result.unwrap(),
        vec![Val::I32(42)]
    );

    // Mode 2: OutOfFuel inside spin() propagates out of OP_MODULE_CALL
    let mut s2 = DomainSpec::new(compiled, "run");
    s2.caps.set_allow_code_load(true);
    s2.config.fuel_budget = 2_000;
    s2.args = vec![Val::I32(2)];
    assert_eq!(
        kernel.spawn(s2).unwrap().join().result,
        Err(Trap::OutOfFuel)
    );
}

#[test]
fn op_module_instantiate_no_env_isolates_untrusted_wasm_and_funcref_cache_is_o1() {
    let kernel = Kernel::new(1);
    let evil_wasm = wat_bytes(
        r#"(module
          (import "env" "memory" (memory 1))
          (func (export "peek") (result i32) (i32.load (i32.const 0)))
        )"#,
    );
    let evil_len = evil_wasm.len() as i32;
    let evil_hex: String = evil_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

    let fnret_wasm = wat_bytes(
        r#"(module
          (func $inner (result i32) (i32.const 7))
          (elem declare func $inner)
          (func (export "get_fn") (result funcref) (ref.func $inner))
        )"#,
    );
    let fnret_len = fnret_wasm.len() as i32;
    let fnret_hex: String = fnret_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

    let host_wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 0 16 funcref)
          (data (i32.const 0x2000) "{evil_hex}")
          (data (i32.const 0x3000) "{fnret_hex}")

          (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (local.get $flags))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func (export "run") (result i32)
            (local $mod_evil i32)
            (local $mod_fn i32)
            (local $slot_get_fn i32)
            (local $first_slot i64)
            (local $i i32)
            (local $st i32)

            ;; 1) Evil module importing env.memory fails under MODULE_INSTANTIATE_NO_ENV
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x2000) (i32.const {evil_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_evil (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const {MODULE_INSTANTIATE_NO_ENV}) (local.get $mod_evil) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -2))))

            ;; Unknown flags still rejected with RING_EINVAL
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 2) (local.get $mod_evil) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -3))))

            ;; 2) Self-contained module succeeds under MODULE_INSTANTIATE_NO_ENV and
            ;;    returning an internal funcref 500x reuses the same O(1) cached slot
            ;;    without exceeding table max (16).
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x3000) (i32.const {fnret_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
            (local.set $mod_fn (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const {MODULE_INSTANTIATE_NO_ENV}) (local.get $mod_fn) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -5))))
            (local.set $slot_get_fn (i32.load (i32.const 0x300)))

            (loop $lp
              (i32.store (i32.const 0x400) (i32.const 0))
              (i32.store (i32.const 0x404) (i32.const 0))
              (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (i32.const 0) (local.get $slot_get_fn) (i32.const 0x400) (i32.const 24)))
              (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
              (if (i32.eqz (local.get $i))
                (then (local.set $first_slot (i64.load (i32.const 0x410))))
                (else
                  (if (i64.ne (i64.load (i32.const 0x410)) (local.get $first_slot))
                    (then (return (i32.const -7)))
                  )
                )
              )
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $lp (i32.lt_u (local.get $i) (i32.const 500)))
            )
            (i32.const 99)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();
    let mut spec = DomainSpec::new(compiled, "run");
    spec.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec).unwrap().join().result.unwrap(),
        vec![Val::I32(99)]
    );
}

#[test]
fn op_module_call_gc_quota_arg_boxing_error_restores_safepoints() {
    let kernel = Kernel::new(1);
    let child_wasm = wat_bytes(
        r#"(module
          (func (export "id") (param externref) (result externref) (local.get 0))
        )"#,
    );
    let child_len = child_wasm.len() as i32;
    let child_hex: String = child_wasm.iter().map(|b| format!("\\{b:02x}")).collect();

    // Caller holds a live WasmGC struct across an OP_MODULE_CALL whose externref
    // arg-boxing hits `max_gc_objects = 1`, verifying safepoints are restored and
    // the caller's live GC struct remains intact after the caught RING_ETRAP.
    let host_wat = format!(
        r#"(module
          (type $box (struct (field i32)))
          (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 0 8 funcref)
          (data (i32.const 0x2000) "{child_hex}")

          (func $submit (param $op i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func (export "run") (result i32)
            (local $live (ref $box))
            (local $mod_id i32)
            (local $slot i32)
            (local $st i32)
            ;; Allocate the single allowed GC object in caller's live frame
            (local.set $live (struct.new $box (i32.const 777)))
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0x2000) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $slot (i32.load (i32.const 0x300)))

            ;; Pass non-null externref -> boxing fails max_gc_objects=1 -> RING_ETRAP
            (i32.store (i32.const 0x400) (i32.const 1))
            (i32.store (i32.const 0x404) (i32.const 0))
            (i64.store (i32.const 0x408) (i64.const 0x0104))
            (i64.store (i32.const 0x410) (i64.const 123))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (local.get $slot) (i32.const 0x400) (i32.const 24)))
            (if (i32.ne (local.get $st) (i32.const {RING_ETRAP})) (then (return (i32.const -3))))

            ;; Caller's live GC struct survived intact!
            (struct.get $box 0 (local.get $live))
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&host_wat)).unwrap();
    let mut spec = DomainSpec::new(compiled, "run");
    spec.caps.set_allow_code_load(true);
    spec.config.max_gc_objects = 1;
    assert_eq!(
        kernel.spawn(spec).unwrap().join().result.unwrap(),
        vec![Val::I32(777)]
    );
}

#[test]
fn wasm_ctl_default_deny_and_host_resource_lifecycle() {
    let kernel = Kernel::new(1);
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 0 8 funcref)

          (func $ctl (param $subop i32) (param $handle i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store (i32.const 0x100) (i32.or (i32.const {OP_WASM_CTL}) (i32.shl (local.get $subop) (i32.const 16))))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (local.get $arg))
            (i64.store (i32.const 0x118) (i64.const 11))
            (drop (call $ring (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func (export "run_denied") (result i32)
            (i32.store (i32.const 0x300) (i32.const 1))
            (i32.store (i32.const 0x304) (i32.const 0))
            (i32.store (i32.const 0x308) (i32.const 0))
            (call $ctl (i32.const {WASM_CTL_MEM_NEW}) (i32.const 0) (i32.const 0x300) (i32.const 12) (i64.const 0))
          )

          (func (export "run_ok") (result i32)
            (local $mem i32)
            (local $tbl i32)
            (local $glb i32)
            (local $st i32)

            ;; Unknown sub-op -> RING_EINVAL
            (local.set $st (call $ctl (i32.const 99) (i32.const 0) (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -1))))

            ;; Memory: new(1, max=2), write 4 bytes, read back, grow(1) -> old=1, size=2
            (i32.store (i32.const 0x300) (i32.const 1))
            (i32.store (i32.const 0x304) (i32.const 1))
            (i32.store (i32.const 0x308) (i32.const 2))
            (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_NEW}) (i32.const 0) (i32.const 0x300) (i32.const 12) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $mem (i32.load (i32.const 0x20c)))

            (i32.store (i32.const 0x320) (i32.const 0x12345678))
            (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_WRITE}) (local.get $mem) (i32.const 0x320) (i32.const 4) (i64.const 16)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))

            (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_READ}) (local.get $mem) (i32.const 0x330) (i32.const 4) (i64.const 16)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x330)) (i32.const 0x12345678)) (then (return (i32.const -5))))

            (i32.store (i32.const 0x340) (i32.const 1))
            (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_GROW}) (local.get $mem) (i32.const 0x340) (i32.const 4) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -7))))

            (local.set $st (call $ctl (i32.const {WASM_CTL_MEM_SIZE}) (local.get $mem) (i32.const 0) (i32.const 0) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -8))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 2)) (then (return (i32.const -9))))

            ;; Reject non-zero upper tag bytes in WASM_CTL_TABLE_NEW -> RING_EINVAL
            (i32.store (i32.const 0x400) (i32.const 0x00010004))
            (i32.store (i32.const 0x404) (i32.const 1))
            (i32.store (i32.const 0x408) (i32.const 0))
            (i32.store (i32.const 0x40c) (i32.const 0))
            (i64.store (i32.const 0x410) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
            (i64.store (i32.const 0x418) (i64.const 0))
            (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_NEW}) (i32.const 0) (i32.const 0x400) (i32.const 32) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -20))))

            ;; Table(externref, initial=1, max=3, init=null), set externref(77), get, grow(2)
            (i32.store (i32.const 0x400) (i32.const {MODULE_CALL_TAG_EXTERNREF}))
            (i32.store (i32.const 0x404) (i32.const 1))
            (i32.store (i32.const 0x408) (i32.const 1))
            (i32.store (i32.const 0x40c) (i32.const 3))
            (i64.store (i32.const 0x410) (i64.const {MODULE_CALL_TAG_EXTERNREF}))
            (i64.store (i32.const 0x418) (i64.const 0))
            (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_NEW}) (i32.const 0) (i32.const 0x400) (i32.const 32) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -10))))
            (local.set $tbl (i32.load (i32.const 0x20c)))

            ;; Reject sqe.arg >= 2^32 in WASM_CTL_TABLE_GET -> RING_EINVAL
            (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_GET}) (local.get $tbl) (i32.const 0x430) (i32.const 16) (i64.const 0x100000000)))
            (if (i32.ne (local.get $st) (i32.const {RING_EINVAL})) (then (return (i32.const -21))))

            (i64.store (i32.const 0x420) (i64.const 0x0104)) ;; tag=4 (externref), flags=1 (non-null)
            (i64.store (i32.const 0x428) (i64.const 77))
            (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_SET}) (local.get $tbl) (i32.const 0x420) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -11))))

            (local.set $st (call $ctl (i32.const {WASM_CTL_TABLE_GET}) (local.get $tbl) (i32.const 0x430) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -12))))
            (if (i64.ne (i64.load (i32.const 0x438)) (i64.const 77)) (then (return (i32.const -13))))

            ;; WASM_CTL_EXTERNREF_LIVE_IDS must see externref id 77 alive in $tbl
            (local.set $st (call $ctl (i32.const {WASM_CTL_EXTERNREF_LIVE_IDS}) (i32.const 0) (i32.const 0x500) (i32.const 64) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -14))))
            (if (i32.ne (i32.load (i32.const 0x500)) (i32.const 1)) (then (return (i32.const -15))))
            (if (i64.ne (i64.load (i32.const 0x508)) (i64.const 77)) (then (return (i32.const -16))))

            ;; Global(i32, mutable=true, init=10), set=42, get=42
            (i32.store (i32.const 0x440) (i32.const {MODULE_CALL_TAG_I32}))
            (i32.store (i32.const 0x444) (i32.const 1))
            (i64.store (i32.const 0x448) (i64.const 0))
            (i64.store (i32.const 0x450) (i64.const 10))
            (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_NEW}) (i32.const 0) (i32.const 0x440) (i32.const 24) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -17))))
            (local.set $glb (i32.load (i32.const 0x20c)))

            (i64.store (i32.const 0x460) (i64.const 0))
            (i64.store (i32.const 0x468) (i64.const 42))
            (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_SET}) (local.get $glb) (i32.const 0x460) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -18))))

            (local.set $st (call $ctl (i32.const {WASM_CTL_GLOBAL_GET}) (local.get $glb) (i32.const 0x470) (i32.const 16) (i64.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -19))))
            (i32.wrap_i64 (i64.load (i32.const 0x478)))
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();

    // Default-deny without allow_code_load
    let spec_denied = DomainSpec::new(Arc::clone(&compiled), "run_denied");
    assert_eq!(
        kernel.spawn(spec_denied).unwrap().join().result.unwrap(),
        vec![Val::I32(RING_EPERM)]
    );

    // Full lifecycle with allow_code_load
    let mut spec_ok = DomainSpec::new(compiled, "run_ok");
    spec_ok.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec_ok).unwrap().join().result.unwrap(),
        vec![Val::I32(42)]
    );
}

#[test]
fn module_instantiate_rolls_back_quota_on_buffer_and_fault_errors() {
    let kernel = Kernel::new(1);
    let child_wasm = wat_bytes(
        r#"(module
            (func (export "f1") (result i32) (i32.const 11))
            (func (export "f2") (result i32) (i32.const 22))
        )"#,
    );
    let child_hex = child_wasm
        .iter()
        .map(|b| format!("\\{b:02x}"))
        .collect::<String>();
    let child_len = child_wasm.len();

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 1 funcref)
          (data (i32.const 0x600) "{child_hex}")
          (func $submit (param $op i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (i32.const 0))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (result i32)
            (local $mod_id i32)
            (local $st i32)
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))

            ;; 1. Too-small output buffer (4 bytes for 2 exports = 8 bytes needed) must NOT burn instance quota.
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_EBUFFER_TOO_SMALL})) (then (return (i32.const -2))))

            ;; 2. Out-of-bounds output buffer must NOT burn instance quota.
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0xfff00) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_EFAULT})) (then (return (i32.const -3))))

            ;; 3. Valid instantiation must now succeed even with max_dynamic_instances = 1.
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))

            ;; 4. A second instantiation must now hit RING_ELIMIT.
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (local.get $mod_id) (i32.const 0x300) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_ELIMIT})) (then (return (i32.const -5))))
            (i32.const 1)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(compiled, "run");
    spec.caps.set_allow_code_load(true);
    spec.max_dynamic_instances = 1;
    assert_eq!(
        kernel.spawn(spec).unwrap().join().result.unwrap(),
        vec![Val::I32(1)]
    );
}

#[test]
fn dynamic_module_cranelift_tier_up_and_direct_optimize() {
    let kernel = Kernel::new(1);
    let child_wasm = wat_bytes(
        r#"(module
            (import "env" "add_bias" (func $add_bias (param i32) (result i32)))
            (func (export "sum_to") (param $n i32) (result i32)
              (local $i i32)
              (local $acc i32)
              (loop $lp
                (local.set $acc (i32.add (local.get $acc) (local.get $i)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br_if $lp (i32.le_s (local.get $i) (local.get $n)))
              )
              (call $add_bias (local.get $acc))
            )
            (func (export "div_zero") (param $a i32) (param $b i32) (result i32)
              (i32.div_s (local.get $a) (local.get $b))
            )
        )"#,
    );
    let child_hex = child_wasm
        .iter()
        .map(|b| format!("\\{b:02x}"))
        .collect::<String>();
    let child_len = child_wasm.len();

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 1 funcref)
          (type $sig1 (func (param i32) (result i32)))
          (type $sig2 (func (param i32 i32) (result i32)))
          (data (i32.const 0x600) "{child_hex}")
          (func (export "add_bias") (param $x i32) (result i32)
            (i32.add (local.get $x) (i32.const 7))
          )
          (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (local.get $flags))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (result i32)
            (local $mod_id i32)
            (local $mod2_id i32)
            (local $slot0 i32)
            (local $slot1 i32)
            (local $slot2 i32)
            (local $st i32)

            ;; 1. Compile as T1 and instantiate into __indirect_function_table.
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))

            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod_id) (i32.const 0x300) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $slot0 (i32.load (i32.const 0x300)))
            (local.set $slot1 (i32.load (i32.const 0x304)))

            ;; Call while T1: sum(0..=10) + 7 = 62
            (if (i32.ne (call_indirect (type $sig1) (i32.const 10) (local.get $slot0)) (i32.const 62))
              (then (return (i32.const -3))))

            ;; 2. Promote live module in-place to Cranelift Tier-2.
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -5))))

            ;; Idempotent second optimize returns RING_OK + aux=1.
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))

            ;; Call upgraded Cranelift code through the SAME table slot!
            (if (i32.ne (call_indirect (type $sig1) (i32.const 100) (local.get $slot0)) (i32.const 5057))
              (then (return (i32.const -7))))

            ;; Trap recovery after tier-up via OP_MODULE_CALL on div_zero(10, 0).
            (i32.store (i32.const 0x400) (i32.const 2))
            (i32.store (i32.const 0x404) (i32.const 0))
            (i64.store (i32.const 0x408) (i64.const 0))
            (i64.store (i32.const 0x410) (i64.const 10))
            (i64.store (i32.const 0x418) (i64.const 0))
            (i64.store (i32.const 0x420) (i64.const 0))
            (local.set $st (call $submit (i32.const {OP_MODULE_CALL}) (i32.const 0) (local.get $slot1) (i32.const 0x400) (i32.const 40)))
            (if (i32.ne (local.get $st) (i32.const {RING_ETRAP})) (then (return (i32.const -8))))

            ;; 3. Direct MODULE_COMPILE_OPTIMIZE compile + instantiate.
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const {MODULE_COMPILE_OPTIMIZE}) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -9))))
            (local.set $mod2_id (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod2_id) (i32.const 0x310) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -10))))
            (local.set $slot2 (i32.load (i32.const 0x310)))
            (if (i32.ne (call_indirect (type $sig1) (i32.const 20) (local.get $slot2)) (i32.const 217))
              (then (return (i32.const -11))))

            ;; 4. Unload upgraded module cleanly.
            (local.set $st (call $submit (i32.const {OP_MODULE_UNLOAD}) (i32.const 0) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -12))))
            (i32.const 42)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes_optimized_with_config(
        &wat_bytes(&wat),
        CompileConfig::default(),
    )
    .unwrap();
    let mut spec = DomainSpec::new(compiled, "run");
    spec.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec).unwrap().join().result.unwrap(),
        vec![Val::I32(42)]
    );
}

#[test]
fn dynamic_module_async_background_tier_up_and_safepoint_install() {
    let kernel = Kernel::new(1);
    let child_wasm = wat_bytes(
        r#"(module
            (import "env" "add_bias" (func $add_bias (param i32) (result i32)))
            (func (export "sum_to") (param $n i32) (result i32)
              (local $i i32)
              (local $acc i32)
              (loop $lp
                (local.set $acc (i32.add (local.get $acc) (local.get $i)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br_if $lp (i32.le_s (local.get $i) (local.get $n)))
              )
              (call $add_bias (local.get $acc))
            )
        )"#,
    );
    let child_hex = child_wasm
        .iter()
        .map(|b| format!("\\{b:02x}"))
        .collect::<String>();
    let child_len = child_wasm.len();

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 1 funcref)
          (type $sig1 (func (param i32) (result i32)))
          (data (i32.const 0x600) "{child_hex}")
          (func (export "add_bias") (param $x i32) (result i32)
            (i32.add (local.get $x) (i32.const 7))
          )
          (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (local.get $flags))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (result i32)
            (local $mod_id i32)
            (local $mod2_id i32)
            (local $mod3_id i32)
            (local $slot0 i32)
            (local $slot2 i32)
            (local $st i32)
            (local $aux i32)
            (local $spins i32)

            ;; 1. Compile + instantiate mod1 as T1, enqueue async background Tier-2.
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))

            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod_id) (i32.const 0x300) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $slot0 (i32.load (i32.const 0x300)))

            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))
            (local.set $aux (i32.load (i32.const 0x20c)))
            (if (i32.and (i32.ne (local.get $aux) (i32.const 2)) (i32.ne (local.get $aux) (i32.const 1)))
              (then (return (i32.const -4))))

            ;; Second async request while in-flight is idempotent (returns aux=2 or 1).
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -5))))

            ;; Run work until background Tier-2 finishes and auto-installs on safepoint.
            (loop $wait
              (if (i32.ne (call_indirect (type $sig1) (i32.const 50) (local.get $slot0)) (i32.const 1282))
                (then (return (i32.const -6))))
              (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
              (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -7))))
              (local.set $aux (i32.load (i32.const 0x20c)))
              (if (i32.ne (local.get $aux) (i32.const 1))
                (then
                  (local.set $spins (i32.add (local.get $spins) (i32.const 1)))
                  (if (i32.gt_u (local.get $spins) (i32.const 50000)) (then (return (i32.const -8))))
                  (br $wait)
                )
              )
            )

            ;; 2. Enqueue async on mod2, then immediately join via sync WASM_CTL_OPTIMIZE_MODULE.
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -9))))
            (local.set $mod2_id (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod2_id) (i32.const 0x304) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -10))))
            (local.set $slot2 (i32.load (i32.const 0x304)))
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod2_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -11))))
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE}) (local.get $mod2_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -12))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 1)) (then (return (i32.const -13))))
            (if (i32.ne (call_indirect (type $sig1) (i32.const 20) (local.get $slot2)) (i32.const 217))
              (then (return (i32.const -14))))

            ;; 3. Enqueue async on mod3 and immediately unload while in-flight.
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -15))))
            (local.set $mod3_id (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod3_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -16))))
            (local.set $st (call $submit (i32.const {OP_MODULE_UNLOAD}) (i32.const 0) (local.get $mod3_id) (i32.const 0) (i32.const 0)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -17))))

            (i32.const 99)
          )
        )"#
    );
    let compiled = CompiledModule::from_bytes_optimized_with_config(
        &wat_bytes(&wat),
        CompileConfig::default(),
    )
    .unwrap();
    let mut spec = DomainSpec::new(compiled, "run");
    spec.caps.set_allow_code_load(true);
    spec.config.fuel_slice = 200;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(99)]));
    assert!(
        out.stats.dynamic_bg_compiles >= 1,
        "expected >= 1 bg compile, got {}",
        out.stats.dynamic_bg_compiles
    );
}

#[test]
fn kernel_domain_hot_loop_osr_and_opt_out() {
    let kernel = Kernel::new(1);
    let wat = r#"
    (module
      (func (export "run") (param $n i64) (result i64)
        (local $i i64) (local $s i64)
        (loop $lp
          (local.set $s (i64.add (local.get $s) (local.get $i)))
          (local.set $i (i64.add (local.get $i) (i64.const 1)))
          (br_if $lp (i64.lt_u (local.get $i) (local.get $n)))
        )
        (local.get $s)
      )
    )"#;
    let t1 = CompiledModule::from_bytes(&wat_bytes(wat)).unwrap();
    let n = 40_000_000i64;
    let expected = n * (n - 1) / 2;

    // Default DomainSpec has background_osr enabled.
    let mut spec_on = DomainSpec::new(Arc::clone(&t1), "run");
    spec_on.args = vec![Val::I64(n)];
    spec_on.config.fuel_slice = 50_000;
    spec_on.config.osr_fuel_threshold = 50_000;
    let out_on = kernel.spawn(spec_on).unwrap().join();
    assert_eq!(out_on.result, Ok(vec![Val::I64(expected)]));
    assert!(
        out_on.stats.osr_entries >= 1,
        "expected OSR entry on hot kernel domain loop, got {}",
        out_on.stats.osr_entries
    );

    // Explicit opt-out disables OSR cleanly.
    let mut spec_off = DomainSpec::new(t1, "run").with_background_osr(false);
    spec_off.args = vec![Val::I64(1_000_000)];
    spec_off.config.fuel_slice = 50_000;
    spec_off.config.osr_fuel_threshold = 50_000;
    let out_off = kernel.spawn(spec_off).unwrap().join();
    assert_eq!(out_off.result, Ok(vec![Val::I64(1_000_000 * 999_999 / 2)]));
    assert_eq!(out_off.stats.osr_entries, 0);
}

#[test]
fn osr_shares_domain_code_quota_and_syncs_entry_compiled_for_reinstantiation() {
    let kernel = Kernel::new(1);
    // Multi-function child so OSR triggers both an OSR entry AND module auto-upgrade.
    let child_wasm = wat_bytes(
        r#"(module
            (func (export "spin") (param $n i32) (result i32)
              (local $i i32) (local $s i32)
              (loop $lp
                (local.set $s (i32.add (local.get $s) (local.get $i)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br_if $lp (i32.lt_s (local.get $i) (local.get $n)))
              )
              (local.get $s)
            )
            (func (export "inc") (param i32) (result i32)
              (i32.add (local.get 0) (i32.const 1))
            )
        )"#,
    );
    let child_hex = child_wasm
        .iter()
        .map(|b| format!("\\{b:02x}"))
        .collect::<String>();
    let child_len = child_wasm.len();

    // 1. Tight `max_dynamic_code_bytes` (1 page = 4 KiB): compiling child consumes
    //    the full 4 KiB page budget, so OSR cannot map extra code above the cap.
    let wat_tight = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 1 funcref)
          (type $sig1 (func (param i32) (result i32)))
          (data (i32.const 0x600) "{child_hex}")
          (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (local.get $flags))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $iters i32) (result i32)
            (local $mod_id i32)
            (local $slot0 i32)
            (local $slot2 i32)
            (local $st i32)
            (local.set $st (call $submit (i32.const {OP_MODULE_COMPILE}) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const {child_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -1))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod_id) (i32.const 0x300) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -2))))
            (local.set $slot0 (i32.load (i32.const 0x300)))
            (drop (call_indirect (type $sig1) (local.get $iters) (local.get $slot0)))
            ;; Call WASM_CTL_OPTIMIZE_MODULE_ASYNC and instantiate a second copy.
            (drop (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_OPTIMIZE_MODULE_ASYNC}) (local.get $mod_id) (i32.const 0) (i32.const 0)))
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod_id) (i32.const 0x310) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -3))))
            (local.set $slot2 (i32.load (i32.const 0x310)))
            (call_indirect (type $sig1) (i32.const 10) (local.get $slot2))
          )
        )"#
    );
    let host_mod = CompiledModule::from_bytes_optimized_with_config(
        &wat_bytes(&wat_tight),
        CompileConfig::default(),
    )
    .unwrap();

    // Tight 4 KiB budget: T1 compile uses the sole 4 KiB page, so OSR cannot map extra code.
    let mut spec_tight = DomainSpec::new(Arc::clone(&host_mod), "run");
    spec_tight.args = vec![Val::I32(20_000_000)];
    spec_tight.caps.set_allow_code_load(true);
    spec_tight.max_dynamic_code_bytes = 4096;
    spec_tight.config.fuel_slice = 20_000;
    spec_tight.config.osr_fuel_threshold = 20_000;
    let out_tight = kernel.spawn(spec_tight).unwrap().join();
    assert_eq!(out_tight.result, Ok(vec![Val::I32(45)]));
    assert_eq!(
        out_tight.stats.osr_entries, 0,
        "OSR must respect the domain's shared max_dynamic_code_bytes budget"
    );

    // Generous budget: OSR + module auto-upgrade runs, optimize syncs `entry.compiled`,
    // and the second instantiation executes cleanly. Use a larger iteration count so
    // background Cranelift OSR compilation reliably completes even under heavy CI/test load.
    let mut spec_ok = DomainSpec::new(host_mod, "run");
    spec_ok.args = vec![Val::I32(100_000_000)];
    spec_ok.caps.set_allow_code_load(true);
    spec_ok.config.fuel_slice = 20_000;
    spec_ok.config.osr_fuel_threshold = 20_000;
    let out_ok = kernel.spawn(spec_ok).unwrap().join();
    assert_eq!(out_ok.result, Ok(vec![Val::I32(45)]));
    assert!(out_ok.stats.osr_entries >= 1);
}

#[test]
fn wasm_ctl_load_precompiled_returns_metadata_and_instantiates_linked_to_caller() {
    let kernel = Kernel::new(1);
    let child_wat = r#"
        (module
          (import "env" "memory" (memory 1))
          (import "env" "host_add" (func $host_add (param i32 i32) (result i32)))
          (func (export "f0") (param $off i32) (param $x i32) (result i32)
            (call $host_add (i32.load (local.get $off)) (local.get $x))
          )
          (func (export "f1") (param $off i32) (param $x i32) (result i32)
            (i32.add (local.get $off) (local.get $x))
          )
        )
    "#;
    let precompiled = CompiledModule::from_bytes_optimized_with_config(
        &wat_bytes(child_wat),
        CompileConfig::default(),
    )
    .unwrap();
    static META: &[u8] = b"SJSM_TEST_METADATA_PAYLOAD";
    let meta_len = META.len();

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (table (export "__indirect_function_table") 1 funcref)
          (type $sig (func (param i32 i32) (result i32)))
          (func (export "host_add") (param i32 i32) (result i32)
            (i32.add (local.get 0) (local.get 1))
          )
          (func $submit (param $op i32) (param $flags i32) (param $handle i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store16 (i32.const 0x100) (local.get $op))
            (i32.store16 (i32.const 0x102) (local.get $flags))
            (i32.store (i32.const 0x104) (local.get $handle))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (result i32)
            (local $st i32)
            (local $mod_id i32)
            (local $slot0 i32)
            (local $slot1 i32)

            ;; Missing bundle ID returns RING_ENOENT.
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_LOAD_PRECOMPILED}) (i32.const 99) (i32.const 0x400) (i32.const 64)))
            (if (i32.ne (local.get $st) (i32.const {RING_ENOENT})) (then (return (i32.const -1))))

            ;; Undersized buffer returns RING_EBUFFER_TOO_SMALL with exact meta length in aux.
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_LOAD_PRECOMPILED}) (i32.const 3) (i32.const 0x400) (i32.const 4)))
            (if (i32.ne (local.get $st) (i32.const {RING_EBUFFER_TOO_SMALL})) (then (return (i32.const -2))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const {meta_len})) (then (return (i32.const -3))))

            ;; Full load copies metadata and returns mod_id in aux.
            (local.set $st (call $submit (i32.const {OP_WASM_CTL}) (i32.const {WASM_CTL_LOAD_PRECOMPILED}) (i32.const 3) (i32.const 0x400) (i32.const {meta_len})))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -4))))
            (local.set $mod_id (i32.load (i32.const 0x20c)))
            ;; Verify first 4 bytes of copied metadata ("SJSM" = 0x4d534a53).
            (if (i32.ne (i32.load (i32.const 0x400)) (i32.const 0x4d534a53)) (then (return (i32.const -5))))

            ;; Instantiate linked to caller env (memory + host_add) and call both exports.
            (local.set $st (call $submit (i32.const {OP_MODULE_INSTANTIATE}) (i32.const 0) (local.get $mod_id) (i32.const 0x300) (i32.const 8)))
            (if (i32.ne (local.get $st) (i32.const {RING_OK})) (then (return (i32.const -6))))
            (local.set $slot0 (i32.load (i32.const 0x300)))
            (local.set $slot1 (i32.load (i32.const 0x304)))

            (i32.store (i32.const 0x500) (i32.const 30))
            (if (i32.ne (call_indirect (type $sig) (i32.const 0x500) (i32.const 12) (local.get $slot0)) (i32.const 42))
              (then (return (i32.const -7))))
            (if (i32.ne (call_indirect (type $sig) (i32.const 7) (i32.const 8) (local.get $slot1)) (i32.const 15))
              (then (return (i32.const -8))))
            (i32.const 100)
          )
        )"#
    );
    let host_mod = CompiledModule::from_bytes_optimized_with_config(
        &wat_bytes(&wat),
        CompileConfig::default(),
    )
    .unwrap();
    let mut spec = DomainSpec::new(host_mod, "run").with_precompiled_module(3, precompiled, META);
    spec.caps.set_allow_code_load(true);
    assert_eq!(
        kernel.spawn(spec).unwrap().join().result.unwrap(),
        vec![Val::I32(100)]
    );
}

#[test]
fn cranelift_trapped_leaf_loop_cannot_bypass_fuel_metering() {
    // Leaf loop burns N iterations then traps via `unreachable`, `div/0`, or OOB load.
    let wat = r#"
        (module
          (memory 1)
          (func (export "spin_unreachable") (param $n i32) (result i32)
            (local $i i32)
            (loop $l
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $l (i32.lt_s (local.get $i) (local.get $n)))
            )
            (unreachable)
          )
          (func (export "spin_div0") (param $n i32) (result i32)
            (local $i i32)
            (loop $l
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $l (i32.lt_s (local.get $i) (local.get $n)))
            )
            (i32.div_s (local.get $i) (i32.const 0))
          )
          (func (export "spin_oob") (param $n i32) (result i32)
            (local $i i32)
            (loop $l
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $l (i32.lt_s (local.get $i) (local.get $n)))
            )
            (i32.load (i32.const 0x20000))
          )
        )
    "#;
    let compiled =
        CompiledModule::from_bytes_optimized_with_config(&wat_bytes(wat), CompileConfig::default())
            .unwrap();
    let cfg = InstanceConfig {
        fuel_budget: 20_000,
        ..InstanceConfig::default()
    };
    let mut inst = Instance::instantiate(compiled, &Imports::new(), cfg).unwrap();

    // 1. `unreachable` flushes exact fuel right before trapping.
    assert_eq!(
        inst.call("spin_unreachable", &[Val::I32(5_000)]),
        Err(LinkError::Trap(Trap::Unreachable))
    );
    let after_unreach = inst.fuel_consumed();
    assert!(
        (4_990..=5_050).contains(&after_unreach),
        "expected ~5000 fuel charged on unreachable leaf loop, got {after_unreach}"
    );

    // 2. `div/0` flushes exact fuel right before dividing.
    assert_eq!(
        inst.call("spin_div0", &[Val::I32(3_000)]),
        Err(LinkError::Trap(Trap::IntegerDivideByZero))
    );
    let after_div = inst.fuel_consumed();
    assert!(
        after_div >= after_unreach + 2_990 && after_div < 15_000,
        "expected ~3000 additional fuel charged on div/0 leaf loop, got {after_div}"
    );

    // 3. OOB `memory.load` SIGSEGV forfeits the active uncharged slice cleanly.
    assert_eq!(
        inst.call("spin_oob", &[Val::I32(1_000)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    assert_eq!(inst.fuel_consumed(), 20_000);
}

#[test]
fn timeout_cancel_reclaims_active_timers() {
    let kernel = Kernel::new(2);
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (func (export "run") (result i32)
            ;; SQE 0 @ 0x100: OP_TIMEOUT 60s (user_data=77)
            (i32.store (i32.const 0x100) (i32.const {OP_TIMEOUT}))
            (i32.store (i32.const 0x104) (i32.const 0))
            (i32.store (i32.const 0x108) (i32.const 0))
            (i32.store (i32.const 0x10c) (i32.const 0))
            (i64.store (i32.const 0x110) (i64.const 60000000000))
            (i64.store (i32.const 0x118) (i64.const 77))

            ;; SQE 1 @ 0x120: OP_TIMEOUT 1ms (user_data=76) so ring_enter blocks and arms both timers.
            (i32.store (i32.const 0x120) (i32.const {OP_TIMEOUT}))
            (i32.store (i32.const 0x124) (i32.const 0))
            (i32.store (i32.const 0x128) (i32.const 0))
            (i32.store (i32.const 0x12c) (i32.const 0))
            (i64.store (i32.const 0x130) (i64.const 1000000))
            (i64.store (i32.const 0x138) (i64.const 76))

            (if (i32.ne (call $ring_enter (i32.const 0x100) (i32.const 2) (i32.const 0x200) (i32.const 4) (i32.const 1)) (i32.const 1))
              (then (return (i32.const -1))))
            (if (i64.ne (i64.load (i32.const 0x200)) (i64.const 76))
              (then (return (i32.const -2))))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_OK}))
              (then (return (i32.const -3))))

            ;; Cancel the armed 60s timer (user_data=77) via OP_CANCEL (user_data=78).
            (i32.store (i32.const 0x100) (i32.const {OP_CANCEL}))
            (i64.store (i32.const 0x110) (i64.const 77))
            (i64.store (i32.const 0x118) (i64.const 78))
            (if (i32.ne (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 2)) (i32.const 2))
              (then (return (i32.const -4))))
            ;; CQE 0 (77 -> RING_ECANCELED) and CQE 1 (78 -> RING_OK)
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_ECANCELED}))
              (then (return (i32.const -5))))
            (if (i32.ne (i32.load (i32.const 0x218)) (i32.const {RING_OK}))
              (then (return (i32.const -6))))
            (i32.const 1)
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let out = kernel.spawn(DomainSpec::new(m, "run")).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
    assert!(
        !kernel.shared.has_pending_timers(),
        "cancelled timer must decrement active_timers back to 0"
    );
}

#[test]
fn async_socket_batch_enforces_open_fd_quota_upfront() {
    let kernel = Kernel::new(2);
    let op_and_flags = (OP_NET_SOCKET as u32) | (((NET_AF_INET | NET_SOCK_STREAM) as u32) << 16);
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (func (export "run") (result i32)
            (local $i i32)
            (local $off i32)
            (local $ok_count i32)
            (local $limit_count i32)
            (local $st i32)
            ;; Build 4 OP_NET_SOCKET SQEs (AF_INET | SOCK_STREAM) in one batch.
            (loop $build
              (local.set $off (i32.add (i32.const 0x100) (i32.mul (local.get $i) (i32.const 32))))
              (i32.store (local.get $off) (i32.const {op_and_flags}))
              (i32.store (i32.add (local.get $off) (i32.const 4)) (i32.const 0))
              (i32.store (i32.add (local.get $off) (i32.const 8)) (i32.const 0))
              (i32.store (i32.add (local.get $off) (i32.const 12)) (i32.const 0))
              (i64.store (i32.add (local.get $off) (i32.const 16)) (i64.const 0))
              (i64.store (i32.add (local.get $off) (i32.const 24)) (i64.extend_i32_u (i32.add (local.get $i) (i32.const 1))))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $build (i32.lt_u (local.get $i) (i32.const 4)))
            )
            (if (i32.ne (call $ring_enter (i32.const 0x100) (i32.const 4) (i32.const 0x400) (i32.const 8) (i32.const 4)) (i32.const 4))
              (then (return (i32.const -1))))
            (local.set $i (i32.const 0))
            (loop $check
              (local.set $st (i32.load (i32.add (i32.const 0x408) (i32.mul (local.get $i) (i32.const 16)))))
              (if (i32.eq (local.get $st) (i32.const {RING_OK}))
                (then (local.set $ok_count (i32.add (local.get $ok_count) (i32.const 1)))))
              (if (i32.eq (local.get $st) (i32.const {RING_ELIMIT}))
                (then (local.set $limit_count (i32.add (local.get $limit_count) (i32.const 1)))))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $check (i32.lt_u (local.get $i) (i32.const 4)))
            )
            (i32.add (i32.mul (local.get $ok_count) (i32.const 10)) (local.get $limit_count))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    spec.caps
        .set_net_policy(crate::ipc::NetPolicy::loopback_only());
    spec.caps.set_max_open_fds(2);
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(22)]));
}

#[test]
fn wasm_ctl_mem_read_write_streams_over_64kib_and_returns_efault_on_oob() {
    let kernel = Kernel::new(2);
    let f_new = (OP_WASM_CTL as u32) | ((WASM_CTL_MEM_NEW as u32) << 16);
    let f_write = (OP_WASM_CTL as u32) | ((WASM_CTL_MEM_WRITE as u32) << 16);
    let f_read = (OP_WASM_CTL as u32) | ((WASM_CTL_MEM_READ as u32) << 16);
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 6)
          (func (export "run") (result i32)
            (local $res i32)
            (local $i i32)
            ;; Fill 100 KiB source buffer at 0x10000..0x29000 with deterministic bytes.
            (loop $fill
              (i32.store8 (i32.add (i32.const 0x10000) (local.get $i)) (i32.and (i32.add (local.get $i) (i32.const 17)) (i32.const 255)))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $fill (i32.lt_u (local.get $i) (i32.const 102400)))
            )

            ;; 1. Allocate 3-page dynamic memory (min=3, has_max=1, max=4 at 0x80).
            (i32.store (i32.const 0x80) (i32.const 3))
            (i32.store (i32.const 0x84) (i32.const 1))
            (i32.store (i32.const 0x88) (i32.const 4))
            (i32.store (i32.const 0x100) (i32.const {f_new}))
            (i32.store (i32.const 0x104) (i32.const 0))
            (i32.store (i32.const 0x108) (i32.const 0x80))
            (i32.store (i32.const 0x10c) (i32.const 12))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_OK}))
              (then (return (i32.const -1))))
            (local.set $res (i32.load (i32.const 0x20c)))

            ;; 2. Write 100 KiB (102400 bytes) into dynamic memory at offset 123.
            (i32.store (i32.const 0x100) (i32.const {f_write}))
            (i32.store (i32.const 0x104) (local.get $res))
            (i32.store (i32.const 0x108) (i32.const 0x10000))
            (i32.store (i32.const 0x10c) (i32.const 102400))
            (i64.store (i32.const 0x110) (i64.const 123))
            (i64.store (i32.const 0x118) (i64.const 2))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_OK}))
              (then (return (i32.const -2))))

            ;; 3. Read 100 KiB back into guest memory at 0x30000..0x49000.
            (i32.store (i32.const 0x100) (i32.const {f_read}))
            (i32.store (i32.const 0x104) (local.get $res))
            (i32.store (i32.const 0x108) (i32.const 0x30000))
            (i32.store (i32.const 0x10c) (i32.const 102400))
            (i64.store (i32.const 0x110) (i64.const 123))
            (i64.store (i32.const 0x118) (i64.const 3))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_OK}))
              (then (return (i32.const -3))))

            ;; Verify every byte matches.
            (local.set $i (i32.const 0))
            (loop $verify
              (if (i32.ne
                    (i32.load8_u (i32.add (i32.const 0x10000) (local.get $i)))
                    (i32.load8_u (i32.add (i32.const 0x30000) (local.get $i))))
                (then (return (i32.const -4))))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $verify (i32.lt_u (local.get $i) (i32.const 102400)))
            )

            ;; 4. OOB guest pointer returns RING_EFAULT cleanly instead of trapping.
            (i32.store (i32.const 0x100) (i32.const {f_write}))
            (i32.store (i32.const 0x104) (local.get $res))
            (i32.store (i32.const 0x108) (i32.const 0x5FFF0))
            (i32.store (i32.const 0x10c) (i32.const 64))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 4))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (if (i32.ne (i32.load (i32.const 0x208)) (i32.const {RING_EFAULT}))
              (then (return (i32.const -5))))
            (i32.const 1)
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    spec.caps.set_allow_code_load(true);
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
}

#[test]
fn ipc_call_synchronous_service_overflow_drain_and_validation() {
    struct StatefulService {
        calls: Arc<AtomicUsize>,
    }
    impl crate::ipc::ServiceHandler for StatefulService {
        fn call(&mut self, req: &[u8], out: &mut Vec<u8>) {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            match req.first().copied() {
                Some(b'L') => {
                    out.push(n as u8);
                    out.extend(std::iter::repeat_n(0x5au8, 199));
                }
                Some(b'X') => {
                    out.extend(std::iter::repeat_n(0xffu8, 600));
                }
                _ => {
                    out.push(n as u8);
                    out.extend_from_slice(req);
                }
            }
        }
    }

    let kernel = Kernel::new(2);
    let calls = Arc::new(AtomicUsize::new(0));
    let op_call = OP_IPC_CALL as u32;
    let op_drain = (OP_IPC_CALL as u32) | ((IPC_CALL_DRAIN_REPLY as u32) << 16);
    let op_close = OP_IO_CLOSE as u32;
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 2)
          (data (i32.const 0x400) "hi")
          (data (i32.const 0x410) "L")
          (data (i32.const 0x420) "X")
          (func $call_svc (param $op i32) (param $h i32) (param $req_ptr i32) (param $req_len i32) (param $resp_ptr i32) (param $resp_cap i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $req_ptr))
            (i32.store (i32.const 0x10c) (local.get $req_len))
            (i64.store (i32.const 0x110)
              (i64.or
                (i64.extend_i32_u (local.get $resp_ptr))
                (i64.shl (i64.extend_i32_u (local.get $resp_cap)) (i64.const 32))))
            (i64.store (i32.const 0x118) (i64.const 7))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $h i32) (result i32)
            ;; 1. Normal echo: req="hi" -> [1, 'h', 'i'] (3 bytes).
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x400) (i32.const 2) (i32.const 0x500) (i32.const 64)) (i32.const 3))
              (then (return (i32.const -1))))
            (if (i32.ne (i32.load8_u (i32.const 0x500)) (i32.const 1)) (then (return (i32.const -2))))
            (if (i32.ne (i32.load8_u (i32.const 0x501)) (i32.const 104)) (then (return (i32.const -3))))

            ;; 2. Short buffer overflow: req="L" -> 200B reply, resp_cap=32 -> RING_EBUFFER_TOO_SMALL + aux=200.
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x410) (i32.const 1) (i32.const 0x500) (i32.const 32)) (i32.const {RING_EBUFFER_TOO_SMALL}))
              (then (return (i32.const -4))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 200))
              (then (return (i32.const -5))))

            ;; 3. Non-drain call while overflow reply pending -> RING_EINVAL (must not re-invoke).
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x400) (i32.const 2) (i32.const 0x500) (i32.const 64)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -6))))

            ;; 4. Drain reply into 256B buffer -> 200B, first byte == 2, last byte == 0x5a.
            (if (i32.ne (call $call_svc (i32.const {op_drain}) (local.get $h) (i32.const 0) (i32.const 0) (i32.const 0x600) (i32.const 256)) (i32.const 200))
              (then (return (i32.const -7))))
            (if (i32.ne (i32.load8_u (i32.const 0x600)) (i32.const 2)) (then (return (i32.const -8))))
            (if (i32.ne (i32.load8_u (i32.const 0x6c7)) (i32.const 0x5a)) (then (return (i32.const -9))))

            ;; 4b. Overflow followed by explicit discard (IPC_CALL_DRAIN_REPLY with resp_cap=0)
            ;;     must un-wedge the endpoint so the next call succeeds cleanly.
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x410) (i32.const 1) (i32.const 0x500) (i32.const 32)) (i32.const {RING_EBUFFER_TOO_SMALL}))
              (then (return (i32.const -15))))
            (if (i32.ne (call $call_svc (i32.const {op_drain}) (local.get $h) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)) (i32.const {RING_OK}))
              (then (return (i32.const -16))))

            ;; 5. OOB reply pointer -> RING_EFAULT without invoking handler.
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x400) (i32.const 2) (i32.const 0x1FFF0) (i32.const 64)) (i32.const {RING_EFAULT}))
              (then (return (i32.const -10))))

            ;; 6. Oversized request (> 256B max_req_bytes) -> RING_ELIMIT without invoking handler.
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x400) (i32.const 300) (i32.const 0x600) (i32.const 256)) (i32.const {RING_ELIMIT}))
              (then (return (i32.const -11))))

            ;; 7. Oversized response (> 512B max_resp_bytes) -> RING_ELIMIT.
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x420) (i32.const 1) (i32.const 0x600) (i32.const 1024)) (i32.const {RING_ELIMIT}))
              (then (return (i32.const -12))))

            ;; 8. OP_IO_CLOSE on service handle must fail and leave handle usable.
            (if (i32.ne (call $call_svc (i32.const {op_close}) (local.get $h) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -13))))
            (if (i32.ne (call $call_svc (i32.const {op_call}) (local.get $h) (i32.const 0x400) (i32.const 2) (i32.const 0x500) (i32.const 64)) (i32.const 3))
              (then (return (i32.const -14))))
            (i32.load8_u (i32.const 0x500))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h = spec
        .caps
        .insert_service(
            StatefulService {
                calls: Arc::clone(&calls),
            },
            256,
            512,
        )
        .unwrap();
    spec.args = vec![Val::I32(h.raw() as i32)];
    let out = kernel.spawn(spec).unwrap().join();
    // Invocations: 1 ("hi"), 2 ("L"), 3 ("L" discarded), 4 ("X"), 5 ("hi").
    // EFAULT/ELIMIT-req/EINVAL never invoked handler.
    assert_eq!(out.result, Ok(vec![Val::I32(5)]));
    assert_eq!(calls.load(Ordering::SeqCst), 5);
}

#[test]
fn net_send_nonblock_and_backpressure_fallback_preserve_order() {
    use std::os::fd::FromRawFd;

    let mut fds = [-1i32; 2];
    assert_eq!(
        // SAFETY: `fds` is a valid 2-element `i32` array writable by `socketpair`.
        unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
                0,
                fds.as_mut_ptr(),
            )
        },
        0
    );
    // Shrink socket send buffer so backpressure triggers reliably in a few writes.
    let sndbuf: libc::c_int = 8192;
    // SAFETY: `fds[0]` is a valid socket fd and `sndbuf` is a live `c_int`.
    unsafe {
        libc::setsockopt(
            fds[0],
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            (&raw const sndbuf).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    // SAFETY: `socketpair` succeeded above and returned two fresh valid fds.
    let guest_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is the fresh peer socket fd returned by `socketpair`.
    let peer_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

    let kernel = Kernel::new(2);
    let op_send = OP_NET_SEND as u32;
    let op_send_nb = (OP_NET_SEND as u32) | ((NET_SEND_NONBLOCK as u32) << 16);
    let eagain = libc::EAGAIN;
    // Guest writes sequential u32 counters via NET_SEND_NONBLOCK until EAGAIN,
    // then signals host reader by sending the rest via blocking/async OP_NET_SEND.
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 4)
          (func $do_send (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $h i32) (result i32)
            (local $i i32)
            (local $sent i32)
            (local $off i32)
            (local $n i32)
            (local $saw_eagain i32)
            ;; Fill 64 KiB payload at 0x10000 with deterministic byte pattern.
            (loop $fill
              (i32.store8 (i32.add (i32.const 0x10000) (local.get $i))
                (i32.and (i32.mul (local.get $i) (i32.const 131)) (i32.const 255)))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $fill (i32.lt_u (local.get $i) (i32.const 65536)))
            )
            ;; 1. Pump 4 KiB chunks with NET_SEND_NONBLOCK until EAGAIN.
            (loop $nb
              (if (i32.ge_u (local.get $off) (i32.const 65536)) (then (br $nb)))
              (local.set $n (call $do_send (i32.const {op_send_nb}) (local.get $h)
                (i32.add (i32.const 0x10000) (local.get $off))
                (i32.const 4096)))
              (if (i32.gt_s (local.get $n) (i32.const 0))
                (then
                  (local.set $off (i32.add (local.get $off) (local.get $n)))
                  (if (i32.lt_u (local.get $off) (i32.const 65536)) (then (br $nb)))
                )
                (else
                  (if (i32.and
                        (i32.eq (local.get $n) (i32.const {RING_EIO}))
                        (i32.eq (i32.load (i32.const 0x20c)) (i32.const {eagain})))
                    (then (local.set $saw_eagain (i32.const 1)))
                    (else (return (i32.const -1))))
                ))
            )
            ;; 2. Send all remaining bytes via normal OP_NET_SEND (falls back to io_uring).
            (loop $rest
              (if (i32.lt_u (local.get $off) (i32.const 65536))
                (then
                  (local.set $n (call $do_send (i32.const {op_send}) (local.get $h)
                    (i32.add (i32.const 0x10000) (local.get $off))
                    (i32.sub (i32.const 65536) (local.get $off))))
                  (if (i32.le_s (local.get $n) (i32.const 0)) (then (return (i32.const -2))))
                  (local.set $off (i32.add (local.get $off) (local.get $n)))
                  (br $rest)
                ))
            )
            (local.set $sent (local.get $off))
            (i32.add (local.get $sent) (local.get $saw_eagain))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h = spec
        .caps
        .insert_socket_fd(guest_fd, libc::AF_UNIX, libc::SOCK_STREAM, Rights::NET_ALL)
        .unwrap();
    spec.args = vec![Val::I32(h.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();

    // Give the guest a brief moment to fill SO_SNDBUF and hit EAGAIN, then drain all 64 KiB.
    std::thread::sleep(Duration::from_millis(15));
    let mut got = Vec::with_capacity(65536);
    let mut tmp = [0u8; 4096];
    while got.len() < 65536 {
        // SAFETY: `peer_fd` is a valid open socket and `tmp` is a writable stack buffer.
        let n = unsafe {
            libc::recv(
                peer_fd.as_raw_fd(),
                tmp.as_mut_ptr().cast::<libc::c_void>(),
                tmp.len(),
                0,
            )
        };
        assert!(n > 0, "peer recv failed: {n}");
        got.extend_from_slice(&tmp[..n as usize]);
    }
    let out = dom.join();
    // 65536 bytes sent + saw_eagain (1) = 65537.
    assert_eq!(out.result, Ok(vec![Val::I32(65537)]));
    for (i, &b) in got.iter().enumerate() {
        assert_eq!(b, ((i * 131) & 0xff) as u8, "byte mismatch at offset {i}");
    }
}

#[test]
fn net_send_fast_path_charges_fuel_before_transmitting_bytes() {
    use std::os::fd::FromRawFd;

    let mut fds = [-1i32; 2];
    assert_eq!(
        // SAFETY: `fds` is a valid 2-element `i32` array writable by `socketpair`.
        unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
                0,
                fds.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: `socketpair` succeeded above and returned two fresh valid fds.
    let guest_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is the fresh peer socket fd returned by `socketpair`.
    let peer_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

    let kernel = Kernel::new(1);
    let op_send = OP_NET_SEND as u32;
    // Send 64 KiB (costs 64 fuel units > budget of 20) — must trap with OutOfFuel
    // BEFORE `libc::send` transmits any bytes onto the socket.
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 2)
          (data (i32.const 0x1000) "SECRET_PAYLOAD")
          (func (export "run") (param $h i32) (result i32)
            (i32.store (i32.const 0x100) (i32.const {op_send}))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (i32.const 0x1000))
            (i32.store (i32.const 0x10c) (i32.const 65536))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h = spec
        .caps
        .insert_socket_fd(guest_fd, libc::AF_UNIX, libc::SOCK_STREAM, Rights::NET_ALL)
        .unwrap();
    spec.args = vec![Val::I32(h.raw() as i32)];
    spec.config.fuel_budget = 20;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Err(Trap::OutOfFuel));

    // Verify zero bytes were transmitted onto the peer socket before the trap.
    let mut buf = [0u8; 64];
    // SAFETY: `peer_fd` is a valid open socket and `buf` is a writable 64-byte stack buffer.
    let n = unsafe {
        libc::recv(
            peer_fd.as_raw_fd(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            buf.len(),
            libc::MSG_DONTWAIT,
        )
    };
    assert!(
        n <= 0,
        "out-of-fuel OP_NET_SEND leaked {n} bytes onto the wire before trapping"
    );
}

#[test]
fn clock_now_ns_monotonic_res_and_io_poll_rights_and_readiness() {
    use std::os::fd::FromRawFd;

    let mut fds = [-1i32; 2];
    assert_eq!(
        // SAFETY: `fds` is a valid 2-element `i32` array writable by `socketpair`.
        unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
                0,
                fds.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: `socketpair` succeeded above and returned two fresh valid fds.
    let guest_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is the fresh peer socket fd returned by `socketpair`.
    let peer_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

    let kernel = Kernel::new(2);
    let op_clk_rt = (OP_CLOCK_NOW as u32) | ((CLOCK_REALTIME_NS as u32) << 16);
    let op_clk_mono = (OP_CLOCK_NOW as u32) | ((CLOCK_MONOTONIC_NS as u32) << 16);
    let op_clk_rt_res = (OP_CLOCK_NOW as u32) | ((CLOCK_REALTIME_RES as u32) << 16);
    let op_clk_mono_res = (OP_CLOCK_NOW as u32) | ((CLOCK_MONOTONIC_RES as u32) << 16);
    let op_clk_bad = (OP_CLOCK_NOW as u32) | (99u32 << 16);
    let op_poll_in = (OP_IO_POLL as u32) | ((IO_POLL_IN as u32) << 16);
    let op_poll_out = (OP_IO_POLL as u32) | ((IO_POLL_OUT as u32) << 16);
    let op_poll_zero = OP_IO_POLL as u32;

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (func $sub1 (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 42))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $ro_sock i32) (result i32)
            (local $m1 i64)
            (local $m2 i64)
            ;; 1. Clocks: realtime ns > 0, monotonic non-decreasing, resolutions > 0, bad flag EINVAL.
            (if (i32.ne (call $sub1 (i32.const {op_clk_rt}) (i32.const 0) (i32.const 0x300) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -1))))
            (if (i64.le_u (i64.load (i32.const 0x300)) (i64.const 1000000000000000000))
              (then (return (i32.const -2))))
            (if (i32.ne (call $sub1 (i32.const {op_clk_mono}) (i32.const 0) (i32.const 0x308) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -3))))
            (local.set $m1 (i64.load (i32.const 0x308)))
            (if (i32.ne (call $sub1 (i32.const {op_clk_mono}) (i32.const 0) (i32.const 0x310) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -4))))
            (local.set $m2 (i64.load (i32.const 0x310)))
            (if (i64.lt_u (local.get $m2) (local.get $m1))
              (then (return (i32.const -5))))
            (if (i32.ne (call $sub1 (i32.const {op_clk_rt_res}) (i32.const 0) (i32.const 0x318) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -6))))
            (if (i64.eq (i64.load (i32.const 0x318)) (i64.const 0))
              (then (return (i32.const -7))))
            (if (i32.ne (call $sub1 (i32.const {op_clk_mono_res}) (i32.const 0) (i32.const 0x320) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -8))))
            (if (i64.eq (i64.load (i32.const 0x320)) (i64.const 0))
              (then (return (i32.const -9))))
            (if (i32.ne (call $sub1 (i32.const {op_clk_bad}) (i32.const 0) (i32.const 0x300) (i32.const 8)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -10))))

            ;; 2. OP_IO_POLL: zero mask -> EINVAL; IO_POLL_OUT on recv-only socket -> EPERM.
            (if (i32.ne (call $sub1 (i32.const {op_poll_zero}) (local.get $ro_sock) (i32.const 0) (i32.const 0)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -11))))
            (if (i32.ne (call $sub1 (i32.const {op_poll_out}) (local.get $ro_sock) (i32.const 0) (i32.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -12))))

            ;; 3. OP_IO_POLL(IO_POLL_IN) waits until peer writes a byte, returning IO_POLL_IN in aux.
            (if (i32.ne (call $sub1 (i32.const {op_poll_in}) (local.get $ro_sock) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -13))))
            (i32.load (i32.const 0x20c))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h = spec
        .caps
        .insert_socket_fd(guest_fd, libc::AF_UNIX, libc::SOCK_STREAM, Rights::NET_RECV)
        .unwrap();
    spec.args = vec![Val::I32(h.raw() as i32)];
    let dom = kernel.spawn(spec).unwrap();
    std::thread::sleep(Duration::from_millis(10));
    let byte = *b"x";
    // SAFETY: `peer_fd` is a valid open socket and `byte` is a readable 1-byte stack buffer.
    let n = unsafe {
        libc::send(
            peer_fd.as_raw_fd(),
            byte.as_ptr().cast::<libc::c_void>(),
            1,
            0,
        )
    };
    assert_eq!(n, 1);
    let out = dom.join();
    assert_eq!(out.result, Ok(vec![Val::I32(IO_POLL_IN as i32)]));
}

#[test]
fn fs_truncate_utimens_link_symlink_readlink_and_beneath_confinement() {
    let dir = std::env::temp_dir().join(format!(
        "shoken_wasi_fs_ext_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("orig.txt"), b"0123456789").unwrap();

    let kernel = Kernel::new(1);
    let op_open_rw = (OP_FS_OPENAT as u32) | (((FS_OPEN_READ | FS_OPEN_WRITE) as u32) << 16);
    let op_trunc = OP_FS_TRUNCATE as u32;
    let op_utimens = OP_FS_UTIMENS as u32;
    let op_link = OP_FS_LINK as u32;
    let op_symlink = OP_FS_SYMLINK as u32;
    let op_readlink = OP_FS_READLINK as u32;

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (data (i32.const 0x400) "orig.txt")
          (data (i32.const 0x410) "hard.txt")
          (data (i32.const 0x420) "sym.txt")
          (data (i32.const 0x430) "../escape.txt")
          (func $sub (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (local.get $arg))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $rw_dir i32) (param $ro_dir i32) (result i32)
            (local $f i32)
            ;; 1. Open orig.txt RW and truncate to 4 bytes.
            (if (i32.ne (call $sub (i32.const {op_open_rw}) (local.get $rw_dir) (i32.const 0x400) (i32.const 8) (i64.const 0)) (i32.const 0))
              (then (return (i32.const -1))))
            (local.set $f (i32.load (i32.const 0x20c)))
            (if (i32.ne (call $sub (i32.const {op_trunc}) (local.get $f) (i32.const 0) (i32.const 0) (i64.const 4)) (i32.const 0))
              (then (return (i32.const -2))))

            ;; 2. OP_FS_UTIMENS on open fd: atime=1700000000.123, mtime=1700000001.456.
            (i64.store (i32.const 0x500) (i64.const 1700000000))
            (i64.store (i32.const 0x508) (i64.const 123000000))
            (i64.store (i32.const 0x510) (i64.const 1700000001))
            (i64.store (i32.const 0x518) (i64.const 456000000))
            (if (i32.ne (call $sub (i32.const {op_utimens}) (local.get $f) (i32.const 0x500) (i32.const 32) (i64.const 0)) (i32.const 0))
              (then (return (i32.const -3))))

            ;; 3. OP_FS_LINK orig.txt -> hard.txt (and reject escape ../escape.txt + RO dir).
            (i32.store (i32.const 0x540) (i32.const 0x400))
            (i32.store (i32.const 0x544) (i32.const 8))
            (i32.store (i32.const 0x548) (i32.const 0x410))
            (i32.store (i32.const 0x54c) (i32.const 8))
            (if (i32.ne (call $sub (i32.const {op_link}) (local.get $rw_dir) (i32.const 0x540) (i32.const 16) (i64.extend_i32_u (local.get $rw_dir))) (i32.const 0))
              (then (return (i32.const -4))))
            (if (i32.ne (call $sub (i32.const {op_link}) (local.get $rw_dir) (i32.const 0x540) (i32.const 16) (i64.extend_i32_u (local.get $ro_dir))) (i32.const {RING_EPERM}))
              (then (return (i32.const -5))))
            (i32.store (i32.const 0x548) (i32.const 0x430))
            (i32.store (i32.const 0x54c) (i32.const 13))
            (if (i32.eq (call $sub (i32.const {op_link}) (local.get $rw_dir) (i32.const 0x540) (i32.const 16) (i64.extend_i32_u (local.get $rw_dir))) (i32.const 0))
              (then (return (i32.const -6))))

            ;; 4. OP_FS_SYMLINK orig.txt -> sym.txt + OP_FS_READLINK sym.txt -> "orig.txt" (8 bytes).
            (i32.store (i32.const 0x550) (i32.const 0x400))
            (i32.store (i32.const 0x554) (i32.const 8))
            (i32.store (i32.const 0x558) (i32.const 0x420))
            (i32.store (i32.const 0x55c) (i32.const 7))
            (if (i32.ne (call $sub (i32.const {op_symlink}) (local.get $rw_dir) (i32.const 0x550) (i32.const 16) (i64.const 0)) (i32.const 0))
              (then (return (i32.const -7))))
            (if (i32.ne (call $sub (i32.const {op_symlink}) (local.get $ro_dir) (i32.const 0x550) (i32.const 16) (i64.const 0)) (i32.const {RING_EPERM}))
              (then (return (i32.const -8))))
            (i32.store (i32.const 0x560) (i32.const 0x420))
            (i32.store (i32.const 0x564) (i32.const 7))
            (i32.store (i32.const 0x568) (i32.const 0x600))
            (i32.store (i32.const 0x56c) (i32.const 64))
            (if (i32.ne (call $sub (i32.const {op_readlink}) (local.get $ro_dir) (i32.const 0x560) (i32.const 16) (i64.const 0)) (i32.const 8))
              (then (return (i32.const -9))))
            (i32.load8_u (i32.const 0x600))
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h_rw = spec.caps.insert_dir(&dir, Rights::FS_ALL).unwrap().unwrap();
    let h_ro = spec
        .caps
        .insert_dir(&dir, Rights::FS_READ_ONLY)
        .unwrap()
        .unwrap();
    spec.args = vec![Val::I32(h_rw.raw() as i32), Val::I32(h_ro.raw() as i32)];
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(b'o' as i32)]));
    assert_eq!(std::fs::read(dir.join("orig.txt")).unwrap(), b"0123");
    assert_eq!(std::fs::read(dir.join("hard.txt")).unwrap(), b"0123");
    assert_eq!(
        std::fs::read_link(dir.join("sym.txt")).unwrap(),
        std::path::PathBuf::from("orig.txt")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ring_fs_utimens_and_link_reject_symlink_escape_and_ro_escalation() {
    let base = std::env::temp_dir().join(format!(
        "sho_utimens_link_sec_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sandbox = base.join("sandbox");
    std::fs::create_dir_all(&sandbox).unwrap();
    let secret = base.join("secret.txt");
    std::fs::write(&secret, b"OUTSIDE").unwrap();
    std::fs::write(sandbox.join("inside.txt"), b"INSIDE").unwrap();
    std::os::unix::fs::symlink("../secret.txt", sandbox.join("esc")).unwrap();
    std::os::unix::fs::symlink("inside.txt", sandbox.join("in_link")).unwrap();

    let kernel = Kernel::new(1);
    let op_utimens_follow = OP_FS_UTIMENS as u32;
    let op_link_follow = (OP_FS_LINK as u32) | ((FS_LINK_FOLLOW as u32) << 16);

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (data (i32.const 0x400) "in_link")
          (data (i32.const 0x410) "esc")
          (data (i32.const 0x420) "hard_in.txt")
          (data (i32.const 0x430) "stolen.txt")
          (data (i32.const 0x440) "inside.txt")
          (data (i32.const 0x450) "ro_esc.txt")
          (func $sub (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (param $arg i64) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (local.get $arg))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $rw_dir i32) (param $ro_dir i32) (result i32)
            ;; 1. OP_FS_UTIMENS follow on in-sandbox symlink `in_link` succeeds.
            (i64.store (i32.const 0x500) (i64.const 1700000100))
            (i64.store (i32.const 0x508) (i64.const 0))
            (i64.store (i32.const 0x510) (i64.const 1700000200))
            (i64.store (i32.const 0x518) (i64.const 0))
            (memory.copy (i32.const 0x520) (i32.const 0x400) (i32.const 7))
            (if (i32.ne (call $sub (i32.const {op_utimens_follow}) (local.get $rw_dir) (i32.const 0x500) (i32.const 39) (i64.const 0)) (i32.const 0))
              (then (return (i32.const -1))))

            ;; 2. OP_FS_UTIMENS follow on escaping symlink `esc` MUST FAIL.
            (memory.copy (i32.const 0x520) (i32.const 0x410) (i32.const 3))
            (if (i32.eq (call $sub (i32.const {op_utimens_follow}) (local.get $rw_dir) (i32.const 0x500) (i32.const 35) (i64.const 0)) (i32.const 0))
              (then (return (i32.const -2))))

            ;; 3. OP_FS_LINK follow on in-sandbox symlink `in_link` -> `hard_in.txt` succeeds.
            (i32.store (i32.const 0x600) (i32.const 0x400))
            (i32.store (i32.const 0x604) (i32.const 7))
            (i32.store (i32.const 0x608) (i32.const 0x420))
            (i32.store (i32.const 0x60c) (i32.const 11))
            (if (i32.ne (call $sub (i32.const {op_link_follow}) (local.get $rw_dir) (i32.const 0x600) (i32.const 16) (i64.extend_i32_u (local.get $rw_dir))) (i32.const 0))
              (then (return (i32.const -3))))

            ;; 4. OP_FS_LINK follow on escaping symlink `esc` -> `stolen.txt` MUST FAIL.
            (i32.store (i32.const 0x600) (i32.const 0x410))
            (i32.store (i32.const 0x604) (i32.const 3))
            (i32.store (i32.const 0x608) (i32.const 0x430))
            (i32.store (i32.const 0x60c) (i32.const 10))
            (if (i32.eq (call $sub (i32.const {op_link_follow}) (local.get $rw_dir) (i32.const 0x600) (i32.const 16) (i64.extend_i32_u (local.get $rw_dir))) (i32.const 0))
              (then (return (i32.const -4))))

            ;; 5. OP_FS_LINK from RO dir to RW dir MUST return RING_EPERM (anti-escalation).
            (i32.store (i32.const 0x600) (i32.const 0x440))
            (i32.store (i32.const 0x604) (i32.const 10))
            (i32.store (i32.const 0x608) (i32.const 0x450))
            (i32.store (i32.const 0x60c) (i32.const 10))
            (if (i32.ne (call $sub (i32.const {op_link_follow}) (local.get $ro_dir) (i32.const 0x600) (i32.const 16) (i64.extend_i32_u (local.get $rw_dir))) (i32.const {RING_EPERM}))
              (then (return (i32.const -5))))

            ;; 6. OP_FS_LINK with high bits set in sqe.arg MUST return RING_EINVAL.
            (if (i32.ne (call $sub (i32.const {op_link_follow}) (local.get $rw_dir) (i32.const 0x600) (i32.const 16)
                          (i64.or (i64.const 0x100000000) (i64.extend_i32_u (local.get $rw_dir)))) (i32.const {RING_EINVAL}))
              (then (return (i32.const -6))))

            (i32.const 1)
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h_rw = spec
        .caps
        .insert_dir(&sandbox, Rights::FS_ALL)
        .unwrap()
        .unwrap();
    let h_ro = spec
        .caps
        .insert_dir(&sandbox, Rights::FS_READ_ONLY)
        .unwrap()
        .unwrap();
    spec.args = vec![Val::I32(h_rw.raw() as i32), Val::I32(h_ro.raw() as i32)];
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
    assert!(sandbox.join("hard_in.txt").exists());
    assert!(!sandbox.join("stolen.txt").exists());
    assert!(!sandbox.join("ro_esc.txt").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn ring_fs_stat_dot_nofollow_leaf_only_and_abs_symlink_rejected() {
    let base = std::env::temp_dir().join(format!(
        "sho_fs_ext_rev_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sandbox = base.join("sandbox");
    let real_dir = sandbox.join("releases/42");
    std::fs::create_dir_all(&real_dir).unwrap();
    std::fs::write(real_dir.join("app.conf"), b"CONF_OK").unwrap();
    std::fs::write(base.join("secret.txt"), b"OUTSIDE").unwrap();
    std::os::unix::fs::symlink("releases/42", sandbox.join("current")).unwrap();
    std::os::unix::fs::symlink("releases/42/app.conf", sandbox.join("leaf_sym")).unwrap();
    std::os::unix::fs::symlink("..", sandbox.join("esc_dir")).unwrap();

    let kernel = Kernel::new(1);
    let op_stat_nf = (OP_FS_STAT as u32) | ((FS_STAT_NOFOLLOW as u32) << 16);
    let op_open_nf = (OP_FS_OPENAT as u32) | (((FS_OPEN_READ | FS_OPEN_NOFOLLOW) as u32) << 16);
    let op_symlink = OP_FS_SYMLINK as u32;

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (data (i32.const 0x400) ".")
          (data (i32.const 0x410) "current/app.conf")
          (data (i32.const 0x430) "leaf_sym")
          (data (i32.const 0x440) "esc_dir/secret.txt")
          (data (i32.const 0x460) "/etc/passwd")
          (data (i32.const 0x480) "bad_link")
          (func $sub (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )
          (func (export "run") (param $dir i32) (result i32)
            ;; 1. OP_FS_STAT(FS_STAT_NOFOLLOW) on "." succeeds.
            (i32.store (i32.const 0x500) (i32.const 0x400))
            (i32.store (i32.const 0x504) (i32.const 1))
            (i32.store (i32.const 0x508) (i32.const 0x600))
            (i32.store (i32.const 0x50c) (i32.const 88))
            (if (i32.ne (call $sub (i32.const {op_stat_nf}) (local.get $dir) (i32.const 0x500) (i32.const 16)) (i32.const 0))
              (then (return (i32.const -1))))

            ;; 2. OP_FS_OPENAT(FS_OPEN_NOFOLLOW) through in-sandbox parent symlink `current/app.conf` succeeds.
            (if (i32.ne (call $sub (i32.const {op_open_nf}) (local.get $dir) (i32.const 0x410) (i32.const 16)) (i32.const 0))
              (then (return (i32.const -2))))

            ;; 3. OP_FS_OPENAT(FS_OPEN_NOFOLLOW) on symlink leaf `leaf_sym` MUST fail (ELOOP=40 in aux).
            (if (i32.eq (call $sub (i32.const {op_open_nf}) (local.get $dir) (i32.const 0x430) (i32.const 8)) (i32.const 0))
              (then (return (i32.const -3))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 40))
              (then (return (i32.const -4))))

            ;; 4. OP_FS_OPENAT(FS_OPEN_NOFOLLOW) through escaping parent symlink `esc_dir/secret.txt` MUST fail (EXDEV=18).
            (if (i32.eq (call $sub (i32.const {op_open_nf}) (local.get $dir) (i32.const 0x440) (i32.const 18)) (i32.const 0))
              (then (return (i32.const -5))))
            (if (i32.ne (i32.load (i32.const 0x20c)) (i32.const 18))
              (then (return (i32.const -6))))

            ;; 5. OP_FS_SYMLINK with absolute target `/etc/passwd` under confined dir MUST return RING_EPERM.
            (i32.store (i32.const 0x520) (i32.const 0x460))
            (i32.store (i32.const 0x524) (i32.const 11))
            (i32.store (i32.const 0x528) (i32.const 0x480))
            (i32.store (i32.const 0x52c) (i32.const 8))
            (if (i32.ne (call $sub (i32.const {op_symlink}) (local.get $dir) (i32.const 0x520) (i32.const 16)) (i32.const {RING_EPERM}))
              (then (return (i32.const -7))))

            (i32.const 1)
          )
        )"#
    );
    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(m, "run");
    let h = spec
        .caps
        .insert_dir(&sandbox, Rights::FS_ALL)
        .unwrap()
        .unwrap();
    spec.args = vec![Val::I32(h.raw() as i32)];
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(1)]));
    assert!(!sandbox.join("bad_link").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cooperative_sub_fibers_interleave_stacks_enforce_quotas_and_isolate_traps() {
    let kernel = Kernel::new(2);
    let op_spawn = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_SPAWN as u32) << 16);
    let op_resume = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_RESUME as u32) << 16);
    let op_yield = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_YIELD as u32) << 16);
    let op_drop = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_DROP as u32) << 16);

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (table (export "__indirect_function_table") 4 funcref)
          (elem (i32.const 0) $worker $trapper $yielder $bench_worker)

          (func $ring_one (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func $cqe_aux (result i32)
            (i32.load (i32.const 0x20c))
          )

          ;; Slot 0: stackful worker taking $seed, yielding twice while preserving locals on stack.
          (func $worker (param $seed i32) (result i32)
            (local $acc i32)
            (local.set $acc (i32.add (local.get $seed) (i32.const 10)))
            ;; Yield 1: send ($seed, $acc, 1, 0) via 0x300
            (i32.store (i32.const 0x300) (local.get $seed))
            (i32.store (i32.const 0x304) (local.get $acc))
            (i32.store (i32.const 0x308) (i32.const 1))
            (i32.store (i32.const 0x30c) (i32.const 0))
            (if (i32.ne (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x300) (i32.const 16)) (i32.const 0))
              (then (unreachable)))
            ;; Resume 1 payload received in 0x300[0]
            (local.set $acc (i32.add (local.get $acc) (i32.load (i32.const 0x300))))

            ;; Yield 2: send ($seed, $acc, 2, 0)
            (i32.store (i32.const 0x300) (local.get $seed))
            (i32.store (i32.const 0x304) (local.get $acc))
            (i32.store (i32.const 0x308) (i32.const 2))
            (i32.store (i32.const 0x30c) (i32.const 0))
            (if (i32.ne (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x300) (i32.const 16)) (i32.const 0))
              (then (unreachable)))
            (i32.add (local.get $acc) (i32.load (i32.const 0x300)))
          )

          ;; Slot 1: yields once then traps with unreachable.
          (func $trapper
            (i32.store (i32.const 0x320) (i32.const 77))
            (drop (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x320) (i32.const 16)))
            (unreachable)
          )

          ;; Slot 2: yields forever until dropped/unwound.
          (func $yielder
            (loop $l
              (i32.store (i32.const 0x340) (i32.const 99))
              (drop (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x340) (i32.const 16)))
              (br $l)
            )
          )

          ;; Slot 3: tight cooperative yield loop for latency measurement.
          (func $bench_worker (param $iters i32) (result i32)
            (local $i i32)
            (loop $l
              (if (i32.lt_u (local.get $i) (local.get $iters))
                (then
                  (i32.store (i32.const 0x360) (local.get $i))
                  (drop (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x360) (i32.const 16)))
                  (local.set $i (i32.add (local.get $i) (i32.const 1)))
                  (br $l)))
            )
            (local.get $i)
          )

          (func $spawn_i32 (param $slot i32) (param $arg i32) (result i32)
            ;; [argc=1, reserved=0, tag=0(i32), flags=0, pad=0, val=arg]
            (i32.store (i32.const 0x400) (i32.const 1))
            (i32.store (i32.const 0x404) (i32.const 0))
            (i64.store (i32.const 0x408) (i64.const 0))
            (i64.store (i32.const 0x410) (i64.extend_i32_u (local.get $arg)))
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (local.get $slot) (i32.const 0x400) (i32.const 24)) (i32.const 0))
              (then (return (i32.const -1))))
            (call $cqe_aux)
          )

          (func (export "run") (result i32)
            (local $f1 i32)
            (local $f2 i32)
            (local $f3 i32)
            (local $r1 i32)
            (local $r2 i32)

            ;; 1. Calling YIELD outside a sub-fiber must return RING_EINVAL.
            (if (i32.ne (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x500) (i32.const 16)) (i32.const {RING_EINVAL}))
              (then (return (i32.const -10))))

            ;; 2. Spawn 2 concurrent stackful workers (max_sub_fibers = 2).
            (local.set $f1 (call $spawn_i32 (i32.const 0) (i32.const 100)))
            (local.set $f2 (call $spawn_i32 (i32.const 0) (i32.const 200)))
            (if (i32.or (i32.le_s (local.get $f1) (i32.const 0)) (i32.le_s (local.get $f2) (i32.const 0)))
              (then (return (i32.const -11))))

            ;; 3. Third spawn hits max_sub_fibers=2 -> RING_ELIMIT.
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 1) (i32.const 0) (i32.const 0)) (i32.const {RING_ELIMIT}))
              (then (return (i32.const -12))))

            ;; 4. Interleave f1 and f2 across yields:
            ;;    f1: 100 + 10 = 110 -> yield 1 -> +5 = 115 -> yield 2 -> +7 = 122
            ;;    f2: 200 + 10 = 210 -> yield 1 -> +30 = 240 -> yield 2 -> +40 = 280
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f1) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -13))))
            (if (i32.ne (call $cqe_aux) (i32.const {FIBER_STATUS_YIELDED}))
              (then (return (i32.const -14))))
            (if (i32.ne (i32.load (i32.const 0x504)) (i32.const 110))
              (then (return (i32.const -15))))

            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f2) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -16))))
            (if (i32.ne (i32.load (i32.const 0x504)) (i32.const 210))
              (then (return (i32.const -17))))

            ;; Resume f1 with +5 -> yields 115
            (i32.store (i32.const 0x500) (i32.const 5))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f1) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -18))))
            (if (i32.ne (i32.load (i32.const 0x504)) (i32.const 115))
              (then (return (i32.const -19))))

            ;; Resume f2 with +30 -> yields 240
            (i32.store (i32.const 0x500) (i32.const 30))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f2) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -20))))
            (if (i32.ne (i32.load (i32.const 0x504)) (i32.const 240))
              (then (return (i32.const -21))))

            ;; Finish f1 with +7 -> returns 122
            (i32.store (i32.const 0x500) (i32.const 7))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f1) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -22))))
            (if (i32.ne (call $cqe_aux) (i32.const {FIBER_STATUS_FINISHED}))
              (then (return (i32.const -23))))
            (local.set $r1 (i32.load (i32.const 0x510)))

            ;; Finish f2 with +40 -> returns 280
            (i32.store (i32.const 0x500) (i32.const 40))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f2) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -24))))
            (if (i32.ne (call $cqe_aux) (i32.const {FIBER_STATUS_FINISHED}))
              (then (return (i32.const -25))))
            (local.set $r2 (i32.load (i32.const 0x510)))

            ;; Drop f1 & f2 to reclaim quota slots.
            (if (i32.ne (call $ring_one (i32.const {op_drop}) (local.get $f1) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -26))))
            (if (i32.ne (call $ring_one (i32.const {op_drop}) (local.get $f2) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -27))))

            ;; 5. Trap isolation: trapper yields once, then unreachable -> RING_ETRAP without killing domain.
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 1) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -28))))
            (local.set $f3 (call $cqe_aux))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f3) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -29))))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f3) (i32.const 0x500) (i32.const 32)) (i32.const {RING_ETRAP}))
              (then (return (i32.const -30))))
            (drop (call $ring_one (i32.const {op_drop}) (local.get $f3) (i32.const 0) (i32.const 0)))

            ;; 6. Drop a suspended sub-fiber mid-yield (must unwind cleanly without cancelling domain),
            ;;    plus leave a second suspended sub-fiber alive for domain-exit cleanup.
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -31))))
            (local.set $f1 (call $cqe_aux))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f1) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -32))))
            (if (i32.ne (call $ring_one (i32.const {op_drop}) (local.get $f1) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -33))))

            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -34))))
            (local.set $f2 (call $cqe_aux))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f2) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -35))))

            ;; Return r1 + r2 = 122 + 280 = 402 (while f2 is still suspended -> cleaned up on exit!).
            (i32.add (local.get $r1) (local.get $r2))
          )

          (func (export "bench") (param $iters i32) (result i32)
            (local $f i32)
            (local.set $f (call $spawn_i32 (i32.const 3) (local.get $iters)))
            (if (i32.le_s (local.get $f) (i32.const 0)) (then (return (i32.const -1))))
            (loop $l
              (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f) (i32.const 0x500) (i32.const 32)) (i32.const 0))
                (then (return (i32.const -2))))
              (if (i32.eq (call $cqe_aux) (i32.const {FIBER_STATUS_YIELDED}))
                (then (br $l)))
            )
            (drop (call $ring_one (i32.const {op_drop}) (local.get $f) (i32.const 0) (i32.const 0)))
            (i32.load (i32.const 0x510))
          )
        )"#
    );

    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(Arc::clone(&m), "run").with_max_sub_fibers(2);
    spec.caps.set_allow_code_load(true);
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(402)]));

    // Measure 2,000 cooperative yield/resume round-trips and verify exact return value.
    let t0 = Instant::now();
    let mut bspec = DomainSpec::new(m, "bench");
    bspec.caps.set_allow_code_load(true);
    bspec.args = vec![Val::I32(2_000)];
    let bout = kernel.spawn(bspec).unwrap().join();
    let elapsed = t0.elapsed();
    assert_eq!(bout.result, Ok(vec![Val::I32(2_000)]));
    eprintln!(
        "sub-fiber 2000 yield/resume round-trips: {:?} ({:.1} ns/switch)",
        elapsed,
        elapsed.as_nanos() as f64 / 2_000.0
    );
}

#[test]
fn cooperative_sub_fibers_handle_stack_overflow_fuel_exhaustion_and_nesting() {
    let kernel = Kernel::new(2);
    let op_spawn = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_SPAWN as u32) << 16);
    let op_resume = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_RESUME as u32) << 16);
    let op_yield = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_YIELD as u32) << 16);
    let op_drop = (OP_WASM_CTL as u32) | ((WASM_CTL_FIBER_DROP as u32) << 16);
    let stack_overflow_code = TrapCode::CallStackExhausted as u32;

    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "mem") 1)
          (table (export "__indirect_function_table") 4 funcref)
          (elem (i32.const 0) $recurse $spin $inner $outer)

          (func $ring_one (param $op i32) (param $h i32) (param $ptr i32) (param $len i32) (result i32)
            (i32.store (i32.const 0x100) (local.get $op))
            (i32.store (i32.const 0x104) (local.get $h))
            (i32.store (i32.const 0x108) (local.get $ptr))
            (i32.store (i32.const 0x10c) (local.get $len))
            (i64.store (i32.const 0x110) (i64.const 0))
            (i64.store (i32.const 0x118) (i64.const 1))
            (drop (call $ring_enter (i32.const 0x100) (i32.const 1) (i32.const 0x200) (i32.const 4) (i32.const 1)))
            (i32.load (i32.const 0x208))
          )

          (func $cqe_aux (result i32)
            (i32.load (i32.const 0x20c))
          )

          ;; Slot 0: unbounded recursion triggers CallStackExhausted inside sub-fiber.
          (func $recurse (param $n i32) (result i32)
            (i32.add (i32.const 1) (call $recurse (i32.add (local.get $n) (i32.const 1))))
          )

          ;; Slot 1: infinite loop exhausts domain fuel inside sub-fiber.
          (func $spin
            (loop $l (br $l))
          )

          ;; Slot 2: inner sub-fiber yields once then returns 42.
          (func $inner (result i32)
            (i32.store (i32.const 0x300) (i32.const 11))
            (drop (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x300) (i32.const 16)))
            (i32.add (i32.const 42) (i32.load (i32.const 0x300)))
          )

          ;; Slot 3: outer sub-fiber spawns/resumes inner, yields to main, finishes inner.
          (func $outer (result i32)
            (local $in_f i32)
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 2) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -1))))
            (local.set $in_f (call $cqe_aux))
            ;; First resume of inner -> yields 11
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $in_f) (i32.const 0x320) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -2))))
            ;; Yield outer to main with 11
            (i32.store (i32.const 0x340) (i32.load (i32.const 0x320)))
            (drop (call $ring_one (i32.const {op_yield}) (i32.const 0) (i32.const 0x340) (i32.const 16)))
            ;; Pass main's resume payload into inner -> inner returns 42 + payload
            (i32.store (i32.const 0x320) (i32.load (i32.const 0x340)))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $in_f) (i32.const 0x320) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -3))))
            (drop (call $ring_one (i32.const {op_drop}) (local.get $in_f) (i32.const 0) (i32.const 0)))
            (i32.load (i32.const 0x330))
          )

          (func (export "test_overflow_and_nest") (result i32)
            (local $f i32)
            ;; 1. Spawn $recurse(0) on sub-fiber and verify CallStackExhausted is caught as RING_ETRAP.
            (i32.store (i32.const 0x400) (i32.const 1))
            (i32.store (i32.const 0x404) (i32.const 0))
            (i64.store (i32.const 0x408) (i64.const 0))
            (i64.store (i32.const 0x410) (i64.const 0))
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 0) (i32.const 0x400) (i32.const 24)) (i32.const 0))
              (then (return (i32.const -1))))
            (local.set $f (call $cqe_aux))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f) (i32.const 0x500) (i32.const 32)) (i32.const {RING_ETRAP}))
              (then (return (i32.const -2))))
            (if (i32.ne (call $cqe_aux) (i32.const {stack_overflow_code}))
              (then (return (i32.const -3))))
            (drop (call $ring_one (i32.const {op_drop}) (local.get $f) (i32.const 0) (i32.const 0)))

            ;; 2. Nested sub-fibers: main -> outer -> inner.
            (if (i32.ne (call $ring_one (i32.const {op_spawn}) (i32.const 3) (i32.const 0) (i32.const 0)) (i32.const 0))
              (then (return (i32.const -4))))
            (local.set $f (call $cqe_aux))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -5))))
            (if (i32.ne (i32.load (i32.const 0x500)) (i32.const 11))
              (then (return (i32.const -6))))
            (i32.store (i32.const 0x500) (i32.const 8))
            (if (i32.ne (call $ring_one (i32.const {op_resume}) (local.get $f) (i32.const 0x500) (i32.const 32)) (i32.const 0))
              (then (return (i32.const -7))))
            (drop (call $ring_one (i32.const {op_drop}) (local.get $f) (i32.const 0) (i32.const 0)))
            ;; 42 + 8 = 50
            (i32.load (i32.const 0x510))
          )

          (func (export "test_fuel") (result i32)
            (local $f i32)
            (drop (call $ring_one (i32.const {op_spawn}) (i32.const 1) (i32.const 0) (i32.const 0)))
            (local.set $f (call $cqe_aux))
            (drop (call $ring_one (i32.const {op_resume}) (local.get $f) (i32.const 0x500) (i32.const 32)))
            (i32.const 1)
          )
        )"#
    );

    let m = CompiledModule::from_bytes(&wat_bytes(&wat)).unwrap();
    let mut spec = DomainSpec::new(Arc::clone(&m), "test_overflow_and_nest")
        .with_sub_fiber_stack_bytes(64 * 1024);
    spec.caps.set_allow_code_load(true);
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Ok(vec![Val::I32(50)]));

    let mut fspec = DomainSpec::new(m, "test_fuel");
    fspec.caps.set_allow_code_load(true);
    fspec.config.fuel_budget = 2_000;
    let fout = kernel.spawn(fspec).unwrap().join();
    assert_eq!(fout.result, Err(Trap::OutOfFuel));
}

#[test]
fn smp_io_uring_persistent_ring_enter_race_and_teardown_stress() {
    use crate::binary::{
        Export, ExportKind, FuncBody, FuncType, Import, ImportDesc, Instr, Limits, MemArg, MemType,
        Module as AstModule, SubType,
    };

    let mut m = AstModule::default();
    m.types.push(SubType::func(FuncType {
        params: vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        results: vec![ValType::I32],
    }));
    m.types.push(SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I64],
        results: vec![ValType::I32, ValType::I32],
    }));
    m.imports.push(Import {
        module: "sho".to_owned(),
        name: "ring_enter".to_owned(),
        desc: ImportDesc::Func(0),
    });
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    m.functions.push(1);
    m.exports.push(Export {
        name: "race".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    let ma = |offset: u64| MemArg {
        align: 0,
        offset,
        mem_idx: 0,
    };
    let body = vec![
        Instr::I32Const(64),
        Instr::I32Const(i32::from(OP_IPC_RECV)),
        Instr::I32Store(ma(0)),
        Instr::I32Const(64),
        Instr::LocalGet(0),
        Instr::I32Store(ma(4)),
        Instr::I32Const(64),
        Instr::I32Const(0),
        Instr::I32Store(ma(8)),
        Instr::I32Const(64),
        Instr::I32Const(16),
        Instr::I32Store(ma(12)),
        Instr::I32Const(64),
        Instr::I64Const(0),
        Instr::I64Store(ma(16)),
        Instr::I32Const(64),
        Instr::I64Const(1),
        Instr::I64Store(ma(24)),
        Instr::I32Const(96),
        Instr::I32Const(i32::from(OP_TIMEOUT)),
        Instr::I32Store(ma(0)),
        Instr::I32Const(96),
        Instr::I32Const(0),
        Instr::I32Store(ma(4)),
        Instr::I32Const(96),
        Instr::I32Const(0),
        Instr::I32Store(ma(8)),
        Instr::I32Const(96),
        Instr::I32Const(0),
        Instr::I32Store(ma(12)),
        Instr::I32Const(96),
        Instr::LocalGet(1),
        Instr::I64Store(ma(16)),
        Instr::I32Const(96),
        Instr::I64Const(2),
        Instr::I64Store(ma(24)),
        Instr::I32Const(64),
        Instr::I32Const(2),
        Instr::I32Const(256),
        Instr::I32Const(2),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::I32Const(256),
        Instr::I32Load(ma(0)),
        Instr::LocalSet(2),
        Instr::I32Const(64),
        Instr::I32Const(i32::from(OP_CANCEL)),
        Instr::I32Store(ma(0)),
        Instr::I32Const(64),
        Instr::I32Const(0),
        Instr::I32Store(ma(4)),
        Instr::I32Const(64),
        Instr::I32Const(0),
        Instr::I32Store(ma(8)),
        Instr::I32Const(64),
        Instr::I32Const(0),
        Instr::I32Store(ma(12)),
        Instr::I32Const(64),
        Instr::I32Const(3),
        Instr::LocalGet(2),
        Instr::I32Sub,
        Instr::I64ExtendI32U,
        Instr::I64Store(ma(16)),
        Instr::I32Const(64),
        Instr::I64Const(3),
        Instr::I64Store(ma(24)),
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(320),
        Instr::I32Const(4),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        Instr::LocalGet(2),
        Instr::I32Const(320),
        Instr::I32Load(ma(8)),
        Instr::End,
    ];
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body,
    });
    let compiled = compile(m);

    let kernel = Kernel::new(4);
    let mut handles = Vec::new();
    let mut senders = Vec::new();
    for i in 0..32u32 {
        let (tx, rx) = kernel.create_channel(2, 64);
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();
        let mut spec = DomainSpec::new(Arc::clone(&compiled), "race");
        spec.caps = caps;
        let timeout_ns: i64 = if i % 2 == 0 { 1_000_000 } else { 50_000_000 };
        spec.args = vec![Val::I32(h_rx.raw() as i32), Val::I64(timeout_ns)];
        handles.push((i, kernel.spawn(spec).unwrap()));
        if i % 2 == 1 {
            tx.send_host(b"msg".to_vec()).unwrap();
        }
        senders.push(tx);
    }

    for (i, h) in handles {
        let out = h.join();
        let Ok(vals) = out.result else {
            panic!("domain {i} trapped: {:?}", out.result);
        };
        let winner = vals[0].as_i32().unwrap();
        let cancel_st = vals[1].as_i32().unwrap();
        assert!(winner == 1 || winner == 2, "invalid winner {winner}");
        assert!(
            cancel_st == RING_ECANCELED || cancel_st == RING_OK || cancel_st == RING_ENOENT,
            "unexpected cancel status {cancel_st}"
        );
    }
    drop(senders);
}

#[test]
fn epoch_preemption_multi_domain_yields_to_sibling_on_single_worker() {
    // Two domains share 1 worker with default unlimited-fuel InstanceConfig.
    // Domain A runs an infinite non-leaf Cranelift epoch_preemption loop;
    // Domain B runs a short function on the same worker. The kernel's lazy
    // multi-domain epoch ticker must raise EPOCH_YIELD so Domain A yields and
    // Domain B finishes promptly without starving.
    let mut spin_mod = Module::default();
    spin_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    spin_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    spin_mod.functions.extend([0, 1]);
    spin_mod.exports.push(Export {
        name: "spin".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    // Self-recursive helper prevents pure-leaf inlining so `spin` stays
    // non-leaf and executes with `epoch_preemption` (`rt_epoch_check`).
    spin_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(0),
            Instr::I32GtS,
            Instr::If(BlockType::Val(ValType::I32)),
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::Call(0),
            Instr::Else,
            Instr::I32Const(1),
            Instr::End,
            Instr::End,
        ],
    });
    spin_mod.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::I32Const(0),
            Instr::Call(0),
            Instr::LocalGet(0),
            Instr::I32Add,
            Instr::LocalSet(0),
            Instr::Br(0),
            Instr::End,
            Instr::LocalGet(0),
            Instr::End,
        ],
    });

    let spin_validated =
        validate_module_with_config(spin_mod, crate::binary::DecodeConfig::default())
            .expect("validate spin");
    let epoch_cfg = crate::compile::CompileConfig {
        epoch_preemption: true,
        ..crate::compile::CompileConfig::default()
    };
    let spin_compiled =
        CompiledModule::compile_optimized_with_config(spin_validated, epoch_cfg).unwrap();

    let mut peer_mod = Module::default();
    peer_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    peer_mod.functions.push(0);
    peer_mod.exports.push(Export {
        name: "ok".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    peer_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(42), Instr::End],
    });

    let kernel = Kernel::new(1);
    let h_spin = kernel
        .spawn(DomainSpec::new(spin_compiled, "spin"))
        .unwrap();
    let h_peer = kernel
        .spawn(DomainSpec::new(compile(peer_mod), "ok"))
        .unwrap();

    assert_eq!(h_peer.join().result, Ok(vec![Val::I32(42)]));
    h_spin.cancel();
    let spin_out = h_spin.join();
    assert_eq!(spin_out.result, Err(Trap::Cancelled));
    assert!(
        spin_out.yields >= 1,
        "expected epoch-preempted yields on busy single worker, got {}",
        spin_out.yields
    );
}
