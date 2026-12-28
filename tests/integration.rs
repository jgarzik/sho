//! End-to-end integration tests for the `shoken` x86-64-v3 WebAssembly
//! microkernel: default-deny logging, fuel-slice preemption, peer capability
//! IPC, SMP domain concurrency, `CompletionRing` multiplexing, and guest ABI
//! linking.

mod common;

use std::sync::Arc;
use std::time::Duration;

use shoken::{
    CapTable, CompletionRing, CqeResult, DomainSpec, Engine, InstanceConfig, Kernel, Module, Sqe,
    Trap, Val,
};

fn compile_wat(src: &str) -> Arc<Module> {
    let buf = wast::parser::ParseBuffer::new(src).expect("parse WAT buffer");
    let mut ast = wast::parser::parse::<wast::Wat>(&buf).expect("parse WAT AST");
    let bytes = ast.encode().expect("encode WAT to wasm");
    Engine::new().compile(&bytes).expect("compile wasm module")
}

/// Guest module that submits a single `OP_LOG` (opcode 1) SQE via `sho.ring_enter`.
fn log_guest_module() -> Arc<Module> {
    // GuestSqe layout (32 bytes):
    //   0: opcode: u16 = 1 (OP_LOG)
    //   2: flags: u16 = 0
    //   4: handle: u32 = 0
    //   8: ptr: u32 = 1024
    //  12: len: u32 = 5 ("hello")
    //  16: arg: u64 = 0
    //  24: user_data: u64 = 1
    // GuestCqe at offset 64 (16 bytes).
    compile_wat(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 1024) "hello")
          (func (export "run") (result i32)
            (i32.store16 (i32.const 0) (i32.const 1))
            (i32.store (i32.const 8) (i32.const 1024))
            (i32.store (i32.const 12) (i32.const 5))
            (i64.store (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 64) (i32.const 1) (i32.const 1)))
            (i32.load (i32.const 72))
          )
        )
        "#,
    )
}

/// Guest module that receives one message on `in_h`, echoes it (optionally
/// adding `add_val` to the first byte) onto `out_h`, and returns 0.
fn echo_ipc_module() -> Arc<Module> {
    // OP_IPC_RECV = 3, OP_IPC_SEND = 2.
    // SQE at 0 (32 bytes), CQE at 64 (16 bytes: user_data@64, status@72, aux@76),
    // data buffer at 1024 (4096 bytes).
    compile_wat(
        r#"
        (module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (func (export "echo") (param $in_h i32) (param $out_h i32) (param $delta i32) (result i32)
            (local $n i32)
            ;; OP_IPC_RECV(in_h, ptr=1024, len=4096)
            (i32.store16 (i32.const 0) (i32.const 3))
            (i32.store (i32.const 4) (local.get $in_h))
            (i32.store (i32.const 8) (i32.const 1024))
            (i32.store (i32.const 12) (i32.const 4096))
            (i64.store (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 64) (i32.const 1) (i32.const 1)))
            (local.set $n (i32.load (i32.const 72)))
            (if (i32.le_s (local.get $n) (i32.const 0))
              (then (return (local.get $n)))
            )
            ;; Add `$delta` to first byte of received message.
            (i32.store8 (i32.const 1024)
              (i32.add (i32.load8_u (i32.const 1024)) (local.get $delta)))
            ;; OP_IPC_SEND(out_h, ptr=1024, len=$n)
            (i32.store16 (i32.const 0) (i32.const 2))
            (i32.store (i32.const 4) (local.get $out_h))
            (i32.store (i32.const 8) (i32.const 1024))
            (i32.store (i32.const 12) (local.get $n))
            (i64.store (i32.const 24) (i64.const 2))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 64) (i32.const 1) (i32.const 1)))
            (i32.const 0)
          )
        )
        "#,
    )
}

#[test]
fn wasm_domain_enforces_default_deny_logging() {
    let kernel = Kernel::new(2);
    let m = log_guest_module();

    // Default-deny CapTable rejects OP_LOG silently without recording logs.
    let mut denied_spec = DomainSpec::new(Arc::clone(&m), "run");
    denied_spec.caps = CapTable::new();
    let denied = kernel.spawn(denied_spec).unwrap().join();
    assert!(denied.result.is_ok());
    assert!(denied.logs.is_empty());

    // Granting allow_log records the message.
    let mut ok_spec = DomainSpec::new(m, "run");
    ok_spec.caps.set_allow_log(true);
    let allowed = kernel.spawn(ok_spec).unwrap().join();
    assert_eq!(allowed.result, Ok(vec![Val::I32(0)]));
    assert_eq!(allowed.logs, vec!["hello".to_owned()]);
}

#[test]
fn malicious_infinite_loop_wasm_is_preempted_and_terminated_without_starving_peers() {
    // 1-worker kernel proves fuel-slice preemption allows a peer domain to
    // finish even while a hostile domain spins forever.
    let kernel = Kernel::new(1);
    let bad_mod = compile_wat(
        r#"(module (func (export "spin") (result i32) (loop $l (br $l)) (i32.const 0)))"#,
    );
    let ok_mod = compile_wat(
        r#"
        (module
          (func (export "sum") (result i32)
            (local $i i32) (local $s i32)
            (loop $l
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (local.set $s (i32.add (local.get $s) (local.get $i)))
              (br_if $l (i32.lt_s (local.get $i) (i32.const 10)))
            )
            (local.get $s)
          )
        )
        "#,
    );

    let mut bad_spec = DomainSpec::new(bad_mod, "spin");
    bad_spec.config = InstanceConfig {
        fuel_budget: 2_000_000,
        fuel_slice: 10_000,
        ..InstanceConfig::default()
    };
    let mut ok_spec = DomainSpec::new(ok_mod, "sum");
    ok_spec.config.fuel_slice = 10_000;

    let bad_handle = kernel.spawn(bad_spec).unwrap();
    let ok_handle = kernel.spawn(ok_spec).unwrap();

    assert_eq!(ok_handle.join().result, Ok(vec![Val::I32(55)]));
    let bad_out = bad_handle.join();
    assert_eq!(bad_out.result, Err(Trap::OutOfFuel));
    assert!(bad_out.yields > 0, "expected preemptive fuel yields");
}

#[test]
fn two_isolated_wasm_domains_communicate_over_kernel_capability_ipc() {
    let kernel = Kernel::new(4);
    let m = echo_ipc_module();

    let (host_to_a_tx, host_to_a_rx) = kernel.create_channel(4, 4096);
    let (a_to_b_tx, a_to_b_rx) = kernel.create_channel(4, 4096);
    let (b_to_host_tx, b_to_host_rx) = kernel.create_channel(4, 4096);

    let mut caps_a = CapTable::new();
    let h_a_in = caps_a.insert(host_to_a_rx).unwrap();
    let h_a_out = caps_a.insert(a_to_b_tx).unwrap();
    let mut spec_a = DomainSpec::new(Arc::clone(&m), "echo");
    spec_a.caps = caps_a;
    spec_a.args = vec![
        Val::I32(h_a_in.raw() as i32),
        Val::I32(h_a_out.raw() as i32),
        Val::I32(1),
    ];

    let mut caps_b = CapTable::new();
    let h_b_in = caps_b.insert(a_to_b_rx).unwrap();
    let h_b_out = caps_b.insert(b_to_host_tx).unwrap();
    let mut spec_b = DomainSpec::new(m, "echo");
    spec_b.caps = caps_b;
    spec_b.args = vec![
        Val::I32(h_b_in.raw() as i32),
        Val::I32(h_b_out.raw() as i32),
        Val::I32(2),
    ];

    let dom_a = kernel.spawn(spec_a).unwrap();
    let dom_b = kernel.spawn(spec_b).unwrap();

    host_to_a_tx.send_host(vec![10, 20, 30]).unwrap();
    drop(host_to_a_tx);

    assert_eq!(dom_a.join().result, Ok(vec![Val::I32(0)]));
    assert_eq!(dom_b.join().result, Ok(vec![Val::I32(0)]));
    assert_eq!(b_to_host_rx.recv_host().unwrap(), vec![13, 20, 30]);
}

#[test]
fn smp_completion_ring_multiplexes_16_wasm_domains_and_exposes_pollable_fd() {
    let kernel = Kernel::new(4);
    let m = echo_ipc_module();
    let mut ring = CompletionRing::new().expect("create CompletionRing");

    // 1. Verify `ring.as_raw_fd()` wakes `libc::poll` when a background domain completes.
    {
        let (in_tx, in_rx) = kernel.create_channel(2, 4096);
        let (out_tx, out_rx) = kernel.create_channel(2, 4096);
        let mut caps = CapTable::new();
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();
        let mut spec = DomainSpec::new(Arc::clone(&m), "echo");
        spec.caps = caps;
        spec.args = vec![
            Val::I32(h_in.raw() as i32),
            Val::I32(h_out.raw() as i32),
            Val::I32(5),
        ];
        let handle = kernel.spawn(spec).unwrap();

        ring.submit(Sqe::RecvChannel {
            user_data: 1000,
            endpoint: out_rx,
        })
        .unwrap();
        ring.submit(Sqe::JoinDomain {
            user_data: 1001,
            handle,
        })
        .unwrap();

        in_tx.send_blocking(vec![37]).unwrap();
        drop(in_tx);

        let mut pfd = libc::pollfd {
            fd: ring.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: Valid pointer to single `pollfd`.
        let ready = unsafe { libc::poll(&raw mut pfd, 1, 5000) };
        assert!(
            ready > 0,
            "CompletionRing fd must become readable on completion"
        );

        let mut got_msg = None;
        let mut got_join = false;
        while got_msg.is_none() || !got_join {
            for cqe in ring.submit_and_wait(1).unwrap() {
                match (cqe.user_data, cqe.result) {
                    (1000, CqeResult::Received(Ok(bytes))) => got_msg = Some(bytes),
                    (1001, CqeResult::DomainJoined(out)) => {
                        assert_eq!(out.result, Ok(vec![Val::I32(0)]));
                        got_join = true;
                    }
                    other => panic!("unexpected cqe: {other:?}"),
                }
            }
        }
        assert_eq!(got_msg, Some(vec![42]));
    }

    // 2. Drive 16 concurrent domains + timeout + cancellation through one `CompletionRing`.
    let mut expected_replies = 0usize;
    let mut expected_joins = 0usize;
    let mut expected_sends = 0usize;

    ring.submit(Sqe::Timeout {
        user_data: 9000,
        duration: Duration::from_secs(30),
    })
    .unwrap();

    for i in 0..16u64 {
        let (in_tx, in_rx) = kernel.create_channel(2, 4096);
        let (out_tx, out_rx) = kernel.create_channel(2, 4096);
        let mut caps = CapTable::new();
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();
        let mut spec = DomainSpec::new(Arc::clone(&m), "echo");
        spec.caps = caps;
        spec.args = vec![
            Val::I32(h_in.raw() as i32),
            Val::I32(h_out.raw() as i32),
            Val::I32((i + 1) as i32),
        ];
        let handle = kernel.spawn(spec).unwrap();

        ring.submit(Sqe::SendChannel {
            user_data: 100 + i,
            endpoint: in_tx,
            data: vec![10],
        })
        .unwrap();
        ring.submit(Sqe::RecvChannel {
            user_data: 200 + i,
            endpoint: out_rx,
        })
        .unwrap();
        ring.submit(Sqe::JoinDomain {
            user_data: 300 + i,
            handle,
        })
        .unwrap();
    }

    let mut replies: Vec<Option<Vec<u8>>> = vec![None; 16];
    while expected_sends < 16 || expected_replies < 16 || expected_joins < 16 {
        for cqe in ring.submit_and_wait(1).unwrap() {
            match cqe.user_data {
                100..=115 => {
                    assert!(matches!(cqe.result, CqeResult::Sent(Ok(()))));
                    expected_sends += 1;
                }
                200..=215 => {
                    let idx = (cqe.user_data - 200) as usize;
                    let CqeResult::Received(Ok(bytes)) = cqe.result else {
                        panic!("expected Received(Ok), got {:?}", cqe.result);
                    };
                    replies[idx] = Some(bytes);
                    expected_replies += 1;
                }
                300..=315 => {
                    let CqeResult::DomainJoined(out) = cqe.result else {
                        panic!("expected DomainJoined, got {:?}", cqe.result);
                    };
                    assert_eq!(out.result, Ok(vec![Val::I32(0)]));
                    expected_joins += 1;
                }
                other => panic!("unexpected user_data {other}: {:?}", cqe.result),
            }
        }
    }
    for (i, r) in replies.iter().enumerate() {
        assert_eq!(r.as_deref(), Some(&[10 + (i as u8) + 1][..]));
    }

    ring.submit(Sqe::Cancel {
        user_data: 9001,
        target_user_data: 9000,
    })
    .unwrap();
    let cancel_cqes = ring.submit_and_wait(2).unwrap();
    assert!(
        cancel_cqes
            .iter()
            .any(|c| c.user_data == 9000 && matches!(c.result, CqeResult::Canceled))
    );
    assert!(
        cancel_cqes
            .iter()
            .any(|c| c.user_data == 9001 && matches!(c.result, CqeResult::CancelResult(true)))
    );
}

#[test]
fn wasm_unicode_and_regexp_abi_parity_handles_and_bounds() {
    use shoken::{Imports, Store};

    let mut store = Store::new(InstanceConfig::default());
    let u_inst = store
        .instantiate(common::unicode_module(), &Imports::new())
        .expect("instantiate shomado_unicode.wasm");
    let mut rx_imports = Imports::new();
    rx_imports.add_instance("unicode", &store, u_inst);
    let rx_inst = store
        .instantiate(common::regexp_module(), &rx_imports)
        .expect("instantiate shomado_regexp.wasm");

    let call_u = |store: &mut Store, name: &str, args: &[Val]| -> Vec<Val> {
        store
            .call(u_inst, name, args)
            .unwrap_or_else(|e| panic!("unicode.{name} failed: {e:?}"))
    };
    let call_rx = |store: &mut Store, name: &str, args: &[Val]| -> Vec<Val> {
        store
            .call(rx_inst, name, args)
            .unwrap_or_else(|e| panic!("regexp.{name} failed: {e:?}"))
    };

    let stage_u_name = |store: &mut Store, s: &str| {
        let bytes = s.as_bytes();
        call_u(store, "u_name_reset", &[Val::I32(bytes.len() as i32)]);
        for chunk in bytes.chunks(8) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            call_u(
                store,
                "u_name_write_u64",
                &[Val::I64(word as i64), Val::I32(chunk.len() as i32)],
            );
        }
    };
    stage_u_name(&mut store, "ASCII");
    let Val::I32(ascii_id) = call_u(&mut store, "u_lookup_staged", &[Val::I32(0)])[0] else {
        panic!("expected i32");
    };
    assert!(ascii_id >= 0);
    assert_eq!(
        call_u(&mut store, "u_prop_range_count", &[Val::I32(ascii_id)])[0],
        Val::I32(1)
    );
    assert_eq!(
        call_u(
            &mut store,
            "u_prop_range_count",
            &[Val::I32(ascii_id + 0x1_0000)]
        )[0],
        Val::I32(0)
    );
    assert_eq!(
        call_u(
            &mut store,
            "u_prop_range_packed",
            &[Val::I32(ascii_id + 0x1_0000), Val::I32(0)]
        )[0],
        Val::I64(-1)
    );
    assert_eq!(
        call_u(&mut store, "u_is_id_start", &[Val::I32('π' as i32)])[0],
        Val::I32(1)
    );
    assert_eq!(
        call_u(&mut store, "u_is_id_start", &[Val::I32(-1)])[0],
        Val::I32(0)
    );

    let stage_rx = |store: &mut Store, which: i32, s: &str| {
        let units: Vec<u16> = s.encode_utf16().collect();
        assert_eq!(
            call_rx(
                store,
                "rx_buf_reset",
                &[Val::I32(which), Val::I32(units.len() as i32)]
            )[0],
            Val::I32(0)
        );
        for chunk in units.chunks(4) {
            let mut word = 0u64;
            for (i, &u) in chunk.iter().enumerate() {
                word |= u64::from(u) << (i * 16);
            }
            assert_eq!(
                call_rx(
                    store,
                    "rx_buf_write_u64",
                    &[
                        Val::I32(which),
                        Val::I64(word as i64),
                        Val::I32(chunk.len() as i32)
                    ]
                )[0],
                Val::I32(0)
            );
        }
    };

    stage_rx(&mut store, 0, "(?<w>\\w+)-\\k<w>");
    stage_rx(&mut store, 1, "i");
    let Val::I64(h1) = call_rx(&mut store, "rx_compile", &[])[0] else {
        panic!("expected i64 handle");
    };
    assert_eq!(h1, 1i64 << 32);
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(1));

    stage_rx(&mut store, 2, "Foo-foo");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(1)
    );
    stage_rx(&mut store, 2, "nope");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(0)
    );

    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(0)
    );
    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(-1)
    );
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(0));

    stage_rx(&mut store, 0, "bar");
    stage_rx(&mut store, 1, "");
    let Val::I64(h2) = call_rx(&mut store, "rx_compile", &[])[0] else {
        panic!("expected i64 handle");
    };
    assert_eq!(h2, 2i64 << 32);
    assert_eq!(
        call_rx(&mut store, "rx_free", &[Val::I64(h1)])[0],
        Val::I32(-1)
    );
    assert_eq!(call_rx(&mut store, "rx_live_count", &[])[0], Val::I32(1));
    stage_rx(&mut store, 2, "bar");
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h2), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(1)
    );
    assert_eq!(
        call_rx(
            &mut store,
            "rx_exec",
            &[Val::I64(h1), Val::I32(0), Val::I32(0)]
        )[0],
        Val::I32(-1)
    );

    stage_rx(&mut store, 0, "(unclosed");
    stage_rx(&mut store, 1, "");
    assert_eq!(call_rx(&mut store, "rx_compile", &[])[0], Val::I64(-3));
    let Val::I32(err_len) = call_rx(&mut store, "rx_error_len", &[])[0] else {
        panic!("expected i32");
    };
    assert!(err_len > 0);
}

#[test]
fn os_process_channel_host_ring_and_native_ring_io_uring_wakeup() {
    use shoken::abi::RING_OK;
    use shoken::os_ipc::OsProcessChannel;
    use shoken::{CapTable, ChannelEndpoint, CompletionRing, CqeResult, NativeRing, Rights, Sqe};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    // 1. Transfer sealed OsProcessChannel across an AF_UNIX socketpair via SCM_RIGHTS,
    //    then exercise `CompletionRing::submit_and_wait` (recv wakeup + backpressure send wakeup).
    let (sock_a, sock_b) = UnixStream::pair().expect("socketpair");
    let ch_a = Arc::new(OsProcessChannel::create(4096, 1024).expect("os channel"));
    ch_a.send_to_peer(sock_a.as_raw_fd()).expect("send_to_peer");
    let ch_b =
        Arc::new(OsProcessChannel::recv_from_peer(sock_b.as_raw_fd()).expect("recv_from_peer"));

    let rx_ep = ChannelEndpoint::from_os_channel(Arc::clone(&ch_b), Rights::RECV);
    let mut tx_ep = ChannelEndpoint::from_os_channel(Arc::clone(&ch_a), Rights::SEND);

    let sender = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        tx_ep
            .send_blocking(b"hello-via-uring".to_vec())
            .expect("send 1");
        // Now fill the 4 KiB ring from the sender thread; CompletionRing will drain it.
        for i in 0u8..8 {
            let mut payload = vec![i; 900];
            payload[0] = i;
            tx_ep.send_blocking(payload).expect("send backpressure");
        }
        tx_ep.close();
    });

    let mut host_ring = CompletionRing::new().expect("CompletionRing");
    host_ring
        .submit(Sqe::RecvChannel {
            user_data: 1,
            endpoint: rx_ep.try_clone().expect("clone rx"),
        })
        .expect("submit recv 1");
    let cqes = host_ring.submit_and_wait(1).expect("wait recv 1");
    assert_eq!(cqes.len(), 1);
    let CqeResult::Received(Ok(first)) = &cqes[0].result else {
        panic!("expected Received(Ok), got {:?}", cqes[0].result);
    };
    assert_eq!(first, b"hello-via-uring");

    for i in 0u8..8 {
        host_ring
            .submit(Sqe::RecvChannel {
                user_data: 10 + u64::from(i),
                endpoint: rx_ep.try_clone().expect("clone rx"),
            })
            .expect("submit recv");
        let cqes = host_ring.submit_and_wait(1).expect("wait recv");
        let CqeResult::Received(Ok(msg)) = &cqes[0].result else {
            panic!("expected Received(Ok) for {i}");
        };
        assert_eq!(msg.len(), 900);
        assert_eq!(msg[0], i);
    }
    // Peer close wakes parked recv with ChannelError::Closed.
    host_ring
        .submit(Sqe::RecvChannel {
            user_data: 99,
            endpoint: rx_ep,
        })
        .expect("submit closed recv");
    let cqes = host_ring.submit_and_wait(1).expect("wait closed");
    assert!(matches!(
        cqes[0].result,
        CqeResult::Received(Err(shoken::ChannelError::Closed))
    ));
    sender.join().expect("sender join");

    // 2. NativeRing blocking send + backpressure wakeup + recv wakeup over OsProcessChannel.
    let (native_tx, native_rx) = ChannelEndpoint::os_process_pair(4096, 1024).expect("pair");
    let (reply_tx, reply_rx) = ChannelEndpoint::os_process_pair(4096, 1024).expect("reply pair");
    let mut caps = CapTable::default();
    let tx_h = caps.insert(native_tx).expect("insert tx").raw();
    let reply_rx_h = caps.insert(reply_rx).expect("insert reply_rx").raw();
    let mut native = NativeRing::new(caps, None).expect("NativeRing");

    let peer = thread::spawn(move || {
        // Delay before draining so NativeRing::ipc_send hits full-ring backpressure
        // and wakes via `space_efd` `POLL_ADD`.
        thread::sleep(Duration::from_millis(15));
        let mut sum = 0u32;
        for i in 0u8..8 {
            let msg = native_rx.recv_blocking().expect("peer recv");
            assert_eq!(msg.len(), 900);
            assert_eq!(msg[0], i);
            sum += u32::from(i);
        }
        thread::sleep(Duration::from_millis(10));
        reply_tx
            .send_blocking(sum.to_le_bytes().to_vec())
            .expect("peer reply");
    });

    for i in 0u8..8 {
        let payload = vec![i; 900];
        assert_eq!(native.ipc_send(tx_h, &payload), RING_OK);
    }
    let mut reply_buf = Vec::new();
    let n = native.ipc_recv(reply_rx_h, &mut reply_buf);
    assert_eq!(n, 4);
    assert_eq!(u32::from_le_bytes(reply_buf[..4].try_into().unwrap()), 28);
    peer.join().expect("peer join");

    // 3. Cancelling a parked `OP_IPC_RECV` on an `OsProcessChannel` must prune its
    //    internal `OsChannelWake` poll and never hang a subsequent `ring_enter`.
    let (_idle_tx, idle_rx) = ChannelEndpoint::os_process_pair(4096, 256).expect("idle pair");
    let mut c2 = CapTable::default();
    let idle_h = c2.insert(idle_rx).expect("insert idle_rx").raw();
    let mut ring2 = NativeRing::new(c2, None).expect("NativeRing 2");
    let mut dst = [0u8; 64];
    let recv_sqe = shoken::NativeSqe {
        opcode: shoken::abi::OP_IPC_RECV,
        handle: idle_h,
        ptr: dst.as_mut_ptr() as usize,
        len: dst.len() as u32,
        user_data: 777,
        ..shoken::NativeSqe::default()
    };
    let mut cqes = [shoken::abi::GuestCqe::default(); 4];
    assert_eq!(ring2.ring_enter(&[recv_sqe], &mut cqes, 0), 0);
    let cancel_sqe = shoken::NativeSqe {
        opcode: shoken::abi::OP_CANCEL,
        arg: 777,
        user_data: 778,
        ..shoken::NativeSqe::default()
    };
    let n = ring2.ring_enter(&[cancel_sqe], &mut cqes, 2);
    assert_eq!(n, 2);
    // Subsequent blocking enter with zero remaining user ops must return 0 immediately.
    assert_eq!(ring2.ring_enter(&[], &mut cqes, 1), 0);

    // 4. Abrupt peer death (hangup on peer liveness fd without calling `close_sender`)
    //    must immediately wake parked `CompletionRing` and `NativeRing` receivers with `Closed`.
    let (peer_sock, local_sock) = UnixStream::pair().expect("liveness socketpair");
    let ch_live = Arc::new(
        OsProcessChannel::create(4096, 256)
            .expect("live ch")
            .with_peer_hangup_fd(local_sock.into()),
    );
    let live_rx = ChannelEndpoint::from_os_channel(Arc::clone(&ch_live), Rights::RECV);
    let killer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        drop(peer_sock);
    });
    let mut live_ring = CompletionRing::new().expect("CompletionRing live");
    live_ring
        .submit(Sqe::RecvChannel {
            user_data: 500,
            endpoint: live_rx,
        })
        .expect("submit live recv");
    let live_cqes = live_ring.submit_and_wait(1).expect("wait live death");
    assert!(matches!(
        live_cqes[0].result,
        CqeResult::Received(Err(shoken::ChannelError::Closed))
    ));
    killer.join().expect("killer join");
}

#[test]
fn os_process_channel_kernel_wasm_domain_ring_enter_wakeup() {
    use shoken::abi::{OP_IPC_RECV, OP_IPC_SEND};
    use shoken::{CapTable, ChannelEndpoint, DomainSpec, Kernel};
    use std::thread;
    use std::time::Duration;

    let (to_guest_tx, to_guest_rx) =
        ChannelEndpoint::os_process_pair(4096, 1024).expect("to_guest pair");
    let (from_guest_tx, from_guest_rx) =
        ChannelEndpoint::os_process_pair(4096, 1024).expect("from_guest pair");

    let mut caps = CapTable::default();
    let h0 = caps.insert(to_guest_rx).expect("h0").raw();
    let h1 = caps.insert(from_guest_tx).expect("h1").raw();

    // Guest WASM module:
    //   1. Blocks on `sho.ring_enter(OP_IPC_RECV, handle=h0)` until peer sends a 4-byte token.
    //   2. Sends 8 back-to-back 900-byte replies on `handle=h1` (4 KiB ring -> triggers
    //      backpressure + `space_efd` `POLL_ADD` wakeup inside the kernel worker `io_uring`).
    //   3. Returns the received token as `i32`.
    let wat = format!(
        r#"(module
          (import "sho" "ring_enter" (func $ring_enter (param i32 i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (func (export "run") (result i32)
            (local $i i32)
            ;; SQE at offset 0 (32 bytes): OP_IPC_RECV on handle h0, ptr=256, len=64, ud=1
            (i32.store16 (i32.const 0) (i32.const {OP_IPC_RECV}))
            (i32.store16 (i32.const 2) (i32.const 0))
            (i32.store   (i32.const 4) (i32.const {h0}))
            (i32.store   (i32.const 8) (i32.const 256))
            (i32.store   (i32.const 12) (i32.const 64))
            (i64.store   (i32.const 16) (i64.const 0))
            (i64.store   (i32.const 24) (i64.const 1))
            (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 64) (i32.const 1) (i32.const 1)))

            ;; Send 8 messages of 900 bytes each from ptr=512 on handle h1.
            (local.set $i (i32.const 0))
            (loop $L
              (i32.store8 (i32.const 512) (local.get $i))
              (i32.store16 (i32.const 0) (i32.const {OP_IPC_SEND}))
              (i32.store16 (i32.const 2) (i32.const 0))
              (i32.store   (i32.const 4) (i32.const {h1}))
              (i32.store   (i32.const 8) (i32.const 512))
              (i32.store   (i32.const 12) (i32.const 900))
              (i64.store   (i32.const 16) (i64.const 0))
              (i64.store   (i32.const 24) (i64.extend_i32_u (local.get $i)))
              (drop (call $ring_enter (i32.const 0) (i32.const 1) (i32.const 64) (i32.const 1) (i32.const 1)))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $L (i32.lt_u (local.get $i) (i32.const 8)))
            )
            (i32.load (i32.const 256))
          )
        )"#
    );
    let wasm = wast::parser::parse::<wast::Wat>(
        &wast::parser::ParseBuffer::new(&wat).expect("parse buffer"),
    )
    .expect("parse wat")
    .encode()
    .expect("encode wat");
    let engine = Engine::new();
    let module = engine.compile(&wasm).expect("compile");

    let kernel = Kernel::new(1);
    let mut spec = DomainSpec::new(module, "run");
    spec.caps = caps;
    let handle = kernel.spawn(spec).expect("spawn");

    let peer = thread::spawn(move || {
        // Delay so the WASM domain parks inside worker `io_uring` `POLL_ADD` first.
        thread::sleep(Duration::from_millis(20));
        to_guest_tx
            .send_blocking(0x1234_5678u32.to_le_bytes().to_vec())
            .expect("send token");
        // Delay slightly before draining so the guest fills the 4 KiB ring and hits backpressure.
        thread::sleep(Duration::from_millis(20));
        for i in 0u8..8 {
            let msg = from_guest_rx.recv_blocking().expect("recv reply");
            assert_eq!(msg.len(), 900);
            assert_eq!(msg[0], i);
        }
    });

    let outcome = handle.join();
    peer.join().expect("peer join");
    let vals = outcome.result.expect("domain ok");
    assert_eq!(vals, vec![Val::I32(0x1234_5678)]);
}
