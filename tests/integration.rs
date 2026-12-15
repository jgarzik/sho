//! End-to-end integration tests for the `sho` x86-64-v3 WASM microkernel and
//! the pure-Rust `wasm/js` JavaScript interpreter component.

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use sho::compile::CompiledModule;
use sho::ipc::CapTable;
use sho::kernel::{DomainOutcome, DomainSpec, Kernel};
use sho::runtime::{InstanceConfig, Val};
use sho::trap::Trap;

/// Compiles `wasm/js` to `wasm32-unknown-unknown` once per test binary and
/// returns the compiled native x86-64-v3 module.
fn js_wasm_module() -> Arc<CompiledModule> {
    static JS_MOD: OnceLock<Arc<CompiledModule>> = OnceLock::new();
    Arc::clone(JS_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let manifest = root.join("wasm/js/Cargo.toml");
        let output = Command::new("cargo")
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
            ])
            .output()
            .expect("invoke cargo to build wasm/js component");
        assert!(
            output.status.success(),
            "building wasm/js failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path = root.join("wasm/js/target/wasm32-unknown-unknown/release/sho_js.wasm");
        let bytes = std::fs::read(&wasm_path).expect("read compiled sho_js.wasm");
        CompiledModule::from_bytes(&bytes)
            .expect("decode, validate, and x64-JIT compile sho_js.wasm")
    }))
}

fn eval_js_scripts(
    kernel: &Kernel,
    scripts: &[&str],
    allow_log: bool,
    fuel_budget: u64,
) -> (DomainOutcome, Vec<String>) {
    let compiled = js_wasm_module();
    let (in_tx, in_rx) = kernel.create_channel(scripts.len().max(1) + 1, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(scripts.len().max(1) + 1, 256 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(allow_log);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(compiled, "eval_ipc");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        fuel_budget,
        fuel_slice: 20_000,
        max_memory_pages: 512,
    };

    let handle = kernel.spawn(spec).unwrap();
    for s in scripts {
        in_tx.send_host(s.as_bytes().to_vec()).unwrap();
    }
    drop(in_tx);

    let outcome = handle.join();
    let mut replies = Vec::new();
    while let Ok(msg) = out_rx.recv_host() {
        replies.push(String::from_utf8(msg).unwrap());
    }
    (outcome, replies)
}

#[test]
fn js_interpreter_in_wasm_evaluates_closures_objects_arrays_and_exceptions() {
    let kernel = Kernel::new(2);
    let script = r#"
        function makeAdder(base) {
            return (x) => base + x;
        }
        const add10 = makeAdder(10);

        function fib(n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }

        const nums = [1, 2, 3, 4, 5];
        const doubled = nums.filter(x => x % 2 === 1).map(x => add10(x * 2));

        let caught = "";
        try {
            throw "boom-" + fib(8);
        } catch (e) {
            caught = e;
        }

        const obj = { sum: doubled[0] + doubled[1] + doubled[2], caught: caught, len: "hello".toUpperCase().length };
        console.log("computed", obj.sum, obj.caught);
        JSON.stringify(obj);
    "#;

    let (outcome, replies) = eval_js_scripts(&kernel, &[script], true, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert_eq!(outcome.logs, vec!["computed 48 boom-21"]);
    assert_eq!(replies, vec![r#"{"caught":"boom-21","len":5,"sum":48}"#]);
}

#[test]
fn js_domain_persists_realm_state_and_enforces_default_deny_logging() {
    let kernel = Kernel::new(2);
    let scripts = [
        "let counter = 10; console.log('secret'); counter",
        "counter += 32; counter",
    ];
    // allow_log = false -> console.log silently denied by default-deny capability table.
    let (outcome, replies) = eval_js_scripts(&kernel, &scripts, false, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert!(outcome.logs.is_empty(), "log capability was not granted");
    assert_eq!(replies, vec!["10", "42"]);
}

#[test]
fn malicious_infinite_loop_js_is_preempted_and_terminated_without_starving_peers() {
    // 1-worker kernel proves fuel-slice preemption allows a peer JS domain to
    // finish even while a hostile JS domain spins in `while (true) {}`.
    let kernel = Kernel::new(1);
    let compiled = js_wasm_module();

    // Hostile domain: infinite loop capped by fuel budget.
    let (bad_in_tx, bad_in_rx) = kernel.create_channel(2, 64 * 1024);
    let (bad_out_tx, _bad_out_rx) = kernel.create_channel(2, 64 * 1024);
    let mut bad_caps = CapTable::new();
    let h_bad_in = bad_caps.insert(bad_in_rx).unwrap();
    let h_bad_out = bad_caps.insert(bad_out_tx).unwrap();
    let mut bad_spec = DomainSpec::new(Arc::clone(&compiled), "eval_ipc");
    bad_spec.caps = bad_caps;
    bad_spec.args = vec![
        Val::I32(h_bad_in.raw() as i32),
        Val::I32(h_bad_out.raw() as i32),
    ];
    bad_spec.config = InstanceConfig {
        fuel_budget: 150_000,
        fuel_slice: 10_000,
        max_memory_pages: 512,
    };

    // Healthy peer domain.
    let (ok_in_tx, ok_in_rx) = kernel.create_channel(2, 64 * 1024);
    let (ok_out_tx, ok_out_rx) = kernel.create_channel(2, 64 * 1024);
    let mut ok_caps = CapTable::new();
    let h_ok_in = ok_caps.insert(ok_in_rx).unwrap();
    let h_ok_out = ok_caps.insert(ok_out_tx).unwrap();
    let mut ok_spec = DomainSpec::new(compiled, "eval_ipc");
    ok_spec.caps = ok_caps;
    ok_spec.args = vec![
        Val::I32(h_ok_in.raw() as i32),
        Val::I32(h_ok_out.raw() as i32),
    ];
    ok_spec.config.fuel_slice = 10_000;

    let bad_handle = kernel.spawn(bad_spec).unwrap();
    let ok_handle = kernel.spawn(ok_spec).unwrap();

    bad_in_tx.send_host(b"while (true) {}".to_vec()).unwrap();
    drop(bad_in_tx);

    ok_in_tx
        .send_host(b"let s = 0; for (let i = 1; i <= 10; i++) s += i; s".to_vec())
        .unwrap();
    drop(ok_in_tx);

    let ok_out = ok_handle.join();
    assert_eq!(ok_out.result, Ok(vec![Val::I32(0)]));
    assert_eq!(ok_out_rx.recv_host().unwrap(), b"55");

    let bad_out = bad_handle.join();
    assert_eq!(bad_out.result, Err(Trap::OutOfFuel));
    assert!(bad_out.yields > 0, "expected preemptive fuel yields");
}

#[test]
fn two_isolated_js_domains_communicate_over_kernel_capability_ipc() {
    let kernel = Kernel::new(4);
    let compiled = js_wasm_module();

    // Shared peer channels connecting JS Domain A -> JS Domain B and B -> A.
    let (a_to_b_tx, a_to_b_rx) = kernel.create_channel(4, 64 * 1024);
    let (b_to_a_tx, b_to_a_rx) = kernel.create_channel(4, 64 * 1024);

    // Control channels for Domain A and Domain B.
    let (a_in_tx, a_in_rx) = kernel.create_channel(2, 64 * 1024);
    let (a_out_tx, a_out_rx) = kernel.create_channel(2, 64 * 1024);
    let (b_in_tx, b_in_rx) = kernel.create_channel(2, 64 * 1024);
    let (b_out_tx, b_out_rx) = kernel.create_channel(2, 64 * 1024);

    let mut caps_a = CapTable::new();
    let h_a_in = caps_a.insert(a_in_rx).unwrap();
    let h_a_out = caps_a.insert(a_out_tx).unwrap();
    let h_a_send_b = caps_a.insert(a_to_b_tx).unwrap();
    let h_a_recv_b = caps_a.insert(b_to_a_rx).unwrap();

    let mut caps_b = CapTable::new();
    let h_b_in = caps_b.insert(b_in_rx).unwrap();
    let h_b_out = caps_b.insert(b_out_tx).unwrap();
    let h_b_recv_a = caps_b.insert(a_to_b_rx).unwrap();
    let h_b_send_a = caps_b.insert(b_to_a_tx).unwrap();

    let mut spec_a = DomainSpec::new(Arc::clone(&compiled), "eval_ipc");
    spec_a.caps = caps_a;
    spec_a.args = vec![
        Val::I32(h_a_in.raw() as i32),
        Val::I32(h_a_out.raw() as i32),
    ];

    let mut spec_b = DomainSpec::new(compiled, "eval_ipc");
    spec_b.caps = caps_b;
    spec_b.args = vec![
        Val::I32(h_b_in.raw() as i32),
        Val::I32(h_b_out.raw() as i32),
    ];

    let dom_a = kernel.spawn(spec_a).unwrap();
    let dom_b = kernel.spawn(spec_b).unwrap();

    let script_a = format!(
        "ipc.send({}, '21'); const reply = ipc.recv({}); 'got:' + reply;",
        h_a_send_b.raw(),
        h_a_recv_b.raw()
    );
    let script_b = format!(
        "const req = parseInt(ipc.recv({})); ipc.send({}, '' + (req * 2)); 'served';",
        h_b_recv_a.raw(),
        h_b_send_a.raw()
    );

    a_in_tx.send_host(script_a.into_bytes()).unwrap();
    b_in_tx.send_host(script_b.into_bytes()).unwrap();
    drop(a_in_tx);
    drop(b_in_tx);

    assert_eq!(dom_a.join().result, Ok(vec![Val::I32(0)]));
    assert_eq!(dom_b.join().result, Ok(vec![Val::I32(0)]));
    assert_eq!(a_out_rx.recv_host().unwrap(), b"got:42");
    assert_eq!(b_out_rx.recv_host().unwrap(), b"served");
}

#[test]
fn smp_parallel_js_domains_spawn_and_teardown_cleanly() {
    let kernel = Kernel::new(4);
    let compiled = js_wasm_module();
    let mut handles = Vec::new();
    let mut receivers = Vec::new();

    for i in 0..16 {
        let (in_tx, in_rx) = kernel.create_channel(2, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(2, 64 * 1024);
        let mut caps = CapTable::new();
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = DomainSpec::new(Arc::clone(&compiled), "eval_ipc");
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        handles.push(kernel.spawn(spec).unwrap());

        let code = format!("let x = {i}; x * x + 1");
        in_tx.send_host(code.into_bytes()).unwrap();
        drop(in_tx);
        receivers.push((i, out_rx));
    }

    for h in handles {
        assert_eq!(h.join().result, Ok(vec![Val::I32(0)]));
    }
    for (i, rx) in receivers {
        let expected = format!("{}", i * i + 1);
        assert_eq!(
            String::from_utf8(rx.recv_host().unwrap()).unwrap(),
            expected
        );
    }
}
