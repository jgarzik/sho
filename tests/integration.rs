//! End-to-end integration tests for the `shoken` x86-64-v3 WASM microkernel and
//! the pure-Rust `wasm/js` JavaScript interpreter component.

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use std::time::Duration;

use shoken::{
    CapTable, CompletionRing, CqeResult, DomainOutcome, DomainSpec, Engine, InstanceConfig, Kernel,
    Module, OP_CANCEL, OP_IPC_RECV, OP_TIMEOUT, RING_ECANCELED, RING_OK, Sqe, Trap, Val, ValType,
};

/// Compiles `wasm/js` to `wasm32-unknown-unknown` once per test binary and
/// returns the compiled native x86-64-v3 module.
fn js_wasm_module() -> Arc<Module> {
    static JS_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(JS_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/js");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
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
        let wasm_path = root.join("wasm/js/target/wasm32-unknown-unknown/release/shomado_js.wasm");
        let bytes = std::fs::read(&wasm_path).expect("read compiled shomado_js.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("decode, validate, and x64-JIT compile shomado_js.wasm")
    }))
}

fn regexp_wasm_module() -> Arc<Module> {
    static REGEXP_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(REGEXP_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/regexp");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .output()
            .expect("invoke cargo to build wasm/regexp component");
        assert!(
            output.status.success(),
            "building wasm/regexp failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path =
            root.join("wasm/regexp/target/wasm32-unknown-unknown/release/shomado_regexp.wasm");
        let bytes = std::fs::read(&wasm_path).expect("read compiled shomado_regexp.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("decode, validate, and x64-JIT compile shomado_regexp.wasm")
    }))
}

fn unicode_wasm_module() -> Arc<Module> {
    static UNICODE_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(UNICODE_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/unicode");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .output()
            .expect("invoke cargo to build wasm/unicode component");
        assert!(
            output.status.success(),
            "building wasm/unicode failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path =
            root.join("wasm/unicode/target/wasm32-unknown-unknown/release/shomado_unicode.wasm");
        let bytes = std::fs::read(&wasm_path).expect("read compiled shomado_unicode.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("decode, validate, and x64-JIT compile shomado_unicode.wasm")
    }))
}

fn js_domain_spec(compiled: Arc<Module>) -> DomainSpec {
    DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_wasm_module())
        .with_linked_module("regexp", regexp_wasm_module())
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
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = js_domain_spec(compiled);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        fuel_budget,
        fuel_slice: 20_000,
        max_memory_pages: 512,
        ..InstanceConfig::default()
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
    assert_eq!(replies, vec![r#"{"sum":48,"caught":"boom-21","len":5}"#]);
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
    bad_caps.set_allow_code_load(true);
    let h_bad_in = bad_caps.insert(bad_in_rx).unwrap();
    let h_bad_out = bad_caps.insert(bad_out_tx).unwrap();
    let mut bad_spec = js_domain_spec(Arc::clone(&compiled));
    bad_spec.caps = bad_caps;
    bad_spec.args = vec![
        Val::I32(h_bad_in.raw() as i32),
        Val::I32(h_bad_out.raw() as i32),
    ];
    bad_spec.config = InstanceConfig {
        fuel_budget: 2_000_000,
        fuel_slice: 10_000,
        max_memory_pages: 512,
        ..InstanceConfig::default()
    };

    // Healthy peer domain.
    let (ok_in_tx, ok_in_rx) = kernel.create_channel(2, 64 * 1024);
    let (ok_out_tx, ok_out_rx) = kernel.create_channel(2, 64 * 1024);
    let mut ok_caps = CapTable::new();
    ok_caps.set_allow_code_load(true);
    let h_ok_in = ok_caps.insert(ok_in_rx).unwrap();
    let h_ok_out = ok_caps.insert(ok_out_tx).unwrap();
    let mut ok_spec = js_domain_spec(compiled);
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
    caps_a.set_allow_code_load(true);
    let h_a_in = caps_a.insert(a_in_rx).unwrap();
    let h_a_out = caps_a.insert(a_out_tx).unwrap();
    let h_a_send_b = caps_a.insert(a_to_b_tx).unwrap();
    let h_a_recv_b = caps_a.insert(b_to_a_rx).unwrap();

    let mut caps_b = CapTable::new();
    caps_b.set_allow_code_load(true);
    let h_b_in = caps_b.insert(b_in_rx).unwrap();
    let h_b_out = caps_b.insert(b_out_tx).unwrap();
    let h_b_recv_a = caps_b.insert(a_to_b_rx).unwrap();
    let h_b_send_a = caps_b.insert(b_to_a_tx).unwrap();

    let mut spec_a = js_domain_spec(Arc::clone(&compiled));
    spec_a.caps = caps_a;
    spec_a.args = vec![
        Val::I32(h_a_in.raw() as i32),
        Val::I32(h_a_out.raw() as i32),
    ];

    let mut spec_b = js_domain_spec(compiled);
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
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = js_domain_spec(Arc::clone(&compiled));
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

#[test]
fn js_control_flow_operators_scoping_and_closures() {
    let kernel = Kernel::new(2);
    let script = r#"
        // Line comment and /* inline */ block comment
        /* multi-line
           block comment */
        let sum = 0;
        let i = 0;
        while (i < 10) {
            i++;
            if (i % 2 === 0) continue;
            if (i > 7) break;
            sum += i; // 1 + 3 + 5 + 7 = 16
        }

        // Prefix/postfix ++/-- and compound assignments
        let a = 10;
        const post = a++;   // 10, a=11
        const pre = ++a;    // 12, a=12
        const preD = --a;   // 11, a=11
        const postD = a--;  // 11, a=10
        a -= 2;             // 8
        a *= 3;             // 24
        a /= 4;             // 6

        // Short-circuit && and || must not evaluate RHS
        let side = 0;
        const bump = () => { side += 1; return true; };
        const sc1 = false && bump();
        const sc2 = true || bump();

        // Loose vs strict equality, relational (num + string), ternary, unary, typeof
        const eqs = [
            null == undefined,
            null === undefined,
            "5" == 5,
            "5" === 5,
            true == 1,
            false != 1,
            "abc" < "abd",
            "b" >= "b",
            3 <= 3,
            -(-5) === +5,
            !0 === true,
            typeof undefined,
            typeof null,
            typeof true,
            typeof 42,
            typeof "s",
            typeof [1],
            typeof {},
            typeof bump,
            typeof totallyUndeclaredVar
        ];

        // Block-level let shadowing + closure mutating outer variable + anonymous function expr
        let x = "outer";
        {
            let x = "inner";
            if (x !== "inner") throw "shadow failed";
        }
        const makeCounter = function named(start) {
            let n = start;
            return function(step) {
                const s = step === undefined ? 1 : step;
                n += s;
                return n;
            };
        };
        const c = makeCounter(10);
        const c1 = c();
        const c2 = c(5);

        // String += compound assignment
        let greeting = "hi";
        greeting += ", sho";

        JSON.stringify({
            sum: sum,
            updates: [post, pre, preD, postD, a],
            side: side,
            sc: [sc1, sc2],
            eqs: eqs,
            x: x,
            c: [c1, c2],
            greeting: greeting
        });
    "#;

    let (outcome, replies) = eval_js_scripts(&kernel, &[script], true, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert_eq!(
        replies,
        vec![
            r#"{"sum":16,"updates":[10,12,11,11,6],"side":0,"sc":[false,true],"eqs":[true,false,true,false,true,true,true,true,true,true,true,"undefined","object","boolean","number","string","object","object","function","undefined"],"x":"outer","c":[11,16],"greeting":"hi, sho"}"#
        ]
    );
}

#[test]
fn js_builtins_math_array_string_object_json_and_parseint() {
    let kernel = Kernel::new(2);
    let script = r#"
        const mathRes = [
            Math.floor(2.9),
            Math.ceil(2.1),
            Math.abs(-7.5),
            Math.sqrt(81),
            Math.min(5, -2, 9),
            Math.max(5, -2, 9)
        ];

        const arr = [1, 2];
        const newLen = arr.push(3, 4);
        const popped = arr.pop();
        arr[4] = 99;
        const joined = arr.join("-");

        const s = "Hello, World!";
        const strRes = [
            s.slice(0, 5),
            s.slice(-6, -1),
            s.slice(7),
            s.indexOf("World"),
            s.indexOf("missing"),
            s.toLowerCase(),
            s[1],
            "a\nb\tc\"d\\e".length
        ];

        const obj = { 1: "one", "two": 2, three: 3 };
        obj["four"] = 4;
        const keys = Object.keys(obj);

        const parsed = [parseInt("42"), parseInt("ff", 16), parseInt("nope")];
        const escaped = JSON.stringify({ q: "a\"b\\c\nd\te", bad: 1 / 0 });

        JSON.stringify({
            math: mathRes,
            arr: [newLen, popped, joined, arr.length],
            str: strRes,
            keys: keys,
            parsed: parsed,
            escaped: escaped
        });
    "#;

    let (outcome, replies) = eval_js_scripts(&kernel, &[script], true, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert_eq!(
        replies,
        vec![
            r#"{"math":[2,3,7.5,9,-2,9],"arr":[4,4,"1-2-3--99",5],"str":["Hello","World","World!",7,-1,"hello, world!","e",9],"keys":["1","two","three","four"],"parsed":[42,255,null],"escaped":"{\"q\":\"a\\\"b\\\\c\\nd\\te\",\"bad\":null}"}"#
        ]
    );
}

#[test]
fn js_error_paths_and_invalid_ipc_handles() {
    let kernel = Kernel::new(2);
    let scripts = [
        // 1. const reassignment -> TypeError
        "const k = 1; k = 2;",
        // 2. undeclared identifier -> ReferenceError (also caught inside try/catch)
        "let msg = ''; try { missingVar + 1; } catch (e) { msg = e; } msg",
        // 3. calling non-function -> TypeError
        "const x = 5; x();",
        // 4. property read on null -> TypeError
        "const n = null; n.foo;",
        // 5. syntax error: unterminated string
        "let s = \"unterminated;",
        // 6. syntax error: unterminated block comment
        "/* never closed",
        // 7. syntax error: illegal break outside loop
        "break;",
        // 8. denied/invalid IPC capability handles return -1 / null safely
        "JSON.stringify([ipc.send(99999, 'hi'), ipc.recv(99999)])",
    ];

    let (outcome, replies) = eval_js_scripts(&kernel, &scripts, true, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert_eq!(replies.len(), 8);
    assert!(
        replies[0].starts_with("Error: TypeError:"),
        "got {}",
        replies[0]
    );
    assert!(replies[1].contains("ReferenceError"), "got {}", replies[1]);
    assert!(
        replies[2].starts_with("Error: TypeError:"),
        "got {}",
        replies[2]
    );
    assert!(
        replies[3].starts_with("Error: TypeError:"),
        "got {}",
        replies[3]
    );
    assert!(
        replies[4].starts_with("Error: SyntaxError: unterminated string"),
        "got {}",
        replies[4]
    );
    assert!(
        replies[5].starts_with("Error: SyntaxError: unterminated block comment"),
        "got {}",
        replies[5]
    );
    assert!(
        replies[6].starts_with("Error: SyntaxError:"),
        "got {}",
        replies[6]
    );
    assert_eq!(replies[7], "[-1,null]");
}

#[test]
fn js_domain_handles_messages_larger_than_initial_recv_buffer_via_zircon_resize() {
    let kernel = Kernel::new(1);
    // Construct a >10 KiB script (exceeds js.wasm's initial 4 KiB recv buffer)
    // to exercise Zircon-style `-5` + `actual_len` auto-resize end to end.
    let pad = " ".repeat(10 * 1024);
    let big_script = format!("let x = 21;{pad}x * 2");
    let (outcome, replies) = eval_js_scripts(&kernel, &[&big_script], false, u64::MAX);
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    assert_eq!(replies, vec!["42"]);
}

#[test]
fn smp_completion_ring_multiplexes_16_js_domains_and_exposes_pollable_fd() {
    let kernel = Kernel::new(4);
    let compiled = js_wasm_module();
    let mut ring = CompletionRing::new().expect("create CompletionRing");

    // 1. Verify `ring.as_raw_fd()` wakes `libc::poll` when a background domain completes.
    {
        let (in_tx, in_rx) = kernel.create_channel(2, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(2, 64 * 1024);
        let mut caps = CapTable::new();
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();
        let mut spec = js_domain_spec(Arc::clone(&compiled));
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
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

        in_tx.send_blocking(b"6 * 7".to_vec()).unwrap();
        drop(in_tx);

        // External event loop readiness check via POSIX `poll()` on `CompletionRing::as_raw_fd()`.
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
        assert_eq!(got_msg, Some(b"42".to_vec()));
    }

    // 2. Drive 16 concurrent JS domains + timers + cancellation through one `CompletionRing`.
    let mut expected_replies = 0usize;
    let mut expected_joins = 0usize;
    let mut expected_sends = 0usize;

    ring.submit(Sqe::Timeout {
        user_data: 9000,
        duration: Duration::from_secs(30),
    })
    .unwrap();

    for i in 0..16u64 {
        let (in_tx, in_rx) = kernel.create_channel(2, 64 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(2, 64 * 1024);
        let mut caps = CapTable::new();
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = js_domain_spec(Arc::clone(&compiled));
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        let handle = kernel.spawn(spec).unwrap();

        ring.submit(Sqe::SendChannel {
            user_data: 100 + i,
            endpoint: in_tx,
            data: format!("({i} + 1) * 10").into_bytes(),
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

    let mut replies: Vec<Option<String>> = vec![None; 16];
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
                    replies[idx] = Some(String::from_utf8(bytes).unwrap());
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
        assert_eq!(r.as_deref(), Some(format!("{}", (i + 1) * 10).as_str()));
    }

    // Cancel the 30s timeout and verify clean cancellation.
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
fn smp_io_uring_persistent_ring_enter_race_and_teardown_stress() {
    use shoken::binary::{
        Export, ExportKind, FuncBody, FuncType, Import, ImportDesc, Instr, Limits, MemArg, MemType,
        Module as AstModule,
    };
    use shoken::validate::validate_module;

    // Build a guest module that arms BOTH an OP_IPC_RECV (ud=1) and a short OP_TIMEOUT (ud=2),
    // waits for 1 completion, then cancels whichever is still armed!
    let mut m = AstModule::default();
    m.types.push(shoken::binary::SubType::func(FuncType {
        params: vec![
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        results: vec![ValType::I32],
    }));
    m.types.push(shoken::binary::SubType::func(FuncType {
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
    // Write SQE 0 (OP_IPC_RECV handle=local 0, ptr=0, len=16, ud=1) at 64,
    // SQE 1 (OP_TIMEOUT arg=local 1, ud=2) at 96; wait for 1 CQE at 256;
    // then cancel the loser (3 - winner_ud) with ud=3 and reap!
    let body = vec![
        // SQE 0 @ 64: OP_IPC_RECV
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
        // SQE 1 @ 96: OP_TIMEOUT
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
        // ring_enter(64, 2, 256, 2, 1)
        Instr::I32Const(64),
        Instr::I32Const(2),
        Instr::I32Const(256),
        Instr::I32Const(2),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        // Load winner_ud (low i32) into local 2
        Instr::I32Const(256),
        Instr::I32Load(ma(0)),
        Instr::LocalSet(2),
        // Cancel the other (3 - winner_ud) via OP_CANCEL @ 64 (ud=3)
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
        // ring_enter(64, 1, 320, 4, 1)
        Instr::I32Const(64),
        Instr::I32Const(1),
        Instr::I32Const(320),
        Instr::I32Const(4),
        Instr::I32Const(1),
        Instr::Call(0),
        Instr::Drop,
        // Return (winner_ud, first_cancel_cqe_status)
        Instr::LocalGet(2),
        Instr::I32Const(320),
        Instr::I32Load(ma(8)),
        Instr::End,
    ];
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body,
    });
    let compiled = Engine::new()
        .compile_validated(validate_module(m).unwrap())
        .unwrap();

    // Run 32 concurrent racing domains across 4 io_uring SMP workers!
    let kernel = Kernel::new(4);
    let mut handles = Vec::new();
    let mut senders = Vec::new();
    for i in 0..32u32 {
        let (tx, rx) = kernel.create_channel(2, 64);
        let mut caps = CapTable::new();
        let h_rx = caps.insert(rx).unwrap();
        let mut spec = DomainSpec::new(Arc::clone(&compiled), "race");
        spec.caps = caps;
        // Alternate between fast timeout (1ms) and slow timeout (50ms with host send)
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
        // Cancel either canceled the still-pending op (-7) or returned OK/ENOENT if both completed.
        assert!(
            cancel_st == RING_ECANCELED || cancel_st == RING_OK || cancel_st == shoken::RING_ENOENT,
            "unexpected cancel status {cancel_st}"
        );
    }
    drop(senders);
}
