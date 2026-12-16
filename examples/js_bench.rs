//! Zero-dependency reproducible benchmark harness for the compiled JS-to-WASM
//! engine (`wasm/js`) running on `sho`'s x86-64-v3 backend, with optional
//! reference comparison against a local `node` binary if installed.
//!
//! Run with:
//! `cargo run --release --example js_bench`

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sho::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Module, Val};

fn build_js_module() -> Arc<Module> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let wasm_dir = root.join("wasm/js");
    let manifest = wasm_dir.join("Cargo.toml");
    let status = Command::new("cargo")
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
        .status()
        .expect("invoke cargo to build wasm/js");
    assert!(status.success(), "building wasm/js failed");
    let bytes = std::fs::read(wasm_dir.join("target/wasm32-unknown-unknown/release/sho_js.wasm"))
        .expect("read sho_js.wasm");
    Engine::new().compile(&bytes).expect("compile sho_js.wasm")
}

fn run_sho_script(kernel: &Kernel, js_mod: &Arc<Module>, script: &str) -> (Duration, String) {
    let t0 = Instant::now();
    let (in_tx, in_rx) = kernel.create_channel(4, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 256 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 1024,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).unwrap();
    in_tx.send_host(script.as_bytes().to_vec()).unwrap();
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    let reply = String::from_utf8(out_rx.recv_host().unwrap()).unwrap();
    assert!(!reply.starts_with("Error: "), "benchmark error: {reply}");
    (t0.elapsed(), reply)
}

fn run_sho_steady(
    kernel: &Kernel,
    js_mod: &Arc<Module>,
    script: &str,
    runs: usize,
) -> (Duration, String) {
    let (in_tx, in_rx) = kernel.create_channel(runs + 2, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(runs + 2, 256 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc");
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 1024,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).unwrap();
    // Warmup one message
    in_tx.send_blocking(b"1 + 1".to_vec()).unwrap();
    let _ = out_rx.recv_blocking().unwrap();

    let mut best = Duration::MAX;
    let mut last_reply = String::new();
    for _ in 0..runs {
        let t0 = Instant::now();
        in_tx.send_blocking(script.as_bytes().to_vec()).unwrap();
        let reply = out_rx.recv_blocking().unwrap();
        let elapsed = t0.elapsed();
        if elapsed < best {
            best = elapsed;
        }
        last_reply = String::from_utf8(reply).unwrap();
        assert!(
            !last_reply.starts_with("Error: "),
            "steady benchmark error: {last_reply}"
        );
    }
    drop(in_tx);
    assert_eq!(handle.join().result, Ok(vec![Val::I32(0)]));
    (best, last_reply)
}

fn run_node_if_available(script: &str) -> Option<Duration> {
    let t0 = Instant::now();
    let out = Command::new("node").args(["-e", script]).output().ok()?;
    if out.status.success() {
        Some(t0.elapsed())
    } else {
        None
    }
}

fn main() {
    let t_build = Instant::now();
    let js_mod = build_js_module();
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let kernel = Kernel::new(1);

    let cases: &[(&str, &str)] = &[
        ("cold_expr_1_plus_2", "1 + 2"),
        (
            "numeric_loop_1m",
            "let s = 0; for (let i = 0; i < 1000000; i++) { s += i; } s",
        ),
        (
            "recursive_fib_24",
            "function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } fib(24)",
        ),
        (
            "object_shapes_100k",
            "let o = { a: 1, b: 2, c: 3 }; let s = 0; for (let i = 0; i < 100000; i++) { o.a = i; s += o.a + o.b + o.c; } s",
        ),
        (
            "array_map_filter_20k",
            "const a = []; for (let i = 0; i < 20000; i++) a.push(i); const r = a.filter(x => (x & 1) === 0).map(x => x * 2); r.length",
        ),
        (
            "closure_calls_100k",
            "function mk(b) { let acc = b; return (x) => { acc += x; return acc; }; } const f = mk(0); let r = 0; for (let i = 0; i < 100000; i++) r = f(1); r",
        ),
        (
            "cyclic_gc_10k",
            "let keep = { tag: 42 }; for (let i = 0; i < 10000; i++) { let a = { i: i }; let b = { a: a }; a.b = b; } keep.tag",
        ),
        (
            "eval_compile_unload_200",
            "let s = 0; for (let i = 0; i < 200; i++) { s += eval(i + ' + 1'); } s",
        ),
    ];

    println!("sho compiled JS-to-WASM benchmark (sho_js.wasm build+JIT: {build_ms:.1} ms)");
    println!(
        "{:<26} {:>12} {:>12} {:>12}  result",
        "benchmark", "sho cold", "sho warm", "node -e"
    );
    println!("{}", "-".repeat(78));

    for &(name, script) in cases {
        let (cold, res) = run_sho_script(&kernel, &js_mod, script);
        let (warm, _) = run_sho_steady(&kernel, &js_mod, script, 3);
        let node_str = match run_node_if_available(script) {
            Some(d) => format!("{:>9.2} ms", d.as_secs_f64() * 1000.0),
            None => "        n/a".to_owned(),
        };
        println!(
            "{:<26} {:>9.2} ms {:>9.2} ms {:>12}  {}",
            name,
            cold.as_secs_f64() * 1000.0,
            warm.as_secs_f64() * 1000.0,
            node_str,
            res
        );
    }
}
