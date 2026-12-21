//! Shared guest `.wasm` module builder and `OnceLock` cache for integration tests.
//!
//! Every `wasm/<name>` crate is built with `--release --locked` against
//! `wasm32-unknown-unknown` with host `RUSTFLAGS` cleared so host-only flags
//! (such as `-C target-cpu=...` or overflow-check flags) never leak into
//! guest WebAssembly artifacts.

#![allow(dead_code)]

use std::path::Path;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use shoken::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Module, Val};

pub fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Builds `wasm/<name>` as `shomado_<name>.wasm` and compiles it with `shoken`.
pub fn build_guest_module(name: &str, optimized: bool) -> Arc<Module> {
    let wasm_dir = repo_root().join("wasm").join(name);
    let output = Command::new("cargo")
        .current_dir(&wasm_dir)
        .args([
            "build",
            "--release",
            "--locked",
            "--target",
            "wasm32-unknown-unknown",
        ])
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .output()
        .unwrap_or_else(|e| panic!("spawn cargo build for wasm/{name}: {e}"));
    assert!(
        output.status.success(),
        "building wasm/{name} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let wasm_path = wasm_dir.join(format!(
        "target/wasm32-unknown-unknown/release/shomado_{name}.wasm"
    ));
    let bytes =
        std::fs::read(&wasm_path).unwrap_or_else(|e| panic!("read {}: {e}", wasm_path.display()));
    let engine = Engine::new();
    if optimized {
        engine
            .compile_optimized(&bytes)
            .unwrap_or_else(|e| panic!("compile_optimized shomado_{name}.wasm: {e:?}"))
    } else {
        engine
            .compile(&bytes)
            .unwrap_or_else(|e| panic!("compile shomado_{name}.wasm: {e:?}"))
    }
}

pub fn js_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("js", false)))
}

pub fn regexp_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("regexp", false)))
}

pub fn unicode_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("unicode", false)))
}

pub fn wasi_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("wasi", true)))
}

pub fn dom_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("dom", false)))
}

pub fn html_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("html", false)))
}

pub fn css_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("css", false)))
}

/// Builds a `DomainSpec` for `shomado_js.wasm` (`eval_ipc`) pre-linked with
/// its peer `unicode` and `regexp` library modules.
pub fn js_domain_spec(compiled: Arc<Module>) -> DomainSpec {
    DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_module())
        .with_linked_module("regexp", regexp_module())
}

/// Evaluates a sequential batch of JS scripts in a fresh `shomado_js` domain
/// with logging and dynamic code loading enabled, returning all UTF-8 replies.
pub fn eval_js_batch(scripts: &[&str]) -> Vec<String> {
    let kernel = Kernel::new(1);
    let (in_tx, in_rx) = kernel.create_channel(scripts.len().max(1) + 2, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(scripts.len().max(1) + 2, 256 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = js_domain_spec(js_module());
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 1024,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).unwrap();
    for s in scripts {
        in_tx.send_host(s.as_bytes().to_vec()).unwrap();
    }
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(
        outcome.result,
        Ok(vec![Val::I32(0)]),
        "domain trapped: {:?}",
        outcome.result
    );
    let mut replies = Vec::new();
    while let Ok(msg) = out_rx.recv_host() {
        replies.push(String::from_utf8(msg).unwrap());
    }
    replies
}

/// Evaluates a single JS script in a fresh `shomado_js` domain and returns its reply.
pub fn eval_js_one(script: &str) -> String {
    eval_js_batch(&[script]).into_iter().next().unwrap()
}
