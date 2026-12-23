//! Shared guest `.wasm` module builder and `OnceLock` cache for integration tests.
//!
//! Every `wasm/<name>` crate is built with `--release --locked` against
//! `wasm32-unknown-unknown` with host `RUSTFLAGS` cleared so host-only flags
//! (such as `-C target-cpu=...` or overflow-check flags) never leak into
//! guest WebAssembly artifacts.

#![allow(dead_code)]

pub mod visual;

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

pub fn font_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("font", false)))
}

pub fn image_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("image", false)))
}

pub fn layout_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("layout", false)))
}

pub fn raster_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| build_guest_module("raster", false)))
}

/// Builds `wasm/js` with `--features browser` into a dedicated target dir so
/// parallel tests building default `shomado_js.wasm` never collide.
pub fn js_browser_module() -> Arc<Module> {
    static MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(MOD.get_or_init(|| {
        let wasm_dir = repo_root().join("wasm/js");
        let target_dir = repo_root().join("target/wasm-js-browser");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--release",
                "--locked",
                "--features",
                "browser",
                "--target",
                "wasm32-unknown-unknown",
                "--target-dir",
            ])
            .arg(&target_dir)
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .output()
            .expect("spawn cargo build for wasm/js --features browser");
        assert!(
            output.status.success(),
            "building wasm/js --features browser failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path = target_dir.join("wasm32-unknown-unknown/release/shomado_js.wasm");
        let bytes = std::fs::read(&wasm_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", wasm_path.display()));
        Engine::new()
            .compile(&bytes)
            .unwrap_or_else(|e| panic!("compile browser shomado_js.wasm: {e:?}"))
    }))
}

/// Builds a `DomainSpec` for browser-enabled `shomado_js.wasm` (`eval_ipc`)
/// pre-linked directly with `unicode`, `regexp`, `dom`, `html`, `css`, `font`,
/// and `layout`.
pub fn browser_domain_spec(compiled: Arc<Module>) -> DomainSpec {
    DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_module())
        .with_linked_module("regexp", regexp_module())
        .with_linked_module("dom", dom_module())
        .with_linked_module("html", html_module())
        .with_linked_module("css", css_module())
        .with_linked_module("font", font_module())
        .with_linked_module("layout", layout_module())
}

/// Encodes a framed `REQ_BROWSER_HOST` boot configuration for `eval_ipc`.
pub fn encode_browser_host(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&shoken::abi::session::frame_header(
        shoken::abi::session::REQ_BROWSER_HOST,
    ));
    for &(k, v) in pairs {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    out
}

/// Evaluates a sequential batch of scripts inside a fresh browser-enabled
/// `shomado_js` domain linked with `dom`/`html`/`css`/`unicode`/`regexp`.
pub fn eval_browser_batch(boot_pairs: &[(&str, &str)], scripts: &[&str]) -> Vec<String> {
    let kernel = Kernel::new(1);
    let (in_tx, in_rx) = kernel.create_channel(scripts.len() + 4, 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(scripts.len() + 4, 1024 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_log(true);
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = browser_domain_spec(js_browser_module());
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 4096,
        stack_bytes: 1 << 20,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).unwrap();
    in_tx.send_host(encode_browser_host(boot_pairs)).unwrap();
    for s in scripts {
        in_tx.send_host(s.as_bytes().to_vec()).unwrap();
    }
    drop(in_tx);

    let outcome = handle.join();
    assert_eq!(
        outcome.result,
        Ok(vec![Val::I32(0)]),
        "browser domain trapped: {:?}",
        outcome.result
    );
    let mut replies = Vec::new();
    while let Ok(msg) = out_rx.recv_host() {
        replies.push(decode_session_reply_text(&msg));
    }
    assert_eq!(
        replies.first().map(String::as_str),
        Some("ok"),
        "browser host boot failed: {replies:?}"
    );
    replies.remove(0);
    replies
}

/// Builds a `DomainSpec` for `shomado_js.wasm` (`eval_ipc`) pre-linked with
/// its peer `unicode` and `regexp` library modules.
pub fn js_domain_spec(compiled: Arc<Module>) -> DomainSpec {
    DomainSpec::new(compiled, "eval_ipc")
        .with_linked_module("unicode", unicode_module())
        .with_linked_module("regexp", regexp_module())
}

/// Encodes a framed `REQ_REGISTER_MODULE` request for `eval_ipc`.
pub fn encode_register_module(spec: &str, source: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + spec.len() + source.len());
    out.extend_from_slice(&shoken::abi::session::frame_header(
        shoken::abi::session::REQ_REGISTER_MODULE,
    ));
    out.extend_from_slice(&(spec.len() as u32).to_le_bytes());
    out.extend_from_slice(spec.as_bytes());
    out.extend_from_slice(source.as_bytes());
    out
}

/// Encodes a framed `REQ_RUN_MODULE` request for `eval_ipc`.
pub fn encode_run_module(spec: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + spec.len());
    out.extend_from_slice(&shoken::abi::session::frame_header(
        shoken::abi::session::REQ_RUN_MODULE,
    ));
    out.extend_from_slice(spec.as_bytes());
    out
}

/// Encodes a framed `REQ_SET_BASE` request for `eval_ipc`.
pub fn encode_set_base(spec: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + spec.len());
    out.extend_from_slice(&shoken::abi::session::frame_header(
        shoken::abi::session::REQ_SET_BASE,
    ));
    out.extend_from_slice(spec.as_bytes());
    out
}

/// Decodes a framed `eval_ipc` reply payload into its display string.
pub fn decode_session_reply_text(raw: &[u8]) -> String {
    match shoken::abi::session::decode_reply(raw) {
        Some(shoken::abi::session::SessionReply::Value(s))
        | Some(shoken::abi::session::SessionReply::Error(s)) => s.to_owned(),
        Some(shoken::abi::session::SessionReply::Exit { body, .. }) => body.to_owned(),
        None => String::from_utf8_lossy(raw).into_owned(),
    }
}

/// Evaluates raw framed or script messages in a fresh `shomado_js` domain and
/// returns all decoded reply strings.
pub fn eval_js_frames(frames: &[Vec<u8>]) -> Vec<String> {
    let kernel = Kernel::new(1);
    let (in_tx, in_rx) = kernel.create_channel(frames.len().max(1) + 2, 256 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(frames.len().max(1) + 2, 256 * 1024);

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
    for f in frames {
        in_tx.send_host(f.clone()).unwrap();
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
        replies.push(decode_session_reply_text(&msg));
    }
    replies
}

/// Evaluates a sequential batch of JS scripts in a fresh `shomado_js` domain
/// with logging and dynamic code loading enabled, returning all decoded replies.
pub fn eval_js_batch(scripts: &[&str]) -> Vec<String> {
    let frames: Vec<Vec<u8>> = scripts.iter().map(|s| s.as_bytes().to_vec()).collect();
    eval_js_frames(&frames)
}

/// Evaluates a single JS script in a fresh `shomado_js` domain and returns its reply.
pub fn eval_js_one(script: &str) -> String {
    eval_js_batch(&[script]).into_iter().next().unwrap()
}
