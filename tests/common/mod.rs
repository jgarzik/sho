//! Shared guest `.wasm` module builder and `OnceLock` cache for `shoken`
//! integration tests.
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

use shoken::{Engine, Module};

pub fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Builds `wasm/<name>` as `shomado_<name>.wasm` and compiles it with `shoken`.
pub fn build_guest_module(name: &str, optimized: bool) -> Arc<Module> {
    let wasm_dir = repo_root().join("wasm").join(name);
    let target_dir = repo_root().join(format!("target/wasm-test-{name}"));
    let output = Command::new("cargo")
        .current_dir(&wasm_dir)
        .args([
            "build",
            "--release",
            "--locked",
            "--target",
            "wasm32-unknown-unknown",
            "--target-dir",
        ])
        .arg(&target_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .output()
        .unwrap_or_else(|e| panic!("spawn cargo build for wasm/{name}: {e}"));
    assert!(
        output.status.success(),
        "building wasm/{name} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let wasm_path = target_dir.join(format!(
        "wasm32-unknown-unknown/release/shomado_{name}.wasm"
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
