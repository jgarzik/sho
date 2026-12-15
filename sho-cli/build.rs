use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn emit_rerun_for_dir(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            emit_rerun_for_dir(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let wasm_js_dir = manifest_dir
        .join("../wasm/js")
        .canonicalize()
        .expect("canonicalize wasm/js directory");
    let wasm_manifest = wasm_js_dir.join("Cargo.toml");
    let wasm_lock = wasm_js_dir.join("Cargo.lock");
    let wasm_cargo_config = wasm_js_dir.join(".cargo/config.toml");

    println!("cargo:rerun-if-changed={}", wasm_manifest.display());
    if wasm_lock.exists() {
        println!("cargo:rerun-if-changed={}", wasm_lock.display());
    }
    if wasm_cargo_config.exists() {
        println!("cargo:rerun-if-changed={}", wasm_cargo_config.display());
    }
    emit_rerun_for_dir(&wasm_js_dir.join("src"));

    // Build `wasm/js` into an isolated target directory inside `OUT_DIR` so
    // nested `cargo` never deadlocks on the outer workspace target lock and
    // host-specific RUSTFLAGS never bleed into the `wasm32-unknown-unknown` target.
    let wasm_target_dir = out_dir.join("wasm_js_target");
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut cmd = Command::new(&cargo);
    cmd.current_dir(&wasm_js_dir)
        .args([
            "build",
            "--manifest-path",
            wasm_manifest.to_str().expect("UTF-8 manifest path"),
            "--target",
            "wasm32-unknown-unknown",
            "--release",
            "--locked",
        ])
        .env("CARGO_TARGET_DIR", &wasm_target_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS");

    let status = cmd
        .status()
        .expect("failed to invoke cargo to build wasm/js");
    assert!(
        status.success(),
        "building wasm/js for wasm32-unknown-unknown failed with status {status}"
    );

    let wasm_path = wasm_target_dir.join("wasm32-unknown-unknown/release/sho_js.wasm");
    sho::aot::emit_builtin("js", &wasm_path, &out_dir)
        .expect("failed to AOT-compile sho_js.wasm into builtin module");
}
