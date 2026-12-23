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

fn emit_rerun_for_crate(manifest_dir: &Path, rel_dir: &str) -> PathBuf {
    let crate_dir = manifest_dir
        .join(rel_dir)
        .canonicalize()
        .unwrap_or_else(|e| panic!("canonicalize {rel_dir} directory: {e}"));
    let crate_manifest = crate_dir.join("Cargo.toml");
    let crate_lock = crate_dir.join("Cargo.lock");
    let crate_cargo_config = crate_dir.join(".cargo/config.toml");

    println!("cargo:rerun-if-changed={}", crate_manifest.display());
    if crate_lock.exists() {
        println!("cargo:rerun-if-changed={}", crate_lock.display());
    }
    if crate_cargo_config.exists() {
        println!("cargo:rerun-if-changed={}", crate_cargo_config.display());
    }
    emit_rerun_for_dir(&crate_dir.join("src"));
    crate_dir
}

fn build_and_emit_builtin(
    manifest_dir: &Path,
    out_dir: &Path,
    cargo: &str,
    rel_dir: &str,
    features: Option<&str>,
    wasm_filename: &str,
    builtin_name: &str,
) {
    let wasm_dir = emit_rerun_for_crate(manifest_dir, rel_dir);
    let wasm_manifest = wasm_dir.join("Cargo.toml");

    let wasm_target_dir = out_dir.join(format!("wasm_{builtin_name}_target"));
    let mut cmd = Command::new(cargo);
    cmd.current_dir(&wasm_dir)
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
    if let Some(feat) = features {
        cmd.args(["--features", feat]);
    }

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke cargo to build {rel_dir}: {e}"));
    assert!(
        status.success(),
        "building {rel_dir} for wasm32-unknown-unknown failed with status {status}"
    );

    let wasm_path = wasm_target_dir
        .join("wasm32-unknown-unknown/release")
        .join(wasm_filename);
    shoken::aot::emit_builtin(builtin_name, &wasm_path, out_dir)
        .unwrap_or_else(|e| panic!("failed to AOT-compile {wasm_filename} into builtin: {e}"));
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());

    // Track shared ABI/contract crates and bundled fonts that guest modules depend on.
    let _ = emit_rerun_for_crate(&manifest_dir, "../wasm/abi");
    let _ = emit_rerun_for_crate(&manifest_dir, "../wasm/guest");
    let _ = emit_rerun_for_crate(&manifest_dir, "../wasm/http");
    let _ = emit_rerun_for_crate(&manifest_dir, "../wasm/gfx");
    let fonts_dir = manifest_dir
        .join("../wasm/font/fonts")
        .canonicalize()
        .expect("canonicalize ../wasm/font/fonts directory");
    emit_rerun_for_dir(&fonts_dir);

    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/unicode",
        None,
        "shomado_unicode.wasm",
        "unicode",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/regexp",
        None,
        "shomado_regexp.wasm",
        "regexp",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/dom",
        None,
        "shomado_dom.wasm",
        "dom",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/html",
        None,
        "shomado_html.wasm",
        "html",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/css",
        None,
        "shomado_css.wasm",
        "css",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/font",
        None,
        "shomado_font.wasm",
        "font",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/image",
        None,
        "shomado_image.wasm",
        "image",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/layout",
        None,
        "shomado_layout.wasm",
        "layout",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/raster",
        None,
        "shomado_raster.wasm",
        "raster",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/js",
        Some("browser"),
        "shomado_js.wasm",
        "js_browser",
    );
}
