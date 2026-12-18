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

fn build_and_emit_builtin(
    manifest_dir: &Path,
    out_dir: &Path,
    cargo: &str,
    rel_dir: &str,
    wasm_filename: &str,
    builtin_name: &str,
) {
    let wasm_dir = manifest_dir
        .join(rel_dir)
        .canonicalize()
        .unwrap_or_else(|e| panic!("canonicalize {rel_dir} directory: {e}"));
    let wasm_manifest = wasm_dir.join("Cargo.toml");
    let wasm_lock = wasm_dir.join("Cargo.lock");
    let wasm_cargo_config = wasm_dir.join(".cargo/config.toml");

    println!("cargo:rerun-if-changed={}", wasm_manifest.display());
    if wasm_lock.exists() {
        println!("cargo:rerun-if-changed={}", wasm_lock.display());
    }
    if wasm_cargo_config.exists() {
        println!("cargo:rerun-if-changed={}", wasm_cargo_config.display());
    }
    emit_rerun_for_dir(&wasm_dir.join("src"));

    // Build into an isolated target directory inside `OUT_DIR` so nested
    // `cargo` never deadlocks on the outer workspace target lock and
    // host-specific RUSTFLAGS never bleed into the `wasm32-unknown-unknown` target.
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

fn precompile_and_emit_node_bundles(manifest_dir: &Path, out_dir: &Path, cargo: &str) {
    const NUM_NODE_BUNDLES: u32 = 13;

    let js_dir = manifest_dir
        .join("../wasm/js")
        .canonicalize()
        .expect("canonicalize ../wasm/js directory");
    let js_manifest = js_dir.join("Cargo.toml");
    let host_target_dir = out_dir.join("host_precompile_target");
    let bundles_dir = out_dir.join("node_bundles");
    fs::create_dir_all(&bundles_dir).expect("create OUT_DIR/node_bundles");

    // Build and run the host-side JS-to-WASM precompiler into an isolated
    // target directory inside `OUT_DIR` to avoid outer workspace lock deadlock.
    let mut cmd = Command::new(cargo);
    cmd.current_dir(&js_dir)
        .args([
            "run",
            "--manifest-path",
            js_manifest.to_str().expect("UTF-8 manifest path"),
            "--locked",
            "--features",
            "precompile",
            "--bin",
            "precompile_node_bundles",
            "--",
        ])
        .arg(&bundles_dir)
        .env("CARGO_TARGET_DIR", &host_target_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS");

    let status = cmd
        .status()
        .expect("failed to invoke precompile_node_bundles");
    assert!(
        status.success(),
        "precompile_node_bundles failed with status {status}"
    );

    // AOT-compile all 13 Node/Web JS bundle WASM modules in parallel via Cranelift.
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(NUM_NODE_BUNDLES as usize);
        for id in 0..NUM_NODE_BUNDLES {
            let wasm_path = bundles_dir.join(format!("node_bundle_{id}.wasm"));
            handles.push(scope.spawn(move || {
                let name = format!("node_bundle_{id}");
                shoken::aot::emit_builtin(&name, &wasm_path, out_dir).unwrap_or_else(|e| {
                    panic!(
                        "failed to AOT-compile {name} from {}: {e}",
                        wasm_path.display()
                    )
                });
            }));
        }
        for h in handles {
            h.join().expect("AOT bundle compiler thread panicked");
        }
    });
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());

    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/unicode",
        "shomado_unicode.wasm",
        "unicode",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/regexp",
        "shomado_regexp.wasm",
        "regexp",
    );
    build_and_emit_builtin(
        &manifest_dir,
        &out_dir,
        &cargo,
        "../wasm/js",
        "shomado_js.wasm",
        "js",
    );
    precompile_and_emit_node_bundles(&manifest_dir, &out_dir, &cargo);
}
