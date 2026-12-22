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
    wasm_filename: &str,
    builtin_name: &str,
) {
    let wasm_dir = emit_rerun_for_crate(manifest_dir, rel_dir);
    let wasm_manifest = wasm_dir.join("Cargo.toml");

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
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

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

    // Auto-discover emitted `node_bundle_<id>.wasm` modules so `build.rs` and
    // `cli.rs` share a single source of truth whenever bundle count changes.
    let mut bundle_ids: Vec<u32> = fs::read_dir(&bundles_dir)
        .expect("read OUT_DIR/node_bundles")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name();
            let s = name.to_str()?;
            let id_str = s.strip_prefix("node_bundle_")?.strip_suffix(".wasm")?;
            id_str.parse::<u32>().ok()
        })
        .collect();
    bundle_ids.sort_unstable();
    assert!(
        !bundle_ids.is_empty(),
        "precompile_node_bundles emitted no node_bundle_*.wasm files in {}",
        bundles_dir.display()
    );

    // AOT-compile discovered Node/Web JS bundle WASM modules in parallel via
    // Cranelift, capped to host CPU parallelism.
    let worker_count = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(bundle_ids.len());
    let next_idx = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(&id) = bundle_ids.get(idx) else {
                        break;
                    };
                    let name = format!("node_bundle_{id}");
                    let wasm_path = bundles_dir.join(format!("{name}.wasm"));
                    shoken::aot::emit_builtin(&name, &wasm_path, out_dir).unwrap_or_else(|e| {
                        panic!(
                            "failed to AOT-compile {name} from {}: {e}",
                            wasm_path.display()
                        )
                    });
                }
            }));
        }
        for h in handles {
            h.join().expect("AOT bundle compiler thread panicked");
        }
    });

    // Generate `$OUT_DIR/node_bundles.rs` included by `shojs/src/cli.rs`.
    let mut generated = String::new();
    for &id in &bundle_ids {
        writeln!(generated, "shoken::include_builtin!(node_bundle_{id});").unwrap();
    }
    writeln!(
        generated,
        "\nfn compiled_in_node_bundles() -> Vec<PrecompiledNodeBundle> {{"
    )
    .unwrap();
    writeln!(generated, "    vec![").unwrap();
    for &id in &bundle_ids {
        writeln!(
            generated,
            "        ({id}, node_bundle_{id}::compiled_module as fn() -> Arc<Module>, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/node_bundles/node_bundle_{id}.meta\"))),"
        )
        .unwrap();
    }
    writeln!(generated, "    ]\n}}").unwrap();
    fs::write(out_dir.join("node_bundles.rs"), generated).expect("write OUT_DIR/node_bundles.rs");
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());

    // Track shared guest support crates depended on by wasm/wasi and wasm/js
    // so edits to them trigger rebuilding embedded builtins and Node bundles.
    emit_rerun_for_crate(&manifest_dir, "../wasm/abi");
    emit_rerun_for_crate(&manifest_dir, "../wasm/guest");
    emit_rerun_for_crate(&manifest_dir, "../wasm/http");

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
        "../wasm/wasi",
        "shomado_wasi.wasm",
        "wasi",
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
