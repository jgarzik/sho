//! Build-time precompiler for `shomado-js`'s built-in Node/Web JS bundles.
//!
//! Invoked by `shojs/build.rs` to compile each of the 13 built-in Node/Web JS
//! bundles (`0..13`) into a portable WebAssembly binary (`node_bundle_<id>.wasm`)
//! and companion metadata blob (`node_bundle_<id>.meta`) so `shoken::aot` can
//! ahead-of-time compile them with Cranelift directly into `shojs`'s ELF `.text`.

use std::env;
use std::fs;
use std::path::PathBuf;

use shomado_js::compiler::{compile_program_portable, encode_program_meta};
use shomado_js::node::NODE_BUNDLE_SOURCES;
use shomado_js::parser::parse_program;

fn main() {
    let out_dir = PathBuf::from(
        env::args()
            .nth(1)
            .expect("usage: precompile_node_bundles <out_dir>"),
    );
    fs::create_dir_all(&out_dir).expect("create node bundle output dir");

    for (idx, &(name, src)) in NODE_BUNDLE_SOURCES.iter().enumerate() {
        let bundle_id = idx as u32;
        let prog = parse_program(src, false).unwrap_or_else(|e| {
            panic!("failed to parse Node bundle `{name}` (id {bundle_id}): {e}")
        });
        let compiled = compile_program_portable(bundle_id, &prog).unwrap_or_else(|e| {
            panic!("failed to compile Node bundle `{name}` (id {bundle_id}): {e}")
        });
        let meta = encode_program_meta(&compiled);

        let wasm_path = out_dir.join(format!("node_bundle_{bundle_id}.wasm"));
        let meta_path = out_dir.join(format!("node_bundle_{bundle_id}.meta"));
        fs::write(&wasm_path, &compiled.wasm)
            .unwrap_or_else(|e| panic!("write {}: {e}", wasm_path.display()));
        fs::write(&meta_path, &meta)
            .unwrap_or_else(|e| panic!("write {}: {e}", meta_path.display()));
    }
}
