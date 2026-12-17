//! Fast deterministic Core 3.0 + WasmGC differential fuzzing and binary
//! mutation regression suite executed on every `cargo test --workspace`.
//!
//! For continuous multi-threaded fuzzing runs, invoke:
//! `cargo run --release --example fuzz_runner -- --iters 10000 --threads 4`

#[path = "common/fuzz_core.rs"]
mod fuzz_core;

/// Compares `shoken`'s x86-64-v3 JIT against the independent reference interpreter
/// oracle across 200 deterministic randomly generated Core 3.0 + WasmGC modules
/// (covering arithmetic, control flow, multi-value blocks, memory, bulk ops,
/// tables, direct/indirect/`call_ref`, exceptions, SIMD, and WasmGC ops).
#[test]
fn differential_jit_vs_oracle_core3_and_wasmgc() {
    for seed in 0..200u64 {
        if let Err(msg) = fuzz_core::run_differential_case(seed, true, 4 * 1024 * 1024) {
            panic!("differential fuzzing failure: {msg}");
        }
    }
}

/// Runs differential testing under tight GC heap byte caps so automatic
/// mark-sweep GC triggers mid-execution inside generated WasmGC modules while
/// asserting exact agreement with the reference interpreter oracle.
#[test]
fn differential_wasmgc_under_gc_pressure() {
    for seed in 1_000..1_050u64 {
        if let Err(msg) = fuzz_core::run_differential_case(seed, false, 16 * 1024) {
            panic!("GC-pressure differential failure: {msg}");
        }
    }
}

/// Exercises raw binary mutation across 500 mutated/corrupted WASM inputs
/// against `Engine::compile` and strictly fuel-/GC-bounded `Store` execution,
/// verifying zero panics, hangs, or crashes.
#[test]
fn binary_mutation_fuzzing_never_panics_or_crashes() {
    let corpus: Vec<Vec<u8>> = (0..16u64)
        .map(|s| fuzz_core::generate_module(s + 500, true))
        .collect();
    for seed in 0..500u64 {
        fuzz_core::run_mutation_case(seed, &corpus);
    }
}
