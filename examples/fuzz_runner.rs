//! Continuous zero-dependency Core 3.0 + WasmGC differential and mutation
//! fuzzing CLI runner.
//!
//! Usage:
//!   cargo run --release --example fuzz_runner -- \
//!     [--seed <u64>] [--iters <N|0>] [--threads <T>] \
//!     [--mode <both|diff|mutate>] [--corpus-dir <path>]

#[path = "../tests/common/fuzz_core.rs"]
mod fuzz_core;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Both,
    Diff,
    Mutate,
}

struct CliOpts {
    seed: u64,
    iters: u64, // 0 = run indefinitely
    threads: usize,
    mode: Mode,
    corpus_dir: Option<PathBuf>,
}

fn parse_args() -> CliOpts {
    let mut opts = CliOpts {
        seed: 0x5EED_C0DE_0000_0001,
        iters: 1_000,
        threads: 1,
        mode: Mode::Both,
        corpus_dir: None,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                let v = args.next().expect("--seed requires a u64");
                opts.seed = v.parse().expect("invalid --seed u64");
            }
            "--iters" => {
                let v = args.next().expect("--iters requires a u64");
                opts.iters = v.parse().expect("invalid --iters u64");
            }
            "--threads" => {
                let v = args.next().expect("--threads requires a usize");
                opts.threads = v.parse::<usize>().expect("invalid --threads").max(1);
            }
            "--mode" => {
                let v = args.next().expect("--mode requires both|diff|mutate");
                opts.mode = match v.as_str() {
                    "both" => Mode::Both,
                    "diff" => Mode::Diff,
                    "mutate" => Mode::Mutate,
                    other => panic!("unknown --mode `{other}` (expected both|diff|mutate)"),
                };
            }
            "--corpus-dir" => {
                let v = args.next().expect("--corpus-dir requires a path");
                opts.corpus_dir = Some(PathBuf::from(v));
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: fuzz_runner [--seed u64] [--iters N|0] [--threads T] [--mode both|diff|mutate] [--corpus-dir DIR]"
                );
                process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                process::exit(2);
            }
        }
    }
    opts
}

fn save_repro(dir: &PathBuf, seed: u64, msg: &str) {
    let _ = fs::create_dir_all(dir);
    let wasm = fuzz_core::generate_module(seed, true);
    let _ = fs::write(dir.join(format!("repro_{seed}.wasm")), &wasm);
    let _ = fs::write(dir.join(format!("repro_{seed}.txt")), msg);
}

fn main() {
    let opts = parse_args();
    let start = Instant::now();
    let counter = Arc::new(AtomicU64::new(0));
    let failed = Arc::new(AtomicBool::new(false));
    let base_corpus: Arc<Vec<Vec<u8>>> = Arc::new(
        (0..32u64)
            .map(|i| fuzz_core::generate_module(opts.seed.wrapping_add(i), true))
            .collect(),
    );

    let mut handles = Vec::with_capacity(opts.threads);
    for _ in 0..opts.threads {
        let counter = Arc::clone(&counter);
        let failed = Arc::clone(&failed);
        let corpus = Arc::clone(&base_corpus);
        let seed_base = opts.seed;
        let iters = opts.iters;
        let mode = opts.mode;
        let corpus_dir = opts.corpus_dir.clone();

        handles.push(thread::spawn(move || {
            loop {
                if failed.load(Ordering::Acquire) {
                    break;
                }
                let n = counter.fetch_add(1, Ordering::Relaxed);
                if iters != 0 && n >= iters {
                    break;
                }
                let seed = seed_base.wrapping_add(n);
                if (mode == Mode::Both || mode == Mode::Diff)
                    && let Err(msg) = fuzz_core::run_differential_case(seed, true, 2 * 1024 * 1024)
                {
                    eprintln!("DIFF FAILURE: {msg}");
                    if let Some(ref dir) = corpus_dir {
                        save_repro(dir, seed, &msg);
                    }
                    failed.store(true, Ordering::Release);
                    break;
                }
                if mode == Mode::Both || mode == Mode::Mutate {
                    fuzz_core::run_mutation_case(seed, &corpus);
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("fuzzer worker panicked");
    }

    let done = if opts.iters == 0 {
        counter.load(Ordering::Relaxed)
    } else {
        counter.load(Ordering::Relaxed).min(opts.iters)
    };
    let elapsed = start.elapsed();
    let rate = if elapsed.as_secs_f64() > 0.0 {
        done as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    eprintln!(
        "fuzz_runner: {done} iterations in {:.2}s ({:.0} iters/s, threads={})",
        elapsed.as_secs_f64(),
        rate,
        opts.threads
    );
    if failed.load(Ordering::Acquire) {
        process::exit(1);
    }
}
