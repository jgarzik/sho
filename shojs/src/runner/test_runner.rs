//! Isolated multi-file `--test` runner and `-c`/`--check` syntax checker.
//!
//! Runs every discovered test file inside its own isolated native `shomado-js`
//! runtime with a dedicated single-issuer `io_uring` ring and per-test
//! stdout/stderr pipes (zero fork/exec overhead, no interleaved output, full
//! isolation of `process.exit`, globals, and capabilities).

use std::fs;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::cli::{CliError, InputType, build_node_argv, detect_input_type};
use crate::runner::{
    BootParams, NativeNodeSession, NativeSessionConfig, RunOptions, collect_relative_esm_graph,
    default_log_sink, outcome_to_exit_code, validate_module_spec, write_stdout_line,
};
use crate::sandbox::normalize_lexical_path;

/// Performs a parse-only syntax check (including erasable TypeScript stripping
/// for `.ts`/`.mts`/`.cts` unless `--no-strip-types`) without executing code.
pub(crate) fn check_js_syntax(
    path: Option<&Path>,
    is_module: bool,
    source: &str,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let path_str = path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut session = NativeNodeSession::new(NativeSessionConfig {
        policy: opts.policy,
        fuel: opts.fuel,
        max_memory_pages: opts.max_memory_pages,
        argv: opts.argv,
        exec_argv: opts.exec_argv.to_vec(),
        cwd_override: None,
        attach_stdio: false,
        stdio_override: None,
        log_sink: default_log_sink(),
        conditions: opts.conditions.to_vec(),
        active_workers: Arc::new(AtomicUsize::new(0)),
        worker_parent_channels: None,
        code_cache: opts.code_cache,
        no_osr: opts.no_osr,
        no_strip_types: opts.no_strip_types,
        test_name_pattern: None,
    })?;

    if let Some(early) = session.boot(&BootParams {
        worker_id: 0,
        worker_data: None,
        conditions: opts.conditions,
        preloads: &[],
        entry_path: path.and_then(Path::to_str),
        mode: "check",
        print_result: false,
    }) {
        return outcome_to_exit_code(early, false);
    }

    match session.check_syntax(is_module, &path_str, source) {
        Ok(()) => Ok(0),
        Err(msg) => Err(CliError::Guest(msg)),
    }
}

fn has_supported_test_ext(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts") {
            return false;
        }
    }
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("js")
            || e.eq_ignore_ascii_case("mjs")
            || e.eq_ignore_ascii_case("cjs")
            || e.eq_ignore_ascii_case("ts")
            || e.eq_ignore_ascii_case("mts")
            || e.eq_ignore_ascii_case("cts")
    })
}

fn matches_node_test_pattern(path: &Path, in_test_dir: bool) -> bool {
    if !has_supported_test_ext(path) {
        return false;
    }
    if in_test_dir {
        return true;
    }
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    stem == "test"
        || stem.starts_with("test-")
        || stem.ends_with(".test")
        || stem.ends_with("-test")
        || stem.ends_with("_test")
}

fn walk_test_dir(dir: &Path, in_test_dir: bool, out: &mut Vec<PathBuf>) -> Result<(), CliError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| CliError::Io(format!("failed to read directory `{}`: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| CliError::Io(format!("read_dir error: {e}")))?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if name == "node_modules" || name == ".git" || name == "target" {
                continue;
            }
            let child_in_test = in_test_dir || name == "test" || name == "tests";
            walk_test_dir(&path, child_in_test, out)?;
        } else if ft.is_file() && matches_node_test_pattern(&path, in_test_dir) {
            out.push(path);
        }
    }
    Ok(())
}

/// Discovers test files from explicit CLI paths or Node.js default patterns under CWD.
pub(crate) fn discover_test_files(paths: &[String]) -> Result<Vec<PathBuf>, CliError> {
    let mut files = Vec::new();
    if paths.is_empty() {
        walk_test_dir(Path::new("."), false, &mut files)?;
    } else {
        for raw in paths {
            let p = PathBuf::from(raw);
            if p.is_file() {
                files.push(p);
            } else if p.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let in_test_dir = name == "test" || name == "tests";
                walk_test_dir(&p, in_test_dir, &mut files)?;
            } else {
                return Err(CliError::Io(format!("test path `{raw}` does not exist")));
            }
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

struct TestFileOutcome {
    display_name: String,
    exit_code: u8,
    stdout: String,
    stderr: String,
    error: Option<String>,
    duration_ms: f64,
}

fn run_single_test_file(
    file_path: &Path,
    explicit_type: Option<InputType>,
    opts: &RunOptions<'_>,
) -> TestFileOutcome {
    let started = Instant::now();
    let display_name = file_path
        .strip_prefix(".")
        .unwrap_or(file_path)
        .to_string_lossy()
        .into_owned();

    let res = (|| -> Result<(u8, String, String), (CliError, String, String)> {
        let bytes = fs::read(file_path).map_err(|e| {
            (
                CliError::Io(format!("failed to read `{}`: {e}", file_path.display())),
                String::new(),
                String::new(),
            )
        })?;
        let source = std::str::from_utf8(&bytes).map_err(|e| {
            (
                CliError::Io(format!("`{}` is not valid UTF-8: {e}", file_path.display())),
                String::new(),
                String::new(),
            )
        })?;
        let input_type = detect_input_type(explicit_type, Some(file_path), &bytes);
        if input_type == InputType::Wasm {
            return Err((
                CliError::Config(format!(
                    "`{}` is a WebAssembly binary (unsupported in `--test`)",
                    file_path.display()
                )),
                String::new(),
                String::new(),
            ));
        }
        let abs_path =
            fs::canonicalize(file_path).unwrap_or_else(|_| normalize_lexical_path(file_path));
        let entry_spec = abs_path.to_string_lossy().into_owned();
        let is_module = input_type == InputType::Module;

        let (mut out_pipe_rx, out_pipe_tx) = std::io::pipe().map_err(|e| {
            (
                CliError::Io(format!("failed to create stdout pipe: {e}")),
                String::new(),
                String::new(),
            )
        })?;
        let (mut err_pipe_rx, err_pipe_tx) = std::io::pipe().map_err(|e| {
            (
                CliError::Io(format!("failed to create stderr pipe: {e}")),
                String::new(),
                String::new(),
            )
        })?;

        let log_buf = Arc::new(Mutex::new(String::new()));
        let log_sink_buf = Arc::clone(&log_buf);
        let log_sink: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |line: &str| {
            if let Ok(mut s) = log_sink_buf.lock() {
                s.push_str(line);
                s.push('\n');
            }
        });

        let mut bundle = Vec::new();
        if is_module {
            if let Err(e) = validate_module_spec(&entry_spec) {
                return Err((e, String::new(), String::new()));
            }
            bundle.push((entry_spec.clone(), source.to_owned()));
            if opts.policy.deny_fs || !opts.policy.allow_read.is_empty() {
                collect_relative_esm_graph(&abs_path, source, opts.policy, &mut bundle);
            }
        }

        let mut session = NativeNodeSession::new(NativeSessionConfig {
            policy: opts.policy,
            fuel: opts.fuel,
            max_memory_pages: opts.max_memory_pages,
            argv: build_node_argv(&entry_spec, &[]),
            exec_argv: opts.exec_argv.to_vec(),
            cwd_override: None,
            attach_stdio: true,
            stdio_override: Some((out_pipe_tx.as_raw_fd(), err_pipe_tx.as_raw_fd())),
            log_sink,
            conditions: opts.conditions.to_vec(),
            active_workers: Arc::new(AtomicUsize::new(0)),
            worker_parent_channels: None,
            code_cache: opts.code_cache.clone(),
            no_osr: opts.no_osr,
            no_strip_types: opts.no_strip_types,
            test_name_pattern: opts.test_name_pattern.map(str::to_owned),
        })
        .map_err(|e| (e, String::new(), String::new()))?;

        // Drop host copies of write ends immediately so pipe readers see EOF
        // as soon as the session closes its duplicated descriptors.
        drop(out_pipe_tx);
        drop(err_pipe_tx);

        // Drain stdout/stderr pipes concurrently so large outputs never block the session.
        let mut pipe_stdout = String::new();
        let mut pipe_stderr = String::new();
        let run_res: Result<u8, CliError> = std::thread::scope(|s| {
            let out_reader = s.spawn(|| {
                let mut buf = Vec::new();
                let _ = out_pipe_rx.read_to_end(&mut buf);
                String::from_utf8_lossy(&buf).into_owned()
            });
            let err_reader = s.spawn(|| {
                let mut buf = Vec::new();
                let _ = err_pipe_rx.read_to_end(&mut buf);
                String::from_utf8_lossy(&buf).into_owned()
            });

            let exec_res = (|| -> Result<u8, CliError> {
                let mode = if is_module { "module" } else { "commonjs" };
                if let Some(early) = session.boot(&BootParams {
                    worker_id: 0,
                    worker_data: None,
                    conditions: opts.conditions,
                    preloads: opts.preloads,
                    entry_path: Some(&entry_spec),
                    mode,
                    print_result: false,
                }) {
                    return outcome_to_exit_code(early, false);
                }
                let outcome = if is_module {
                    for (mod_spec, mod_src) in &bundle {
                        session.register_module(mod_spec, mod_src);
                    }
                    session.run_module(&entry_spec)
                } else {
                    session.eval_script(source)
                };
                outcome_to_exit_code(outcome, false)
            })();

            // Drop session before joining pipe readers so duplicated stdout/stderr fds close!
            drop(session);

            pipe_stdout = out_reader.join().unwrap_or_default();
            pipe_stderr = err_reader.join().unwrap_or_default();
            exec_res
        });

        let mut combined_stdout = log_buf.lock().map(|s| s.clone()).unwrap_or_default();
        combined_stdout.push_str(&pipe_stdout);
        match run_res {
            Ok(code) => Ok((code, combined_stdout, pipe_stderr)),
            Err(err) => Err((err, combined_stdout, pipe_stderr)),
        }
    })();

    let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok((exit_code, stdout, stderr)) => TestFileOutcome {
            display_name,
            exit_code,
            stdout,
            stderr,
            error: None,
            duration_ms,
        },
        Err((err, stdout, stderr)) => TestFileOutcome {
            display_name,
            exit_code: 1,
            stdout,
            stderr,
            error: Some(err.to_string()),
            duration_ms,
        },
    }
}

/// Runs discovered test files in isolated per-file native `shomado-js`
/// runtimes, emitting deterministic TAP v13 output.
pub(crate) fn run_test_suite(
    paths: &[String],
    explicit_type: Option<InputType>,
    concurrency_override: Option<usize>,
    opts: RunOptions<'_>,
) -> Result<u8, CliError> {
    let suite_start = Instant::now();
    let files = discover_test_files(paths)?;
    if files.is_empty() {
        write_stdout_line("TAP version 13");
        write_stdout_line("1..0");
        write_stdout_line("# tests 0");
        write_stdout_line("# pass 0");
        write_stdout_line("# fail 0");
        return Ok(0);
    }

    let default_conc = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(files.len())
        .max(1);
    let fallback_conc = if opts.workers > 1 {
        opts.workers
    } else {
        default_conc
    };
    let concurrency = concurrency_override
        .unwrap_or(fallback_conc)
        .min(files.len())
        .max(1);

    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<TestFileOutcome>>> =
        (0..files.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..concurrency {
            let files = &files;
            let results = &results;
            let next_idx = &next_idx;
            let opts = &opts;
            s.spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= files.len() {
                        break;
                    }
                    let outcome = run_single_test_file(&files[idx], explicit_type, opts);
                    if let Ok(mut slot) = results[idx].lock() {
                        *slot = Some(outcome);
                    }
                }
            });
        }
    });

    write_stdout_line("TAP version 13");
    let mut passed = 0usize;
    let mut failed = 0usize;
    for (idx, slot) in results.into_iter().enumerate() {
        let Some(outcome) = slot.into_inner().ok().flatten() else {
            failed += 1;
            write_stdout_line(&format!("not ok {} - internal runner error", idx + 1));
            continue;
        };
        let ok = outcome.exit_code == 0 && outcome.error.is_none();
        if ok {
            passed += 1;
            write_stdout_line(&format!(
                "ok {} - {} # time={:.2}ms",
                idx + 1,
                outcome.display_name,
                outcome.duration_ms
            ));
        } else {
            failed += 1;
            write_stdout_line(&format!(
                "not ok {} - {} # time={:.2}ms (exit {})",
                idx + 1,
                outcome.display_name,
                outcome.duration_ms,
                outcome.exit_code
            ));
        }
        for line in outcome.stdout.lines() {
            write_stdout_line(&format!("    {line}"));
        }
        for line in outcome.stderr.lines() {
            write_stdout_line(&format!("    # {line}"));
        }
        if let Some(err) = outcome.error {
            for line in err.lines() {
                write_stdout_line(&format!("    # {line}"));
            }
        }
    }
    let total_ms = suite_start.elapsed().as_secs_f64() * 1000.0;
    write_stdout_line(&format!("1..{}", passed + failed));
    write_stdout_line(&format!("# tests {}", passed + failed));
    write_stdout_line(&format!("# pass {passed}"));
    write_stdout_line(&format!("# fail {failed}"));
    write_stdout_line(&format!("# duration_ms {total_ms:.2}"));
    Ok(if failed == 0 { 0 } else { 1 })
}
