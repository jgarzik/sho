//! Core CLI flags, stdin/file execution, raw WASM detection, and ESM entrypoints.

mod common;

use std::fs;

use common::{TempDir, run_shojs, sample_wasm_binary};

#[test]
fn version_help_eval_print_and_error_exit_codes() {
    // `-v` and `--version` match Node's flag convention.
    for flag in ["-v", "--version"] {
        let out = run_shojs(&[flag], None);
        assert!(out.status.success());
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.starts_with("shojs "), "got: {stdout}");
    }

    // `-e` suppresses final expression value; only `console.log` prints.
    let out = run_shojs(
        &["-e", "const sq = x => x * x; console.log('hi'); sq(7)"],
        None,
    );
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "hi\n");
    assert!(out.stderr.is_empty());

    // `-p` prints final expression value (including `undefined`).
    let out = run_shojs(&["-p", "6 * 7"], None);
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "42\n");

    let out = run_shojs(&["-p", "let x = 1;"], None);
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "undefined\n");

    // Uncaught JS errors go to stderr and exit non-zero (1).
    let out = run_shojs(&["-e", "throw 'kaboom'"], None);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("Error: kaboom"), "got stderr: {stderr}");

    // Unknown flag before entrypoint fails as CLI argument error (not file not found).
    let out = run_shojs(&["--unknown-flag"], None);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("unexpected argument '--unknown-flag'"),
        "got stderr: {stderr}"
    );

    // `--eval` + `--input-type wasm` is rejected cleanly.
    let out = run_shojs(&["--input-type", "wasm", "-e", "1+1"], None);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("--input-type wasm"), "got stderr: {stderr}");
}

#[test]
fn file_execution_trailing_script_args_and_stdin_modes() {
    let tmp = TempDir::new("files");
    let script_path = tmp.path().join("hello.js");
    fs::write(&script_path, "console.log('from-file', 1 + 2); 999").unwrap();

    // Script file suppresses trailing value and forwards hyphen flags after ENTRY untouched.
    let out = run_shojs(
        &[
            script_path.to_str().unwrap(),
            "--unknown-script-flag",
            "--fuel",
            "1",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "from-file 3\n");

    // Piped stdin with no positional args and with explicit `-`.
    for args in [&[][..], &["-"][..]] {
        let out = run_shojs(args, Some(b"console.log('stdin-ok', 3 * 4)\n"));
        assert!(out.status.success());
        assert_eq!(String::from_utf8(out.stdout).unwrap(), "stdin-ok 12\n");
    }
}

#[test]
fn raw_wasm_auto_detection_from_file_and_stdin_and_builtin_disable_controls() {
    let tmp = TempDir::new("wasm");
    let wasm = sample_wasm_binary();
    let wasm_path = tmp.path().join("sample.wasm");
    let magic_noext_path = tmp.path().join("sample_noext");
    fs::write(&wasm_path, &wasm).unwrap();
    fs::write(&magic_noext_path, &wasm).unwrap();

    // Auto-detect `.wasm` extension and run `_start` even with `--no-builtins`.
    let out = run_shojs(&["--no-builtins", wasm_path.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "[I32(77)]\n");

    // Auto-detect `\0asm` magic bytes on extensionless file + custom `--wasm-func`.
    let out = run_shojs(
        &[
            "--no-builtins",
            "--wasm-func",
            "answer",
            magic_noext_path.to_str().unwrap(),
        ],
        None,
    );
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "[I32(42)]\n");

    // Auto-detect `\0asm` magic bytes on piped stdin.
    let out = run_shojs(&["--no-builtins", "--wasm-func", "answer"], Some(&wasm));
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "[I32(42)]\n");

    // Native JS runs without any `.wasm` builtins even under `--no-builtins`.
    let out = run_shojs(&["--no-builtins", "-p", "1+1"], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "2\n");

    // Minimal WASI preview1 module importing `wasi_snapshot_preview1.proc_exit`.
    let wasi_wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x05, 0x01, 0x60, 0x01, 0x7f, 0x00, // type 0: (i32) -> ()
        0x02, 0x24, 0x01, // import section: 1 import
        0x16, b'w', b'a', b's', b'i', b'_', b's', b'n', b'a', b'p', b's', b'h', b'o', b't', b'_',
        b'p', b'r', b'e', b'v', b'i', b'e', b'w', b'1', 0x09, b'p', b'r', b'o', b'c', b'_', b'e',
        b'x', b'i', b't', 0x00, 0x00,
    ];
    let wasi_path = tmp.path().join("sample_wasi.wasm");
    fs::write(&wasi_path, wasi_wasm).unwrap();

    // `--no-builtins` and `--no-builtin wasi` prevent autoloading compiled-in `wasi`.
    for flags in [
        &["--no-builtins", wasi_path.to_str().unwrap()][..],
        &["--no-builtin", "wasi", wasi_path.to_str().unwrap()][..],
    ] {
        let out = run_shojs(flags, None);
        assert!(!out.status.success());
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("compiled-in module `wasi` is disabled"),
            "got stderr: {stderr}"
        );
    }

    // `--no-builtins --builtin wasi=<path>` consults the override path.
    let missing_wasi = tmp.path().join("missing_wasi.wasm");
    let override_arg = format!("wasi={}", missing_wasi.display());
    let out = run_shojs(
        &[
            "--no-builtins",
            "--builtin",
            &override_arg,
            wasi_path.to_str().unwrap(),
        ],
        None,
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("failed to read builtin `wasi`"),
        "got stderr: {stderr}"
    );
}

#[test]
fn es_module_mjs_files_and_input_type_module() {
    let tmp = TempDir::new("esm");
    let lib_path = tmp.path().join("math.mjs");
    let main_path = tmp.path().join("main.mjs");
    fs::write(
        &lib_path,
        "export let factor = 2;\nexport function bump() { factor = 7; }\nexport default (x) => x * factor;\n",
    )
    .unwrap();
    fs::write(
        &main_path,
        "import mul, { factor, bump } from './math.mjs';\nconst a = mul(6);\nbump();\nconsole.log(a, factor, mul(6));\n",
    )
    .unwrap();

    // Auto-detect `.mjs` file and bundle local relative dependencies into sandboxed guest.
    let out = run_shojs(&[main_path.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "12 7 42\n");

    // Explicit `--input-type module -e` evaluates ES module syntax inline.
    let out = run_shojs(
        &[
            "--input-type",
            "module",
            "-e",
            "export const v = 99; console.log(import.meta.url, v);",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "file:///stdin.mjs 99\n"
    );

    // Comments with apostrophes, regex literals with quotes, template-literal dynamic
    // `import()`, and imports through a symlinked directory must all bundle cleanly.
    let real_dir = tmp.path().join("real_lib");
    fs::create_dir(&real_dir).unwrap();
    fs::write(real_dir.join("sym.mjs"), "export const symVal = 321;\n").unwrap();
    let link_dir = tmp.path().join("link_lib");
    std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

    let tricky_path = tmp.path().join("tricky.mjs");
    fs::write(
        &tricky_path,
        concat!(
            "// it's the entry module\n",
            "/* don't break on block comments either */\n",
            "const rx = /['\"]/;\n",
            "import { symVal } from './link_lib/sym.mjs';\n",
            "import(`./math.mjs`).then(m => console.log(rx.test(\"'\"), symVal, m.factor));\n",
        ),
    )
    .unwrap();
    let out = run_shojs(&[tricky_path.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "true 321 2\n");

    // Uncaught exception inside `setTimeout` must exit non-zero and surface the error.
    let out = run_shojs(
        &[
            "-e",
            "setTimeout(() => { throw new Error('cli-timer-fail'); }, 1);",
        ],
        None,
    );
    assert!(
        !out.status.success(),
        "expected non-zero exit on timer throw"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cli-timer-fail"),
        "expected timer error on stderr, got: {stderr}"
    );
}

#[test]
fn framed_session_reply_distinguishes_value_starting_with_error_prefix() {
    // A legitimate JS return value beginning with `"Error: "` must exit 0 and
    // print on stdout rather than being misclassified as a guest exception.
    let out = run_shojs(&["-p", "'Error: not actually an exception'"], None);
    assert!(
        out.status.success(),
        "expected exit 0, got status={:?}, stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "Error: not actually an exception\n"
    );
}

#[test]
fn bundle_retry_after_stack_overflow() {
    // Trigger a RangeError while lazily loading the `crypto` Node bundle deep
    // on the call stack, catch it, and verify a retry succeeds cleanly.
    let src = r#"
        let firstErr = null;
        function deep(n) {
            if (n === 0) return require("crypto");
            try { return deep(n - 1); }
            catch (e) {
                if (firstErr === null && e instanceof RangeError) firstErr = e.name;
                throw e;
            }
        }
        for (let d = DEPTH - 8; d <= DEPTH + 12 && !firstErr; d++) {
            try { deep(d); } catch (e) {
                if (e instanceof RangeError) firstErr = e.name;
            }
        }
        const c = require("crypto");
        console.log(firstErr, typeof c.createHash);
    "#;
    let src = src.replace("DEPTH", &sho_js::runtime::MAX_CALL_DEPTH.to_string());
    let out = run_shojs(&["-e", &src], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "RangeError function\n"
    );
}

#[test]
fn nul_prefixed_script_fails_with_syntax_error() {
    // Leading NUL + control tag bytes must be framed as REQ_EVAL_SCRIPT so
    // the guest never mistakes script source for a session control command.
    let out = run_shojs(&[], Some(b"\0\x01junk that never runs"));
    assert!(
        !out.status.success(),
        "NUL-prefixed script must not silently succeed: stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("SyntaxError"),
        "expected SyntaxError on stderr, got: {stderr}"
    );
}

#[test]
fn bundle_retry_keeps_published_closures_live() {
    // Regression #6: fail web_core halfway through via a one-shot throw in
    // Object.defineProperty('structuredClone') after URL is already published,
    // call new URL(), retry via structuredClone, and call new URL() again.
    // Must never unload the live AOT module or trap.
    let src = r#"
        void process.version;
        const origDef = Object.defineProperty;
        let threw = false;
        Object.defineProperty = function(o, k, d) {
            if (!threw && o === globalThis && k === "structuredClone") {
                threw = true;
                throw new Error("boom");
            }
            return origDef.call(this, o, k, d);
        };
        let caught = null;
        try { void globalThis.URL; } catch (e) { caught = e.message; }
        Object.defineProperty = origDef;
        const u1 = new URL("https://example.com/a").pathname;
        const sc = structuredClone({ x: 42 }).x;
        const u2 = new URL("https://example.com/b").pathname;
        console.log(caught, u1, sc, u2);
    "#;
    let out = run_shojs(&["-e", src], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "boom /a 42 /b\n");
}

#[test]
fn globals_retry_after_stack_overflow() {
    // P2: trigger a RangeError during initial GLOBALS_JS load (deep on the
    // call stack before any Node global has been touched), catch it, and verify
    // subsequent require('path'), process, Buffer, setTimeout, and URL all work.
    let src = r#"
        function deep(n) {
            if (n === 0) return require("path").sep;
            const r = deep(n - 1);
            return r;
        }
        let firstErr = null;
        for (let d = DEPTH - 13; d <= DEPTH + 17 && !firstErr; d++) {
            try { deep(d); } catch (e) {
                if (e instanceof RangeError) firstErr = e.name;
            }
        }
        const joined = require("path").join("a", "b");
        console.log(
            firstErr,
            joined,
            typeof process.version,
            typeof Buffer.from,
            typeof setTimeout,
            new URL("https://example.com/ok").pathname
        );
    "#;
    let src = src.replace("DEPTH", &sho_js::runtime::MAX_CALL_DEPTH.to_string());
    let out = run_shojs(&["-e", &src], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "RangeError a/b string function function /ok\n"
    );
}

#[test]
fn large_script_above_128kib_fits_framed_channel() {
    // Regression test: scripts > 128 KiB framed with REQ_EVAL_SCRIPT (+2 bytes)
    // must size the input IPC channel from the encoded frame length.
    let mut src = String::with_capacity(140 * 1024);
    src.push_str("// ");
    for _ in 0..(135 * 1024) {
        src.push('a');
    }
    src.push_str("\nconsole.log(12345);\n");
    let out = run_shojs(&[], Some(src.as_bytes()));
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "12345\n");
}

#[test]
fn check_syntax_validates_without_executing() {
    let dir = TempDir::new("check_syntax");

    // 1. Valid JS/TS/ESM files pass `-c` / `--check` with zero side effects.
    let valid_js = dir.path().join("ok.js");
    fs::write(
        &valid_js,
        "throw new Error('must not execute');\nconst x = 1 + 2;\n",
    )
    .unwrap();
    let out = run_shojs(&["-c", valid_js.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "valid JS check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());

    let valid_ts = dir.path().join("ok.mts");
    fs::write(
        &valid_ts,
        "export interface Foo { n: number }\nexport const f = (x: Foo): number => x.n;\n",
    )
    .unwrap();
    let out_ts = run_shojs(&["--check", valid_ts.to_str().unwrap()], None);
    assert!(
        out_ts.status.success(),
        "valid TS check failed: {}",
        String::from_utf8_lossy(&out_ts.stderr)
    );

    // 2. Broken JS, CJS wrapper-escape syntax, and non-erasable TS fail `--check`.
    let bad_js = dir.path().join("bad.js");
    fs::write(&bad_js, "const = ;\n").unwrap();
    let out_bad = run_shojs(&["-c", bad_js.to_str().unwrap()], None);
    assert!(!out_bad.status.success());

    let escape_js = dir.path().join("escape.js");
    fs::write(&escape_js, "}); (function() {\n").unwrap();
    let out_escape = run_shojs(&["-c", escape_js.to_str().unwrap()], None);
    assert!(
        !out_escape.status.success(),
        "CJS wrapper-escape syntax must fail --check"
    );

    let bad_ts = dir.path().join("bad.ts");
    fs::write(&bad_ts, "enum E { A = 1 }\n").unwrap();
    let out_bad_ts = run_shojs(&["--check", bad_ts.to_str().unwrap()], None);
    assert!(!out_bad_ts.status.success());
}

#[test]
fn test_runner_discovers_isolates_and_filters_domains() {
    let dir = TempDir::new("test_runner");
    fs::create_dir_all(dir.path().join("node_modules")).unwrap();
    fs::write(
        dir.path().join("node_modules/ignored.test.js"),
        "process.exit(99);\n",
    )
    .unwrap();
    // Ambient `.d.ts` files inside `test/` must be skipped by discovery.
    fs::create_dir_all(dir.path().join("test")).unwrap();
    fs::write(
        dir.path().join("test/types.d.ts"),
        "export declare const ambientOnly: number;\n",
    )
    .unwrap();

    // File 1: CJS test that mutates globalThis (must not leak to sibling domains)
    fs::write(
        dir.path().join("alpha.test.js"),
        r#"
const test = require('node:test');
const assert = require('node:assert/strict');
globalThis.__LEAKED__ = 'alpha';
test('alpha passes', () => { assert.equal(1 + 1, 2); });
test('alpha filtered', () => { assert.equal(2 + 2, 4); });
"#,
    )
    .unwrap();

    // File 2: TypeScript ESM test verifying isolation from alpha.test.js
    fs::write(
        dir.path().join("beta.test.mts"),
        r#"
import test from 'node:test';
import assert from 'node:assert/strict';
const add = (a: number, b: number): number => a + b;
test('beta isolated', () => {
  assert.equal((globalThis as { __LEAKED__?: string }).__LEAKED__, undefined);
  assert.equal(add(3, 4), 7);
});
"#,
    )
    .unwrap();

    // Run directory discovery across both files on shared SMP Kernel
    let out = run_shojs(
        &[
            "--test",
            "--test-concurrency",
            "2",
            dir.path().to_str().unwrap(),
        ],
        None,
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "shojs --test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("TAP version 13"));
    assert!(stdout.contains("# tests 2"));
    assert!(stdout.contains("# pass 2"));
    assert!(stdout.contains("# fail 0"));
    assert!(!stdout.contains("ignored.test.js"));

    // Verify `--test-name-pattern` skips non-matching tests
    let filt = run_shojs(
        &[
            "--test",
            "--test-name-pattern",
            "passes",
            dir.path().join("alpha.test.js").to_str().unwrap(),
        ],
        None,
    );
    let filt_out = String::from_utf8_lossy(&filt.stdout);
    assert!(filt.status.success(), "filtered stdout:\n{filt_out}");
    assert!(filt_out.contains("ok - alpha passes"));
    assert!(filt_out.contains("ok - alpha filtered # SKIP"));

    // File 3: failing file (explicit process.exit(2)) fails suite without breaking passing files
    let fail_file = dir.path().join("gamma.test.js");
    fs::write(
        &fail_file,
        "console.log('failing-gamma'); process.exit(2);\n",
    )
    .unwrap();
    let out_fail = run_shojs(&["--test", dir.path().to_str().unwrap()], None);
    let fail_stdout = String::from_utf8_lossy(&out_fail.stdout);
    assert!(!out_fail.status.success());
    assert!(fail_stdout.contains("# tests 3"));
    assert!(fail_stdout.contains("# pass 2"));
    assert!(fail_stdout.contains("# fail 1"));
    assert!(fail_stdout.contains("failing-gamma"));
}

#[test]
fn array_buffer_exceeds_64mib_and_oom_throws_range_error() {
    // Allocate a 96 MiB ArrayBuffer (above the former 64 MiB hardcoded cap)
    // and verify read/write at the tail succeeds within the default 1 GiB limit.
    let out = run_shojs(
        &[
            "-p",
            "const ab = new ArrayBuffer(96 * 1024 * 1024); \
             const u8 = new Uint8Array(ab); \
             u8[u8.length - 1] = 0x5a; \
             `${ab.byteLength}:${u8[u8.length - 1]}`",
        ],
        None,
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "96 MiB ArrayBuffer failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(stdout.trim(), "100663296:90");

    // Verify `--max-memory-mb` bounds guest linear memory and turns OOM into
    // a catchable RangeError (never a host trap), and propagates into execArgv.
    let oom = run_shojs(
        &[
            "--max-memory-mb=64",
            "-p",
            "let caught = ''; \
             try { new ArrayBuffer(96 * 1024 * 1024); } catch (e) { caught = e.name; } \
             `${caught}:${process.execArgv.includes('--max-memory-mb=64')}`",
        ],
        None,
    );
    let oom_stdout = String::from_utf8_lossy(&oom.stdout);
    let oom_stderr = String::from_utf8_lossy(&oom.stderr);
    assert!(
        oom.status.success(),
        "OOM RangeError test failed:\nstdout:\n{oom_stdout}\nstderr:\n{oom_stderr}"
    );
    assert_eq!(oom_stdout.trim(), "RangeError:true");
}

#[test]
fn performance_now_is_monotonic_with_sub_millisecond_precision() {
    let out = run_shojs(
        &[
            "-p",
            "let sawFrac = false; let mono = true; \
             let prev = performance.now(); \
             for (let i = 0; i < 200; i++) { \
               const cur = performance.now(); \
               if (cur < prev) mono = false; \
               if (cur !== Math.floor(cur)) sawFrac = true; \
               prev = cur; \
             } \
             `${mono}:${sawFrac}:${performance.timeOrigin > 0}`",
        ],
        None,
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "performance.now() precision test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(stdout.trim(), "true:true:true");
}

#[test]
fn esm_top_level_await_static_dynamic_and_errors() {
    let dir = TempDir::new("esm_tla");

    // Async dependency awaiting a timer and exporting bindings + default.
    fs::write(
        dir.path().join("dep.mjs"),
        r#"
export const before = 'early';
const delayed = await new Promise((resolve) => setTimeout(() => resolve(40), 5));
export const value = delayed + 2;
export default await Promise.resolve('dep-default');
"#,
    )
    .unwrap();

    // Entry module statically importing async dep, using TLA + for-await,
    // and verifying sync nested functions still permit `await` as an identifier.
    let entry = dir.path().join("entry.mjs");
    fs::write(
        &entry,
        r#"
import defVal, { before, value } from './dep.mjs';
const direct = await Promise.resolve(value * 2);
async function* gen() { yield 10; yield 20; }
let sum = 0;
for await (const x of gen()) sum += x;
function syncUsesAwaitName() { let await = 7; return await; }
console.log(`${before}:${value}:${defVal}:${direct}:${sum}:${syncUsesAwaitName()}`);
"#,
    )
    .unwrap();

    let out = run_shojs(&[entry.to_str().unwrap()], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ESM TLA entry failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(stdout.trim(), "early:42:dep-default:84:30:7");

    // Non-blocking dynamic import() of an async module + require(esm) rejection.
    let dyn_cjs = dir.path().join("dyn.cjs");
    fs::write(
        &dyn_cjs,
        r#"
let reqCode = '';
try { require('./dep.mjs'); } catch (e) { reqCode = e.code; }
const events = [];
const p = import('./dep.mjs');
events.push('sync-after-import');
p.then((ns) => {
  events.push(`ns:${ns.value}:${ns.default}`);
  console.log(`${reqCode}|${events.join(',')}`);
});
"#,
    )
    .unwrap();
    let dyn_out = run_shojs(&[dyn_cjs.to_str().unwrap()], None);
    let dyn_stdout = String::from_utf8_lossy(&dyn_out.stdout);
    let dyn_stderr = String::from_utf8_lossy(&dyn_out.stderr);
    assert!(
        dyn_out.status.success(),
        "Dynamic import of TLA module failed:\nstdout:\n{dyn_stdout}\nstderr:\n{dyn_stderr}"
    );
    assert_eq!(
        dyn_stdout.trim(),
        "ERR_REQUIRE_ASYNC_MODULE|sync-after-import,ns:42:dep-default"
    );

    // Rejected top-level await fails entry execution cleanly.
    let rej_mod = dir.path().join("reject.mjs");
    fs::write(&rej_mod, "await Promise.reject(new Error('tla-boom'));\n").unwrap();
    let rej_out = run_shojs(&[rej_mod.to_str().unwrap()], None);
    assert!(!rej_out.status.success());
    let rej_stderr = String::from_utf8_lossy(&rej_out.stderr);
    assert!(
        rej_stderr.contains("tla-boom"),
        "expected tla-boom in stderr, got: {rej_stderr:?}"
    );

    // `let await = 1;` at module top-level is a SyntaxError.
    let bad_mod = dir.path().join("bad_await.mjs");
    fs::write(&bad_mod, "let await = 1;\n").unwrap();
    let bad_out = run_shojs(&[bad_mod.to_str().unwrap()], None);
    assert!(!bad_out.status.success());
    let bad_stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        bad_stderr.contains("SyntaxError"),
        "expected SyntaxError in stderr, got: {bad_stderr:?}"
    );
}

#[test]
fn typed_array_inline_element_access_and_cache_invalidation() {
    let script = r#"
function testAllKinds() {
  const i8 = new Int8Array(4);
  const u8 = new Uint8Array(4);
  const u8c = new Uint8ClampedArray(6);
  const i16 = new Int16Array(4);
  const u16 = new Uint16Array(4);
  const i32 = new Int32Array(4);
  const u32 = new Uint32Array(4);
  const f32 = new Float32Array(4);
  const f64 = new Float64Array(4);

  for (let i = 0; i < 4; i++) {
    i8[i] = i === 0 ? -128 : i === 1 ? 127 : i === 2 ? 255 : 128.9;
    u8[i] = i === 0 ? 0 : i === 1 ? 255 : i === 2 ? -1 : 257.7;
    i16[i] = i === 0 ? -32768 : i === 1 ? 32767 : i === 2 ? 65535 : -32769;
    u16[i] = i === 0 ? 0 : i === 1 ? 65535 : i === 2 ? -1 : 65538;
    i32[i] = i === 0 ? -2147483648 : i === 1 ? 2147483647 : i === 2 ? 0x80000000 : 0xffffffff;
    u32[i] = i === 0 ? 0 : i === 1 ? 0x80000000 : i === 2 ? 0xffffffff : -1;
    f32[i] = i === 0 ? -0 : i === 1 ? 1.5 : i === 2 ? NaN : 1e20;
    f64[i] = i === 0 ? -0 : i === 1 ? Math.PI : i === 2 ? NaN : -1e100;
  }
  const clampedInputs = [-10, 300, 0.5, 1.5, 2.5, NaN];
  for (let i = 0; i < clampedInputs.length; i++) u8c[i] = clampedInputs[i];

  // Adversarial NaN payload via aliased Uint8Array view must stay NaN-box safe.
  const shared = new ArrayBuffer(16);
  const bytes = new Uint8Array(shared);
  bytes.fill(0xff);
  const f64Alias = new Float64Array(shared);
  const f32Alias = new Float32Array(shared);
  const nanOk = Number.isNaN(f64Alias[0]) && Number.isNaN(f32Alias[0]) && typeof f64Alias[0] === 'number';

  // Out-of-bounds reads and writes.
  const oob = u8[4] === undefined && u8[-1] === undefined;
  u8[4] = 99;

  // Detach via ArrayBuffer.prototype.transfer invalidates cached live_len/data_ptr.
  const detBuf = new ArrayBuffer(8);
  const detView = new Uint32Array(detBuf);
  detView[0] = 0xdeadbeef;
  const beforeDet = [detView.length, detView[0]];
  detBuf.transfer();
  const afterDet = [detView.length, detView[0]];

  // Resizable ArrayBuffer shrink/grow updates both fixed and length-tracking views.
  const rab = new ArrayBuffer(16, { maxByteLength: 32 });
  const fixed = new Uint32Array(rab, 0, 3);
  const auto = new Uint32Array(rab);
  fixed[2] = 77;
  rab.resize(8);
  const shrunk = [fixed.length, fixed[0], auto.length, auto[1]];
  rab.resize(24);
  auto[5] = 12345;
  const grown = [fixed.length, fixed[2], auto.length, auto[5]];

  // SharedArrayBuffer grow updates length-tracking view.
  const sab = new SharedArrayBuffer(8, { maxByteLength: 16 });
  const sabView = new Int32Array(sab);
  sabView[1] = -42;
  sab.grow(16);
  sabView[3] = 999;
  const sabRes = [sabView.length, sabView[1], sabView[3]];

  // Prototype `.length` getter override invalidates fast_ta_valid.
  const lenTarget = new Uint8Array(7);
  const lenBefore = lenTarget.length;
  const taProto = Object.getPrototypeOf(Uint8Array.prototype);
  const origDesc = Object.getOwnPropertyDescriptor(taProto, 'length');
  Object.defineProperty(taProto, 'length', { get() { return 999; }, configurable: true });
  const lenOverridden = lenTarget.length;
  Object.defineProperty(taProto, 'length', origDesc);

  return JSON.stringify({
    i8: Array.from(i8),
    u8: Array.from(u8),
    u8c: Array.from(u8c),
    i16: Array.from(i16),
    u16: Array.from(u16),
    i32: Array.from(i32),
    u32: Array.from(u32),
    f32NegZero: Object.is(f32[0], -0),
    f32Val: f32[1],
    f32NaN: Number.isNaN(f32[2]),
    f64NegZero: Object.is(f64[0], -0),
    f64NaN: Number.isNaN(f64[2]),
    nanOk,
    oob,
    beforeDet,
    afterDet,
    shrunk,
    grown,
    sabRes,
    lenBefore,
    lenOverridden,
  });
}
console.log(testAllKinds());
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "TypedArray inline test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"i8":[-128,127,-1,-128],"u8":[0,255,255,1],"u8c":[0,255,0,2,2,0],"i16":[-32768,32767,-1,32767],"u16":[0,65535,65535,2],"i32":[-2147483648,2147483647,-2147483648,-1],"u32":[0,2147483648,4294967295,4294967295],"f32NegZero":true,"f32Val":1.5,"f32NaN":true,"f64NegZero":true,"f64NaN":true,"nanOk":true,"oob":true,"beforeDet":[2,3735928559],"afterDet":[0,null],"shrunk":[0,null,2,0],"grown":[3,0,6,12345],"sabRes":[4,-42,999],"lenBefore":7,"lenOverridden":999}"#
    );
}

#[test]
fn math_intrinsics_aliased_imul_and_f64_bitwise_semantics() {
    let script = r#"
const w = Math.imul;
function testMathAndBitwise(n) {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    // Non-literal loop bound forces f64/mixed paths; exercise bitwise + Math intrinsics.
    const f = i + 0.7;
    sum = (sum + (f | 0) + (f & 0xff) + (f ^ 3) + (f << 1) + (f >> 1) + (f >>> 0) + (~f)) | 0;
    sum = (sum + w(i, 2654435761) + Math.imul(f, -3) + Math.clz32(f)) | 0;
  }
  const froundOk = Math.fround(1.5) === 1.5 && Object.is(Math.fround(-0), -0)
    && Number.isNaN(Math.fround(NaN)) && Math.fround(1.337) === Math.fround(1.337);
  const minMaxOk = Object.is(Math.min(0, -0), -0) && Object.is(Math.max(0, -0), 0)
    && Number.isNaN(Math.min(1, NaN)) && Number.isNaN(Math.max(NaN, 1))
    && Math.min(-5, 3) === -5 && Math.max(-5, 3) === 3;
  const edgeBitwise = [
    (4294967297.9 | 0),
    (-4294967297.9 | 0),
    (NaN | 0),
    (Infinity | 0),
    (~(3.9)),
    (~(-1.9)),
    (+(42)),
    (+(1.5)),
    (+"7"),
    Math.imul(0xffffffff, 5),
    w(0x7fffffff, 0x7fffffff),
    w(4294967297.5, 3),
    w("6", "7"),
    Math.clz32(0),
    Math.clz32(1),
    Math.clz32(0x80000000),
    Math.clz32(NaN),
  ];
  // Mutating Math.imul must not break aliased `w`, while direct `Math.imul` observes override.
  const orig = Math.imul;
  Math.imul = (a, b) => a + b + 1000;
  const mutatedDirect = Math.imul(2, 3);
  const aliasedStillOrig = w(2, 3);
  Math.imul = orig;
  return JSON.stringify({ sum, froundOk, minMaxOk, edgeBitwise, mutatedDirect, aliasedStillOrig });
}
console.log(testMathAndBitwise(200));
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Math/bitwise test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"sum":-531075049,"froundOk":true,"minMaxOk":true,"edgeBitwise":[1,-1,0,0,-4,0,42,1.5,7,-5,1,3,42,32,31,0,32],"mutatedDirect":1005,"aliasedStillOrig":6}"#
    );
}

#[test]
fn numeric_inference_unboxes_var_and_dynamic_for_bounds_safely() {
    let script = r#"
function dynLoop(n) {
  let s = 0;
  for (let i = 0; i < n; i++) s = (s + i) | 0;
  return s;
}
function varKernel(a, b) {
  var c, d = 0, i = 0;
  c = (a + b) | 0;
  for (i = 0; i < 16; i++) {
    d = (d + ((c + i) | 0) + (~i)) | 0;
  }
  return d;
}
function hoistedVarBeforeInit() {
  var x;
  const before = x;
  x = 42;
  return [before === undefined, x];
}
function conditionalVarInit(flag) {
  var y;
  if (flag) y = 7;
  return y === undefined ? "undef" : y;
}
console.log(JSON.stringify({
  dynInt: dynLoop(10),
  dynFloat: dynLoop(3.5),
  dynNeg: dynLoop(-5),
  dynNaN: dynLoop(NaN),
  dynStr: dynLoop("4"),
  varK: varKernel(100, 23),
  hoisted: hoistedVarBeforeInit(),
  condF: conditionalVarInit(false),
  condT: conditionalVarInit(true),
}));
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Numeric inference test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"dynInt":45,"dynFloat":6,"dynNeg":0,"dynNaN":0,"dynStr":6,"varK":1952,"hoisted":[true,42],"condF":"undef","condT":7}"#
    );
}

#[test]
fn else_if_depth_limit_and_chain_execution() {
    let script = r#"
let okChain = "let y = -1; if (x === 0) { y = 0; }";
for (let i = 1; i < 100; i++) okChain += ` else if (x === ${i}) { y = ${i}; }`;
okChain += " return y;";
const fnOk = new Function("x", okChain);

let hugeChain = "let y = -1; if (x === 0) { y = 0; }";
for (let i = 1; i < 5000; i++) hugeChain += ` else if (x === ${i}) { y = ${i}; }`;
hugeChain += " return y;";
let caughtName = "";
try {
  new Function("x", hugeChain);
} catch (e) {
  caughtName = e.name;
}
console.log(JSON.stringify({ first: fnOk(0), mid: fnOk(57), last: fnOk(99), miss: fnOk(100), caughtName }));
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "else-if test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"first":0,"mid":57,"last":99,"miss":-1,"caughtName":"SyntaxError"}"#
    );
}

#[test]
fn esm_tla_large_module_unsettled_rejection_and_long_chains() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_tla_edge_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Large TLA module (>350 top-level `if`s -> >900 CFG blocks, plus 2,000 top-level calls).
    let mut big_mod = String::from("let acc = 0;\nfunction bump(v) { return v + 1; }\n");
    for i in 0..400 {
        big_mod.push_str(&format!("if (acc === {i}) {{ acc = {}; }}\n", i + 1));
    }
    for _ in 0..2000 {
        big_mod.push_str("acc = bump(acc);\n");
    }
    big_mod.push_str(
        "const settled = await Promise.resolve(acc);\nconsole.log('BIG_TLA=' + settled);\n",
    );
    let big_path = dir.join("big_tla.mjs");
    std::fs::write(&big_path, &big_mod).unwrap();

    let out_big = run_shojs(&[big_path.to_str().unwrap()], None);
    let stdout_big = String::from_utf8_lossy(&out_big.stdout);
    let stderr_big = String::from_utf8_lossy(&out_big.stderr);
    assert!(
        out_big.status.success(),
        "Large TLA module failed:\nstdout:\n{stdout_big}\nstderr:\n{stderr_big}"
    );
    assert_eq!(stdout_big.trim(), "BIG_TLA=2400");

    // 2. Unsettled top-level await must exit non-zero and not execute trailing code.
    let unsettled_path = dir.join("unsettled.mjs");
    std::fs::write(
        &unsettled_path,
        "await new Promise(() => {});\nconsole.log('SHOULD_NOT_RUN');\n",
    )
    .unwrap();
    let out_unsettled = run_shojs(&[unsettled_path.to_str().unwrap()], None);
    let stdout_unsettled = String::from_utf8_lossy(&out_unsettled.stdout);
    let stderr_unsettled = String::from_utf8_lossy(&out_unsettled.stderr);
    assert!(
        !out_unsettled.status.success(),
        "Unsettled TLA must fail with non-zero exit:\nstdout:\n{stdout_unsettled}\nstderr:\n{stderr_unsettled}"
    );
    assert!(
        !stdout_unsettled.contains("SHOULD_NOT_RUN"),
        "Trailing statement after unsettled TLA must not run"
    );

    // 3. Long left-nested binary & member/call chains in an ES module must not overflow `expr_has_tla`.
    let mut chain_mod = String::from("const p = 1;\nexport const s = p");
    for _ in 0..2000 {
        chain_mod.push_str(" + p");
    }
    chain_mod.push_str(";\nconst o = { a() { return this; }, v: 7 };\nexport const c = o");
    for _ in 0..2000 {
        chain_mod.push_str(".a()");
    }
    chain_mod.push_str(".v;\nconsole.log(JSON.stringify({ s, c }));\n");
    let chain_path = dir.join("long_chain.mjs");
    std::fs::write(&chain_path, &chain_mod).unwrap();
    let out_chain = run_shojs(&[chain_path.to_str().unwrap()], None);
    let stdout_chain = String::from_utf8_lossy(&out_chain.stdout);
    let stderr_chain = String::from_utf8_lossy(&out_chain.stderr);
    assert!(
        out_chain.status.success(),
        "Long chain ESM failed:\nstdout:\n{stdout_chain}\nstderr:\n{stderr_chain}"
    );
    assert_eq!(stdout_chain.trim(), r#"{"s":2001,"c":7}"#);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cjs_tier0_lazy_child_preserves_dynamic_import_referrer() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_cjs_dynimport_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let lib_dir = dir.join("lib");
    std::fs::create_dir_all(&lib_dir).unwrap();
    std::fs::write(lib_dir.join("chunk.mjs"), "export const answer = 42;\n").unwrap();

    // >32 KiB CJS file whose eager top-level code is Tier-0-compatible and whose
    // cold exported function is lazily pre-parsed and performs relative `import('./chunk.mjs')`.
    let mut big_cjs = String::from("const pad = '");
    for _ in 0..35_000 {
        big_cjs.push('x');
    }
    big_cjs.push_str(
        "';\n\
         function loadChunk() {\n\
           const a = 1; const b = 2; const c = 3; const d = 4; const e = 5;\n\
           const f = 6; const g = 7; const h = 8; const i = 9; const j = 10;\n\
           const k = a + b + c + d + e + f + g + h + i + j + pad.length;\n\
           return import('./chunk.mjs').then((m) => m.answer + (k > 0 ? 0 : 1));\n\
         }\n\
         module.exports = { loadChunk };\n",
    );
    std::fs::write(lib_dir.join("big.cjs"), &big_cjs).unwrap();
    let entry_path = dir.join("entry.cjs");
    std::fs::write(
        &entry_path,
        "const { loadChunk } = require('./lib/big.cjs');\n\
         loadChunk().then((v) => console.log('CJS_DYN=' + v));\n",
    )
    .unwrap();

    let out = run_shojs(&[entry_path.to_str().unwrap()], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "CJS Tier-0 dynamic import failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(stdout.trim(), "CJS_DYN=42");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm_memory_over_64mib_syncs_across_host_chunks() {
    // Minimal Wasm module importing `env.mem` (1025 pages = 64 MiB + 64 KiB)
    // and exporting `rw(off, val) -> i32` that reads old byte at `off` and writes `val`.
    // Built inline as a tiny valid Wasm binary:
    // type 0: (i32, i32) -> i32
    // import env.mem: memory min=1025
    // func 0: type 0
    // export "rw": func 0
    // code 0: (local i32) local.get 0; i32.load8_u 0 0; local.set 2; local.get 0; local.get 1; i32.store8 0 0; local.get 2
    let script = r#"
const mem = new WebAssembly.Memory({ initial: 1025 });
const u8 = new Uint8Array(mem.buffer);
const hiOff = 64 * 1024 * 1024 + 17;
u8[0] = 7;
u8[hiOff] = 99;
const wasmBytes = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  // Type section: 1 type (i32, i32) -> i32
  0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
  // Import section: env.mem memory min=1025 (LEB128: 0x81, 0x08)
  0x02, 0x0d, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x03, 0x6d, 0x65, 0x6d, 0x02, 0x00, 0x81, 0x08,
  // Function section: 1 func of type 0
  0x03, 0x02, 0x01, 0x00,
  // Export section: "rw" -> func 0
  0x07, 0x06, 0x01, 0x02, 0x72, 0x77, 0x00, 0x00,
  // Code section: 1 body
  0x0a, 0x16, 0x01, 0x14, 0x01, 0x01, 0x7f,
    0x20, 0x00, 0x2d, 0x00, 0x00, 0x21, 0x02,
    0x20, 0x00, 0x20, 0x01, 0x3a, 0x00, 0x00,
    0x20, 0x02, 0x0b,
]);
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { mem } });
const old0 = inst.exports.rw(0, 42);
const oldHi = inst.exports.rw(hiOff, 123);
console.log(JSON.stringify({ old0, oldHi, new0: u8[0], newHi: u8[hiOff] }));
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        ">64 MiB WebAssembly.Memory sync failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"old0":7,"oldHi":99,"new0":42,"newHi":123}"#
    );
}

#[test]
fn dynamic_for_loop_f64_indexing_and_large_counter_precision() {
    let script = r#"
function sumTyped(ta, n) {
  let s = 0;
  for (let i = 0; i < n; i++) {
    s += ta[i];
  }
  return s;
}
function fillArray(arr, n) {
  for (let i = 0; i < n; i++) {
    arr[i] = i * 2;
  }
  return arr[n - 1];
}
function highCounter() {
  const out = [];
  for (let i = 2 ** 49 - 2048; i < 2 ** 49 + 2048; i += 1024) {
    out.push(i);
  }
  return out;
}
function infLoopBreak() {
  let last = -1;
  for (let i = 0; i < Infinity; i += 1024) {
    last = i;
    if (i >= 4096) break;
  }
  return last;
}
const u32 = new Uint32Array([10, 20, 30, 40]);
const arr = new Array(5);
console.log(JSON.stringify({
  sum: sumTyped(u32, u32.length),
  fill: fillArray(arr, 5),
  high: highCounter(),
  inf: infLoopBreak(),
}));
"#;
    let out = run_shojs(&["-e", script], None);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Dynamic for-loop f64 test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        r#"{"sum":100,"fill":8,"high":[562949953419264,562949953420288,562949953421312,562949953422336],"inf":4096}"#
    );
}
