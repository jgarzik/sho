//! End-to-end subprocess integration tests for the Node-compatible `shojs` CLI.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

fn shojs_bin() -> &'static str {
    env!("CARGO_BIN_EXE_shojs")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("shojs-test-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_shojs(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(shojs_bin());
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn shojs binary");
    if let Some(bytes) = stdin_bytes {
        child
            .stdin
            .take()
            .expect("stdin pipe")
            .write_all(bytes)
            .expect("write stdin");
    }
    child.wait_with_output().expect("wait shojs binary")
}

/// Minimal valid WebAssembly binary exporting `answer() -> i32` (returns 42)
/// and `_start() -> i32` (returns 77).
fn sample_wasm_binary() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type 0: () -> i32
        0x03, 0x03, 0x02, 0x00, 0x00, // func 0, func 1 -> type 0
        // exports: "_start" -> 0, "answer" -> 1
        0x07, 0x13, 0x02, 0x06, b'_', b's', b't', b'a', b'r', b't', 0x00, 0x00, 0x06, b'a', b'n',
        b's', b'w', b'e', b'r', 0x00, 0x01,
        // code: func 0 -> i32.const 77; func 1 -> i32.const 42
        0x0a, 0x0c, 0x02, 0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, 0x04, 0x00, 0x41, 0x2a, 0x0b,
    ]
}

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

    // `--no-builtins` and `--no-builtin js` prevent autoloading compiled-in `js`.
    for flags in [
        &["--no-builtins", "-p", "1+1"][..],
        &["--no-builtin", "js", "-p", "1+1"][..],
    ] {
        let out = run_shojs(flags, None);
        assert!(!out.status.success());
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("compiled-in module `js` is disabled"),
            "got stderr: {stderr}"
        );
    }

    // `--no-builtins --builtin js=<path>` loads an external module instead of compiled-in `js`
    // (using a missing path proves `--builtin` is consulted rather than the compiled-in ELF).
    let missing_js = tmp.path().join("missing_js.wasm");
    let override_arg = format!("js={}", missing_js.display());
    let out = run_shojs(
        &["--no-builtins", "--builtin", &override_arg, "-p", "1+1"],
        None,
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("failed to read builtin `js`"),
        "got stderr: {stderr}"
    );

    // `--no-builtin regexp` disables the compiled-in `regexp` library module.
    let out = run_shojs(&["--no-builtin", "regexp", "-p", "1+1"], None);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("compiled-in module `regexp` is disabled"),
        "got stderr: {stderr}"
    );

    // `--builtin regexp=<path>` consults the override path.
    let missing_rx = tmp.path().join("missing_regexp.wasm");
    let rx_override = format!("regexp={}", missing_rx.display());
    let out = run_shojs(&["--builtin", &rx_override, "-p", "1+1"], None);
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("failed to read builtin `regexp`"),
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
fn node_globals_cjs_esm_json_preloads_and_web_apis() {
    let tmp = TempDir::new("node-globals");

    // 1. Buffer, process.env descriptor, timers/nextTick/setImmediate ordering,
    //    URL/URLSearchParams, TextEncoder/Decoder, atob/btoa, structuredClone,
    //    AbortController/EventTarget, WebCrypto subtle.digest, Web Streams.
    let out = run_shojs(
        &[
            "-e",
            r#"
(async () => {
  // Buffer
  const b1 = Buffer.from('hello world', 'utf8');
  const b2 = Buffer.from(b1.toString('base64'), 'base64');
  const b3 = Buffer.from(b2.toString('hex'), 'hex');
  const num = Buffer.alloc(6);
  num.writeUInt32BE(0x12345678, 0);
  num.writeInt16LE(-42, 4);
  const bufOk = Buffer.isBuffer(b1) && (b1 instanceof Uint8Array)
    && b3.equals(b1) && b1.indexOf('world') === 6
    && num.readUInt32BE(0) === 0x12345678 && num.readInt16LE(4) === -42;

  // process.env HostObject proxy + getOwnPropertyDescriptor
  process.env.SHOJS_TEST_KEY = 'abc123';
  const envDesc = Object.getOwnPropertyDescriptor(process.env, 'SHOJS_TEST_KEY');
  const envOk = envDesc && envDesc.value === 'abc123' && envDesc.enumerable === true
    && ('SHOJS_TEST_KEY' in process.env) && Object.keys(process.env).includes('SHOJS_TEST_KEY');
  delete process.env.SHOJS_TEST_KEY;
  const envDelOk = !('SHOJS_TEST_KEY' in process.env);

  // URL + URLSearchParams + TextEncoder/Decoder + atob/btoa
  const u = new URL('https://example.com:8443/a/b/../c?x=1&y=2#frag');
  u.searchParams.append('z', '3');
  const urlOk = u.origin === 'https://example.com:8443'
    && u.pathname === '/a/c'
    && u.search === '?x=1&y=2&z=3'
    && u.hash === '#frag'
    && URL.canParse('https://sho.dev/ok')
    && !URL.canParse('not a url');
  const te = new TextEncoder();
  const td = new TextDecoder();
  const txtOk = td.decode(te.encode('café 🦀')) === 'café 🦀'
    && atob(btoa('shojs-test')) === 'shojs-test';

  // structuredClone with cycle + Map + Uint8Array
  const orig = { a: 1, m: new Map([['k', [1, 2]]]), u: new Uint8Array([9, 8]) };
  orig.self = orig;
  const cloned = structuredClone(orig);
  const cloneOk = cloned !== orig && cloned.self === cloned
    && cloned.m.get('k')[1] === 2 && cloned.u[0] === 9;

  // AbortController + EventTarget
  const ac = new AbortController();
  let abortedEvt = false;
  ac.signal.addEventListener('abort', () => { abortedEvt = true; });
  ac.abort('stop');
  const abortOk = ac.signal.aborted && ac.signal.reason === 'stop' && abortedEvt;

  // WebCrypto subtle.digest + randomUUID
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', te.encode('abc')));
  const shaHex = Buffer.from(digest).toString('hex');
  const cryptoOk = shaHex === 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(crypto.randomUUID());

  // Web Streams
  const rs = new ReadableStream({
    start(c) { c.enqueue('a'); c.enqueue('b'); c.close(); }
  });
  const ts = new TransformStream({
    transform(chunk, c) { c.enqueue(chunk.toUpperCase()); }
  });
  let streamed = '';
  for await (const ch of rs.pipeThrough(ts)) streamed += ch;
  const streamOk = streamed === 'AB';

  // nextTick > microtask > setImmediate ordering + unref'd timer doesn't hang
  const order = [];
  const t = setTimeout(() => {}, 60000);
  t.unref();
  setImmediate(() => {
    order.push('imm');
    console.log(JSON.stringify({ bufOk, envOk, envDelOk, urlOk, txtOk, cloneOk, abortOk, cryptoOk, streamOk, order }));
  });
  Promise.resolve().then(() => order.push('micro'));
  process.nextTick(() => order.push('tick'));
})();
"#,
        ],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        r#"{"bufOk":true,"envOk":true,"envDelOk":true,"urlOk":true,"txtOk":true,"cloneOk":true,"abortOk":true,"cryptoOk":true,"streamOk":true,"order":["tick","micro","imm"]}"#
    );

    // 2. CommonJS require, package.json exports + node_modules, JSON, -r preload, shebang,
    //    and ESM importing CJS + JSON!
    let pkg_dir = tmp.path().join("node_modules").join("my-pkg");
    fs::create_dir_all(&pkg_dir).unwrap();
    fs::write(
        pkg_dir.join("package.json"),
        r#"{"name":"my-pkg","exports":{".":{"require":"./cjs.js","import":"./esm.mjs"}}}"#,
    )
    .unwrap();
    fs::write(
        pkg_dir.join("cjs.js"),
        "module.exports = { kind: 'cjs', n: 41 };\n",
    )
    .unwrap();
    fs::write(
        pkg_dir.join("esm.mjs"),
        "export const kind = 'esm'; export const n = 42;\n",
    )
    .unwrap();
    fs::write(tmp.path().join("data.json"), r#"{"hello":"json"}"#).unwrap();
    fs::write(
        tmp.path().join("preload.js"),
        "globalThis.__PRELOADED = 'yes';\n",
    )
    .unwrap();

    let cjs_entry = tmp.path().join("app.cjs");
    fs::write(
        &cjs_entry,
        concat!(
            "#!/usr/bin/env shojs\n",
            "const pkg = require('my-pkg');\n",
            "const data = require('./data.json');\n",
            "console.log(globalThis.__PRELOADED, pkg.kind, pkg.n, data.hello, require.main === module);\n",
        ),
    )
    .unwrap();

    let out = run_shojs(
        &[
            "-r",
            tmp.path().join("preload.js").to_str().unwrap(),
            cjs_entry.to_str().unwrap(),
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
        "yes cjs 41 json true\n"
    );

    // ESM importing package conditional exports ("import") + JSON + CJS interop!
    let esm_entry = tmp.path().join("app.mjs");
    fs::write(
        &esm_entry,
        concat!(
            "import { kind, n } from 'my-pkg';\n",
            "import data from './data.json';\n",
            "import cjsMod from './node_modules/my-pkg/cjs.js';\n",
            "console.log(kind, n, data.hello, cjsMod.kind);\n",
        ),
    )
    .unwrap();
    let out = run_shojs(&[esm_entry.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "esm 42 json cjs\n");

    // 3. `process.exit(7)` exits immediately with code 7 and skips following lines.
    let out = run_shojs(
        &[
            "-e",
            "console.log('before'); process.exit(7); console.log('after');",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(7));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "before\n");
}

#[test]
fn node_tier1_core_modules_and_fs_sandbox() {
    let tmp = TempDir::new("tier1");
    let script = tmp.path().join("tier1.mjs");
    fs::write(
        &script,
        r#"
import assert from 'node:assert/strict';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import url from 'node:url';
import qs from 'node:querystring';
import { StringDecoder } from 'node:string_decoder';
import events, { EventEmitter } from 'node:events';
import util from 'node:util';
import timersP from 'node:timers/promises';
import mod from 'node:module';
import { Readable, Transform, Writable } from 'node:stream';
import streamP from 'node:stream/promises';
import consumers from 'node:stream/consumers';

async function main() {
const workDir = process.argv[2];

// path (posix + win32)
assert.strictEqual(path.join('/a', 'b', '..', 'c.txt'), '/a/c.txt');
assert.strictEqual(path.extname('/dir/file.tar.gz'), '.gz');
assert.strictEqual(path.relative('/a/b/c', '/a/d/e'), '../../d/e');
assert.deepStrictEqual(path.parse('/dir/foo.js'), { root: '/', dir: '/dir', base: 'foo.js', ext: '.js', name: 'foo' });
assert.strictEqual(path.win32.join('C:\\foo', 'bar\\..\\baz'), 'C:\\foo\\baz');

// os
assert.strictEqual(os.platform(), 'linux');
assert.strictEqual(os.arch(), 'x64');
assert.strictEqual(os.EOL, '\n');
assert.ok(os.cpus().length >= 1);
assert.ok(os.hostname().length > 0);

// url + querystring
const fileUrl = url.pathToFileURL(path.join(workDir, 'hello world.txt'));
assert.strictEqual(url.fileURLToPath(fileUrl), path.join(workDir, 'hello world.txt'));
assert.deepStrictEqual(Object.assign({}, qs.parse('a=1&b=two&a=3')), { a: ['1', '3'], b: 'two' });
assert.strictEqual(qs.stringify({ x: '1', y: 'hello world' }), 'x=1&y=hello%20world');

// string_decoder (split multi-byte UTF-8 euro sign 0xE2 0x82 0xAC across chunks)
const sd = new StringDecoder('utf8');
assert.strictEqual(sd.write(Buffer.from([0xe2, 0x82])), '');
assert.strictEqual(sd.write(Buffer.from([0xac])) + sd.end(), '€');

// events (once)
const ee = new EventEmitter();
setImmediate(() => ee.emit('ping', 10, 20));
const [p1, p2] = await events.once(ee, 'ping');
assert.deepStrictEqual([p1, p2], [10, 20]);

// util + assert
assert.strictEqual(util.format('%s=%d', 'n', 42), 'n=42');
assert.strictEqual(util.isDeepStrictEqual({ a: [1, 2] }, { a: [1, 2] }), true);
assert.strictEqual(util.types.isUint8Array(Buffer.from('hi')), true);
const pf = util.promisify((x, cb) => setImmediate(() => cb(null, x * 2)));
assert.strictEqual(await pf(21), 42);
assert.throws(() => assert.strictEqual(1, 2), { code: 'ERR_ASSERTION' });
await assert.rejects(async () => { throw new RangeError('boom'); }, RangeError);

// timers/promises + module
assert.strictEqual(await timersP.setTimeout(1, 'slept'), 'slept');
assert.strictEqual(await timersP.setImmediate('now'), 'now');
assert.strictEqual(mod.isBuiltin('node:fs'), true);
assert.ok(mod.builtinModules.includes('fs'));

// stream + stream/promises + stream/consumers
const upper = new Transform({
  transform(chunk, _enc, cb) { cb(null, Buffer.from(chunk.toString().toUpperCase())); },
});
const collected = [];
const sink = new Writable({
  write(chunk, _enc, cb) { collected.push(chunk.toString()); cb(); },
});
await streamP.pipeline(Readable.from(['hello ', 'shojs']), upper, sink);
assert.strictEqual(collected.join(''), 'HELLO SHOJS');
assert.strictEqual(await consumers.text(Readable.from(['abc', 'def'])), 'abcdef');

// fs sync + promises + createReadStream / createWriteStream
const sub = path.join(workDir, 'nested', 'dir');
fs.mkdirSync(sub, { recursive: true });
const f1 = path.join(sub, 'a.txt');
const f2 = path.join(sub, 'b.txt');
fs.writeFileSync(f1, 'hello ');
fs.appendFileSync(f1, 'world');
assert.strictEqual(fs.readFileSync(f1, 'utf8'), 'hello world');
assert.strictEqual(fs.statSync(f1).isFile(), true);
assert.strictEqual(fs.statSync(f1).size, 11);

const asyncText = await fsp.readFile(f1, 'utf8');
assert.strictEqual(asyncText, 'hello world');
const stAsync = await fsp.stat(f1);
assert.strictEqual(stAsync.size, 11);

// Streaming file copy through async OP_FS_READ / OP_FS_WRITE
await streamP.pipeline(fs.createReadStream(f1), fs.createWriteStream(f2));
assert.strictEqual(fs.readFileSync(f2, 'utf8'), 'hello world');

const dirEntries = fs.readdirSync(sub, { withFileTypes: true }).map((d) => [d.name, d.isFile()]);
assert.deepStrictEqual(dirEntries, [['a.txt', true], ['b.txt', true]]);

const f3 = path.join(sub, 'c.txt');
fs.renameSync(f2, f3);
assert.strictEqual(fs.existsSync(f2), false);
assert.strictEqual(fs.readFileSync(f3, 'utf8'), 'hello world');

const fh = await fsp.open(f3, 'r');
assert.strictEqual(await fh.readFile('utf8'), 'hello world');
await fh.close();

fs.rmSync(path.join(workDir, 'nested'), { recursive: true, force: true });
assert.strictEqual(fs.existsSync(sub), false);

console.log('TIER1_OK');
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();

    let out = run_shojs(
        &[script.to_str().unwrap(), tmp.path().to_str().unwrap()],
        None,
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "TIER1_OK\n");

    // Verify `--deny-fs` blocks `fs.readFileSync` cleanly with EACCES.
    let denied = run_shojs(
        &[
            "--deny-fs",
            "-e",
            "const fs = require('node:fs'); try { fs.readFileSync('/etc/hostname'); console.log('LEAK'); } catch (e) { console.log(e.code); }",
        ],
        None,
    );
    assert!(
        denied.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&denied.stderr)
    );
    assert_eq!(String::from_utf8(denied.stdout).unwrap(), "EPERM\n");
}
