//! Sandbox isolation, capability limits, and code-cache security CLI tests.

mod common;

use std::fs;
use std::process::{Command, Stdio};

use common::{TempDir, run_shojs, shojs_bin};

#[test]
fn cjs_wrapper_sandbox_isolation_and_fs_parity() {
    let tmp = TempDir::new("regressions");

    // 1. CJS entry runs inside CommonJS wrapper (top-level `return`, `this === exports`, `require.main.id === '.'`).
    let cjs_file = tmp.path().join("entry.cjs");
    fs::write(
        &cjs_file,
        r#"
const fs = require('node:fs');
const os = require('node:os');
const fd = fs.openSync(__filename, 'r');
const fst = fs.fstatSync(fd);
fs.closeSync(fd);
console.log(JSON.stringify({
  thisIsExports: this === exports,
  mainId: require.main.id,
  fstatSizeOk: fst.size > 0 && fst.isFile(),
  realPid: process.pid > 1,
  realTotalMem: os.totalmem() > 0,
}));
return;
console.log('UNREACHABLE');
"#,
    )
    .unwrap();
    let out = run_shojs(&[cjs_file.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        r#"{"thisIsExports":true,"mainId":".","fstatSizeOk":true,"realPid":true,"realTotalMem":true}"#
    );

    // 2. Worker non-zero exit code + `--deny-fs` blocks file-backed Worker probe.
    let worker_exit = run_shojs(
        &[
            "-e",
            "const { Worker } = require('node:worker_threads'); const w = new Worker('process.exit(7);', { eval: true }); w.on('exit', (c) => console.log('code=' + c));",
        ],
        None,
    );
    assert!(
        worker_exit.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&worker_exit.stderr)
    );
    assert_eq!(String::from_utf8(worker_exit.stdout).unwrap(), "code=7\n");

    let worker_denied = run_shojs(
        &[
            "--deny-all",
            "-e",
            "const { Worker } = require('node:worker_threads'); try { new Worker('/etc/hostname'); console.log('LEAK'); } catch (e) { console.log(e.message.includes('EACCES')); }",
        ],
        None,
    );
    assert!(
        worker_denied.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&worker_denied.stderr)
    );
    assert_eq!(String::from_utf8(worker_denied.stdout).unwrap(), "true\n");

    // 3. `--deny-all --allow-net=/tmp/...` permits Unix only and denies TCP.
    let unix_flag = format!("--allow-net={}", tmp.path().to_str().unwrap());
    let unix_only = run_shojs(
        &[
            "--deny-all",
            &unix_flag,
            "-e",
            "const net = require('node:net'); const s = net.createServer(); s.on('error', (e) => console.log(e.code)); s.listen(0, '127.0.0.1');",
        ],
        None,
    );
    assert!(
        unix_only.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&unix_only.stderr)
    );
    assert_eq!(String::from_utf8(unix_only.stdout).unwrap(), "EACCES\n");

    // 4. `fs.mkdirSync(..., { recursive: true })` succeeds inside `--deny-all --allow-write <subdir>`.
    let nested_dir = tmp.path().join("a").join("b").join("c");
    let mkdir_sandbox = run_shojs(
        &[
            "--deny-all",
            "--allow-write",
            tmp.path().to_str().unwrap(),
            "-e",
            &format!(
                "const fs = require('node:fs'); fs.mkdirSync({:?}, {{ recursive: true }}); console.log(fs.existsSync({:?}));",
                nested_dir.to_str().unwrap(),
                nested_dir.to_str().unwrap()
            ),
        ],
        None,
    );
    assert!(
        mkdir_sandbox.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&mkdir_sandbox.stderr)
    );
    assert_eq!(String::from_utf8(mkdir_sandbox.stdout).unwrap(), "true\n");

    // 5. Dual-stack `net.connect` fallback when the first resolved address refuses
    //    (e.g. `::1` before `127.0.0.1` for `localhost` on dual-stack hosts).
    let dual_stack = run_shojs(
        &[
            "-e",
            r#"
const assert = require('node:assert/strict');
const net = require('node:net');

async function run() {
  const srv = net.createServer((sock) => sock.on('data', (d) => sock.end(d)));
  await new Promise((res) => srv.listen(0, '127.0.0.1', res));
  const port = srv.address().port;

  // Custom lookup returning an unbound IPv6 loopback before the listening IPv4 loopback.
  const dualLookup = (_host, opts, cb) => {
    const list = [
      { address: '::1', family: 6 },
      { address: '127.0.0.1', family: 4 },
    ];
    if (opts && opts.all) cb(null, list);
    else cb(null, list[0].address, list[0].family);
  };

  // Default autoSelectFamily=true falls back from ::1 to 127.0.0.1.
  const reply = await new Promise((resolve, reject) => {
    const c = net.connect({ host: 'localhost', port, lookup: dualLookup }, () => c.write('dual-ok'));
    const bufs = [];
    c.on('data', (d) => bufs.push(d));
    c.on('end', () => resolve(Buffer.concat(bufs).toString()));
    c.on('error', reject);
  });
  assert.strictEqual(reply, 'dual-ok');

  // autoSelectFamily=false tries only the first resolved address (::1) and fails.
  const errCode = await new Promise((resolve) => {
    const c = net.connect({ host: 'localhost', port, lookup: dualLookup, autoSelectFamily: false });
    c.on('connect', () => { c.destroy(); resolve('UNEXPECTED_CONNECT'); });
    c.on('error', (e) => resolve(e.code || 'ERR'));
  });
  assert.notStrictEqual(errCode, 'UNEXPECTED_CONNECT');

  await new Promise((res) => srv.close(res));
  console.log('DUAL_STACK_OK');
}
run().catch((e) => { console.error(e); process.exit(1); });
"#,
        ],
        None,
    );
    assert!(
        dual_stack.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dual_stack.stderr)
    );
    assert_eq!(
        String::from_utf8(dual_stack.stdout).unwrap(),
        "DUAL_STACK_OK\n"
    );
}

#[test]
fn sandbox_path_isolation_and_resource_limits() {
    let tmp = TempDir::new("phase8");

    // 1. ESM bundler under `--deny-fs` must block `../` escape outside `entry_dir`.
    let app_dir = tmp.path().join("app");
    fs::create_dir_all(&app_dir).unwrap();
    fs::write(tmp.path().join("outside.mjs"), "export const secret = 99;").unwrap();
    let escape_entry = app_dir.join("escape.mjs");
    fs::write(
        &escape_entry,
        "import { secret } from '../outside.mjs'; console.log(secret);\n",
    )
    .unwrap();
    let esc_out = run_shojs(&["--deny-fs", escape_entry.to_str().unwrap()], None);
    assert!(
        !esc_out.status.success(),
        "ESM bundler must not preload `../outside.mjs` outside entry_dir"
    );

    // 2. Out-of-range CIDR prefixes must fail explicitly.
    for bad_rule in ["--allow-net=10.0.0.0/33", "--allow-net=2001:db8::/129"] {
        let out = run_shojs(&["--deny-all", bad_rule, "-e", "1"], None);
        assert!(
            !out.status.success(),
            "expected `{bad_rule}` to be rejected"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("CIDR") || stderr.contains("prefix"),
            "unexpected stderr for `{bad_rule}`: {stderr}"
        );
    }

    // 3. `os.homedir()` and `os.tmpdir()` must respect `--allow-env`.
    let env_out = Command::new(shojs_bin())
        .env("HOME", "/home/secret-user")
        .env("TMPDIR", "/var/secret-tmp")
        .env("ALLOWED_KEY", "ok")
        .args([
            "--deny-all",
            "--allow-env",
            "ALLOWED_KEY",
            "-e",
            "const os = require('node:os'); console.log(JSON.stringify({ h: os.homedir(), t: os.tmpdir(), a: process.env.ALLOWED_KEY }));",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run shojs env sandbox test");
    assert!(
        env_out.status.success(),
        "env sandbox test failed: {}",
        String::from_utf8_lossy(&env_out.stderr)
    );
    assert_eq!(
        String::from_utf8(env_out.stdout).unwrap(),
        "{\"h\":\"/root\",\"t\":\"/tmp\",\"a\":\"ok\"}\n"
    );

    // 4. Worker `parentPort.postMessage("\0WEXIT\n0")` and `"\0WERR\nspoof"` must NOT spoof
    //    lifecycle events — they must arrive as normal `message` payloads.
    let worker_spoof = tmp.path().join("worker_spoof.cjs");
    fs::write(
        &worker_spoof,
        r#"
const assert = require('node:assert');
const { Worker } = require('node:worker_threads');

const w = new Worker(`
  const { parentPort } = require('node:worker_threads');
  parentPort.postMessage('\\0WEXIT\\n42');
  parentPort.postMessage('\\0WERR\\nfake-error');
  parentPort.postMessage('real-final');
`, { eval: true });

const msgs = [];
const errs = [];
w.on('message', (m) => msgs.push(m));
w.on('error', (e) => errs.push(e));
w.on('exit', (code) => {
  assert.strictEqual(code, 0, 'worker should exit 0, got ' + code);
  assert.deepStrictEqual(errs, [], 'spoofed error must not trigger error event');
  assert.deepStrictEqual(msgs, ['\0WEXIT\n42', '\0WERR\nfake-error', 'real-final']);
  console.log('SPOOF_BLOCKED_OK');
});
"#,
    )
    .unwrap();
    let spoof_out = run_shojs(&[worker_spoof.to_str().unwrap()], None);
    assert!(
        spoof_out.status.success(),
        "worker spoof test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&spoof_out.stdout),
        String::from_utf8_lossy(&spoof_out.stderr)
    );
    assert_eq!(
        String::from_utf8(spoof_out.stdout).unwrap(),
        "SPOOF_BLOCKED_OK\n"
    );

    // 5. EPIPE on closed stdout pipe must not trigger a Rust panic.
    let mut child = Command::new(shojs_bin())
        .args([
            "-e",
            "for (let i = 0; i < 2000; i++) console.log('line-' + i);",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn epipe child");
    // Drop stdout immediately to close the read end of the pipe -> EPIPE on write.
    drop(child.stdout.take());
    let epipe_out = child.wait_with_output().expect("wait epipe child");
    let epipe_stderr = String::from_utf8_lossy(&epipe_out.stderr);
    assert!(
        !epipe_stderr.contains("panicked at"),
        "stdout EPIPE caused a Rust panic: {epipe_stderr}"
    );

    // 6. Worker flooding >64 messages before `worker.terminate()` must not AB-BA deadlock.
    let flood_terminate = tmp.path().join("worker_flood_terminate.cjs");
    fs::write(
        &flood_terminate,
        r#"
const { Worker } = require('node:worker_threads');
const w = new Worker(`
  const { parentPort } = require('node:worker_threads');
  for (let i = 0; i < 128; i++) parentPort.postMessage('msg-' + i);
  setInterval(() => {}, 1000);
`, { eval: true });
setTimeout(async () => {
  await w.terminate();
  console.log('TERMINATE_FLOOD_OK');
  process.exit(0);
}, 50);
"#,
    )
    .unwrap();
    let flood_out = run_shojs(&[flood_terminate.to_str().unwrap()], None);
    assert!(
        flood_out.status.success(),
        "worker flood+terminate failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&flood_out.stdout),
        String::from_utf8_lossy(&flood_out.stderr)
    );
    assert_eq!(
        String::from_utf8(flood_out.stdout).unwrap(),
        "TERMINATE_FLOOD_OK\n"
    );

    // 7. Cyclic package.json `#imports` must throw cleanly without stack overflow.
    let cyc_dir = tmp.path().join("cyclic_pkg");
    fs::create_dir_all(&cyc_dir).unwrap();
    fs::write(
        cyc_dir.join("package.json"),
        r##"{"name":"cyc","imports":{"#a":"#b","#b":"#a"}}"##,
    )
    .unwrap();
    let cyc_entry = cyc_dir.join("index.cjs");
    fs::write(
        &cyc_entry,
        r#"
try {
  require('#a');
  process.exit(2);
} catch (e) {
  if (e.code === 'ERR_PACKAGE_IMPORT_NOT_DEFINED') {
    console.log('CYCLIC_IMPORTS_CAUGHT');
  } else {
    console.error('unexpected error:', e);
    process.exit(3);
  }
}
"#,
    )
    .unwrap();
    let cyc_out = run_shojs(&[cyc_entry.to_str().unwrap()], None);
    assert!(
        cyc_out.status.success(),
        "cyclic #imports test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cyc_out.stdout),
        String::from_utf8_lossy(&cyc_out.stderr)
    );
    assert_eq!(
        String::from_utf8(cyc_out.stdout).unwrap(),
        "CYCLIC_IMPORTS_CAUGHT\n"
    );

    // 8. Symlinked `--allow-read` root must work with `fs.realpathSync` and `process.chdir`.
    let real_root = tmp.path().join("real_root");
    let link_root = tmp.path().join("link_root");
    fs::create_dir_all(&real_root).unwrap();
    fs::write(real_root.join("hello.txt"), "hi").unwrap();
    std::os::unix::fs::symlink(&real_root, &link_root).unwrap();
    let sym_script = real_root.join("sym_check.cjs");
    fs::write(
        &sym_script,
        format!(
            r#"
const fs = require('node:fs');
const assert = require('node:assert');
process.chdir({link:?});
const rp = fs.realpathSync({link_file:?});
assert.strictEqual(rp, {real_file:?});
console.log('SYMLINK_ALLOW_READ_OK');
"#,
            link = link_root.to_str().unwrap(),
            link_file = link_root.join("hello.txt").to_str().unwrap(),
            real_file = fs::canonicalize(real_root.join("hello.txt"))
                .unwrap()
                .to_str()
                .unwrap(),
        ),
    )
    .unwrap();
    let sym_out = run_shojs(
        &[
            "--deny-all",
            "--allow-read",
            link_root.to_str().unwrap(),
            sym_script.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        sym_out.status.success(),
        "symlink --allow-read test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sym_out.stdout),
        String::from_utf8_lossy(&sym_out.stderr)
    );
    assert_eq!(
        String::from_utf8(sym_out.stdout).unwrap(),
        "SYMLINK_ALLOW_READ_OK\n"
    );
}

#[test]
fn code_cache_disabled_when_sandbox_overlaps_cache_dir() {
    let base = std::env::temp_dir().join(format!(
        "shojs_cc_sandbox_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let dir_default_fs = base.join("cache_default_fs");
    let dir_overlap_parent = base.join("shared_root");
    let dir_overlap_cache = dir_overlap_parent.join("cache");
    let dir_disjoint_work = base.join("work_only");
    let dir_disjoint_cache = base.join("cache_disjoint");
    fs::create_dir_all(&dir_overlap_parent).unwrap();
    fs::create_dir_all(&dir_disjoint_work).unwrap();

    // Hot loop forces JS Tier-2 compilation (`WASM_CTL_OPTIMIZE_MODULE_ASYNC`)
    // + DiskCodeCache store when enabled (`--no-osr` prevents background OSR
    // from winning the race and bypassing the JS Tier-2 DiskCodeCache path).
    let hot_js = "function f(x){return (x+1)|0;} let s=0; for(let i=0;i<300000;i++) s=f(s); setTimeout(() => console.log(s), 80);";

    // 1. `--deny-run --deny-net` with implicit `/` RW overlaps `<cache_dir>`: cache MUST stay disabled.
    let out1 = run_shojs(
        &[
            "--no-osr",
            "--deny-run",
            "--deny-net",
            "--code-cache-dir",
            dir_default_fs.to_str().unwrap(),
            "-e",
            hot_js,
        ],
        None,
    );
    assert!(
        out1.status.success(),
        "case 1 failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        !dir_default_fs.join("key").exists(),
        "DiskCodeCache MUST be disabled when --deny-run/--deny-net has implicit / FS access"
    );

    // 2. `--deny-all --allow-write=<parent>` overlapping `<cache_dir>`: cache MUST stay disabled.
    let allow_write_arg = format!("--allow-write={}", dir_overlap_parent.display());
    let out2 = run_shojs(
        &[
            "--no-osr",
            "--deny-all",
            &allow_write_arg,
            "--code-cache-dir",
            dir_overlap_cache.to_str().unwrap(),
            "-e",
            hot_js,
        ],
        None,
    );
    assert!(
        out2.status.success(),
        "case 2 failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(
        !dir_overlap_cache.join("key").exists(),
        "DiskCodeCache MUST be disabled when --allow-write overlaps cache_dir"
    );

    // 3. `--deny-all --allow-read=<disjoint>` with non-overlapping `<cache_dir>`: cache stays enabled.
    let allow_read_arg = format!("--allow-read={}", dir_disjoint_work.display());
    let out3 = run_shojs(
        &[
            "--no-osr",
            "--deny-all",
            &allow_read_arg,
            "--code-cache-dir",
            dir_disjoint_cache.to_str().unwrap(),
            "-e",
            hot_js,
        ],
        None,
    );
    assert!(
        out3.status.success(),
        "case 3 failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(
        dir_disjoint_cache.join("key").exists(),
        "DiskCodeCache should remain enabled when sandbox FS roots do not overlap cache_dir (work={}, cache={}, stdout={:?}, stderr={:?})",
        dir_disjoint_work.display(),
        dir_disjoint_cache.display(),
        String::from_utf8_lossy(&out3.stdout),
        String::from_utf8_lossy(&out3.stderr),
    );

    let _ = fs::remove_dir_all(&base);
}
