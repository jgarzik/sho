//! Security, sandbox, parity, and audit regression tests for `shojs`.

mod common;

use std::fs;
use std::process::{Command, Stdio};

use common::{TempDir, run_shojs, shojs_bin};

#[test]
fn fresh_eyes_security_and_parity_regressions() {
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
fn external_review_24_findings_regressions() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("ext-review-24");

    // #1: TLS/HTTPS writes > 64 KiB (128 KiB request + 128 KiB response).
    let tls_big_script = tmp.path().join("tls_big.cjs");
    fs::write(
        &tls_big_script,
        r#"
const assert = require('node:assert/strict');
const https = require('node:https');
const TEST_CA = `-----BEGIN CERTIFICATE-----
MIIBjTCCATOgAwIBAgIUMF7CsE9ZbWeWQlXaekMpwMlDrjAwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJU2hvVGVzdENBMFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEV0onoVwTr1T7wt3qD1v+phBE7KEWVFMs2sQPfBWptKaV1WwaEWWRnJte
sTZHsmL8JMRYKAs+fFpxqSriwUpLEqNjMGEwHQYDVR0OBBYEFHWWOv097MLYNcvs
iu5zfk0aNSnjMB8GA1UdIwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMA8GA1Ud
EwEB/wQFMAMBAf8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIGx3
S/W8F/H5T4PR6aJ3jn2qva8dxa1dfs0psQb88JCKAiEAulJEn/z6XAcBpC/yJ47y
XCyH+77dqdO847SwamOOvAE=
-----END CERTIFICATE-----`;
const TEST_CERT = `-----BEGIN CERTIFICATE-----
MIIBvDCCAWOgAwIBAgIUGRVsNCfoE2+SUUsqPHQrI8+j1kgwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEiEotJ0DBLuGh8nl8Y+nFfKgLFaRfM1onnL/mTvwGm6B4HKLsAXkqYzus
gkj5KY0+3It2DJpXo55wResIzDlzlKOBkjCBjzAMBgNVHRMBAf8EAjAAMA4GA1Ud
DwEB/wQEAwIHgDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREEEzARgglsb2Nh
bGhvc3SHBH8AAAEwHQYDVR0OBBYEFEqgLX2pNDCTga1dK0TA8F3uzCpqMB8GA1Ud
IwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMAoGCCqGSM49BAMCA0cAMEQCID2L
Q1Ur/Kbyh+fsiM4kHvwe+spqSARlclMtItZrO+RFAiBHk0+XaSt/L428OYDPIE4C
qREolDAzWDO3ADk+YNLNaA==
-----END CERTIFICATE-----`;
const TEST_KEY = `-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgNOIpTCrjAubTZQYT
AENxkNaPhGvbk5dIkZqU5y0IjcGhRANCAASISi0nQMEu4aHyeXxj6cV8qAsVpF8z
Wiecv+ZO/AaboHgcouwBeSpjO6yCSPkpjT7ci3YMmlejnnBF6wjMOXOU
-----END PRIVATE KEY-----`;
(async () => {
  const payload = 'A'.repeat(131072);
  const srv = https.createServer({ cert: TEST_CERT, key: TEST_KEY }, (req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const got = Buffer.concat(chunks);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(got);
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const resp = await fetch(`https://localhost:${port}/big`, {
    method: 'POST',
    body: payload,
    ca: TEST_CA,
  });
  assert.strictEqual(resp.status, 200);
  const echoed = await resp.text();
  assert.strictEqual(echoed.length, 131072);
  assert.strictEqual(echoed, payload);
  await new Promise((r) => srv.close(r));
  console.log('TLS_BIG_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    let out = run_shojs(&[tls_big_script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "TLS >64 KiB failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "TLS_BIG_OK\n");

    // #3: Uncatchable `process.exit()` across try/catch, finally, and Promise.catch.
    let exit_out = run_shojs(
        &[
            "-e",
            r#"
try {
  try {
    process.exit(0);
    console.log('AFTER_EXIT');
  } catch (e) {
    console.log('CAUGHT', e);
    process.exit(1);
  } finally {
    console.log('FINALLY');
  }
} catch (_) {
  console.log('OUTER_CATCH');
}
console.log('AFTER_TRY');
"#,
        ],
        None,
    );
    assert!(
        exit_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&exit_out.stderr)
    );
    assert_eq!(String::from_utf8(exit_out.stdout).unwrap(), "");

    // #4: Exception thrown by `process.nextTick` inside a Promise microtask exits non-zero.
    let tick_throw = run_shojs(
        &[
            "-e",
            "Promise.resolve().then(() => process.nextTick(() => { throw new Error('tick-boom'); }));",
        ],
        None,
    );
    assert!(
        !tick_throw.status.success(),
        "expected non-zero exit for nextTick throw"
    );
    assert!(
        String::from_utf8_lossy(&tick_throw.stderr).contains("tick-boom"),
        "stderr: {}",
        String::from_utf8_lossy(&tick_throw.stderr)
    );

    // #5: Unhandled promise rejection exits non-zero; listener intercepts cleanly.
    let rej_out = run_shojs(
        &[
            "-e",
            "async function boom() { throw new Error('rej-boom'); } boom();",
        ],
        None,
    );
    assert!(
        !rej_out.status.success(),
        "expected non-zero exit for unhandled rejection"
    );
    assert!(
        String::from_utf8_lossy(&rej_out.stderr).contains("rej-boom"),
        "stderr: {}",
        String::from_utf8_lossy(&rej_out.stderr)
    );
    let rej_handled = run_shojs(
        &[
            "-e",
            "process.on('unhandledRejection', (r) => console.log('HANDLED:' + r.message)); Promise.reject(new Error('soft'));",
        ],
        None,
    );
    assert!(
        rej_handled.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&rej_handled.stderr)
    );
    assert_eq!(
        String::from_utf8(rej_handled.stdout).unwrap(),
        "HANDLED:soft\n"
    );

    // #7: `-r ./preload.cjs sub/entry.cjs` resolves relative to cwd, not entry's directory.
    let preload_dir = tmp.path().join("preload_proj");
    let sub_dir = preload_dir.join("sub");
    fs::create_dir_all(&sub_dir).unwrap();
    fs::write(
        preload_dir.join("preload.cjs"),
        "globalThis.__PRELOADED = 'FROM_CWD';\n",
    )
    .unwrap();
    fs::write(
        sub_dir.join("entry.cjs"),
        "console.log(globalThis.__PRELOADED);\n",
    )
    .unwrap();
    let pre_out = Command::new(shojs_bin())
        .current_dir(&preload_dir)
        .args(["-r", "./preload.cjs", "sub/entry.cjs"])
        .output()
        .expect("spawn shojs -r");
    assert!(
        pre_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pre_out.stderr)
    );
    assert_eq!(String::from_utf8(pre_out.stdout).unwrap(), "FROM_CWD\n");

    // #8: `package.json` with nested `"repository": {"type": "git"}` before top-level `"type": "module"`.
    let esm_dir = tmp.path().join("nested_type_esm");
    fs::create_dir_all(&esm_dir).unwrap();
    fs::write(
        esm_dir.join("package.json"),
        r#"{ "name": "t", "repository": { "type": "git", "url": "x" }, "type": "module" }"#,
    )
    .unwrap();
    fs::write(esm_dir.join("dep.js"), "export const val = 42;\n").unwrap();
    fs::write(
        esm_dir.join("index.js"),
        "import { val } from './dep.js'; console.log('ESM:' + val);\n",
    )
    .unwrap();
    let esm_out = run_shojs(&[esm_dir.join("index.js").to_str().unwrap()], None);
    assert!(
        esm_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&esm_out.stderr)
    );
    assert_eq!(String::from_utf8(esm_out.stdout).unwrap(), "ESM:42\n");

    // #9: `--deny-all --allow-net=10.0.0.5:443` grants connect to 10.0.0.5:443 ONLY (no DNS, no listen).
    let net_scope = run_shojs(
        &[
            "--deny-all",
            "--allow-net=10.0.0.5:443",
            "-e",
            r#"
const dns = require('node:dns/promises');
const net = require('node:net');
(async () => {
  let dnsCode = 'OK';
  try { await dns.lookup('localhost'); } catch (e) { dnsCode = e.code; }
  const listenCode = await new Promise((res) => {
    const s = net.createServer();
    s.on('error', (e) => res(e.code));
    s.listen(443, '127.0.0.1', () => { s.close(); res('OK'); });
  });
  console.log(dnsCode, listenCode);
})();
"#,
        ],
        None,
    );
    assert!(
        net_scope.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&net_scope.stderr)
    );
    assert_eq!(
        String::from_utf8(net_scope.stdout).unwrap(),
        "EACCES EACCES\n"
    );

    // #15: `process.stdin` async `'data'`/`'end'` and `for await`.
    let stdin_ev = run_shojs(
        &[
            "-e",
            "const chunks = []; process.stdin.on('data', (c) => chunks.push(c)); process.stdin.on('end', () => console.log('EV:' + Buffer.concat(chunks).toString().trim()));",
        ],
        Some(b"hello-from-pipe\n"),
    );
    assert!(
        stdin_ev.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&stdin_ev.stderr)
    );
    assert_eq!(
        String::from_utf8(stdin_ev.stdout).unwrap(),
        "EV:hello-from-pipe\n"
    );
    let stdin_iter = run_shojs(
        &[
            "-e",
            "(async () => { const chunks = []; for await (const c of process.stdin) chunks.push(c); console.log('ITER:' + Buffer.concat(chunks).toString().trim()); })();",
        ],
        Some(b"async-iter-stdin\n"),
    );
    assert!(
        stdin_iter.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&stdin_iter.stderr)
    );
    assert_eq!(
        String::from_utf8(stdin_iter.stdout).unwrap(),
        "ITER:async-iter-stdin\n"
    );

    // #17: Symlinked entry script resolves `__dirname` and relative `require` from real target.
    let sym_root = tmp.path().join("sym_pkg");
    let pkg_bin = sym_root.join("pkg").join("bin");
    let pkg_lib = sym_root.join("pkg").join("lib");
    let nm_bin = sym_root.join("node_modules").join(".bin");
    fs::create_dir_all(&pkg_bin).unwrap();
    fs::create_dir_all(&pkg_lib).unwrap();
    fs::create_dir_all(&nm_bin).unwrap();
    fs::write(pkg_lib.join("helper.js"), "module.exports = 'REAL_LIB';\n").unwrap();
    fs::write(
        pkg_bin.join("cli.js"),
        "console.log(require('../lib/helper'));\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(pkg_bin.join("cli.js"), nm_bin.join("tool")).unwrap();
    let sym_out = run_shojs(&[nm_bin.join("tool").to_str().unwrap()], None);
    assert!(
        sym_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&sym_out.stderr)
    );
    assert_eq!(String::from_utf8(sym_out.stdout).unwrap(), "REAL_LIB\n");

    // #22: `import.meta.url` percent-encodes `#` and `%` in path.
    let hash_dir = tmp.path().join("C#100%");
    fs::create_dir_all(&hash_dir).unwrap();
    let hash_mod = hash_dir.join("app.mjs");
    fs::write(
        &hash_mod,
        "import { fileURLToPath } from 'node:url'; console.log(import.meta.url.includes('%23') && import.meta.url.includes('%25'), fileURLToPath(import.meta.url).endsWith('C#100%/app.mjs'));\n",
    )
    .unwrap();
    let meta_out = run_shojs(&[hash_mod.to_str().unwrap()], None);
    assert!(
        meta_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&meta_out.stderr)
    );
    assert_eq!(String::from_utf8(meta_out.stdout).unwrap(), "true true\n");

    // #24: `fs.accessSync` respects `--allow-read` capability rights for W_OK.
    let ro_dir = tmp.path().join("ro_cap");
    fs::create_dir_all(&ro_dir).unwrap();
    let ro_cap_file = ro_dir.join("data.txt");
    fs::write(&ro_cap_file, "abc").unwrap();
    let cap_access = run_shojs(
        &[
            "--deny-all",
            "--allow-read",
            ro_dir.to_str().unwrap(),
            "-e",
            &format!(
                "const fs = require('node:fs'); fs.accessSync({:?}, fs.constants.R_OK); try {{ fs.accessSync({:?}, fs.constants.W_OK); console.log('BAD'); }} catch (e) {{ console.log(e.code); }}",
                ro_cap_file.to_str().unwrap(),
                ro_cap_file.to_str().unwrap(),
            ),
        ],
        None,
    );
    assert!(
        cap_access.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cap_access.stderr)
    );
    assert_eq!(String::from_utf8(cap_access.stdout).unwrap(), "EACCES\n");

    // Read-only file (0o444) and non-executable file (0o644) for #24.
    let ro_file = tmp.path().join("readonly_mode.txt");
    fs::write(&ro_file, "ro").unwrap();
    fs::set_permissions(&ro_file, fs::Permissions::from_mode(0o444)).unwrap();

    // ESM worker file for extra candidate (worker cwd + ESM).
    let worker_sub = tmp.path().join("wsub");
    fs::create_dir_all(&worker_sub).unwrap();
    fs::write(
        worker_sub.join("esm_worker.mjs"),
        r#"
import { parentPort, workerData } from 'node:worker_threads';
parentPort.postMessage({
  gotMap: workerData.m instanceof Map ? workerData.m.get('k') : null,
  gotBig: workerData.bi,
  gotBuf: Buffer.isBuffer(workerData.b) ? workerData.b.toString() : null,
  cwdEnd: process.cwd().endsWith('wsub'),
});
parentPort.close();
"#,
    )
    .unwrap();

    // Combined in-process suite for #6, #10, #11, #12, #13, #14, #16, #17, #18, #19, #20, #21, #23, #24.
    let mega_script = tmp.path().join("mega_review.cjs");
    fs::write(
        &mega_script,
        format!(
            r#"
const assert = require('node:assert/strict');
const cp = require('node:child_process');
const dns = require('node:dns');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {{ Readable, Writable }} = require('node:stream');
const streamP = require('node:stream/promises');
const util = require('node:util');
const {{ Worker }} = require('node:worker_threads');
const zlib = require('node:zlib');

const WORK = {work:?};
const RO_FILE = {ro_file:?};
const SYM_TARGET = {sym_target:?};
const SYM_LINK = {sym_link:?};
const WORKER_SUB = {worker_sub:?};

async function main() {{
  // #6: `spawnSync` with >100 KiB stdin AND >100 KiB stderr never deadlocks.
  const bigIn = 'Z'.repeat(120 * 1024);
  const catRes = cp.spawnSync('/bin/cat', [], {{ input: bigIn, encoding: 'utf8' }});
  assert.strictEqual(catRes.status, 0);
  assert.strictEqual(catRes.stdout.length, 120 * 1024);
  const errRes = cp.spawnSync('/bin/sh', ['-c', 'head -c 100000 /dev/zero | tr -c a E >&2; echo OUT_OK'], {{ encoding: 'utf8' }});
  assert.strictEqual(errRes.status, 0);
  assert.strictEqual(errRes.stdout.trim(), 'OUT_OK');
  assert.strictEqual(errRes.stderr.length, 100000);

  // #10: `child.kill('SIGUSR1')` + `decodeWaitStatus` signal name + `ERR_UNKNOWN_SIGNAL`.
  const sigRes = await new Promise((resolve, reject) => {{
    const child = cp.spawn('/bin/sleep', ['10']);
    assert.throws(() => child.kill('SIGBOGUS'), {{ code: 'ERR_UNKNOWN_SIGNAL' }});
    child.on('exit', (code, signal) => resolve({{ code, signal }}));
    child.on('error', reject);
    setTimeout(() => child.kill('SIGUSR1'), 30);
  }});
  assert.strictEqual(sigRes.code, null);
  assert.strictEqual(sigRes.signal, 'SIGUSR1');

  // #11 + #12 + #13: Worker >64 queued messages, >100 KiB message, structured clone, and ESM+chdir.
  const wRes = await new Promise((resolve, reject) => {{
    const w = new Worker(`
      const {{ parentPort }} = require('node:worker_threads');
      let count = 0;
      parentPort.on('message', (msg) => {{
        if (msg && msg.type === 'batch') {{
          count++;
          if (count === 80) parentPort.postMessage({{ type: 'batch_done', count }});
        }} else if (msg && msg.type === 'big') {{
          parentPort.postMessage({{
            type: 'big_reply',
            len: msg.data.length,
            m: msg.m,
            s: msg.s,
            d: msg.d,
            bi: msg.bi,
            u: msg.u,
            buf: msg.buf,
            ta: msg.ta,
            cyc: msg.cyc,
          }});
          parentPort.close();
        }}
      }});
    `, {{ eval: true }});
    const out = {{}};
    w.on('message', (m) => {{
      if (m.type === 'batch_done') {{
        out.count = m.count;
        const cyc = {{ name: 'root' }};
        cyc.self = cyc;
        w.postMessage({{
          type: 'big',
          data: 'Q'.repeat(120 * 1024),
          m: new Map([['a', 1], ['b', 2]]),
          s: new Set([10, 20]),
          d: new Date(1700000000000),
          bi: 12345678901234567890n,
          u: undefined,
          buf: Buffer.from('hello-buf'),
          ta: new Uint16Array([500, 1000]),
          cyc,
        }});
      }} else if (m.type === 'big_reply') {{
        out.reply = m;
        resolve(out);
      }}
    }});
    w.on('error', reject);
    for (let i = 0; i < 80; i++) w.postMessage({{ type: 'batch', i }});
  }});
  assert.strictEqual(wRes.count, 80);
  assert.strictEqual(wRes.reply.len, 120 * 1024);
  assert.ok(wRes.reply.m instanceof Map);
  assert.strictEqual(wRes.reply.m.get('b'), 2);
  assert.ok(wRes.reply.s instanceof Set && wRes.reply.s.has(20));
  assert.ok(wRes.reply.d instanceof Date && wRes.reply.d.getTime() === 1700000000000);
  assert.strictEqual(wRes.reply.bi, 12345678901234567890n);
  assert.strictEqual('u' in wRes.reply && wRes.reply.u === undefined, true);
  assert.ok(Buffer.isBuffer(wRes.reply.buf) && wRes.reply.buf.toString() === 'hello-buf');
  assert.ok(wRes.reply.ta instanceof Uint16Array && wRes.reply.ta[1] === 1000);
  assert.strictEqual(wRes.reply.cyc.self, wRes.reply.cyc);

  // ESM worker + chdir + structured-clone workerData.
  const prevCwd = process.cwd();
  process.chdir(WORKER_SUB);
  const esmW = await new Promise((resolve, reject) => {{
    const w = new Worker('./esm_worker.mjs', {{
      workerData: {{ m: new Map([['k', 'v']]), bi: 99n, b: Buffer.from('wd') }},
    }});
    w.on('message', resolve);
    w.on('error', reject);
  }});
  process.chdir(prevCwd);
  assert.deepStrictEqual(esmW, {{ gotMap: 'v', gotBig: 99n, gotBuf: 'wd', cwdEnd: true }});

  // #14: `util.promisify` first-value + custom variants (`setTimeout`, `setImmediate`, `exec`, `dns.lookup`).
  const sleep = util.promisify(setTimeout);
  assert.strictEqual(await sleep(5, 'slept'), 'slept');
  const imm = util.promisify(setImmediate);
  assert.strictEqual(await imm('imm-ok'), 'imm-ok');
  const execP = util.promisify(cp.exec);
  const {{ stdout: exOut }} = await execP('echo prom-exec');
  assert.strictEqual(exOut.trim(), 'prom-exec');
  const lookupP = util.promisify(dns.lookup);
  const lk = await lookupP('localhost');
  assert.ok(lk && (lk.address === '127.0.0.1' || lk.address === '::1') && (lk.family === 4 || lk.family === 6));
  const multiCb = util.promisify((cb) => cb(null, 'first', 'second'));
  assert.strictEqual(await multiCb(), 'first');

  // #16: `TextDecoder` streaming across split multi-byte UTF-8 emoji.
  const emojiBytes = new TextEncoder().encode('hi \u{{1F680}} end');
  const td = new TextDecoder('utf-8', {{ fatal: true }});
  const p1 = td.decode(emojiBytes.subarray(0, 5), {{ stream: true }});
  const p2 = td.decode(emojiBytes.subarray(5), {{ stream: false }});
  assert.strictEqual(p1 + p2, 'hi \u{{1F680}} end');

  // #17: `fs.realpathSync` resolves symlinks.
  assert.strictEqual(fs.realpathSync(SYM_LINK), fs.realpathSync(SYM_TARGET));

  // #18: Streaming chunked `zlib.createGzip()` / `zlib.createGunzip()`.
  const zChunks = [];
  for (let i = 0; i < 8; i++) zChunks.push(Buffer.from(('chunk-' + i + '-').repeat(4096)));
  const zExpected = Buffer.concat(zChunks);
  const zOut = [];
  await streamP.pipeline(
    Readable.from(zChunks),
    zlib.createGzip(),
    zlib.createGunzip(),
    new Writable({{ write(c, _e, cb) {{ zOut.push(c); cb(); }} }}),
  );
  assert.ok(Buffer.concat(zOut).equals(zExpected));

  // #19: `fs.createWriteStream` eager `'open'`/`'ready'` and empty `.end()` creates file.
  const emptyWsPath = path.join(WORK, 'empty_ws.txt');
  let sawOpen = false, sawReady = false;
  await new Promise((resolve, reject) => {{
    const ws = fs.createWriteStream(emptyWsPath);
    ws.on('open', () => {{ sawOpen = true; }});
    ws.on('ready', () => {{ sawReady = true; }});
    ws.on('finish', resolve);
    ws.on('error', reject);
    ws.end();
  }});
  assert.strictEqual(sawOpen, true);
  assert.strictEqual(sawReady, true);
  assert.strictEqual(fs.existsSync(emptyWsPath), true);

  // #20: `dns.promises.resolve` rejects unsupported rrtype with `ENOTIMP`.
  await assert.rejects(() => dns.promises.resolve('localhost', 'MX'), {{ code: 'ENOTIMP' }});

  // #21: IPv6 bracket stripping in `fetch` / `http.request` (`Host` header preserves brackets).
  const srv6 = http.createServer((req, res) => {{
    res.writeHead(200);
    res.end(req.headers.host);
  }});
  await new Promise((r) => srv6.listen(0, '::1', r));
  const p6 = srv6.address().port;
  const v6Resp = await fetch(`http://[::1]:${{p6}}/`);
  assert.strictEqual(v6Resp.status, 200);
  assert.strictEqual(await v6Resp.text(), `[::1]:${{p6}}`);
  await new Promise((r) => srv6.close(r));

  // #23: WHATWG `URL` percent-encodes pathname and query spaces.
  const u = new URL('http://example.com/a b/c?q=x y');
  assert.strictEqual(u.pathname, '/a%20b/c');
  assert.strictEqual(u.search, '?q=x%20y');
  assert.strictEqual(u.href, 'http://example.com/a%20b/c?q=x%20y');

  // #24: `fs.accessSync` checks `X_OK` (and `W_OK` for non-root).
  fs.accessSync(RO_FILE, fs.constants.R_OK);
  assert.throws(() => fs.accessSync(RO_FILE, fs.constants.X_OK), {{ code: 'EACCES' }});
  if (process.getuid && process.getuid() !== 0) {{
    assert.throws(() => fs.accessSync(RO_FILE, fs.constants.W_OK), {{ code: 'EACCES' }});
  }}

  console.log('ALL_24_OK');
}}

main().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
            work = tmp.path().to_str().unwrap(),
            ro_file = ro_file.to_str().unwrap(),
            sym_target = pkg_bin.join("cli.js").to_str().unwrap(),
            sym_link = nm_bin.join("tool").to_str().unwrap(),
            worker_sub = worker_sub.to_str().unwrap(),
        ),
    )
    .unwrap();
    let mega_out = run_shojs(&[mega_script.to_str().unwrap()], None);
    assert!(
        mega_out.status.success(),
        "mega review test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&mega_out.stdout),
        String::from_utf8_lossy(&mega_out.stderr)
    );
    assert_eq!(String::from_utf8(mega_out.stdout).unwrap(), "ALL_24_OK\n");

    // Fresh-eyes review regressions:
    // - `fs.accessSync` honors owner-only 0o600 permissions via `internal.getOsInfo()`.
    // - `process.nextTick` throw fires `uncaughtException`.
    // - Multiple queued unhandled rejections stay GC-rooted across GC churn.
    // - Overridden lazy Web global is not clobbered when a sibling global loads.
    // - Structured clone preserves `Invalid Date` and `__proto__` as own property.
    let owner_only = tmp.path().join("owner_only.txt");
    fs::write(&owner_only, b"secret").unwrap();
    fs::set_permissions(&owner_only, fs::Permissions::from_mode(0o600)).unwrap();
    let fe_script = tmp.path().join("fresh_eyes_extra.js");
    fs::write(
        &fe_script,
        format!(
            r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ Worker }} = require('node:worker_threads');

// 1. Lazy Web global override is preserved when sibling global in same bundle loads.
const mockFetch = () => 'MOCK';
globalThis.fetch = mockFetch;
const h = new Headers({{ 'x-test': '1' }});
assert.strictEqual(h.get('x-test'), '1');
assert.strictEqual(globalThis.fetch, mockFetch);

// 2. Owner-only 0o600 file passes R_OK | W_OK in `fs.accessSync`.
fs.accessSync({owner_only:?}, fs.constants.R_OK | fs.constants.W_OK);

// 3. Direct `process.nextTick` throw invokes `uncaughtException`.
let caughtNt = null;
process.on('uncaughtException', (err) => {{ caughtNt = err.message; }});
process.nextTick(() => {{ throw new Error('nt-boom'); }});

// 4. Multiple unhandled rejections stay GC-rooted while listener allocates heavily.
const rejectedReasons = [];
process.on('unhandledRejection', (reason) => {{
  rejectedReasons.push(String(reason));
  const churn = [];
  for (let i = 0; i < 4000; i++) churn.push({{ i, s: 'gc-pressure-' + i }});
}});
Promise.reject('ur-1');
Promise.reject('ur-2');
Promise.reject('ur-3');

// 5. Structured clone preserves Invalid Date and `__proto__` own property.
const w = new Worker(`
  const {{ parentPort }} = require('node:worker_threads');
  parentPort.on('message', (msg) => {{
    parentPort.postMessage({{
      badDateNaN: msg.d instanceof Date && Number.isNaN(msg.d.getTime()),
      hasOwnProto: Object.prototype.hasOwnProperty.call(msg.o, '__proto__'),
      ownProtoVal: msg.o['__proto__'] && msg.o['__proto__'].polluted,
      protoUntouched: Object.getPrototypeOf(msg.o) === Object.prototype,
    }});
    parentPort.close();
  }});
`, {{ eval: true }});
const payload = {{ d: new Date(NaN), o: Object.defineProperty({{}}, '__proto__', {{ value: {{ polluted: 42 }}, enumerable: true, writable: true, configurable: true }}) }};
w.postMessage(payload);
w.on('message', (res) => {{
  assert.strictEqual(res.badDateNaN, true);
  assert.strictEqual(res.hasOwnProto, true);
  assert.strictEqual(res.ownProtoVal, 42);
  assert.strictEqual(res.protoUntouched, true);
  assert.strictEqual(caughtNt, 'nt-boom');
  assert.deepStrictEqual(rejectedReasons, ['ur-1', 'ur-2', 'ur-3']);
  console.log('FRESH_EYES_EXTRA_OK');
}});
"#,
            owner_only = owner_only.to_str().unwrap(),
        ),
    )
    .unwrap();
    let fe_out = run_shojs(&[fe_script.to_str().unwrap()], None);
    assert!(
        fe_out.status.success(),
        "fresh_eyes_extra failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&fe_out.stdout),
        String::from_utf8_lossy(&fe_out.stderr)
    );
    assert_eq!(
        String::from_utf8(fe_out.stdout).unwrap(),
        "FRESH_EYES_EXTRA_OK\n"
    );
}

#[test]
fn external_review_16_findings_regressions() {
    let tmp = TempDir::new("shojs_ext_rev16");

    // #3: Missing `-r` preload must fail (non-zero) and MUST NOT run entry script.
    let app_js = tmp.path().join("app.js");
    fs::write(&app_js, "console.log('SHOULD_NOT_RUN');\n").unwrap();
    let bad_preload = run_shojs(
        &[
            "-r",
            tmp.path().join("missing_preload.js").to_str().unwrap(),
            app_js.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        !bad_preload.status.success(),
        "expected missing preload to fail"
    );
    assert!(
        !String::from_utf8_lossy(&bad_preload.stdout).contains("SHOULD_NOT_RUN"),
        "entry script must not execute when preload fails"
    );

    // #4: Relative ESM imports work under `--deny-all` while `fs.readFileSync` stays denied.
    let esm_dir = tmp.path().join("esm_sandbox");
    fs::create_dir_all(&esm_dir).unwrap();
    fs::write(esm_dir.join("lib.mjs"), "export const answer = 42;\n").unwrap();
    let esm_entry = esm_dir.join("app.mjs");
    fs::write(
        &esm_entry,
        r#"
import { answer } from './lib.mjs';
import fs from 'node:fs';
let denied = false;
try { fs.readFileSync('/etc/hostname'); } catch (e) { denied = (e.code === 'EPERM' || e.code === 'EACCES'); }
console.log(answer, denied);
"#,
    )
    .unwrap();
    let esm_denied = run_shojs(&["--deny-all", esm_entry.to_str().unwrap()], None);
    assert!(
        esm_denied.status.success(),
        "sandboxed ESM relative import failed:\nstderr: {}",
        String::from_utf8_lossy(&esm_denied.stderr)
    );
    assert_eq!(String::from_utf8(esm_denied.stdout).unwrap(), "42 true\n");

    // #6: Bare `--allow-net` before an entry file does NOT swallow the entry script.
    let bare_net_script = tmp.path().join("bare_net.js");
    fs::write(
        &bare_net_script,
        r#"
const net = require('node:net');
const s = net.createServer();
s.listen(0, '127.0.0.1', () => {
  console.log('BARE_NET_OK', s.address().port > 0);
  s.close();
});
"#,
    )
    .unwrap();
    let bare_net = run_shojs(
        &[
            "--deny-all",
            "--allow-net",
            bare_net_script.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        bare_net.status.success(),
        "bare --allow-net failed:\nstderr: {}",
        String::from_utf8_lossy(&bare_net.stderr)
    );
    assert_eq!(
        String::from_utf8(bare_net.stdout).unwrap(),
        "BARE_NET_OK true\n"
    );

    // #10: `require('.')` resolves sibling `index.js`, and #13: wildcard `exports`
    // prefers the most specific prefix (`./features/*` over `./*`), plus #14:
    // non-ASCII UTF-8 text in `package.json`.
    let dot_dir = tmp.path().join("dot_pkg");
    let feat_pkg = dot_dir.join("node_modules/specpkg");
    fs::create_dir_all(feat_pkg.join("dist/features")).unwrap();
    fs::create_dir_all(feat_pkg.join("feat")).unwrap();
    fs::write(
        feat_pkg.join("package.json"),
        r#"{"name":"specpkg","description":"résumé café naïve — π","exports":{"./*":"./dist/*.js","./features/*":"./feat/*.js"}}"#,
    )
    .unwrap();
    fs::write(
        feat_pkg.join("dist/features/x.js"),
        "module.exports = 'WRONG_GENERIC';\n",
    )
    .unwrap();
    fs::write(
        feat_pkg.join("feat/x.js"),
        "module.exports = 'SPECIFIC_FEAT';\n",
    )
    .unwrap();
    fs::write(dot_dir.join("index.js"), "module.exports = 'DOT_INDEX';\n").unwrap();

    // Non-ASCII ESM package.json check (#14 + #13 ESM).
    let esm_pkg_dir = tmp.path().join("esm_spec");
    let esm_dep = esm_pkg_dir.join("node_modules/espec");
    fs::create_dir_all(esm_dep.join("dist/features")).unwrap();
    fs::create_dir_all(esm_dep.join("feat")).unwrap();
    fs::write(
        esm_dep.join("package.json"),
        r#"{"name":"espec","type":"module","description":"café résumé — λ","exports":{"./*":"./dist/*.mjs","./features/*":"./feat/*.mjs"}}"#,
    )
    .unwrap();
    fs::write(
        esm_dep.join("dist/features/x.mjs"),
        "export default 'WRONG_ESM';\n",
    )
    .unwrap();
    fs::write(
        esm_dep.join("feat/x.mjs"),
        "export default 'SPECIFIC_ESM';\n",
    )
    .unwrap();
    let esm_spec_entry = esm_pkg_dir.join("entry.mjs");
    fs::write(
        &esm_spec_entry,
        "import x from 'espec/features/x'; console.log(x);\n",
    )
    .unwrap();
    let esm_spec_out = run_shojs(&[esm_spec_entry.to_str().unwrap()], None);
    assert!(
        esm_spec_out.status.success(),
        "ESM wildcard exports failed:\nstderr: {}",
        String::from_utf8_lossy(&esm_spec_out.stderr)
    );
    assert_eq!(
        String::from_utf8(esm_spec_out.stdout).unwrap(),
        "SPECIFIC_ESM\n"
    );

    // Combined JS regression script for #1, #2, #7, #8, #9, #10, #11, #12, #13 (CJS).
    let combined = dot_dir.join("run_all.js");
    fs::write(
        &combined,
        format!(
            r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const net = require('node:net');
const http = require('node:http');
const crypto = require('node:crypto');
const {{ execFileSync }} = require('node:child_process');

const WORK = {work:?};

// #10: `require('.')` resolves sibling `index.js`.
assert.strictEqual(require('.'), 'DOT_INDEX');

// #13 (CJS): wildcard `exports` prefers longest prefix `./features/*`.
assert.strictEqual(require('specpkg/features/x'), 'SPECIFIC_FEAT');

// #2: Real POSIX errnos preserved for sync fs ops.
const existingDir = WORK + '/existing_dir';
const existingFile = existingDir + '/f.txt';
fs.mkdirSync(existingDir);
fs.writeFileSync(existingFile, 'hi');
assert.throws(() => fs.mkdirSync(existingDir), {{ code: 'EEXIST' }});
assert.throws(() => fs.openSync(existingFile, 'wx'), {{ code: 'EEXIST' }});
assert.throws(() => fs.rmdirSync(existingDir), {{ code: 'ENOTEMPTY' }});
assert.throws(() => fs.readdirSync(existingFile), {{ code: 'ENOTDIR' }});
assert.throws(() => fs.readFileSync(existingDir), {{ code: 'EISDIR' }});

// #7: `crypto` Hash/Hmac/Cipher `update()` copies caller buffers.
const mutBuf = Buffer.from('aaaa');
const h = crypto.createHash('sha256').update(mutBuf);
mutBuf.fill(0x62);
const expectedA = crypto.createHash('sha256').update('aaaa').digest('hex');
assert.strictEqual(h.digest('hex'), expectedA);

const hmBuf = Buffer.from('payload1');
const hm = crypto.createHmac('sha256', 'secret').update(hmBuf);
hmBuf.fill(0x7a);
const expectedHm = crypto.createHmac('sha256', 'secret').update('payload1').digest('hex');
assert.strictEqual(hm.digest('hex'), expectedHm);

// #9: Runtime `process.env` mutations propagate to child processes.
process.env.SHO_EXT_REV_VAR = 'hello_env_16';
const envOut = execFileSync('/usr/bin/env', [], {{ encoding: 'utf8' }});
assert.ok(envOut.includes('SHO_EXT_REV_VAR=hello_env_16'), 'missing runtime env var in child');

// #12: Out-of-range TCP port rejects with RangeError / ERR_SOCKET_BAD_PORT.
async function testBadPort() {{
  const err = await new Promise((resolve) => {{
    const s = net.createServer();
    s.on('error', resolve);
    s.listen(70000, '127.0.0.1');
  }});
  assert.strictEqual(err.code, 'ERR_SOCKET_BAD_PORT');
}}

// #11: `socket.setTimeout` fires `'timeout'` on an idle connection.
async function testSocketTimeout() {{
  const idleSrv = net.createServer((sock) => {{
    // Intentionally hold connection open with no response.
    sock.on('error', () => {{}});
  }});
  await new Promise((r) => idleSrv.listen(0, '127.0.0.1', r));
  const timedOut = await new Promise((resolve) => {{
    const cli = net.connect(idleSrv.address().port, '127.0.0.1');
    cli.setTimeout(50, () => {{
      cli.destroy();
      resolve(true);
    }});
    cli.on('error', () => resolve(false));
  }});
  await new Promise((r) => idleSrv.close(r));
  assert.strictEqual(timedOut, true);
}}

// #1 + #8: `uncaughtException` receives throws from `setTimeout`, `setImmediate`,
// and HTTP server request handlers without clearing other pending timers.
async function testUncaught() {{
  const seen = [];
  const onErr = (e) => seen.push(e.message);
  process.on('uncaughtException', onErr);

  let intervalTicks = 0;
  const iv = setInterval(() => {{
    intervalTicks++;
    if (intervalTicks >= 2) clearInterval(iv);
  }}, 15);

  setTimeout(() => {{ throw new Error('timer-boom'); }}, 5);
  setImmediate(() => {{ throw new Error('imm-boom'); }});

  const boomSrv = http.createServer((_req, res) => {{
    res.end('ok');
    throw new Error('http-handler-boom');
  }});
  await new Promise((r) => boomSrv.listen(0, '127.0.0.1', r));
  const resp = await fetch(`http://127.0.0.1:${{boomSrv.address().port}}/`);
  assert.strictEqual(await resp.text(), 'ok');
  await new Promise((r) => boomSrv.close(r));

  await new Promise((r) => setTimeout(r, 80));
  process.removeListener('uncaughtException', onErr);
  assert.ok(seen.includes('timer-boom'), 'missing timer-boom: ' + JSON.stringify(seen));
  assert.ok(seen.includes('imm-boom'), 'missing imm-boom: ' + JSON.stringify(seen));
  assert.ok(seen.includes('http-handler-boom'), 'missing http-handler-boom: ' + JSON.stringify(seen));
  assert.ok(intervalTicks >= 2, 'setInterval must survive timer uncaughtException: ' + intervalTicks);
}}

(async () => {{
  await testBadPort();
  await testSocketTimeout();
  await testUncaught();
  console.log('ALL_16_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
            work = tmp.path().to_str().unwrap(),
        ),
    )
    .unwrap();
    let comb_out = run_shojs(&[combined.to_str().unwrap()], None);
    assert!(
        comb_out.status.success(),
        "combined 16-findings test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&comb_out.stdout),
        String::from_utf8_lossy(&comb_out.stderr)
    );
    assert_eq!(String::from_utf8(comb_out.stdout).unwrap(), "ALL_16_OK\n");
}

#[test]
fn phase8_audit_hardening_regressions() {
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
fn external_review_12_findings_regressions() {
    let tmp = TempDir::new("ext12");

    // 1. Finding #3: package whose `main` points to missing file falls back to `index.js`.
    let pkg_missing_main = tmp.path().join("node_modules/missing_main");
    fs::create_dir_all(&pkg_missing_main).unwrap();
    fs::write(
        pkg_missing_main.join("package.json"),
        r#"{"name":"missing_main","main":"dist/never_built.js"}"#,
    )
    .unwrap();
    fs::write(
        pkg_missing_main.join("index.js"),
        "module.exports = 'FALLBACK_INDEX_OK';\n",
    )
    .unwrap();

    // 2. Finding #4: relative `require('./lib')` ignores `exports` without `.` and uses `main`,
    //    while bare `require('encapsulated')` without `.` still fails with ERR_PACKAGE_PATH_NOT_EXPORTED.
    let rel_lib = tmp.path().join("lib");
    fs::create_dir_all(&rel_lib).unwrap();
    fs::write(
        rel_lib.join("package.json"),
        r#"{"exports":{"./feature":"./f.js"},"main":"main.js"}"#,
    )
    .unwrap();
    fs::write(rel_lib.join("main.js"), "module.exports = 'DIR_MAIN_OK';\n").unwrap();
    fs::write(rel_lib.join("f.js"), "module.exports = 'FEAT';\n").unwrap();

    let pkg_encap = tmp.path().join("node_modules/encapsulated");
    fs::create_dir_all(&pkg_encap).unwrap();
    fs::write(
        pkg_encap.join("package.json"),
        r#"{"name":"encapsulated","exports":{"./feature":"./f.js"},"main":"main.js"}"#,
    )
    .unwrap();
    fs::write(pkg_encap.join("main.js"), "module.exports = 'NOPE';\n").unwrap();
    fs::write(pkg_encap.join("f.js"), "module.exports = 'ENCAP_FEAT';\n").unwrap();

    let script = tmp.path().join("test_all.cjs");
    fs::write(
        &script,
        r#"
const assert = require('node:assert');
const https = require('node:https');

const TEST_CA = `-----BEGIN CERTIFICATE-----
MIIBjTCCATOgAwIBAgIUMF7CsE9ZbWeWQlXaekMpwMlDrjAwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJU2hvVGVzdENBMFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEV0onoVwTr1T7wt3qD1v+phBE7KEWVFMs2sQPfBWptKaV1WwaEWWRnJte
sTZHsmL8JMRYKAs+fFpxqSriwUpLEqNjMGEwHQYDVR0OBBYEFHWWOv097MLYNcvs
iu5zfk0aNSnjMB8GA1UdIwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMA8GA1Ud
EwEB/wQFMAMBAf8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIGx3
S/W8F/H5T4PR6aJ3jn2qva8dxa1dfs0psQb88JCKAiEAulJEn/z6XAcBpC/yJ47y
XCyH+77dqdO847SwamOOvAE=
-----END CERTIFICATE-----`;

const TEST_CERT = `-----BEGIN CERTIFICATE-----
MIIBvDCCAWOgAwIBAgIUGRVsNCfoE2+SUUsqPHQrI8+j1kgwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEiEotJ0DBLuGh8nl8Y+nFfKgLFaRfM1onnL/mTvwGm6B4HKLsAXkqYzus
gkj5KY0+3It2DJpXo55wResIzDlzlKOBkjCBjzAMBgNVHRMBAf8EAjAAMA4GA1Ud
DwEB/wQEAwIHgDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREEEzARgglsb2Nh
bGhvc3SHBH8AAAEwHQYDVR0OBBYEFEqgLX2pNDCTga1dK0TA8F3uzCpqMB8GA1Ud
IwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMAoGCCqGSM49BAMCA0cAMEQCID2L
Q1Ur/Kbyh+fsiM4kHvwe+spqSARlclMtItZrO+RFAiBHk0+XaSt/L428OYDPIE4C
qREolDAzWDO3ADk+YNLNaA==
-----END CERTIFICATE-----`;

const TEST_KEY = `-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgNOIpTCrjAubTZQYT
AENxkNaPhGvbk5dIkZqU5y0IjcGhRANCAASISi0nQMEu4aHyeXxj6cV8qAsVpF8z
Wiecv+ZO/AaboHgcouwBeSpjO6yCSPkpjT7ci3YMmlejnnBF6wjMOXOU
-----END PRIVATE KEY-----`;

// Finding #3: missing `main` falls back to `index.js`.
assert.strictEqual(require('missing_main'), 'FALLBACK_INDEX_OK');

// Finding #4: relative directory ignores `exports` without `.` and uses `main`.
assert.strictEqual(require('./lib'), 'DIR_MAIN_OK');
assert.strictEqual(require('encapsulated/feature'), 'ENCAP_FEAT');
assert.throws(() => require('encapsulated'), (err) => err.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED');

// Finding #6: ShadowRealm child passing callable argument to wrapped parent callback.
const sr = new ShadowRealm();
const invokeWithChildFn = sr.evaluate('(parentCb) => parentCb((x) => x + 1)');
assert.strictEqual(invokeWithChildFn((childCb) => childCb(41)), 42);
// Deeper nested re-entrancy: parent -> child -> parent -> child -> parent.
const deep = sr.evaluate('(p) => p((c) => p(() => c + 10))');
assert.strictEqual(deep((f) => f(5)), 15);
// Re-entrant length/name getter on child callable arg and nested returned fn (no aliasing UB).
let getterCalls = 0;
const getterReentry = sr.evaluate(`(p, ping) => {
  const g = (x) => x * 2;
  Object.defineProperty(g, 'length', { get() { ping(1); return 1; } });
  Object.defineProperty(g, 'name', { get() { ping(2); return 'g'; } });
  return p(g);
}`);
assert.strictEqual(
  getterReentry(
    (childFn) => childFn(21),
    (n) => { getterCalls += n; },
  ),
  42,
);
assert.strictEqual(getterCalls, 3);
const nestedReturnGetter = sr.evaluate(`(p, ping) => p(() => {
  const inner = (x) => x + 7;
  Object.defineProperty(inner, 'length', { get() { ping(10); return 1; } });
  return inner;
})`);
const wrappedInner = nestedReturnGetter(
  (makeInner) => makeInner(),
  (n) => { getterCalls += n; },
);
assert.strictEqual(wrappedInner(5), 12);

// assert.throws edge cases: non-matching ES6 Error subclass and null-prototype predicate.
class CustomError extends Error {}
assert.throws(() => {
  assert.throws(() => { throw new TypeError('wrong'); }, CustomError);
}, assert.AssertionError);
function nullProtoPred(err) { return err.message === 'ok'; }
nullProtoPred.prototype = null;
assert.throws(() => { throw new Error('ok'); }, nullProtoPred);

// Finding #2: single TLS write > 4 MiB (5 MiB POST upload) succeeds cleanly.
(async () => {
  const payload = Buffer.alloc(5 * 1024 * 1024, 0x41);
  let received = 0;
  const srv = https.createServer({ cert: TEST_CERT, key: TEST_KEY }, (req, res) => {
    req.on('data', (chunk) => { received += chunk.length; });
    req.on('end', () => {
      res.writeHead(200);
      res.end(String(received));
    });
  });
  await new Promise((res) => srv.listen(0, '127.0.0.1', res));
  const port = srv.address().port;
  const respText = await new Promise((resolve, reject) => {
    const req = https.request(
      { host: 'localhost', port, path: '/upload', method: 'POST', ca: TEST_CA },
      (res) => {
        let out = '';
        res.on('data', (c) => { out += c.toString('utf8'); });
        res.on('end', () => resolve(out));
      },
    );
    req.on('error', reject);
    req.end(payload);
  });
  assert.strictEqual(Number(respText), payload.length);
  await new Promise((res) => srv.close(res));
  console.log('EXT12_OK');
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "external_review_12_findings_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "EXT12_OK\n");
}

#[test]
fn track4_checkpoint_self_review_regressions() {
    let dir = TempDir::new("shojs_t4_rev");

    // 1. Lazy global / FastConsole descriptor preservation & method identity BEFORE globals boot.
    let s1 = dir.path().join("lazy_globals_and_console.js");
    fs::write(
        &s1,
        r#"
let consoleGetterCalls = 0;
const customConsole = { tag: 'custom' };
Object.defineProperty(globalThis, 'console', {
  get() { consoleGetterCalls++; return customConsole; },
  configurable: true,
  enumerable: true,
});
Object.defineProperty(globalThis, 'fetch', {
  value: 12345,
  writable: true,
  configurable: true,
  enumerable: true,
});
// Trigger lazy GLOBALS_JS bootstrap via `Buffer`.
const b = Buffer.from('ok');
const assert = require('node:assert');
assert.strictEqual(b.toString(), 'ok');
assert.strictEqual(globalThis.fetch, 12345);
assert.strictEqual(globalThis.console, customConsole);
assert.strictEqual(consoleGetterCalls, 1);
const cDesc = Object.getOwnPropertyDescriptor(globalThis, 'console');
assert.strictEqual(typeof cDesc.get, 'function');
assert.strictEqual('value' in cDesc, false);
"#,
    )
    .unwrap();
    let out1 = run_shojs(&[s1.to_str().unwrap()], None);
    assert!(
        out1.status.success(),
        "lazy_globals_and_console failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );

    // 2. FastConsole method identity (`log !== info`), `delete console.log`,
    //    `writeFileSync` invalid data does not truncate, `mkdirSync` returns resolved path,
    //    and `server.close()` inside request handler flushes active response cleanly.
    let s2 = dir.path().join("fs_http_console.js");
    let work_dir = dir.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();
    fs::write(
        &s2,
        format!(
            r#"
const logRef = console.log;
const infoRef = console.info;
if (logRef === infoRef) throw new Error('console.log must not alias console.info');
delete console.Console;

const assert = require('node:assert');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

assert.strictEqual('Console' in console, false);

const existing = path.join({work:?}, 'keep.txt');
fs.writeFileSync(existing, 'ORIGINAL_CONTENT');
assert.throws(() => fs.writeFileSync(existing, 12345), TypeError);
assert.strictEqual(fs.readFileSync(existing, 'utf8'), 'ORIGINAL_CONTENT');

const prevCwd = process.cwd();
process.chdir({work:?});
const created = fs.mkdirSync('rel_dir', {{ recursive: true }});
process.chdir(prevCwd);
assert.strictEqual(created, path.join({work:?}, 'rel_dir'));

(async () => {{
  const srv = http.createServer((req, res) => {{
    res.writeHead(200, {{ 'Content-Type': 'text/plain' }});
    res.end('FLUSHED_OK');
    // Closing server immediately after `res.end` must NOT abort active response!
    srv.close();
  }});
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const resp = await fetch(`http://127.0.0.1:${{port}}/test`);
  assert.strictEqual(resp.status, 200);
  assert.strictEqual(await resp.text(), 'FLUSHED_OK');
  process.stdout.write('T4_REV_OK\n');
}})().catch((e) => {{
  process.stderr.write(String(e && e.stack || e) + '\n');
  process.exit(1);
}});
"#,
            work = work_dir.to_str().unwrap(),
        ),
    )
    .unwrap();
    let out2 = run_shojs(&[s2.to_str().unwrap()], None);
    assert!(
        out2.status.success(),
        "fs_http_console failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    assert_eq!(String::from_utf8(out2.stdout).unwrap(), "T4_REV_OK\n");
}

#[test]
fn track4d1_inline_numeric_and_prop_ic_invalidation() {
    let dir = TempDir::new("shojs_t4d1");
    let script = dir.path().join("ic_and_num.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert');

// 1. Mixed Int50/f64 arithmetic, comparisons, ==/!=, and inline `%` edge cases.
let one = 1, half = 0.5, neg4 = -4, two = 2, zero = 0, seven = 7, three = 3;
assert.strictEqual(one + half, 1.5);
assert.strictEqual(half + one, 1.5);
assert.strictEqual(one - half, 0.5);
assert.strictEqual(half - one, -0.5);
assert.strictEqual(two * half, 1);
assert.strictEqual(one / half, 2);
assert.strictEqual(one < 1.5, true);
assert.strictEqual(1.5 > one, true);
assert.strictEqual(one == 1.0, true);
assert.strictEqual(one != 1.5, true);
assert.strictEqual(-0.0 == zero, true);
assert.strictEqual(NaN == NaN, false);
assert.strictEqual(NaN != NaN, true);
assert.strictEqual(5 % 11, 5);
assert.strictEqual(Object.is(neg4 % two, -0), true);
assert.strictEqual(Number.isNaN(one % zero), true);
assert.strictEqual((-seven) % three, -1);

// 2. Own-property GET/SET IC invalidation on freeze, accessor redefinition, and delete.
function getX(o) { return o.x; }
function setX(o, v) { o.x = v; }
const a = { x: 10, y: 20 };
for (let i = 0; i < 5; i++) {
  assert.strictEqual(getX(a), 10 + i);
  setX(a, 10 + i + 1);
}
Object.freeze(a);
assert.throws(() => setX(a, 99), TypeError);
assert.strictEqual(getX(a), 15);

const b = { x: 1, y: 2 };
assert.strictEqual(getX(b), 1);
let getterHits = 0, setterHits = 0;
Object.defineProperty(b, 'x', {
  get() { getterHits++; return 77; },
  set(v) { setterHits += v; },
  configurable: true,
});
assert.strictEqual(getX(b), 77);
setX(b, 5);
assert.strictEqual(getterHits, 1);
assert.strictEqual(setterHits, 5);

// 3. Prototype-chain GET IC invalidation on prototype mutation & setPrototypeOf.
function readP(o) { return o.p; }
const proto1 = { p: 'v1' };
const proto2 = { p: 'v2' };
const inst = Object.create(proto1);
for (let i = 0; i < 5; i++) assert.strictEqual(readP(inst), 'v1');
proto1.p = 'v1_updated';
assert.strictEqual(readP(inst), 'v1_updated');
Object.setPrototypeOf(inst, proto2);
assert.strictEqual(readP(inst), 'v2');

// 4. Shape-transition SET IC invalidation when setter is added to Object.prototype.
function addFresh(o, v) { o.freshIcKey = v; }
for (let i = 0; i < 5; i++) {
  const o = {};
  addFresh(o, i);
  assert.strictEqual(o.freshIcKey, i);
}
let protoSetVal = 0;
Object.defineProperty(Object.prototype, 'freshIcKey', {
  set(v) { protoSetVal = v; },
  configurable: true,
});
const oAfter = {};
addFresh(oAfter, 42);
delete Object.prototype.freshIcKey;
assert.strictEqual(protoSetVal, 42);
assert.strictEqual(Object.prototype.hasOwnProperty.call(oAfter, 'freshIcKey'), false);

// 5. Array fast-index get/set respects Object.freeze.
const arr = [1, 2, 3];
for (let i = 0; i < 3; i++) arr[i] = i + 10;
assert.strictEqual(arr[2], 12);
Object.freeze(arr);
assert.throws(() => { arr[0] = 99; }, TypeError);
assert.strictEqual(arr[0], 10);

console.log('T4D1_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track4d1_inline_numeric_and_prop_ic_invalidation failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T4D1_OK\n");
}

#[test]
fn track4d2_dynamic_cranelift_tier_up_and_5param_call_abi() {
    let tmp = TempDir::new("t4d2");
    let script = tmp.path().join("t4d2.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');

// 1. Closure metadata & prototype invariants via cached shapes (`alloc_compiled_fn_meta`).
function makeAdder(base) {
  let acc = base;
  return function addTo(x) {
    acc += x;
    return acc;
  };
}
const a1 = makeAdder(10);
const a2 = makeAdder(100);
assert.strictEqual(a1.name, 'addTo');
assert.strictEqual(a1.length, 1);
assert.strictEqual(a1.prototype.constructor, a1);
assert.notStrictEqual(a1.prototype, a2.prototype);
assert.strictEqual(a1(5), 15);
assert.strictEqual(a2(7), 107);
assert.strictEqual(a1(3), 18);

// 2. Intra-script >262,144 calls triggers sampled Tier-1 -> Cranelift Tier-2 promotion mid-run.
function step(x, y) {
  return (x + y) | 0;
}
let total = 0;
for (let i = 0; i < 270000; i++) {
  total = step(total, i & 7);
}
assert.strictEqual(total, 945000);

// 3. Cross-script re-entry (>=4 times) triggers promotion and preserves exceptions + `super()`.
globalThis.__hotLib = function hotLib(n) {
  if (n < 0) throw new RangeError('neg:' + n);
  return n * 3 + 1;
};
for (let i = 0; i < 8; i++) {
  assert.strictEqual(eval('globalThis.__hotLib(' + i + ')'), i * 3 + 1);
}
assert.throws(() => eval('globalThis.__hotLib(-5)'), /neg:-5/);
delete globalThis.__hotLib;

class Base {
  constructor(a, b, c) {
    this.sum = a + b + c;
  }
}
class Derived extends Base {
  constructor(a, b, c) {
    super(a, b, c);
    this.sum *= 2;
  }
}
assert.strictEqual(new Derived(2, 3, 4).sum, 18);

console.log('T4D2_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track4d2_dynamic_cranelift_tier_up_and_5param_call_abi failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T4D2_OK\n");
}

#[test]
fn track4d_self_review_6_findings_regressions() {
    let tmp = TempDir::new("t4d_rev");
    let script = tmp.path().join("t4d_rev.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');

// 1. Object.prototype (GcRef(0)) inherited GET IC + plain {} shape-transition SET IC.
const o = { a: 1, b: 2 };
for (let i = 0; i < 5; i++) {
  assert.strictEqual(typeof o.toString, 'function');
  assert.strictEqual(typeof o.hasOwnProperty, 'function');
  assert.strictEqual(o.hasOwnProperty('a'), true);
}
function addPlain(target, v) {
  target.addedProp = v;
}
for (let i = 0; i < 5; i++) {
  const plain = {};
  addPlain(plain, i + 10);
  assert.strictEqual(plain.addedProp, i + 10);
}
const nullProto = Object.create(null);
addPlain(nullProto, 77);
assert.strictEqual(nullProto.addedProp, 77);

// 2. Dense array fast path rejects Int50 indices >= 2^32 (no 32-bit wasm32 truncation).
const a = [10, 20];
assert.strictEqual(a[4294967296], undefined);
a[4294967296] = 99;
assert.strictEqual(a[0], 10);
assert.strictEqual(a[4294967296], 99);

// 3. Shape-transition SET IC validates prototype chain (prototype setter / Proxy trap).
let setterHits = 0;
const setterProto = {
  set lazyProp(v) {
    setterHits++;
    Object.defineProperty(this, 'lazyProp', {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  },
};
function assignLazy(target, v) {
  target.lazyProp = v;
}
for (let i = 0; i < 5; i++) {
  const inst = Object.create(setterProto);
  assignLazy(inst, i);
  assert.strictEqual(inst.lazyProp, i);
}
assert.strictEqual(setterHits, 5);

// 4. Prototype-chain GET IC does not skip virtual Array.length on Array prototype.
const baseWithLen = { length: 999 };
const arrProto = [1, 2, 3];
Object.setPrototypeOf(arrProto, baseWithLen);
const childOfArr = Object.create(arrProto);
function readLen(x) {
  return x.length;
}
for (let i = 0; i < 5; i++) {
  assert.strictEqual(readLen(childOfArr), 3);
}

// 5. Built-in constructor prototypes (Error, Function, %TypedArray%) set is_proto.
Error.t4dZ = 123;
function getErrZ() {
  return TypeError.t4dZ;
}
assert.strictEqual(getErrZ(), 123);
assert.strictEqual(getErrZ(), 123);
Object.defineProperty(Error, 't4dZ', {
  get() {
    return 456;
  },
  configurable: true,
});
assert.strictEqual(getErrZ(), 456);
delete Error.t4dZ;

// 6. `return expr` inside `finally` does not clobber outer pending return if `expr` throws and is caught.
function boom() {
  throw new Error('boom');
}
function finallyReturn() {
  try {
    return 42;
  } finally {
    try {
      return boom();
    } catch (_) {}
  }
}
assert.strictEqual(finallyReturn(), 42);

console.log('T4D_REV_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track4d_self_review_6_findings_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T4D_REV_OK\n");
}

#[test]
fn track5a_inline_monomorphic_prop_ic_invariants() {
    let tmp = TempDir::new("track5a-mono-ic");
    let script = tmp.path().join("t5a_mono_ic.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');

// 1. Inline (<=4 slots) AND heap-spilled (>4 slots) hot monomorphic GET + SET.
function stepSmall(o, k) {
  let s = 0;
  for (let i = 0; i < k; i++) {
    o.a = o.a + o.b;
    o.c = o.c + o.d;
    s += o.a + o.c;
  }
  return s;
}
const small = { a: 1, b: 2, c: 3, d: 4 };
assert.strictEqual(stepSmall(small, 200), 121400);

function stepLarge(b, k) {
  for (let i = 0; i < k; i++) {
    b.x += b.vx;
    b.y += b.vy;
    b.z += b.vz;
    b.vx += b.mass * 0.5;
  }
  return b.x + b.y + b.z;
}
const large = { x: 1, y: 2, z: 3, vx: 0.5, vy: 1.0, vz: 1.5, mass: 2.0 };
const largeRes = stepLarge(large, 100);
assert.ok(Math.abs(largeRes - 5256) < 1e-6, `unexpected largeRes=${largeRes}`);

// 2. Shape invalidation on frozen / read-only / accessor / deleted objects.
function getX(o) { return o.x; }
function setX(o, v) { o.x = v; }
const a = { x: 1, y: 2 };
for (let i = 0; i < 20; i++) {
  setX(a, i);
  assert.strictEqual(getX(a), i);
}
// Freeze invalidates inline SET IC (must throw in strict mode).
const frozen = Object.freeze({ x: 7, y: 8 });
assert.strictEqual(getX(frozen), 7);
assert.throws(() => setX(frozen, 99), TypeError);
assert.strictEqual(frozen.x, 7);

// Reconfiguring to read-only invalidates inline SET IC.
const ro = { x: 10, y: 20 };
setX(ro, 11);
Object.defineProperty(ro, 'x', { writable: false });
assert.throws(() => setX(ro, 12), TypeError);
assert.strictEqual(getX(ro), 11);

// Reconfiguring to getter/setter invalidates both inline GET and SET ICs.
let accBacking = 50;
const acc = { x: 1, y: 2 };
assert.strictEqual(getX(acc), 1);
Object.defineProperty(acc, 'x', {
  get() { return accBacking * 2; },
  set(v) { accBacking = v + 1; },
  configurable: true,
});
assert.strictEqual(getX(acc), 100);
setX(acc, 60);
assert.strictEqual(accBacking, 61);
assert.strictEqual(getX(acc), 122);

// Delete -> dictionary mode invalidates inline GET/SET ICs.
const del = { x: 5, y: 6 };
assert.strictEqual(getX(del), 5);
delete del.x;
assert.strictEqual(getX(del), undefined);
setX(del, 88);
assert.strictEqual(getX(del), 88);

// 3. Becoming a prototype invalidates inline SET IC (`is_proto == 1`) so
//    prototype mutations bump `proto_epoch` for inheriting children.
const protoObj = { x: 10, y: 20 };
setX(protoObj, 15);
const child = Object.create(protoObj);
function readChildX(c) { return c.x; }
for (let i = 0; i < 10; i++) assert.strictEqual(readChildX(child), 15);
setX(protoObj, 999);
assert.strictEqual(readChildX(child), 999);

// 4. Non-ordinary receivers (Array, Function, Proxy) fall back cleanly.
const arr = [1, 2, 3];
arr.x = 42;
assert.strictEqual(getX(arr), 42);
setX(arr, 43);
assert.strictEqual(arr.x, 43);
let proxyHits = 0;
const prox = new Proxy({ x: 5 }, {
  get(t, k) { proxyHits++; return t[k]; },
  set(t, k, v) { proxyHits++; t[k] = v; return true; },
});
assert.strictEqual(getX(prox), 5);
setX(prox, 6);
assert.strictEqual(proxyHits, 2);

// 5. Self-aliasing `cur = cur.next` and dynamic `eval` growing `script_ic_ptrs`.
let head = { next: null, v: 0 };
for (let i = 1; i <= 10; i++) head = { next: head, v: i };
function walkAndEval(node) {
  let sum = 0;
  let cur = node;
  while (cur) {
    sum += cur.v;
    if (cur.v === 5) {
      for (let e = 0; e < 20; e++) eval(`(function f${e}(o){ return o.v; })({ v: ${e} })`);
    }
    cur = cur.next;
  }
  return sum;
}
assert.strictEqual(walkAndEval(head), 55);

console.log('T5A_MONO_IC_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5a_inline_monomorphic_prop_ic_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T5A_MONO_IC_OK\n");
}

#[test]
fn track5b_inline_array_and_math_fast_path_invariants() {
    let tmp = TempDir::new("track5b-array-math");
    let script = tmp.path().join("t5b_array_math.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');
const vm = require('node:vm');

// 1. Dense Array GET/SET/update/compound + Array.length fast paths.
function sumAndMutate(arr) {
  let total = 0;
  for (let i = 0; i < arr.length; i++) {
    arr[i] += 2;
    arr[i]++;
    total += arr[i];
  }
  return total;
}
const dense = [1, 2, 3, 4, 5];
assert.strictEqual(sumAndMutate(dense), 30);
assert.deepStrictEqual(dense, [4, 5, 6, 7, 8]);

// 2. Sparse holes, negative / >=2^32 indices, frozen arrays, prototypes, non-arrays.
const sparse = [10, , 30];
Array.prototype[1] = 200;
try {
  assert.strictEqual(sparse[1], 200);
  sparse[1] = 20;
  assert.strictEqual(sparse[1], 20);
} finally {
  delete Array.prototype[1];
}
assert.strictEqual(dense[-1], undefined);
assert.strictEqual(dense[4294967296], undefined);
dense[4294967296] = 99;
assert.strictEqual(dense[0], 4);
assert.strictEqual(dense[4294967296], 99);

const frozenArr = Object.freeze([1, 2, 3]);
assert.strictEqual(frozenArr[0], 1);
assert.throws(() => { frozenArr[0] = 9; }, TypeError);
assert.strictEqual(frozenArr[0], 1);

const protoArr = [100, 200];
const childOfArr = Object.create(protoArr);
assert.strictEqual(childOfArr[0], 100);
protoArr[0] = 111;
assert.strictEqual(childOfArr[0], 111);

const u8 = new Uint8Array([7, 8, 9]);
assert.strictEqual(u8.length, 3);
assert.strictEqual(u8[1], 8);
u8[1] = 42;
assert.strictEqual(u8[1], 42);

// 3. Inline Math.{sqrt,abs,floor,ceil,trunc} IEEE-754 & ECMA-262 edge cases.
function runMath(x) {
  return [
    Math.sqrt(x),
    Math.abs(x),
    Math.floor(x),
    Math.ceil(x),
    Math.trunc(x),
  ];
}
assert.deepStrictEqual(runMath(9), [3, 9, 9, 9, 9]);
assert.deepStrictEqual(runMath(2.25), [1.5, 2.25, 2, 3, 2]);
assert.ok(Object.is(Math.sqrt(-0.0), -0.0));
assert.ok(Object.is(Math.abs(-0.0), 0.0));
assert.ok(Object.is(Math.floor(-0.5), -1));
assert.ok(Object.is(Math.ceil(-0.5), -0.0));
assert.ok(Object.is(Math.trunc(-0.5), -0.0));
assert.ok(Number.isNaN(Math.sqrt(-1)));
assert.strictEqual(Math.sqrt('16'), 4);
assert.strictEqual(Math.abs({ valueOf() { return -7.5; } }), 7.5);
assert.throws(() => Math.sqrt(Symbol('x')), TypeError);

// 4. Lexical shadowing of Math.
function shadowed(Math) {
  return Math.sqrt(4);
}
assert.strictEqual(shadowed({ sqrt: (x) => x * 100 }), 400);

// 5. vm.runInContext with custom Math does NOT use host fast_math_valid,
//    and does NOT corrupt host fast_math_valid when sandbox Math is separate.
const vmOut = vm.runInContext('Math.sqrt(9)', vm.createContext({ Math: { sqrt: () => 555 } }));
assert.strictEqual(vmOut, 555);
assert.strictEqual(Math.sqrt(9), 3);

// 6. ECMA-262 evaluation order: mutating Math.sqrt inside argument expression
//    still invokes the pre-evaluated intrinsic sqrt for THAT call, then uses the
//    new function on subsequent calls!
const origSqrt = Math.sqrt;
try {
  const first = Math.sqrt((Math.sqrt = () => 999, 25));
  assert.strictEqual(first, 5);
  assert.strictEqual(Math.sqrt(25), 999);
} finally {
  Math.sqrt = origSqrt;
}

// 7. Reassigning globalThis.Math invalidates fast_math_valid.
const origMath = globalThis.Math;
try {
  globalThis.Math = { sqrt: () => 777, abs: () => 888 };
  assert.strictEqual(Math.sqrt(4), 777);
  assert.strictEqual(Math.abs(-4), 888);
} finally {
  globalThis.Math = origMath;
}

console.log('T5B_ARRAY_MATH_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5b_inline_array_and_math_fast_path_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "T5B_ARRAY_MATH_OK\n"
    );
}

#[test]
fn track5c_register_locals_and_fast_val_invariants() {
    let tmp = TempDir::new("track5c-fast-val");
    let script = tmp.path().join("t5c_fast_val.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');

// 1. TDZ must still throw across switch cases and before let/const init.
function switchTdz(v) {
  switch (v) {
    case 1:
      let x = 10;
      return x;
    case 2:
      return x;
  }
}
assert.strictEqual(switchTdz(1), 10);
assert.throws(() => switchTdz(2), ReferenceError);

function assignToConst() {
  const c = 5;
  c = 6;
}
assert.throws(assignToConst, TypeError);

// 2. ECMA-262 left-to-right operand capture: `a + (a = 10)` uses old `a`.
function lhsCapture() {
  let a = 1;
  const r = a + (a = 10);
  return [r, a];
}
assert.deepStrictEqual(lhsCapture(), [11, 10]);

// 3. GC rooting when non-const local receiver/lhs is overwritten during rhs GC churn.
function churnGc() {
  let last = null;
  for (let i = 0; i < 4000; i++) {
    last = { k: i, s: 'str_' + i };
  }
  return last;
}
function nonConstObjRooting() {
  let holder = { tag: 'alive', x: 1 };
  const ref = holder;
  holder.x = (holder = null, churnGc(), 42);
  return ref.x;
}
assert.strictEqual(nonConstObjRooting(), 42);

function nonConstStringLhsRooting() {
  let s = 'prefix_' + String(12345);
  const out = s + (s = null, churnGc(), '_suffix');
  return out;
}
assert.strictEqual(nonConstStringLhsRooting(), 'prefix_12345_suffix');

// 4. Fused branch conditionals across Int50, f64, NaN, -0.0, BigInt, strings, logicals.
function condMatrix(a, b) {
  let mask = 0;
  if (a < b) mask |= 1;
  if (a <= b) mask |= 2;
  if (a > b) mask |= 4;
  if (a >= b) mask |= 8;
  if (a === b) mask |= 16;
  if (a !== b) mask |= 32;
  if (!(a === b) && (a < b || a > b)) mask |= 64;
  return mask;
}
assert.strictEqual(condMatrix(1, 2), 1 | 2 | 32 | 64);
assert.strictEqual(condMatrix(2.5, 2.5), 2 | 8 | 16);
assert.strictEqual(condMatrix(NaN, 1), 32);
assert.strictEqual(condMatrix(-0.0, 0), 2 | 8 | 16);
assert.strictEqual(condMatrix(10n, 20n), 1 | 2 | 32 | 64);

let truthyChecks = 0;
if (0n) truthyChecks |= 1;
if (1n) truthyChecks |= 2;
if ('') truthyChecks |= 4;
if ('x') truthyChecks |= 8;
if (-0.0) truthyChecks |= 16;
if (NaN) truthyChecks |= 32;
if ({}) truthyChecks |= 64;
assert.strictEqual(truthyChecks, 2 | 8 | 64);

// 5. Pure f64, mixed Int50/f64, Int50 boundary, unary negation, BigInt arithmetic.
function fpAndEdge(n) {
  let x = 1.5;
  let y = 2.25;
  for (let i = 0; i < n; i++) {
    x = x + y;
    y = y * 1.0 + 0.5;
  }
  const zero = 0;
  return [x, Object.is(-zero, -0.0), -(-5), -(1.5), (10n + 20n) * 3n];
}
const [fx, isNegZero, pos5, neg15, big90] = fpAndEdge(4);
assert.strictEqual(fx, 13.5);
assert.strictEqual(isNegZero, true);
assert.strictEqual(pos5, 5);
assert.strictEqual(neg15, -1.5);
assert.strictEqual(big90, 90n);

// 6. Post/pre increment & compound assignment on register locals and object fields.
function loopUpdates() {
  let i = 0;
  let sum = 0;
  do {
    sum += i;
    i++;
  } while (i < 10);
  const obj = { v: 1.5 };
  obj.v += 2.5;
  obj.v *= 3;
  return [sum, i, obj.v];
}
assert.deepStrictEqual(loopUpdates(), [45, 10, 12]);

console.log('T5C_FAST_VAL_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5c_register_locals_and_fast_val_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T5C_FAST_VAL_OK\n");
}

#[test]
fn track5d_inline_call_indirect_and_env_invariants() {
    let dir = TempDir::new("shojs_t5d");
    let script = dir.path().join("t5d_call_env.js");
    fs::write(
        &script,
        r#"
const assert = require('node:assert');

// 1. Self-recursion, mutual recursion, MAX_CALL_DEPTH RangeError, and depth recovery on throw.
function fib(n) {
  if (n <= 1) return n;
  return fib(n - 1) + fib(n - 2);
}
assert.strictEqual(fib(16), 987);

function isEven(n) { return n === 0 ? true : isOdd(n - 1); }
function isOdd(n) { return n === 0 ? false : isEven(n - 1); }
assert.strictEqual(isEven(40), true);
assert.strictEqual(isOdd(41), true);

function infinite(n) { return infinite(n + 1); }
assert.throws(() => infinite(0), RangeError);
// Depth counter must be completely restored after RangeError unwind.
assert.strictEqual(fib(12), 144);

function deepThrow(n) {
  if (n === 0) throw new Error('boom_' + n);
  return deepThrow(n - 1);
}
for (let i = 0; i < 200; i++) {
  assert.throws(() => deepThrow(30), /boom_0/);
}
assert.strictEqual(fib(10), 55);

// 2. Inline hops==0 JsEnv reads/writes, TDZ ReferenceError, and const TypeError.
function makeCounter(start) {
  let count = start;
  const step = 3;
  return {
    inc() { count += step; return count; },
    get() { return count; },
    tryMutateConst() { step = 99; },
  };
}
const c = makeCounter(10);
assert.strictEqual(c.inc(), 13);
assert.strictEqual(c.inc(), 16);
assert.strictEqual(c.get(), 16);
assert.throws(() => c.tryMutateConst(), TypeError);

function tdzReadBeforeInit() {
  const reader = () => captured;
  assert.throws(() => reader(), ReferenceError);
  let captured = 42;
  return reader();
}
assert.strictEqual(tdzReadBeforeInit(), 42);

function tdzWriteBeforeInit() {
  const writer = (v) => { captured = v; };
  assert.throws(() => writer(7), ReferenceError);
  let captured = 1;
  writer(99);
  return captured;
}
assert.strictEqual(tdzWriteBeforeInit(), 99);

// 3. Sloppy vs strict vs arrow `this` binding, including primitive `this` boxing.
function sloppyThis() { return this; }
function strictThis() { 'use strict'; return this; }
const objThis = {
  val: 7,
  sloppy() { return this.val; },
  strict() { 'use strict'; return this; },
};
assert.strictEqual(sloppyThis(), globalThis);
assert.strictEqual(strictThis(), undefined);
assert.strictEqual(objThis.sloppy(), 7);
assert.strictEqual(objThis.strict(), objThis);
const detachedSloppy = objThis.sloppy;
globalThis.val = 123;
assert.strictEqual(detachedSloppy(), 123);
delete globalThis.val;

Number.prototype.sloppySelf = function () { return [typeof this, this instanceof Number, this.valueOf()]; };
Number.prototype.strictSelf = function () { 'use strict'; return [typeof this, this]; };
assert.deepStrictEqual((42).sloppySelf(), ['object', true, 42]);
assert.deepStrictEqual((42).strictSelf(), ['number', 42]);
delete Number.prototype.sloppySelf;
delete Number.prototype.strictSelf;

// 4. `new.target` must NOT leak from `new Ctor()` into nested helper calls.
function readNewTarget() { return new.target; }
function CtorWithHelper() {
  this.outer = new.target;
  this.inner = readNewTarget();
  const arrow = () => new.target;
  this.arrow = arrow();
}
const inst = new CtorWithHelper();
assert.strictEqual(inst.outer, CtorWithHelper);
assert.strictEqual(inst.inner, undefined);
assert.strictEqual(inst.arrow, CtorWithHelper);
// After `new` returns, fast calls still see `undefined` for `new.target`.
assert.strictEqual(readNewTarget(), undefined);

// 5. Direct `eval("new.target")` inside compiled function (falls back via FLAG_HAS_DIRECT_EVAL).
function evalNewTarget() {
  return eval('new.target');
}
assert.strictEqual(evalNewTarget(), undefined);
assert.strictEqual(new evalNewTarget(), evalNewTarget);

// 6. Cross-script calls (`eval` <-> main script), generators, async, natives, and Proxy callees.
const crossAdd = eval('(function(a, b) { return a + b; })');
assert.strictEqual(crossAdd(19, 23), 42);
const callOuter = eval('(function(fn, x) { return fn(x); })');
assert.strictEqual(callOuter(fib, 10), 55);

function* gen3(a) { yield a; yield a + 1; yield a + 2; }
assert.deepStrictEqual([...gen3(5)], [5, 6, 7]);

const proxyFn = new Proxy(fib, {
  apply(target, thisArg, argList) {
    return target.apply(thisArg, argList) * 2;
  },
});
assert.strictEqual(proxyFn(10), 110);

console.log('T5D_CALL_ENV_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5d_inline_call_indirect_and_env_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T5D_CALL_ENV_OK\n");
}

#[test]
fn track5e_polymorphic_proto_and_getter_ic_invariants() {
    let dir = TempDir::new("shojs_t5e");
    let script = dir.path().join("t5e_poly_ic.js");
    fs::write(
        &script,
        r#"
const assert = require('node:assert');

// 1. 4-shape polymorphic own GET/SET + 5th shape eviction round-trip.
const shapes = [
  { x: 1 },
  { a: 0, x: 2 },
  { a: 0, b: 0, x: 3 },
  { a: 0, b: 0, c: 0, x: 4 },
  { a: 0, b: 0, c: 0, d: 0, x: 5 },
];
function readX(o) { return o.x; }
function writeX(o, v) { o.x = v; }
for (let r = 0; r < 50; r++) {
  for (let i = 0; i < 4; i++) {
    writeX(shapes[i], r + i);
    assert.strictEqual(readX(shapes[i]), r + i);
  }
}
// 5th shape forces eviction & re-population cleanly.
writeX(shapes[4], 999);
assert.strictEqual(readX(shapes[4]), 999);
assert.strictEqual(readX(shapes[0]), 49);

// 2. Prototype-chain inherited data + multi-hop + compiled getter across 4 shapes.
class Base {
  constructor(x) { this.x = x; }
  get val() { return this.x * 10 + 1; }
  step(k) { return this.val + k; }
}
class Child extends Base {}
const poly = [
  new Base(1),
  new Child(2),
  { a: 1, x: 3, __proto__: Base.prototype },
  { a: 1, b: 2, x: 4, __proto__: Child.prototype },
];
let sum = 0;
for (let i = 0; i < 200; i++) {
  const o = poly[i & 3];
  sum += o.step(i & 7);
}
assert.strictEqual(sum, 200 * (26) + 200 * 3.5);

// 3. Getter exception unwinding restores call_depth & shadow.sp cleanly.
let shouldThrow = false;
const ThrowProto = {
  get boom() {
    if (shouldThrow) throw new RangeError('getter_boom');
    return this.v + 5;
  },
};
const tp = { v: 10, __proto__: ThrowProto };
function readBoom(o) { return o.boom; }
for (let i = 0; i < 20; i++) assert.strictEqual(readBoom(tp), 15);
shouldThrow = true;
for (let i = 0; i < 200; i++) {
  assert.throws(() => readBoom(tp), RangeError);
}
shouldThrow = false;
assert.strictEqual(readBoom(tp), 15);

// 4. Getter deleting itself from prototype and triggering GC mid-body (GC rooting!).
const SelfDelProto = {};
Object.defineProperty(SelfDelProto, 'selfDel', {
  configurable: true,
  get() {
    const captured = 'alive_' + this.id;
    delete SelfDelProto.selfDel;
    for (let i = 0; i < 3000; i++) { const tmp = { a: i, s: 'gc_' + i }; }
    return captured;
  },
});
const sdObj = { id: 77, __proto__: SelfDelProto };
function readSelfDel(o) { return o.selfDel; }
// Warm up first with a non-deleting proto, then test live deletion + GC.
const WarmProto = { get selfDel() { return 'warm_' + this.id; } };
const wObj = { id: 1, __proto__: WarmProto };
for (let i = 0; i < 10; i++) assert.strictEqual(readSelfDel(wObj), 'warm_1');
assert.strictEqual(readSelfDel(sdObj), 'alive_77');
assert.strictEqual(readSelfDel(sdObj), undefined);

// 5. Prototype mutation, getter redefinition, instance shadowing, and setPrototypeOf invalidation.
const MutProto = { tag: 'v1', get dyn() { return 'g1'; } };
const AltProto = { tag: 'alt', get dyn() { return 'g_alt'; } };
const mo = { id: 1, __proto__: MutProto };
function getTag(o) { return o.tag; }
function getDyn(o) { return o.dyn; }
for (let i = 0; i < 10; i++) {
  assert.strictEqual(getTag(mo), 'v1');
  assert.strictEqual(getDyn(mo), 'g1');
}
MutProto.tag = 'v2';
assert.strictEqual(getTag(mo), 'v2');
Object.defineProperty(MutProto, 'dyn', { configurable: true, get() { return 'g2'; } });
assert.strictEqual(getDyn(mo), 'g2');
Object.setPrototypeOf(mo, AltProto);
assert.strictEqual(getTag(mo), 'alt');
assert.strictEqual(getDyn(mo), 'g_alt');
mo.tag = 'own_shadow';
assert.strictEqual(getTag(mo), 'own_shadow');

// 6. Null-proto objects, dictionary-mode objects (>64 props), and Proxy receivers.
const nullObj = Object.create(null);
nullObj.tag = 'null_proto';
assert.strictEqual(getTag(nullObj), 'null_proto');

const dictObj = {};
for (let i = 0; i < 80; i++) dictObj['k' + i] = i;
dictObj.tag = 'dict_val';
assert.strictEqual(getTag(dictObj), 'dict_val');
dictObj.tag = 'dict_val2';
assert.strictEqual(getTag(dictObj), 'dict_val2');

let proxyGets = 0;
const prox = new Proxy(mo, {
  get(t, p, r) { proxyGets++; return Reflect.get(t, p, r); },
});
assert.strictEqual(getTag(prox), 'own_shadow');
assert.strictEqual(proxyGets, 1);

console.log('T5E_POLY_IC_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5e_polymorphic_proto_and_getter_ic_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T5E_POLY_IC_OK\n");
}

#[test]
fn track5f_unboxed_numeric_locals_and_f64_lowering_invariants() {
    let dir = TempDir::new("shojs_t5f");
    let script = dir.path().join("t5f_unboxed_num.js");
    fs::write(
        &script,
        r#"
const assert = require('node:assert');

// 1. Sibling and nested bounded `UnboxedInt` loops + `UnboxedF64` accumulators.
function loopsAndPrecision() {
  let s = 0;
  for (let i = 0; i < 1000; i++) s += i;
  // Sibling loop reusing `i` with a different bound & inner `j = i + 1` loop.
  let pairs = 0;
  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      pairs += i * 10 + j;
    }
  }
  // Exact IEEE-754 boundaries: `-0.0`, `NaN`, `Infinity`, `2^53`.
  let nz = -0.0;
  let big = 9007199254740992;
  big += 1;
  let inf = 1 / 0;
  let nan = 0 / 0;
  return [s, pairs, Object.is(nz, -0.0), big === 9007199254740992, inf === Infinity, Number.isNaN(nan)];
}
assert.deepStrictEqual(loopsAndPrecision(), [499500, 255, true, true, true, true]);

// 2. BigInt & string coercion safety (must NEVER miscompile BigInt or `+ string`).
function coercionSafety(o) {
  const diff = o.a - o.b;
  let strMix = 1;
  strMix += 'abc';
  let coerced = 10.5;
  coerced -= '0.5';
  return [diff, strMix, coerced];
}
assert.deepStrictEqual(coercionSafety({ a: 10n, b: 3n }), [7n, '1abc', 10]);
assert.deepStrictEqual(coercionSafety({ a: 10, b: 3 }), [7, '1abc', 10]);

function mixBigIntThrows() {
  let x = 1.5;
  x -= 1n;
  return x;
}
assert.throws(() => mixBigIntThrows(), TypeError);

// 3. Exact ECMA-262 evaluation order in `lhs * rhs` when `rhs` is proven Number.
function evalOrder() {
  const log = [];
  const lhsObj = { valueOf() { log.push('lhs_val'); return 3; } };
  function getLhs() { log.push('lhs'); return lhsObj; }
  function getRhs() { log.push('rhs'); return 2; }
  const dt = 0.5;
  const res = getLhs() * (getRhs() * dt);
  return [res, log];
}
assert.deepStrictEqual(evalOrder(), [3, ['lhs', 'rhs', 'lhs_val']]);

// 4. TDZ & const assignment errors preserved on numeric-looking locals.
function tdzSelfInit() {
  let x = x + 1;
  return x;
}
assert.throws(() => tdzSelfInit(), ReferenceError);

function tdzBeforeDecl() {
  const y = x;
  let x = 5;
  return y;
}
assert.throws(() => tdzBeforeDecl(), ReferenceError);

function switchTdz(k) {
  switch (k) {
    case 1: return v;
    case 2: let v = 42; return v;
  }
}
assert.throws(() => switchTdz(1), ReferenceError);
assert.strictEqual(switchTdz(2), 42);

function constAssign() {
  const c = 7;
  c = 8;
  return c;
}
assert.throws(() => constAssign(), TypeError);

// 5. Try/catch preserves unboxed local mutations across throw.
function tryCatchUnboxed() {
  let acc = 0.5;
  let last = 0;
  for (let i = 0; i < 10; i++) {
    try {
      acc += i;
      last = i;
      if (i === 5) throw new Error('stop');
    } catch (e) {
      acc += 100;
    }
  }
  return [acc, last];
}
assert.deepStrictEqual(tryCatchUnboxed(), [145.5, 9]);

// 6. Shadowed inner `let` inside block resolves independently from outer `const`.
function shadowedNumeric() {
  const x = 10;
  let out = 0;
  {
    let x = 0.25;
    x += 0.75;
    out = x;
  }
  return [x, out];
}
assert.deepStrictEqual(shadowedNumeric(), [10, 1]);

// 7. Monkey-patching `Math.sqrt` invalidates `compile_expr_f64`'s inline `Math.sqrt`.
const origSqrt = Math.sqrt;
function useSqrt(a) {
  const k = 2.0;
  return k * Math.sqrt(a);
}
assert.strictEqual(useSqrt(9), 6);
Math.sqrt = () => 100;
assert.strictEqual(useSqrt(9), 200);
Math.sqrt = origSqrt;

console.log('T5F_UNBOXED_NUM_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5f_unboxed_numeric_locals_and_f64_lowering_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "T5F_UNBOXED_NUM_OK\n"
    );
}

#[test]
fn track5g_inline_array_push_string_and_iter_invariants() {
    let dir = TempDir::new("shojs_t5g");
    let script = dir.path().join("t5g.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert');

// 1. Inline `arr.push(x)` growth across capacity reallocations, return value, and GC churn.
function buildArr(n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const newLen = out.push(i * 2);
    assert.strictEqual(newLen, i + 1);
  }
  return out;
}
const grown = buildArr(1500);
assert.strictEqual(grown.length, 1500);
assert.strictEqual(grown[0], 0);
assert.strictEqual(grown[1499], 2998);

// Side-effecting argument that allocates many objects (growing ObjectArena) while pushing.
function pushWithAllocChurn() {
  const target = [];
  for (let i = 0; i < 600; i++) {
    target.push({ a: i, b: i + 1 });
  }
  return target;
}
const churned = pushWithAllocChurn();
assert.strictEqual(churned.length, 600);
assert.strictEqual(churned[599].a, 599);

// 2. `arr.push(x)` invalidation on freeze, seal, non-extensible, non-writable length,
//    own shadowing, prototype setter, and mid-arg side effects.
const frozen = [1, 2];
Object.freeze(frozen);
assert.throws(() => frozen.push(3), TypeError);
assert.strictEqual(frozen.length, 2);

const sealed = [1, 2];
Object.seal(sealed);
assert.throws(() => sealed.push(3), TypeError);

const nonExt = [1, 2];
Object.preventExtensions(nonExt);
assert.throws(() => nonExt.push(3), TypeError);

const roLen = [1, 2];
Object.defineProperty(roLen, 'length', { writable: false });
assert.throws(() => roLen.push(3), TypeError);

// Mid-arg freeze must throw TypeError instead of writing inline.
const midFreeze = [1, 2];
assert.throws(() => midFreeze.push((Object.freeze(midFreeze), 3)), TypeError);
assert.strictEqual(midFreeze.length, 2);

// Own shadowing `arr.push`.
const shadowed = [1];
shadowed.push = function (v) { return v + 100; };
assert.strictEqual(shadowed.push(7), 107);
assert.strictEqual(shadowed.length, 1);

// Mid-arg setter installation on Object.prototype must be observed by push.
let protoTrap = 0;
const midProto = [1, 2];
midProto.push((Object.defineProperty(Object.prototype, '2', {
  set(v) { protoTrap = v; },
  configurable: true,
}), 99));
delete Object.prototype['2'];
assert.strictEqual(protoTrap, 99);

// ECMA-262 evaluation order: mutating Array.prototype.push inside arg must STILL call original push!
const origPush = Array.prototype.push;
let customPushCalled = 0;
const orderArr = [10];
const orderLen = orderArr.push((Array.prototype.push = function () { customPushCalled++; return -1; }, 20));
assert.strictEqual(orderLen, 2);
assert.strictEqual(customPushCalled, 0);
assert.strictEqual(orderArr[1], 20);
// Subsequent call uses the patched Array.prototype.push!
assert.strictEqual(orderArr.push(30), -1);
assert.strictEqual(customPushCalled, 1);
Array.prototype.push = origPush;

// 3. Inline String.length, charCodeAt (ASCII + UTF-16 astral + OOB + coercion), slice, indexOf.
const ascii = 'hello world';
const astral = 'a😀b';
assert.strictEqual(ascii.length, 11);
assert.strictEqual(astral.length, 4);
assert.strictEqual(ascii.charCodeAt(0), 104);
assert.strictEqual(ascii.charCodeAt(10), 100);
assert.strictEqual(Number.isNaN(ascii.charCodeAt(-1)), true);
assert.strictEqual(Number.isNaN(ascii.charCodeAt(11)), true);
assert.strictEqual(astral.charCodeAt(0), 97);
assert.strictEqual(astral.charCodeAt(1), 0xD83D);
assert.strictEqual(astral.charCodeAt(2), 0xDE00);
assert.strictEqual(astral.charCodeAt(3), 98);
assert.strictEqual(ascii.charCodeAt('1'), 101);
assert.strictEqual(ascii.slice(0, 5), 'hello');
assert.strictEqual(ascii.slice(-5, 11), 'world');
assert.strictEqual(astral.slice(1, 3), '😀');
assert.strictEqual(ascii.indexOf('world'), 6);
assert.strictEqual(ascii.indexOf('xyz'), -1);
assert.strictEqual(astral.indexOf('😀'), 1);

// String.prototype mutation invalidation & ECMA-262 arg evaluation order.
const origSlice = String.prototype.slice;
let patchedSlice = 0;
const sOrder = 'abcdef'.slice(1, (String.prototype.slice = function () { patchedSlice++; return 'PATCHED'; }, 4));
assert.strictEqual(sOrder, 'bcd');
assert.strictEqual(patchedSlice, 0);
assert.strictEqual('abcdef'.slice(1, 4), 'PATCHED');
assert.strictEqual(patchedSlice, 1);
String.prototype.slice = origSlice;

// 4. Compiled `Array.prototype.map` and `Array.prototype.filter` fast loops:
//    dense, sparse holes, mid-iteration shrink/mutation, throw unwind, sloppy primitive thisArg.
const nums = [1, 2, 3, 4, 5];
assert.deepStrictEqual(nums.map((x, i) => x * 10 + i), [10, 21, 32, 43, 54]);
assert.deepStrictEqual(nums.filter((x) => (x & 1) === 1), [1, 3, 5]);

// Sparse array holes must be skipped (and preserved in map output).
const sparse = [1, , 3, , 5];
let seen = 0;
const mappedSparse = sparse.map((x) => { seen++; return x * 2; });
assert.strictEqual(seen, 3);
assert.strictEqual(mappedSparse.length, 5);
assert.strictEqual(0 in mappedSparse, true);
assert.strictEqual(1 in mappedSparse, false);
assert.strictEqual(mappedSparse[2], 6);

// Callback mutating / shrinking the array mid-iteration.
const shrink = [10, 20, 30, 40];
const shrinkOut = shrink.map((x, i, a) => {
  if (i === 1) a.length = 2;
  return x + 1;
});
assert.strictEqual(shrinkOut.length, 4);
assert.strictEqual(shrinkOut[0], 11);
assert.strictEqual(shrinkOut[1], 21);
assert.strictEqual(2 in shrinkOut, false);
assert.strictEqual(3 in shrinkOut, false);

// Callback throwing inside compiled fast loop unwinds cleanly.
assert.throws(() => [1, 2, 3].map((x) => { if (x === 2) throw new RangeError('boom'); return x; }), RangeError);
assert.throws(() => [1, 2, 3].filter((x) => { if (x === 3) throw new RangeError('boom2'); return true; }), RangeError);

// Sloppy non-arrow callback with primitive `thisArg` gets fresh wrapper per call.
const sloppyMap = new Function('arr', 'return arr.map(function() { this.c = (this.c || 0) + 1; return this.c; }, 42);');
assert.deepStrictEqual(sloppyMap([1, 2, 3]), [1, 1, 1]);

// Generic array-like object still works via fallback.
const like = { length: 3, 0: 5, 2: 9 };
assert.deepStrictEqual(Array.prototype.filter.call(like, (x) => x > 6), [9]);

console.log('T5G_FAST_BUILTINS_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5g_inline_array_push_string_and_iter_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "T5G_FAST_BUILTINS_OK\n"
    );
}

#[test]
fn track5h_fast_reg_abi_direct_calls_and_lazy_frame_invariants() {
    let dir = TempDir::new("shojs_t5h");
    let script = dir.path().join("t5h.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert');

// 1. Direct static recursion, mutual recursion, `const` arrow/fn direct calls, and shadowing.
function testDirectAndShadowing() {
  function fib(n) {
    return n <= 1 ? n : fib(n - 1) + fib(n - 2);
  }
  function isEven(n) {
    return n === 0 ? true : isOdd(n - 1);
  }
  function isOdd(n) {
    return n === 0 ? false : isEven(n - 1);
  }
  const add3 = (a, b, c) => a + b + c;
  assert.strictEqual(fib(15), 610);
  assert.strictEqual(isEven(20), true);
  assert.strictEqual(isOdd(21), true);
  assert.strictEqual(add3(10, 20, 30), 60);

  // Missing and extra args on direct static calls (side effects of extra args preserved).
  let extraSide = 0;
  function pair(a, b) { return [a, b]; }
  assert.deepStrictEqual(pair(7), [7, undefined]);
  assert.deepStrictEqual(pair(1, 2, (extraSide = 99)), [1, 2]);
  assert.strictEqual(extraSide, 99);

  // Lexical block and parameter shadowing must override direct static binding.
  {
    let fib = (x) => x * 100;
    assert.strictEqual(fib(4), 400);
  }
  function withParamShadow(fib) {
    return fib(5);
  }
  assert.strictEqual(withParamShadow((x) => x + 10), 15);
  assert.strictEqual(fib(10), 55);
}
testDirectAndShadowing();

// 2. Reassigned function declaration must NOT be statically devirtualized.
function testReassignedFunc() {
  function f(x) { return x + 1; }
  assert.strictEqual(f(10), 11);
  f = (x) => x * 10;
  assert.strictEqual(f(10), 100);
}
testReassignedFunc();

// 3. Lazy-frame GC rooting stress: GC-ref parameters + GC-ref return values across recursive calls.
function testLazyFrameGcRooting() {
  function treeStr(n) {
    if (n <= 1) {
      let s = '';
      for (let i = 0; i < 8; i++) s += 'ab';
      return { tag: s, v: n };
    }
    const l = treeStr(n - 1);
    const r = treeStr(n - 2);
    return { tag: l.tag.slice(0, 8) + r.tag.slice(0, 8), v: l.v + r.v };
  }
  const res = treeStr(11);
  assert.strictEqual(res.tag.length, 16);
  assert.strictEqual(res.v, 89);

  // Lazy-frame function called with object valueOf triggering GC mid-evaluation.
  function fibObj(n) {
    return n <= 1 ? +n : fibObj(n - 1) + fibObj(n - 2);
  }
  let allocs = [];
  const boxed = {
    valueOf() {
      for (let i = 0; i < 100; i++) allocs.push({ i, s: 'gc_' + i });
      allocs = [];
      return 6;
    }
  };
  assert.strictEqual(fibObj(boxed), 8);
}
testLazyFrameGcRooting();

// 4. Stack overflow protection on direct static recursion.
function testStackOverflow() {
  function inf(n) { return inf(n + 1); }
  assert.throws(() => inf(0), RangeError);
}
testStackOverflow();

// 5. Indirect register-ABI calls: closures, wrong-arity fallback, non-callable throws, and evaluation order.
function mkCounter(start) {
  let acc = start;
  return (x) => { acc += x; return acc; };
}
const inc = mkCounter(10);
assert.strictEqual(inc(5), 15);
assert.strictEqual(inc(3), 18);
// Wrong-arity indirect call falls back cleanly to standard ABI thunk.
assert.strictEqual(Number.isNaN(inc()), true);
let extraArgRan = 0;
const inc2 = mkCounter(1);
assert.strictEqual(inc2(4, (extraArgRan = 1)), 5);
assert.strictEqual(extraArgRan, 1);
// Non-callable throws TypeError.
const notFn = 42;
assert.throws(() => notFn(1), TypeError);
// Null member call throws BEFORE evaluating arguments (ECMA-262 order).
let argEvaluated = false;
const nul = null;
assert.throws(() => nul.foo((argEvaluated = true)), TypeError);
assert.strictEqual(argEvaluated, false);

// 6. Class constructors still require `new`; polymorphic fast getters handle throw & self-deletion.
class CtorCheck {
  constructor(x) { this.x = x; }
  get v() {
    if (this.x < 0) throw new RangeError('neg');
    return this.x + 1;
  }
  step(k) { return this.v + k; }
}
assert.throws(() => CtorCheck(1), TypeError);
const objs = [
  new CtorCheck(1),
  { x: 2, a: 1, __proto__: CtorCheck.prototype },
  { b: 2, x: 3, __proto__: CtorCheck.prototype },
  { c: 3, x: -5, __proto__: CtorCheck.prototype },
];
assert.strictEqual(objs[0].step(10), 12);
assert.strictEqual(objs[1].step(10), 13);
assert.strictEqual(objs[2].step(10), 14);
assert.throws(() => objs[3].step(10), RangeError);

// Self-deleting getter on prototype.
const delProto = {
  get boom() {
    delete delProto.boom;
    return 777;
  }
};
const delObj = Object.create(delProto);
assert.strictEqual(delObj.boom, 777);
assert.strictEqual(delObj.boom, undefined);

// 7. `finally { break; }` return override inside fast-reg function.
function fastFinallyBreak(x) {
  while (true) {
    try { return x + 1; } finally { break; }
  }
}
assert.strictEqual(fastFinallyBreak(10), undefined);

// 8. `new.target` isolation when a constructor calls a direct-call helper.
function testNewTargetIsolation() {
  function readNewTarget() { return new.target; }
  function helper(x) { return readNewTarget() === undefined ? x + 1 : -1; }
  function MyCtor(x) {
    this.nt = new.target === MyCtor;
    this.v = helper(x);
  }
  const inst = new MyCtor(41);
  assert.strictEqual(inst.nt, true);
  assert.strictEqual(inst.v, 42);
}
testNewTargetIsolation();

console.log('T5H_FAST_REG_CALL_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5h_fast_reg_abi_direct_calls_and_lazy_frame_invariants failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "T5H_FAST_REG_CALL_OK\n"
    );
}

#[test]
fn track5_fresh_eyes_review_10_findings_regressions() {
    let dir = TempDir::new("shojs_t5rev");
    let script = dir.path().join("t5rev.js");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert');

// Finding 1: negative / +-2^48 const loop initializers must not underflow Int50 or wrap i*i.
function testNegConstLoopStep() {
  const NEG = -281474976710656; // -2^48
  let out = 0;
  for (let i = NEG; i < NEG + 2; i++) {
    for (let j = 0; j < 10; j += i) {
      if (j < -562949953421312) {
        out = j;
        break;
      }
    }
  }
  return out;
}
assert.strictEqual(testNegConstLoopStep(), -844424930131965);

function testNegConstSquareInit() {
  const NEG = -281474976710656;
  for (let i = NEG; i < NEG + 1; i++) {
    for (let j = i * i; j < 10; j++) {
      return j; // must never execute
    }
  }
  return 'SAFE';
}
assert.strictEqual(testNegConstSquareInit(), 'SAFE');

// Finding 2: leaf lazy-frame GC rooting across compiled prototype getters (params and `this`).
class GcGetter {
  constructor(y) { this.y = y; }
  get trigger() {
    for (let i = 0; i < 4000; i++) ({ k: i, s: 'gc_' + i });
    return 1;
  }
  get chained() {
    return this.trigger + this.y;
  }
}
function leafWithFreshArg(c, fresh) {
  return c.trigger + fresh.val;
}
const gInst = new GcGetter(10);
assert.strictEqual(leafWithFreshArg(gInst, { val: 1 }), 2);
for (let i = 0; i < 8; i++) {
  assert.strictEqual(leafWithFreshArg(gInst, { val: 40 + i }), 41 + i);
  assert.strictEqual((new GcGetter(100 + i)).chained, 101 + i);
}

// Finding 3: infinitely recursive leaf getter throws catchable RangeError (no native stack trap).
class InfGetter {
  get a() { return this.a; }
}
assert.throws(() => (new InfGetter()).a, RangeError);

// Finding 5: `const f = () => ...` inside switch preserves TDZ across cases.
function switchConstFnTdz(k) {
  switch (k) {
    case 1:
      const f = () => 42;
      return f();
    case 2:
      return f();
  }
}
assert.strictEqual(switchConstFnTdz(1), 42);
assert.throws(() => switchConstFnTdz(2), ReferenceError);

// Finding 6: Reflect.set invalidates Math, Array.prototype, and String.prototype fast guards.
function callSqrt(x) { return Math.sqrt(x); }
assert.strictEqual(callSqrt(9), 3);
const origSqrt = Math.sqrt;
Reflect.set({}, 'sqrt', () => 999, Math);
assert.strictEqual(callSqrt(9), 999);
Reflect.set({}, 'sqrt', origSqrt, Math);

const origPush = Array.prototype.push;
const rArr = [1];
assert.strictEqual(rArr.push(2), 2);
Reflect.set({}, 'push', () => 888, Array.prototype);
assert.strictEqual(rArr.push(3), 888);
Reflect.set({}, 'push', origPush, Array.prototype);

const origCharCode = String.prototype.charCodeAt;
assert.strictEqual('abc'.charCodeAt(0), 97);
Reflect.set({}, 'charCodeAt', () => 777, String.prototype);
assert.strictEqual('abc'.charCodeAt(0), 777);
Reflect.set({}, 'charCodeAt', origCharCode, String.prototype);

// Finding 7: set_array_element respects frozen Array and boxed String prototypes.
const frozenProto = Object.freeze([10, 20]);
const arrFromFrozen = [];
Object.setPrototypeOf(arrFromFrozen, frozenProto);
assert.throws(() => { arrFromFrozen[0] = 99; }, TypeError);
assert.strictEqual(arrFromFrozen[0], 10);

const strProto = new String('abc');
const arrFromStr = [];
Object.setPrototypeOf(arrFromStr, strProto);
assert.throws(() => { arrFromStr[0] = 'z'; }, TypeError);
assert.strictEqual(arrFromStr[0], 'a');

console.log('T5_REVIEW_10_OK');
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "track5_fresh_eyes_review_10_findings_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "T5_REVIEW_10_OK\n");
}

#[test]
fn large_script_exceeding_1mib_dynamic_wasm_compiles_and_runs() {
    let dir = TempDir::new("shojs_large_dyn");
    let script = dir.path().join("large.js");
    // 500 functions with inline property/array/length fast paths produce >1 MiB
    // of dynamic WASM bytecode (previously rejected with RING_ELIMIT / status -4
    // when DEFAULT_MAX_DYNAMIC_MODULE_BYTES was 1 MiB).
    let mut src = String::with_capacity(64 * 1024);
    for i in 0..500 {
        src.push_str(&format!(
            "function f{i}(a, b) {{ return a.x + b.y + a[0] + b.length + {i}; }}\n"
        ));
    }
    src.push_str("const a = [1, 2]; a.x = 10; const b = [3, 4, 5]; b.y = 20;\n");
    src.push_str("let total = 0;\n");
    for i in 0..500 {
        src.push_str(&format!("total += f{i}(a, b);\n"));
    }
    src.push_str("console.log(total);\n");
    fs::write(&script, src).unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "large_script_exceeding_1mib_dynamic_wasm_compiles_and_runs failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    // Each f_i returns (10 + 20 + 1 + 3 + i) = 34 + i; sum_{i=0..499} (34 + i) = 500*34 + 499*500/2 = 141750.
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "141750\n");
}

#[test]
fn io_phase0_shape_leak_proto_epoch_duplex_close_and_fd_cap_regressions() {
    let dir = TempDir::new("shojs_io_p0");
    let script = dir.path().join("p0.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { Duplex } = require('node:stream');

// 1. Constructing non-prototype subclasses (`new Buffer(...)`) interleaved with
//    multi-property class constructors must not leak uncached Shape chains or OOM.
for (let i = 0; i < 6000; i++) {
  new Duplex();
  Buffer.from('ok');
}

// 2. Real prototype mutation (`Object.setPrototypeOf` on a prototype object) MUST
//    still invalidate prototype-chain ICs.
const grandProtoA = { tag: 'A' };
const grandProtoB = { tag: 'B' };
const midProto = Object.create(grandProtoA);
const leaf = Object.create(midProto);
function readTag(o) { return o.tag; }
assert.strictEqual(readTag(leaf), 'A');
assert.strictEqual(readTag(leaf), 'A');
Object.setPrototypeOf(midProto, grandProtoB);
assert.strictEqual(readTag(leaf), 'B');

// 3. Duplex must not emit `close` when only writable side finishes while readable is open.
const events = [];
const dup = new Duplex({
  read() {},
  write(chunk, enc, cb) { cb(); },
});
dup.on('finish', () => events.push('finish'));
dup.on('end', () => events.push('end'));
dup.on('close', () => events.push('close'));
dup.end('hi');
assert.deepStrictEqual(events, ['finish']);
dup.resume();
dup.push(null);

// 4. Open >256 simultaneous fds (exercises shojs CapTable max_open_fds = 4096).
const fpath = path.join(process.argv[2], 'fdcap.txt');
fs.writeFileSync(fpath, 'x');
const fds = [];
for (let i = 0; i < 300; i++) fds.push(fs.openSync(fpath, 'r'));
assert.strictEqual(fds.length, 300);
for (const fd of fds) fs.closeSync(fd);

// 5. >1600 HTTP keep-alive requests must complete without hitting 64 MiB linear-memory OOM.
(async () => {
  const srv = http.createServer((req, res) => {
    const body = JSON.stringify({ ok: true, url: req.url });
    res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
    res.end(body);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  function reqOnce(i) {
    return new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port, path: '/p/' + i, method: 'GET', headers: { Connection: 'keep-alive' } }, (res) => {
        let n = 0;
        res.on('data', (c) => { n += c.length; });
        res.on('end', () => resolve(n));
      });
      req.on('error', reject);
      req.end();
    });
  }
  let total = 0;
  for (let i = 0; i < 1800; i++) total += await reqOnce(i);
  await new Promise((r) => srv.close(r));
  assert.ok(total > 40000, 'expected > 40000 bytes, got ' + total);
  assert.deepStrictEqual(events, ['finish', 'end', 'close']);
  console.log('IO_PHASE0_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();

    let out = run_shojs(
        &[script.to_str().unwrap(), dir.path().to_str().unwrap()],
        None,
    );
    assert!(
        out.status.success(),
        "io_phase0_shape_leak_proto_epoch_duplex_close_and_fd_cap_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "IO_PHASE0_OK\n");
}

#[test]
fn io_phase2_batched_sqes_buffers_stats_and_backpressure_regressions() {
    let dir = TempDir::new("io-phase2-reg");
    let script = dir.path().join("phase2.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const net = require('node:net');
const path = require('node:path');
const { Writable } = require('node:stream');

const root = process.argv[2];

// 1. Native Buffer.alloc / Buffer.concat / Buffer.prototype.indexOf edge cases.
const a = Buffer.alloc(4, 0x41);
const b = Buffer.from('hello\r\nworld\r\n');
const joined = Buffer.concat([a, b]);
assert.strictEqual(joined.length, 18);
assert.strictEqual(joined.indexOf('\r\n'), 9);
assert.strictEqual(joined.indexOf('\r\n', 10), 16);
assert.strictEqual(joined.indexOf('\r\n', -2), 16);
assert.strictEqual(joined.indexOf(0x77), 11); // 'w'
assert.strictEqual(joined.indexOf(Buffer.from('world')), 11);
assert.strictEqual(joined.indexOf('missing'), -1);
assert.strictEqual(joined.indexOf('', 5), 5);
assert.strictEqual(joined.indexOf('', 999), 18);
assert.strictEqual(Buffer.concat([a, b], 6).toString('ascii'), 'AAAAhe');

// 2. Direct Stats prototype + lazy memoized Date getters + fast readdirSync.
const sub = path.join(root, 'readdir_test');
fs.mkdirSync(sub);
fs.writeFileSync(path.join(sub, 'b.txt'), 'beta');
fs.writeFileSync(path.join(sub, 'a.txt'), 'alpha');
fs.writeFileSync(path.join(sub, 'empty.txt'), '');
fs.writeFileSync(path.join(sub, 'big.bin'), Buffer.alloc(100000, 0x5a));
assert.deepStrictEqual(fs.readdirSync(sub), ['a.txt', 'b.txt', 'big.bin', 'empty.txt']);
const dirents = fs.readdirSync(sub, { withFileTypes: true });
assert.strictEqual(dirents.length, 4);
assert.ok(dirents.every((d) => d.isFile()));
const st = fs.statSync(path.join(sub, 'big.bin'));
assert.ok(st instanceof fs.Stats);
assert.ok(st.isFile());
assert.strictEqual(st.size, 100000);
assert.ok(st.mtime instanceof Date);
assert.strictEqual(st.mtime, st.mtime); // memoized own property on first read
const fd = fs.openSync(path.join(sub, 'a.txt'), 'r');
const fst = fs.fstatSync(fd);
assert.strictEqual(fst.size, 5);
const rdBuf = Buffer.alloc(16);
const nRead = fs.readSync(fd, rdBuf, 2, 10, 0);
assert.strictEqual(nRead, 5);
assert.strictEqual(rdBuf.subarray(2, 7).toString('utf8'), 'alpha');
fs.closeSync(fd);

// 3. Writable backpressure + highWaterMark + drain + O(1) queue over 1200 chunks.
const written = [];
let drained = 0;
const w = new Writable({
  highWaterMark: 32,
  write(chunk, _enc, cb) {
    written.push(chunk.toString('ascii'));
    process.nextTick(cb);
  },
});
w.on('drain', () => { drained++; });
let sawBackpressure = false;
for (let i = 0; i < 64; i++) {
  if (!w.write('x'.repeat(16))) sawBackpressure = true;
}
assert.ok(sawBackpressure);

// 4. Batched async fs.promises.readFile (Buffer, utf8, latin1, empty, >64KiB, ENOENT)
//    + >300 concurrent pending SQEs across TCP sockets.
(async () => {
  await new Promise((r) => w.once('drain', r));
  await new Promise((r) => w.end(r));
  assert.strictEqual(written.length, 64);
  assert.ok(drained >= 1);

  const [bufBig, txtA, emptyBuf, latinB] = await Promise.all([
    fs.promises.readFile(path.join(sub, 'big.bin')),
    fs.promises.readFile(path.join(sub, 'a.txt'), 'utf8'),
    fs.promises.readFile(path.join(sub, 'empty.txt')),
    fs.promises.readFile(path.join(sub, 'b.txt'), 'latin1'),
  ]);
  assert.ok(Buffer.isBuffer(bufBig) && bufBig.length === 100000 && bufBig[99999] === 0x5a);
  assert.strictEqual(txtA, 'alpha');
  assert.ok(Buffer.isBuffer(emptyBuf) && emptyBuf.length === 0);
  assert.strictEqual(latinB, 'beta');

  let enoentOk = false;
  try {
    await fs.promises.readFile(path.join(sub, 'does_not_exist.txt'));
  } catch (e) {
    enoentOk = e.code === 'ENOENT' && typeof e.path === 'string' && e.path.endsWith('does_not_exist.txt');
  }
  assert.ok(enoentOk);

  // Concurrent 120 TCP sockets (>256 concurrent in-flight SQEs under batching) + immediate cancel path.
  const srv = net.createServer((s) => { s.on('data', (d) => s.write(d)); });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const payload = Buffer.alloc(64, 0x33);
  await Promise.all(Array.from({ length: 120 }, () => new Promise((resolve, reject) => {
    const c = net.connect(port, '127.0.0.1', () => c.write(payload));
    let got = 0;
    c.on('data', (d) => {
      got += d.length;
      if (got >= payload.length) { c.destroy(); resolve(); }
    });
    c.on('error', reject);
  })));
  await new Promise((r) => srv.close(r));
  console.log('IO_PHASE2_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();

    let out = run_shojs(
        &[script.to_str().unwrap(), dir.path().to_str().unwrap()],
        None,
    );
    assert!(
        out.status.success(),
        "io_phase2_batched_sqes_buffers_stats_and_backpressure_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "IO_PHASE2_OK\n");
}

#[test]
fn io_phase3_http_native_parser_chunked_writev_and_smuggling_regressions() {
    let dir = TempDir::new("io-phase3-reg");
    let script = dir.path().join("phase3.cjs");
    fs::write(
        &script,
        r#"
'use strict';
const assert = require('node:assert/strict');
const http = require('node:http');
const net = require('node:net');

(async () => {
  // 1. Header validation rejects invalid names/values without regexes.
  const srv = http.createServer((req, res) => {
    if (req.url === '/chunked') {
      res.writeHead(200, { 'Content-Type': 'text/plain', 'Set-Cookie': ['a=1', 'b=2'] });
      for (let i = 0; i < 8; i++) res.write(`chunk-${i};`);
      res.end();
      return;
    }
    if (req.url === '/echo') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = Buffer.concat(chunks);
        res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': body.length });
        res.end(body);
      });
      return;
    }
    assert.throws(() => res.setHeader('Bad Header', 'v'), TypeError);
    assert.throws(() => res.setHeader('X-Ok', 'bad\r\nInject: 1'), TypeError);
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('ok');
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  // 2. Chunked response with cork + _writev coalescing + multi Set-Cookie.
  const chunkRes = await new Promise((resolve, reject) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/chunked' }, (res) => {
      const parts = [];
      res.on('data', (c) => parts.push(c));
      res.on('end', () => resolve({
        status: res.statusCode,
        cookies: res.headers['set-cookie'],
        body: Buffer.concat(parts).toString('utf8'),
      }));
    });
    req.on('error', reject);
  });
  assert.strictEqual(chunkRes.status, 200);
  assert.deepStrictEqual(chunkRes.cookies, ['a=1', 'b=2']);
  assert.strictEqual(chunkRes.body, 'chunk-0;chunk-1;chunk-2;chunk-3;chunk-4;chunk-5;chunk-6;chunk-7;');

  // 3. Raw TCP client tests: smuggling rejection (TE + CL), conflicting duplicate CL,
  //    pipelined requests in one TCP write, and chunked request with extensions + trailers.
  const sendRaw = (wire) => new Promise((resolve, reject) => {
    const s = net.connect(port, '127.0.0.1', () => s.write(wire));
    const chunks = [];
    s.on('data', (c) => chunks.push(c));
    s.on('end', () => resolve(Buffer.concat(chunks).toString('latin1')));
    s.on('error', reject);
  });

  const smuggle = await sendRaw(
    'POST /echo HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n'
  );
  assert.ok(smuggle.startsWith('HTTP/1.1 400 '), 'expected 400 on TE+CL, got: ' + smuggle);

  const dupCl = await sendRaw(
    'POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc'
  );
  assert.ok(dupCl.startsWith('HTTP/1.1 400 '), 'expected 400 on conflicting CL, got: ' + dupCl);

  const chunkedReq = await sendRaw(
    'POST /echo HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n' +
    '5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: done\r\n\r\n'
  );
  assert.ok(chunkedReq.endsWith('\r\n\r\nhello world'), 'chunked req body mismatch: ' + chunkedReq);

  const pipelined = await sendRaw(
    'GET /a HTTP/1.1\r\nHost: localhost\r\n\r\nGET /b HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'
  );
  assert.strictEqual(pipelined.split('HTTP/1.1 200 OK').length - 1, 2);

  // 4. Socket cork/uncork + _writev coalescing preserves exact byte order and callback order.
  const echoSrv = net.createServer((s) => s.on('data', (d) => s.write(d)));
  await new Promise((r) => echoSrv.listen(0, '127.0.0.1', r));
  const echoPort = echoSrv.address().port;
  const cbOrder = [];
  const echoed = await new Promise((resolve, reject) => {
    const c = net.connect(echoPort, '127.0.0.1', () => {
      c.cork();
      c.write('one-', () => cbOrder.push(1));
      c.write('two-', () => cbOrder.push(2));
      c.write('three', () => cbOrder.push(3));
      c.uncork();
    });
    const got = [];
    c.on('data', (d) => {
      got.push(d);
      const total = got.reduce((a, b) => a + b.length, 0);
      if (total >= 13) { c.destroy(); resolve(Buffer.concat(got).toString('ascii')); }
    });
    c.on('error', reject);
  });
  assert.strictEqual(echoed, 'one-two-three');
  assert.deepStrictEqual(cbOrder, [1, 2, 3]);
  await new Promise((r) => echoSrv.close(r));

  await new Promise((r) => srv.close(r));
  console.log('IO_PHASE3_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "io_phase3_http_native_parser_chunked_writev_and_smuggling_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "IO_PHASE3_OK\n");
}

#[test]
fn io_self_review_regressions() {
    let tmp = TempDir::new("io-self-review");
    let big_dir = tmp.path().join("many_files");
    fs::create_dir_all(&big_dir).unwrap();
    for i in 0..300 {
        fs::write(big_dir.join(format!("f_{i:04}.txt")), "x").unwrap();
    }
    let sample_file = tmp.path().join("sample.txt");
    fs::write(&sample_file, "hello-self-review").unwrap();

    let script = tmp.path().join("self_review.cjs");
    fs::write(
        &script,
        format!(
            r#"
const assert = require('node:assert');
const fs = require('node:fs');
const http = require('node:http');
const net = require('node:net');

const SAMPLE = {sample:?};
const BIG_DIR = {big_dir:?};

(async () => {{
  // #2: Timer coexisting with idle async I/O must NOT spin at 100% CPU after an I/O wakeup.
  let ioWoke = false;
  const idleSrv = net.createServer((s) => s.on('data', (d) => s.write(d)));
  await new Promise((r) => idleSrv.listen(0, '127.0.0.1', r));
  const timerStart = Date.now();
  await new Promise((resolve, reject) => {{
    const t = setTimeout(() => resolve(), 80);
    const cli = net.connect(idleSrv.address().port, '127.0.0.1', () => cli.write('ping'));
    cli.on('data', () => {{
      ioWoke = true;
      cli.destroy();
    }});
    cli.on('error', (e) => {{ clearTimeout(t); reject(e); }});
  }});
  assert.strictEqual(ioWoke, true);
  assert.ok(Date.now() - timerStart >= 60, 'timer must fire at due time, not spin/early-exit');
  await new Promise((r) => idleSrv.close(r));

  // #4: Continuous setImmediate loop must NOT starve in-flight async I/O.
  let immTicks = 0;
  let stopImm = false;
  function pumpImm() {{
    if (stopImm) return;
    immTicks++;
    setImmediate(pumpImm);
  }}
  setImmediate(pumpImm);
  const readDuringImm = await fs.promises.readFile(SAMPLE, 'utf8');
  stopImm = true;
  assert.strictEqual(readDuringImm, 'hello-self-review');
  assert.ok(immTicks >= 1, 'setImmediate should have ticked alongside I/O');

  // #3, #5, #7, #10, #11: HTTP framing, removeHeader dedup, smuggling/splitting rejection,
  // and keep-alive reuse when chaining from res.on('end').
  let srvConns = 0;
  const srv = http.createServer((req, res) => {{
    if (req.url === '/explicit-chunked') {{
      res.setHeader('Transfer-Encoding', 'chunked');
      res.end('chunked-via-end');
      return;
    }}
    if (req.url === '/remove-hdr') {{
      res.setHeader('X-Dup', 'first');
      res.removeHeader('X-Dup');
      res.setHeader('X-Dup', 'second');
      res.end('ok');
      return;
    }}
    if (req.url === '/split') {{
      res.statusMessage = 'OK\r\nX-Injected: evil';
      try {{
        res.end('bad');
      }} catch (e) {{
        res.statusMessage = 'OK';
        res.end('CAUGHT:' + e.name);
      }}
      return;
    }}
    if (req.url === '/many-hdrs') {{
      res.end(String(Object.keys(req.headers).length));
      return;
    }}
    if (req.url === '/drain-body') {{
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => res.end(Buffer.concat(chunks)));
      return;
    }}
    res.end('ka:' + req.url);
  }});
  srv.on('connection', () => {{ srvConns++; }});
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  // #3: Explicit Transfer-Encoding: chunked + res.end(body) decodes cleanly.
  const explicitChunked = await new Promise((resolve, reject) => {{
    http.get({{ host: '127.0.0.1', port, path: '/explicit-chunked', headers: {{ Connection: 'close' }} }}, (res) => {{
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    }}).on('error', reject);
  }});
  assert.strictEqual(explicitChunked, 'chunked-via-end');

  // #7: removeHeader + re-setHeader emits the header exactly once on the wire.
  const sendRaw = (wire) => new Promise((resolve, reject) => {{
    const s = net.connect(port, '127.0.0.1', () => s.write(wire));
    const chunks = [];
    s.on('data', (c) => chunks.push(c));
    s.on('end', () => resolve(Buffer.concat(chunks).toString('latin1')));
    s.on('error', reject);
  }});
  const rawRm = await sendRaw('GET /remove-hdr HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n');
  assert.strictEqual(rawRm.split('X-Dup:').length - 1, 1, 'X-Dup must appear once: ' + rawRm);
  assert.ok(rawRm.includes('X-Dup: second\r\n'), 'X-Dup value mismatch: ' + rawRm);

  // ClientRequest.removeHeader + setHeader must also emit once.
  const reqTest = http.request({{ host: '127.0.0.1', port, path: '/remove-hdr', headers: {{ 'X-Cli': 'a', Connection: 'close' }} }});
  reqTest.removeHeader('X-Cli');
  reqTest.setHeader('X-Cli', 'b');
  const cliRmRes = await new Promise((resolve, reject) => {{
    reqTest.on('response', (res) => {{
      res.resume();
      res.on('end', () => resolve(res.statusCode));
    }});
    reqTest.on('error', reject);
    reqTest.end();
  }});
  assert.strictEqual(cliRmRes, 200);

  // #10: Response splitting via statusMessage rejected, and retry still emits valid status line.
  const splitRes = await sendRaw('GET /split HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n');
  assert.ok(splitRes.startsWith('HTTP/1.1 200 OK\r\n'), 'retry after failed head must emit status line: ' + JSON.stringify(splitRes));
  assert.ok(!splitRes.includes('X-Injected:'), 'must not inject header: ' + splitRes);
  assert.ok(splitRes.includes('CAUGHT:TypeError'), 'expected TypeError on statusMessage CRLF: ' + splitRes);

  // #5: RFC 9110/9112 smuggling & malformed header rejections.
  const badReqs = [
    'GET / HTTP/1.1\r\nHost: localhost\r\nContent-Length : 0\r\n\r\n',
    'GET / HTTP/1.1\r\nHost: localhost\r\nGarbageNoColon\r\n\r\n',
    'GET / HTTP/1.1\r\nHost: localhost\r\nX-Bare: a\nb\r\n\r\n',
    'POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked, gzip\r\n\r\n0\r\n\r\n',
    'POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\nContent-Length: 0\r\n\r\n',
  ];
  for (const bad of badReqs) {{
    const resp = await sendRaw(bad);
    assert.ok(resp.startsWith('HTTP/1.1 400 '), 'expected 400 for malformed req, got: ' + JSON.stringify(resp));
  }}

  // #10: Oversized unterminated chunk-size line rejected with 400.
  const hugeChunkLine = await sendRaw(
    'POST /drain-body HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n' + '1'.repeat(70000)
  );
  assert.ok(hugeChunkLine.startsWith('HTTP/1.1 400 '), 'expected 400 on huge chunk header: ' + hugeChunkLine);

  // #11: Chained keep-alive requests from inside res.on('end') reuse the same socket.
  const beforeConns = srvConns;
  await new Promise((resolve, reject) => {{
    let left = 5;
    function next() {{
      http.get({{ host: '127.0.0.1', port, path: '/ka-' + left }}, (res) => {{
        res.resume();
        res.on('end', () => {{
          left--;
          if (left === 0) resolve();
          else next();
        }});
      }}).on('error', reject);
    }}
    next();
  }});
  assert.strictEqual(srvConns - beforeConns, 1, 'chained res.on(end) requests must reuse 1 keep-alive socket');

  // #12: Many directory entries and many HTTP headers (O(1) shadow-stack slots).
  const dirEntries = fs.readdirSync(BIG_DIR);
  assert.strictEqual(dirEntries.length, 300);
  const dirWithTypes = fs.readdirSync(BIG_DIR, {{ withFileTypes: true }});
  assert.strictEqual(dirWithTypes.length, 300);
  let manyHdrsWire = 'GET /many-hdrs HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n';
  for (let i = 0; i < 200; i++) manyHdrsWire += `X-H-${{i}}: v${{i}}\r\n`;
  manyHdrsWire += '\r\n';
  const manyHdrsRes = await sendRaw(manyHdrsWire);
  assert.ok(manyHdrsRes.endsWith('\r\n\r\n202'), 'expected 202 headers, got: ' + manyHdrsRes);

  // #6: Buffer allocation caps throw RangeError (not OOM abort) + coercion safety.
  assert.throws(() => Buffer.alloc(512 * 1024 * 1024), RangeError);
  assert.throws(() => Buffer.concat([Buffer.alloc(1)], 512 * 1024 * 1024), RangeError);
  const hay = Buffer.from('abcdef');
  assert.strictEqual(hay.indexOf('cd', 0, {{ toString() {{ return 'utf8'; }} }}), 2);

  // #13: fs.promises.readFile rejects (never throws synchronously) on bad path/encoding,
  //      and reads non-seekable /proc/self/cmdline cleanly.
  let badPathSyncThrew = false;
  let badPathProm;
  try {{
    badPathProm = fs.promises.readFile(12345);
  }} catch (_) {{
    badPathSyncThrew = true;
  }}
  assert.strictEqual(badPathSyncThrew, false, 'fs.promises.readFile must reject, not throw synchronously');
  await assert.rejects(badPathProm);
  await assert.rejects(fs.promises.readFile(SAMPLE, 'not-a-real-encoding'));
  const cmdline = await fs.promises.readFile('/proc/self/cmdline', 'utf8');
  assert.ok(cmdline.length > 0, 'non-seekable /proc/self/cmdline must read without ESPIPE');

  await new Promise((r) => srv.close(r));
  console.log('IO_SELF_REVIEW_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
            sample = sample_file.to_str().unwrap(),
            big_dir = big_dir.to_str().unwrap(),
        ),
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "io_self_review_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "IO_SELF_REVIEW_OK\n"
    );
}

#[test]
fn external_review_2026_12_18_regressions() {
    let dir = std::env::temp_dir().join(format!("shojs_ext_rev_1218_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let script = dir.join("check.js");
    let exit_child = dir.join("exit_flush_child.js");

    fs::write(
        &exit_child,
        r#"
const net = require('node:net');
const port = Number(process.argv[2]);
const s = net.connect({ host: '127.0.0.1', port }, () => {
  s.write('BYE_BEFORE_EXIT');
  process.exit(0);
});
"#,
    )
    .unwrap();

    fs::write(
        &script,
        format!(
            r#"
const assert = require('node:assert');
const http = require('node:http');
const net = require('node:net');
const cp = require('node:child_process');

(async () => {{
  // #9: Buffer.byteLength and buf.indexOf accept null / empty string as UTF-8.
  assert.strictEqual(Buffer.byteLength('h\u00e9llo', null), 6);
  assert.strictEqual(Buffer.byteLength('h\u00e9llo', ''), 6);
  assert.strictEqual(Buffer.byteLength('abc', undefined), 3);
  const hay = Buffer.from('h\u00e9llo');
  assert.strictEqual(hay.indexOf('\u00e9', 0, null), 1);
  assert.strictEqual(hay.indexOf('\u00e9', 0, ''), 1);

  // #2, #7, #8: HTTP buffer-reuse isolation, Latin1 headers & >0xFF rejection,
  // and failed head retry preserving status line.
  const srv = http.createServer((req, res) => {{
    if (req.url === '/reuse') {{
      res.setHeader('Content-Length', '12');
      res.setHeader('Connection', 'close');
      const shared = Buffer.alloc(4);
      shared.fill('A');
      res.write(shared);
      shared.fill('B');
      res.write(shared);
      shared.fill('C');
      res.write(shared);
      res.end();
      return;
    }}
    if (req.url === '/echo-body') {{
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {{
        res.setHeader('Connection', 'close');
        res.end(Buffer.concat(chunks));
      }});
      return;
    }}
    if (req.url === '/latin1') {{
      res.setHeader('X-File', 'caf\u00e9.txt');
      res.setHeader('Connection', 'close');
      res.end('ok');
      return;
    }}
    if (req.url === '/bad-unicode') {{
      res.setHeader('X-Bad', 'hello\u2603');
      let threw = false;
      try {{
        res.end('fail');
      }} catch (e) {{
        threw = (e instanceof TypeError);
      }}
      assert.strictEqual(threw, true);
      assert.strictEqual(res.headersSent, false);
      res.removeHeader('X-Bad');
      res.setHeader('Connection', 'close');
      res.end('RECOVERED');
      return;
    }}
    res.end('404');
  }});
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const sendRawBytes = (raw) => new Promise((resolve, reject) => {{
    const s = net.connect({{ host: '127.0.0.1', port }}, () => s.write(raw));
    const chunks = [];
    s.on('data', (c) => chunks.push(c));
    s.on('end', () => resolve(Buffer.concat(chunks)));
    s.on('error', reject);
  }});

  // #2a: ServerResponse Content-Length reused Buffer must send AAAABBBBCCCC.
  const reuseWire = (await sendRawBytes('GET /reuse HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')).toString('latin1');
  assert.ok(reuseWire.endsWith('\r\n\r\nAAAABBBBCCCC'), 'expected AAAABBBBCCCC, got: ' + JSON.stringify(reuseWire));

  // #2b: ClientRequest reused Buffer must send 11112222.
  const cliBody = await new Promise((resolve, reject) => {{
    const req = http.request({{ host: '127.0.0.1', port, method: 'POST', path: '/echo-body' }}, (res) => {{
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    }});
    req.on('error', reject);
    const shared = Buffer.alloc(4);
    shared.fill('1');
    req.write(shared);
    shared.fill('2');
    req.write(shared);
    req.end();
  }});
  assert.strictEqual(cliBody, '11112222');

  // #7: Non-ASCII Latin1 header encodes as 0xE9 (not UTF-8 0xC3 0xA9), and >0xFF throws TypeError.
  const latin1Raw = await sendRawBytes('GET /latin1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n');
  assert.ok(latin1Raw.indexOf(Buffer.from([0x63, 0x61, 0x66, 0xe9, 0x2e, 0x74, 0x78, 0x74])) !== -1, 'expected raw latin1 byte 0xE9');
  assert.strictEqual(latin1Raw.indexOf(Buffer.from([0xc3, 0xa9])), -1, 'must not UTF-8 encode HTTP header');

  // #8: Failed head due to >0xFF char leaves headersSent=false and retry emits full HTTP head.
  const recovWire = (await sendRawBytes('GET /bad-unicode HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')).toString('latin1');
  assert.ok(recovWire.startsWith('HTTP/1.1 200 OK\r\n'), 'recovered response must include HTTP status line: ' + JSON.stringify(recovWire));
  assert.ok(recovWire.endsWith('\r\n\r\nRECOVERED'));

  // #4: Socket _recvSize grows to 64 KiB on >=16 KiB read and shrinks back to 16 KiB on small read.
  let observedGrow = 0;
  let observedShrink = 0;
  const tcpSrv = net.createServer((sock) => {{
    let step = 0;
    let acc = 0;
    sock.on('data', (chunk) => {{
      if (step === 0) {{
        acc += chunk.length;
        if (sock._recvSize === 65536) observedGrow = 65536;
        if (acc >= 48 * 1024) {{
          step = 1;
          sock.write('GO_SMALL');
        }}
      }} else {{
        observedShrink = sock._recvSize;
        sock.end('DONE');
      }}
    }});
  }});
  await new Promise((r) => tcpSrv.listen(0, '127.0.0.1', r));
  const tcpPort = tcpSrv.address().port;
  await new Promise((resolve, reject) => {{
    const cli = net.connect({{ host: '127.0.0.1', port: tcpPort }}, () => {{
      cli.write(Buffer.alloc(48 * 1024, 0x58));
    }});
    cli.on('data', (d) => {{
      const s = d.toString();
      if (s.includes('GO_SMALL')) cli.write('hi');
    }});
    cli.on('end', resolve);
    cli.on('error', reject);
  }});
  assert.strictEqual(observedGrow, 65536, 'expected _recvSize to grow to 65536 on bulk traffic');
  assert.strictEqual(observedShrink, 16384, 'expected _recvSize to shrink back to 16384 on small traffic');
  await new Promise((r) => tcpSrv.close(r));

  // #3: Data written immediately before process.exit(0) is flushed to peer.
  let exitMsg = '';
  const exitSrv = net.createServer((sock) => {{
    sock.on('data', (d) => {{ exitMsg += d.toString(); }});
  }});
  await new Promise((r) => exitSrv.listen(0, '127.0.0.1', r));
  const exitPort = exitSrv.address().port;
  const child = cp.spawn(process.execPath, [{exit_child:?}, String(exitPort)]);
  await new Promise((resolve, reject) => {{
    child.on('exit', (code) => code === 0 ? resolve() : reject(new Error('child exit ' + code)));
    child.on('error', reject);
  }});
  await new Promise((r) => setTimeout(r, 30));
  assert.strictEqual(exitMsg, 'BYE_BEFORE_EXIT');
  await new Promise((r) => exitSrv.close(r));

  await new Promise((r) => srv.close(r));
  console.log('EXT_REV_1218_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
            exit_child = exit_child.to_str().unwrap(),
        ),
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "external_review_2026_12_18_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "EXT_REV_1218_OK\n");
}

#[test]
fn layer_b_http_security_and_opts_snapshot_regressions() {
    let dir = std::env::temp_dir().join(format!("shojs_layer_b_http_sec_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let script = dir.join("test.js");
    fs::write(
        &script,
        r#"
const assert = require('node:assert');
const http = require('node:http');
const net = require('node:net');

(async () => {
  // 1. Synthesized Host header with CRLF must be rejected (Finding #15).
  assert.throws(() => {
    http.request({ host: '127.0.0.1\r\nX-Injected: 1', port: 80, path: '/' });
  }, TypeError);

  // 2. Duplicate Transfer-Encoding: chunked on a request must be rejected with 400 (Finding #6).
  let reqCount = 0;
  const srv = http.createServer((req, res) => {
    reqCount++;
    res.end('ok:' + req.url);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const rawResp = await new Promise((resolve, reject) => {
    let buf = '';
    const sock = net.connect(port, '127.0.0.1', () => {
      sock.write(
        'POST /smuggle HTTP/1.1\r\nHost: 127.0.0.1\r\n' +
        'Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n'
      );
    });
    sock.on('data', (d) => { buf += d.toString(); });
    sock.on('end', () => resolve(buf));
    sock.on('error', reject);
  });
  assert.ok(rawResp.startsWith('HTTP/1.1 400'), 'expected 400 for duplicate chunked TE, got: ' + rawResp);
  assert.strictEqual(reqCount, 0);

  // 3. Request with > 2000 headers must be rejected with 400 (Finding #6 DoS cap).
  const manyHeaders = 'GET /many HTTP/1.1\r\nHost: 127.0.0.1\r\n' +
    Array.from({ length: 2005 }, (_, i) => `X-H${i}: 1\r\n`).join('') + '\r\n';
  const manyResp = await new Promise((resolve, reject) => {
    let buf = '';
    const sock = net.connect(port, '127.0.0.1', () => { sock.write(manyHeaders); });
    sock.on('data', (d) => { buf += d.toString(); });
    sock.on('end', () => resolve(buf));
    sock.on('error', reject);
  });
  assert.ok(manyResp.startsWith('HTTP/1.1 400'), 'expected 400 for >2000 headers, got: ' + manyResp);
  assert.strictEqual(reqCount, 0);

  // 4. Caller mutating `opts` after `http.request(opts)` must not alter snapshotted request (Finding #8).
  const sharedOpts = { hostname: '127.0.0.1', port, path: '/first', agent: false };
  const req = http.request(sharedOpts);
  sharedOpts.agent = undefined;
  sharedOpts.family = 6;
  sharedOpts.lookup = () => { throw new Error('mutated lookup must not run'); };
  const body = await new Promise((resolve, reject) => {
    req.on('response', (res) => {
      let b = '';
      res.on('data', (c) => { b += c.toString(); });
      res.on('end', () => resolve(b));
    });
    req.on('error', reject);
    req.end();
  });
  assert.strictEqual(body, 'ok:/first');

  // 5. Mutated Array header value containing CRLF must be rejected in b_http_format_head fallback.
  await assert.rejects(async () => {
    const arrVal = ['ok'];
    const badReq = http.request({ hostname: '127.0.0.1', port, path: '/hdr-split', agent: false });
    badReq.setHeader('X-Mutated', arrVal);
    arrVal[0] = 'ok\r\nX-Injected: 1';
    await new Promise((resolve, reject) => {
      badReq.on('error', reject);
      badReq.on('response', resolve);
      badReq.end();
    });
  }, TypeError);

  await new Promise((r) => srv.close(r));
  console.log('LAYER_B_HTTP_SEC_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "layer_b_http_security_and_opts_snapshot_regressions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "LAYER_B_HTTP_SEC_OK\n"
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

#[test]
fn https_keepalive_pooling_trust_isolation_and_single_worker_terminate() {
    let script = r#"
const assert = require('node:assert/strict');
const https = require('node:https');
const { Worker } = require('node:worker_threads');

const TEST_CA = `-----BEGIN CERTIFICATE-----
MIIBjTCCATOgAwIBAgIUMF7CsE9ZbWeWQlXaekMpwMlDrjAwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJU2hvVGVzdENBMFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEV0onoVwTr1T7wt3qD1v+phBE7KEWVFMs2sQPfBWptKaV1WwaEWWRnJte
sTZHsmL8JMRYKAs+fFpxqSriwUpLEqNjMGEwHQYDVR0OBBYEFHWWOv097MLYNcvs
iu5zfk0aNSnjMB8GA1UdIwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMA8GA1Ud
EwEB/wQFMAMBAf8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIGx3
S/W8F/H5T4PR6aJ3jn2qva8dxa1dfs0psQb88JCKAiEAulJEn/z6XAcBpC/yJ47y
XCyH+77dqdO847SwamOOvAE=
-----END CERTIFICATE-----`;
const TEST_CERT = `-----BEGIN CERTIFICATE-----
MIIBvDCCAWOgAwIBAgIUGRVsNCfoE2+SUUsqPHQrI8+j1kgwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx
MTExNFowFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEiEotJ0DBLuGh8nl8Y+nFfKgLFaRfM1onnL/mTvwGm6B4HKLsAXkqYzus
gkj5KY0+3It2DJpXo55wResIzDlzlKOBkjCBjzAMBgNVHRMBAf8EAjAAMA4GA1Ud
DwEB/wQEAwIHgDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREEEzARgglsb2Nh
bGhvc3SHBH8AAAEwHQYDVR0OBBYEFEqgLX2pNDCTga1dK0TA8F3uzCpqMB8GA1Ud
IwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMAoGCCqGSM49BAMCA0cAMEQCID2L
Q1Ur/Kbyh+fsiM4kHvwe+spqSARlclMtItZrO+RFAiBHk0+XaSt/L428OYDPIE4C
qREolDAzWDO3ADk+YNLNaA==
-----END CERTIFICATE-----`;
const TEST_KEY = `-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgNOIpTCrjAubTZQYT
AENxkNaPhGvbk5dIkZqU5y0IjcGhRANCAASISi0nQMEu4aHyeXxj6cV8qAsVpF8z
Wiecv+ZO/AaboHgcouwBeSpjO6yCSPkpjT7ci3YMmlejnnBF6wjMOXOU
-----END PRIVATE KEY-----`;

function doReq(opts) {
  return new Promise((resolve, reject) => {
    const req = https.request(opts, (res) => {
      let body = '';
      res.on('data', (c) => { body += c.toString('utf8'); });
      res.on('end', () => resolve({ status: res.statusCode, body, sock: res.socket }));
    });
    req.on('error', reject);
    req.end();
  });
}

(async () => {
  let serverConns = 0;
  const srv = https.createServer({ cert: TEST_CERT, key: TEST_KEY }, (req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('ok:' + req.url);
  });
  srv.on('secureConnection', () => { serverConns++; });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  // 1. Agent-scoped HTTPS keep-alive reuses the exact same TLSSocket and inherits `ca`.
  const agent = new https.Agent({ keepAlive: true, ca: TEST_CA });
  const r1 = await doReq({ host: '127.0.0.1', port, servername: 'localhost', agent, path: '/1' });
  const r2 = await doReq({ host: '127.0.0.1', port, servername: 'localhost', agent, path: '/2' });
  assert.strictEqual(r1.body, 'ok:/1');
  assert.strictEqual(r2.body, 'ok:/2');
  assert.strictEqual(r1.sock, r2.sock, 'HTTPS keep-alive must reuse pooled TLSSocket');
  assert.strictEqual(serverConns, 1, 'server should observe only 1 TLS handshake for reused socket');
  agent.destroy();

  // 2. Trust isolation: a pooled `rejectUnauthorized: false` socket must NEVER be
  //    reused by a subsequent `rejectUnauthorized: true` request without a matching CA.
  const u1 = await doReq({ host: '127.0.0.1', port, servername: 'localhost', rejectUnauthorized: false, path: '/unauth' });
  assert.strictEqual(u1.body, 'ok:/unauth');
  let rejected = false;
  try {
    await doReq({ host: '127.0.0.1', port, servername: 'localhost', rejectUnauthorized: true, path: '/must-fail' });
  } catch (_) {
    rejected = true;
  }
  assert.strictEqual(rejected, true, 'verified HTTPS request must never reuse unverified pooled socket');

  // 3. `worker.terminate()` on `--workers 1` must never deadlock inline OP_IPC_CALL.
  const w = new Worker('setInterval(() => {}, 1000);', { eval: true });
  const code = await w.terminate();
  assert.strictEqual(typeof code, 'number');

  await new Promise((r) => srv.close(r));
  console.log('HTTPS_POOL_AND_TERM_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#;

    let out = run_shojs(&["--workers", "1", "-e", script], None);
    assert!(
        out.status.success(),
        "https_keepalive_pooling_trust_isolation_and_single_worker_terminate failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "HTTPS_POOL_AND_TERM_OK"
    );
}

#[test]
fn http_fast_headers_event_emitter_transitions_and_iterative_writable_flush() {
    let script = r#"
const assert = require('node:assert/strict');
const EventEmitter = require('node:events');
const http = require('node:http');
const { Writable } = require('node:stream');

// 1. EventEmitter single -> multi -> single -> empty listener transitions & once().
const ee = new EventEmitter();
const log = [];
assert.deepStrictEqual(ee.listeners('x'), []);
assert.strictEqual(ee.listenerCount('x'), 0);
assert.strictEqual(ee.emit('x'), false);
const f1 = (a, b) => log.push(['f1', a, b]);
const f2 = (a, b) => log.push(['f2', a, b]);
const f3 = (a) => log.push(['f3', a]);
ee.on('x', f1);
assert.strictEqual(ee.listenerCount('x'), 1);
ee.emit('x', 1, 2);
ee.once('x', f3);
assert.strictEqual(ee.listenerCount('x'), 2);
assert.deepStrictEqual(ee.listeners('x'), [f1, f3]);
ee.emit('x', 3, 4);
assert.strictEqual(ee.listenerCount('x'), 1);
ee.prependListener('x', f2);
ee.emit('x', 5, 6);
ee.off('x', f1);
ee.off('x', f2);
assert.strictEqual(ee.listenerCount('x'), 0);
assert.deepStrictEqual(log, [
  ['f1', 1, 2],
  ['f1', 3, 4],
  ['f3', 3],
  ['f2', 5, 6],
  ['f1', 5, 6],
]);

// 2. Iterative Writable._flushPending handles 2000 synchronous corked writes without stack overflow.
let flushed = 0;
const w = new Writable({
  write(_chunk, _enc, cb) { flushed++; cb(); },
});
w.cork();
for (let i = 0; i < 2000; i++) w.write('a');
w.uncork();
assert.strictEqual(flushed, 2000);

// 3. HTTP fast-path header collector: case-insensitive dedup, getter fallback, and sync validation.
(async () => {
  const srv = http.createServer((req, res) => {
    if (req.url === '/dedup') {
      res.writeHead(200, { 'X-Test': 'first', 'x-test': 'second', 'Content-Length': 2 });
      assert.strictEqual(res.getHeader('x-test'), 'second');
      res.end('ok');
    } else if (req.url === '/getter') {
      const hdrs = {};
      Object.defineProperty(hdrs, 'X-Dyn', { enumerable: true, get: () => 'from-getter' });
      res.writeHead(200, hdrs);
      res.end('dyn');
    } else if (req.url === '/bad') {
      let threw = false;
      try { res.writeHead(200, { 'Bad\r\nName': 'x' }); } catch (_) { threw = true; }
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end(threw ? 'rejected' : 'missed');
    }
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const get = (path, headers) => new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path, headers }, (res) => {
      let body = '';
      res.on('data', (c) => { body += c.toString('utf8'); });
      res.on('end', () => resolve({ headers: res.headers, body }));
    });
    req.on('error', reject);
    req.end();
  });

  const r1 = await get('/dedup', { 'X-Req': 'a', 'x-req': 'b' });
  assert.strictEqual(r1.body, 'ok');
  assert.strictEqual(r1.headers['x-test'], 'second');

  const r2 = await get('/getter');
  assert.strictEqual(r2.body, 'dyn');
  assert.strictEqual(r2.headers['x-dyn'], 'from-getter');

  const r3 = await get('/bad');
  assert.strictEqual(r3.body, 'rejected');

  assert.throws(() => http.request({ host: '127.0.0.1', port, path: '/', headers: { 'X-Ok': 'bad\r\nval' } }));

  await new Promise((r) => srv.close(r));
  console.log('PHASE4_HTTP_STREAM_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#;

    let out = run_shojs(&["-e", script], None);
    assert!(
        out.status.success(),
        "http_fast_headers_event_emitter_transitions_and_iterative_writable_flush failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "PHASE4_HTTP_STREAM_OK"
    );
}

#[test]
fn audit_hardening_global_agent_pool_ee_writable_and_header_types() {
    let script = r#"
const assert = require('node:assert/strict');
const EventEmitter = require('node:events');
const http = require('node:http');
const { Writable } = require('node:stream');

// 1. EventEmitter 'newListener' calling removeAllListeners() must not drop the listener being added.
for (const method of ['addListener', 'prependListener']) {
  const ee = new EventEmitter();
  let calls = 0;
  ee.on('newListener', (ev) => {
    if (ev === 'target') ee.removeAllListeners();
  });
  ee[method]('target', () => { calls++; });
  ee.emit('target');
  assert.strictEqual(calls, 1, `${method} must survive removeAllListeners() in newListener`);
}

// 2. Writable write() hitting HWM followed immediately by end() must emit 'finish' and NOT 'drain' after 'finish'.
const events = [];
const w = new Writable({
  highWaterMark: 4,
  write(_chunk, _enc, cb) {
    setTimeout(cb, 5);
  },
});
w.on('drain', () => events.push('drain'));
w.on('finish', () => events.push('finish'));
assert.strictEqual(w.write('12345678'), false);
w.end();

// 3. http.globalAgent.destroy(), idle half-closed socket eviction, and fast-path Content-Length string type.
(async () => {
  await new Promise((r) => w.once('finish', r));
  await new Promise((r) => setTimeout(r, 20));
  assert.deepStrictEqual(events, ['finish']);

  let serverConns = 0;
  let lastServerSock = null;
  let clType = null;
  const srv = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('ok');
    clType = typeof res.getHeader('content-length');
  });
  srv.on('connection', (s) => {
    serverConns++;
    lastServerSock = s;
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const doGet = () => new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path: '/' }, (res) => {
      let body = '';
      res.on('data', (c) => { body += c.toString('utf8'); });
      res.on('end', () => resolve(body));
    });
    req.on('error', reject);
    req.end();
  });

  // Two default requests reuse one pooled connection via http.globalAgent.
  assert.strictEqual(await doGet(), 'ok');
  assert.strictEqual(clType, 'string');
  assert.strictEqual(await doGet(), 'ok');
  assert.strictEqual(serverConns, 1);

  // http.globalAgent.destroy() must close the default pooled socket so the next request opens conn #2.
  http.globalAgent.destroy();
  assert.strictEqual(await doGet(), 'ok');
  assert.strictEqual(serverConns, 2);

  // Server closing an idle pooled socket must evict & destroy it cleanly so the next request opens conn #3.
  lastServerSock.end();
  await new Promise((r) => setTimeout(r, 25));
  assert.strictEqual(await doGet(), 'ok');
  assert.strictEqual(serverConns, 3);

  http.globalAgent.destroy();
  await new Promise((r) => srv.close(r));
  console.log('AUDIT_HARDENING_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"#;

    let out = run_shojs(&["-e", script], None);
    assert!(
        out.status.success(),
        "audit_hardening_global_agent_pool_ee_writable_and_header_types failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "AUDIT_HARDENING_OK"
    );
}

fn push_wasm_leb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_wasm_sec(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_wasm_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_wasm_str(out: &mut Vec<u8>, s: &str) {
    push_wasm_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Builds a minimal WASI 0.1 binary that writes `"SHO_WASI_CLI\n"` to stdout
/// (fd 1), checks `fd_prestat_get(3)` if `check_preopen`, and exits with `exit_code`.
fn build_minimal_wasi_preview1_wasm(exit_code: u32) -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type section:
    //   0: (i32, i32, i32, i32) -> (i32)  [fd_write]
    //   1: (i32) -> ()                    [proc_exit]
    //   2: (i32, i32) -> (i32)            [fd_prestat_get]
    //   3: () -> ()                       [_start]
    let types = [
        4, // 4 types
        0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f, // 0
        0x60, 1, 0x7f, 0, // 1
        0x60, 2, 0x7f, 0x7f, 1, 0x7f, // 2
        0x60, 0, 0, // 3
    ];
    push_wasm_sec(&mut m, 1, &types);

    // Import section: fd_write (0), proc_exit (1), fd_prestat_get (2)
    let mut imps = vec![3];
    for &(name, tidx) in &[
        ("fd_write", 0u8),
        ("proc_exit", 1u8),
        ("fd_prestat_get", 2u8),
    ] {
        push_wasm_str(&mut imps, "wasi_snapshot_preview1");
        push_wasm_str(&mut imps, name);
        imps.push(0x00);
        imps.push(tidx);
    }
    push_wasm_sec(&mut m, 2, &imps);

    // Function section: func 3 has type 3
    push_wasm_sec(&mut m, 3, &[1, 3]);
    // Memory section: 1 page
    push_wasm_sec(&mut m, 5, &[1, 0x00, 1]);
    // Export section: "memory" (mem 0), "_start" (func 3)
    let mut exps = vec![2];
    push_wasm_str(&mut exps, "memory");
    exps.extend_from_slice(&[0x02, 0]);
    push_wasm_str(&mut exps, "_start");
    exps.extend_from_slice(&[0x00, 3]);
    push_wasm_sec(&mut m, 7, &exps);

    // Code section: write iov [0x100, 13] to fd 1, call fd_prestat_get(3, 0x200), call proc_exit(exit_code + prestat_err).
    let mut body = vec![0]; // 0 locals
    // i32.store (0x00) 0x100
    body.extend_from_slice(&[0x41, 0x00, 0x41, 0x80, 0x02, 0x36, 0x02, 0x00]); // mem[0] = 0x100
    body.extend_from_slice(&[0x41, 0x04, 0x41, 13, 0x36, 0x02, 0x00]); // mem[4] = 13
    // call fd_write(1, 0, 1, 8); drop
    body.extend_from_slice(&[0x41, 1, 0x41, 0, 0x41, 1, 0x41, 8, 0x10, 0, 0x1a]);
    // call proc_exit(exit_code + fd_prestat_get(3, 0x20))
    body.push(0x41);
    push_wasm_leb(&mut body, exit_code);
    body.extend_from_slice(&[0x41, 3, 0x41, 0x20, 0x10, 2, 0x6a, 0x10, 1]);
    body.push(0x0b); // end
    let mut code = vec![1];
    push_wasm_leb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_wasm_sec(&mut m, 10, &code);

    // Data section: "SHO_WASI_CLI\n" at offset 0x100
    let msg = b"SHO_WASI_CLI\n";
    let mut data = vec![1, 0x00, 0x41, 0x80, 0x02, 0x0b];
    push_wasm_leb(&mut data, msg.len() as u32);
    data.extend_from_slice(msg);
    push_wasm_sec(&mut m, 11, &data);
    m
}

/// Builds a minimal Component Model binary calling `wasi:cli/stdout@0.2.0::get-stdout`,
/// `wasi:io/streams@0.2.0::[method]output-stream.blocking-write-and-flush`, and
/// `wasi:cli/exit@0.2.0::exit-with-code(11)`.
fn build_minimal_component_wasm() -> Vec<u8> {
    // Core module 0: memory (1 page)
    let mut mem_mod = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_wasm_sec(&mut mem_mod, 5, &[1, 0x00, 1]);
    let mut mexp = vec![1];
    push_wasm_str(&mut mexp, "memory");
    mexp.extend_from_slice(&[0x02, 0]);
    push_wasm_sec(&mut mem_mod, 7, &mexp);

    // Core module 1: imports memory + get-stdout + write-flush + exit-with-code, exports run() -> i32
    let mut main_mod = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let types = [
        3, // 3 types
        0x60, 0, 1, 0x7f, // 0: () -> i32
        0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 0, // 1: (i32, i32, i32, i32) -> ()
        0x60, 1, 0x7f, 0, // 2: (i32) -> ()
    ];
    push_wasm_sec(&mut main_mod, 1, &types);
    let mut imps = vec![4];
    push_wasm_str(&mut imps, "mem");
    push_wasm_str(&mut imps, "memory");
    imps.extend_from_slice(&[0x02, 0x00, 1]);
    push_wasm_str(&mut imps, "stdout");
    push_wasm_str(&mut imps, "get-stdout");
    imps.extend_from_slice(&[0x00, 0]);
    push_wasm_str(&mut imps, "streams");
    push_wasm_str(&mut imps, "write");
    imps.extend_from_slice(&[0x00, 1]);
    push_wasm_str(&mut imps, "exit");
    push_wasm_str(&mut imps, "exit-with-code");
    imps.extend_from_slice(&[0x00, 2]);
    push_wasm_sec(&mut main_mod, 2, &imps);
    push_wasm_sec(&mut main_mod, 3, &[1, 0]); // func 3: () -> i32
    let mut exps = vec![1];
    push_wasm_str(&mut exps, "run");
    exps.extend_from_slice(&[0x00, 3]);
    push_wasm_sec(&mut main_mod, 7, &exps);
    // Body: write(get_stdout(), 0x100, 13, 0x200); exit(11); return 0
    let body: &[u8] = &[
        0, // 0 locals
        0x10, 0, // call get-stdout
        0x41, 0x80, 0x02, // 0x100
        0x41, 13, // len=13
        0x41, 0x80, 0x04, // retptr=0x200
        0x10, 1, // call write
        0x41, 11, // code=11
        0x10, 2, // call exit-with-code
        0x41, 0, // return 0
        0x0b,
    ];
    let mut code = vec![1];
    push_wasm_leb(&mut code, body.len() as u32);
    code.extend_from_slice(body);
    push_wasm_sec(&mut main_mod, 10, &code);
    let msg = b"SHO_COMP_CLI\n";
    let mut data = vec![1, 0x00, 0x41, 0x80, 0x02, 0x0b];
    push_wasm_leb(&mut data, msg.len() as u32);
    data.extend_from_slice(msg);
    push_wasm_sec(&mut main_mod, 11, &data);

    // Assemble Component binary.
    let mut comp = shoken::component::COMPONENT_PREAMBLE.to_vec();
    push_wasm_sec(&mut comp, 1, &mem_mod); // core mod 0
    push_wasm_sec(&mut comp, 1, &main_mod); // core mod 1
    push_wasm_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // ci 0 = instantiate mod 0

    // Core memory 0 = ci 0 :: "memory"
    let mut a0 = vec![1, 0x00, 0x02, 0x01, 0];
    push_wasm_str(&mut a0, "memory");
    push_wasm_sec(&mut comp, 6, &a0);

    // Types: 0 = instance {}, 1 = result<_, _>, 2 = func() -> type 1
    push_wasm_sec(
        &mut comp,
        7,
        &[3, 0x42, 0, 0x6a, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01],
    );

    // Imports: instances 0, 1, 2
    let mut cimps = vec![3];
    for iface in [
        "wasi:cli/stdout@0.2.0",
        "wasi:io/streams@0.2.0",
        "wasi:cli/exit@0.2.0",
    ] {
        cimps.push(0x01);
        push_wasm_str(&mut cimps, iface);
        cimps.extend_from_slice(&[0x05, 0]);
    }
    push_wasm_sec(&mut comp, 10, &cimps);

    // Func aliases 0, 1, 2
    let mut a1 = vec![3];
    for &(inst, name) in &[
        (0u8, "get-stdout"),
        (1u8, "[method]output-stream.blocking-write-and-flush"),
        (2u8, "exit-with-code"),
    ] {
        a1.extend_from_slice(&[0x01, 0x00, inst]);
        push_wasm_str(&mut a1, name);
    }
    push_wasm_sec(&mut comp, 6, &a1);

    // Canons: lower funcs 0, 1, 2 with memory 0 -> core funcs 0, 1, 2
    let canons = [
        3, 0x01, 0x00, 0, 1, 0x03, 0, 0x01, 0x00, 1, 1, 0x03, 0, 0x01, 0x00, 2, 1, 0x03, 0,
    ];
    push_wasm_sec(&mut comp, 8, &canons);

    // Core instances 1..=3 (FromExports) + 4 (instantiate mod 1)
    let mut cis = vec![4];
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "get-stdout");
    cis.extend_from_slice(&[0x00, 0]);
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "write");
    cis.extend_from_slice(&[0x00, 1]);
    cis.extend_from_slice(&[0x01, 1]);
    push_wasm_str(&mut cis, "exit-with-code");
    cis.extend_from_slice(&[0x00, 2]);
    cis.extend_from_slice(&[0x00, 1, 4]); // instantiate mod 1 with 4 args
    for &(arg_name, ci) in &[("mem", 0u8), ("stdout", 1), ("streams", 2), ("exit", 3)] {
        push_wasm_str(&mut cis, arg_name);
        cis.extend_from_slice(&[0x12, ci]);
    }
    push_wasm_sec(&mut comp, 2, &cis);

    // Core func 3 = ci 4 :: "run"
    let mut a2 = vec![1, 0x00, 0x00, 0x01, 4];
    push_wasm_str(&mut a2, "run");
    push_wasm_sec(&mut comp, 6, &a2);

    // Canon lift core func 3 as type 2 -> component func 3
    push_wasm_sec(&mut comp, 8, &[1, 0x00, 0x00, 3, 0, 2]);

    // Component instance 3 = FromExports { "run" => func 3 }
    let mut cinst = vec![1, 0x01, 1, 0x00];
    push_wasm_str(&mut cinst, "run");
    cinst.extend_from_slice(&[0x01, 3]);
    push_wasm_sec(&mut comp, 5, &cinst);

    // Export "wasi:cli/run@0.2.0" = instance 3
    let mut cexps = vec![1, 0x01];
    push_wasm_str(&mut cexps, "wasi:cli/run@0.2.0");
    cexps.extend_from_slice(&[0x05, 3, 0x00]);
    push_wasm_sec(&mut comp, 11, &cexps);
    comp
}

#[test]
fn shojs_runs_wasi_preview1_and_component_binaries_with_dir_and_sandbox() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_wasi_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let work = dir.join("work");
    fs::create_dir_all(&work).unwrap();
    let p1_path = dir.join("hello_p1.wasm");
    let comp_path = dir.join("hello_comp.wasm");
    fs::write(&p1_path, build_minimal_wasi_preview1_wasm(9)).unwrap();
    fs::write(&comp_path, build_minimal_component_wasm()).unwrap();

    // 1. WASI 0.1 auto-detection + `--dir HOST::GUEST` + exit code 9 (fd_prestat_get(3) == 0).
    let dir_arg = format!("{}::/work", work.display());
    let out1 = run_shojs(&["--dir", &dir_arg, p1_path.to_str().unwrap()], None);
    assert_eq!(
        out1.status.code(),
        Some(9),
        "WASI 0.1 CLI run failed: stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out1.stdout), "SHO_WASI_CLI\n");

    // 2. `--deny-all` without `--allow-read`/`--allow-write` must reject `--dir`.
    let out2 = run_shojs(
        &["--deny-all", "--dir", &dir_arg, p1_path.to_str().unwrap()],
        None,
    );
    assert!(!out2.status.success());
    assert!(
        String::from_utf8_lossy(&out2.stderr).contains("--dir denied"),
        "expected --dir denial, got: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // 3. `--deny-all --allow-read=<work> --dir <work>::/work` succeeds with RO preopen.
    let allow_r = format!("--allow-read={}", work.display());
    let out3 = run_shojs(
        &[
            "--deny-all",
            &allow_r,
            "--dir",
            &dir_arg,
            p1_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(out3.status.code(), Some(9));
    assert_eq!(String::from_utf8_lossy(&out3.stdout), "SHO_WASI_CLI\n");

    // 4. Component Model binary auto-detection + WASI 0.2 stdout + exit-with-code(11).
    let out4 = run_shojs(&[comp_path.to_str().unwrap()], None);
    assert_eq!(
        out4.status.code(),
        Some(11),
        "Component CLI run failed: stderr={}",
        String::from_utf8_lossy(&out4.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out4.stdout), "SHO_COMP_CLI\n");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn node_wasi_builtin_start_initialize_preopens_and_exit_code() {
    let dir = std::env::temp_dir().join(format!(
        "shojs_node_wasi_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let wasm_path = dir.join("p1.wasm");
    fs::write(&wasm_path, build_minimal_wasi_preview1_wasm(23)).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

(async () => {{
  const bytes = fs.readFileSync({wasm_path:?});
  const mod = await WebAssembly.compile(bytes);
  const wasi = new WASI({{
    version: 'preview1',
    args: ['prog', 'hello'],
    env: {{ FOO: 'bar' }},
    preopens: {{ '/work': {dir_path:?} }},
    returnOnExit: true,
  }});
  const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
  const code = wasi.start(inst);
  assert.strictEqual(code, 23);
  // Starting a WASI instance twice must throw.
  assert.throws(() => wasi.start(inst));
  console.log('NODE_WASI_OK');
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"#,
        wasm_path = wasm_path.to_string_lossy(),
        dir_path = dir.to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node_wasi_builtin failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("SHO_WASI_CLI\n"), "stdout={stdout:?}");
    assert!(stdout.contains("NODE_WASI_OK\n"), "stdout={stdout:?}");
}

#[test]
fn node_wasi_sandbox_symlink_escape_rights_and_creat_preservation() {
    let base = std::env::temp_dir().join(format!(
        "shojs_node_wasi_sec_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sandbox = base.join("sandbox");
    fs::create_dir_all(&sandbox).unwrap();
    fs::write(base.join("secret.txt"), "TOP_SECRET").unwrap();
    fs::write(sandbox.join("keep.txt"), "KEEP_ME").unwrap();
    std::os::unix::fs::symlink("../secret.txt", sandbox.join("esc")).unwrap();
    std::os::unix::fs::symlink("keep.txt", sandbox.join("in_link")).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

const wasi = new WASI({{
  version: 'preview1',
  preopens: {{ '/work': {sandbox:?} }},
  returnOnExit: true,
}});
const mem = new WebAssembly.Memory({{ initial: 1 }});
wasi.initialize({{ exports: {{ memory: mem }} }});
const imp = wasi.wasiImport;
const u8 = new Uint8Array(mem.buffer);
const dv = new DataView(mem.buffer);
const writeStr = (off, s) => {{
  const b = Buffer.from(s, 'utf8');
  u8.set(b, off);
  return b.length;
}};

const RIGHT_READ = 2n;
const RIGHT_WRITE = 64n;
const OFLAGS_CREAT = 1;

// 1. Escaping symlink MUST fail with ERRNO_NOTCAPABLE (76) even with LOOKUPFLAGS_SYMLINK_FOLLOW=1.
const escLen = writeStr(0x100, 'esc');
assert.strictEqual(
  imp.path_open(3, 1, 0x100, escLen, 0, RIGHT_READ, 0n, 0, 0x200),
  76
);

// 2. In-sandbox symlink with dirflags=0 (NOFOLLOW) MUST fail with ERRNO_LOOP (32).
const inLen = writeStr(0x120, 'in_link');
assert.strictEqual(
  imp.path_open(3, 0, 0x120, inLen, 0, RIGHT_READ, 0n, 0, 0x200),
  32
);

// 3. OFLAGS_CREAT without OFLAGS_TRUNC MUST preserve existing file contents!
const keepLen = writeStr(0x140, 'keep.txt');
assert.strictEqual(
  imp.path_open(3, 0, 0x140, keepLen, OFLAGS_CREAT, RIGHT_READ | RIGHT_WRITE, 0n, 0, 0x200),
  0
);
const keepFd = dv.getUint32(0x200, true);
assert.strictEqual(imp.fd_close(keepFd), 0);
assert.strictEqual(fs.readFileSync({keep_path:?}, 'utf8'), 'KEEP_ME');

// 4. Out-of-bounds Wasm pointer returns ERRNO_FAULT (21) instead of throwing.
assert.strictEqual(imp.args_sizes_get(0x200000, 0), 21);

// 5. After stripping write/create rights via fd_fdstat_set_rights, OFLAGS_CREAT returns ERRNO_NOTCAPABLE (76).
assert.strictEqual(imp.fd_fdstat_set_rights(3, 1n << 13n, RIGHT_READ), 0);
const newLen = writeStr(0x160, 'denied.txt');
assert.strictEqual(
  imp.path_open(3, 0, 0x160, newLen, OFLAGS_CREAT, RIGHT_READ | RIGHT_WRITE, 0n, 0, 0x200),
  76
);
console.log('NODE_WASI_SEC_OK');
"#,
        sandbox = sandbox.to_string_lossy(),
        keep_path = sandbox.join("keep.txt").to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&base);
    assert!(
        out.status.success(),
        "node_wasi_sec failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "NODE_WASI_SEC_OK\n");
}

#[test]
fn shojs_wasi_and_node_wasi_external_review_regressions() {
    let base = std::env::temp_dir().join(format!(
        "shojs_wasi_ext_rev_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let work = base.join("work");
    let real_dir = base.join("real_dir");
    fs::create_dir_all(&work).unwrap();
    fs::create_dir_all(&real_dir).unwrap();
    let sym_dir = base.join("sym_dir");
    std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();

    // 1. `--dir` on a non-WASI JS entry MUST fail with a configuration error (not silently ignored).
    let dir_flag = format!("{}::/work", work.display());
    let out_dir_js = run_shojs(&["--dir", &dir_flag, "-e", "1+1"], None);
    assert!(!out_dir_js.status.success());
    assert!(
        String::from_utf8_lossy(&out_dir_js.stderr).contains("--dir is only supported"),
        "expected --dir rejection on JS, got: {}",
        String::from_utf8_lossy(&out_dir_js.stderr)
    );

    // 2. Comprehensive `node:wasi` regression checks:
    //    - version: 'unstable' throws RangeError
    //    - stdout redirection option writes to custom fd
    //    - true monotonic nanosecond clock
    //    - lstat(".") on preopen root succeeds
    //    - abs symlink target rejected with ERRNO_NOTCAPABLE (76)
    //    - fd_readdir with deletes between calls does not skip entries
    //    - poll_oneoff, ftruncate, utimens, link, symlink, readlink all work
    //    - repeated start() closes preopen handles cleanly without leaking
    for i in 0..12 {
        fs::write(work.join(format!("del_{i:02}.txt")), "x").unwrap();
    }
    fs::write(work.join("trunc.txt"), "0123456789").unwrap();
    let cap_out = base.join("captured_stdout.txt");
    let p1_path = base.join("p1.wasm");
    fs::write(&p1_path, build_minimal_wasi_preview1_wasm(0)).unwrap();

    let script = format!(
        r#"
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {{ WASI }} = require('node:wasi');

// 1. version: 'unstable' rejected explicitly.
assert.throws(() => new WASI({{ version: 'unstable' }}), RangeError);

// 2. stdout redirection writes guest stdout to custom file descriptor.
const outFd = fs.openSync({cap_out:?}, 'w');
const mod = new WebAssembly.Module(fs.readFileSync({p1_path:?}));
const wasiOut = new WASI({{
  version: 'preview1',
  stdout: outFd,
  preopens: {{ '/work': {work:?} }},
  returnOnExit: true,
}});
const instOut = new WebAssembly.Instance(mod, wasiOut.getImportObject());
assert.strictEqual(wasiOut.start(instOut), 0);
fs.closeSync(outFd);
assert.strictEqual(fs.readFileSync({cap_out:?}, 'utf8'), 'SHO_WASI_CLI\n');

// 3. Repeated start() closes owned preopen dir handles without leaking.
for (let i = 0; i < 16; i++) {{
  const w = new WASI({{ version: 'preview1', preopens: {{ '/w': {work:?} }}, returnOnExit: true }});
  const ins = new WebAssembly.Instance(mod, w.getImportObject());
  assert.strictEqual(w.start(ins), 0);
}}

// 4. Direct WASI syscall checks under node:wasi.
const wasi = new WASI({{ version: 'preview1', preopens: {{ '/work': {work:?} }}, returnOnExit: true }});
const mem = new WebAssembly.Memory({{ initial: 1 }});
wasi.initialize({{ exports: {{ memory: mem }} }});
const imp = wasi.wasiImport;
const u8 = new Uint8Array(mem.buffer);
const dv = new DataView(mem.buffer);
const putStr = (off, s) => {{
  const b = Buffer.from(s, 'utf8');
  u8.set(b, off);
  return b.length;
}};

// 4a. Monotonic clock is non-decreasing and real nanosecond precision.
assert.strictEqual(imp.clock_time_get(1, 0n, 0x100), 0);
const t0 = dv.getBigUint64(0x100, true);
assert.strictEqual(imp.clock_time_get(1, 0n, 0x100), 0);
const t1 = dv.getBigUint64(0x100, true);
assert.ok(t1 >= t0 && t0 > 0n);

// 4b. lstat(".") on preopen root succeeds and returns directory (3).
const dotLen = putStr(0x110, '.');
assert.strictEqual(imp.path_filestat_get(3, 0, 0x110, dotLen, 0x120), 0);
assert.strictEqual(dv.getUint8(0x120 + 16), 3);

// 4c. path_symlink with absolute target rejected with ERRNO_NOTCAPABLE (76).
const absLen = putStr(0x180, '/etc/passwd');
const linkLen = putStr(0x1a0, 'bad');
assert.strictEqual(imp.path_symlink(0x180, absLen, 3, 0x1a0, linkLen), 76);

// 4d. Relative symlink + readlink + hard link + ftruncate + utimens.
const truncLen = putStr(0x1c0, 'trunc.txt');
const symLen = putStr(0x1e0, 'sym_t');
const hardLen = putStr(0x200, 'hard_t');
assert.strictEqual(imp.path_symlink(0x1c0, truncLen, 3, 0x1e0, symLen), 0);
assert.strictEqual(imp.path_readlink(3, 0x1e0, symLen, 0x220, 64, 0x210), 0);
assert.strictEqual(dv.getUint32(0x210, true), truncLen);
assert.strictEqual(imp.path_link(3, 0, 0x1c0, truncLen, 3, 0x200, hardLen), 0);
assert.strictEqual(imp.path_open(3, 0, 0x1c0, truncLen, 0, (1n << 6n) | (1n << 22n) | (1n << 23n), 0n, 0, 0x214), 0);
const tfd = dv.getUint32(0x214, true);
assert.strictEqual(imp.fd_filestat_set_size(tfd, 4n), 0);
assert.strictEqual(imp.fd_filestat_set_times(tfd, 1700000000000000000n, 1700000001000000000n, 5), 0);
assert.strictEqual(imp.fd_close(tfd), 0);
assert.strictEqual(fs.readFileSync({trunc_path:?}, 'utf8'), '0123');

// 4e. poll_oneoff 1ms monotonic clock succeeds.
dv.setBigUint64(0x300, 42n, true);
dv.setUint8(0x308, 0);
dv.setUint32(0x310, 1, true);
dv.setBigUint64(0x318, 1000000n, true);
dv.setUint16(0x328, 0, true);
assert.strictEqual(imp.poll_oneoff(0x300, 0x380, 1, 0x3f0), 0);
assert.strictEqual(dv.getUint32(0x3f0, true), 1);
assert.strictEqual(dv.getBigUint64(0x380, true), 42n);

// 4f. fd_readdir with unlinking entries between small-buffer calls visits all 12 `del_*.txt` files!
let cookie = 0n;
const seen = new Set();
while (true) {{
  assert.strictEqual(imp.fd_readdir(3, 0x400, 80, cookie, 0x3f4), 0);
  const used = dv.getUint32(0x3f4, true);
  if (used === 0) break;
  let pos = 0;
  let anyComplete = false;
  while (pos + 24 <= used) {{
    const nextCookie = dv.getBigUint64(0x400 + pos, true);
    const nlen = dv.getUint32(0x400 + pos + 16, true);
    if (pos + 24 + nlen > used) break;
    const name = Buffer.from(u8.subarray(0x400 + pos + 24, 0x400 + pos + 24 + nlen)).toString('utf8');
    cookie = nextCookie;
    anyComplete = true;
    pos += 24 + nlen;
    if (name.startsWith('del_')) {{
      seen.add(name);
      const nl = putStr(0x600, name);
      assert.strictEqual(imp.path_unlink_file(3, 0x600, nl), 0);
    }}
  }}
  if (!anyComplete || used < 80) break;
}}
assert.strictEqual(seen.size, 12);
assert.strictEqual(imp.fd_close(3), 0);
console.log('EXT_REVIEW_ALL_OK');
"#,
        cap_out = cap_out.to_string_lossy(),
        p1_path = p1_path.to_string_lossy(),
        work = work.to_string_lossy(),
        trunc_path = work.join("trunc.txt").to_string_lossy()
    );

    let out = run_shojs(&["-e", &script], None);
    let _ = fs::remove_dir_all(&base);
    assert!(
        out.status.success(),
        "shojs_wasi_and_node_wasi_external_review_regressions failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.ends_with("EXT_REVIEW_ALL_OK\n"),
        "unexpected stdout: {stdout:?}"
    );
    assert_eq!(stdout.matches("SHO_WASI_CLI\n").count(), 16);
}

#[test]
fn shojs_serve_wasi_http_incoming_handler_component() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::{Command, Stdio};

    let tmp = TempDir::new("shojs_wasi_http_serve");
    let push_leb = |out: &mut Vec<u8>, mut v: usize| loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    };
    let push_str = |out: &mut Vec<u8>, s: &str| {
        push_leb(out, s.len());
        out.extend_from_slice(s.as_bytes());
    };
    let push_sec = |out: &mut Vec<u8>, id: u8, body: &[u8]| {
        out.push(id);
        push_leb(out, body.len());
        out.extend_from_slice(body);
    };

    // Memory shim core module exporting 1-page memory.
    let mut mem_shim = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_sec(&mut mem_shim, 5, &[1, 0x00, 1]);
    let mut ms_exps = vec![1];
    push_str(&mut ms_exps, "memory");
    ms_exps.extend_from_slice(&[0x02, 0]);
    push_sec(&mut mem_shim, 7, &ms_exps);

    // Minimal core module implementing wasi:http/incoming-handler::handle
    // responding 200 OK with body "hello-from-shojs-serve".
    // Encode directly in binary (no wast dependency in shojs).
    let mut core = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    push_sec(
        &mut core,
        1,
        &[
            5, // 5 types
            0x60, 0, 1, 0x7f, // type 0
            0x60, 1, 0x7f, 1, 0x7f, // type 1
            0x60, 2, 0x7f, 0x7f, 0, // type 2
            0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 0, // type 3
            0x60, 3, 0x7f, 0x7f, 0x7f, 0, // type 4
        ],
    );
    // Import section (2): 1 memory + 7 funcs
    let mut core_imps = vec![8];
    push_str(&mut core_imps, "env");
    push_str(&mut core_imps, "memory");
    core_imps.extend_from_slice(&[0x02, 0x00, 1]);
    for (m, n, ty) in [
        ("t", "[constructor]fields", 0u8),
        ("t", "[constructor]outgoing-response", 1),
        ("t", "[method]outgoing-response.body", 2),
        ("t", "[method]outgoing-body.write", 2),
        ("t", "[static]outgoing-body.finish", 3),
        ("t", "[static]response-outparam.set", 4),
        ("s", "[method]output-stream.blocking-write-and-flush", 3),
    ] {
        push_str(&mut core_imps, m);
        push_str(&mut core_imps, n);
        core_imps.extend_from_slice(&[0x00, ty]);
    }
    push_sec(&mut core, 2, &core_imps);
    push_sec(&mut core, 3, &[1, 2]);
    let mut core_exps = vec![1];
    push_str(&mut core_exps, "handle");
    core_exps.extend_from_slice(&[0x00, 7]);
    push_sec(&mut core, 7, &core_exps);
    let mut fn_body = vec![
        1, 3, 0x7f, // 3 i32 locals
        0x10, 0, // call [constructor]fields
        0x10, 1, // call [constructor]outgoing-response
        0x22, 2, // local.tee $resp
        0x41, 0x80, 0x02, // i32.const 256 (retptr)
        0x10, 2, // call [method]outgoing-response.body
        0x41, 0x84, 0x02, // i32.const 260
        0x28, 2, 0, // i32.load -> $ob
        0x22, 3, // local.tee $ob
        0x41, 0x80, 0x02, // i32.const 256
        0x10, 3, // call [method]outgoing-body.write
        0x41, 0x84, 0x02, // i32.const 260
        0x28, 2, 0, // i32.load -> $os
        0x41, 0, // ptr = 0 ("hello-from-shojs-serve")
        0x41, 22, // len = 22
        0x41, 0x80, 0x02, // retptr = 256
        0x10, 6, // call blocking-write-and-flush
        0x20, 3, // local.get $ob
        0x41, 0, // has_trailers = 0
        0x41, 0, // trailers = 0
        0x41, 0x80, 0x02, // retptr = 256
        0x10, 4, // call [static]outgoing-body.finish
        0x20, 1, // local.get $outparam
        0x41, 0, // Ok
        0x20, 2, // local.get $resp
        0x10, 5,    // call [static]response-outparam.set
        0x0b, // end
    ];
    let mut code_sec = vec![1];
    push_leb(&mut code_sec, fn_body.len());
    code_sec.append(&mut fn_body);
    push_sec(&mut core, 10, &code_sec);
    let msg = b"hello-from-shojs-serve";
    let mut data_sec = vec![1, 0x00, 0x41, 0, 0x0b];
    push_leb(&mut data_sec, msg.len());
    data_sec.extend_from_slice(msg);
    push_sec(&mut core, 11, &data_sec);

    // Wrap into a Component Model binary exporting wasi:http/incoming-handler@0.2.0.
    let mut comp = vec![0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];
    push_sec(&mut comp, 1, &mem_shim); // core mod 0
    push_sec(&mut comp, 1, &core); // core mod 1
    push_sec(&mut comp, 2, &[1, 0x00, 0, 0]); // core inst 0 = mem_shim
    let mut ma = vec![1, 0x00, 0x02, 0x01, 0];
    push_str(&mut ma, "memory");
    push_sec(&mut comp, 6, &ma);
    let mut types = vec![2, 0x42, 0, 0x40, 2];
    push_str(&mut types, "req");
    types.push(0x79);
    push_str(&mut types, "out");
    types.push(0x79);
    types.extend_from_slice(&[0x01, 0x00]);
    push_sec(&mut comp, 7, &types);
    let mut imps = vec![2];
    for name in ["wasi:http/types@0.2.0", "wasi:io/streams@0.2.0"] {
        imps.push(0x01);
        push_str(&mut imps, name);
        imps.extend_from_slice(&[0x05, 0]);
    }
    push_sec(&mut comp, 10, &imps);
    let mut aliases = vec![7];
    for (inst, name) in [
        (0u8, "[constructor]fields"),
        (0, "[constructor]outgoing-response"),
        (0, "[method]outgoing-response.body"),
        (0, "[method]outgoing-body.write"),
        (0, "[static]outgoing-body.finish"),
        (0, "[static]response-outparam.set"),
        (1, "[method]output-stream.blocking-write-and-flush"),
    ] {
        aliases.extend_from_slice(&[0x01, 0x00, inst]);
        push_str(&mut aliases, name);
    }
    push_sec(&mut comp, 6, &aliases);
    let mut lowers = vec![7];
    for i in 0u8..7 {
        lowers.extend_from_slice(&[0x01, 0x00, i, 1, 0x03, 0]);
    }
    push_sec(&mut comp, 8, &lowers);
    let mut cis = vec![3];
    cis.extend_from_slice(&[0x01, 6]);
    for (fidx, name) in [
        (0u8, "[constructor]fields"),
        (1, "[constructor]outgoing-response"),
        (2, "[method]outgoing-response.body"),
        (3, "[method]outgoing-body.write"),
        (4, "[static]outgoing-body.finish"),
        (5, "[static]response-outparam.set"),
    ] {
        push_str(&mut cis, name);
        cis.extend_from_slice(&[0x00, fidx]);
    }
    cis.extend_from_slice(&[0x01, 1]);
    push_str(&mut cis, "[method]output-stream.blocking-write-and-flush");
    cis.extend_from_slice(&[0x00, 6]);
    cis.extend_from_slice(&[0x00, 1, 3]);
    push_str(&mut cis, "env");
    cis.extend_from_slice(&[0x12, 0]);
    push_str(&mut cis, "t");
    cis.extend_from_slice(&[0x12, 1]);
    push_str(&mut cis, "s");
    cis.extend_from_slice(&[0x12, 2]);
    push_sec(&mut comp, 2, &cis);
    let mut ah = vec![1, 0x00, 0x00, 0x01, 3];
    push_str(&mut ah, "handle");
    push_sec(&mut comp, 6, &ah);
    push_sec(&mut comp, 8, &[1, 0x00, 0x00, 7, 0, 1]);
    let mut comp_insts = vec![1, 0x01, 1, 0x00];
    push_str(&mut comp_insts, "handle");
    comp_insts.extend_from_slice(&[0x01, 7]);
    push_sec(&mut comp, 5, &comp_insts);
    let mut ex = vec![1, 0x01];
    push_str(&mut ex, "wasi:http/incoming-handler@0.2.0");
    ex.extend_from_slice(&[0x05, 2, 0x00]);
    push_sec(&mut comp, 11, &ex);

    let comp_path = tmp.path().join("http_srv.wasm");
    let core_path = tmp.path().join("core_only.wasm");
    fs::write(&comp_path, &comp).unwrap();
    fs::write(&core_path, &core).unwrap();

    // 1. --serve rejects a non-component core module cleanly.
    let bad = run_shojs(
        &["--serve", "127.0.0.1:0", core_path.to_str().unwrap()],
        None,
    );
    assert!(
        !bad.status.success(),
        "expected --serve to reject core module"
    );
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("Component Model"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad.stderr)
    );

    // 2. --serve 127.0.0.1:0 launches and answers HTTP/1.1 requests.
    let mut child = Command::new(env!("CARGO_BIN_EXE_shojs"))
        .args(["--serve", "127.0.0.1:0", comp_path.to_str().unwrap()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn shojs --serve");
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    stderr.read_line(&mut line).expect("read listening line");
    let port: u16 = line
        .trim()
        .strip_prefix("listening on http://127.0.0.1:")
        .and_then(|p| p.parse().ok())
        .unwrap_or_else(|| panic!("unexpected --serve stderr line: {line:?}"));

    let mut conn = TcpStream::connect(("127.0.0.1", port)).expect("connect to shojs --serve");
    conn.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    conn.write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut resp = String::new();
    conn.read_to_string(&mut resp).unwrap();
    let _ = child.kill();
    let _ = child.wait();

    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "resp: {resp:?}");
    assert!(
        resp.ends_with("\r\n\r\nhello-from-shojs-serve"),
        "resp: {resp:?}"
    );

    // 3. --wit standalone parsing & --wit + --serve component conformance check.
    let good_wit = tmp.path().join("proxy.wit");
    fs::write(
        &good_wit,
        r#"
package wasi:http@0.2.0;

package wasi:io@0.2.0 {
    interface streams {
        resource output-stream {
            blocking-write-and-flush: func(contents: list<u8>) -> result;
        }
    }
}

interface types {
    resource fields { constructor(); }
    resource incoming-request {}
    resource outgoing-response {
        constructor(headers: fields);
        body: func() -> result<outgoing-body>;
    }
    resource outgoing-body {
        write: func() -> result<u32>;
        finish: static func(this: outgoing-body, trailers: option<fields>) -> result;
    }
    resource response-outparam {
        set: static func(param: response-outparam, response: result<outgoing-response, u8>);
    }
}

interface incoming-handler {
    use types.{incoming-request, response-outparam};
    handle: func(request: incoming-request, response-out: response-outparam);
}

world proxy {
    import wasi:io/streams@0.2.0;
    import types;
    export incoming-handler;
}
"#,
    )
    .unwrap();

    // 3a. Standalone `--wit` succeeds on valid WIT.
    let wit_ok = run_shojs(
        &["--wit", good_wit.to_str().unwrap(), "--wit-world", "proxy"],
        None,
    );
    assert!(
        wit_ok.status.success(),
        "standalone --wit failed: {}",
        String::from_utf8_lossy(&wit_ok.stderr)
    );

    // 3b. Standalone `--wit` fails on invalid WIT syntax.
    let bad_wit = tmp.path().join("bad.wit");
    fs::write(&bad_wit, "package bad:pkg; world broken { export ??? }").unwrap();
    let wit_bad = run_shojs(&["--wit", bad_wit.to_str().unwrap()], None);
    assert!(!wit_bad.status.success(), "expected invalid WIT to fail");

    // 3c. `--wit` rejects a component that does not conform to a mismatched world.
    let wrong_wit = tmp.path().join("wrong.wit");
    fs::write(
        &wrong_wit,
        r#"
package demo:other@0.1.0;
world minimal {
    export missing-fn: func();
}
"#,
    )
    .unwrap();
    let mismatch = run_shojs(
        &[
            "--wit",
            wrong_wit.to_str().unwrap(),
            comp_path.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        !mismatch.status.success(),
        "expected mismatched component to fail --wit check"
    );
    let err_txt = String::from_utf8_lossy(&mismatch.stderr);
    assert!(
        err_txt.contains("does not conform to WIT world") && err_txt.contains("missing-fn"),
        "unexpected mismatch stderr: {err_txt}"
    );

    // 3d. `--wit` with stdin (`-`) must also enforce conformance instead of bypassing.
    let comp_bytes = fs::read(&comp_path).unwrap();
    let stdin_mismatch = run_shojs(
        &["--wit", wrong_wit.to_str().unwrap(), "-"],
        Some(&comp_bytes),
    );
    assert!(
        !stdin_mismatch.status.success(),
        "expected mismatched stdin component to fail --wit check"
    );
    let stdin_err = String::from_utf8_lossy(&stdin_mismatch.stderr);
    assert!(
        stdin_err.contains("does not conform to WIT world") && stdin_err.contains("missing-fn"),
        "unexpected stdin mismatch stderr: {stdin_err}"
    );
}
