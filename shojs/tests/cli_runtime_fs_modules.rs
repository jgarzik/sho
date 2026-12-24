//! Node runtime globals, filesystem, streams, workers, and module loader CLI tests.

mod common;

use std::fs;
use std::process::Command;

use common::{TempDir, run_shojs, shojs_bin};

#[test]
fn node_runtime_globals_timers_and_process_edge_cases() {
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
fn node_fs_streams_and_worker_edge_cases() {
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
fn module_loader_esm_cjs_and_async_edge_cases() {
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
fn shape_proto_epoch_duplex_close_and_fd_cap_invariants() {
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
fn batched_sqes_buffers_stats_and_backpressure_invariants() {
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
fn io_ring_fs_net_and_stream_edge_cases() {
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
  let timerStart = 0;
  await new Promise((resolve, reject) => {{
    let t;
    let warmed = false;
    const cli = net.connect(idleSrv.address().port, '127.0.0.1', () => {{
      // Warm up lazy net/stream methods before starting the timer window so
      // first-call delazification cannot outlive the timer on loaded CI hosts.
      cli.write('warm');
    }});
    cli.on('data', () => {{
      if (!warmed) {{
        warmed = true;
        timerStart = Date.now();
        t = setTimeout(() => resolve(), 150);
        cli.write('ping');
        return;
      }}
      ioWoke = true;
      cli.destroy();
    }});
    cli.on('error', (e) => {{ if (t) clearTimeout(t); reject(e); }});
  }});
  assert.strictEqual(ioWoke, true);
  assert.ok(Date.now() - timerStart >= 100, 'timer must fire at due time, not spin/early-exit');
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
