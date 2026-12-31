//! Side-by-side A/B parity test suite comparing `shojs` against system `node`.
//!
//! Runs identical JavaScript workloads on both `shojs` and `node` (when `node`
//! is available in `PATH`) and asserts byte-exact `stdout` and identical exit
//! codes. If `node` is absent in a minimal CI image, still validates `shojs`
//! against the expected canonical output.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

fn shojs_bin() -> &'static str {
    env!("CARGO_BIN_EXE_shojs")
}

fn system_node() -> Option<&'static str> {
    static NODE: OnceLock<Option<String>> = OnceLock::new();
    NODE.get_or_init(|| {
        let out = Command::new("node")
            .arg("--version")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if out.status.success() {
            Some("node".to_owned())
        } else {
            None
        }
    })
    .as_deref()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("shojs-ab-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_bin(bin: &str, args: &[&str], cwd: Option<&Path>) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.output().expect("execute runtime binary")
}

/// Executes `script_path` with `extra_args` on `shojs` (and on `node` when
/// present) and asserts byte-exact stdout + exit-code parity.
fn assert_ab_file(
    script_path: &Path,
    extra_args: &[&str],
    expected_code: i32,
    expected_stdout: Option<&str>,
) {
    let mut args = vec![script_path.to_str().unwrap()];
    args.extend_from_slice(extra_args);

    let sho_out = run_bin(shojs_bin(), &args, script_path.parent());
    let sho_stdout = String::from_utf8_lossy(&sho_out.stdout);
    let sho_stderr = String::from_utf8_lossy(&sho_out.stderr);
    assert_eq!(
        sho_out.status.code(),
        Some(expected_code),
        "shojs exit code mismatch for {}\nstdout: {sho_stdout}\nstderr: {sho_stderr}",
        script_path.display()
    );
    if let Some(exp) = expected_stdout {
        assert_eq!(
            sho_stdout,
            exp,
            "shojs stdout mismatch for {}\nstderr: {sho_stderr}",
            script_path.display()
        );
    }

    if let Some(node) = system_node() {
        let node_out = run_bin(node, &args, script_path.parent());
        let node_stdout = String::from_utf8_lossy(&node_out.stdout);
        let node_stderr = String::from_utf8_lossy(&node_out.stderr);
        assert_eq!(
            sho_out.status.code(),
            node_out.status.code(),
            "A/B exit code mismatch vs node for {}\nshojs stderr: {sho_stderr}\nnode stderr: {node_stderr}",
            script_path.display()
        );
        assert_eq!(
            sho_stdout,
            node_stdout,
            "A/B stdout mismatch vs node for {}\nshojs stderr: {sho_stderr}\nnode stderr: {node_stderr}",
            script_path.display()
        );
    }
}

#[test]
fn ab_buffer_codecs_and_string_decoder() {
    let tmp = TempDir::new("buf");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import { StringDecoder } from 'node:string_decoder';

const b = Buffer.from('Hello, shojs 2026!', 'utf8');
const b64 = b.toString('base64');
const b64u = b.toString('base64url');
const hex = b.toString('hex');
const round = Buffer.from(b64, 'base64').toString('utf8');
const dv = Buffer.alloc(12);
dv.writeUInt32BE(0xdeadbeef, 0);
dv.writeInt16LE(-1234, 4);
dv.writeDoubleLE(3.5, 4);

const te = new TextEncoder();
const td = new TextDecoder();
const sd = new StringDecoder('utf8');
const euro = sd.write(Buffer.from([0xe2, 0x82])) + sd.write(Buffer.from([0xac])) + sd.end();

console.log(JSON.stringify({
  isBuf: Buffer.isBuffer(b),
  isU8: b instanceof Uint8Array,
  b64,
  b64u,
  hex,
  round,
  u32: dv.readUInt32BE(0),
  f64: dv.readDoubleLE(4),
  idx: b.indexOf('shojs'),
  txt: td.decode(te.encode('café')),
  btoaAtob: atob(btoa('parity-check')),
  euro,
}));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_cjs_esm_json_and_package_exports() {
    let tmp = TempDir::new("modules");
    let pkg = tmp.path().join("node_modules").join("ab-pkg");
    fs::create_dir_all(&pkg).unwrap();
    fs::write(
        pkg.join("package.json"),
        r#"{"name":"ab-pkg","exports":{".":{"require":"./lib.cjs","import":"./lib.mjs"}}}"#,
    )
    .unwrap();
    fs::write(
        pkg.join("lib.cjs"),
        "module.exports = { mode: 'cjs', v: 11 };\n",
    )
    .unwrap();
    fs::write(
        pkg.join("lib.mjs"),
        "export const mode = 'esm'; export const v = 22;\n",
    )
    .unwrap();
    fs::write(tmp.path().join("cfg.json"), r#"{"ok":true,"n":7}"#).unwrap();
    fs::write(
        tmp.path().join("cyc_a.cjs"),
        "exports.done = false; const b = require('./cyc_b.cjs'); exports.bDone = b.done; exports.done = true;\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("cyc_b.cjs"),
        "exports.done = false; const a = require('./cyc_a.cjs'); exports.aDone = a.done; exports.done = true;\n",
    )
    .unwrap();

    let cjs_entry = tmp.path().join("entry.cjs");
    fs::write(
        &cjs_entry,
        r#"
const pkg = require('ab-pkg');
const cfg = require('./cfg.json');
const a = require('./cyc_a.cjs');
console.log(JSON.stringify({ pkg, cfg, aDone: a.done, bDone: a.bDone, isMain: require.main === module }));
"#,
    )
    .unwrap();
    assert_ab_file(&cjs_entry, &[], 0, None);

    let esm_entry = tmp.path().join("entry.mjs");
    fs::write(
        &esm_entry,
        r#"
import { mode, v } from 'ab-pkg';
import cjsLib from './node_modules/ab-pkg/lib.cjs';
console.log(JSON.stringify({ mode, v, cjsMode: cjsLib.mode, cjsV: cjsLib.v }));
"#,
    )
    .unwrap();
    assert_ab_file(&esm_entry, &[], 0, None);
}

#[test]
fn ab_url_querystring_path_util_and_events() {
    let tmp = TempDir::new("tier1");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import path from 'node:path';
import qs from 'node:querystring';
import util from 'node:util';
import events, { EventEmitter } from 'node:events';

async function main() {
  const u = new URL('https://user:pw@example.com:8080/a/b/../c?k=1&k=2#h');
  u.searchParams.set('z', 'hello world');
  const ee = new EventEmitter();
  setImmediate(() => ee.emit('done', 'alpha', 99));
  const got = await events.once(ee, 'done');

  const parsed = util.parseArgs({
    args: ['--flag', '-n', '5', 'pos1'],
    allowPositionals: true,
    options: {
      flag: { type: 'boolean' },
      num: { type: 'string', short: 'n' },
    },
  });
  let posErrCode = null;
  try {
    util.parseArgs({ args: ['pos1'], options: {} });
  } catch (e) {
    posErrCode = e.code;
  }

  const order = [];
  await new Promise((resolve) => {
    setImmediate(() => {
      order.push('immediate');
      resolve();
    });
    Promise.resolve().then(() => order.push('microtask'));
    process.nextTick(() => order.push('nextTick'));
  });

  console.log(JSON.stringify({
    href: u.href,
    origin: u.origin,
    params: Array.from(u.searchParams.entries()),
    posixJoin: path.posix.join('/x', 'y', '..', 'z.txt'),
    winJoin: path.win32.join('C:\\a', 'b\\..\\c.txt'),
    rel: path.posix.relative('/a/b/c', '/a/d/e'),
    qsOut: qs.stringify({ a: '1', b: 'two words' }),
    fmt: util.format('%s:%d:%j', 'x', 7, { ok: true }),
    deepEq: util.isDeepStrictEqual({ a: [1, 2] }, { a: [1, 2] }),
    got,
    parsed: { values: Object.assign({}, parsed.values), positionals: parsed.positionals },
    posErrCode,
    order,
  }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_fs_streams_crypto_and_zlib() {
    let tmp = TempDir::new("fs_crypto_zlib");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { Readable, Transform } from 'node:stream';
import streamP from 'node:stream/promises';
import consumers from 'node:stream/consumers';

async function main() {
  const dir = path.join(process.argv[2], `run-${crypto.randomBytes(4).toString('hex')}`);
  fs.mkdirSync(dir, { recursive: true });
  const src = path.join(dir, 'src.txt');
  const dst = path.join(dir, 'dst.txt');
  fs.writeFileSync(src, 'alpha-beta-gamma');

  const upper = new Transform({
    transform(chunk, _e, cb) { cb(null, Buffer.from(chunk.toString().toUpperCase())); },
  });
  await streamP.pipeline(fs.createReadStream(src), upper, fs.createWriteStream(dst));
  const copied = await fsp.readFile(dst, 'utf8');
  const entries = fs.readdirSync(dir, { withFileTypes: true }).map((d) => [d.name, d.isFile()]);
  fs.rmSync(dir, { recursive: true, force: true });

  // Deterministic crypto vectors matched byte-for-byte with Node/OpenSSL
  const sha256 = crypto.createHash('sha256').update('shojs-ab-vector').digest('hex');
  const sha512 = crypto.createHash('sha512').update('shojs-ab-vector').digest('hex');
  const md5 = crypto.createHash('md5').update('shojs-ab-vector').digest('hex');
  const hmac = crypto.createHmac('sha256', 'k').update('msg').digest('hex');
  const pbkdf2 = crypto.pbkdf2Sync('pw', 'salt', 100, 32, 'sha256').toString('hex');
  const hkdf = Buffer.from(crypto.hkdfSync('sha256', 'ikm', 'salt', 'info', 32)).toString('hex');
  const scrypt = crypto.scryptSync('pw', 'salt', 32, { N: 1024, r: 8, p: 1 }).toString('hex');

  const key = Buffer.alloc(32, 7);
  const iv = Buffer.alloc(12, 3);
  const c = crypto.createCipheriv('aes-256-gcm', key, iv);
  c.setAAD(Buffer.from('hdr'));
  const ct = Buffer.concat([c.update('secret-message'), c.final()]);
  const tag = c.getAuthTag();
  const d = crypto.createDecipheriv('aes-256-gcm', key, iv);
  d.setAAD(Buffer.from('hdr'));
  d.setAuthTag(tag);
  const pt = Buffer.concat([d.update(ct), d.final()]).toString('utf8');

  const payload = Buffer.from('hello zlib parity '.repeat(15));
  const gzOk = zlib.gunzipSync(zlib.gzipSync(payload)).equals(payload);
  const defOk = zlib.inflateSync(zlib.deflateSync(payload)).equals(payload);
  const rawOk = zlib.inflateRawSync(zlib.deflateRawSync(payload)).equals(payload);
  const webText = await consumers.text(Readable.from(['one-', 'two']));

  console.log(JSON.stringify({
    copied, entries, sha256, sha512, md5, hmac, pbkdf2, hkdf, scrypt,
    ctHex: ct.toString('hex'), tagHex: tag.toString('hex'), pt,
    gzOk, defOk, rawOk, webText,
  }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[tmp.path().to_str().unwrap()], 0, None);
}

#[test]
fn ab_http_fetch_child_process_worker_vm_and_exit_code() {
    let tmp = TempDir::new("tier2_ab");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import http from 'node:http';
import cp from 'node:child_process';
import { Worker } from 'node:worker_threads';
import vm from 'node:vm';

async function main() {
  const srv = http.createServer((req, res) => {
    if (req.url === '/hello') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ path: req.url, method: req.method }));
      return;
    }
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      res.writeHead(201, { 'Content-Type': 'text/plain' });
      res.end(`posted:${Buffer.concat(chunks).toString()}`);
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const r1 = await fetch(`http://127.0.0.1:${port}/hello`);
  const j1 = await r1.json();
  const r2 = await fetch(`http://127.0.0.1:${port}/submit`, { method: 'POST', body: 'abc123' });
  const t2 = await r2.text();
  await new Promise((r) => srv.close(r));

  const procOut = cp.execFileSync('/bin/echo', ['ab-child'], { encoding: 'utf8' }).trim();

  const workerVal = await new Promise((resolve, reject) => {
    const w = new Worker(`
      const { parentPort, workerData } = require('node:worker_threads');
      parentPort.postMessage(workerData.x * 3);
    `, { eval: true, workerData: { x: 14 } });
    w.on('message', resolve);
    w.on('error', reject);
  });

  const ctx = vm.createContext({ a: 10 });
  vm.runInContext('var b = a * 2 + 5;', ctx);

  const orig = { m: new Map([['k', 1]]), s: new Set([2, 3]) };
  orig.loop = orig;
  const cloned = structuredClone(orig);

  console.log(JSON.stringify({
    j1, r2Status: r2.status, t2, procOut, workerVal, vmB: ctx.b,
    cloneOk: cloned.loop === cloned && cloned.m.get('k') === 1 && cloned.s.has(3),
  }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);

    // Non-zero exit code parity
    let exit_script = tmp.path().join("exit5.mjs");
    fs::write(
        &exit_script,
        "console.log('exiting'); process.exit(5); console.log('never');\n",
    )
    .unwrap();
    assert_ab_file(&exit_script, &[], 5, Some("exiting\n"));
}

#[test]
fn ab_dom_exception_blob_file_formdata_and_message_channel() {
    let tmp = TempDir::new("web_primitives");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import http from 'node:http';
import { Blob as BufBlob, File as BufFile } from 'node:buffer';
import { MessageChannel as WtMC, MessagePort as WtMP } from 'node:worker_threads';

async function main() {
  const domErr = new DOMException('aborted', 'AbortError');
  const sig = AbortSignal.abort();
  let atobErrName = null;
  let atobIsDom = false;
  try { atob('!!!'); } catch (e) { atobErrName = e.name; atobIsDom = e instanceof DOMException; }
  let cloneErrName = null;
  let cloneIsDom = false;
  try { structuredClone(() => {}); } catch (e) { cloneErrName = e.name; cloneIsDom = e instanceof DOMException; }

  const blob = new Blob(['Hello, ', new Uint8Array([119, 111, 114, 108, 100])], { type: 'Text/Plain' });
  const sliced = blob.slice(7, 12, 'application/octet-stream');
  const clonedBlob = structuredClone(blob);
  const file = new File([blob, '!'], 'greet.txt', { type: 'text/plain', lastModified: 1700000000000 });

  const fd = new FormData();
  fd.append('k', 'v1');
  fd.append('k', 'v2');
  fd.set('single', 'first');
  fd.append('single', 'dup');
  fd.set('single', 'replaced');
  fd.append('upload', file);

  // Roundtrip multipart/form-data over HTTP + fetch
  const srv = http.createServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': req.headers['content-type'] });
      res.end(Buffer.concat(chunks));
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const resp = await fetch(`http://127.0.0.1:${port}/upload`, { method: 'POST', body: fd });
  const parsedFd = await resp.formData();
  const uploaded = parsedFd.get('upload');
  const uploadedText = await uploaded.text();
  await new Promise((r) => srv.close(r));

  // URL-encoded FormData via Response.formData()
  const urlResp = new Response(new URLSearchParams({ a: '1', b: 'two words' }));
  const urlFd = await urlResp.formData();

  // Blob via Response.blob() + Fetch bodyUsed single-consumption enforcement
  const blobResp = new Response(new Blob(['abc'], { type: 'text/plain' }));
  const gotBlob = await blobResp.blob();
  let respDoubleErr = null;
  try { await blobResp.text(); } catch (e) { respDoubleErr = e.name; }
  let respCloneUsedErr = null;
  try { blobResp.clone(); } catch (e) { respCloneUsedErr = e.name; }
  const reqOnce = new Request('http://example.com', { method: 'POST', body: 'hi' });
  await reqOnce.text();
  let reqDoubleErr = null;
  try { await reqOnce.text(); } catch (e) { reqDoubleErr = e.name; }

  // Global MessageChannel / MessagePort (EventTarget + Node EventEmitter compat)
  const mc = new MessageChannel();
  const mcGot = await new Promise((resolve) => {
    const seen = [];
    mc.port2.addEventListener('message', (ev) => {
      seen.push(['ev', ev instanceof MessageEvent, ev.data.n]);
      if (seen.length === 2) resolve(seen);
    });
    mc.port2.on('message', (val) => {
      seen.push(['on', val.n]);
      if (seen.length === 2) resolve(seen);
    });
    mc.port1.postMessage({ n: 42 });
  });
  mc.port1.close();
  mc.port2.close();

  console.log(JSON.stringify({
    domErr: [domErr instanceof Error, domErr.name, domErr.message, domErr.code, DOMException.ABORT_ERR],
    sigAbort: [sig.reason instanceof DOMException, sig.reason.name],
    atobErr: [atobErrName, atobIsDom],
    cloneErr: [cloneErrName, cloneIsDom],
    blobEq: Blob === BufBlob && File === BufFile,
    blobInfo: [blob.size, blob.type, await blob.text(), await sliced.text(), sliced.type],
    fileInfo: [file instanceof Blob, file.name, file.size, file.lastModified, await file.text()],
    clonedBlob: [clonedBlob instanceof Blob, clonedBlob.size, clonedBlob.type, await clonedBlob.text()],
    fdAllK: parsedFd.getAll('k'),
    fdSingle: parsedFd.get('single'),
    uploaded: [uploaded instanceof File, uploaded.name, uploaded.type, uploadedText],
    urlFd: [urlFd.get('a'), urlFd.get('b')],
    gotBlob: [gotBlob.type, await gotBlob.text()],
    bodyUsedErrs: [respDoubleErr, respCloneUsedErr, reqDoubleErr],
    mcSame: MessageChannel === WtMC && MessagePort === WtMP,
    mcGot,
  }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);

    // `CloseEvent` was exposed globally in Node 23+ and `structuredClone(File)`
    // preserved `File` metadata starting in Node 24+; verify both directly on
    // `shojs` so A/B runs stay portable across Node 22 CI runners.
    let extra_out = run_bin(
        shojs_bin(),
        &[
            "-p",
            "(() => { const e = new CloseEvent('close', { code: 1000, reason: 'bye', wasClean: true }); const f = structuredClone(new File(['hi'], 'a.txt', { type: 'text/plain', lastModified: 1234 })); return JSON.stringify([e instanceof Event, e.code, e.reason, e.wasClean, f instanceof File, f.name, f.lastModified]); })()",
        ],
        None,
    );
    assert!(extra_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&extra_out.stdout).trim(),
        "[true,1000,\"bye\",true,true,\"a.txt\",1234]"
    );
}

#[test]
fn ab_compression_and_decompression_streams() {
    let tmp = TempDir::new("compression_streams");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import { CompressionStream as WebCS, DecompressionStream as WebDS } from 'node:stream/web';

async function roundtrip(fmt, chunks) {
  const input = new ReadableStream({
    start(c) {
      for (const s of chunks) c.enqueue(new TextEncoder().encode(s));
      c.close();
    },
  });
  const compressed = input.pipeThrough(new CompressionStream(fmt));
  const decompressed = compressed.pipeThrough(new DecompressionStream(fmt));
  const out = [];
  for await (const chunk of decompressed) out.push(Buffer.from(chunk));
  return Buffer.concat(out).toString('utf8');
}

async function main() {
  const parts = ['hello ', 'streaming '.repeat(64), 'world!'];
  const expected = parts.join('');
  const gzip = await roundtrip('gzip', parts);
  const deflate = await roundtrip('deflate', parts);
  const deflateRaw = await roundtrip('deflate-raw', parts);

  // Pipe Response.body through CompressionStream -> DecompressionStream -> Response.text()
  const resp = new Response(expected);
  const piped = new Response(
    resp.body.pipeThrough(new CompressionStream('gzip')).pipeThrough(new DecompressionStream('gzip'))
  );
  const pipedChunks = [];
  for await (const c of piped.body) pipedChunks.push(Buffer.from(c));

  let invalidFmt = false;
  try { new CompressionStream('unknown-codec'); } catch (e) { invalidFmt = e instanceof TypeError; }

  let corruptRejected = false;
  try {
    const bad = new ReadableStream({
      start(c) { c.enqueue(new Uint8Array([0xff, 0x00, 0x13, 0x37])); c.close(); },
    });
    for await (const _ of bad.pipeThrough(new DecompressionStream('gzip'))) {}
  } catch (_) {
    corruptRejected = true;
  }

  console.log(JSON.stringify({
    sameExports: CompressionStream === WebCS && DecompressionStream === WebDS,
    gzipOk: gzip === expected,
    deflateOk: deflate === expected,
    deflateRawOk: deflateRaw === expected,
    pipedOk: Buffer.concat(pipedChunks).toString('utf8') === expected,
    invalidFmt,
    corruptRejected,
  }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_http_upgrade_and_websocket() {
    let tmp = TempDir::new("ws_upgrade");
    let script = tmp.path().join("test.mjs");
    fs::write(
        &script,
        r#"
import http from 'node:http';
import crypto from 'node:crypto';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

function encodeServerFrame(opcode, payload, fin = true) {
  const buf = Buffer.isBuffer(payload) ? payload : Buffer.from(payload);
  const b0 = (fin ? 0x80 : 0) | (opcode & 0x0f);
  if (buf.length < 126) {
    return Buffer.concat([Buffer.from([b0, buf.length]), buf]);
  }
  const hdr = Buffer.alloc(4);
  hdr[0] = b0;
  hdr[1] = 126;
  hdr.writeUInt16BE(buf.length, 2);
  return Buffer.concat([hdr, buf]);
}

function decodeClientFrame(buf) {
  if (buf.length < 2) return null;
  const opcode = buf[0] & 0x0f;
  const masked = (buf[1] & 0x80) !== 0;
  let len = buf[1] & 0x7f;
  let off = 2;
  if (len === 126) {
    if (buf.length < 4) return null;
    len = buf.readUInt16BE(2);
    off = 4;
  }
  const need = off + (masked ? 4 : 0) + len;
  if (buf.length < need) return null;
  const out = Buffer.alloc(len);
  if (masked) {
    const mask = buf.subarray(off, off + 4);
    off += 4;
    for (let i = 0; i < len; i++) out[i] = buf[off + i] ^ mask[i & 3];
  } else {
    buf.copy(out, 0, off, off + len);
  }
  return { opcode, payload: out, consumed: need };
}

async function main() {
  let sawPingPong = false;
  const server = http.createServer();
  server.on('upgrade', (req, socket, head) => {
    const key = req.headers['sec-websocket-key'];
    const accept = crypto.createHash('sha1').update(key + GUID).digest('base64');
    const proto = (req.headers['sec-websocket-protocol'] || '').split(',')[0].trim();
    const hdrs = [
      'HTTP/1.1 101 Switching Protocols',
      'Upgrade: websocket',
      'Connection: Upgrade',
      `Sec-WebSocket-Accept: ${accept}`,
    ];
    if (proto) hdrs.push(`Sec-WebSocket-Protocol: ${proto}`);
    hdrs.push('', '');
    socket.write(hdrs.join('\r\n'));

    let rx = head && head.length ? Buffer.from(head) : Buffer.alloc(0);
    // Send a ping immediately after upgrade to exercise client auto-pong
    socket.write(encodeServerFrame(9, 'ping-check', true));

    const handle = () => {
      while (true) {
        const f = decodeClientFrame(rx);
        if (!f) break;
        rx = rx.subarray(f.consumed);
        if (f.opcode === 10) {
          sawPingPong = f.payload.toString('utf8') === 'ping-check';
        } else if (f.opcode === 1) {
          // Reply with fragmented 2-frame text message
          const txt = 'echo:' + f.payload.toString('utf8');
          const mid = Math.floor(txt.length / 2);
          socket.write(encodeServerFrame(1, txt.slice(0, mid), false));
          socket.write(encodeServerFrame(0, txt.slice(mid), true));
        } else if (f.opcode === 2) {
          socket.write(encodeServerFrame(2, f.payload, true));
        } else if (f.opcode === 8) {
          socket.write(encodeServerFrame(8, f.payload, true));
          socket.end();
        }
      }
    };
    socket.on('data', (c) => { rx = Buffer.concat([rx, c]); handle(); });
    if (rx.length > 0) handle();
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const result = await new Promise((resolve, reject) => {
    const ws = new WebSocket(`ws://127.0.0.1:${port}/chat`, ['chat.v1', 'fallback']);
    ws.binaryType = 'arraybuffer';
    const received = [];
    ws.addEventListener('open', () => {
      ws.send('hello-ws');
      ws.send(new Uint8Array([1, 2, 3, 4]));
      ws.send(new Blob([new Uint8Array([9, 8, 7])]));
    });
    ws.addEventListener('message', (ev) => {
      if (typeof ev.data === 'string') {
        received.push(['text', ev.data]);
      } else {
        received.push(['bin', Array.from(new Uint8Array(ev.data))]);
      }
      if (received.length === 3) {
        ws.close(1000, 'done');
      }
    });
    ws.addEventListener('close', (ev) => {
      resolve({
        protocol: ws.protocol,
        received,
        closeCode: ev.code,
        closeReason: ev.reason,
        wasClean: ev.wasClean,
        readyState: ws.readyState,
      });
    });
    ws.addEventListener('error', (e) => reject(new Error('ws error: ' + e.type)));
  });

  await new Promise((r) => server.close(r));
  console.log(JSON.stringify({ sawPingPong, result }));
}
main().catch((e) => { console.error(e); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_erasable_typescript_execution_and_rejection() {
    let tmp = TempDir::new("ts_strip");
    fs::write(
        tmp.path().join("types.ts"),
        r#"
export interface Point { x: number; y: number; }
export type Labelled<T> = { label: string; value: T };
"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("helper.mts"),
        r#"
import type { Point, Labelled } from './types.ts';

export function norm(p: Point): number {
  return p.x * p.x + p.y * p.y;
}

export const wrap = <T,>(label: string, value: T): Labelled<T> => ({ label, value });
export default function<T>(x: T): T { return x; }
type TrailingAlias = Map<string, Array<Record<string, number>>>;
export const checkTrailing = (m: TrailingAlias): number => m.size;
"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("cjs_util.cts"),
        r#"
interface Config { factor: number; }
function scale(n: number, cfg: Config): number {
  return n * cfg.factor;
}
module.exports = { scale };
"#,
    )
    .unwrap();

    let entry_mts = tmp.path().join("app.mts");
    fs::write(
        &entry_mts,
        r#"
import type { Point } from './types.ts';
import { norm, wrap } from './helper.mts';
import cjsUtil from './cjs_util.cts';

abstract class Shape {
  abstract area(): number;
  tag: string;
}

class Rect extends Shape {
  private readonly w: number;
  private readonly h: number;
  constructor(w: number, h: number) {
    super();
    this.w = w;
    this.h = h;
    this.tag = 'rect';
  }
  public override area(this: Rect): number {
    return (this.w * this.h) as number satisfies number;
  }
}

const p: Point = { x: 3, y: 4 };
const r = new Rect(6, 7);
const m = new Map<string, number>([['k', 5]]);
const wrapped = wrap<number>('sq', norm(p));
console.log(JSON.stringify({
  norm: norm(p),
  wrapped,
  scaled: cjsUtil.scale(4, { factor: 3 }),
  area: r.area(),
  hasTag: 'tag' in r,
  mapVal: m.get('k')!,
}));
"#,
    )
    .unwrap();
    assert_ab_file(&entry_mts, &[], 0, None);

    // Non-erasable TypeScript syntax (`enum`, parameter properties, `namespace`) must fail.
    for (name, src) in [
        ("bad_enum.ts", "enum E { A = 1 }\nconsole.log(E.A);\n"),
        (
            "bad_param.ts",
            "class C { constructor(public x: number) {} }\nconsole.log(new C(1).x);\n",
        ),
        (
            "bad_ns.ts",
            "namespace N { export const x = 1; }\nconsole.log(N.x);\n",
        ),
    ] {
        let p = tmp.path().join(name);
        fs::write(&p, src).unwrap();
        let out = run_bin(shojs_bin(), &[p.to_str().unwrap()], Some(tmp.path()));
        assert_ne!(
            out.status.code(),
            Some(0),
            "expected non-erasable TS {name} to fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("not supported in") || stderr.contains("SyntaxError"),
            "expected explicit TS error for {name}, got: {stderr}"
        );
    }

    // `--no-strip-types` must reject `.mts` execution.
    let disabled = run_bin(
        shojs_bin(),
        &["--no-strip-types", entry_mts.to_str().unwrap()],
        Some(tmp.path()),
    );
    assert_ne!(disabled.status.code(), Some(0));
}

#[test]
fn ab_require_esm_import_meta_resolve_and_esm_syntax_detection() {
    let tmp = TempDir::new("require_esm");
    fs::write(
        tmp.path().join("sync_mod.mjs"),
        "export const answer = 42;\nexport default 'hello-esm';\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("ts_esm.mts"),
        "export const doubled = (n: number): number => n * 2;\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("tla.mjs"),
        "await Promise.resolve();\nexport const asyncVal = 1;\n",
    )
    .unwrap();
    // Side-effecting CJS dependency paired with a TLA sibling must NOT run when require(esm) rejects TLA.
    fs::write(
        tmp.path().join("side_tla.cjs"),
        "globalThis.__TLA_SIDE__ = true; module.exports = { s: 1 };\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("mix_tla.mjs"),
        "import s from './side_tla.cjs';\nimport { asyncVal } from './tla.mjs';\nexport const z = s.s + asyncVal;\n",
    )
    .unwrap();
    // Live CJS -> ESM -> CJS cycle must throw ERR_REQUIRE_CYCLE_MODULE.
    fs::write(
        tmp.path().join("cyc_esm.mjs"),
        "import b from './cyc_cjs.cjs';\nexport const v = b.v;\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("cyc_cjs.cjs"),
        "const a = require('./cyc_esm.mjs');\nmodule.exports = { v: a.v };\n",
    )
    .unwrap();
    // Ambiguous `.js` without `"type": "module"` using ESM syntax
    fs::write(
        tmp.path().join("ambig.js"),
        "import { answer } from './sync_mod.mjs';\nexport const plusOne = answer + 1;\n",
    )
    .unwrap();

    // 1. CJS `require(esm)` + `ERR_REQUIRE_ASYNC_MODULE` + ambiguous `.js` ESM detection
    let cjs_entry = tmp.path().join("req_esm.cjs");
    fs::write(
        &cjs_entry,
        r#"
const syncMod = require('./sync_mod.mjs');
const tsEsm = require('./ts_esm.mts');
const ambig = require('./ambig.js');
let tlaCode = null;
try {
  require('./mix_tla.mjs');
} catch (e) {
  tlaCode = e.code;
}
let cycCode = null;
try {
  require('./cyc_esm.mjs');
} catch (e) {
  cycCode = e.code;
}
console.log(JSON.stringify({
  answer: syncMod.answer,
  def: syncMod.default,
  tag: syncMod[Symbol.toStringTag],
  doubled: tsEsm.doubled(21),
  plusOne: ambig.plusOne,
  tlaCode,
  tlaSideRan: Boolean(globalThis.__TLA_SIDE__),
  cycCode,
}));
"#,
    )
    .unwrap();
    assert_ab_file(&cjs_entry, &[], 0, None);

    // 2. Direct execution of ambiguous `.js` file (auto-detected as ESM) + `import.meta.resolve`
    let ambig_entry = tmp.path().join("auto_esm.js");
    fs::write(
        &ambig_entry,
        r#"
import { plusOne } from './ambig.js';
const detachedResolve = import.meta.resolve;
const resolvedRel = detachedResolve('./sync_mod.mjs');
const resolvedQueryHash = import.meta.resolve('./sync_mod.mjs?v=1#top');
const resolvedMissingRel = import.meta.resolve('./does-not-exist-xyz.mjs');
const resolvedFs = import.meta.resolve('node:fs');
const resolvedPath = import.meta.resolve('path');
let missingBareCode = null;
try {
  import.meta.resolve('does-not-exist-bare-pkg-xyz');
} catch (e) {
  missingBareCode = e.code;
}
console.log(JSON.stringify({
  plusOne,
  relEnds: resolvedRel.endsWith('/sync_mod.mjs'),
  relFile: resolvedRel.startsWith('file://'),
  queryHashEnds: resolvedQueryHash.endsWith('/sync_mod.mjs?v=1#top'),
  missingRelEnds: resolvedMissingRel.endsWith('/does-not-exist-xyz.mjs'),
  resolvedFs,
  resolvedPath,
  missingBareCode,
}));
"#,
    )
    .unwrap();
    assert_ab_file(&ambig_entry, &[], 0, None);
}

#[test]
fn ab_async_hooks_and_diagnostics_channel() {
    let tmp = TempDir::new("async_hooks_diag");
    let data_file = tmp.path().join("sample.txt");
    fs::write(&data_file, "als-io-ok").unwrap();

    let script = tmp.path().join("async_hooks_ab.mjs");
    fs::write(
        &script,
        r#"
import {
  AsyncLocalStorage,
  AsyncResource,
  executionAsyncId,
  triggerAsyncId,
} from 'node:async_hooks';
import dc from 'node:diagnostics_channel';
import fs from 'node:fs';

const als = new AsyncLocalStorage();
const als2 = new AsyncLocalStorage();

// 1. Nested run / exit / enterWith / disable / snapshot / bind
const syncLog = [];
syncLog.push(als.getStore() === undefined);
als.run('outer', () => {
  syncLog.push(als.getStore());
  als.run('inner', () => {
    syncLog.push(als.getStore());
    als.exit(() => syncLog.push(als.getStore() === undefined));
    syncLog.push(als.getStore());
  });
  syncLog.push(als.getStore());
});
syncLog.push(als.getStore() === undefined);

// Snapshot & bind capture context at creation time
let snap, bound;
als.run('captured', () => {
  snap = AsyncLocalStorage.snapshot();
  bound = AsyncLocalStorage.bind((x) => `${als.getStore()}:${x}`);
});
const snapRes = als.run('other', () => [snap(() => als.getStore()), bound(7)]);

// 2. Concurrent async propagation across await, Promise.then, queueMicrotask, nextTick, setTimeout, setImmediate, fs.readFile
async function work(tag) {
  return als.run(tag, async () => {
    const seen = [als.getStore()];
    await Promise.resolve();
    seen.push(als.getStore());
    await new Promise((r) => queueMicrotask(() => { seen.push(als.getStore()); r(); }));
    await new Promise((r) => process.nextTick(() => { seen.push(als.getStore()); r(); }));
    await new Promise((r) => setTimeout(() => { seen.push(als.getStore()); r(); }, 5));
    await new Promise((r) => setImmediate(() => { seen.push(als.getStore()); r(); }));
    const content = await new Promise((resolve, reject) => {
      fs.readFile(process.argv[2], 'utf8', (err, data) => {
        if (err) reject(err);
        else { seen.push(als.getStore()); resolve(data); }
      });
    });
    seen.push(content);
    return seen;
  });
}

async function main() {
const [wA, wB] = await Promise.all([work('req-A'), work('req-B')]);

// 3. enterWith inside a tick callback does not leak outside
const enterRes = await new Promise((resolve) => {
  process.nextTick(() => {
    als.enterWith('entered');
    Promise.resolve().then(() => resolve(als.getStore()));
  });
});
const afterEnter = als.getStore() === undefined;

// 4. disable() invalidates existing contexts, re-enables on subsequent run()
let disabledSeen = null;
als2.run('live', () => {
  als2.disable();
  disabledSeen = als2.getStore() === undefined;
});
const reenabledSeen = als2.run('again', () => als2.getStore());

// 5. AsyncResource bind & runInAsyncScope & causal IDs
let resObj;
als.run('res-ctx', () => {
  resObj = new AsyncResource('MyOp', { triggerAsyncId: 77 });
});
const arOut = resObj.runInAsyncScope(function(v) {
  return {
    store: als.getStore(),
    thisVal: this.k,
    arg: v,
    sameId: executionAsyncId() === resObj.asyncId(),
    sameTrig: triggerAsyncId() === 77 && resObj.triggerAsyncId() === 77,
  };
}, { k: 99 }, 'ok');
const arBound = resObj.bind((x) => `${als.getStore()}-${x}`);
const arBoundOut = arBound(3);

// 6. diagnostics_channel: channel, subscribe/unsubscribe, bindStore/runStores, tracingChannel
const events = [];
const ch = dc.channel('app:req');
const onMsg = (msg, name) => events.push(`${name}:${msg.id}`);
dc.subscribe('app:req', onMsg);
const hasSubBefore = dc.hasSubscribers('app:req');
ch.publish({ id: 1 });
const unsubOk = dc.unsubscribe('app:req', onMsg);
const hasSubAfter = dc.hasSubscribers('app:req');
ch.publish({ id: 2 });

const storeCh = dc.channel('app:store');
storeCh.bindStore(als, (ctx) => `tx:${ctx.id}`);
const runStoreVal = storeCh.runStores({ id: 77 }, () => als.getStore());
storeCh.unbindStore(als);

const tc = dc.tracingChannel('app:trace');
const traceLog = [];
tc.subscribe({
  start: (c) => traceLog.push(`start:${c.op}`),
  end: (c) => traceLog.push(`end:${c.op}:${c.result ?? 'none'}`),
  asyncStart: (c) => traceLog.push(`asyncStart:${c.op}:${c.result ?? c.error?.message}`),
  asyncEnd: (c) => traceLog.push(`asyncEnd:${c.op}`),
  error: (c) => traceLog.push(`error:${c.op}:${c.error?.message}`),
});
const syncVal = tc.traceSync((a, b) => a + b, { op: 'add' }, null, 20, 22);
const asyncVal = await tc.tracePromise(async () => 'done', { op: 'fetch' });
let errCaught = null;
try {
  await tc.tracePromise(async () => { throw new Error('boom'); }, { op: 'fail' });
} catch (e) {
  errCaught = e.message;
}

// Throwing diagnostics subscribers must not break publisher, remaining subscribers, or traced fn.
const uncaughtMsgs = [];
const onUncaught = (e) => uncaughtMsgs.push(e.message);
process.on('uncaughtException', onUncaught);
const throwCh = dc.channel('app:throw');
const throwOrder = [];
throwCh.subscribe(() => { throwOrder.push('sub1'); throw new Error('sub1-boom'); });
throwCh.subscribe(() => { throwOrder.push('sub2'); });
throwCh.publish({ ok: true });
throwOrder.push('after-pub');

const tcThrow = dc.tracingChannel('app:trace-throw');
tcThrow.subscribe({
  start: () => { throw new Error('start-boom'); },
});
const tracedResult = tcThrow.traceSync(() => 123, {});
await new Promise((r) => setTimeout(r, 20));
process.off('uncaughtException', onUncaught);

console.log(JSON.stringify({
  syncLog,
  snapRes,
  wA,
  wB,
  enterRes,
  afterEnter,
  disabledSeen,
  reenabledSeen,
  arOut,
  arBoundOut,
  events,
  hasSubBefore,
  unsubOk,
  hasSubAfter,
  runStoreVal,
  syncVal,
  asyncVal,
  errCaught,
  traceLog,
  throwOrder,
  tracedResult,
  uncaughtMsgs,
}));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[data_file.to_str().unwrap()], 0, None);
}

#[test]
fn ab_fs_links_utimes_and_chmod() {
    let tmp = TempDir::new("fs_links_chmod");
    let script = tmp.path().join("fs_ops.mjs");
    fs::write(
        &script,
        r#"
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';

async function main() {
  const dir = process.argv[2];
  const orig = path.join(dir, 'orig.txt');
  const hard = path.join(dir, 'hard.txt');
  const sym = path.join(dir, 'sym.txt');
  const sym2 = path.join(dir, 'sym2.txt');

  fs.writeFileSync(orig, 'hello-fs');

  // Hard link shares inode & content
  fs.linkSync(orig, hard);
  const stOrig = fs.statSync(orig);
  const stHard = fs.statSync(hard);
  const sameIno = stOrig.ino === stHard.ino && stOrig.nlink >= 2;
  const hardContent = fs.readFileSync(hard, 'utf8');

  // Symlink + readlink (utf8 and buffer) + lstat vs stat
  fs.symlinkSync('orig.txt', sym);
  const linkTarget = fs.readlinkSync(sym);
  const linkBuf = fs.readlinkSync(sym, 'buffer');
  const isSym = fs.lstatSync(sym).isSymbolicLink();
  const symContent = fs.readFileSync(sym, 'utf8');

  // Async promises symlink/readlink/link
  await fsp.symlink('orig.txt', sym2);
  const linkTarget2 = await fsp.readlink(sym2);

  // utimesSync + lutimesSync + futimesSync
  const t1 = 1_700_000_123;
  fs.utimesSync(orig, t1, t1 + 10);
  const mtime1 = Math.floor(fs.statSync(orig).mtimeMs / 1000);

  const t2 = new Date(1_700_000_500_000);
  await fsp.lutimes(sym, t2, t2);
  const symMtime = Math.floor(fs.lstatSync(sym).mtimeMs / 1000);
  const origMtimeUnchanged = Math.floor(fs.statSync(orig).mtimeMs / 1000) === t1 + 10;

  // chmodSync (numeric & octal string) + fchmodSync + FileHandle.{chmod, utimes}
  fs.chmodSync(orig, 0o750);
  const mode1 = fs.statSync(orig).mode & 0o777;
  await fsp.chmod(orig, '640');
  const mode2 = fs.statSync(orig).mode & 0o777;

  const fh = await fsp.open(orig, 'r+');
  await fh.chmod(0o600);
  await fh.utimes(t1 + 20, t1 + 30);
  const fhStat = await fh.stat();
  await fh.close();
  const mode3 = fhStat.mode & 0o777;
  const mtime3 = Math.floor(fhStat.mtimeMs / 1000);

  // Callback fs.chmod + fs.readlink + sticky bit on directory
  const stickyDir = path.join(dir, 'sticky');
  fs.mkdirSync(stickyDir);
  fs.chmodSync(stickyDir, 0o1777);
  const stickyMode = fs.statSync(stickyDir).mode & 0o1777;

  const cbRes = await new Promise((resolve, reject) => {
    fs.chmod(orig, 0o644, (err) => {
      if (err) return reject(err);
      fs.readlink(sym, (e2, target) => {
        if (e2) return reject(e2);
        resolve({ mode: fs.statSync(orig).mode & 0o777, target });
      });
    });
  });

  console.log(JSON.stringify({
    sameIno,
    hardContent,
    linkTarget,
    linkBufIsBuf: Buffer.isBuffer(linkBuf),
    linkBufStr: linkBuf.toString('utf8'),
    isSym,
    symContent,
    linkTarget2,
    mtime1,
    symMtime,
    origMtimeUnchanged,
    mode1,
    mode2,
    mode3,
    mtime3,
    stickyMode,
    cbRes,
  }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    let work_sho = tmp.path().join("sho_work");
    let work_node = tmp.path().join("node_work");
    fs::create_dir_all(&work_sho).unwrap();
    fs::create_dir_all(&work_node).unwrap();

    let sho_out = run_bin(
        shojs_bin(),
        &[script.to_str().unwrap(), work_sho.to_str().unwrap()],
        None,
    );
    let node_out = run_bin(
        "node",
        &[script.to_str().unwrap(), work_node.to_str().unwrap()],
        None,
    );
    assert_eq!(
        sho_out.status.code(),
        Some(0),
        "shojs stderr: {}",
        String::from_utf8_lossy(&sho_out.stderr)
    );
    assert_eq!(
        node_out.status.code(),
        Some(0),
        "node stderr: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&sho_out.stdout),
        String::from_utf8_lossy(&node_out.stdout),
        "A/B mismatch for fs links/utimes/chmod"
    );

    // Explicit failure check: SUID/SGID chmod bits must fail with EPERM in shojs.
    let suid_target = work_sho.join("orig.txt");
    let suid_out = run_bin(
        shojs_bin(),
        &[
            "-e",
            "const fs = require('node:fs'); try { fs.chmodSync(process.argv[1], 0o4755); console.log('NO'); } catch (e) { console.log(e.code); }",
            suid_target.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(suid_out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&suid_out.stdout).trim(), "EPERM");
}

#[test]
fn ab_dgram_udp_unicast_connected_broadcast_and_multicast() {
    let tmp = TempDir::new("dgram_udp");
    let script = tmp.path().join("dgram_test.mjs");
    fs::write(
        &script,
        r#"
import dgram from 'node:dgram';

async function main() {
  const server = dgram.createSocket({ type: 'udp4', reuseAddr: true });
  const received = [];
  server.on('message', (msg, rinfo) => {
    received.push({ text: msg.toString('utf8'), family: rinfo.family, size: rinfo.size });
    server.send(Buffer.from(`echo:${msg.toString('utf8')}`), rinfo.port, rinfo.address);
  });
  await new Promise((res) => server.bind(0, '127.0.0.1', res));
  const srvAddr = server.address();

  // 1. Unconnected send + slice offset/len + array-of-buffers + echo reply
  const client = dgram.createSocket('udp4');
  const replies = [];
  client.on('message', (msg) => replies.push(msg.toString('utf8')));
  await new Promise((res) => client.bind(0, '127.0.0.1', res));

  await new Promise((res, rej) => client.send(Buffer.from('XXhelloYY'), 2, 5, srvAddr.port, '127.0.0.1', (e) => e ? rej(e) : res()));
  await new Promise((res, rej) => client.send(['part1-', Buffer.from('part2')], srvAddr.port, '127.0.0.1', (e) => e ? rej(e) : res()));

  // Wait for 2 echo replies
  await new Promise((res) => {
    const check = () => { if (replies.length >= 2) res(); else setTimeout(check, 5); };
    check();
  });

  // 2. Connected UDP socket + remoteAddress + disconnect + error codes
  await new Promise((res) => client.connect(srvAddr.port, '127.0.0.1', res));
  const rem = client.remoteAddress();
  await new Promise((res, rej) => client.send('connected-msg', (e) => e ? rej(e) : res()));
  await new Promise((res) => {
    const check = () => { if (replies.length >= 3) res(); else setTimeout(check, 5); };
    check();
  });

  let connSendErr = null;
  try {
    client.send('bad', 0, 3, srvAddr.port, '127.0.0.1');
  } catch (e) {
    connSendErr = e.code;
  }
  client.disconnect();
  let notConnErr = null;
  try {
    client.remoteAddress();
  } catch (e) {
    notConnErr = e.code;
  }

  // 3. Socket options: broadcast, TTL, bufsize, multicast TTL/loopback/membership
  client.setBroadcast(true);
  const ttl = client.setTTL(32);
  const mttl = client.setMulticastTTL(2);
  const mloop = client.setMulticastLoopback(true);
  client.setMulticastInterface('127.0.0.1');
  client.addMembership('224.0.0.251', '127.0.0.1');
  client.dropMembership('224.0.0.251', '127.0.0.1');
  const rcvSize = client.getRecvBufferSize();
  const sndSize = client.getSendBufferSize();

  await Promise.all([
    new Promise((res) => client.close(res)),
    new Promise((res) => server.close(res)),
  ]);

  // 4. IPv6 loopback UDP roundtrip + IPv6 multicast interface scope ('::%lo') + scoped send ('::1%lo')
  const srv6 = dgram.createSocket('udp6');
  const cli6 = dgram.createSocket('udp6');
  await new Promise((res) => srv6.bind(0, '::1', res));
  srv6.setMulticastInterface('::%lo');
  const got6 = new Promise((res) => srv6.once('message', (m, r) => res({ text: m.toString(), fam: r.family })));
  cli6.send('v6-ok', srv6.address().port, '::1%lo');
  const v6Res = await got6;
  await Promise.all([
    new Promise((res) => cli6.close(res)),
    new Promise((res) => srv6.close(res)),
  ]);

  // 5. Implicit 'listening' on send() & connect(), string port in 5-arg send(),
  //    bind(port, 'localhost') followed immediately by send(), double-bind error,
  //    aborting signal after close(), and recv recovery after ECONNREFUSED.
  const srv5 = dgram.createSocket('udp4');
  await new Promise((res) => srv5.bind(0, '127.0.0.1', res));
  const srv5Port = srv5.address().port;
  const got5 = [];
  srv5.on('message', (m, r) => {
    got5.push(m.toString());
    srv5.send(Buffer.from('ok:' + m.toString()), r.port, r.address);
  });

  // 5a. Implicit 'listening' + string port in 5-arg send(buf, off, len, 'port', host)
  const implSend = dgram.createSocket('udp4');
  let implSendListening = false;
  implSend.on('listening', () => { implSendListening = true; });
  const implSendReply = new Promise((res) => implSend.once('message', (m) => res(m.toString())));
  implSend.send(Buffer.from('__strport__'), 2, 7, String(srv5Port), '127.0.0.1');
  const strPortReply = await implSendReply;
  await new Promise((res) => implSend.close(res));

  // 5b. Implicit 'listening' on connect()
  const implConn = dgram.createSocket('udp4');
  let implConnListening = false;
  implConn.on('listening', () => { implConnListening = true; });
  await new Promise((res) => implConn.connect(srv5Port, '127.0.0.1', res));
  await new Promise((res) => implConn.close(res));

  // 5c. bind(0, 'localhost') immediately followed by send() + double-bind error
  const hostBind = dgram.createSocket('udp4');
  let doubleBindErr = null;
  hostBind.bind(0, 'localhost');
  try { hostBind.bind(0, '127.0.0.1'); } catch (e) { doubleBindErr = e.code; }
  const hostBindReply = new Promise((res) => hostBind.once('message', (m) => res(m.toString())));
  hostBind.send('after-host-bind', srv5Port, '127.0.0.1');
  const afterHostBind = await hostBindReply;
  const hostBindAddr = hostBind.address().address;
  await new Promise((res) => hostBind.close(res));

  // 5d. Aborting signal after close() must not throw and must allow subsequent listeners
  const ac = new AbortController();
  let afterSignalRan = false;
  const sigSock = dgram.createSocket({ type: 'udp4', signal: ac.signal });
  ac.signal.addEventListener('abort', () => { afterSignalRan = true; });
  await new Promise((res) => sigSock.close(res));
  ac.abort();

  // 5e. Connected UDP recv recovers after ECONNREFUSED from a closed port
  const tmpSrv = dgram.createSocket('udp4');
  await new Promise((res) => tmpSrv.bind(0, '127.0.0.1', res));
  const deadPort = tmpSrv.address().port;
  await new Promise((res) => tmpSrv.close(res));

  const recClient = dgram.createSocket('udp4');
  let sawConnRefused = false;
  recClient.on('error', (e) => { if (e.code === 'ECONNREFUSED') sawConnRefused = true; });
  await new Promise((res) => recClient.connect(deadPort, '127.0.0.1', res));
  recClient.send('ping-dead');
  await new Promise((res) => setTimeout(res, 40));
  recClient.disconnect();
  const recoveredReply = new Promise((res) => recClient.once('message', (m) => res(m.toString())));
  recClient.send('ping-live', srv5Port, '127.0.0.1');
  const recMsg = await recoveredReply;
  await Promise.all([
    new Promise((res) => recClient.close(res)),
    new Promise((res) => srv5.close(res)),
  ]);

  console.log(JSON.stringify({
    srvFam: srvAddr.family,
    received,
    replies,
    remMatches: rem.address === '127.0.0.1' && rem.port === srvAddr.port,
    connSendErr,
    notConnErr,
    ttl,
    mttl,
    mloop,
    bufsPositive: rcvSize > 0 && sndSize > 0,
    v6Res,
    implSendListening,
    strPortReply,
    implConnListening,
    doubleBindErr,
    afterHostBind,
    hostBindAddr,
    afterSignalRan,
    sawConnRefused,
    recMsg,
  }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);

    // Explicit failure check: unknown IPv6 multicast interface scope must error instead of falling back to 0.
    let bad_if = run_bin(
        shojs_bin(),
        &[
            "-e",
            "const dgram = require('node:dgram'); const s = dgram.createSocket('udp6'); s.bind(0, '::', () => { let bad1 = false, bad2 = false; try { s.setMulticastInterface('::%no_such_iface_99'); } catch (_) { bad1 = true; } try { s.addMembership('ff02::fb', '::%no_such_iface_99'); } catch (_) { bad2 = true; } console.log(bad1, bad2); s.close(); });",
        ],
        None,
    );
    assert_eq!(bad_if.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&bad_if.stdout).trim(), "true true");
}

#[test]
fn ab_tty_and_readline() {
    let tmp = TempDir::new("tty_readline");
    let script = tmp.path().join("tty_rl.mjs");
    fs::write(
        &script,
        r#"
import fs from 'node:fs';
import tty from 'node:tty';
import readline from 'node:readline';
import readlineP from 'node:readline/promises';
import { PassThrough } from 'node:stream';

async function main() {
  const tenLinesFile = process.argv[2];
  // 1. node:tty isatty (non-TTY under piped test runner) & TTY-only stdio properties
  const isTtyOut = {
    fd0: tty.isatty(0),
    fd1: tty.isatty(1),
    fdNeg: tty.isatty(-1),
    fdHigh: tty.isatty(9999),
    fdStr: tty.isatty('0'),
    procStdoutTty: process.stdout.isTTY === undefined,
    procStdinTty: process.stdin.isTTY === undefined,
    stdinSetRawUndef: process.stdin.setRawMode === undefined,
    stdoutClearLineUndef: process.stdout.clearLine === undefined,
    stdoutGetWinUndef: process.stdout.getWindowSize === undefined,
  };

  // 2. readline chunked line splitting (\r\n split across chunks, split multi-byte UTF-8, \r, \n, empty line, trailing partial)
  const src1 = new PassThrough();
  const rl1 = readline.createInterface({ input: src1, crlfDelay: Infinity });
  const lines1 = [];
  const closed1 = new Promise((res) => rl1.once('close', res));
  rl1.on('line', (l) => lines1.push(l));
  src1.write('first\r');
  src1.write('\nsecond\n\nthird\r');
  src1.write(Buffer.from([0x66, 0x6f, 0x75, 0x72, 0x20, 0xf0, 0x9f]));
  src1.write(Buffer.from([0x9a, 0x80]));
  src1.end();
  await closed1;

  // 3. for-await async iterator over readline Interface
  const src2 = new PassThrough();
  const rl2 = readline.createInterface({ input: src2 });
  queueMicrotask(() => src2.end('alpha\nbeta\r\ngamma'));
  const iterLines = [];
  for await (const line of rl2) {
    iterLines.push(line);
  }

  // 4. readline/promises question() + AbortSignal
  const qIn = new PassThrough();
  const qOut = new PassThrough();
  const qOutChunks = [];
  qOut.on('data', (c) => qOutChunks.push(c.toString()));
  const rlQ = readlineP.createInterface({ input: qIn, output: qOut });
  const pAns = rlQ.question('Name? ');
  qIn.write('Ada\n');
  const ans1 = await pAns;

  const ac = new AbortController();
  const pAborted = rlQ.question('Skip? ', { signal: ac.signal });
  ac.abort();
  let abortCode = null;
  try {
    await pAborted;
  } catch (e) {
    abortCode = e.code;
  }
  rlQ.close();

  // 5. ANSI cursor/clear helpers & emitKeypressEvents
  const ansiOut = new PassThrough();
  const ansiBuf = [];
  ansiOut.on('data', (c) => ansiBuf.push(c.toString()));
  readline.cursorTo(ansiOut, 4, 2);
  readline.moveCursor(ansiOut, 2, -1);
  readline.clearLine(ansiOut, 0);
  readline.clearScreenDown(ansiOut);

  const kpStream = new PassThrough();
  const keys = [];
  readline.emitKeypressEvents(kpStream);
  kpStream.on('keypress', (s, k) => keys.push({
    s: s === undefined ? null : s,
    name: k.name || null,
    seq: k.sequence,
    ctrl: k.ctrl,
    meta: k.meta,
    shift: k.shift,
  }));
  kpStream.write('a\r\x03\x1b[A\x1b[1;5C\x1b[3~\x1bOH\x1bOF\x1ba\x1b\r\x1b[Z😀');
  kpStream.end();

  // 6. Async pause/resume inside 'line' handler over fs.createReadStream must deliver all 10 lines
  const pausedLines = [];
  const rlPause = readline.createInterface({ input: fs.createReadStream(tenLinesFile) });
  await new Promise((resolve) => {
    rlPause.on('line', (line) => {
      pausedLines.push(line);
      rlPause.pause();
      setTimeout(() => { if (!rlPause.closed) rlPause.resume(); }, 2);
    });
    rlPause.on('close', resolve);
  });

  console.log(JSON.stringify({
    isTtyOut,
    lines1,
    iterLines,
    ans1,
    qOutStr: qOutChunks.join(''),
    abortCode,
    ansi: ansiBuf.join(''),
    keys,
    pausedLines,
  }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    let ten_lines = tmp.path().join("ten_lines.txt");
    fs::write(
        &ten_lines,
        (1..=10)
            .map(|i| format!("line-{i}"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    assert_ab_file(&script, &[ten_lines.to_str().unwrap()], 0, None);
}

#[test]
fn tty_real_pty_detects_tty_size_and_restores_raw_mode_on_exit() {
    use std::ffi::CStr;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::process::{Command, Stdio};

    // Allocate a Linux PTY pair using pure POSIX libc calls (`posix_openpt` / `grantpt` / `unlockpt` / `ptsname_r`).
    // SAFETY: Standard POSIX PTY master open.
    let master_raw = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
    assert!(master_raw >= 0, "posix_openpt failed");
    // SAFETY: Valid owned PTY master fd.
    let master = unsafe { OwnedFd::from_raw_fd(master_raw) };
    // SAFETY: Valid PTY master fd for `grantpt`/`unlockpt`.
    assert_eq!(unsafe { libc::grantpt(master.as_raw_fd()) }, 0);
    // SAFETY: Valid PTY master fd for `unlockpt`.
    assert_eq!(unsafe { libc::unlockpt(master.as_raw_fd()) }, 0);

    let mut name_buf = [0 as libc::c_char; 128];
    // SAFETY: Valid PTY master fd and stack buffer for `ptsname_r`.
    let rc_pts =
        unsafe { libc::ptsname_r(master.as_raw_fd(), name_buf.as_mut_ptr(), name_buf.len()) };
    assert_eq!(rc_pts, 0);
    // SAFETY: `ptsname_r` wrote a NUL-terminated path into `name_buf`.
    let slave_path = unsafe { CStr::from_ptr(name_buf.as_ptr()) };
    // SAFETY: Valid NUL-terminated slave PTY path.
    let slave_raw = unsafe { libc::open(slave_path.as_ptr(), libc::O_RDWR | libc::O_NOCTTY) };
    assert!(slave_raw >= 0, "open slave pty failed");
    // SAFETY: Valid owned PTY slave fd.
    let slave = unsafe { OwnedFd::from_raw_fd(slave_raw) };

    let ws = libc::winsize {
        ws_row: 33,
        ws_col: 111,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: Valid PTY slave fd and `winsize` struct for `TIOCSWINSZ`.
    let rc_ws = unsafe { libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ, &raw const ws) };
    assert_eq!(rc_ws, 0);

    // Record initial slave termios (`ICANON | ECHO` enabled).
    // SAFETY: `libc::termios` is POD and filled by `tcgetattr`.
    let mut before: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: Valid slave PTY fd.
    let rc_before = unsafe { libc::tcgetattr(slave.as_raw_fd(), &raw mut before) };
    assert_eq!(rc_before, 0);
    assert_ne!(before.c_lflag & libc::ICANON, 0);

    let slave_for_in = slave.try_clone().unwrap();
    let slave_for_out = slave.try_clone().unwrap();
    let script = r#"
const tty = require('node:tty');
process.stdin.setRawMode(true);
const ok = tty.isatty(0) && tty.isatty(1) && process.stdin.isTTY && process.stdout.isTTY
  && process.stdin.isRaw === true
  && process.stdout.columns === 111 && process.stdout.rows === 33;
process.exit(ok ? 0 : 2);
"#;
    let status = Command::new(shojs_bin())
        .args(["-e", script])
        .stdin(Stdio::from(slave_for_in))
        .stdout(Stdio::from(slave_for_out))
        .stderr(Stdio::piped())
        .status()
        .expect("spawn shojs on pty");
    assert_eq!(status.code(), Some(0), "shojs PTY check failed");

    // Verify `HostServiceBroker::shutdown`/`Drop` restored canonical & echo mode!
    // SAFETY: `libc::termios` is POD and filled by `tcgetattr`.
    let mut after: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: Valid slave PTY fd (still open).
    let rc_after = unsafe { libc::tcgetattr(slave.as_raw_fd(), &raw mut after) };
    assert_eq!(rc_after, 0);
    assert_ne!(
        after.c_lflag & libc::ICANON,
        0,
        "HostServiceBroker must restore ICANON on exit after setRawMode(true)"
    );
    assert_ne!(
        after.c_lflag & libc::ECHO,
        0,
        "HostServiceBroker must restore ECHO on exit after setRawMode(true)"
    );

    // 2. Verify raw mode is also restored when shojs is killed by SIGTERM!
    let slave_sig_in = slave.try_clone().unwrap();
    let slave_sig_out = slave.try_clone().unwrap();
    let mut sig_child = Command::new(shojs_bin())
        .args([
            "-e",
            "process.stdin.setRawMode(true); process.stdout.write('READY\\n'); setTimeout(() => {}, 10000);",
        ])
        .stdin(Stdio::from(slave_sig_in))
        .stdout(Stdio::from(slave_sig_out))
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn shojs for SIGTERM raw mode test");
    // Wait until child has enabled raw mode (ICANON cleared on slave PTY).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        // SAFETY: `libc::termios` is POD.
        let mut cur: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: Valid slave PTY fd.
        if unsafe { libc::tcgetattr(slave.as_raw_fd(), &raw mut cur) } == 0
            && (cur.c_lflag & libc::ICANON) == 0
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "child did not enter raw mode in time"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // SAFETY: Sending SIGTERM to our live child process.
    let rc_kill = unsafe { libc::kill(sig_child.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(rc_kill, 0);
    let _ = sig_child.wait().expect("wait sig_child");
    // SAFETY: `libc::termios` is POD.
    let mut after_sig: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: Valid slave PTY fd.
    let rc_after_sig = unsafe { libc::tcgetattr(slave.as_raw_fd(), &raw mut after_sig) };
    assert_eq!(rc_after_sig, 0);
    assert_ne!(
        after_sig.c_lflag & libc::ICANON,
        0,
        "SIGTERM handler must restore ICANON on raw-mode terminal"
    );
    assert_ne!(
        after_sig.c_lflag & libc::ECHO,
        0,
        "SIGTERM handler must restore ECHO on raw-mode terminal"
    );

    // 3. Verify dynamic columns/rows update and SIGWINCH 'resize' event!
    let tmp = TempDir::new("tty_resize_and_test");
    let resize_out_file = tmp.path().join("resize.txt");
    let slave_rs_in = slave.try_clone().unwrap();
    let slave_rs_out = slave.try_clone().unwrap();
    let mut rs_child = Command::new(shojs_bin())
        .args([
            "-e",
            "const fs = require('node:fs'); const out = process.argv[1]; const init = `${process.stdout.columns}x${process.stdout.rows}`; process.stdout.on('resize', () => { fs.writeFileSync(out, `${init}->${process.stdout.columns}x${process.stdout.rows}`); process.exit(0); }); fs.writeFileSync(out + '.ready', '1'); setTimeout(() => process.exit(3), 5000);",
            resize_out_file.to_str().unwrap(),
        ])
        .stdin(Stdio::from(slave_rs_in))
        .stdout(Stdio::from(slave_rs_out))
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn shojs for SIGWINCH test");
    let ready_file = tmp.path().join("resize.txt.ready");
    let ready_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !ready_file.exists() {
        assert!(
            std::time::Instant::now() < ready_deadline,
            "SIGWINCH test child did not become ready"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let ws2 = libc::winsize {
        ws_row: 44,
        ws_col: 132,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: Valid PTY slave fd and `winsize` struct.
    let rc_ws2 = unsafe { libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ, &raw const ws2) };
    assert_eq!(rc_ws2, 0);
    // SAFETY: Sending SIGWINCH to our live child process.
    let rc_winch = unsafe { libc::kill(rs_child.id() as libc::pid_t, libc::SIGWINCH) };
    assert_eq!(rc_winch, 0);
    let rs_status = rs_child.wait().expect("wait rs_child");
    assert_eq!(rs_status.code(), Some(0), "SIGWINCH resize child failed");
    assert_eq!(
        fs::read_to_string(&resize_out_file).unwrap(),
        "111x33->132x44"
    );

    // 4. Verify `shojs --test` running attached to a real PTY reports non-TTY for captured test stdout!
    let test_file = tmp.path().join("tty_capture.test.mjs");
    fs::write(
        &test_file,
        "import test from 'node:test'; import assert from 'node:assert/strict'; import tty from 'node:tty'; test('captured test stdout is not a TTY', () => { assert.equal(process.stdout.isTTY, undefined); assert.equal(tty.isatty(1), false); });\n",
    )
    .unwrap();
    let slave_t_in = slave.try_clone().unwrap();
    let slave_t_out = slave.try_clone().unwrap();
    let test_status = Command::new(shojs_bin())
        .args(["--test", test_file.to_str().unwrap()])
        .stdin(Stdio::from(slave_t_in))
        .stdout(Stdio::from(slave_t_out))
        .stderr(Stdio::piped())
        .status()
        .expect("run shojs --test on PTY");
    assert_eq!(
        test_status.code(),
        Some(0),
        "shojs --test on PTY must report non-TTY for captured stdout"
    );
}

#[test]
fn ab_child_process_fork_ipc() {
    let tmp = TempDir::new("fork_ipc");

    // Child 1: bidirectional JSON IPC + disconnect
    let child_json = tmp.path().join("child_json.mjs");
    fs::write(
        &child_json,
        r#"
const envHidden = process.env.NODE_CHANNEL_FD === undefined;
process.on('message', (msg) => {
  if (msg.type === 'ping') {
    process.send({ type: 'pong', val: msg.val * 2, envHidden, arg: process.argv[2] });
  } else if (msg.type === 'bye') {
    process.send({ type: 'bye-ack' }, () => {
      process.disconnect();
    });
  }
});
"#,
    )
    .unwrap();

    // Child 2: silent stdout capture + quick exit without message listener
    let child_silent = tmp.path().join("child_silent.mjs");
    fs::write(
        &child_silent,
        "console.log('silent-child-output', typeof process.send, process.connected);\n",
    )
    .unwrap();

    // Child 3: advanced structured serialization (BigInt, Map, Set, Date, Uint8Array)
    let child_adv = tmp.path().join("child_adv.mjs");
    fs::write(
        &child_adv,
        r#"
process.on('message', (msg) => {
  process.send({
    big: msg.big + 1n,
    mapVal: msg.map.get('k'),
    setHas: msg.set.has(42),
    ts: msg.date.getTime(),
    bytesSum: msg.bytes.reduce((a, b) => a + b, 0),
    selfEq: msg.self === msg,
  }, () => process.disconnect());
});
"#,
    )
    .unwrap();

    let parent = tmp.path().join("parent.mjs");
    fs::write(
        &parent,
        r#"
import { fork } from 'node:child_process';
import path from 'node:path';

async function main() {
  const dir = process.argv[2];

  // 1. Bidirectional JSON IPC
  const c1 = fork(path.join(dir, 'child_json.mjs'), ['hello-arg']);
  const msgs1 = [];
  let c1Disconnected = false;
  c1.on('disconnect', () => { c1Disconnected = true; });
  const c1Done = new Promise((res) => c1.on('close', (code) => res(code)));
  c1.on('message', (m) => {
    msgs1.push(m);
    if (m.type === 'pong') c1.send({ type: 'bye' });
  });
  c1.send({ type: 'ping', val: 21 });
  const code1 = await c1Done;

  // 2. silent: true captures child stdout & child without message listener exits cleanly
  const c2 = fork(path.join(dir, 'child_silent.mjs'), [], { silent: true });
  const c2Out = [];
  c2.stdout.on('data', (d) => c2Out.push(d.toString()));
  const code2 = await new Promise((res) => c2.on('close', res));

  // 3. serialization: 'advanced' (BigInt, Map, Set, Date, Uint8Array, cyclic graph)
  const c3 = fork(path.join(dir, 'child_adv.mjs'), [], { serialization: 'advanced' });
  const advReplyP = new Promise((res) => c3.once('message', res));
  const code3P = new Promise((res) => c3.on('close', res));
  const payload3 = {
    big: 9007199254740993n,
    map: new Map([['k', 'v']]),
    set: new Set([42]),
    date: new Date(1700000000000),
    bytes: new Uint8Array([10, 20, 30]),
  };
  payload3.self = payload3;
  c3.send(payload3);
  const [advReply, code3] = await Promise.all([advReplyP, code3P]);

  console.log(JSON.stringify({
    msgs1,
    c1Disconnected,
    c1ConnectedAfter: c1.connected,
    code1,
    c2Out: c2Out.join('').trim(),
    code2,
    advBig: advReply.big.toString(),
    advMapVal: advReply.mapVal,
    advSetHas: advReply.setHas,
    advTs: advReply.ts,
    advBytesSum: advReply.bytesSum,
    advSelfEq: advReply.selfEq,
    code3,
  }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    assert_ab_file(&parent, &[tmp.path().to_str().unwrap()], 0, None);
}

#[test]
fn ab_child_process_fork_edge_cases_stdio_buffering_and_sandbox() {
    let tmp = TempDir::new("fork_edge");

    // 1. Child that dies immediately before reading IPC (triggers ECONNRESET on Linux AF_UNIX)
    let child_die = tmp.path().join("child_die.mjs");
    fs::write(&child_die, "process.exit(7);\n").unwrap();

    // 2a. Child that sends a 180 KB trailing payload (>64 KiB read chunk) and exits cleanly
    let child_large_drain = tmp.path().join("child_large_drain.mjs");
    fs::write(
        &child_large_drain,
        "process.send({ seq: 1, big: 'X'.repeat(180_000) }, () => process.disconnect());\n",
    )
    .unwrap();

    // 2b. Child that calls process.send() twice synchronously then process.exit(0)
    let child_multi_send = tmp.path().join("child_multi_send.mjs");
    fs::write(
        &child_multi_send,
        "process.send({ progress: 100 });\nprocess.send({ result: 42 });\nprocess.exit(0);\n",
    )
    .unwrap();

    // 3. Child that delays before registering process.on('message') (early message buffering)
    let child_late = tmp.path().join("child_late.mjs");
    fs::write(
        &child_late,
        r#"
setTimeout(() => {
  process.on('message', (msg) => {
    process.send({ got: msg.job }, () => process.disconnect());
  });
}, 35);
"#,
    )
    .unwrap();

    // 4. Child for stdio array/string tests
    let child_echo = tmp.path().join("child_echo.mjs");
    fs::write(&child_echo, "process.stdout.write('ECHO_OUT');\n").unwrap();

    // 5. Child that reads inherited stdin and sends it back over IPC
    let child_stdin = tmp.path().join("child_stdin.mjs");
    fs::write(
        &child_stdin,
        r#"
let data = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (c) => { data += c; });
process.stdin.on('end', () => {
  process.send({ stdinData: data });
  process.exit(0);
});
"#,
    )
    .unwrap();

    // 6. Child that sleeps for unref() test
    let child_sleep = tmp.path().join("child_sleep.mjs");
    fs::write(&child_sleep, "setTimeout(() => {}, 4000);\n").unwrap();

    // 7. Child that sends a >16 MiB (17 MiB) IPC message
    let child_huge = tmp.path().join("child_huge.mjs");
    fs::write(
        &child_huge,
        "process.send({ huge: 'A'.repeat(1024).repeat(17 * 1024) }, () => process.disconnect());\n",
    )
    .unwrap();

    // 8. Child that never reads IPC and gets killed while queued writes are pending
    let child_sink = tmp.path().join("child_sink.mjs");
    fs::write(&child_sink, "setTimeout(() => {}, 5000);\n").unwrap();

    let parent = tmp.path().join("parent_edge.mjs");
    fs::write(
        &parent,
        r#"
import { fork } from 'node:child_process';
import path from 'node:path';

async function main() {
  const dir = process.argv[2];

  // 1. Dead child with unread IPC message must NOT crash parent with ECONNRESET
  const cDie = fork(path.join(dir, 'child_die.mjs'));
  const dieCloseP = new Promise((res) => cDie.on('close', (code) => res(code)));
  cDie.send({ init: 1 });
  const dieCode = await dieCloseP;

  // 2a. Large trailing 180 KB message drained completely across child exit
  const cDrain = fork(path.join(dir, 'child_large_drain.mjs'));
  const drainMsgs = [];
  const drainCloseP = new Promise((res) => cDrain.on('close', (code) => res(code)));
  cDrain.on('message', (m) => drainMsgs.push({ seq: m.seq, bigLen: m.big.length }));
  const drainCode = await drainCloseP;

  // 2b. Multiple sequential process.send() calls immediately before process.exit(0)
  const cMulti = fork(path.join(dir, 'child_multi_send.mjs'));
  const multiMsgs = [];
  const multiCloseP = new Promise((res) => cMulti.on('close', (code) => res(code)));
  cMulti.on('message', (m) => multiMsgs.push(m));
  const multiCode = await multiCloseP;

  // 3. Early message sent before child registers process.on('message')
  const cLate = fork(path.join(dir, 'child_late.mjs'));
  const lateCloseP = new Promise((res) => cLate.on('close', res));
  const lateReplyP = new Promise((res) => cLate.once('message', res));
  cLate.send({ job: 99 });
  const [lateReply] = await Promise.all([lateReplyP, lateCloseP]);

  // 4. stdio options: array inherit, string 'pipe', and missing 'ipc' error
  const cInh = fork(path.join(dir, 'child_echo.mjs'), [], { stdio: ['inherit', 'inherit', 'inherit', 'ipc'] });
  const inhStdoutNull = cInh.stdout === null;
  await new Promise((res) => cInh.on('close', res));

  const cPipe = fork(path.join(dir, 'child_echo.mjs'), [], { stdio: 'pipe' });
  let pipeOut = '';
  cPipe.stdout.on('data', (d) => { pipeOut += d.toString(); });
  await new Promise((res) => cPipe.on('close', res));

  let noIpcCode = null;
  try {
    fork(path.join(dir, 'child_echo.mjs'), [], { stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (e) {
    noIpcCode = e.code;
  }

  // 5. Real stdin inheritance on default fork()
  const cIn = fork(path.join(dir, 'child_stdin.mjs'));
  const inCloseP = new Promise((res) => cIn.on('close', res));
  const inReplyP = new Promise((res) => cIn.once('message', res));
  const [stdinReply] = await Promise.all([inReplyP, inCloseP]);

  // 6. >16 MiB (17 MiB) IPC message succeeds without crashing
  const cHuge = fork(path.join(dir, 'child_huge.mjs'));
  const hugeCloseP = new Promise((res) => cHuge.on('close', res));
  const hugeMsgP = new Promise((res) => cHuge.once('message', res));
  const [hugeMsg] = await Promise.all([hugeMsgP, hugeCloseP]);

  // 7. Queued write callbacks settle when channel breaks / child is killed
  const cSink = fork(path.join(dir, 'child_sink.mjs'));
  cSink.on('error', () => {});
  const sinkCloseP = new Promise((res) => cSink.on('close', res));
  const bigStr = 'Z'.repeat(1024).repeat(1024);
  const sendPromises = [];
  for (let i = 0; i < 8; i++) {
    sendPromises.push(new Promise((resolve) => {
      cSink.send(bigStr, (err) => resolve(err ? 'err' : 'ok'));
    }));
  }
  cSink.kill('SIGKILL');
  const [sendSettled] = await Promise.all([Promise.all(sendPromises), sinkCloseP]);

  console.log(JSON.stringify({
    dieCode,
    drainMsgs,
    drainCode,
    multiMsgs,
    multiCode,
    lateReply,
    inhStdoutNull,
    pipeOut,
    noIpcCode,
    stdinReply,
    hugeLen: hugeMsg.huge.length,
    allSendSettled: sendSettled.length === 8,
  }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    let run_with_stdin = |bin: &str| {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let mut child = Command::new(bin)
            .args([parent.to_str().unwrap(), tmp.path().to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn parent_edge");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"stdin-passed-through")
            .unwrap();
        child.wait_with_output().expect("wait parent_edge")
    };
    let sho_out = run_with_stdin(shojs_bin());
    let node_out = run_with_stdin("node");
    assert_eq!(
        sho_out.status.code(),
        Some(0),
        "shojs stderr: {}",
        String::from_utf8_lossy(&sho_out.stderr)
    );
    assert_eq!(
        node_out.status.code(),
        Some(0),
        "node stderr: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    let sho_stdout = String::from_utf8_lossy(&sho_out.stdout);
    let node_stdout = String::from_utf8_lossy(&node_out.stdout);
    assert_eq!(sho_stdout, node_stdout, "A/B mismatch for fork edge cases");
    assert!(
        sho_stdout.starts_with("ECHO_OUT{"),
        "unexpected stdout: {sho_stdout}"
    );
    assert!(sho_stdout.contains("\"dieCode\":7"));
    assert!(sho_stdout.contains("\"bigLen\":180000"));
    assert!(sho_stdout.contains("\"multiMsgs\":[{\"progress\":100},{\"result\":42}]"));
    assert!(sho_stdout.contains("\"got\":99"));
    assert!(sho_stdout.contains("\"stdinData\":\"stdin-passed-through\""));
    assert!(sho_stdout.contains("\"hugeLen\":17825792"));
    assert!(sho_stdout.contains("\"allSendSettled\":true"));

    // 8. Verify default fork() + disconnect() + unref() lets parent exit promptly without waiting for child
    let unref_parent = tmp.path().join("unref_parent.mjs");
    fs::write(
        &unref_parent,
        r#"
import { fork } from 'node:child_process';
import path from 'node:path';
const c = fork(path.join(process.argv[2], 'child_sleep.mjs'));
c.disconnect();
c.unref();
"#,
    )
    .unwrap();
    let t0 = std::time::Instant::now();
    let unref_out = run_bin(
        shojs_bin(),
        &[unref_parent.to_str().unwrap(), tmp.path().to_str().unwrap()],
        None,
    );
    let elapsed = t0.elapsed();
    assert_eq!(
        unref_out.status.code(),
        Some(0),
        "unref parent failed: {}",
        String::from_utf8_lossy(&unref_out.stderr)
    );
    assert!(
        elapsed < std::time::Duration::from_millis(2500),
        "unref'd forked child kept parent alive ({elapsed:?})"
    );

    // 9. Verify process.execArgv and sandbox propagation (`--deny-net`, `-r`) into forked children,
    //    even when caller overrides `execArgv: []`!
    let preload = tmp.path().join("preload.cjs");
    fs::write(&preload, "globalThis.__PRELOADED = 'yes';\n").unwrap();
    let net_child = tmp.path().join("net_child.mjs");
    fs::write(
        &net_child,
        r#"
import dgram from 'node:dgram';
let netDenied = false;
try {
  const s = dgram.createSocket('udp4');
  s.close();
} catch (e) {
  netDenied = e.code === 'EACCES' || e.code === 'EPERM';
}
process.send({ preloaded: globalThis.__PRELOADED || null, netDenied, hasDenyNet: process.execArgv.includes('--deny-net') });
process.exit(0);
"#,
    )
    .unwrap();
    let sandbox_parent = tmp.path().join("sandbox_parent.mjs");
    fs::write(
        &sandbox_parent,
        r#"
import { fork } from 'node:child_process';
import path from 'node:path';
async function main() {
  const dir = process.argv[2];
  const c1 = fork(path.join(dir, 'net_child.mjs'));
  const c1CloseP = new Promise((res) => c1.on('close', res));
  const c1MsgP = new Promise((res) => c1.once('message', res));
  const [m1] = await Promise.all([c1MsgP, c1CloseP]);
  const c2 = fork(path.join(dir, 'net_child.mjs'), [], { execArgv: ['--allow-net=all'] });
  const c2CloseP = new Promise((res) => c2.on('close', res));
  const c2MsgP = new Promise((res) => c2.once('message', res));
  const [m2] = await Promise.all([c2MsgP, c2CloseP]);
  console.log(JSON.stringify({ parentExecArgvHasDenyNet: process.execArgv.includes('--deny-net'), m1, m2 }));
}
main().catch((err) => { console.error(err); process.exit(1); });
"#,
    )
    .unwrap();
    let sb_out = run_bin(
        shojs_bin(),
        &[
            "--deny-net",
            "-r",
            preload.to_str().unwrap(),
            sandbox_parent.to_str().unwrap(),
            tmp.path().to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        sb_out.status.code(),
        Some(0),
        "sandbox fork stderr: {}",
        String::from_utf8_lossy(&sb_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&sb_out.stdout).trim(),
        r#"{"parentExecArgvHasDenyNet":true,"m1":{"preloaded":"yes","netDenied":true,"hasDenyNet":true},"m2":{"preloaded":null,"netDenied":true,"hasDenyNet":true}}"#
    );
}

#[test]
fn ab_package_self_reference_and_sync_conditions() {
    let tmp = TempDir::new("package-self");
    let root = tmp.path();
    let nested = root.join("src");
    let other = root.join("node_modules/@demo/app");
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir_all(&other).unwrap();
    fs::write(other.join("index.js"), "module.exports = 'other'").unwrap();
    fs::write(
        root.join("package.json"),
        r#"{"name":"@demo/app","exports":{
          ".":{"module-sync":"./sync.mjs","default":"./fallback.cjs"},
          "./feature":{"require":"./c.cjs","import":"./i.mjs"}
        }}"#,
    )
    .unwrap();
    for (file, body) in [
        ("sync.mjs", "export const value = 'sync'"),
        ("fallback.cjs", "exports.value = 'fallback'"),
        ("c.cjs", "module.exports = 'cjs'"),
        ("i.mjs", "export default 'esm'"),
    ] {
        fs::write(root.join(file), body).unwrap();
    }
    let script = nested.join("main.mjs");
    fs::write(
        &script,
        r#"
import { createRequire } from 'node:module';
import { value } from '@demo/app';
import feature from '@demo/app/feature';
const require = createRequire(import.meta.url);
console.log(value, require('@demo/app').value, feature,
            require('@demo/app/feature'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("sync sync esm cjs\n"));

    fs::write(nested.join("package.json"), "{}").unwrap();
    fs::write(&script, "import x from '@demo/app'; console.log(x)").unwrap();
    assert_ab_file(&script, &[], 0, Some("other\n"));
}

#[test]
fn ab_package_private_imports_and_export_errors() {
    let tmp = TempDir::new("package-map");
    let root = tmp.path();
    let pkg = root.join("node_modules/mapped");
    fs::create_dir_all(pkg.join("private")).unwrap();
    fs::write(
        root.join("package.json"),
        r##"{"imports":{"#local":"./local.mjs"}}"##,
    )
    .unwrap();
    fs::write(root.join("local.mjs"), "export default 42").unwrap();
    fs::write(
        pkg.join("package.json"),
        r#"{"exports":{
        "./*":"./*.js","./private/*":null,
        "./invalid":"index.js","./missing":"./index",
        "./blocked":{"node":null,"default":"./index.js"},
        "./traversal":"./private/../index.js"
    }}"#,
    )
    .unwrap();
    fs::write(pkg.join("private/x.js"), "module.exports = 1").unwrap();
    fs::write(pkg.join("index.js"), "module.exports = 2").unwrap();
    let script = root.join("main.mjs");
    fs::write(
        &script,
        r#"
import { createRequire } from 'node:module';
import local from '#local';
const require = createRequire(import.meta.url);
try {
  console.log(local, import.meta.resolve('#local').endsWith('/local.mjs'));
} catch (e) { console.log(e.code); }
for (const name of ['mapped/private/x', 'mapped/blocked', 'mapped/invalid',
                    'mapped/traversal', 'mapped/missing']) {
  try { console.log(require(name)); } catch (e) { console.log(e.code); }
  try { await import(name); console.log('loaded'); }
  catch (e) { console.log(e.code); }
}
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "42 true\n",
            "ERR_PACKAGE_PATH_NOT_EXPORTED\nERR_PACKAGE_PATH_NOT_EXPORTED\n",
            "ERR_PACKAGE_PATH_NOT_EXPORTED\nERR_PACKAGE_PATH_NOT_EXPORTED\n",
            "ERR_INVALID_PACKAGE_TARGET\nERR_INVALID_PACKAGE_TARGET\n",
            "ERR_INVALID_PACKAGE_TARGET\nERR_INVALID_PACKAGE_TARGET\n",
            "MODULE_NOT_FOUND\nERR_MODULE_NOT_FOUND\n"
        )),
    );
}

#[test]
fn ab_cached_require_tracks_module_eviction() {
    let tmp = TempDir::new("package-cache");
    let root = tmp.path();
    let pkg = root.join("node_modules/cacheable");
    fs::create_dir_all(&pkg).unwrap();
    fs::write(pkg.join("package.json"), r#"{"exports":"./entry.cjs"}"#).unwrap();
    fs::write(pkg.join("entry.cjs"), "module.exports = {}").unwrap();
    let script = root.join("main.cjs");
    fs::write(
        &script,
        r#"
const fs = require('node:fs');
const path = require.resolve('cacheable');
const first = require('cacheable');
// Leave Node's transient main-module stat cache before changing files.
setImmediate(() => {
  fs.unlinkSync(path);
  console.log(require('cacheable') === first);
  try { require.resolve('cacheable'); } catch (e) { console.log(e.code); }
  delete require.cache[path];
  try { require('cacheable'); } catch (e) { console.log(e.code); }
  fs.writeFileSync(path, 'module.exports = 17');
  console.log(require('cacheable'));
  fs.writeFileSync(path, 'module.exports = {}');
});
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("true\nMODULE_NOT_FOUND\nMODULE_NOT_FOUND\n17\n"),
    );
}

#[test]
fn ab_repeated_dynamic_import_preserves_namespace_after_unlink() {
    let tmp = TempDir::new("esm-cache");
    let root = tmp.path();
    let pkg = root.join("node_modules/cacheable");
    fs::create_dir_all(&pkg).unwrap();
    fs::write(pkg.join("package.json"), r#"{"exports":"./entry.mjs"}"#).unwrap();
    fs::write(pkg.join("entry.mjs"), "export default 11").unwrap();
    let script = root.join("main.mjs");
    fs::write(
        &script,
        r#"
import fs from 'node:fs';
const a = await import('cacheable');
const path = './node_modules/cacheable/entry.mjs';
fs.unlinkSync(path);
try {
  console.log(a === await import('cacheable'), a.default);
} finally {
  fs.writeFileSync(path, 'export default 11');
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true 11\n"));
}

#[test]
fn ab_package_symlinks_share_identity_and_sync_rejects_async_graphs() {
    let tmp = TempDir::new("package-link");
    let root = tmp.path();
    let modules = root.join("node_modules");
    let package = modules.join("original");
    fs::create_dir_all(&package).unwrap();
    std::os::unix::fs::symlink(&package, modules.join("alias")).unwrap();
    fs::write(
        package.join("package.json"),
        r#"{"exports":{
          ".":"./entry.cjs",
          "./async":{"module-sync":"./async.mjs","default":"./entry.cjs"}
        }}"#,
    )
    .unwrap();
    fs::write(package.join("entry.cjs"), "module.exports = {}").unwrap();
    fs::write(package.join("async.mjs"), "export default await 13").unwrap();
    let script = root.join("main.cjs");
    fs::write(
        &script,
        r#"
const first = require('original');
console.log(first === require('alias'));
console.log(require.resolve('original') === require.resolve('alias'));
try { require('alias/async'); } catch (e) { console.log(e.code); }
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("true\ntrue\nERR_REQUIRE_ASYNC_MODULE\n"),
    );
}

#[test]
fn ab_process_identity_and_legacy_constants() {
    let tmp = TempDir::new("identity");
    let script = tmp.path().join("identity.cjs");
    fs::write(
        &script,
        r#"
const user = require('os').userInfo();
console.log(process.getuid() === user.uid, process.getgid() === user.gid);
const c = require('constants');
console.log(c.hasOwnProperty('O_RDONLY'), c.O_RDONLY, c.ENOENT, c.SIGINT, c === require('node:constants'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true true\ntrue 0 2 2 true\n"));
}

#[test]
fn ab_detached_console_formats_nested_arguments() {
    let tmp = TempDir::new("inspect");
    let script = tmp.path().join("log.cjs");
    fs::write(
        &script,
        r#"
const log = console.log;
log('parsed', {foo: 'bar', argv: {
  remain: ['file'], cooked: ['--foo', 'bar', '--', 'file'],
  original: ['--foo=bar', '--', 'file']
}});
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "parsed {\n  foo: 'bar',\n  argv: {\n    remain: [ 'file' ],\n",
            "    cooked: [ '--foo', 'bar', '--', 'file' ],\n",
            "    original: [ '--foo=bar', '--', 'file' ]\n  }\n}\n"
        )),
    );
}

#[test]
fn ab_named_function_expressions_keep_the_original_closure() {
    let tmp = TempDir::new("self");
    let script = tmp.path().join("self.cjs");
    fs::write(
        &script,
        r#"
function make(x) {
  return function named(n) {
    return n ? named(n - 1) : [named, named.options + x];
  };
}
const a = make(3), b = make(8);
a.options = 5;
b.options = 7;
console.log(a(1)[0] === a, b(1)[0] === b, a(0)[1], b(0)[1]);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true true 8 15\n"));
}

#[test]
fn ab_legacy_string_escapes_follow_strictness() {
    let tmp = TempDir::new("escapes");
    let script = tmp.path().join("test.cjs");
    fs::write(
        &script,
        r#"
console.log('\033'.charCodeAt(0), '\400', '\378'.charCodeAt(0), '\8\9');
for (const src of ['"\\123"; "use strict";','"use strict"; return "\\123" + 1;',
                   '"use strict"; "\\033"', '"use strict"; "\\9"', '`\\123`']) {
  try { Function(src); } catch(e) { console.log(e.name); }
}
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("27  0 31 89\nSyntaxError\nSyntaxError\nSyntaxError\nSyntaxError\nSyntaxError\n"),
    );
}

#[test]
fn ab_substr_uses_utf16_start_and_length() {
    let tmp = TempDir::new("substr");
    let script = tmp.path().join("test.cjs");
    fs::write(
        &script,
        r#"
console.log('v20.1'.substr(0,4), 'ab😀c'.substr(-3,2),
  'xyz'.substr(-Infinity,1), 'abc'.substr(1,Infinity));
console.log('x'.substr(0,-1).length, 'hi'.substr(1));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("v20. 😀 x bc\n0 i\n"));
}

#[test]
fn ab_optional_chain_skips_remaining_links_only_on_short_circuit() {
    let tmp = TempDir::new("chain");
    let script = tmp.path().join("chain.cjs");
    fs::write(
        &script,
        r#"
function test(obj) {
  let calls = 0;
  console.log(obj.name?.toLowerCase().split(' ').join('-'));
  console.log(obj.f?.(++calls).value, obj.name?.[calls++].length, calls);
  try { console.log((obj.name?.toLowerCase()).length); }
  catch (e) { console.log(e.name); }
}
test({ name: null });
test({ name: 'CI JOB', f() { return { value: 3 }; } });
try { ({}).missing?.x; ({ a: {} }).a?.missing.value; }
catch (e) { console.log(e.name); }
(async () => console.log((await Promise.resolve(null))?.x.y))();
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "undefined\nundefined undefined 0\nTypeError\n",
            "ci-job\n3 1 2\n6\nTypeError\nundefined\n"
        )),
    );
}

#[test]
fn version_metadata_matches_synchronous_module_support() {
    let out = run_bin(
        shojs_bin(),
        &[
            "-e",
            "console.log(process.version, process.versions.node,
                         process.features.require_module,
                         process.versions.shojs)",
        ],
        None,
    );
    assert!(out.status.success(), "{out:?}");
    let expected = concat!("v22.12.0 22.12.0 true ", env!("CARGO_PKG_VERSION"), "\n");
    assert_eq!(out.stdout, expected.as_bytes());
}

#[test]
fn ab_numeric_open_flags_use_linux_values() {
    let tmp = TempDir::new("flags");
    let script = tmp.path().join("flags.cjs");
    fs::write(
        &script,
        r#"
const fs = require('node:fs');
const c = fs.constants;
const fd = fs.openSync('test', c.O_CREAT | c.O_EXCL | c.O_WRONLY);
fs.writeSync(fd, Buffer.from('hello'));
fs.closeSync(fd);
const r = fs.openSync('test', c.O_RDONLY);
const buf = Buffer.alloc(5);
fs.readSync(r, buf, 0, 5, 0);
fs.closeSync(r);
fs.unlinkSync('test');
console.log(buf.toString(), c.O_WRONLY, c.O_CREAT, c.O_EXCL);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("hello 1 64 128\n"));
}

#[test]
fn ab_async_object_method_does_not_turn_commonjs_into_esm() {
    let tmp = TempDir::new("async-method");
    let script = tmp.path().join("main.cjs");
    fs::write(
        tmp.path().join("plugin.js"),
        "module.exports = {async finalize(x) { return await x }}",
    )
    .unwrap();
    fs::write(
        &script,
        "require('./plugin').finalize(42).then(console.log)",
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("42\n"));
}

#[test]
fn ab_string_normalize_preserves_unpaired_surrogates() {
    let tmp = TempDir::new("normalize");
    let script = tmp.path().join("normalize.cjs");
    fs::write(
        &script,
        r#"
console.log('e\u0301'.normalize(), 'é'.normalize('NFD').length);
console.log('ﬃ'.normalize('NFKC'), '①'.normalize('NFKD'));
console.log('e\ud800\u0301'.normalize().charCodeAt(1));
try { 'a'.normalize('bad') } catch (e) { console.log(e.name) }
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("é 2\nffi 1\n55296\nRangeError\n"));
}

#[test]
fn ab_string_trim_aliases_share_function_identity() {
    let tmp = TempDir::new("trim");
    let script = tmp.path().join("trim.cjs");
    fs::write(
        &script,
        r#"
const p = String.prototype;
console.log(p.trimLeft === p.trimStart, p.trimRight === p.trimEnd);
console.log(' test '.trimRight().length);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true true\n5\n"));
}

#[test]
fn nested_callbacks_leave_room_for_error_recovery() {
    let out = run_bin(
        shojs_bin(),
        &[
            "-e",
            r#"
function nest(n) {
  return n ? [n].map(x => nest(x - 1))[0] : 'done';
}
console.log(nest(50));
try { nest(10000); } catch (e) { console.log(e.name); }
console.log(nest(2));
"#,
        ],
        None,
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(out.stdout, b"done\nRangeError\ndone\n");
}

#[test]
fn ab_from_entries_reads_iterables_and_closes_on_error() {
    let tmp = TempDir::new("entries");
    let script = tmp.path().join("entries.cjs");
    fs::write(
        &script,
        r#"
const sym = Symbol();
const result = Object.fromEntries(new Map([['__proto__', 42], [sym, 'ok']]));
console.log(result.__proto__, result[sym], Object.getPrototypeOf(result) === Object.prototype);
function* bad() { try { yield null; } finally { console.log('closed'); } }
try { Object.fromEntries(bad()); } catch (e) { console.log(e.name); }
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("42 ok true\nclosed\nTypeError\n"));
}

#[test]
fn ab_regexp_split_reuses_long_input_and_preserves_captures() {
    let tmp = TempDir::new("split");
    let script = tmp.path().join("split.cjs");
    fs::write(
        &script,
        r#"
const input = '0'.repeat(100000) + '  end';
const parts = input.split(/(\s+)/);
console.log(parts[0].length, parts[1].length, parts[2]);
console.log('a😀b'.split(/(?:)/u).join('-'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("100000 2 end\na-😀-b\n"));
}

#[test]
fn ab_module_compile_hook_wraps_required_files() {
    let tmp = TempDir::new("compile-hook");
    let script = tmp.path().join("main.cjs");
    fs::write(tmp.path().join("value.js"), "module.exports = 17").unwrap();
    fs::write(
        &script,
        r#"
const Module = require('module');
const compile = Module.prototype._compile;
Module.prototype._compile = function (source, filename) {
  console.log(filename === this.filename);
  return compile.call(this, source.replace('17', '42'), filename);
};
console.log(require('./value'), require('./value'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true\n42 42\n"));
}

#[test]
fn ab_async_hooks_track_resource_scope_and_disable() {
    let tmp = TempDir::new("async-hook");
    let script = tmp.path().join("main.cjs");
    fs::write(
        &script,
        r#"
const {createHook, AsyncResource, executionAsyncId} = require('async_hooks');
const events = [];
let tracked;
const hook = createHook({
  init(id, type, trigger, resource) {
    if (type === 'custom') {
      tracked = id;
      events.push(type, trigger === executionAsyncId(), resource.asyncId() === id);
    }
  },
  before(id) { if (id === tracked) events.push('before') },
  after(id) { if (id === tracked) events.push('after') },
  destroy(id) { if (id === tracked) events.push('destroy') },
});
hook.enable().enable();
const r = new AsyncResource('custom');
r.runInAsyncScope(() => events.push(executionAsyncId() === tracked));
r.emitDestroy();
setImmediate(() => {
  hook.disable().disable();
  new AsyncResource('custom');
  console.log(events.join(' '));
  try { createHook({init: 1}) } catch (e) { console.log(e.code) }
});
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("custom true true before true after destroy\nERR_ASYNC_CALLBACK\n"),
    );
}

#[test]
fn ab_event_aliases_do_not_redispatch_to_overrides() {
    let tmp = TempDir::new("events");
    let script = tmp.path().join("events.cjs");
    fs::write(
        &script,
        r#"
const E = require('events').EventEmitter;
class Stream extends E {
  addListener(...args) { return this.on(...args); }
  removeListener(...args) { return this.off(...args); }
}
const s = new Stream();
const cb = () => console.log('called');
s.addListener('x', cb).emit('x');
s.removeListener('x', cb).emit('x');
console.log(E.prototype.on === E.prototype.addListener);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("called\ntrue\n"));
}

#[test]
fn ab_capture_stack_trace_uses_calling_module() {
    let tmp = TempDir::new("stack");
    let script = tmp.path().join("stack.cjs");
    fs::write(
        &script,
        r#"
const obj = {};
Error.captureStackTrace(obj);
console.log(obj.stack.includes(__filename), Object.keys(obj).length);
Error.stackTraceLimit = 1;
Error.prepareStackTrace = (target, frames) =>
  [target === obj, frames.length, frames[0].getFileName() === __filename];
Error.captureStackTrace(obj);
console.log(obj.stack.join(' '));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true 0\ntrue 1 true\n"));
}

#[test]
fn ab_deep_require_with_compile_interceptor() {
    let tmp = TempDir::new("require-depth");
    let script = tmp.path().join("main.cjs");
    fs::write(
        &script,
        r#"
const M = require('module');
const compile = M.prototype._compile;
M.prototype._compile = function (...args) { return compile.apply(this, args); };
console.log(require('./0'));
"#,
    )
    .unwrap();
    for i in 0..28 {
        let src = format!("module.exports = require('./{}');", i + 1);
        fs::write(tmp.path().join(format!("{i}.js")), src).unwrap();
    }
    fs::write(tmp.path().join("28.js"), "module.exports = 42;").unwrap();
    assert_ab_file(&script, &[], 0, Some("42\n"));
}

#[test]
fn ab_module_subclass_load_respects_require_override() {
    let tmp = TempDir::new("module-load");
    let script = tmp.path().join("entry.cjs");
    fs::write(
        tmp.path().join("child.js"),
        "module.exports = require('path').sep",
    )
    .unwrap();
    fs::write(
        &script,
        r#"
const Module = require('module');
class Child extends Module {
  require(id) { return id === 'path' ? { sep: 'mock' } : super.require(id); }
}
const file = require.resolve('./child');
const child = new Child(file, module);
child.load(file);
console.log(child.exports, child.loaded);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("mock true\n"));
}

#[test]
fn ab_stack_capture_excludes_helper_module() {
    let tmp = TempDir::new("stack-helper");
    let script = tmp.path().join("entry.cjs");
    fs::write(
        tmp.path().join("helper.js"),
        r#"
module.exports = function helper() {
  const obj = {};
  Error.captureStackTrace(obj, helper);
  return obj.stack[0].getFileName();
};
"#,
    )
    .unwrap();
    fs::write(
        &script,
        r#"
Error.prepareStackTrace = (_, sites) => sites;
console.log(require('./helper')() === __filename);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true\n"));
}

#[test]
fn ab_http2_header_and_status_constants() {
    let tmp = TempDir::new("http2");
    let script = tmp.path().join("constants.cjs");
    fs::write(
        &script,
        r#"
const c = require('http2').constants;
console.log(c.HTTP2_HEADER_LOCATION, c.HTTP2_HEADER_USER_AGENT,
  c.HTTP2_HEADER_CONTENT_TYPE, c.HTTP_STATUS_INTERNAL_SERVER_ERROR,
  c.HTTP_STATUS_TOO_MANY_REQUESTS, c.HTTP_STATUS_REQUEST_TIMEOUT);
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("location user-agent content-type 500 429 408\n"),
    );
}

#[test]
fn ab_heap_statistics_expose_memory_budget() {
    let tmp = TempDir::new("heap");
    let script = tmp.path().join("heap.cjs");
    fs::write(
        &script,
        r#"
const {getHeapStatistics} = require('node:v8');
const limit = getHeapStatistics().heap_size_limit;
console.log(Number.isSafeInteger(limit), limit > 0);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true true\n"));
}

#[test]
fn ab_process_env_data_descriptors_update_the_environment() {
    let tmp = TempDir::new("env");
    let script = tmp.path().join("env.cjs");
    fs::write(
        &script,
        r#"
const env = process.env;
Object.defineProperty(env, 'HOME', {
  value: '/mock', enumerable: true, configurable: true, writable: true,
});
console.log(env.HOME, require('os').homedir());
try { Object.defineProperty(env, 'X', {value: 1}); }
catch (err) { console.log(err.code); }
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("/mock /mock\nERR_INVALID_OBJECT_DEFINE_PROPERTY\n"),
    );
}

#[test]
fn ab_legacy_url_parse_returns_url_instance() {
    let tmp = TempDir::new("legacy-url");
    let script = tmp.path().join("url.cjs");
    fs::write(
        &script,
        r#"
const url = require('node:url');
const parsed = url.parse('https://example.org/api?q=value', true);
console.log(parsed instanceof url.Url, parsed.query.q, parsed.format());
const relative = new url.Url();
console.log(relative.parse('/abc') === relative, relative.format());
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("true value https://example.org/api?q=value\ntrue /abc\n"),
    );
}

#[test]
fn ab_http_outgoing_message_can_initialize_request_subclasses() {
    let tmp = TempDir::new("outgoing");
    let script = tmp.path().join("request.cjs");
    fs::write(
        &script,
        r#"
const http = require('http');
function Request() { http.OutgoingMessage.call(this); }
require('util').inherits(Request, http.ClientRequest);
const req = new Request();
req.setHeader('X-Foo', 'test');
console.log(req instanceof http.OutgoingMessage, req.getHeaders()['x-foo']);
req.removeHeader('x-foo');
console.log(req.hasHeader('X-Foo'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true test\nfalse\n"));
}

#[test]
fn ab_generic_descriptor_keeps_class_getter_and_setter() {
    let tmp = TempDir::new("accessor");
    let script = tmp.path().join("accessor.cjs");
    fs::write(
        &script,
        r#"
class Request {
  get url() { return this._url; }
  set url(value) { this._url = value; }
}
Object.defineProperties(Request.prototype, {url: {enumerable: true}});
const req = new Request();
req.url = 'path';
console.log(req.url, req._url, Object.keys(Request.prototype).join());
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("path path url\n"));
}

#[test]
fn ab_incoming_message_has_empty_trailers_before_end() {
    let tmp = TempDir::new("incoming_trailers");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { IncomingMessage } = require('node:http');
const message = new IncomingMessage(null);
console.log(Object.keys(message.trailers).length, message.rawTrailers.length);
console.log(message.trailers !== new IncomingMessage(null).trailers);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("0 0\ntrue\n"));
}

#[test]
fn ab_zlib_constructors_and_synchronous_chunks() {
    let tmp = TempDir::new("zlib_chunks");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const z = require('node:zlib');
for (const [encode, decode] of [
  ['Gzip', 'Gunzip'], ['Deflate', 'Inflate'], ['DeflateRaw', 'InflateRaw']
]) {
  const stream = z['create' + encode]();
  const packed = stream._processChunk(Buffer.from('sho'), z.constants.Z_FINISH);
  const result = new z[decode]()._processChunk(packed, z.constants.Z_FINISH);
  console.log(stream instanceof z[encode], result.toString());
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("true sho\ntrue sho\ntrue sho\n"));
}

#[test]
fn ab_set_prototype_validates_proto_and_preserves_primitives() {
    let tmp = TempDir::new("primitive_proto");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const values = [false, 0, 'token', Symbol(), 1n];
console.log(values.every(v => Object.setPrototypeOf(v, {}) === v));
for (const args of [[null, {}], [undefined, null], [1, false]]) {
  try { Object.setPrototypeOf(...args); }
  catch (err) { console.log(err.name); }
}
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("true\nTypeError\nTypeError\nTypeError\n"),
    );
}

#[test]
fn ab_child_process_supports_interceptors_and_spawn() {
    let tmp = TempDir::new("child_constructor");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { ChildProcess, spawn } = require('node:child_process');
const child = new ChildProcess();
child.on('exit', code => console.log(code, child.killed, child.connected));
child.emit('exit', 3);
console.log(child.exitCode, child.signalCode, child.spawnfile);
const real = spawn('/bin/true');
console.log(real instanceof ChildProcess);
real.on('close', code => console.log(code));
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("3 false false\nnull null null\ntrue\n0\n"),
    );
}

#[test]
fn ab_inspect_custom_formats_nested_objects() {
    let tmp = TempDir::new("custom_inspect");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { inspect } = require('node:util');
const x = { [inspect.custom]() { return { foo: [{ bar: 'ok' }] }; } };
console.log(inspect({ x }, { depth: null, compact: true }));
console.log(inspect({ [inspect.custom](depth, opts, fn) {
  return [depth, opts.colors, fn === inspect].join('/');
} }));
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("{ x: { foo: [ { bar: 'ok' } ] } }\n2/false/true\n"),
    );
}

#[test]
fn ab_unzip_detects_split_gzip_and_zlib_headers() {
    let tmp = TempDir::new("unzip_header");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const z = require('node:zlib');
for (const pack of [z.gzipSync, z.deflateSync]) {
  const data = pack('sho');
  console.log(z.unzipSync(data).toString());
  const stream = new z.Unzip();
  const chunks = [];
  stream.on('data', chunk => chunks.push(chunk));
  stream.on('end', () => console.log(Buffer.concat(chunks).toString()));
  stream.write(Buffer.alloc(0));
  stream.write(data.subarray(0, 1));
  stream.end(data.subarray(1));
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("sho\nsho\nsho\nsho\n"));
}

#[test]
fn ab_constructed_errors_capture_module_before_stack_is_read() {
    let tmp = TempDir::new("error_trace");
    let script = tmp.path().join("check.cjs");
    fs::write(
        tmp.path().join("origin.cjs"),
        "module.exports = new TypeError('oops');",
    )
    .unwrap();
    fs::write(
        &script,
        r#"
const err = require('./origin.cjs');
console.log(err.stack.split('\n')[0], err.stack.includes('origin.cjs'));
console.log(Object.keys(err).includes('stack'));
err.stack = 'replacement';
console.log(err.stack, delete err.stack, err.stack);
const other = new Error('later');
Error.prepareStackTrace = (e, sites) => sites[0].getFileName();
console.log(other.stack === __filename);
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("TypeError: oops true\nfalse\nreplacement true undefined\ntrue\n"),
    );
}

#[test]
fn ab_json_space_handles_escaped_text_and_utf16_truncation() {
    let tmp = TempDir::new("json_space");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const input = { a: [1, {}, [], null], missing: undefined, b: 'abc",:[{}]' };
for (const space of [2.5, -1, Infinity, new Number(1), new String('--'),
                     '123456789😀', '\t', null]) {
  console.log(JSON.stringify(JSON.stringify(input, null, space)));
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_inspect_identifies_async_and_generator_methods() {
    let tmp = TempDir::new("inspect_methods");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { inspect } = require('node:util');
class Command {
  static async completion() {}
  async exec() {}
}
console.log(inspect(Command.completion), inspect(Command.prototype.exec));
console.log(inspect(function* gen() {}), inspect(async function* iter() {}));
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "[AsyncFunction: completion] [AsyncFunction: exec]\n",
            "[GeneratorFunction: gen] [AsyncGeneratorFunction: iter]\n"
        )),
    );
}

#[test]
fn ab_nested_commonjs_packages_fit_within_call_limit() {
    let tmp = TempDir::new("deep_commonjs");
    for i in 0..42 {
        let src = format!("module.exports = require('./{}');", i + 1);
        fs::write(tmp.path().join(format!("{i}.js")), src).unwrap();
    }
    fs::write(tmp.path().join("42.js"), "console.log('loaded');").unwrap();
    assert_ab_file(&tmp.path().join("0.js"), &[], 0, Some("loaded\n"));
}

#[test]
fn ab_legacy_escape_roundtrips_utf16_code_units() {
    let tmp = TempDir::new("legacy_escape");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const s = 'abc09@*_+-./ !~é☃😀\ud800';
console.log(escape(s), unescape(escape(s)) === s);
console.log(unescape('%ZZ%u0ab%41'), escape(null), unescape(42));
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "abc09@*_+-./%20%21%7E%E9%u2603%uD83D%uDE00%uD800 true\n",
            "%ZZ%u0abA null 42\n"
        )),
    );
}

#[test]
fn ab_inspected_errors_without_stack_use_brackets() {
    let tmp = TempDir::new("inspect_error");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const err = new Error('message');
delete err.stack;
console.log(require('node:util').inspect(err));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("[Error: message]\n"));
}

#[test]
fn ab_explicit_constructor_uses_class_name() {
    let tmp = TempDir::new("constructor_name");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
class Package { constructor() {} }
const Derived = class Entry extends Package { constructor() { super(); } };
class Renamed { constructor() {} static name = 'command'; }
console.log(new Package().constructor.name, new Derived().constructor.name);
console.log(Renamed.name, (class { constructor() {} }).name === '');
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("Package Entry\ncommand true\n"));
}

#[test]
fn ab_inspect_names_package_result_instances() {
    let tmp = TempDir::new("inspect_class");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { inspect } = require('node:util');
class Result { constructor() { this.raw = 'foo'; } }
const result = new Result();
Object.defineProperty(result, 'constructor', {
  get() { throw new Error('unexpected getter'); }
});
console.log(inspect(result), inspect(new (class Empty {})()));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("Result { raw: 'foo' } Empty {}\n"));
}

#[test]
fn ab_module_constructor_and_package_search_paths() {
    let tmp = TempDir::new("module_paths");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { Module } = require('node:module');
const mod = new Module(__filename, module);
console.log(mod instanceof require('module'), mod.parent === module);
console.log(Module._nodeModulePaths('/pkg/node_modules/lib/../lib').join(' '));
console.log(Module._nodeModulePaths('/').join(' '));
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some(concat!(
            "true true\n/pkg/node_modules/lib/node_modules /pkg/node_modules ",
            "/node_modules\n/node_modules\n"
        )),
    );
}

#[test]
fn ab_stack_sites_locate_module_entry_after_leading_whitespace() {
    let tmp = TempDir::new("entry_position");
    let script = tmp.path().join("check.cjs");
    fs::write(tmp.path().join("entry.cjs"), "\n\n  new Error('x').stack;").unwrap();
    fs::write(
        &script,
        r#"
Error.prepareStackTrace = (_, [site]) => {
  console.log(site.getLineNumber(), site.getColumnNumber());
};
require('./entry.cjs');
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("3 3\n"));
}

#[test]
fn ab_class_accessors_stay_out_of_package_data_enumeration() {
    let tmp = TempDir::new("class_accessors");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
class Metadata {
  get valid() { return true; }
  set valid(v) { this.data = [v]; }
  static get ['info']() { return 1; }
}
const item = new Metadata();
item.valid = 1;
for (const key in item) console.log(key, item[key].find(v => v === 1));
console.log(item.valid, Object.keys(Metadata).length);
console.log(Object.keys({get valid() { return true; }}).join());
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("data 1\ntrue 0\nvalid\n"));
}

#[test]
fn ab_terminal_controls_are_removed_from_package_metadata() {
    let tmp = TempDir::new("terminal_controls");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const { stripVTControlCharacters: strip } = require('node:util');
console.log(strip('npm \x1b]4;0;?\x07 bad'));
console.log(strip('\x1b]8;;https://example.org\x1b\\url\x1b]8;;\x1b\\'));
console.log(strip('\x1b[?25l\x9b31mred\x1b[0m'));
console.log(strip('a\x1b]abc') === 'a\x1b]abc');
try { strip(1); } catch (e) { console.log(e.code); }
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("npm  bad\nurl\nred\ntrue\nERR_INVALID_ARG_TYPE\n"),
    );
}

#[test]
fn ab_english_collation_orders_package_config_keys() {
    let tmp = TempDir::new("config_sort");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const keys = ['auth', '1', '_auth', '//host:auth', '@scope', '-x', '.rc'];
for (const numeric of [true, false]) {
  console.log(keys.sort(new Intl.Collator('en', { numeric }).compare).join(' '));
}
"#,
    )
    .unwrap();
    let order = "_auth -x .rc @scope //host:auth 1 auth\n";
    assert_ab_file(&script, &[], 0, Some(&order.repeat(2)));
}

#[test]
fn ab_json_replacer_visits_holders_after_to_json() {
    let tmp = TempDir::new("json_callback");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const source = {items: [{toJSON(k) {return 'item' + k}}, 2], drop: true};
console.log(JSON.stringify(source, function(k, v) {
  if (!k) console.log(this[''] === source);
  if (Array.isArray(this)) console.log(typeof k, v);
  if (k !== 'drop' && k !== '1') return v;
}));
try { JSON.stringify(source, () => { throw Error('caught') }) }
catch (e) { console.log(e.message) }
"#,
    )
    .unwrap();
    assert_ab_file(
        &script,
        &[],
        0,
        Some("true\nstring item0\nstring 2\n{\"items\":[\"item0\",null]}\ncaught\n"),
    );
}

#[test]
fn ab_json_module_attributes_on_static_imports_and_exports() {
    let tmp = TempDir::new("json_module");
    let script = tmp.path().join("check.mjs");
    fs::write(tmp.path().join("list.json"), r#"["png","jpg"]"#).unwrap();
    fs::write(
        tmp.path().join("relay.mjs"),
        "export { default as list } from './list.json' with { 'type': 'json', };",
    )
    .unwrap();
    fs::write(
        &script,
        r#"
import list from './list.json' with {type: 'json'};
import {list as other} from './relay.mjs';
console.log(list.join(','), list === other);
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("png,jpg true\n"));
}

#[test]
fn ab_shake_hashes_use_configurable_output_lengths() {
    let tmp = TempDir::new("shake");
    let script = tmp.path().join("hash.cjs");
    fs::write(
        &script,
        r#"
const crypto = require('node:crypto');
for (const alg of ['shake128', 'shake256']) {
  console.log(crypto.getHashes().includes(alg));
  console.log(crypto.createHash(alg).update('abc').digest('hex'));
  for (const outputLength of [0, 16, 48]) {
    const h = crypto.createHash(alg, {outputLength}).update('a');
    console.log(h.update('bc').digest('base64'));
  }
  for (const outputLength of [-1, 1.5, '16']) {
    try { crypto.createHash(alg, {outputLength}) }
    catch (e) { console.log(e.code) }
  }
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_inspect_escapes_control_characters_in_nested_strings() {
    let tmp = TempDir::new("inspect_controls");
    let script = tmp.path().join("inspect.cjs");
    fs::write(
        &script,
        r#"
const {inspect} = require('node:util');
const text = 'a\x00b\b\t\n\v\f\r\x1b\x7f\x9f';
console.log(inspect({text}));
console.log(inspect({[inspect.custom]() { return {text} }}));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_date_parse_short_numeric_inputs() {
    let tmp = TempDir::new("date_numeric");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
for (const value of [0,1,12,13,31,32,49,50,99,100,999,'00','0000']) {
  console.log(Date.parse(value));
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_inspect_colored_strings_and_long_arrays() {
    let tmp = TempDir::new("inspect_arrays");
    let script = tmp.path().join("inspect.cjs");
    fs::write(
        &script,
        r#"
const {inspect} = require('node:util');
console.log(inspect(['a','b'], {colors:true}));
const row = {name: 'example', email: 'example@example.com', other: 'other'};
console.log(inspect([row, row]));
console.log(inspect(['first','second'], {breakLength:10}));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_http_external_socket_receives_destroy_reason_once() {
    let tmp = TempDir::new("request_destroy");
    let script = tmp.path().join("request.cjs");
    fs::write(
        &script,
        r#"
const http = require('node:http');
const req = Object.create(http.ClientRequest.prototype);
http.OutgoingMessage.call(req);
req.on('error', e => console.log('error', e.message));
req.on('close', () => console.log('close'));
req.socket = {destroy(e) { console.log('socket', e?.message); }};
console.log(req.destroy(Error('reason')) === req, req.destroyed);
req.destroy(Error('again'));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("socket reason\ntrue true\n"));
}

#[test]
fn ab_spawn_schedules_events_when_global_process_is_replaced() {
    let tmp = TempDir::new("spawn_tick");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const {spawn} = require('node:child_process');
const original = process;
try {
  globalThis.process = {env: original.env, cwd: original.cwd};
  const child = spawn('/bin/true', [], {stdio:'ignore'});
  child.on('spawn', () => console.log('spawn'));
  child.on('close', code => console.log('close', code));
} finally {
  globalThis.process = original;
}
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("spawn\nclose 0\n"));
}

#[test]
fn ab_block_arrow_source_preserves_parameters_and_comments() {
    let tmp = TempDir::new("arrow_source");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const run = (c) => { /* keep me */ return c + 1 };
console.log(String(run));
run(1);
console.log(String(run));
for (let i=0; i<5000; i++) run(i);
console.log(String(run));
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, None);
}

#[test]
fn ab_ec_registry_signatures_interoperate_with_node() {
    let tmp = TempDir::new("ec_signatures");
    let script = tmp.path().join("ec.cjs");
    fs::write(
        &script,
        r#"
const crypto = require('node:crypto');
const {publicKey, privateKey} = crypto.generateKeyPairSync('ec', {
  namedCurve: 'P-256',
});
const data = Buffer.from('pkg@1.0.0:sha512-example');
const pem = publicKey.export({type:'spki',format:'pem'});
const sig = crypto.sign('sha256', data, privateKey);
const payload = publicKey.export({type:'spki',format:'der'}).toString('base64');
const flat = '-----BEGIN PUBLIC KEY-----\n' + payload +
  '\n-----END PUBLIC KEY-----';
if (!crypto.verify('sha256', data, flat, sig)) throw Error('single line');
const imported = crypto.createPublicKey(pem);
if (!crypto.verify(undefined, data, imported, sig)) throw Error('import');
if (!crypto.verify(undefined, data, {key:imported}, sig)) throw Error('wrapper');
try { crypto.createPublicKey('bad'); throw Error('bad key accepted'); }
catch (e) { if (e.message === 'bad key accepted') throw e; }
const signed = crypto.createSign('sha256').update(data).sign(privateKey);
if (!crypto.verify('sha256', data, publicKey, signed)) throw Error('sign');
console.log(crypto.verify('sha256', data, publicKey, sig));
console.log(crypto.verify('sha256', Buffer.from('other'), publicKey, sig));
const {key, signature} = process.argv[2] ? JSON.parse(process.argv[2])
  : {key:pem, signature:sig.toString('base64')};
const verifier = crypto.createVerify('SHA256');
verifier.write(data);
verifier.end();
console.log(verifier.verify(key, signature, 'base64'));
console.log(JSON.stringify({key:pem, signature:sig.toString('base64')}));
"#,
    )
    .unwrap();
    let mut previous = String::new();
    for bin in [Some(shojs_bin()), system_node(), Some(shojs_bin())]
        .into_iter()
        .flatten()
    {
        let output = run_bin(bin, &["ec.cjs", &previous], Some(tmp.path()));
        assert!(
            output.status.success(),
            "{bin}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        previous = text
            .strip_prefix("true\nfalse\ntrue\n")
            .expect("valid signatures accepted and changed data rejected")
            .trim()
            .to_owned();
        assert!(previous.contains("BEGIN PUBLIC KEY"));
    }
}

#[test]
fn ab_write_stream_close_waits_for_pending_data_and_can_repeat() {
    let tmp = TempDir::new("stream_close");
    let script = tmp.path().join("close.cjs");
    fs::write(
        &script,
        r#"
const fs = require('node:fs');
const {promisify} = require('node:util');
const file = fs.createWriteStream('out');
file.on('finish', () => console.log('finish'));
file.on('close', () => console.log('closed'));
file.write('one');
file.write('two');
const close = promisify(file.close).bind(file);
close().then(() => close()).then(() => {
  console.log(fs.readFileSync('out','utf8'));
});
"#,
    )
    .unwrap();
    assert_ab_file(&script, &[], 0, Some("finish\nclosed\nonetwo\n"));
}

#[test]
fn ab_zlib_stream_can_expand_more_than_one_broker_reply() {
    use std::io::Write;

    let tmp = TempDir::new("large_zlib");
    let out = fs::File::create(tmp.path().join("data.gz")).unwrap();
    let mut gzip = flate2::write::GzEncoder::new(out, flate2::Compression::fast());
    for _ in 0..1024 {
        gzip.write_all(&[65; 16384]).unwrap();
    }
    gzip.finish().unwrap();
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
const z = require('node:zlib');
const packed = require('node:fs').readFileSync('data.gz');
const stream = new z.Gunzip();
const result = stream._processChunk(packed, z.constants.Z_FINISH);
console.log(result.length, result[0], result[result.length-1]);
for (const maxOutputLength of [0, '1', 128]) {
  try {
    new z.Gunzip({maxOutputLength})._processChunk(packed, z.constants.Z_FINISH);
  } catch (err) { console.log(err.code); }
}
"#,
    )
    .unwrap();
    let expected = concat!(
        "16777216 65 65\nERR_OUT_OF_RANGE\n",
        "ERR_INVALID_ARG_TYPE\nERR_BUFFER_TOO_LARGE\n",
    );
    assert_ab_file(&script, &[], 0, Some(expected));
}

#[test]
fn ab_invalid_url_errors_expose_input_separately() {
    let tmp = TempDir::new("invalid_url");
    let script = tmp.path().join("check.cjs");
    fs::write(
        &script,
        r#"
for (const input of ['//example.org', 'https://[bad', 'http://host:abc']) {
  try { new URL(input) }
  catch (e) { console.log(e.message, e.code, e.input === input) }
}
"#,
    )
    .unwrap();
    let line = "Invalid URL ERR_INVALID_URL true\n";
    assert_ab_file(&script, &[], 0, Some(&line.repeat(3)));
}
