//! HTTP, HTTPS, TLS, TCP, EventEmitter, and keep-alive pooling CLI tests.

mod common;

use std::fs;

use common::{TempDir, run_shojs};

#[test]
fn http_parser_chunked_writev_and_smuggling_rejection() {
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
fn node_net_http_and_tls_edge_cases() {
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
fn http_security_and_options_snapshot_invariants() {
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
fn http_global_agent_pool_ee_writable_and_header_types() {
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
