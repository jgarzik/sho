#!/usr/bin/env python3
"""Sustained File I/O and Networking (Plain TCP + HTTP/1.1 + TLS + HTTPS) A/B benchmark harness.

Compares `shojs` against `node` (V8 + libuv + llhttp + OpenSSL) on steady-state
in-process workloads (excluding process startup via in-script warmup + hrtime
timing) and verifies byte-exact output checksums on every case.

All speedup ratios are reported as `node_ms / shojs_ms`, where:
  > 1.00x means `shojs` is faster than Node.js
  < 1.00x means `shojs` is slower than Node.js
"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


TLS_TEST_CERTS_JS = r"""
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
"""


BENCHMARKS = [
    (
        "fs_sync_small_rw",
        "FS sync write+read 1000x4KiB",
        r"""
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(process.argv[2], 'fs-small-' + process.pid + '-' + Math.random().toString(16).slice(2));
fs.mkdirSync(root, { recursive: true });
const payload = Buffer.alloc(4096, 0x61);
const files = [];
for (let i = 0; i < 1000; i++) files.push(path.join(root, 'f' + i + '.bin'));

function run(n) {
  for (let i = 0; i < n; i++) fs.writeFileSync(files[i], payload);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const b = fs.readFileSync(files[i]);
    sum += b.length + b[0] + b[b.length - 1];
  }
  return sum;
}

run(50); // warmup
const t0 = process.hrtime.bigint();
const check = run(1000);
const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
fs.rmSync(root, { recursive: true, force: true });
console.log(JSON.stringify({ elapsedMs, check }));
""",
    ),
    (
        "fs_sync_stat_readdir",
        "FS sync stat(2000x) + readdir(200x100)",
        r"""
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(process.argv[2], 'fs-meta-' + process.pid + '-' + Math.random().toString(16).slice(2));
fs.mkdirSync(root, { recursive: true });
const files = [];
for (let i = 0; i < 100; i++) {
  const p = path.join(root, 'entry_' + String(i).padStart(3, '0') + '.txt');
  fs.writeFileSync(p, 'hello-' + i);
  files.push(p);
}

function run(statN, dirN) {
  let acc = 0;
  for (let i = 0; i < statN; i++) {
    const st = fs.statSync(files[i % files.length]);
    acc += st.size + (st.isFile() ? 1 : 0);
  }
  for (let i = 0; i < dirN; i++) {
    const entries = fs.readdirSync(root);
    acc += entries.length;
  }
  return acc;
}

run(100, 10); // warmup
const t0 = process.hrtime.bigint();
const check = run(2000, 200);
const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
fs.rmSync(root, { recursive: true, force: true });
console.log(JSON.stringify({ elapsedMs, check }));
""",
    ),
    (
        "fs_sync_large_rw",
        "FS sync 32MiB write+read (64KiB chunks)",
        r"""
const fs = require('node:fs');
const path = require('node:path');
const file = path.join(process.argv[2], 'fs-large-' + process.pid + '-' + Math.random().toString(16).slice(2) + '.bin');
const CHUNK = 65536;
const CHUNKS = 512; // 32 MiB
const wbuf = Buffer.alloc(CHUNK);
for (let i = 0; i < CHUNK; i++) wbuf[i] = (i * 131) & 0xff;
const rbuf = Buffer.alloc(CHUNK);

function run(chunks) {
  const wfd = fs.openSync(file, 'w');
  for (let i = 0; i < chunks; i++) {
    let off = 0;
    while (off < CHUNK) off += fs.writeSync(wfd, wbuf, off, CHUNK - off, null);
  }
  fs.closeSync(wfd);

  const rfd = fs.openSync(file, 'r');
  let total = 0;
  let hash = 0;
  for (;;) {
    const n = fs.readSync(rfd, rbuf, 0, CHUNK, null);
    if (n === 0) break;
    total += n;
    hash = (hash + rbuf[0] + rbuf[n - 1]) | 0;
  }
  fs.closeSync(rfd);
  return total + ':' + hash;
}

run(16); // warmup
const t0 = process.hrtime.bigint();
const check = run(CHUNKS);
const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
fs.rmSync(file, { force: true });
console.log(JSON.stringify({ elapsedMs, check }));
""",
    ),
    (
        "fs_async_promises_fanout",
        "FS async promises.readFile 8x128x16KiB",
        r"""
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(process.argv[2], 'fs-async-' + process.pid + '-' + Math.random().toString(16).slice(2));
fs.mkdirSync(root, { recursive: true });
const payload = Buffer.alloc(16384, 0x42);
const files = [];
for (let i = 0; i < 128; i++) {
  const p = path.join(root, 'a' + i + '.bin');
  fs.writeFileSync(p, payload);
  files.push(p);
}

(async () => {
  async function wave() {
    const bufs = await Promise.all(files.map((p) => fs.promises.readFile(p)));
    let total = 0;
    for (let i = 0; i < bufs.length; i++) total += bufs[i].length + bufs[i][0];
    return total;
  }
  await wave(); // warmup
  const t0 = process.hrtime.bigint();
  let check = 0;
  for (let w = 0; w < 8; w++) check += await wave();
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
  fs.rmSync(root, { recursive: true, force: true });
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "fs_async_stream_pipe",
        "FS stream ReadStream->WriteStream 16MiB",
        r"""
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(process.argv[2], 'fs-pipe-' + process.pid + '-' + Math.random().toString(16).slice(2));
fs.mkdirSync(root, { recursive: true });
const src = path.join(root, 'src.bin');
const dst = path.join(root, 'dst.bin');
const chunk = Buffer.alloc(65536, 0x5a);
{
  const fd = fs.openSync(src, 'w');
  for (let i = 0; i < 256; i++) fs.writeSync(fd, chunk, 0, chunk.length, null); // 16 MiB
  fs.closeSync(fd);
}

function pipeOnce() {
  return new Promise((resolve, reject) => {
    const rs = fs.createReadStream(src, { highWaterMark: 65536 });
    const ws = fs.createWriteStream(dst, { highWaterMark: 65536 });
    let bytes = 0;
    rs.on('data', (c) => { bytes += c.length; });
    rs.on('error', reject);
    ws.on('error', reject);
    ws.on('finish', () => resolve(bytes));
    rs.pipe(ws);
  });
}

(async () => {
  await pipeOnce(); // warmup
  const t0 = process.hrtime.bigint();
  const check = await pipeOnce();
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
  const st = fs.statSync(dst);
  fs.rmSync(root, { recursive: true, force: true });
  console.log(JSON.stringify({ elapsedMs, check: check + ':' + st.size }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "tcp_ping_pong_rtt",
        "TCP echo ping-pong 2000x64B",
        r"""
const net = require('node:net');

(async () => {
  const srv = net.createServer((sock) => {
    sock.setNoDelay(true);
    sock.on('data', (chunk) => sock.write(chunk));
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const client = net.createConnection({ host: '127.0.0.1', port });
  client.setNoDelay(true);
  await new Promise((r) => client.once('connect', r));

  const msg = Buffer.alloc(64, 0x70);
  function runPingPong(rounds) {
    return new Promise((resolve, reject) => {
      let done = 0;
      let recv = 0;
      let totalBytes = 0;
      const onData = (c) => {
        recv += c.length;
        totalBytes += c.length;
        if (recv >= 64) {
          recv -= 64;
          done++;
          if (done === rounds) {
            client.off('data', onData);
            client.off('error', reject);
            resolve(totalBytes);
          } else {
            client.write(msg);
          }
        }
      };
      client.on('data', onData);
      client.on('error', reject);
      client.write(msg);
    });
  }

  await runPingPong(100); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runPingPong(2000);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  client.destroy();
  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "tcp_bulk_stream",
        "TCP loopback bulk 32MiB (64KiB chunks)",
        r"""
const net = require('node:net');

(async () => {
  const CHUNK = 65536;
  const CHUNKS = 512; // 32 MiB
  const payload = Buffer.alloc(CHUNK, 0x33);

  function streamOnce(nChunks) {
    return new Promise((resolve, reject) => {
      const target = nChunks * CHUNK;
      let serverBytes = 0;
      const srv = net.createServer((sock) => {
        sock.on('data', (c) => {
          serverBytes += c.length;
        });
        sock.on('end', () => {
          sock.end();
          srv.close(() => resolve(serverBytes));
        });
        sock.on('error', reject);
      });
      srv.listen(0, '127.0.0.1', () => {
        const port = srv.address().port;
        const client = net.createConnection({ host: '127.0.0.1', port }, () => {
          let sent = 0;
          function pump() {
            while (sent < nChunks) {
              sent++;
              const ok = client.write(payload);
              if (!ok) {
                client.once('drain', pump);
                return;
              }
            }
            client.end();
          }
          pump();
        });
        client.on('error', reject);
      });
    });
  }

  await streamOnce(32); // warmup
  const t0 = process.hrtime.bigint();
  const check = await streamOnce(CHUNKS);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "tcp_concurrent_100",
        "TCP 100 concurrent sockets x 20 echoes",
        r"""
const net = require('node:net');

(async () => {
  const srv = net.createServer((sock) => {
    sock.setNoDelay(true);
    sock.on('data', (c) => sock.write(c));
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const msg = Buffer.alloc(256, 0x45);

  async function runWave(nConns, rounds) {
    const clients = [];
    await Promise.all(Array.from({ length: nConns }, () => new Promise((resolve, reject) => {
      const c = net.createConnection({ host: '127.0.0.1', port }, () => {
        c.setNoDelay(true);
        clients.push(c);
        resolve();
      });
      c.on('error', reject);
    })));

    const totals = await Promise.all(clients.map((c) => new Promise((resolve, reject) => {
      let done = 0;
      let recv = 0;
      let sum = 0;
      c.on('data', (chunk) => {
        recv += chunk.length;
        sum += chunk.length;
        while (recv >= 256) {
          recv -= 256;
          done++;
          if (done === rounds) {
            c.destroy();
            resolve(sum);
            return;
          }
          c.write(msg);
        }
      });
      c.on('error', reject);
      c.write(msg);
    })));
    let grand = 0;
    for (let i = 0; i < totals.length; i++) grand += totals[i];
    return grand;
  }

  await runWave(10, 5); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runWave(100, 20);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "http_keepalive_rps",
        "HTTP/1.1 keep-alive 16 clients x 100 reqs",
        r"""
const http = require('node:http');

(async () => {
  const srv = http.createServer((req, res) => {
    const body = JSON.stringify({ ok: true, url: req.url });
    res.writeHead(200, {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(body),
    });
    res.end(body);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  function reqOnce(pathStr) {
    return new Promise((resolve, reject) => {
      const req = http.request(
        { host: '127.0.0.1', port, path: pathStr, method: 'GET', headers: { Connection: 'keep-alive' } },
        (res) => {
          let bytes = 0;
          res.on('data', (c) => { bytes += c.length; });
          res.on('end', () => resolve(res.statusCode === 200 ? bytes : -1));
        }
      );
      req.on('error', reject);
      req.end();
    });
  }

  async function runClients(nClients, perClient) {
    const sums = await Promise.all(Array.from({ length: nClients }, async (_, cid) => {
      let s = 0;
      for (let i = 0; i < perClient; i++) {
        s += await reqOnce(`/api/item/${cid}/${i}`);
      }
      return s;
    }));
    let total = 0;
    for (let i = 0; i < sums.length; i++) total += sums[i];
    return total;
  }

  await runClients(4, 10); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runClients(16, 100);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "http_chunked_stream",
        "HTTP/1.1 chunked 100 reqs x 16x8KiB (12.8MiB)",
        r"""
const http = require('node:http');

(async () => {
  const chunk = Buffer.alloc(8192, 0x43);
  const srv = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
    for (let i = 0; i < 16; i++) res.write(chunk);
    res.end();
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  function reqOnce(idx) {
    return new Promise((resolve, reject) => {
      const req = http.request(
        { host: '127.0.0.1', port, path: '/chunk/' + idx, method: 'GET', headers: { Connection: 'keep-alive' } },
        (res) => {
          let bytes = 0;
          res.on('data', (c) => { bytes += c.length; });
          res.on('end', () => resolve(bytes));
        }
      );
      req.on('error', reject);
      req.end();
    });
  }

  async function runWave(nClients, perClient) {
    const sums = await Promise.all(Array.from({ length: nClients }, async (_, cid) => {
      let s = 0;
      for (let i = 0; i < perClient; i++) s += await reqOnce(cid * 1000 + i);
      return s;
    }));
    let total = 0;
    for (let i = 0; i < sums.length; i++) total += sums[i];
    return total;
  }

  await runWave(2, 5); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runWave(4, 25);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "tls_ping_pong_rtt",
        "TLS echo ping-pong 2000x64B",
        TLS_TEST_CERTS_JS
        + r"""
const tls = require('node:tls');

(async () => {
  const srv = tls.createServer({ cert: TEST_CERT, key: TEST_KEY }, (sock) => {
    if (typeof sock.setNoDelay === 'function') sock.setNoDelay(true);
    sock.on('data', (chunk) => sock.write(chunk));
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  const client = tls.connect({ host: '127.0.0.1', port, servername: 'localhost', ca: TEST_CA });
  if (typeof client.setNoDelay === 'function') client.setNoDelay(true);
  await new Promise((r, rej) => {
    client.once('secureConnect', r);
    client.once('error', rej);
  });

  const msg = Buffer.alloc(64, 0x71);
  function runPingPong(rounds) {
    return new Promise((resolve, reject) => {
      let done = 0;
      let recv = 0;
      let totalBytes = 0;
      const onData = (c) => {
        recv += c.length;
        totalBytes += c.length;
        if (recv >= 64) {
          recv -= 64;
          done++;
          if (done === rounds) {
            client.off('data', onData);
            client.off('error', reject);
            resolve(totalBytes);
          } else {
            client.write(msg);
          }
        }
      };
      client.on('data', onData);
      client.on('error', reject);
      client.write(msg);
    });
  }

  await runPingPong(100); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runPingPong(2000);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  client.destroy();
  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "tls_bulk_stream",
        "TLS loopback bulk 32MiB (64KiB chunks)",
        TLS_TEST_CERTS_JS
        + r"""
const tls = require('node:tls');

(async () => {
  const CHUNK = 65536;
  const CHUNKS = 512; // 32 MiB
  const payload = Buffer.alloc(CHUNK, 0x35);

  function streamOnce(nChunks) {
    return new Promise((resolve, reject) => {
      let serverBytes = 0;
      const srv = tls.createServer({ cert: TEST_CERT, key: TEST_KEY }, (sock) => {
        sock.on('data', (c) => { serverBytes += c.length; });
        sock.on('end', () => {
          sock.end();
          srv.close(() => resolve(serverBytes));
        });
        sock.on('error', reject);
      });
      srv.listen(0, '127.0.0.1', () => {
        const port = srv.address().port;
        const client = tls.connect({ host: '127.0.0.1', port, servername: 'localhost', ca: TEST_CA }, () => {
          let sent = 0;
          function pump() {
            while (sent < nChunks) {
              sent++;
              const ok = client.write(payload);
              if (!ok) {
                client.once('drain', pump);
                return;
              }
            }
            client.end();
          }
          pump();
        });
        client.on('error', reject);
      });
    });
  }

  await streamOnce(32); // warmup
  const t0 = process.hrtime.bigint();
  const check = await streamOnce(CHUNKS);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "https_keepalive_rps",
        "HTTPS/1.1 keep-alive 16 clients x 100 reqs",
        TLS_TEST_CERTS_JS
        + r"""
const https = require('node:https');

(async () => {
  const srv = https.createServer({ cert: TEST_CERT, key: TEST_KEY }, (req, res) => {
    const body = JSON.stringify({ ok: true, url: req.url });
    res.writeHead(200, {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(body),
    });
    res.end(body);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const agent = new https.Agent({ keepAlive: true, maxSockets: 32, ca: TEST_CA });

  function reqOnce(pathStr) {
    return new Promise((resolve, reject) => {
      const req = https.request(
        {
          host: '127.0.0.1',
          port,
          servername: 'localhost',
          ca: TEST_CA,
          agent,
          path: pathStr,
          method: 'GET',
          headers: { Connection: 'keep-alive' },
        },
        (res) => {
          let bytes = 0;
          res.on('data', (c) => { bytes += c.length; });
          res.on('end', () => resolve(res.statusCode === 200 ? bytes : -1));
        }
      );
      req.on('error', reject);
      req.end();
    });
  }

  async function runClients(nClients, perClient) {
    const sums = await Promise.all(Array.from({ length: nClients }, async (_, cid) => {
      let s = 0;
      for (let i = 0; i < perClient; i++) {
        s += await reqOnce(`/api/item/${cid}/${i}`);
      }
      return s;
    }));
    let total = 0;
    for (let i = 0; i < sums.length; i++) total += sums[i];
    return total;
  }

  await runClients(4, 10); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runClients(16, 100);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  agent.destroy();
  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
    (
        "https_handshake_conn",
        "HTTPS/1.1 fresh-conn 200 reqs (TLS handshake)",
        TLS_TEST_CERTS_JS
        + r"""
const https = require('node:https');

(async () => {
  const srv = https.createServer({ cert: TEST_CERT, key: TEST_KEY }, (req, res) => {
    const body = JSON.stringify({ ok: true, url: req.url });
    res.writeHead(200, {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(body),
    });
    res.end(body);
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;

  function reqOnce(idx) {
    return new Promise((resolve, reject) => {
      const req = https.request(
        {
          host: '127.0.0.1',
          port,
          servername: 'localhost',
          ca: TEST_CA,
          agent: false,
          path: '/hs/' + idx,
          method: 'GET',
          headers: { Connection: 'close' },
        },
        (res) => {
          let bytes = 0;
          res.on('data', (c) => { bytes += c.length; });
          res.on('end', () => resolve(res.statusCode === 200 ? bytes : -1));
        }
      );
      req.on('error', reject);
      req.end();
    });
  }

  async function runWave(nClients, perClient) {
    const sums = await Promise.all(Array.from({ length: nClients }, async (_, cid) => {
      let s = 0;
      for (let i = 0; i < perClient; i++) {
        s += await reqOnce(cid * 1000 + i);
      }
      return s;
    }));
    let total = 0;
    for (let i = 0; i < sums.length; i++) total += sums[i];
    return total;
  }

  await runWave(2, 5); // warmup
  const t0 = process.hrtime.bigint();
  const check = await runWave(4, 50);
  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;

  await new Promise((r) => srv.close(r));
  console.log(JSON.stringify({ elapsedMs, check }));
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
]


def run_once(binary: str, script_path: Path, work_dir: Path, cpus: str | None) -> tuple[float, object]:
    cmd = []
    if cpus:
        cmd.extend(["taskset", "-c", cpus])
    cmd.extend([binary, str(script_path), str(work_dir)])
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"{binary} failed ({res.returncode}) on {script_path.name}:\nstdout={res.stdout}\nstderr={res.stderr}"
        )
    line = res.stdout.strip().splitlines()[-1]
    data = json.loads(line)
    return float(data["elapsedMs"]), data["check"]


def find_default_shojs() -> str:
    repo = Path(__file__).resolve().parent.parent
    for cand in (
        repo / "target" / "release" / "shojs",
        repo / "target" / "debug" / "shojs",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which("shojs") or str(repo / "target" / "release" / "shojs")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sustained File I/O & Networking A/B benchmark (shojs vs node).")
    parser.add_argument("--shojs", default=find_default_shojs(), help="Path to shojs binary")
    parser.add_argument("--node", default=shutil.which("node") or "node", help="Path to node binary")
    parser.add_argument("--runs", type=int, default=5, help="Measured rounds per benchmark")
    parser.add_argument("--filter", default=None, help="Substring filter for benchmark ids")
    parser.add_argument("--cpus", default=None, help="Optional taskset CPU list (e.g. 0-3)")
    parser.add_argument("--json-out", default=None, help="Optional JSON output file path")
    args = parser.parse_args()

    if not Path(args.shojs).is_file():
        print(f"error: shojs binary not found at {args.shojs}", file=sys.stderr)
        return 1
    has_node = shutil.which(args.node) is not None or Path(args.node).is_file()

    selected = [b for b in BENCHMARKS if not args.filter or args.filter in b[0]]
    results = []
    with tempfile.TemporaryDirectory(prefix="shojs-io-bench-") as tmp:
        tmp_path = Path(tmp)
        for bench_id, label, source in selected:
            script = tmp_path / f"{bench_id}.cjs"
            script.write_text(source, encoding="utf-8")

            sho_times: list[float] = []
            node_times: list[float] = []
            sho_check = None
            node_check = None

            for r in range(args.runs):
                order = ("sho", "node") if (r % 2 == 0) else ("node", "sho")
                for eng in order:
                    if eng == "sho":
                        ms, chk = run_once(args.shojs, script, tmp_path, args.cpus)
                        sho_times.append(ms)
                        sho_check = chk
                    elif has_node:
                        ms, chk = run_once(args.node, script, tmp_path, args.cpus)
                        node_times.append(ms)
                        node_check = chk
                if has_node and sho_check != node_check:
                    raise RuntimeError(
                        f"A/B checksum mismatch on {bench_id}: shojs={sho_check!r} node={node_check!r}"
                    )

            sho_med = statistics.median(sho_times)
            node_med = statistics.median(node_times) if node_times else None
            # Policy: >1.0x ALWAYS means shojs is faster (node_ms / shojs_ms)
            ratio = (node_med / sho_med) if (node_med and sho_med > 0) else None
            results.append(
                {
                    "id": bench_id,
                    "label": label,
                    "shojs_ms": round(sho_med, 2),
                    "node_ms": round(node_med, 2) if node_med is not None else None,
                    "node_over_shojs": round(ratio, 3) if ratio is not None else None,
                    "sho_runs": [round(x, 2) for x in sho_times],
                    "node_runs": [round(x, 2) for x in node_times],
                    "check": sho_check,
                }
            )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("| Benchmark | shojs (ms) | node (ms) | node / shojs (>1x = shojs faster) |")
    print("|---|---:|---:|---:|")
    ratios = []
    for r in results:
        node_str = f"{r['node_ms']:.2f}" if r["node_ms"] is not None else "n/a"
        if r["node_over_shojs"] is not None:
            ratio_str = f"{r['node_over_shojs']:.2f}x"
            ratios.append(r["node_over_shojs"])
        else:
            ratio_str = "n/a"
        print(f"| {r['label']} | {r['shojs_ms']:.2f} | {node_str} | {ratio_str} |")
    if ratios:
        geo = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        print(f"| **Geomean ({len(ratios)} cases)** | — | — | **{geo:.2f}x** |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
