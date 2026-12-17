#!/usr/bin/env python3
"""A/B benchmark harness comparing `shojs` against `node` (V8).

Measures cold startup, JS compute, filesystem I/O, crypto + zlib, and HTTP/1.1
loopback throughput across both runtimes and prints a Markdown summary table
(or JSON with `--json`).
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


BENCHMARKS = [
    (
        "cold_startup",
        "Cold startup (print ok)",
        "console.log('ok');\n",
    ),
    (
        "js_compute_json",
        "JS compute + JSON (5k objects)",
        """
const arr = [];
for (let i = 0; i < 5000; i++) arr.push({ id: i, name: 'item-' + i, v: (i * 31) % 997 });
const s = JSON.stringify(arr);
const back = JSON.parse(s);
let sum = 0;
for (let i = 0; i < back.length; i++) sum += back[i].v;
console.log(sum);
""",
    ),
    (
        "fs_io_100_files",
        "FS sync write/read/rm (100 files)",
        """
const fs = require('node:fs');
const path = require('node:path');
const dir = path.join(process.argv[2], 'bench-' + Math.random().toString(16).slice(2));
fs.mkdirSync(dir, { recursive: true });
const payload = 'x'.repeat(4096);
for (let i = 0; i < 100; i++) fs.writeFileSync(path.join(dir, i + '.txt'), payload);
let total = 0;
for (let i = 0; i < 100; i++) total += fs.readFileSync(path.join(dir, i + '.txt')).length;
fs.rmSync(dir, { recursive: true, force: true });
console.log(total);
""",
    ),
    (
        "crypto_zlib",
        "Crypto SHA-256 + Zlib gzip (50x)",
        """
const crypto = require('node:crypto');
const zlib = require('node:zlib');
const buf = Buffer.from('shojs benchmark payload '.repeat(200));
let bytes = 0;
for (let i = 0; i < 50; i++) {
  const h = crypto.createHash('sha256').update(buf).digest();
  const gz = zlib.gzipSync(Buffer.concat([buf, h]));
  bytes += zlib.gunzipSync(gz).length;
}
console.log(bytes);
""",
    ),
    (
        "http_loopback_50",
        "HTTP/1.1 loopback server + fetch (50 reqs)",
        """
const http = require('node:http');
(async () => {
  const srv = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, url: req.url }));
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  let ok = 0;
  for (let i = 0; i < 50; i++) {
    const r = await fetch(`http://127.0.0.1:${port}/item/${i}`);
    const j = await r.json();
    if (j.ok) ok++;
  }
  await new Promise((r) => srv.close(r));
  console.log(ok);
})().catch((e) => { console.error(e); process.exit(1); });
""",
    ),
]


def run_once(binary: str, script_path: Path, work_dir: Path) -> tuple[float, str]:
    t0 = time.perf_counter()
    res = subprocess.run(
        [binary, str(script_path), str(work_dir)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(
            f"{binary} failed ({res.returncode}) on {script_path.name}: {res.stderr.strip()}"
        )
    return elapsed_ms, res.stdout.strip()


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
    parser = argparse.ArgumentParser(description="Benchmark shojs vs node (V8).")
    parser.add_argument("--shojs", default=find_default_shojs(), help="Path to shojs binary")
    parser.add_argument("--node", default=shutil.which("node") or "node", help="Path to node binary")
    parser.add_argument("--runs", type=int, default=5, help="Measured runs per benchmark")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per benchmark")
    parser.add_argument("--json", action="store_true", help="Emit JSON results")
    args = parser.parse_args()

    if not Path(args.shojs).is_file():
        print(f"error: shojs binary not found at {args.shojs}", file=sys.stderr)
        print("hint: build with `cargo build --release -p shojs`", file=sys.stderr)
        return 1
    has_node = shutil.which(args.node) is not None or Path(args.node).is_file()

    results = []
    with tempfile.TemporaryDirectory(prefix="shojs-bench-") as tmp:
        tmp_path = Path(tmp)
        for bench_id, label, source in BENCHMARKS:
            script = tmp_path / f"{bench_id}.cjs"
            script.write_text(source, encoding="utf-8")

            for _ in range(args.warmup):
                run_once(args.shojs, script, tmp_path)
                if has_node:
                    run_once(args.node, script, tmp_path)

            sho_times = []
            sho_out = ""
            for _ in range(args.runs):
                ms, sho_out = run_once(args.shojs, script, tmp_path)
                sho_times.append(ms)

            node_times = []
            node_out = None
            if has_node:
                for _ in range(args.runs):
                    ms, node_out = run_once(args.node, script, tmp_path)
                    node_times.append(ms)
                if sho_out != node_out:
                    raise RuntimeError(
                        f"A/B output mismatch on {bench_id}: shojs={sho_out!r} node={node_out!r}"
                    )

            sho_med = statistics.median(sho_times)
            node_med = statistics.median(node_times) if node_times else None
            ratio = (sho_med / node_med) if (node_med and node_med > 0) else None
            results.append(
                {
                    "id": bench_id,
                    "label": label,
                    "shojs_ms": round(sho_med, 2),
                    "node_ms": round(node_med, 2) if node_med is not None else None,
                    "ratio_shojs_over_node": round(ratio, 2) if ratio is not None else None,
                    "output_match": node_out is None or sho_out == node_out,
                }
            )

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    print("| Benchmark | shojs (ms) | node (ms) | shojs / node |")
    print("|---|---:|---:|---:|")
    for r in results:
        node_str = f"{r['node_ms']:.2f}" if r["node_ms"] is not None else "n/a"
        ratio_str = (
            f"{r['ratio_shojs_over_node']:.2f}x"
            if r["ratio_shojs_over_node"] is not None
            else "n/a"
        )
        print(f"| {r['label']} | {r['shojs_ms']:.2f} | {node_str} | {ratio_str} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
