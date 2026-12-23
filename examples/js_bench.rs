//! Zero-dependency reproducible benchmark and Layer-A isolation driver for the
//! compiled JS-to-WASM engine (`wasm/js`) running on `shoken`'s x86-64-v3 backend.
//!
//! Run standalone for a quick human-readable table:
//! `cargo run --release --example js_bench`
//!
//! Or drive from `tools/bench-js` with structured flags:
//! `target/release/examples/js_bench --list-json`
//! `target/release/examples/js_bench --mode warm --case numeric_loop_1m --runs 5 --json`
//! `target/release/examples/js_bench --mode steady --case numeric_loop_1m --runs 5 --json`
//! `target/release/examples/js_bench --mode wasm --case wasm_numeric_loop_1m --runs 5 --json`

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use shoken::{
    CapTable, DomainSpec, DomainStats, Engine, Imports, Instance, InstanceConfig, Kernel, Module,
    Val,
};

/// One JavaScript benchmark case supported identically by `sho` (`wasm/js`) and `node`.
#[derive(Clone, Copy, Debug)]
struct JsCase {
    name: &'static str,
    category: &'static str,
    /// Self-contained expression/script for cold CLI and warm fresh-eval modes.
    /// Produces the final expression value (or sets `globalThis.__p_out` when `is_async`).
    script: &'static str,
    /// One-time compilation setup defining `function __bench() { ... }` for steady mode.
    setup: &'static str,
    /// Expression invoked repeatedly inside steady mode (returns the oracle value).
    run_expr: &'static str,
    /// Default inner iteration count for steady-state hot execution.
    steady_iters: usize,
    /// Expected oracle result string (identical on `sho` and `node`).
    expected: &'static str,
    /// True for Promise microtask cases that drain microtasks before inspecting `__p_out`.
    is_async: bool,
}

const JS_CASES: &[JsCase] = &[
    // --- A. Continuity core (8 baseline cases tracked in doc/benchmark.md) ---
    JsCase {
        name: "cold_expr_1_plus_2",
        category: "startup",
        script: "1 + 2",
        setup: "function __bench() { return 1 + 2; }",
        run_expr: "__bench()",
        steady_iters: 100_000,
        expected: "3",
        is_async: false,
    },
    JsCase {
        name: "numeric_loop_1m",
        category: "numeric",
        script: "(() => { let s = 0; for (let i = 0; i < 1000000; i++) { s += i; } return s; })()",
        setup: "function __bench() { let s = 0; for (let i = 0; i < 1000000; i++) { s += i; } return s; }",
        run_expr: "__bench()",
        steady_iters: 5,
        expected: "499999500000",
        is_async: false,
    },
    JsCase {
        name: "recursive_fib_24",
        category: "calls",
        script: "(() => { function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } return fib(24); })()",
        setup: "function __bench() { function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } return fib(24); }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "46368",
        is_async: false,
    },
    JsCase {
        name: "object_shapes_100k",
        category: "objects",
        script: "(() => { let o = { a: 1, b: 2, c: 3 }; let s = 0; for (let i = 0; i < 100000; i++) { o.a = i; s += o.a + o.b + o.c; } return s; })()",
        setup: "function __bench() { let o = { a: 1, b: 2, c: 3 }; let s = 0; for (let i = 0; i < 100000; i++) { o.a = i; s += o.a + o.b + o.c; } return s; }",
        run_expr: "__bench()",
        steady_iters: 5,
        expected: "5000450000",
        is_async: false,
    },
    JsCase {
        name: "array_map_filter_20k",
        category: "arrays",
        script: "(() => { const a = []; for (let i = 0; i < 20000; i++) a.push(i); const r = a.filter(x => (x & 1) === 0).map(x => x * 2); return r.length; })()",
        setup: "function __bench() { const a = []; for (let i = 0; i < 20000; i++) a.push(i); const r = a.filter(x => (x & 1) === 0).map(x => x * 2); return r.length; }",
        run_expr: "__bench()",
        steady_iters: 5,
        expected: "10000",
        is_async: false,
    },
    JsCase {
        name: "closure_calls_100k",
        category: "closures",
        script: "(() => { function mk(b) { let acc = b; return (x) => { acc += x; return acc; }; } const f = mk(0); let r = 0; for (let i = 0; i < 100000; i++) r = f(1); return r; })()",
        setup: "function mk(b) { let acc = b; return (x) => { acc += x; return acc; }; } function __bench() { const f = mk(0); let r = 0; for (let i = 0; i < 100000; i++) r = f(1); return r; }",
        run_expr: "__bench()",
        steady_iters: 5,
        expected: "100000",
        is_async: false,
    },
    JsCase {
        name: "cyclic_gc_10k",
        category: "gc",
        script: "(() => { let keep = { tag: 42 }; for (let i = 0; i < 10000; i++) { let a = { i: i }; let b = { a: a }; a.b = b; } return keep.tag; })()",
        setup: "function __bench() { let keep = { tag: 42 }; for (let i = 0; i < 10000; i++) { let a = { i: i }; let b = { a: a }; a.b = b; } return keep.tag; }",
        run_expr: "__bench()",
        steady_iters: 5,
        expected: "42",
        is_async: false,
    },
    JsCase {
        name: "eval_compile_unload_200",
        category: "compile",
        script: "(() => { let s = 0; for (let i = 0; i < 200; i++) { s += eval(i + ' + 1'); } return s; })()",
        setup: "function __bench() { let s = 0; for (let i = 0; i < 200; i++) { s += eval(i + ' + 1'); } return s; }",
        run_expr: "__bench()",
        steady_iters: 2,
        expected: "20100",
        is_async: false,
    },
    // --- B. Expanded supported-JS subsystems ---
    JsCase {
        name: "poly_proto_access_50k",
        category: "objects",
        script: "(() => { class Base { constructor(x) { this.x = x; } get val() { return this.x + 1; } step(k) { return this.val + k; } } const arr = [new Base(1), { x: 2, a: 1, __proto__: Base.prototype }, { b: 2, x: 3, __proto__: Base.prototype }, { c: 3, d: 4, x: 4, __proto__: Base.prototype }]; let s = 0; for (let i = 0; i < 50000; i++) { const o = arr[i & 3]; s += o.step(i & 7); } return s; })()",
        setup: "class Base { constructor(x) { this.x = x; } get val() { return this.x + 1; } step(k) { return this.val + k; } } const __poly = [new Base(1), { x: 2, a: 1, __proto__: Base.prototype }, { b: 2, x: 3, __proto__: Base.prototype }, { c: 3, d: 4, x: 4, __proto__: Base.prototype }]; function __bench() { let s = 0; for (let i = 0; i < 50000; i++) { const o = __poly[i & 3]; s += o.step(i & 7); } return s; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "350000",
        is_async: false,
    },
    JsCase {
        name: "string_concat_slice_20k",
        category: "strings",
        script: "(() => { let acc = 0; let base = 'sho-wasm-js-benchmark-'; for (let i = 0; i < 20000; i++) { const s = base + (i & 255); const sub = s.slice(4, 15); acc += sub.length + sub.charCodeAt(i % 11) + s.indexOf('js'); } return acc; })()",
        setup: "function __bench() { let acc = 0; let base = 'sho-wasm-js-benchmark-'; for (let i = 0; i < 20000; i++) { const s = base + (i & 255); const sub = s.slice(4, 15); acc += sub.length + sub.charCodeAt(i % 11) + s.indexOf('js'); } return acc; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "2327296",
        is_async: false,
    },
    JsCase {
        name: "json_roundtrip_500",
        category: "json",
        script: "(() => { const obj = { id: 42, name: 'sho', active: true, tags: ['wasm', 'x64', 'js', 'gc'], nested: { a: 1, b: 2.5, c: [10, 20, 30, 40], d: null } }; let sum = 0; for (let i = 0; i < 500; i++) { obj.id = i; const s = JSON.stringify(obj); const p = JSON.parse(s); sum += p.id + p.nested.c[2] + p.tags.length; } return sum; })()",
        setup: "const __jobj = { id: 42, name: 'sho', active: true, tags: ['wasm', 'x64', 'js', 'gc'], nested: { a: 1, b: 2.5, c: [10, 20, 30, 40], d: null } }; function __bench() { let sum = 0; for (let i = 0; i < 500; i++) { __jobj.id = i; const s = JSON.stringify(__jobj); const p = JSON.parse(s); sum += p.id + p.nested.c[2] + p.tags.length; } return sum; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "141750",
        is_async: false,
    },
    JsCase {
        name: "map_set_churn_20k",
        category: "collections",
        script: "(() => { const m = new Map(); const st = new Set(); let acc = 0; for (let i = 0; i < 20000; i++) { const k = i & 511; m.set(k, i); st.add(k); if ((i & 3) === 0) { acc += m.get(k); if (st.has(k)) { m.delete(k); st.delete(k); } } } return acc + m.size + st.size; })()",
        setup: "function __bench() { const m = new Map(); const st = new Set(); let acc = 0; for (let i = 0; i < 20000; i++) { const k = i & 511; m.set(k, i); st.add(k); if ((i & 3) === 0) { acc += m.get(k); if (st.has(k)) { m.delete(k); st.delete(k); } } } return acc + m.size + st.size; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "49990768",
        is_async: false,
    },
    JsCase {
        name: "gen_iter_for_of_20k",
        category: "generators",
        script: "(() => { function* range(n) { for (let i = 0; i < n; i++) yield i; } let s = 0; for (const x of range(20000)) s += x; return s; })()",
        setup: "function* range(n) { for (let i = 0; i < n; i++) yield i; } function __bench() { let s = 0; for (const x of range(20000)) s += x; return s; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "199990000",
        is_async: false,
    },
    JsCase {
        name: "promise_microtask_5k",
        category: "promises",
        script: "(() => { globalThis.__p_out = 0; let p = Promise.resolve(0); for (let i = 0; i < 5000; i++) { p = p.then(v => v + 1); } p.then(v => { globalThis.__p_out = v; }); return 'pending'; })()",
        setup: "function __bench() { globalThis.__p_out = 0; let p = Promise.resolve(0); for (let i = 0; i < 5000; i++) { p = p.then(v => v + 1); } p.then(v => { globalThis.__p_out = v; }); return 'pending'; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "5000",
        is_async: true,
    },
    JsCase {
        name: "try_catch_hot_and_throw",
        category: "exceptions",
        script: "(() => { let s = 0; for (let i = 0; i < 100000; i++) { try { s += (i & 7); } catch (e) { s -= 1; } } for (let j = 0; j < 2000; j++) { try { throw j; } catch (e) { s += e; } } return s; })()",
        setup: "function __bench() { let s = 0; for (let i = 0; i < 100000; i++) { try { s += (i & 7); } catch (e) { s -= 1; } } for (let j = 0; j < 2000; j++) { try { throw j; } catch (e) { s += e; } } return s; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "2349000",
        is_async: false,
    },
    // --- C. Composite macro workloads ---
    JsCase {
        name: "macro_nbody_f64",
        category: "macro_fp",
        script: "(() => { const bodies = [{ x: 0.0, y: 0.0, z: 0.0, vx: 0.0, vy: 0.0, vz: 0.0, m: 39.47841760435743 }, { x: 4.8414314424647209, y: -1.1603200440274284, z: -0.1036220444711231, vx: 0.6063263929958320, vy: 2.8119868449162600, vz: -0.0252183616598876, m: 0.0376936748703895 }, { x: 8.3433667182445799, y: 4.1247985641243048, z: -0.4035234171143214, vx: -1.0107743461787924, vy: 1.8256623712304119, vz: 0.0084157613765842, m: 0.0112863261319688 }, { x: 12.8943695621391310, y: -15.1111514016986312, z: -0.2233075788926557, vx: 1.0827910064415354, vy: 0.8687130181696082, vz: -0.0108326374013636, m: 0.0017237240570597 }, { x: 15.3796971148509165, y: -25.9193146099879641, z: 0.1792587729503712, vx: 0.9790907322438980, vy: 0.5946989986476762, vz: -0.0347559555040781, m: 0.0020336868699246 }]; const dt = 0.01; for (let step = 0; step < 5000; step++) { for (let i = 0; i < 5; i++) { const bi = bodies[i]; for (let j = i + 1; j < 5; j++) { const bj = bodies[j]; const dx = bi.x - bj.x; const dy = bi.y - bj.y; const dz = bi.z - bj.z; const d2 = dx * dx + dy * dy + dz * dz; const mag = dt / (d2 * Math.sqrt(d2)); bi.vx -= dx * bj.m * mag; bi.vy -= dy * bj.m * mag; bi.vz -= dz * bj.m * mag; bj.vx += dx * bi.m * mag; bj.vy += dy * bi.m * mag; bj.vz += dz * bi.m * mag; } } for (let i = 0; i < 5; i++) { const b = bodies[i]; b.x += dt * b.vx; b.y += dt * b.vy; b.z += dt * b.vz; } } let e = 0.0; for (let i = 0; i < 5; i++) { const bi = bodies[i]; e += 0.5 * bi.m * (bi.vx * bi.vx + bi.vy * bi.vy + bi.vz * bi.vz); for (let j = i + 1; j < 5; j++) { const bj = bodies[j]; const dx = bi.x - bj.x; const dy = bi.y - bj.y; const dz = bi.z - bj.z; e -= (bi.m * bj.m) / Math.sqrt(dx * dx + dy * dy + dz * dz); } } return Math.round(e * 1000000); })()",
        setup: "function __bench() { const bodies = [{ x: 0.0, y: 0.0, z: 0.0, vx: 0.0, vy: 0.0, vz: 0.0, m: 39.47841760435743 }, { x: 4.8414314424647209, y: -1.1603200440274284, z: -0.1036220444711231, vx: 0.6063263929958320, vy: 2.8119868449162600, vz: -0.0252183616598876, m: 0.0376936748703895 }, { x: 8.3433667182445799, y: 4.1247985641243048, z: -0.4035234171143214, vx: -1.0107743461787924, vy: 1.8256623712304119, vz: 0.0084157613765842, m: 0.0112863261319688 }, { x: 12.8943695621391310, y: -15.1111514016986312, z: -0.2233075788926557, vx: 1.0827910064415354, vy: 0.8687130181696082, vz: -0.0108326374013636, m: 0.0017237240570597 }, { x: 15.3796971148509165, y: -25.9193146099879641, z: 0.1792587729503712, vx: 0.9790907322438980, vy: 0.5946989986476762, vz: -0.0347559555040781, m: 0.0020336868699246 }]; const dt = 0.01; for (let step = 0; step < 5000; step++) { for (let i = 0; i < 5; i++) { const bi = bodies[i]; for (let j = i + 1; j < 5; j++) { const bj = bodies[j]; const dx = bi.x - bj.x; const dy = bi.y - bj.y; const dz = bi.z - bj.z; const d2 = dx * dx + dy * dy + dz * dz; const mag = dt / (d2 * Math.sqrt(d2)); bi.vx -= dx * bj.m * mag; bi.vy -= dy * bj.m * mag; bi.vz -= dz * bj.m * mag; bj.vx += dx * bi.m * mag; bj.vy += dy * bi.m * mag; bj.vz += dz * bi.m * mag; } } for (let i = 0; i < 5; i++) { const b = bodies[i]; b.x += dt * b.vx; b.y += dt * b.vy; b.z += dt * b.vz; } } let e = 0.0; for (let i = 0; i < 5; i++) { const bi = bodies[i]; e += 0.5 * bi.m * (bi.vx * bi.vx + bi.vy * bi.vy + bi.vz * bi.vz); for (let j = i + 1; j < 5; j++) { const bj = bodies[j]; const dx = bi.x - bj.x; const dy = bi.y - bj.y; const dz = bi.z - bj.z; e -= (bi.m * bj.m) / Math.sqrt(dx * dx + dy * dy + dz * dz); } } return Math.round(e * 1000000); }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "-169234",
        is_async: false,
    },
    JsCase {
        name: "macro_json_tree_transform",
        category: "macro_ast",
        script: "(() => { function build(depth, seed) { if (depth === 0) return { kind: 'leaf', v: seed, name: 'n' + (seed & 15) }; return { kind: 'branch', op: (seed & 1) ? 'add' : 'mul', left: build(depth - 1, seed * 2 + 1), right: build(depth - 1, seed * 2 + 2) }; } const tree = build(10, 1); const parsed = JSON.parse(JSON.stringify(tree)); const counts = new Map(); function evalTree(n) { if (n.kind === 'leaf') { counts.set(n.name, (counts.get(n.name) || 0) + 1); return n.v & 255; } const l = evalTree(n.left); const r = evalTree(n.right); return n.op === 'add' ? ((l + r) & 65535) : (((l ^ r) + 3) & 65535); } const res = evalTree(parsed); return res * 100 + counts.size; })()",
        setup: "function build(depth, seed) { if (depth === 0) return { kind: 'leaf', v: seed, name: 'n' + (seed & 15) }; return { kind: 'branch', op: (seed & 1) ? 'add' : 'mul', left: build(depth - 1, seed * 2 + 1), right: build(depth - 1, seed * 2 + 2) }; } function __bench() { const tree = build(10, 1); const parsed = JSON.parse(JSON.stringify(tree)); const counts = new Map(); function evalTree(n) { if (n.kind === 'leaf') { counts.set(n.name, (counts.get(n.name) || 0) + 1); return n.v & 255; } const l = evalTree(n.left); const r = evalTree(n.right); return n.op === 'add' ? ((l + r) & 65535) : (((l ^ r) + 3) & 65535); } const res = evalTree(parsed); return res * 100 + counts.size; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "409316",
        is_async: false,
    },
    JsCase {
        name: "macro_sieve_50k",
        category: "macro_algo",
        script: "(() => { const n = 50000; const isPrime = []; for (let i = 0; i <= n; i++) isPrime.push(1); isPrime[0] = 0; isPrime[1] = 0; for (let p = 2; p * p <= n; p++) { if (isPrime[p]) { for (let m = p * p; m <= n; m += p) isPrime[m] = 0; } } let count = 0; let last = 0; for (let i = 2; i <= n; i++) { if (isPrime[i]) { count++; last = i; } } return count * 100000 + last; })()",
        setup: "function __bench() { const n = 50000; const isPrime = []; for (let i = 0; i <= n; i++) isPrime.push(1); isPrime[0] = 0; isPrime[1] = 0; for (let p = 2; p * p <= n; p++) { if (isPrime[p]) { for (let m = p * p; m <= n; m += p) isPrime[m] = 0; } } let count = 0; let last = 0; for (let i = 2; i <= n; i++) { if (isPrime[i]) { count++; last = i; } } return count * 100000 + last; }",
        run_expr: "__bench()",
        steady_iters: 3,
        expected: "513349999",
        is_async: false,
    },
];

/// Builds a realistic ~290 KiB JS bundle with 300 distinct non-trivial
/// functions (plus 300 nested helpers) where only 30 (10%) are invoked on
/// startup.
fn build_large_cold_bundle_300fn() -> (String, String) {
    use std::fmt::Write as _;

    let mut defs = String::with_capacity(320 * 1024);
    defs.push_str("const BUNDLE_SEED = 17;\n");
    for i in 0..300usize {
        let k1 = (i * 7 + 3) % 97 + 1;
        let k2 = (i * 13 + 5) % 89 + 1;
        let k3 = (i * 19 + 11) % 73 + 1;
        let _ = writeln!(
            defs,
            "function mod_fn_{i}(x, y) {{\n\
             \x20 const base = (x + {k1}) * {k2} + BUNDLE_SEED;\n\
             \x20 const state = {{ id: {i}, acc: base & 65535, tag: 'm{i}', extra: y + {k3} }};\n\
             \x20 function inner_step_{i}(v, n) {{\n\
             \x20   let t = v ^ (n + {k1});\n\
             \x20   if ((t & 3) === 0) {{ t = (t + state.extra) & 65535; }}\n\
             \x20   else if ((t & 3) === 1) {{ t = (t * 3 + {k2}) & 65535; }}\n\
             \x20   else {{ t = (t + (n * {k3})) & 65535; }}\n\
             \x20   return t;\n\
             \x20 }}\n\
             \x20 const items = [state.acc, state.extra, {k1}, {k2}, {k3}];\n\
             \x20 let total = state.id;\n\
             \x20 for (let j = 0; j < items.length; j++) {{\n\
             \x20   const cur = items[j];\n\
             \x20   total = (total + inner_step_{i}(cur, j)) & 65535;\n\
             \x20   if ((total & 7) === 3) {{ state.acc = (state.acc + cur) & 65535; }}\n\
             \x20   else {{ state.extra = (state.extra ^ cur) & 65535; }}\n\
             \x20 }}\n\
             \x20 const summary = state.tag.length + state.acc + state.extra;\n\
             \x20 const bonus = (x > y) ? ((x - y) * {k1}) : ((y - x) * {k2});\n\
             \x20 let tail = 0;\n\
             \x20 for (let r = 0; r < 4; r++) {{ tail = (tail + ((total + r * {k3}) & 255)) & 65535; }}\n\
             \x20 return (total + summary + bonus + tail) & 1048575;\n\
             }}"
        );
    }

    let mut run_body = String::with_capacity(4096);
    run_body.push_str("let sum = 0;\n");
    for i in (0..300usize).step_by(10) {
        let _ = writeln!(
            run_body,
            "sum = (sum + mod_fn_{i}({i}, {})) & 1073741823;",
            i + 5
        );
    }
    run_body.push_str("return sum;");

    let script = format!("(() => {{\n{defs}{run_body}\n}})()");
    let setup = format!("{defs}function __bench() {{\n{run_body}\n}}");
    (script, setup)
}

fn all_js_cases() -> &'static [JsCase] {
    static CASES: OnceLock<Vec<JsCase>> = OnceLock::new();
    CASES
        .get_or_init(|| {
            let mut cases = JS_CASES.to_vec();
            let (script, setup) = build_large_cold_bundle_300fn();
            cases.push(JsCase {
                name: "large_cold_bundle_300fn",
                category: "macro_bundle",
                script: Box::leak(script.into_boxed_str()),
                setup: Box::leak(setup.into_boxed_str()),
                run_expr: "__bench()",
                steady_iters: 20,
                expected: "1140442",
                is_async: false,
            });
            cases
        })
        .as_slice()
}

// ---------------------------------------------------------------------------
// Layer-A raw WebAssembly isolation kernels (minimal hand-encoded Core 1.0)
// ---------------------------------------------------------------------------

struct WasmCase {
    name: &'static str,
    paired_js: &'static str,
    steady_iters: usize,
    expected: i64,
    build: fn() -> Vec<u8>,
}

const WASM_CASES: &[WasmCase] = &[
    WasmCase {
        name: "wasm_numeric_loop_1m",
        paired_js: "numeric_loop_1m",
        steady_iters: 20,
        expected: 499_999_500_000,
        build: build_wasm_numeric_loop_1m,
    },
    WasmCase {
        name: "wasm_recursive_fib_24",
        paired_js: "recursive_fib_24",
        steady_iters: 20,
        expected: 46_368,
        build: build_wasm_recursive_fib_24,
    },
    WasmCase {
        name: "wasm_mem_sum_100k",
        paired_js: "object_shapes_100k",
        steady_iters: 50,
        expected: 5_000_450_000,
        build: build_wasm_mem_sum_100k,
    },
    WasmCase {
        name: "wasm_call_indirect_100k",
        paired_js: "closure_calls_100k",
        steady_iters: 20,
        expected: 100_000,
        build: build_wasm_call_indirect_100k,
    },
];

fn push_uleb(out: &mut Vec<u8>, mut v: u32) {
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

fn push_sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_name_section(out: &mut Vec<u8>, func_names: &[(u32, &str)]) {
    let mut sub = Vec::new();
    push_uleb(&mut sub, func_names.len() as u32);
    for &(idx, name) in func_names {
        push_uleb(&mut sub, idx);
        push_uleb(&mut sub, name.len() as u32);
        sub.extend_from_slice(name.as_bytes());
    }
    let mut sec = Vec::new();
    push_uleb(&mut sec, 4);
    sec.extend_from_slice(b"name");
    sec.push(1); // function names subsection
    push_uleb(&mut sec, sub.len() as u32);
    sec.extend_from_slice(&sub);
    push_section(out, 0, &sec);
}

/// Pure `i64` loop: `let s = 0; for (let i = 0; i < 1_000_000; i++) s += i; return s;`
fn build_wasm_numeric_loop_1m() -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type 0: () -> i64
    push_section(&mut m, 1, &[1, 0x60, 0, 1, 0x7e]);
    // Func 0: type 0
    push_section(&mut m, 3, &[1, 0]);
    // Export "run" -> func 0
    push_section(&mut m, 7, &[1, 3, b'r', b'u', b'n', 0x00, 0]);
    // Body: locals [i64 (s), i64 (i)]
    let mut body = vec![1, 2, 0x7e]; // 1 decl: 2 x i64
    body.extend_from_slice(&[
        0x03, 0x40, // loop
        0x20, 0x00, // local.get 0 (s)
        0x20, 0x01, // local.get 1 (i)
        0x7c, // i64.add
        0x21, 0x00, // local.set 0
        0x20, 0x01, // local.get 1 (i)
        0x42, 0x01, // i64.const 1
        0x7c, // i64.add
        0x22, 0x01, // local.tee 1
        0x42, // i64.const 1_000_000
    ]);
    push_sleb64(&mut body, 1_000_000);
    body.extend_from_slice(&[
        0x53, // i64.lt_s
        0x0d, 0x00, // br_if 0
        0x0b, // end loop
        0x20, 0x00, // local.get 0 (s)
        0x0b, // end func
    ]);
    let mut code = vec![1];
    push_uleb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_section(&mut m, 10, &code);
    push_name_section(&mut m, &[(0, "wasm_numeric_loop_1m")]);
    m
}

/// Pure `i32` recursive `fib(24)` returning `i64`.
fn build_wasm_recursive_fib_24() -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type 0: (i32) -> i32, Type 1: () -> i64
    push_section(&mut m, 1, &[2, 0x60, 1, 0x7f, 1, 0x7f, 0x60, 0, 1, 0x7e]);
    // Func 0: fib (type 0), Func 1: run (type 1)
    push_section(&mut m, 3, &[2, 0, 1]);
    // Export "run" -> func 1
    push_section(&mut m, 7, &[1, 3, b'r', b'u', b'n', 0x00, 1]);

    // fib(n): if n <= 1 return n; return fib(n-1) + fib(n-2)
    let fib_body: Vec<u8> = vec![
        0x00, // 0 locals
        0x20, 0x00, // local.get 0
        0x41, 0x01, // i32.const 1
        0x4c, // i32.le_s
        0x04, 0x40, // if
        0x20, 0x00, // local.get 0
        0x0f, // return
        0x0b, // end if
        0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x00, // fib(n - 1)
        0x20, 0x00, 0x41, 0x02, 0x6b, 0x10, 0x00, // fib(n - 2)
        0x6a, // i32.add
        0x0b, // end
    ];
    let run_body: Vec<u8> = vec![
        0x00, // 0 locals
        0x41, 24, // i32.const 24
        0x10, 0x00, // call fib
        0xac, // i64.extend_i32_s
        0x0b, // end
    ];
    let mut code = vec![2];
    push_uleb(&mut code, fib_body.len() as u32);
    code.extend_from_slice(&fib_body);
    push_uleb(&mut code, run_body.len() as u32);
    code.extend_from_slice(&run_body);
    push_section(&mut m, 10, &code);
    push_name_section(&mut m, &[(0, "wasm_fib"), (1, "wasm_recursive_fib_24")]);
    m
}

/// Linear-memory 3-slot struct loop matching `object_shapes_100k` (offsets 0, 8, 16).
fn build_wasm_mem_sum_100k() -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type 0: () -> i64
    push_section(&mut m, 1, &[1, 0x60, 0, 1, 0x7e]);
    push_section(&mut m, 3, &[1, 0]);
    // Memory 0: min 1 page
    push_section(&mut m, 5, &[1, 0x00, 1]);
    push_section(&mut m, 7, &[1, 3, b'r', b'u', b'n', 0x00, 0]);

    // locals: 0=s (i64), 1=i (i64)
    let mut body = vec![1, 2, 0x7e];
    // mem[0]=1, mem[8]=2, mem[16]=3
    body.extend_from_slice(&[
        0x41, 0x00, 0x42, 0x01, 0x37, 0x03, 0x00, // i64.store offset=0
        0x41, 0x00, 0x42, 0x02, 0x37, 0x03, 0x08, // i64.store offset=8
        0x41, 0x00, 0x42, 0x03, 0x37, 0x03, 0x10, // i64.store offset=16
        0x03, 0x40, // loop
        0x41, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00, // mem[0] = i
        0x20, 0x00, // s
        0x41, 0x00, 0x29, 0x03, 0x00, // mem[0]
        0x41, 0x00, 0x29, 0x03, 0x08, // mem[8]
        0x7c, // +
        0x41, 0x00, 0x29, 0x03, 0x10, // mem[16]
        0x7c, // +
        0x7c, // s + ...
        0x21, 0x00, // s = ...
        0x20, 0x01, 0x42, 0x01, 0x7c, 0x22, 0x01, // i++
        0x42,
    ]);
    push_sleb64(&mut body, 100_000);
    body.extend_from_slice(&[0x53, 0x0d, 0x00, 0x0b, 0x20, 0x00, 0x0b]);

    let mut code = vec![1];
    push_uleb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_section(&mut m, 10, &code);
    push_name_section(&mut m, &[(0, "wasm_mem_sum_100k")]);
    m
}

/// 100,000 `call_indirect` calls using the exact 6-arg `(i32 x 6) -> i32` signature of `CompiledJsFn`.
fn build_wasm_call_indirect_100k() -> Vec<u8> {
    let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Type 0: (i32, i32, i32, i32, i32, i32) -> i32, Type 1: () -> i64
    push_section(
        &mut m,
        1,
        &[
            2, 0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f, 0x60, 0, 1, 0x7e,
        ],
    );
    // Func 0: callee (type 0), Func 1: run (type 1)
    push_section(&mut m, 3, &[2, 0, 1]);
    // Table 0: funcref min 2
    push_section(&mut m, 4, &[1, 0x70, 0x00, 2]);
    // Memory 0: min 1 page
    push_section(&mut m, 5, &[1, 0x00, 1]);
    // Export "run" -> func 1
    push_section(&mut m, 7, &[1, 3, b'r', b'u', b'n', 0x00, 1]);
    // Active elem segment: table 0 offset 1 -> [func 0]
    push_section(&mut m, 9, &[1, 0x00, 0x41, 0x01, 0x0b, 1, 0x00]);

    // callee(p0..p5): mem[p5] = mem[p5] + p3; return 0
    let callee_body: Vec<u8> = vec![
        0x00, // 0 locals
        0x20, 0x05, // addr = p5
        0x20, 0x05, 0x28, 0x02, 0x00, // i32.load mem[p5]
        0x20, 0x03, // p3 (delta)
        0x6a, // i32.add
        0x36, 0x02, 0x00, // i32.store mem[p5]
        0x41, 0x00, // return 0
        0x0b,
    ];
    // run(): mem[0] = 0; for i in 0..100000: call_indirect(0,0,0,1,1,0, slot=1); return mem[0] as i64
    let mut run_body: Vec<u8> = vec![1, 1, 0x7f]; // 1 local: i32 i
    run_body.extend_from_slice(&[
        0x41, 0x00, 0x41, 0x00, 0x36, 0x02, 0x00, // mem[0] = 0
        0x03, 0x40, // loop
        0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0x41, 0x01, 0x41, 0x01, 0x41, 0x00, 0x41,
        0x01, // slot=1
        0x11, 0x00, 0x00, // call_indirect type 0 table 0
        0x1a, // drop
        0x20, 0x00, 0x41, 0x01, 0x6a, 0x22, 0x00, // i++
        0x41,
    ]);
    push_sleb64(&mut run_body, 100_000);
    run_body.extend_from_slice(&[
        0x48, // i32.lt_s
        0x0d, 0x00, // br_if 0
        0x0b, // end loop
        0x41, 0x00, 0x28, 0x02, 0x00, // i32.load mem[0]
        0xac, // i64.extend_i32_s
        0x0b,
    ]);

    let mut code = vec![2];
    push_uleb(&mut code, callee_body.len() as u32);
    code.extend_from_slice(&callee_body);
    push_uleb(&mut code, run_body.len() as u32);
    code.extend_from_slice(&run_body);
    push_section(&mut m, 10, &code);
    push_name_section(
        &mut m,
        &[(0, "wasm_indirect_callee"), (1, "wasm_call_indirect_100k")],
    );
    m
}

// ---------------------------------------------------------------------------
// Module loading & execution helpers
// ---------------------------------------------------------------------------

fn build_or_load_js_module(wasm_path: Option<&Path>) -> (Arc<Module>, usize, Duration) {
    let path = match wasm_path {
        Some(p) => p.to_path_buf(),
        None => {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let wasm_dir = root.join("wasm/js");
            let manifest = wasm_dir.join("Cargo.toml");
            let status = Command::new("cargo")
                .current_dir(&wasm_dir)
                .args([
                    "build",
                    "--manifest-path",
                    manifest.to_str().unwrap(),
                    "--target",
                    "wasm32-unknown-unknown",
                    "--release",
                    "--locked",
                ])
                .status()
                .expect("invoke cargo to build wasm/js");
            assert!(status.success(), "building wasm/js failed");
            wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_js.wasm")
        }
    };
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let t0 = Instant::now();
    let module = Engine::new()
        .compile_optimized(&bytes)
        .expect("compile shomado_js.wasm");
    (module, bytes.len(), t0.elapsed())
}

fn unicode_wasm_module() -> Arc<Module> {
    static UNICODE_MOD: std::sync::OnceLock<Arc<Module>> = std::sync::OnceLock::new();
    Arc::clone(UNICODE_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/unicode");
        let manifest = wasm_dir.join("Cargo.toml");
        let status = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .status()
            .expect("invoke cargo to build wasm/unicode");
        assert!(status.success(), "building wasm/unicode failed");
        let path = wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_unicode.wasm");
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        Engine::new()
            .compile_optimized(&bytes)
            .expect("compile shomado_unicode.wasm")
    }))
}

fn regexp_wasm_module() -> Arc<Module> {
    static REGEXP_MOD: std::sync::OnceLock<Arc<Module>> = std::sync::OnceLock::new();
    Arc::clone(REGEXP_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/regexp");
        let manifest = wasm_dir.join("Cargo.toml");
        let status = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .status()
            .expect("invoke cargo to build wasm/regexp");
        assert!(status.success(), "building wasm/regexp failed");
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_regexp.wasm");
        let bytes = fs::read(&wasm_path).expect("read shomado_regexp.wasm");
        Engine::new()
            .compile_optimized(&bytes)
            .expect("compile shomado_regexp.wasm")
    }))
}

struct WarmRunResult {
    samples_ms: Vec<f64>,
    result: String,
    stats: DomainStats,
}

fn run_sho_warm(
    kernel: &Kernel,
    js_mod: &Arc<Module>,
    case: &JsCase,
    runs: usize,
    background_osr: bool,
) -> WarmRunResult {
    let (in_tx, in_rx) = kernel.create_channel(runs * 2 + 4, 2 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(runs * 2 + 4, 2 * 1024 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc")
        .with_linked_module("unicode", unicode_wasm_module())
        .with_linked_module("regexp", regexp_wasm_module())
        .with_background_osr(background_osr);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 2048,
        ..spec.config
    };
    spec.max_dynamic_code_bytes = 64 * 1024 * 1024;
    spec.max_dynamic_modules = 1024;

    let handle = kernel.spawn(spec).unwrap();
    // Warm up the eval_ipc loop and allocator once.
    in_tx.send_blocking(b"1 + 1".to_vec()).unwrap();
    let _ = out_rx.recv_blocking().unwrap();

    let mut samples_ms = Vec::with_capacity(runs);
    let mut last_reply = String::new();
    for _ in 0..runs {
        let t0 = Instant::now();
        in_tx
            .send_blocking(case.script.as_bytes().to_vec())
            .unwrap();
        let reply = out_rx.recv_blocking().unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let reply_s = decode_bench_reply(&reply)
            .unwrap_or_else(|e| panic!("warm benchmark `{}` error: {e}", case.name));
        if case.is_async {
            in_tx.send_blocking(b"globalThis.__p_out".to_vec()).unwrap();
            let out = decode_bench_reply(&out_rx.recv_blocking().unwrap()).unwrap();
            last_reply = out;
        } else {
            last_reply = reply_s;
        }
        assert_eq!(
            last_reply, case.expected,
            "warm oracle mismatch for `{}`",
            case.name
        );
        samples_ms.push(elapsed_ms);
    }
    drop(in_tx);
    let outcome = handle.join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    WarmRunResult {
        samples_ms,
        result: last_reply,
        stats: outcome.stats,
    }
}

fn decode_bench_reply(raw: &[u8]) -> Result<String, String> {
    match shoken::abi::session::decode_reply(raw) {
        Some(shoken::abi::session::SessionReply::Value(s)) => Ok(s.to_owned()),
        Some(shoken::abi::session::SessionReply::Error(e)) => Err(e.to_owned()),
        Some(shoken::abi::session::SessionReply::Exit { body, .. }) => Ok(body.to_owned()),
        None => Err(format!("malformed reply ({} bytes)", raw.len())),
    }
}

fn run_sho_steady(
    kernel: &Kernel,
    js_mod: &Arc<Module>,
    case: &JsCase,
    runs: usize,
    warmup: usize,
    iters_override: Option<usize>,
    background_osr: bool,
) -> WarmRunResult {
    let iters = iters_override.unwrap_or(case.steady_iters).max(1);
    let (in_tx, in_rx) = kernel.create_channel(runs * 2 + 8, 2 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(runs * 2 + 8, 2 * 1024 * 1024);
    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc")
        .with_linked_module("unicode", unicode_wasm_module())
        .with_linked_module("regexp", regexp_wasm_module())
        .with_background_osr(background_osr);
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    spec.config = InstanceConfig {
        max_memory_pages: 2048,
        ..spec.config
    };
    spec.max_dynamic_code_bytes = 64 * 1024 * 1024;
    spec.max_dynamic_modules = 1024;

    let handle = kernel.spawn(spec).unwrap();
    // 1. Compile setup once in the persistent realm.
    let setup_with_driver = if case.is_async {
        format!(
            "{}\nfunction __run_once() {{ return {}; }}",
            case.setup, case.run_expr
        )
    } else {
        format!(
            "{}\nfunction __run_loop(n) {{ let __r; for (let __k = 0; __k < n; __k++) {{ __r = {}; }} return __r; }}",
            case.setup, case.run_expr
        )
    };
    in_tx.send_blocking(setup_with_driver.into_bytes()).unwrap();
    decode_bench_reply(&out_rx.recv_blocking().unwrap())
        .unwrap_or_else(|e| panic!("steady setup `{}` failed: {e}", case.name));

    // 2. Warmup calls.
    if warmup > 0 {
        if case.is_async {
            for _ in 0..warmup {
                in_tx.send_blocking(b"__run_once()".to_vec()).unwrap();
                let _ = out_rx.recv_blocking().unwrap();
            }
        } else {
            let warm_cmd = format!("__run_loop({warmup})");
            in_tx.send_blocking(warm_cmd.into_bytes()).unwrap();
            let _ = out_rx.recv_blocking().unwrap();
        }
    }

    // 3. Timed steady runs (dividing by `iters` to report exact ms per call).
    let mut samples_ms = Vec::with_capacity(runs);
    let mut last_reply = String::new();
    let call_cmd = format!("__run_loop({iters})");
    for _ in 0..runs {
        let t0 = Instant::now();
        if case.is_async {
            for _ in 0..iters {
                in_tx.send_blocking(b"__run_once()".to_vec()).unwrap();
                let _ = out_rx.recv_blocking().unwrap();
            }
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
            in_tx.send_blocking(b"globalThis.__p_out".to_vec()).unwrap();
            last_reply = decode_bench_reply(&out_rx.recv_blocking().unwrap()).unwrap();
            assert_eq!(last_reply, case.expected, "steady async oracle mismatch");
            samples_ms.push(elapsed_ms);
        } else {
            in_tx.send_blocking(call_cmd.as_bytes().to_vec()).unwrap();
            let reply = decode_bench_reply(&out_rx.recv_blocking().unwrap())
                .unwrap_or_else(|e| panic!("steady `{}` failed: {e}", case.name));
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
            assert_eq!(
                reply, case.expected,
                "steady oracle mismatch for `{}`",
                case.name
            );
            last_reply = reply;
            samples_ms.push(elapsed_ms);
        }
    }
    drop(in_tx);
    let outcome = handle.join();
    assert_eq!(outcome.result, Ok(vec![Val::I32(0)]));
    WarmRunResult {
        samples_ms,
        result: last_reply,
        stats: outcome.stats,
    }
}

struct WasmRunResult {
    compile_ms: f64,
    wasm_bytes: usize,
    x64_bytes: usize,
    samples_ms: Vec<f64>,
    fuel_per_call: u64,
    result: i64,
}

fn run_sho_wasm(
    case: &WasmCase,
    runs: usize,
    warmup: usize,
    iters_override: Option<usize>,
) -> WasmRunResult {
    let bytes = (case.build)();
    let t_compile = Instant::now();
    let cfg = shoken::CompileConfig {
        epoch_preemption: true,
        ..shoken::CompileConfig::default()
    };
    let module = Engine::with_config(cfg)
        .compile_optimized(&bytes)
        .expect("compile raw wasm");
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;
    let x64_bytes = module.code_len();

    let mut inst =
        Instance::instantiate(module, &Imports::new(), InstanceConfig::default()).unwrap();
    for _ in 0..warmup {
        let out = inst.call("run", &[]).unwrap();
        assert_eq!(out, vec![Val::I64(case.expected)]);
    }

    let iters = iters_override.unwrap_or(case.steady_iters).max(1);
    let mut samples_ms = Vec::with_capacity(runs);
    let fuel_before = inst.fuel_consumed();
    let mut last_res = 0i64;
    for _ in 0..runs {
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = inst.call("run", &[]).unwrap();
            last_res = out[0].as_i64().unwrap();
        }
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
        assert_eq!(
            last_res, case.expected,
            "wasm oracle mismatch for {}",
            case.name
        );
        samples_ms.push(elapsed_ms);
    }
    let fuel_after = inst.fuel_consumed();
    let total_calls = (runs * iters) as u64;
    WasmRunResult {
        compile_ms,
        wasm_bytes: bytes.len(),
        x64_bytes,
        samples_ms,
        fuel_per_call: fuel_after.saturating_sub(fuel_before) / total_calls.max(1),
        result: last_res,
    }
}

// Note: `run_sho_wasm` compiles with `epoch_preemption: true`, so non-leaf
// Cranelift functions skip per-check fuel accounting (`fuel_per_call` reflects
// leaf/host-charged fuel only).

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn print_list_json() {
    print!("{{\"js_cases\":[");
    for (i, c) in all_js_cases().iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!(
            "{{\"name\":{},\"category\":{},\"script\":{},\"setup\":{},\"run_expr\":{},\"steady_iters\":{},\"expected\":{},\"is_async\":{}}}",
            json_escape(c.name),
            json_escape(c.category),
            json_escape(c.script),
            json_escape(c.setup),
            json_escape(c.run_expr),
            c.steady_iters,
            json_escape(c.expected),
            c.is_async
        );
    }
    print!("],\"wasm_cases\":[");
    for (i, w) in WASM_CASES.iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!(
            "{{\"name\":{},\"paired_js\":{},\"steady_iters\":{},\"expected\":{}}}",
            json_escape(w.name),
            json_escape(w.paired_js),
            w.steady_iters,
            w.expected
        );
    }
    println!("]}}");
}

fn emit_wasm_dir(dir: &Path) {
    fs::create_dir_all(dir).expect("create emit-wasm dir");
    for w in WASM_CASES {
        let bytes = (w.build)();
        let out_path = dir.join(format!("{}.wasm", w.name));
        fs::write(&out_path, &bytes).expect("write wasm binary");
    }
}

fn dump_disasm_dir(dir: &Path) {
    fs::create_dir_all(dir).expect("create dump-disasm dir");
    let engine = Engine::new();
    for w in WASM_CASES {
        let bytes = (w.build)();
        let module = engine
            .compile_optimized(&bytes)
            .expect("compile wasm for disasm");
        for fidx in 0..module.func_count() {
            if let Some(code) = module.func_machine_code(fidx) {
                let p = dir.join(format!("{}_fn{fidx}.bin", w.name));
                fs::write(&p, code).expect("write x64 blob");
            }
        }
    }
}

fn print_samples_json(samples: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in samples.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{v:.6}"));
    }
    s.push(']');
    s
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut mode = String::from("table");
    let mut filter_cases: Vec<String> = Vec::new();
    let mut runs: usize = 5;
    let mut warmup: usize = 3;
    let mut iters_override: Option<usize> = None;
    let mut wasm_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut background_osr = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--list-json" => {
                print_list_json();
                return;
            }
            "--emit-wasm" => {
                i += 1;
                emit_wasm_dir(Path::new(&args[i]));
                return;
            }
            "--dump-disasm" => {
                i += 1;
                dump_disasm_dir(Path::new(&args[i]));
                return;
            }
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--case" => {
                i += 1;
                filter_cases.push(args[i].clone());
            }
            "--runs" => {
                i += 1;
                runs = args[i].parse().expect("valid --runs");
            }
            "--warmup" => {
                i += 1;
                warmup = args[i].parse().expect("valid --warmup");
            }
            "--iters" => {
                i += 1;
                iters_override = Some(args[i].parse().expect("valid --iters"));
            }
            "--wasm-path" => {
                i += 1;
                wasm_path = Some(PathBuf::from(&args[i]));
            }
            "--json" => {
                json_out = true;
            }
            "--no-osr" => {
                background_osr = false;
            }
            other => {
                panic!("unknown argument: {other}");
            }
        }
        i += 1;
    }

    if mode == "wasm" {
        for w in WASM_CASES {
            if !filter_cases.is_empty() && !filter_cases.iter().any(|c| c == w.name) {
                continue;
            }
            let r = run_sho_wasm(w, runs, warmup, iters_override);
            let med = median(r.samples_ms.clone());
            let min = r.samples_ms.iter().copied().fold(f64::INFINITY, f64::min);
            if json_out {
                println!(
                    "{{\"mode\":\"wasm\",\"name\":{},\"paired_js\":{},\"compile_ms\":{:.4},\"wasm_bytes\":{},\"x64_bytes\":{},\"median_ms\":{:.6},\"min_ms\":{:.6},\"fuel_per_call\":{},\"result\":{},\"samples_ms\":{}}}",
                    json_escape(w.name),
                    json_escape(w.paired_js),
                    r.compile_ms,
                    r.wasm_bytes,
                    r.x64_bytes,
                    med,
                    min,
                    r.fuel_per_call,
                    r.result,
                    print_samples_json(&r.samples_ms)
                );
            } else {
                println!(
                    "{:<26} compile={:>6.3} ms  median={:>8.4} ms  x64={:>5} B  fuel={:>10}  res={}",
                    w.name, r.compile_ms, med, r.x64_bytes, r.fuel_per_call, r.result
                );
            }
        }
        return;
    }

    let (js_mod, js_wasm_bytes, js_jit_dur) = build_or_load_js_module(wasm_path.as_deref());
    let kernel = Kernel::new(1);

    if mode == "warm" || mode == "steady" {
        for case in all_js_cases() {
            if !filter_cases.is_empty() && !filter_cases.iter().any(|c| c == case.name) {
                continue;
            }
            let r = if mode == "warm" {
                run_sho_warm(&kernel, &js_mod, case, runs, background_osr)
            } else {
                run_sho_steady(
                    &kernel,
                    &js_mod,
                    case,
                    runs,
                    warmup,
                    iters_override,
                    background_osr,
                )
            };
            let med = median(r.samples_ms.clone());
            let min = r.samples_ms.iter().copied().fold(f64::INFINITY, f64::min);
            if json_out {
                println!(
                    "{{\"mode\":{},\"name\":{},\"category\":{},\"median_ms\":{:.6},\"min_ms\":{:.6},\"result\":{},\"samples_ms\":{},\"shomado_js_wasm_bytes\":{},\"shomado_js_x64_bytes\":{},\"fuel_consumed\":{},\"dynamic_compiles\":{},\"dynamic_wasm_bytes\":{},\"dynamic_x64_bytes\":{},\"dynamic_compile_ns\":{},\"dynamic_instantiate_ns\":{},\"dynamic_unload_ns\":{},\"dynamic_bg_compiles\":{},\"osr_entries\":{}}}",
                    json_escape(&mode),
                    json_escape(case.name),
                    json_escape(case.category),
                    med,
                    min,
                    json_escape(&r.result),
                    print_samples_json(&r.samples_ms),
                    js_wasm_bytes,
                    js_mod.code_len(),
                    r.stats.fuel_consumed,
                    r.stats.dynamic_compiles,
                    r.stats.dynamic_wasm_bytes,
                    r.stats.dynamic_x64_bytes,
                    r.stats.dynamic_compile_ns,
                    r.stats.dynamic_instantiate_ns,
                    r.stats.dynamic_unload_ns,
                    r.stats.dynamic_bg_compiles,
                    r.stats.osr_entries
                );
            } else {
                println!(
                    "{:<26} {:<6} median={:>8.3} ms  min={:>8.3} ms  x64_dyn={:>6} B  bg={:>2} osr={:>2}  fuel={:>10}  res={}",
                    case.name,
                    mode,
                    med,
                    min,
                    r.stats.dynamic_x64_bytes,
                    r.stats.dynamic_bg_compiles,
                    r.stats.osr_entries,
                    r.stats.fuel_consumed,
                    r.result
                );
            }
        }
        return;
    }

    // Default human-readable summary table (warm + steady + Layer-A raw WASM).
    println!(
        "shojs JS-to-WASM benchmark (shomado_js.wasm: {} KiB -> x86-64: {} KiB in {:.1} ms)",
        js_wasm_bytes / 1024,
        js_mod.code_len() / 1024,
        js_jit_dur.as_secs_f64() * 1000.0
    );
    println!(
        "{:<26} {:<12} {:>11} {:>11} {:>10}  result",
        "benchmark", "category", "warm med", "steady med", "dyn x64 B"
    );
    println!("{}", "-".repeat(86));
    for case in all_js_cases() {
        if !filter_cases.is_empty() && !filter_cases.iter().any(|c| c == case.name) {
            continue;
        }
        let warm = run_sho_warm(&kernel, &js_mod, case, runs.min(3), background_osr);
        let steady = run_sho_steady(
            &kernel,
            &js_mod,
            case,
            runs.min(3),
            1,
            iters_override,
            background_osr,
        );
        let dyn_x64_per_run = warm.stats.dynamic_x64_bytes / warm.stats.dynamic_compiles.max(1);
        println!(
            "{:<26} {:<12} {:>8.3} ms {:>8.3} ms {:>10}  {}",
            case.name,
            case.category,
            median(warm.samples_ms),
            median(steady.samples_ms),
            dyn_x64_per_run,
            warm.result
        );
    }
    println!("\nLayer-A raw WebAssembly kernels (shoken x86-64-v3 JIT):");
    println!(
        "{:<26} {:<20} {:>10} {:>10} {:>8}  result",
        "kernel", "paired JS", "compile", "steady", "x64 B"
    );
    println!("{}", "-".repeat(86));
    for w in WASM_CASES {
        let r = run_sho_wasm(w, runs.min(3), 2, iters_override);
        println!(
            "{:<26} {:<20} {:>7.3} ms {:>7.4} ms {:>8}  {}",
            w.name,
            w.paired_js,
            r.compile_ms,
            median(r.samples_ms),
            r.x64_bytes,
            r.result
        );
    }
}
