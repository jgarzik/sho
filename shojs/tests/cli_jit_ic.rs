//! JS-to-WASM JIT tier-up, inline cache, and register-ABI invariant CLI tests.

mod common;

use std::fs;

use common::{TempDir, run_shojs};

#[test]
fn jit_tiering_and_runtime_checkpoint_invariants() {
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
fn inline_numeric_and_prop_ic_invalidation() {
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
fn dynamic_cranelift_tier_up_and_5param_call_abi() {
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
fn jit_tier2_and_ic_invalidation_invariants() {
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
fn inline_monomorphic_prop_ic_invariants() {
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
fn inline_array_and_math_fast_path_invariants() {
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
fn register_locals_and_fast_val_invariants() {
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
fn inline_call_indirect_and_env_invariants() {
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
fn polymorphic_proto_and_getter_ic_invariants() {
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
fn unboxed_numeric_locals_and_f64_lowering_invariants() {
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
fn inline_array_push_string_and_iter_invariants() {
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
fn fast_reg_abi_direct_calls_and_lazy_frame_invariants() {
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
fn fast_path_ic_and_reg_abi_invariants() {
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
fn cross_script_getter_typed_array_and_namespace_ics() {
    let dir = TempDir::new("shojs_ic_5b");

    // Module A: exported class with getters (plain + closure-capturing + self-deleting)
    // and live mutable ESM exports.
    let mod_a = dir.path().join("mod_a.mjs");
    fs::write(
        &mod_a,
        r#"
export let count = 10;
export function inc(delta) {
  count += delta;
  return count;
}
export function tag() { return "A"; }

export function makeBoxClass(factor) {
  return class Box {
    constructor(x) { this._x = x; }
    get val() { return this._x + 1; }
    get scaled() { return this._x * factor; }
  };
}

export class Volatile {
  constructor(v) { this._v = v; }
  get boom() {
    if (this._v === 500) {
      delete Volatile.prototype.boom;
      // Allocate to exercise GC while getter is on the stack.
      const trash = [];
      for (let i = 0; i < 64; i++) trash.push({ i });
      return trash.length + 1000;
    }
    return this._v;
  }
}
"#,
    )
    .unwrap();

    // Module B: IDENTICAL export names (`count`, `inc`, `tag`) so namespace shape
    // matches `mod_a.mjs` exactly — proves receiver-pinned namespace IC never aliases!
    let mod_b = dir.path().join("mod_b.mjs");
    fs::write(
        &mod_b,
        r#"
export let count = 1000;
export function inc(delta) {
  count += delta * 2;
  return count;
}
export function tag() { return "B"; }
"#,
    )
    .unwrap();

    let main = dir.path().join("main.mjs");
    fs::write(
        &main,
        r#"
import assert from "node:assert";
import * as nsA from "./mod_a.mjs";
import * as nsB from "./mod_b.mjs";
import { makeBoxClass, Volatile } from "./mod_a.mjs";

// 1. Cross-script prototype getters (no-env and closure-capturing).
const Box = makeBoxClass(3);
const box = new Box(7);
let sumVal = 0;
let sumScaled = 0;
for (let i = 0; i < 4000; i++) {
  sumVal += box.val;
  sumScaled += box.scaled;
}
assert.strictEqual(sumVal, 4000 * 8);
assert.strictEqual(sumScaled, 4000 * 21);

// Self-deleting cross-script getter + GC safety.
let vSum = 0;
for (let i = 0; i < 600; i++) {
  const v = new Volatile(i);
  const r = v.boom;
  vSum += r === undefined ? 0 : r;
}
// 0..499 sum = 124750, i=500 returns 1064, 501..599 returns undefined (deleted).
assert.strictEqual(vSum, 124750 + 1064);

// 2. TypedArray prototype method ICs + prototype mutation invalidation.
const u8 = new Uint8Array([1, 2, 3, 4, 5, 6]);
const i32 = new Int32Array([10, 20, 30, 40]);
let taSum = 0;
for (let i = 0; i < 2000; i++) {
  const s1 = u8.subarray(1, 4);
  const s2 = i32.subarray(1, 3);
  taSum += s1[0] + s1.length + s2[0] + s2.length;
}
assert.strictEqual(taSum, 2000 * (2 + 3 + 20 + 2));

const origSubarray = Object.getPrototypeOf(Uint8Array.prototype).subarray;
Object.getPrototypeOf(Uint8Array.prototype).subarray = function() { return [99]; };
assert.strictEqual(u8.subarray(0, 1)[0], 99);
Object.getPrototypeOf(Uint8Array.prototype).subarray = origSubarray;
assert.strictEqual(u8.subarray(2, 4)[0], 3);

// 3. ESM namespace live-binding IC + polymorphic identical-shape namespaces
//    + null-prototype ordinary object at the same callsite.
function probeNs(obj, d) {
  const before = obj.count;
  const after = obj.inc(d);
  return obj.tag() + ":" + before + "->" + after;
}
const nullObj = Object.create(null);
nullObj.count = 5;
nullObj.inc = (d) => { nullObj.count += d * 10; return nullObj.count; };
nullObj.tag = () => "N";

let lastA = "";
let lastB = "";
let lastN = "";
for (let i = 0; i < 2000; i++) {
  lastA = probeNs(nsA, 1);
  lastB = probeNs(nsB, 1);
  lastN = probeNs(nullObj, 1);
}
assert.strictEqual(lastA, "A:2009->2010");
assert.strictEqual(lastB, "B:4998->5000");
assert.strictEqual(lastN, "N:19995->20005");
assert.strictEqual(nsA.count, 2010);
assert.strictEqual(nsB.count, 5000);

console.log("IC_5B_OK");
"#,
    )
    .unwrap();

    let out = run_shojs(&[main.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "cross_script_getter_typed_array_and_namespace_ics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "IC_5B_OK\n");
}

#[test]
fn constructor_fast_path_new_target_and_inline_set_transition_ics() {
    let dir = TempDir::new("shojs_ic_6a1");
    let script = dir.path().join("ctor_ic.js");
    fs::write(
        &script,
        r#"
const assert = require("node:assert");

// 1. new.target preservation when constructors call helpers without disabling fast_call.
function plainHelper(x) { return x * 2 + 1; }
function readsNewTarget() { return new.target; }
function arrowNewTarget() { const f = () => new.target; return f(); }
function evalNewTarget() { return eval("new.target"); }

class Outer {
  constructor(x) {
    this.h = plainHelper(x);
    this.nt1 = readsNewTarget();
    this.nt2 = arrowNewTarget();
    this.nt3 = evalNewTarget();
    this.selfNt = new.target;
  }
}
class Sub extends Outer {
  constructor(x) { super(x); }
}

for (let i = 0; i < 2000; i++) {
  const o = new Outer(i);
  assert.strictEqual(o.h, i * 2 + 1);
  assert.strictEqual(o.nt1, undefined);
  assert.strictEqual(o.nt2, undefined);
  assert.strictEqual(o.nt3, undefined);
  assert.strictEqual(o.selfNt, Outer);
}
const s = new Sub(5);
assert.strictEqual(s.h, 11);
assert.strictEqual(s.nt1, undefined);
assert.strictEqual(s.nt2, undefined);
assert.strictEqual(s.nt3, undefined);
assert.strictEqual(s.selfNt, Sub);

// Direct `new Iterator()` inside a constructor must still throw TypeError.
class CallsIterator {
  constructor() {
    let threw = false;
    try { new Iterator(); } catch (e) { threw = e instanceof TypeError; }
    this.threw = threw;
  }
}
assert.strictEqual(new CallsIterator().threw, true);

// 2. Inline shape-transition SET IC + prototype setter invalidation + tenured GC barrier.
class Point4 {
  constructor(a, b, c, d) {
    this.a = a;
    this.b = b;
    this.c = c;
    this.d = d;
  }
}
let pSum = 0;
for (let i = 0; i < 3000; i++) {
  const p = new Point4(i, i + 1, i + 2, i + 3);
  pSum += p.a + p.b + p.c + p.d;
}
assert.strictEqual(pSum, 3000 * 6 + 4 * (2999 * 3000 / 2));

let setterHits = 0;
Object.defineProperty(Point4.prototype, "b", {
  set(v) { setterHits += v; },
  configurable: true,
});
const p2 = new Point4(1, 42, 3, 4);
assert.strictEqual(setterHits, 42);
assert.strictEqual(Object.prototype.hasOwnProperty.call(p2, "b"), false);
assert.strictEqual(p2.a, 1);
assert.strictEqual(p2.c, 3);
assert.strictEqual(p2.d, 4);
delete Point4.prototype.b;

// 3. Fast TypedArray creation, subarray, slice, and copyWithin.
let taCheck = 0;
for (let i = 0; i < 1000; i++) {
  const a = new Uint8Array(8);
  for (let j = 0; j < 8; j++) a[j] = (i + j) & 255;
  const sub = a.subarray(2, 6);
  const sl = a.slice(1, 5);
  sl.copyWithin(0, 2, 4);
  taCheck += sub[0] + sl[0];
}
assert.strictEqual(taCheck > 0, true);

// Edge cases: negative bounds and non-int bounds.
const base = new Int32Array([10, 20, 30, 40, 50]);
assert.deepStrictEqual(Array.from(base.subarray(-3, -1)), [30, 40]);
assert.deepStrictEqual(Array.from(base.slice(-2)), [40, 50]);
assert.deepStrictEqual(Array.from(base.subarray("1", "4")), [20, 30, 40]);

console.log("CTOR_IC_6A1_OK");
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "constructor_fast_path_new_target_and_inline_set_transition_ics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "CTOR_IC_6A1_OK\n");
}

#[test]
fn inline_class_fields_shape_and_define_semantics() {
    let dir = TempDir::new("shojs_ic_6a2");
    let script = dir.path().join("class_fields.js");
    fs::write(
        &script,
        r#"
const assert = require("node:assert");

// 1. 4-field pure-constant base class (inline WASM fast path + fast_reg ctor).
class Fields4 {
  a = 1;
  b = -2;
  c = true;
  d = null;
}
let sum4 = 0;
for (let i = 0; i < 3000; i++) {
  const f = new Fields4();
  sum4 += f.a + f.b;
  if (i === 2999) {
    assert.strictEqual(f.c, true);
    assert.strictEqual(f.d, null);
    assert.deepStrictEqual(Object.keys(f), ["a", "b", "c", "d"]);
  }
}
assert.strictEqual(sum4, -3000);

// 2. 4-field TypeScript-style class with constructor overwriting all 4 fields.
class Slice {
  buf;
  off;
  len;
  cap;
  constructor(buf, off, len, cap) {
    this.buf = buf;
    this.off = off;
    this.len = len;
    this.cap = cap;
  }
}
for (let i = 0; i < 1000; i++) {
  const s = new Slice("x", i, i + 1, i + 2);
  assert.strictEqual(s.buf, "x");
  assert.strictEqual(s.off, i);
  assert.strictEqual(s.len, i + 1);
  assert.strictEqual(s.cap, i + 2);
}

// 3. >4-field (8-field) base class with strings & primitives (`InitFieldsShape` bulk path).
class Wide8 {
  f0 = 0;
  f1 = "hello";
  f2;
  f3 = false;
  f4 = null;
  f5 = 5;
  f6 = "world";
  f7 = -7;
}
for (let i = 0; i < 500; i++) {
  const w = new Wide8();
  assert.strictEqual(w.f0, 0);
  assert.strictEqual(w.f1, "hello");
  assert.strictEqual(w.f2, undefined);
  assert.strictEqual(w.f3, false);
  assert.strictEqual(w.f4, null);
  assert.strictEqual(w.f5, 5);
  assert.strictEqual(w.f6, "world");
  assert.strictEqual(w.f7, -7);
}
assert.deepStrictEqual(Object.keys(new Wide8()), ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7"]);

// 4. [[DefineOwnProperty]] semantics: prototype setters MUST NOT be invoked by fields.
let setterCalled = 0;
class ShadowBase {
  x = 10;
  y = 20;
}
Object.defineProperty(ShadowBase.prototype, "x", {
  set() { setterCalled++; },
  configurable: true,
});
class ShadowSub extends ShadowBase {
  z = 30;
}
Object.defineProperty(ShadowSub.prototype, "y", {
  set() { setterCalled++; },
  configurable: true,
});
const sb = new ShadowBase();
assert.strictEqual(sb.x, 10);
assert.strictEqual(sb.y, 20);
const ss = new ShadowSub();
assert.strictEqual(ss.x, 10);
assert.strictEqual(ss.y, 20);
assert.strictEqual(ss.z, 30);
const rc = Reflect.construct(ShadowBase, [], ShadowSub);
assert.strictEqual(rc.x, 10);
assert.strictEqual(rc.y, 20);
assert.strictEqual(Object.getPrototypeOf(rc), ShadowSub.prototype);
assert.strictEqual(setterCalled, 0);

// 5. Numeric index field key preserves array-index property order.
class Indexed {
  b = 2;
  0 = "zero";
  a = 1;
}
const idx = new Indexed();
assert.strictEqual(idx[0], "zero");
assert.deepStrictEqual(Object.keys(idx), ["0", "b", "a"]);

// 6. Non-pure field referencing outer scope (not constructor param) + duplicate field key.
const outerX = 99;
class OuterScope {
  a = outerX;
  constructor(outerX) {
    this.b = outerX;
  }
}
const os = new OuterScope(7);
assert.strictEqual(os.a, 99);
assert.strictEqual(os.b, 7);

class DupField {
  x = 1;
  x = 2;
}
assert.strictEqual(new DupField().x, 2);

console.log("CLASS_FIELDS_6A2_OK");
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "inline_class_fields_shape_and_define_semantics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "CLASS_FIELDS_6A2_OK\n"
    );
}

#[test]
fn numeric_unboxing_buffer_proto_surrogate_fields_pow_and_require_esm_edge_cases() {
    let dir = TempDir::new("shojs_edge_cases");

    let sync_esm = dir.path().join("sync_await_prop.mjs");
    fs::write(
        &sync_esm,
        r#"
export const o = { await: 1, async m() { return await 2; } };
"#,
    )
    .unwrap();

    let async_heritage = dir.path().join("async_heritage.mjs");
    fs::write(
        &async_heritage,
        r#"
export class Sub extends (await Promise.resolve(class Base {})) {}
"#,
    )
    .unwrap();

    let script = dir.path().join("edge_cases.cjs");
    fs::write(
        &script,
        r#"
const assert = require("node:assert");

// 1. Labeled-block conditional break must not unbox skipped `var` as 0.
function labeledVar(skip) {
  lbl: {
    if (skip) break lbl;
    var x = 42;
  }
  return x;
}
assert.strictEqual(labeledVar(true), undefined);
assert.strictEqual(labeledVar(false), 42);

// 2. Dynamic-bound loop with quadratic init & variable step must not wrap Int50.
function bigStepLoop() {
  let last = 0;
  for (let s = 1 << 24; s <= 1 << 24; s++) {
    for (let j = s * s; j < 562950000000000; j += s) {
      last = j;
      if (j > 562949953421312) break;
    }
  }
  return last;
}
assert.strictEqual(bigStepLoop(), 562949970198528);

// 3. Wide Add tree inside bitwise op must preserve IEEE-754 f64 rounding past 2^53.
function wideAddBitOr() {
  const b = 281474976710656; // 2^48
  const p2 = b + b;
  const p4 = p2 + p2;
  const p8 = p4 + p4;
  const p16 = p8 + p8;
  const p32 = p16 + p16; // 2^53
  return (p32 + 1) | 0;
}
assert.strictEqual(wideAddBitOr(), 0);

// 4. Lone-surrogate class field key preserves exact UTF-16 code unit.
class SurrogateField {
  "\uD800" = 123;
}
const sf = new SurrogateField();
assert.strictEqual(sf["\uD800"], 123);
assert.strictEqual(sf["\uFFFD"], undefined);

// 5. Prefix ++/-- on LHS of `**` is valid UpdateExpression; `-++x ** 2` is SyntaxError.
let u = 2;
assert.strictEqual(++u ** 2, 9);
assert.strictEqual(--u ** 3, 8);
assert.throws(() => new Function("let x = 2; return -++x ** 2;"), SyntaxError);

// 6. Buffer.prototype length override invalidates inline TypedArray.length fast path.
const buf = Buffer.from([1, 2, 3]);
assert.strictEqual(buf.length, 3);
const origDesc = Object.getOwnPropertyDescriptor(Buffer.prototype, "length");
Object.defineProperty(Buffer.prototype, "length", {
  get() { return 999; },
  configurable: true,
});
assert.strictEqual(buf.length, 999);
if (origDesc) {
  Object.defineProperty(Buffer.prototype, "length", origDesc);
} else {
  delete Buffer.prototype.length;
}
assert.strictEqual(buf.length, 3);

// 7. Deleting Math.imul and churning GC must never alias another function slot.
const origImul = Math.imul;
delete Math.imul;
const trash = [];
for (let i = 0; i < 4000; i++) trash.push({ i }, (a, b) => a + b);
const addFn = (a, b) => a + b;
assert.strictEqual(addFn(3, 4), 7);
Math.imul = origImul;

// 8. require(esm) uses parsed AST for top-level await detection.
const syncMod = require("./sync_await_prop.mjs");
assert.strictEqual(syncMod.o.await, 1);
let asyncCode = null;
try {
  require("./async_heritage.mjs");
} catch (e) {
  asyncCode = e.code;
}
assert.strictEqual(asyncCode, "ERR_REQUIRE_ASYNC_MODULE");

// 9. SharedArrayBuffer.prototype.slice saturates >32-bit bounds on wasm32.
const sab = new SharedArrayBuffer(8);
assert.strictEqual(sab.slice(2, 0x100000000).byteLength, 6);
assert.strictEqual(sab.slice(0x100000000, 7).byteLength, 0);

console.log("EDGE_CASES_OK");
"#,
    )
    .unwrap();

    let out = run_shojs(&[script.to_str().unwrap()], None);
    assert!(
        out.status.success(),
        "numeric_unboxing_buffer_proto_surrogate_fields_pow_and_require_esm_edge_cases failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "EDGE_CASES_OK\n");
}
