(function registerWorkerVmTestBuiltins(b, internal) {
  'use strict';
  const { EventEmitter, boot } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // Structured-clone wire codec for node:worker_threads (preserves undefined,
  // BigInt, NaN/Infinity/-0, Date, RegExp, Error, Map, Set, Buffer,
  // TypedArrays, ArrayBuffer, DataView, and shared/cyclic object graphs).
  // -------------------------------------------------------------------------
  const SC_MAGIC = '__SHO_SC1__:';
  const TYPED_ARRAY_CTORS = Object.assign(Object.create(null), {
    Uint8Array: g.Uint8Array,
    Int8Array: g.Int8Array,
    Uint8ClampedArray: g.Uint8ClampedArray,
    Uint16Array: g.Uint16Array,
    Int16Array: g.Int16Array,
    Uint32Array: g.Uint32Array,
    Int32Array: g.Int32Array,
    Float32Array: g.Float32Array,
    Float64Array: g.Float64Array,
    BigInt64Array: g.BigInt64Array,
    BigUint64Array: g.BigUint64Array,
  });

  function serializeStructured(root) {
    const seen = new Map();
    const nodes = [];
    const encode = (val) => {
      if (val === undefined) return { $t: 'u' };
      if (val === null || typeof val === 'boolean' || typeof val === 'string') return val;
      if (typeof val === 'number') {
        if (Number.isNaN(val)) return { $t: 'n', v: 'NaN' };
        if (val === Infinity) return { $t: 'n', v: 'Inf' };
        if (val === -Infinity) return { $t: 'n', v: '-Inf' };
        if (Object.is(val, -0)) return { $t: 'n', v: '-0' };
        return val;
      }
      if (typeof val === 'bigint') return { $t: 'bi', v: val.toString() };
      if (typeof val === 'function' || typeof val === 'symbol') {
        throw new TypeError(`Cannot clone ${typeof val} across worker_threads`);
      }
      if (seen.has(val)) return { $t: 'ref', id: seen.get(val) };
      const id = nodes.length;
      seen.set(val, id);
      nodes.push(null);
      let node;
      if (val instanceof Date) {
        const t = val.getTime();
        node = { $t: 'date', v: Number.isNaN(t) ? null : t };
      } else if (val instanceof RegExp) {
        node = { $t: 're', s: val.source, f: val.flags };
      } else if (val instanceof Error) {
        node = { $t: 'err', name: val.name, message: val.message, stack: val.stack };
      } else if (Buffer.isBuffer(val)) {
        node = { $t: 'buf', b64: val.toString('base64') };
      } else if (val instanceof ArrayBuffer) {
        node = { $t: 'ab', b64: Buffer.from(new Uint8Array(val)).toString('base64') };
      } else if (val instanceof DataView) {
        const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
        node = { $t: 'dv', b64: Buffer.from(bytes).toString('base64') };
      } else if (ArrayBuffer.isView(val)) {
        const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
        const ctorName = val.constructor && val.constructor.name ? val.constructor.name : 'Uint8Array';
        node = { $t: 'ta', c: ctorName, b64: Buffer.from(bytes).toString('base64') };
      } else if (val instanceof Map) {
        const entries = [];
        for (const [k, v] of val.entries()) entries.push([encode(k), encode(v)]);
        node = { $t: 'map', e: entries };
      } else if (val instanceof Set) {
        const items = [];
        for (const v of val.values()) items.push(encode(v));
        node = { $t: 'set', v: items };
      } else if (Array.isArray(val)) {
        const items = new Array(val.length);
        for (let i = 0; i < val.length; i++) items[i] = encode(val[i]);
        node = { $t: 'arr', v: items };
      } else {
        const entries = [];
        for (const k of Object.keys(val)) entries.push([k, encode(val[k])]);
        node = { $t: 'obj', e: entries };
      }
      nodes[id] = node;
      return { $t: 'ref', id };
    };
    const rootRef = encode(root);
    return SC_MAGIC + JSON.stringify({ r: rootRef, n: nodes });
  }

  function deserializeStructured(payload) {
    if (typeof payload !== 'string' || !payload.startsWith(SC_MAGIC)) {
      try { return JSON.parse(payload); } catch (_) { return payload; }
    }
    const parsed = JSON.parse(payload.slice(SC_MAGIC.length));
    const nodes = parsed.n || [];
    const cache = new Array(nodes.length);
    const hasCache = new Array(nodes.length).fill(false);

    const decode = (v) => {
      if (v === null || typeof v !== 'object') return v;
      switch (v.$t) {
        case 'u': return undefined;
        case 'n':
          if (v.v === 'NaN') return NaN;
          if (v.v === 'Inf') return Infinity;
          if (v.v === '-Inf') return -Infinity;
          if (v.v === '-0') return -0;
          return Number(v.v);
        case 'bi': return BigInt(v.v);
        case 'ref': return decodeNode(v.id);
        default: return v;
      }
    };

    const decodeNode = (id) => {
      if (hasCache[id]) return cache[id];
      const n = nodes[id];
      if (!n) return undefined;
      hasCache[id] = true;
      switch (n.$t) {
        case 'date': {
          const d = n.v === null ? new Date(NaN) : new Date(n.v);
          cache[id] = d;
          return d;
        }
        case 're': { const r = new RegExp(n.s, n.f); cache[id] = r; return r; }
        case 'err': {
          const e = new Error(n.message);
          if (n.name) e.name = n.name;
          if (n.stack) e.stack = n.stack;
          cache[id] = e;
          return e;
        }
        case 'buf': { const buf = Buffer.from(n.b64, 'base64'); cache[id] = buf; return buf; }
        case 'ab': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          cache[id] = ab;
          return ab;
        }
        case 'dv': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          const dv = new DataView(ab);
          cache[id] = dv;
          return dv;
        }
        case 'ta': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          const Ctor = TYPED_ARRAY_CTORS[n.c] || g.Uint8Array;
          const ta = new Ctor(ab);
          cache[id] = ta;
          return ta;
        }
        case 'map': {
          const m = new Map();
          cache[id] = m;
          for (const [k, v] of n.e) m.set(decode(k), decode(v));
          return m;
        }
        case 'set': {
          const s = new Set();
          cache[id] = s;
          for (const item of n.v) s.add(decode(item));
          return s;
        }
        case 'arr': {
          const a = new Array(n.v.length);
          cache[id] = a;
          for (let i = 0; i < n.v.length; i++) a[i] = decode(n.v[i]);
          return a;
        }
        case 'obj': {
          const o = {};
          cache[id] = o;
          for (const [k, v] of n.e) {
            if (k === '__proto__') {
              Object.defineProperty(o, k, {
                value: decode(v),
                writable: true,
                enumerable: true,
                configurable: true,
              });
            } else {
              o[k] = decode(v);
            }
          }
          return o;
        }
        default:
          cache[id] = n;
          return n;
      }
    };
    return decode(parsed.r);
  }

  // -------------------------------------------------------------------------
  // node:worker_threads (SMP domains over HostServiceBroker + IPC)
  // -------------------------------------------------------------------------
  const workersById = new Map();
  const isMainThread = boot.isMainThread;
  const threadId = boot.workerId;
  let workerData = undefined;
  if (boot.workerDataJson !== null && boot.workerDataJson !== undefined) {
    try { workerData = deserializeStructured(boot.workerDataJson); } catch (_) { workerData = boot.workerDataJson; }
  }

  let parentPort = null;
  if (!isMainThread) {
    parentPort = new EventEmitter();
    parentPort.postMessage = (val) => {
      b.workerParentPost(serializeStructured(val));
    };
    parentPort.close = () => {
      b.workerSetRef(true, 0);
      parentPort.emit('close');
    };
    parentPort.ref = () => { b.workerSetRef(true, 1); };
    parentPort.unref = () => { b.workerSetRef(true, 0); };
    const origOn = parentPort.on.bind(parentPort);
    parentPort.on = (type, fn) => {
      if (type === 'message') b.workerSetRef(true, 1);
      return origOn(type, fn);
    };
    parentPort.start = () => { b.workerSetRef(true, 1); };
  }

  b.workerSetHandler((tag, wid, payload) => {
    if (tag === 0 && parentPort) {
      let msg;
      try { msg = deserializeStructured(payload); } catch (_) { msg = payload; }
      parentPort.emit('message', msg);
      return;
    }
    const w = workersById.get(wid);
    if (!w) return;
    if (tag === 1) {
      let msg;
      try { msg = deserializeStructured(payload); } catch (_) { msg = payload; }
      w.emit('message', msg);
    } else if (tag === 2) {
      workersById.delete(wid);
      if (w._refed) { w._refed = false; b.workerSetRef(false, -1); }
      w.emit('exit', payload);
    } else if (tag === 3) {
      w.emit('error', new Error(String(payload)));
    }
  });

  class Worker extends EventEmitter {
    constructor(filename, opts = {}) {
      super();
      this._refed = true;
      const isEval = Boolean(opts.eval);
      const codeOrPath = isEval || typeof filename === 'string'
        ? String(filename)
        : (filename instanceof g.URL ? internal.loadBuiltin('url').fileURLToPath(filename) : String(filename));
      const wdWire = opts.workerData === undefined ? 'null' : serializeStructured(opts.workerData);
      this.threadId = b.workerSpawn(isEval, codeOrPath, wdWire);
      workersById.set(this.threadId, this);
      g.process.nextTick(() => this.emit('online'));
    }
    postMessage(val) {
      b.workerPost(this.threadId, serializeStructured(val));
    }
    async terminate() {
      b.workerTerminate(this.threadId);
      if (this._refed) { this._refed = false; b.workerSetRef(false, -1); }
      workersById.delete(this.threadId);
      return 0;
    }
    ref() { if (!this._refed) { this._refed = true; b.workerSetRef(false, 1); } }
    unref() { if (this._refed) { this._refed = false; b.workerSetRef(false, -1); } }
  }

  class MessagePort extends EventEmitter {
    constructor() { super(); this._peer = null; }
    postMessage(val) {
      if (!this._peer) return;
      const cloned = g.structuredClone(val);
      g.process.nextTick(() => this._peer.emit('message', cloned));
    }
    close() { this._peer = null; this.emit('close'); }
    start() {}
    ref() {}
    unref() {}
  }
  class MessageChannel {
    constructor() {
      this.port1 = new MessagePort();
      this.port2 = new MessagePort();
      this.port1._peer = this.port2;
      this.port2._peer = this.port1;
    }
  }

  internal.registerBuiltin('worker_threads', () => ({
    isMainThread, threadId, workerData, parentPort, Worker, MessageChannel, MessagePort,
  }));

  // -------------------------------------------------------------------------
  // node:vm (true per-context isolated global + lexical scope via bindings)
  // -------------------------------------------------------------------------
  const vmContextSet = new WeakSet();
  function createContext(sandbox = {}) {
    if (sandbox === null || typeof sandbox !== 'object') {
      throw new TypeError('sandbox must be an object');
    }
    vmContextSet.add(sandbox);
    return sandbox;
  }
  function isContext(obj) {
    return Boolean(obj && typeof obj === 'object' && vmContextSet.has(obj));
  }
  function runInContext(code, ctx, opts) {
    if (!isContext(ctx)) throw new TypeError('contextifiedObject must be a vm.Context');
    const filename = typeof opts === 'string' ? opts : (opts && opts.filename) || 'evalmachine.<anonymous>';
    return b.vmRunInContext(String(code), ctx, filename);
  }
  function runInNewContext(code, sandbox = {}, opts) {
    const ctx = isContext(sandbox) ? sandbox : createContext(sandbox);
    return runInContext(code, ctx, opts);
  }
  function runInThisContext(code, opts) {
    const filename = typeof opts === 'string' ? opts : (opts && opts.filename) || 'evalmachine.<anonymous>';
    return b.vmRunInThisContext(String(code), filename);
  }
  class Script {
    constructor(code, opts) {
      this._code = String(code);
      this._opts = opts;
    }
    runInContext(ctx, opts) { return runInContext(this._code, ctx, opts || this._opts); }
    runInNewContext(sandbox, opts) { return runInNewContext(this._code, sandbox, opts || this._opts); }
    runInThisContext(opts) { return runInThisContext(this._code, opts || this._opts); }
  }
  internal.registerBuiltin('vm', () => ({
    createContext, isContext, runInContext, runInNewContext, runInThisContext, Script,
  }));

  // -------------------------------------------------------------------------
  // node:test (async test runner with subtests, suites, hooks)
  // -------------------------------------------------------------------------
  const rootTests = [];
  let runnerScheduled = false;
  let currentSuite = null;

  function makeSuite(name) {
    return { name, tests: [], before: [], after: [], beforeEach: [], afterEach: [] };
  }

  async function runSingleTest(entry, indent) {
    let passed = 0, failed = 0, skipped = 0;
    const pad = '  '.repeat(indent);
    if (entry.skip) {
      g.console.log(`${pad}ok - ${entry.name} # SKIP`);
      return { passed: 0, failed: 0, skipped: 1 };
    }
    const subtests = [];
    const ctx = {
      name: entry.name,
      diagnostic(msg) { g.console.log(`${pad}# ${msg}`); },
      skip() { entry._runtimeSkip = true; },
      test(subName, subOpts, subFn) {
        if (typeof subOpts === 'function') { subFn = subOpts; subOpts = {}; }
        const sub = { name: subName, fn: subFn, skip: Boolean(subOpts && subOpts.skip) };
        const p = runSingleTest(sub, indent + 1);
        subtests.push(p);
        return p;
      },
    };
    try {
      await entry.fn(ctx);
      for (const p of subtests) {
        const r = await p;
        passed += r.passed; failed += r.failed; skipped += r.skipped;
      }
      if (entry._runtimeSkip) {
        g.console.log(`${pad}ok - ${entry.name} # SKIP`);
        skipped++;
      } else {
        g.console.log(`${pad}ok - ${entry.name}`);
        passed++;
      }
    } catch (err) {
      g.console.log(`${pad}not ok - ${entry.name}`);
      g.console.error(`${pad}  ${err && err.stack ? err.stack : String(err)}`);
      failed++;
    }
    return { passed, failed, skipped };
  }

  async function runSuite(suite, indent) {
    let passed = 0, failed = 0, skipped = 0;
    for (const h of suite.before) await h();
    for (const item of suite.tests) {
      if (item.isSuite) {
        const r = await runSuite(item, indent + 1);
        passed += r.passed; failed += r.failed; skipped += r.skipped;
      } else {
        for (const h of suite.beforeEach) await h();
        const r = await runSingleTest(item, indent);
        passed += r.passed; failed += r.failed; skipped += r.skipped;
        for (const h of suite.afterEach) await h();
      }
    }
    for (const h of suite.after) await h();
    return { passed, failed, skipped };
  }

  function scheduleRunner() {
    if (runnerScheduled) return;
    runnerScheduled = true;
    g.setImmediate(async () => {
      let totalPass = 0, totalFail = 0, totalSkip = 0;
      for (const item of rootTests) {
        const r = item.isSuite ? await runSuite(item, 0) : await runSingleTest(item, 0);
        totalPass += r.passed; totalFail += r.failed; totalSkip += r.skipped;
      }
      g.console.log(`# tests ${totalPass + totalFail + totalSkip}`);
      g.console.log(`# pass ${totalPass}`);
      g.console.log(`# fail ${totalFail}`);
      if (totalFail > 0) g.process.exitCode = 1;
    });
  }

  function testFn(name, opts, fn) {
    if (typeof opts === 'function') { fn = opts; opts = {}; }
    const entry = { name: String(name), fn, skip: Boolean(opts && opts.skip), isSuite: false };
    if (currentSuite) currentSuite.tests.push(entry);
    else { rootTests.push(entry); scheduleRunner(); }
    return Promise.resolve();
  }
  testFn.skip = (name, fn) => testFn(name, { skip: true }, fn);

  function describeFn(name, opts, fn) {
    if (typeof opts === 'function') { fn = opts; opts = {}; }
    const suite = makeSuite(String(name));
    suite.isSuite = true;
    const prev = currentSuite;
    currentSuite = suite;
    try { if (typeof fn === 'function') fn(); } finally { currentSuite = prev; }
    if (prev) prev.tests.push(suite);
    else { rootTests.push(suite); scheduleRunner(); }
  }
  const addHook = (kind) => (fn) => { if (currentSuite) currentSuite[kind].push(fn); };
  testFn.test = testFn;
  testFn.describe = describeFn;
  testFn.suite = describeFn;
  testFn.it = testFn;
  testFn.before = addHook('before');
  testFn.after = addHook('after');
  testFn.beforeEach = addHook('beforeEach');
  testFn.afterEach = addHook('afterEach');
  internal.registerBuiltin('test', () => testFn);
});
