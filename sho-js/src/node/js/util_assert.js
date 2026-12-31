(function registerUtilAssertBuiltins(b, internal) {
  'use strict';
  const { EventEmitter, inspectValue, formatArgs } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // Upgrade node:events with `once`, `on`, `getEventListeners`
  // -------------------------------------------------------------------------
  EventEmitter.once = function onceEvent(emitter, name, options) {
    const signal = options && options.signal;
    return new Promise((resolve, reject) => {
      if (signal && signal.aborted) { reject(signal.reason); return; }
      const onEvent = (...args) => {
        if (emitter.removeListener) emitter.removeListener('error', onError);
        resolve(args);
      };
      const onError = (err) => {
        if (emitter.removeListener) emitter.removeListener(name, onEvent);
        reject(err);
      };
      if (typeof emitter.once === 'function') {
        emitter.once(name, onEvent);
        if (name !== 'error') emitter.once('error', onError);
      } else if (typeof emitter.addEventListener === 'function') {
        emitter.addEventListener(name, (ev) => resolve([ev]), { once: true });
      }
      if (signal) {
        signal.addEventListener('abort', () => {
          if (emitter.removeListener) {
            emitter.removeListener(name, onEvent);
            emitter.removeListener('error', onError);
          }
          reject(signal.reason);
        }, { once: true });
      }
    });
  };
  EventEmitter.on = async function* onEvent(emitter, name, options) {
    const queue = [];
    let waiter = null;
    let done = false;
    let errVal = null;
    const onItem = (...args) => {
      if (waiter) { const w = waiter; waiter = null; w.resolve({ value: args, done: false }); }
      else queue.push(args);
    };
    const onError = (err) => {
      done = true; errVal = err;
      if (waiter) { const w = waiter; waiter = null; w.reject(err); }
    };
    emitter.on(name, onItem);
    if (name !== 'error') emitter.on('error', onError);
    const signal = options && options.signal;
    if (signal) {
      signal.addEventListener('abort', () => onError(signal.reason), { once: true });
    }
    try {
      while (true) {
        if (queue.length > 0) { yield queue.shift(); continue; }
        if (errVal) throw errVal;
        if (done) return;
        const item = await new Promise((resolve, reject) => { waiter = { resolve, reject }; });
        if (item.done) return;
        yield item.value;
      }
    } finally {
      emitter.removeListener(name, onItem);
      if (name !== 'error') emitter.removeListener('error', onError);
    }
  };
  EventEmitter.getEventListeners = function getEventListeners(emitter, name) {
    if (typeof emitter.listeners === 'function') return emitter.listeners(name);
    return [];
  };
  EventEmitter.listenerCount = function listenerCount(emitter, name) {
    return typeof emitter.listenerCount === 'function' ? emitter.listenerCount(name) : 0;
  };
  EventEmitter.errorMonitor = Symbol.for('events.errorMonitor');

  // -------------------------------------------------------------------------
  // Deep equality helper shared by node:assert & node:util
  // -------------------------------------------------------------------------
  function deepEqualImpl(a, b2, strict, seen = new Map()) {
    if (strict ? Object.is(a, b2) : a == b2) return true;
    if (a === null || b2 === null || typeof a !== 'object' || typeof b2 !== 'object') {
      return strict ? Object.is(a, b2) : (Number.isNaN(a) && Number.isNaN(b2));
    }
    if (strict && Object.getPrototypeOf(a) !== Object.getPrototypeOf(b2)) return false;
    if (seen.get(a) === b2) return true;
    seen.set(a, b2);
    if (a instanceof Date && b2 instanceof Date) return Object.is(a.getTime(), b2.getTime());
    if (a instanceof RegExp && b2 instanceof RegExp) return a.source === b2.source && a.flags === b2.flags;
    if (ArrayBuffer.isView(a) && ArrayBuffer.isView(b2)) {
      if (a.byteLength !== b2.byteLength) return false;
      const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      const ub = new Uint8Array(b2.buffer, b2.byteOffset, b2.byteLength);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    if (a instanceof ArrayBuffer && b2 instanceof ArrayBuffer) {
      if (a.byteLength !== b2.byteLength) return false;
      const ua = new Uint8Array(a), ub = new Uint8Array(b2);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    if (a instanceof Set && b2 instanceof Set) {
      if (a.size !== b2.size) return false;
      for (const v of a) {
        let found = false;
        for (const v2 of b2) { if (deepEqualImpl(v, v2, strict, seen)) { found = true; break; } }
        if (!found) return false;
      }
      return true;
    }
    if (a instanceof Map && b2 instanceof Map) {
      if (a.size !== b2.size) return false;
      for (const [k, v] of a) {
        if (!b2.has(k) || !deepEqualImpl(v, b2.get(k), strict, seen)) return false;
      }
      return true;
    }
    if (Array.isArray(a) !== Array.isArray(b2)) return false;
    if (Array.isArray(a)) {
      if (a.length !== b2.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (!deepEqualImpl(a[i], b2[i], strict, seen)) return false;
      }
      return true;
    }
    const ka = Object.keys(a);
    const kb = Object.keys(b2);
    if (ka.length !== kb.length) return false;
    for (const k of ka) {
      if (!Object.prototype.hasOwnProperty.call(b2, k)) return false;
      if (!deepEqualImpl(a[k], b2[k], strict, seen)) return false;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // node:assert & node:assert/strict
  // -------------------------------------------------------------------------
  class AssertionError extends Error {
    constructor(opts = {}) {
      const msg = opts.message || `Expected values to be strictly equal (${opts.operator || '=='}):\nactual:   ${inspectValue(opts.actual)}\nexpected: ${inspectValue(opts.expected)}`;
      super(msg);
      this.name = 'AssertionError';
      this.code = 'ERR_ASSERTION';
      this.actual = opts.actual;
      this.expected = opts.expected;
      this.operator = opts.operator;
      this.generatedMessage = !opts.message;
    }
  }

  function checkErrorMatch(err, expected) {
    if (expected === undefined || expected === null) return true;
    if (expected instanceof RegExp) return expected.test(String(err && err.message !== undefined ? err.message : err));
    if (typeof expected === 'function') {
      const proto = expected.prototype;
      if (proto !== null && (typeof proto === 'object' || typeof proto === 'function') && err instanceof expected) {
        return true;
      }
      if (expected === Error || Object.prototype.isPrototypeOf.call(Error, expected)) {
        return false;
      }
      return expected.call({}, err) === true;
    }
    if (typeof expected === 'object') {
      for (const k of Object.keys(expected)) {
        const want = expected[k];
        const got = err ? err[k] : undefined;
        if (want instanceof RegExp) { if (!want.test(String(got))) return false; }
        else if (!deepEqualImpl(got, want, true)) return false;
      }
      return true;
    }
    return true;
  }

  function makeAssert(strictDefault) {
    function assert(val, message) {
      if (!val) throw new AssertionError({ actual: val, expected: true, operator: '==', message: message || 'The expression evaluated to a falsy value' });
    }
    assert.AssertionError = AssertionError;
    assert.ok = assert;
    assert.fail = function fail(msg) {
      throw msg instanceof Error ? msg : new AssertionError({ message: msg || 'Failed', operator: 'fail' });
    };
    assert.strictEqual = function strictEqual(a, b2, message) {
      if (!Object.is(a, b2)) throw new AssertionError({ actual: a, expected: b2, operator: 'strictEqual', message });
    };
    assert.notStrictEqual = function notStrictEqual(a, b2, message) {
      if (Object.is(a, b2)) throw new AssertionError({ actual: a, expected: b2, operator: 'notStrictEqual', message });
    };
    assert.deepStrictEqual = function deepStrictEqual(a, b2, message) {
      if (!deepEqualImpl(a, b2, true)) throw new AssertionError({ actual: a, expected: b2, operator: 'deepStrictEqual', message });
    };
    assert.notDeepStrictEqual = function notDeepStrictEqual(a, b2, message) {
      if (deepEqualImpl(a, b2, true)) throw new AssertionError({ actual: a, expected: b2, operator: 'notDeepStrictEqual', message });
    };
    assert.equal = strictDefault ? assert.strictEqual : function equal(a, b2, message) {
      if (a != b2) throw new AssertionError({ actual: a, expected: b2, operator: '==', message });
    };
    assert.notEqual = strictDefault ? assert.notStrictEqual : function notEqual(a, b2, message) {
      if (a == b2) throw new AssertionError({ actual: a, expected: b2, operator: '!=', message });
    };
    assert.deepEqual = strictDefault ? assert.deepStrictEqual : function deepEqual(a, b2, message) {
      if (!deepEqualImpl(a, b2, false)) throw new AssertionError({ actual: a, expected: b2, operator: 'deepEqual', message });
    };
    assert.notDeepEqual = strictDefault ? assert.notDeepStrictEqual : function notDeepEqual(a, b2, message) {
      if (deepEqualImpl(a, b2, false)) throw new AssertionError({ actual: a, expected: b2, operator: 'notDeepEqual', message });
    };
    assert.throws = function throws(fn, error, message) {
      let threw = false;
      let caught;
      try { fn(); } catch (e) { threw = true; caught = e; }
      if (!threw) throw new AssertionError({ message: message || 'Missing expected exception.', operator: 'throws' });
      if (typeof error === 'string') return;
      if (!checkErrorMatch(caught, error)) {
        throw new AssertionError({ actual: caught, expected: error, operator: 'throws', message: message || `Thrown error did not match expected: ${caught}` });
      }
    };
    assert.doesNotThrow = function doesNotThrow(fn, message) {
      try { fn(); } catch (e) {
        throw new AssertionError({ actual: e, operator: 'doesNotThrow', message: message || `Got unwanted exception: ${e}` });
      }
    };
    assert.rejects = async function rejects(asyncFn, error, message) {
      let threw = false;
      let caught;
      try {
        await (typeof asyncFn === 'function' ? asyncFn() : asyncFn);
      } catch (e) { threw = true; caught = e; }
      if (!threw) throw new AssertionError({ message: message || 'Missing expected rejection.', operator: 'rejects' });
      if (typeof error === 'string') return;
      if (!checkErrorMatch(caught, error)) {
        throw new AssertionError({ actual: caught, expected: error, operator: 'rejects', message: message || `Rejection did not match expected: ${caught}` });
      }
    };
    assert.doesNotReject = async function doesNotReject(asyncFn, message) {
      try {
        await (typeof asyncFn === 'function' ? asyncFn() : asyncFn);
      } catch (e) {
        throw new AssertionError({ actual: e, operator: 'doesNotReject', message: message || `Got unwanted rejection: ${e}` });
      }
    };
    assert.match = function match(str, regex, message) {
      if (typeof str !== 'string' || !regex.test(str)) {
        throw new AssertionError({ actual: str, expected: regex, operator: 'match', message });
      }
    };
    assert.doesNotMatch = function doesNotMatch(str, regex, message) {
      if (typeof str === 'string' && regex.test(str)) {
        throw new AssertionError({ actual: str, expected: regex, operator: 'doesNotMatch', message });
      }
    };
    assert.ifError = function ifError(err) {
      if (err !== null && err !== undefined) throw err;
    };
    return assert;
  }

  const assertStrict = makeAssert(true);
  const assertLegacy = makeAssert(false);
  assertLegacy.strict = assertStrict;
  assertStrict.strict = assertStrict;
  internal.registerBuiltin('assert', () => assertLegacy);
  internal.registerBuiltin('assert/strict', () => assertStrict);

  // -------------------------------------------------------------------------
  // node:util & node:util/types
  // -------------------------------------------------------------------------
  const utilTypes = {
    isDate: (v) => v instanceof Date,
    isRegExp: (v) => v instanceof RegExp,
    isPromise: (v) => v instanceof Promise,
    isMap: (v) => v instanceof Map,
    isSet: (v) => v instanceof Set,
    isWeakMap: (v) => v instanceof WeakMap,
    isWeakSet: (v) => v instanceof WeakSet,
    isArrayBuffer: (v) => v instanceof ArrayBuffer,
    isSharedArrayBuffer: (v) => typeof SharedArrayBuffer !== 'undefined' && v instanceof SharedArrayBuffer,
    isAnyArrayBuffer: (v) => v instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && v instanceof SharedArrayBuffer),
    isArrayBufferView: (v) => ArrayBuffer.isView(v),
    isTypedArray: (v) => ArrayBuffer.isView(v) && !(v instanceof DataView),
    isUint8Array: (v) => v instanceof Uint8Array,
    isInt8Array: (v) => v instanceof Int8Array,
    isUint16Array: (v) => v instanceof Uint16Array,
    isInt16Array: (v) => v instanceof Int16Array,
    isUint32Array: (v) => v instanceof Uint32Array,
    isInt32Array: (v) => v instanceof Int32Array,
    isFloat32Array: (v) => v instanceof Float32Array,
    isFloat64Array: (v) => v instanceof Float64Array,
    isBigInt64Array: (v) => v instanceof BigInt64Array,
    isBigUint64Array: (v) => v instanceof BigUint64Array,
    isDataView: (v) => v instanceof DataView,
    isNativeError: (v) => v instanceof Error,
    isAsyncFunction: (v) => typeof v === 'function' && v.constructor && v.constructor.name === 'AsyncFunction',
    isGeneratorFunction: (v) => typeof v === 'function' && v.constructor && v.constructor.name === 'GeneratorFunction',
    isBoxedPrimitive: (v) => v instanceof Number || v instanceof String || v instanceof Boolean || v instanceof Symbol || v instanceof BigInt,
  };

  const kPromisifyCustom = internal.kPromisifyCustom;
  const kInspectCustom = Symbol.for('nodejs.util.inspect.custom');

  function promisify(fn) {
    if (typeof fn !== 'function') throw new TypeError('The "original" argument must be of type Function');
    if (fn[kPromisifyCustom]) return fn[kPromisifyCustom];
    return function promisified(...args) {
      return new Promise((resolve, reject) => {
        fn.call(this, ...args, (err, value) => {
          if (err) reject(err);
          else resolve(value);
        });
      });
    };
  }
  promisify.custom = kPromisifyCustom;

  function callbackify(fn) {
    if (typeof fn !== 'function') throw new TypeError('The "original" argument must be of type Function');
    return function callbackified(...args) {
      const cb = args.pop();
      if (typeof cb !== 'function') throw new TypeError('The last argument must be of type Function');
      Promise.resolve(fn.apply(this, args)).then(
        (res) => g.process.nextTick(cb, null, res),
        (err) => g.process.nextTick(cb, err || new Error('Promise rejected')),
      );
    };
  }

  // OSC strings end with BEL or ST. CSI has separate parameter,
  // intermediate and final bytes, including private terminal modes.
  const vtControl = /\x1b\][^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]/g;
  function stripVTControlCharacters(value) {
    if (typeof value !== 'string') {
      const error = new TypeError('The "str" argument must be a string');
      error.code = 'ERR_INVALID_ARG_TYPE';
      throw error;
    }
    return value.replace(vtControl, '');
  }

  function inspect(val, opts) {
    const depth = opts && opts.depth !== undefined ? opts.depth : 2;
    return inspectValue(val, depth, new Set(), opts || {});
  }
  inspect.custom = kInspectCustom;
  internal.inspect = inspect;

  function inherits(ctor, superCtor) {
    ctor.super_ = superCtor;
    Object.setPrototypeOf(ctor.prototype, superCtor.prototype);
  }

  function deprecate(fn) { return fn; }

  function parseArgs(config = {}) {
    const args = config.args || g.process.argv.slice(2);
    const options = config.options || {};
    const values = Object.create(null);
    const positionals = [];
    const shortMap = Object.create(null);
    for (const [k, def] of Object.entries(options)) {
      if (def.short) shortMap[def.short] = k;
      if ('default' in def) values[k] = def.default;
    }
    let endOfOpts = false;
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      if (!endOfOpts && a === '--') { endOfOpts = true; continue; }
      if (!endOfOpts && a.startsWith('--')) {
        const eq = a.indexOf('=');
        const name = eq === -1 ? a.slice(2) : a.slice(2, eq);
        const def = options[name];
        if (!def) {
          if (config.strict === false) { values[name] = eq === -1 ? true : a.slice(eq + 1); continue; }
          throw new TypeError(`Unknown option '--${name}'`);
        }
        if (def.type === 'boolean') {
          values[name] = def.multiple ? (values[name] || []).concat([true]) : true;
        } else {
          const val = eq === -1 ? args[++i] : a.slice(eq + 1);
          values[name] = def.multiple ? (values[name] || []).concat([val]) : val;
        }
      } else if (!endOfOpts && a.startsWith('-') && a.length > 1) {
        const ch = a[1];
        const name = shortMap[ch];
        const def = name && options[name];
        if (!def) {
          if (config.strict === false) { values[ch] = true; continue; }
          throw new TypeError(`Unknown option '-${ch}'`);
        }
        if (def.type === 'boolean') {
          values[name] = def.multiple ? (values[name] || []).concat([true]) : true;
        } else {
          const val = a.length > 2 ? a.slice(2) : args[++i];
          values[name] = def.multiple ? (values[name] || []).concat([val]) : val;
        }
      } else {
        if (!config.allowPositionals && config.strict !== false) {
          const err = new TypeError(`Unexpected argument '${a}'. This command does not take positional arguments`);
          err.code = 'ERR_PARSE_ARGS_UNEXPECTED_POSITIONAL';
          throw err;
        }
        positionals.push(a);
      }
    }
    return { values, positionals };
  }

  internal.registerBuiltin('util/types', () => utilTypes);
  internal.registerBuiltin('util', () => ({
    format: (...args) => formatArgs(args),
    formatWithOptions: (_opts, ...args) => formatArgs(args),
    inspect,
    promisify,
    callbackify,
    inherits,
    deprecate,
    isDeepStrictEqual: (a, b2) => deepEqualImpl(a, b2, true),
    get TextEncoder() { return g.TextEncoder; },
    get TextDecoder() { return g.TextDecoder; },
    stripVTControlCharacters,
    parseArgs,
    types: utilTypes,
  }));
});
