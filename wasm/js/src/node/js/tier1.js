(function registerTier1Builtins(b, internal) {
  'use strict';

  const { EventEmitter, inspectValue, formatArgs, getOsInfo } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // node:path (posix + win32)
  // -------------------------------------------------------------------------
  function createPathImpl(isWin32) {
    const sep = isWin32 ? '\\' : '/';
    const delimiter = isWin32 ? ';' : ':';
    const isSep = (c) => c === '/' || (isWin32 && c === '\\');

    function isAbsolute(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return false;
      if (isSep(p[0])) return true;
      if (isWin32 && p.length >= 3 && /^[A-Za-z]:[\\/]/.test(p)) return true;
      return false;
    }

    function normalize(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return '.';
      let prefix = '';
      let rest = p;
      if (isWin32 && /^[A-Za-z]:/.test(rest)) {
        prefix = rest.slice(0, 2);
        rest = rest.slice(2);
      }
      const abs = rest.length > 0 && isSep(rest[0]);
      const trailing = rest.length > 1 && isSep(rest[rest.length - 1]);
      const parts = [];
      for (const seg of rest.split(isWin32 ? /[\\/]+/ : /\/+/)) {
        if (!seg || seg === '.') continue;
        if (seg === '..') {
          if (parts.length > 0 && parts[parts.length - 1] !== '..') parts.pop();
          else if (!abs) parts.push('..');
        } else {
          parts.push(seg);
        }
      }
      let out = prefix + (abs ? sep : '') + parts.join(sep);
      if (out.length === 0 || out === prefix) out = prefix + (abs ? sep : '.');
      if (trailing && !out.endsWith(sep)) out += sep;
      return out;
    }

    function join(...segments) {
      let joined = '';
      for (let i = 0; i < segments.length; i++) {
        const s = segments[i];
        if (typeof s !== 'string') throw new TypeError('Path must be a string');
        if (s.length > 0) joined = joined ? joined + sep + s : s;
      }
      return joined.length === 0 ? '.' : normalize(joined);
    }

    function resolve(...segments) {
      let resolved = '';
      let abs = false;
      for (let i = segments.length - 1; i >= -1 && !abs; i--) {
        const s = i >= 0 ? segments[i] : b.cwd();
        if (typeof s !== 'string') throw new TypeError('Path must be a string');
        if (s.length === 0) continue;
        resolved = resolved ? s + sep + resolved : s;
        abs = isAbsolute(s);
      }
      const norm = normalize(resolved);
      if (norm.length > 1 && norm.endsWith(sep) && !(isWin32 && /^[A-Za-z]:\\$/.test(norm))) {
        return norm.slice(0, -1);
      }
      return norm;
    }

    function dirname(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return '.';
      let end = p.length - 1;
      while (end > 0 && isSep(p[end])) end--;
      while (end >= 0 && !isSep(p[end])) end--;
      if (end < 0) return '.';
      while (end > 0 && isSep(p[end])) end--;
      return end === 0 && isSep(p[0]) ? p[0] : p.slice(0, end + 1);
    }

    function basename(p, suffix) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      let end = p.length;
      while (end > 0 && isSep(p[end - 1])) end--;
      let start = end;
      while (start > 0 && !isSep(p[start - 1])) start--;
      let base = p.slice(start, end);
      if (suffix && base.endsWith(suffix) && base.length > suffix.length) {
        base = base.slice(0, base.length - suffix.length);
      } else if (suffix && base === suffix) {
        base = '';
      }
      return base;
    }

    function extname(p) {
      const base = basename(p);
      const dot = base.lastIndexOf('.');
      if (dot <= 0) return '';
      return base.slice(dot);
    }

    function relative(from, to) {
      const a = resolve(from);
      const b2 = resolve(to);
      if (a === b2) return '';
      const aParts = a.split(sep).filter(Boolean);
      const bParts = b2.split(sep).filter(Boolean);
      let common = 0;
      while (common < aParts.length && common < bParts.length && aParts[common] === bParts[common]) {
        common++;
      }
      const up = [];
      for (let i = common; i < aParts.length; i++) up.push('..');
      return up.concat(bParts.slice(common)).join(sep);
    }

    function parse(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      let root = '';
      if (isWin32 && /^[A-Za-z]:[\\/]/.test(p)) root = p.slice(0, 3);
      else if (isWin32 && /^[A-Za-z]:/.test(p)) root = p.slice(0, 2);
      else if (p.length > 0 && isSep(p[0])) root = p[0];
      const base = basename(p);
      const ext = extname(base);
      const name = ext ? base.slice(0, -ext.length) : base;
      const dir = p === root ? root : (dirname(p) === '.' && !p.startsWith('.') ? '' : dirname(p));
      return { root, dir, base, ext, name };
    }

    function format(obj) {
      if (!obj || typeof obj !== 'object') throw new TypeError('The "pathObject" argument must be of type Object');
      const dir = obj.dir || obj.root || '';
      const base = obj.base || ((obj.name || '') + (obj.ext || ''));
      if (!dir) return base;
      return dir === obj.root ? dir + base : dir + sep + base;
    }

    function toNamespacedPath(p) { return p; }

    return { sep, delimiter, isAbsolute, normalize, join, resolve, dirname, basename, extname, relative, parse, format, toNamespacedPath };
  }

  const pathPosix = createPathImpl(false);
  const pathWin32 = createPathImpl(true);
  pathPosix.posix = pathPosix;
  pathPosix.win32 = pathWin32;
  pathWin32.posix = pathPosix;
  pathWin32.win32 = pathWin32;
  internal.registerBuiltin('path', () => pathPosix);
  internal.registerBuiltin('path/posix', () => pathPosix);
  internal.registerBuiltin('path/win32', () => pathWin32);

  // -------------------------------------------------------------------------
  // node:os
  // -------------------------------------------------------------------------
  internal.registerBuiltin('os', () => {
    const info = getOsInfo;
    return {
      EOL: '\n',
      devNull: '/dev/null',
      platform: () => 'linux',
      arch: () => 'x64',
      machine: () => 'x86_64',
      type: () => 'Linux',
      release: () => info().release || '6.1.0',
      version: () => info().version || '#1 SMP',
      hostname: () => info().hostname || 'localhost',
      homedir: () => g.process.env.HOME || '/root',
      tmpdir: () => g.process.env.TMPDIR || '/tmp',
      endianness: () => 'LE',
      totalmem: () => info().totalmem || 0,
      freemem: () => info().freemem || 0,
      uptime: () => info().uptime || 0,
      loadavg: () => info().loadavg || [0, 0, 0],
      availableParallelism: () => info().cpus || 1,
      cpus: () => {
        const n = info().cpus || 1;
        const arr = [];
        for (let i = 0; i < n; i++) {
          arr.push({ model: 'x86-64-v3', speed: 2400, times: { user: 0, nice: 0, sys: 0, idle: 0, irq: 0 } });
        }
        return arr;
      },
      userInfo: () => ({
        uid: info().uid ?? 1000,
        gid: info().gid ?? 1000,
        username: g.process.env.USER || 'user',
        homedir: g.process.env.HOME || '/root',
        shell: g.process.env.SHELL || '/bin/sh',
      }),
      networkInterfaces: () => ({
        lo: [{ address: '127.0.0.1', netmask: '255.0.0.0', family: 'IPv4', mac: '00:00:00:00:00:00', internal: true, cidr: '127.0.0.1/8' }],
      }),
      constants: {
        signals: {
          SIGHUP: 1, SIGINT: 2, SIGQUIT: 3, SIGILL: 4, SIGTRAP: 5, SIGABRT: 6,
          SIGBUS: 7, SIGFPE: 8, SIGKILL: 9, SIGUSR1: 10, SIGSEGV: 11, SIGUSR2: 12,
          SIGPIPE: 13, SIGALRM: 14, SIGTERM: 15, SIGSTKFLT: 16, SIGCHLD: 17,
          SIGCONT: 18, SIGSTOP: 19, SIGTSTP: 20, SIGTTIN: 21, SIGTTOU: 22,
          SIGURG: 23, SIGXCPU: 24, SIGXFSZ: 25, SIGVTALRM: 26, SIGPROF: 27,
          SIGWINCH: 28, SIGIO: 29, SIGPWR: 30, SIGSYS: 31,
        },
        errno: { EPERM: 1, ENOENT: 2, EINTR: 4, EIO: 5, EBADF: 9, EAGAIN: 11, ENOMEM: 12, EACCES: 13, EEXIST: 17, ENOTDIR: 20, EISDIR: 21, EINVAL: 22, EPIPE: 32 },
      },
    };
  });

  // -------------------------------------------------------------------------
  // node:querystring
  // -------------------------------------------------------------------------
  internal.registerBuiltin('querystring', () => {
    const escape = (s) => encodeURIComponent(String(s));
    const unescape = (s) => {
      try { return decodeURIComponent(String(s).replace(/\+/g, ' ')); } catch (_) { return String(s); }
    };
    function parse(str, sep = '&', eq = '=') {
      const out = Object.create(null);
      if (typeof str !== 'string' || str.length === 0) return out;
      for (const part of str.split(sep)) {
        if (!part) continue;
        const idx = part.indexOf(eq);
        const k = unescape(idx === -1 ? part : part.slice(0, idx));
        const v = idx === -1 ? '' : unescape(part.slice(idx + eq.length));
        if (Object.prototype.hasOwnProperty.call(out, k)) {
          if (Array.isArray(out[k])) out[k].push(v);
          else out[k] = [out[k], v];
        } else {
          out[k] = v;
        }
      }
      return out;
    }
    function stringify(obj, sep = '&', eq = '=') {
      if (!obj || typeof obj !== 'object') return '';
      const parts = [];
      for (const k of Object.keys(obj)) {
        const v = obj[k];
        const ek = escape(k);
        if (Array.isArray(v)) {
          for (const item of v) parts.push(`${ek}${eq}${escape(item ?? '')}`);
        } else if (v === undefined) {
          parts.push(`${ek}${eq}`);
        } else {
          parts.push(`${ek}${eq}${escape(v)}`);
        }
      }
      return parts.join(sep);
    }
    return { parse, decode: parse, stringify, encode: stringify, escape, unescape };
  });

  // -------------------------------------------------------------------------
  // node:url
  // -------------------------------------------------------------------------
  internal.registerBuiltin('url', () => {
    function fileURLToPath(u) {
      const urlObj = u instanceof g.URL ? u : new g.URL(String(u));
      if (urlObj.protocol !== 'file:') throw new TypeError('The URL must be of scheme file');
      return decodeURIComponent(urlObj.pathname);
    }
    function pathToFileURL(p) {
      const abs = pathPosix.resolve(String(p));
      const encoded = abs.split('/').map((s) => encodeURIComponent(s)).join('/');
      return new g.URL('file://' + encoded);
    }
    function parse(urlStr, parseQueryString = false) {
      let u;
      try { u = new g.URL(String(urlStr)); } catch (_) {
        const qsIdx = String(urlStr).indexOf('?');
        const pathname = qsIdx === -1 ? String(urlStr) : String(urlStr).slice(0, qsIdx);
        const search = qsIdx === -1 ? null : String(urlStr).slice(qsIdx);
        const query = search ? (parseQueryString ? internal.loadBuiltin('querystring').parse(search.slice(1)) : search.slice(1)) : null;
        return { protocol: null, slashes: null, auth: null, host: null, port: null, hostname: null, hash: null, search, query, pathname, path: String(urlStr), href: String(urlStr) };
      }
      const queryStr = u.search ? u.search.slice(1) : null;
      return {
        protocol: u.protocol,
        slashes: true,
        auth: u.username ? (u.password ? `${u.username}:${u.password}` : u.username) : null,
        host: u.host,
        port: u.port || null,
        hostname: u.hostname,
        hash: u.hash || null,
        search: u.search || null,
        query: parseQueryString ? internal.loadBuiltin('querystring').parse(queryStr || '') : queryStr,
        pathname: u.pathname,
        path: u.pathname + u.search,
        href: u.href,
      };
    }
    function format(u) {
      if (u instanceof g.URL) return u.href;
      if (typeof u === 'string') return new g.URL(u).href;
      const proto = u.protocol ? (u.protocol.endsWith(':') ? u.protocol : u.protocol + ':') : '';
      const host = u.host || (u.hostname ? (u.port ? `${u.hostname}:${u.port}` : u.hostname) : '');
      const slashes = (u.slashes || host) ? '//' : '';
      const pathname = u.pathname || '';
      const search = u.search || (u.query ? '?' + (typeof u.query === 'string' ? u.query : internal.loadBuiltin('querystring').stringify(u.query)) : '');
      const hash = u.hash || '';
      return `${proto}${slashes}${host}${pathname}${search}${hash}`;
    }
    function resolve(from, to) { return new g.URL(to, from).href; }
    return { URL: g.URL, URLSearchParams: g.URLSearchParams, fileURLToPath, pathToFileURL, parse, format, resolve, domainToASCII: (s) => String(s), domainToUnicode: (s) => String(s) };
  });

  // -------------------------------------------------------------------------
  // node:string_decoder
  // -------------------------------------------------------------------------
  internal.registerBuiltin('string_decoder', () => {
    class StringDecoder {
      constructor(encoding = 'utf8') {
        this.encoding = String(encoding).toLowerCase().replace('-', '');
        if (this.encoding === 'utf8') this.encoding = 'utf8';
        this._pending = Buffer.alloc(0);
      }
      write(buf) {
        const chunk = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
        const data = this._pending.length > 0 ? Buffer.concat([this._pending, chunk]) : chunk;
        this._pending = Buffer.alloc(0);
        if (this.encoding === 'utf8') {
          // Check for incomplete trailing UTF-8 sequence (1..3 bytes).
          let cut = data.length;
          for (let back = 1; back <= 3 && back <= data.length; back++) {
            const byte = data[data.length - back];
            if ((byte & 0xc0) !== 0x80) {
              const expected = byte < 0x80 ? 1 : (byte & 0xe0) === 0xc0 ? 2 : (byte & 0xf0) === 0xe0 ? 3 : (byte & 0xf8) === 0xf0 ? 4 : 1;
              if (back < expected) cut = data.length - back;
              break;
            }
          }
          if (cut < data.length) {
            this._pending = Buffer.from(data.subarray(cut));
            return data.subarray(0, cut).toString('utf8');
          }
          return data.toString('utf8');
        }
        if (this.encoding === 'utf16le' || this.encoding === 'ucs2') {
          if (data.length % 2 === 1) {
            this._pending = Buffer.from(data.subarray(data.length - 1));
            return data.subarray(0, data.length - 1).toString('utf16le');
          }
          return data.toString('utf16le');
        }
        if (this.encoding === 'base64') {
          const rem = data.length % 3;
          if (rem !== 0) {
            this._pending = Buffer.from(data.subarray(data.length - rem));
            return data.subarray(0, data.length - rem).toString('base64');
          }
          return data.toString('base64');
        }
        return data.toString(this.encoding);
      }
      end(buf) {
        let out = buf !== undefined ? this.write(buf) : '';
        if (this._pending.length > 0) {
          out += this._pending.toString(this.encoding);
          this._pending = Buffer.alloc(0);
        }
        return out;
      }
    }
    return { StringDecoder };
  });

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
      if (err instanceof expected) return true;
      return Boolean(expected(err));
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

  const kPromisifyCustom = Symbol.for('nodejs.util.promisify.custom');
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

  function inspect(val, opts) {
    const depth = opts && opts.depth !== undefined ? opts.depth : 2;
    return inspectValue(val, depth);
  }
  inspect.custom = kInspectCustom;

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
    TextEncoder: g.TextEncoder,
    TextDecoder: g.TextDecoder,
    stripVTControlCharacters: (s) => String(s).replace(/\x1b\[[0-9;]*[A-Za-z]/g, ''),
    parseArgs,
    types: utilTypes,
  }));

  // -------------------------------------------------------------------------
  // node:timers & node:timers/promises
  // -------------------------------------------------------------------------
  const timersPromises = {
    setTimeout(delay = 1, value, options) {
      const signal = options && options.signal;
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) { reject(signal.reason); return; }
        const h = g.setTimeout(() => resolve(value), delay);
        if (options && options.ref === false) h.unref();
        if (signal) {
          signal.addEventListener('abort', () => { g.clearTimeout(h); reject(signal.reason); }, { once: true });
        }
      });
    },
    setImmediate(value, options) {
      const signal = options && options.signal;
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) { reject(signal.reason); return; }
        const h = g.setImmediate(() => resolve(value));
        if (options && options.ref === false) h.unref();
        if (signal) {
          signal.addEventListener('abort', () => { g.clearImmediate(h); reject(signal.reason); }, { once: true });
        }
      });
    },
    async *setInterval(delay = 1, value, options) {
      const signal = options && options.signal;
      while (true) {
        if (signal && signal.aborted) throw signal.reason;
        await timersPromises.setTimeout(delay, value, options);
        yield value;
      }
    },
    scheduler: {
      wait: (delay = 0, options) => timersPromises.setTimeout(delay, undefined, options),
      yield: () => timersPromises.setImmediate(undefined),
    },
  };
  internal.registerBuiltin('timers/promises', () => timersPromises);
  internal.registerBuiltin('timers', () => ({
    setTimeout: g.setTimeout,
    clearTimeout: g.clearTimeout,
    setInterval: g.setInterval,
    clearInterval: g.clearInterval,
    setImmediate: g.setImmediate,
    clearImmediate: g.clearImmediate,
    promises: timersPromises,
  }));

  // -------------------------------------------------------------------------
  // node:stream, stream/promises, stream/consumers, stream/web
  // -------------------------------------------------------------------------
  class Stream extends EventEmitter {
    pipe(dest, options) {
      const end = !options || options.end !== false;
      this.on('data', (chunk) => {
        const ok = dest.write(chunk);
        if (ok === false && typeof this.pause === 'function') this.pause();
      });
      dest.on('drain', () => {
        if (typeof this.resume === 'function') this.resume();
      });
      if (end) {
        this.on('end', () => { if (typeof dest.end === 'function') dest.end(); });
      }
      this.on('error', (err) => {
        if (dest.listenerCount && dest.listenerCount('error') > 0) dest.emit('error', err);
      });
      dest.emit('pipe', this);
      return dest;
    }
  }

  class Readable extends Stream {
    constructor(opts = {}) {
      super();
      this.readable = true;
      this.readableEnded = false;
      this.destroyed = false;
      this._objectMode = Boolean(opts.objectMode || opts.readableObjectMode);
      this._encoding = opts.encoding || null;
      this._buf = [];
      this._ended = false;
      this._flowing = false;
      this._reading = false;
      this._paused = false;
      this._readImpl = opts.read || null;
      this._destroyImpl = opts.destroy || null;
    }
    setEncoding(enc) { this._encoding = enc; return this; }
    _read(size) {
      if (this._readImpl) this._readImpl.call(this, size);
    }
    push(chunk, encoding) {
      if (chunk === null) {
        this._ended = true;
        if (this._flowing && this._buf.length === 0) this._emitEnd();
        return false;
      }
      let item = chunk;
      if (!this._objectMode) {
        if (typeof item === 'string') item = Buffer.from(item, encoding || 'utf8');
        else if (item instanceof Uint8Array && !Buffer.isBuffer(item)) item = Buffer.from(item);
        if (this._encoding) item = item.toString(this._encoding);
      }
      if (this._flowing && !this._paused && this._buf.length === 0) {
        this.emit('data', item);
        return true;
      }
      this._buf.push(item);
      if (this._flowing && !this._paused) this._drainBuf();
      else this.emit('readable');
      return true;
    }
    _drainBuf() {
      while (this._flowing && !this._paused && this._buf.length > 0) {
        this.emit('data', this._buf.shift());
      }
      if (this._ended && this._buf.length === 0) this._emitEnd();
    }
    _emitEnd() {
      if (this.readableEnded) return;
      this.readableEnded = true;
      this.readable = false;
      this.emit('end');
      this.emit('close');
    }
    read() {
      if (this._buf.length === 0 && !this._ended && !this._reading) {
        this._reading = true;
        try { this._read(16384); } finally { this._reading = false; }
      }
      if (this._buf.length === 0) {
        if (this._ended) this._emitEnd();
        return null;
      }
      const chunk = this._buf.shift();
      if (this._ended && this._buf.length === 0) g.process.nextTick(() => this._emitEnd());
      return chunk;
    }
    pause() { this._paused = true; this._flowing = false; return this; }
    resume() {
      this._paused = false;
      this._flowing = true;
      g.process.nextTick(() => {
        this._drainBuf();
        if (!this._ended && !this._reading) {
          this._reading = true;
          try { this._read(16384); } finally { this._reading = false; }
          this._drainBuf();
        }
      });
      return this;
    }
    on(type, fn) {
      super.on(type, fn);
      if (type === 'data') this.resume();
      return this;
    }
    destroy(err) {
      if (this.destroyed) return this;
      this.destroyed = true;
      this.readable = false;
      const done = (e) => {
        if (e) this.emit('error', e);
        this.emit('close');
      };
      if (this._destroyImpl) this._destroyImpl.call(this, err || null, done);
      else g.process.nextTick(() => done(err));
      return this;
    }
    async *[Symbol.asyncIterator]() {
      const queue = [];
      let waiter = null;
      let ended = false;
      let err = null;
      this.on('data', (chunk) => {
        if (waiter) { const w = waiter; waiter = null; w.resolve({ value: chunk, done: false }); }
        else queue.push(chunk);
      });
      this.on('end', () => {
        ended = true;
        if (waiter) { const w = waiter; waiter = null; w.resolve({ value: undefined, done: true }); }
      });
      this.on('error', (e) => {
        err = e; ended = true;
        if (waiter) { const w = waiter; waiter = null; w.reject(e); }
      });
      while (true) {
        if (queue.length > 0) { yield queue.shift(); continue; }
        if (err) throw err;
        if (ended) return;
        const next = await new Promise((resolve, reject) => { waiter = { resolve, reject }; });
        if (next.done) return;
        yield next.value;
      }
    }
    static from(iterable, opts = {}) {
      const r = new Readable(Object.assign({ objectMode: true }, opts));
      (async () => {
        try {
          if (typeof iterable === 'string' || Buffer.isBuffer(iterable)) {
            r.push(iterable);
          } else {
            for await (const item of iterable) r.push(item);
          }
          r.push(null);
        } catch (err) {
          r.destroy(err);
        }
      })();
      return r;
    }
  }

  class Writable extends Stream {
    constructor(opts = {}) {
      super();
      this.writable = true;
      this.writableEnded = false;
      this.writableFinished = false;
      this.destroyed = false;
      this._objectMode = Boolean(opts.objectMode || opts.writableObjectMode);
      this._writeImpl = opts.write || null;
      this._finalImpl = opts.final || null;
      this._destroyImpl = opts.destroy || null;
      this._corked = 0;
      this._pending = [];
      this._writing = false;
    }
    _write(chunk, encoding, cb) {
      if (this._writeImpl) this._writeImpl.call(this, chunk, encoding, cb);
      else cb();
    }
    _final(cb) {
      if (this._finalImpl) this._finalImpl.call(this, cb);
      else cb();
    }
    cork() { this._corked++; }
    uncork() {
      if (this._corked > 0) this._corked--;
      if (this._corked === 0) this._flushPending();
    }
    write(chunk, encoding, cb) {
      if (typeof encoding === 'function') { cb = encoding; encoding = 'utf8'; }
      let data = chunk;
      if (!this._objectMode && typeof data === 'string') data = Buffer.from(data, encoding || 'utf8');
      this._pending.push({ data, encoding: encoding || 'utf8', cb });
      if (this._corked === 0) this._flushPending();
      return true;
    }
    _flushPending() {
      if (this._writing || this._corked > 0) return;
      const item = this._pending.shift();
      if (!item) {
        if (this.writableEnded && !this.writableFinished) this._finish();
        return;
      }
      this._writing = true;
      this._write(item.data, item.encoding, (err) => {
        this._writing = false;
        if (err) {
          if (item.cb) item.cb(err);
          this.emit('error', err);
          return;
        }
        if (item.cb) item.cb();
        this._flushPending();
      });
    }
    end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; encoding = undefined; }
      else if (typeof encoding === 'function') { cb = encoding; encoding = undefined; }
      if (chunk !== undefined && chunk !== null) this.write(chunk, encoding);
      this.writableEnded = true;
      if (typeof cb === 'function') this.once('finish', cb);
      if (this._corked > 0) { this._corked = 0; }
      this._flushPending();
      return this;
    }
    _finish() {
      if (this.writableFinished) return;
      this._final((err) => {
        if (err) { this.emit('error', err); return; }
        this.writableFinished = true;
        this.writable = false;
        this.emit('finish');
        this.emit('close');
      });
    }
    destroy(err) {
      if (this.destroyed) return this;
      this.destroyed = true;
      this.writable = false;
      const done = (e) => {
        if (e) this.emit('error', e);
        this.emit('close');
      };
      if (this._destroyImpl) this._destroyImpl.call(this, err || null, done);
      else g.process.nextTick(() => done(err));
      return this;
    }
  }

  class Duplex extends Readable {
    constructor(opts = {}) {
      super(opts);
      this.writable = true;
      this.writableEnded = false;
      this.writableFinished = false;
      this._writableObjectMode = Boolean(opts.objectMode || opts.writableObjectMode);
      this._writeImpl = opts.write || null;
      this._finalImpl = opts.final || null;
      this._corked = 0;
      this._pending = [];
      this._writing = false;
    }
  }
  for (const m of ['_write', '_final', 'cork', 'uncork', 'write', '_flushPending', 'end', '_finish']) {
    Duplex.prototype[m] = Writable.prototype[m];
  }

  class Transform extends Duplex {
    constructor(opts = {}) {
      super(opts);
      this._transformImpl = opts.transform || null;
      this._flushImpl = opts.flush || null;
    }
    _transform(chunk, encoding, cb) {
      if (this._transformImpl) this._transformImpl.call(this, chunk, encoding, cb);
      else cb(null, chunk);
    }
    _flush(cb) {
      if (this._flushImpl) this._flushImpl.call(this, cb);
      else cb();
    }
    _write(chunk, encoding, cb) {
      this._transform(chunk, encoding, (err, data) => {
        if (err) { cb(err); return; }
        if (data !== undefined && data !== null) this.push(data);
        cb();
      });
    }
    _final(cb) {
      this._flush((err, data) => {
        if (err) { cb(err); return; }
        if (data !== undefined && data !== null) this.push(data);
        this.push(null);
        cb();
      });
    }
  }

  class PassThrough extends Transform {
    _transform(chunk, _encoding, cb) { cb(null, chunk); }
  }

  function finished(stream, opts, cb) {
    if (typeof opts === 'function') { cb = opts; opts = {}; }
    let settled = false;
    const done = (err) => {
      if (settled) return;
      settled = true;
      cb(err || null);
    };
    if (stream.writableFinished || stream.readableEnded || stream.destroyed) {
      g.process.nextTick(() => done());
      return () => {};
    }
    stream.once('finish', () => done());
    stream.once('end', () => done());
    stream.once('close', () => done());
    stream.once('error', (err) => done(err));
    return () => { settled = true; };
  }

  function pipeline(...streams) {
    const cb = typeof streams[streams.length - 1] === 'function' ? streams.pop() : null;
    const list = Array.isArray(streams[0]) ? streams[0] : streams;
    let errored = false;
    const onError = (err) => {
      if (errored) return;
      errored = true;
      for (const s of list) { if (s && typeof s.destroy === 'function') s.destroy(); }
      if (cb) cb(err);
    };
    for (const s of list) {
      if (s && typeof s.on === 'function') s.on('error', onError);
    }
    for (let i = 0; i < list.length - 1; i++) {
      list[i].pipe(list[i + 1]);
    }
    const last = list[list.length - 1];
    if (cb) {
      finished(last, (err) => { if (!errored) cb(err); });
    }
    return last;
  }

  const streamPromises = {
    pipeline(...streams) {
      return new Promise((resolve, reject) => {
        pipeline(...streams, (err) => (err ? reject(err) : resolve()));
      });
    },
    finished(stream, opts) {
      return new Promise((resolve, reject) => {
        finished(stream, opts || {}, (err) => (err ? reject(err) : resolve()));
      });
    },
  };

  const streamConsumers = {
    async buffer(stream) {
      const chunks = [];
      for await (const c of stream) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      return Buffer.concat(chunks);
    },
    async text(stream) { return (await streamConsumers.buffer(stream)).toString('utf8'); },
    async json(stream) { return JSON.parse(await streamConsumers.text(stream)); },
    async arrayBuffer(stream) {
      const buf = await streamConsumers.buffer(stream);
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    },
  };

  const streamWeb = {
    ReadableStream: g.ReadableStream,
    WritableStream: g.WritableStream,
    TransformStream: g.TransformStream,
    ByteLengthQueuingStrategy: g.ByteLengthQueuingStrategy,
    CountQueuingStrategy: g.CountQueuingStrategy,
  };

  Stream.Stream = Stream;
  Stream.Readable = Readable;
  Stream.Writable = Writable;
  Stream.Duplex = Duplex;
  Stream.Transform = Transform;
  Stream.PassThrough = PassThrough;
  Stream.pipeline = pipeline;
  Stream.finished = finished;
  Stream.promises = streamPromises;
  internal.Stream = Stream;
  internal.Readable = Readable;
  internal.Writable = Writable;
  internal.Duplex = Duplex;
  internal.Transform = Transform;
  internal.PassThrough = PassThrough;
  internal.registerBuiltin('stream', () => Stream);
  internal.registerBuiltin('stream/promises', () => streamPromises);
  internal.registerBuiltin('stream/consumers', () => streamConsumers);
  internal.registerBuiltin('stream/web', () => streamWeb);

  // -------------------------------------------------------------------------
  // node:fs & node:fs/promises (directly over shoken OP_FS_* ring ops)
  // -------------------------------------------------------------------------
  function toPathStr(p) {
    if (p instanceof g.URL) return internal.loadBuiltin('url').fileURLToPath(p);
    if (Buffer.isBuffer(p)) return p.toString('utf8');
    return String(p);
  }

  class Stats {
    constructor(raw) {
      this.dev = raw.dev;
      this.ino = raw.ino;
      this.mode = raw.mode;
      this.nlink = raw.nlink;
      this.uid = raw.uid;
      this.gid = raw.gid;
      this.rdev = 0;
      this.size = raw.size;
      this.blksize = raw.blksize;
      this.blocks = raw.blocks;
      this.atimeMs = raw.atimeMs;
      this.mtimeMs = raw.mtimeMs;
      this.ctimeMs = raw.ctimeMs;
      this.birthtimeMs = raw.birthtimeMs;
      this.atime = new Date(raw.atimeMs);
      this.mtime = new Date(raw.mtimeMs);
      this.ctime = new Date(raw.ctimeMs);
      this.birthtime = new Date(raw.birthtimeMs);
    }
    isFile() { return (this.mode & 0o170000) === 0o100000; }
    isDirectory() { return (this.mode & 0o170000) === 0o040000; }
    isSymbolicLink() { return (this.mode & 0o170000) === 0o120000; }
    isFIFO() { return (this.mode & 0o170000) === 0o010000; }
    isSocket() { return (this.mode & 0o170000) === 0o140000; }
    isBlockDevice() { return (this.mode & 0o170000) === 0o060000; }
    isCharacterDevice() { return (this.mode & 0o170000) === 0o020000; }
  }

  class Dirent {
    constructor(name, type, parentPath) {
      this.name = name;
      this._type = type; // Linux DT_* (4=dir, 8=reg, 10=lnk, 1=fifo, 12=sock)
      this.parentPath = parentPath;
      this.path = parentPath;
    }
    isFile() { return this._type === 8; }
    isDirectory() { return this._type === 4; }
    isSymbolicLink() { return this._type === 10; }
    isFIFO() { return this._type === 1; }
    isSocket() { return this._type === 12; }
    isBlockDevice() { return this._type === 6; }
    isCharacterDevice() { return this._type === 2; }
  }

  const fsConstants = {
    F_OK: 0, R_OK: 4, W_OK: 2, X_OK: 1,
    O_RDONLY: 1, O_WRONLY: 2, O_RDWR: 3, O_CREAT: 4, O_TRUNC: 8, O_APPEND: 16, O_EXCL: 32,
    COPYFILE_EXCL: 1,
  };

  function readFileSync(p, opts) {
    const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : null);
    const bytes = b.fsReadFileSync(toPathStr(p));
    const buf = Buffer.from(bytes);
    return enc ? buf.toString(enc) : buf;
  }

  function writeFileSync(p, data, opts) {
    const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : 'utf8');
    const flag = (opts && typeof opts === 'object' && opts.flag) || 'w';
    const mode = (opts && typeof opts === 'object' && opts.mode) || 0o666;
    const bytes = typeof data === 'string' ? b.encodeString(data, enc) : data;
    b.fsWriteFileSync(toPathStr(p), bytes, flag, mode);
  }

  function appendFileSync(p, data, opts) {
    const o = typeof opts === 'string' ? { encoding: opts, flag: 'a' } : Object.assign({ flag: 'a' }, opts);
    writeFileSync(p, data, o);
  }

  function statSync(p, opts) {
    try {
      return new Stats(b.fsStatSync(toPathStr(p), false));
    } catch (err) {
      if (opts && opts.throwIfNoEntry === false && err.code === 'ENOENT') return undefined;
      throw err;
    }
  }

  function lstatSync(p, opts) {
    try {
      return new Stats(b.fsStatSync(toPathStr(p), true));
    } catch (err) {
      if (opts && opts.throwIfNoEntry === false && err.code === 'ENOENT') return undefined;
      throw err;
    }
  }

  function fstatSync(fd) {
    return new Stats(b.fsFstatSync(fd));
  }

  function existsSync(p) {
    try { b.fsStatSync(toPathStr(p), false); return true; } catch (_) { return false; }
  }

  function accessSync(p, mode = fsConstants.F_OK) {
    const target = toPathStr(p);
    const st = b.fsStatSync(target, false);
    const req = mode | 0;
    if (req === 0) return;
    if ((req & fsConstants.W_OK) !== 0 && !b.fsIsDirWritable(target)) {
      const err = new Error(`EACCES: permission denied, access '${target}'`);
      err.code = 'EACCES';
      err.syscall = 'access';
      err.path = target;
      throw err;
    }
    const info = b.osInfo();
    const uid = info && typeof info.uid === 'number' ? info.uid : -1;
    const gid = info && typeof info.gid === 'number' ? info.gid : -1;
    const perms = st.mode & 0o777;
    let effective;
    if (uid === 0) {
      // Root has read/write access (subject to capability rights checked above)
      // and execute access if any execute bit is set (or on directories).
      const isDir = (st.mode & 0o170000) === 0o040000;
      effective = 6 | (isDir || (perms & 0o111) !== 0 ? 1 : 0);
    } else if (st.uid === uid) {
      effective = (perms >> 6) & 7;
    } else if (st.gid === gid) {
      effective = (perms >> 3) & 7;
    } else {
      effective = perms & 7;
    }
    if ((req & fsConstants.R_OK) && !(effective & 4)
      || (req & fsConstants.W_OK) && !(effective & 2)
      || (req & fsConstants.X_OK) && !(effective & 1)) {
      const err = new Error(`EACCES: permission denied, access '${target}'`);
      err.code = 'EACCES';
      err.syscall = 'access';
      err.path = target;
      throw err;
    }
  }

  function mkdirSync(p, opts) {
    const target = toPathStr(p);
    const recursive = Boolean(opts && typeof opts === 'object' && opts.recursive);
    const mode = typeof opts === 'number' ? opts : ((opts && opts.mode) || 0o777);
    if (!recursive) {
      b.fsMkdirSync(target, mode);
      return undefined;
    }
    const abs = pathPosix.resolve(target);
    // Walk up from `abs` until we hit an existing directory (or reach an
    // unpermitted/root ancestor) so `--allow-write <subdir>` never attempts
    // `mkdir` on ancestors outside the sandbox root.
    const toCreate = [];
    let cur = abs;
    while (true) {
      let exists = false;
      try {
        b.fsStatSync(cur, false);
        exists = true;
      } catch (err) {
        if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
          break;
        }
      }
      if (exists) break;
      toCreate.push(cur);
      const parent = pathPosix.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
    let firstCreated;
    for (let i = toCreate.length - 1; i >= 0; i--) {
      b.fsMkdirSync(toCreate[i], mode);
      if (!firstCreated) firstCreated = toCreate[i];
    }
    return firstCreated;
  }

  function readdirSync(p, opts) {
    const dir = toPathStr(p);
    const withTypes = Boolean(opts && typeof opts === 'object' && opts.withFileTypes);
    const recursive = Boolean(opts && typeof opts === 'object' && opts.recursive);
    const raw = b.fsReaddirSync(dir);
    raw.sort((a, b2) => (a.name < b2.name ? -1 : a.name > b2.name ? 1 : 0));
    const out = [];
    for (const entry of raw) {
      if (withTypes) out.push(new Dirent(entry.name, entry.type, dir));
      else out.push(entry.name);
      if (recursive && entry.type === 4) {
        const subDir = pathPosix.join(dir, entry.name);
        const sub = readdirSync(subDir, opts);
        for (const s of sub) {
          if (withTypes) out.push(s);
          else out.push(pathPosix.join(entry.name, s));
        }
      }
    }
    return out;
  }

  function unlinkSync(p) { b.fsUnlinkSync(toPathStr(p), false); }
  function rmdirSync(p, opts) {
    if (opts && opts.recursive) return rmSync(p, { recursive: true });
    b.fsUnlinkSync(toPathStr(p), true);
  }
  function rmSync(p, opts = {}) {
    const target = toPathStr(p);
    let st;
    try { st = lstatSync(target); } catch (err) {
      if (opts.force && err.code === 'ENOENT') return;
      throw err;
    }
    if (st.isDirectory()) {
      if (!opts.recursive) {
        b.fsUnlinkSync(target, true);
        return;
      }
      for (const entry of readdirSync(target, { withFileTypes: true })) {
        rmSync(pathPosix.join(target, entry.name), opts);
      }
      b.fsUnlinkSync(target, true);
    } else {
      b.fsUnlinkSync(target, false);
    }
  }
  function renameSync(oldP, newP) { b.fsRenameSync(toPathStr(oldP), toPathStr(newP)); }
  function copyFileSync(src, dst, mode = 0) {
    const dstPath = toPathStr(dst);
    if ((mode & fsConstants.COPYFILE_EXCL) && existsSync(dstPath)) {
      const err = new Error(`EEXIST: file already exists, copyfile '${dstPath}'`);
      err.code = 'EEXIST';
      throw err;
    }
    const bytes = b.fsReadFileSync(toPathStr(src));
    b.fsWriteFileSync(dstPath, bytes, 'w', 0o666);
  }
  function cpSync(src, dst, opts = {}) {
    const s = toPathStr(src), d = toPathStr(dst);
    const st = statSync(s);
    if (st.isDirectory()) {
      if (!opts.recursive) throw new Error('EISDIR: cannot copy directory without { recursive: true }');
      mkdirSync(d, { recursive: true });
      for (const name of readdirSync(s)) cpSync(pathPosix.join(s, name), pathPosix.join(d, name), opts);
    } else {
      copyFileSync(s, d);
    }
  }
  function truncateSync(p, len = 0) {
    const target = toPathStr(p);
    const old = b.fsReadFileSync(target);
    const next = Buffer.alloc(len);
    const copyLen = Math.min(old.length, len);
    for (let i = 0; i < copyLen; i++) next[i] = old[i];
    b.fsWriteFileSync(target, next, 'w', 0o666);
  }
  function mkdtempSync(prefix) {
    const suffix = Buffer.from(b.randomBytes(6)).toString('hex');
    const dir = String(prefix) + suffix;
    b.fsMkdirSync(dir, 0o700);
    return dir;
  }
  function realpathSync(p) {
    return b.fsRealpathSync(toPathStr(p));
  }
  function openSync(p, flags = 'r', mode = 0o666) { return b.fsOpenSync(toPathStr(p), flags, mode); }
  function closeSync(fd) { b.fsCloseSync(fd); }
  function readSync(fd, buf, offset = 0, len = buf.length, pos = null) { return b.fsReadSync(fd, buf, offset, len, pos); }
  function writeSync(fd, buf, offset = 0, len, pos = null) {
    if (typeof buf === 'string') {
      const bytes = b.encodeString(buf, typeof len === 'string' ? len : 'utf8');
      return b.fsWriteSync(fd, bytes, 0, bytes.length, typeof offset === 'number' ? offset : null);
    }
    return b.fsWriteSync(fd, buf, offset, len, pos);
  }
  function fsyncSync(fd) { b.fsFsyncSync(fd, false); }
  function fdatasyncSync(fd) { b.fsFsyncSync(fd, true); }

  function createReadStream(p, opts = {}) {
    const encoding = typeof opts === 'string' ? opts : (opts.encoding || null);
    const highWaterMark = (opts && opts.highWaterMark) || 65536;
    const start = (opts && opts.start) || 0;
    const end = opts && opts.end !== undefined ? opts.end : Infinity;
    let fd = null;
    let pos = start;
    const stream = new Readable({
      encoding,
      destroy(err, cb) {
        if (fd !== null) { try { b.fsCloseSync(fd); } catch (_) {} fd = null; }
        cb(err);
      },
    });
    stream.path = toPathStr(p);
    let readingAsync = false;
    stream._read = function _read() {
      if (readingAsync || stream.destroyed) return;
      if (fd === null) {
        try { fd = b.fsOpenSync(stream.path, 'r', 0o666); stream.emit('open', fd); }
        catch (err) { stream.destroy(err); return; }
      }
      if (pos > end) {
        const toClose = fd; fd = null;
        try { b.fsCloseSync(toClose); } catch (_) {}
        stream.push(null);
        return;
      }
      const chunkLen = Math.min(highWaterMark, end === Infinity ? highWaterMark : (end - pos + 1));
      readingAsync = true;
      b.fsReadAsync(fd, chunkLen, pos, (status, data) => {
        readingAsync = false;
        if (status < 0) {
          const err = new Error(`EIO: read error (${status})`);
          err.code = 'EIO';
          stream.destroy(err);
          return;
        }
        if (status === 0) {
          const toClose = fd; fd = null;
          try { b.fsCloseSync(toClose); } catch (_) {}
          stream.push(null);
          return;
        }
        pos += status;
        stream.push(Buffer.from(data));
        if (!stream._paused && !stream.destroyed && !stream._ended) {
          stream._read();
        }
      }, true);
    };
    return stream;
  }

  function createWriteStream(p, opts = {}) {
    const flags = (opts && opts.flags) || 'w';
    const mode = (opts && opts.mode) || 0o666;
    let fd = null;
    let openState = 'opening'; // 'opening' | 'open' | 'failed' | 'closed'
    let openErr = null;
    const waitOpen = [];

    const ensureOpen = (fn) => {
      if (openState === 'open') { fn(null); return; }
      if (openState === 'failed') { fn(openErr); return; }
      if (openState === 'closed') { fn(new Error('Write stream closed')); return; }
      waitOpen.push(fn);
    };

    const closeFd = () => {
      if (fd !== null) {
        const toClose = fd;
        fd = null;
        openState = 'closed';
        try { b.fsCloseSync(toClose); } catch (_) {}
      }
    };

    const stream = new Writable({
      write(chunk, _enc, cb) {
        ensureOpen((err) => {
          if (err) { cb(err); return; }
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          let off = 0;
          const writeNext = () => {
            if (off >= buf.length) { cb(); return; }
            const slice = off === 0 ? buf : buf.subarray(off);
            b.fsWriteAsync(fd, slice, null, (status) => {
              if (status < 0) {
                const werr = new Error(`EIO: write error (${status})`);
                werr.code = 'EIO';
                cb(werr);
                return;
              }
              if (status === 0) { cb(); return; }
              off += status;
              writeNext();
            });
          };
          writeNext();
        });
      },
      final(cb) {
        ensureOpen((err) => {
          closeFd();
          cb(err || undefined);
        });
      },
      destroy(err, cb) {
        closeFd();
        cb(err);
      },
    });
    stream.path = toPathStr(p);
    g.process.nextTick(() => {
      if (stream.destroyed || openState !== 'opening') return;
      try {
        fd = b.fsOpenSync(stream.path, flags, mode);
        openState = 'open';
        const q = waitOpen.splice(0, waitOpen.length);
        stream.emit('open', fd);
        stream.emit('ready');
        for (const fn of q) fn(null);
      } catch (err) {
        openState = 'failed';
        openErr = err;
        const q = waitOpen.splice(0, waitOpen.length);
        for (const fn of q) fn(err);
        if (q.length === 0) stream.destroy(err);
      }
    });
    return stream;
  }

  class FileHandle {
    constructor(fd) { this.fd = fd; this._closed = false; }
    async read(buf, offset = 0, len = buf.length, pos = null) {
      const bytesRead = b.fsReadSync(this.fd, buf, offset, len, pos);
      return { bytesRead, buffer: buf };
    }
    async write(buf, offset = 0, len, pos = null) {
      const bytesWritten = writeSync(this.fd, buf, offset, len, pos);
      return { bytesWritten, buffer: buf };
    }
    async readFile(opts) {
      const chunks = [];
      const tmp = Buffer.alloc(65536);
      let pos = 0;
      while (true) {
        const n = b.fsReadSync(this.fd, tmp, 0, tmp.length, pos);
        if (n <= 0) break;
        chunks.push(Buffer.from(tmp.subarray(0, n)));
        pos += n;
      }
      const out = Buffer.concat(chunks);
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding);
      return enc ? out.toString(enc) : out;
    }
    async writeFile(data, opts) {
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding) || 'utf8';
      const bytes = typeof data === 'string' ? b.encodeString(data, enc) : data;
      b.fsWriteSync(this.fd, bytes, 0, bytes.length, 0);
    }
    async stat() { return fstatSync(this.fd); }
    async sync() { fsyncSync(this.fd); }
    async datasync() { fdatasyncSync(this.fd); }
    async close() {
      if (!this._closed) { this._closed = true; b.fsCloseSync(this.fd); }
    }
  }

  const fsPromises = {
    constants: fsConstants,
    readFile: async (p, opts) => {
      const pathStr = toPathStr(p);
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : null);
      const fd = b.fsOpenSync(pathStr, 'r', 0o666);
      const chunks = [];
      try {
        while (true) {
          const chunk = await new Promise((resolve, reject) => {
            b.fsReadAsync(fd, 65536, null, (status, data) => {
              if (status < 0) reject(new Error(`EIO: read error (${status})`));
              else if (status === 0) resolve(null);
              else resolve(Buffer.from(data));
            }, true);
          });
          if (chunk === null) break;
          chunks.push(chunk);
        }
      } finally {
        b.fsCloseSync(fd);
      }
      const out = Buffer.concat(chunks);
      return enc ? out.toString(enc) : out;
    },
    writeFile: async (p, data, opts) => { writeFileSync(p, data, opts); },
    appendFile: async (p, data, opts) => { appendFileSync(p, data, opts); },
    stat: (p) => new Promise((resolve, reject) => {
      b.fsStatAsync(toPathStr(p), false, (status, raw) => {
        if (status < 0) {
          const err = new Error(`ENOENT: stat failed (${status})`);
          err.code = status === -8 ? 'ENOENT' : status === -1 ? 'EACCES' : 'EIO';
          reject(err);
        } else {
          resolve(new Stats(raw));
        }
      });
    }),
    lstat: (p) => new Promise((resolve, reject) => {
      b.fsStatAsync(toPathStr(p), true, (status, raw) => {
        if (status < 0) {
          const err = new Error(`ENOENT: lstat failed (${status})`);
          err.code = status === -8 ? 'ENOENT' : status === -1 ? 'EACCES' : 'EIO';
          reject(err);
        } else {
          resolve(new Stats(raw));
        }
      });
    }),
    access: async (p, mode) => { accessSync(p, mode); },
    readdir: async (p, opts) => readdirSync(p, opts),
    mkdir: async (p, opts) => mkdirSync(p, opts),
    rmdir: async (p, opts) => rmdirSync(p, opts),
    rm: async (p, opts) => rmSync(p, opts),
    unlink: async (p) => unlinkSync(p),
    rename: async (a, b2) => renameSync(a, b2),
    copyFile: async (s, d, m) => copyFileSync(s, d, m),
    cp: async (s, d, o) => cpSync(s, d, o),
    truncate: async (p, l) => truncateSync(p, l),
    realpath: async (p) => realpathSync(p),
    mkdtemp: async (pre) => mkdtempSync(pre),
    open: async (p, flags = 'r', mode = 0o666) => new FileHandle(openSync(p, flags, mode)),
    opendir: async (p) => {
      const entries = readdirSync(p, { withFileTypes: true });
      let idx = 0;
      return {
        path: toPathStr(p),
        async read() { return idx < entries.length ? entries[idx++] : null; },
        readSync() { return idx < entries.length ? entries[idx++] : null; },
        async close() { idx = entries.length; },
        closeSync() { idx = entries.length; },
        async *[Symbol.asyncIterator]() { while (idx < entries.length) yield entries[idx++]; },
      };
    },
  };

  function wrapCb(asyncFn) {
    return function wrappedFsCb(...args) {
      const cb = args.pop();
      if (typeof cb !== 'function') throw new TypeError('Callback must be a function');
      asyncFn(...args).then((res) => cb(null, res), (err) => cb(err));
    };
  }

  const fsModule = {
    constants: fsConstants,
    Stats,
    Dirent,
    promises: fsPromises,
    readFileSync, writeFileSync, appendFileSync,
    statSync, lstatSync, fstatSync, existsSync, accessSync,
    readdirSync, mkdirSync, rmdirSync, rmSync, unlinkSync,
    renameSync, copyFileSync, cpSync, truncateSync, realpathSync, mkdtempSync,
    openSync, closeSync, readSync, writeSync, fsyncSync, fdatasyncSync,
    createReadStream, createWriteStream,
    readFile: wrapCb(fsPromises.readFile),
    writeFile: wrapCb(fsPromises.writeFile),
    appendFile: wrapCb(fsPromises.appendFile),
    stat: wrapCb(fsPromises.stat),
    lstat: wrapCb(fsPromises.lstat),
    access: wrapCb(fsPromises.access),
    readdir: wrapCb(fsPromises.readdir),
    mkdir: wrapCb(fsPromises.mkdir),
    rmdir: wrapCb(fsPromises.rmdir),
    rm: wrapCb(fsPromises.rm),
    unlink: wrapCb(fsPromises.unlink),
    rename: wrapCb(fsPromises.rename),
    copyFile: wrapCb(fsPromises.copyFile),
    cp: wrapCb(fsPromises.cp),
    truncate: wrapCb(fsPromises.truncate),
    realpath: wrapCb(fsPromises.realpath),
    mkdtemp: wrapCb(fsPromises.mkdtemp),
    open: (p, flags, mode, cb) => {
      if (typeof flags === 'function') { cb = flags; flags = 'r'; mode = 0o666; }
      else if (typeof mode === 'function') { cb = mode; mode = 0o666; }
      g.process.nextTick(() => {
        try { cb(null, openSync(p, flags, mode)); } catch (e) { cb(e); }
      });
    },
    close: (fd, cb) => g.process.nextTick(() => {
      try { closeSync(fd); if (cb) cb(null); } catch (e) { if (cb) cb(e); }
    }),
    read: (fd, buf, offset, len, pos, cb) => g.process.nextTick(() => {
      try { const n = readSync(fd, buf, offset, len, pos); cb(null, n, buf); } catch (e) { cb(e); }
    }),
    write: (fd, buf, offset, len, pos, cb) => {
      if (typeof offset === 'function') { cb = offset; offset = 0; len = undefined; pos = null; }
      else if (typeof len === 'function') { cb = len; len = undefined; pos = null; }
      else if (typeof pos === 'function') { cb = pos; pos = null; }
      g.process.nextTick(() => {
        try { const n = writeSync(fd, buf, offset, len, pos); cb(null, n, buf); } catch (e) { cb(e); }
      });
    },
  };
  internal.registerBuiltin('fs', () => fsModule);
  internal.registerBuiltin('fs/promises', () => fsPromises);
});
