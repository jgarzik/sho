(function bootstrapNodeGlobals(b) {
  'use strict';

  const g = globalThis;
  const boot = b.bootConfig();

  // Bundle IDs must match `wasm/js/src/node/mod.rs::ensure_bundle_loaded`.
  const BUNDLE_WEB_CORE = 1;
  const BUNDLE_WEB_EXTRA = 2;
  const BUNDLE_PATH = 3;
  const BUNDLE_FS = 4;
  const BUNDLE_STREAM = 5;
  const BUNDLE_UTIL_ASSERT = 6;
  const BUNDLE_MISC_T1 = 7;
  const BUNDLE_CRYPTO_ZLIB = 8;
  const BUNDLE_NET_DNS = 9;
  const BUNDLE_TLS_HTTP = 10;
  const BUNDLE_PROC = 11;
  const BUNDLE_WORKER_VM_TEST = 12;

  const MODULE_BUNDLES = Object.assign(Object.create(null), {
    path: BUNDLE_PATH,
    'path/posix': BUNDLE_PATH,
    'path/win32': BUNDLE_PATH,
    fs: BUNDLE_FS,
    'fs/promises': BUNDLE_FS,
    stream: BUNDLE_STREAM,
    'stream/consumers': BUNDLE_STREAM,
    'stream/promises': BUNDLE_STREAM,
    'stream/web': BUNDLE_STREAM,
    events: BUNDLE_UTIL_ASSERT,
    assert: BUNDLE_UTIL_ASSERT,
    'assert/strict': BUNDLE_UTIL_ASSERT,
    util: BUNDLE_UTIL_ASSERT,
    'util/types': BUNDLE_UTIL_ASSERT,
    os: BUNDLE_MISC_T1,
    querystring: BUNDLE_MISC_T1,
    url: BUNDLE_MISC_T1,
    string_decoder: BUNDLE_MISC_T1,
    timers: BUNDLE_MISC_T1,
    'timers/promises': BUNDLE_MISC_T1,
    crypto: BUNDLE_CRYPTO_ZLIB,
    zlib: BUNDLE_CRYPTO_ZLIB,
    dns: BUNDLE_NET_DNS,
    'dns/promises': BUNDLE_NET_DNS,
    net: BUNDLE_NET_DNS,
    tls: BUNDLE_TLS_HTTP,
    http: BUNDLE_TLS_HTTP,
    https: BUNDLE_TLS_HTTP,
    child_process: BUNDLE_PROC,
    worker_threads: BUNDLE_WORKER_VM_TEST,
    vm: BUNDLE_WORKER_VM_TEST,
    test: BUNDLE_WORKER_VM_TEST,
  });

  // Internal shared registry for per-module lazy built-ins.
  const builtinFactories = Object.create(null);
  const builtinCache = Object.create(null);
  const internal = Object.create(null);
  internal.binding = b;
  internal.boot = boot;
  internal.makeRingError = function makeRingError(status, syscall, osErrno) {
    const map = {
      [-1]: ['EACCES', 'permission denied'],
      [-2]: ['EBADF', 'bad file descriptor'],
      [-3]: ['EFAULT', 'bad address'],
      [-4]: ['EMFILE', 'resource limit exceeded'],
      [-5]: ['ERANGE', 'buffer too small'],
      [-6]: ['EINVAL', 'invalid argument'],
      [-7]: ['ECANCELED', 'operation canceled'],
      [-8]: ['ENOENT', 'no such file or directory'],
      [-10]: ['EIO', 'i/o error'],
      1: ['EPERM', 'operation not permitted'],
      2: ['ENOENT', 'no such file or directory'],
      4: ['EINTR', 'interrupted system call'],
      5: ['EIO', 'i/o error'],
      9: ['EBADF', 'bad file descriptor'],
      11: ['EAGAIN', 'resource temporarily unavailable'],
      12: ['ENOMEM', 'not enough memory'],
      13: ['EACCES', 'permission denied'],
      14: ['EFAULT', 'bad address'],
      17: ['EEXIST', 'file already exists'],
      18: ['EXDEV', 'cross-device link not permitted'],
      20: ['ENOTDIR', 'not a directory'],
      21: ['EISDIR', 'illegal operation on a directory'],
      22: ['EINVAL', 'invalid argument'],
      24: ['EMFILE', 'too many open files'],
      28: ['ENOSPC', 'no space left on device'],
      32: ['EPIPE', 'broken pipe'],
      36: ['ENAMETOOLONG', 'name too long'],
      39: ['ENOTEMPTY', 'directory not empty'],
      40: ['ELOOP', 'too many symbolic links encountered'],
      98: ['EADDRINUSE', 'address already in use'],
      99: ['EADDRNOTAVAIL', 'address not available'],
      103: ['ECONNABORTED', 'software caused connection abort'],
      104: ['ECONNRESET', 'connection reset by peer'],
      107: ['ENOTCONN', 'socket is not connected'],
      110: ['ETIMEDOUT', 'connection timed out'],
      111: ['ECONNREFUSED', 'connection refused'],
      113: ['EHOSTUNREACH', 'host is unreachable'],
      125: ['ECANCELED', 'operation canceled'],
    };
    const key = typeof osErrno === 'number' && osErrno > 0 ? osErrno : status;
    const [code, desc] = map[key] || map[status] || ['EIO', 'i/o error'];
    const err = new Error(`${code}: ${desc}, ${syscall}`);
    err.code = code;
    err.errno = key;
    err.syscall = syscall;
    return err;
  };
  internal.registerBuiltin = function registerBuiltin(name, factory) {
    builtinFactories[name] = factory;
  };
  internal.loadBuiltin = function loadBuiltin(name) {
    const bare = name.startsWith('node:') ? name.slice(5) : name;
    if (Object.prototype.hasOwnProperty.call(builtinCache, bare)) {
      return builtinCache[bare];
    }
    const bundleId = MODULE_BUNDLES[bare];
    if (bundleId !== undefined) b.ensureBundleLoaded(bundleId);
    const factory = builtinFactories[bare];
    if (!factory) {
      const err = new Error(`No such built-in module: node:${bare}`);
      err.code = 'ERR_UNKNOWN_BUILTIN_MODULE';
      throw err;
    }
    const mod = factory(b, internal);
    builtinCache[bare] = mod;
    return mod;
  };
  internal.hasBuiltin = function hasBuiltin(name) {
    const bare = name.startsWith('node:') ? name.slice(5) : name;
    return Object.prototype.hasOwnProperty.call(builtinFactories, bare)
      || MODULE_BUNDLES[bare] !== undefined;
  };
  internal.builtinNames = function builtinNames() {
    const all = new Set([...Object.keys(builtinFactories), ...Object.keys(MODULE_BUNDLES)]);
    return Array.from(all).sort();
  };

  // -------------------------------------------------------------------------
  // EventEmitter (shared by process, streams, net, http, workers, node:events)
  // -------------------------------------------------------------------------
  class EventEmitter {
    constructor() {
      this._events = Object.create(null);
      this._maxListeners = undefined;
    }
    setMaxListeners(n) {
      this._maxListeners = n;
      return this;
    }
    getMaxListeners() {
      return this._maxListeners === undefined ? EventEmitter.defaultMaxListeners : this._maxListeners;
    }
    on(type, listener) {
      return this.addListener(type, listener);
    }
    addListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      if (!this._events) this._events = Object.create(null);
      if (this._events.newListener) this.emit('newListener', type, listener.listener || listener);
      const list = this._events[type];
      if (!list) this._events[type] = [listener];
      else list.push(listener);
      return this;
    }
    prependListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      if (!this._events) this._events = Object.create(null);
      if (this._events.newListener) this.emit('newListener', type, listener.listener || listener);
      const list = this._events[type];
      if (!list) this._events[type] = [listener];
      else list.unshift(listener);
      return this;
    }
    once(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      const wrapped = (...args) => {
        this.removeListener(type, wrapped);
        return listener.apply(this, args);
      };
      wrapped.listener = listener;
      return this.on(type, wrapped);
    }
    prependOnceListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      const wrapped = (...args) => {
        this.removeListener(type, wrapped);
        return listener.apply(this, args);
      };
      wrapped.listener = listener;
      return this.prependListener(type, wrapped);
    }
    off(type, listener) {
      return this.removeListener(type, listener);
    }
    removeListener(type, listener) {
      if (!this._events || !this._events[type]) return this;
      const list = this._events[type];
      for (let i = list.length - 1; i >= 0; i--) {
        if (list[i] === listener || list[i].listener === listener) {
          list.splice(i, 1);
          if (list.length === 0) delete this._events[type];
          if (this._events.removeListener) this.emit('removeListener', type, listener);
          break;
        }
      }
      return this;
    }
    removeAllListeners(type) {
      if (!this._events) return this;
      if (type === undefined) {
        this._events = Object.create(null);
      } else {
        delete this._events[type];
      }
      return this;
    }
    listeners(type) {
      if (!this._events || !this._events[type]) return [];
      return this._events[type].map((fn) => fn.listener || fn);
    }
    rawListeners(type) {
      if (!this._events || !this._events[type]) return [];
      return this._events[type].slice();
    }
    listenerCount(type) {
      if (!this._events || !this._events[type]) return 0;
      return this._events[type].length;
    }
    eventNames() {
      if (!this._events) return [];
      return Reflect.ownKeys(this._events);
    }
    emit(type, ...args) {
      if (!this._events) this._events = Object.create(null);
      const list = this._events[type];
      if (!list || list.length === 0) {
        if (type === 'error') {
          const err = args[0];
          if (err instanceof Error) throw err;
          throw new Error(`Unhandled error.${err !== undefined ? ` (${String(err)})` : ''}`);
        }
        return false;
      }
      const copy = list.slice();
      for (let i = 0; i < copy.length; i++) {
        copy[i].apply(this, args);
      }
      return true;
    }
  }
  EventEmitter.defaultMaxListeners = 10;
  EventEmitter.EventEmitter = EventEmitter;
  internal.EventEmitter = EventEmitter;

  // -------------------------------------------------------------------------
  // Buffer (subclass of Uint8Array with full Node.js API)
  // -------------------------------------------------------------------------
  const VALID_ENCODINGS = new Set([
    'utf8', 'utf-8', 'hex', 'base64', 'base64url',
    'latin1', 'binary', 'ascii', 'utf16le', 'utf-16le', 'ucs2', 'ucs-2',
  ]);

  function makeBufFromBytes(u8) {
    const out = new Buffer(u8.byteLength);
    out.set(u8);
    return out;
  }

  class Buffer extends Uint8Array {
    constructor(arg, encodingOrOffset, length) {
      if (typeof arg === 'number') {
        super(arg);
      } else if (typeof arg === 'string') {
        const bytes = b.encodeString(arg, encodingOrOffset || 'utf8');
        super(bytes);
      } else if (arg instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && arg instanceof SharedArrayBuffer)) {
        if (length !== undefined) super(arg, encodingOrOffset || 0, length);
        else if (encodingOrOffset !== undefined) super(arg, encodingOrOffset);
        else super(arg);
      } else if (ArrayBuffer.isView(arg)) {
        super(new Uint8Array(arg.buffer, arg.byteOffset, arg.byteLength));
      } else if (arg && typeof arg === 'object' && arg.type === 'Buffer' && Array.isArray(arg.data)) {
        super(arg.data);
      } else if (arg !== undefined && arg !== null) {
        super(arg);
      } else {
        super(0);
      }
    }

    static isBuffer(obj) {
      return obj instanceof Buffer;
    }

    static isEncoding(enc) {
      return typeof enc === 'string' && VALID_ENCODINGS.has(enc.toLowerCase());
    }

    static alloc(size, fill, encoding) {
      if (typeof size !== 'number' || size < 0 || !Number.isFinite(size)) {
        throw new RangeError('The value of "size" is out of range');
      }
      const buf = new Buffer(size | 0);
      if (fill !== undefined && size > 0) {
        buf.fill(fill, 0, buf.length, encoding);
      }
      return buf;
    }

    static allocUnsafe(size) {
      return Buffer.alloc(size);
    }

    static allocUnsafeSlow(size) {
      return Buffer.alloc(size);
    }

    static from(value, encodingOrOffset, length) {
      if (typeof value === 'string') {
        const u8 = b.encodeString(value, encodingOrOffset || 'utf8');
        return new Buffer(u8.buffer, u8.byteOffset, u8.byteLength);
      }
      if (value instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer)) {
        const off = encodingOrOffset || 0;
        const len = length !== undefined ? length : value.byteLength - off;
        return new Buffer(value, off, len);
      }
      if (ArrayBuffer.isView(value)) {
        const view = new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
        return makeBufFromBytes(view);
      }
      if (value && typeof value === 'object' && value.type === 'Buffer' && Array.isArray(value.data)) {
        const out = new Buffer(value.data.length);
        for (let i = 0; i < value.data.length; i++) out[i] = value.data[i] & 0xff;
        return out;
      }
      if (Array.isArray(value) || (value && typeof value === 'object' && typeof value.length === 'number')) {
        const out = new Buffer(value.length | 0);
        for (let i = 0; i < out.length; i++) out[i] = value[i] & 0xff;
        return out;
      }
      if (value && typeof value === 'object' && typeof value[Symbol.toPrimitive] === 'function') {
        const prim = value[Symbol.toPrimitive]('string');
        if (typeof prim === 'string') return Buffer.from(prim, encodingOrOffset);
      }
      throw new TypeError('The first argument must be of type string or an instance of Buffer, ArrayBuffer, or Array');
    }

    static byteLength(string, encoding) {
      if (typeof string === 'string') {
        return b.encodeString(string, encoding || 'utf8').byteLength;
      }
      if (ArrayBuffer.isView(string)) return string.byteLength;
      if (string instanceof ArrayBuffer) return string.byteLength;
      if (typeof SharedArrayBuffer !== 'undefined' && string instanceof SharedArrayBuffer) return string.byteLength;
      throw new TypeError('The "string" argument must be of type string or an instance of Buffer or ArrayBuffer');
    }

    static concat(list, totalLength) {
      if (!Array.isArray(list)) throw new TypeError('The "list" argument must be an instance of Array');
      let len = 0;
      if (totalLength === undefined) {
        for (let i = 0; i < list.length; i++) len += list[i].byteLength;
      } else {
        len = totalLength | 0;
      }
      const out = new Buffer(len);
      let pos = 0;
      for (let i = 0; i < list.length && pos < len; i++) {
        const item = list[i];
        const view = item instanceof Uint8Array
          ? item
          : new Uint8Array(item.buffer, item.byteOffset, item.byteLength);
        const take = Math.min(view.length, len - pos);
        out.set(take === view.length ? view : view.subarray(0, take), pos);
        pos += take;
      }
      return out;
    }

    static compare(a, b2) {
      if (!(a instanceof Uint8Array) || !(b2 instanceof Uint8Array)) {
        throw new TypeError('Arguments must be Buffer or Uint8Array');
      }
      if (a === b2) return 0;
      const len = Math.min(a.length, b2.length);
      for (let i = 0; i < len; i++) {
        if (a[i] !== b2[i]) return a[i] < b2[i] ? -1 : 1;
      }
      return a.length === b2.length ? 0 : (a.length < b2.length ? -1 : 1);
    }

    toString(encoding, start, end) {
      const s = start === undefined ? 0 : Math.max(0, start | 0);
      const e = end === undefined ? this.length : Math.min(this.length, end | 0);
      if (s >= e) return '';
      return b.decodeBytes(this, s, e, encoding || 'utf8');
    }

    write(string, offset, length, encoding) {
      if (typeof offset === 'string') {
        encoding = offset;
        offset = 0;
        length = this.length;
      } else if (typeof length === 'string') {
        encoding = length;
        length = this.length - (offset || 0);
      }
      const off = Math.max(0, (offset || 0) | 0);
      const maxLen = Math.min(this.length - off, length === undefined ? this.length - off : (length | 0));
      if (maxLen <= 0) return 0;
      const bytes = b.encodeString(String(string), encoding || 'utf8');
      const n = Math.min(bytes.length, maxLen);
      for (let i = 0; i < n; i++) this[off + i] = bytes[i];
      return n;
    }

    subarray(start, end) {
      const sub = super.subarray(start, end);
      Object.setPrototypeOf(sub, Buffer.prototype);
      return sub;
    }

    slice(start, end) {
      return this.subarray(start, end);
    }

    copy(target, targetStart, sourceStart, sourceEnd) {
      const ts = Math.max(0, (targetStart || 0) | 0);
      const ss = Math.max(0, (sourceStart || 0) | 0);
      const se = sourceEnd === undefined ? this.length : Math.min(this.length, sourceEnd | 0);
      if (ss >= se || ts >= target.length) return 0;
      const n = Math.min(se - ss, target.length - ts);
      target.set(this.subarray(ss, ss + n), ts);
      return n;
    }

    fill(val, offset, end, encoding) {
      if (typeof offset === 'string') {
        encoding = offset;
        offset = 0;
        end = this.length;
      } else if (typeof end === 'string') {
        encoding = end;
        end = this.length;
      }
      const start = Math.max(0, (offset || 0) | 0);
      const stop = end === undefined ? this.length : Math.min(this.length, end | 0);
      if (start >= stop) return this;
      if (typeof val === 'number') {
        super.fill(val & 0xff, start, stop);
        return this;
      }
      const pat = typeof val === 'string'
        ? b.encodeString(val, encoding || 'utf8')
        : (val instanceof Uint8Array ? val : new Uint8Array([val & 0xff]));
      if (pat.length === 0) {
        super.fill(0, start, stop);
        return this;
      }
      for (let i = start; i < stop; i++) {
        this[i] = pat[(i - start) % pat.length];
      }
      return this;
    }

    equals(other) {
      return Buffer.compare(this, other) === 0;
    }

    compare(target, targetStart, targetEnd, sourceStart, sourceEnd) {
      const ts = targetStart || 0;
      const te = targetEnd === undefined ? target.length : targetEnd;
      const ss = sourceStart || 0;
      const se = sourceEnd === undefined ? this.length : sourceEnd;
      return Buffer.compare(this.subarray(ss, se), target.subarray(ts, te));
    }

    indexOf(val, byteOffset, encoding) {
      if (typeof byteOffset === 'string') {
        encoding = byteOffset;
        byteOffset = 0;
      }
      let start = byteOffset === undefined ? 0 : (byteOffset | 0);
      if (start < 0) start = Math.max(0, this.length + start);
      if (typeof val === 'number') {
        const needle = val & 0xff;
        for (let i = start; i < this.length; i++) if (this[i] === needle) return i;
        return -1;
      }
      const pat = typeof val === 'string' ? b.encodeString(val, encoding || 'utf8') : val;
      if (pat.length === 0) return Math.min(start, this.length);
      if (pat.length > this.length) return -1;
      outer: for (let i = start; i <= this.length - pat.length; i++) {
        for (let j = 0; j < pat.length; j++) {
          if (this[i + j] !== pat[j]) continue outer;
        }
        return i;
      }
      return -1;
    }

    lastIndexOf(val, byteOffset, encoding) {
      if (typeof byteOffset === 'string') {
        encoding = byteOffset;
        byteOffset = this.length - 1;
      }
      let start = byteOffset === undefined ? this.length - 1 : (byteOffset | 0);
      if (start < 0) start = this.length + start;
      if (start < 0) return -1;
      if (typeof val === 'number') {
        const needle = val & 0xff;
        for (let i = Math.min(start, this.length - 1); i >= 0; i--) if (this[i] === needle) return i;
        return -1;
      }
      const pat = typeof val === 'string' ? b.encodeString(val, encoding || 'utf8') : val;
      if (pat.length === 0) return Math.min(start, this.length);
      outer: for (let i = Math.min(start, this.length - pat.length); i >= 0; i--) {
        for (let j = 0; j < pat.length; j++) {
          if (this[i + j] !== pat[j]) continue outer;
        }
        return i;
      }
      return -1;
    }

    includes(val, byteOffset, encoding) {
      return this.indexOf(val, byteOffset, encoding) !== -1;
    }

    swap16() {
      if (this.length % 2 !== 0) throw new RangeError('Buffer size must be a multiple of 16-bits');
      for (let i = 0; i < this.length; i += 2) {
        const t = this[i]; this[i] = this[i + 1]; this[i + 1] = t;
      }
      return this;
    }

    swap32() {
      if (this.length % 4 !== 0) throw new RangeError('Buffer size must be a multiple of 32-bits');
      for (let i = 0; i < this.length; i += 4) {
        const a0 = this[i], a1 = this[i + 1];
        this[i] = this[i + 3]; this[i + 1] = this[i + 2];
        this[i + 2] = a1; this[i + 3] = a0;
      }
      return this;
    }

    swap64() {
      if (this.length % 8 !== 0) throw new RangeError('Buffer size must be a multiple of 64-bits');
      for (let i = 0; i < this.length; i += 8) {
        for (let j = 0; j < 4; j++) {
          const t = this[i + j];
          this[i + j] = this[i + 7 - j];
          this[i + 7 - j] = t;
        }
      }
      return this;
    }

    toJSON() {
      return { type: 'Buffer', data: Array.from(this) };
    }

    _dv() {
      return new DataView(this.buffer, this.byteOffset, this.byteLength);
    }

    readUInt8(off = 0) { return this[off]; }
    readInt8(off = 0) { return this._dv().getInt8(off); }
    readUInt16LE(off = 0) { return this._dv().getUint16(off, true); }
    readUInt16BE(off = 0) { return this._dv().getUint16(off, false); }
    readInt16LE(off = 0) { return this._dv().getInt16(off, true); }
    readInt16BE(off = 0) { return this._dv().getInt16(off, false); }
    readUInt32LE(off = 0) { return this._dv().getUint32(off, true); }
    readUInt32BE(off = 0) { return this._dv().getUint32(off, false); }
    readInt32LE(off = 0) { return this._dv().getInt32(off, true); }
    readInt32BE(off = 0) { return this._dv().getInt32(off, false); }
    readFloatLE(off = 0) { return this._dv().getFloat32(off, true); }
    readFloatBE(off = 0) { return this._dv().getFloat32(off, false); }
    readDoubleLE(off = 0) { return this._dv().getFloat64(off, true); }
    readDoubleBE(off = 0) { return this._dv().getFloat64(off, false); }
    readBigInt64LE(off = 0) { return this._dv().getBigInt64(off, true); }
    readBigInt64BE(off = 0) { return this._dv().getBigInt64(off, false); }
    readBigUInt64LE(off = 0) { return this._dv().getBigUint64(off, true); }
    readBigUInt64BE(off = 0) { return this._dv().getBigUint64(off, false); }

    writeUInt8(v, off = 0) { this[off] = v & 0xff; return off + 1; }
    writeInt8(v, off = 0) { this._dv().setInt8(off, v); return off + 1; }
    writeUInt16LE(v, off = 0) { this._dv().setUint16(off, v, true); return off + 2; }
    writeUInt16BE(v, off = 0) { this._dv().setUint16(off, v, false); return off + 2; }
    writeInt16LE(v, off = 0) { this._dv().setInt16(off, v, true); return off + 2; }
    writeInt16BE(v, off = 0) { this._dv().setInt16(off, v, false); return off + 2; }
    writeUInt32LE(v, off = 0) { this._dv().setUint32(off, v, true); return off + 4; }
    writeUInt32BE(v, off = 0) { this._dv().setUint32(off, v, false); return off + 4; }
    writeInt32LE(v, off = 0) { this._dv().setInt32(off, v, true); return off + 4; }
    writeInt32BE(v, off = 0) { this._dv().setInt32(off, v, false); return off + 4; }
    writeFloatLE(v, off = 0) { this._dv().setFloat32(off, v, true); return off + 4; }
    writeFloatBE(v, off = 0) { this._dv().setFloat32(off, v, false); return off + 4; }
    writeDoubleLE(v, off = 0) { this._dv().setFloat64(off, v, true); return off + 8; }
    writeDoubleBE(v, off = 0) { this._dv().setFloat64(off, v, false); return off + 8; }
    writeBigInt64LE(v, off = 0) { this._dv().setBigInt64(off, BigInt(v), true); return off + 8; }
    writeBigInt64BE(v, off = 0) { this._dv().setBigInt64(off, BigInt(v), false); return off + 8; }
    writeBigUInt64LE(v, off = 0) { this._dv().setBigUint64(off, BigInt(v), true); return off + 8; }
    writeBigUInt64BE(v, off = 0) { this._dv().setBigUint64(off, BigInt(v), false); return off + 8; }
  }
  // Node.js camelCase Uint aliases
  Buffer.prototype.readUint8 = Buffer.prototype.readUInt8;
  Buffer.prototype.readUint16LE = Buffer.prototype.readUInt16LE;
  Buffer.prototype.readUint16BE = Buffer.prototype.readUInt16BE;
  Buffer.prototype.readUint32LE = Buffer.prototype.readUInt32LE;
  Buffer.prototype.readUint32BE = Buffer.prototype.readUInt32BE;
  Buffer.prototype.readBigUint64LE = Buffer.prototype.readBigUInt64LE;
  Buffer.prototype.readBigUint64BE = Buffer.prototype.readBigUInt64BE;
  Buffer.prototype.writeUint8 = Buffer.prototype.writeUInt8;
  Buffer.prototype.writeUint16LE = Buffer.prototype.writeUInt16LE;
  Buffer.prototype.writeUint16BE = Buffer.prototype.writeUInt16BE;
  Buffer.prototype.writeUint32LE = Buffer.prototype.writeUInt32LE;
  Buffer.prototype.writeUint32BE = Buffer.prototype.writeUInt32BE;
  Buffer.prototype.writeBigUint64LE = Buffer.prototype.writeBigUInt64LE;
  Buffer.prototype.writeBigUint64BE = Buffer.prototype.writeBigUInt64BE;
  g.Buffer = Buffer;

  // -------------------------------------------------------------------------
  // process global (backed by HostObject env proxy + shoken capabilities)
  // -------------------------------------------------------------------------
  let osInfoCache = null;
  function getOsInfo() {
    if (!osInfoCache) {
      try {
        osInfoCache = JSON.parse(b.osInfo());
      } catch (_) {
        osInfoCache = { pid: 1, ppid: 0, uid: 1000, gid: 1000, cpus: 1, totalmem: 0, freemem: 0, uptime: 0, hostname: 'localhost' };
      }
    }
    return osInfoCache;
  }
  internal.getOsInfo = getOsInfo;

  function makeStdioWritable(fd) {
    const s = new EventEmitter();
    s.fd = fd;
    s.isTTY = false;
    s.writable = true;
    s.write = function write(chunk, encoding, cb) {
      if (typeof encoding === 'function') {
        cb = encoding;
        encoding = 'utf8';
      }
      const data = typeof chunk === 'string' ? b.encodeString(chunk, encoding || 'utf8') : chunk;
      b.writeStdio(fd, data);
      if (typeof cb === 'function') cb();
      return true;
    };
    s.end = function end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; }
      if (chunk !== undefined) s.write(chunk, encoding);
      if (typeof cb === 'function') cb();
      return s;
    };
    return s;
  }

  function makeStdinReadable() {
    const s = new EventEmitter();
    s.fd = 0;
    s.isTTY = false;
    s.readable = true;
    s.readableEnded = false;
    s.destroyed = false;
    s._encoding = null;
    s._paused = true;
    s._reading = false;
    s._readUd = 0;
    s._refed = false;
    s._buf = [];
    s._ended = false;
    s._pipes = [];

    const formatChunk = (raw) => {
      const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
      return s._encoding ? buf.toString(s._encoding) : buf;
    };

    const emitEnd = () => {
      if (s.readableEnded) return;
      s.readableEnded = true;
      s.readable = false;
      for (const dest of s._pipes) {
        if (typeof dest.end === 'function') dest.end();
      }
      s.emit('end');
    };

    const flushBuf = () => {
      while (!s._paused && s._buf.length > 0) {
        const chunk = s._buf.shift();
        for (const dest of s._pipes) {
          if (typeof dest.write === 'function') dest.write(chunk);
        }
        s.emit('data', chunk);
      }
      if (s._ended && s._buf.length === 0 && !s._paused) {
        emitEnd();
      }
    };

    const pump = () => {
      if (s._reading || s._ended || s.destroyed || s._paused) return;
      const handle = boot.stdinHandle || 0;
      if (!handle) {
        s._ended = true;
        g.process.nextTick(emitEnd);
        return;
      }
      s._reading = true;
      s._readUd = b.fsReadAsync(handle, 65536, null, (status, data) => {
        s._reading = false;
        s._readUd = 0;
        if (s.destroyed) return;
        if (status < 0) {
          if (status === -7) return; // canceled
          const err = new Error(`EIO: stdin read error (${status})`);
          err.code = 'EIO';
          s.emit('error', err);
          s._ended = true;
          emitEnd();
          return;
        }
        if (status === 0) {
          s._ended = true;
          flushBuf();
          return;
        }
        s._buf.push(formatChunk(data));
        flushBuf();
        if (!s._paused && !s._ended && !s.destroyed) pump();
      }, s._refed);
    };

    s.setEncoding = function setEncoding(enc) { s._encoding = enc; return s; };
    s.ref = function ref() {
      s._refed = true;
      if (s._readUd) b.ioSetRef(s._readUd, true);
      return s;
    };
    s.unref = function unref() {
      s._refed = false;
      if (s._readUd) b.ioSetRef(s._readUd, false);
      return s;
    };
    s.resume = function resume() {
      s._paused = false;
      s._refed = true;
      if (s._readUd) b.ioSetRef(s._readUd, true);
      g.process.nextTick(() => { flushBuf(); pump(); });
      return s;
    };
    s.pause = function pause() {
      s._paused = true;
      if (s._readUd) b.ioSetRef(s._readUd, false);
      return s;
    };
    s.pipe = function pipe(dest) {
      s._pipes.push(dest);
      s.resume();
      return dest;
    };
    s.destroy = function destroy(err) {
      if (s.destroyed) return s;
      s.destroyed = true;
      s.readable = false;
      if (s._readUd) { const ud = s._readUd; s._readUd = 0; b.ioCancel(ud); }
      if (err) g.process.nextTick(() => s.emit('error', err));
      g.process.nextTick(() => s.emit('close'));
      return s;
    };
    s.read = function read(size) {
      if (s._buf.length > 0) return s._buf.shift();
      const chunk = b.readStdinSync(size || 65536);
      if (!chunk || chunk.length === 0) return null;
      return formatChunk(chunk);
    };
    const origAddListener = EventEmitter.prototype.addListener.bind(s);
    s.addListener = function addListener(type, listener) {
      origAddListener(type, listener);
      if (type === 'data') s.resume();
      return s;
    };
    s.on = s.addListener;
    s[Symbol.asyncIterator] = async function* stdinAsyncIterator() {
      const queue = [];
      let done = false;
      let err = null;
      let notify = null;
      const wake = () => { if (notify) { const fn = notify; notify = null; fn(); } };
      const onData = (chunk) => { queue.push(chunk); wake(); };
      const onEnd = () => { done = true; wake(); };
      const onErr = (e) => { err = e; done = true; wake(); };
      s.on('data', onData);
      s.once('end', onEnd);
      s.once('error', onErr);
      try {
        while (true) {
          if (queue.length > 0) { yield queue.shift(); continue; }
          if (err) throw err;
          if (done) return;
          await new Promise((res) => { notify = res; });
        }
      } finally {
        s.off('data', onData);
        s.off('end', onEnd);
        s.off('error', onErr);
      }
    };
    return s;
  }

  const proc = new EventEmitter();
  const argvList = b.argv();
  proc.argv = argvList;
  proc.argv0 = argvList[0] || 'shojs';
  proc.execPath = argvList[0] || 'shojs';
  proc.execArgv = [];
  proc.env = b.createEnvProxy();
  proc.platform = 'linux';
  proc.arch = 'x64';
  proc.version = 'v22.0.0';
  proc.versions = { node: '22.0.0', shojs: '0.1.0', v8: '0.0.0', modules: '127' };
  proc.release = { name: 'node' };
  proc.stdout = makeStdioWritable(1);
  proc.stderr = makeStdioWritable(2);
  proc.stdin = makeStdinReadable();
  Object.defineProperty(proc, 'pid', {
    enumerable: true,
    get() { return getOsInfo().pid || 1; },
  });
  Object.defineProperty(proc, 'ppid', {
    enumerable: true,
    get() { return getOsInfo().ppid || 0; },
  });
  Object.defineProperty(proc, 'exitCode', {
    enumerable: true,
    configurable: true,
    get() { return b.getExitCode(); },
    set(v) { b.setExitCode(v); },
  });
  proc.cwd = function cwd() { return b.cwd(); };
  proc.chdir = function chdir(dir) { b.chdir(String(dir)); };
  proc.nextTick = function nextTick(cb, ...args) { b.nextTick(cb, ...args); };
  proc.exit = function exit(code) {
    const finalCode = code === undefined ? (b.getExitCode() ?? 0) : (code | 0);
    proc.emit('exit', finalCode);
    b.exit(finalCode);
  };
  proc.uptime = function uptime() { return b.perfNow() / 1000; };
  proc.memoryUsage = function memoryUsage() {
    const rss = getOsInfo().rss || 0;
    return { rss, heapTotal: 0, heapUsed: 0, external: 0, arrayBuffers: 0 };
  };
  proc.memoryUsage.rss = function rss() { return getOsInfo().rss || 0; };
  proc.hrtime = function hrtime(prev) {
    const ns = b.hrtimeNs();
    let sec = Number(ns / 1000000000n);
    let rem = Number(ns % 1000000000n);
    if (Array.isArray(prev)) {
      sec -= prev[0];
      rem -= prev[1];
      if (rem < 0) { sec -= 1; rem += 1e9; }
    }
    return [sec, rem];
  };
  proc.hrtime.bigint = function hrtimeBigInt() { return b.hrtimeNs(); };
  proc.umask = function umask() { return 0o022; };
  proc.emitWarning = function emitWarning(warning) {
    proc.stderr.write(`Warning: ${warning instanceof Error ? warning.message : String(warning)}\n`);
  };
  g.process = proc;
  g.global = g;

  // -------------------------------------------------------------------------
  // Timers & Microtasks (Node handle objects with .ref()/.unref()/.refresh())
  // -------------------------------------------------------------------------
  class Timeout {
    constructor(id, cb, delay, isInterval, args) {
      this._id = id;
      this._cb = cb;
      this._delay = delay;
      this._isInterval = isInterval;
      this._args = args;
      this._refed = true;
    }
    ref() { this._refed = true; b.setTimerRef(this._id, true); return this; }
    unref() { this._refed = false; b.setTimerRef(this._id, false); return this; }
    hasRef() { return this._refed; }
    refresh() {
      b.clearTimer(this._id);
      this._id = b.setTimer(this._cb, this._delay, this._isInterval, this._args);
      if (!this._refed) b.setTimerRef(this._id, false);
      return this;
    }
    [Symbol.toPrimitive]() { return this._id; }
  }

  class Immediate {
    constructor(id) {
      this._id = id;
      this._refed = true;
    }
    ref() { this._refed = true; b.setImmediateRef(this._id, true); return this; }
    unref() { this._refed = false; b.setImmediateRef(this._id, false); return this; }
    hasRef() { return this._refed; }
    [Symbol.toPrimitive]() { return this._id; }
  }

  const kPromisifyCustom = Symbol.for('nodejs.util.promisify.custom');
  g.setTimeout = function setTimeout(cb, delay, ...args) {
    const ms = Number(delay) || 0;
    const id = b.setTimer(cb, ms, false, args);
    return new Timeout(id, cb, ms, false, args);
  };
  g.setTimeout[kPromisifyCustom] = (delay, value) => new Promise((resolve) => {
    g.setTimeout(() => resolve(value), delay);
  });
  g.setInterval = function setInterval(cb, delay, ...args) {
    const ms = Number(delay) || 1;
    const id = b.setTimer(cb, ms, true, args);
    return new Timeout(id, cb, ms, true, args);
  };
  g.clearTimeout = function clearTimeout(handle) {
    if (handle == null) return;
    const id = typeof handle === 'object' ? handle._id : Number(handle);
    if (id) b.clearTimer(id);
  };
  g.clearInterval = g.clearTimeout;
  g.setImmediate = function setImmediate(cb, ...args) {
    const id = b.setImmediate(cb, args);
    return new Immediate(id);
  };
  g.setImmediate[kPromisifyCustom] = (value) => new Promise((resolve) => {
    g.setImmediate(() => resolve(value));
  });
  g.clearImmediate = function clearImmediate(handle) {
    if (handle == null) return;
    const id = typeof handle === 'object' ? handle._id : Number(handle);
    if (id) b.clearImmediate(id);
  };
  g.queueMicrotask = function queueMicrotask(cb) {
    b.queueMicrotask(cb);
  };

  // -------------------------------------------------------------------------
  // Formatting & full `console`
  // -------------------------------------------------------------------------
  function inspectValue(val, depth = 2, seen = new Set()) {
    if (val === null) return 'null';
    const t = typeof val;
    if (t === 'undefined') return 'undefined';
    if (t === 'boolean' || t === 'number') return Object.is(val, -0) ? '-0' : String(val);
    if (t === 'bigint') return `${val}n`;
    if (t === 'symbol') return val.toString();
    if (t === 'string') return depth < 0 ? val : `'${val.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'`;
    if (t === 'function') return `[Function: ${val.name || '(anonymous)'}]`;
    if (val instanceof Error) return val.stack || `${val.name}: ${val.message}`;
    if (val instanceof Date) return Number.isNaN(val.getTime()) ? 'Invalid Date' : val.toISOString();
    if (val instanceof RegExp) return val.toString();
    if (Buffer.isBuffer(val)) {
      const hex = [];
      const lim = Math.min(val.length, 50);
      for (let i = 0; i < lim; i++) hex.push(val[i].toString(16).padStart(2, '0'));
      const more = val.length > 50 ? ` ... ${val.length - 50} more bytes` : '';
      return `<Buffer ${hex.join(' ')}${more}>`;
    }
    if (seen.has(val)) return '[Circular]';
    if (depth < 0) return Array.isArray(val) ? '[Array]' : '[Object]';
    seen.add(val);
    try {
      if (Array.isArray(val)) {
        const items = val.map((x) => inspectValue(x, depth - 1, seen));
        return `[ ${items.join(', ')} ]`;
      }
      if (val instanceof Map) {
        const items = [];
        for (const [k, v] of val) items.push(`${inspectValue(k, depth - 1, seen)} => ${inspectValue(v, depth - 1, seen)}`);
        return `Map(${val.size}) { ${items.join(', ')} }`;
      }
      if (val instanceof Set) {
        const items = [];
        for (const v of val) items.push(inspectValue(v, depth - 1, seen));
        return `Set(${val.size}) { ${items.join(', ')} }`;
      }
      const keys = Object.keys(val);
      if (keys.length === 0) return '{}';
      const parts = keys.map((k) => `${/^[A-Za-z_$][\w$]*$/.test(k) ? k : inspectValue(k, 0, seen)}: ${inspectValue(val[k], depth - 1, seen)}`);
      return `{ ${parts.join(', ')} }`;
    } finally {
      seen.delete(val);
    }
  }

  function formatArgs(args) {
    if (args.length === 0) return '';
    const first = args[0];
    let idx = 1;
    let out = '';
    if (typeof first === 'string' && args.length > 1 && first.includes('%')) {
      out = first.replace(/%[sdifjoO%]/g, (m) => {
        if (m === '%%') return '%';
        if (idx >= args.length) return m;
        const a = args[idx++];
        switch (m) {
          case '%s': return String(a);
          case '%d': return String(Number(a));
          case '%i': return String(parseInt(a, 10));
          case '%f': return String(parseFloat(a));
          case '%j': try { return JSON.stringify(a); } catch (_) { return '[Circular]'; }
          case '%o':
          case '%O': return inspectValue(a, 2);
          default: return m;
        }
      });
    } else {
      out = typeof first === 'string' ? first : inspectValue(first, 2);
    }
    while (idx < args.length) {
      const a = args[idx++];
      out += ' ' + (typeof a === 'string' ? a : inspectValue(a, 2));
    }
    return out;
  }
  internal.inspectValue = inspectValue;
  internal.formatArgs = formatArgs;

  class Console {
    constructor(stdout, stderr) {
      this._stdout = stdout || proc.stdout;
      this._stderr = stderr || stdout || proc.stderr;
      this._timers = new Map();
      this._counts = new Map();
      this._indent = 0;
    }
    _write(stream, text) {
      const pad = this._indent > 0 ? '  '.repeat(this._indent) : '';
      stream.write(pad + text + '\n');
    }
    log(...args) { this._write(this._stdout, formatArgs(args)); }
    info(...args) { this._write(this._stdout, formatArgs(args)); }
    debug(...args) { this._write(this._stdout, formatArgs(args)); }
    warn(...args) { this._write(this._stderr, formatArgs(args)); }
    error(...args) { this._write(this._stderr, formatArgs(args)); }
    dir(obj, opts) { this._write(this._stdout, inspectValue(obj, opts && opts.depth !== undefined ? opts.depth : 2)); }
    table(data) { this._write(this._stdout, inspectValue(data, 2)); }
    assert(cond, ...args) {
      if (!cond) {
        const msg = args.length ? `Assertion failed: ${formatArgs(args)}` : 'Assertion failed';
        this._write(this._stderr, msg);
      }
    }
    time(label = 'default') {
      this._timers.set(String(label), b.perfNow());
    }
    timeLog(label = 'default', ...args) {
      const key = String(label);
      const start = this._timers.get(key);
      if (start === undefined) return;
      const elapsed = (b.perfNow() - start).toFixed(3);
      const extra = args.length ? ` ${formatArgs(args)}` : '';
      this._write(this._stdout, `${key}: ${elapsed}ms${extra}`);
    }
    timeEnd(label = 'default') {
      const key = String(label);
      const start = this._timers.get(key);
      if (start === undefined) return;
      this._timers.delete(key);
      this._write(this._stdout, `${key}: ${(b.perfNow() - start).toFixed(3)}ms`);
    }
    count(label = 'default') {
      const key = String(label);
      const n = (this._counts.get(key) || 0) + 1;
      this._counts.set(key, n);
      this._write(this._stdout, `${key}: ${n}`);
    }
    countReset(label = 'default') {
      this._counts.delete(String(label));
    }
    trace(...args) {
      const err = new Error(formatArgs(args));
      err.name = 'Trace';
      this._write(this._stderr, err.stack || `${err.name}: ${err.message}`);
    }
    group(...args) {
      if (args.length) this._write(this._stdout, formatArgs(args));
      this._indent++;
    }
    groupCollapsed(...args) { this.group(...args); }
    groupEnd() { if (this._indent > 0) this._indent--; }
    clear() {}
  }
  const defaultConsole = new Console(proc.stdout, proc.stderr);
  defaultConsole.Console = Console;
  g.console = defaultConsole;

  // -------------------------------------------------------------------------
  // Lazy Web Platform Globals (compiled only on first property access)
  // -------------------------------------------------------------------------
  const lazyGlobalGetters = Object.create(null);
  internal.installLazyGlobal = function installLazyGlobal(name, val) {
    const expected = lazyGlobalGetters[name];
    if (!expected) return;
    delete lazyGlobalGetters[name];
    const desc = Object.getOwnPropertyDescriptor(g, name);
    if (desc && desc.get === expected) {
      Object.defineProperty(g, name, {
        value: val,
        writable: true,
        enumerable: true,
        configurable: true,
      });
    }
  };
  function defineLazyGlobal(name, bundleId) {
    const getter = function lazyGlobalGet() {
      b.ensureBundleLoaded(bundleId);
      return g[name];
    };
    lazyGlobalGetters[name] = getter;
    Object.defineProperty(g, name, {
      configurable: true,
      enumerable: true,
      get: getter,
      set(val) {
        delete lazyGlobalGetters[name];
        Object.defineProperty(g, name, {
          value: val,
          writable: true,
          enumerable: true,
          configurable: true,
        });
      },
    });
  }
  for (const name of [
    'btoa', 'atob', 'TextEncoder', 'TextDecoder', 'URL', 'URLSearchParams',
    'structuredClone', 'Event', 'CustomEvent', 'EventTarget', 'AbortSignal',
    'AbortController', 'performance',
  ]) {
    defineLazyGlobal(name, BUNDLE_WEB_CORE);
  }
  for (const name of [
    'crypto', 'CryptoKey', 'ReadableStream', 'WritableStream',
    'TransformStream', 'CountQueuingStrategy', 'ByteLengthQueuingStrategy',
    'Headers', 'Request', 'Response', 'fetch',
  ]) {
    defineLazyGlobal(name, BUNDLE_WEB_EXTRA);
  }

  // -------------------------------------------------------------------------
  // CommonJS Module Loader (`require`, `Module`, `package.json`, `node_modules`)
  // -------------------------------------------------------------------------
  function posixNormalize(p) {
    const abs = p.startsWith('/');
    const parts = [];
    for (const seg of p.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') {
        if (parts.length && parts[parts.length - 1] !== '..') parts.pop();
        else if (!abs) parts.push('..');
      } else {
        parts.push(seg);
      }
    }
    return (abs ? '/' : '') + parts.join('/') || (abs ? '/' : '.');
  }
  function posixDirname(p) {
    const idx = p.lastIndexOf('/');
    if (idx === -1) return '.';
    return idx === 0 ? '/' : p.slice(0, idx);
  }
  function statIsFile(p) {
    try {
      const st = b.fsStatSync(p, false);
      return (st.mode & 0o170000) === 0o100000;
    } catch (_) {
      return false;
    }
  }
  function readJsonFile(p) {
    try {
      const bytes = b.fsReadFileSync(p);
      return JSON.parse(b.decodeBytes(bytes, 0, bytes.length, 'utf8'));
    } catch (_) {
      return null;
    }
  }

  function matchCondition(val, conds) {
    if (typeof val === 'string') return val;
    if (Array.isArray(val)) {
      for (const item of val) {
        const hit = matchCondition(item, conds);
        if (hit) return hit;
      }
      return null;
    }
    if (val && typeof val === 'object') {
      for (const k of Object.keys(val)) {
        if (conds.includes(k)) {
          const hit = matchCondition(val[k], conds);
          if (hit) return hit;
        }
      }
    }
    return null;
  }

  function isWithinDir(dir, cand) {
    const nd = posixNormalize(dir);
    const nc = posixNormalize(cand);
    if (nd === '/') return nc.startsWith('/');
    return nc === nd || nc.startsWith(nd + '/');
  }

  function matchPkgExports(exportsField, subpath, conds) {
    if (typeof exportsField === 'string') return subpath === '.' ? exportsField : null;
    if (!exportsField || typeof exportsField !== 'object') return null;
    const keys = Object.keys(exportsField);
    const hasSubpaths = keys.some((k) => k.startsWith('.') || k.startsWith('#'));
    if (hasSubpaths) {
      if (Object.prototype.hasOwnProperty.call(exportsField, subpath)) {
        return matchCondition(exportsField[subpath], conds);
      }
      // Wildcard pattern match (`./*`): prefer longest prefix before `*`
      // (tie-breaking by longest key, matching Node.js `PATTERN_KEY_COMPARE`).
      const matches = [];
      for (const k of keys) {
        const starIdx = k.indexOf('*');
        if (starIdx === -1) continue;
        const pre = k.slice(0, starIdx);
        const suf = k.slice(starIdx + 1);
        if (subpath.startsWith(pre) && subpath.endsWith(suf) && subpath.length >= pre.length + suf.length) {
          const star = subpath.slice(pre.length, subpath.length - suf.length);
          matches.push({ k, preLen: pre.length, keyLen: k.length, star });
        }
      }
      matches.sort((a, b2) => (b2.preLen - a.preLen) || (b2.keyLen - a.keyLen));
      for (const m of matches) {
        const hit = matchCondition(exportsField[m.k], conds);
        if (hit) return hit.replace('*', m.star);
      }
      return null;
    }
    return subpath === '.' ? matchCondition(exportsField, conds) : null;
  }

  function realpathOrKeep(p) {
    try { return b.fsRealpathSync(p); } catch (_) { return p; }
  }

  function tryFile(base) {
    const norm = posixNormalize(base);
    if (statIsFile(norm)) return realpathOrKeep(norm);
    for (const ext of ['.js', '.cjs', '.json', '.wasm', '.mjs']) {
      if (statIsFile(norm + ext)) return realpathOrKeep(norm + ext);
    }
    return null;
  }

  function tryDirectory(dir, conds) {
    const norm = posixNormalize(dir);
    const pkg = readJsonFile(norm + '/package.json');
    if (pkg) {
      if (pkg.exports !== undefined) {
        const target = matchPkgExports(pkg.exports, '.', conds);
        if (target) {
          const hit = tryFile(norm + '/' + target.replace(/^\.\//, ''));
          if (hit) return hit;
        }
      }
      if (typeof pkg.main === 'string') {
        const hit = tryFile(norm + '/' + pkg.main.replace(/^\.\//, ''));
        if (hit) return hit;
        const idxHit = tryFile(norm + '/' + pkg.main.replace(/^\.\//, '') + '/index');
        if (idxHit) return idxHit;
      }
    }
    for (const idx of ['index.js', 'index.cjs', 'index.json', 'index.wasm']) {
      const cand = norm === '/' ? '/' + idx : norm + '/' + idx;
      if (statIsFile(cand)) return realpathOrKeep(cand);
    }
    return null;
  }

  function resolveCjsFilename(request, parentDir) {
    if (request.startsWith('node:') || internal.hasBuiltin(request)) {
      return request.startsWith('node:') ? request : 'node:' + request;
    }
    const conds = ['node', 'require', ...boot.conditions, 'default'];
    const baseDir = parentDir || b.cwd();

    // Package `#imports`
    if (request.startsWith('#')) {
      let cur = baseDir;
      for (let i = 0; i < 64; i++) {
        const pkg = readJsonFile(cur + '/package.json');
        if (pkg && pkg.imports) {
          const target = matchPkgExports(pkg.imports, request, conds) || matchCondition(pkg.imports[request], conds);
          if (target) {
            const hit = tryFile(cur + '/' + target.replace(/^\.\//, ''));
            if (hit) return hit;
          }
          break;
        }
        if (cur === '/' || cur === '.') break;
        cur = posixDirname(cur);
      }
    }

    if (request === '.' || request === '..' || request.startsWith('/') || request.startsWith('./') || request.startsWith('../')) {
      const full = request.startsWith('/') ? request : baseDir + '/' + request;
      const f = tryFile(full) || tryDirectory(full, conds);
      if (f) return f;
      const err = new Error(`Cannot find module '${request}'`);
      err.code = 'MODULE_NOT_FOUND';
      throw err;
    }

    // Bare specifier -> node_modules walk
    let pkgName = request;
    let subpath = '.';
    if (request.startsWith('@')) {
      const s1 = request.indexOf('/');
      const s2 = s1 !== -1 ? request.indexOf('/', s1 + 1) : -1;
      if (s2 !== -1) { pkgName = request.slice(0, s2); subpath = '.' + request.slice(s2); }
    } else {
      const s1 = request.indexOf('/');
      if (s1 !== -1) { pkgName = request.slice(0, s1); subpath = '.' + request.slice(s1); }
    }

    let cur = baseDir;
    for (let i = 0; i < 64; i++) {
      const pkgDir = (cur === '/' ? '' : cur) + '/node_modules/' + pkgName;
      const pkg = readJsonFile(pkgDir + '/package.json');
      if (pkg && pkg.exports !== undefined) {
        const target = matchPkgExports(pkg.exports, subpath, conds);
        if (!target) {
          const err = new Error(`Package subpath '${subpath}' is not defined by "exports" in ${pkgDir}/package.json`);
          err.code = 'ERR_PACKAGE_PATH_NOT_EXPORTED';
          throw err;
        }
        const cand = pkgDir + '/' + target.replace(/^\.\//, '');
        if (!isWithinDir(pkgDir, cand)) {
          const err = new Error(`Invalid package target '${target}'`);
          err.code = 'ERR_INVALID_PACKAGE_TARGET';
          throw err;
        }
        const hit = tryFile(cand);
        if (hit) return hit;
      } else if (subpath === '.') {
        const hit = tryFile(pkgDir) || tryDirectory(pkgDir, conds);
        if (hit) return hit;
      } else {
        const target = pkgDir + '/' + subpath.slice(2);
        if (isWithinDir(pkgDir, target)) {
          const hit = tryFile(target) || tryDirectory(target, conds);
          if (hit) return hit;
        }
      }
      if (cur === '/' || cur === '.') break;
      cur = posixDirname(cur);
    }

    const err = new Error(`Cannot find module '${request}'`);
    err.code = 'MODULE_NOT_FOUND';
    throw err;
  }

  class CjsModule {
    constructor(id, parent) {
      this.id = id;
      this.filename = id;
      this.path = posixDirname(id);
      this.exports = {};
      this.parent = parent || null;
      this.loaded = false;
      this.children = [];
      this.paths = [];
    }
    require(id) {
      return loadCjsModule(id, this, false);
    }
  }
  CjsModule._cache = Object.create(null);
  CjsModule._extensions = Object.create(null);
  CjsModule._resolveFilename = function _resolveFilename(request, parent) {
    return resolveCjsFilename(request, parent ? parent.path : b.cwd());
  };
  CjsModule.isBuiltin = function isBuiltin(name) { return internal.hasBuiltin(name); };
  Object.defineProperty(CjsModule, 'builtinModules', {
    enumerable: true,
    get() { return internal.builtinNames(); },
  });

  function makeRequireFunction(mod) {
    function require(id) {
      return loadCjsModule(id, mod, false);
    }
    require.resolve = function resolve(id) {
      return resolveCjsFilename(id, mod ? mod.path : b.cwd());
    };
    require.cache = CjsModule._cache;
    require.extensions = CjsModule._extensions;
    require.main = CjsModule._main || null;
    return require;
  }

  CjsModule.createRequire = function createRequire(filename) {
    let p = String(filename);
    if (p.startsWith('file://')) p = decodeURIComponent(p.slice(7));
    const dummy = new CjsModule(p, null);
    return makeRequireFunction(dummy);
  };

  CjsModule._extensions['.js'] = function loadJs(mod, filename) {
    const bytes = b.fsReadFileSync(filename);
    const src = b.decodeBytes(bytes, 0, bytes.length, 'utf8');
    const fn = b.compileCjsWrapper(src, filename);
    const req = makeRequireFunction(mod);
    fn.call(mod.exports, mod.exports, req, mod, filename, mod.path);
  };
  CjsModule._extensions['.cjs'] = CjsModule._extensions['.js'];
  CjsModule._extensions['.json'] = function loadJson(mod, filename) {
    const bytes = b.fsReadFileSync(filename);
    mod.exports = JSON.parse(b.decodeBytes(bytes, 0, bytes.length, 'utf8'));
  };
  CjsModule._extensions['.wasm'] = function loadWasm(mod, filename) {
    const bytes = b.fsReadFileSync(filename);
    const wasmMod = new WebAssembly.Module(bytes);
    const wasmInst = new WebAssembly.Instance(wasmMod);
    mod.exports = wasmInst.exports;
  };

  function loadCjsModule(request, parent, isMain) {
    const resolved = resolveCjsFilename(request, parent ? parent.path : b.cwd());
    if (resolved.startsWith('node:')) {
      return internal.loadBuiltin(resolved);
    }
    if (Object.prototype.hasOwnProperty.call(CjsModule._cache, resolved)) {
      return CjsModule._cache[resolved].exports;
    }
    const mod = new CjsModule(resolved, parent);
    if (isMain) {
      mod.id = '.';
      CjsModule._main = mod;
    }
    CjsModule._cache[resolved] = mod;
    if (parent && parent.children) parent.children.push(mod);
    try {
      const dot = resolved.lastIndexOf('.');
      const ext = dot !== -1 ? resolved.slice(dot) : '.js';
      const loader = CjsModule._extensions[ext] || CjsModule._extensions['.js'];
      loader(mod, resolved);
      mod.loaded = true;
    } catch (err) {
      delete CjsModule._cache[resolved];
      throw err;
    }
    return mod.exports;
  }

  internal.CjsModule = CjsModule;
  internal.makeRequireFunction = makeRequireFunction;
  internal.loadCjsModule = loadCjsModule;

  // Register minimal Phase 2 built-ins right away (Phase 3 & 4 add the full Tier 1/2 suite).
  internal.registerBuiltin('events', () => EventEmitter);
  internal.registerBuiltin('buffer', () => ({
    Buffer,
    SlowBuffer: Buffer,
    kMaxLength: 2147483647,
    constants: { MAX_LENGTH: 2147483647, MAX_STRING_LENGTH: 536870888 },
  }));
  internal.registerBuiltin('process', () => proc);
  internal.registerBuiltin('console', () => defaultConsole);
  internal.registerBuiltin('module', () => CjsModule);
  internal.registerBuiltin('perf_hooks', () => ({ performance: g.performance }));

  // Install script-scope `require`, `module`, `exports`, `__filename`, `__dirname`
  // for `-e`, `-p`, stdin, and REPL sessions (matching Node.js).
  const evalBase = boot.entryPath || (b.cwd() + '/[eval]');
  const rootMod = new CjsModule(evalBase, null);
  CjsModule._main = rootMod;
  g.require = makeRequireFunction(rootMod);
  g.module = rootMod;
  g.exports = rootMod.exports;
  g.__filename = evalBase;
  g.__dirname = posixDirname(evalBase);

  // Register Rust <-> JS hooks for ESM/CJS interop, preloads, and lifecycle events.
  b.setNodeHook('internal', internal);
  b.setNodeHook('loadBuiltin', internal.loadBuiltin);
  b.setNodeHook('requireFromEsm', (absPath) => loadCjsModule(absPath, null, false));
  b.setNodeHook('runPreloads', () => {
    const preloadMod = new CjsModule(b.cwd() + '/[preload]', null);
    for (const pre of boot.preloads) {
      loadCjsModule(pre, preloadMod, false);
    }
  });
  b.setNodeHook('runCjsFile', (absPath, src) => {
    const resolved = posixNormalize(absPath);
    const mod = new CjsModule(resolved, null);
    mod.id = '.';
    CjsModule._main = mod;
    CjsModule._cache[resolved] = mod;
    const fn = b.compileCjsWrapper(src, resolved);
    const req = makeRequireFunction(mod);
    fn.call(mod.exports, mod.exports, req, mod, resolved, mod.path);
    mod.loaded = true;
    return mod.exports;
  });
  b.setNodeHook('emitBeforeExit', () => {
    proc.emit('beforeExit', b.getExitCode() ?? 0);
  });
  b.setNodeHook('emitExit', () => {
    proc.emit('exit', b.getExitCode() ?? 0);
  });
  b.setNodeHook('emitUnhandledRejection', (reason, promise) => {
    if (proc.listenerCount('unhandledRejection') > 0) {
      proc.emit('unhandledRejection', reason, promise);
      return true;
    }
    return false;
  });
  b.setNodeHook('emitUncaughtException', (err) => {
    if (proc.listenerCount('uncaughtException') > 0) {
      proc.emit('uncaughtException', err, 'uncaughtException');
      return true;
    }
    return false;
  });
});
