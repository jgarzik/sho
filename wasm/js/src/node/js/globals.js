(function bootstrapNodeGlobals(b) {
  'use strict';

  const g = globalThis;
  const boot = b.bootConfig();

  const TIER1_MODULES = new Set([
    'assert', 'assert/strict', 'events', 'fs', 'fs/promises', 'os', 'path',
    'path/posix', 'path/win32', 'querystring', 'stream', 'stream/consumers',
    'stream/promises', 'stream/web', 'string_decoder', 'timers', 'timers/promises',
    'url', 'util', 'util/types',
  ]);
  const TIER2_MODULES = new Set([
    'child_process', 'crypto', 'dns', 'dns/promises', 'http', 'https', 'net',
    'test', 'tls', 'vm', 'worker_threads', 'zlib',
  ]);

  // Internal shared registry for lazy Tier 1 / Tier 2 built-in modules.
  const builtinFactories = Object.create(null);
  const builtinCache = Object.create(null);
  const internal = Object.create(null);
  internal.binding = b;
  internal.boot = boot;
  internal.registerBuiltin = function registerBuiltin(name, factory) {
    builtinFactories[name] = factory;
  };
  internal.loadBuiltin = function loadBuiltin(name) {
    const bare = name.startsWith('node:') ? name.slice(5) : name;
    if (Object.prototype.hasOwnProperty.call(builtinCache, bare)) {
      return builtinCache[bare];
    }
    if (TIER1_MODULES.has(bare)) b.ensureTierLoaded(1);
    if (TIER2_MODULES.has(bare)) {
      b.ensureTierLoaded(1);
      b.ensureTierLoaded(2);
    }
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
      || TIER1_MODULES.has(bare)
      || TIER2_MODULES.has(bare);
  };
  internal.builtinNames = function builtinNames() {
    const all = new Set([...Object.keys(builtinFactories), ...TIER1_MODULES, ...TIER2_MODULES]);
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
        return makeBufFromBytes(b.encodeString(value, encodingOrOffset || 'utf8'));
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
  // atob / btoa / TextEncoder / TextDecoder
  // -------------------------------------------------------------------------
  g.btoa = function btoa(str) {
    const s = String(str);
    const bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c > 0xff) throw new Error('InvalidCharacterError: The string to be encoded contains characters outside of the Latin1 range.');
      bytes[i] = c;
    }
    return b.decodeBytes(bytes, 0, bytes.length, 'base64');
  };
  g.atob = function atob(str) {
    const cleaned = String(str).replace(/[\t\n\f\r ]+/g, '');
    if (cleaned.length % 4 === 1 || /[^A-Za-z0-9+/=]/.test(cleaned)) {
      throw new Error('InvalidCharacterError: Invalid base64 string');
    }
    const bytes = b.encodeString(cleaned, 'base64');
    return b.decodeBytes(bytes, 0, bytes.length, 'latin1');
  };

  class TextEncoder {
    get encoding() { return 'utf-8'; }
    encode(input = '') {
      return b.encodeString(String(input), 'utf8');
    }
    encodeInto(source, destination) {
      const src = String(source);
      let read = 0;
      let written = 0;
      for (let i = 0; i < src.length; ) {
        const cp = src.codePointAt(i);
        const charLen = cp > 0xffff ? 2 : 1;
        const needed = cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
        if (written + needed > destination.length) break;
        if (needed === 1) {
          destination[written++] = cp;
        } else if (needed === 2) {
          destination[written++] = 0xc0 | (cp >> 6);
          destination[written++] = 0x80 | (cp & 0x3f);
        } else if (needed === 3) {
          destination[written++] = 0xe0 | (cp >> 12);
          destination[written++] = 0x80 | ((cp >> 6) & 0x3f);
          destination[written++] = 0x80 | (cp & 0x3f);
        } else {
          destination[written++] = 0xf0 | (cp >> 18);
          destination[written++] = 0x80 | ((cp >> 12) & 0x3f);
          destination[written++] = 0x80 | ((cp >> 6) & 0x3f);
          destination[written++] = 0x80 | (cp & 0x3f);
        }
        i += charLen;
        read += charLen;
      }
      return { read, written };
    }
  }

  class TextDecoder {
    constructor(label = 'utf-8', options = {}) {
      const norm = String(label).trim().toLowerCase();
      if (norm === 'utf-8' || norm === 'utf8' || norm === 'unicode-1-1-utf-8') this.encoding = 'utf-8';
      else if (norm === 'latin1' || norm === 'iso-8859-1' || norm === 'windows-1252' || norm === 'ascii') this.encoding = 'windows-1252';
      else if (norm === 'utf-16le' || norm === 'utf-16' || norm === 'ucs-2') this.encoding = 'utf-16le';
      else if (norm === 'utf-16be') this.encoding = 'utf-16be';
      else throw new RangeError(`The encoding label provided ('${label}') is invalid.`);
      this.fatal = Boolean(options && options.fatal);
      this.ignoreBOM = Boolean(options && options.ignoreBOM);
      this._pending = new Uint8Array(0);
      this._bomSeen = false;
    }
    decode(input, options) {
      const stream = Boolean(options && options.stream);
      let raw;
      if (input === undefined || input === null) {
        raw = new Uint8Array(0);
      } else if (input instanceof ArrayBuffer) {
        raw = new Uint8Array(input);
      } else if (ArrayBuffer.isView(input)) {
        raw = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
      } else {
        raw = new Uint8Array(input);
      }
      let bytes;
      if (this._pending.length > 0) {
        bytes = new Uint8Array(this._pending.length + raw.length);
        bytes.set(this._pending, 0);
        bytes.set(raw, this._pending.length);
        this._pending = new Uint8Array(0);
      } else {
        bytes = raw;
      }
      if (!stream && bytes.length === 0) {
        this._bomSeen = false;
        return '';
      }

      let start = 0;
      let end = bytes.length;
      if (this.encoding === 'utf-8') {
        if (stream && end > 0) {
          // Hold back any incomplete trailing UTF-8 sequence (1..3 bytes).
          let tailStart = end;
          for (let back = 1; back <= 3 && back <= end; back++) {
            const c = bytes[end - back];
            if ((c & 0xc0) === 0x80) continue; // continuation byte
            let need = 1;
            if ((c & 0xe0) === 0xc0) need = 2;
            else if ((c & 0xf0) === 0xe0) need = 3;
            else if ((c & 0xf8) === 0xf0) need = 4;
            if (back < need) tailStart = end - back;
            break;
          }
          if (tailStart < end) {
            this._pending = bytes.slice(tailStart, end);
            end = tailStart;
          }
        }
        if (!this._bomSeen && end >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
          if (!this.ignoreBOM) start = 3;
          this._bomSeen = true;
        } else if (end > 0) {
          this._bomSeen = true;
        }
        if (this.fatal) {
          let i = start;
          while (i < end) {
            const c = bytes[i];
            if (c <= 0x7f) { i++; continue; }
            if (c >= 0xc2 && c <= 0xdf && i + 1 < end && (bytes[i + 1] & 0xc0) === 0x80) { i += 2; continue; }
            if (c >= 0xe0 && c <= 0xef && i + 2 < end && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80) {
              const cp = ((c & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f);
              if (cp >= 0x800 && !(cp >= 0xd800 && cp <= 0xdfff)) { i += 3; continue; }
            }
            if (c >= 0xf0 && c <= 0xf4 && i + 3 < end && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80 && (bytes[i + 3] & 0xc0) === 0x80) {
              const cp = ((c & 0x07) << 18) | ((bytes[i + 1] & 0x3f) << 12) | ((bytes[i + 2] & 0x3f) << 6) | (bytes[i + 3] & 0x3f);
              if (cp >= 0x10000 && cp <= 0x10ffff) { i += 4; continue; }
            }
            if (!stream) this._bomSeen = false;
            throw new TypeError('The encoded data was not valid for encoding utf-8');
          }
        }
        if (!stream) this._bomSeen = false;
        return end > start ? b.decodeBytes(bytes, start, end, 'utf8') : '';
      }
      if (this.encoding === 'windows-1252') {
        if (!stream) this._bomSeen = false;
        return end > 0 ? b.decodeBytes(bytes, 0, end, 'latin1') : '';
      }
      if (stream && (end & 1) === 1) {
        this._pending = bytes.slice(end - 1, end);
        end -= 1;
      }
      if (this.encoding === 'utf-16le') {
        if (!this._bomSeen && end >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
          if (!this.ignoreBOM) start = 2;
          this._bomSeen = true;
        } else if (end >= 2) {
          this._bomSeen = true;
        }
        if (!stream) this._bomSeen = false;
        return end > start ? b.decodeBytes(bytes, start, end, 'utf16le') : '';
      }
      // utf-16be
      if (!this._bomSeen && end >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
        if (!this.ignoreBOM) start = 2;
        this._bomSeen = true;
      } else if (end >= 2) {
        this._bomSeen = true;
      }
      if (!stream) this._bomSeen = false;
      let out = '';
      for (let i = start; i + 1 < end; i += 2) {
        out += String.fromCharCode((bytes[i] << 8) | bytes[i + 1]);
      }
      return out;
    }
  }
  g.TextEncoder = TextEncoder;
  g.TextDecoder = TextDecoder;

  // -------------------------------------------------------------------------
  // URL & URLSearchParams (WHATWG)
  // -------------------------------------------------------------------------
  function encodeQueryComponent(s) {
    return encodeURIComponent(String(s))
      .replace(/%20/g, '+')
      .replace(/[!'()~]/g, (c) => '%' + c.charCodeAt(0).toString(16).toUpperCase());
  }
  function decodeQueryComponent(s) {
    try { return decodeURIComponent(String(s).replace(/\+/g, ' ')); } catch (_) { return String(s); }
  }

  class URLSearchParams {
    constructor(init = '') {
      this._pairs = [];
      this._onChange = null;
      if (init instanceof URLSearchParams) {
        for (const [k, v] of init._pairs) this._pairs.push([k, v]);
      } else if (typeof init === 'string') {
        const q = init.startsWith('?') ? init.slice(1) : init;
        if (q.length > 0) {
          for (const part of q.split('&')) {
            if (!part) continue;
            const eq = part.indexOf('=');
            if (eq === -1) this._pairs.push([decodeQueryComponent(part), '']);
            else this._pairs.push([decodeQueryComponent(part.slice(0, eq)), decodeQueryComponent(part.slice(eq + 1))]);
          }
        }
      } else if (Array.isArray(init)) {
        for (const pair of init) {
          if (!Array.isArray(pair) || pair.length !== 2) throw new TypeError('Sequence item must be a [key, value] pair');
          this._pairs.push([String(pair[0]), String(pair[1])]);
        }
      } else if (init && typeof init === 'object') {
        for (const k of Object.keys(init)) this._pairs.push([k, String(init[k])]);
      }
    }
    _notify() { if (this._onChange) this._onChange(); }
    get size() { return this._pairs.length; }
    append(name, value) { this._pairs.push([String(name), String(value)]); this._notify(); }
    delete(name, value) {
      const k = String(name);
      const hasVal = value !== undefined;
      const v = hasVal ? String(value) : null;
      this._pairs = this._pairs.filter(([pk, pv]) => pk !== k || (hasVal && pv !== v));
      this._notify();
    }
    get(name) {
      const k = String(name);
      for (const [pk, pv] of this._pairs) if (pk === k) return pv;
      return null;
    }
    getAll(name) {
      const k = String(name);
      const out = [];
      for (const [pk, pv] of this._pairs) if (pk === k) out.push(pv);
      return out;
    }
    has(name, value) {
      const k = String(name);
      const hasVal = value !== undefined;
      const v = hasVal ? String(value) : null;
      return this._pairs.some(([pk, pv]) => pk === k && (!hasVal || pv === v));
    }
    set(name, value) {
      const k = String(name);
      const v = String(value);
      let found = false;
      const next = [];
      for (const pair of this._pairs) {
        if (pair[0] === k) {
          if (!found) { next.push([k, v]); found = true; }
        } else {
          next.push(pair);
        }
      }
      if (!found) next.push([k, v]);
      this._pairs = next;
      this._notify();
    }
    sort() {
      this._pairs.sort((a, b2) => (a[0] < b2[0] ? -1 : a[0] > b2[0] ? 1 : 0));
      this._notify();
    }
    toString() {
      return this._pairs.map(([k, v]) => `${encodeQueryComponent(k)}=${encodeQueryComponent(v)}`).join('&');
    }
    *entries() { for (const p of this._pairs) yield [p[0], p[1]]; }
    *keys() { for (const p of this._pairs) yield p[0]; }
    *values() { for (const p of this._pairs) yield p[1]; }
    [Symbol.iterator]() { return this.entries(); }
    forEach(cb, thisArg) { for (const [k, v] of this._pairs) cb.call(thisArg, v, k, this); }
  }

  const DEFAULT_PORTS = { 'http:': '80', 'https:': '443', 'ws:': '80', 'wss:': '443', 'ftp:': '21' };

  const URL_HEX = '0123456789ABCDEF';
  function percentEncodeBytes(str, isUnsafeByte) {
    // Fast scan: avoid allocation if already clean ASCII.
    let needs = false;
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      if (c > 0x7f || isUnsafeByte(c)) { needs = true; break; }
    }
    if (!needs) return str;
    const bytes = b.encodeString(str, 'utf8');
    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      const ch = bytes[i];
      if (ch <= 0x7f && !isUnsafeByte(ch)) {
        out += String.fromCharCode(ch);
      } else {
        out += '%' + URL_HEX[ch >> 4] + URL_HEX[ch & 0x0f];
      }
    }
    return out;
  }
  // WHATWG URL path percent-encode set (C0 controls, space, ", #, <, >, ?, `, {, }, >=0x7f).
  function isUnsafePathByte(c) {
    return c <= 0x20 || c >= 0x7f || c === 0x22 || c === 0x23 || c === 0x3c || c === 0x3e || c === 0x3f || c === 0x60 || c === 0x7b || c === 0x7d;
  }
  // WHATWG URL query percent-encode set (C0 controls, space, ", #, <, >, >=0x7f; plus ' for special schemes).
  function isUnsafeQueryByte(c) {
    return c <= 0x20 || c >= 0x7f || c === 0x22 || c === 0x23 || c === 0x3c || c === 0x3e;
  }
  function encodeUrlPath(path) {
    return percentEncodeBytes(path, isUnsafePathByte);
  }
  function encodeUrlQuery(search) {
    if (!search || search === '?') return search;
    return '?' + percentEncodeBytes(search.slice(1), isUnsafeQueryByte);
  }

  function normalizeUrlPath(path) {
    const out = [];
    const leadingSlash = path.startsWith('/');
    const trailingSlash = path.endsWith('/') && path.length > 1;
    const segs = path.split('/');
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (seg === '' || seg === '.') continue;
      if (seg === '..') { if (out.length > 0) out.pop(); }
      else out.push(encodeUrlPath(seg));
    }
    let res = (leadingSlash ? '/' : '') + out.join('/');
    if (trailingSlash && !res.endsWith('/')) res += '/';
    return res || (leadingSlash ? '/' : '');
  }

  function parseUrlParts(raw, base) {
    let input = String(raw).trim();
    const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$/s.exec(input);
    let protocol, rest;
    if (schemeMatch) {
      protocol = schemeMatch[1].toLowerCase() + ':';
      rest = schemeMatch[2];
    } else if (base !== undefined) {
      const baseUrl = base instanceof URL ? base : new URL(String(base));
      protocol = baseUrl.protocol;
      if (input.startsWith('//')) {
        rest = input;
      } else if (input.startsWith('/')) {
        rest = '//' + baseUrl.host + input;
      } else if (input.startsWith('?')) {
        rest = '//' + baseUrl.host + baseUrl.pathname + input;
      } else if (input.startsWith('#')) {
        rest = '//' + baseUrl.host + baseUrl.pathname + baseUrl.search + input;
      } else {
        const dir = baseUrl.pathname.slice(0, baseUrl.pathname.lastIndexOf('/') + 1) || '/';
        rest = '//' + baseUrl.host + dir + input;
      }
    } else {
      const err = new TypeError(`Invalid URL: ${raw}`);
      err.code = 'ERR_INVALID_URL';
      throw err;
    }

    let hash = '';
    const hashIdx = rest.indexOf('#');
    if (hashIdx !== -1) {
      hash = rest.slice(hashIdx);
      rest = rest.slice(0, hashIdx);
    }
    let search = '';
    const qIdx = rest.indexOf('?');
    if (qIdx !== -1) {
      search = rest.slice(qIdx);
      rest = rest.slice(0, qIdx);
    }

    let username = '';
    let password = '';
    let hostname = '';
    let port = '';
    let pathname = '';
    const isSpecial = Object.prototype.hasOwnProperty.call(DEFAULT_PORTS, protocol) || protocol === 'file:';

    if (rest.startsWith('//')) {
      rest = rest.slice(2);
      const slashIdx = rest.indexOf('/');
      let authority = slashIdx === -1 ? rest : rest.slice(0, slashIdx);
      pathname = slashIdx === -1 ? (isSpecial ? '/' : '') : rest.slice(slashIdx);
      const atIdx = authority.lastIndexOf('@');
      if (atIdx !== -1) {
        const userinfo = authority.slice(0, atIdx);
        authority = authority.slice(atIdx + 1);
        const colon = userinfo.indexOf(':');
        if (colon === -1) username = userinfo;
        else { username = userinfo.slice(0, colon); password = userinfo.slice(colon + 1); }
      }
      if (authority.startsWith('[')) {
        const close = authority.indexOf(']');
        if (close === -1) throw new TypeError(`Invalid URL: ${raw}`);
        hostname = authority.slice(0, close + 1).toLowerCase();
        if (authority[close + 1] === ':') port = authority.slice(close + 2);
      } else {
        const colon = authority.lastIndexOf(':');
        if (colon !== -1) {
          hostname = authority.slice(0, colon).toLowerCase();
          port = authority.slice(colon + 1);
        } else {
          hostname = authority.toLowerCase();
        }
      }
      if (port && !/^\d+$/.test(port)) throw new TypeError(`Invalid URL port: ${raw}`);
      if (port && DEFAULT_PORTS[protocol] === port) port = '';
      if (pathname) pathname = normalizeUrlPath(pathname);
    } else {
      pathname = encodeUrlPath(rest);
    }
    if (search) search = encodeUrlQuery(search);

    return { protocol, username, password, hostname, port, pathname, search, hash };
  }

  class URL {
    constructor(input, base) {
      const p = parseUrlParts(input, base);
      this.protocol = p.protocol;
      this.username = p.username;
      this.password = p.password;
      this.hostname = p.hostname;
      this.port = p.port;
      this.pathname = p.pathname;
      this._search = p.search === '?' ? '' : p.search;
      this.hash = p.hash === '#' ? '' : p.hash;
      this._searchParams = new URLSearchParams(this._search);
      this._searchParams._onChange = () => {
        const s = this._searchParams.toString();
        this._search = s ? '?' + s : '';
      };
    }
    get host() { return this.port ? `${this.hostname}:${this.port}` : this.hostname; }
    set host(v) {
      const s = String(v);
      const colon = s.lastIndexOf(':');
      if (colon !== -1 && !s.endsWith(']')) {
        this.hostname = s.slice(0, colon).toLowerCase();
        const p = s.slice(colon + 1);
        this.port = DEFAULT_PORTS[this.protocol] === p ? '' : p;
      } else {
        this.hostname = s.toLowerCase();
      }
    }
    get origin() {
      if (this.protocol === 'http:' || this.protocol === 'https:' || this.protocol === 'ws:' || this.protocol === 'wss:' || this.protocol === 'ftp:') {
        return `${this.protocol}//${this.host}`;
      }
      return 'null';
    }
    get search() { return this._search; }
    set search(v) {
      const s = String(v);
      this._search = s === '' || s === '?' ? '' : (s.startsWith('?') ? s : '?' + s);
      const next = new URLSearchParams(this._search);
      this._searchParams._pairs = next._pairs;
    }
    get searchParams() { return this._searchParams; }
    get href() {
      const auth = this.username ? (this.password ? `${this.username}:${this.password}@` : `${this.username}@`) : '';
      const hasAuth = this.hostname || this.protocol === 'file:';
      const authority = hasAuth ? `//${auth}${this.host}` : '';
      return `${this.protocol}${authority}${this.pathname}${this._search}${this.hash}`;
    }
    set href(v) {
      const p = parseUrlParts(v);
      this.protocol = p.protocol;
      this.username = p.username;
      this.password = p.password;
      this.hostname = p.hostname;
      this.port = p.port;
      this.pathname = p.pathname;
      this.search = p.search;
      this.hash = p.hash;
    }
    toString() { return this.href; }
    toJSON() { return this.href; }
    static canParse(url, base) {
      try { new URL(url, base); return true; } catch (_) { return false; }
    }
    static parse(url, base) {
      try { return new URL(url, base); } catch (_) { return null; }
    }
  }
  g.URL = URL;
  g.URLSearchParams = URLSearchParams;

  // -------------------------------------------------------------------------
  // structuredClone
  // -------------------------------------------------------------------------
  g.structuredClone = function structuredClone(value) {
    const seen = new Map();
    function clone(v) {
      if (v === null || typeof v !== 'object') {
        if (typeof v === 'function' || typeof v === 'symbol') {
          throw new Error('DataCloneError: Value could not be cloned');
        }
        return v;
      }
      if (seen.has(v)) return seen.get(v);
      if (v instanceof Date) return new Date(v.getTime());
      if (v instanceof RegExp) return new RegExp(v.source, v.flags);
      if (v instanceof ArrayBuffer) return v.slice(0);
      if (Buffer.isBuffer(v)) return Buffer.from(v);
      if (ArrayBuffer.isView(v)) {
        const bufCopy = v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength);
        return new v.constructor(bufCopy);
      }
      if (v instanceof Error) {
        const e = new v.constructor(v.message);
        if (v.stack) e.stack = v.stack;
        return e;
      }
      if (Array.isArray(v)) {
        const arr = new Array(v.length);
        seen.set(v, arr);
        for (let i = 0; i < v.length; i++) if (i in v) arr[i] = clone(v[i]);
        return arr;
      }
      if (v instanceof Map) {
        const m = new Map();
        seen.set(v, m);
        for (const [k, val] of v) m.set(clone(k), clone(val));
        return m;
      }
      if (v instanceof Set) {
        const s = new Set();
        seen.set(v, s);
        for (const val of v) s.add(clone(val));
        return s;
      }
      const obj = {};
      seen.set(v, obj);
      for (const k of Object.keys(v)) obj[k] = clone(v[k]);
      return obj;
    }
    return clone(value);
  };

  // -------------------------------------------------------------------------
  // Event / CustomEvent / EventTarget / AbortController / AbortSignal
  // -------------------------------------------------------------------------
  class Event {
    constructor(type, init = {}) {
      this.type = String(type);
      this.bubbles = Boolean(init && init.bubbles);
      this.cancelable = Boolean(init && init.cancelable);
      this.composed = Boolean(init && init.composed);
      this.defaultPrevented = false;
      this.target = null;
      this.currentTarget = null;
      this.timeStamp = b.perfNow();
      this._stopImmediate = false;
    }
    preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
    stopPropagation() {}
    stopImmediatePropagation() { this._stopImmediate = true; }
  }
  class CustomEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.detail = init && 'detail' in init ? init.detail : null;
    }
  }
  class EventTarget {
    constructor() { this._listeners = new Map(); }
    addEventListener(type, listener, options) {
      if (!listener) return;
      const once = Boolean(options && typeof options === 'object' && options.once);
      const signal = options && typeof options === 'object' ? options.signal : null;
      if (signal && signal.aborted) return;
      let list = this._listeners.get(type);
      if (!list) { list = []; this._listeners.set(type, list); }
      if (list.some((e) => e.listener === listener)) return;
      list.push({ listener, once });
      if (signal) {
        signal.addEventListener('abort', () => this.removeEventListener(type, listener), { once: true });
      }
    }
    removeEventListener(type, listener) {
      const list = this._listeners.get(type);
      if (!list) return;
      const idx = list.findIndex((e) => e.listener === listener);
      if (idx !== -1) list.splice(idx, 1);
    }
    dispatchEvent(event) {
      event.target = this;
      event.currentTarget = this;
      const list = this._listeners.get(event.type);
      if (!list || list.length === 0) return !event.defaultPrevented;
      const snapshot = list.slice();
      for (const entry of snapshot) {
        if (entry.once) this.removeEventListener(event.type, entry.listener);
        if (typeof entry.listener === 'function') entry.listener.call(this, event);
        else if (entry.listener && typeof entry.listener.handleEvent === 'function') entry.listener.handleEvent(event);
        if (event._stopImmediate) break;
      }
      return !event.defaultPrevented;
    }
  }

  class AbortSignal extends EventTarget {
    constructor() {
      super();
      this.aborted = false;
      this.reason = undefined;
      this.onabort = null;
    }
    _triggerAbort(reason) {
      if (this.aborted) return;
      this.aborted = true;
      if (reason !== undefined) {
        this.reason = reason;
      } else {
        const err = new Error('This operation was aborted');
        err.name = 'AbortError';
        this.reason = err;
      }
      const ev = new Event('abort');
      if (typeof this.onabort === 'function') this.onabort.call(this, ev);
      this.dispatchEvent(ev);
    }
    throwIfAborted() {
      if (this.aborted) throw this.reason;
    }
    static abort(reason) {
      const s = new AbortSignal();
      s._triggerAbort(reason);
      return s;
    }
    static timeout(ms) {
      const s = new AbortSignal();
      const t = g.setTimeout(() => {
        const err = new Error('The operation was aborted due to timeout');
        err.name = 'TimeoutError';
        s._triggerAbort(err);
      }, ms);
      t.unref();
      return s;
    }
    static any(signals) {
      const out = new AbortSignal();
      for (const sig of signals) {
        if (sig.aborted) { out._triggerAbort(sig.reason); return out; }
        sig.addEventListener('abort', () => out._triggerAbort(sig.reason), { once: true });
      }
      return out;
    }
  }

  class AbortController {
    constructor() { this.signal = new AbortSignal(); }
    abort(reason) { this.signal._triggerAbort(reason); }
  }
  g.Event = Event;
  g.CustomEvent = CustomEvent;
  g.EventTarget = EventTarget;
  g.AbortSignal = AbortSignal;
  g.AbortController = AbortController;

  // -------------------------------------------------------------------------
  // performance global
  // -------------------------------------------------------------------------
  const perfEntries = [];
  const performanceObj = {
    timeOrigin: b.timeOrigin(),
    now() { return b.perfNow(); },
    mark(name, options) {
      const entry = {
        name: String(name),
        entryType: 'mark',
        startTime: options && options.startTime !== undefined ? Number(options.startTime) : b.perfNow(),
        duration: 0,
        detail: options ? options.detail : null,
      };
      perfEntries.push(entry);
      return entry;
    },
    measure(name, startMark, endMark) {
      const findTime = (m, def) => {
        if (m === undefined) return def;
        if (typeof m === 'number') return m;
        for (let i = perfEntries.length - 1; i >= 0; i--) {
          if (perfEntries[i].name === m) return perfEntries[i].startTime;
        }
        return def;
      };
      const start = findTime(startMark, 0);
      const end = findTime(endMark, b.perfNow());
      const entry = { name: String(name), entryType: 'measure', startTime: start, duration: end - start };
      perfEntries.push(entry);
      return entry;
    },
    getEntries() { return perfEntries.slice(); },
    getEntriesByName(name, type) { return perfEntries.filter((e) => e.name === name && (!type || e.entryType === type)); },
    getEntriesByType(type) { return perfEntries.filter((e) => e.entryType === type); },
    clearMarks(name) {
      for (let i = perfEntries.length - 1; i >= 0; i--) {
        if (perfEntries[i].entryType === 'mark' && (!name || perfEntries[i].name === name)) perfEntries.splice(i, 1);
      }
    },
    clearMeasures(name) {
      for (let i = perfEntries.length - 1; i >= 0; i--) {
        if (perfEntries[i].entryType === 'measure' && (!name || perfEntries[i].name === name)) perfEntries.splice(i, 1);
      }
    },
    toJSON() { return { timeOrigin: this.timeOrigin }; },
  };
  g.performance = performanceObj;

  // -------------------------------------------------------------------------
  // WebCrypto `crypto` global (getRandomValues, randomUUID, subtle)
  // -------------------------------------------------------------------------
  function normHashAlg(alg) {
    const name = typeof alg === 'string' ? alg : (alg && alg.name ? alg.name : '');
    const u = String(name).toLowerCase().replace(/[^a-z0-9]/g, '');
    if (u === 'sha1') return 'sha1';
    if (u === 'sha256') return 'sha256';
    if (u === 'sha384') return 'sha384';
    if (u === 'sha512') return 'sha512';
    throw new Error(`Unsupported digest algorithm: ${name}`);
  }

  class CryptoKey {
    constructor(type, extractable, algorithm, usages, raw) {
      this.type = type;
      this.extractable = extractable;
      this.algorithm = algorithm;
      this.usages = usages.slice();
      this._raw = raw;
    }
  }

  const subtle = {
    async digest(algorithm, data) {
      const alg = normHashAlg(algorithm);
      const out = b.cryptoHash(alg, data);
      return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
    },
    async importKey(format, keyData, algorithm, extractable, usages) {
      if (format !== 'raw') throw new Error(`Unsupported key format: ${format}`);
      const algObj = typeof algorithm === 'string' ? { name: algorithm } : Object.assign({}, algorithm);
      const raw = keyData instanceof ArrayBuffer ? new Uint8Array(keyData.slice(0)) : new Uint8Array(keyData.buffer.slice(keyData.byteOffset, keyData.byteOffset + keyData.byteLength));
      const keyType = algObj.name === 'Ed25519' && usages.includes('verify') ? 'public' : 'secret';
      return new CryptoKey(keyType, Boolean(extractable), algObj, usages || [], raw);
    },
    async exportKey(format, key) {
      if (format !== 'raw') throw new Error(`Unsupported key format: ${format}`);
      if (!key.extractable) throw new Error('Key is not extractable');
      return key._raw.buffer.slice(key._raw.byteOffset, key._raw.byteOffset + key._raw.byteLength);
    },
    async generateKey(algorithm, extractable, usages) {
      const algObj = typeof algorithm === 'string' ? { name: algorithm } : Object.assign({}, algorithm);
      const name = String(algObj.name).toUpperCase();
      if (name === 'AES-GCM' || name === 'AES-CBC' || name === 'AES-CTR') {
        const len = (algObj.length || 256) / 8;
        return new CryptoKey('secret', Boolean(extractable), algObj, usages || [], b.randomBytes(len));
      }
      if (name === 'HMAC') {
        const len = algObj.length ? algObj.length / 8 : 32;
        return new CryptoKey('secret', Boolean(extractable), algObj, usages || [], b.randomBytes(len));
      }
      if (name === 'ED25519') {
        const kp = b.cryptoKeygen(0);
        return {
          publicKey: new CryptoKey('public', true, { name: 'Ed25519' }, ['verify'], kp.publicKey),
          privateKey: new CryptoKey('private', Boolean(extractable), { name: 'Ed25519' }, ['sign'], kp.privateKey),
        };
      }
      throw new Error(`Unsupported algorithm: ${algObj.name}`);
    },
    async sign(algorithm, key, data) {
      const algName = (typeof algorithm === 'string' ? algorithm : algorithm.name).toUpperCase();
      if (algName === 'HMAC') {
        const out = b.cryptoHmac(normHashAlg(key.algorithm.hash || 'SHA-256'), key._raw, data);
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      }
      if (algName === 'ED25519') {
        const out = b.cryptoSign(0, key._raw, data);
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      }
      throw new Error(`Unsupported sign algorithm: ${algName}`);
    },
    async verify(algorithm, key, signature, data) {
      const algName = (typeof algorithm === 'string' ? algorithm : algorithm.name).toUpperCase();
      if (algName === 'HMAC') {
        const expected = b.cryptoHmac(normHashAlg(key.algorithm.hash || 'SHA-256'), key._raw, data);
        const sig = signature instanceof ArrayBuffer ? new Uint8Array(signature) : new Uint8Array(signature.buffer, signature.byteOffset, signature.byteLength);
        if (expected.length !== sig.length) return false;
        let diff = 0;
        for (let i = 0; i < expected.length; i++) diff |= expected[i] ^ sig[i];
        return diff === 0;
      }
      if (algName === 'ED25519') {
        return b.cryptoVerify(0, key._raw, data, signature);
      }
      throw new Error(`Unsupported verify algorithm: ${algName}`);
    },
    async encrypt(algorithm, key, data) {
      const name = String(algorithm.name).toUpperCase();
      const bits = key._raw.length * 8;
      if (name === 'AES-GCM') {
        const cipherName = bits === 128 ? 'aes-128-gcm' : 'aes-256-gcm';
        const res = b.cryptoCipher(true, cipherName, key._raw, algorithm.iv, algorithm.additionalData || null, null, data);
        // Service returns [16-byte tag][ciphertext]; WebCrypto returns [ciphertext][tag].
        const out = new Uint8Array(res.length);
        const ctLen = res.length - 16;
        out.set(res.subarray(16), 0);
        out.set(res.subarray(0, 16), ctLen);
        return out.buffer;
      }
      if (name === 'AES-CBC') {
        const cipherName = bits === 128 ? 'aes-128-cbc' : bits === 192 ? 'aes-192-cbc' : 'aes-256-cbc';
        const res = b.cryptoCipher(true, cipherName, key._raw, algorithm.iv, null, null, data);
        return res.buffer.slice(res.byteOffset, res.byteOffset + res.byteLength);
      }
      if (name === 'AES-CTR') {
        const cipherName = bits === 128 ? 'aes-128-ctr' : bits === 192 ? 'aes-192-ctr' : 'aes-256-ctr';
        const res = b.cryptoCipher(true, cipherName, key._raw, algorithm.counter, null, null, data);
        return res.buffer.slice(res.byteOffset, res.byteOffset + res.byteLength);
      }
      throw new Error(`Unsupported encrypt algorithm: ${name}`);
    },
    async decrypt(algorithm, key, data) {
      const name = String(algorithm.name).toUpperCase();
      const bits = key._raw.length * 8;
      if (name === 'AES-GCM') {
        const cipherName = bits === 128 ? 'aes-128-gcm' : 'aes-256-gcm';
        const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const ct = bytes.subarray(0, bytes.length - 16);
        const tag = bytes.subarray(bytes.length - 16);
        const res = b.cryptoCipher(false, cipherName, key._raw, algorithm.iv, algorithm.additionalData || null, tag, ct);
        return res.buffer.slice(res.byteOffset, res.byteOffset + res.byteLength);
      }
      if (name === 'AES-CBC') {
        const cipherName = bits === 128 ? 'aes-128-cbc' : bits === 192 ? 'aes-192-cbc' : 'aes-256-cbc';
        const res = b.cryptoCipher(false, cipherName, key._raw, algorithm.iv, null, null, data);
        return res.buffer.slice(res.byteOffset, res.byteOffset + res.byteLength);
      }
      if (name === 'AES-CTR') {
        const cipherName = bits === 128 ? 'aes-128-ctr' : bits === 192 ? 'aes-192-ctr' : 'aes-256-ctr';
        const res = b.cryptoCipher(false, cipherName, key._raw, algorithm.counter, null, null, data);
        return res.buffer.slice(res.byteOffset, res.byteOffset + res.byteLength);
      }
      throw new Error(`Unsupported decrypt algorithm: ${name}`);
    },
    async deriveBits(algorithm, baseKey, length) {
      const name = String(algorithm.name).toUpperCase();
      const byteLen = length / 8;
      if (name === 'PBKDF2') {
        const out = b.cryptoPbkdf2(normHashAlg(algorithm.hash), baseKey._raw, algorithm.salt, algorithm.iterations, byteLen);
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      }
      if (name === 'HKDF') {
        const out = b.cryptoHkdf(normHashAlg(algorithm.hash), baseKey._raw, algorithm.salt, algorithm.info, byteLen);
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      }
      throw new Error(`Unsupported deriveBits algorithm: ${name}`);
    },
  };

  function randomUUID() {
    const r = b.randomBytes(16);
    r[6] = (r[6] & 0x0f) | 0x40;
    r[8] = (r[8] & 0x3f) | 0x80;
    const h = b.decodeBytes(r, 0, 16, 'hex');
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
  }

  const webCrypto = {
    subtle,
    randomUUID,
    getRandomValues(typedArray) {
      if (!ArrayBuffer.isView(typedArray)) throw new TypeError('Expected TypedArray');
      if (typedArray.byteLength > 65536) throw new Error('QuotaExceededError: max 65536 bytes');
      b.randomFill(typedArray, 0, typedArray.byteLength);
      return typedArray;
    },
  };
  g.crypto = webCrypto;
  g.CryptoKey = CryptoKey;
  internal.webCrypto = webCrypto;

  // -------------------------------------------------------------------------
  // Web Streams (`ReadableStream`, `WritableStream`, `TransformStream`)
  // -------------------------------------------------------------------------
  class CountQueuingStrategy {
    constructor({ highWaterMark }) { this.highWaterMark = highWaterMark; }
    size() { return 1; }
  }
  class ByteLengthQueuingStrategy {
    constructor({ highWaterMark }) { this.highWaterMark = highWaterMark; }
    size(chunk) { return chunk ? chunk.byteLength : 0; }
  }

  class ReadableStream {
    constructor(underlyingSource = {}, strategy = {}) {
      this._queue = [];
      this._waiters = [];
      this._closed = false;
      this._errored = false;
      this._error = undefined;
      this._locked = false;
      this._source = underlyingSource;
      this._strategy = strategy;
      const controller = {
        get desiredSize() { return 1; },
        enqueue: (chunk) => {
          if (this._closed || this._errored) return;
          if (this._waiters.length > 0) {
            const w = this._waiters.shift();
            w.resolve({ value: chunk, done: false });
          } else {
            this._queue.push(chunk);
          }
        },
        close: () => {
          if (this._closed) return;
          this._closed = true;
          while (this._waiters.length > 0) {
            this._waiters.shift().resolve({ value: undefined, done: true });
          }
        },
        error: (err) => {
          this._errored = true;
          this._error = err;
          while (this._waiters.length > 0) {
            this._waiters.shift().reject(err);
          }
        },
      };
      this._controller = controller;
      if (underlyingSource && typeof underlyingSource.start === 'function') {
        Promise.resolve(underlyingSource.start(controller)).catch((e) => controller.error(e));
      }
    }
    get locked() { return this._locked; }
    getReader() {
      if (this._locked) throw new TypeError('ReadableStream is locked');
      this._locked = true;
      const self = this;
      return {
        read() {
          if (self._queue.length > 0) return Promise.resolve({ value: self._queue.shift(), done: false });
          if (self._errored) return Promise.reject(self._error);
          if (self._closed) return Promise.resolve({ value: undefined, done: true });
          return new Promise((resolve, reject) => {
            self._waiters.push({ resolve, reject });
            if (self._source && typeof self._source.pull === 'function') {
              Promise.resolve(self._source.pull(self._controller)).catch((e) => self._controller.error(e));
            }
          });
        },
        releaseLock() { self._locked = false; },
        cancel(reason) {
          self._closed = true;
          self._queue.length = 0;
          if (self._source && typeof self._source.cancel === 'function') {
            return Promise.resolve(self._source.cancel(reason));
          }
          return Promise.resolve();
        },
      };
    }
    async pipeTo(dest) {
      const reader = this.getReader();
      const writer = dest.getWriter();
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          await writer.write(value);
        }
        await writer.close();
      } catch (err) {
        await writer.abort(err);
        throw err;
      } finally {
        reader.releaseLock();
        writer.releaseLock();
      }
    }
    pipeThrough(transform) {
      this.pipeTo(transform.writable).catch(() => {});
      return transform.readable;
    }
    async *[Symbol.asyncIterator]() {
      const reader = this.getReader();
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) return;
          yield value;
        }
      } finally {
        reader.releaseLock();
      }
    }
  }

  class WritableStream {
    constructor(underlyingSink = {}) {
      this._sink = underlyingSink;
      this._locked = false;
      this._closed = false;
      const controller = { error: () => {} };
      if (underlyingSink && typeof underlyingSink.start === 'function') {
        underlyingSink.start(controller);
      }
      this._controller = controller;
    }
    get locked() { return this._locked; }
    getWriter() {
      if (this._locked) throw new TypeError('WritableStream is locked');
      this._locked = true;
      const self = this;
      return {
        ready: Promise.resolve(),
        async write(chunk) {
          if (self._sink && typeof self._sink.write === 'function') {
            await self._sink.write(chunk, self._controller);
          }
        },
        async close() {
          self._closed = true;
          if (self._sink && typeof self._sink.close === 'function') {
            await self._sink.close();
          }
        },
        async abort(reason) {
          self._closed = true;
          if (self._sink && typeof self._sink.abort === 'function') {
            await self._sink.abort(reason);
          }
        },
        releaseLock() { self._locked = false; },
      };
    }
  }

  class TransformStream {
    constructor(transformer = {}) {
      let readableController;
      this.readable = new ReadableStream({
        start(c) { readableController = c; },
      });
      this.writable = new WritableStream({
        start() {
          if (transformer && typeof transformer.start === 'function') {
            return transformer.start(readableController);
          }
        },
        write(chunk) {
          if (transformer && typeof transformer.transform === 'function') {
            return transformer.transform(chunk, readableController);
          }
          readableController.enqueue(chunk);
        },
        close() {
          const done = transformer && typeof transformer.flush === 'function'
            ? Promise.resolve(transformer.flush(readableController))
            : Promise.resolve();
          return done.then(() => readableController.close());
        },
      });
    }
  }
  g.ReadableStream = ReadableStream;
  g.WritableStream = WritableStream;
  g.TransformStream = TransformStream;
  g.CountQueuingStrategy = CountQueuingStrategy;
  g.ByteLengthQueuingStrategy = ByteLengthQueuingStrategy;

  // -------------------------------------------------------------------------
  // Fetch API (`Headers`, `Request`, `Response`, `fetch`)
  // -------------------------------------------------------------------------
  class Headers {
    constructor(init) {
      this._map = new Map();
      if (init instanceof Headers) {
        for (const [k, v] of init.entries()) this.append(k, v);
      } else if (Array.isArray(init)) {
        for (const [k, v] of init) this.append(k, v);
      } else if (init && typeof init === 'object') {
        for (const k of Object.keys(init)) this.append(k, init[k]);
      }
    }
    append(name, value) {
      const k = String(name).toLowerCase();
      const v = String(value);
      const list = this._map.get(k);
      if (list) list.push(v);
      else this._map.set(k, [v]);
    }
    set(name, value) {
      this._map.set(String(name).toLowerCase(), [String(value)]);
    }
    get(name) {
      const list = this._map.get(String(name).toLowerCase());
      return list ? list.join(', ') : null;
    }
    getSetCookie() {
      const list = this._map.get('set-cookie');
      return list ? list.slice() : [];
    }
    has(name) { return this._map.has(String(name).toLowerCase()); }
    delete(name) { this._map.delete(String(name).toLowerCase()); }
    *entries() {
      const keys = Array.from(this._map.keys()).sort();
      for (const k of keys) yield [k, this._map.get(k).join(', ')];
    }
    *keys() { for (const [k] of this.entries()) yield k; }
    *values() { for (const [, v] of this.entries()) yield v; }
    [Symbol.iterator]() { return this.entries(); }
    forEach(cb, thisArg) { for (const [k, v] of this.entries()) cb.call(thisArg, v, k, this); }
  }

  function bodyToBuffer(body) {
    if (body === null || body === undefined) return Buffer.alloc(0);
    if (Buffer.isBuffer(body)) return body;
    if (typeof body === 'string') return Buffer.from(body, 'utf8');
    if (body instanceof URLSearchParams) return Buffer.from(body.toString(), 'utf8');
    if (body instanceof ArrayBuffer) return Buffer.from(body);
    if (ArrayBuffer.isView(body)) return Buffer.from(body.buffer, body.byteOffset, body.byteLength);
    return Buffer.from(String(body), 'utf8');
  }

  class Request {
    constructor(input, init = {}) {
      if (input instanceof Request) {
        this.url = input.url;
        this.method = (init.method || input.method || 'GET').toUpperCase();
        this.headers = new Headers(init.headers || input.headers);
        this._bodyBytes = init.body !== undefined ? bodyToBuffer(init.body) : input._bodyBytes;
        this.signal = init.signal || input.signal || null;
      } else {
        this.url = String(input);
        this.method = (init.method || 'GET').toUpperCase();
        this.headers = new Headers(init.headers);
        this._bodyBytes = init.body !== undefined ? bodyToBuffer(init.body) : null;
        this.signal = init.signal || null;
      }
      this.bodyUsed = false;
    }
    async arrayBuffer() {
      this.bodyUsed = true;
      const buf = this._bodyBytes || Buffer.alloc(0);
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    }
    async bytes() { this.bodyUsed = true; return new Uint8Array(this._bodyBytes || Buffer.alloc(0)); }
    async text() { this.bodyUsed = true; return (this._bodyBytes || Buffer.alloc(0)).toString('utf8'); }
    async json() { return JSON.parse(await this.text()); }
    clone() { return new Request(this); }
  }

  class Response {
    constructor(body = null, init = {}) {
      this.status = init.status !== undefined ? Number(init.status) : 200;
      this.statusText = init.statusText !== undefined ? String(init.statusText) : '';
      this.headers = new Headers(init.headers);
      this.url = init.url || '';
      this.redirected = Boolean(init.redirected);
      this.type = 'default';
      this.bodyUsed = false;
      this._bodyBytes = body === null || body === undefined ? Buffer.alloc(0) : bodyToBuffer(body);
      this.body = body === null || body === undefined ? null : new ReadableStream({
        start: (c) => {
          if (this._bodyBytes.length > 0) c.enqueue(new Uint8Array(this._bodyBytes));
          c.close();
        },
      });
    }
    get ok() { return this.status >= 200 && this.status < 300; }
    async arrayBuffer() {
      this.bodyUsed = true;
      return this._bodyBytes.buffer.slice(this._bodyBytes.byteOffset, this._bodyBytes.byteOffset + this._bodyBytes.byteLength);
    }
    async bytes() { this.bodyUsed = true; return new Uint8Array(this._bodyBytes); }
    async text() { this.bodyUsed = true; return this._bodyBytes.toString('utf8'); }
    async json() { return JSON.parse(await this.text()); }
    clone() {
      return new Response(this._bodyBytes, {
        status: this.status,
        statusText: this.statusText,
        headers: this.headers,
        url: this.url,
        redirected: this.redirected,
      });
    }
    static json(data, init = {}) {
      const h = new Headers(init.headers);
      if (!h.has('content-type')) h.set('content-type', 'application/json');
      return new Response(JSON.stringify(data), Object.assign({}, init, { headers: h }));
    }
    static redirect(url, status = 302) {
      return new Response(null, { status, headers: { location: String(url) } });
    }
    static error() {
      const r = new Response(null, { status: 0 });
      r.type = 'error';
      return r;
    }
  }
  g.Headers = Headers;
  g.Request = Request;
  g.Response = Response;
  g.fetch = async function fetch(input, init) {
    if (typeof internal.fetchTransport !== 'function') {
      // Lazily load http module which wires `internal.fetchTransport`.
      internal.loadBuiltin('http');
    }
    return internal.fetchTransport(input, init);
  };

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
      for (const k of keys) {
        const starIdx = k.indexOf('*');
        if (starIdx === -1) continue;
        const pre = k.slice(0, starIdx);
        const suf = k.slice(starIdx + 1);
        if (subpath.startsWith(pre) && subpath.endsWith(suf) && subpath.length >= pre.length + suf.length) {
          const star = subpath.slice(pre.length, subpath.length - suf.length);
          const hit = matchCondition(exportsField[k], conds);
          if (hit) return hit.replace('*', star);
        }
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

    if (request.startsWith('/') || request.startsWith('./') || request.startsWith('../')) {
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
  internal.registerBuiltin('perf_hooks', () => ({ performance: performanceObj }));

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
