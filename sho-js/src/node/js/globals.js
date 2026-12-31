(function bootstrapNodeGlobals(b) {
  'use strict';

  const g = globalThis;
  const boot = b.bootConfig();
  const manifest = b.nodeManifest();

  const BUNDLE_WEB_CORE = manifest.bundles.web_core;
  const BUNDLE_WEB_EXTRA = manifest.bundles.web_extra;
  const MODULE_BUNDLES = manifest.moduleBundles;

  // Internal shared registry for per-module lazy built-ins.
  const builtinFactories = Object.create(null);
  const builtinCache = Object.create(null);
  const internal = Object.create(null);
  internal.binding = b;
  internal.boot = boot;
  internal.manifest = manifest;
  const RING_ERRNO_MAP = manifest.errnoMap;
  internal.makeRingError = function makeRingError(status, syscall, osErrno) {
    const key = typeof osErrno === 'number' && osErrno > 0 ? osErrno : status;
    const [code, desc] = RING_ERRNO_MAP[key] || RING_ERRNO_MAP[status] || ['EIO', 'i/o error'];
    const err = new Error(`${code}: ${desc}, ${syscall}`);
    err.code = code;
    err.errno = key;
    err.syscall = syscall;
    return err;
  };
  internal.SIGNAL_TO_NUM = Object.freeze(manifest.signals);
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
    const all = new Set([...b.builtinModules(), ...Object.keys(builtinFactories), ...Object.keys(MODULE_BUNDLES)]);
    return Array.from(all).sort();
  };

  // -------------------------------------------------------------------------
  // EventEmitter (shared by process, streams, net, http, workers, node:events)
  // -------------------------------------------------------------------------
  class EventEmitter {
    constructor() {
      this._events = null;
      this._maxListeners = undefined;
    }
    setMaxListeners(n) {
      this._maxListeners = n;
      return this;
    }
    getMaxListeners() {
      return this._maxListeners === undefined ? EventEmitter.defaultMaxListeners : this._maxListeners;
    }
    addListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      let ev = this._events;
      if (!ev) {
        ev = Object.create(null);
        this._events = ev;
      } else if (ev.newListener) {
        this.emit('newListener', type, listener.listener || listener);
        ev = this._events;
        if (!ev) {
          ev = Object.create(null);
          this._events = ev;
        }
      }
      const existing = ev[type];
      if (existing === undefined) {
        ev[type] = listener;
      } else if (typeof existing === 'function') {
        ev[type] = [existing, listener];
      } else {
        existing.push(listener);
      }
      return this;
    }
    prependListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      let ev = this._events;
      if (!ev) {
        ev = Object.create(null);
        this._events = ev;
      } else if (ev.newListener) {
        this.emit('newListener', type, listener.listener || listener);
        ev = this._events;
        if (!ev) {
          ev = Object.create(null);
          this._events = ev;
        }
      }
      const existing = ev[type];
      if (existing === undefined) {
        ev[type] = listener;
      } else if (typeof existing === 'function') {
        ev[type] = [listener, existing];
      } else {
        existing.unshift(listener);
      }
      return this;
    }
    once(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      const self = this;
      function wrapped(a, b) {
        self.removeListener(type, wrapped);
        const n = arguments.length;
        if (n === 0) return listener.call(self);
        if (n === 1) return listener.call(self, a);
        if (n === 2) return listener.call(self, a, b);
        return listener.apply(self, arguments);
      }
      wrapped.listener = listener;
      return this.on(type, wrapped);
    }
    prependOnceListener(type, listener) {
      if (typeof listener !== 'function') throw new TypeError('The "listener" argument must be of type Function');
      const self = this;
      function wrapped(a, b) {
        self.removeListener(type, wrapped);
        const n = arguments.length;
        if (n === 0) return listener.call(self);
        if (n === 1) return listener.call(self, a);
        if (n === 2) return listener.call(self, a, b);
        return listener.apply(self, arguments);
      }
      wrapped.listener = listener;
      return this.prependListener(type, wrapped);
    }
    removeListener(type, listener) {
      const ev = this._events;
      if (!ev) return this;
      const entry = ev[type];
      if (entry === undefined) return this;
      if (typeof entry === 'function') {
        if (entry === listener || entry.listener === listener) {
          delete ev[type];
          if (ev.removeListener) this.emit('removeListener', type, listener);
        }
        return this;
      }
      for (let i = entry.length - 1; i >= 0; i--) {
        if (entry[i] === listener || entry[i].listener === listener) {
          entry.splice(i, 1);
          if (entry.length === 0) delete ev[type];
          else if (entry.length === 1) ev[type] = entry[0];
          if (ev.removeListener) this.emit('removeListener', type, listener);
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
      const entry = this._events && this._events[type];
      if (!entry) return [];
      if (typeof entry === 'function') return [entry.listener || entry];
      return entry.map((fn) => fn.listener || fn);
    }
    rawListeners(type) {
      const entry = this._events && this._events[type];
      if (!entry) return [];
      if (typeof entry === 'function') return [entry];
      return entry.slice();
    }
    listenerCount(type) {
      const entry = this._events && this._events[type];
      if (!entry) return 0;
      return typeof entry === 'function' ? 1 : entry.length;
    }
    eventNames() {
      if (!this._events) return [];
      return Reflect.ownKeys(this._events);
    }
    emit(type, ...args) {
      const ev = this._events;
      const entry = ev && ev[type];
      if (!entry) {
        if (type === 'error') {
          const err = args[0];
          if (err instanceof Error) throw err;
          throw new Error(`Unhandled error.${err !== undefined ? ` (${String(err)})` : ''}`);
        }
        return false;
      }
      if (typeof entry === 'function') {
        entry.apply(this, args);
        return true;
      }
      const copy = entry.slice();
      for (let i = 0; i < copy.length; i++) {
        copy[i].apply(this, args);
      }
      return true;
    }
    _emit0(type) {
      const ev = this._events;
      const entry = ev && ev[type];
      if (!entry) {
        if (type === 'error') throw new Error('Unhandled error.');
        return false;
      }
      if (typeof entry === 'function') {
        entry.call(this);
        return true;
      }
      const copy = entry.slice();
      for (let i = 0; i < copy.length; i++) copy[i].call(this);
      return true;
    }
    _emit1(type, a1) {
      const ev = this._events;
      const entry = ev && ev[type];
      if (!entry) {
        if (type === 'error') {
          if (a1 instanceof Error) throw a1;
          throw new Error(`Unhandled error.${a1 !== undefined ? ` (${String(a1)})` : ''}`);
        }
        return false;
      }
      if (typeof entry === 'function') {
        entry.call(this, a1);
        return true;
      }
      const copy = entry.slice();
      for (let i = 0; i < copy.length; i++) copy[i].call(this, a1);
      return true;
    }
    _emit2(type, a1, a2) {
      const ev = this._events;
      const entry = ev && ev[type];
      if (!entry) {
        if (type === 'error') {
          if (a1 instanceof Error) throw a1;
          throw new Error(`Unhandled error.${a1 !== undefined ? ` (${String(a1)})` : ''}`);
        }
        return false;
      }
      if (typeof entry === 'function') {
        entry.call(this, a1, a2);
        return true;
      }
      const copy = entry.slice();
      for (let i = 0; i < copy.length; i++) copy[i].call(this, a1, a2);
      return true;
    }
  }
  Object.defineProperty(EventEmitter.prototype, 'on', {
    value: EventEmitter.prototype.addListener, writable: true, configurable: true,
  });
  Object.defineProperty(EventEmitter.prototype, 'off', {
    value: EventEmitter.prototype.removeListener, writable: true, configurable: true,
  });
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
      const buf = b.bufAlloc(size | 0);
      if (fill !== undefined && size > 0) {
        buf.fill(fill, 0, buf.length, encoding);
      }
      return buf;
    }

    static allocUnsafe(size) {
      if (typeof size !== 'number' || size < 0 || !Number.isFinite(size)) {
        throw new RangeError('The value of "size" is out of range');
      }
      return b.bufAlloc(size | 0);
    }

    static allocUnsafeSlow(size) {
      if (typeof size !== 'number' || size < 0 || !Number.isFinite(size)) {
        throw new RangeError('The value of "size" is out of range');
      }
      return b.bufAlloc(size | 0);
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
        return b.byteLength(string, encoding);
      }
      if (ArrayBuffer.isView(string)) return string.byteLength;
      if (string instanceof ArrayBuffer) return string.byteLength;
      if (typeof SharedArrayBuffer !== 'undefined' && string instanceof SharedArrayBuffer) return string.byteLength;
      throw new TypeError('The "string" argument must be of type string or an instance of Buffer or ArrayBuffer');
    }

    static concat(list, totalLength) {
      return b.bufConcat(list, totalLength);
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
      return b.bufIndexOf(this, val, byteOffset === undefined ? 0 : (byteOffset | 0), encoding);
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
  b.setNodeHook('bufferProto', Buffer.prototype);
  internal.toBuf = function toBuf(data, enc) {
    if (Buffer.isBuffer(data)) return data;
    if (typeof data === 'string') return Buffer.from(data, enc || 'utf8');
    if (ArrayBuffer.isView(data)) return Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (data instanceof ArrayBuffer) return Buffer.from(data);
    throw new TypeError('Data must be string, Buffer, TypedArray, or ArrayBuffer');
  };
  internal.wrapBuf = function wrapBuf(u8) {
    if (Buffer.isBuffer(u8)) return u8;
    if (u8 instanceof Uint8Array) return new Buffer(u8.buffer, u8.byteOffset, u8.byteLength);
    return Buffer.from(u8);
  };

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

  let ttyResizeWatching = false;
  function ensureTtyResizeWatch() {
    if (!ttyResizeWatching) {
      ttyResizeWatching = true;
      b.ttyWatchResize();
    }
  }

  function makeStdioWritable(fd) {
    const s = new EventEmitter();
    s.fd = fd;
    s.writable = true;
    const initialTty = b.ttyInfo(fd);
    if (initialTty.isTTY) {
      s.isTTY = true;
      Object.defineProperty(s, 'columns', {
        enumerable: true,
        configurable: true,
        get() { return s.isTTY ? b.ttyInfo(fd).columns : undefined; },
      });
      Object.defineProperty(s, 'rows', {
        enumerable: true,
        configurable: true,
        get() { return s.isTTY ? b.ttyInfo(fd).rows : undefined; },
      });
      s.getWindowSize = function getWindowSize() {
        const t = b.ttyInfo(fd);
        return [t.columns, t.rows];
      };
      s.getColorDepth = function getColorDepth(env = g.process.env) {
        return internal.computeColorDepth(env, Boolean(s.isTTY));
      };
      s.hasColors = function hasColors(count, env) {
        if (typeof count === 'object' && count !== null) { env = count; count = 16; }
        const depth = s.getColorDepth(env || g.process.env);
        const needed = count === undefined ? 16 : Number(count);
        return (1 << depth) >= needed;
      };
      s.cursorTo = function cursorTo(x, y, cb) { return internal.ansiCursorTo(s, x, y, cb); };
      s.moveCursor = function moveCursor(dx, dy, cb) { return internal.ansiMoveCursor(s, dx, dy, cb); };
      s.clearLine = function clearLine(dir, cb) { return internal.ansiClearLine(s, dir, cb); };
      s.clearScreenDown = function clearScreenDown(cb) { return internal.ansiClearScreenDown(s, cb); };
      const origAdd = EventEmitter.prototype.addListener.bind(s);
      const origPrepend = EventEmitter.prototype.prependListener.bind(s);
      s.addListener = function addListener(type, listener) {
        origAdd(type, listener);
        if (type === 'resize') ensureTtyResizeWatch();
        return s;
      };
      s.on = s.addListener;
      s.prependListener = function prependListener(type, listener) {
        origPrepend(type, listener);
        if (type === 'resize') ensureTtyResizeWatch();
        return s;
      };
    }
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

  internal.computeColorDepth = function computeColorDepth(env, isTTY) {
    const e = env || {};
    if (e.FORCE_COLOR !== undefined && e.FORCE_COLOR !== '') {
      const fc = String(e.FORCE_COLOR).toLowerCase();
      if (fc === '0' || fc === 'false') return 1;
      if (fc === '1' || fc === 'true') return 4;
      if (fc === '2') return 8;
      if (fc === '3') return 24;
      return 4;
    }
    if (e.NO_COLOR !== undefined && e.NO_COLOR !== '') return 1;
    if (e.NODE_DISABLE_COLORS !== undefined && e.NODE_DISABLE_COLORS !== '') return 1;
    if (!isTTY) return 1;
    const ct = String(e.COLORTERM || '').toLowerCase();
    if (ct === 'truecolor' || ct === '24bit') return 24;
    const term = String(e.TERM || '').toLowerCase();
    if (term === 'dumb') return 1;
    if (term.includes('256color')) return 8;
    if (term.includes('color') || term.includes('xterm') || term.includes('screen') || term.includes('vt100') || term.includes('ansi')) return 4;
    return 4;
  };
  internal.ansiCursorTo = function ansiCursorTo(stream, x, y, cb) {
    if (typeof y === 'function') { cb = y; y = undefined; }
    if (stream === null || stream === undefined) {
      if (typeof cb === 'function') g.process.nextTick(cb);
      return true;
    }
    if (typeof x !== 'number') throw new TypeError('The "x" argument must be of type number');
    const seq = typeof y === 'number' ? `\x1b[${y + 1};${x + 1}H` : `\x1b[${x + 1}G`;
    return stream.write(seq, cb);
  };
  internal.ansiMoveCursor = function ansiMoveCursor(stream, dx, dy, cb) {
    if (stream === null || stream === undefined) {
      if (typeof cb === 'function') g.process.nextTick(cb);
      return true;
    }
    let seq = '';
    if (dx < 0) seq += `\x1b[${-dx}D`;
    else if (dx > 0) seq += `\x1b[${dx}C`;
    if (dy < 0) seq += `\x1b[${-dy}A`;
    else if (dy > 0) seq += `\x1b[${dy}B`;
    if (!seq) {
      if (typeof cb === 'function') g.process.nextTick(cb);
      return true;
    }
    return stream.write(seq, cb);
  };
  internal.ansiClearLine = function ansiClearLine(stream, dir, cb) {
    if (stream === null || stream === undefined) {
      if (typeof cb === 'function') g.process.nextTick(cb);
      return true;
    }
    const seq = dir < 0 ? '\x1b[1K' : dir > 0 ? '\x1b[0K' : '\x1b[2K';
    return stream.write(seq, cb);
  };
  internal.ansiClearScreenDown = function ansiClearScreenDown(stream, cb) {
    if (stream === null || stream === undefined) {
      if (typeof cb === 'function') g.process.nextTick(cb);
      return true;
    }
    return stream.write('\x1b[0J', cb);
  };

  function makeStdinReadable() {
    const s = new EventEmitter();
    s.fd = 0;
    if (b.ttyInfo(0).isTTY) {
      s.isTTY = true;
      s.isRaw = false;
      s.setRawMode = function setRawMode(flag) {
        const en = Boolean(flag);
        b.ttySetRaw(0, en);
        s.isRaw = en;
        return s;
      };
    }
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
      const buf = internal.wrapBuf(raw);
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
      s._readUd = b.fsReadAsync(handle, 65536, null, (status, data, osErrno) => {
        s._reading = false;
        s._readUd = 0;
        if (s.destroyed) return;
        if (status < 0) {
          if (status === -7) return; // canceled
          const err = internal.makeRingError(status, 'read', osErrno);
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
  proc.execArgv = Array.isArray(boot.execArgv) ? boot.execArgv.slice() : [];
  internal.sandboxArgv = Array.isArray(boot.sandboxArgv) ? boot.sandboxArgv.slice() : [];
  proc.env = new Proxy(b.createEnvProxy(), {
    defineProperty(target, key, desc) {
      // Descriptors must update the same string store as assignments.
      if (!('value' in desc) || !desc.enumerable ||
          !desc.configurable || !desc.writable) {
        const err = new TypeError('Invalid process.env property descriptor');
        err.code = 'ERR_INVALID_OBJECT_DEFINE_PROPERTY';
        throw err;
      }
      target[key] = desc.value;
      return true;
    },
  });
  proc.getuid = () => getOsInfo().uid;
  proc.getgid = () => getOsInfo().gid;
  proc.platform = 'linux';
  proc.arch = 'x64';
  // Node 22.12 enabled synchronous require(esm) and module.exports interop.
  proc.versions = {
    node: '22.12.0', shojs: boot.version, v8: '0.0.0', modules: '127'
  };
  proc.version = 'v' + proc.versions.node;
  proc.features = { require_module: true };
  proc.release = { name: 'node' };
  proc.stdout = makeStdioWritable(1);
  proc.stderr = makeStdioWritable(2);
  proc.stdin = makeStdinReadable();
  b.setNodeHook('ttyResizeHandler', () => {
    if (proc.stdout.isTTY) proc.stdout.emit('resize');
    if (proc.stderr.isTTY) proc.stderr.emit('resize');
  });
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

  // Shared newline-delimited JSON / structured-clone IPC channel over an
  // `AF_UNIX` `SOCK_STREAM` socketpair fd (used by `child_process.fork()` and
  // forked child `process.{send,disconnect,connected,channel}`).
  internal.attachIpcChannel = function attachIpcChannel(fd, emitter, serialization, initialRefed, opts) {
    const autoRef = Boolean(opts && opts.autoRefOnListener);
    const onChannelClose = opts && typeof opts.onClose === 'function' ? opts.onClose : null;
    const isAdv = serialization === 'advanced';
    let connected = true;
    let closing = false;
    let fdClosed = false;
    let disconnectEmitted = false;
    let refed = Boolean(initialRefed);
    let readUd = 0;
    const recvChunks = [];
    const pendingMessages = [];
    let flushScheduled = false;
    const writeQueue = [];
    let writing = false;

    const makeClosedErr = () => {
      const err = new Error('Channel closed');
      err.code = 'ERR_IPC_CHANNEL_CLOSED';
      return err;
    };

    const failPendingWrites = () => {
      while (writeQueue.length > 0) {
        const queued = writeQueue.shift();
        if (queued.cb) {
          const err = makeClosedErr();
          g.process.nextTick(() => queued.cb(err));
        }
      }
    };

    const emitDisconnectOnce = () => {
      if (disconnectEmitted) return;
      disconnectEmitted = true;
      g.process.nextTick(() => {
        emitter.emit('disconnect');
        if (onChannelClose) onChannelClose();
      });
    };

    const closeFdNow = () => {
      if (fdClosed) return;
      fdClosed = true;
      if (readUd) {
        const ud = readUd;
        readUd = 0;
        b.ioCancel(ud);
      }
      try { b.fsCloseSync(fd); } catch (_) {}
    };

    const finishDisconnect = () => {
      if (!connected && fdClosed) return;
      connected = false;
      closing = true;
      emitter.connected = false;
      closeFdNow();
      failPendingWrites();
      emitDisconnectOnce();
    };

    const flushPendingMessages = () => {
      flushScheduled = false;
      while (pendingMessages.length > 0 && emitter.listenerCount('message') > 0) {
        const msg = pendingMessages.shift();
        emitter.emit('message', msg, undefined);
      }
    };

    const schedulePendingFlush = () => {
      if (pendingMessages.length > 0 && !flushScheduled) {
        flushScheduled = true;
        g.process.nextTick(flushPendingMessages);
      }
    };

    const encodeMsg = (msg) => {
      if (isAdv) {
        if (!internal.serializeStructured) internal.loadBuiltin('worker_threads');
        return internal.serializeStructured(msg) + '\n';
      }
      return JSON.stringify(msg) + '\n';
    };

    const decodeLine = (line) => {
      if (isAdv) {
        if (!internal.deserializeStructured) internal.loadBuiltin('worker_threads');
        return internal.deserializeStructured(line);
      }
      return JSON.parse(line);
    };

    const pumpWrite = () => {
      if (writing) return;
      if (writeQueue.length === 0) {
        if (closing && !fdClosed) {
          closeFdNow();
          emitDisconnectOnce();
        }
        return;
      }
      writing = true;
      const item = writeQueue.shift();
      const buf = item.buf;
      let off = 0;
      const step = () => {
        if (fdClosed) {
          writing = false;
          const err = makeClosedErr();
          if (item.cb) item.cb(err);
          failPendingWrites();
          return;
        }
        if (off >= buf.length) {
          writing = false;
          if (item.cb) item.cb(null);
          pumpWrite();
          return;
        }
        const slice = off === 0 ? buf : buf.subarray(off);
        b.fsWriteAsync(fd, slice, null, (st, osErrno) => {
          if (st <= 0) {
            writing = false;
            const err = st < 0 ? internal.makeRingError(st, 'write', osErrno) : makeClosedErr();
            if (st === 0) err.code = 'ERR_IPC_CHANNEL_CLOSED';
            if (item.cb) item.cb(err);
            else emitter.emit('error', err);
            finishDisconnect();
            return;
          }
          off += st;
          step();
        });
      };
      step();
    };

    const pumpRead = () => {
      if (!connected || closing || fdClosed || readUd) return;
      readUd = b.fsReadAsync(fd, 65536, null, (status, data, osErrno) => {
        readUd = 0;
        if (!connected || closing || fdClosed) return;
        if (status < 0) {
          if (status === -7) return; // canceled
          // Linux AF_UNIX stream sockets return ECONNRESET (104) when peer closes
          // with unread data; treat peer-closed errors as clean disconnect (matching Node).
          if (status === -2 || osErrno === 104 || osErrno === 32 || osErrno === 107 || osErrno === 108) {
            finishDisconnect();
            return;
          }
          emitter.emit('error', internal.makeRingError(status, 'read', osErrno));
          finishDisconnect();
          return;
        }
        if (status === 0) {
          finishDisconnect();
          return;
        }
        const chunk = internal.wrapBuf(data);
        if (chunk.indexOf(0x0a) === -1) {
          recvChunks.push(chunk);
          pumpRead();
          return;
        }
        const full = recvChunks.length === 0 ? chunk : Buffer.concat([...recvChunks, chunk]);
        recvChunks.length = 0;
        let nl;
        let offset = 0;
        while ((nl = full.indexOf(0x0a, offset)) !== -1) {
          const line = full.subarray(offset, nl).toString('utf8');
          offset = nl + 1;
          if (!line) continue;
          let msg;
          try {
            msg = decodeLine(line);
          } catch (e) {
            emitter.emit('error', e);
            continue;
          }
          if (emitter.listenerCount('message') > 0 && pendingMessages.length === 0) {
            emitter.emit('message', msg, undefined);
            if (!connected || closing || fdClosed) return;
          } else {
            pendingMessages.push(msg);
          }
        }
        if (offset < full.length) {
          recvChunks.push(Buffer.from(full.subarray(offset)));
        }
        pumpRead();
      }, refed);
    };

    const channel = {
      fd,
      ref() {
        refed = true;
        if (readUd) b.ioSetRef(readUd, true);
        return channel;
      },
      unref() {
        refed = false;
        if (readUd) b.ioSetRef(readUd, false);
        return channel;
      },
      close() {
        emitter.disconnect();
      },
    };

    const syncListenerState = (ev) => {
      if (ev !== undefined && ev !== 'message') return;
      if (emitter.listenerCount('message') > 0) {
        if (autoRef && connected) channel.ref();
        schedulePendingFlush();
      } else if (autoRef && connected) {
        channel.unref();
      }
    };
    const origAdd = emitter.addListener.bind(emitter);
    const origPrepend = emitter.prependListener.bind(emitter);
    const origRemove = emitter.removeListener.bind(emitter);
    const origRemoveAll = emitter.removeAllListeners.bind(emitter);
    emitter.addListener = function addListener(ev, fn) {
      origAdd(ev, fn);
      syncListenerState(ev);
      return emitter;
    };
    emitter.on = emitter.addListener;
    emitter.prependListener = function prependListener(ev, fn) {
      origPrepend(ev, fn);
      syncListenerState(ev);
      return emitter;
    };
    emitter.removeListener = function removeListener(ev, fn) {
      origRemove(ev, fn);
      syncListenerState(ev);
      return emitter;
    };
    emitter.off = emitter.removeListener;
    emitter.removeAllListeners = function removeAllListeners(ev) {
      origRemoveAll(ev);
      syncListenerState(ev);
      return emitter;
    };

    emitter.connected = true;
    emitter.channel = channel;
    emitter.send = function send(message, sendHandle, options, callback) {
      if (typeof sendHandle === 'function') { callback = sendHandle; sendHandle = undefined; options = undefined; }
      else if (typeof options === 'function') { callback = options; options = undefined; }
      if (message === undefined) {
        const err = new TypeError('The "message" argument must be specified');
        err.code = 'ERR_MISSING_ARGS';
        throw err;
      }
      if (!connected || closing || fdClosed) {
        const err = makeClosedErr();
        if (typeof callback === 'function') {
          g.process.nextTick(() => callback(err));
          return false;
        }
        g.process.nextTick(() => emitter.emit('error', err));
        return false;
      }
      const line = encodeMsg(message);
      const buf = Buffer.from(line, 'utf8');
      const cb = typeof callback === 'function' ? callback : null;
      // Attempt synchronous non-blocking write when the queue is empty (matching
      // libuv `uv_try_write`) so sequential `process.send(...)` calls before
      // `process.exit()` are already flushed into the kernel socket buffer.
      let off = 0;
      if (!writing && writeQueue.length === 0) {
        try {
          while (off < buf.length) {
            const slice = off === 0 ? buf : buf.subarray(off);
            const n = b.fsWriteNonblock(fd, slice);
            if (n <= 0) break;
            off += n;
          }
        } catch (err) {
          if (cb) g.process.nextTick(() => cb(err));
          else g.process.nextTick(() => emitter.emit('error', err));
          finishDisconnect();
          return false;
        }
        if (off >= buf.length) {
          if (cb) g.process.nextTick(() => cb(null));
          return true;
        }
      }
      writeQueue.push({ buf: off === 0 ? buf : buf.subarray(off), cb });
      pumpWrite();
      return true;
    };
    emitter.disconnect = function disconnect() {
      if (!connected || closing) return;
      connected = false;
      closing = true;
      emitter.connected = false;
      if (readUd) {
        const ud = readUd;
        readUd = 0;
        b.ioCancel(ud);
      }
      if (!writing && writeQueue.length === 0) {
        closeFdNow();
        emitDisconnectOnce();
      }
    };

    pumpRead();
    return channel;
  };

  if (boot.ipcFd > 0) {
    internal.attachIpcChannel(boot.ipcFd, proc, boot.ipcSerialization || 'json', false, {
      autoRefOnListener: true,
    });
  }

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
  internal.kPromisifyCustom = kPromisifyCustom;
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
  const inspectCustom = Symbol.for('nodejs.util.inspect.custom');
  function inspectCollection(open, close, parts, depth, opts) {
    if (!parts.length) return open + close;
    const flat = open + ' ' + parts.join(', ') + ' ' + close;
    const width = opts.colors ? flat.replace(/\x1b\[\d+m/g, '').length : flat.length;
    const indent = '  '.repeat(depth);
    if (width + indent.length <= (opts.breakLength ?? 80) && !flat.includes('\n')) {
      return flat;
    }
    const pad = indent + '  ';
    return open + '\n' + pad + parts.join(',\n' + pad) + '\n' + indent + close;
  }
  function inspectValue(val, depth = 2, seen = new Set(), opts = {}) {
    if (val === null) return 'null';
    const t = typeof val;
    if (t === 'undefined') return 'undefined';
    if (t === 'boolean' || t === 'number') return Object.is(val, -0) ? '-0' : String(val);
    if (t === 'bigint') return `${val}n`;
    if (t === 'symbol') return val.toString();
    if (t === 'string') {
      const escaped = val.replace(/[\\'\x00-\x1f\x7f-\x9f]/g, ch => {
        switch (ch) {
          case '\b': return '\\b';
          case '\t': return '\\t';
          case '\n': return '\\n';
          case '\f': return '\\f';
          case '\r': return '\\r';
          case '\\': case "'": return '\\' + ch;
          default:
            const hex = ch.charCodeAt(0).toString(16).toUpperCase();
            return '\\x' + hex.padStart(2, '0');
        }
      });
      const quoted = "'" + escaped + "'";
      return opts.colors ? '\x1b[32m' + quoted + '\x1b[39m' : quoted;
    }
    if (seen.has(val)) return '[Circular]';
    if (opts.customInspect !== false) {
      const hook = val[inspectCustom];
      if (typeof hook === 'function' && hook !== internal.inspect) {
        const options = { colors: false, depth: 2, ...opts };
        const result = hook.call(val, depth, options, internal.inspect);
        if (typeof result === 'string') return result;
        if (result !== val) {
          seen.add(val);
          try { return inspectValue(result, depth, seen, opts); }
          finally { seen.delete(val); }
        }
      }
    }
    if (t === 'function') {
      const tag = Object.prototype.toString.call(val).slice(8, -1);
      const kind = tag === 'AsyncFunction' || tag === 'GeneratorFunction' ||
        tag === 'AsyncGeneratorFunction' ? tag : 'Function';
      return val.name ? `[${kind}: ${val.name}]` : `[${kind} (anonymous)]`;
    }
    if (val instanceof Error) return val.stack || `[${Error.prototype.toString.call(val)}]`;
    if (val instanceof Date) return Number.isNaN(val.getTime()) ? 'Invalid Date' : val.toISOString();
    if (val instanceof RegExp) return val.toString();
    if (Buffer.isBuffer(val)) {
      const hex = [];
      const lim = Math.min(val.length, 50);
      for (let i = 0; i < lim; i++) hex.push(val[i].toString(16).padStart(2, '0'));
      const more = val.length > 50 ? ` ... ${val.length - 50} more bytes` : '';
      return `<Buffer ${hex.join(' ')}${more}>`;
    }
    if (depth < 0) return Array.isArray(val) ? '[Array]' : '[Object]';
    const next = depth === null ? null : depth - 1;
    const render = item => inspectValue(item, next, seen, opts);
    seen.add(val);
    try {
      if (Array.isArray(val)) {
        const items = val.map(render);
        return inspectCollection('[', ']', items, seen.size - 1, opts);
      }
      if (val instanceof Map) {
        const items = [];
        for (const [k, v] of val) items.push(`${render(k)} => ${render(v)}`);
        return `Map(${val.size}) { ${items.join(', ')} }`;
      }
      if (val instanceof Set) {
        const items = [];
        for (const v of val) items.push(render(v));
        return `Set(${val.size}) { ${items.join(', ')} }`;
      }
      // Inspection must not invoke a user-supplied constructor getter.
      const proto = Object.getPrototypeOf(val);
      const ctor = proto && Object.getOwnPropertyDescriptor(proto, 'constructor');
      const name = typeof ctor?.value === 'function' && ctor.value.name;
      const prefix = name && name !== 'Object' ? name + ' ' : '';
      const keys = Object.keys(val);
      if (keys.length === 0) return prefix + '{}';
      const parts = keys.map((k) => `${/^[A-Za-z_$][\w$]*$/.test(k) ? k : inspectValue(k, 0, seen)}: ${render(val[k])}`);
      return inspectCollection(prefix + '{', '}', parts, seen.size - 1, opts);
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
      for (const key of Object.getOwnPropertyNames(Console.prototype)) {
        if (key !== 'constructor' && !key.startsWith('_')) {
          this[key] = this[key].bind(this);
        }
      }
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
    const desc = Object.getOwnPropertyDescriptor(g, name);
    if (desc && desc.get === expected) {
      Object.defineProperty(g, name, {
        value: val,
        writable: true,
        enumerable: true,
        configurable: true,
      });
    }
    delete lazyGlobalGetters[name];
  };
  function defineLazyGlobal(name, bundleId) {
    let loading = false;
    const getter = function lazyGlobalGet() {
      if (loading) return undefined;
      loading = true;
      try {
        b.ensureBundleLoaded(bundleId);
        return g[name];
      } finally {
        loading = false;
      }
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
  for (const name of manifest.webCoreGlobals) {
    defineLazyGlobal(name, BUNDLE_WEB_CORE);
  }
  for (const name of manifest.webExtraGlobals) {
    defineLazyGlobal(name, BUNDLE_WEB_EXTRA);
  }

  // -------------------------------------------------------------------------
  // CommonJS Module Loader (`require`, `Module`, backed by Rust `node/loader.rs`)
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
  function resolveCjsFilename(request, parentDir) {
    return b.resolveModule(String(request), parentDir || b.cwd(), false);
  }

  // A site represents a module transition, anchored at module entry.
  class CallSite {
    constructor([file, line, column]) {
      this.file = file;
      this.line = line;
      this.column = column;
    }
    getFileName() { return this.file; }
    getScriptNameOrSourceURL() { return this.file; }
    getFunctionName() { return null; }
    getMethodName() { return null; }
    getTypeName() { return null; }
    getLineNumber() { return this.line; }
    getColumnNumber() { return this.column; }
    isToplevel() { return true; }
    isConstructor() { return false; }
    isEval() { return false; }
    isNative() { return false; }
    toString() { return this.file; }
  }

  const stackError = Error;
  const defineStack = Object.defineProperty;
  const stackDescriptor = Object.getOwnPropertyDescriptor;
  b.setNodeHook('captureStackTrace', function captureStackTrace(target, omit) {
    const active = b.captureStackFiles(omit);
    if (!active.length && CjsModule._main) active.push([CjsModule._main.filename, null, null]);
    // Avoid invoking user-defined limit getters during construction.
    const limit = stackDescriptor(stackError, 'stackTraceLimit')?.value;
    const files = active.slice(0, typeof limit === 'number' ? Math.max(0, limit) : 0);
    let formatted = false;
    let stack;
    defineStack(target, 'stack', {
      configurable: true,
      get() {
        if (!formatted) {
          const sites = files.map(file => new CallSite(file));
          const prepare = stackError.prepareStackTrace;
          stack = typeof prepare === 'function'
            ? prepare(target, sites)
            : stackError.prototype.toString.call(target) +
              sites.map(site => '\n    at ' + site).join('');
          formatted = true;
        }
        return stack;
      },
      set(value) { stack = value; formatted = true; },
    });
  });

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
    load(filename) {
      this.filename = filename;
      this.path = posixDirname(filename);
      const ext = filename.slice(filename.lastIndexOf('.'));
      const loader = CjsModule._extensions[ext] || CjsModule._extensions['.js'];
      loader(this, filename);
      this.loaded = true;
    }
    _compile(source, filename) {
      const fn = b.compileCjsWrapper(source, filename);
      const req = makeRequireFunction(this);
      return fn.call(this.exports, this.exports, req, this, filename, this.path);
    }
    require(id) {
      return loadCjsModule(id, this, false);
    }
  }
  const defaultRequire = CjsModule.prototype.require;
  const defaultCompile = CjsModule.prototype._compile;
  CjsModule.Module = CjsModule;
  CjsModule._nodeModulePaths = function _nodeModulePaths(from) {
    if (typeof from !== 'string') throw new TypeError('Expected a path');
    let dir = posixNormalize(from.startsWith('/') ? from : b.cwd() + '/' + from);
    const paths = [];
    while (dir !== '/') {
      if (!dir.endsWith('/node_modules')) paths.push(dir + '/node_modules');
      dir = posixDirname(dir);
    }
    paths.push('/node_modules');
    return paths;
  };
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
    // A loaded module survives unlink. Always consult the public cache
    // so deletion forces a new resolution and failed loads can be retried.
    const paths = Object.create(null);
    const dir = mod.path;
    let lastId = paths;
    let lastPath;
    function require(id) {
      if (mod.require !== defaultRequire) return mod.require(id);
      if (id === lastId && mod.path === dir) {
        const cached = CjsModule._cache[lastPath];
        if (cached !== undefined) return cached.exports;
      }
      if (typeof id !== 'string' || mod.path !== dir) {
        return loadCjsModule(id, mod, false);
      }
      const path = paths[id];
      if (path !== undefined) {
        const cached = CjsModule._cache[path];
        if (cached !== undefined) return cached.exports;
      }
      const value = loadCjsModule(id, mod, false, paths);
      if (paths[id] !== undefined) {
        lastPath = paths[id];
        lastId = id;
      }
      return value;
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

  function readSource(filename) {
    const bytes = b.fsReadFileSync(filename);
    return b.decodeBytes(bytes, 0, bytes.length, 'utf8');
  }
  function loadJs(mod, filename) {
    mod._compile(readSource(filename), filename);
  }
  CjsModule._extensions['.js'] = loadJs;
  CjsModule._extensions['.cjs'] = CjsModule._extensions['.js'];
  CjsModule._extensions['.ts'] = CjsModule._extensions['.js'];
  CjsModule._extensions['.cts'] = CjsModule._extensions['.js'];
  CjsModule._extensions['.mjs'] = function loadEsm(mod, filename) {
    mod.exports = b.requireEsmSync(filename);
  };
  CjsModule._extensions['.mts'] = CjsModule._extensions['.mjs'];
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

  function loadCjsModule(request, parent, isMain, paths) {
    const resolved = resolveCjsFilename(request, parent ? parent.path : b.cwd());
    if (resolved.startsWith('node:')) {
      return internal.loadBuiltin(resolved);
    }
    if (paths) paths[request] = resolved;
    if (Object.prototype.hasOwnProperty.call(CjsModule._cache, resolved)) {
      return CjsModule._cache[resolved].exports;
    }
    if (b.isFileEsm(resolved)) {
      const mod = new CjsModule(resolved, parent);
      if (isMain) {
        mod.id = '.';
        CjsModule._main = mod;
      }
      if (parent && parent.children) parent.children.push(mod);
      mod.exports = b.requireEsmSync(resolved);
      mod.loaded = true;
      CjsModule._cache[resolved] = mod;
      return mod.exports;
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
      // Avoid retaining loader and compiler frames through every nested
      // require. Respect both extension hooks and patched _compile methods.
      if (loader !== loadJs) {
        loader(mod, resolved);
      } else {
        const compile = mod._compile;
        const source = readSource(resolved);
        if (compile === defaultCompile) {
          const fn = b.compileCjsWrapper(source, resolved);
          const req = makeRequireFunction(mod);
          fn.call(mod.exports, mod.exports, req, mod, resolved, mod.path);
        } else {
          compile.call(mod, source, resolved);
        }
      }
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
    get Blob() { return g.Blob; },
    get File() { return g.File; },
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
  b.setNodeHook('adoptMainModule', (mod, req) => {
    Object.setPrototypeOf(mod, CjsModule.prototype);
    if (mod.require === req) delete mod.require;
    CjsModule._main = mod;
    CjsModule._cache[mod.filename] = mod;
    const realReq = makeRequireFunction(mod);
    Object.defineProperty(req, 'resolve', { value: realReq.resolve, writable: true, enumerable: true, configurable: true });
    Object.defineProperty(req, 'cache', { value: CjsModule._cache, writable: true, enumerable: true, configurable: true });
    Object.defineProperty(req, 'extensions', { value: CjsModule._extensions, writable: true, enumerable: true, configurable: true });
    Object.defineProperty(req, 'main', { value: mod, writable: true, enumerable: true, configurable: true });
    return realReq;
  });
  b.setNodeHook('runCjsFile', (absPath, src) => {
    const resolved = posixNormalize(absPath);
    const mod = new CjsModule(resolved, null);
    mod.id = '.';
    CjsModule._main = mod;
    CjsModule._cache[resolved] = mod;
    mod._compile(src, resolved);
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
