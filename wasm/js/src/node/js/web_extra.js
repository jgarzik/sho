(function registerWebExtraGlobals(b, internal) {
  'use strict';
  const g = globalThis;
  const Buffer = g.Buffer;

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
        if (bytes.length < 16) throw new Error('OperationError: ciphertext shorter than authentication tag');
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
  internal.installLazyGlobal('crypto', webCrypto);
  internal.installLazyGlobal('CryptoKey', CryptoKey);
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
  internal.installLazyGlobal('ReadableStream', ReadableStream);
  internal.installLazyGlobal('WritableStream', WritableStream);
  internal.installLazyGlobal('TransformStream', TransformStream);
  internal.installLazyGlobal('CountQueuingStrategy', CountQueuingStrategy);
  internal.installLazyGlobal('ByteLengthQueuingStrategy', ByteLengthQueuingStrategy);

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
    if (body instanceof g.URLSearchParams) return Buffer.from(body.toString(), 'utf8');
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
      this._hasBody = body !== null && body !== undefined;
      this._bodyBytes = this._hasBody ? bodyToBuffer(body) : Buffer.alloc(0);
      this._bodyStream = undefined;
    }
    get body() {
      if (!this._hasBody) return null;
      if (this._bodyStream === undefined) {
        this._bodyStream = new ReadableStream({
          start: (c) => {
            if (this._bodyBytes.length > 0) c.enqueue(new Uint8Array(this._bodyBytes));
            c.close();
          },
        });
      }
      return this._bodyStream;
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
  internal.installLazyGlobal('Headers', Headers);
  internal.installLazyGlobal('Request', Request);
  internal.installLazyGlobal('Response', Response);
  internal.installLazyGlobal('fetch', async function fetch(input, init) {
    if (typeof internal.fetchTransport !== 'function') {
      // Lazily load http module which wires `internal.fetchTransport`.
      internal.loadBuiltin('http');
    }
    return internal.fetchTransport(input, init);
  });
});
