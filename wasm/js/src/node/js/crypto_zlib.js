(function registerCryptoZlibBuiltins(b, internal) {
  'use strict';
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // node:crypto (backed by pure-Rust HostServiceBroker + OP_RANDOM_BYTES)
  // -------------------------------------------------------------------------
  function toBuf(data, enc) {
    if (Buffer.isBuffer(data)) return data;
    if (typeof data === 'string') return Buffer.from(data, enc || 'utf8');
    if (ArrayBuffer.isView(data)) return Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (data instanceof ArrayBuffer) return Buffer.from(data);
    throw new TypeError('Data must be string, Buffer, TypedArray, or ArrayBuffer');
  }

  function toBufCopy(data, enc) {
    if (typeof data === 'string') return Buffer.from(data, enc || 'utf8');
    return Buffer.from(toBuf(data, enc));
  }

  function wrapBuf(u8) {
    return new Buffer(u8.buffer, u8.byteOffset, u8.byteLength);
  }

  class Hash {
    constructor(alg) { this._alg = String(alg); this._chunks = []; this._finalized = false; }
    update(data, enc) {
      if (this._finalized) throw new Error('Digest already called');
      this._chunks.push(toBufCopy(data, enc));
      return this;
    }
    copy() {
      const h = new Hash(this._alg);
      h._chunks = this._chunks.slice();
      return h;
    }
    digest(enc) {
      this._finalized = true;
      const input = this._chunks.length === 1 ? this._chunks[0] : Buffer.concat(this._chunks);
      const u8 = b.cryptoHash(this._alg, input);
      return enc ? b.decodeBytes(u8, 0, u8.length, enc) : wrapBuf(u8);
    }
  }

  class Hmac {
    constructor(alg, key) { this._alg = String(alg); this._key = toBufCopy(key); this._chunks = []; }
    update(data, enc) { this._chunks.push(toBufCopy(data, enc)); return this; }
    digest(enc) {
      const input = this._chunks.length === 1 ? this._chunks[0] : Buffer.concat(this._chunks);
      const u8 = b.cryptoHmac(this._alg, this._key, input);
      return enc ? b.decodeBytes(u8, 0, u8.length, enc) : wrapBuf(u8);
    }
  }

  function isAeadCipher(alg) {
    const a = alg.toLowerCase();
    return a.endsWith('-gcm') || a === 'chacha20-poly1305';
  }

  class CipherBase {
    constructor(encrypt, alg, key, iv) {
      this._encrypt = encrypt;
      this._alg = String(alg).toLowerCase();
      this._key = toBufCopy(key);
      this._iv = iv ? toBufCopy(iv) : Buffer.alloc(0);
      this._aad = Buffer.alloc(0);
      this._tag = Buffer.alloc(0);
      this._chunks = [];
    }
    setAAD(buf) { this._aad = toBufCopy(buf); return this; }
    setAuthTag(buf) { this._tag = toBufCopy(buf); return this; }
    getAuthTag() { return this._tag; }
    update(data, inEnc, outEnc) {
      this._chunks.push(toBufCopy(data, inEnc));
      return outEnc ? '' : Buffer.alloc(0);
    }
    final(outEnc) {
      const input = Buffer.concat(this._chunks);
      const raw = Buffer.from(b.cryptoCipher(this._encrypt, this._alg, this._key, this._iv, this._aad, this._tag, input));
      let out = raw;
      if (this._encrypt && isAeadCipher(this._alg)) {
        // Service prepends 16-byte auth tag before ciphertext.
        this._tag = Buffer.from(raw.subarray(0, 16));
        out = Buffer.from(raw.subarray(16));
      }
      return outEnc ? out.toString(outEnc) : out;
    }
  }

  class KeyObject {
    constructor(type, asymmetricKeyType, rawBytes) {
      this.type = type;
      this.asymmetricKeyType = asymmetricKeyType;
      this._raw = Buffer.from(rawBytes);
    }
    export() { return Buffer.from(this._raw); }
  }

  const cryptoModule = {
    get webcrypto() { return g.crypto; },
    get subtle() { return g.crypto.subtle; },
    getRandomValues(arr) { return g.crypto.getRandomValues(arr); },
    randomUUID() { return g.crypto.randomUUID(); },
    getHashes: () => ['md5', 'sha1', 'sha256', 'sha384', 'sha512'],
    getCiphers: () => ['aes-128-gcm', 'aes-256-gcm', 'chacha20-poly1305', 'aes-128-cbc', 'aes-192-cbc', 'aes-256-cbc', 'aes-128-ctr', 'aes-192-ctr', 'aes-256-ctr'],
    createHash: (alg) => new Hash(alg),
    hash: (alg, data, outEnc = 'hex') => new Hash(alg).update(data).digest(outEnc === 'buffer' ? undefined : outEnc),
    createHmac: (alg, key) => new Hmac(alg, key),
    createCipheriv: (alg, key, iv) => new CipherBase(true, alg, key, iv),
    createDecipheriv: (alg, key, iv) => new CipherBase(false, alg, key, iv),
    randomBytes(size, cb) {
      const buf = Buffer.from(b.randomBytes(size));
      if (typeof cb === 'function') { g.process.nextTick(() => cb(null, buf)); return undefined; }
      return buf;
    },
    randomFillSync(buf, offset = 0, size) {
      const len = size === undefined ? buf.byteLength - offset : size;
      b.randomFill(buf, offset, len);
      return buf;
    },
    randomFill(buf, offset, size, cb) {
      if (typeof offset === 'function') { cb = offset; offset = 0; size = buf.byteLength; }
      else if (typeof size === 'function') { cb = size; size = buf.byteLength - offset; }
      g.process.nextTick(() => {
        try { cryptoModule.randomFillSync(buf, offset, size); cb(null, buf); } catch (e) { cb(e); }
      });
    },
    randomInt(min, max, cb) {
      if (typeof max === 'function') { cb = max; max = min; min = 0; }
      else if (max === undefined) { max = min; min = 0; }
      const range = max - min;
      if (range <= 0) throw new RangeError('max must be greater than min');
      const r = b.randomBytes(6);
      const val = ((r[0] * 0x10000000000) + (r[1] * 0x100000000) + (r[2] * 0x1000000) + (r[3] * 0x10000) + (r[4] * 0x100) + r[5]) % range;
      const out = min + val;
      if (typeof cb === 'function') { g.process.nextTick(() => cb(null, out)); return undefined; }
      return out;
    },
    timingSafeEqual(a, b2) {
      const ua = toBuf(a), ub = toBuf(b2);
      if (ua.length !== ub.length) throw new RangeError('Input buffers must have the same byte length');
      let diff = 0;
      for (let i = 0; i < ua.length; i++) diff |= ua[i] ^ ub[i];
      return diff === 0;
    },
    pbkdf2Sync: (pass, salt, iter, keylen, digest) => Buffer.from(b.cryptoPbkdf2(digest, toBuf(pass), toBuf(salt), iter, keylen)),
    pbkdf2(pass, salt, iter, keylen, digest, cb) {
      g.process.nextTick(() => {
        try { cb(null, cryptoModule.pbkdf2Sync(pass, salt, iter, keylen, digest)); } catch (e) { cb(e); }
      });
    },
    hkdfSync: (digest, ikm, salt, info, keylen) => {
      const out = b.cryptoHkdf(digest, toBuf(ikm), toBuf(salt), toBuf(info), keylen);
      return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
    },
    hkdf(digest, ikm, salt, info, keylen, cb) {
      g.process.nextTick(() => {
        try { cb(null, cryptoModule.hkdfSync(digest, ikm, salt, info, keylen)); } catch (e) { cb(e); }
      });
    },
    scryptSync(pass, salt, keylen, opts = {}) {
      const N = opts.N || opts.cost || 16384;
      const r = opts.r || opts.blockSize || 8;
      const p = opts.p || opts.parallelization || 1;
      return Buffer.from(b.cryptoScrypt(toBuf(pass), toBuf(salt), keylen, N, r, p));
    },
    scrypt(pass, salt, keylen, opts, cb) {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      g.process.nextTick(() => {
        try { cb(null, cryptoModule.scryptSync(pass, salt, keylen, opts)); } catch (e) { cb(e); }
      });
    },
    generateKeyPairSync(type) {
      const kind = type === 'ed25519' ? 0 : type === 'x25519' ? 1 : -1;
      if (kind === -1) throw new Error(`Unsupported key pair type: ${type}`);
      const kp = b.cryptoKeygen(kind);
      return {
        publicKey: new KeyObject('public', type, kp.publicKey),
        privateKey: new KeyObject('private', type, kp.privateKey),
      };
    },
    sign(_alg, data, key) {
      const priv = key instanceof KeyObject ? key._raw : toBuf(key);
      return Buffer.from(b.cryptoSign(0, priv, toBuf(data)));
    },
    verify(_alg, data, key, sig) {
      const pub = key instanceof KeyObject ? key._raw : toBuf(key);
      return b.cryptoVerify(0, pub, toBuf(data), toBuf(sig));
    },
    diffieHellman({ privateKey, publicKey }) {
      const priv = privateKey instanceof KeyObject ? privateKey._raw : toBuf(privateKey);
      const pub = publicKey instanceof KeyObject ? publicKey._raw : toBuf(publicKey);
      return Buffer.from(b.cryptoDh(priv, pub));
    },
  };
  internal.registerBuiltin('crypto', () => cryptoModule);

  // -------------------------------------------------------------------------
  // node:zlib (pure-Rust flate2 over HostServiceBroker)
  // -------------------------------------------------------------------------
  function makeZlibStream(mode, opts = {}) {
    const level = opts.level !== undefined ? opts.level : 6;
    let sessId = b.zlibOpen(mode, level);
    const closeSess = () => {
      if (sessId !== 0) {
        const id = sessId;
        sessId = 0;
        try { b.zlibClose(id); } catch (_) {}
      }
    };
    const { Transform } = internal.loadBuiltin('stream');
    return new Transform({
      transform(chunk, _enc, cb) {
        try {
          if (sessId === 0) { cb(new Error('zlib stream closed')); return; }
          const input = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          // Feed in <= 1 MiB slices so single-chunk inflation never overflows IPC frames.
          const SLICE = 1024 * 1024;
          for (let off = 0; off < input.length; off += SLICE) {
            const part = off === 0 && input.length <= SLICE ? input : input.subarray(off, off + SLICE);
            const out = b.zlibFeed(sessId, false, part);
            if (out && out.length > 0) this.push(Buffer.from(out));
          }
          cb();
        } catch (err) {
          closeSess();
          cb(err);
        }
      },
      flush(cb) {
        try {
          if (sessId === 0) { cb(); return; }
          const id = sessId;
          sessId = 0;
          const out = b.zlibFeed(id, true, null);
          if (out && out.length > 0) this.push(Buffer.from(out));
          cb();
        } catch (err) {
          closeSess();
          cb(err);
        }
      },
      destroy(err, cb) {
        closeSess();
        cb(err);
      },
    });
  }
  function makeZlibSync(mode) {
    return (buf, opts = {}) => wrapBuf(b.zlibOp(mode, opts.level !== undefined ? opts.level : 6, toBuf(buf)));
  }
  function makeZlibAsync(mode) {
    const syncFn = makeZlibSync(mode);
    return (buf, opts, cb) => {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      g.process.nextTick(() => {
        try { cb(null, syncFn(buf, opts)); } catch (err) { cb(err); }
      });
    };
  }
  internal.registerBuiltin('zlib', () => ({
    constants: {
      Z_NO_COMPRESSION: 0, Z_BEST_SPEED: 1, Z_BEST_COMPRESSION: 9, Z_DEFAULT_COMPRESSION: 6,
    },
    gzipSync: makeZlibSync(0), gunzipSync: makeZlibSync(1),
    deflateSync: makeZlibSync(2), inflateSync: makeZlibSync(3),
    deflateRawSync: makeZlibSync(4), inflateRawSync: makeZlibSync(5),
    gzip: makeZlibAsync(0), gunzip: makeZlibAsync(1),
    deflate: makeZlibAsync(2), inflate: makeZlibAsync(3),
    deflateRaw: makeZlibAsync(4), inflateRaw: makeZlibAsync(5),
    createGzip: (o) => makeZlibStream(0, o), createGunzip: (o) => makeZlibStream(1, o),
    createDeflate: (o) => makeZlibStream(2, o), createInflate: (o) => makeZlibStream(3, o),
    createDeflateRaw: (o) => makeZlibStream(4, o), createInflateRaw: (o) => makeZlibStream(5, o),
  }));
});
