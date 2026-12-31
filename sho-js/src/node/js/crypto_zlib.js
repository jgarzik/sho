(function registerCryptoZlibBuiltins(b, internal) {
  'use strict';
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // node:crypto (backed by pure-Rust HostServiceBroker + OP_RANDOM_BYTES)
  // -------------------------------------------------------------------------
  const { toBuf, wrapBuf } = internal;

  function toBufCopy(data, enc) {
    if (typeof data === 'string') return Buffer.from(data, enc || 'utf8');
    return Buffer.from(toBuf(data, enc));
  }

  class Hash {
    constructor(alg, options) {
      this._alg = String(alg);
      this._chunks = [];
      this._finalized = false;
      const name = this._alg.toLowerCase().replace('-', '');
      if (name === 'shake128' || name === 'shake256') {
        const size = options?.outputLength;
        if (size !== undefined && typeof size !== 'number') {
          const err = new TypeError('outputLength must be a number');
          err.code = 'ERR_INVALID_ARG_TYPE';
          throw err;
        }
        if (size !== undefined && (size >>> 0) !== size) {
          const err = new RangeError('outputLength must be a uint32');
          err.code = 'ERR_OUT_OF_RANGE';
          throw err;
        }
        this._outputLength = size;
      }
    }
    update(data, enc) {
      if (this._finalized) throw new Error('Digest already called');
      this._chunks.push(toBufCopy(data, enc));
      return this;
    }
    copy(options) {
      const h = new Hash(this._alg, options);
      h._chunks = this._chunks.slice();
      return h;
    }
    digest(enc) {
      this._finalized = true;
      const input = this._chunks.length === 1 ? this._chunks[0] : Buffer.concat(this._chunks);
      const u8 = b.cryptoHash(this._alg, input, this._outputLength);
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
    export(options) {
      if (this.asymmetricKeyType !== 'ec') return Buffer.from(this._raw);
      const pub = this.type === 'public';
      if (options?.type !== (pub ? 'spki' : 'pkcs8') || options.cipher) {
        throw new Error('Unsupported EC key export');
      }
      if (options.format === 'der') return Buffer.from(this._raw);
      if (options.format !== 'pem') throw new Error('Unsupported EC key format');
      const label = pub ? 'PUBLIC KEY' : 'PRIVATE KEY';
      const lines = this._raw.toString('base64').match(/.{1,64}/g);
      return '-----BEGIN ' + label + '-----\n' + lines.join('\n') +
        '\n-----END ' + label + '-----\n';
    }
  }

  function checkEcDigest(algorithm) {
    if (algorithm != null && String(algorithm).toLowerCase() !== 'sha256') {
      throw new Error('Only P-256 with SHA256 is supported');
    }
  }

  function signatureStream(algorithm, signing) {
    checkEcDigest(algorithm);
    const { Writable } = internal.loadBuiltin('stream');
    let chunks = [];
    const stream = new Writable({
      write(chunk, encoding, done) {
        this.update(chunk, encoding);
        done();
      },
    });
    function finish() {
      if (!chunks) throw new Error('Signature already finalized');
      const data = Buffer.concat(chunks);
      chunks = null;
      return data;
    }
    stream.update = function(data, encoding) {
      if (!chunks) throw new Error('Signature already finalized');
      chunks.push(toBufCopy(data, encoding));
      return this;
    };
    if (signing) {
      stream.sign = function(key, encoding) {
        const sig = cryptoModule.sign(algorithm, finish(), key);
        return encoding ? sig.toString(encoding) : sig;
      };
    } else {
      stream.verify = function(key, signature, encoding) {
        const sig = toBufCopy(signature, encoding);
        return cryptoModule.verify(algorithm, finish(), key, sig);
      };
    }
    return stream;
  }

  const cryptoModule = {
    get webcrypto() { return g.crypto; },
    get subtle() { return g.crypto.subtle; },
    getRandomValues(arr) { return g.crypto.getRandomValues(arr); },
    randomUUID() { return g.crypto.randomUUID(); },
    getHashes: () => ['md5', 'sha1', 'sha256', 'sha384', 'sha512', 'shake128', 'shake256'],
    getCiphers: () => ['aes-128-gcm', 'aes-256-gcm', 'chacha20-poly1305', 'aes-128-cbc', 'aes-192-cbc', 'aes-256-cbc', 'aes-128-ctr', 'aes-192-ctr', 'aes-256-ctr'],
    createHash: (alg, options) => new Hash(alg, options),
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
      if (!Number.isSafeInteger(min) || !Number.isSafeInteger(max)) {
        throw new RangeError('min and max must be safe integers');
      }
      const range = max - min;
      if (range <= 0 || range > 0x1000000000000) {
        throw new RangeError('max - min must be in (0, 2^48]');
      }
      const maxVal = 0x1000000000000;
      const limit = maxVal - (maxVal % range);
      let sample;
      do {
        const r = b.randomBytes(6);
        sample = (r[0] * 0x10000000000) + (r[1] * 0x100000000) + (r[2] * 0x1000000) + (r[3] * 0x10000) + (r[4] * 0x100) + r[5];
      } while (sample >= limit);
      const out = min + (sample % range);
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
    createSign: alg => signatureStream(alg, true),
    createVerify: alg => signatureStream(alg, false),
    createPublicKey(input) {
      const bytes = input?.format === 'der' && input.type === 'spki'
        ? input.key : input;
      const imported = b.cryptoKeygen(3, toBuf(bytes));
      return new KeyObject('public', 'ec', imported.publicKey);
    },
    generateKeyPairSync(type, options) {
      const ec = type === 'ec' &&
        ['P-256', 'prime256v1'].includes(options?.namedCurve);
      const kind = type === 'ed25519' ? 0 : type === 'x25519' ? 1 : ec ? 2 : -1;
      if (kind === -1) throw new Error(`Unsupported key pair type: ${type}`);
      const kp = b.cryptoKeygen(kind);
      return {
        publicKey: new KeyObject('public', type, kp.publicKey),
        privateKey: new KeyObject('private', type, kp.privateKey),
      };
    },
    sign(algorithm, data, key) {
      if (key instanceof KeyObject && key.asymmetricKeyType === 'ec') {
        checkEcDigest(algorithm);
        return Buffer.from(b.cryptoSign(2, key._raw, toBuf(data)));
      }
      const priv = key instanceof KeyObject ? key._raw : toBuf(key);
      return Buffer.from(b.cryptoSign(0, priv, toBuf(data)));
    },
    verify(algorithm, data, key, sig) {
      if (key?.key instanceof KeyObject) {
        if (key.dsaEncoding && key.dsaEncoding !== 'der') {
          throw new Error('Unsupported signature encoding');
        }
        key = key.key;
      }
      if (typeof key === 'string' ||
          (key instanceof KeyObject && key.asymmetricKeyType === 'ec')) {
        checkEcDigest(algorithm);
        const spki = typeof key === 'string' ? Buffer.from(key) : key._raw;
        return b.cryptoVerify(2, spki, toBuf(data), toBuf(sig));
      }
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
  const AUTO_UNZIP = 6;
  function unzipMode(bytes) {
    // Gzip starts with 1f 8b. A zlib deflate header ends in nibble 8,
    // so the first byte alone selects the decoder even for split headers.
    return bytes && bytes[0] === 0x1f ? 1 : 3;
  }

  // Bound aggregate storage for synchronous adapters independently
  // of the per-reply broker limit. Streaming transforms drain as they go.
  function syncOutputLimit(value) {
    const limit = 64 * 1024 * 1024;
    if (value === undefined || Number.isNaN(value)) return limit;
    if (typeof value !== 'number') {
      const err = new TypeError('maxOutputLength must be a number');
      err.code = 'ERR_INVALID_ARG_TYPE';
      throw err;
    }
    if (value < 1 || !Number.isSafeInteger(value)) {
      const err = new RangeError('Invalid maxOutputLength');
      err.code = 'ERR_OUT_OF_RANGE';
      throw err;
    }
    return Math.min(value, limit);
  }

  function streamClass(mode) {
    // Deflate can expand over 1000-fold. Bound each inflate reply
    // independently so a valid archive can span several broker frames.
    const inflate = mode === AUTO_UNZIP || (mode & 1) === 1;
    const slice = inflate ? 8192 : 1024 * 1024;
    const { Transform } = internal.loadBuiltin('stream');
    return class extends Transform {
      constructor(opts = {}) {
        super({ destroy(err, cb) { this.close(); cb(err); } });
        const level = opts.level === undefined ? 6 : opts.level;
        this._maxOutput = syncOutputLimit(opts.maxOutputLength);
        let id = mode === AUTO_UNZIP ? null : b.zlibOpen(mode, level);
        this._handle = {
          close() {
            const session = id;
            id = 0;
            if (session) b.zlibClose(session);
          },
          feed(chunk, finish) {
            if (id === null) {
              if (!finish && !chunk.length) return Buffer.alloc(0);
              id = b.zlibOpen(unzipMode(chunk), level);
            }
            if (!id) throw new Error('zlib stream closed');
            const session = id;
            if (finish) id = 0;
            return b.zlibFeed(session, finish, chunk);
          },
        };
      }

      close(cb) {
        this._handle.close();
        if (cb) g.process.nextTick(cb);
      }

      _processChunk(chunk, flag) {
        // Synchronous stream adapters can override close between writes.
        try {
          if (flag !== 0 && flag !== 4) {
            throw new RangeError('unsupported zlib flush mode');
          }
          const parts = [];
          let total = 0;
          let off = 0;
          do {
            const end = Math.min(off + slice, chunk.length);
            const final = flag === 4 && end === chunk.length;
            const part = this._handle.feed(chunk.subarray(off, end), final);
            total += part.length;
            if (total > this._maxOutput) {
              const err = new RangeError('zlib output exceeds safety limit');
              err.code = 'ERR_BUFFER_TOO_LARGE';
              throw err;
            }
            if (part.length) parts.push(part);
            off = end;
          } while (off < chunk.length);
          if (!parts.length) return Buffer.alloc(0);
          return parts.length === 1 ? parts[0] : Buffer.concat(parts, total);
        } finally {
          this._handle.close();
        }
      }

      _transform(chunk, _enc, cb) {
        try {
          const input = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          for (let off = 0; off < input.length; off += slice) {
            const part = input.subarray(off, off + slice);
            const out = this._handle.feed(part, false);
            if (out.length) this.push(out);
          }
        } catch (err) {
          this.close();
          cb(err);
          return;
        }
        cb();
      }

      _flush(cb) {
        try {
          const out = this._handle.feed(null, true);
          if (out.length) this.push(out);
        } catch (err) {
          this.close();
          cb(err);
          return;
        }
        cb();
      }
    };
  }
  function makeZlibSync(mode) {
    return (buf, opts = {}) => {
      const bytes = toBuf(buf);
      const codec = mode === AUTO_UNZIP ? unzipMode(bytes) : mode;
      return b.zlibOp(codec, opts.level ?? 6, bytes);
    };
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
  internal.registerBuiltin('zlib', () => {
    const zlib = {
      constants: {
        Z_NO_COMPRESSION: 0, Z_BEST_SPEED: 1, Z_BEST_COMPRESSION: 9,
        Z_DEFAULT_COMPRESSION: 6, Z_NO_FLUSH: 0, Z_FINISH: 4,
      },
    };
    const names = [
      'Gzip', 'Gunzip', 'Deflate', 'Inflate', 'DeflateRaw', 'InflateRaw',
      'Unzip',
    ];
    names.forEach((name, mode) => {
      const Stream = streamClass(mode);
      const fn = name[0].toLowerCase() + name.slice(1);
      zlib[name] = Stream;
      zlib['create' + name] = opts => new Stream(opts);
      zlib[fn] = makeZlibAsync(mode);
      zlib[fn + 'Sync'] = makeZlibSync(mode);
    });
    return zlib;
  });
});
