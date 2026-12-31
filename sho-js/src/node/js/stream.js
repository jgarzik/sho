(function registerStreamBuiltins(b, internal) {
  'use strict';
  const { EventEmitter } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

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
    constructor(opts) {
      super();
      this.readable = true;
      this.readableEnded = false;
      this.destroyed = false;
      if (opts) {
        this._objectMode = Boolean(opts.objectMode || opts.readableObjectMode);
        this._encoding = opts.encoding || null;
        this._readImpl = opts.read || null;
        this._destroyImpl = opts.destroy || null;
      } else {
        this._objectMode = false;
        this._encoding = null;
        this._readImpl = null;
        this._destroyImpl = null;
      }
      this._buf = null;
      this._bufHead = 0;
      this._ended = false;
      this._flowing = false;
      this._reading = false;
      this._paused = false;
    }
    setEncoding(enc) { this._encoding = enc; return this; }
    _read(size) {
      if (this._readImpl) this._readImpl.call(this, size);
    }
    push(chunk, encoding) {
      if (chunk === null) {
        this._ended = true;
        if (this._flowing && !this._paused && (this._buf === null || this._bufHead >= this._buf.length)) this._emitEnd();
        return false;
      }
      let item = chunk;
      if (!this._objectMode) {
        if (typeof item === 'string') item = Buffer.from(item, encoding || 'utf8');
        else if (item instanceof Uint8Array && !Buffer.isBuffer(item)) item = Buffer.from(item);
        if (this._encoding) item = item.toString(this._encoding);
      }
      if (this._flowing && !this._paused && (this._buf === null || this._bufHead >= this._buf.length)) {
        this._emit1('data', item);
        return true;
      }
      if (this._buf === null) this._buf = [item];
      else this._buf.push(item);
      if (this._flowing && !this._paused) this._drainBuf();
      else this._emit0('readable');
      return true;
    }
    _drainBuf() {
      const buf = this._buf;
      if (buf !== null) {
        while (this._flowing && !this._paused && this._bufHead < buf.length) {
          const chunk = buf[this._bufHead];
          buf[this._bufHead] = undefined;
          this._bufHead++;
          this._emit1('data', chunk);
        }
        if (this._bufHead >= buf.length) {
          buf.length = 0;
          this._bufHead = 0;
        }
      }
      if (this._ended && this._flowing && !this._paused && (this._buf === null || this._bufHead >= this._buf.length)) this._emitEnd();
    }
    _emitEnd() {
      if (this.readableEnded) return;
      this.readableEnded = true;
      this.readable = false;
      this._emit0('end');
      if (!(this instanceof Duplex) || this.writableFinished) {
        this._emit0('close');
      }
    }
    read() {
      if ((this._buf === null || this._bufHead >= this._buf.length) && !this._ended && !this._reading) {
        this._reading = true;
        try { this._read(16384); } finally { this._reading = false; }
      }
      const buf = this._buf;
      if (buf === null || this._bufHead >= buf.length) {
        if (this._ended) this._emitEnd();
        return null;
      }
      const chunk = buf[this._bufHead];
      buf[this._bufHead] = undefined;
      this._bufHead++;
      if (this._bufHead >= buf.length) {
        buf.length = 0;
        this._bufHead = 0;
      }
      if (this._ended && this._bufHead >= buf.length) g.process.nextTick(() => this._emitEnd());
      return chunk;
    }
    pause() { this._paused = true; this._flowing = false; return this; }
    resume() {
      this._paused = false;
      this._flowing = true;
      const hasBuf = this._buf !== null && this._bufHead < this._buf.length;
      if (hasBuf || this._ended || this._readImpl !== null || this._read !== Readable.prototype._read) {
        g.process.nextTick(() => {
          this._drainBuf();
          if (!this._ended && !this._reading) {
            this._reading = true;
            try { this._read(16384); } finally { this._reading = false; }
            this._drainBuf();
          }
        });
      }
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
      const onData = (chunk) => {
        if (waiter) { const w = waiter; waiter = null; w.resolve({ value: chunk, done: false }); }
        else queue.push(chunk);
      };
      const onEnd = () => {
        ended = true;
        if (waiter) { const w = waiter; waiter = null; w.resolve({ value: undefined, done: true }); }
      };
      const onErr = (e) => {
        err = e; ended = true;
        if (waiter) { const w = waiter; waiter = null; w.reject(e); }
      };
      this.on('data', onData);
      this.once('end', onEnd);
      this.once('error', onErr);
      try {
        while (true) {
          if (queue.length > 0) { yield queue.shift(); continue; }
          if (err) throw err;
          if (ended) return;
          const next = await new Promise((resolve, reject) => { waiter = { resolve, reject }; });
          if (next.done) return;
          yield next.value;
        }
      } finally {
        this.off('data', onData);
        this.off('end', onEnd);
        this.off('error', onErr);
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

  function initWritable(stream, opts) {
    stream.writable = true;
    stream.writableEnded = false;
    stream.writableFinished = false;
    stream.destroyed = false;
    if (opts) {
      stream._objectMode = Boolean(opts.objectMode || opts.writableObjectMode);
      stream._writeImpl = opts.write || null;
      stream._finalImpl = opts.final || null;
      stream._destroyImpl = opts.destroy || null;
      stream._highWaterMark = opts.writableHighWaterMark || opts.highWaterMark || 16384;
    } else {
      stream._objectMode = false;
      stream._writeImpl = null;
      stream._finalImpl = null;
      stream._destroyImpl = null;
      stream._highWaterMark = 16384;
    }
    stream._corked = 0;
    stream._pending = null;
    stream._pendingHead = 0;
    stream._writing = false;
    stream._flushing = false;
    stream._bufferedBytes = 0;
    stream._needDrain = false;
    stream._onWriteDone = null;
    stream._writeSz = 0;
    stream._writeCb = null;
  }
  internal.initWritable = initWritable;

  class Writable extends Stream {
    constructor(opts) {
      super();
      initWritable(this, opts);
    }
    _getWriteDone() {
      let fn = this._onWriteDone;
      if (!fn) {
        fn = (err) => {
          const sz = this._writeSz;
          const cb = this._writeCb;
          this._writeSz = 0;
          this._writeCb = null;
          this._writing = false;
          this._bufferedBytes -= sz;
          if (this._bufferedBytes < 0) this._bufferedBytes = 0;
          if (err) {
            if (cb) cb(err);
            this._emit1('error', err);
            return;
          }
          if (cb) cb();
          this._flushPending();
        };
        this._onWriteDone = fn;
      }
      return fn;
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
      const enc = encoding || 'utf8';
      if (!this._objectMode && typeof data === 'string') data = Buffer.from(data, enc);
      const sz = this._objectMode ? 1 : (data ? (data.byteLength || data.length || 0) : 0);
      this._bufferedBytes += sz;
      if (!this._writing && this._corked === 0 && (this._pending === null || this._pendingHead >= this._pending.length)) {
        this._writing = true;
        this._writeSz = sz;
        this._writeCb = cb || null;
        this._write(data, enc, this._getWriteDone());
      } else {
        if (this._pending === null) this._pending = [{ data, encoding: enc, cb, sz }];
        else this._pending.push({ data, encoding: enc, cb, sz });
        if (this._corked === 0) this._flushPending();
      }
      if (this._bufferedBytes > this._highWaterMark) {
        this._needDrain = true;
        return false;
      }
      return true;
    }
    _flushPending() {
      if (this._flushing || this._writing || this._corked > 0) return;
      this._flushing = true;
      try {
        while (!this._writing && this._corked === 0) {
          const pending = this._pending;
          const avail = pending === null ? 0 : pending.length - this._pendingHead;
          if (avail <= 0) {
            if (pending !== null) {
              pending.length = 0;
              this._pendingHead = 0;
            }
            if (this._needDrain && this._bufferedBytes <= this._highWaterMark) {
              this._needDrain = false;
              if (!this.writableEnded && !this.writableFinished) {
                g.process.nextTick(() => {
                  if (!this.destroyed && !this.writableFinished && this._bufferedBytes <= this._highWaterMark) {
                    this._emit0('drain');
                  }
                });
              }
            }
            if (this.writableEnded && !this.writableFinished) this._finish();
            return;
          }
          if (avail >= 2 && typeof this._writev === 'function') {
            const batch = [];
            let batchBytes = 0;
            const maxBatchBytes = 131072;
            while (this._pendingHead < this._pending.length) {
              const next = this._pending[this._pendingHead];
              if (batch.length > 0 && batchBytes + next.sz > maxBatchBytes) break;
              this._pending[this._pendingHead] = undefined;
              this._pendingHead++;
              batch.push(next);
              batchBytes += next.sz;
            }
            if (this._pendingHead >= this._pending.length) {
              this._pending.length = 0;
              this._pendingHead = 0;
            }
            this._writing = true;
            this._writev(batch, (err) => {
              this._writing = false;
              this._bufferedBytes -= batchBytes;
              if (this._bufferedBytes < 0) this._bufferedBytes = 0;
              if (err) {
                for (let i = 0; i < batch.length; i++) {
                  if (batch[i].cb) batch[i].cb(err);
                }
                this._emit1('error', err);
                return;
              }
              for (let i = 0; i < batch.length; i++) {
                if (batch[i].cb) batch[i].cb();
              }
              this._flushPending();
            });
            continue;
          }
          const item = this._pending[this._pendingHead];
          this._pending[this._pendingHead] = undefined;
          this._pendingHead++;
          if (this._pendingHead >= this._pending.length) {
            this._pending.length = 0;
            this._pendingHead = 0;
          }
          this._writing = true;
          this._writeSz = item.sz;
          this._writeCb = item.cb || null;
          this._write(item.data, item.encoding, this._getWriteDone());
        }
      } finally {
        this._flushing = false;
      }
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
        if (err) { this._emit1('error', err); return; }
        this.writableFinished = true;
        this.writable = false;
        this._emit0('finish');
        if (!(this instanceof Duplex) || this.readableEnded) {
          this._emit0('close');
        }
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
    constructor(opts) {
      super(opts);
      this.writable = true;
      this.writableEnded = false;
      this.writableFinished = false;
      if (opts) {
        this._writableObjectMode = Boolean(opts.objectMode || opts.writableObjectMode);
        this._writeImpl = opts.write || null;
        this._finalImpl = opts.final || null;
        this._highWaterMark = opts.writableHighWaterMark || opts.highWaterMark || 16384;
      } else {
        this._writableObjectMode = false;
        this._writeImpl = null;
        this._finalImpl = null;
        this._highWaterMark = 16384;
      }
      this._corked = 0;
      this._pending = null;
      this._pendingHead = 0;
      this._writing = false;
      this._flushing = false;
      this._bufferedBytes = 0;
      this._needDrain = false;
      this._onWriteDone = null;
      this._writeSz = 0;
      this._writeCb = null;
    }
  }
  for (const m of ['_getWriteDone', '_write', '_final', 'cork', 'uncork', 'write', '_flushPending', 'end', '_finish']) {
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
  internal.registerBuiltin('stream/web', () => ({
    ReadableStream: g.ReadableStream,
    WritableStream: g.WritableStream,
    TransformStream: g.TransformStream,
    CompressionStream: g.CompressionStream,
    DecompressionStream: g.DecompressionStream,
    ByteLengthQueuingStrategy: g.ByteLengthQueuingStrategy,
    CountQueuingStrategy: g.CountQueuingStrategy,
  }));
});
