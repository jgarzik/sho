(function registerMiscT1Builtins(b, internal) {
  'use strict';
  const { getOsInfo } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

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
        signals: Object.assign({}, internal.SIGNAL_TO_NUM),
        errno: Object.assign({}, internal.manifest.osErrno),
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
      const abs = internal.loadBuiltin('path/posix').resolve(String(p));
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
  // node:async_hooks (backed by first-class Runtime AsyncContextFrame)
  // -------------------------------------------------------------------------
  let nextAlsId = 1;
  let activeAsyncResource = null;
  const kAsyncResourceOwner = Symbol('sho.asyncResource');

  function cloneAsyncFrame(prev) {
    return prev ? Object.assign(Object.create(null), prev) : Object.create(null);
  }

  class AsyncLocalStorage {
    constructor(options) {
      this._id = nextAlsId++;
      this._hasDefault = false;
      this._defaultValue = undefined;
      this.name = '';
      if (options && typeof options === 'object') {
        if ('defaultValue' in options) {
          this._hasDefault = true;
          this._defaultValue = options.defaultValue;
        }
        if (options.name !== undefined) this.name = String(options.name);
      }
    }

    static snapshot() {
      const snap = b.asyncCtxGet();
      return function runInSnapshot(fn, ...args) {
        if (typeof fn !== 'function') {
          throw new TypeError('The "fn" argument must be of type function');
        }
        const prev = b.asyncCtxSet(snap);
        try {
          return fn(...args);
        } finally {
          b.asyncCtxSet(prev);
        }
      };
    }

    static bind(fn) {
      if (typeof fn !== 'function') {
        throw new TypeError('The "fn" argument must be of type function');
      }
      const snap = b.asyncCtxGet();
      return function boundAsyncContext(...args) {
        const prev = b.asyncCtxSet(snap);
        try {
          return fn.apply(this, args);
        } finally {
          b.asyncCtxSet(prev);
        }
      };
    }

    getStore() {
      const frame = b.asyncCtxGet();
      if (frame && Object.prototype.hasOwnProperty.call(frame, this._id)) {
        return frame[this._id];
      }
      return this._hasDefault ? this._defaultValue : undefined;
    }

    run(store, callback, ...args) {
      if (typeof callback !== 'function') {
        throw new TypeError('The "callback" argument must be of type function');
      }
      const prev = b.asyncCtxGet();
      const next = cloneAsyncFrame(prev);
      next[this._id] = store;
      b.asyncCtxSet(next);
      try {
        return callback(...args);
      } finally {
        b.asyncCtxSet(prev);
      }
    }

    exit(callback, ...args) {
      if (typeof callback !== 'function') {
        throw new TypeError('The "callback" argument must be of type function');
      }
      const prev = b.asyncCtxGet();
      if (prev && Object.prototype.hasOwnProperty.call(prev, this._id)) {
        const next = cloneAsyncFrame(prev);
        delete next[this._id];
        b.asyncCtxSet(next);
        try {
          return callback(...args);
        } finally {
          b.asyncCtxSet(prev);
        }
      }
      return callback(...args);
    }

    enterWith(store) {
      const prev = b.asyncCtxGet();
      const next = cloneAsyncFrame(prev);
      next[this._id] = store;
      b.asyncCtxSet(next);
    }

    disable() {
      // Rotating `_id` O(1)-invalidates all captured frames for this instance
      // while allowing a subsequent `run()` / `enterWith()` to re-enable it.
      this._id = nextAlsId++;
    }
  }

  class AsyncResource {
    constructor(type, opts) {
      if (typeof type !== 'string' || type.length === 0) {
        throw new TypeError('The "type" argument must be a non-empty string');
      }
      this._type = type;
      this._ctx = b.asyncCtxGet();
      this._asyncId = b.asyncNextId();
      if (typeof opts === 'number') {
        this._triggerAsyncId = opts;
      } else if (opts && typeof opts === 'object' && opts.triggerAsyncId !== undefined) {
        this._triggerAsyncId = Number(opts.triggerAsyncId);
      } else {
        this._triggerAsyncId = b.asyncExecId();
      }
      this._destroyed = false;
    }

    static bind(fn, type, thisArg) {
      if (typeof fn !== 'function') {
        throw new TypeError('The "fn" argument must be of type function');
      }
      const res = new AsyncResource(type || fn.name || 'bound-anonymous-fn');
      return res.bind(fn, thisArg);
    }

    bind(fn, thisArg) {
      if (typeof fn !== 'function') {
        throw new TypeError('The "fn" argument must be of type function');
      }
      const resource = this;
      const bound = function boundAsyncResource(...args) {
        const receiver = thisArg !== undefined ? thisArg : this;
        return resource.runInAsyncScope(fn, receiver, ...args);
      };
      bound.asyncResource = resource;
      return bound;
    }

    runInAsyncScope(fn, thisArg, ...args) {
      if (typeof fn !== 'function') {
        throw new TypeError('The "fn" argument must be of type function');
      }
      const prev = b.asyncScopeSwap(this._ctx, this._asyncId, this._triggerAsyncId);
      const prevRes = activeAsyncResource;
      activeAsyncResource = this;
      try {
        return fn.apply(thisArg, args);
      } finally {
        activeAsyncResource = prevRes;
        b.asyncScopeSwap(prev[0], prev[1], prev[2]);
      }
    }

    emitDestroy() {
      this._destroyed = true;
      return this;
    }

    asyncId() {
      return this._asyncId;
    }

    triggerAsyncId() {
      return this._triggerAsyncId;
    }
  }

  function executionAsyncId() {
    return b.asyncExecId();
  }

  function triggerAsyncId() {
    return b.asyncTriggerId();
  }

  function executionAsyncResource() {
    if (activeAsyncResource) return activeAsyncResource;
    const res = Object.create(null);
    res[kAsyncResourceOwner] = b.asyncExecId();
    return res;
  }

  function createHook() {
    const err = new Error(
      'async_hooks.createHook() is not implemented in shojs; use AsyncLocalStorage or AsyncResource'
    );
    err.code = 'ERR_NOT_IMPLEMENTED';
    throw err;
  }

  const asyncHooksExports = {
    AsyncLocalStorage,
    AsyncResource,
    executionAsyncId,
    triggerAsyncId,
    executionAsyncResource,
    createHook,
  };
  internal.registerBuiltin('async_hooks', () => asyncHooksExports);

  // -------------------------------------------------------------------------
  // node:diagnostics_channel
  // -------------------------------------------------------------------------
  const diagChannels = new Map();

  function validateChannelName(name) {
    if (typeof name !== 'string' && typeof name !== 'symbol') {
      const err = new TypeError('The "channel" argument must be of type string or symbol');
      err.code = 'ERR_INVALID_ARG_TYPE';
      throw err;
    }
  }

  class Channel {
    constructor(name) {
      validateChannelName(name);
      this.name = name;
      this._subscribers = [];
      this._stores = new Map();
    }

    get hasSubscribers() {
      return this._subscribers.length > 0 || this._stores.size > 0;
    }

    subscribe(onMessage) {
      if (typeof onMessage !== 'function') {
        const err = new TypeError('The "subscription" argument must be of type function');
        err.code = 'ERR_INVALID_ARG_TYPE';
        throw err;
      }
      this._subscribers.push(onMessage);
    }

    unsubscribe(onMessage) {
      const idx = this._subscribers.indexOf(onMessage);
      if (idx === -1) return false;
      this._subscribers.splice(idx, 1);
      return true;
    }

    publish(message) {
      if (this._subscribers.length === 0) return;
      const list = this._subscribers.slice();
      for (let i = 0; i < list.length; i++) {
        list[i](message, this.name);
      }
    }

    bindStore(store, transform) {
      if (!store || typeof store.run !== 'function') {
        const err = new TypeError('The "store" argument must be an AsyncLocalStorage instance');
        err.code = 'ERR_INVALID_ARG_TYPE';
        throw err;
      }
      if (transform !== undefined && typeof transform !== 'function') {
        const err = new TypeError('The "transform" argument must be of type function');
        err.code = 'ERR_INVALID_ARG_TYPE';
        throw err;
      }
      this._stores.set(store, transform);
    }

    unbindStore(store) {
      return this._stores.delete(store);
    }

    runStores(context, fn, thisArg, ...args) {
      if (typeof fn !== 'function') {
        const err = new TypeError('The "fn" argument must be of type function');
        err.code = 'ERR_INVALID_ARG_TYPE';
        throw err;
      }
      const entries = Array.from(this._stores.entries());
      const runAt = (idx) => {
        if (idx >= entries.length) {
          this.publish(context);
          return fn.apply(thisArg, args);
        }
        const [store, transform] = entries[idx];
        const data = transform ? transform(context) : context;
        return store.run(data, () => runAt(idx + 1));
      };
      return runAt(0);
    }
  }

  function channel(name) {
    validateChannelName(name);
    let ch = diagChannels.get(name);
    if (!ch) {
      ch = new Channel(name);
      diagChannels.set(name, ch);
    }
    return ch;
  }

  function hasSubscribers(name) {
    const ch = diagChannels.get(name);
    return ch ? ch.hasSubscribers : false;
  }

  function subscribe(name, onMessage) {
    channel(name).subscribe(onMessage);
  }

  function unsubscribe(name, onMessage) {
    const ch = diagChannels.get(name);
    return ch ? ch.unsubscribe(onMessage) : false;
  }

  const TRACING_KEYS = ['start', 'end', 'asyncStart', 'asyncEnd', 'error'];

  class TracingChannel {
    constructor(nameOrChannels) {
      if (typeof nameOrChannels === 'string') {
        for (const k of TRACING_KEYS) {
          this[k] = channel(`tracing:${nameOrChannels}:${k}`);
        }
      } else if (nameOrChannels && typeof nameOrChannels === 'object') {
        for (const k of TRACING_KEYS) {
          const c = nameOrChannels[k];
          if (!(c instanceof Channel)) {
            throw new TypeError(`The "channels.${k}" property must be a Channel instance`);
          }
          this[k] = c;
        }
      } else {
        throw new TypeError('The "nameOrChannels" argument must be a string or channel map');
      }
    }

    get hasSubscribers() {
      for (const k of TRACING_KEYS) {
        if (this[k].hasSubscribers) return true;
      }
      return false;
    }

    subscribe(subscribers) {
      if (!subscribers || typeof subscribers !== 'object') return;
      for (const k of TRACING_KEYS) {
        if (typeof subscribers[k] === 'function') this[k].subscribe(subscribers[k]);
      }
    }

    unsubscribe(subscribers) {
      if (!subscribers || typeof subscribers !== 'object') return false;
      let ok = true;
      for (const k of TRACING_KEYS) {
        if (typeof subscribers[k] === 'function') {
          if (!this[k].unsubscribe(subscribers[k])) ok = false;
        }
      }
      return ok;
    }

    traceSync(fn, context = {}, thisArg, ...args) {
      if (!this.hasSubscribers) return fn.apply(thisArg, args);
      const { start, end, error } = this;
      return start.runStores(context, () => {
        try {
          const result = fn.apply(thisArg, args);
          context.result = result;
          return result;
        } catch (err) {
          context.error = err;
          error.publish(context);
          throw err;
        } finally {
          end.publish(context);
        }
      });
    }

    tracePromise(fn, context = {}, thisArg, ...args) {
      if (!this.hasSubscribers) return fn.apply(thisArg, args);
      const { start, end, asyncStart, asyncEnd, error } = this;
      function reject(err) {
        context.error = err;
        error.publish(context);
        asyncStart.runStores(context, () => {
          asyncEnd.publish(context);
        });
        return Promise.reject(err);
      }
      function resolve(result) {
        context.result = result;
        asyncStart.runStores(context, () => {
          asyncEnd.publish(context);
        });
        return result;
      }
      return start.runStores(context, () => {
        try {
          let promise = fn.apply(thisArg, args);
          if (!(promise instanceof Promise)) {
            promise = Promise.resolve(promise);
          }
          return promise.then(resolve, reject);
        } catch (err) {
          context.error = err;
          error.publish(context);
          throw err;
        } finally {
          end.publish(context);
        }
      });
    }

    traceCallback(fn, position = -1, context = {}, thisArg, ...args) {
      if (!this.hasSubscribers) return fn.apply(thisArg, args);
      const { start, end, asyncStart, asyncEnd, error } = this;
      let idx = position;
      if (idx < 0) idx = args.length + idx;
      const origCb = args[idx];
      if (typeof origCb !== 'function') {
        throw new TypeError('The callback argument must be of type function');
      }
      const wrappedArgs = args.slice();
      wrappedArgs[idx] = function tracedCallback(err, res, ...rest) {
        if (err) {
          context.error = err;
          error.publish(context);
        } else {
          context.result = res;
        }
        return asyncStart.runStores(context, () => {
          try {
            return origCb.call(this, err, res, ...rest);
          } catch (cbErr) {
            context.error = cbErr;
            error.publish(context);
            throw cbErr;
          } finally {
            asyncEnd.publish(context);
          }
        });
      };
      return start.runStores(context, () => {
        try {
          return fn.apply(thisArg, wrappedArgs);
        } catch (err) {
          context.error = err;
          error.publish(context);
          throw err;
        } finally {
          end.publish(context);
        }
      });
    }
  }

  function tracingChannel(nameOrChannels) {
    return new TracingChannel(nameOrChannels);
  }

  internal.registerBuiltin('diagnostics_channel', () => ({
    Channel,
    TracingChannel,
    channel,
    hasSubscribers,
    subscribe,
    unsubscribe,
    tracingChannel,
  }));
});
