(function registerMiscT1Builtins(b, internal) {
  'use strict';
  const { getOsInfo } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

  internal.registerBuiltin('v8', () => ({
    getHeapStatistics() {
      return { heap_size_limit: internal.boot.memoryLimit };
    },
  }));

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
    class Url {
      constructor() {
        for (const key of [
          'protocol', 'slashes', 'auth', 'host', 'port', 'hostname', 'hash',
          'search', 'query', 'pathname', 'path', 'href',
        ]) this[key] = null;
      }
      parse(input, parseQueryString) {
        return Object.assign(this, parseFields(input, parseQueryString));
      }
      format() { return format(this); }
      resolve(to) { return resolve(this.format(), to); }
    }
    function parse(urlStr, parseQueryString = false) {
      if (urlStr instanceof Url) return urlStr;
      return new Url().parse(urlStr, parseQueryString);
    }
    function parseFields(urlStr, parseQueryString) {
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
    return { Url, URL: g.URL, URLSearchParams: g.URLSearchParams, fileURLToPath, pathToFileURL, parse, format, resolve, domainToASCII: (s) => String(s), domainToUnicode: (s) => String(s) };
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
      emitHook('init', this._asyncId, type, this._triggerAsyncId, this);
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
        emitHook('before', this._asyncId);
        try {
          return fn.apply(thisArg, args);
        } finally {
          emitHook('after', this._asyncId);
        }
      } finally {
        activeAsyncResource = prevRes;
        b.asyncScopeSwap(prev[0], prev[1], prev[2]);
      }
    }

    emitDestroy() {
      if (this._destroyed) return this;
      this._destroyed = true;
      const id = this._asyncId;
      if (hooks.size) b.nextTick(() => emitHook('destroy', id));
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

  const hooks = new Set();

  function emitHook(event, ...args) {
    // Changes made during dispatch take effect on the next event.
    for (const hook of [...hooks]) hook[event]?.(...args);
  }

  function createHook(callbacks) {
    const hook = {
      enable() { hooks.add(hook); return hook; },
      disable() { hooks.delete(hook); return hook; },
    };
    for (const name of ['init', 'before', 'after', 'destroy', 'promiseResolve']) {
      const fn = callbacks[name];
      if (fn === undefined) continue;
      if (typeof fn !== 'function') {
        const err = new TypeError(name + ' must be a function');
        err.code = 'ERR_ASYNC_CALLBACK';
        throw err;
      }
      hook[name] = fn;
    }
    return hook;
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
        try {
          list[i](message, this.name);
        } catch (err) {
          g.process.nextTick(() => { throw err; });
        }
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

  // -------------------------------------------------------------------------
  // node:tty
  // -------------------------------------------------------------------------
  const { EventEmitter } = internal;

  function isatty(fd) {
    if (typeof fd !== 'number' || !Number.isInteger(fd) || fd < 0) return false;
    return Boolean(b.ttyInfo(fd).isTTY);
  }

  class TtyReadStream extends EventEmitter {
    constructor(fd) {
      super();
      if (typeof fd !== 'number' || !Number.isInteger(fd) || fd < 0) {
        throw new RangeError('Invalid file descriptor');
      }
      this.fd = fd;
      this.isTTY = isatty(fd);
      this.isRaw = false;
      this.readable = true;
      this._src = fd === 0 ? g.process.stdin : null;
      if (this._src) {
        this._src.on('data', (c) => this.emit('data', c));
        this._src.on('end', () => this.emit('end'));
      }
    }

    setRawMode(flag) {
      const en = Boolean(flag);
      b.ttySetRaw(this.fd, en);
      this.isRaw = en;
      return this;
    }

    resume() { if (this._src) this._src.resume(); return this; }
    pause() { if (this._src) this._src.pause(); return this; }
    destroy() { if (this._src) this._src.destroy(); return this; }
  }

  class TtyWriteStream extends EventEmitter {
    constructor(fd) {
      super();
      if (typeof fd !== 'number' || !Number.isInteger(fd) || fd < 0) {
        throw new RangeError('Invalid file descriptor');
      }
      this.fd = fd;
      this.writable = true;
      const info = b.ttyInfo(fd);
      this.isTTY = info.isTTY;
      this.columns = info.isTTY ? info.columns : undefined;
      this.rows = info.isTTY ? info.rows : undefined;
    }

    getWindowSize() {
      const info = b.ttyInfo(this.fd);
      this.columns = info.isTTY ? info.columns : undefined;
      this.rows = info.isTTY ? info.rows : undefined;
      return [info.columns, info.rows];
    }

    getColorDepth(env = g.process.env) {
      return internal.computeColorDepth(env, this.isTTY);
    }

    hasColors(count, env) {
      if (typeof count === 'object' && count !== null) { env = count; count = 16; }
      const depth = this.getColorDepth(env || g.process.env);
      const needed = count === undefined ? 16 : Number(count);
      return (1 << depth) >= needed;
    }

    write(chunk, encoding, cb) {
      if (typeof encoding === 'function') { cb = encoding; encoding = 'utf8'; }
      const data = typeof chunk === 'string' ? b.encodeString(chunk, encoding || 'utf8') : chunk;
      if (this.fd === 1 || this.fd === 2) {
        b.writeStdio(this.fd, data);
      } else {
        b.fsWriteSync(this.fd, data, 0, data.length, null);
      }
      if (typeof cb === 'function') cb();
      return true;
    }

    cursorTo(x, y, cb) { return internal.ansiCursorTo(this, x, y, cb); }
    moveCursor(dx, dy, cb) { return internal.ansiMoveCursor(this, dx, dy, cb); }
    clearLine(dir, cb) { return internal.ansiClearLine(this, dir, cb); }
    clearScreenDown(cb) { return internal.ansiClearScreenDown(this, cb); }
  }

  internal.registerBuiltin('tty', () => ({
    isatty,
    ReadStream: TtyReadStream,
    WriteStream: TtyWriteStream,
  }));

  // -------------------------------------------------------------------------
  // node:readline & node:readline/promises
  // -------------------------------------------------------------------------
  const kKeypressAttached = Symbol('sho.keypressAttached');

  const ESC_KEY_NAMES = {
    '[A': 'up', '[B': 'down', '[C': 'right', '[D': 'left', '[E': 'clear', '[F': 'end', '[H': 'home',
    '[a': 'up', '[b': 'down', '[c': 'right', '[d': 'left', '[e': 'clear',
    '[P': 'f1', '[Q': 'f2', '[R': 'f3', '[S': 'f4',
    '[1~': 'home', '[2~': 'insert', '[3~': 'delete', '[4~': 'end', '[5~': 'pageup', '[6~': 'pagedown',
    '[7~': 'home', '[8~': 'end',
    '[11~': 'f1', '[12~': 'f2', '[13~': 'f3', '[14~': 'f4', '[15~': 'f5',
    '[17~': 'f6', '[18~': 'f7', '[19~': 'f8', '[20~': 'f9', '[21~': 'f10',
    '[23~': 'f11', '[24~': 'f12',
    '[[A': 'f1', '[[B': 'f2', '[[C': 'f3', '[[D': 'f4', '[[E': 'f5',
    '[Z': 'tab',
    'OA': 'up', 'OB': 'down', 'OC': 'right', 'OD': 'left', 'OE': 'clear', 'OF': 'end', 'OH': 'home',
    'OP': 'f1', 'OQ': 'f2', 'OR': 'f3', 'OS': 'f4',
  };

  function makeBasicKey(ch, meta) {
    const seq = meta ? ('\x1b' + ch) : ch;
    const code = ch.charCodeAt(0);
    if (ch === '\r') return [meta ? undefined : ch, { sequence: seq, name: 'return', ctrl: false, meta, shift: false }];
    if (ch === '\n') return [meta ? undefined : ch, { sequence: seq, name: 'enter', ctrl: false, meta, shift: false }];
    if (ch === '\t') return [meta ? undefined : ch, { sequence: seq, name: 'tab', ctrl: false, meta, shift: false }];
    if (ch === '\x7f' || ch === '\b') return [meta ? undefined : ch, { sequence: seq, name: 'backspace', ctrl: false, meta, shift: false }];
    if (ch === '\x1b') return [undefined, { sequence: seq, name: 'escape', ctrl: false, meta, shift: false }];
    if (ch === ' ') return [meta ? undefined : ch, { sequence: seq, name: 'space', ctrl: false, meta, shift: false }];
    if (ch.length === 1 && code >= 1 && code <= 26) {
      return [meta ? undefined : ch, { sequence: seq, name: String.fromCharCode(code + 96), ctrl: true, meta, shift: false }];
    }
    if (ch.length === 1 && ((code >= 65 && code <= 90) || (code >= 97 && code <= 122))) {
      return [meta ? undefined : ch, { sequence: seq, name: ch.toLowerCase(), ctrl: false, meta, shift: code >= 65 && code <= 90 }];
    }
    if (ch.length === 1 && code >= 48 && code <= 57) {
      return [meta ? undefined : ch, { sequence: seq, name: ch, ctrl: false, meta, shift: false }];
    }
    return [meta ? undefined : ch, { sequence: seq, ctrl: false, meta, shift: false }];
  }

  function emitKeypressEvents(stream, iface) {
    if (!stream || stream[kKeypressAttached]) return;
    stream[kKeypressAttached] = true;
    const { StringDecoder } = internal.loadBuiltin('string_decoder');
    const decoder = new StringDecoder('utf8');
    let pendingEsc = '';
    const emitOne = (strArg, key) => {
      stream.emit('keypress', strArg, key);
      if (iface && key.sequence === '\x03') iface.emit('SIGINT');
    };
    const parseAndEmit = (str, flushFinal) => {
      let i = 0;
      const len = str.length;
      while (i < len) {
        if (str[i] === '\x1b') {
          if (i + 1 >= len) {
            if (flushFinal) {
              emitOne(undefined, { sequence: '\x1b', name: 'escape', ctrl: false, meta: false, shift: false });
              i++;
            } else {
              pendingEsc = '\x1b';
              return;
            }
            continue;
          }
          const next = str[i + 1];
          if (next === '[') {
            // CSI sequence: ESC [ [params] final
            let j = i + 2;
            if (j < len && str[j] === '[') j++; // Linux console ESC [ [ A..E
            while (j < len && ((str.charCodeAt(j) >= 0x30 && str.charCodeAt(j) <= 0x3f))) j++;
            if (j >= len) {
              if (flushFinal) {
                emitOne(undefined, { sequence: str.slice(i), name: 'escape', ctrl: false, meta: false, shift: false });
                return;
              }
              pendingEsc = str.slice(i);
              return;
            }
            const seq = str.slice(i, j + 1);
            const body = str.slice(i + 2, j);
            const fin = str[j];
            let mod = 1;
            let codeKey = '[' + body + fin;
            let ctrl = false, meta = false, shift = false;
            if (fin === '^') ctrl = true;
            else if (fin === '$') shift = true;
            const normFin = (fin === '^' || fin === '$') ? '~' : fin;
            if (body.includes(';')) {
              const parts = body.split(';');
              const p1 = parts[0];
              const p2 = Number(parts[1]) || 1;
              mod = p2;
              codeKey = '[' + (normFin === '~' ? p1 : '') + normFin;
            } else if (normFin === '~') {
              codeKey = '[' + body + '~';
            }
            if (mod > 1) {
              const m = mod - 1;
              if (m & 1) shift = true;
              if (m & 2) meta = true;
              if (m & 4) ctrl = true;
            }
            if (codeKey === '[Z' || (codeKey.length === 2 && fin >= 'a' && fin <= 'e')) shift = true;
            const name = ESC_KEY_NAMES[codeKey];
            const key = { sequence: seq, ctrl, meta, shift, code: codeKey };
            if (name) key.name = name;
            emitOne(undefined, key);
            i = j + 1;
            continue;
          }
          if (next === 'O') {
            if (i + 2 >= len) {
              if (flushFinal) {
                emitOne(undefined, { sequence: str.slice(i), name: 'escape', ctrl: false, meta: false, shift: false });
                return;
              }
              pendingEsc = str.slice(i);
              return;
            }
            const seq = str.slice(i, i + 3);
            const codeKey = 'O' + str[i + 2];
            const name = ESC_KEY_NAMES[codeKey];
            const key = { sequence: seq, ctrl: false, meta: false, shift: false, code: codeKey };
            if (name) key.name = name;
            emitOne(undefined, key);
            i += 3;
            continue;
          }
          // ESC <char> (Meta / Alt combination)
          const cp = str.codePointAt(i + 1);
          const ch = String.fromCodePoint(cp);
          const [sArg, key] = makeBasicKey(ch, true);
          emitOne(sArg, key);
          i += 1 + ch.length;
          continue;
        }
        const cp = str.codePointAt(i);
        const ch = String.fromCodePoint(cp);
        const [sArg, key] = makeBasicKey(ch, false);
        emitOne(sArg, key);
        i += ch.length;
      }
    };
    const onData = (chunk) => {
      const str = pendingEsc + (typeof chunk === 'string' ? chunk : decoder.write(Buffer.from(chunk)));
      pendingEsc = '';
      parseAndEmit(str, false);
    };
    const onEnd = () => {
      const rem = pendingEsc + decoder.end();
      pendingEsc = '';
      if (rem.length > 0) parseAndEmit(rem, true);
    };
    stream.on('data', onData);
    stream.on('end', onEnd);
  }

  class ReadlineInterface extends EventEmitter {
    constructor(inputOrOpts, output, completer, terminal) {
      super();
      let opts;
      if (inputOrOpts && typeof inputOrOpts === 'object' && typeof inputOrOpts.on !== 'function') {
        opts = inputOrOpts;
      } else {
        opts = { input: inputOrOpts, output, completer, terminal };
      }
      this.input = opts.input;
      this.output = opts.output || null;
      this.completer = typeof opts.completer === 'function' ? opts.completer : null;
      this.terminal = opts.terminal !== undefined ? Boolean(opts.terminal) : Boolean(this.output && this.output.isTTY);
      this._prompt = opts.prompt !== undefined ? String(opts.prompt) : '> ';
      this.history = Array.isArray(opts.history) ? opts.history.slice() : [];
      this.historySize = opts.historySize !== undefined ? Math.max(0, Number(opts.historySize) | 0) : 30;
      this.removeHistoryDuplicates = Boolean(opts.removeHistoryDuplicates);
      this.crlfDelay = opts.crlfDelay !== undefined ? Math.max(100, Number(opts.crlfDelay)) : 100;
      this.line = '';
      this.cursor = 0;
      this.closed = false;
      this._paused = false;
      this._sawCR = false;
      this._inputEnded = false;
      this._decoder = new (internal.loadBuiltin('string_decoder').StringDecoder)('utf8');
      this._pendingLines = [];
      this._questionCb = null;
      this._questionAbortCleanup = null;

      this._onData = (chunk) => this._handleChunk(chunk);
      this._onEnd = () => this._handleEnd();
      this._onError = (err) => this.emit('error', err);
      this._onClose = () => {
        this._inputEnded = true;
        if (!this._paused && this._pendingLines.length === 0) this.close();
      };

      if (this.input && typeof this.input.on === 'function') {
        this.input.on('data', this._onData);
        this.input.on('end', this._onEnd);
        this.input.on('error', this._onError);
        this.input.on('close', this._onClose);
      }
    }

    _pushHistory(line) {
      if (this.historySize <= 0 || line.length === 0) return;
      if (this.removeHistoryDuplicates) {
        const idx = this.history.indexOf(line);
        if (idx !== -1) this.history.splice(idx, 1);
      }
      this.history.unshift(line);
      if (this.history.length > this.historySize) {
        this.history.length = this.historySize;
      }
      this.emit('history', this.history);
    }

    _deliverLine(line) {
      this._pushHistory(line);
      if (this._questionCb) {
        const cb = this._questionCb;
        this._questionCb = null;
        if (this._questionAbortCleanup) {
          this._questionAbortCleanup();
          this._questionAbortCleanup = null;
        }
        cb(line);
      } else {
        this.emit('line', line);
      }
    }

    _flushPendingLines() {
      while (!this._paused && !this.closed && this._pendingLines.length > 0) {
        this._deliverLine(this._pendingLines.shift());
      }
    }

    _handleChunk(chunk) {
      if (this.closed) return;
      const str = typeof chunk === 'string' ? chunk : this._decoder.write(Buffer.from(chunk));
      let start = 0;
      for (let i = 0; i < str.length; i++) {
        const ch = str[i];
        if (this._sawCR) {
          this._sawCR = false;
          if (ch === '\n') {
            start = i + 1;
            continue;
          }
        }
        if (ch === '\r' || ch === '\n') {
          const piece = str.slice(start, i);
          const full = this.line + piece;
          this.line = '';
          this.cursor = 0;
          if (ch === '\r') this._sawCR = true;
          start = i + 1;
          if (this._paused) {
            this._pendingLines.push(full);
          } else {
            this._deliverLine(full);
            if (this.closed) return;
          }
        }
      }
      if (start < str.length) {
        this.line += str.slice(start);
        this.cursor = this.line.length;
      }
    }

    _handleEnd() {
      if (this.closed) return;
      this._inputEnded = true;
      const rem = this._decoder.end();
      if (rem.length > 0) this._handleChunk(rem);
      if (this.closed) return;
      this._sawCR = false;
      if (this.line.length > 0) {
        const trailing = this.line;
        this.line = '';
        this.cursor = 0;
        if (this._paused) {
          this._pendingLines.push(trailing);
        } else {
          this._deliverLine(trailing);
        }
      }
      if (!this._paused && this._pendingLines.length === 0) this.close();
    }

    setPrompt(prompt) { this._prompt = String(prompt); }
    getPrompt() { return this._prompt; }

    prompt(preserveCursor) {
      if (this._paused) this.resume();
      if (this.output && typeof this.output.write === 'function') {
        this.output.write(this._prompt);
      }
      if (!preserveCursor) this.cursor = this.line.length;
    }

    write(data, key) {
      if (this._paused) this.resume();
      if (key && typeof key === 'object') {
        if (key.ctrl && key.name === 'c') {
          this.emit('SIGINT');
          return;
        }
        if (key.name === 'return' || key.name === 'enter') {
          this._handleChunk('\n');
          return;
        }
      }
      if (data !== null && data !== undefined) {
        this._handleChunk(String(data));
      }
    }

    question(query, options, cb) {
      if (typeof options === 'function') { cb = options; options = undefined; }
      if (typeof cb !== 'function') throw new TypeError('The "callback" argument must be of type function');
      if (this.closed) {
        const err = new Error('readline was closed');
        err.code = 'ERR_USE_AFTER_CLOSE';
        throw err;
      }
      const signal = options && options.signal;
      if (signal && signal.aborted) return;
      if (this.output && typeof this.output.write === 'function' && query) {
        this.output.write(String(query));
      }
      this._questionCb = cb;
      if (signal) {
        const onAbort = () => {
          this._questionCb = null;
          this._questionAbortCleanup = null;
          if (this.output && typeof this.output.write === 'function') this.output.write('\r\n');
          this.pause();
        };
        signal.addEventListener('abort', onAbort, { once: true });
        this._questionAbortCleanup = () => signal.removeEventListener('abort', onAbort);
      }
      if (this._paused) this.resume();
    }

    pause() {
      if (this._paused) return this;
      this._paused = true;
      if (this.input && typeof this.input.pause === 'function') this.input.pause();
      this.emit('pause');
      return this;
    }

    resume() {
      if (!this._paused) return this;
      this._paused = false;
      if (this.input && typeof this.input.resume === 'function') this.input.resume();
      this.emit('resume');
      this._flushPendingLines();
      if (!this._paused && this._pendingLines.length === 0 && !this.closed
          && (this._inputEnded || (this.input && this.input.readableEnded))) {
        this.close();
      }
      return this;
    }

    close() {
      if (this.closed) return;
      this.closed = true;
      if (this._questionAbortCleanup) {
        this._questionAbortCleanup();
        this._questionAbortCleanup = null;
      }
      this._questionCb = null;
      if (this.input && typeof this.input.off === 'function') {
        this.input.off('data', this._onData);
        this.input.off('end', this._onEnd);
        this.input.off('error', this._onError);
        this.input.off('close', this._onClose);
        if (typeof this.input.pause === 'function') this.input.pause();
      }
      this.emit('close');
    }

    [Symbol.dispose]() { this.close(); }
    async [Symbol.asyncDispose]() { this.close(); }

    async *[Symbol.asyncIterator]() {
      const queue = [];
      let done = this.closed;
      let err = null;
      let notify = null;
      const wake = () => { if (notify) { const f = notify; notify = null; f(); } };
      const onLine = (line) => { queue.push(line); wake(); };
      const onClose = () => { done = true; wake(); };
      const onError = (e) => { err = e; done = true; wake(); };
      this.on('line', onLine);
      this.once('close', onClose);
      this.once('error', onError);
      try {
        while (true) {
          if (queue.length > 0) { yield queue.shift(); continue; }
          if (err) throw err;
          if (done) return;
          await new Promise((r) => { notify = r; });
        }
      } finally {
        this.off('line', onLine);
        this.off('close', onClose);
        this.off('error', onError);
        this.close();
      }
    }
  }

  class ReadlinePromisesInterface extends ReadlineInterface {
    question(query, options) {
      if (this.closed) {
        const err = new Error('readline was closed');
        err.code = 'ERR_USE_AFTER_CLOSE';
        return Promise.reject(err);
      }
      const signal = options && options.signal;
      if (signal && signal.aborted) {
        const err = new Error('The operation was aborted');
        err.name = 'AbortError';
        err.code = 'ABORT_ERR';
        return Promise.reject(err);
      }
      return new Promise((resolve, reject) => {
        if (this.output && typeof this.output.write === 'function' && query) {
          this.output.write(String(query));
        }
        const onClose = () => {
          cleanup();
          const err = new Error('readline was closed');
          err.code = 'ERR_USE_AFTER_CLOSE';
          reject(err);
        };
        const onAbort = () => {
          cleanup();
          if (this.output && typeof this.output.write === 'function') this.output.write('\r\n');
          const err = new Error('The operation was aborted');
          err.name = 'AbortError';
          err.code = 'ABORT_ERR';
          reject(err);
        };
        const cleanup = () => {
          this.off('close', onClose);
          if (signal) signal.removeEventListener('abort', onAbort);
          this._questionCb = null;
          this._questionAbortCleanup = null;
        };
        this.once('close', onClose);
        if (signal) signal.addEventListener('abort', onAbort, { once: true });
        this._questionCb = (answer) => {
          cleanup();
          resolve(answer);
        };
        if (this._paused) this.resume();
      });
    }
  }

  const readlinePromisesExports = {
    Interface: ReadlinePromisesInterface,
    Readline: class ReadlineBatch {
      constructor(stream) { this._stream = stream; this._ops = []; }
      cursorTo(x, y) { this._ops.push((s) => internal.ansiCursorTo(s, x, y)); return this; }
      moveCursor(dx, dy) { this._ops.push((s) => internal.ansiMoveCursor(s, dx, dy)); return this; }
      clearLine(dir) { this._ops.push((s) => internal.ansiClearLine(s, dir)); return this; }
      clearScreenDown() { this._ops.push((s) => internal.ansiClearScreenDown(s)); return this; }
      rollback() { this._ops.length = 0; return this; }
      async commit() {
        const ops = this._ops.splice(0, this._ops.length);
        for (const fn of ops) fn(this._stream);
      }
    },
    createInterface(inputOrOpts, output, completer, terminal) {
      return new ReadlinePromisesInterface(inputOrOpts, output, completer, terminal);
    },
  };

  internal.registerBuiltin('readline/promises', () => readlinePromisesExports);
  internal.registerBuiltin('readline', () => ({
    Interface: ReadlineInterface,
    promises: readlinePromisesExports,
    createInterface(inputOrOpts, output, completer, terminal) {
      return new ReadlineInterface(inputOrOpts, output, completer, terminal);
    },
    cursorTo: internal.ansiCursorTo,
    moveCursor: internal.ansiMoveCursor,
    clearLine: internal.ansiClearLine,
    clearScreenDown: internal.ansiClearScreenDown,
    emitKeypressEvents,
  }));
});
