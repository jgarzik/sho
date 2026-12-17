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
});
