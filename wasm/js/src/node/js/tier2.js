(function registerTier2Builtins(b, internal) {
  'use strict';

  const { EventEmitter, Readable, Writable, Duplex, Transform, boot } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

  function makeRingError(status, syscall) {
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
    };
    const [code, desc] = map[status] || ['EIO', 'i/o error'];
    const err = new Error(`${code}: ${desc}, ${syscall}`);
    err.code = code;
    err.errno = status;
    err.syscall = syscall;
    return err;
  }

  // -------------------------------------------------------------------------
  // IP helpers + node:dns & node:dns/promises
  // -------------------------------------------------------------------------
  function isIPv4(s) {
    if (typeof s !== 'string') return false;
    const parts = s.split('.');
    if (parts.length !== 4) return false;
    for (const p of parts) {
      if (!/^\d+$/.test(p) || (p.length > 1 && p[0] === '0')) return false;
      const n = Number(p);
      if (n < 0 || n > 255) return false;
    }
    return true;
  }
  function isIPv6(s) {
    return typeof s === 'string' && s.includes(':') && /^[0-9a-fA-F:.]+$/.test(s);
  }
  function isIP(s) {
    return isIPv4(s) ? 4 : isIPv6(s) ? 6 : 0;
  }

  function dnsLookupPromise(hostname, opts = {}) {
    const host = String(hostname);
    const familyOpt = typeof opts === 'number' ? opts : (opts && opts.family) || 0;
    const all = Boolean(opts && typeof opts === 'object' && opts.all);
    const ipVer = isIP(host);
    if (ipVer !== 0) {
      const rec = { address: host, family: ipVer };
      return Promise.resolve(all ? [rec] : rec);
    }
    const famHint = familyOpt === 4 ? 1 : familyOpt === 6 ? 2 : 0;
    return new Promise((resolve, reject) => {
      b.dnsResolve(host, famHint, (status, list) => {
        if (status < 0 || !list || list.length === 0) {
          const err = new Error(`getaddrinfo ENOTFOUND ${host}`);
          err.code = status === -1 ? 'EACCES' : 'ENOTFOUND';
          err.hostname = host;
          reject(err);
          return;
        }
        resolve(all ? list : list[0]);
      });
    });
  }

  const dnsPromises = {
    lookup: dnsLookupPromise,
    async resolve4(hostname) {
      const list = await dnsLookupPromise(hostname, { family: 4, all: true });
      return list.map((x) => x.address);
    },
    async resolve6(hostname) {
      const list = await dnsLookupPromise(hostname, { family: 6, all: true });
      return list.map((x) => x.address);
    },
    async resolve(hostname, rrtype = 'A') {
      const rt = String(rrtype).toUpperCase();
      if (rt === 'A') return dnsPromises.resolve4(hostname);
      if (rt === 'AAAA') return dnsPromises.resolve6(hostname);
      const err = new Error(`query${rt} ENOTIMP ${hostname}`);
      err.code = 'ENOTIMP';
      err.hostname = String(hostname);
      err.syscall = `query${rt}`;
      throw err;
    },
  };

  const dnsModule = {
    promises: dnsPromises,
    lookup(hostname, opts, cb) {
      if (typeof opts === 'function') { cb = opts; opts = {}; }
      const all = Boolean(opts && typeof opts === 'object' && opts.all);
      dnsLookupPromise(hostname, opts).then(
        (res) => (all ? cb(null, res) : cb(null, res.address, res.family)),
        (err) => cb(err),
      );
    },
    resolve4(hostname, cb) {
      dnsPromises.resolve4(hostname).then((r) => cb(null, r), (e) => cb(e));
    },
    resolve6(hostname, cb) {
      dnsPromises.resolve6(hostname).then((r) => cb(null, r), (e) => cb(e));
    },
    resolve(hostname, rrtype, cb) {
      if (typeof rrtype === 'function') { cb = rrtype; rrtype = 'A'; }
      dnsPromises.resolve(hostname, rrtype).then((r) => cb(null, r), (e) => cb(e));
    },
  };
  const kPromisifyCustom = Symbol.for('nodejs.util.promisify.custom');
  dnsModule.lookup[kPromisifyCustom] = (hostname, opts) => dnsLookupPromise(hostname, opts);
  internal.registerBuiltin('dns', () => dnsModule);
  internal.registerBuiltin('dns/promises', () => dnsPromises);

  // -------------------------------------------------------------------------
  // node:net (TCP4/TCP6/Unix Socket + multishot OP_NET_ACCEPT Server)
  // -------------------------------------------------------------------------
  class Socket extends Duplex {
    constructor(opts = {}) {
      super();
      this._fd = opts.fd || 0;
      this._recvUd = 0;
      this._refed = true;
      this._connecting = false;
      this._closed = false;
      this._allowHalfOpen = Boolean(opts.allowHalfOpen);
      this.bytesRead = 0;
      this.bytesWritten = 0;
      this.remoteAddress = undefined;
      this.remotePort = undefined;
      this.remoteFamily = undefined;
      this.localAddress = undefined;
      this.localPort = undefined;
      if (this._fd) {
        this._refreshAddrs();
        this._startRecv();
      }
    }
    _refreshAddrs() {
      if (!this._fd) return;
      const local = b.netAddr(this._fd, false);
      if (local) { this.localAddress = local.address; this.localPort = local.port; }
      const peer = b.netAddr(this._fd, true);
      if (peer) { this.remoteAddress = peer.address; this.remotePort = peer.port; this.remoteFamily = peer.family; }
    }
    address() {
      if (!this._fd) return {};
      return b.netAddr(this._fd, false) || {};
    }
    setNoDelay(enable = true) { if (this._fd) b.netSetOpt(this._fd, 'nodelay', Boolean(enable)); return this; }
    setKeepAlive(enable = false) { if (this._fd) b.netSetOpt(this._fd, 'keepalive', Boolean(enable)); return this; }
    setTimeout(_ms, _cb) { return this; }
    ref() { this._refed = true; if (this._recvUd) b.ioSetRef(this._recvUd, true); return this; }
    unref() { this._refed = false; if (this._recvUd) b.ioSetRef(this._recvUd, false); return this; }
    _startRecv() {
      if (!this._fd || this._closed || this.destroyed || this._recvUd) return;
      this._recvUd = b.netRecv(this._fd, 65536, (status, data) => {
        this._recvUd = 0;
        if (this._closed || this.destroyed) return;
        if (status < 0) {
          if (status !== -7 && status !== -2) {
            this.destroy(makeRingError(status, 'read'));
          }
          return;
        }
        if (status === 0) {
          this.push(null);
          if (!this._allowHalfOpen) this.end();
          return;
        }
        this.bytesRead += status;
        this.push(Buffer.from(data));
        if (!this._closed && !this.destroyed && !this._ended) {
          this._startRecv();
        }
      }, this._refed);
    }
    connect(opts, hostArg, cbArg) {
      let port, host, pathOpt, cb, familyOpt = 0, autoSelectFamily = true, customLookup = null;
      if (typeof opts === 'object' && opts !== null) {
        port = opts.port;
        host = opts.host || '127.0.0.1';
        pathOpt = opts.path;
        familyOpt = opts.family || 0;
        if (opts.autoSelectFamily === false) autoSelectFamily = false;
        if (typeof opts.lookup === 'function') customLookup = opts.lookup;
        cb = typeof hostArg === 'function' ? hostArg : cbArg;
      } else if (typeof opts === 'string' && isNaN(Number(opts))) {
        pathOpt = opts;
        cb = typeof hostArg === 'function' ? hostArg : cbArg;
      } else {
        port = Number(opts);
        if (typeof hostArg === 'function') { host = '127.0.0.1'; cb = hostArg; }
        else { host = hostArg || '127.0.0.1'; cb = cbArg; }
      }
      if (typeof cb === 'function') this.once('connect', cb);
      this._connecting = true;

      const tryConnectList = (candidates, idx) => {
        if (this.destroyed || this._closed) {
          this._connecting = false;
          return;
        }
        const cand = candidates[idx];
        let info;
        try {
          info = b.netConnect(cand.family, cand.address, cand.port, (status) => {
            if (this.destroyed || this._closed) {
              const fdToClose = this._fd;
              this._fd = 0;
              if (fdToClose) try { b.fsCloseSync(fdToClose); } catch (_) {}
              this._connecting = false;
              return;
            }
            if (status < 0) {
              const fdToClose = this._fd;
              this._fd = 0;
              if (fdToClose) try { b.fsCloseSync(fdToClose); } catch (_) {}
              if (idx + 1 < candidates.length) {
                tryConnectList(candidates, idx + 1);
                return;
              }
              this._connecting = false;
              this.destroy(makeRingError(status, 'connect'));
              return;
            }
            this._connecting = false;
            this._refreshAddrs();
            this.emit('connect');
            this.emit('ready');
            this._startRecv();
            this._flushPending();
          });
        } catch (err) {
          if (idx + 1 < candidates.length && !this.destroyed && !this._closed) {
            g.process.nextTick(() => tryConnectList(candidates, idx + 1));
            return;
          }
          this._connecting = false;
          g.process.nextTick(() => this.destroy(err));
          return;
        }
        this._fd = info.fd;
      };

      if (pathOpt) {
        tryConnectList([{ family: 3, address: pathOpt, port: 0 }], 0);
      } else if (isIPv4(host)) {
        tryConnectList([{ family: 1, address: host, port }], 0);
      } else if (isIPv6(host)) {
        tryConnectList([{ family: 2, address: host, port }], 0);
      } else {
        const lookupOpts = { family: familyOpt, all: autoSelectFamily };
        const lookupPromise = customLookup
          ? new Promise((resolve, reject) => {
              customLookup(host, lookupOpts, (err, addr, fam) => {
                if (err) reject(err);
                else if (Array.isArray(addr)) resolve(addr);
                else resolve([{ address: addr, family: fam || (isIPv6(addr) ? 6 : 4) }]);
              });
            })
          : dnsLookupPromise(host, lookupOpts);
        lookupPromise.then(
          (res) => {
            if (this.destroyed || this._closed) {
              this._connecting = false;
              return;
            }
            const rawList = Array.isArray(res) ? res : [res];
            const seen = new Set();
            const candidates = [];
            for (const item of rawList) {
              if (!item || !item.address) continue;
              const famCode = item.family === 6 || isIPv6(item.address) ? 2 : 1;
              const key = `${famCode}:${item.address}`;
              if (seen.has(key)) continue;
              seen.add(key);
              candidates.push({ family: famCode, address: item.address, port });
              if (!autoSelectFamily) break;
            }
            if (candidates.length === 0) {
              this._connecting = false;
              const err = new Error(`getaddrinfo ENOTFOUND ${host}`);
              err.code = 'ENOTFOUND';
              err.hostname = host;
              this.destroy(err);
              return;
            }
            tryConnectList(candidates, 0);
          },
          (err) => { this._connecting = false; this.destroy(err); },
        );
      }
      return this;
    }
    _write(chunk, encoding, cb) {
      if (this._connecting) {
        this.once('connect', () => this._write(chunk, encoding, cb));
        return;
      }
      if (!this._fd || this._closed) { cb(new Error('Socket is closed')); return; }
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
      if (buf.length === 0) { cb(); return; }
      let off = 0;
      const sendNext = () => {
        if (!this._fd || this._closed) { cb(new Error('Socket closed during write')); return; }
        const slice = off === 0 ? buf : buf.subarray(off);
        b.netSend(this._fd, slice, (status) => {
          if (status < 0) { cb(makeRingError(status, 'write')); return; }
          this.bytesWritten += status;
          off += status;
          if (off < buf.length && status > 0) sendNext();
          else cb();
        });
      };
      sendNext();
    }
    _final(cb) {
      if (this._fd && !this._closed) {
        b.netShutdown(this._fd, 1, () => {
          cb();
          if (this.readableEnded) this._closeFd();
        });
      } else {
        cb();
      }
    }
    _closeFd() {
      if (this._closed) return;
      this._closed = true;
      if (this._recvUd) {
        const ud = this._recvUd;
        this._recvUd = 0;
        b.ioCancel(ud);
      }
      if (this._fd) {
        const fd = this._fd;
        this._fd = 0;
        try { b.fsCloseSync(fd); } catch (_) {}
      }
    }
    destroy(err) {
      if (this.destroyed) return this;
      this.destroyed = true;
      this.readable = false;
      this.writable = false;
      this._closeFd();
      g.process.nextTick(() => {
        if (err) this.emit('error', err);
        this.emit('close', Boolean(err));
      });
      return this;
    }
  }

  class NetServer extends EventEmitter {
    constructor(opts, connectionListener) {
      super();
      if (typeof opts === 'function') { connectionListener = opts; opts = {}; }
      this._opts = opts || {};
      this._fd = 0;
      this._acceptUd = 0;
      this._refed = true;
      this.listening = false;
      if (typeof connectionListener === 'function') this.on('connection', connectionListener);
    }
    listen(portOrOpts, hostArg, backlogArg, cbArg) {
      let port = 0, host = '0.0.0.0', pathOpt = null, backlog = 511, cb = null;
      if (typeof portOrOpts === 'object' && portOrOpts !== null) {
        port = portOrOpts.port || 0;
        host = portOrOpts.host || '0.0.0.0';
        pathOpt = portOrOpts.path || null;
        backlog = portOrOpts.backlog || 511;
        cb = typeof hostArg === 'function' ? hostArg : cbArg;
      } else if (typeof portOrOpts === 'string' && isNaN(Number(portOrOpts))) {
        pathOpt = portOrOpts;
        cb = typeof hostArg === 'function' ? hostArg : cbArg;
      } else {
        port = Number(portOrOpts) || 0;
        if (typeof hostArg === 'function') cb = hostArg;
        else {
          if (typeof hostArg === 'string') host = hostArg;
          if (typeof backlogArg === 'function') cb = backlogArg;
          else {
            if (typeof backlogArg === 'number') backlog = backlogArg;
            if (typeof cbArg === 'function') cb = cbArg;
          }
        }
      }
      if (typeof cb === 'function') this.once('listening', cb);
      try {
        const family = pathOpt ? 3 : (isIPv6(host) ? 2 : 1);
        const bindHost = pathOpt || (host === 'localhost' ? '127.0.0.1' : host);
        this._fd = b.netListen(family, bindHost, pathOpt ? 0 : port, backlog);
        this.listening = true;
        this._armAccept();
        g.process.nextTick(() => this.emit('listening'));
      } catch (err) {
        g.process.nextTick(() => this.emit('error', err));
      }
      return this;
    }
    _armAccept() {
      if (!this._fd || !this.listening) return;
      this._acceptUd = b.netAcceptStart(this._fd, (status, clientFd, more) => {
        if (!more) this._acceptUd = 0;
        if (status < 0) {
          if (this.listening && status !== -7 && status !== -2) {
            this.emit('error', makeRingError(status, 'accept'));
          }
          return;
        }
        const sock = new Socket({ fd: clientFd, allowHalfOpen: this._opts.allowHalfOpen });
        this.emit('connection', sock);
        if (!more && this.listening && this._fd) {
          this._armAccept();
        }
      }, this._refed);
    }
    address() {
      if (!this._fd) return null;
      return b.netAddr(this._fd, false);
    }
    ref() { this._refed = true; if (this._acceptUd) b.ioSetRef(this._acceptUd, true); return this; }
    unref() { this._refed = false; if (this._acceptUd) b.ioSetRef(this._acceptUd, false); return this; }
    close(cb) {
      if (typeof cb === 'function') this.once('close', cb);
      if (!this.listening && !this._fd) {
        g.process.nextTick(() => this.emit('close'));
        return this;
      }
      this.listening = false;
      if (this._acceptUd) {
        const ud = this._acceptUd;
        this._acceptUd = 0;
        b.ioCancel(ud);
      }
      if (this._fd) {
        const fd = this._fd;
        this._fd = 0;
        try { b.fsCloseSync(fd); } catch (_) {}
      }
      g.process.nextTick(() => this.emit('close'));
      return this;
    }
  }

  const netModule = {
    Socket,
    Server: NetServer,
    createServer: (opts, cb) => new NetServer(opts, cb),
    connect: (opts, host, cb) => new Socket().connect(opts, host, cb),
    createConnection: (opts, host, cb) => new Socket().connect(opts, host, cb),
    isIP,
    isIPv4,
    isIPv6,
  };
  internal.registerBuiltin('net', () => netModule);

  // -------------------------------------------------------------------------
  // node:tls (pure-Rust rustls over shoken net.Socket via HostServiceBroker)
  // -------------------------------------------------------------------------
  class TLSSocket extends Duplex {
    constructor(rawSocket, opts = {}) {
      super();
      this.encrypted = true;
      this._isServer = Boolean(opts.isServer);
      this.authorized = this._isServer ? true : (opts.rejectUnauthorized !== false);
      this._raw = rawSocket;
      this._handshakeDone = false;
      this._tlsClosed = false;
      const alpnWire = Array.isArray(opts.ALPNProtocols)
        ? opts.ALPNProtocols.map(String).join('\0')
        : (typeof opts.ALPNProtocols === 'string' ? opts.ALPNProtocols : '');
      this._tlsId = this._isServer
        ? b.tlsServerNew(opts.cert, opts.key, alpnWire)
        : b.tlsClientNew(
            opts.servername || opts.host || 'localhost',
            opts.rejectUnauthorized !== false,
            alpnWire,
            opts.ca || null,
          );
      this._wireRaw();
      if (!this._isServer && !rawSocket._connecting) {
        this._pump(null, null);
      }
    }
    _wireRaw() {
      this._raw.on('connect', () => this._pump(null, null));
      this._raw.on('data', (chunk) => this._pump(chunk, null));
      this._raw.on('end', () => {
        this.push(null);
        this._cleanupTls();
      });
      this._raw.on('error', (err) => this.destroy(err));
      this._raw.on('close', (hadErr) => {
        this._cleanupTls();
        this.emit('close', hadErr);
      });
    }
    _pump(netIn, appIn) {
      if (this._tlsClosed || !this._tlsId) return;
      let res;
      try {
        res = b.tlsFeed(this._tlsId, netIn, appIn);
      } catch (err) {
        this.destroy(err);
        return;
      }
      if (res.netOut && res.netOut.length > 0 && !this._raw.destroyed) {
        this._raw.write(Buffer.from(res.netOut));
      }
      if (res.handshakeDone && !this._handshakeDone) {
        this._handshakeDone = true;
        this.emit('secureConnect');
        this._flushPending();
      }
      if (res.appOut && res.appOut.length > 0) {
        this.push(Buffer.from(res.appOut));
      }
      if (res.eof) {
        this.push(null);
      }
    }
    _write(chunk, encoding, cb) {
      if (!this._handshakeDone) {
        this.once('secureConnect', () => this._write(chunk, encoding, cb));
        return;
      }
      if (this._tlsClosed) { cb(new Error('TLS socket closed')); return; }
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
      this._pump(null, buf);
      cb();
    }
    _final(cb) {
      this._raw.end(() => cb());
    }
    _cleanupTls() {
      if (this._tlsClosed) return;
      this._tlsClosed = true;
      if (this._tlsId) {
        const id = this._tlsId;
        this._tlsId = 0;
        try { b.tlsClose(id); } catch (_) {}
      }
    }
    address() { return this._raw.address(); }
    ref() { this._raw.ref(); return this; }
    unref() { this._raw.unref(); return this; }
    destroy(err) {
      if (this.destroyed) return this;
      this.destroyed = true;
      this._cleanupTls();
      this._raw.destroy();
      g.process.nextTick(() => {
        if (err) this.emit('error', err);
        this.emit('close', Boolean(err));
      });
      return this;
    }
  }

  class TLSServer extends NetServer {
    constructor(opts = {}, secureConnectionListener) {
      super(opts);
      this._tlsOpts = opts;
      if (typeof secureConnectionListener === 'function') {
        this.on('secureConnection', secureConnectionListener);
      }
      this.on('connection', (rawSock) => {
        let tlsSock;
        try {
          tlsSock = new TLSSocket(rawSock, Object.assign({ isServer: true }, this._tlsOpts));
        } catch (err) {
          rawSock.destroy();
          this.emit('tlsClientError', err, rawSock);
          return;
        }
        tlsSock.once('secureConnect', () => {
          this.emit('secureConnection', tlsSock);
        });
        tlsSock.on('error', (err) => {
          this.emit('tlsClientError', err, tlsSock);
        });
      });
    }
  }

  const tlsModule = {
    TLSSocket,
    Server: TLSServer,
    createServer: (opts, cb) => new TLSServer(opts, cb),
    connect(opts, cb) {
      if (typeof opts === 'number') opts = { port: opts };
      const raw = opts.socket || netModule.connect({
        port: opts.port,
        host: opts.host || 'localhost',
        family: opts.family,
        autoSelectFamily: opts.autoSelectFamily,
        lookup: opts.lookup,
      });
      const tlsSock = new TLSSocket(raw, Object.assign({ isServer: false }, opts));
      if (typeof cb === 'function') tlsSock.once('secureConnect', cb);
      return tlsSock;
    },
  };
  internal.registerBuiltin('tls', () => tlsModule);

  // -------------------------------------------------------------------------
  // node:http, node:https, and global Web `fetch` transport
  // -------------------------------------------------------------------------
  const STATUS_CODES = {
    100: 'Continue', 101: 'Switching Protocols',
    200: 'OK', 201: 'Created', 202: 'Accepted', 204: 'No Content', 206: 'Partial Content',
    301: 'Moved Permanently', 302: 'Found', 303: 'See Other', 304: 'Not Modified', 307: 'Temporary Redirect', 308: 'Permanent Redirect',
    400: 'Bad Request', 401: 'Unauthorized', 403: 'Forbidden', 404: 'Not Found', 405: 'Method Not Allowed', 408: 'Request Timeout', 409: 'Conflict', 413: 'Payload Too Large', 429: 'Too Many Requests',
    500: 'Internal Server Error', 501: 'Not Implemented', 502: 'Bad Gateway', 503: 'Service Unavailable', 504: 'Gateway Timeout',
  };
  const METHODS = ['DELETE', 'GET', 'HEAD', 'OPTIONS', 'PATCH', 'POST', 'PUT', 'CONNECT', 'TRACE'];

  const MAX_HTTP_HEADER_BYTES = 64 * 1024;

  function validateHeaderToken(name, value) {
    const n = String(name);
    if (!/^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/.test(n)) {
      throw new TypeError(`Invalid HTTP header name: ${n}`);
    }
    const checkVal = (v) => {
      const s = String(v);
      if (/[\r\n\0]/.test(s)) throw new TypeError(`Invalid characters in HTTP header "${n}"`);
    };
    if (Array.isArray(value)) { for (const v of value) checkVal(v); }
    else checkVal(value);
  }

  function parseStrictContentLength(val) {
    if (val === undefined) return 0;
    const s = String(val).trim();
    if (!/^\d+$/.test(s)) throw new Error('Invalid Content-Length');
    const n = Number(s);
    if (!Number.isSafeInteger(n) || n < 0) throw new Error('Invalid Content-Length');
    return n;
  }

  function parseHeaderBlock(rawStr) {
    const lines = rawStr.split('\r\n');
    const firstLine = lines[0] || '';
    const headers = Object.create(null);
    const rawHeaders = [];
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      const colon = line.indexOf(':');
      if (colon === -1) continue;
      const key = line.slice(0, colon).trim();
      const val = line.slice(colon + 1).trim();
      rawHeaders.push(key, val);
      const lk = key.toLowerCase();
      if (lk === 'content-length' && headers[lk] !== undefined) {
        if (headers[lk] !== val) throw new Error('Conflicting duplicate Content-Length headers');
        continue;
      }
      if (lk === 'set-cookie') {
        if (headers[lk]) headers[lk].push(val);
        else headers[lk] = [val];
      } else if (headers[lk] !== undefined) {
        headers[lk] += ', ' + val;
      } else {
        headers[lk] = val;
      }
    }
    return { firstLine, headers, rawHeaders };
  }

  class IncomingMessage extends Readable {
    constructor(socket) {
      super();
      this.socket = socket;
      this.httpVersion = '1.1';
      this.headers = Object.create(null);
      this.rawHeaders = [];
      this.method = null;
      this.url = '';
      this.statusCode = null;
      this.statusMessage = null;
      this.complete = false;
    }
  }

  class ServerResponse extends Writable {
    constructor(socket, keepAlive) {
      super();
      this.socket = socket;
      this.statusCode = 200;
      this.statusMessage = undefined;
      this.headersSent = false;
      this._headers = new Map();
      this._keepAlive = keepAlive;
      this._chunked = false;
    }
    setHeader(name, value) {
      validateHeaderToken(name, value);
      this._headers.set(String(name).toLowerCase(), { name: String(name), value });
      return this;
    }
    getHeader(name) {
      const e = this._headers.get(String(name).toLowerCase());
      return e ? e.value : undefined;
    }
    hasHeader(name) { return this._headers.has(String(name).toLowerCase()); }
    removeHeader(name) { this._headers.delete(String(name).toLowerCase()); }
    getHeaders() {
      const out = Object.create(null);
      for (const [k, e] of this._headers) out[k] = e.value;
      return out;
    }
    writeHead(statusCode, statusMessage, headers) {
      if (typeof statusMessage === 'object' && statusMessage !== null) {
        headers = statusMessage;
        statusMessage = undefined;
      }
      this.statusCode = statusCode;
      if (statusMessage !== undefined) this.statusMessage = statusMessage;
      if (headers && typeof headers === 'object') {
        for (const [k, v] of Object.entries(headers)) this.setHeader(k, v);
      }
      return this;
    }
    _sendHead(contentLength) {
      if (this.headersSent) return;
      this.headersSent = true;
      if (contentLength !== null && !this.hasHeader('content-length') && !this.hasHeader('transfer-encoding')) {
        this.setHeader('Content-Length', String(contentLength));
      } else if (contentLength === null && !this.hasHeader('content-length') && !this.hasHeader('transfer-encoding')) {
        this.setHeader('Transfer-Encoding', 'chunked');
        this._chunked = true;
      }
      if (!this.hasHeader('connection')) {
        this.setHeader('Connection', this._keepAlive ? 'keep-alive' : 'close');
      }
      const msg = this.statusMessage || STATUS_CODES[this.statusCode] || 'OK';
      let head = `HTTP/1.1 ${this.statusCode} ${msg}\r\n`;
      for (const { name, value } of this._headers.values()) {
        if (Array.isArray(value)) {
          for (const v of value) head += `${name}: ${v}\r\n`;
        } else {
          head += `${name}: ${value}\r\n`;
        }
      }
      head += '\r\n';
      this.socket.write(head);
    }
    _write(chunk, encoding, cb) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
      this._sendHead(null);
      if (buf.length === 0) { cb(); return; }
      if (this._chunked) {
        this.socket.write(`${buf.length.toString(16)}\r\n`);
        this.socket.write(buf);
        this.socket.write('\r\n', cb);
      } else {
        this.socket.write(buf, cb);
      }
    }
    end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; encoding = undefined; }
      else if (typeof encoding === 'function') { cb = encoding; encoding = undefined; }
      if (!this.headersSent) {
        const buf = chunk === undefined || chunk === null
          ? Buffer.alloc(0)
          : (Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8'));
        this._sendHead(buf.length);
        if (buf.length > 0) this.socket.write(buf);
        chunk = undefined;
      }
      return super.end(chunk, encoding, cb);
    }
    _final(cb) {
      if (!this.headersSent) this._sendHead(0);
      if (this._chunked) this.socket.write('0\r\n\r\n');
      if (!this._keepAlive) this.socket.end();
      cb();
    }
  }

  function decodeChunkedIncremental(buf) {
    let pos = 0;
    const parts = [];
    while (true) {
      const crlf = buf.indexOf('\r\n', pos);
      if (crlf === -1) return { done: false, parts, consumed: pos };
      const sizeHex = buf.subarray(pos, crlf).toString('ascii').split(';')[0].trim();
      if (!/^[0-9a-fA-F]+$/.test(sizeHex)) throw new Error('Invalid chunked encoding size');
      const size = parseInt(sizeHex, 16);
      if (!Number.isSafeInteger(size) || size < 0) throw new Error('Invalid chunked encoding size');
      if (size === 0) {
        const afterZero = crlf + 2;
        if (afterZero + 2 > buf.length) return { done: false, parts, consumed: pos };
        // Empty trailer block ends immediately with `\r\n`.
        if (buf[afterZero] === 0x0d && buf[afterZero + 1] === 0x0a) {
          return { done: true, parts, consumed: afterZero + 2 };
        }
        // Non-empty trailer block terminates at `\r\n\r\n`.
        const endMark = buf.indexOf('\r\n\r\n', afterZero);
        if (endMark === -1) return { done: false, parts, consumed: pos };
        return { done: true, parts, consumed: endMark + 4 };
      }
      const dataStart = crlf + 2;
      if (dataStart + size + 2 > buf.length) return { done: false, parts, consumed: pos };
      if (buf[dataStart + size] !== 0x0d || buf[dataStart + size + 1] !== 0x0a) {
        throw new Error('Missing CRLF after chunk payload');
      }
      parts.push(buf.subarray(dataStart, dataStart + size));
      pos = dataStart + size + 2;
    }
  }

  function attachHttpServerConnection(server, socket) {
    let buffer = Buffer.alloc(0);
    let curReq = null;
    let bodyRemaining = 0;
    let isChunked = false;

    const processBuf = () => {
      while (true) {
        if (!curReq) {
          const sep = buffer.indexOf('\r\n\r\n');
          if (sep === -1) {
            if (buffer.length > MAX_HTTP_HEADER_BYTES) { socket.destroy(); return; }
            return;
          }
          if (sep > MAX_HTTP_HEADER_BYTES) { socket.destroy(); return; }
          const headStr = buffer.subarray(0, sep).toString('latin1');
          buffer = buffer.subarray(sep + 4);
          const { firstLine, headers, rawHeaders } = parseHeaderBlock(headStr);
          const m = /^(\S+)\s+(\S+)\s+HTTP\/(\d+\.\d+)$/.exec(firstLine);
          if (!m) { socket.destroy(); return; }
          const req = new IncomingMessage(socket);
          req.method = m[1];
          req.url = m[2];
          req.httpVersion = m[3];
          req.headers = headers;
          req.rawHeaders = rawHeaders;
          const connHdr = (headers.connection || '').toLowerCase();
          const keepAlive = req.httpVersion === '1.1' ? connHdr !== 'close' : connHdr === 'keep-alive';
          const res = new ServerResponse(socket, keepAlive);

          const te = (headers['transfer-encoding'] || '').toLowerCase();
          isChunked = te.includes('chunked');
          if (isChunked && headers['content-length'] !== undefined) {
            throw new Error('Conflicting Transfer-Encoding and Content-Length');
          }
          bodyRemaining = isChunked ? 0 : parseStrictContentLength(headers['content-length']);
          curReq = req;
          server.emit('request', req, res);
          if (!isChunked && bodyRemaining === 0) {
            req.complete = true;
            req.push(null);
            curReq = null;
          }
        } else if (isChunked) {
          const r = decodeChunkedIncremental(buffer);
          for (const p of r.parts) curReq.push(Buffer.from(p));
          if (r.consumed > 0) buffer = buffer.subarray(r.consumed);
          if (r.done) {
            curReq.complete = true;
            curReq.push(null);
            curReq = null;
            isChunked = false;
          } else {
            return;
          }
        } else {
          if (buffer.length === 0) return;
          const take = Math.min(bodyRemaining, buffer.length);
          curReq.push(Buffer.from(buffer.subarray(0, take)));
          buffer = buffer.subarray(take);
          bodyRemaining -= take;
          if (bodyRemaining === 0) {
            curReq.complete = true;
            curReq.push(null);
            curReq = null;
          }
        }
      }
    };

    socket.on('data', (chunk) => {
      buffer = buffer.length === 0 ? chunk : Buffer.concat([buffer, chunk]);
      try { processBuf(); } catch (_) { socket.destroy(); }
    });
    socket.on('error', () => {});
  }

  class HttpServer extends NetServer {
    constructor(opts, requestListener) {
      if (typeof opts === 'function') { requestListener = opts; opts = {}; }
      super(opts);
      if (typeof requestListener === 'function') this.on('request', requestListener);
      this.on('connection', (sock) => attachHttpServerConnection(this, sock));
    }
  }

  class HttpsServer extends TLSServer {
    constructor(opts, requestListener) {
      super(opts);
      if (typeof requestListener === 'function') this.on('request', requestListener);
      this.on('secureConnection', (tlsSock) => attachHttpServerConnection(this, tlsSock));
    }
  }

  class ClientRequest extends Writable {
    constructor(opts, isHttps, cb) {
      super();
      this.method = (opts.method || 'GET').toUpperCase();
      this.path = opts.path || '/';
      this.host = opts.hostname || opts.host || 'localhost';
      this.port = Number(opts.port) || (isHttps ? 443 : 80);
      this._isHttps = isHttps;
      this._opts = opts;
      this._headers = new Map();
      if (opts.headers) {
        for (const [k, v] of Object.entries(opts.headers)) this.setHeader(k, v);
      }
      if (!this._headers.has('host')) {
        const defaultPort = isHttps ? 443 : 80;
        this.setHeader('Host', this.port === defaultPort ? this.host : `${this.host}:${this.port}`);
      }
      if (!this._headers.has('connection')) this.setHeader('Connection', 'close');
      this._bodyChunks = [];
      this._sent = false;
      this.socket = null;
      if (typeof cb === 'function') this.once('response', cb);
    }
    setHeader(name, value) {
      validateHeaderToken(name, value);
      this._headers.set(String(name).toLowerCase(), { name: String(name), value });
    }
    getHeader(name) { const e = this._headers.get(String(name).toLowerCase()); return e ? e.value : undefined; }
    removeHeader(name) { this._headers.delete(String(name).toLowerCase()); }
    _write(chunk, encoding, cb) {
      this._bodyChunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8'));
      cb();
    }
    _final(cb) {
      if (this._sent) { cb(); return; }
      this._sent = true;
      if (/[\r\n\s]/.test(this.method) || /[\r\n\0]/.test(this.path)) {
        cb(new TypeError('Invalid HTTP request method or path'));
        return;
      }
      const body = this._bodyChunks.length ? Buffer.concat(this._bodyChunks) : Buffer.alloc(0);
      if (body.length > 0 && !this._headers.has('content-length')) {
        this.setHeader('Content-Length', String(body.length));
      }
      let head = `${this.method} ${this.path} HTTP/1.1\r\n`;
      for (const { name, value } of this._headers.values()) {
        if (Array.isArray(value)) { for (const v of value) head += `${name}: ${v}\r\n`; }
        else head += `${name}: ${value}\r\n`;
      }
      head += '\r\n';
      const payload = body.length > 0 ? Buffer.concat([Buffer.from(head, 'latin1'), body]) : Buffer.from(head, 'latin1');

      const connectHost = this.host.startsWith('[') && this.host.endsWith(']')
        ? this.host.slice(1, -1)
        : this.host;
      const sock = this._isHttps
        ? tlsModule.connect({
            host: connectHost,
            port: this.port,
            servername: this._opts.servername || connectHost,
            rejectUnauthorized: this._opts.rejectUnauthorized !== false,
            ca: this._opts.ca,
            family: this._opts.family,
            autoSelectFamily: this._opts.autoSelectFamily,
            lookup: this._opts.lookup,
          })
        : netModule.connect({
            host: connectHost,
            port: this.port,
            family: this._opts.family,
            autoSelectFamily: this._opts.autoSelectFamily,
            lookup: this._opts.lookup,
          });
      this.socket = sock;
      this.emit('socket', sock);

      let buf = Buffer.alloc(0);
      let res = null;
      let isChunked = false;
      let remaining = null;

      const finishRes = () => {
        if (res && !res.complete) {
          res.complete = true;
          res.push(null);
        }
      };

      sock.on('data', (chunk) => {
        buf = buf.length === 0 ? chunk : Buffer.concat([buf, chunk]);
        try {
          while (!res) {
            const sep = buf.indexOf('\r\n\r\n');
            if (sep === -1) {
              if (buf.length > MAX_HTTP_HEADER_BYTES) throw new Error('HTTP response headers too large');
              return;
            }
            if (sep > MAX_HTTP_HEADER_BYTES) throw new Error('HTTP response headers too large');
            const headStr = buf.subarray(0, sep).toString('latin1');
            buf = buf.subarray(sep + 4);
            const { firstLine, headers, rawHeaders } = parseHeaderBlock(headStr);
            const m = /^HTTP\/(\d+\.\d+)\s+(\d{3})(?:\s+(.*))?$/.exec(firstLine);
            if (!m) throw new Error(`Malformed HTTP response line: ${firstLine}`);
            const code = parseInt(m[2], 10);
            if (code >= 100 && code < 200 && code !== 101) {
              // Skip interim 1xx responses (e.g., 100 Continue) and continue parsing.
              continue;
            }
            res = new IncomingMessage(sock);
            res.httpVersion = m[1];
            res.statusCode = code;
            res.statusMessage = m[3] || STATUS_CODES[code] || '';
            res.headers = headers;
            res.rawHeaders = rawHeaders;
            const te = (headers['transfer-encoding'] || '').toLowerCase();
            isChunked = te.includes('chunked');
            if (!isChunked && headers['content-length'] !== undefined) {
              remaining = parseStrictContentLength(headers['content-length']);
            }
            this.emit('response', res);
            if (this.method === 'HEAD' || res.statusCode === 204 || res.statusCode === 304) {
              finishRes();
              sock.destroy();
              return;
            }
          }
          if (res && !res.complete) {
            if (isChunked) {
              const r = decodeChunkedIncremental(buf);
              for (const p of r.parts) res.push(Buffer.from(p));
              if (r.consumed > 0) buf = buf.subarray(r.consumed);
              if (r.done) { finishRes(); sock.destroy(); }
            } else if (remaining !== null) {
              const take = Math.min(remaining, buf.length);
              if (take > 0) {
                res.push(Buffer.from(buf.subarray(0, take)));
                buf = buf.subarray(take);
                remaining -= take;
              }
              if (remaining <= 0) { finishRes(); sock.destroy(); }
            } else if (buf.length > 0) {
              res.push(buf);
              buf = Buffer.alloc(0);
            }
          }
        } catch (err) {
          sock.destroy();
          this.emit('error', err);
        }
      });
      sock.on('end', () => finishRes());
      sock.on('error', (err) => this.emit('error', err));
      sock.write(payload);
      cb();
    }
    abort() { if (this.socket) this.socket.destroy(); }
    destroy(err) { if (this.socket) this.socket.destroy(); return super.destroy(err); }
  }

  function normalizeRequestArgs(urlOrOpts, optsOrCb, cbArg, defaultHttps) {
    let opts = {};
    let cb = cbArg;
    if (typeof urlOrOpts === 'string' || urlOrOpts instanceof g.URL) {
      const u = urlOrOpts instanceof g.URL ? urlOrOpts : new g.URL(urlOrOpts);
      if (typeof optsOrCb === 'function') { cb = optsOrCb; }
      else if (optsOrCb && typeof optsOrCb === 'object') { opts = Object.assign({}, optsOrCb); }
      opts.protocol = opts.protocol || u.protocol;
      opts.hostname = opts.hostname || u.hostname;
      opts.port = opts.port || (u.port ? Number(u.port) : (u.protocol === 'https:' ? 443 : 80));
      opts.path = opts.path || (u.pathname + u.search);
    } else {
      opts = Object.assign({}, urlOrOpts || {});
      if (typeof optsOrCb === 'function') cb = optsOrCb;
    }
    const isHttps = opts.protocol ? opts.protocol === 'https:' : defaultHttps;
    return { opts, isHttps, cb };
  }

  function httpRequest(u, o, c) {
    const { opts, isHttps, cb } = normalizeRequestArgs(u, o, c, false);
    return new ClientRequest(opts, isHttps, cb);
  }
  function httpGet(u, o, c) {
    const req = httpRequest(u, o, c);
    req.end();
    return req;
  }
  function httpsRequest(u, o, c) {
    const { opts, isHttps, cb } = normalizeRequestArgs(u, o, c, true);
    return new ClientRequest(opts, isHttps, cb);
  }
  function httpsGet(u, o, c) {
    const req = httpsRequest(u, o, c);
    req.end();
    return req;
  }

  // Wire global Web `fetch` transport (HTTP + HTTPS + redirects + AbortSignal).
  internal.fetchTransport = async function fetchTransport(input, init = {}) {
    const req = input instanceof g.Request ? new g.Request(input, init) : new g.Request(input, init);
    if (req.signal && req.signal.aborted) throw req.signal.reason;
    let currentUrl = req.url;
    let method = req.method;
    let body = req._bodyBytes;
    let redirected = false;
    const reqHeaders = new g.Headers(req.headers);

    for (let hops = 0; hops < 20; hops++) {
      const u = new g.URL(currentUrl);
      const isHttps = u.protocol === 'https:';
      const hdrs = Object.create(null);
      for (const [k, v] of reqHeaders.entries()) hdrs[k] = v;
      const resp = await new Promise((resolve, reject) => {
        if (req.signal && req.signal.aborted) { reject(req.signal.reason); return; }
        const clientReq = new ClientRequest({
          protocol: u.protocol,
          hostname: u.hostname,
          port: u.port ? Number(u.port) : (isHttps ? 443 : 80),
          path: u.pathname + u.search,
          method,
          headers: hdrs,
          rejectUnauthorized: init.rejectUnauthorized !== false,
          ca: init.ca,
        }, isHttps, (incoming) => {
          const chunks = [];
          incoming.on('data', (c) => chunks.push(c));
          incoming.on('end', () => resolve({
            status: incoming.statusCode,
            statusText: incoming.statusMessage,
            headers: incoming.headers,
            body: Buffer.concat(chunks),
          }));
          incoming.on('error', reject);
        });
        if (req.signal) {
          req.signal.addEventListener('abort', () => {
            clientReq.destroy();
            reject(req.signal.reason);
          }, { once: true });
        }
        clientReq.on('error', reject);
        if (body && body.length > 0 && method !== 'GET' && method !== 'HEAD') {
          clientReq.write(body);
        }
        clientReq.end();
      });

      if ((resp.status === 301 || resp.status === 302 || resp.status === 303 || resp.status === 307 || resp.status === 308)
          && resp.headers.location && init.redirect !== 'manual') {
        if (init.redirect === 'error') {
          throw new TypeError('Fetch redirect mode is set to error');
        }
        const nextUrl = new g.URL(resp.headers.location, currentUrl);
        // Strip sensitive credentials when redirecting across origins.
        if (nextUrl.origin !== u.origin) {
          reqHeaders.delete('authorization');
          reqHeaders.delete('cookie');
        }
        currentUrl = nextUrl.href;
        redirected = true;
        if (resp.status === 303 || ((resp.status === 301 || resp.status === 302) && method === 'POST')) {
          method = 'GET';
          body = null;
          reqHeaders.delete('content-type');
          reqHeaders.delete('content-length');
        }
        continue;
      }

      const outHeaders = new g.Headers();
      for (const [k, v] of Object.entries(resp.headers)) {
        if (Array.isArray(v)) { for (const item of v) outHeaders.append(k, item); }
        else outHeaders.set(k, v);
      }
      return new g.Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers: outHeaders,
        url: currentUrl,
        redirected,
      });
    }
    throw new TypeError('Too many redirects');
  };

  class Agent { constructor(opts) { this.options = opts || {}; } destroy() {} }
  const httpModule = {
    METHODS, STATUS_CODES, IncomingMessage, ServerResponse, ClientRequest,
    Server: HttpServer, Agent, globalAgent: new Agent(),
    createServer: (opts, cb) => new HttpServer(opts, cb),
    request: httpRequest,
    get: httpGet,
  };
  const httpsModule = {
    Server: HttpsServer, Agent, globalAgent: new Agent(),
    createServer: (opts, cb) => new HttpsServer(opts, cb),
    request: httpsRequest,
    get: httpsGet,
  };
  internal.registerBuiltin('http', () => httpModule);
  internal.registerBuiltin('https', () => httpsModule);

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

  class Hash {
    constructor(alg) { this._alg = String(alg); this._chunks = []; this._finalized = false; }
    update(data, enc) {
      if (this._finalized) throw new Error('Digest already called');
      this._chunks.push(toBuf(data, enc));
      return this;
    }
    copy() {
      const h = new Hash(this._alg);
      h._chunks = this._chunks.slice();
      return h;
    }
    digest(enc) {
      this._finalized = true;
      const out = Buffer.from(b.cryptoHash(this._alg, Buffer.concat(this._chunks)));
      return enc ? out.toString(enc) : out;
    }
  }

  class Hmac {
    constructor(alg, key) { this._alg = String(alg); this._key = toBuf(key); this._chunks = []; }
    update(data, enc) { this._chunks.push(toBuf(data, enc)); return this; }
    digest(enc) {
      const out = Buffer.from(b.cryptoHmac(this._alg, this._key, Buffer.concat(this._chunks)));
      return enc ? out.toString(enc) : out;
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
      this._key = toBuf(key);
      this._iv = iv ? toBuf(iv) : Buffer.alloc(0);
      this._aad = Buffer.alloc(0);
      this._tag = Buffer.alloc(0);
      this._chunks = [];
    }
    setAAD(buf) { this._aad = toBuf(buf); return this; }
    setAuthTag(buf) { this._tag = toBuf(buf); return this; }
    getAuthTag() { return this._tag; }
    update(data, inEnc, outEnc) {
      this._chunks.push(toBuf(data, inEnc));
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
    webcrypto: internal.webCrypto,
    subtle: internal.webCrypto.subtle,
    getRandomValues: internal.webCrypto.getRandomValues,
    randomUUID: internal.webCrypto.randomUUID,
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
    return (buf, opts = {}) => Buffer.from(b.zlibOp(mode, opts.level !== undefined ? opts.level : 6, toBuf(buf)));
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

  // -------------------------------------------------------------------------
  // node:child_process (directly over OP_PROC_SPAWN / OP_PROC_WAIT / OP_PROC_KILL)
  // -------------------------------------------------------------------------
  function resolveProgram(file) {
    if (file.includes('/')) return file;
    const pathEnv = g.process.env.PATH || '/usr/local/bin:/usr/bin:/bin';
    for (const dir of pathEnv.split(':')) {
      if (!dir) continue;
      const cand = dir.endsWith('/') ? dir + file : dir + '/' + file;
      try {
        const st = b.fsStatSync(cand, false);
        if ((st.mode & 0o170000) === 0o100000 && (st.mode & 0o111) !== 0) return cand;
      } catch (_) {}
    }
    return file;
  }

  const SIGNAL_TO_NUM = {
    SIGHUP: 1, SIGINT: 2, SIGQUIT: 3, SIGILL: 4, SIGTRAP: 5, SIGABRT: 6,
    SIGBUS: 7, SIGFPE: 8, SIGKILL: 9, SIGUSR1: 10, SIGSEGV: 11, SIGUSR2: 12,
    SIGPIPE: 13, SIGALRM: 14, SIGTERM: 15, SIGSTKFLT: 16, SIGCHLD: 17,
    SIGCONT: 18, SIGSTOP: 19, SIGTSTP: 20, SIGTTIN: 21, SIGTTOU: 22,
    SIGURG: 23, SIGXCPU: 24, SIGXFSZ: 25, SIGVTALRM: 26, SIGPROF: 27,
    SIGWINCH: 28, SIGIO: 29, SIGPWR: 30, SIGSYS: 31,
  };
  const NUM_TO_SIGNAL = Object.create(null);
  for (const [name, num] of Object.entries(SIGNAL_TO_NUM)) NUM_TO_SIGNAL[num] = name;

  function resolveSignalNumber(sig) {
    if (sig === undefined || sig === null) return 15;
    if (typeof sig === 'number') {
      if (!Number.isInteger(sig) || sig < 0 || sig > 64) {
        const err = new TypeError(`Unknown signal: ${sig}`);
        err.code = 'ERR_UNKNOWN_SIGNAL';
        throw err;
      }
      return sig;
    }
    const name = String(sig).toUpperCase();
    if (Object.prototype.hasOwnProperty.call(SIGNAL_TO_NUM, name)) {
      return SIGNAL_TO_NUM[name];
    }
    const err = new TypeError(`Unknown signal: ${sig}`);
    err.code = 'ERR_UNKNOWN_SIGNAL';
    throw err;
  }

  function decodeWaitStatus(ws) {
    const sig = ws & 0x7f;
    if (sig === 0) return { exitCode: (ws >> 8) & 0xff, signal: null };
    return { exitCode: null, signal: NUM_TO_SIGNAL[sig] || `SIG${sig}` };
  }

  function encodeEnvArray(envObj) {
    if (!envObj) return null;
    const out = [];
    for (const [k, v] of Object.entries(envObj)) {
      if (v !== undefined) out.push(`${k}=${v}`);
    }
    return out;
  }

  function makePipeReadable(fd, onEof) {
    const r = new Readable();
    let active = true;
    const pump = () => {
      if (!active || !fd) return;
      b.fsReadAsync(fd, 65536, null, (status, data) => {
        if (status <= 0) {
          active = false;
          try { b.fsCloseSync(fd); } catch (_) {}
          r.push(null);
          if (onEof) onEof(r);
          return;
        }
        r.push(Buffer.from(data));
        if (active) pump();
      }, true);
    };
    pump();
    return r;
  }

  function makePipeWritable(fd) {
    let closed = false;
    const closeFd = () => {
      if (!closed) { closed = true; try { b.fsCloseSync(fd); } catch (_) {} }
    };
    const w = new Writable({
      write(chunk, _enc, cb) {
        if (closed) { cb(new Error('Pipe closed')); return; }
        const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        let off = 0;
        const sendNext = () => {
          if (off >= buf.length) { cb(); return; }
          const slice = off === 0 ? buf : buf.subarray(off);
          b.fsWriteAsync(fd, slice, null, (st) => {
            if (st < 0) { cb(makeRingError(st, 'write')); return; }
            if (st === 0) { cb(); return; }
            off += st;
            sendNext();
          });
        };
        sendNext();
      },
      final(cb) { closeFd(); cb(); },
    });
    w._closeFd = closeFd;
    return w;
  }

  function spawn(command, args = [], opts = {}) {
    if (!Array.isArray(args)) { opts = args || {}; args = []; }
    const child = new EventEmitter();
    child.exitCode = null;
    child.signalCode = null;
    child.killed = false;
    child.pid = undefined;
    child.stdin = null;
    child.stdout = null;
    child.stderr = null;

    let prog, argv;
    if (opts.shell) {
      prog = typeof opts.shell === 'string' ? opts.shell : '/bin/sh';
      argv = ['-c', [command, ...args].join(' ')];
    } else {
      prog = resolveProgram(String(command));
      argv = args.map(String);
    }

    let info;
    try {
      info = b.procSpawn(prog, argv, encodeEnvArray(opts.env), opts.cwd || null, true, true, true);
    } catch (err) {
      g.process.nextTick(() => child.emit('error', err));
      return child;
    }

    let exited = false;
    let openStreams = (info.stdoutFd ? 1 : 0) + (info.stderrFd ? 1 : 0);
    const maybeClose = () => {
      if (exited && openStreams <= 0) {
        child.emit('close', child.exitCode, child.signalCode);
      }
    };
    const onPipeEof = (r) => {
      if (r.readableEnded || (!r._flowing && r._buf.length === 0)) {
        openStreams--;
        maybeClose();
      } else {
        r.once('end', () => { openStreams--; maybeClose(); });
      }
    };

    child._handle = info.handle;
    child.pid = info.pid;
    child.stdin = info.stdinFd ? makePipeWritable(info.stdinFd) : null;
    child.stdout = info.stdoutFd ? makePipeReadable(info.stdoutFd, onPipeEof) : null;
    child.stderr = info.stderrFd ? makePipeReadable(info.stderrFd, onPipeEof) : null;

    child._waitUd = b.procWaitAsync(info.handle, (status, waitStatus) => {
      child._waitUd = 0;
      const dec = status === 0 ? decodeWaitStatus(waitStatus) : { exitCode: 1, signal: null };
      child.exitCode = dec.exitCode;
      child.signalCode = dec.signal;
      exited = true;
      if (child.stdin && child.stdin._closeFd) child.stdin._closeFd();
      try { b.fsCloseSync(child._handle); } catch (_) {}
      child.emit('exit', child.exitCode, child.signalCode);
      maybeClose();
    }, true);

    child.kill = (sig = 'SIGTERM') => {
      const sigNum = resolveSignalNumber(sig);
      child.killed = true;
      return b.procKill(child._handle, sigNum);
    };
    child.ref = () => { if (child._waitUd) b.ioSetRef(child._waitUd, true); return child; };
    child.unref = () => { if (child._waitUd) b.ioSetRef(child._waitUd, false); return child; };
    g.process.nextTick(() => child.emit('spawn'));
    return child;
  }

  function spawnSync(command, args = [], opts = {}) {
    if (!Array.isArray(args)) { opts = args || {}; args = []; }
    let prog, argv;
    if (opts.shell) {
      prog = typeof opts.shell === 'string' ? opts.shell : '/bin/sh';
      argv = ['-c', [command, ...args].join(' ')];
    } else {
      prog = resolveProgram(String(command));
      argv = args.map(String);
    }
    const inp = opts.input !== undefined && opts.input !== null ? toBuf(opts.input) : null;
    let res;
    try {
      res = b.procRunSync(prog, argv, encodeEnvArray(opts.env), opts.cwd || null, inp);
    } catch (err) {
      return { pid: 0, output: [null, null, null], stdout: Buffer.alloc(0), stderr: Buffer.alloc(0), status: null, signal: null, error: err };
    }
    const stdoutBuf = Buffer.from(res.stdout);
    const stderrBuf = Buffer.from(res.stderr);
    const dec = decodeWaitStatus(res.status);
    const enc = opts.encoding && opts.encoding !== 'buffer' ? opts.encoding : null;
    const stdout = enc ? stdoutBuf.toString(enc) : stdoutBuf;
    const stderr = enc ? stderrBuf.toString(enc) : stderrBuf;
    return { pid: res.pid, output: [null, stdout, stderr], stdout, stderr, status: dec.exitCode, signal: dec.signal, error: undefined };
  }

  function execFile(file, args, opts, cb) {
    if (typeof args === 'function') { cb = args; args = []; opts = {}; }
    else if (typeof opts === 'function') { cb = opts; if (Array.isArray(args)) opts = {}; else { opts = args || {}; args = []; } }
    opts = opts || {};
    const child = spawn(file, args || [], opts);
    const out = [], errOut = [];
    if (child.stdout) child.stdout.on('data', (c) => out.push(c));
    if (child.stderr) child.stderr.on('data', (c) => errOut.push(c));
    let done = false;
    const finish = (err) => {
      if (done) return;
      done = true;
      const enc = opts.encoding === 'buffer' ? null : (opts.encoding || 'utf8');
      const sOut = Buffer.concat(out);
      const sErr = Buffer.concat(errOut);
      if (cb) cb(err, enc ? sOut.toString(enc) : sOut, enc ? sErr.toString(enc) : sErr);
    };
    child.on('error', finish);
    child.on('close', (code, signal) => {
      if (code !== 0 || signal) {
        const err = new Error(`Command failed: ${file} (exit ${code})`);
        err.code = code;
        err.signal = signal;
        finish(err);
      } else {
        finish(null);
      }
    });
    return child;
  }

  function execFileSync(file, args, opts) {
    if (!Array.isArray(args)) { opts = args || {}; args = []; }
    const res = spawnSync(file, args, opts || {});
    if (res.error) throw res.error;
    if (res.status !== 0) {
      const err = new Error(`Command failed: ${file} (exit ${res.status})`);
      err.status = res.status;
      err.stdout = res.stdout;
      err.stderr = res.stderr;
      throw err;
    }
    return res.stdout;
  }

  function exec(cmd, opts, cb) {
    if (typeof opts === 'function') { cb = opts; opts = {}; }
    return execFile('/bin/sh', ['-c', String(cmd)], opts || {}, cb);
  }
  exec[kPromisifyCustom] = (cmd, opts) => new Promise((resolve, reject) => {
    exec(cmd, opts || {}, (err, stdout, stderr) => {
      if (err) { err.stdout = stdout; err.stderr = stderr; reject(err); }
      else resolve({ stdout, stderr });
    });
  });
  execFile[kPromisifyCustom] = (file, args, opts) => new Promise((resolve, reject) => {
    if (!Array.isArray(args)) { opts = args; args = []; }
    execFile(file, args || [], opts || {}, (err, stdout, stderr) => {
      if (err) { err.stdout = stdout; err.stderr = stderr; reject(err); }
      else resolve({ stdout, stderr });
    });
  });
  function execSync(cmd, opts) {
    return execFileSync('/bin/sh', ['-c', String(cmd)], opts || {});
  }

  internal.registerBuiltin('child_process', () => ({
    spawn, spawnSync, execFile, execFileSync, exec, execSync,
  }));

  // -------------------------------------------------------------------------
  // Structured-clone wire codec for node:worker_threads (preserves undefined,
  // BigInt, NaN/Infinity/-0, Date, RegExp, Error, Map, Set, Buffer,
  // TypedArrays, ArrayBuffer, DataView, and shared/cyclic object graphs).
  // -------------------------------------------------------------------------
  const SC_MAGIC = '__SHO_SC1__:';
  const TYPED_ARRAY_CTORS = {
    Uint8Array: g.Uint8Array,
    Int8Array: g.Int8Array,
    Uint8ClampedArray: g.Uint8ClampedArray,
    Uint16Array: g.Uint16Array,
    Int16Array: g.Int16Array,
    Uint32Array: g.Uint32Array,
    Int32Array: g.Int32Array,
    Float32Array: g.Float32Array,
    Float64Array: g.Float64Array,
    BigInt64Array: g.BigInt64Array,
    BigUint64Array: g.BigUint64Array,
  };

  function serializeStructured(root) {
    const seen = new Map();
    const nodes = [];
    const encode = (val) => {
      if (val === undefined) return { $t: 'u' };
      if (val === null || typeof val === 'boolean' || typeof val === 'string') return val;
      if (typeof val === 'number') {
        if (Number.isNaN(val)) return { $t: 'n', v: 'NaN' };
        if (val === Infinity) return { $t: 'n', v: 'Inf' };
        if (val === -Infinity) return { $t: 'n', v: '-Inf' };
        if (Object.is(val, -0)) return { $t: 'n', v: '-0' };
        return val;
      }
      if (typeof val === 'bigint') return { $t: 'bi', v: val.toString() };
      if (typeof val === 'function' || typeof val === 'symbol') {
        throw new TypeError(`Cannot clone ${typeof val} across worker_threads`);
      }
      if (seen.has(val)) return { $t: 'ref', id: seen.get(val) };
      const id = nodes.length;
      seen.set(val, id);
      nodes.push(null);
      let node;
      if (val instanceof Date) {
        node = { $t: 'date', v: val.getTime() };
      } else if (val instanceof RegExp) {
        node = { $t: 're', s: val.source, f: val.flags };
      } else if (val instanceof Error) {
        node = { $t: 'err', name: val.name, message: val.message, stack: val.stack };
      } else if (Buffer.isBuffer(val)) {
        node = { $t: 'buf', b64: val.toString('base64') };
      } else if (val instanceof ArrayBuffer) {
        node = { $t: 'ab', b64: Buffer.from(new Uint8Array(val)).toString('base64') };
      } else if (val instanceof DataView) {
        const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
        node = { $t: 'dv', b64: Buffer.from(bytes).toString('base64') };
      } else if (ArrayBuffer.isView(val)) {
        const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
        const ctorName = val.constructor && val.constructor.name ? val.constructor.name : 'Uint8Array';
        node = { $t: 'ta', c: ctorName, b64: Buffer.from(bytes).toString('base64') };
      } else if (val instanceof Map) {
        const entries = [];
        for (const [k, v] of val.entries()) entries.push([encode(k), encode(v)]);
        node = { $t: 'map', e: entries };
      } else if (val instanceof Set) {
        const items = [];
        for (const v of val.values()) items.push(encode(v));
        node = { $t: 'set', v: items };
      } else if (Array.isArray(val)) {
        const items = new Array(val.length);
        for (let i = 0; i < val.length; i++) items[i] = encode(val[i]);
        node = { $t: 'arr', v: items };
      } else {
        const entries = [];
        for (const k of Object.keys(val)) entries.push([k, encode(val[k])]);
        node = { $t: 'obj', e: entries };
      }
      nodes[id] = node;
      return { $t: 'ref', id };
    };
    const rootRef = encode(root);
    return SC_MAGIC + JSON.stringify({ r: rootRef, n: nodes });
  }

  function deserializeStructured(payload) {
    if (typeof payload !== 'string' || !payload.startsWith(SC_MAGIC)) {
      try { return JSON.parse(payload); } catch (_) { return payload; }
    }
    const parsed = JSON.parse(payload.slice(SC_MAGIC.length));
    const nodes = parsed.n || [];
    const cache = new Array(nodes.length);
    const hasCache = new Array(nodes.length).fill(false);

    const decode = (v) => {
      if (v === null || typeof v !== 'object') return v;
      switch (v.$t) {
        case 'u': return undefined;
        case 'n':
          if (v.v === 'NaN') return NaN;
          if (v.v === 'Inf') return Infinity;
          if (v.v === '-Inf') return -Infinity;
          if (v.v === '-0') return -0;
          return Number(v.v);
        case 'bi': return BigInt(v.v);
        case 'ref': return decodeNode(v.id);
        default: return v;
      }
    };

    const decodeNode = (id) => {
      if (hasCache[id]) return cache[id];
      const n = nodes[id];
      if (!n) return undefined;
      hasCache[id] = true;
      switch (n.$t) {
        case 'date': { const d = new Date(n.v); cache[id] = d; return d; }
        case 're': { const r = new RegExp(n.s, n.f); cache[id] = r; return r; }
        case 'err': {
          const e = new Error(n.message);
          if (n.name) e.name = n.name;
          if (n.stack) e.stack = n.stack;
          cache[id] = e;
          return e;
        }
        case 'buf': { const buf = Buffer.from(n.b64, 'base64'); cache[id] = buf; return buf; }
        case 'ab': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          cache[id] = ab;
          return ab;
        }
        case 'dv': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          const dv = new DataView(ab);
          cache[id] = dv;
          return dv;
        }
        case 'ta': {
          const buf = Buffer.from(n.b64, 'base64');
          const ab = new ArrayBuffer(buf.length);
          new Uint8Array(ab).set(buf);
          const Ctor = TYPED_ARRAY_CTORS[n.c] || g.Uint8Array;
          const ta = new Ctor(ab);
          cache[id] = ta;
          return ta;
        }
        case 'map': {
          const m = new Map();
          cache[id] = m;
          for (const [k, v] of n.e) m.set(decode(k), decode(v));
          return m;
        }
        case 'set': {
          const s = new Set();
          cache[id] = s;
          for (const item of n.v) s.add(decode(item));
          return s;
        }
        case 'arr': {
          const a = new Array(n.v.length);
          cache[id] = a;
          for (let i = 0; i < n.v.length; i++) a[i] = decode(n.v[i]);
          return a;
        }
        case 'obj': {
          const o = {};
          cache[id] = o;
          for (const [k, v] of n.e) o[k] = decode(v);
          return o;
        }
        default:
          cache[id] = n;
          return n;
      }
    };
    return decode(parsed.r);
  }

  // -------------------------------------------------------------------------
  // node:worker_threads (SMP domains over HostServiceBroker + IPC)
  // -------------------------------------------------------------------------
  const workersById = new Map();
  const isMainThread = boot.isMainThread;
  const threadId = boot.workerId;
  let workerData = undefined;
  if (boot.workerDataJson !== null && boot.workerDataJson !== undefined) {
    try { workerData = deserializeStructured(boot.workerDataJson); } catch (_) { workerData = boot.workerDataJson; }
  }

  let parentPort = null;
  if (!isMainThread) {
    parentPort = new EventEmitter();
    parentPort.postMessage = (val) => {
      b.workerParentPost(serializeStructured(val));
    };
    parentPort.close = () => {
      b.workerSetRef(true, 0);
      parentPort.emit('close');
    };
    parentPort.ref = () => { b.workerSetRef(true, 1); };
    parentPort.unref = () => { b.workerSetRef(true, 0); };
    const origOn = parentPort.on.bind(parentPort);
    parentPort.on = (type, fn) => {
      if (type === 'message') b.workerSetRef(true, 1);
      return origOn(type, fn);
    };
    parentPort.start = () => { b.workerSetRef(true, 1); };
  }

  b.workerSetHandler((tag, wid, payload) => {
    if (tag === 0 && parentPort) {
      let msg;
      try { msg = deserializeStructured(payload); } catch (_) { msg = payload; }
      parentPort.emit('message', msg);
      return;
    }
    const w = workersById.get(wid);
    if (!w) return;
    if (tag === 1) {
      let msg;
      try { msg = deserializeStructured(payload); } catch (_) { msg = payload; }
      w.emit('message', msg);
    } else if (tag === 2) {
      workersById.delete(wid);
      if (w._refed) { w._refed = false; b.workerSetRef(false, -1); }
      w.emit('exit', payload);
    } else if (tag === 3) {
      w.emit('error', new Error(String(payload)));
    }
  });

  class Worker extends EventEmitter {
    constructor(filename, opts = {}) {
      super();
      this._refed = true;
      const isEval = Boolean(opts.eval);
      const codeOrPath = isEval ? String(filename) : (filename instanceof g.URL ? internal.loadBuiltin('url').fileURLToPath(filename) : String(filename));
      const wdWire = opts.workerData === undefined ? 'null' : serializeStructured(opts.workerData);
      this.threadId = b.workerSpawn(isEval, codeOrPath, wdWire);
      workersById.set(this.threadId, this);
      g.process.nextTick(() => this.emit('online'));
    }
    postMessage(val) {
      b.workerPost(this.threadId, serializeStructured(val));
    }
    async terminate() {
      b.workerTerminate(this.threadId);
      if (this._refed) { this._refed = false; b.workerSetRef(false, -1); }
      workersById.delete(this.threadId);
      return 0;
    }
    ref() { if (!this._refed) { this._refed = true; b.workerSetRef(false, 1); } }
    unref() { if (this._refed) { this._refed = false; b.workerSetRef(false, -1); } }
  }

  class MessagePort extends EventEmitter {
    constructor() { super(); this._peer = null; }
    postMessage(val) {
      if (!this._peer) return;
      const cloned = g.structuredClone(val);
      g.process.nextTick(() => this._peer.emit('message', cloned));
    }
    close() { this._peer = null; this.emit('close'); }
    start() {}
    ref() {}
    unref() {}
  }
  class MessageChannel {
    constructor() {
      this.port1 = new MessagePort();
      this.port2 = new MessagePort();
      this.port1._peer = this.port2;
      this.port2._peer = this.port1;
    }
  }

  internal.registerBuiltin('worker_threads', () => ({
    isMainThread, threadId, workerData, parentPort, Worker, MessageChannel, MessagePort,
  }));

  // -------------------------------------------------------------------------
  // node:vm (true per-context isolated global + lexical scope via bindings)
  // -------------------------------------------------------------------------
  const vmContextSet = new WeakSet();
  function createContext(sandbox = {}) {
    if (sandbox === null || typeof sandbox !== 'object') {
      throw new TypeError('sandbox must be an object');
    }
    vmContextSet.add(sandbox);
    return sandbox;
  }
  function isContext(obj) {
    return Boolean(obj && typeof obj === 'object' && vmContextSet.has(obj));
  }
  function runInContext(code, ctx, opts) {
    if (!isContext(ctx)) throw new TypeError('contextifiedObject must be a vm.Context');
    const filename = typeof opts === 'string' ? opts : (opts && opts.filename) || 'evalmachine.<anonymous>';
    return b.vmRunInContext(String(code), ctx, filename);
  }
  function runInNewContext(code, sandbox = {}, opts) {
    const ctx = isContext(sandbox) ? sandbox : createContext(sandbox);
    return runInContext(code, ctx, opts);
  }
  function runInThisContext(code, opts) {
    const filename = typeof opts === 'string' ? opts : (opts && opts.filename) || 'evalmachine.<anonymous>';
    return b.vmRunInThisContext(String(code), filename);
  }
  class Script {
    constructor(code, opts) {
      this._code = String(code);
      this._opts = opts;
    }
    runInContext(ctx, opts) { return runInContext(this._code, ctx, opts || this._opts); }
    runInNewContext(sandbox, opts) { return runInNewContext(this._code, sandbox, opts || this._opts); }
    runInThisContext(opts) { return runInThisContext(this._code, opts || this._opts); }
  }
  internal.registerBuiltin('vm', () => ({
    createContext, isContext, runInContext, runInNewContext, runInThisContext, Script,
  }));

  // -------------------------------------------------------------------------
  // node:test (async test runner with subtests, suites, hooks)
  // -------------------------------------------------------------------------
  const rootTests = [];
  let runnerScheduled = false;
  let currentSuite = null;

  function makeSuite(name) {
    return { name, tests: [], before: [], after: [], beforeEach: [], afterEach: [] };
  }

  async function runSingleTest(entry, indent) {
    let passed = 0, failed = 0, skipped = 0;
    const pad = '  '.repeat(indent);
    if (entry.skip) {
      g.console.log(`${pad}ok - ${entry.name} # SKIP`);
      return { passed: 0, failed: 0, skipped: 1 };
    }
    const subtests = [];
    const ctx = {
      name: entry.name,
      diagnostic(msg) { g.console.log(`${pad}# ${msg}`); },
      skip() { entry._runtimeSkip = true; },
      test(subName, subOpts, subFn) {
        if (typeof subOpts === 'function') { subFn = subOpts; subOpts = {}; }
        const sub = { name: subName, fn: subFn, skip: Boolean(subOpts && subOpts.skip) };
        const p = runSingleTest(sub, indent + 1);
        subtests.push(p);
        return p;
      },
    };
    try {
      await entry.fn(ctx);
      for (const p of subtests) {
        const r = await p;
        passed += r.passed; failed += r.failed; skipped += r.skipped;
      }
      if (entry._runtimeSkip) {
        g.console.log(`${pad}ok - ${entry.name} # SKIP`);
        skipped++;
      } else {
        g.console.log(`${pad}ok - ${entry.name}`);
        passed++;
      }
    } catch (err) {
      g.console.log(`${pad}not ok - ${entry.name}`);
      g.console.error(`${pad}  ${err && err.stack ? err.stack : String(err)}`);
      failed++;
    }
    return { passed, failed, skipped };
  }

  async function runSuite(suite, indent) {
    let passed = 0, failed = 0, skipped = 0;
    for (const h of suite.before) await h();
    for (const item of suite.tests) {
      if (item.isSuite) {
        const r = await runSuite(item, indent + 1);
        passed += r.passed; failed += r.failed; skipped += r.skipped;
      } else {
        for (const h of suite.beforeEach) await h();
        const r = await runSingleTest(item, indent);
        passed += r.passed; failed += r.failed; skipped += r.skipped;
        for (const h of suite.afterEach) await h();
      }
    }
    for (const h of suite.after) await h();
    return { passed, failed, skipped };
  }

  function scheduleRunner() {
    if (runnerScheduled) return;
    runnerScheduled = true;
    g.setImmediate(async () => {
      let totalPass = 0, totalFail = 0, totalSkip = 0;
      for (const item of rootTests) {
        const r = item.isSuite ? await runSuite(item, 0) : await runSingleTest(item, 0);
        totalPass += r.passed; totalFail += r.failed; totalSkip += r.skipped;
      }
      g.console.log(`# tests ${totalPass + totalFail + totalSkip}`);
      g.console.log(`# pass ${totalPass}`);
      g.console.log(`# fail ${totalFail}`);
      if (totalFail > 0) g.process.exitCode = 1;
    });
  }

  function testFn(name, opts, fn) {
    if (typeof opts === 'function') { fn = opts; opts = {}; }
    const entry = { name: String(name), fn, skip: Boolean(opts && opts.skip), isSuite: false };
    if (currentSuite) currentSuite.tests.push(entry);
    else { rootTests.push(entry); scheduleRunner(); }
    return Promise.resolve();
  }
  testFn.skip = (name, fn) => testFn(name, { skip: true }, fn);

  function describeFn(name, opts, fn) {
    if (typeof opts === 'function') { fn = opts; opts = {}; }
    const suite = makeSuite(String(name));
    suite.isSuite = true;
    const prev = currentSuite;
    currentSuite = suite;
    try { if (typeof fn === 'function') fn(); } finally { currentSuite = prev; }
    if (prev) prev.tests.push(suite);
    else { rootTests.push(suite); scheduleRunner(); }
  }
  const addHook = (kind) => (fn) => { if (currentSuite) currentSuite[kind].push(fn); };
  testFn.test = testFn;
  testFn.describe = describeFn;
  testFn.suite = describeFn;
  testFn.it = testFn;
  testFn.before = addHook('before');
  testFn.after = addHook('after');
  testFn.beforeEach = addHook('beforeEach');
  testFn.afterEach = addHook('afterEach');
  internal.registerBuiltin('test', () => testFn);
});
