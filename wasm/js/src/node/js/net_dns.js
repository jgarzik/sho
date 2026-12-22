(function registerNetDnsBuiltins(b, internal) {
  'use strict';
  const { EventEmitter, makeRingError } = internal;
  const { Duplex } = internal.loadBuiltin('stream');
  const g = globalThis;
  const Buffer = g.Buffer;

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
    if (typeof s !== 'string' || !s.includes(':')) return false;
    const zoneIdx = s.indexOf('%');
    const addr = zoneIdx === -1 ? s : s.slice(0, zoneIdx);
    const halves = addr.split('::');
    if (halves.length > 2) return false;
    const isCompressed = halves.length === 2;
    const parseGroups = (part, allowV4Tail) => {
      if (part === '') return 0;
      const segs = part.split(':');
      let count = 0;
      for (let i = 0; i < segs.length; i++) {
        const seg = segs[i];
        if (allowV4Tail && i === segs.length - 1 && seg.includes('.')) {
          if (!isIPv4(seg)) return -1;
          count += 2;
        } else if (/^[0-9a-fA-F]{1,4}$/.test(seg)) {
          count += 1;
        } else {
          return -1;
        }
      }
      return count;
    };
    const left = parseGroups(halves[0], !isCompressed);
    if (left < 0) return false;
    if (!isCompressed) return left === 8;
    const right = parseGroups(halves[1], true);
    if (right < 0) return false;
    return left + right < 8;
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
  const kPromisifyCustom = internal.kPromisifyCustom;
  dnsModule.lookup[kPromisifyCustom] = (hostname, opts) => dnsLookupPromise(hostname, opts);
  internal.registerBuiltin('dns', () => dnsModule);
  internal.registerBuiltin('dns/promises', () => dnsPromises);

  // -------------------------------------------------------------------------
  // node:net (TCP4/TCP6/Unix Socket + multishot OP_NET_ACCEPT Server)
  // -------------------------------------------------------------------------
  class Socket extends Duplex {
    constructor(opts = {}) {
      super({ highWaterMark: opts.highWaterMark || 65536 });
      this._fd = opts.fd || 0;
      this._recvUd = 0;
      this._recvSize = 16384;
      this._onRecv = null;
      this._onSendDone = null;
      this._sendBuf = null;
      this._sendOff = 0;
      this._sendCb = null;
      this._refed = true;
      this._connecting = false;
      this._closed = false;
      this._allowHalfOpen = Boolean(opts.allowHalfOpen);
      this._timeoutMs = 0;
      this._timeoutTimer = null;
      this.bytesRead = 0;
      this.bytesWritten = 0;
      this._localAddr = null;
      this._peerAddr = null;
      if (this._fd) {
        this._startRecv();
      }
    }
    _getLocalAddr() {
      if (this._localAddr === null && this._fd) {
        this._localAddr = b.netAddr(this._fd, false) || false;
      }
      return this._localAddr || null;
    }
    _getPeerAddr() {
      if (this._peerAddr === null && this._fd) {
        this._peerAddr = b.netAddr(this._fd, true) || false;
      }
      return this._peerAddr || null;
    }
    get localAddress() { const a = this._getLocalAddr(); return a ? a.address : undefined; }
    get localPort() { const a = this._getLocalAddr(); return a ? a.port : undefined; }
    get remoteAddress() { const a = this._getPeerAddr(); return a ? a.address : undefined; }
    get remotePort() { const a = this._getPeerAddr(); return a ? a.port : undefined; }
    get remoteFamily() { const a = this._getPeerAddr(); return a ? a.family : undefined; }
    _refreshAddrs() {
      this._localAddr = null;
      this._peerAddr = null;
    }
    address() {
      if (!this._fd) return {};
      return b.netAddr(this._fd, false) || {};
    }
    setNoDelay(enable = true) { if (this._fd) b.netSetOpt(this._fd, 'nodelay', Boolean(enable)); return this; }
    setKeepAlive(enable = false) { if (this._fd) b.netSetOpt(this._fd, 'keepalive', Boolean(enable)); return this; }
    _clearTimeout() {
      if (this._timeoutTimer) {
        g.clearTimeout(this._timeoutTimer);
        this._timeoutTimer = null;
      }
    }
    _resetTimeout() {
      this._clearTimeout();
      if (this._timeoutMs > 0 && !this._closed && !this.destroyed) {
        this._timeoutTimer = g.setTimeout(() => {
          this._timeoutTimer = null;
          if (!this._closed && !this.destroyed) this.emit('timeout');
        }, this._timeoutMs);
        this._timeoutTimer.unref();
      }
    }
    setTimeout(ms, cb) {
      if (typeof cb === 'function') this.once('timeout', cb);
      const n = Number(ms);
      this._timeoutMs = Number.isFinite(n) && n > 0 ? n : 0;
      this._resetTimeout();
      return this;
    }
    ref() { this._refed = true; if (this._recvUd) b.ioSetRef(this._recvUd, true); return this; }
    unref() { this._refed = false; if (this._recvUd) b.ioSetRef(this._recvUd, false); return this; }
    _startRecv() {
      if (!this._fd || this._closed || this.destroyed || this._recvUd) return;
      if (!this._onRecv) {
        this._onRecv = (status, data, osErrno) => {
          this._recvUd = 0;
          if (this._closed || this.destroyed) return;
          if (status < 0) {
            if (status === -4 && this._recvSize > 4096) {
              // Domain in-flight I/O byte quota hit (`RING_ELIMIT`): shrink
              // recv reservation and retry instead of tearing down the socket.
              this._recvSize = Math.max(4096, this._recvSize >> 1);
              this._startRecv();
              return;
            }
            if (status !== -7 && status !== -2) {
              this.destroy(makeRingError(status, 'read', osErrno));
            }
            return;
          }
          if (status === 0) {
            this._clearTimeout();
            this.push(null);
            if (!this._allowHalfOpen) this.end();
            return;
          }
          if (status >= this._recvSize && this._recvSize < 65536) {
            this._recvSize = 65536;
          } else if (status < 16384 && this._recvSize > 16384) {
            this._recvSize = 16384;
          }
          if (this._timeoutMs > 0) this._resetTimeout();
          this.bytesRead += status;
          if (this._flowing && !this._paused && !this._encoding && (this._buf === null || this._bufHead >= this._buf.length)) {
            this._emit1('data', data);
          } else {
            this.push(data);
          }
          if (!this._closed && !this.destroyed && !this._ended) {
            this._startRecv();
          }
        };
      }
      this._recvUd = b.netRecv(this._fd, this._recvSize, this._onRecv, this._refed);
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
          info = b.netConnect(cand.family, cand.address, cand.port, (status, osErrno) => {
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
              this.destroy(makeRingError(status, 'connect', osErrno));
              return;
            }
            this._connecting = false;
            this._refreshAddrs();
            this._resetTimeout();
            this._emit0('connect');
            this._emit0('ready');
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
    _getSendDone() {
      let fn = this._onSendDone;
      if (!fn) {
        fn = (status, osErrno) => {
          const buf = this._sendBuf;
          const off = this._sendOff;
          const cb = this._sendCb;
          if (status < 0) {
            this._sendBuf = null;
            this._sendCb = null;
            cb(makeRingError(status, 'write', osErrno));
            return;
          }
          if (this._timeoutMs > 0) this._resetTimeout();
          this.bytesWritten += status;
          const nextOff = off + status;
          if (nextOff < buf.length && status > 0) {
            if (!this._fd || this._closed) {
              this._sendBuf = null;
              this._sendCb = null;
              cb(new Error('Socket closed during write'));
              return;
            }
            this._sendOff = nextOff;
            b.netSend(this._fd, buf.subarray(nextOff), fn);
            return;
          }
          this._sendBuf = null;
          this._sendCb = null;
          if (nextOff < buf.length) cb(makeRingError(-10, 'write'));
          else cb();
        };
        this._onSendDone = fn;
      }
      return fn;
    }
    _write(chunk, encoding, cb) {
      if (this._connecting) {
        this.once('connect', () => this._write(chunk, encoding, cb));
        return;
      }
      if (!this._fd || this._closed) { cb(new Error('Socket is closed')); return; }
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
      if (buf.length === 0) { cb(); return; }
      this._sendBuf = buf;
      this._sendOff = 0;
      this._sendCb = cb;
      b.netSend(this._fd, buf, this._getSendDone());
    }
    _writev(batch, cb) {
      if (this._connecting) {
        this.once('connect', () => this._writev(batch, cb));
        return;
      }
      const bufs = [];
      for (let i = 0; i < batch.length; i++) {
        const item = batch[i];
        const d = item.data;
        const buf = Buffer.isBuffer(d) ? d : Buffer.from(d, item.encoding || 'utf8');
        if (buf.length > 0) bufs.push(buf);
      }
      if (bufs.length === 0) { cb(); return; }
      const combined = bufs.length === 1 ? bufs[0] : b.bufConcat(bufs);
      this._write(combined, 'buffer', cb);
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
      this._clearTimeout();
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
      this._acceptUd = b.netAcceptStart(this._fd, (status, clientFd, more, osErrno) => {
        if (!more) this._acceptUd = 0;
        if (status < 0) {
          if (this.listening && status !== -7 && status !== -2) {
            this.emit('error', makeRingError(status, 'accept', osErrno));
          }
          return;
        }
        const sock = new Socket({ fd: clientFd, allowHalfOpen: this._opts.allowHalfOpen });
        this._emit1('connection', sock);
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
  // node:dgram (IPv4/IPv6 UDP sockets over OP_NET_* SOCK_DGRAM)
  // -------------------------------------------------------------------------
  function makeDgramErr(code, msg) {
    const err = new Error(msg);
    err.code = code;
    return err;
  }

  function toDgramBytes(msg, offset, length) {
    if (Array.isArray(msg)) {
      const parts = msg.map((part) => {
        if (typeof part === 'string') return Buffer.from(part, 'utf8');
        if (part instanceof Uint8Array || Buffer.isBuffer(part)) return Buffer.from(part.buffer, part.byteOffset, part.byteLength);
        throw new TypeError('Buffer list arguments must be buffers or strings');
      });
      return Buffer.concat(parts);
    }
    let buf;
    if (typeof msg === 'string') {
      buf = Buffer.from(msg, 'utf8');
    } else if (msg instanceof Uint8Array || Buffer.isBuffer(msg)) {
      buf = Buffer.from(msg.buffer, msg.byteOffset, msg.byteLength);
    } else if (ArrayBuffer.isView(msg)) {
      buf = Buffer.from(msg.buffer, msg.byteOffset, msg.byteLength);
    } else {
      throw new TypeError('First argument must be a buffer, TypedArray, DataView, string, or array');
    }
    if (offset !== undefined || length !== undefined) {
      const off = offset | 0;
      const len = length !== undefined ? (length | 0) : (buf.length - off);
      if (off < 0 || off > buf.length) {
        throw new RangeError(`Offset is out of bounds: ${off}`);
      }
      if (len < 0 || off + len > buf.length) {
        throw new RangeError(`Length is out of bounds: ${len}`);
      }
      return buf.subarray(off, off + len);
    }
    return buf;
  }

  class DgramSocket extends EventEmitter {
    constructor(typeOrOpts, listener) {
      super();
      let opts;
      if (typeof typeOrOpts === 'string') {
        opts = { type: typeOrOpts };
      } else if (typeOrOpts && typeof typeOrOpts === 'object') {
        opts = typeOrOpts;
      } else {
        throw makeDgramErr('ERR_SOCKET_BAD_TYPE', 'Bad socket type specified. Valid types are: udp4, udp6');
      }
      if (opts.type !== 'udp4' && opts.type !== 'udp6') {
        throw makeDgramErr('ERR_SOCKET_BAD_TYPE', `Bad socket type specified: ${opts.type}`);
      }
      this._type = opts.type;
      this._family = opts.type === 'udp6' ? 2 : 1;
      this._lookup = typeof opts.lookup === 'function' ? opts.lookup : null;
      this._fd = b.dgramSocket(
        this._family,
        Boolean(opts.reuseAddr),
        Boolean(opts.ipv6Only),
        opts.recvBufferSize || 0,
        opts.sendBufferSize || 0,
      );
      this._bindState = 0; // 0 = unbound, 1 = binding (DNS lookup pending), 2 = bound
      this._pendingAfterBind = [];
      this._connected = false;
      this._closed = false;
      this._refed = true;
      this._recvUd = 0;
      this._sendQueueSize = 0;
      this._sendQueueCount = 0;
      this._signal = null;
      this._onAbort = null;
      if (typeof listener === 'function') this.on('message', listener);
      if (opts.signal) {
        this._signal = opts.signal;
        this._onAbort = () => {
          if (!this._closed) this.close();
        };
        if (opts.signal.aborted) {
          g.process.nextTick(this._onAbort);
        } else {
          opts.signal.addEventListener('abort', this._onAbort, { once: true });
        }
      }
    }

    _ensureOpen() {
      if (this._closed || !this._fd) {
        throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running');
      }
    }

    _resolveHost(host, cb) {
      const fam = this._family === 2 ? 6 : 4;
      const defaultAddr = this._family === 2 ? '::1' : '127.0.0.1';
      if (!host) { cb(null, defaultAddr); return; }
      const s = String(host);
      if ((fam === 4 && isIPv4(s)) || (fam === 6 && isIPv6(s))) {
        cb(null, s);
        return;
      }
      const lookupFn = this._lookup || ((h, o, f) => dnsModule.lookup(h, o, f));
      lookupFn(s, { family: fam }, (err, addr) => {
        if (err) cb(err);
        else cb(null, addr);
      });
    }

    _startRecv() {
      if (this._closed || !this._fd || this._recvUd) return;
      const pump = () => {
        if (this._closed || !this._fd) return;
        this._recvUd = b.dgramRecv(this._fd, 65536, (status, msg, rinfo, osErrno) => {
          this._recvUd = 0;
          if (this._closed) return;
          if (status < 0) {
            if (status === -7) return; // canceled
            this.emit('error', makeRingError(status, 'recvmsg', osErrno));
            // Keep receiving after transient errors (e.g. ECONNREFUSED on connected UDP).
            if (!this._closed && this._fd && status !== -2) pump();
            return;
          }
          this.emit('message', msg, rinfo);
          if (!this._closed && this._fd) pump();
        }, this._refed);
      };
      pump();
    }

    _flushPendingAfterBind(err) {
      if (this._pendingAfterBind.length === 0) return;
      const queued = this._pendingAfterBind.splice(0);
      for (const fn of queued) fn(err);
    }

    _bindImplicit() {
      if (this._bindState !== 0) return;
      b.dgramBind(this._fd, this._family, this._family === 2 ? '::' : '0.0.0.0', 0);
      this._bindState = 2;
      this._startRecv();
      g.process.nextTick(() => {
        if (!this._closed) this.emit('listening');
      });
    }

    bind(port, address, cb) {
      this._ensureOpen();
      if (this._bindState !== 0) {
        throw makeDgramErr('ERR_SOCKET_ALREADY_BOUND', 'Socket is already bound');
      }
      let bindPort = 0;
      let bindAddr = this._family === 2 ? '::' : '0.0.0.0';
      if (typeof port === 'function') {
        cb = port;
      } else if (port && typeof port === 'object') {
        if (typeof address === 'function') cb = address;
        bindPort = port.port || 0;
        if (port.address) bindAddr = String(port.address);
      } else {
        if (port !== undefined && port !== null) bindPort = Number(port) || 0;
        if (typeof address === 'function') {
          cb = address;
        } else if (address !== undefined && address !== null) {
          bindAddr = String(address);
        }
      }
      if (typeof cb === 'function') this.once('listening', cb);
      this._bindState = 1;
      const doBind = (resolvedAddr) => {
        if (this._closed || !this._fd) {
          this._bindState = 0;
          this._flushPendingAfterBind(makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running'));
          return;
        }
        try {
          b.dgramBind(this._fd, this._family, resolvedAddr, bindPort);
          this._bindState = 2;
          this._startRecv();
          this._flushPendingAfterBind(null);
          g.process.nextTick(() => {
            if (!this._closed) this.emit('listening');
          });
        } catch (err) {
          this._bindState = 0;
          this._flushPendingAfterBind(err);
          g.process.nextTick(() => {
            if (!this._closed) this.emit('error', err);
          });
        }
      };
      if (bindAddr === '0.0.0.0' || bindAddr === '::' || isIP(bindAddr) !== 0) {
        doBind(bindAddr);
      } else {
        this._resolveHost(bindAddr, (err, addr) => {
          if (err) {
            this._bindState = 0;
            this._flushPendingAfterBind(err);
            g.process.nextTick(() => { if (!this._closed) this.emit('error', err); });
          } else {
            doBind(addr);
          }
        });
      }
      return this;
    }

    connect(port, address, cb) {
      this._ensureOpen();
      if (typeof address === 'function') { cb = address; address = undefined; }
      if (this._connected) {
        throw makeDgramErr('ERR_SOCKET_DGRAM_IS_CONNECTED', 'Already connected');
      }
      if (typeof cb === 'function') this.once('connect', cb);
      const p = Number(port);
      if (!Number.isInteger(p) || p <= 0 || p > 65535) {
        throw makeDgramErr('ERR_SOCKET_BAD_PORT', `Port should be > 0 and < 65536. Received ${port}.`);
      }
      const startConnect = (bindErr) => {
        if (this._closed || !this._fd) return;
        if (bindErr) return;
        this._resolveHost(address, (err, resolvedAddr) => {
          if (this._closed || !this._fd) return;
          if (err) {
            g.process.nextTick(() => this.emit('error', err));
            return;
          }
          try {
            if (this._bindState === 0) {
              this._bindImplicit();
            }
            b.dgramConnect(this._fd, this._family, resolvedAddr, p);
            this._connected = true;
            g.process.nextTick(() => { if (!this._closed) this.emit('connect'); });
          } catch (e) {
            g.process.nextTick(() => { if (!this._closed) this.emit('error', e); });
          }
        });
      };
      if (this._bindState === 1) {
        this._pendingAfterBind.push(startConnect);
      } else {
        startConnect(null);
      }
      return this;
    }

    disconnect() {
      this._ensureOpen();
      if (!this._connected) {
        throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_CONNECTED', 'Not connected');
      }
      b.dgramConnect(this._fd, 0);
      this._connected = false;
    }

    send(msg, offset, length, port, address, cb) {
      this._ensureOpen();
      let payload, dstPort, dstAddr, callback;
      if (this._connected) {
        if (typeof offset === 'function') {
          callback = offset;
          payload = toDgramBytes(msg);
        } else if (offset === undefined) {
          payload = toDgramBytes(msg);
        } else if (typeof length === 'number' && (port === undefined || typeof port === 'function')) {
          callback = typeof port === 'function' ? port : undefined;
          payload = toDgramBytes(msg, offset, length);
        } else {
          throw makeDgramErr('ERR_SOCKET_DGRAM_IS_CONNECTED', 'Already connected');
        }
      } else if (typeof length === 'number') {
        // send(msg, offset, length, port[, address][, callback]) — port may be number or numeric string
        payload = toDgramBytes(msg, offset, length);
        dstPort = port;
        if (typeof address === 'function') {
          callback = address;
        } else {
          dstAddr = address;
          callback = typeof cb === 'function' ? cb : undefined;
        }
      } else {
        // send(msg, port[, address][, callback])
        payload = toDgramBytes(msg);
        dstPort = offset;
        if (typeof length === 'function') {
          callback = length;
        } else {
          dstAddr = length;
          callback = typeof port === 'function' ? port : undefined;
        }
      }

      if (!this._connected) {
        const p = Number(dstPort);
        if (!Number.isInteger(p) || p <= 0 || p > 65535) {
          throw makeDgramErr('ERR_SOCKET_BAD_PORT', `Port should be > 0 and < 65536. Received ${dstPort}.`);
        }
        dstPort = p;
      }

      const dispatchSend = (resolvedAddr) => {
        if (this._closed || !this._fd) {
          const e = makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running');
          if (callback) callback(e);
          else this.emit('error', e);
          return;
        }
        this._sendQueueSize += payload.length;
        this._sendQueueCount += 1;
        b.dgramSend(
          this._fd,
          payload,
          this._connected ? 0 : this._family,
          resolvedAddr || '',
          dstPort || 0,
          (status, osErrno) => {
            this._sendQueueSize = Math.max(0, this._sendQueueSize - payload.length);
            this._sendQueueCount = Math.max(0, this._sendQueueCount - 1);
            if (status < 0) {
              const e = makeRingError(status, 'send', osErrno);
              if (callback) callback(e);
              else if (!this._closed) this.emit('error', e);
            } else if (callback) {
              callback(null, status);
            }
          },
        );
      };

      const startSend = (bindErr) => {
        if (bindErr) {
          if (callback) callback(bindErr);
          return;
        }
        if (this._closed || !this._fd) {
          const e = makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running');
          if (callback) callback(e);
          else this.emit('error', e);
          return;
        }
        if (this._bindState === 0) {
          this._bindImplicit();
        }
        if (this._connected) {
          dispatchSend('');
        } else {
          this._resolveHost(dstAddr, (err, addr) => {
            if (err) {
              if (callback) callback(err);
              else if (!this._closed) this.emit('error', err);
            } else {
              dispatchSend(addr);
            }
          });
        }
      };

      if (this._bindState === 1) {
        this._pendingAfterBind.push(startSend);
      } else {
        startSend(null);
      }
    }

    address() {
      this._ensureOpen();
      const a = b.netAddr(this._fd, false);
      if (!a) throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running');
      return a;
    }

    remoteAddress() {
      this._ensureOpen();
      if (!this._connected) {
        throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_CONNECTED', 'Not connected');
      }
      const a = b.netAddr(this._fd, true);
      if (!a) throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_CONNECTED', 'Not connected');
      return a;
    }

    setBroadcast(flag) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'broadcast', this._family, Boolean(flag));
    }

    setTTL(ttl) {
      this._ensureOpen();
      const v = Number(ttl);
      if (!Number.isInteger(v) || v < 1 || v > 255) {
        throw new RangeError('TTL must be an integer between 1 and 255');
      }
      return b.dgramSockopt(this._fd, 'ttl', this._family, v);
    }

    setMulticastTTL(ttl) {
      this._ensureOpen();
      const v = Number(ttl);
      if (!Number.isInteger(v) || v < 0 || v > 255) {
        throw new RangeError('Multicast TTL must be an integer between 0 and 255');
      }
      return b.dgramSockopt(this._fd, 'multicastTtl', this._family, v);
    }

    setMulticastLoopback(flag) {
      this._ensureOpen();
      return b.dgramSockopt(this._fd, 'multicastLoop', this._family, Boolean(flag));
    }

    setMulticastInterface(iface) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'multicastIf', this._family, String(iface));
    }

    addMembership(multicastAddress, multicastInterface) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'addMembership', this._family, String(multicastAddress), multicastInterface);
    }

    dropMembership(multicastAddress, multicastInterface) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'dropMembership', this._family, String(multicastAddress), multicastInterface);
    }

    getRecvBufferSize() {
      this._ensureOpen();
      return b.dgramSockopt(this._fd, 'getRcvBuf', this._family);
    }

    setRecvBufferSize(size) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'setRcvBuf', this._family, Number(size) | 0);
    }

    getSendBufferSize() {
      this._ensureOpen();
      return b.dgramSockopt(this._fd, 'getSndBuf', this._family);
    }

    setSendBufferSize(size) {
      this._ensureOpen();
      b.dgramSockopt(this._fd, 'setSndBuf', this._family, Number(size) | 0);
    }

    getSendQueueSize() { return this._sendQueueSize; }
    getSendQueueCount() { return this._sendQueueCount; }

    ref() {
      this._refed = true;
      if (this._recvUd) b.ioSetRef(this._recvUd, true);
      return this;
    }

    unref() {
      this._refed = false;
      if (this._recvUd) b.ioSetRef(this._recvUd, false);
      return this;
    }

    close(cb) {
      if (typeof cb === 'function') this.once('close', cb);
      if (this._closed) {
        throw makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running');
      }
      this._closed = true;
      this._bindState = 0;
      this._connected = false;
      if (this._signal && this._onAbort) {
        this._signal.removeEventListener('abort', this._onAbort);
        this._signal = null;
        this._onAbort = null;
      }
      this._flushPendingAfterBind(makeDgramErr('ERR_SOCKET_DGRAM_NOT_RUNNING', 'Not running'));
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
      g.process.nextTick(() => this.emit('close'));
      return this;
    }
  }

  internal.registerBuiltin('dgram', () => ({
    Socket: DgramSocket,
    createSocket: (typeOrOpts, listener) => new DgramSocket(typeOrOpts, listener),
  }));
});
