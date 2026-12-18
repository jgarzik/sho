(function registerTlsHttpBuiltins(b, internal) {
  'use strict';
  const { EventEmitter } = internal;
  const { Readable, Writable, Duplex } = internal.loadBuiltin('stream');
  const netModule = internal.loadBuiltin('net');
  const NetServer = netModule.Server;
  const g = globalThis;
  const Buffer = g.Buffer;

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
      // Keep each host `tlsFeed` call well within `HostServiceBroker`'s 4 MiB
      // per-feed output cap by slicing large plaintext/ciphertext buffers into
      // 1 MiB chunks.
      const MAX_TLS_FEED_CHUNK = 1024 * 1024;
      if (netIn && netIn.length > MAX_TLS_FEED_CHUNK) {
        for (let off = 0; off < netIn.length; off += MAX_TLS_FEED_CHUNK) {
          if (this._tlsClosed || this.destroyed || !this._tlsId) return;
          const end = Math.min(off + MAX_TLS_FEED_CHUNK, netIn.length);
          const tailApp = end === netIn.length ? appIn : null;
          this._pump(netIn.subarray(off, end), tailApp);
        }
        return;
      }
      if (appIn && appIn.length > MAX_TLS_FEED_CHUNK) {
        let first = true;
        for (let off = 0; off < appIn.length; off += MAX_TLS_FEED_CHUNK) {
          if (this._tlsClosed || this.destroyed || !this._tlsId) return;
          const end = Math.min(off + MAX_TLS_FEED_CHUNK, appIn.length);
          this._pump(first ? netIn : null, appIn.subarray(off, end));
          first = false;
        }
        return;
      }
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

  const EMPTY_BUF = Buffer.alloc(0);

  function validateHeaderToken(name, value) {
    b.httpValidateHeader(name, value);
  }

  function hasConnToken(hdr, token) {
    if (!hdr) return false;
    const s = String(hdr);
    if (s.indexOf(',') === -1) return s.trim().toLowerCase() === token;
    const parts = s.toLowerCase().split(',');
    for (let i = 0; i < parts.length; i++) {
      if (parts[i].trim() === token) return true;
    }
    return false;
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
      this._hdrs = Object.create(null);
      this._hdrOrder = [];
      this._keepAlive = keepAlive;
      this._chunked = false;
      this._socketCorked = false;
    }
    setHeader(name, value) {
      validateHeaderToken(name, value);
      const origName = String(name);
      const lk = origName.toLowerCase();
      if (this._hdrs[lk] === undefined) this._hdrOrder.push(lk);
      this._hdrs[lk] = [origName, value];
      return this;
    }
    getHeader(name) {
      const e = this._hdrs[String(name).toLowerCase()];
      return e ? e[1] : undefined;
    }
    hasHeader(name) { return this._hdrs[String(name).toLowerCase()] !== undefined; }
    removeHeader(name) {
      const lk = String(name).toLowerCase();
      if (this._hdrs[lk] !== undefined) {
        delete this._hdrs[lk];
        const idx = this._hdrOrder.indexOf(lk);
        if (idx !== -1) this._hdrOrder.splice(idx, 1);
      }
    }
    getHeaders() {
      const out = Object.create(null);
      for (let i = 0; i < this._hdrOrder.length; i++) {
        const lk = this._hdrOrder[i];
        const e = this._hdrs[lk];
        if (e !== undefined) out[lk] = e[1];
      }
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
        const keys = Object.keys(headers);
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          this.setHeader(k, headers[k]);
        }
      }
      return this;
    }
    _corkSocket() {
      if (!this._socketCorked && this.socket && !this.socket.destroyed) {
        this._socketCorked = true;
        this.socket.cork();
        g.process.nextTick(() => this._uncorkSocket());
      }
    }
    _uncorkSocket() {
      if (this._socketCorked) {
        this._socketCorked = false;
        if (this.socket && !this.socket.destroyed) this.socket.uncork();
      }
    }
    _buildHeadBuf(contentLength, initialBody) {
      const hasCL = this._hdrs['content-length'] !== undefined;
      const teEntry = this._hdrs['transfer-encoding'];
      const hasTE = teEntry !== undefined;
      let nextChunked = this._chunked;
      let autoCL = null;
      let autoTE = false;
      let autoConn = null;
      if (hasTE) {
        const teVal = Array.isArray(teEntry[1]) ? teEntry[1].join(',') : String(teEntry[1]);
        const parts = teVal.split(',');
        const lastTok = parts[parts.length - 1].trim().toLowerCase();
        if (lastTok === 'chunked') nextChunked = true;
      } else if (contentLength !== null && !hasCL) {
        autoCL = String(contentLength);
      } else if (contentLength === null && !hasCL) {
        autoTE = true;
        nextChunked = true;
      }
      if (this._hdrs.connection === undefined) {
        autoConn = this._keepAlive ? 'keep-alive' : 'close';
      }
      const pairs = [];
      for (let i = 0; i < this._hdrOrder.length; i++) {
        const e = this._hdrs[this._hdrOrder[i]];
        if (e !== undefined) {
          pairs.push(e[0], e[1]);
        }
      }
      if (autoCL !== null) pairs.push('Content-Length', autoCL);
      if (autoTE) pairs.push('Transfer-Encoding', 'chunked');
      if (autoConn !== null) pairs.push('Connection', autoConn);
      const msg = this.statusMessage || STATUS_CODES[this.statusCode] || 'OK';
      const headBuf = b.httpFormatHead(false, String(this.statusCode), msg, pairs, initialBody || null);
      // Commit header state ONLY after `httpFormatHead` succeeds so a failed
      // attempt (e.g. invalid statusMessage or non-Latin1 header) can be
      // retried cleanly without skipping the response head.
      if (autoCL !== null) {
        this._hdrOrder.push('content-length');
        this._hdrs['content-length'] = ['Content-Length', autoCL];
      }
      if (autoTE) {
        this._hdrOrder.push('transfer-encoding');
        this._hdrs['transfer-encoding'] = ['Transfer-Encoding', 'chunked'];
      }
      if (autoConn !== null) {
        this._hdrOrder.push('connection');
        this._hdrs.connection = ['Connection', autoConn];
      }
      this._chunked = nextChunked;
      this.headersSent = true;
      return headBuf;
    }
    _sendHead(contentLength, initialBody) {
      if (this.headersSent) return;
      const buf = this._buildHeadBuf(contentLength, initialBody);
      this.socket.write(buf);
    }
    _write(chunk, encoding, cb) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
      let headBuf = null;
      if (!this.headersSent) {
        headBuf = this._buildHeadBuf(null, null);
      }
      if (buf.length === 0) {
        if (headBuf) this.socket.write(headBuf);
        cb();
        return;
      }
      this._corkSocket();
      let payload;
      if (this._chunked) {
        payload = b.httpFrameChunk(buf, headBuf, false);
      } else if (headBuf) {
        payload = b.bufConcat([headBuf, buf]);
      } else {
        // Copy caller-owned Buffers before queuing on the corked socket so
        // refilling the buffer inside `cb()` cannot corrupt queued writes.
        payload = Buffer.isBuffer(chunk) ? Buffer.from(buf) : buf;
      }
      if (this.socket.write(payload)) {
        cb();
      } else {
        this._uncorkSocket();
        const sock = this.socket;
        let done = false;
        const onDrain = () => { cleanup(); cb(); };
        const onClose = () => { cleanup(); cb(); };
        const onErr = (err) => { cleanup(); cb(err); };
        const cleanup = () => {
          if (done) return;
          done = true;
          sock.removeListener('drain', onDrain);
          sock.removeListener('close', onClose);
          sock.removeListener('error', onErr);
        };
        sock.once('drain', onDrain);
        sock.once('close', onClose);
        sock.once('error', onErr);
      }
    }
    end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; encoding = undefined; }
      else if (typeof encoding === 'function') { cb = encoding; encoding = undefined; }
      if (!this.headersSent && this._hdrs['transfer-encoding'] === undefined) {
        if (chunk === undefined || chunk === null) {
          this._sendHead(0, null);
        } else if (typeof chunk === 'string' && (!encoding || encoding === 'utf8' || encoding === 'utf-8')) {
          const byteLen = b.byteLength(chunk, 'utf8');
          this._sendHead(byteLen, byteLen > 0 ? chunk : null);
        } else {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
          this._sendHead(buf.length, buf.length > 0 ? buf : null);
        }
        chunk = undefined;
      }
      return super.end(chunk, encoding, cb);
    }
    _final(cb) {
      if (!this.headersSent) this._sendHead(0, null);
      if (this._chunked) this.socket.write('0\r\n\r\n');
      this._uncorkSocket();
      if (this.socket._httpActiveCount > 0) this.socket._httpActiveCount--;
      if (!this._keepAlive || (this.socket._closeAfterRes && this.socket._httpActiveCount === 0)) {
        this.socket.end();
      }
      cb();
    }
  }

  function closeServerConns(conns) {
    for (const sock of conns) {
      if (sock._httpActiveCount > 0) {
        sock._closeAfterRes = true;
      } else {
        try { sock.destroy(); } catch (_) {}
      }
    }
    conns.clear();
  }

  function attachHttpServerConnection(server, socket) {
    if (typeof socket.setNoDelay === 'function') socket.setNoDelay(true);
    socket._httpActiveCount = 0;
    socket._closeAfterRes = false;
    if (server._conns) {
      server._conns.add(socket);
      socket.once('close', () => server._conns.delete(socket));
    }
    let buffer = EMPTY_BUF;
    let bufOff = 0;
    let curReq = null;
    let bodyRemaining = 0;
    let isChunked = false;

    const resetOrCompact = () => {
      if (bufOff >= buffer.length) {
        buffer = EMPTY_BUF;
        bufOff = 0;
      } else if (bufOff > 0 && (bufOff >= 32768 || bufOff * 2 >= buffer.length)) {
        buffer = buffer.subarray(bufOff);
        bufOff = 0;
      }
    };

    const processBuf = () => {
      while (bufOff < buffer.length) {
        if (!curReq) {
          let parsedHead;
          try {
            parsedHead = b.httpParseHead(buffer, bufOff, false);
          } catch (_) {
            try { socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n'); } catch (_e) {}
            socket.destroy();
            return;
          }
          if (!parsedHead) {
            resetOrCompact();
            return;
          }
          bufOff = parsedHead.headEnd;
          const req = new IncomingMessage(socket);
          req.method = parsedHead.method;
          req.url = parsedHead.url;
          req.httpVersion = parsedHead.httpVersion;
          req.headers = parsedHead.headers;
          req.rawHeaders = parsedHead.rawHeaders;
          const keepAlive = !socket._closeAfterRes && parsedHead.keepAlive;
          socket._httpActiveCount++;
          const res = new ServerResponse(socket, keepAlive);

          isChunked = parsedHead.chunked;
          bodyRemaining = parsedHead.contentLength > 0 ? parsedHead.contentLength : 0;
          curReq = req;
          // Emit `'request'` outside parser try/catch so handler exceptions
          // propagate to `process.emit('uncaughtException')` matching Node.js.
          server._emit2('request', req, res);
          if (!isChunked && bodyRemaining === 0) {
            req.complete = true;
            req.push(null);
            curReq = null;
          }
        } else if (isChunked) {
          let r;
          try {
            r = b.httpParseChunked(buffer, bufOff);
          } catch (_) {
            try { socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n'); } catch (_e) {}
            socket.destroy();
            return;
          }
          if (r.consumed > 0) bufOff += r.consumed;
          if (r.data !== null) curReq.push(r.data);
          if (r.done) {
            curReq.complete = true;
            curReq.push(null);
            curReq = null;
            isChunked = false;
          } else {
            resetOrCompact();
            return;
          }
        } else {
          const avail = buffer.length - bufOff;
          if (avail <= 0) break;
          const take = bodyRemaining < avail ? bodyRemaining : avail;
          if (bufOff === 0 && take === buffer.length) {
            const whole = buffer;
            buffer = EMPTY_BUF;
            bufOff = 0;
            curReq.push(whole);
          } else {
            curReq.push(Buffer.from(buffer.subarray(bufOff, bufOff + take)));
            bufOff += take;
          }
          bodyRemaining -= take;
          if (bodyRemaining === 0) {
            curReq.complete = true;
            curReq.push(null);
            curReq = null;
          }
        }
      }
      resetOrCompact();
    };

    socket.on('data', (chunk) => {
      if (bufOff >= buffer.length) {
        buffer = chunk;
        bufOff = 0;
      } else {
        const rem = bufOff === 0 ? buffer : buffer.subarray(bufOff);
        buffer = b.bufConcat([rem, chunk]);
        bufOff = 0;
      }
      processBuf();
    });
    socket.on('error', () => {});
  }

  class HttpServer extends NetServer {
    constructor(opts, requestListener) {
      if (typeof opts === 'function') { requestListener = opts; opts = {}; }
      super(opts);
      this._conns = new Set();
      if (typeof requestListener === 'function') this.on('request', requestListener);
      this.on('connection', (sock) => attachHttpServerConnection(this, sock));
    }
    close(cb) {
      closeServerConns(this._conns);
      return super.close(cb);
    }
  }

  class HttpsServer extends TLSServer {
    constructor(opts, requestListener) {
      super(opts);
      this._conns = new Set();
      if (typeof requestListener === 'function') this.on('request', requestListener);
      this.on('secureConnection', (tlsSock) => attachHttpServerConnection(this, tlsSock));
    }
    close(cb) {
      closeServerConns(this._conns);
      return super.close(cb);
    }
  }

  const httpKeepAlivePool = new Map();
  function evictPooledSocket(sock) {
    const key = sock._httpPoolKey;
    if (!key) return;
    sock._httpPoolKey = null;
    const list = httpKeepAlivePool.get(key);
    if (!list) return;
    const idx = list.indexOf(sock);
    if (idx !== -1) list.splice(idx, 1);
    if (list.length === 0) httpKeepAlivePool.delete(key);
  }
  function ensureHttpClientDispatcher(sock) {
    if (sock._httpDispatched) return;
    sock._httpDispatched = true;
    sock._httpActive = null;
    sock._httpPoolKey = null;
    sock.on('data', (chunk) => {
      const h = sock._httpActive;
      if (h) h.onData(chunk);
      else { evictPooledSocket(sock); sock.destroy(); }
    });
    sock.on('end', () => {
      const h = sock._httpActive;
      if (h) h.onEnd();
      else evictPooledSocket(sock);
    });
    sock.on('error', (err) => {
      const h = sock._httpActive;
      if (h) h.onError(err);
      else evictPooledSocket(sock);
    });
    sock.on('close', () => {
      evictPooledSocket(sock);
    });
  }
  function acquirePooledHttpSocket(key) {
    const list = httpKeepAlivePool.get(key);
    if (!list) return null;
    while (list.length > 0) {
      const sock = list.pop();
      sock._httpPoolKey = null;
      if (!sock.destroyed && !sock._closed && !sock.readableEnded && !sock.writableEnded && !sock.writableFinished && sock._fd) {
        if (list.length === 0) httpKeepAlivePool.delete(key);
        sock.ref();
        return sock;
      }
    }
    httpKeepAlivePool.delete(key);
    return null;
  }
  function releasePooledHttpSocket(key, sock) {
    if (sock.destroyed || sock._closed || sock.readableEnded || sock.writableEnded || sock.writableFinished || !sock._fd) return;
    let list = httpKeepAlivePool.get(key);
    if (!list) {
      list = [];
      httpKeepAlivePool.set(key, list);
    }
    if (list.length >= 8) {
      sock.destroy();
      return;
    }
    sock._httpActive = null;
    sock._httpPoolKey = key;
    sock.unref();
    list.push(sock);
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
      this._hdrs = Object.create(null);
      this._hdrOrder = [];
      if (opts.headers) {
        const keys = Object.keys(opts.headers);
        for (let i = 0; i < keys.length; i++) {
          const k = keys[i];
          this.setHeader(k, opts.headers[k]);
        }
      }
      if (this._hdrs.host === undefined) {
        const defaultPort = isHttps ? 443 : 80;
        const hostHdr = this.host.includes(':') && !this.host.startsWith('[')
          ? `[${this.host}]`
          : this.host;
        this._hdrOrder.push('host');
        this._hdrs.host = ['Host', this.port === defaultPort ? hostHdr : `${hostHdr}:${this.port}`];
      }
      if (this._hdrs.connection === undefined) {
        this._hdrOrder.push('connection');
        this._hdrs.connection = ['Connection', this._isHttps ? 'close' : 'keep-alive'];
      }
      this._bodyChunks = [];
      this._sent = false;
      this.socket = null;
      if (typeof cb === 'function') this.once('response', cb);
    }
    setHeader(name, value) {
      validateHeaderToken(name, value);
      const origName = String(name);
      const lk = origName.toLowerCase();
      if (this._hdrs[lk] === undefined) this._hdrOrder.push(lk);
      this._hdrs[lk] = [origName, value];
    }
    getHeader(name) { const e = this._hdrs[String(name).toLowerCase()]; return e ? e[1] : undefined; }
    removeHeader(name) {
      const lk = String(name).toLowerCase();
      if (this._hdrs[lk] !== undefined) {
        delete this._hdrs[lk];
        const idx = this._hdrOrder.indexOf(lk);
        if (idx !== -1) this._hdrOrder.splice(idx, 1);
      }
    }
    _write(chunk, encoding, cb) {
      this._bodyChunks.push(Buffer.isBuffer(chunk) ? Buffer.from(chunk) : Buffer.from(chunk, encoding || 'utf8'));
      cb();
    }
    _final(cb) {
      if (this._sent) { cb(); return; }
      this._sent = true;
      let body = null;
      if (this._bodyChunks.length === 1) body = this._bodyChunks[0];
      else if (this._bodyChunks.length > 1) body = b.bufConcat(this._bodyChunks);
      if (body && body.length > 0 && this._hdrs['content-length'] === undefined) {
        this._hdrOrder.push('content-length');
        this._hdrs['content-length'] = ['Content-Length', String(body.length)];
      }
      const pairs = [];
      for (let i = 0; i < this._hdrOrder.length; i++) {
        const e = this._hdrs[this._hdrOrder[i]];
        if (e !== undefined) pairs.push(e[0], e[1]);
      }
      let payload;
      try {
        payload = b.httpFormatHead(true, this.method, this.path, pairs, body && body.length > 0 ? body : null);
      } catch (err) {
        cb(err);
        return;
      }

      const connectHost = this.host.startsWith('[') && this.host.endsWith(']')
        ? this.host.slice(1, -1)
        : this.host;
      const canPool = !this._isHttps
        && !hasConnToken(this.getHeader('connection'), 'close')
        && this._opts.agent !== false
        && !this._opts.lookup
        && !this._opts.family;
      const poolKey = canPool ? `${connectHost}:${this.port}` : null;

      const sendAttempt = (allowPooled) => {
        let reused = false;
        let sock = (allowPooled && poolKey) ? acquirePooledHttpSocket(poolKey) : null;
        if (sock) {
          reused = true;
        } else {
          sock = this._isHttps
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
          if (!this._isHttps) {
            sock.once('connect', () => sock.setNoDelay(true));
          }
        }
        this.socket = sock;
        this._emit1('socket', sock);

        let buf = EMPTY_BUF;
        let bufOff = 0;
        let res = null;
        let isChunked = false;
        let remaining = null;
        let resKeepAlive = false;
        let settled = false;

        const finishRes = () => {
          if (res && !res.complete) {
            res.complete = true;
            res.push(null);
          }
        };

        const completeSocket = (reusable) => {
          if (settled) return;
          settled = true;
          sock._httpActive = null;
          if (reusable && poolKey && resKeepAlive && bufOff >= buf.length) {
            releasePooledHttpSocket(poolKey, sock);
          } else {
            sock.destroy();
          }
        };

        const makeHangUpErr = () => {
          const e = new Error('socket hang up');
          e.code = 'ECONNRESET';
          return e;
        };

        const onData = (chunk) => {
          if (bufOff >= buf.length) {
            buf = chunk;
            bufOff = 0;
          } else {
            const rem = bufOff === 0 ? buf : buf.subarray(bufOff);
            buf = b.bufConcat([rem, chunk]);
            bufOff = 0;
          }
          try {
            while (!res) {
              const parsed = b.httpParseHead(buf, bufOff, true);
              if (!parsed) return;
              bufOff = parsed.headEnd;
              const code = parsed.statusCode;
              if (code >= 100 && code < 200 && code !== 101) {
                continue;
              }
              res = new IncomingMessage(sock);
              res.httpVersion = parsed.httpVersion;
              res.statusCode = code;
              res.statusMessage = parsed.statusMessage || STATUS_CODES[code] || '';
              res.headers = parsed.headers;
              res.rawHeaders = parsed.rawHeaders;
              resKeepAlive = parsed.keepAlive;
              isChunked = parsed.chunked;
              if (!isChunked && parsed.contentLength >= 0) {
                remaining = parsed.contentLength;
              }
              this._emit1('response', res);
              if (this.method === 'HEAD' || res.statusCode === 204 || res.statusCode === 304) {
                completeSocket(true);
                finishRes();
                return;
              }
            }
            if (res && !res.complete) {
              if (isChunked) {
                const r = b.httpParseChunked(buf, bufOff);
                if (r.consumed > 0) bufOff += r.consumed;
                if (r.data !== null) res.push(r.data);
                if (r.done) { completeSocket(true); finishRes(); return; }
              } else if (remaining !== null) {
                const avail = buf.length - bufOff;
                const take = remaining < avail ? remaining : avail;
                if (take > 0) {
                  if (bufOff === 0 && take === buf.length) {
                    const whole = buf;
                    buf = EMPTY_BUF;
                    bufOff = 0;
                    res.push(whole);
                  } else {
                    res.push(Buffer.from(buf.subarray(bufOff, bufOff + take)));
                    bufOff += take;
                  }
                  remaining -= take;
                }
                if (remaining <= 0) { completeSocket(true); finishRes(); return; }
              } else if (bufOff < buf.length) {
                const out = bufOff === 0 ? buf : buf.subarray(bufOff);
                buf = EMPTY_BUF;
                bufOff = 0;
                res.push(out);
              }
            }
            if (bufOff >= buf.length) {
              buf = EMPTY_BUF;
              bufOff = 0;
            }
          } catch (err) {
            completeSocket(false);
            this._emit1('error', err);
          }
        };
        const onEnd = () => {
          if (settled) return;
          if (!res) {
            completeSocket(false);
            if (reused) {
              // Stale keep-alive socket closed concurrently by peer; retry once on a fresh socket.
              sendAttempt(false);
              return;
            }
            this.emit('error', makeHangUpErr());
            return;
          }
          if ((remaining !== null && remaining > 0) || (isChunked && !res.complete)) {
            completeSocket(false);
            const err = makeHangUpErr();
            res.emit('error', err);
            this.emit('error', err);
            return;
          }
          finishRes();
          completeSocket(false);
        };
        const onError = (err) => {
          if (settled) return;
          if (!res && reused) {
            completeSocket(false);
            sendAttempt(false);
            return;
          }
          completeSocket(false);
          this.emit('error', err);
        };
        ensureHttpClientDispatcher(sock);
        sock._httpActive = { onData, onEnd, onError };
        sock.write(payload);
      };

      sendAttempt(true);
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
    const req = new g.Request(input, init);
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
});
