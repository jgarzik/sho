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
      if (res.netOut !== null && res.netOut.length > 0 && !this._raw.destroyed) {
        this._raw.write(res.netOut);
      }
      if (res.handshakeDone && !this._handshakeDone) {
        this._handshakeDone = true;
        this.emit('secureConnect');
        this._flushPending();
      }
      if (res.appOut !== null && res.appOut.length > 0) {
        if (this._flowing && !this._paused && !this._encoding && (this._buf === null || this._bufHead >= this._buf.length)) {
          this._emit1('data', res.appOut);
        } else {
          this.push(res.appOut);
        }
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
    setNoDelay(enable = true) { this._raw.setNoDelay(enable); return this; }
    setKeepAlive(enable = false) { this._raw.setKeepAlive(enable); return this; }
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
    constructor(socket, parsed, isResponse) {
      super();
      this.socket = socket;
      if (parsed) {
        this.httpVersion = parsed.httpVersion;
        this.headers = parsed.headers;
        this.rawHeaders = parsed.rawHeaders;
        if (isResponse) {
          this.method = null;
          this.url = '';
          this.statusCode = parsed.statusCode;
          this.statusMessage = parsed.statusMessage || STATUS_CODES[parsed.statusCode] || '';
        } else {
          this.method = parsed.method;
          this.url = parsed.url;
          this.statusCode = null;
          this.statusMessage = null;
        }
      } else {
        this.httpVersion = '1.1';
        this.headers = Object.create(null);
        this.rawHeaders = [];
        this.method = null;
        this.url = '';
        this.statusCode = null;
        this.statusMessage = null;
      }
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
      this._hdrs = null;
      this._hdrOrder = null;
      this._fastPairs = null;
      this._fastFlags = 0;
      this._keepAlive = keepAlive;
      this._chunked = false;
      this._socketCorked = false;
    }
    _ensureHdrs() {
      if (this._hdrs !== null) return;
      const hdrs = Object.create(null);
      const order = [];
      const fp = this._fastPairs;
      if (fp !== null) {
        for (let i = 0; i < fp.length; i += 2) {
          const origName = String(fp[i]);
          const lk = origName.toLowerCase();
          if (hdrs[lk] === undefined) order.push(lk);
          hdrs[lk] = [origName, fp[i + 1]];
        }
        this._fastPairs = null;
        this._fastFlags = 0;
      }
      this._hdrs = hdrs;
      this._hdrOrder = order;
    }
    setHeader(name, value) {
      this._ensureHdrs();
      validateHeaderToken(name, value);
      const origName = String(name);
      const lk = origName.toLowerCase();
      if (this._hdrs[lk] === undefined) this._hdrOrder.push(lk);
      this._hdrs[lk] = [origName, value];
      return this;
    }
    getHeader(name) {
      if (this._hdrs === null) {
        if (this._fastPairs === null) return undefined;
        this._ensureHdrs();
      }
      const e = this._hdrs[String(name).toLowerCase()];
      return e ? e[1] : undefined;
    }
    hasHeader(name) {
      if (this._hdrs === null) {
        if (this._fastPairs === null) return false;
        this._ensureHdrs();
      }
      return this._hdrs[String(name).toLowerCase()] !== undefined;
    }
    removeHeader(name) {
      if (this._hdrs === null) {
        if (this._fastPairs === null) return;
        this._ensureHdrs();
      }
      const lk = String(name).toLowerCase();
      if (this._hdrs[lk] !== undefined) {
        delete this._hdrs[lk];
        const idx = this._hdrOrder.indexOf(lk);
        if (idx !== -1) this._hdrOrder.splice(idx, 1);
      }
    }
    getHeaders() {
      const out = Object.create(null);
      if (this._hdrs === null) {
        const fp = this._fastPairs;
        if (fp !== null) {
          for (let i = 0; i < fp.length; i += 2) {
            out[String(fp[i]).toLowerCase()] = fp[i + 1];
          }
        }
        return out;
      }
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
        if (this._hdrs === null && this._fastPairs === null) {
          const fp = b.httpCollectHeaders(headers);
          if (fp !== null) {
            this._fastFlags = fp.pop();
            this._fastPairs = fp;
            return this;
          }
        }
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
      if (this._hdrs === null) {
        const flags = this._fastFlags;
        const hasCL = (flags & 1) !== 0;
        const hasTE = (flags & 2) !== 0;
        let nextChunked = this._chunked || ((flags & 4) !== 0);
        let autoCL = null;
        let autoTE = false;
        let autoConn = null;
        if (!hasTE) {
          if (contentLength !== null && !hasCL) {
            autoCL = contentLength;
          } else if (contentLength === null && !hasCL) {
            autoTE = true;
            nextChunked = true;
          }
        }
        if ((flags & 8) === 0) {
          autoConn = this._keepAlive ? 'keep-alive' : 'close';
        }
        const pairs = this._fastPairs !== null ? this._fastPairs : [];
        const baseLen = pairs.length;
        if (autoCL !== null) pairs.push('Content-Length', String(autoCL));
        if (autoTE) pairs.push('Transfer-Encoding', 'chunked');
        if (autoConn !== null) pairs.push('Connection', autoConn);
        const msg = this.statusMessage || STATUS_CODES[this.statusCode] || 'OK';
        let headBuf;
        try {
          headBuf = b.httpFormatHead(false, this.statusCode, msg, pairs, initialBody || null);
        } catch (err) {
          pairs.length = baseLen;
          throw err;
        }
        if (this._fastPairs === null && pairs.length > 0) this._fastPairs = pairs;
        if (autoCL !== null) this._fastFlags |= 1;
        if (autoTE) this._fastFlags |= 6;
        if (autoConn !== null) this._fastFlags |= autoConn === 'close' ? 24 : 8;
        this._chunked = nextChunked;
        this.headersSent = true;
        return headBuf;
      }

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
      const headBuf = b.httpFormatHead(false, this.statusCode, msg, pairs, initialBody || null);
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
        this._uncorkSocket();
      }
    }
    end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; encoding = undefined; }
      else if (typeof encoding === 'function') { cb = encoding; encoding = undefined; }
      const noTE = this._hdrs === null
        ? (this._fastFlags & 2) === 0
        : this._hdrs['transfer-encoding'] === undefined;
      if (!this.headersSent && noTE) {
        const hasCL = this._hdrs === null
          ? (this._fastFlags & 1) !== 0
          : this._hdrs['content-length'] !== undefined;
        if (chunk === undefined || chunk === null) {
          this._sendHead(0, null);
        } else if (typeof chunk === 'string' && (!encoding || encoding === 'utf8' || encoding === 'utf-8')) {
          if (hasCL) {
            this._sendHead(0, chunk.length > 0 ? chunk : null);
          } else {
            const byteLen = b.byteLength(chunk, 'utf8');
            this._sendHead(byteLen, byteLen > 0 ? chunk : null);
          }
        } else {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding || 'utf8');
          this._sendHead(buf.length, buf.length > 0 ? buf : null);
        }
        // Fast-path direct finish when head + entire body have been flushed without pending writes.
        if (!this._writing && (this._pending === null || this._pendingHead >= this._pending.length) && this._corked === 0) {
          this.writableEnded = true;
          this._uncorkSocket();
          if (this.socket._httpActiveCount > 0) this.socket._httpActiveCount--;
          if (!this._keepAlive || (this.socket._closeAfterRes && this.socket._httpActiveCount === 0)) {
            this.socket.end();
          }
          if (!this.writableFinished) {
            this.writableFinished = true;
            this.writable = false;
            if (typeof cb === 'function') this.once('finish', cb);
            this._emit0('finish');
            this._emit0('close');
          }
          return this;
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
          const req = new IncomingMessage(socket, parsedHead, false);
          if (req.headers.upgrade !== undefined) {
            req.upgrade = true;
            const head = bufOff < buffer.length
              ? Buffer.from(buffer.subarray(bufOff))
              : Buffer.alloc(0);
            buffer = EMPTY_BUF;
            bufOff = 0;
            socket.removeListener('data', onSocketData);
            if (server._conns) server._conns.delete(socket);
            if (server.listenerCount('upgrade') > 0) {
              server.emit('upgrade', req, socket, head);
            } else {
              socket.destroy();
            }
            return;
          }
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
            const slice = buffer.subarray(bufOff, bufOff + take);
            curReq.push(buffer.length <= 16384 ? slice : Buffer.from(slice));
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

    const onSocketData = (chunk) => {
      if (bufOff >= buffer.length) {
        buffer = chunk;
        bufOff = 0;
      } else {
        const rem = bufOff === 0 ? buffer : buffer.subarray(bufOff);
        buffer = b.bufConcat([rem, chunk]);
        bufOff = 0;
      }
      processBuf();
    };
    socket.on('data', onSocketData);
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
    const onData = (chunk) => {
      const h = sock._httpActive;
      if (h) h.onData(chunk);
      else { evictPooledSocket(sock); sock.destroy(); }
    };
    const onEnd = () => {
      const h = sock._httpActive;
      if (h) h.onEnd();
      else { evictPooledSocket(sock); sock.destroy(); }
    };
    const onError = (err) => {
      const h = sock._httpActive;
      if (h) h.onError(err);
      else { evictPooledSocket(sock); sock.destroy(); }
    };
    const onClose = () => {
      evictPooledSocket(sock);
    };
    sock._httpOnData = onData;
    sock._httpOnEnd = onEnd;
    sock._httpOnError = onError;
    sock._httpOnClose = onClose;
    sock.on('data', onData);
    sock.on('end', onEnd);
    sock.on('error', onError);
    sock.on('close', onClose);
  }
  function detachHttpClientDispatcher(sock) {
    if (!sock || !sock._httpDispatched) return;
    sock._httpDispatched = false;
    sock._httpActive = null;
    evictPooledSocket(sock);
    if (sock._httpOnData) sock.removeListener('data', sock._httpOnData);
    if (sock._httpOnEnd) sock.removeListener('end', sock._httpOnEnd);
    if (sock._httpOnError) sock.removeListener('error', sock._httpOnError);
    if (sock._httpOnClose) sock.removeListener('close', sock._httpOnClose);
    sock._httpOnData = null;
    sock._httpOnEnd = null;
    sock._httpOnError = null;
    sock._httpOnClose = null;
  }
  let nextAgentId = 1;
  function isPoolableSocket(sock) {
    if (sock.destroyed || sock._ended || sock.readableEnded || sock.writableEnded || sock.writableFinished) {
      return false;
    }
    if (sock.encrypted) {
      return Boolean(
        !sock._tlsClosed
        && sock._raw
        && !sock._raw.destroyed
        && !sock._raw._closed
        && !sock._raw._ended
        && !sock._raw.readableEnded
        && sock._raw._fd
      );
    }
    return Boolean(!sock._closed && sock._fd);
  }
  function acquirePooledHttpSocket(key) {
    const list = httpKeepAlivePool.get(key);
    if (!list) return null;
    while (list.length > 0) {
      const sock = list.pop();
      sock._httpPoolKey = null;
      if (isPoolableSocket(sock)) {
        if (list.length === 0) httpKeepAlivePool.delete(key);
        sock.ref();
        return sock;
      }
      sock.destroy();
    }
    httpKeepAlivePool.delete(key);
    return null;
  }
  function releasePooledHttpSocket(key, sock) {
    if (!isPoolableSocket(sock)) {
      sock.destroy();
      return;
    }
    let list = httpKeepAlivePool.get(key);
    if (!list) {
      list = [];
      httpKeepAlivePool.set(key, list);
    }
    if (list.length >= 256) {
      sock.destroy();
      return;
    }
    sock._httpActive = null;
    sock._httpPoolKey = key;
    sock.unref();
    list.push(sock);
  }
  function destroyPooledSocketsForAgent(agentPrefix) {
    for (const [key, list] of Array.from(httpKeepAlivePool.entries())) {
      if (key.startsWith(agentPrefix)) {
        httpKeepAlivePool.delete(key);
        for (let i = 0; i < list.length; i++) {
          const s = list[i];
          s._httpPoolKey = null;
          try { s.destroy(); } catch (_) {}
        }
      }
    }
  }

  const tlsCaIdCache = new Map();
  let nextTlsCaId = 1;
  function getTlsCaPoolTag(ca) {
    if (ca == null) return 'n';
    const raw = typeof ca === 'string'
      ? ca
      : (ca instanceof Uint8Array
          ? Buffer.from(ca.buffer, ca.byteOffset, ca.byteLength).toString('latin1')
          : String(ca));
    let id = tlsCaIdCache.get(raw);
    if (id === undefined) {
      if (tlsCaIdCache.size >= 256) return 'c:' + raw;
      id = 'c' + (nextTlsCaId++);
      tlsCaIdCache.set(raw, id);
    }
    return id;
  }

  class Agent {
    constructor(opts) {
      this.options = opts || {};
      this._id = nextAgentId++;
    }
    destroy() {
      destroyPooledSocketsForAgent(`a${this._id}|`);
    }
  }
  const globalHttpAgent = new Agent();
  const globalHttpsAgent = new Agent();

  class ClientRequest extends Writable {
    constructor(opts, isHttps, cb) {
      super();
      const rawMethod = opts.method;
      this.method = rawMethod ? (rawMethod === 'GET' || rawMethod === 'POST' ? rawMethod : rawMethod.toUpperCase()) : 'GET';
      this.path = opts.path || '/';
      this.host = opts.hostname || opts.host || 'localhost';
      this.port = Number(opts.port) || (isHttps ? 443 : 80);
      this._isHttps = isHttps;
      // Snapshot scalar/callback request options at construction so caller
      // mutations to `opts` after `http.request(opts)` cannot alter in-flight
      // requests or keep-alive retries (zero extra wrapper object allocation).
      const effAgent = (opts.agent === undefined || opts.agent === null)
        ? (isHttps ? globalHttpsAgent : globalHttpAgent)
        : opts.agent;
      const agentOpts = (effAgent && typeof effAgent === 'object' && effAgent.options) || null;
      this._agent = effAgent;
      this._servername = opts.servername !== undefined
        ? opts.servername
        : (agentOpts && agentOpts.servername);
      const rejectOpt = opts.rejectUnauthorized !== undefined
        ? opts.rejectUnauthorized
        : (agentOpts && agentOpts.rejectUnauthorized);
      this._rejectUnauthorized = rejectOpt !== false;
      this._ca = opts.ca !== undefined ? opts.ca : (agentOpts && agentOpts.ca);
      this._family = opts.family;
      this._autoSelectFamily = opts.autoSelectFamily;
      this._lookup = opts.lookup;
      this._hdrs = null;
      this._hdrOrder = null;
      this._fastPairs = null;
      this._fastFlags = 0;
      if (opts.headers) {
        const fp = b.httpCollectHeaders(opts.headers);
        if (fp !== null) {
          this._fastFlags = fp.pop();
          this._fastPairs = fp;
        } else {
          const keys = Object.keys(opts.headers);
          for (let i = 0; i < keys.length; i++) {
            const k = keys[i];
            this.setHeader(k, opts.headers[k]);
          }
        }
      }
      const hasHost = this._hdrs === null ? (this._fastFlags & 32) !== 0 : this._hdrs.host !== undefined;
      if (!hasHost) {
        const defaultPort = isHttps ? 443 : 80;
        const hostHdr = this.host.includes(':') && !this.host.startsWith('[')
          ? `[${this.host}]`
          : this.host;
        const hostVal = this.port === defaultPort ? hostHdr : `${hostHdr}:${this.port}`;
        validateHeaderToken('Host', hostVal);
        if (this._hdrs === null) {
          if (this._fastPairs === null) this._fastPairs = ['Host', hostVal];
          else this._fastPairs.push('Host', hostVal);
          this._fastFlags |= 32;
        } else {
          this._hdrOrder.push('host');
          this._hdrs.host = ['Host', hostVal];
        }
      }
      const hasConn = this._hdrs === null ? (this._fastFlags & 8) !== 0 : this._hdrs.connection !== undefined;
      if (!hasConn) {
        const disableKa = this._agent === false || (agentOpts && agentOpts.keepAlive === false);
        const connVal = disableKa ? 'close' : 'keep-alive';
        if (this._hdrs === null) {
          if (this._fastPairs === null) this._fastPairs = ['Connection', connVal];
          else this._fastPairs.push('Connection', connVal);
          this._fastFlags |= disableKa ? 24 : 8;
        } else {
          this._hdrOrder.push('connection');
          this._hdrs.connection = ['Connection', connVal];
        }
      }
      this._bodyChunks = null;
      this._sent = false;
      this.socket = null;
      // Embedded client-exchange fields (avoids allocating a separate HttpClientExchange object).
      this._exPayload = null;
      this._exConnectHost = null;
      this._exPoolKey = null;
      this._exReused = false;
      this._exBuf = EMPTY_BUF;
      this._exBufOff = 0;
      this._exRes = null;
      this._exChunked = false;
      this._exRemaining = null;
      this._exResKeepAlive = false;
      this._exSettled = false;
      if (typeof cb === 'function') this.once('response', cb);
    }
    _ensureHdrs() {
      if (this._hdrs !== null) return;
      const hdrs = Object.create(null);
      const order = [];
      const fp = this._fastPairs;
      if (fp !== null) {
        for (let i = 0; i < fp.length; i += 2) {
          const origName = String(fp[i]);
          const lk = origName.toLowerCase();
          if (hdrs[lk] === undefined) order.push(lk);
          hdrs[lk] = [origName, fp[i + 1]];
        }
        this._fastPairs = null;
        this._fastFlags = 0;
      }
      this._hdrs = hdrs;
      this._hdrOrder = order;
    }
    setHeader(name, value) {
      this._ensureHdrs();
      validateHeaderToken(name, value);
      const origName = String(name);
      const lk = origName.toLowerCase();
      if (this._hdrs[lk] === undefined) this._hdrOrder.push(lk);
      this._hdrs[lk] = [origName, value];
    }
    getHeader(name) {
      if (this._hdrs === null) {
        if (this._fastPairs === null) return undefined;
        this._ensureHdrs();
      }
      const e = this._hdrs[String(name).toLowerCase()];
      return e ? e[1] : undefined;
    }
    removeHeader(name) {
      if (this._hdrs === null) {
        if (this._fastPairs === null) return;
        this._ensureHdrs();
      }
      const lk = String(name).toLowerCase();
      if (this._hdrs[lk] !== undefined) {
        delete this._hdrs[lk];
        const idx = this._hdrOrder.indexOf(lk);
        if (idx !== -1) this._hdrOrder.splice(idx, 1);
      }
    }
    _write(chunk, encoding, cb) {
      const buf = Buffer.isBuffer(chunk) ? Buffer.from(chunk) : Buffer.from(chunk, encoding || 'utf8');
      if (this._bodyChunks === null) this._bodyChunks = [buf];
      else this._bodyChunks.push(buf);
      cb();
    }
    _makeHangUpErr() {
      const e = new Error('socket hang up');
      e.code = 'ECONNRESET';
      return e;
    }
    _finishRes() {
      const res = this._exRes;
      if (res && !res.complete) {
        res.complete = true;
        res.push(null);
      }
    }
    _completeSocket(reusable) {
      if (this._exSettled) return;
      this._exSettled = true;
      const sock = this.socket;
      sock._httpActive = null;
      if (reusable && this._exPoolKey && this._exResKeepAlive && this._exBufOff >= this._exBuf.length) {
        releasePooledHttpSocket(this._exPoolKey, sock);
      } else {
        sock.destroy();
      }
    }
    _sendAttempt(allowPooled) {
      this._exReused = false;
      this._exBuf = EMPTY_BUF;
      this._exBufOff = 0;
      this._exRes = null;
      this._exChunked = false;
      this._exRemaining = null;
      this._exResKeepAlive = false;
      this._exSettled = false;
      let sock = (allowPooled && this._exPoolKey) ? acquirePooledHttpSocket(this._exPoolKey) : null;
      if (sock) {
        this._exReused = true;
      } else {
        sock = this._isHttps
          ? tlsModule.connect({
              host: this._exConnectHost,
              port: this.port,
              servername: this._servername || this._exConnectHost,
              rejectUnauthorized: this._rejectUnauthorized,
              ca: this._ca,
              family: this._family,
              autoSelectFamily: this._autoSelectFamily,
              lookup: this._lookup,
            })
          : netModule.connect({
              host: this._exConnectHost,
              port: this.port,
              family: this._family,
              autoSelectFamily: this._autoSelectFamily,
              lookup: this._lookup,
            });
        if (this._isHttps) {
          if (sock._raw) sock._raw.once('connect', () => sock.setNoDelay(true));
        } else {
          sock.once('connect', () => sock.setNoDelay(true));
        }
      }
      this.socket = sock;
      this._emit1('socket', sock);
      ensureHttpClientDispatcher(sock);
      sock._httpActive = this;
      sock.write(this._exPayload);
    }
    onData(chunk) {
      if (this._exBufOff >= this._exBuf.length) {
        this._exBuf = chunk;
        this._exBufOff = 0;
      } else {
        const rem = this._exBufOff === 0 ? this._exBuf : this._exBuf.subarray(this._exBufOff);
        this._exBuf = b.bufConcat([rem, chunk]);
        this._exBufOff = 0;
      }
      try {
        while (!this._exRes) {
          const parsed = b.httpParseHead(this._exBuf, this._exBufOff, true);
          if (!parsed) return;
          this._exBufOff = parsed.headEnd;
          const code = parsed.statusCode;
          if (code === 101) {
            const res = new IncomingMessage(this.socket, parsed, true);
            res.upgrade = true;
            const head = this._exBufOff < this._exBuf.length
              ? Buffer.from(this._exBuf.subarray(this._exBufOff))
              : Buffer.alloc(0);
            this._exBuf = EMPTY_BUF;
            this._exBufOff = 0;
            this._exRes = res;
            this._exSettled = true;
            const sock = this.socket;
            detachHttpClientDispatcher(sock);
            if (this.listenerCount('upgrade') > 0) {
              this.emit('upgrade', res, sock, head);
            } else {
              sock.destroy();
            }
            return;
          }
          if (code >= 100 && code < 200) {
            continue;
          }
          const res = new IncomingMessage(this.socket, parsed, true);
          this._exRes = res;
          this._exResKeepAlive = parsed.keepAlive;
          this._exChunked = parsed.chunked;
          if (!this._exChunked && parsed.contentLength >= 0) {
            this._exRemaining = parsed.contentLength;
          }
          this._emit1('response', res);
          if (this.method === 'HEAD' || code === 204 || code === 304) {
            this._completeSocket(true);
            this._finishRes();
            return;
          }
        }
        const res = this._exRes;
        if (res && !res.complete) {
          if (this._exChunked) {
            const r = b.httpParseChunked(this._exBuf, this._exBufOff);
            if (r.consumed > 0) this._exBufOff += r.consumed;
            if (r.data !== null) res.push(r.data);
            if (r.done) { this._completeSocket(true); this._finishRes(); return; }
          } else if (this._exRemaining !== null) {
            const avail = this._exBuf.length - this._exBufOff;
            const take = this._exRemaining < avail ? this._exRemaining : avail;
            if (take > 0) {
              if (this._exBufOff === 0 && take === this._exBuf.length) {
                const whole = this._exBuf;
                this._exBuf = EMPTY_BUF;
                this._exBufOff = 0;
                res.push(whole);
              } else {
                const slice = this._exBuf.subarray(this._exBufOff, this._exBufOff + take);
                res.push(this._exBuf.length <= 16384 ? slice : Buffer.from(slice));
                this._exBufOff += take;
              }
              this._exRemaining -= take;
            }
            if (this._exRemaining <= 0) { this._completeSocket(true); this._finishRes(); return; }
          } else if (this._exBufOff < this._exBuf.length) {
            const out = this._exBufOff === 0 ? this._exBuf : this._exBuf.subarray(this._exBufOff);
            this._exBuf = EMPTY_BUF;
            this._exBufOff = 0;
            res.push(out);
          }
        }
        if (this._exBufOff >= this._exBuf.length) {
          this._exBuf = EMPTY_BUF;
          this._exBufOff = 0;
        }
      } catch (err) {
        this._completeSocket(false);
        this._emit1('error', err);
      }
    }
    onEnd() {
      if (this._exSettled) return;
      const res = this._exRes;
      if (!res) {
        const wasReused = this._exReused;
        this._completeSocket(false);
        if (wasReused) {
          this._sendAttempt(false);
          return;
        }
        this.emit('error', this._makeHangUpErr());
        return;
      }
      if ((this._exRemaining !== null && this._exRemaining > 0) || (this._exChunked && !res.complete)) {
        this._completeSocket(false);
        const err = this._makeHangUpErr();
        res.emit('error', err);
        this.emit('error', err);
        return;
      }
      this._finishRes();
      this._completeSocket(false);
    }
    onError(err) {
      if (this._exSettled) return;
      if (!this._exRes && this._exReused) {
        this._completeSocket(false);
        this._sendAttempt(false);
        return;
      }
      this._completeSocket(false);
      this.emit('error', err);
    }
    _sendNow() {
      if (this._sent) return null;
      this._sent = true;
      let body = null;
      const chunks = this._bodyChunks;
      if (chunks !== null) {
        if (chunks.length === 1) body = chunks[0];
        else if (chunks.length > 1) body = b.bufConcat(chunks);
      }
      let pairs;
      let connClose;
      if (this._hdrs === null) {
        pairs = this._fastPairs !== null ? this._fastPairs : [];
        if (body && body.length > 0 && (this._fastFlags & 1) === 0) {
          pairs.push('Content-Length', String(body.length));
          this._fastFlags |= 1;
        }
        connClose = (this._fastFlags & 16) !== 0;
      } else {
        if (body && body.length > 0 && this._hdrs['content-length'] === undefined) {
          this._hdrOrder.push('content-length');
          this._hdrs['content-length'] = ['Content-Length', String(body.length)];
        }
        pairs = [];
        for (let i = 0; i < this._hdrOrder.length; i++) {
          const e = this._hdrs[this._hdrOrder[i]];
          if (e !== undefined) pairs.push(e[0], e[1]);
        }
        connClose = hasConnToken(this.getHeader('connection'), 'close');
      }
      let payload;
      try {
        payload = b.httpFormatHead(true, this.method, this.path, pairs, body && body.length > 0 ? body : null);
      } catch (err) {
        return err;
      }

      const connectHost = this.host.startsWith('[') && this.host.endsWith(']')
        ? this.host.slice(1, -1)
        : this.host;
      const agentOpts = (this._agent && typeof this._agent === 'object' && this._agent.options) || null;
      const agentId = (this._agent && typeof this._agent === 'object' && this._agent._id) ? this._agent._id : 0;
      let hasUpgrade = false;
      if (this._hdrs !== null) {
        hasUpgrade = this._hdrs.upgrade !== undefined;
      } else if (this._fastPairs !== null) {
        for (let i = 0; i < this._fastPairs.length; i += 2) {
          if (String(this._fastPairs[i]).toLowerCase() === 'upgrade') {
            hasUpgrade = true;
            break;
          }
        }
      }
      const canPool = !connClose
        && !hasUpgrade
        && this._agent !== false
        && !(agentOpts && agentOpts.keepAlive === false)
        && !this._lookup
        && !this._family;
      let poolKey = null;
      if (canPool) {
        if (this._isHttps) {
          const sni = this._servername || connectHost;
          poolKey = `a${agentId}|https|${connectHost}|${this.port}|${sni}|${this._rejectUnauthorized ? 1 : 0}|${getTlsCaPoolTag(this._ca)}`;
        } else {
          poolKey = `a${agentId}|http|${connectHost}|${this.port}`;
        }
      }

      this._exPayload = payload;
      this._exConnectHost = connectHost;
      this._exPoolKey = poolKey;
      this._sendAttempt(true);
      return null;
    }
    end(chunk, encoding, cb) {
      if (typeof chunk === 'function') { cb = chunk; chunk = undefined; encoding = undefined; }
      else if (typeof encoding === 'function') { cb = encoding; encoding = undefined; }
      if ((chunk === undefined || chunk === null) && !this._writing && (this._pending === null || this._pendingHead >= this._pending.length) && this._corked === 0) {
        this.writableEnded = true;
        const err = this._sendNow();
        if (err) {
          this._emit1('error', err);
          return this;
        }
        if (!this.writableFinished) {
          this.writableFinished = true;
          this.writable = false;
          if (typeof cb === 'function') this.once('finish', cb);
          this._emit0('finish');
          this._emit0('close');
        }
        return this;
      }
      return super.end(chunk, encoding, cb);
    }
    _final(cb) {
      const err = this._sendNow();
      if (err) cb(err);
      else cb();
    }
    abort() { if (this.socket) this.socket.destroy(); }
    destroy(err) { if (this.socket) this.socket.destroy(); return super.destroy(err); }
  }

  function makeClientRequest(urlOrOpts, optsOrCb, cbArg, defaultHttps) {
    if (typeof urlOrOpts === 'string' || urlOrOpts instanceof g.URL) {
      let opts = {};
      let cb = cbArg;
      const u = urlOrOpts instanceof g.URL ? urlOrOpts : new g.URL(urlOrOpts);
      if (typeof optsOrCb === 'function') { cb = optsOrCb; }
      else if (optsOrCb && typeof optsOrCb === 'object') { opts = Object.assign({}, optsOrCb); }
      opts.protocol = opts.protocol || u.protocol;
      opts.hostname = opts.hostname || u.hostname;
      opts.port = opts.port || (u.port ? Number(u.port) : (u.protocol === 'https:' ? 443 : 80));
      opts.path = opts.path || (u.pathname + u.search);
      const isHttps = opts.protocol ? opts.protocol === 'https:' : defaultHttps;
      return new ClientRequest(opts, isHttps, cb);
    }
    const opts = urlOrOpts || {};
    const cb = typeof optsOrCb === 'function' ? optsOrCb : cbArg;
    const isHttps = opts.protocol ? opts.protocol === 'https:' : defaultHttps;
    return new ClientRequest(opts, isHttps, cb);
  }

  function httpRequest(u, o, c) {
    return makeClientRequest(u, o, c, false);
  }
  function httpGet(u, o, c) {
    const req = makeClientRequest(u, o, c, false);
    req.end();
    return req;
  }
  function httpsRequest(u, o, c) {
    return makeClientRequest(u, o, c, true);
  }
  function httpsGet(u, o, c) {
    const req = makeClientRequest(u, o, c, true);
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

  const httpModule = {
    METHODS, STATUS_CODES, IncomingMessage, ServerResponse, ClientRequest,
    Server: HttpServer, Agent, globalAgent: globalHttpAgent,
    createServer: (opts, cb) => new HttpServer(opts, cb),
    request: httpRequest,
    get: httpGet,
  };
  const httpsModule = {
    Server: HttpsServer, Agent, globalAgent: globalHttpsAgent,
    createServer: (opts, cb) => new HttpsServer(opts, cb),
    request: httpsRequest,
    get: httpsGet,
  };
  internal.registerBuiltin('http2', () => {
    const constants = Object.create(null);
    for (const [code, reason] of Object.entries(STATUS_CODES)) {
      constants['HTTP_STATUS_' + reason.toUpperCase().replace(/ /g, '_')] = +code;
    }
    for (const method of METHODS) constants['HTTP2_METHOD_' + method] = method;
    for (const header of [
      ':authority', ':method', ':path', ':scheme', ':status', ':protocol',
      'accept', 'accept-encoding', 'accept-language', 'authorization',
      'cache-control', 'content-encoding', 'content-length', 'content-type',
      'cookie', 'date', 'etag', 'expect', 'host', 'location', 'origin',
      'range', 'referer', 'server', 'set-cookie', 'user-agent', 'vary',
    ]) {
      const key = header.replace(/^:/, '').replace(/-/g, '_').toUpperCase();
      constants['HTTP2_HEADER_' + key] = header;
    }
    return { constants };
  });
  internal.registerBuiltin('http', () => httpModule);
  internal.registerBuiltin('https', () => httpsModule);
});
