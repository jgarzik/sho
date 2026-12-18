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
    _sendHead(contentLength, initialBody) {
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
      if (initialBody && initialBody.length > 0) {
        const headBuf = Buffer.from(head, 'latin1');
        const combined = Buffer.allocUnsafe(headBuf.length + initialBody.length);
        combined.set(headBuf, 0);
        combined.set(initialBody, headBuf.length);
        this.socket.write(combined);
      } else {
        this.socket.write(head);
      }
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
        this._sendHead(buf.length, buf);
        chunk = undefined;
      }
      return super.end(chunk, encoding, cb);
    }
    _final(cb) {
      if (!this.headersSent) this._sendHead(0);
      if (this._chunked) this.socket.write('0\r\n\r\n');
      if (this.socket._httpActiveCount > 0) this.socket._httpActiveCount--;
      if (!this._keepAlive || (this.socket._closeAfterRes && this.socket._httpActiveCount === 0)) {
        this.socket.end();
      }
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

  function hasConnToken(hdr, token) {
    if (!hdr) return false;
    const parts = String(hdr).toLowerCase().split(',');
    for (let i = 0; i < parts.length; i++) {
      if (parts[i].trim() === token) return true;
    }
    return false;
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
    socket._httpActiveCount = 0;
    socket._closeAfterRes = false;
    if (server._conns) {
      server._conns.add(socket);
      socket.once('close', () => server._conns.delete(socket));
    }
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
          let parsedHead;
          try {
            const { firstLine, headers, rawHeaders } = parseHeaderBlock(headStr);
            const m = /^(\S+)\s+(\S+)\s+HTTP\/(\d+\.\d+)$/.exec(firstLine);
            if (!m) throw new Error('Malformed HTTP request line');
            const te = (headers['transfer-encoding'] || '').toLowerCase();
            const chunked = te.includes('chunked');
            if (chunked && headers['content-length'] !== undefined) {
              throw new Error('Conflicting Transfer-Encoding and Content-Length');
            }
            const cl = chunked ? 0 : parseStrictContentLength(headers['content-length']);
            parsedHead = { m, headers, rawHeaders, chunked, cl };
          } catch (_) {
            try { socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n'); } catch (_e) {}
            socket.destroy();
            return;
          }
          const { m, headers, rawHeaders, chunked, cl } = parsedHead;
          const req = new IncomingMessage(socket);
          req.method = m[1];
          req.url = m[2];
          req.httpVersion = m[3];
          req.headers = headers;
          req.rawHeaders = rawHeaders;
          const keepAlive = !socket._closeAfterRes && (
            req.httpVersion === '1.1'
              ? !hasConnToken(headers.connection, 'close')
              : hasConnToken(headers.connection, 'keep-alive')
          );
          socket._httpActiveCount++;
          const res = new ServerResponse(socket, keepAlive);

          isChunked = chunked;
          bodyRemaining = cl;
          curReq = req;
          // Emit `'request'` outside parser try/catch so handler exceptions
          // propagate to `process.emit('uncaughtException')` matching Node.js.
          server.emit('request', req, res);
          if (!isChunked && bodyRemaining === 0) {
            req.complete = true;
            req.push(null);
            curReq = null;
          }
        } else if (isChunked) {
          let r;
          try {
            r = decodeChunkedIncremental(buffer);
          } catch (_) {
            try { socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n'); } catch (_e) {}
            socket.destroy();
            return;
          }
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
  function acquirePooledHttpSocket(key) {
    const list = httpKeepAlivePool.get(key);
    if (!list) return null;
    while (list.length > 0) {
      const sock = list.pop();
      if (sock._poolCleanup) {
        sock._poolCleanup();
        sock._poolCleanup = null;
      }
      if (!sock.destroyed && !sock._closed && sock._fd) {
        if (list.length === 0) httpKeepAlivePool.delete(key);
        sock.ref();
        return sock;
      }
    }
    httpKeepAlivePool.delete(key);
    return null;
  }
  function releasePooledHttpSocket(key, sock) {
    if (sock.destroyed || sock._closed || !sock._fd) return;
    let list = httpKeepAlivePool.get(key);
    if (!list) {
      list = [];
      httpKeepAlivePool.set(key, list);
    }
    if (list.length >= 8) {
      sock.destroy();
      return;
    }
    const evict = () => {
      const idx = list.indexOf(sock);
      if (idx !== -1) list.splice(idx, 1);
      if (list.length === 0 && httpKeepAlivePool.get(key) === list) {
        httpKeepAlivePool.delete(key);
      }
      if (sock._poolCleanup) {
        sock._poolCleanup();
        sock._poolCleanup = null;
      }
    };
    const onUnexpectedData = () => {
      evict();
      sock.destroy();
    };
    sock.on('close', evict);
    sock.on('end', evict);
    sock.on('error', evict);
    sock.on('data', onUnexpectedData);
    sock._poolCleanup = () => {
      sock.off('close', evict);
      sock.off('end', evict);
      sock.off('error', evict);
      sock.off('data', onUnexpectedData);
    };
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
      this._headers = new Map();
      if (opts.headers) {
        for (const [k, v] of Object.entries(opts.headers)) this.setHeader(k, v);
      }
      if (!this._headers.has('host')) {
        const defaultPort = isHttps ? 443 : 80;
        const hostHdr = this.host.includes(':') && !this.host.startsWith('[')
          ? `[${this.host}]`
          : this.host;
        this.setHeader('Host', this.port === defaultPort ? hostHdr : `${hostHdr}:${this.port}`);
      }
      if (!this._headers.has('connection')) {
        this.setHeader('Connection', this._isHttps ? 'close' : 'keep-alive');
      }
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
        }
        this.socket = sock;
        this.emit('socket', sock);

        let buf = Buffer.alloc(0);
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
          sock.off('data', onData);
          sock.off('end', onEnd);
          sock.off('error', onError);
          if (reusable && poolKey && resKeepAlive && buf.length === 0) {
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
              resKeepAlive = res.httpVersion === '1.1'
                ? !hasConnToken(headers.connection, 'close')
                : hasConnToken(headers.connection, 'keep-alive');
              const te = (headers['transfer-encoding'] || '').toLowerCase();
              isChunked = te.includes('chunked');
              if (!isChunked && headers['content-length'] !== undefined) {
                remaining = parseStrictContentLength(headers['content-length']);
              }
              this.emit('response', res);
              if (this.method === 'HEAD' || res.statusCode === 204 || res.statusCode === 304) {
                finishRes();
                completeSocket(true);
                return;
              }
            }
            if (res && !res.complete) {
              if (isChunked) {
                const r = decodeChunkedIncremental(buf);
                for (const p of r.parts) res.push(Buffer.from(p));
                if (r.consumed > 0) buf = buf.subarray(r.consumed);
                if (r.done) { finishRes(); completeSocket(true); }
              } else if (remaining !== null) {
                const take = Math.min(remaining, buf.length);
                if (take > 0) {
                  res.push(Buffer.from(buf.subarray(0, take)));
                  buf = buf.subarray(take);
                  remaining -= take;
                }
                if (remaining <= 0) { finishRes(); completeSocket(true); }
              } else if (buf.length > 0) {
                res.push(buf);
                buf = Buffer.alloc(0);
              }
            }
          } catch (err) {
            completeSocket(false);
            this.emit('error', err);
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
        sock.on('data', onData);
        sock.on('end', onEnd);
        sock.on('error', onError);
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
