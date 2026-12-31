(function registerWebCoreGlobals(b, internal) {
  'use strict';
  const g = globalThis;
  const Buffer = g.Buffer;

  // -------------------------------------------------------------------------
  // DOMException
  // -------------------------------------------------------------------------
  const DOM_EXCEPTION_CODES = {
    IndexSizeError: 1,
    DOMStringSizeError: 2,
    HierarchyRequestError: 3,
    WrongDocumentError: 4,
    InvalidCharacterError: 5,
    NoDataAllowedError: 6,
    NoModificationAllowedError: 7,
    NotFoundError: 8,
    NotSupportedError: 9,
    InUseAttributeError: 10,
    InvalidStateError: 11,
    SyntaxError: 12,
    InvalidModificationError: 13,
    NamespaceError: 14,
    InvalidAccessError: 15,
    ValidationError: 16,
    TypeMismatchError: 17,
    SecurityError: 18,
    NetworkError: 19,
    AbortError: 20,
    URLMismatchError: 21,
    QuotaExceededError: 22,
    TimeoutError: 23,
    InvalidNodeTypeError: 24,
    DataCloneError: 25,
  };
  const DOM_EXCEPTION_CONSTANTS = {
    INDEX_SIZE_ERR: 1,
    DOMSTRING_SIZE_ERR: 2,
    HIERARCHY_REQUEST_ERR: 3,
    WRONG_DOCUMENT_ERR: 4,
    INVALID_CHARACTER_ERR: 5,
    NO_DATA_ALLOWED_ERR: 6,
    NO_MODIFICATION_ALLOWED_ERR: 7,
    NOT_FOUND_ERR: 8,
    NOT_SUPPORTED_ERR: 9,
    INUSE_ATTRIBUTE_ERR: 10,
    INVALID_STATE_ERR: 11,
    SYNTAX_ERR: 12,
    INVALID_MODIFICATION_ERR: 13,
    NAMESPACE_ERR: 14,
    INVALID_ACCESS_ERR: 15,
    VALIDATION_ERR: 16,
    TYPE_MISMATCH_ERR: 17,
    SECURITY_ERR: 18,
    NETWORK_ERR: 19,
    ABORT_ERR: 20,
    URL_MISMATCH_ERR: 21,
    QUOTA_EXCEEDED_ERR: 22,
    TIMEOUT_ERR: 23,
    INVALID_NODE_TYPE_ERR: 24,
    DATA_CLONE_ERR: 25,
  };

  class DOMException extends Error {
    constructor(message = '', name = 'Error') {
      const msg = message === undefined ? '' : String(message);
      const errName = name === undefined ? 'Error' : String(name);
      super(msg);
      this.name = errName;
      this.code = Object.prototype.hasOwnProperty.call(DOM_EXCEPTION_CODES, errName)
        ? DOM_EXCEPTION_CODES[errName]
        : 0;
    }
  }
  for (const [k, v] of Object.entries(DOM_EXCEPTION_CONSTANTS)) {
    DOMException[k] = v;
    DOMException.prototype[k] = v;
  }
  internal.installLazyGlobal('DOMException', DOMException);

  // -------------------------------------------------------------------------
  // atob / btoa / TextEncoder / TextDecoder
  // -------------------------------------------------------------------------
  function btoa(str) {
    const s = String(str);
    const bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c > 0xff) {
        throw new DOMException(
          'The string to be encoded contains characters outside of the Latin1 range.',
          'InvalidCharacterError'
        );
      }
      bytes[i] = c;
    }
    return b.decodeBytes(bytes, 0, bytes.length, 'base64');
  };
  function atob(str) {
    const cleaned = String(str).replace(/[\t\n\f\r ]+/g, '');
    if (cleaned.length % 4 === 1 || /[^A-Za-z0-9+/=]/.test(cleaned)) {
      throw new DOMException('Invalid base64 string', 'InvalidCharacterError');
    }
    const bytes = b.encodeString(cleaned, 'base64');
    return b.decodeBytes(bytes, 0, bytes.length, 'latin1');
  };

  class TextEncoder {
    get encoding() { return 'utf-8'; }
    encode(input = '') {
      return b.encodeString(String(input), 'utf8');
    }
    encodeInto(source, destination) {
      const src = String(source);
      let read = 0;
      let written = 0;
      for (let i = 0; i < src.length; ) {
        const cp = src.codePointAt(i);
        const charLen = cp > 0xffff ? 2 : 1;
        const needed = cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
        if (written + needed > destination.length) break;
        if (needed === 1) {
          destination[written++] = cp;
        } else if (needed === 2) {
          destination[written++] = 0xc0 | (cp >> 6);
          destination[written++] = 0x80 | (cp & 0x3f);
        } else if (needed === 3) {
          destination[written++] = 0xe0 | (cp >> 12);
          destination[written++] = 0x80 | ((cp >> 6) & 0x3f);
          destination[written++] = 0x80 | (cp & 0x3f);
        } else {
          destination[written++] = 0xf0 | (cp >> 18);
          destination[written++] = 0x80 | ((cp >> 12) & 0x3f);
          destination[written++] = 0x80 | ((cp >> 6) & 0x3f);
          destination[written++] = 0x80 | (cp & 0x3f);
        }
        i += charLen;
        read += charLen;
      }
      return { read, written };
    }
  }

  class TextDecoder {
    constructor(label = 'utf-8', options = {}) {
      const norm = String(label).trim().toLowerCase();
      if (norm === 'utf-8' || norm === 'utf8' || norm === 'unicode-1-1-utf-8') this.encoding = 'utf-8';
      else if (norm === 'latin1' || norm === 'iso-8859-1' || norm === 'windows-1252' || norm === 'ascii') this.encoding = 'windows-1252';
      else if (norm === 'utf-16le' || norm === 'utf-16' || norm === 'ucs-2') this.encoding = 'utf-16le';
      else if (norm === 'utf-16be') this.encoding = 'utf-16be';
      else throw new RangeError(`The encoding label provided ('${label}') is invalid.`);
      this.fatal = Boolean(options && options.fatal);
      this.ignoreBOM = Boolean(options && options.ignoreBOM);
      this._pending = new Uint8Array(0);
      this._bomSeen = false;
    }
    decode(input, options) {
      const stream = Boolean(options && options.stream);
      let raw;
      if (input === undefined || input === null) {
        raw = new Uint8Array(0);
      } else if (input instanceof ArrayBuffer) {
        raw = new Uint8Array(input);
      } else if (ArrayBuffer.isView(input)) {
        raw = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
      } else {
        raw = new Uint8Array(input);
      }
      let bytes;
      if (this._pending.length > 0) {
        bytes = new Uint8Array(this._pending.length + raw.length);
        bytes.set(this._pending, 0);
        bytes.set(raw, this._pending.length);
        this._pending = new Uint8Array(0);
      } else {
        bytes = raw;
      }
      if (!stream && bytes.length === 0) {
        this._bomSeen = false;
        return '';
      }

      let start = 0;
      let end = bytes.length;
      if (this.encoding === 'utf-8') {
        if (stream && end > 0) {
          // Hold back any incomplete trailing UTF-8 sequence (1..3 bytes).
          let tailStart = end;
          for (let back = 1; back <= 3 && back <= end; back++) {
            const c = bytes[end - back];
            if ((c & 0xc0) === 0x80) continue; // continuation byte
            let need = 1;
            if ((c & 0xe0) === 0xc0) need = 2;
            else if ((c & 0xf0) === 0xe0) need = 3;
            else if ((c & 0xf8) === 0xf0) need = 4;
            if (back < need) tailStart = end - back;
            break;
          }
          if (tailStart < end) {
            this._pending = bytes.slice(tailStart, end);
            end = tailStart;
          }
        }
        if (!this._bomSeen && end >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
          if (!this.ignoreBOM) start = 3;
          this._bomSeen = true;
        } else if (end > 0) {
          this._bomSeen = true;
        }
        if (this.fatal) {
          let i = start;
          while (i < end) {
            const c = bytes[i];
            if (c <= 0x7f) { i++; continue; }
            if (c >= 0xc2 && c <= 0xdf && i + 1 < end && (bytes[i + 1] & 0xc0) === 0x80) { i += 2; continue; }
            if (c >= 0xe0 && c <= 0xef && i + 2 < end && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80) {
              const cp = ((c & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f);
              if (cp >= 0x800 && !(cp >= 0xd800 && cp <= 0xdfff)) { i += 3; continue; }
            }
            if (c >= 0xf0 && c <= 0xf4 && i + 3 < end && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80 && (bytes[i + 3] & 0xc0) === 0x80) {
              const cp = ((c & 0x07) << 18) | ((bytes[i + 1] & 0x3f) << 12) | ((bytes[i + 2] & 0x3f) << 6) | (bytes[i + 3] & 0x3f);
              if (cp >= 0x10000 && cp <= 0x10ffff) { i += 4; continue; }
            }
            if (!stream) this._bomSeen = false;
            throw new TypeError('The encoded data was not valid for encoding utf-8');
          }
        }
        if (!stream) this._bomSeen = false;
        return end > start ? b.decodeBytes(bytes, start, end, 'utf8') : '';
      }
      if (this.encoding === 'windows-1252') {
        if (!stream) this._bomSeen = false;
        return end > 0 ? b.decodeBytes(bytes, 0, end, 'latin1') : '';
      }
      if (stream && (end & 1) === 1) {
        this._pending = bytes.slice(end - 1, end);
        end -= 1;
      }
      if (this.encoding === 'utf-16le') {
        if (!this._bomSeen && end >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
          if (!this.ignoreBOM) start = 2;
          this._bomSeen = true;
        } else if (end >= 2) {
          this._bomSeen = true;
        }
        if (!stream) this._bomSeen = false;
        return end > start ? b.decodeBytes(bytes, start, end, 'utf16le') : '';
      }
      // utf-16be
      if (!this._bomSeen && end >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
        if (!this.ignoreBOM) start = 2;
        this._bomSeen = true;
      } else if (end >= 2) {
        this._bomSeen = true;
      }
      if (!stream) this._bomSeen = false;
      let out = '';
      for (let i = start; i + 1 < end; i += 2) {
        out += String.fromCharCode((bytes[i] << 8) | bytes[i + 1]);
      }
      return out;
    }
  }
  internal.installLazyGlobal('btoa', btoa);
  internal.installLazyGlobal('atob', atob);
  internal.installLazyGlobal('TextEncoder', TextEncoder);
  internal.installLazyGlobal('TextDecoder', TextDecoder);

  // -------------------------------------------------------------------------
  // URL & URLSearchParams (WHATWG)
  // -------------------------------------------------------------------------
  function encodeQueryComponent(s) {
    return encodeURIComponent(String(s))
      .replace(/%20/g, '+')
      .replace(/[!'()~]/g, (c) => '%' + c.charCodeAt(0).toString(16).toUpperCase());
  }
  function decodeQueryComponent(s) {
    try { return decodeURIComponent(String(s).replace(/\+/g, ' ')); } catch (_) { return String(s); }
  }

  class URLSearchParams {
    constructor(init = '') {
      this._pairs = [];
      this._onChange = null;
      if (init instanceof URLSearchParams) {
        for (const [k, v] of init._pairs) this._pairs.push([k, v]);
      } else if (typeof init === 'string') {
        const q = init.startsWith('?') ? init.slice(1) : init;
        if (q.length > 0) {
          for (const part of q.split('&')) {
            if (!part) continue;
            const eq = part.indexOf('=');
            if (eq === -1) this._pairs.push([decodeQueryComponent(part), '']);
            else this._pairs.push([decodeQueryComponent(part.slice(0, eq)), decodeQueryComponent(part.slice(eq + 1))]);
          }
        }
      } else if (Array.isArray(init)) {
        for (const pair of init) {
          if (!Array.isArray(pair) || pair.length !== 2) throw new TypeError('Sequence item must be a [key, value] pair');
          this._pairs.push([String(pair[0]), String(pair[1])]);
        }
      } else if (init && typeof init === 'object') {
        for (const k of Object.keys(init)) this._pairs.push([k, String(init[k])]);
      }
    }
    _notify() { if (this._onChange) this._onChange(); }
    get size() { return this._pairs.length; }
    append(name, value) { this._pairs.push([String(name), String(value)]); this._notify(); }
    delete(name, value) {
      const k = String(name);
      const hasVal = value !== undefined;
      const v = hasVal ? String(value) : null;
      this._pairs = this._pairs.filter(([pk, pv]) => pk !== k || (hasVal && pv !== v));
      this._notify();
    }
    get(name) {
      const k = String(name);
      for (const [pk, pv] of this._pairs) if (pk === k) return pv;
      return null;
    }
    getAll(name) {
      const k = String(name);
      const out = [];
      for (const [pk, pv] of this._pairs) if (pk === k) out.push(pv);
      return out;
    }
    has(name, value) {
      const k = String(name);
      const hasVal = value !== undefined;
      const v = hasVal ? String(value) : null;
      return this._pairs.some(([pk, pv]) => pk === k && (!hasVal || pv === v));
    }
    set(name, value) {
      const k = String(name);
      const v = String(value);
      let found = false;
      const next = [];
      for (const pair of this._pairs) {
        if (pair[0] === k) {
          if (!found) { next.push([k, v]); found = true; }
        } else {
          next.push(pair);
        }
      }
      if (!found) next.push([k, v]);
      this._pairs = next;
      this._notify();
    }
    sort() {
      this._pairs.sort((a, b2) => (a[0] < b2[0] ? -1 : a[0] > b2[0] ? 1 : 0));
      this._notify();
    }
    toString() {
      return this._pairs.map(([k, v]) => `${encodeQueryComponent(k)}=${encodeQueryComponent(v)}`).join('&');
    }
    *entries() { for (const p of this._pairs) yield [p[0], p[1]]; }
    *keys() { for (const p of this._pairs) yield p[0]; }
    *values() { for (const p of this._pairs) yield p[1]; }
    [Symbol.iterator]() { return this.entries(); }
    forEach(cb, thisArg) { for (const [k, v] of this._pairs) cb.call(thisArg, v, k, this); }
  }

  const DEFAULT_PORTS = { 'http:': '80', 'https:': '443', 'ws:': '80', 'wss:': '443', 'ftp:': '21' };

  const URL_HEX = '0123456789ABCDEF';
  function percentEncodeBytes(str, isUnsafeByte) {
    // Fast scan: avoid allocation if already clean ASCII.
    let needs = false;
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      if (c > 0x7f || isUnsafeByte(c)) { needs = true; break; }
    }
    if (!needs) return str;
    const bytes = b.encodeString(str, 'utf8');
    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      const ch = bytes[i];
      if (ch <= 0x7f && !isUnsafeByte(ch)) {
        out += String.fromCharCode(ch);
      } else {
        out += '%' + URL_HEX[ch >> 4] + URL_HEX[ch & 0x0f];
      }
    }
    return out;
  }
  // WHATWG URL path percent-encode set (C0 controls, space, ", #, <, >, ?, `, {, }, >=0x7f).
  function isUnsafePathByte(c) {
    return c <= 0x20 || c >= 0x7f || c === 0x22 || c === 0x23 || c === 0x3c || c === 0x3e || c === 0x3f || c === 0x60 || c === 0x7b || c === 0x7d;
  }
  // WHATWG URL query percent-encode set (C0 controls, space, ", #, <, >, >=0x7f; plus ' for special schemes).
  function isUnsafeQueryByte(c) {
    return c <= 0x20 || c >= 0x7f || c === 0x22 || c === 0x23 || c === 0x3c || c === 0x3e;
  }
  function encodeUrlPath(path) {
    return percentEncodeBytes(path, isUnsafePathByte);
  }
  function encodeUrlQuery(search) {
    if (!search || search === '?') return search;
    return '?' + percentEncodeBytes(search.slice(1), isUnsafeQueryByte);
  }

  function normalizeUrlPath(path) {
    const out = [];
    const leadingSlash = path.startsWith('/');
    const trailingSlash = path.endsWith('/') && path.length > 1;
    const segs = path.split('/');
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (seg === '' || seg === '.') continue;
      if (seg === '..') { if (out.length > 0) out.pop(); }
      else out.push(encodeUrlPath(seg));
    }
    let res = (leadingSlash ? '/' : '') + out.join('/');
    if (trailingSlash && !res.endsWith('/')) res += '/';
    return res || (leadingSlash ? '/' : '');
  }

  function invalidUrl(input) {
    const err = new TypeError('Invalid URL');
    err.code = 'ERR_INVALID_URL';
    err.input = input;
    return err;
  }

  function parseUrlParts(raw, base) {
    const original = String(raw);
    const input = original.trim();
    const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$/s.exec(input);
    let protocol, rest;
    if (schemeMatch) {
      protocol = schemeMatch[1].toLowerCase() + ':';
      rest = schemeMatch[2];
    } else if (base !== undefined) {
      const baseUrl = base instanceof URL ? base : new URL(String(base));
      protocol = baseUrl.protocol;
      if (input.startsWith('//')) {
        rest = input;
      } else if (input.startsWith('/')) {
        rest = '//' + baseUrl.host + input;
      } else if (input.startsWith('?')) {
        rest = '//' + baseUrl.host + baseUrl.pathname + input;
      } else if (input.startsWith('#')) {
        rest = '//' + baseUrl.host + baseUrl.pathname + baseUrl.search + input;
      } else {
        const dir = baseUrl.pathname.slice(0, baseUrl.pathname.lastIndexOf('/') + 1) || '/';
        rest = '//' + baseUrl.host + dir + input;
      }
    } else {
      throw invalidUrl(original);
    }

    let hash = '';
    const hashIdx = rest.indexOf('#');
    if (hashIdx !== -1) {
      hash = rest.slice(hashIdx);
      rest = rest.slice(0, hashIdx);
    }
    let search = '';
    const qIdx = rest.indexOf('?');
    if (qIdx !== -1) {
      search = rest.slice(qIdx);
      rest = rest.slice(0, qIdx);
    }

    let username = '';
    let password = '';
    let hostname = '';
    let port = '';
    let pathname = '';
    const isSpecial = Object.prototype.hasOwnProperty.call(DEFAULT_PORTS, protocol) || protocol === 'file:';

    if (rest.startsWith('//')) {
      rest = rest.slice(2);
      const slashIdx = rest.indexOf('/');
      let authority = slashIdx === -1 ? rest : rest.slice(0, slashIdx);
      pathname = slashIdx === -1 ? (isSpecial ? '/' : '') : rest.slice(slashIdx);
      const atIdx = authority.lastIndexOf('@');
      if (atIdx !== -1) {
        const userinfo = authority.slice(0, atIdx);
        authority = authority.slice(atIdx + 1);
        const colon = userinfo.indexOf(':');
        if (colon === -1) username = userinfo;
        else { username = userinfo.slice(0, colon); password = userinfo.slice(colon + 1); }
      }
      if (authority.startsWith('[')) {
        const close = authority.indexOf(']');
        if (close === -1) throw invalidUrl(original);
        hostname = authority.slice(0, close + 1).toLowerCase();
        if (authority[close + 1] === ':') port = authority.slice(close + 2);
      } else {
        const colon = authority.lastIndexOf(':');
        if (colon !== -1) {
          hostname = authority.slice(0, colon).toLowerCase();
          port = authority.slice(colon + 1);
        } else {
          hostname = authority.toLowerCase();
        }
      }
      if (port && !/^\d+$/.test(port)) throw invalidUrl(original);
      if (port && DEFAULT_PORTS[protocol] === port) port = '';
      if (pathname) pathname = normalizeUrlPath(pathname);
    } else {
      pathname = encodeUrlPath(rest);
    }
    if (search) search = encodeUrlQuery(search);

    return { protocol, username, password, hostname, port, pathname, search, hash };
  }

  class URL {
    constructor(input, base) {
      const p = parseUrlParts(input, base);
      this.protocol = p.protocol;
      this.username = p.username;
      this.password = p.password;
      this.hostname = p.hostname;
      this.port = p.port;
      this.pathname = p.pathname;
      this._search = p.search === '?' ? '' : p.search;
      this.hash = p.hash === '#' ? '' : p.hash;
      this._searchParams = new URLSearchParams(this._search);
      this._searchParams._onChange = () => {
        const s = this._searchParams.toString();
        this._search = s ? '?' + s : '';
      };
    }
    get host() { return this.port ? `${this.hostname}:${this.port}` : this.hostname; }
    set host(v) {
      const s = String(v);
      const colon = s.lastIndexOf(':');
      if (colon !== -1 && !s.endsWith(']')) {
        this.hostname = s.slice(0, colon).toLowerCase();
        const p = s.slice(colon + 1);
        this.port = DEFAULT_PORTS[this.protocol] === p ? '' : p;
      } else {
        this.hostname = s.toLowerCase();
      }
    }
    get origin() {
      if (this.protocol === 'http:' || this.protocol === 'https:' || this.protocol === 'ws:' || this.protocol === 'wss:' || this.protocol === 'ftp:') {
        return `${this.protocol}//${this.host}`;
      }
      return 'null';
    }
    get search() { return this._search; }
    set search(v) {
      const s = String(v);
      this._search = s === '' || s === '?' ? '' : (s.startsWith('?') ? s : '?' + s);
      const next = new URLSearchParams(this._search);
      this._searchParams._pairs = next._pairs;
    }
    get searchParams() { return this._searchParams; }
    get href() {
      const auth = this.username ? (this.password ? `${this.username}:${this.password}@` : `${this.username}@`) : '';
      const hasAuth = this.hostname || this.protocol === 'file:';
      const authority = hasAuth ? `//${auth}${this.host}` : '';
      return `${this.protocol}${authority}${this.pathname}${this._search}${this.hash}`;
    }
    set href(v) {
      const p = parseUrlParts(v);
      this.protocol = p.protocol;
      this.username = p.username;
      this.password = p.password;
      this.hostname = p.hostname;
      this.port = p.port;
      this.pathname = p.pathname;
      this.search = p.search;
      this.hash = p.hash;
    }
    toString() { return this.href; }
    toJSON() { return this.href; }
    static canParse(url, base) {
      try { new URL(url, base); return true; } catch (_) { return false; }
    }
    static parse(url, base) {
      try { return new URL(url, base); } catch (_) { return null; }
    }
  }
  internal.installLazyGlobal('URL', URL);
  internal.installLazyGlobal('URLSearchParams', URLSearchParams);

  // -------------------------------------------------------------------------
  // Blob / File / FormData
  // -------------------------------------------------------------------------
  function normalizeMimeType(raw) {
    if (raw === undefined || raw === null) return '';
    const s = String(raw);
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c < 0x20 || c > 0x7e) return '';
    }
    return s.toLowerCase();
  }

  function flattenBlobParts(parts) {
    if (parts === undefined) return new Uint8Array(0);
    const chunks = [];
    let total = 0;
    for (const part of parts) {
      let bytes;
      if (part instanceof Blob) {
        bytes = part._bytes;
      } else if (part instanceof ArrayBuffer) {
        bytes = new Uint8Array(part);
      } else if (ArrayBuffer.isView(part)) {
        bytes = new Uint8Array(part.buffer, part.byteOffset, part.byteLength);
      } else {
        bytes = b.encodeString(String(part), 'utf8');
      }
      if (bytes.byteLength > 0) {
        chunks.push(bytes);
        total += bytes.byteLength;
      }
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }

  class Blob {
    constructor(sources = [], options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('Failed to construct Blob: options must be an object');
      }
      const endings = options && options.endings !== undefined ? String(options.endings) : 'transparent';
      if (endings !== 'transparent' && endings !== 'native') {
        throw new TypeError(`Invalid endings value: ${endings}`);
      }
      this._bytes = flattenBlobParts(sources);
      this._type = normalizeMimeType(options && options.type);
    }
    get size() { return this._bytes.byteLength; }
    get type() { return this._type; }
    async arrayBuffer() {
      return this._bytes.buffer.slice(this._bytes.byteOffset, this._bytes.byteOffset + this._bytes.byteLength);
    }
    async bytes() {
      return new Uint8Array(this._bytes);
    }
    async text() {
      return b.decodeBytes(this._bytes, 0, this._bytes.byteLength, 'utf8');
    }
    stream() {
      const data = new Uint8Array(this._bytes);
      return new g.ReadableStream({
        start(controller) {
          if (data.byteLength > 0) controller.enqueue(data);
          controller.close();
        },
      });
    }
    slice(start = 0, end = this.size, contentType = '') {
      const size = this.size;
      let s = Number(start);
      if (Number.isNaN(s)) s = 0;
      else if (s < 0) s = Math.max(size + s, 0);
      else s = Math.min(s, size);
      let e = end === undefined ? size : Number(end);
      if (Number.isNaN(e)) e = 0;
      else if (e < 0) e = Math.max(size + e, 0);
      else e = Math.min(e, size);
      const sub = e > s ? this._bytes.subarray(s, e) : new Uint8Array(0);
      return new Blob([sub], { type: contentType });
    }
    get [Symbol.toStringTag]() { return 'Blob'; }
  }

  class File extends Blob {
    constructor(fileBits, fileName, options = {}) {
      if (arguments.length < 2) {
        throw new TypeError('Failed to construct File: 2 arguments required');
      }
      super(fileBits, options);
      this._name = String(fileName);
      this._lastModified = options && options.lastModified !== undefined
        ? Math.trunc(Number(options.lastModified))
        : Date.now();
    }
    get name() { return this._name; }
    get lastModified() { return this._lastModified; }
    get [Symbol.toStringTag]() { return 'File'; }
  }

  function normalizeFormEntryValue(value, filename) {
    if (value instanceof File) {
      if (filename !== undefined) {
        return new File([value], String(filename), {
          type: value.type,
          lastModified: value.lastModified,
        });
      }
      return value;
    }
    if (value instanceof Blob) {
      return new File([value], filename !== undefined ? String(filename) : 'blob', {
        type: value.type,
      });
    }
    if (filename !== undefined) {
      throw new TypeError('FormData: filename can only be specified for Blob values');
    }
    return String(value);
  }

  class FormData {
    constructor() {
      this._entries = [];
    }
    append(name, value, filename) {
      this._entries.push([String(name), normalizeFormEntryValue(value, filename)]);
    }
    set(name, value, filename) {
      const k = String(name);
      const val = normalizeFormEntryValue(value, filename);
      let replaced = false;
      const next = [];
      for (const entry of this._entries) {
        if (entry[0] === k) {
          if (!replaced) {
            next.push([k, val]);
            replaced = true;
          }
        } else {
          next.push(entry);
        }
      }
      if (!replaced) next.push([k, val]);
      this._entries = next;
    }
    delete(name) {
      const k = String(name);
      this._entries = this._entries.filter((e) => e[0] !== k);
    }
    get(name) {
      const k = String(name);
      for (const e of this._entries) if (e[0] === k) return e[1];
      return null;
    }
    getAll(name) {
      const k = String(name);
      const out = [];
      for (const e of this._entries) if (e[0] === k) out.push(e[1]);
      return out;
    }
    has(name) {
      const k = String(name);
      return this._entries.some((e) => e[0] === k);
    }
    *entries() { for (const [k, v] of this._entries) yield [k, v]; }
    *keys() { for (const [k] of this._entries) yield k; }
    *values() { for (const [, v] of this._entries) yield v; }
    [Symbol.iterator]() { return this.entries(); }
    forEach(cb, thisArg) {
      for (const [k, v] of this._entries) cb.call(thisArg, v, k, this);
    }
    get [Symbol.toStringTag]() { return 'FormData'; }
  }
  internal.installLazyGlobal('Blob', Blob);
  internal.installLazyGlobal('File', File);
  internal.installLazyGlobal('FormData', FormData);

  // -------------------------------------------------------------------------
  // structuredClone
  // -------------------------------------------------------------------------
  function structuredClone(value) {
    const seen = new Map();
    function clone(v) {
      if (v === null || typeof v !== 'object') {
        if (typeof v === 'function' || typeof v === 'symbol') {
          throw new DOMException('Value could not be cloned', 'DataCloneError');
        }
        return v;
      }
      if (seen.has(v)) return seen.get(v);
      if (v instanceof Date) return new Date(v.getTime());
      if (v instanceof RegExp) return new RegExp(v.source, v.flags);
      if (v instanceof File) {
        return new File([v._bytes], v.name, { type: v.type, lastModified: v.lastModified });
      }
      if (v instanceof Blob) {
        return new Blob([v._bytes], { type: v.type });
      }
      if (v instanceof DOMException) {
        const e = new DOMException(v.message, v.name);
        if (v.stack) e.stack = v.stack;
        return e;
      }
      if (v instanceof ArrayBuffer) return v.slice(0);
      if (Buffer.isBuffer(v)) return Buffer.from(v);
      if (ArrayBuffer.isView(v)) {
        const bufCopy = v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength);
        return new v.constructor(bufCopy);
      }
      if (v instanceof Error) {
        const e = new v.constructor(v.message);
        if (v.stack) e.stack = v.stack;
        return e;
      }
      if (Array.isArray(v)) {
        const arr = new Array(v.length);
        seen.set(v, arr);
        for (let i = 0; i < v.length; i++) if (i in v) arr[i] = clone(v[i]);
        return arr;
      }
      if (v instanceof Map) {
        const m = new Map();
        seen.set(v, m);
        for (const [k, val] of v) m.set(clone(k), clone(val));
        return m;
      }
      if (v instanceof Set) {
        const s = new Set();
        seen.set(v, s);
        for (const val of v) s.add(clone(val));
        return s;
      }
      const obj = {};
      seen.set(v, obj);
      for (const k of Object.keys(v)) obj[k] = clone(v[k]);
      return obj;
    }
    return clone(value);
  };

  // -------------------------------------------------------------------------
  // Event / CustomEvent / MessageEvent / CloseEvent / EventTarget / Abort*
  // -------------------------------------------------------------------------
  class Event {
    constructor(type, init = {}) {
      this.type = String(type);
      this.bubbles = Boolean(init && init.bubbles);
      this.cancelable = Boolean(init && init.cancelable);
      this.composed = Boolean(init && init.composed);
      this.defaultPrevented = false;
      this.target = null;
      this.currentTarget = null;
      this.timeStamp = b.perfNow();
      this._stopImmediate = false;
    }
    preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
    stopPropagation() {}
    stopImmediatePropagation() { this._stopImmediate = true; }
  }
  class CustomEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.detail = init && 'detail' in init ? init.detail : null;
    }
  }
  class MessageEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.data = init && 'data' in init ? init.data : null;
      this.origin = init && init.origin !== undefined ? String(init.origin) : '';
      this.lastEventId = init && init.lastEventId !== undefined ? String(init.lastEventId) : '';
      this.source = init && 'source' in init ? init.source : null;
      this.ports = init && Array.isArray(init.ports) ? init.ports.slice() : [];
    }
  }
  class CloseEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.wasClean = Boolean(init && init.wasClean);
      this.code = init && init.code !== undefined ? Number(init.code) : 0;
      this.reason = init && init.reason !== undefined ? String(init.reason) : '';
    }
  }
  class EventTarget {
    constructor() { this._listeners = new Map(); }
    addEventListener(type, listener, options) {
      if (!listener) return;
      const once = Boolean(options && typeof options === 'object' && options.once);
      const signal = options && typeof options === 'object' ? options.signal : null;
      if (signal && signal.aborted) return;
      let list = this._listeners.get(type);
      if (!list) { list = []; this._listeners.set(type, list); }
      if (list.some((e) => e.listener === listener)) return;
      list.push({ listener, once });
      if (signal) {
        signal.addEventListener('abort', () => this.removeEventListener(type, listener), { once: true });
      }
    }
    removeEventListener(type, listener) {
      const list = this._listeners.get(type);
      if (!list) return;
      const idx = list.findIndex((e) => e.listener === listener);
      if (idx !== -1) list.splice(idx, 1);
    }
    dispatchEvent(event) {
      event.target = this;
      event.currentTarget = this;
      const list = this._listeners.get(event.type);
      if (!list || list.length === 0) return !event.defaultPrevented;
      const snapshot = list.slice();
      for (const entry of snapshot) {
        if (entry.once) this.removeEventListener(event.type, entry.listener);
        if (typeof entry.listener === 'function') entry.listener.call(this, event);
        else if (entry.listener && typeof entry.listener.handleEvent === 'function') entry.listener.handleEvent(event);
        if (event._stopImmediate) break;
      }
      return !event.defaultPrevented;
    }
  }

  class AbortSignal extends EventTarget {
    constructor() {
      super();
      this.aborted = false;
      this.reason = undefined;
      this.onabort = null;
    }
    _triggerAbort(reason) {
      if (this.aborted) return;
      this.aborted = true;
      if (reason !== undefined) {
        this.reason = reason;
      } else {
        this.reason = new DOMException('This operation was aborted', 'AbortError');
      }
      const ev = new Event('abort');
      if (typeof this.onabort === 'function') this.onabort.call(this, ev);
      this.dispatchEvent(ev);
    }
    throwIfAborted() {
      if (this.aborted) throw this.reason;
    }
    static abort(reason) {
      const s = new AbortSignal();
      s._triggerAbort(reason);
      return s;
    }
    static timeout(ms) {
      const s = new AbortSignal();
      const t = g.setTimeout(() => {
        s._triggerAbort(new DOMException('The operation was aborted due to timeout', 'TimeoutError'));
      }, ms);
      t.unref();
      return s;
    }
    static any(signals) {
      const out = new AbortSignal();
      for (const sig of signals) {
        if (sig.aborted) { out._triggerAbort(sig.reason); return out; }
        sig.addEventListener('abort', () => out._triggerAbort(sig.reason), { once: true });
      }
      return out;
    }
  }

  class AbortController {
    constructor() { this.signal = new AbortSignal(); }
    abort(reason) { this.signal._triggerAbort(reason); }
  }

  // -------------------------------------------------------------------------
  // MessagePort / MessageChannel (WHATWG EventTarget + Node EventEmitter compat)
  // -------------------------------------------------------------------------
  class MessagePort extends EventTarget {
    constructor() {
      super();
      this._peer = null;
      this._started = false;
      this._closed = false;
      this._queue = [];
      this._onmessage = null;
      this._onmessageerror = null;
      this._nodeListeners = new Map();
    }
    get onmessage() { return this._onmessage; }
    set onmessage(fn) {
      this._onmessage = typeof fn === 'function' ? fn : null;
      if (this._onmessage) this.start();
    }
    get onmessageerror() { return this._onmessageerror; }
    set onmessageerror(fn) {
      this._onmessageerror = typeof fn === 'function' ? fn : null;
    }
    _deliver(data) {
      if (this._closed) return;
      const ev = new MessageEvent('message', { data });
      if (typeof this._onmessage === 'function') this._onmessage.call(this, ev);
      this.dispatchEvent(ev);
      const nodeList = this._nodeListeners.get('message');
      if (nodeList && nodeList.length > 0) {
        for (const entry of nodeList.slice()) {
          if (entry.once) this.off('message', entry.fn);
          entry.fn.call(this, data);
        }
      }
    }
    _enqueue(data) {
      if (this._closed) return;
      if (!this._started) {
        this._queue.push(data);
        return;
      }
      g.process.nextTick(() => this._deliver(data));
    }
    start() {
      if (this._started || this._closed) return;
      this._started = true;
      const pending = this._queue;
      this._queue = [];
      for (const data of pending) {
        g.process.nextTick(() => this._deliver(data));
      }
    }
    postMessage(val) {
      if (this._closed || !this._peer || this._peer._closed) return;
      const cloned = structuredClone(val);
      this._peer._enqueue(cloned);
    }
    close() {
      if (this._closed) return;
      this._closed = true;
      this._queue.length = 0;
      const peer = this._peer;
      this._peer = null;
      if (peer && peer._peer === this) peer._peer = null;
      const ev = new Event('close');
      this.dispatchEvent(ev);
      const nodeList = this._nodeListeners.get('close');
      if (nodeList && nodeList.length > 0) {
        for (const entry of nodeList.slice()) {
          if (entry.once) this.off('close', entry.fn);
          entry.fn.call(this);
        }
      }
    }
    on(type, fn) {
      if (typeof fn !== 'function') return this;
      let list = this._nodeListeners.get(type);
      if (!list) { list = []; this._nodeListeners.set(type, list); }
      list.push({ fn, once: false });
      if (type === 'message') this.start();
      return this;
    }
    addListener(type, fn) { return this.on(type, fn); }
    once(type, fn) {
      if (typeof fn !== 'function') return this;
      let list = this._nodeListeners.get(type);
      if (!list) { list = []; this._nodeListeners.set(type, list); }
      list.push({ fn, once: true });
      if (type === 'message') this.start();
      return this;
    }
    off(type, fn) {
      const list = this._nodeListeners.get(type);
      if (!list) return this;
      const idx = list.findIndex((e) => e.fn === fn);
      if (idx !== -1) list.splice(idx, 1);
      return this;
    }
    removeListener(type, fn) { return this.off(type, fn); }
    removeAllListeners(type) {
      if (type === undefined) this._nodeListeners.clear();
      else this._nodeListeners.delete(type);
      return this;
    }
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

  internal.installLazyGlobal('structuredClone', structuredClone);
  internal.installLazyGlobal('Event', Event);
  internal.installLazyGlobal('CustomEvent', CustomEvent);
  internal.installLazyGlobal('MessageEvent', MessageEvent);
  internal.installLazyGlobal('CloseEvent', CloseEvent);
  internal.installLazyGlobal('EventTarget', EventTarget);
  internal.installLazyGlobal('AbortSignal', AbortSignal);
  internal.installLazyGlobal('AbortController', AbortController);
  internal.installLazyGlobal('MessagePort', MessagePort);
  internal.installLazyGlobal('MessageChannel', MessageChannel);

  // -------------------------------------------------------------------------
  // performance global
  // -------------------------------------------------------------------------
  const perfEntries = [];
  const performanceObj = {
    timeOrigin: b.timeOrigin(),
    now() { return b.perfNow(); },
    mark(name, options) {
      const entry = {
        name: String(name),
        entryType: 'mark',
        startTime: options && options.startTime !== undefined ? Number(options.startTime) : b.perfNow(),
        duration: 0,
        detail: options ? options.detail : null,
      };
      perfEntries.push(entry);
      return entry;
    },
    measure(name, startMark, endMark) {
      const findTime = (m, def) => {
        if (m === undefined) return def;
        if (typeof m === 'number') return m;
        for (let i = perfEntries.length - 1; i >= 0; i--) {
          if (perfEntries[i].name === m) return perfEntries[i].startTime;
        }
        return def;
      };
      const start = findTime(startMark, 0);
      const end = findTime(endMark, b.perfNow());
      const entry = { name: String(name), entryType: 'measure', startTime: start, duration: end - start };
      perfEntries.push(entry);
      return entry;
    },
    getEntries() { return perfEntries.slice(); },
    getEntriesByName(name, type) { return perfEntries.filter((e) => e.name === name && (!type || e.entryType === type)); },
    getEntriesByType(type) { return perfEntries.filter((e) => e.entryType === type); },
    clearMarks(name) {
      for (let i = perfEntries.length - 1; i >= 0; i--) {
        if (perfEntries[i].entryType === 'mark' && (!name || perfEntries[i].name === name)) perfEntries.splice(i, 1);
      }
    },
    clearMeasures(name) {
      for (let i = perfEntries.length - 1; i >= 0; i--) {
        if (perfEntries[i].entryType === 'measure' && (!name || perfEntries[i].name === name)) perfEntries.splice(i, 1);
      }
    },
    toJSON() { return { timeOrigin: this.timeOrigin }; },
  };
  internal.installLazyGlobal('performance', performanceObj);
});
