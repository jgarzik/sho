(function initBrowserPlatform(B) {
  "use strict";

  const G = globalThis;

  // Shared DOM/HTML/CSS enum constants matching sho-abi::dom & browser::bridge.
  const KIND_ELEMENT = 1;
  const KIND_TEXT = 3;
  const KIND_CDATA = 4;
  const KIND_PI = 7;
  const KIND_COMMENT = 8;
  const KIND_DOCUMENT = 9;
  const KIND_DOCTYPE = 10;
  const KIND_FRAGMENT = 11;
  const KIND_SHADOW = 12;

  const NS_NONE = 0;
  const NS_HTML = 1;
  const NS_SVG = 2;
  const NS_MATHML = 3;

  const GET_KIND = 0;
  const GET_NS = 1;
  const GET_PARENT = 2;
  const GET_FIRST_CHILD = 3;
  const GET_LAST_CHILD = 4;
  const GET_PREV_SIBLING = 5;
  const GET_NEXT_SIBLING = 6;
  const GET_OWNER_DOC = 7;
  const GET_SHADOW_ROOT = 8;
  const GET_TEMPLATE_CONTENT = 9;
  const GET_STATE = 10;
  const GET_HOST = 11;
  const GET_ATTR_COUNT = 14;
  const GET_SHADOW_CLOSED = 15;

  const READ_TEXT_CONTENT = -1;
  const READ_NAME = 0;
  const READ_DATA = 1;
  const READ_HTML = 3;
  const READ_TEST_TREE = 4;
  const READ_ATTR_BASE = 5;

  const HTML_FLAG_SCRIPTING = 1;
  const HTML_FLAG_NO_SNIFF = 4;
  const HTML_FEED_EOF = 1;
  const HTML_FEED_DOC_WRITE = 2;
  const HTML_STATUS_NEED_MORE = 0;
  const HTML_STATUS_DONE = 1;
  const HTML_STATUS_PAUSED = 2;

  const CSS_ORIGIN_DETACH = -1;
  const CSS_ORIGIN_UA = 0;
  const CSS_ORIGIN_AUTHOR = 2;

  const STATE_FOCUS = 1 << 1;
  const STATE_CHECKED = 1 << 2;
  const STATE_DISABLED = 1 << 5;

  const BOOT = B.bootConfig();

  // -------------------------------------------------------------------------
  // Core Web Utilities: DOMException, base64, TextEncoder/Decoder, URL
  // -------------------------------------------------------------------------

  class DOMException extends Error {
    constructor(message = "", name = "Error") {
      super(String(message));
      this.name = String(name);
    }
  }

  const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const B64_LUT = new Int16Array(128).fill(-1);
  for (let i = 0; i < B64_CHARS.length; i++) {
    B64_LUT[B64_CHARS.charCodeAt(i)] = i;
  }

  function btoa(input) {
    const s = String(input);
    let out = "";
    for (let i = 0; i < s.length; i += 3) {
      const a = s.charCodeAt(i);
      const b = i + 1 < s.length ? s.charCodeAt(i + 1) : 0;
      const c = i + 2 < s.length ? s.charCodeAt(i + 2) : 0;
      if (a > 255 || b > 255 || c > 255) {
        throw new DOMException("Character outside Latin1 range", "InvalidCharacterError");
      }
      const n = (a << 16) | (b << 8) | c;
      out += B64_CHARS[(n >> 18) & 63];
      out += B64_CHARS[(n >> 12) & 63];
      out += i + 1 < s.length ? B64_CHARS[(n >> 6) & 63] : "=";
      out += i + 2 < s.length ? B64_CHARS[n & 63] : "=";
    }
    return out;
  }

  function atob(input) {
    const s = String(input).replace(/[\t\n\f\r ]+/g, "");
    if (s.length % 4 === 1) {
      throw new DOMException("Invalid base64 string", "InvalidCharacterError");
    }
    let out = "";
    let buf = 0;
    let bits = 0;
    for (let i = 0; i < s.length; i++) {
      const ch = s.charCodeAt(i);
      if (ch === 61) break;
      const v = ch < 128 ? B64_LUT[ch] : -1;
      if (v < 0) throw new DOMException("Invalid base64 character", "InvalidCharacterError");
      buf = (buf << 6) | v;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out += String.fromCharCode((buf >> bits) & 255);
      }
    }
    return out;
  }

  class TextEncoder {
    get encoding() { return "utf-8"; }
    encode(input = "") { return B.utf8Encode(String(input)); }
  }

  class TextDecoder {
    constructor(label = "utf-8") { this._encoding = String(label).toLowerCase(); }
    get encoding() { return this._encoding; }
    decode(input) {
      if (input == null) return "";
      return B.utf8Decode(input);
    }
  }

  function structuredClone(val) {
    if (val === null || typeof val !== "object") return val;
    if (val instanceof Date) return new Date(val.getTime());
    if (val instanceof RegExp) return new RegExp(val.source, val.flags);
    if (val instanceof Uint8Array) return new Uint8Array(val);
    if (Array.isArray(val)) return val.map((x) => structuredClone(x));
    const out = {};
    for (const k of Object.keys(val)) out[k] = structuredClone(val[k]);
    return out;
  }

  function normalizePath(path) {
    const parts = path.split("/");
    const stack = [];
    for (let i = 0; i < parts.length; i++) {
      const seg = parts[i];
      if (seg === "." || (seg === "" && i === 0)) continue;
      if (seg === "..") {
        if (stack.length > 0) stack.pop();
      } else {
        stack.push(seg);
      }
    }
    return "/" + stack.join("/");
  }

  function lenientPercentDecode(input) {
    const s = String(input);
    if (!s.includes("%")) return s;
    const bytes = [];
    for (let i = 0; i < s.length; i++) {
      const ch = s.charCodeAt(i);
      if (ch === 37 && i + 2 < s.length) {
        const hi = parseInt(s[i + 1], 16);
        const lo = parseInt(s[i + 2], 16);
        if (!Number.isNaN(hi) && !Number.isNaN(lo)) {
          bytes.push((hi << 4) | lo);
          i += 2;
          continue;
        }
      }
      if (ch < 128) {
        bytes.push(ch);
      } else {
        const enc = B.utf8Encode(s[i]);
        for (let j = 0; j < enc.length; j++) bytes.push(enc[j]);
      }
    }
    return B.utf8Decode(new Uint8Array(bytes));
  }

  class URLSearchParams {
    constructor(init = "") {
      this._list = [];
      this._onChange = null;
      if (typeof init === "string") {
        const raw = init.startsWith("?") ? init.slice(1) : init;
        if (raw.length > 0) {
          for (const pair of raw.split("&")) {
            const eq = pair.indexOf("=");
            const k = eq >= 0 ? pair.slice(0, eq) : pair;
            const v = eq >= 0 ? pair.slice(eq + 1) : "";
            this._list.push([
              lenientPercentDecode(k.replace(/\+/g, " ")),
              lenientPercentDecode(v.replace(/\+/g, " ")),
            ]);
          }
        }
      } else if (init instanceof URLSearchParams) {
        for (const [k, v] of init._list) this._list.push([k, v]);
      } else if (Array.isArray(init)) {
        for (const pair of init) this._list.push([String(pair[0]), String(pair[1])]);
      } else if (init && typeof init === "object") {
        for (const k of Object.keys(init)) this._list.push([k, String(init[k])]);
      }
    }
    _notify() { if (this._onChange) this._onChange(); }
    append(name, value) { this._list.push([String(name), String(value)]); this._notify(); }
    delete(name) {
      const k = String(name);
      this._list = this._list.filter((p) => p[0] !== k);
      this._notify();
    }
    get(name) {
      const k = String(name);
      for (const p of this._list) if (p[0] === k) return p[1];
      return null;
    }
    getAll(name) {
      const k = String(name);
      return this._list.filter((p) => p[0] === k).map((p) => p[1]);
    }
    has(name) { return this.get(name) !== null; }
    set(name, value) {
      const k = String(name);
      const v = String(value);
      let replaced = false;
      const next = [];
      for (const p of this._list) {
        if (p[0] === k) {
          if (!replaced) { next.push([k, v]); replaced = true; }
        } else {
          next.push(p);
        }
      }
      if (!replaced) next.push([k, v]);
      this._list = next;
      this._notify();
    }
    sort() { this._list.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)); this._notify(); }
    get size() { return this._list.length; }
    forEach(cb, thisArg) { for (const [k, v] of this._list) cb.call(thisArg, v, k, this); }
    entries() { return this._list[Symbol.iterator](); }
    keys() { return this._list.map((p) => p[0])[Symbol.iterator](); }
    values() { return this._list.map((p) => p[1])[Symbol.iterator](); }
    [Symbol.iterator]() { return this.entries(); }
    toString() {
      return this._list
        .map(([k, v]) => encodeURIComponent(k).replace(/%20/g, "+") + "=" + encodeURIComponent(v).replace(/%20/g, "+"))
        .join("&");
    }
  }

  function parseUrlParts(rawInput, baseInput) {
    const raw = String(rawInput).trim();
    const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$/s.exec(raw);
    let protocol, rest;
    if (schemeMatch) {
      protocol = schemeMatch[1].toLowerCase() + ":";
      rest = schemeMatch[2];
    } else if (baseInput != null) {
      const base = baseInput instanceof URL ? baseInput : new URL(String(baseInput));
      if (raw.startsWith("//")) {
        return parseUrlParts(base.protocol + raw, null);
      }
      if (raw === "") {
        return parseUrlParts(base.href, null);
      }
      if (raw.startsWith("#")) {
        const noHash = base.href.split("#")[0];
        return parseUrlParts(noHash + raw, null);
      }
      if (raw.startsWith("?")) {
        const noQuery = base.href.split("#")[0].split("?")[0];
        return parseUrlParts(noQuery + raw, null);
      }
      if (raw.startsWith("/")) {
        const prefix = base.protocol + "//" + base.host;
        return parseUrlParts(prefix + raw, null);
      }
      const basePath = base.pathname || "/";
      const dir = basePath.slice(0, basePath.lastIndexOf("/") + 1);
      return parseUrlParts(base.protocol + "//" + base.host + dir + raw, null);
    } else {
      throw new TypeError("Invalid URL: " + raw);
    }

    let hash = "";
    const hashIdx = rest.indexOf("#");
    if (hashIdx >= 0) {
      hash = rest.slice(hashIdx);
      rest = rest.slice(0, hashIdx);
    }
    let search = "";
    const qIdx = rest.indexOf("?");
    if (qIdx >= 0) {
      search = rest.slice(qIdx);
      rest = rest.slice(0, qIdx);
    }

    let username = "";
    let password = "";
    let hostname = "";
    let port = "";
    let pathname = rest;

    if (rest.startsWith("//")) {
      const afterSlashes = rest.slice(2);
      const slashIdx = afterSlashes.indexOf("/");
      const authority = slashIdx >= 0 ? afterSlashes.slice(0, slashIdx) : afterSlashes;
      pathname = slashIdx >= 0 ? normalizePath(afterSlashes.slice(slashIdx)) : "/";
      let hostPort = authority;
      const atIdx = authority.lastIndexOf("@");
      if (atIdx >= 0) {
        const userinfo = authority.slice(0, atIdx);
        hostPort = authority.slice(atIdx + 1);
        const colon = userinfo.indexOf(":");
        if (colon >= 0) {
          username = userinfo.slice(0, colon);
          password = userinfo.slice(colon + 1);
        } else {
          username = userinfo;
        }
      }
      if (hostPort.startsWith("[")) {
        const close = hostPort.indexOf("]");
        if (close < 0) throw new TypeError("Invalid IPv6 host in URL");
        hostname = hostPort.slice(0, close + 1).toLowerCase();
        if (hostPort[close + 1] === ":") port = hostPort.slice(close + 2);
      } else {
        const colon = hostPort.lastIndexOf(":");
        if (colon >= 0) {
          hostname = hostPort.slice(0, colon).toLowerCase();
          port = hostPort.slice(colon + 1);
        } else {
          hostname = hostPort.toLowerCase();
        }
      }
      if ((protocol === "http:" && port === "80") || (protocol === "https:" && port === "443")) {
        port = "";
      }
    }

    const host = port ? hostname + ":" + port : hostname;
    const origin =
      protocol === "http:" || protocol === "https:"
        ? protocol + "//" + host
        : "null";
    return { protocol, username, password, hostname, port, host, pathname, search, hash, origin };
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
      this._search = p.search;
      this.hash = p.hash;
      this.searchParams = new URLSearchParams(this._search);
      this.searchParams._onChange = () => {
        const s = this.searchParams.toString();
        this._search = s ? "?" + s : "";
      };
    }
    get host() { return this.port ? this.hostname + ":" + this.port : this.hostname; }
    set host(v) {
      const s = String(v);
      const colon = s.lastIndexOf(":");
      if (colon >= 0 && !s.endsWith("]")) {
        this.hostname = s.slice(0, colon).toLowerCase();
        this.port = s.slice(colon + 1);
      } else {
        this.hostname = s.toLowerCase();
        this.port = "";
      }
    }
    get origin() {
      return this.protocol === "http:" || this.protocol === "https:"
        ? this.protocol + "//" + this.host
        : "null";
    }
    get search() { return this._search; }
    set search(v) {
      const s = String(v);
      this._search = s && !s.startsWith("?") ? "?" + s : s;
      const next = new URLSearchParams(this._search);
      this.searchParams._list = next._list;
    }
    get href() {
      let auth = "";
      if (this.username || this.password) {
        auth = this.username + (this.password ? ":" + this.password : "") + "@";
      }
      const authority =
        this.protocol === "http:" || this.protocol === "https:" || this.protocol === "file:" || this.host
          ? "//" + auth + this.host
          : "";
      return this.protocol + authority + this.pathname + this._search + this.hash;
    }
    set href(v) {
      const p = parseUrlParts(v, null);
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
    static canParse(input, base) {
      try { new URL(input, base); return true; } catch (_) { return false; }
    }
  }

  // -------------------------------------------------------------------------
  // Events & EventTarget (real capture -> target -> bubble over dom_event)
  // -------------------------------------------------------------------------

  class Event {
    constructor(type, init = {}) {
      this.type = String(type);
      this.bubbles = Boolean(init && init.bubbles);
      this.cancelable = Boolean(init && init.cancelable);
      this.composed = Boolean(init && init.composed);
      this.defaultPrevented = false;
      this.isTrusted = false;
      this.timeStamp = B.perfNow();
      this.target = null;
      this.currentTarget = null;
      this.eventPhase = 0;
      this._stopPropagation = false;
      this._stopImmediate = false;
      this._path = [];
    }
    preventDefault() {
      if (this.cancelable) this.defaultPrevented = true;
    }
    stopPropagation() { this._stopPropagation = true; }
    stopImmediatePropagation() {
      this._stopPropagation = true;
      this._stopImmediate = true;
    }
    composedPath() { return this._path.slice(); }
  }
  Event.NONE = 0;
  Event.CAPTURING_PHASE = 1;
  Event.AT_TARGET = 2;
  Event.BUBBLING_PHASE = 3;

  class CustomEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.detail = init && "detail" in init ? init.detail : null;
    }
  }

  class ErrorEvent extends Event {
    constructor(type, init = {}) {
      super(type, init);
      this.message = init && init.message ? String(init.message) : "";
      this.filename = init && init.filename ? String(init.filename) : "";
      this.lineno = init && init.lineno ? Number(init.lineno) : 0;
      this.colno = init && init.colno ? Number(init.colno) : 0;
      this.error = init && "error" in init ? init.error : null;
    }
  }

  let reportingUncaught = false;
  function reportUncaughtError(err) {
    const msg = err && err.message ? err.message : String(err);
    try { consoleObj.error("Uncaught " + msg); } catch (_) {}
    if (reportingUncaught) return;
    reportingUncaught = true;
    try {
      G.dispatchEvent(new ErrorEvent("error", { message: msg, error: err }));
    } catch (_) {
    } finally {
      reportingUncaught = false;
    }
  }

  function invokeListeners(target, event, capturePhase) {
    const map = target && target._listeners;
    if (map) {
      const list = map.get(event.type);
      if (list && list.length > 0) {
        const snapshot = list.slice();
        for (let i = 0; i < snapshot.length; i++) {
          if (event._stopImmediate) break;
          const rec = snapshot[i];
          if (event.eventPhase !== Event.AT_TARGET && rec.capture !== capturePhase) {
            continue;
          }
          if (rec.once) {
            target.removeEventListener(event.type, rec.callback, rec.capture);
          }
          try {
            if (typeof rec.callback === "function") {
              rec.callback.call(target, event);
            } else if (rec.callback && typeof rec.callback.handleEvent === "function") {
              rec.callback.handleEvent(event);
            }
          } catch (err) {
            reportUncaughtError(err);
          }
        }
      }
    }
    // Invoke inline `on<type>` DOM event handler property during target/bubble.
    if (!capturePhase && !event._stopImmediate && target) {
      const prop = "on" + event.type;
      const fn = target[prop];
      if (typeof fn === "function") {
        try {
          const res = fn.call(target, event);
          if (res === false && event.cancelable) event.preventDefault();
        } catch (err) {
          reportUncaughtError(err);
        }
      }
    }
  }

  class EventTarget {
    constructor() {
      this._listeners = new Map();
    }
    addEventListener(type, callback, options) {
      if (!callback) return;
      const t = String(type);
      const capture = typeof options === "boolean" ? options : Boolean(options && options.capture);
      const once = Boolean(options && typeof options === "object" && options.once);
      const signal = options && typeof options === "object" ? options.signal : null;
      if (signal && signal.aborted) return;
      if (!this._listeners) this._listeners = new Map();
      let list = this._listeners.get(t);
      if (!list) { list = []; this._listeners.set(t, list); }
      for (let i = 0; i < list.length; i++) {
        if (list[i].callback === callback && list[i].capture === capture) return;
      }
      list.push({ callback, capture, once });
      if (signal) {
        signal.addEventListener("abort", () => {
          this.removeEventListener(t, callback, capture);
        }, { once: true });
      }
    }
    removeEventListener(type, callback, options) {
      if (!callback || !this._listeners) return;
      const t = String(type);
      const capture = typeof options === "boolean" ? options : Boolean(options && options.capture);
      const list = this._listeners.get(t);
      if (!list) return;
      for (let i = 0; i < list.length; i++) {
        if (list[i].callback === callback && list[i].capture === capture) {
          list.splice(i, 1);
          return;
        }
      }
    }
    dispatchEvent(event) {
      if (!(event instanceof Event)) {
        throw new TypeError("dispatchEvent expects an Event");
      }
      // Build full propagation path: target -> ancestors -> document -> window.
      const entries = [];
      if (typeof this._id === "number" && this._id > 0) {
        const raw = B.domEventPath(this._id, Boolean(event.composed));
        for (let i = 0; i < raw.length; i += 2) {
          const curNode = wrapNode(raw[i]);
          const tgtNode = wrapNode(raw[i + 1]);
          if (curNode) entries.push({ current: curNode, target: tgtNode || this });
        }
        // Append window when event reaches the active document.
        if (entries.length > 0 && entries[entries.length - 1].current === currentDocument) {
          entries.push({ current: G, target: entries[entries.length - 1].target });
        }
      } else {
        entries.push({ current: this, target: this });
      }

      event._stopPropagation = false;
      event._stopImmediate = false;
      event._path = entries.map((e) => e.current);

      // 1. Capturing phase (root -> parent of target)
      for (let i = entries.length - 1; i >= 1; i--) {
        if (event._stopPropagation) break;
        event.eventPhase = Event.CAPTURING_PHASE;
        event.currentTarget = entries[i].current;
        event.target = entries[i].target;
        invokeListeners(entries[i].current, event, true);
      }

      // 2. Target phase
      if (!event._stopPropagation && entries.length > 0) {
        event.eventPhase = Event.AT_TARGET;
        event.currentTarget = entries[0].current;
        event.target = entries[0].target;
        invokeListeners(entries[0].current, event, false);
      }

      // 3. Bubbling phase (parent of target -> root)
      if (event.bubbles && !event._stopPropagation) {
        for (let i = 1; i < entries.length; i++) {
          if (event._stopPropagation) break;
          event.eventPhase = Event.BUBBLING_PHASE;
          event.currentTarget = entries[i].current;
          event.target = entries[i].target;
          invokeListeners(entries[i].current, event, false);
        }
      }

      event.eventPhase = Event.NONE;
      event.currentTarget = null;
      return !event.defaultPrevented;
    }
  }

  class AbortSignal extends EventTarget {
    constructor() {
      super();
      this.aborted = false;
      this.reason = undefined;
    }
    throwIfAborted() {
      if (this.aborted) throw this.reason;
    }
    static abort(reason) {
      const s = new AbortSignal();
      s.aborted = true;
      s.reason = reason !== undefined ? reason : new DOMException("The operation was aborted.", "AbortError");
      return s;
    }
  }

  class AbortController {
    constructor() { this.signal = new AbortSignal(); }
    abort(reason) {
      if (this.signal.aborted) return;
      this.signal.aborted = true;
      this.signal.reason = reason !== undefined ? reason : new DOMException("The operation was aborted.", "AbortError");
      this.signal.dispatchEvent(new Event("abort"));
    }
  }

  // Mix EventTarget methods onto globalThis (`window`).
  G._listeners = new Map();
  G.addEventListener = EventTarget.prototype.addEventListener;
  G.removeEventListener = EventTarget.prototype.removeEventListener;
  G.dispatchEvent = EventTarget.prototype.dispatchEvent;

  // -------------------------------------------------------------------------
  // CSS Cascade & Computed Style Manager
  // -------------------------------------------------------------------------

  let currentUrl = new URL(BOOT.url);
  let currentDocument = null;
  let activeParserDoc = 0;
  let pendingDocWrites = [];
  let activeMasterSheet = 0;
  let uaSheetHandle = B.cssUaSheet();
  let adoptedAuthorSheets = [];
  let stylesDirty = true;
  let lastStyleRevision = -1;
  let lastImgSyncRevision = -1;
  let layoutFontsBooted = false;
  let viewportScrollX = 0;
  let viewportScrollY = 0;
  const imgNaturalState = new Map();
  const cssImageAttempted = new Set();
  const decodedUrlCache = new Map();

  function ensureMasterSheet() {
    if (activeMasterSheet === 0) {
      activeMasterSheet = B.cssParse("");
      B.cssAdopt(activeMasterSheet, uaSheetHandle, CSS_ORIGIN_UA);
    }
    return activeMasterSheet;
  }

  function clearAuthorSheets() {
    const master = ensureMasterSheet();
    for (const h of adoptedAuthorSheets) {
      try { B.cssAdopt(master, h, CSS_ORIGIN_DETACH); } catch (_) {}
      try { B.cssFree(h); } catch (_) {}
    }
    adoptedAuthorSheets = [];
    stylesDirty = true;
    B.layoutInvalidate();
  }

  function mediaAppliesToScreen(mediaAttr) {
    const m = (mediaAttr || "").trim().toLowerCase();
    if (!m || m === "all" || m === "screen") return { apply: true, wrap: null };
    if (m === "print" || m === "speech" || m === "aural" || m === "braille") {
      return { apply: false, wrap: null };
    }
    // Evaluate comma-separated media queries: skip if all branches target non-screen types.
    const branches = m.split(",").map((b) => b.trim()).filter(Boolean);
    const hasScreenBranch = branches.some((b) => {
      if (b.startsWith("not print") || b.startsWith("not speech")) return true;
      if (b.startsWith("print") || b.startsWith("only print") || b.startsWith("speech")) return false;
      return true;
    });
    if (!hasScreenBranch) return { apply: false, wrap: null };
    return { apply: true, wrap: mediaAttr.trim() };
  }

  function collectStyleElements(rootId, out) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      const kind = B.domGet(cur, GET_KIND);
      if (kind === KIND_ELEMENT) {
        const tag = B.domRead(cur, READ_NAME);
        if (tag === "style") {
          if (B.domReadAttr(cur, "disabled") === null) {
            const media = B.domReadAttr(cur, "media") || "";
            const info = mediaAppliesToScreen(media);
            if (info.apply) out.push({ kind: "style", id: cur, mediaWrap: info.wrap });
          }
        } else if (tag === "link") {
          if (B.domReadAttr(cur, "disabled") === null) {
            const relTokens = (B.domReadAttr(cur, "rel") || "").toLowerCase().split(/\s+/).filter(Boolean);
            const href = B.domReadAttr(cur, "href");
            if (relTokens.includes("stylesheet") && !relTokens.includes("alternate") && href) {
              const media = B.domReadAttr(cur, "media") || "";
              const info = mediaAppliesToScreen(media);
              if (info.apply) out.push({ kind: "link", id: cur, href, mediaWrap: info.wrap });
            }
          }
        }
        collectStyleElements(cur, out);
      }
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
  }

  const fetchedStylesheetCache = new Map();

  function rewriteCssUrls(cssText, baseUrl) {
    if (!cssText || !baseUrl || (!cssText.includes("url(") && !cssText.includes("URL("))) {
      return cssText;
    }
    return cssText.replace(
      /url\(\s*(?:"([^"]*)"|'([^']*)'|([^)\s'"]+))\s*\)/gi,
      (full, dq, sq, bare) => {
        const raw = dq !== undefined ? dq : sq !== undefined ? sq : bare;
        if (!raw) return full;
        const trimmed = raw.trim();
        if (!trimmed || trimmed.startsWith("#") || /^[a-z][a-z0-9+.-]*:/i.test(trimmed)) {
          return full;
        }
        try {
          const abs = new URL(trimmed, baseUrl).href;
          return 'url("' + abs.replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '")';
        } catch (_) {
          return full;
        }
      }
    );
  }

  function syncDocumentStyles(docId) {
    const rev = B.domRevision();
    const master = ensureMasterSheet();
    if (!stylesDirty && rev === lastStyleRevision) {
      return master;
    }
    clearAuthorSheets();
    B.cssSetEnv(master, docId, BOOT.viewportW, BOOT.viewportW);
    B.cssViewport(master, BOOT.viewportW, BOOT.viewportH);

    const sources = [];
    collectStyleElements(docId, sources);
    for (const item of sources) {
      let cssText = "";
      if (item.kind === "style") {
        cssText = B.domRead(item.id, READ_TEXT_CONTENT);
      } else if (item.kind === "link") {
        const resolved = resolveUrlStr(item.href);
        if (fetchedStylesheetCache.has(resolved)) {
          cssText = fetchedStylesheetCache.get(resolved);
        } else if (BOOT.hasHost) {
          try {
            const resp = syncHostFetch({ method: "GET", url: resolved, headers: {} });
            if (resp && resp.status >= 200 && resp.status < 300) {
              cssText = rewriteCssUrls(resp.body || "", resp.url || resolved);
              fetchedStylesheetCache.set(resolved, cssText);
            }
          } catch (_) {}
        }
      }
      if (cssText && cssText.trim().length > 0) {
        const finalCss = item.mediaWrap ? "@media " + item.mediaWrap + " {\n" + cssText + "\n}" : cssText;
        try {
          const sh = B.cssParse(finalCss);
          B.cssAdopt(master, sh, CSS_ORIGIN_AUTHOR);
          adoptedAuthorSheets.push(sh);
        } catch (_) {}
      }
    }
    B.cssClearCache(master);
    B.layoutInvalidate();
    stylesDirty = false;
    lastStyleRevision = B.domRevision();
    return master;
  }

  // -------------------------------------------------------------------------
  // Visual Layout, Image Synchronization & CSSOM View Geometry
  // -------------------------------------------------------------------------

  const RECT_BOUNDING = 0;
  const RECT_CLIENT = 1;
  const RECT_PADDING = 2;
  const RECT_CONTENT = 3;

  function ensureLayoutFonts() {
    if (!layoutFontsBooted) {
      B.hostBootFonts();
      B.layoutViewport(BOOT.viewportW, BOOT.viewportH);
      layoutFontsBooted = true;
    }
  }

  function resolveAndLoadImage(rawUrl) {
    const resolved = resolveUrlStr(rawUrl);
    if (decodedUrlCache.has(resolved)) {
      return decodedUrlCache.get(resolved);
    }
    if (!BOOT.hasHost) {
      decodedUrlCache.set(resolved, null);
      return null;
    }
    const info = B.hostLoadImage(resolved);
    const val = info && info.length === 3
      ? { imageId: info[0], width: info[1], height: info[2] }
      : null;
    decodedUrlCache.set(resolved, val);
    return val;
  }

  function syncSingleImgElement(id) {
    const src = B.domReadAttr(id, "src");
    const prev = imgNaturalState.get(id);
    if (!src) {
      if (prev && prev.src !== "") {
        B.layoutNatural(id, 0, -1, -1);
      }
      const empty = { src: "", imageId: 0, width: 0, height: 0, complete: true };
      imgNaturalState.set(id, empty);
      return empty;
    }
    if (prev && prev.src === src) {
      return prev;
    }
    const info = resolveAndLoadImage(src);
    if (info) {
      B.layoutNatural(id, info.imageId, info.width, info.height);
      const st = {
        src,
        imageId: info.imageId,
        width: info.width,
        height: info.height,
        complete: true,
      };
      imgNaturalState.set(id, st);
      return st;
    }
    B.layoutNatural(id, 0, -1, -1);
    const failed = { src, imageId: 0, width: 0, height: 0, complete: true };
    imgNaturalState.set(id, failed);
    return failed;
  }

  function syncImgElements(rootId) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        if (B.domRead(cur, READ_NAME) === "img") {
          syncSingleImgElement(cur);
        }
        syncImgElements(cur);
      }
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
  }

  function ensureLayout(docId) {
    const targetDoc = docId || (currentDocument ? currentDocument._id : 0);
    if (!targetDoc) return 0;
    ensureLayoutFonts();
    const master = syncDocumentStyles(targetDoc);
    const rev = B.domRevision();
    if (lastImgSyncRevision !== rev) {
      syncImgElements(targetDoc);
      lastImgSyncRevision = rev;
    }
    B.layoutUpdate(master, targetDoc);
    const missing = B.layoutMissingImages();
    let loadedAny = false;
    for (let i = 0; i < missing.length; i++) {
      const rawUrl = missing[i];
      if (cssImageAttempted.has(rawUrl)) continue;
      cssImageAttempted.add(rawUrl);
      const info = resolveAndLoadImage(rawUrl);
      if (info) {
        B.layoutImage(rawUrl, info.imageId, info.width, info.height);
        loadedAny = true;
      }
    }
    if (loadedAny) {
      B.layoutInvalidate();
      B.layoutUpdate(master, targetDoc);
    }
    const pageSize = B.layoutPageSize();
    const maxSX = Math.max(0, pageSize[0] - BOOT.viewportW);
    const maxSY = Math.max(0, pageSize[1] - BOOT.viewportH);
    if (viewportScrollX > maxSX) viewportScrollX = maxSX;
    if (viewportScrollY > maxSY) viewportScrollY = maxSY;
    return master;
  }

  function setViewportScroll(nx, ny) {
    if (!currentDocument) return;
    ensureLayout(currentDocument._id);
    const pageSize = B.layoutPageSize();
    const maxSX = Math.max(0, pageSize[0] - BOOT.viewportW);
    const maxSY = Math.max(0, pageSize[1] - BOOT.viewportH);
    const cx = Math.max(0, Math.min(Number.isFinite(nx) ? nx : 0, maxSX));
    const cy = Math.max(0, Math.min(Number.isFinite(ny) ? ny : 0, maxSY));
    B.layoutScroll(0, cx, cy);
    viewportScrollX = cx;
    viewportScrollY = cy;
  }

  class DOMRectReadOnly {
    constructor(x = 0, y = 0, width = 0, height = 0) {
      this._x = Number(x);
      this._y = Number(y);
      this._width = Number(width);
      this._height = Number(height);
    }
    get x() { return this._x; }
    get y() { return this._y; }
    get width() { return this._width; }
    get height() { return this._height; }
    get top() { return this._height < 0 ? this._y + this._height : this._y; }
    get bottom() { return this._height < 0 ? this._y : this._y + this._height; }
    get left() { return this._width < 0 ? this._x + this._width : this._x; }
    get right() { return this._width < 0 ? this._x : this._x + this._width; }
    toJSON() {
      return {
        x: this.x,
        y: this.y,
        width: this.width,
        height: this.height,
        top: this.top,
        right: this.right,
        bottom: this.bottom,
        left: this.left,
      };
    }
    static fromRect(other = {}) {
      return new DOMRectReadOnly(
        other.x !== undefined ? other.x : 0,
        other.y !== undefined ? other.y : 0,
        other.width !== undefined ? other.width : 0,
        other.height !== undefined ? other.height : 0
      );
    }
  }

  class DOMRect extends DOMRectReadOnly {
    get x() { return this._x; }
    set x(v) { this._x = Number(v); }
    get y() { return this._y; }
    set y(v) { this._y = Number(v); }
    get width() { return this._width; }
    set width(v) { this._width = Number(v); }
    get height() { return this._height; }
    set height(v) { this._height = Number(v); }
    static fromRect(other = {}) {
      return new DOMRect(
        other.x !== undefined ? other.x : 0,
        other.y !== undefined ? other.y : 0,
        other.width !== undefined ? other.width : 0,
        other.height !== undefined ? other.height : 0
      );
    }
  }

  function parseScrollArgs(xOrOpts, y, curX, curY, relative) {
    let tx = curX;
    let ty = curY;
    if (xOrOpts && typeof xOrOpts === "object") {
      if (xOrOpts.left !== undefined) {
        const dx = Number(xOrOpts.left);
        tx = relative ? curX + dx : dx;
      }
      if (xOrOpts.top !== undefined) {
        const dy = Number(xOrOpts.top);
        ty = relative ? curY + dy : dy;
      }
    } else {
      const dx = Number(xOrOpts || 0);
      const dy = Number(y || 0);
      tx = relative ? curX + dx : dx;
      ty = relative ? curY + dy : dy;
    }
    return [Number.isFinite(tx) ? tx : curX, Number.isFinite(ty) ? ty : curY];
  }

  function formatCssPx(n) {
    if (!Number.isFinite(n)) return "0px";
    const rounded = Math.round(n * 10000) / 10000;
    return (Object.is(rounded, -0) ? 0 : rounded) + "px";
  }

  function parsePxNumber(val) {
    if (!val || !val.endsWith("px")) return 0;
    const n = parseFloat(val.slice(0, -2));
    return Number.isFinite(n) ? n : 0;
  }

  const LAYOUT_RESOLVED_PROPS = new Set([
    "width",
    "height",
    "padding-top",
    "padding-right",
    "padding-bottom",
    "padding-left",
    "margin-top",
    "margin-right",
    "margin-bottom",
    "margin-left",
    "top",
    "right",
    "bottom",
    "left",
  ]);

  const REPLACED_TAGS = new Set(["img", "input", "button", "select", "textarea", "canvas", "video", "iframe"]);
  const BLOCK_CONTAINER_DISPLAYS = new Set([
    "block",
    "flow-root",
    "list-item",
    "inline-block",
    "table-cell",
    "table-caption",
  ]);

  function resolveUsedLayoutProperty(master, el, key, computedVal) {
    if (!LAYOUT_RESOLVED_PROPS.has(key)) return computedVal;
    const docId = currentDocument ? currentDocument._id : B.domGet(el._id, GET_OWNER_DOC);
    if (!docId) return computedVal;
    ensureLayout(docId);
    const content = B.layoutRects(el._id, RECT_CONTENT);
    if (content.length < 4) return computedVal;
    const padding = B.layoutRects(el._id, RECT_PADDING);
    if (padding.length < 4) return computedVal;

    const display = B.cssGet(master, el._id, "display");
    const isNonReplacedInline = display === "inline" && !REPLACED_TAGS.has(el.localName);

    if (
      key === "padding-left" ||
      key === "padding-top" ||
      key === "padding-right" ||
      key === "padding-bottom"
    ) {
      // Wrapped inline boxes split leading/trailing padding across fragments; keep
      // computed values for non-replaced inline elements unless resolving a %.
      if (isNonReplacedInline) {
        if (!computedVal.endsWith("%")) return computedVal;
        const pct = parseFloat(computedVal.slice(0, -1));
        if (Number.isFinite(pct)) {
          const parentId = B.domGet(el._id, GET_PARENT);
          if (parentId > 0 && B.domGet(parentId, GET_KIND) === KIND_ELEMENT) {
            const pContent = B.layoutRects(parentId, RECT_CONTENT);
            if (pContent.length >= 4) return formatCssPx((pct / 100) * pContent[2]);
          }
        }
        return computedVal;
      }
      if (key === "padding-left") return formatCssPx(Math.max(0, content[0] - padding[0]));
      if (key === "padding-top") return formatCssPx(Math.max(0, content[1] - padding[1]));
      if (key === "padding-right") {
        return formatCssPx(Math.max(0, (padding[0] + padding[2]) - (content[0] + content[2])));
      }
      return formatCssPx(Math.max(0, (padding[1] + padding[3]) - (content[1] + content[3])));
    }

    if (key === "width" || key === "height") {
      if (isNonReplacedInline) {
        return computedVal;
      }
      const boxSizing = B.cssGet(master, el._id, "box-sizing");
      if (boxSizing === "border-box") {
        if (key === "width") {
          const bl = parsePxNumber(B.cssGet(master, el._id, "border-left-width"));
          const br = parsePxNumber(B.cssGet(master, el._id, "border-right-width"));
          return formatCssPx(padding[2] + bl + br);
        }
        const bt = parsePxNumber(B.cssGet(master, el._id, "border-top-width"));
        const bb = parsePxNumber(B.cssGet(master, el._id, "border-bottom-width"));
        return formatCssPx(padding[3] + bt + bb);
      }
      return formatCssPx(key === "width" ? content[2] : content[3]);
    }

    // Percentage insets only resolve on positioned elements against their real containing block.
    if (key === "top" || key === "right" || key === "bottom" || key === "left") {
      if (!computedVal.endsWith("%")) return computedVal;
      const position = B.cssGet(master, el._id, "position");
      if (position === "static") return computedVal;
      const pct = parseFloat(computedVal.slice(0, -1));
      if (!Number.isFinite(pct)) return computedVal;
      const vertical = key === "top" || key === "bottom";
      let basis = null;
      if (position === "fixed") {
        basis = vertical ? BOOT.viewportH : BOOT.viewportW;
      } else if (position === "absolute") {
        let cur = B.domGet(el._id, GET_PARENT);
        while (cur > 0 && B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
          if (B.cssGet(master, cur, "position") !== "static") {
            const pPad = B.layoutRects(cur, RECT_PADDING);
            if (pPad.length >= 4) {
              basis = vertical ? pPad[3] : pPad[2];
            }
            break;
          }
          cur = B.domGet(cur, GET_PARENT);
        }
        if (basis === null) basis = vertical ? BOOT.viewportH : BOOT.viewportW;
      } else {
        const parentId = B.domGet(el._id, GET_PARENT);
        if (parentId > 0 && B.domGet(parentId, GET_KIND) === KIND_ELEMENT) {
          const pContent = B.layoutRects(parentId, RECT_CONTENT);
          if (pContent.length >= 4) basis = vertical ? pContent[3] : pContent[2];
        }
      }
      return basis !== null ? formatCssPx((pct / 100) * basis) : computedVal;
    }

    // Margin percentages always resolve against containing block width (CSS 2.1 §8.3).
    if (computedVal.endsWith("%")) {
      const pct = parseFloat(computedVal.slice(0, -1));
      if (Number.isFinite(pct)) {
        const parentId = B.domGet(el._id, GET_PARENT);
        if (parentId > 0 && B.domGet(parentId, GET_KIND) === KIND_ELEMENT) {
          const pContent = B.layoutRects(parentId, RECT_CONTENT);
          if (pContent.length >= 4) {
            return formatCssPx((pct / 100) * pContent[2]);
          }
        }
      }
    }

    // Auto margins on normal-flow blocks inside a block container resolve from containing block width.
    if (computedVal === "auto") {
      const position = B.cssGet(master, el._id, "position");
      const floatVal = B.cssGet(master, el._id, "float");
      if ((position === "static" || position === "relative") && floatVal === "none") {
        const parentId = B.domGet(el._id, GET_PARENT);
        const parentIsBlock =
          parentId > 0 &&
          B.domGet(parentId, GET_KIND) === KIND_ELEMENT &&
          BLOCK_CONTAINER_DISPLAYS.has(B.cssGet(master, parentId, "display"));
        if (!parentIsBlock) return computedVal;
        if (key === "margin-top" || key === "margin-bottom") return "0px";
        if (key === "margin-left" || key === "margin-right") {
          if (display === "inline" || display === "inline-block") return "0px";
          const pContent = B.layoutRects(parentId, RECT_CONTENT);
          if (pContent.length >= 4) {
            const bl = parsePxNumber(B.cssGet(master, el._id, "border-left-width"));
            const br = parsePxNumber(B.cssGet(master, el._id, "border-right-width"));
            const borderW = padding[2] + bl + br;
            const otherKey = key === "margin-left" ? "margin-right" : "margin-left";
            const otherVal = B.cssGet(master, el._id, otherKey);
            if (otherVal === "auto") {
              return formatCssPx(Math.max(0, (pContent[2] - borderW) / 2));
            }
            const otherPx = otherVal.endsWith("%")
              ? (parseFloat(otherVal.slice(0, -1)) / 100) * pContent[2]
              : parsePxNumber(otherVal);
            if (Number.isFinite(otherPx)) {
              return formatCssPx(Math.max(0, pContent[2] - borderW - otherPx));
            }
          }
        }
      }
    }
    return computedVal;
  }

  function camelToKebab(name) {
    if (name.startsWith("--")) return name;
    return name.replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
  }

  function kebabToCamel(name) {
    if (name.startsWith("--")) return name;
    return name.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
  }

  function parseInlineStyle(text) {
    const map = new Map();
    if (!text) return map;
    for (const part of String(text).split(";")) {
      const idx = part.indexOf(":");
      if (idx < 0) continue;
      const k = part.slice(0, idx).trim();
      const v = part.slice(idx + 1).trim();
      if (k) map.set(k.startsWith("--") ? k : k.toLowerCase(), v);
    }
    return map;
  }

  function serializeInlineStyle(map) {
    const parts = [];
    for (const [k, v] of map.entries()) {
      if (v !== "") parts.push(k + ": " + v);
    }
    return parts.join("; ");
  }

  function createInlineStyleProxy(el) {
    const target = {
      get cssText() {
        return B.domReadAttr(el._id, "style") || "";
      },
      set cssText(val) {
        const s = String(val);
        if (s === "") B.domRemoveAttr(el._id, "style");
        else B.domSetAttr(el._id, "style", s);
        stylesDirty = true;
      },
      getPropertyValue(prop) {
        const key = prop.startsWith("--") ? prop : String(prop).toLowerCase();
        return parseInlineStyle(B.domReadAttr(el._id, "style") || "").get(key) || "";
      },
      setProperty(prop, val) {
        const key = prop.startsWith("--") ? prop : String(prop).toLowerCase();
        const map = parseInlineStyle(B.domReadAttr(el._id, "style") || "");
        if (val == null || String(val) === "") map.delete(key);
        else map.set(key, String(val));
        const next = serializeInlineStyle(map);
        if (next === "") B.domRemoveAttr(el._id, "style");
        else B.domSetAttr(el._id, "style", next);
        stylesDirty = true;
      },
      removeProperty(prop) {
        const key = prop.startsWith("--") ? prop : String(prop).toLowerCase();
        const map = parseInlineStyle(B.domReadAttr(el._id, "style") || "");
        const prev = map.get(key) || "";
        map.delete(key);
        const next = serializeInlineStyle(map);
        if (next === "") B.domRemoveAttr(el._id, "style");
        else B.domSetAttr(el._id, "style", next);
        stylesDirty = true;
        return prev;
      },
    };
    return new Proxy(target, {
      get(t, prop, receiver) {
        if (typeof prop === "symbol" || prop in t) return Reflect.get(t, prop, receiver);
        return t.getPropertyValue(camelToKebab(prop));
      },
      set(t, prop, val) {
        if (typeof prop === "symbol" || prop === "cssText") {
          t[prop] = val;
          return true;
        }
        t.setProperty(camelToKebab(prop), val);
        return true;
      },
    });
  }

  function parsePseudoId(pseudo) {
    if (pseudo === undefined || pseudo === null) return 0;
    const s = String(pseudo).trim().toLowerCase();
    if (s === "") return 0;
    if (s === "::before" || s === ":before") return 1;
    if (s === "::after" || s === ":after") return 2;
    if (s === "::marker") return 3;
    if (s === "::placeholder") return 4;
    return -1;
  }

  function createComputedStyleProxy(el, pseudo) {
    const docId = currentDocument ? currentDocument._id : B.domGet(el._id, GET_OWNER_DOC);
    const pseudoId = parsePseudoId(pseudo);
    const target = {
      getPropertyValue(prop) {
        if (!el || typeof el._id !== "number" || pseudoId < 0) return "";
        const master = syncDocumentStyles(docId || el._id);
        const key = prop.startsWith("--") ? prop : String(prop).toLowerCase();
        try {
          if (pseudoId > 0) {
            return B.cssGetPseudo(master, el._id, pseudoId, key);
          }
          const val = B.cssGet(master, el._id, key);
          if (LAYOUT_RESOLVED_PROPS.has(key)) {
            return resolveUsedLayoutProperty(master, el, key, val);
          }
          return val;
        } catch (_) {
          return "";
        }
      },
    };
    return new Proxy(target, {
      get(t, prop, receiver) {
        if (typeof prop === "symbol" || prop in t) return Reflect.get(t, prop, receiver);
        return t.getPropertyValue(camelToKebab(prop));
      },
    });
  }

  // -------------------------------------------------------------------------
  // DOMTokenList, Attr, NamedNodeMap, dataset
  // -------------------------------------------------------------------------

  class DOMTokenList {
    constructor(el, attrName) {
      this._el = el;
      this._attr = attrName;
    }
    _tokens() {
      const raw = B.domReadAttr(this._el._id, this._attr);
      if (!raw) return [];
      const out = [];
      for (const tok of raw.trim().split(/\s+/)) {
        if (tok && !out.includes(tok)) out.push(tok);
      }
      return out;
    }
    _write(tokens) {
      B.domSetAttr(this._el._id, this._attr, tokens.join(" "));
    }
    get length() { return this._tokens().length; }
    get value() { return B.domReadAttr(this._el._id, this._attr) || ""; }
    set value(v) { B.domSetAttr(this._el._id, this._attr, String(v)); }
    item(index) {
      const list = this._tokens();
      return index >= 0 && index < list.length ? list[index] : null;
    }
    contains(tok) { return this._tokens().includes(String(tok)); }
    add(...tokens) {
      const list = this._tokens();
      for (const raw of tokens) {
        const t = String(raw);
        if (!t || /\s/.test(t)) throw new DOMException("Invalid class token", "InvalidCharacterError");
        if (!list.includes(t)) list.push(t);
      }
      this._write(list);
    }
    remove(...tokens) {
      const removeSet = new Set(tokens.map(String));
      this._write(this._tokens().filter((t) => !removeSet.has(t)));
    }
    toggle(tok, force) {
      const t = String(tok);
      const list = this._tokens();
      const has = list.includes(t);
      if (force === true) {
        if (!has) { list.push(t); this._write(list); }
        return true;
      }
      if (force === false) {
        if (has) this._write(list.filter((x) => x !== t));
        return false;
      }
      if (has) {
        this._write(list.filter((x) => x !== t));
        return false;
      }
      list.push(t);
      this._write(list);
      return true;
    }
    replace(oldTok, newTok) {
      const o = String(oldTok);
      const n = String(newTok);
      const list = this._tokens();
      const idx = list.indexOf(o);
      if (idx < 0) return false;
      list[idx] = n;
      this._write(list);
      return true;
    }
    toString() { return this.value; }
    [Symbol.iterator]() { return this._tokens()[Symbol.iterator](); }
  }

  function createDatasetProxy(el) {
    return new Proxy({}, {
      get(_, prop) {
        if (typeof prop === "symbol") return undefined;
        const val = B.domReadAttr(el._id, "data-" + camelToKebab(prop));
        return val === null ? undefined : val;
      },
      set(_, prop, value) {
        if (typeof prop === "symbol") return false;
        B.domSetAttr(el._id, "data-" + camelToKebab(prop), String(value));
        return true;
      },
      deleteProperty(_, prop) {
        if (typeof prop === "symbol") return false;
        B.domRemoveAttr(el._id, "data-" + camelToKebab(prop));
        return true;
      },
      has(_, prop) {
        if (typeof prop === "symbol") return false;
        return B.domReadAttr(el._id, "data-" + camelToKebab(prop)) !== null;
      },
      ownKeys() {
        const count = B.domGet(el._id, GET_ATTR_COUNT);
        const keys = [];
        for (let i = 0; i < count; i++) {
          const name = B.domRead(el._id, READ_ATTR_BASE + i * 2);
          if (name.startsWith("data-")) keys.push(kebabToCamel(name.slice(5)));
        }
        return keys;
      },
      getOwnPropertyDescriptor(_, prop) {
        if (typeof prop === "symbol") return undefined;
        const val = B.domReadAttr(el._id, "data-" + camelToKebab(prop));
        if (val === null) return undefined;
        return { value: val, writable: true, enumerable: true, configurable: true };
      },
    });
  }

  function listAttributes(el) {
    const count = B.domGet(el._id, GET_ATTR_COUNT);
    const arr = [];
    for (let i = 0; i < count; i++) {
      const name = B.domRead(el._id, READ_ATTR_BASE + i * 2);
      const value = B.domRead(el._id, READ_ATTR_BASE + i * 2 + 1);
      arr.push({ name, value, ownerElement: el });
    }
    arr.getNamedItem = (name) => {
      const v = B.domReadAttr(el._id, String(name).toLowerCase());
      return v === null ? null : { name: String(name).toLowerCase(), value: v, ownerElement: el };
    };
    arr.item = (i) => arr[i] || null;
    return arr;
  }

  // -------------------------------------------------------------------------
  // DOM Node Hierarchy (backed by DocEngine + GC-traced wrapper cache)
  // -------------------------------------------------------------------------

  function collectChildren(id) {
    const out = [];
    let cur = B.domGet(id, GET_FIRST_CHILD);
    while (cur > 0) {
      out.push(wrapNode(cur));
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return out;
  }

  function collectElementChildren(id) {
    const out = [];
    let cur = B.domGet(id, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) out.push(wrapNode(cur));
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return out;
  }

  function findFirstMatching(rootId, selector, scopeId) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        if (B.cssMatches(selector, cur, scopeId)) return wrapNode(cur);
      }
      const nested = findFirstMatching(cur, selector, scopeId);
      if (nested) return nested;
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return null;
  }

  function findAllMatching(rootId, selector, scopeId, out) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        if (B.cssMatches(selector, cur, scopeId)) out.push(wrapNode(cur));
      }
      findAllMatching(cur, selector, scopeId, out);
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return out;
  }

  function findById(rootId, idStr) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        if (B.domReadAttr(cur, "id") === idStr) return wrapNode(cur);
      }
      const nested = findById(cur, idStr);
      if (nested) return nested;
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return null;
  }

  function findByTag(rootId, tagLower, out) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        const name = B.domRead(cur, READ_NAME);
        if (tagLower === "*" || name === tagLower) out.push(wrapNode(cur));
      }
      findByTag(cur, tagLower, out);
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return out;
  }

  function findByClass(rootId, wantClasses, out) {
    let cur = B.domGet(rootId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) {
        const cls = B.domReadAttr(cur, "class");
        if (cls) {
          const have = cls.trim().split(/\s+/);
          if (wantClasses.every((c) => have.includes(c))) out.push(wrapNode(cur));
        }
      }
      findByClass(cur, wantClasses, out);
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return out;
  }

  function insertNodesBefore(parent, nodes, refNode) {
    const doc = parent.nodeType === KIND_DOCUMENT ? parent : parent.ownerDocument || currentDocument;
    for (const item of nodes) {
      const node = item instanceof Node ? item : doc.createTextNode(String(item));
      parent.insertBefore(node, refNode);
    }
  }

  function subtreeHasWrapper(nodeId) {
    if (B.wrapGet(nodeId) !== undefined) return true;
    let cur = B.domGet(nodeId, GET_FIRST_CHILD);
    while (cur > 0) {
      if (subtreeHasWrapper(cur)) return true;
      cur = B.domGet(cur, GET_NEXT_SIBLING);
    }
    return false;
  }

  function clearChildrenReclaimingUnwrapped(parentId) {
    let cur = B.domGet(parentId, GET_FIRST_CHILD);
    while (cur > 0) {
      const next = B.domGet(cur, GET_NEXT_SIBLING);
      B.domRemove(cur);
      if (!subtreeHasWrapper(cur)) {
        try { B.domFree(cur); } catch (_) {}
      }
      cur = next;
    }
  }

  function parseHtmlFragment(contextTag, html) {
    const fragId = B.htmlBegin(contextTag || "div", HTML_FLAG_NO_SNIFF);
    B.htmlFeed(fragId, String(html), HTML_FEED_EOF);
    B.htmlFree(fragId);
    return fragId;
  }

  function moveFragmentChildren(fragId, targetParentId, beforeId, ownerDocId) {
    let child = B.domGet(fragId, GET_FIRST_CHILD);
    while (child > 0) {
      const next = B.domGet(child, GET_NEXT_SIBLING);
      if (ownerDocId > 0) B.domAdopt(ownerDocId, child);
      B.domInsert(targetParentId, child, beforeId);
      child = next;
    }
    B.domFree(fragId);
    stylesDirty = true;
  }

  class Node extends EventTarget {
    constructor(id) {
      super();
      this._id = id;
    }
    get nodeType() { return B.domGet(this._id, GET_KIND); }
    get nodeName() {
      const k = this.nodeType;
      if (k === KIND_ELEMENT) {
        const ns = B.domGet(this._id, GET_NS);
        const raw = B.domRead(this._id, READ_NAME);
        return ns === NS_HTML ? raw.toUpperCase() : raw;
      }
      if (k === KIND_TEXT) return "#text";
      if (k === KIND_COMMENT) return "#comment";
      if (k === KIND_DOCUMENT) return "#document";
      if (k === KIND_FRAGMENT || k === KIND_SHADOW) return "#document-fragment";
      if (k === KIND_DOCTYPE) return B.domRead(this._id, READ_NAME);
      return "";
    }
    get nodeValue() {
      const k = this.nodeType;
      if (k === KIND_TEXT || k === KIND_COMMENT || k === KIND_CDATA || k === KIND_PI) {
        return B.domRead(this._id, READ_DATA);
      }
      return null;
    }
    set nodeValue(v) {
      const k = this.nodeType;
      if (k === KIND_TEXT || k === KIND_COMMENT || k === KIND_CDATA || k === KIND_PI) {
        B.domSetData(this._id, v == null ? "" : String(v));
      }
    }
    get textContent() {
      const k = this.nodeType;
      if (k === KIND_DOCUMENT || k === KIND_DOCTYPE) return null;
      return B.domRead(this._id, READ_TEXT_CONTENT);
    }
    set textContent(v) {
      const k = this.nodeType;
      if (k === KIND_DOCUMENT || k === KIND_DOCTYPE) return;
      const text = v == null ? "" : String(v);
      if (k === KIND_TEXT || k === KIND_COMMENT || k === KIND_CDATA || k === KIND_PI) {
        B.domSetData(this._id, text);
        return;
      }
      clearChildrenReclaimingUnwrapped(this._id);
      if (text.length > 0) {
        const t = B.domCreate(KIND_TEXT, NS_NONE, text);
        const ownerDoc = B.domGet(this._id, GET_OWNER_DOC);
        if (ownerDoc > 0) B.domAdopt(ownerDoc, t);
        B.domInsert(this._id, t, 0);
      }
      if (k === KIND_ELEMENT && B.domRead(this._id, READ_NAME) === "style") {
        stylesDirty = true;
      }
    }
    get parentNode() { return wrapNode(B.domGet(this._id, GET_PARENT)); }
    get parentElement() {
      const p = B.domGet(this._id, GET_PARENT);
      return p > 0 && B.domGet(p, GET_KIND) === KIND_ELEMENT ? wrapNode(p) : null;
    }
    get ownerDocument() {
      if (this.nodeType === KIND_DOCUMENT) return null;
      const id = B.domGet(this._id, GET_OWNER_DOC);
      return id > 0 ? wrapNode(id) : currentDocument;
    }
    get childNodes() { return collectChildren(this._id); }
    get firstChild() { return wrapNode(B.domGet(this._id, GET_FIRST_CHILD)); }
    get lastChild() { return wrapNode(B.domGet(this._id, GET_LAST_CHILD)); }
    get previousSibling() { return wrapNode(B.domGet(this._id, GET_PREV_SIBLING)); }
    get nextSibling() { return wrapNode(B.domGet(this._id, GET_NEXT_SIBLING)); }
    get isConnected() {
      let cur = this._id;
      while (cur > 0) {
        if (B.domGet(cur, GET_KIND) === KIND_DOCUMENT) return true;
        const p = B.domGet(cur, GET_PARENT);
        if (p > 0) { cur = p; continue; }
        const h = B.domGet(cur, GET_HOST);
        if (h > 0) { cur = h; continue; }
        return false;
      }
      return false;
    }
    hasChildNodes() { return B.domGet(this._id, GET_FIRST_CHILD) > 0; }
    getRootNode(options) {
      const composed = Boolean(options && options.composed);
      let cur = this._id;
      while (true) {
        const p = B.domGet(cur, GET_PARENT);
        if (p > 0) { cur = p; continue; }
        if (composed) {
          const h = B.domGet(cur, GET_HOST);
          if (h > 0) { cur = h; continue; }
        }
        return wrapNode(cur);
      }
    }
    contains(other) {
      if (!other || typeof other._id !== "number") return false;
      let cur = other._id;
      while (cur > 0) {
        if (cur === this._id) return true;
        cur = B.domGet(cur, GET_PARENT);
      }
      return false;
    }
    appendChild(child) {
      return this.insertBefore(child, null);
    }
    insertBefore(newNode, refNode) {
      if (!(newNode instanceof Node)) {
        throw new TypeError("insertBefore expects a Node");
      }
      const beforeId = refNode ? refNode._id : 0;
      const ownerDocId =
        this.nodeType === KIND_DOCUMENT ? this._id : B.domGet(this._id, GET_OWNER_DOC);
      if (newNode.nodeType === KIND_FRAGMENT) {
        let cur = B.domGet(newNode._id, GET_FIRST_CHILD);
        while (cur > 0) {
          const next = B.domGet(cur, GET_NEXT_SIBLING);
          if (ownerDocId > 0) B.domAdopt(ownerDocId, cur);
          B.domInsert(this._id, cur, beforeId);
          cur = next;
        }
        stylesDirty = true;
        return newNode;
      }
      if (ownerDocId > 0) B.domAdopt(ownerDocId, newNode._id);
      B.domInsert(this._id, newNode._id, beforeId);
      stylesDirty = true;
      return newNode;
    }
    replaceChild(newChild, oldChild) {
      if (!(newChild instanceof Node) || !(oldChild instanceof Node)) {
        throw new TypeError("replaceChild expects Nodes");
      }
      const ownerDocId =
        this.nodeType === KIND_DOCUMENT ? this._id : B.domGet(this._id, GET_OWNER_DOC);
      if (ownerDocId > 0) B.domAdopt(ownerDocId, newChild._id);
      B.domReplace(this._id, newChild._id, oldChild._id);
      stylesDirty = true;
      return oldChild;
    }
    removeChild(child) {
      if (!(child instanceof Node)) throw new TypeError("removeChild expects a Node");
      if (B.domGet(child._id, GET_PARENT) !== this._id) {
        throw new DOMException("Node is not a child of this node", "NotFoundError");
      }
      B.domRemove(child._id);
      stylesDirty = true;
      return child;
    }
    cloneNode(deep = false) {
      const id = B.domClone(this._id, Boolean(deep));
      return wrapNode(id);
    }
  }
  Node.ELEMENT_NODE = KIND_ELEMENT;
  Node.TEXT_NODE = KIND_TEXT;
  Node.CDATA_SECTION_NODE = KIND_CDATA;
  Node.PROCESSING_INSTRUCTION_NODE = KIND_PI;
  Node.COMMENT_NODE = KIND_COMMENT;
  Node.DOCUMENT_NODE = KIND_DOCUMENT;
  Node.DOCUMENT_TYPE_NODE = KIND_DOCTYPE;
  Node.DOCUMENT_FRAGMENT_NODE = KIND_FRAGMENT;

  class CharacterData extends Node {
    get data() { return B.domRead(this._id, READ_DATA); }
    set data(v) { B.domSetData(this._id, v == null ? "" : String(v)); }
    get length() { return this.data.length; }
    appendData(s) { B.domAppendData(this._id, String(s)); }
    remove() {
      if (B.domGet(this._id, GET_PARENT) > 0) B.domRemove(this._id);
    }
  }

  class Text extends CharacterData {
    get wholeText() { return this.data; }
  }

  class Comment extends CharacterData {}

  class DocumentType extends Node {
    get name() { return B.domRead(this._id, READ_NAME); }
  }

  class DocumentFragment extends Node {
    get children() { return collectElementChildren(this._id); }
    get firstElementChild() { return this.children[0] || null; }
    get lastElementChild() { const c = this.children; return c.length ? c[c.length - 1] : null; }
    get childElementCount() { return this.children.length; }
    getElementById(id) { return findById(this._id, String(id)); }
    querySelector(sel) { return findFirstMatching(this._id, String(sel), this._id); }
    querySelectorAll(sel) { return findAllMatching(this._id, String(sel), this._id, []); }
    append(...nodes) { insertNodesBefore(this, nodes, null); }
    prepend(...nodes) { insertNodesBefore(this, nodes, this.firstChild); }
    replaceChildren(...nodes) {
      clearChildrenReclaimingUnwrapped(this._id);
      insertNodesBefore(this, nodes, null);
    }
  }

  class ShadowRoot extends DocumentFragment {
    get host() { return wrapNode(B.domGet(this._id, GET_HOST)); }
    get mode() { return B.domGet(this._id, GET_SHADOW_CLOSED) ? "closed" : "open"; }
    get innerHTML() {
      let out = "";
      let cur = B.domGet(this._id, GET_FIRST_CHILD);
      while (cur > 0) { out += B.domRead(cur, READ_HTML); cur = B.domGet(cur, GET_NEXT_SIBLING); }
      return out;
    }
    set innerHTML(html) {
      let cur = B.domGet(this._id, GET_FIRST_CHILD);
      while (cur > 0) { const n = B.domGet(cur, GET_NEXT_SIBLING); B.domRemove(cur); cur = n; }
      const fragId = parseHtmlFragment("div", html);
      moveFragmentChildren(fragId, this._id, 0, B.domGet(this._id, GET_OWNER_DOC));
    }
  }

  class Element extends Node {
    get localName() { return B.domRead(this._id, READ_NAME); }
    get tagName() {
      const ns = B.domGet(this._id, GET_NS);
      const name = this.localName;
      return ns === NS_HTML ? name.toUpperCase() : name;
    }
    get id() { return B.domReadAttr(this._id, "id") || ""; }
    set id(v) { B.domSetAttr(this._id, "id", String(v)); }
    get className() { return B.domReadAttr(this._id, "class") || ""; }
    set className(v) { B.domSetAttr(this._id, "class", String(v)); stylesDirty = true; }
    get classList() {
      if (!this._classList) this._classList = new DOMTokenList(this, "class");
      return this._classList;
    }
    get attributes() { return listAttributes(this); }
    hasAttributes() { return B.domGet(this._id, GET_ATTR_COUNT) > 0; }
    hasAttribute(name) { return B.domReadAttr(this._id, String(name).toLowerCase()) !== null; }
    getAttribute(name) { return B.domReadAttr(this._id, String(name).toLowerCase()); }
    setAttribute(name, value) {
      const k = String(name).toLowerCase();
      B.domSetAttr(this._id, k, String(value));
      if (k === "disabled") this._syncStateBit(STATE_DISABLED, true);
      if (k === "checked") this._syncStateBit(STATE_CHECKED, true);
      if (k === "style" || k === "class" || k === "id") stylesDirty = true;
    }
    removeAttribute(name) {
      const k = String(name).toLowerCase();
      B.domRemoveAttr(this._id, k);
      if (k === "disabled") this._syncStateBit(STATE_DISABLED, false);
      if (k === "checked") this._syncStateBit(STATE_CHECKED, false);
      if (k === "style" || k === "class" || k === "id") stylesDirty = true;
    }
    toggleAttribute(name, force) {
      const k = String(name).toLowerCase();
      const has = this.hasAttribute(k);
      if (force === true) { if (!has) this.setAttribute(k, ""); return true; }
      if (force === false) { if (has) this.removeAttribute(k); return false; }
      if (has) { this.removeAttribute(k); return false; }
      this.setAttribute(k, "");
      return true;
    }
    getAttributeNames() { return this.attributes.map((a) => a.name); }
    _syncStateBit(bit, on) {
      const cur = B.domGet(this._id, GET_STATE);
      B.domSetState(this._id, on ? (cur | bit) : (cur & ~bit));
    }
    get children() { return collectElementChildren(this._id); }
    get firstElementChild() { return this.children[0] || null; }
    get lastElementChild() { const c = this.children; return c.length ? c[c.length - 1] : null; }
    get childElementCount() { return this.children.length; }
    get previousElementSibling() {
      let cur = B.domGet(this._id, GET_PREV_SIBLING);
      while (cur > 0) {
        if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) return wrapNode(cur);
        cur = B.domGet(cur, GET_PREV_SIBLING);
      }
      return null;
    }
    get nextElementSibling() {
      let cur = B.domGet(this._id, GET_NEXT_SIBLING);
      while (cur > 0) {
        if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) return wrapNode(cur);
        cur = B.domGet(cur, GET_NEXT_SIBLING);
      }
      return null;
    }
    get outerHTML() { return B.domRead(this._id, READ_HTML); }
    set outerHTML(html) {
      const parentId = B.domGet(this._id, GET_PARENT);
      if (parentId <= 0) return;
      const ctx = B.domGet(parentId, GET_KIND) === KIND_ELEMENT ? B.domRead(parentId, READ_NAME) : "div";
      const fragId = parseHtmlFragment(ctx, html);
      moveFragmentChildren(fragId, parentId, this._id, B.domGet(this._id, GET_OWNER_DOC));
      B.domRemove(this._id);
    }
    get innerHTML() {
      const targetId =
        this.localName === "template" && B.domGet(this._id, GET_NS) === NS_HTML
          ? B.domGet(this._id, GET_TEMPLATE_CONTENT)
          : this._id;
      if (targetId <= 0) return "";
      let out = "";
      let cur = B.domGet(targetId, GET_FIRST_CHILD);
      while (cur > 0) { out += B.domRead(cur, READ_HTML); cur = B.domGet(cur, GET_NEXT_SIBLING); }
      return out;
    }
    set innerHTML(html) {
      const isTemplate = this.localName === "template" && B.domGet(this._id, GET_NS) === NS_HTML;
      const targetId = isTemplate ? B.domGet(this._id, GET_TEMPLATE_CONTENT) : this._id;
      if (targetId <= 0) return;
      clearChildrenReclaimingUnwrapped(targetId);
      const fragId = parseHtmlFragment(isTemplate ? "template" : this.localName, html);
      moveFragmentChildren(fragId, targetId, 0, B.domGet(this._id, GET_OWNER_DOC));
    }
    insertAdjacentHTML(position, text) {
      const pos = String(position).toLowerCase();
      const ownerDocId = B.domGet(this._id, GET_OWNER_DOC);
      if (pos === "afterbegin") {
        const fragId = parseHtmlFragment(this.localName, text);
        moveFragmentChildren(fragId, this._id, B.domGet(this._id, GET_FIRST_CHILD), ownerDocId);
      } else if (pos === "beforeend") {
        const fragId = parseHtmlFragment(this.localName, text);
        moveFragmentChildren(fragId, this._id, 0, ownerDocId);
      } else if (pos === "beforebegin") {
        const p = B.domGet(this._id, GET_PARENT);
        if (p <= 0) return;
        const ctx = B.domGet(p, GET_KIND) === KIND_ELEMENT ? B.domRead(p, READ_NAME) : "div";
        const fragId = parseHtmlFragment(ctx, text);
        moveFragmentChildren(fragId, p, this._id, ownerDocId);
      } else if (pos === "afterend") {
        const p = B.domGet(this._id, GET_PARENT);
        if (p <= 0) return;
        const ctx = B.domGet(p, GET_KIND) === KIND_ELEMENT ? B.domRead(p, READ_NAME) : "div";
        const fragId = parseHtmlFragment(ctx, text);
        moveFragmentChildren(fragId, p, B.domGet(this._id, GET_NEXT_SIBLING), ownerDocId);
      } else {
        throw new DOMException("Invalid insertAdjacentHTML position: " + position, "SyntaxError");
      }
    }
    matches(selector) {
      const docId = B.domGet(this._id, GET_OWNER_DOC);
      return B.cssMatches(String(selector), this._id, docId || this._id);
    }
    closest(selector) {
      const sel = String(selector);
      const docId = B.domGet(this._id, GET_OWNER_DOC);
      let cur = this._id;
      while (cur > 0) {
        if (B.domGet(cur, GET_KIND) === KIND_ELEMENT && B.cssMatches(sel, cur, docId || cur)) {
          return wrapNode(cur);
        }
        cur = B.domGet(cur, GET_PARENT);
      }
      return null;
    }
    querySelector(sel) { return findFirstMatching(this._id, String(sel), this._id); }
    querySelectorAll(sel) { return findAllMatching(this._id, String(sel), this._id, []); }
    getElementsByTagName(tag) { return findByTag(this._id, String(tag).toLowerCase(), []); }
    getElementsByClassName(cls) {
      const want = String(cls).trim().split(/\s+/).filter(Boolean);
      return want.length ? findByClass(this._id, want, []) : [];
    }
    append(...nodes) { insertNodesBefore(this, nodes, null); }
    prepend(...nodes) { insertNodesBefore(this, nodes, this.firstChild); }
    before(...nodes) {
      const p = this.parentNode;
      if (p) insertNodesBefore(p, nodes, this);
    }
    after(...nodes) {
      const p = this.parentNode;
      if (p) insertNodesBefore(p, nodes, this.nextSibling);
    }
    replaceWith(...nodes) {
      const p = this.parentNode;
      if (!p) return;
      insertNodesBefore(p, nodes, this);
      this.remove();
    }
    remove() {
      if (B.domGet(this._id, GET_PARENT) > 0) {
        B.domRemove(this._id);
        stylesDirty = true;
      }
    }
    replaceChildren(...nodes) {
      clearChildrenReclaimingUnwrapped(this._id);
      insertNodesBefore(this, nodes, null);
    }
    attachShadow(init) {
      const mode = init && init.mode === "closed" ? 2 : 1;
      const srId = B.domAttach(this._id, mode);
      return wrapNode(srId);
    }
    get shadowRoot() {
      const srId = B.domGet(this._id, GET_SHADOW_ROOT);
      if (srId <= 0 || B.domGet(srId, GET_SHADOW_CLOSED)) return null;
      return wrapNode(srId);
    }
    _metrics() {
      if (!currentDocument) return null;
      ensureLayout(currentDocument._id);
      return B.layoutMetrics(this._id);
    }
    getBoundingClientRect() {
      if (!currentDocument) return new DOMRect(0, 0, 0, 0);
      ensureLayout(currentDocument._id);
      const r = B.layoutRects(this._id, RECT_BOUNDING);
      if (r.length >= 4) return new DOMRect(r[0], r[1], r[2], r[3]);
      return new DOMRect(0, 0, 0, 0);
    }
    getClientRects() {
      const list = [];
      list.item = (i) => (i >= 0 && i < list.length ? list[i] : null);
      if (!currentDocument) return list;
      ensureLayout(currentDocument._id);
      const r = B.layoutRects(this._id, RECT_CLIENT);
      for (let i = 0; i + 3 < r.length; i += 4) {
        list.push(new DOMRect(r[i], r[i + 1], r[i + 2], r[i + 3]));
      }
      return list;
    }
    _scrollTargetId() {
      if (currentDocument && currentDocument.scrollingElement === this) return 0;
      return this._id;
    }
    _scrollMetrics() {
      if (!currentDocument) return null;
      ensureLayout(currentDocument._id);
      if (currentDocument.scrollingElement === this) {
        const root = currentDocument.documentElement;
        return root ? B.layoutMetrics(root._id) : null;
      }
      return B.layoutMetrics(this._id);
    }
    get clientLeft() { const m = this._metrics(); return m ? m[5] : 0; }
    get clientTop() { const m = this._metrics(); return m ? m[6] : 0; }
    get clientWidth() { const m = this._metrics(); return m ? m[7] : 0; }
    get clientHeight() { const m = this._metrics(); return m ? m[8] : 0; }
    get scrollLeft() {
      if (currentDocument && currentDocument.scrollingElement === this) {
        ensureLayout(currentDocument._id);
        return viewportScrollX;
      }
      const m = this._scrollMetrics();
      return m ? m[9] : 0;
    }
    set scrollLeft(x) {
      const nx = Number(x);
      if (this._scrollTargetId() === 0) {
        setViewportScroll(Number.isFinite(nx) ? nx : 0, viewportScrollY);
        return;
      }
      const m = this._scrollMetrics();
      const sy = m ? m[10] : 0;
      B.layoutScroll(this._id, Number.isFinite(nx) ? nx : 0, sy);
    }
    get scrollTop() {
      if (currentDocument && currentDocument.scrollingElement === this) {
        ensureLayout(currentDocument._id);
        return viewportScrollY;
      }
      const m = this._scrollMetrics();
      return m ? m[10] : 0;
    }
    set scrollTop(y) {
      const ny = Number(y);
      if (this._scrollTargetId() === 0) {
        setViewportScroll(viewportScrollX, Number.isFinite(ny) ? ny : 0);
        return;
      }
      const m = this._scrollMetrics();
      const sx = m ? m[9] : 0;
      B.layoutScroll(this._id, sx, Number.isFinite(ny) ? ny : 0);
    }
    get scrollWidth() { const m = this._scrollMetrics(); return m ? m[11] : 0; }
    get scrollHeight() { const m = this._scrollMetrics(); return m ? m[12] : 0; }
    scrollTo(xOrOpts, y) {
      if (this._scrollTargetId() === 0) {
        ensureLayout(currentDocument._id);
        const [nx, ny] = parseScrollArgs(xOrOpts, y, viewportScrollX, viewportScrollY, false);
        setViewportScroll(nx, ny);
        return;
      }
      const m = this._scrollMetrics();
      const [nx, ny] = parseScrollArgs(xOrOpts, y, m ? m[9] : 0, m ? m[10] : 0, false);
      B.layoutScroll(this._id, nx, ny);
    }
    scroll(xOrOpts, y) { this.scrollTo(xOrOpts, y); }
    scrollBy(xOrOpts, y) {
      if (this._scrollTargetId() === 0) {
        ensureLayout(currentDocument._id);
        const [nx, ny] = parseScrollArgs(xOrOpts, y, viewportScrollX, viewportScrollY, true);
        setViewportScroll(nx, ny);
        return;
      }
      const m = this._scrollMetrics();
      const [nx, ny] = parseScrollArgs(xOrOpts, y, m ? m[9] : 0, m ? m[10] : 0, true);
      B.layoutScroll(this._id, nx, ny);
    }
  }

  class HTMLElement extends Element {
    get style() {
      if (!this._styleProxy) this._styleProxy = createInlineStyleProxy(this);
      return this._styleProxy;
    }
    get dataset() {
      if (!this._datasetProxy) this._datasetProxy = createDatasetProxy(this);
      return this._datasetProxy;
    }
    get hidden() { return this.hasAttribute("hidden"); }
    set hidden(v) { if (v) this.setAttribute("hidden", ""); else this.removeAttribute("hidden"); }
    get title() { return this.getAttribute("title") || ""; }
    set title(v) { this.setAttribute("title", String(v)); }
    get innerText() { return this.textContent; }
    set innerText(v) { this.textContent = v; }
    get disabled() { return this.hasAttribute("disabled"); }
    set disabled(v) { if (v) this.setAttribute("disabled", ""); else this.removeAttribute("disabled"); }
    get value() {
      if (this._propValue !== undefined) return this._propValue;
      return this.getAttribute("value") || "";
    }
    set value(v) {
      this._propValue = String(v);
      B.layoutControlValue(this._id, this._propValue);
    }
    get checked() {
      if (this._propChecked !== undefined) return this._propChecked;
      return this.hasAttribute("checked");
    }
    set checked(v) {
      this._propChecked = Boolean(v);
      this._syncStateBit(STATE_CHECKED, this._propChecked);
      B.layoutControlChecked(this._id, this._propChecked ? 1 : 0);
    }
    get href() {
      const raw = this.getAttribute("href");
      if (raw == null) return "";
      try { return new URL(raw, currentUrl.href).href; } catch (_) { return raw; }
    }
    set href(v) { this.setAttribute("href", String(v)); }
    get src() {
      const raw = this.getAttribute("src");
      if (raw == null) return "";
      try { return new URL(raw, currentUrl.href).href; } catch (_) { return raw; }
    }
    set src(v) { this.setAttribute("src", String(v)); }
    get type() { return this.getAttribute("type") || ""; }
    set type(v) { this.setAttribute("type", String(v)); }
    get content() {
      const cId = B.domGet(this._id, GET_TEMPLATE_CONTENT);
      return cId > 0 ? wrapNode(cId) : null;
    }
    get offsetParent() {
      const m = this._metrics();
      return m && m[0] > 0 ? wrapNode(m[0]) : null;
    }
    get offsetLeft() { const m = this._metrics(); return m ? m[1] : 0; }
    get offsetTop() { const m = this._metrics(); return m ? m[2] : 0; }
    get offsetWidth() { const m = this._metrics(); return m ? m[3] : 0; }
    get offsetHeight() { const m = this._metrics(); return m ? m[4] : 0; }
    get naturalWidth() {
      if (this.localName !== "img") return 0;
      return syncSingleImgElement(this._id).width;
    }
    get naturalHeight() {
      if (this.localName !== "img") return 0;
      return syncSingleImgElement(this._id).height;
    }
    get complete() {
      if (this.localName !== "img") return false;
      return syncSingleImgElement(this._id).complete;
    }
    focus() {
      if (currentDocument && currentDocument._activeElement && currentDocument._activeElement !== this) {
        currentDocument._activeElement._syncStateBit(STATE_FOCUS, false);
      }
      if (currentDocument) currentDocument._activeElement = this;
      this._syncStateBit(STATE_FOCUS, true);
      this.dispatchEvent(new Event("focus", { bubbles: false }));
    }
    blur() {
      this._syncStateBit(STATE_FOCUS, false);
      if (currentDocument && currentDocument._activeElement === this) {
        currentDocument._activeElement = null;
      }
      this.dispatchEvent(new Event("blur", { bubbles: false }));
    }
    click() {
      const ev = new Event("click", { bubbles: true, cancelable: true, composed: true });
      this.dispatchEvent(ev);
    }
  }

  // Fallback in-memory cookie jar when running without a websho host broker.
  const localCookieJar = new Map();

  function getDocumentCookie() {
    const hostResp = B.hostCookie(JSON.stringify({ op: "get", url: currentUrl.href }));
    if (hostResp !== null) return hostResp;
    const parts = [];
    for (const [k, v] of localCookieJar.entries()) parts.push(k + "=" + v);
    return parts.join("; ");
  }

  function setDocumentCookie(raw) {
    const s = String(raw);
    const hostResp = B.hostCookie(JSON.stringify({ op: "set", url: currentUrl.href, value: s }));
    if (hostResp !== null) return;
    const first = s.split(";")[0];
    const eq = first.indexOf("=");
    if (eq > 0) {
      const k = first.slice(0, eq).trim();
      const v = first.slice(eq + 1).trim();
      if (/max-age\s*=\s*0/i.test(s)) localCookieJar.delete(k);
      else localCookieJar.set(k, v);
    }
  }

  class Document extends Node {
    constructor(id) {
      super(id);
      this.readyState = "loading";
      this.currentScript = null;
      this._activeElement = null;
      this._quirks = 0;
    }
    get documentElement() {
      let cur = B.domGet(this._id, GET_FIRST_CHILD);
      while (cur > 0) {
        if (B.domGet(cur, GET_KIND) === KIND_ELEMENT) return wrapNode(cur);
        cur = B.domGet(cur, GET_NEXT_SIBLING);
      }
      return null;
    }
    get head() {
      const root = this.documentElement;
      if (!root) return null;
      for (const ch of root.children) if (ch.localName === "head") return ch;
      return null;
    }
    get body() {
      const root = this.documentElement;
      if (!root) return null;
      for (const ch of root.children) if (ch.localName === "body" || ch.localName === "frameset") return ch;
      return null;
    }
    get title() {
      const t = this.querySelector("title");
      return t ? t.textContent : "";
    }
    set title(v) {
      let t = this.querySelector("title");
      if (!t && this.head) {
        t = this.createElement("title");
        this.head.appendChild(t);
      }
      if (t) t.textContent = String(v);
    }
    get compatMode() { return this._quirks === 2 ? "BackCompat" : "CSS1Compat"; }
    get URL() { return currentUrl.href; }
    get documentURI() { return currentUrl.href; }
    get location() { return locationObj; }
    set location(v) { requestNavigation(v); }
    get activeElement() { return this._activeElement || this.body || this.documentElement; }
    get scrollingElement() {
      return this._quirks === 2 ? this.body : this.documentElement;
    }
    elementFromPoint(x, y) {
      if (this !== currentDocument) return null;
      const nx = Number(x);
      const ny = Number(y);
      if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 0 || ny < 0) return null;
      ensureLayout(this._id);
      const id = B.layoutHit(nx, ny);
      return id > 0 ? wrapNode(id) : null;
    }
    elementsFromPoint(x, y) {
      if (this !== currentDocument) return [];
      const nx = Number(x);
      const ny = Number(y);
      if (!Number.isFinite(nx) || !Number.isFinite(ny) || nx < 0 || ny < 0) return [];
      ensureLayout(this._id);
      const ids = B.layoutHits(nx, ny);
      const out = [];
      for (let i = 0; i < ids.length; i++) {
        const el = wrapNode(ids[i]);
        if (el) out.push(el);
      }
      return out;
    }
    get cookie() { return getDocumentCookie(); }
    set cookie(v) { setDocumentCookie(v); }
    createElement(tagName) {
      const lower = String(tagName).toLowerCase();
      const id = B.domCreate(KIND_ELEMENT, NS_HTML, lower);
      B.domAdopt(this._id, id);
      if (lower === "template") {
        B.domAttach(id, 0);
      }
      return wrapNode(id);
    }
    createElementNS(nsUri, tagName) {
      let ns = NS_NONE;
      if (nsUri === "http://www.w3.org/1999/xhtml") ns = NS_HTML;
      else if (nsUri === "http://www.w3.org/2000/svg") ns = NS_SVG;
      else if (nsUri === "http://www.w3.org/1998/Math/MathML") ns = NS_MATHML;
      const id = B.domCreate(KIND_ELEMENT, ns, String(tagName));
      B.domAdopt(this._id, id);
      return wrapNode(id);
    }
    createTextNode(data) {
      const id = B.domCreate(KIND_TEXT, NS_NONE, String(data));
      B.domAdopt(this._id, id);
      return wrapNode(id);
    }
    createComment(data) {
      const id = B.domCreate(KIND_COMMENT, NS_NONE, String(data));
      B.domAdopt(this._id, id);
      return wrapNode(id);
    }
    createDocumentFragment() {
      const id = B.domCreate(KIND_FRAGMENT, NS_NONE, "");
      B.domAdopt(this._id, id);
      return wrapNode(id);
    }
    adoptNode(node) {
      if (!(node instanceof Node)) throw new TypeError("adoptNode expects a Node");
      if (B.domGet(node._id, GET_PARENT) > 0) B.domRemove(node._id);
      B.domAdopt(this._id, node._id);
      return node;
    }
    importNode(node, deep = false) {
      if (!(node instanceof Node)) throw new TypeError("importNode expects a Node");
      const cloned = node.cloneNode(Boolean(deep));
      B.domAdopt(this._id, cloned._id);
      return cloned;
    }
    getElementById(id) { return findById(this._id, String(id)); }
    getElementsByTagName(tag) { return findByTag(this._id, String(tag).toLowerCase(), []); }
    getElementsByClassName(cls) {
      const want = String(cls).trim().split(/\s+/).filter(Boolean);
      return want.length ? findByClass(this._id, want, []) : [];
    }
    querySelector(sel) { return findFirstMatching(this._id, String(sel), this._id); }
    querySelectorAll(sel) { return findAllMatching(this._id, String(sel), this._id, []); }
    write(...chunks) {
      const text = chunks.map(String).join("");
      if (activeParserDoc > 0 && activeParserDoc === this._id) {
        pendingDocWrites.push(text);
        stylesDirty = true;
      } else if (this.body) {
        this.body.insertAdjacentHTML("beforeend", text);
      }
    }
    writeln(...chunks) {
      this.write(...chunks, "\n");
    }
    open() { return this; }
    close() {}
  }

  function wrapNode(id) {
    if (!id || id <= 0) return null;
    const cached = B.wrapGet(id);
    if (cached) return cached;
    const kind = B.domGet(id, GET_KIND);
    let node;
    if (kind === KIND_ELEMENT) node = new HTMLElement(id);
    else if (kind === KIND_TEXT) node = new Text(id);
    else if (kind === KIND_COMMENT) node = new Comment(id);
    else if (kind === KIND_DOCUMENT) node = new Document(id);
    else if (kind === KIND_FRAGMENT) node = new DocumentFragment(id);
    else if (kind === KIND_SHADOW) node = new ShadowRoot(id);
    else if (kind === KIND_DOCTYPE) node = new DocumentType(id);
    else node = new Node(id);
    B.wrapSet(id, node);
    return node;
  }

  class DOMParser {
    parseFromString(str, _type) {
      const docId = B.htmlBegin("", HTML_FLAG_NO_SNIFF);
      const st = B.htmlFeed(docId, String(str), HTML_FEED_EOF);
      if (st !== HTML_STATUS_DONE) {
        B.htmlFree(docId);
        throw new Error("DOMParser.parseFromString: unexpected parser status " + st);
      }
      const quirks = B.htmlInfoQuirks(docId);
      B.htmlFree(docId);
      const doc = wrapNode(docId);
      doc._quirks = quirks;
      doc.readyState = "complete";
      return doc;
    }
  }

  // -------------------------------------------------------------------------
  // MutationObserver (backed by dom_watch / dom_record + checkpoint flush)
  // -------------------------------------------------------------------------

  const activeObservers = new Set();
  const watchedNodeCounts = new Map();

  class MutationObserver {
    constructor(callback) {
      if (typeof callback !== "function") throw new TypeError("MutationObserver requires a callback");
      this._callback = callback;
      this._targets = new Map();
      this._queue = [];
    }
    observe(target, options = {}) {
      if (!(target instanceof Node)) throw new TypeError("observe target must be a Node");
      const opts = {
        childList: Boolean(options.childList),
        attributes: Boolean(options.attributes || options.attributeOldValue || options.attributeFilter),
        characterData: Boolean(options.characterData || options.characterDataOldValue),
        subtree: Boolean(options.subtree),
        attributeOldValue: Boolean(options.attributeOldValue),
        characterDataOldValue: Boolean(options.characterDataOldValue),
        attributeFilter: Array.isArray(options.attributeFilter) ? options.attributeFilter.map(String) : null,
      };
      if (!this._targets.has(target._id)) {
        const prev = watchedNodeCounts.get(target._id) || 0;
        watchedNodeCounts.set(target._id, prev + 1);
        if (prev === 0) B.domWatch(target._id, true);
      }
      this._targets.set(target._id, opts);
      activeObservers.add(this);
    }
    disconnect() {
      for (const id of this._targets.keys()) {
        const next = (watchedNodeCounts.get(id) || 1) - 1;
        if (next <= 0) {
          watchedNodeCounts.delete(id);
          try { B.domWatch(id, false); } catch (_) {}
        } else {
          watchedNodeCounts.set(id, next);
        }
      }
      this._targets.clear();
      this._queue = [];
      activeObservers.delete(this);
    }
    takeRecords() {
      drainAllDomWatchQueues();
      const out = this._queue;
      this._queue = [];
      return out;
    }
  }

  function drainAllDomWatchQueues() {
    if (watchedNodeCounts.size === 0) return;
    for (const rootId of watchedNodeCounts.keys()) {
      let rawRecords;
      try { rawRecords = B.domPollRecords(rootId); } catch (_) { continue; }
      if (!rawRecords || rawRecords.length === 0) continue;
      for (const obs of activeObservers) {
        const opts = obs._targets.get(rootId);
        if (!opts) continue;
        for (const r of rawRecords) {
          const isSubtree = r.target !== rootId;
          if (isSubtree && !opts.subtree) continue;
          let type;
          if (r.attributeName !== null) {
            if (!opts.attributes) continue;
            if (opts.attributeFilter && !opts.attributeFilter.includes(r.attributeName)) continue;
            type = "attributes";
          } else if (r.added.length > 0 || r.removed.length > 0) {
            if (!opts.childList) continue;
            type = "childList";
          } else {
            if (!opts.characterData) continue;
            type = "characterData";
          }
          obs._queue.push({
            type,
            target: wrapNode(r.target),
            addedNodes: r.added.map(wrapNode),
            removedNodes: r.removed.map(wrapNode),
            previousSibling: wrapNode(r.previousSibling),
            nextSibling: wrapNode(r.nextSibling),
            attributeName: r.attributeName,
            oldValue:
              (type === "attributes" && opts.attributeOldValue) ||
              (type === "characterData" && opts.characterDataOldValue)
                ? r.oldValue
                : null,
          });
        }
      }
    }
  }

  let flushingMutations = false;
  function flushMutations() {
    if (flushingMutations || activeObservers.size === 0) return;
    flushingMutations = true;
    try {
      drainAllDomWatchQueues();
      for (const obs of Array.from(activeObservers)) {
        if (obs._queue.length > 0) {
          const batch = obs._queue;
          obs._queue = [];
          try {
            obs._callback.call(obs, batch, obs);
          } catch (err) {
            reportUncaughtError(err);
          }
        }
      }
    } finally {
      flushingMutations = false;
    }
  }
  B.setRoot("flushMutations", flushMutations);

  // -------------------------------------------------------------------------
  // Storage, Location, History, Navigator, Console, Fetch
  // -------------------------------------------------------------------------

  class Storage {
    constructor(kind) {
      this._kind = kind;
      this._origins = new Map();
    }
    _currentMap() {
      const origin = currentUrl.origin;
      let m = this._origins.get(origin);
      if (!m) { m = new Map(); this._origins.set(origin, m); }
      return m;
    }
    _syncFromHost() {
      if (!BOOT.hasHost) return;
      const raw = B.hostStorage(JSON.stringify({ op: "dump", kind: this._kind }));
      if (raw !== null) {
        try {
          const obj = JSON.parse(raw);
          const m = this._currentMap();
          m.clear();
          for (const k of Object.keys(obj)) m.set(k, String(obj[k]));
        } catch (_) {}
      }
    }
    get length() { this._syncFromHost(); return this._currentMap().size; }
    key(n) {
      this._syncFromHost();
      const keys = Array.from(this._currentMap().keys());
      return n >= 0 && n < keys.length ? keys[n] : null;
    }
    getItem(k) {
      this._syncFromHost();
      const m = this._currentMap();
      const key = String(k);
      return m.has(key) ? m.get(key) : null;
    }
    setItem(k, v) {
      const key = String(k);
      const val = String(v);
      if (BOOT.hasHost) {
        B.hostStorage(JSON.stringify({ op: "set", kind: this._kind, key, value: val }));
      }
      this._currentMap().set(key, val);
    }
    removeItem(k) {
      const key = String(k);
      this._currentMap().delete(key);
      if (BOOT.hasHost) {
        B.hostStorage(JSON.stringify({ op: "remove", kind: this._kind, key }));
      }
    }
    clear() {
      this._currentMap().clear();
      if (BOOT.hasHost) {
        B.hostStorage(JSON.stringify({ op: "clear", kind: this._kind }));
      }
    }
    _snapshot() {
      this._syncFromHost();
      const out = {};
      for (const [k, v] of this._currentMap().entries()) out[k] = v;
      return out;
    }
  }

  const localStorageObj = new Storage("local");
  const sessionStorageObj = new Storage("session");

  const historyStack = [{ state: null, url: currentUrl.href }];
  let historyIndex = 0;

  function assertSameOriginHistory(nextUrl) {
    if (nextUrl.origin !== currentUrl.origin) {
      throw new DOMException(
        "Failed to execute history state change: cross-origin URL '" + nextUrl.href + "' blocked",
        "SecurityError"
      );
    }
  }

  const historyObj = {
    get length() { return historyStack.length; },
    get state() { return historyStack[historyIndex].state; },
    pushState(state, _title, url) {
      const nextUrl = url != null ? new URL(String(url), currentUrl.href) : new URL(currentUrl.href);
      assertSameOriginHistory(nextUrl);
      historyStack.splice(historyIndex + 1);
      historyStack.push({ state: structuredClone(state), url: nextUrl.href });
      historyIndex = historyStack.length - 1;
      currentUrl = nextUrl;
    },
    replaceState(state, _title, url) {
      const nextUrl = url != null ? new URL(String(url), currentUrl.href) : new URL(currentUrl.href);
      assertSameOriginHistory(nextUrl);
      historyStack[historyIndex] = { state: structuredClone(state), url: nextUrl.href };
      currentUrl = nextUrl;
    },
    go(delta = 0) {
      const next = historyIndex + (Number(delta) | 0);
      if (next >= 0 && next < historyStack.length) {
        historyIndex = next;
        currentUrl = new URL(historyStack[historyIndex].url);
      }
    },
    back() { this.go(-1); },
    forward() { this.go(1); },
  };

  function requestNavigation(rawUrl) {
    const target = new URL(String(rawUrl), currentUrl.href);
    const sameWithoutHash =
      target.href.split("#")[0] === currentUrl.href.split("#")[0] &&
      target.hash !== currentUrl.hash;
    if (sameWithoutHash) {
      currentUrl.hash = target.hash;
      G.dispatchEvent(new Event("hashchange", { bubbles: false }));
      return;
    }
    if (BOOT.hasHost) {
      B.hostNavigate(target.href);
    } else {
      currentUrl = target;
    }
  }

  const locationObj = {
    get href() { return currentUrl.href; },
    set href(v) { requestNavigation(v); },
    get protocol() { return currentUrl.protocol; },
    set protocol(v) {
      const next = new URL(currentUrl.href);
      next.protocol = String(v).endsWith(":") ? String(v) : String(v) + ":";
      requestNavigation(next.href);
    },
    get host() { return currentUrl.host; },
    set host(v) {
      const next = new URL(currentUrl.href);
      next.host = String(v);
      requestNavigation(next.href);
    },
    get hostname() { return currentUrl.hostname; },
    set hostname(v) {
      const next = new URL(currentUrl.href);
      next.hostname = String(v);
      requestNavigation(next.href);
    },
    get port() { return currentUrl.port; },
    set port(v) {
      const next = new URL(currentUrl.href);
      next.port = String(v);
      requestNavigation(next.href);
    },
    get pathname() { return currentUrl.pathname; },
    set pathname(v) {
      const next = new URL(currentUrl.href);
      const s = String(v);
      next.pathname = s.startsWith("/") ? s : "/" + s;
      requestNavigation(next.href);
    },
    get search() { return currentUrl.search; },
    set search(v) {
      const next = new URL(currentUrl.href);
      next.search = String(v);
      requestNavigation(next.href);
    },
    get hash() { return currentUrl.hash; },
    set hash(v) {
      const next = new URL(currentUrl.href);
      const s = String(v);
      next.hash = s && !s.startsWith("#") ? "#" + s : s;
      requestNavigation(next.href);
    },
    get origin() { return currentUrl.origin; },
    assign(v) { requestNavigation(v); },
    replace(v) { requestNavigation(v); },
    reload() { requestNavigation(currentUrl.href); },
    toString() { return currentUrl.href; },
  };

  const navigatorObj = {
    userAgent: BOOT.userAgent,
    language: "en-US",
    languages: ["en-US", "en"],
    platform: "Linux x86_64",
    cookieEnabled: true,
    onLine: true,
    hardwareConcurrency: 4,
  };

  function formatConsoleArgs(args) {
    return args.map((a) => {
      if (typeof a === "string") return a;
      if (a instanceof Error) return a.stack || (a.name + ": " + a.message);
      try { return JSON.stringify(a); } catch (_) { return String(a); }
    }).join(" ");
  }

  const consoleObj = {
    log(...args) { B.hostConsole("log", formatConsoleArgs(args)); },
    info(...args) { B.hostConsole("info", formatConsoleArgs(args)); },
    warn(...args) { B.hostConsole("warn", formatConsoleArgs(args)); },
    error(...args) { B.hostConsole("error", formatConsoleArgs(args)); },
    debug(...args) { B.hostConsole("debug", formatConsoleArgs(args)); },
    assert(cond, ...args) {
      if (!cond) B.hostConsole("error", "Assertion failed: " + formatConsoleArgs(args));
    },
  };

  class Headers {
    constructor(init) {
      this._map = new Map();
      if (init instanceof Headers) {
        for (const [k, v] of init._map.entries()) this._map.set(k, v);
      } else if (Array.isArray(init)) {
        for (const [k, v] of init) this.append(k, v);
      } else if (init && typeof init === "object") {
        for (const k of Object.keys(init)) this.set(k, init[k]);
      }
    }
    get(name) { return this._map.get(String(name).toLowerCase()) || null; }
    has(name) { return this._map.has(String(name).toLowerCase()); }
    set(name, val) { this._map.set(String(name).toLowerCase(), String(val)); }
    append(name, val) {
      const k = String(name).toLowerCase();
      const prev = this._map.get(k);
      this._map.set(k, prev ? prev + ", " + String(val) : String(val));
    }
    delete(name) { this._map.delete(String(name).toLowerCase()); }
    forEach(cb, thisArg) { for (const [k, v] of this._map.entries()) cb.call(thisArg, v, k, this); }
    entries() { return this._map.entries(); }
    keys() { return this._map.keys(); }
    values() { return this._map.values(); }
    [Symbol.iterator]() { return this._map.entries(); }
    _toObject() {
      const o = {};
      for (const [k, v] of this._map.entries()) o[k] = v;
      return o;
    }
  }

  class Request {
    constructor(input, init = {}) {
      if (input instanceof Request) {
        this.url = input.url;
        this.method = init.method ? String(init.method).toUpperCase() : input.method;
        this.headers = new Headers(init.headers || input.headers);
        this.body = "body" in init ? init.body : input.body;
      } else {
        this.url = resolveUrlStr(String(input));
        this.method = init.method ? String(init.method).toUpperCase() : "GET";
        this.headers = new Headers(init.headers);
        this.body = "body" in init ? init.body : null;
      }
    }
  }

  class Response {
    constructor(body = "", init = {}) {
      this._body = body == null ? "" : String(body);
      this._bodyBase64 = init && typeof init.bodyBase64 === "string" ? init.bodyBase64 : null;
      this.status = init.status !== undefined ? Number(init.status) : 200;
      this.statusText = init.statusText !== undefined ? String(init.statusText) : "OK";
      this.headers = new Headers(init.headers);
      this.url = init.url ? String(init.url) : "";
      this.ok = this.status >= 200 && this.status < 300;
      this.bodyUsed = false;
    }
    async text() { this.bodyUsed = true; return this._body; }
    async json() { this.bodyUsed = true; return JSON.parse(this._body); }
    async arrayBuffer() {
      this.bodyUsed = true;
      if (this._bodyBase64 !== null) {
        return B.base64DecodeBytes(this._bodyBase64).buffer;
      }
      return B.utf8Encode(this._body).buffer;
    }
    clone() {
      return new Response(this._body, {
        status: this.status,
        statusText: this.statusText,
        headers: this.headers,
        url: this.url,
        bodyBase64: this._bodyBase64,
      });
    }
  }

  function resolveUrlStr(raw) {
    try { return new URL(String(raw), currentUrl.href).href; }
    catch (_) { return String(raw); }
  }

  function syncHostFetch(req) {
    const raw = B.hostFetch(JSON.stringify(req));
    return JSON.parse(raw);
  }

  function fetch(input, init = {}) {
    return new Promise((resolve, reject) => {
      try {
        const req = input instanceof Request ? input : new Request(input, init);
        const res = syncHostFetch({
          method: req.method,
          url: req.url,
          headers: req.headers._toObject(),
          body: req.body == null ? null : String(req.body),
        });
        if (res.error) {
          reject(new TypeError("fetch failed: " + res.error));
          return;
        }
        resolve(new Response(res.body || "", {
          status: res.status,
          statusText: res.statusText || "",
          headers: res.headers || {},
          url: res.url || req.url,
          bodyBase64: typeof res.bodyBase64 === "string" ? res.bodyBase64 : null,
        }));
      } catch (err) {
        reject(err);
      }
    });
  }

  // -------------------------------------------------------------------------
  // Streaming HTML Document Loader with Live <script> & document.write()
  // -------------------------------------------------------------------------

  const JS_MIME_TYPES = new Set([
    "",
    "text/javascript",
    "application/javascript",
    "application/x-javascript",
    "text/ecmascript",
    "application/ecmascript",
    "text/javascript1.0",
    "text/javascript1.1",
    "text/javascript1.2",
    "text/javascript1.3",
    "text/javascript1.4",
    "text/javascript1.5",
  ]);

  let inlineModuleSeq = 0;

  function fetchOrReadScriptSource(scriptEl) {
    const srcAttr = scriptEl.getAttribute("src");
    if (srcAttr !== null && srcAttr !== "") {
      if (!BOOT.hasHost) return null;
      const resolved = resolveUrlStr(srcAttr);
      try {
        const resp = syncHostFetch({ method: "GET", url: resolved, headers: {} });
        if (!resp || resp.error || resp.status >= 400) return null;
        return { spec: resolved, code: resp.body || "" };
      } catch (err) {
        consoleObj.error("Failed to fetch script " + resolved + ": " + String(err));
        return null;
      }
    }
    inlineModuleSeq += 1;
    return {
      spec: currentUrl.href + "#inline-module-" + inlineModuleSeq,
      code: scriptEl.textContent || "",
    };
  }

  function runScriptElement(doc, scriptEl) {
    const rawType = (scriptEl.getAttribute("type") || "").trim().toLowerCase().split(";")[0].trim();
    const isModule = rawType === "module";
    if (!isModule && !JS_MIME_TYPES.has(rawType)) return;
    const loaded = fetchOrReadScriptSource(scriptEl);
    if (!loaded || !loaded.code.trim()) return;
    const prevScript = doc.currentScript;
    doc.currentScript = isModule ? null : scriptEl;
    try {
      if (isModule) {
        B.evalModule(loaded.spec, loaded.code);
      } else {
        B.evalScript(loaded.code);
      }
    } catch (err) {
      reportUncaughtError(err);
    } finally {
      doc.currentScript = prevScript;
      B.drainMicrotasks();
      flushMutations();
    }
  }

  function loadHtmlDocument(html, urlStr) {
    if (urlStr) {
      currentUrl = new URL(String(urlStr), currentUrl.href);
      historyStack[historyIndex] = { state: null, url: currentUrl.href };
    }
    // Reset prior parser, observers, stylesheets, wrappers, and DOM tree cleanly.
    if (activeParserDoc > 0) {
      try { B.htmlFree(activeParserDoc); } catch (_) {}
      activeParserDoc = 0;
    }
    for (const obs of Array.from(activeObservers)) {
      obs.disconnect();
    }
    activeObservers.clear();
    watchedNodeCounts.clear();
    clearAuthorSheets();
    imgNaturalState.clear();
    cssImageAttempted.clear();
    decodedUrlCache.clear();
    lastImgSyncRevision = -1;
    viewportScrollX = 0;
    viewportScrollY = 0;
    B.layoutScroll(0, 0, 0);
    B.layoutInvalidate();
    B.wrapClear();
    if (currentDocument && currentDocument._id > 0) {
      try { B.domFree(currentDocument._id); } catch (_) {}
      currentDocument = null;
    }

    const docId = B.htmlBegin("", HTML_FLAG_SCRIPTING | HTML_FLAG_NO_SNIFF);
    const doc = wrapNode(docId);
    doc.readyState = "loading";
    currentDocument = doc;
    G.document = doc;
    B.setRoot("document", doc);
    activeParserDoc = docId;

    const deferredScripts = [];
    const asyncScripts = [];
    pendingDocWrites = [];

    let eofSent = false;
    let status = B.htmlFeed(docId, String(html), 0);
    while (status !== HTML_STATUS_DONE) {
      if (status === HTML_STATUS_PAUSED) {
        const pausedId = B.htmlInfoPause(docId);
        const scriptEl = wrapNode(pausedId);
        if (scriptEl && scriptEl.nodeType === KIND_ELEMENT && scriptEl.localName === "script") {
          const rawType = (scriptEl.getAttribute("type") || "").trim().toLowerCase().split(";")[0].trim();
          const isModule = rawType === "module";
          const hasSrc = scriptEl.hasAttribute("src");
          if (isModule) {
            if (scriptEl.hasAttribute("async")) asyncScripts.push(scriptEl);
            else deferredScripts.push(scriptEl);
          } else if (hasSrc && scriptEl.hasAttribute("async")) {
            asyncScripts.push(scriptEl);
          } else if (hasSrc && scriptEl.hasAttribute("defer")) {
            deferredScripts.push(scriptEl);
          } else {
            runScriptElement(doc, scriptEl);
          }
        }
        if (pendingDocWrites.length > 0) {
          const written = pendingDocWrites.join("");
          pendingDocWrites = [];
          status = B.htmlFeed(docId, written, HTML_FEED_DOC_WRITE);
        } else {
          status = B.htmlFeed(docId, "", eofSent ? HTML_FEED_EOF : 0);
        }
      } else if (status === HTML_STATUS_NEED_MORE) {
        if (eofSent) {
          B.htmlFree(docId);
          activeParserDoc = 0;
          throw new Error("loadHtmlDocument: parser requested more input after EOF");
        }
        eofSent = true;
        status = B.htmlFeed(docId, "", HTML_FEED_EOF);
      } else {
        B.htmlFree(docId);
        activeParserDoc = 0;
        throw new Error("loadHtmlDocument: unexpected HTML parser status " + status);
      }
    }

    doc._quirks = B.htmlInfoQuirks(docId);
    B.htmlFree(docId);
    activeParserDoc = 0;

    // Apply stylesheets before running defer/module scripts & DOMContentLoaded.
    stylesDirty = true;
    syncDocumentStyles(docId);

    doc.readyState = "interactive";
    for (const s of deferredScripts) runScriptElement(doc, s);
    doc.dispatchEvent(new Event("DOMContentLoaded", { bubbles: true }));
    B.drainMicrotasks();
    flushMutations();

    for (const s of asyncScripts) runScriptElement(doc, s);
    doc.readyState = "complete";
    G.dispatchEvent(new Event("load", { bubbles: false }));
    B.drainMicrotasks();
    flushMutations();
    return doc;
  }

  // Initialize default blank document (`about:blank`).
  loadHtmlDocument("<!doctype html><html><head></head><body></body></html>", BOOT.url);

  // -------------------------------------------------------------------------
  // Install Web Platform Globals on `window` / `globalThis`
  // -------------------------------------------------------------------------

  const globals = {
    window: G,
    self: G,
    DOMException,
    btoa,
    atob,
    TextEncoder,
    TextDecoder,
    structuredClone,
    URL,
    URLSearchParams,
    Event,
    CustomEvent,
    ErrorEvent,
    EventTarget,
    AbortSignal,
    AbortController,
    Headers,
    Request,
    Response,
    fetch,
    Node,
    CharacterData,
    Text,
    Comment,
    DocumentType,
    DocumentFragment,
    ShadowRoot,
    Element,
    HTMLElement,
    Document,
    DOMTokenList,
    DOMRectReadOnly,
    DOMRect,
    DOMParser,
    MutationObserver,
    Storage,
    localStorage: localStorageObj,
    sessionStorage: sessionStorageObj,
    history: historyObj,
    navigator: navigatorObj,
    console: consoleObj,
    performance: { now: () => B.perfNow() },
    crypto: {
      getRandomValues(arr) {
        if (!arr || typeof arr.byteLength !== "number") {
          throw new TypeError("getRandomValues expects a TypedArray");
        }
        const bytes = B.randomBytes(arr.byteLength);
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength).set(bytes);
        return arr;
      },
    },
    getComputedStyle(el, pseudo) {
      return createComputedStyleProxy(el, pseudo);
    },
    scrollTo(xOrOpts, y) {
      if (!currentDocument) return;
      ensureLayout(currentDocument._id);
      const [nx, ny] = parseScrollArgs(xOrOpts, y, viewportScrollX, viewportScrollY, false);
      setViewportScroll(nx, ny);
    },
    scroll(xOrOpts, y) { G.scrollTo(xOrOpts, y); },
    scrollBy(xOrOpts, y) {
      if (!currentDocument) return;
      ensureLayout(currentDocument._id);
      const [nx, ny] = parseScrollArgs(xOrOpts, y, viewportScrollX, viewportScrollY, true);
      setViewportScroll(nx, ny);
    },
    innerWidth: BOOT.viewportW,
    innerHeight: BOOT.viewportH,
    devicePixelRatio: 1,
  };

  for (const k of Object.keys(globals)) {
    G[k] = globals[k];
  }

  for (const [name, isY] of [["scrollX", false], ["pageXOffset", false], ["scrollY", true], ["pageYOffset", true]]) {
    Object.defineProperty(G, name, {
      get() {
        if (!currentDocument) return 0;
        ensureLayout(currentDocument._id);
        return isY ? viewportScrollY : viewportScrollX;
      },
      enumerable: true,
      configurable: true,
    });
  }

  // Define `window.location` as a non-configurable accessor so assigning
  // `window.location = '/next'` navigates instead of clobbering `location`.
  Object.defineProperty(G, "location", {
    get() { return locationObj; },
    set(v) { requestNavigation(v); },
    enumerable: true,
    configurable: false,
  });

  // Internal controller used by `websho` CLI, WebSocket server, and test runners.
  const controller = Object.freeze({
    loadHtml(html, url) {
      loadHtmlDocument(html, url);
      return JSON.stringify({
        url: currentUrl.href,
        title: currentDocument ? currentDocument.title : "",
      });
    },
    getHtml(selector) {
      if (!currentDocument) return "";
      if (selector) {
        const el = currentDocument.querySelector(String(selector));
        return el ? el.outerHTML : "";
      }
      return B.domRead(currentDocument._id, READ_HTML);
    },
    getTestTree() {
      return currentDocument ? B.domRead(currentDocument._id, READ_TEST_TREE) : "";
    },
    querySelector(selector, all) {
      if (!currentDocument) return JSON.stringify([]);
      const list = all
        ? currentDocument.querySelectorAll(String(selector))
        : [currentDocument.querySelector(String(selector))].filter(Boolean);
      return JSON.stringify(list.map((el) => ({
        tag: el.localName,
        id: el.id,
        className: el.className,
        text: el.textContent,
        outerHTML: el.outerHTML,
      })));
    },
    getComputedStyle(selector, prop) {
      if (!currentDocument) return "";
      const el = currentDocument.querySelector(String(selector));
      if (!el) return "";
      return G.getComputedStyle(el).getPropertyValue(String(prop));
    },
    click(selector) {
      if (!currentDocument) return false;
      const el = currentDocument.querySelector(String(selector));
      if (!el) return false;
      el.click();
      B.drainMicrotasks();
      flushMutations();
      return true;
    },
    getCookies() { return getDocumentCookie(); },
    getLocalStorage() { return JSON.stringify(localStorageObj._snapshot()); },
    getConsoleLogs() { return JSON.stringify(B.getConsoleLogs()); },
    clearConsoleLogs() { B.clearConsoleLogs(); },
    preparePaint(optsJson) {
      if (!currentDocument) throw new Error("no active document");
      const opts = typeof optsJson === "string" && optsJson ? JSON.parse(optsJson) : (optsJson || {});
      const hasOwn = Object.prototype.hasOwnProperty;
      const selector = hasOwn.call(opts, "selector") && opts.selector ? String(opts.selector) : "";
      const fullPage = hasOwn.call(opts, "fullPage") && Boolean(opts.fullPage);
      ensureLayout(currentDocument._id);
      const sx = viewportScrollX;
      const sy = viewportScrollY;
      const rawSize = B.layoutPageSize();
      const pageW = Math.max(rawSize[0], BOOT.viewportW);
      const pageH = Math.max(rawSize[1], BOOT.viewportH);

      if (selector) {
        const el = currentDocument.querySelector(selector);
        if (!el) throw new Error("screenshot selector not found: " + selector);
        // Reset scroll to (0, 0) so canvas background covers elements scrolled
        // above or left of the viewport, then restore exact unrounded scroll.
        if (sx !== 0 || sy !== 0) B.layoutScroll(0, 0, 0);
        try {
          const rect = el.getBoundingClientRect();
          if (rect.width <= 0 || rect.height <= 0) {
            throw new Error("screenshot target has zero size: " + selector);
          }
          B.hostSubmitPaint(pageW, pageH);
          return JSON.stringify({
            pageW,
            pageH,
            viewportW: BOOT.viewportW,
            viewportH: BOOT.viewportH,
            clip: { x: rect.x, y: rect.y, w: rect.width, h: rect.height },
          });
        } finally {
          if (sx !== 0 || sy !== 0) {
            B.layoutScroll(0, sx, sy);
            viewportScrollX = sx;
            viewportScrollY = sy;
          }
        }
      }

      if (fullPage) {
        if (sx !== 0 || sy !== 0) B.layoutScroll(0, 0, 0);
        try {
          B.hostSubmitPaint(pageW, pageH);
        } finally {
          if (sx !== 0 || sy !== 0) {
            B.layoutScroll(0, sx, sy);
            viewportScrollX = sx;
            viewportScrollY = sy;
          }
        }
      } else {
        B.hostSubmitPaint(pageW, pageH);
      }
      return JSON.stringify({
        pageW,
        pageH,
        viewportW: BOOT.viewportW,
        viewportH: BOOT.viewportH,
      });
    },
    evalJson(expr) {
      const val = B.evalScript(String(expr));
      B.drainMicrotasks();
      flushMutations();
      if (val === undefined) return JSON.stringify({ ok: true, value: "undefined" });
      if (typeof val === "string") return JSON.stringify({ ok: true, value: val });
      try { return JSON.stringify({ ok: true, value: JSON.stringify(val) }); }
      catch (_) { return JSON.stringify({ ok: true, value: String(val) }); }
    },
  });

  Object.defineProperty(G, "__websho", {
    value: controller,
    writable: false,
    enumerable: false,
    configurable: false,
  });
  B.setRoot("controller", controller);
});
