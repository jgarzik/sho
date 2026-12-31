(function registerFsBuiltins(b, internal) {
  'use strict';
  const g = globalThis;
  const Buffer = g.Buffer;
  const pathPosix = internal.loadBuiltin('path/posix');

  // -------------------------------------------------------------------------
  // node:fs & node:fs/promises (directly over shoken OP_FS_* ring ops)
  // -------------------------------------------------------------------------
  function toPathStr(p) {
    if (typeof p === 'string') return p;
    if (Buffer.isBuffer(p)) return p.toString('utf8');
    if (p instanceof g.URL) return internal.loadBuiltin('url').fileURLToPath(p);
    return String(p);
  }

  class Stats {
    constructor(raw) {
      this.dev = raw.dev;
      this.ino = raw.ino;
      this.mode = raw.mode;
      this.nlink = raw.nlink;
      this.uid = raw.uid;
      this.gid = raw.gid;
      this.rdev = 0;
      this.size = raw.size;
      this.blksize = raw.blksize;
      this.blocks = raw.blocks;
      this.atimeMs = raw.atimeMs;
      this.mtimeMs = raw.mtimeMs;
      this.ctimeMs = raw.ctimeMs;
      this.birthtimeMs = raw.birthtimeMs;
    }
    get atime() {
      const d = new Date(this.atimeMs);
      Object.defineProperty(this, 'atime', { value: d, writable: true, enumerable: true, configurable: true });
      return d;
    }
    get mtime() {
      const d = new Date(this.mtimeMs);
      Object.defineProperty(this, 'mtime', { value: d, writable: true, enumerable: true, configurable: true });
      return d;
    }
    get ctime() {
      const d = new Date(this.ctimeMs);
      Object.defineProperty(this, 'ctime', { value: d, writable: true, enumerable: true, configurable: true });
      return d;
    }
    get birthtime() {
      const d = new Date(this.birthtimeMs);
      Object.defineProperty(this, 'birthtime', { value: d, writable: true, enumerable: true, configurable: true });
      return d;
    }
    isFile() { return (this.mode & 0o170000) === 0o100000; }
    isDirectory() { return (this.mode & 0o170000) === 0o040000; }
    isSymbolicLink() { return (this.mode & 0o170000) === 0o120000; }
    isFIFO() { return (this.mode & 0o170000) === 0o010000; }
    isSocket() { return (this.mode & 0o170000) === 0o140000; }
    isBlockDevice() { return (this.mode & 0o170000) === 0o060000; }
    isCharacterDevice() { return (this.mode & 0o170000) === 0o020000; }
  }
  b.setNodeHook('statsProto', Stats.prototype);

  class Dirent {
    constructor(name, type, parentPath) {
      this.name = name;
      this._type = type; // Linux DT_* (4=dir, 8=reg, 10=lnk, 1=fifo, 12=sock)
      this.parentPath = parentPath;
      this.path = parentPath;
    }
    isFile() { return this._type === 8; }
    isDirectory() { return this._type === 4; }
    isSymbolicLink() { return this._type === 10; }
    isFIFO() { return this._type === 1; }
    isSocket() { return this._type === 12; }
    isBlockDevice() { return this._type === 6; }
    isCharacterDevice() { return this._type === 2; }
  }

  const abi = internal.manifest.abi;
  const fsConstants = {
    F_OK: 0, R_OK: 4, W_OK: 2, X_OK: 1,
    O_RDONLY: 0, O_WRONLY: 1, O_RDWR: 2,
    O_CREAT: 0o100, O_EXCL: 0o200, O_TRUNC: 0o1000, O_APPEND: 0o2000,
    O_DIRECTORY: 0o200000, O_NOFOLLOW: 0o400000,
    COPYFILE_EXCL: 1,
  };

  function readFileSync(p, opts) {
    const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : null);
    if (enc === 'utf8' || enc === 'utf-8') {
      return b.fsReadFileSync(toPathStr(p), enc);
    }
    const buf = b.fsReadFileSync(toPathStr(p));
    if (enc) return b.decodeBytes(buf, 0, buf.length, enc);
    return buf;
  }

  function writeFileSync(p, data, opts) {
    const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : 'utf8');
    const flag = (opts && typeof opts === 'object' && opts.flag) || 'w';
    const mode = (opts && typeof opts === 'object' && opts.mode) || 0o666;
    const payload = (typeof data === 'string' && enc !== 'utf8' && enc !== 'utf-8')
      ? b.encodeString(data, enc)
      : data;
    b.fsWriteFileSync(toPathStr(p), payload, flag, mode);
  }

  function appendFileSync(p, data, opts) {
    const o = typeof opts === 'string' ? { encoding: opts, flag: 'a' } : Object.assign({ flag: 'a' }, opts);
    writeFileSync(p, data, o);
  }

  function statSync(p, opts) {
    try {
      return b.fsStatSync(toPathStr(p), false);
    } catch (err) {
      if (opts && opts.throwIfNoEntry === false && err.code === 'ENOENT') return undefined;
      throw err;
    }
  }

  function lstatSync(p, opts) {
    try {
      return b.fsStatSync(toPathStr(p), true);
    } catch (err) {
      if (opts && opts.throwIfNoEntry === false && err.code === 'ENOENT') return undefined;
      throw err;
    }
  }

  function fstatSync(fd) {
    return b.fsFstatSync(fd);
  }

  function existsSync(p) {
    try { b.fsStatSync(toPathStr(p), false); return true; } catch (_) { return false; }
  }

  function accessSync(p, mode = fsConstants.F_OK) {
    const target = toPathStr(p);
    const st = b.fsStatSync(target, false);
    const req = mode | 0;
    if (req === 0) return;
    if ((req & fsConstants.W_OK) !== 0 && !b.fsIsDirWritable(target)) {
      const err = new Error(`EACCES: permission denied, access '${target}'`);
      err.code = 'EACCES';
      err.syscall = 'access';
      err.path = target;
      throw err;
    }
    const info = internal.getOsInfo();
    const uid = info && typeof info.uid === 'number' ? info.uid : -1;
    const gid = info && typeof info.gid === 'number' ? info.gid : -1;
    const perms = st.mode & 0o777;
    let effective;
    if (uid === 0) {
      // Root has read/write access (subject to capability rights checked above)
      // and execute access if any execute bit is set (or on directories).
      const isDir = (st.mode & 0o170000) === 0o040000;
      effective = 6 | (isDir || (perms & 0o111) !== 0 ? 1 : 0);
    } else if (st.uid === uid) {
      effective = (perms >> 6) & 7;
    } else if (st.gid === gid) {
      effective = (perms >> 3) & 7;
    } else {
      effective = perms & 7;
    }
    if ((req & fsConstants.R_OK) && !(effective & 4)
      || (req & fsConstants.W_OK) && !(effective & 2)
      || (req & fsConstants.X_OK) && !(effective & 1)) {
      const err = new Error(`EACCES: permission denied, access '${target}'`);
      err.code = 'EACCES';
      err.syscall = 'access';
      err.path = target;
      throw err;
    }
  }

  function mkdirSync(p, opts) {
    const target = toPathStr(p);
    const recursive = Boolean(opts && typeof opts === 'object' && opts.recursive);
    const mode = typeof opts === 'number' ? opts : ((opts && opts.mode) || 0o777);
    if (!recursive) {
      b.fsMkdirSync(target, mode);
      return undefined;
    }
    try {
      b.fsMkdirSync(target, mode);
      return pathPosix.resolve(target);
    } catch (err) {
      if (err && err.code === 'EEXIST') {
        const st = b.fsStatSync(target, false);
        if ((st.mode & 0o170000) === 0o040000) return undefined;
        throw err;
      }
      if (!err || err.code !== 'ENOENT') throw err;
    }
    const abs = pathPosix.resolve(target);
    // Walk up from `abs` until we hit an existing directory (or reach an
    // unpermitted/root ancestor) so `--allow-write <subdir>` never attempts
    // `mkdir` on ancestors outside the sandbox root.
    const toCreate = [];
    let cur = abs;
    while (true) {
      let exists = false;
      try {
        b.fsStatSync(cur, false);
        exists = true;
      } catch (err) {
        if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
          break;
        }
      }
      if (exists) break;
      toCreate.push(cur);
      const parent = pathPosix.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
    let firstCreated;
    for (let i = toCreate.length - 1; i >= 0; i--) {
      b.fsMkdirSync(toCreate[i], mode);
      if (!firstCreated) firstCreated = toCreate[i];
    }
    return firstCreated;
  }

  function readdirSync(p, opts) {
    const dir = toPathStr(p);
    const withTypes = Boolean(opts && typeof opts === 'object' && opts.withFileTypes);
    const recursive = Boolean(opts && typeof opts === 'object' && opts.recursive);
    if (!withTypes && !recursive) {
      return b.fsReaddirSync(dir, false);
    }
    const raw = b.fsReaddirSync(dir, true);
    raw.sort((a, b2) => (a.name < b2.name ? -1 : a.name > b2.name ? 1 : 0));
    const out = [];
    for (const entry of raw) {
      if (withTypes) out.push(new Dirent(entry.name, entry.type, dir));
      else out.push(entry.name);
      if (recursive && entry.type === 4) {
        const subDir = pathPosix.join(dir, entry.name);
        const sub = readdirSync(subDir, opts);
        for (const s of sub) {
          if (withTypes) out.push(s);
          else out.push(pathPosix.join(entry.name, s));
        }
      }
    }
    return out;
  }

  function unlinkSync(p) { b.fsUnlinkSync(toPathStr(p), false); }
  function rmdirSync(p, opts) {
    if (opts && opts.recursive) return rmSync(p, { recursive: true });
    b.fsUnlinkSync(toPathStr(p), true);
  }
  function rmSync(p, opts = {}) {
    const target = toPathStr(p);
    try {
      b.fsUnlinkSync(target, false);
      return;
    } catch (err) {
      if (opts.force && err.code === 'ENOENT') return;
      if (err.code !== 'EISDIR') throw err;
    }
    if (!opts.recursive) {
      b.fsUnlinkSync(target, true);
      return;
    }
    const prefix = target === '/' ? '/' : (target.endsWith('/') ? target : target + '/');
    for (const entry of b.fsReaddirSync(target)) {
      const child = prefix + entry.name;
      if (entry.type === 4 || entry.type === 0) {
        rmSync(child, opts);
      } else {
        b.fsUnlinkSync(child, false);
      }
    }
    b.fsUnlinkSync(target, true);
  }
  function renameSync(oldP, newP) { b.fsRenameSync(toPathStr(oldP), toPathStr(newP)); }
  function copyFileSync(src, dst, mode = 0) {
    const dstPath = toPathStr(dst);
    if ((mode & fsConstants.COPYFILE_EXCL) && existsSync(dstPath)) {
      const err = new Error(`EEXIST: file already exists, copyfile '${dstPath}'`);
      err.code = 'EEXIST';
      throw err;
    }
    const bytes = b.fsReadFileSync(toPathStr(src));
    b.fsWriteFileSync(dstPath, bytes, 'w', 0o666);
  }
  function cpSync(src, dst, opts = {}) {
    const s = toPathStr(src), d = toPathStr(dst);
    const st = statSync(s);
    if (st.isDirectory()) {
      if (!opts.recursive) throw new Error('EISDIR: cannot copy directory without { recursive: true }');
      mkdirSync(d, { recursive: true });
      for (const name of readdirSync(s)) cpSync(pathPosix.join(s, name), pathPosix.join(d, name), opts);
    } else {
      copyFileSync(s, d);
    }
  }
  function truncateSync(p, len = 0) {
    const target = toPathStr(p);
    const old = b.fsReadFileSync(target);
    const next = Buffer.alloc(len);
    const copyLen = Math.min(old.length, len);
    for (let i = 0; i < copyLen; i++) next[i] = old[i];
    b.fsWriteFileSync(target, next, 'w', 0o666);
  }
  function mkdtempSync(prefix) {
    const suffix = Buffer.from(b.randomBytes(6)).toString('hex');
    const dir = String(prefix) + suffix;
    b.fsMkdirSync(dir, 0o700);
    return dir;
  }
  function realpathSync(p) {
    return b.fsRealpathSync(toPathStr(p));
  }
  function parseModeArg(mode) {
    let m;
    if (typeof mode === 'number') {
      m = mode;
    } else if (typeof mode === 'string') {
      if (!/^[0-7]+$/.test(mode)) {
        const err = new TypeError(`The argument 'mode' must be a 32-bit unsigned integer or an octal string. Received '${mode}'`);
        err.code = 'ERR_INVALID_ARG_VALUE';
        throw err;
      }
      m = parseInt(mode, 8);
    } else {
      const err = new TypeError('The "mode" argument must be of type integer or string');
      err.code = 'ERR_INVALID_ARG_TYPE';
      throw err;
    }
    if (!Number.isInteger(m) || m < 0 || m > 0xffffffff) {
      const err = new RangeError(`The value of "mode" is out of range. Received ${mode}`);
      err.code = 'ERR_OUT_OF_RANGE';
      throw err;
    }
    return m & 0o7777;
  }
  function toUnixTimespec(v, name) {
    let secs;
    if (v instanceof Date) {
      secs = v.getTime() / 1000;
    } else if (typeof v === 'number') {
      secs = v;
    } else if (typeof v === 'string' && v.trim() !== '') {
      secs = Number(v);
    } else {
      const err = new TypeError(`The "${name}" argument must be of type number, string, or an instance of Date`);
      err.code = 'ERR_INVALID_ARG_TYPE';
      throw err;
    }
    if (!Number.isFinite(secs)) {
      const err = new TypeError(`The "${name}" argument must be a finite number`);
      err.code = 'ERR_INVALID_ARG_VALUE';
      throw err;
    }
    let sec = Math.floor(secs);
    let nsec = Math.round((secs - sec) * 1e9);
    if (nsec >= 1e9) {
      sec += 1;
      nsec -= 1e9;
    } else if (nsec < 0) {
      sec -= 1;
      nsec += 1e9;
    }
    return [sec, nsec];
  }
  function symlinkSync(target, path, _type) {
    b.fsSymlinkSync(toPathStr(target), toPathStr(path));
  }
  function readlinkSync(p, opts) {
    const raw = b.fsReadlinkSync(toPathStr(p));
    const enc = typeof opts === 'string' ? opts : (opts && opts.encoding) || 'utf8';
    if (enc === 'buffer') return raw;
    return raw.toString(enc);
  }
  function linkSync(existingPath, newPath) {
    b.fsLinkSync(toPathStr(existingPath), toPathStr(newPath));
  }
  function utimesSync(p, atime, mtime) {
    const [aSec, aNs] = toUnixTimespec(atime, 'atime');
    const [mSec, mNs] = toUnixTimespec(mtime, 'mtime');
    b.fsUtimesSync(toPathStr(p), aSec, aNs, mSec, mNs, false);
  }
  function lutimesSync(p, atime, mtime) {
    const [aSec, aNs] = toUnixTimespec(atime, 'atime');
    const [mSec, mNs] = toUnixTimespec(mtime, 'mtime');
    b.fsUtimesSync(toPathStr(p), aSec, aNs, mSec, mNs, true);
  }
  function futimesSync(fd, atime, mtime) {
    const [aSec, aNs] = toUnixTimespec(atime, 'atime');
    const [mSec, mNs] = toUnixTimespec(mtime, 'mtime');
    b.fsUtimensSync(fd, null, aSec, aNs, mSec, mNs, false);
  }
  function chmodSync(p, mode) {
    b.fsChmodSync(toPathStr(p), parseModeArg(mode));
  }
  function fchmodSync(fd, mode) {
    b.fsFchmodSync(fd, parseModeArg(mode));
  }
  // Node exposes Linux flags, while the filesystem ring uses ABI bits.
  function openSync(p, flags = 'r', mode = 0o666) {
    if (typeof flags === 'number') {
      const access = flags & 3;
      if (access === 3) throw new RangeError('Invalid file access mode');
      let bits = access === 1 ? 0 : abi.FS_OPEN_READ;
      if (access !== 0) bits |= abi.FS_OPEN_WRITE;
      if (flags & fsConstants.O_CREAT) bits |= abi.FS_OPEN_CREATE;
      if (flags & fsConstants.O_TRUNC) bits |= abi.FS_OPEN_TRUNC;
      if (flags & fsConstants.O_APPEND) bits |= abi.FS_OPEN_APPEND;
      if (flags & fsConstants.O_EXCL) bits |= abi.FS_OPEN_EXCL;
      if (flags & fsConstants.O_DIRECTORY) bits |= abi.FS_OPEN_DIRECTORY;
      if (flags & fsConstants.O_NOFOLLOW) bits |= abi.FS_OPEN_NOFOLLOW;
      flags = bits;
    }
    return b.fsOpenSync(toPathStr(p), flags, mode);
  }
  function closeSync(fd) { b.fsCloseSync(fd); }
  function readSync(fd, buf, offset = 0, len = buf.length, pos = null) { return b.fsReadSync(fd, buf, offset, len, pos); }
  function writeSync(fd, buf, offset = 0, len, pos = null) {
    if (typeof buf === 'string') {
      const bytes = b.encodeString(buf, typeof len === 'string' ? len : 'utf8');
      return b.fsWriteSync(fd, bytes, 0, bytes.length, typeof offset === 'number' ? offset : null);
    }
    return b.fsWriteSync(fd, buf, offset, len, pos);
  }
  function fsyncSync(fd) { b.fsFsyncSync(fd, false); }
  function fdatasyncSync(fd) { b.fsFsyncSync(fd, true); }

  function createReadStream(p, opts = {}) {
    const encoding = typeof opts === 'string' ? opts : (opts.encoding || null);
    const highWaterMark = (opts && opts.highWaterMark) || 65536;
    const start = (opts && opts.start) || 0;
    const end = opts && opts.end !== undefined ? opts.end : Infinity;
    let fd = null;
    let pos = start;
    const { Readable } = internal.loadBuiltin('stream');
    const stream = new Readable({
      encoding,
      destroy(err, cb) {
        if (fd !== null) { try { b.fsCloseSync(fd); } catch (_) {} fd = null; }
        cb(err);
      },
    });
    stream.path = toPathStr(p);
    let readingAsync = false;
    stream._read = function _read() {
      if (readingAsync || stream.destroyed) return;
      if (fd === null) {
        try { fd = b.fsOpenSync(stream.path, 'r', 0o666); stream.emit('open', fd); }
        catch (err) { stream.destroy(err); return; }
      }
      if (pos > end) {
        const toClose = fd; fd = null;
        try { b.fsCloseSync(toClose); } catch (_) {}
        stream.push(null);
        return;
      }
      const chunkLen = Math.min(highWaterMark, end === Infinity ? highWaterMark : (end - pos + 1));
      readingAsync = true;
      b.fsReadAsync(fd, chunkLen, pos, (status, data, osErrno) => {
        readingAsync = false;
        if (status < 0) {
          stream.destroy(internal.makeRingError(status, 'read', osErrno));
          return;
        }
        if (status === 0) {
          const toClose = fd; fd = null;
          try { b.fsCloseSync(toClose); } catch (_) {}
          stream.push(null);
          return;
        }
        pos += status;
        stream.push(data);
        if (!stream._paused && !stream.destroyed && !stream._ended) {
          stream._read();
        }
      }, true);
    };
    return stream;
  }

  function createWriteStream(p, opts = {}) {
    const flags = (opts && opts.flags) || 'w';
    const mode = (opts && opts.mode) || 0o666;
    let fd = null;
    let openState = 'opening'; // 'opening' | 'open' | 'failed' | 'closed'
    let openErr = null;
    const waitOpen = [];

    const ensureOpen = (fn) => {
      if (openState === 'open') { fn(null); return; }
      if (openState === 'failed') { fn(openErr); return; }
      if (openState === 'closed') { fn(new Error('Write stream closed')); return; }
      waitOpen.push(fn);
    };

    const closeFd = () => {
      if (fd !== null) {
        const toClose = fd;
        fd = null;
        openState = 'closed';
        try { b.fsCloseSync(toClose); } catch (_) {}
      }
    };

    const { Writable } = internal.loadBuiltin('stream');
    const stream = new Writable({
      highWaterMark: (opts && opts.highWaterMark) || 65536,
      write(chunk, _enc, cb) {
        ensureOpen((err) => {
          if (err) { cb(err); return; }
          if (fd === null || openState !== 'open') {
            cb(new Error('Write stream closed'));
            return;
          }
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          let off = 0;
          const writeNext = () => {
            if (off >= buf.length) { cb(); return; }
            const slice = off === 0 ? buf : buf.subarray(off);
            b.fsWriteAsync(fd, slice, null, (status, osErrno) => {
              if (status < 0) {
                cb(internal.makeRingError(status, 'write', osErrno));
                return;
              }
              if (status === 0) {
                cb(internal.makeRingError(-10, 'write'));
                return;
              }
              off += status;
              writeNext();
            });
          };
          writeNext();
        });
      },
      final(cb) {
        ensureOpen((err) => {
          closeFd();
          cb(err || undefined);
        });
      },
      destroy(err, cb) {
        closeFd();
        cb(err);
      },
    });
    stream.close = function close(cb) {
      // Finalization owns the fd until all queued writes have drained.
      if (this.writableFinished || this.destroyed) {
        if (typeof cb === 'function') b.nextTick(cb);
        return;
      }
      if (typeof cb === 'function') this.once('close', cb);
      if (!this.writableEnded) this.end();
    };
    stream.path = toPathStr(p);
    g.process.nextTick(() => {
      if (stream.destroyed || openState !== 'opening') return;
      try {
        fd = openSync(stream.path, flags, mode);
        openState = 'open';
        const q = waitOpen.splice(0, waitOpen.length);
        stream.emit('open', fd);
        stream.emit('ready');
        for (const fn of q) fn(null);
      } catch (err) {
        openState = 'failed';
        openErr = err;
        const q = waitOpen.splice(0, waitOpen.length);
        for (const fn of q) fn(err);
        if (q.length === 0) stream.destroy(err);
      }
    });
    return stream;
  }

  class FileHandle {
    constructor(fd) { this.fd = fd; this._closed = false; }
    async read(buf, offset = 0, len = buf.length, pos = null) {
      const bytesRead = b.fsReadSync(this.fd, buf, offset, len, pos);
      return { bytesRead, buffer: buf };
    }
    async write(buf, offset = 0, len, pos = null) {
      const bytesWritten = writeSync(this.fd, buf, offset, len, pos);
      return { bytesWritten, buffer: buf };
    }
    async readFile(opts) {
      const chunks = [];
      const tmp = Buffer.alloc(65536);
      let pos = 0;
      while (true) {
        const n = b.fsReadSync(this.fd, tmp, 0, tmp.length, pos);
        if (n <= 0) break;
        chunks.push(Buffer.from(tmp.subarray(0, n)));
        pos += n;
      }
      const out = Buffer.concat(chunks);
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding);
      return enc ? out.toString(enc) : out;
    }
    async writeFile(data, opts) {
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding) || 'utf8';
      const bytes = typeof data === 'string' ? b.encodeString(data, enc) : data;
      b.fsWriteSync(this.fd, bytes, 0, bytes.length, 0);
    }
    async stat() { return fstatSync(this.fd); }
    async chmod(mode) { fchmodSync(this.fd, mode); }
    async utimes(atime, mtime) { futimesSync(this.fd, atime, mtime); }
    async sync() { fsyncSync(this.fd); }
    async datasync() { fdatasyncSync(this.fd); }
    async close() {
      if (!this._closed) { this._closed = true; b.fsCloseSync(this.fd); }
    }
  }

  const fsPromises = {
    constants: fsConstants,
    readFile: (p, opts) => new Promise((resolve, reject) => {
      const pathStr = toPathStr(p);
      const enc = typeof opts === 'string' ? opts : (opts && opts.encoding ? opts.encoding : null);
      const wantUtf8 = enc === 'utf8' || enc === 'utf-8';
      b.fsReadFileAsync(pathStr, wantUtf8, (status, data, osErrno) => {
        if (status < 0) {
          const err = internal.makeRingError(status, 'open', osErrno);
          err.path = pathStr;
          reject(err);
          return;
        }
        if (enc && !wantUtf8) {
          try {
            resolve(b.decodeBytes(data, 0, data.length, enc));
          } catch (err) {
            reject(err);
          }
        } else {
          resolve(data);
        }
      });
    }),
    writeFile: async (p, data, opts) => { writeFileSync(p, data, opts); },
    appendFile: async (p, data, opts) => { appendFileSync(p, data, opts); },
    stat: (p) => new Promise((resolve, reject) => {
      b.fsStatAsync(toPathStr(p), false, (status, raw, osErrno) => {
        if (status < 0) {
          reject(internal.makeRingError(status, 'stat', osErrno));
        } else {
          resolve(raw);
        }
      });
    }),
    lstat: (p) => new Promise((resolve, reject) => {
      b.fsStatAsync(toPathStr(p), true, (status, raw, osErrno) => {
        if (status < 0) {
          reject(internal.makeRingError(status, 'lstat', osErrno));
        } else {
          resolve(raw);
        }
      });
    }),
    access: async (p, mode) => { accessSync(p, mode); },
    readdir: async (p, opts) => readdirSync(p, opts),
    mkdir: async (p, opts) => mkdirSync(p, opts),
    rmdir: async (p, opts) => rmdirSync(p, opts),
    rm: async (p, opts) => rmSync(p, opts),
    unlink: async (p) => unlinkSync(p),
    rename: async (a, b2) => renameSync(a, b2),
    copyFile: async (s, d, m) => copyFileSync(s, d, m),
    cp: async (s, d, o) => cpSync(s, d, o),
    truncate: async (p, l) => truncateSync(p, l),
    realpath: async (p) => realpathSync(p),
    symlink: async (target, p, type) => { symlinkSync(target, p, type); },
    readlink: async (p, opts) => readlinkSync(p, opts),
    link: async (existingPath, newPath) => { linkSync(existingPath, newPath); },
    utimes: async (p, atime, mtime) => { utimesSync(p, atime, mtime); },
    lutimes: async (p, atime, mtime) => { lutimesSync(p, atime, mtime); },
    chmod: async (p, mode) => { chmodSync(p, mode); },
    mkdtemp: async (pre) => mkdtempSync(pre),
    open: async (p, flags = 'r', mode = 0o666) => new FileHandle(openSync(p, flags, mode)),
    opendir: async (p) => {
      const entries = readdirSync(p, { withFileTypes: true });
      let idx = 0;
      return {
        path: toPathStr(p),
        async read() { return idx < entries.length ? entries[idx++] : null; },
        readSync() { return idx < entries.length ? entries[idx++] : null; },
        async close() { idx = entries.length; },
        closeSync() { idx = entries.length; },
        async *[Symbol.asyncIterator]() { while (idx < entries.length) yield entries[idx++]; },
      };
    },
  };

  function wrapCb(asyncFn) {
    return function wrappedFsCb(...args) {
      const cb = args.pop();
      if (typeof cb !== 'function') throw new TypeError('Callback must be a function');
      asyncFn(...args).then((res) => cb(null, res), (err) => cb(err));
    };
  }

  const fsModule = {
    constants: fsConstants,
    Stats,
    Dirent,
    promises: fsPromises,
    readFileSync, writeFileSync, appendFileSync,
    statSync, lstatSync, fstatSync, existsSync, accessSync,
    readdirSync, mkdirSync, rmdirSync, rmSync, unlinkSync,
    renameSync, copyFileSync, cpSync, truncateSync, realpathSync, mkdtempSync,
    symlinkSync, readlinkSync, linkSync, utimesSync, lutimesSync, futimesSync, chmodSync, fchmodSync,
    openSync, closeSync, readSync, writeSync, fsyncSync, fdatasyncSync,
    createReadStream, createWriteStream,
    readFile: wrapCb(fsPromises.readFile),
    writeFile: wrapCb(fsPromises.writeFile),
    appendFile: wrapCb(fsPromises.appendFile),
    stat: wrapCb(fsPromises.stat),
    lstat: wrapCb(fsPromises.lstat),
    access: wrapCb(fsPromises.access),
    readdir: wrapCb(fsPromises.readdir),
    mkdir: wrapCb(fsPromises.mkdir),
    rmdir: wrapCb(fsPromises.rmdir),
    rm: wrapCb(fsPromises.rm),
    unlink: wrapCb(fsPromises.unlink),
    rename: wrapCb(fsPromises.rename),
    copyFile: wrapCb(fsPromises.copyFile),
    cp: wrapCb(fsPromises.cp),
    truncate: wrapCb(fsPromises.truncate),
    realpath: wrapCb(fsPromises.realpath),
    symlink: wrapCb(fsPromises.symlink),
    readlink: wrapCb(fsPromises.readlink),
    link: wrapCb(fsPromises.link),
    utimes: wrapCb(fsPromises.utimes),
    lutimes: wrapCb(fsPromises.lutimes),
    futimes: (fd, atime, mtime, cb) => g.process.nextTick(() => {
      try { futimesSync(fd, atime, mtime); cb(null); } catch (e) { cb(e); }
    }),
    chmod: wrapCb(fsPromises.chmod),
    fchmod: (fd, mode, cb) => g.process.nextTick(() => {
      try { fchmodSync(fd, mode); cb(null); } catch (e) { cb(e); }
    }),
    mkdtemp: wrapCb(fsPromises.mkdtemp),
    open: (p, flags, mode, cb) => {
      if (typeof flags === 'function') { cb = flags; flags = 'r'; mode = 0o666; }
      else if (typeof mode === 'function') { cb = mode; mode = 0o666; }
      g.process.nextTick(() => {
        try { cb(null, openSync(p, flags, mode)); } catch (e) { cb(e); }
      });
    },
    close: (fd, cb) => g.process.nextTick(() => {
      try { closeSync(fd); if (cb) cb(null); } catch (e) { if (cb) cb(e); }
    }),
    read: (fd, buf, offset, len, pos, cb) => g.process.nextTick(() => {
      try { const n = readSync(fd, buf, offset, len, pos); cb(null, n, buf); } catch (e) { cb(e); }
    }),
    write: (fd, buf, offset, len, pos, cb) => {
      if (typeof offset === 'function') { cb = offset; offset = 0; len = undefined; pos = null; }
      else if (typeof len === 'function') { cb = len; len = undefined; pos = null; }
      else if (typeof pos === 'function') { cb = pos; pos = null; }
      g.process.nextTick(() => {
        try { const n = writeSync(fd, buf, offset, len, pos); cb(null, n, buf); } catch (e) { cb(e); }
      });
    },
  };
  internal.registerBuiltin('constants', () => Object.assign(
    {}, fsConstants, internal.manifest.osErrno,
    internal.SIGNAL_TO_NUM
  ));
  internal.registerBuiltin('fs', () => fsModule);
  internal.registerBuiltin('fs/promises', () => fsPromises);
});
