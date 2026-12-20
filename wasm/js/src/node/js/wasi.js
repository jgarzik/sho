(function registerWasiModule(b, internal) {
  'use strict';

  const g = globalThis;

  // WASI Preview 1 error codes.
  const ERRNO_SUCCESS = 0;
  const ERRNO_ACCES = 2;
  const ERRNO_AGAIN = 6;
  const ERRNO_BADF = 8;
  const ERRNO_EXIST = 20;
  const ERRNO_FAULT = 21;
  const ERRNO_INVAL = 28;
  const ERRNO_IO = 29;
  const ERRNO_ISDIR = 31;
  const ERRNO_NAMETOOLONG = 37;
  const ERRNO_NOENT = 44;
  const ERRNO_NOSYS = 52;
  const ERRNO_NOTDIR = 54;
  const ERRNO_NOTEMPTY = 55;
  const ERRNO_PERM = 63;
  const ERRNO_SPIPE = 70;
  const ERRNO_NOTCAPABLE = 76;

  const FILETYPE_UNKNOWN = 0;
  const FILETYPE_CHARACTER_DEVICE = 2;
  const FILETYPE_DIRECTORY = 3;
  const FILETYPE_REGULAR_FILE = 4;
  const FILETYPE_SYMBOLIC_LINK = 7;

  const OFLAGS_CREAT = 1;
  const OFLAGS_DIRECTORY = 2;
  const OFLAGS_EXCL = 4;
  const OFLAGS_TRUNC = 8;
  const FDFLAGS_APPEND = 1;

  const RIGHT_FD_READ = 2n;
  const RIGHT_FD_SEEK = 4n;
  const RIGHT_FD_TELL = 32n;
  const RIGHT_FD_WRITE = 64n;
  const RIGHTS_ALL = (1n << 30n) - 1n;
  const RIGHTS_RO = 0x0826c0a6n;

  function errCodeToWasi(err) {
    const code = err && err.code;
    switch (code) {
      case 'ENOENT': return ERRNO_NOENT;
      case 'EACCES': return ERRNO_ACCES;
      case 'EPERM': return ERRNO_PERM;
      case 'EEXIST': return ERRNO_EXIST;
      case 'ENOTDIR': return ERRNO_NOTDIR;
      case 'EISDIR': return ERRNO_ISDIR;
      case 'ENOTEMPTY': return ERRNO_NOTEMPTY;
      case 'EINVAL': return ERRNO_INVAL;
      case 'EBADF': return ERRNO_BADF;
      case 'EAGAIN': return ERRNO_AGAIN;
      case 'ENAMETOOLONG': return ERRNO_NAMETOOLONG;
      default: return ERRNO_IO;
    }
  }

  function modeToFiletype(mode) {
    switch (mode & 0o170000) {
      case 0o010000:
      case 0o020000: return FILETYPE_CHARACTER_DEVICE;
      case 0o040000: return FILETYPE_DIRECTORY;
      case 0o100000: return FILETYPE_REGULAR_FILE;
      case 0o120000: return FILETYPE_SYMBOLIC_LINK;
      default: return FILETYPE_UNKNOWN;
    }
  }

  function dtypeToFiletype(dt) {
    switch (dt) {
      case 1:
      case 2: return FILETYPE_CHARACTER_DEVICE;
      case 4: return FILETYPE_DIRECTORY;
      case 8: return FILETYPE_REGULAR_FILE;
      case 10: return FILETYPE_SYMBOLIC_LINK;
      default: return FILETYPE_UNKNOWN;
    }
  }

  function resolveSubpath(baseHostDir, relPath) {
    if (!relPath || relPath.indexOf('\0') !== -1) return null;
    if (relPath.startsWith('/')) return null;
    const parts = relPath.split('/');
    const norm = [];
    for (let i = 0; i < parts.length; i++) {
      const seg = parts[i];
      if (seg === '' || seg === '.') continue;
      if (seg === '..') {
        if (norm.length === 0) return null;
        norm.pop();
      } else {
        norm.push(seg);
      }
    }
    const base = baseHostDir === '/' ? '' : baseHostDir.replace(/\/+$/, '');
    if (norm.length === 0) return baseHostDir;
    return base + '/' + norm.join('/');
  }

  function writeFilestat(dv, ptr, st) {
    const dev = BigInt(st.dev || 0);
    const ino = BigInt(st.ino || 0);
    const nlink = BigInt(st.nlink || 1);
    const size = BigInt(st.size || 0);
    const atim = BigInt(Math.max(0, Math.floor((st.atimeMs || 0) * 1e6)));
    const mtim = BigInt(Math.max(0, Math.floor((st.mtimeMs || 0) * 1e6)));
    const ctim = BigInt(Math.max(0, Math.floor((st.ctimeMs || 0) * 1e6)));
    dv.setBigUint64(ptr, dev, true);
    dv.setBigUint64(ptr + 8, ino, true);
    dv.setUint8(ptr + 16, modeToFiletype(st.mode || 0));
    dv.setBigUint64(ptr + 24, nlink, true);
    dv.setBigUint64(ptr + 32, size, true);
    dv.setBigUint64(ptr + 40, atim, true);
    dv.setBigUint64(ptr + 48, mtim, true);
    dv.setBigUint64(ptr + 56, ctim, true);
  }

  class WasiExit extends Error {
    constructor(code) {
      super(`WASI proc_exit(${code})`);
      this.exitCode = code;
    }
  }

  class WASI {
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('The "options" argument must be of type object');
      }
      const opts = options || {};
      const ver = opts.version === undefined ? 'preview1' : opts.version;
      if (ver !== 'preview1' && ver !== 'unstable') {
        throw new RangeError(`Unsupported WASI version: ${ver}`);
      }
      this._version = ver;
      this._args = Array.isArray(opts.args) ? opts.args.map(String) : [];
      const envObj = opts.env && typeof opts.env === 'object' ? opts.env : {};
      this._env = [];
      for (const [k, v] of Object.entries(envObj)) {
        if (v !== undefined) this._env.push(`${k}=${v}`);
      }
      this._returnOnExit = opts.returnOnExit !== false;
      this._started = false;
      this._memory = null;

      this._fds = new Map();
      this._fds.set(0, { kind: 'stdio', stdio: 0, filetype: FILETYPE_CHARACTER_DEVICE, fdflags: 0, rightsBase: RIGHT_FD_READ, rightsInh: 0n });
      this._fds.set(1, { kind: 'stdio', stdio: 1, filetype: FILETYPE_CHARACTER_DEVICE, fdflags: 0, rightsBase: RIGHT_FD_WRITE, rightsInh: 0n });
      this._fds.set(2, { kind: 'stdio', stdio: 2, filetype: FILETYPE_CHARACTER_DEVICE, fdflags: 0, rightsBase: RIGHT_FD_WRITE, rightsInh: 0n });
      this._nextFd = 3;

      if (opts.preopens && typeof opts.preopens === 'object') {
        for (const [guestPath, hostPath] of Object.entries(opts.preopens)) {
          const hp = String(hostPath);
          let writable = true;
          try { writable = Boolean(b.fsIsDirWritable(hp)); } catch (_) { writable = false; }
          const rights = writable ? RIGHTS_ALL : RIGHTS_RO;
          this._fds.set(this._nextFd++, {
            kind: 'dir',
            hostPath: hp,
            guestPath: String(guestPath),
            filetype: FILETYPE_DIRECTORY,
            fdflags: 0,
            rightsBase: rights,
            rightsInh: rights,
            preopen: true,
          });
        }
      }

      this.wasiImport = this._buildImports();
    }

    getImportObject() {
      return { wasi_snapshot_preview1: this.wasiImport };
    }

    _mem() {
      if (!this._memory) throw new Error('WASI memory not bound');
      const buf = this._memory.buffer;
      return { u8: new Uint8Array(buf), dv: new DataView(buf) };
    }

    _readStr(u8, ptr, len) {
      return b.decodeBytes(u8, ptr, len, 'utf8');
    }

    _allocFd() {
      let fd = this._nextFd;
      while (this._fds.has(fd)) fd++;
      this._nextFd = fd + 1;
      return fd;
    }

    _buildImports() {
      const self = this;

      const writeNulList = (items, ptrTable, bufPtr) => {
        const { u8, dv } = self._mem();
        let off = bufPtr;
        for (let i = 0; i < items.length; i++) {
          dv.setUint32(ptrTable + i * 4, off, true);
          const enc = b.encodeString(items[i], 'utf8');
          u8.set(enc, off);
          u8[off + enc.length] = 0;
          off += enc.length + 1;
        }
        return ERRNO_SUCCESS;
      };

      const totalNulBytes = (items) => {
        let total = 0;
        for (let i = 0; i < items.length; i++) total += b.byteLength(items[i], 'utf8') + 1;
        return total;
      };

      return {
        args_sizes_get(argcPtr, argvBufSizePtr) {
          const { dv } = self._mem();
          dv.setUint32(argcPtr, self._args.length, true);
          dv.setUint32(argvBufSizePtr, totalNulBytes(self._args), true);
          return ERRNO_SUCCESS;
        },
        args_get(argvPtr, argvBufPtr) {
          return writeNulList(self._args, argvPtr, argvBufPtr);
        },
        environ_sizes_get(countPtr, bufSizePtr) {
          const { dv } = self._mem();
          dv.setUint32(countPtr, self._env.length, true);
          dv.setUint32(bufSizePtr, totalNulBytes(self._env), true);
          return ERRNO_SUCCESS;
        },
        environ_get(envPtr, envBufPtr) {
          return writeNulList(self._env, envPtr, envBufPtr);
        },
        clock_res_get(id, resPtr) {
          if (id > 3) return ERRNO_INVAL;
          const { dv } = self._mem();
          dv.setBigUint64(resPtr, id === 0 ? 1000000n : 1n, true);
          return ERRNO_SUCCESS;
        },
        clock_time_get(id, _prec, timePtr) {
          const { dv } = self._mem();
          if (id === 0) {
            dv.setBigUint64(timePtr, BigInt(Date.now()) * 1000000n, true);
            return ERRNO_SUCCESS;
          }
          if (id === 1 || id === 2 || id === 3) {
            dv.setBigUint64(timePtr, BigInt(b.hrtimeNs()), true);
            return ERRNO_SUCCESS;
          }
          return ERRNO_INVAL;
        },
        random_get(bufPtr, bufLen) {
          const { u8 } = self._mem();
          if (bufLen === 0) return ERRNO_SUCCESS;
          try {
            const bytes = b.randomBytes(bufLen);
            u8.set(bytes, bufPtr);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        sched_yield() { return ERRNO_SUCCESS; },
        proc_exit(code) { throw new WasiExit(code | 0); },
        proc_raise() { return ERRNO_NOSYS; },
        fd_advise(fd) { return self._fds.has(fd) ? ERRNO_SUCCESS : ERRNO_BADF; },
        fd_allocate(fd) { return self._fds.has(fd) ? ERRNO_NOSYS : ERRNO_BADF; },
        fd_close(fd) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          self._fds.delete(fd);
          if (e.kind === 'file') {
            try { b.fsCloseSync(e.hostFd); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_datasync(fd) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind === 'file') {
            try { b.fsFsyncSync(e.hostFd, true); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_sync(fd) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind === 'file') {
            try { b.fsFsyncSync(e.hostFd, false); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_fdstat_get(fd, statPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          const { dv } = self._mem();
          dv.setUint8(statPtr, e.filetype);
          dv.setUint16(statPtr + 2, e.fdflags, true);
          dv.setBigUint64(statPtr + 8, e.rightsBase, true);
          dv.setBigUint64(statPtr + 16, e.rightsInh, true);
          return ERRNO_SUCCESS;
        },
        fd_fdstat_set_flags(fd, flags) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          e.fdflags = flags;
          return ERRNO_SUCCESS;
        },
        fd_fdstat_set_rights(fd, base, inh) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          const b64 = BigInt(base), i64 = BigInt(inh);
          if ((b64 & ~e.rightsBase) !== 0n || (i64 & ~e.rightsInh) !== 0n) return ERRNO_NOTCAPABLE;
          e.rightsBase = b64;
          e.rightsInh = i64;
          return ERRNO_SUCCESS;
        },
        fd_filestat_get(fd, bufPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          const { dv } = self._mem();
          if (e.kind === 'stdio') {
            for (let i = 0; i < 64; i++) dv.setUint8(bufPtr + i, 0);
            dv.setUint8(bufPtr + 16, FILETYPE_CHARACTER_DEVICE);
            return ERRNO_SUCCESS;
          }
          try {
            const st = e.kind === 'dir' ? b.fsStatSync(e.hostPath, false) : b.fsFstatSync(e.hostFd);
            writeFilestat(dv, bufPtr, st);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        fd_filestat_set_size() { return ERRNO_NOSYS; },
        fd_filestat_set_times() { return ERRNO_NOSYS; },
        fd_prestat_get(fd, bufPtr) {
          const e = self._fds.get(fd);
          if (!e || !e.preopen) return ERRNO_BADF;
          const { dv } = self._mem();
          dv.setUint8(bufPtr, 0);
          dv.setUint32(bufPtr + 4, b.byteLength(e.guestPath, 'utf8'), true);
          return ERRNO_SUCCESS;
        },
        fd_prestat_dir_name(fd, pathPtr, pathLen) {
          const e = self._fds.get(fd);
          if (!e || !e.preopen) return ERRNO_BADF;
          const { u8 } = self._mem();
          const enc = b.encodeString(e.guestPath, 'utf8');
          const n = Math.min(pathLen, enc.length);
          u8.set(enc.subarray(0, n), pathPtr);
          return ERRNO_SUCCESS;
        },
        fd_write(fd, iovsPtr, iovsLen, nwrittenPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_WRITE) === 0n) return ERRNO_NOTCAPABLE;
          const { u8, dv } = self._mem();
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            const slice = u8.subarray(ptr, ptr + len);
            if (e.kind === 'stdio') {
              b.writeStdio(e.stdio, slice);
              total += len;
            } else if (e.kind === 'file') {
              try {
                const pos = (e.fdflags & FDFLAGS_APPEND) ? null : e.offset;
                const n = b.fsWriteSync(e.hostFd, slice, 0, len, pos);
                if (pos !== null) e.offset += n;
                total += n;
              } catch (err) {
                return errCodeToWasi(err);
              }
            } else {
              return ERRNO_ISDIR;
            }
          }
          dv.setUint32(nwrittenPtr, total, true);
          return ERRNO_SUCCESS;
        },
        fd_pwrite(fd, iovsPtr, iovsLen, offset, nwrittenPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file') return ERRNO_SPIPE;
          if ((e.rightsBase & RIGHT_FD_WRITE) === 0n) return ERRNO_NOTCAPABLE;
          const { u8, dv } = self._mem();
          let pos = Number(offset);
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            try {
              const n = b.fsWriteSync(e.hostFd, u8.subarray(ptr, ptr + len), 0, len, pos);
              pos += n;
              total += n;
            } catch (err) {
              return errCodeToWasi(err);
            }
          }
          dv.setUint32(nwrittenPtr, total, true);
          return ERRNO_SUCCESS;
        },
        fd_read(fd, iovsPtr, iovsLen, nreadPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_READ) === 0n) return ERRNO_NOTCAPABLE;
          const { u8, dv } = self._mem();
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            if (e.kind === 'stdio' && e.stdio === 0) {
              const chunk = b.readStdinSync(len);
              if (chunk && chunk.length > 0) {
                u8.set(chunk, ptr);
                total += chunk.length;
              }
              break;
            } else if (e.kind === 'file') {
              try {
                const n = b.fsReadSync(e.hostFd, u8, ptr, len, e.offset);
                e.offset += n;
                total += n;
                if (n < len) break;
              } catch (err) {
                return errCodeToWasi(err);
              }
            } else {
              return ERRNO_ISDIR;
            }
          }
          dv.setUint32(nreadPtr, total, true);
          return ERRNO_SUCCESS;
        },
        fd_pread(fd, iovsPtr, iovsLen, offset, nreadPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file') return ERRNO_SPIPE;
          if ((e.rightsBase & RIGHT_FD_READ) === 0n) return ERRNO_NOTCAPABLE;
          const { u8, dv } = self._mem();
          let pos = Number(offset);
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            try {
              const n = b.fsReadSync(e.hostFd, u8, ptr, len, pos);
              pos += n;
              total += n;
              if (n < len) break;
            } catch (err) {
              return errCodeToWasi(err);
            }
          }
          dv.setUint32(nreadPtr, total, true);
          return ERRNO_SUCCESS;
        },
        fd_seek(fd, offset, whence, newOffPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file') return ERRNO_SPIPE;
          if ((e.rightsBase & (RIGHT_FD_SEEK | RIGHT_FD_TELL)) === 0n) return ERRNO_NOTCAPABLE;
          const off = Number(offset);
          let base = 0;
          if (whence === 0) base = 0;
          else if (whence === 1) base = e.offset;
          else if (whence === 2) {
            try { base = b.fsFstatSync(e.hostFd).size; } catch (err) { return errCodeToWasi(err); }
          } else return ERRNO_INVAL;
          const next = base + off;
          if (next < 0) return ERRNO_INVAL;
          e.offset = next;
          self._mem().dv.setBigUint64(newOffPtr, BigInt(next), true);
          return ERRNO_SUCCESS;
        },
        fd_tell(fd, offPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file') return ERRNO_SPIPE;
          self._mem().dv.setBigUint64(offPtr, BigInt(e.offset), true);
          return ERRNO_SUCCESS;
        },
        fd_readdir(fd, bufPtr, bufLen, cookie, bufusedPtr) {
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'dir') return ERRNO_NOTDIR;
          const { u8, dv } = self._mem();
          let entries;
          try { entries = b.fsReaddirSync(e.hostPath); } catch (err) { return errCodeToWasi(err); }
          let pos = 0;
          const startIdx = Number(cookie);
          for (let i = startIdx; i < entries.length && pos < bufLen; i++) {
            const ent = entries[i];
            const nameBytes = b.encodeString(ent.name, 'utf8');
            const hdr = new ArrayBuffer(24);
            const hdv = new DataView(hdr);
            hdv.setBigUint64(0, BigInt(i + 1), true);
            hdv.setBigUint64(8, 0n, true);
            hdv.setUint32(16, nameBytes.length, true);
            hdv.setUint8(20, dtypeToFiletype(ent.type));
            const h8 = new Uint8Array(hdr);
            const hTake = Math.min(24, bufLen - pos);
            u8.set(h8.subarray(0, hTake), bufPtr + pos);
            pos += hTake;
            if (pos < bufLen) {
              const nTake = Math.min(nameBytes.length, bufLen - pos);
              u8.set(nameBytes.subarray(0, nTake), bufPtr + pos);
              pos += nTake;
            }
          }
          dv.setUint32(bufusedPtr, pos, true);
          return ERRNO_SUCCESS;
        },
        fd_renumber(from, to) {
          if (!self._fds.has(from) || !self._fds.has(to)) return ERRNO_BADF;
          if (from === to) return ERRNO_SUCCESS;
          const old = self._fds.get(to);
          if (old && old.kind === 'file') { try { b.fsCloseSync(old.hostFd); } catch (_) {} }
          self._fds.set(to, self._fds.get(from));
          self._fds.delete(from);
          return ERRNO_SUCCESS;
        },
        path_open(fd, _dirflags, pathPtr, pathLen, oflags, rightsBase, rightsInh, fdflags, openedFdPtr) {
          const dir = self._fds.get(fd);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const { u8, dv } = self._mem();
          const rel = self._readStr(u8, pathPtr, pathLen);
          const full = resolveSubpath(dir.hostPath, rel);
          if (!full) return ERRNO_NOTCAPABLE;
          const rb = BigInt(rightsBase) & dir.rightsInh;
          const ri = BigInt(rightsInh) & dir.rightsInh;
          if ((oflags & OFLAGS_DIRECTORY) !== 0) {
            try {
              const st = b.fsStatSync(full, false);
              if ((st.mode & 0o170000) !== 0o040000) return ERRNO_NOTDIR;
              const newFd = self._allocFd();
              self._fds.set(newFd, {
                kind: 'dir',
                hostPath: full,
                filetype: FILETYPE_DIRECTORY,
                fdflags,
                rightsBase: rb,
                rightsInh: ri,
                preopen: false,
              });
              dv.setUint32(openedFdPtr, newFd, true);
              return ERRNO_SUCCESS;
            } catch (err) {
              return errCodeToWasi(err);
            }
          }
          const wantWrite = (rb & RIGHT_FD_WRITE) !== 0n || (oflags & (OFLAGS_CREAT | OFLAGS_TRUNC)) !== 0 || (fdflags & FDFLAGS_APPEND) !== 0;
          const wantRead = (rb & RIGHT_FD_READ) !== 0n || !wantWrite;
          let flagsStr;
          if (wantWrite && wantRead) {
            if ((oflags & OFLAGS_EXCL) !== 0) flagsStr = 'wx+';
            else if ((fdflags & FDFLAGS_APPEND) !== 0) flagsStr = 'a+';
            else if ((oflags & OFLAGS_TRUNC) !== 0 || (oflags & OFLAGS_CREAT) !== 0) flagsStr = 'w+';
            else flagsStr = 'r+';
          } else if (wantWrite) {
            if ((oflags & OFLAGS_EXCL) !== 0) flagsStr = 'wx';
            else if ((fdflags & FDFLAGS_APPEND) !== 0) flagsStr = 'a';
            else flagsStr = 'w';
          } else {
            flagsStr = 'r';
          }
          try {
            const hostFd = b.fsOpenSync(full, flagsStr, 0o666);
            const newFd = self._allocFd();
            self._fds.set(newFd, {
              kind: 'file',
              hostFd,
              filetype: FILETYPE_REGULAR_FILE,
              fdflags,
              rightsBase: rb,
              rightsInh: ri,
              offset: 0,
            });
            dv.setUint32(openedFdPtr, newFd, true);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_filestat_get(fd, flags, pathPtr, pathLen, bufPtr) {
          const dir = self._fds.get(fd);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const { u8, dv } = self._mem();
          const full = resolveSubpath(dir.hostPath, self._readStr(u8, pathPtr, pathLen));
          if (!full) return ERRNO_NOTCAPABLE;
          try {
            const st = b.fsStatSync(full, (flags & 1) === 0);
            writeFilestat(dv, bufPtr, st);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_filestat_set_times() { return ERRNO_NOSYS; },
        path_create_directory(fd, pathPtr, pathLen) {
          const dir = self._fds.get(fd);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const full = resolveSubpath(dir.hostPath, self._readStr(self._mem().u8, pathPtr, pathLen));
          if (!full) return ERRNO_NOTCAPABLE;
          try { b.fsMkdirSync(full, 0o777); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_remove_directory(fd, pathPtr, pathLen) {
          const dir = self._fds.get(fd);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const full = resolveSubpath(dir.hostPath, self._readStr(self._mem().u8, pathPtr, pathLen));
          if (!full) return ERRNO_NOTCAPABLE;
          try { b.fsUnlinkSync(full, true); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_unlink_file(fd, pathPtr, pathLen) {
          const dir = self._fds.get(fd);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const full = resolveSubpath(dir.hostPath, self._readStr(self._mem().u8, pathPtr, pathLen));
          if (!full) return ERRNO_NOTCAPABLE;
          try { b.fsUnlinkSync(full, false); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_rename(oldFd, oldPtr, oldLen, newFd, newPtr, newLen) {
          const d1 = self._fds.get(oldFd);
          const d2 = self._fds.get(newFd);
          if (!d1 || !d2) return ERRNO_BADF;
          if (d1.kind !== 'dir' || d2.kind !== 'dir') return ERRNO_NOTDIR;
          const { u8 } = self._mem();
          const p1 = resolveSubpath(d1.hostPath, self._readStr(u8, oldPtr, oldLen));
          const p2 = resolveSubpath(d2.hostPath, self._readStr(u8, newPtr, newLen));
          if (!p1 || !p2) return ERRNO_NOTCAPABLE;
          try { b.fsRenameSync(p1, p2); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_link() { return ERRNO_NOSYS; },
        path_symlink() { return ERRNO_NOSYS; },
        path_readlink() { return ERRNO_NOSYS; },
        poll_oneoff() { return ERRNO_NOSYS; },
        sock_accept() { return ERRNO_NOSYS; },
        sock_recv() { return ERRNO_NOSYS; },
        sock_send() { return ERRNO_NOSYS; },
        sock_shutdown() { return ERRNO_NOSYS; },
      };
    }

    start(instance) {
      if (this._started) throw new Error('WASI instance has already started');
      if (!instance || !instance.exports) {
        throw new TypeError('The "instance" argument must be an instance of WebAssembly.Instance');
      }
      const { memory, _start } = instance.exports;
      if (!(memory instanceof WebAssembly.Memory)) {
        throw new TypeError('WebAssembly.Instance must export a WebAssembly.Memory named "memory"');
      }
      if (typeof _start !== 'function') {
        throw new TypeError('WebAssembly.Instance must export a function named "_start"');
      }
      this._started = true;
      this._memory = memory;
      try {
        _start();
        return 0;
      } catch (err) {
        if (err instanceof WasiExit) {
          if (this._returnOnExit) return err.exitCode;
          g.process.exit(err.exitCode);
        }
        throw err;
      }
    }

    initialize(instance) {
      if (this._started) throw new Error('WASI instance has already started');
      if (!instance || !instance.exports) {
        throw new TypeError('The "instance" argument must be an instance of WebAssembly.Instance');
      }
      const { memory, _initialize } = instance.exports;
      if (!(memory instanceof WebAssembly.Memory)) {
        throw new TypeError('WebAssembly.Instance must export a WebAssembly.Memory named "memory"');
      }
      if (_initialize !== undefined && typeof _initialize !== 'function') {
        throw new TypeError('"_initialize" export must be a function');
      }
      this._started = true;
      this._memory = memory;
      if (typeof _initialize === 'function') _initialize();
    }
  }

  internal.registerBuiltin('wasi', () => ({ WASI }));
});
