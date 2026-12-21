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
  const ERRNO_LOOP = 32;
  const ERRNO_NAMETOOLONG = 37;
  const ERRNO_NOENT = 44;
  const ERRNO_NOSYS = 52;
  const ERRNO_NOTDIR = 54;
  const ERRNO_NOTEMPTY = 55;
  const ERRNO_NOTSUP = 58;
  const ERRNO_PERM = 63;
  const ERRNO_SPIPE = 70;
  const ERRNO_XDEV = 75;
  const ERRNO_NOTCAPABLE = 76;

  const FILETYPE_UNKNOWN = 0;
  const FILETYPE_CHARACTER_DEVICE = 2;
  const FILETYPE_DIRECTORY = 3;
  const FILETYPE_REGULAR_FILE = 4;
  const FILETYPE_SOCKET_STREAM = 6;
  const FILETYPE_SYMBOLIC_LINK = 7;

  const OFLAGS_CREAT = 1;
  const OFLAGS_DIRECTORY = 2;
  const OFLAGS_EXCL = 4;
  const OFLAGS_TRUNC = 8;

  const FDFLAGS_APPEND = 1 << 0;
  const FDFLAGS_DSYNC = 1 << 1;
  const FDFLAGS_RSYNC = 1 << 3;
  const FDFLAGS_SYNC = 1 << 4;

  const FSTFLAGS_ATIM = 1 << 0;
  const FSTFLAGS_ATIM_NOW = 1 << 1;
  const FSTFLAGS_MTIM = 1 << 2;
  const FSTFLAGS_MTIM_NOW = 1 << 3;

  const EVENTTYPE_CLOCK = 0;
  const EVENTTYPE_FD_READ = 1;
  const EVENTTYPE_FD_WRITE = 2;
  const SUBCLOCKFLAGS_ABSTIME = 1;
  const EVENTRWFLAGS_HANGUP = 1;

  // Kernel `OP_CLOCK_NOW`, `OP_FS_UTIMENS`, and `OP_FS_OPENAT` constants from Rust `sho-abi`.
  const abi = internal.manifest.abi;
  const CLOCK_REALTIME_NS = abi.CLOCK_REALTIME_NS;
  const CLOCK_MONOTONIC_NS = abi.CLOCK_MONOTONIC_NS;
  const CLOCK_REALTIME_RES = abi.CLOCK_REALTIME_RES;
  const CLOCK_MONOTONIC_RES = abi.CLOCK_MONOTONIC_RES;
  const FS_UTIME_NOW = BigInt(abi.FS_UTIME_NOW);
  const FS_UTIME_OMIT = BigInt(abi.FS_UTIME_OMIT);

  const FS_OPEN_READ = abi.FS_OPEN_READ;
  const FS_OPEN_WRITE = abi.FS_OPEN_WRITE;
  const FS_OPEN_CREATE = abi.FS_OPEN_CREATE;
  const FS_OPEN_TRUNC = abi.FS_OPEN_TRUNC;
  const FS_OPEN_APPEND = abi.FS_OPEN_APPEND;
  const FS_OPEN_EXCL = abi.FS_OPEN_EXCL;
  const FS_OPEN_DIRECTORY = abi.FS_OPEN_DIRECTORY;
  const FS_OPEN_NOFOLLOW = abi.FS_OPEN_NOFOLLOW;

  // WASI Preview 1 capability right bits.
  const RIGHT_FD_DATASYNC = 1n << 0n;
  const RIGHT_FD_READ = 1n << 1n;
  const RIGHT_FD_SEEK = 1n << 2n;
  const RIGHT_FD_FDSTAT_SET_FLAGS = 1n << 3n;
  const RIGHT_FD_SYNC = 1n << 4n;
  const RIGHT_FD_TELL = 1n << 5n;
  const RIGHT_FD_WRITE = 1n << 6n;
  const RIGHT_FD_ADVISE = 1n << 7n;
  const RIGHT_FD_ALLOCATE = 1n << 8n;
  const RIGHT_PATH_CREATE_DIRECTORY = 1n << 9n;
  const RIGHT_PATH_CREATE_FILE = 1n << 10n;
  const RIGHT_PATH_LINK_SOURCE = 1n << 11n;
  const RIGHT_PATH_LINK_TARGET = 1n << 12n;
  const RIGHT_PATH_OPEN = 1n << 13n;
  const RIGHT_FD_READDIR = 1n << 14n;
  const RIGHT_PATH_READLINK = 1n << 15n;
  const RIGHT_PATH_RENAME_SOURCE = 1n << 16n;
  const RIGHT_PATH_RENAME_TARGET = 1n << 17n;
  const RIGHT_PATH_FILESTAT_GET = 1n << 18n;
  const RIGHT_PATH_FILESTAT_SET_SIZE = 1n << 19n;
  const RIGHT_PATH_FILESTAT_SET_TIMES = 1n << 20n;
  const RIGHT_FD_FILESTAT_GET = 1n << 21n;
  const RIGHT_FD_FILESTAT_SET_SIZE = 1n << 22n;
  const RIGHT_FD_FILESTAT_SET_TIMES = 1n << 23n;
  const RIGHT_PATH_SYMLINK = 1n << 24n;
  const RIGHT_PATH_REMOVE_DIRECTORY = 1n << 25n;
  const RIGHT_PATH_UNLINK_FILE = 1n << 26n;
  const RIGHT_POLL_FD_READWRITE = 1n << 27n;

  const RIGHTS_ALL = (1n << 30n) - 1n;
  const RIGHTS_RO =
    RIGHT_FD_READ |
    RIGHT_FD_SEEK |
    RIGHT_FD_TELL |
    RIGHT_FD_ADVISE |
    RIGHT_PATH_OPEN |
    RIGHT_FD_READDIR |
    RIGHT_PATH_READLINK |
    RIGHT_PATH_FILESTAT_GET |
    RIGHT_FD_FILESTAT_GET |
    RIGHT_POLL_FD_READWRITE;

  const RIGHTS_STDIN = RIGHT_FD_READ | RIGHT_FD_FILESTAT_GET | RIGHT_POLL_FD_READWRITE;
  const RIGHTS_STDOUT = RIGHT_FD_WRITE | RIGHT_FD_FILESTAT_GET | RIGHT_POLL_FD_READWRITE;

  const MAX_SAFE_U64 = BigInt(Number.MAX_SAFE_INTEGER);
  const IO_POLL_HUP_MASK = (1 << 3) | (1 << 4);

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
      case 'ELOOP': return ERRNO_LOOP;
      case 'EXDEV': return ERRNO_NOTCAPABLE;
      default: return ERRNO_IO;
    }
  }

  function modeToFiletype(mode) {
    switch (mode & 0o170000) {
      case 0o010000: return FILETYPE_UNKNOWN; // FIFO/pipe (not a character device/TTY)
      case 0o020000: return FILETYPE_CHARACTER_DEVICE;
      case 0o040000: return FILETYPE_DIRECTORY;
      case 0o100000: return FILETYPE_REGULAR_FILE;
      case 0o120000: return FILETYPE_SYMBOLIC_LINK;
      case 0o140000: return FILETYPE_SOCKET_STREAM;
      default: return FILETYPE_UNKNOWN;
    }
  }

  function dtypeToFiletype(dt) {
    switch (dt) {
      case 1: return FILETYPE_UNKNOWN; // DT_FIFO
      case 2: return FILETYPE_CHARACTER_DEVICE;
      case 4: return FILETYPE_DIRECTORY;
      case 8: return FILETYPE_REGULAR_FILE;
      case 10: return FILETYPE_SYMBOLIC_LINK;
      case 12: return FILETYPE_SOCKET_STREAM;
      default: return FILETYPE_UNKNOWN;
    }
  }

  function checkRange(u8, ptr, len) {
    return ptr >= 0 && len >= 0 && ptr + len <= u8.length;
  }

  function validateRelPath(relPath) {
    if (!relPath || relPath.indexOf('\0') !== -1) return null;
    if (relPath.startsWith('/')) return null;
    return relPath;
  }

  function msToNsBigInt(ms) {
    const n = Number(ms);
    if (!Number.isFinite(n) || n <= 0) return 0n;
    const wholeMs = Math.floor(n);
    const fracNs = Math.floor((n - wholeMs) * 1e6);
    return BigInt(wholeMs) * 1000000n + BigInt(Math.max(0, fracNs));
  }

  function writeFilestat(u8, dv, ptr, st) {
    if (!checkRange(u8, ptr, 64)) return ERRNO_FAULT;
    const dev = BigInt(Math.max(0, Math.trunc(st.dev || 0)));
    const ino = BigInt(Math.max(0, Math.trunc(st.ino || 0)));
    const nlink = BigInt(Math.max(0, Math.trunc(st.nlink || 1)));
    const size = BigInt(Math.max(0, Math.trunc(st.size || 0)));
    const atim = msToNsBigInt(st.atimeMs || 0);
    const mtim = msToNsBigInt(st.mtimeMs || 0);
    const ctim = msToNsBigInt(st.ctimeMs || 0);
    dv.setBigUint64(ptr, dev, true);
    dv.setBigUint64(ptr + 8, ino, true);
    dv.setUint8(ptr + 16, modeToFiletype(st.mode || 0));
    dv.setUint8(ptr + 17, 0);
    dv.setUint16(ptr + 18, 0, true);
    dv.setUint32(ptr + 20, 0, true);
    dv.setBigUint64(ptr + 24, nlink, true);
    dv.setBigUint64(ptr + 32, size, true);
    dv.setBigUint64(ptr + 40, atim, true);
    dv.setBigUint64(ptr + 48, mtim, true);
    dv.setBigUint64(ptr + 56, ctim, true);
    return ERRNO_SUCCESS;
  }

  function decodeUtimensArgs(atimRaw, mtimRaw, fstFlags) {
    const atimSet = (fstFlags & FSTFLAGS_ATIM) !== 0;
    const atimNow = (fstFlags & FSTFLAGS_ATIM_NOW) !== 0;
    const mtimSet = (fstFlags & FSTFLAGS_MTIM) !== 0;
    const mtimNow = (fstFlags & FSTFLAGS_MTIM_NOW) !== 0;
    if ((atimSet && atimNow) || (mtimSet && mtimNow)) return null;
    const atim = BigInt.asUintN(64, BigInt(atimRaw));
    const mtim = BigInt.asUintN(64, BigInt(mtimRaw));
    const aSec = atimSet ? atim / 1000000000n : 0n;
    const aNs = atimNow ? FS_UTIME_NOW : (atimSet ? atim % 1000000000n : FS_UTIME_OMIT);
    const mSec = mtimSet ? mtim / 1000000000n : 0n;
    const mNs = mtimNow ? FS_UTIME_NOW : (mtimSet ? mtim % 1000000000n : FS_UTIME_OMIT);
    return [aSec, aNs, mSec, mNs];
  }

  function probeStdioEntry(optFd, defaultIdx, procHandle, baseRights, optName) {
    if (optFd !== undefined) {
      if (typeof optFd !== 'number' || !Number.isInteger(optFd) || optFd < 0) {
        throw new TypeError(`The "options.${optName}" property must be a non-negative integer`);
      }
      if (optFd !== defaultIdx) {
        let filetype = FILETYPE_REGULAR_FILE;
        try { filetype = modeToFiletype(b.fsFstatSync(optFd).mode || 0); } catch (_) {}
        let rights = baseRights;
        if (filetype === FILETYPE_REGULAR_FILE) rights |= RIGHT_FD_SEEK | RIGHT_FD_TELL;
        return {
          kind: 'file',
          hostFd: optFd,
          owned: false,
          filetype,
          fdflags: 0,
          rightsBase: rights,
          rightsInh: 0n,
          offset: 0,
        };
      }
    }
    let filetype = FILETYPE_UNKNOWN;
    if (procHandle > 0) {
      try { filetype = modeToFiletype(b.fsFstatSync(procHandle).mode || 0); } catch (_) {}
    }
    let rights = baseRights;
    if (filetype === FILETYPE_REGULAR_FILE) rights |= RIGHT_FD_SEEK | RIGHT_FD_TELL;
    return {
      kind: 'stdio',
      stdio: defaultIdx,
      hostFd: procHandle,
      owned: false,
      filetype,
      fdflags: 0,
      rightsBase: rights,
      rightsInh: 0n,
      offset: 0,
    };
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
      if (ver !== 'preview1') {
        throw new RangeError(`Unsupported WASI version: ${ver} (only "preview1" is supported)`);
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

      const stdioHandles = b.stdioHandles();
      this._fds = new Map();
      this._fds.set(0, probeStdioEntry(opts.stdin, 0, stdioHandles[0] || 0, RIGHTS_STDIN, 'stdin'));
      this._fds.set(1, probeStdioEntry(opts.stdout, 1, stdioHandles[1] || 0, RIGHTS_STDOUT, 'stdout'));
      this._fds.set(2, probeStdioEntry(opts.stderr, 2, stdioHandles[2] || 0, RIGHTS_STDOUT, 'stderr'));
      this._nextFd = 3;

      if (opts.preopens && typeof opts.preopens === 'object') {
        try {
          for (const [guestPath, hostPath] of Object.entries(opts.preopens)) {
            const hp = String(hostPath);
            // Open a kernel `CapResource::Dir` handle for each preopen so every
            // path operation executes directly beneath this handle under Linux
            // `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`.
            const hostFd = b.fsOpenDirSync(hp);
            let writable = true;
            try { writable = Boolean(b.fsIsDirWritable(hp)); } catch (_) { writable = false; }
            const rights = writable ? RIGHTS_ALL : RIGHTS_RO;
            this._fds.set(this._nextFd++, {
              kind: 'dir',
              hostFd,
              owned: true,
              guestPath: String(guestPath),
              filetype: FILETYPE_DIRECTORY,
              fdflags: 0,
              rightsBase: rights,
              rightsInh: rights,
              preopen: true,
            });
          }
        } catch (err) {
          this._closeOwnedFds();
          throw err;
        }
      }

      this.wasiImport = this._buildImports();
    }

    _closeOwnedFds() {
      for (const [fd, e] of Array.from(this._fds.entries())) {
        if (e.owned && e.hostFd > 0) {
          this._fds.delete(fd);
          try { b.fsCloseSync(e.hostFd); } catch (_) {}
        }
      }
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
      if (!checkRange(u8, ptr, len)) return null;
      return b.decodeBytes(u8, ptr, ptr + len, 'utf8');
    }

    _allocFd() {
      let fd = this._nextFd;
      while (this._fds.has(fd)) fd++;
      this._nextFd = fd + 1;
      return fd;
    }

    _buildImports() {
      const self = this;

      const writeNulList = (items, ptrTableRaw, bufPtrRaw) => {
        const ptrTable = ptrTableRaw >>> 0;
        const bufPtr = bufPtrRaw >>> 0;
        const { u8, dv } = self._mem();
        if (!checkRange(u8, ptrTable, items.length * 4)) return ERRNO_FAULT;
        let off = bufPtr;
        for (let i = 0; i < items.length; i++) {
          const enc = b.encodeString(items[i], 'utf8');
          if (!checkRange(u8, off, enc.length + 1)) return ERRNO_FAULT;
          dv.setUint32(ptrTable + i * 4, off, true);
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

      const syncIfNeeded = (e) => {
        if (e.kind === 'file' && e.filetype === FILETYPE_REGULAR_FILE && (e.fdflags & (FDFLAGS_SYNC | FDFLAGS_DSYNC)) !== 0) {
          b.fsFsyncSync(e.hostFd, (e.fdflags & FDFLAGS_SYNC) === 0);
        }
      };

      return {
        args_sizes_get(argcPtrRaw, argvBufSizePtrRaw) {
          const argcPtr = argcPtrRaw >>> 0;
          const argvBufSizePtr = argvBufSizePtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, argcPtr, 4) || !checkRange(u8, argvBufSizePtr, 4)) return ERRNO_FAULT;
          dv.setUint32(argcPtr, self._args.length, true);
          dv.setUint32(argvBufSizePtr, totalNulBytes(self._args), true);
          return ERRNO_SUCCESS;
        },
        args_get(argvPtr, argvBufPtr) {
          return writeNulList(self._args, argvPtr, argvBufPtr);
        },
        environ_sizes_get(countPtrRaw, bufSizePtrRaw) {
          const countPtr = countPtrRaw >>> 0;
          const bufSizePtr = bufSizePtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, countPtr, 4) || !checkRange(u8, bufSizePtr, 4)) return ERRNO_FAULT;
          dv.setUint32(countPtr, self._env.length, true);
          dv.setUint32(bufSizePtr, totalNulBytes(self._env), true);
          return ERRNO_SUCCESS;
        },
        environ_get(envPtr, envBufPtr) {
          return writeNulList(self._env, envPtr, envBufPtr);
        },
        clock_res_get(idRaw, resPtrRaw) {
          const id = idRaw >>> 0;
          const resPtr = resPtrRaw >>> 0;
          if (id > 3) return ERRNO_INVAL;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, resPtr, 8)) return ERRNO_FAULT;
          try {
            const flag = id === 0 ? CLOCK_REALTIME_RES : CLOCK_MONOTONIC_RES;
            dv.setBigUint64(resPtr, BigInt(b.clockReadNs(flag)), true);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        clock_time_get(idRaw, _prec, timePtrRaw) {
          const id = idRaw >>> 0;
          const timePtr = timePtrRaw >>> 0;
          if (id > 3) return ERRNO_INVAL;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, timePtr, 8)) return ERRNO_FAULT;
          try {
            const flag = id === 0 ? CLOCK_REALTIME_NS : CLOCK_MONOTONIC_NS;
            dv.setBigUint64(timePtr, BigInt(b.clockReadNs(flag)), true);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        random_get(bufPtrRaw, bufLenRaw) {
          const bufPtr = bufPtrRaw >>> 0;
          const bufLen = bufLenRaw >>> 0;
          const { u8 } = self._mem();
          if (!checkRange(u8, bufPtr, bufLen)) return ERRNO_FAULT;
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
        fd_advise(fdRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_ADVISE) === 0n) return ERRNO_NOTCAPABLE;
          return ERRNO_SUCCESS;
        },
        fd_allocate(fdRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_ALLOCATE) === 0n) return ERRNO_NOTCAPABLE;
          return ERRNO_NOTSUP;
        },
        fd_close(fdRaw) {
          const fd = fdRaw >>> 0;
          const e = self._fds.get(fd);
          if (!e) return ERRNO_BADF;
          self._fds.delete(fd);
          if (e.owned && e.hostFd > 0) {
            try { b.fsCloseSync(e.hostFd); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_datasync(fdRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_DATASYNC) === 0n) return ERRNO_NOTCAPABLE;
          if (e.kind === 'file') {
            try { b.fsFsyncSync(e.hostFd, true); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_sync(fdRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_SYNC) === 0n) return ERRNO_NOTCAPABLE;
          if (e.kind === 'file') {
            try { b.fsFsyncSync(e.hostFd, false); } catch (err) { return errCodeToWasi(err); }
          }
          return ERRNO_SUCCESS;
        },
        fd_fdstat_get(fdRaw, statPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          const statPtr = statPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, statPtr, 24)) return ERRNO_FAULT;
          dv.setUint8(statPtr, e.filetype);
          dv.setUint8(statPtr + 1, 0);
          dv.setUint16(statPtr + 2, e.fdflags, true);
          dv.setUint32(statPtr + 4, 0, true);
          dv.setBigUint64(statPtr + 8, e.rightsBase, true);
          dv.setBigUint64(statPtr + 16, e.rightsInh, true);
          return ERRNO_SUCCESS;
        },
        fd_fdstat_set_flags(fdRaw, flagsRaw) {
          const flags = (flagsRaw >>> 0) & 0xffff;
          if ((flags & FDFLAGS_RSYNC) !== 0) return ERRNO_NOTSUP;
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_FDSTAT_SET_FLAGS) === 0n) return ERRNO_NOTCAPABLE;
          e.fdflags = flags;
          return ERRNO_SUCCESS;
        },
        fd_fdstat_set_rights(fdRaw, base, inh) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          const b64 = BigInt.asUintN(64, BigInt(base));
          const i64 = BigInt.asUintN(64, BigInt(inh));
          if ((b64 & ~e.rightsBase) !== 0n || (i64 & ~e.rightsInh) !== 0n) return ERRNO_NOTCAPABLE;
          e.rightsBase = b64;
          e.rightsInh = i64;
          return ERRNO_SUCCESS;
        },
        fd_filestat_get(fdRaw, bufPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_FILESTAT_GET) === 0n) return ERRNO_NOTCAPABLE;
          const bufPtr = bufPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, bufPtr, 64)) return ERRNO_FAULT;
          if (e.hostFd > 0) {
            try {
              const st = b.fsFstatSync(e.hostFd);
              return writeFilestat(u8, dv, bufPtr, st);
            } catch (err) {
              if (e.kind !== 'stdio') return errCodeToWasi(err);
            }
          }
          u8.fill(0, bufPtr, bufPtr + 64);
          dv.setUint8(bufPtr + 16, e.filetype);
          return ERRNO_SUCCESS;
        },
        fd_filestat_set_size(fdRaw, sizeRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_FILESTAT_SET_SIZE) === 0n) return ERRNO_NOTCAPABLE;
          if (e.kind !== 'file') return ERRNO_INVAL;
          const sizeBig = BigInt.asUintN(64, BigInt(sizeRaw));
          try {
            b.fsTruncateFdSync(e.hostFd, sizeBig);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        fd_filestat_set_times(fdRaw, atimRaw, mtimRaw, fstFlagsRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_FILESTAT_SET_TIMES) === 0n) return ERRNO_NOTCAPABLE;
          if (e.hostFd <= 0) return ERRNO_INVAL;
          const decoded = decodeUtimensArgs(atimRaw, mtimRaw, (fstFlagsRaw >>> 0) & 0xffff);
          if (!decoded) return ERRNO_INVAL;
          try {
            b.fsUtimensSync(e.hostFd, null, decoded[0], decoded[1], decoded[2], decoded[3], false);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        fd_prestat_get(fdRaw, bufPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e || !e.preopen) return ERRNO_BADF;
          const bufPtr = bufPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, bufPtr, 8)) return ERRNO_FAULT;
          dv.setUint8(bufPtr, 0);
          dv.setUint8(bufPtr + 1, 0);
          dv.setUint16(bufPtr + 2, 0, true);
          dv.setUint32(bufPtr + 4, b.byteLength(e.guestPath, 'utf8'), true);
          return ERRNO_SUCCESS;
        },
        fd_prestat_dir_name(fdRaw, pathPtrRaw, pathLenRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e || !e.preopen) return ERRNO_BADF;
          const pathPtr = pathPtrRaw >>> 0;
          const pathLen = pathLenRaw >>> 0;
          const { u8 } = self._mem();
          const enc = b.encodeString(e.guestPath, 'utf8');
          const n = Math.min(pathLen, enc.length);
          if (!checkRange(u8, pathPtr, n)) return ERRNO_FAULT;
          u8.set(enc.subarray(0, n), pathPtr);
          return ERRNO_SUCCESS;
        },
        fd_write(fdRaw, iovsPtrRaw, iovsLenRaw, nwrittenPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_WRITE) === 0n) return ERRNO_NOTCAPABLE;
          const iovsPtr = iovsPtrRaw >>> 0;
          const iovsLen = iovsLenRaw >>> 0;
          const nwrittenPtr = nwrittenPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, iovsPtr, iovsLen * 8) || !checkRange(u8, nwrittenPtr, 4)) return ERRNO_FAULT;
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            if (!checkRange(u8, ptr, len)) return ERRNO_FAULT;
            const slice = u8.subarray(ptr, ptr + len);
            if (e.kind === 'stdio') {
              b.writeStdio(e.stdio, slice);
              total += len;
            } else if (e.kind === 'file') {
              try {
                let pos = e.filetype === FILETYPE_REGULAR_FILE ? e.offset : null;
                if (e.filetype === FILETYPE_REGULAR_FILE && (e.fdflags & FDFLAGS_APPEND) !== 0) {
                  pos = b.fsFstatSync(e.hostFd).size;
                }
                const n = b.fsWriteSync(e.hostFd, slice, 0, len, pos);
                if (pos !== null) e.offset = pos + n;
                total += n;
              } catch (err) {
                return errCodeToWasi(err);
              }
            } else {
              return ERRNO_ISDIR;
            }
          }
          if (total > 0) {
            try { syncIfNeeded(e); } catch (err) { return errCodeToWasi(err); }
          }
          dv.setUint32(nwrittenPtr, total >>> 0, true);
          return ERRNO_SUCCESS;
        },
        fd_pwrite(fdRaw, iovsPtrRaw, iovsLenRaw, offsetRaw, nwrittenPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file' || e.filetype !== FILETYPE_REGULAR_FILE) return ERRNO_SPIPE;
          if ((e.rightsBase & (RIGHT_FD_WRITE | RIGHT_FD_SEEK)) !== (RIGHT_FD_WRITE | RIGHT_FD_SEEK)) {
            return ERRNO_NOTCAPABLE;
          }
          const offBig = BigInt.asUintN(64, BigInt(offsetRaw));
          if (offBig > MAX_SAFE_U64) return ERRNO_INVAL;
          const iovsPtr = iovsPtrRaw >>> 0;
          const iovsLen = iovsLenRaw >>> 0;
          const nwrittenPtr = nwrittenPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, iovsPtr, iovsLen * 8) || !checkRange(u8, nwrittenPtr, 4)) return ERRNO_FAULT;
          let pos = Number(offBig);
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            if (!checkRange(u8, ptr, len)) return ERRNO_FAULT;
            try {
              const n = b.fsWriteSync(e.hostFd, u8.subarray(ptr, ptr + len), 0, len, pos);
              pos += n;
              total += n;
            } catch (err) {
              return errCodeToWasi(err);
            }
          }
          if (total > 0) {
            try { syncIfNeeded(e); } catch (err) { return errCodeToWasi(err); }
          }
          dv.setUint32(nwrittenPtr, total >>> 0, true);
          return ERRNO_SUCCESS;
        },
        fd_read(fdRaw, iovsPtrRaw, iovsLenRaw, nreadPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if ((e.rightsBase & RIGHT_FD_READ) === 0n) return ERRNO_NOTCAPABLE;
          const iovsPtr = iovsPtrRaw >>> 0;
          const iovsLen = iovsLenRaw >>> 0;
          const nreadPtr = nreadPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, iovsPtr, iovsLen * 8) || !checkRange(u8, nreadPtr, 4)) return ERRNO_FAULT;
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            if (!checkRange(u8, ptr, len)) return ERRNO_FAULT;
            if (e.kind === 'stdio' && e.stdio === 0) {
              const chunk = b.readStdinSync(len);
              if (chunk && chunk.length > 0) {
                u8.set(chunk, ptr);
                total += chunk.length;
              }
              break;
            } else if (e.kind === 'file') {
              try {
                const pos = e.filetype === FILETYPE_REGULAR_FILE ? e.offset : null;
                const n = b.fsReadSync(e.hostFd, u8, ptr, len, pos);
                if (pos !== null) e.offset += n;
                total += n;
                if (n < len || (e.filetype !== FILETYPE_REGULAR_FILE && n > 0)) break;
              } catch (err) {
                return errCodeToWasi(err);
              }
            } else {
              return ERRNO_ISDIR;
            }
          }
          dv.setUint32(nreadPtr, total >>> 0, true);
          return ERRNO_SUCCESS;
        },
        fd_pread(fdRaw, iovsPtrRaw, iovsLenRaw, offsetRaw, nreadPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'file' || e.filetype !== FILETYPE_REGULAR_FILE) return ERRNO_SPIPE;
          if ((e.rightsBase & (RIGHT_FD_READ | RIGHT_FD_SEEK)) !== (RIGHT_FD_READ | RIGHT_FD_SEEK)) {
            return ERRNO_NOTCAPABLE;
          }
          const offBig = BigInt.asUintN(64, BigInt(offsetRaw));
          if (offBig > MAX_SAFE_U64) return ERRNO_INVAL;
          const iovsPtr = iovsPtrRaw >>> 0;
          const iovsLen = iovsLenRaw >>> 0;
          const nreadPtr = nreadPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, iovsPtr, iovsLen * 8) || !checkRange(u8, nreadPtr, 4)) return ERRNO_FAULT;
          let pos = Number(offBig);
          let total = 0;
          for (let i = 0; i < iovsLen; i++) {
            const ptr = dv.getUint32(iovsPtr + i * 8, true);
            const len = dv.getUint32(iovsPtr + i * 8 + 4, true);
            if (len === 0) continue;
            if (!checkRange(u8, ptr, len)) return ERRNO_FAULT;
            try {
              const n = b.fsReadSync(e.hostFd, u8, ptr, len, pos);
              pos += n;
              total += n;
              if (n < len) break;
            } catch (err) {
              return errCodeToWasi(err);
            }
          }
          dv.setUint32(nreadPtr, total >>> 0, true);
          return ERRNO_SUCCESS;
        },
        fd_seek(fdRaw, offsetRaw, whenceRaw, newOffPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if (e.filetype !== FILETYPE_REGULAR_FILE) return ERRNO_SPIPE;
          const whence = whenceRaw >>> 0;
          const offBig = BigInt.asIntN(64, BigInt(offsetRaw));
          const reqRight = (offBig === 0n && whence === 1) ? RIGHT_FD_TELL : RIGHT_FD_SEEK;
          if ((e.rightsBase & reqRight) === 0n) return ERRNO_NOTCAPABLE;
          const newOffPtr = newOffPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, newOffPtr, 8)) return ERRNO_FAULT;
          let base = 0n;
          if (whence === 0) base = 0n;
          else if (whence === 1) base = BigInt(e.offset);
          else if (whence === 2) {
            try { base = BigInt(b.fsFstatSync(e.hostFd).size); } catch (err) { return errCodeToWasi(err); }
          } else return ERRNO_INVAL;
          const next = base + offBig;
          if (next < 0n || next > MAX_SAFE_U64) return ERRNO_INVAL;
          e.offset = Number(next);
          dv.setBigUint64(newOffPtr, next, true);
          return ERRNO_SUCCESS;
        },
        fd_tell(fdRaw, offPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if (e.filetype !== FILETYPE_REGULAR_FILE) return ERRNO_SPIPE;
          if ((e.rightsBase & RIGHT_FD_TELL) === 0n) return ERRNO_NOTCAPABLE;
          const offPtr = offPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, offPtr, 8)) return ERRNO_FAULT;
          dv.setBigUint64(offPtr, BigInt(e.offset), true);
          return ERRNO_SUCCESS;
        },
        fd_readdir(fdRaw, bufPtrRaw, bufLenRaw, cookieRaw, bufusedPtrRaw) {
          const e = self._fds.get(fdRaw >>> 0);
          if (!e) return ERRNO_BADF;
          if (e.kind !== 'dir') return ERRNO_NOTDIR;
          if ((e.rightsBase & RIGHT_FD_READDIR) === 0n) return ERRNO_NOTCAPABLE;
          const bufPtr = bufPtrRaw >>> 0;
          const bufLen = bufLenRaw >>> 0;
          const bufusedPtr = bufusedPtrRaw >>> 0;
          const cookieBig = BigInt.asUintN(64, BigInt(cookieRaw));
          const { u8, dv } = self._mem();
          if (!checkRange(u8, bufPtr, bufLen) || !checkRange(u8, bufusedPtr, 4)) return ERRNO_FAULT;
          if (bufLen === 0) {
            dv.setUint32(bufusedPtr, 0, true);
            return ERRNO_SUCCESS;
          }
          let entries;
          try { entries = b.fsReaddirFdSync(e.hostFd, cookieBig); } catch (err) { return errCodeToWasi(err); }
          let pos = 0;
          for (let i = 0; i < entries.length && pos < bufLen; i++) {
            const ent = entries[i];
            const nameBytes = b.encodeString(ent.name, 'utf8');
            const hdr = new ArrayBuffer(24);
            const hdv = new DataView(hdr);
            hdv.setBigUint64(0, BigInt(ent.cookie), true);
            hdv.setBigUint64(8, BigInt(ent.ino || 0n), true);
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
          dv.setUint32(bufusedPtr, pos >>> 0, true);
          return ERRNO_SUCCESS;
        },
        fd_renumber(fromRaw, toRaw) {
          const from = fromRaw >>> 0;
          const to = toRaw >>> 0;
          if (!self._fds.has(from) || !self._fds.has(to)) return ERRNO_BADF;
          if (from === to) return ERRNO_SUCCESS;
          const old = self._fds.get(to);
          if (old && old.owned && old.hostFd > 0) {
            try { b.fsCloseSync(old.hostFd); } catch (_) {}
          }
          self._fds.set(to, self._fds.get(from));
          self._fds.delete(from);
          return ERRNO_SUCCESS;
        },
        path_open(fdRaw, dirflagsRaw, pathPtrRaw, pathLenRaw, oflagsRaw, rightsBaseRaw, rightsInhRaw, fdflagsRaw, openedFdPtrRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          const dirflags = dirflagsRaw >>> 0;
          const pathPtr = pathPtrRaw >>> 0;
          const pathLen = pathLenRaw >>> 0;
          const oflags = (oflagsRaw >>> 0) & 0xffff;
          const fdflags = (fdflagsRaw >>> 0) & 0xffff;
          if ((fdflags & FDFLAGS_RSYNC) !== 0) return ERRNO_NOTSUP;
          const openedFdPtr = openedFdPtrRaw >>> 0;

          let reqDirRights = RIGHT_PATH_OPEN;
          if ((oflags & OFLAGS_CREAT) !== 0) reqDirRights |= RIGHT_PATH_CREATE_FILE;
          if ((oflags & OFLAGS_TRUNC) !== 0) reqDirRights |= RIGHT_PATH_FILESTAT_SET_SIZE;
          if ((dir.rightsBase & reqDirRights) !== reqDirRights) return ERRNO_NOTCAPABLE;

          const { u8, dv } = self._mem();
          if (!checkRange(u8, openedFdPtr, 4)) return ERRNO_FAULT;
          const rawRel = self._readStr(u8, pathPtr, pathLen);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;

          const reqBase = BigInt.asUintN(64, BigInt(rightsBaseRaw));
          const reqInh = BigInt.asUintN(64, BigInt(rightsInhRaw));
          const rb = reqBase & dir.rightsInh;
          const ri = reqInh & dir.rightsInh;

          const wantDir = (oflags & OFLAGS_DIRECTORY) !== 0;
          const wantWrite =
            !wantDir && (
              (rb & (RIGHT_FD_WRITE | RIGHT_FD_ALLOCATE | RIGHT_FD_FILESTAT_SET_SIZE)) !== 0n ||
              (oflags & (OFLAGS_CREAT | OFLAGS_TRUNC)) !== 0 ||
              (fdflags & FDFLAGS_APPEND) !== 0
            );
          if (wantWrite && (dir.rightsInh & RIGHT_FD_WRITE) === 0n) {
            return ERRNO_NOTCAPABLE;
          }
          const wantRead = (rb & (RIGHT_FD_READ | RIGHT_FD_READDIR)) !== 0n || (!wantWrite && !wantDir);

          let openFlags = 0;
          if (wantDir) {
            openFlags |= FS_OPEN_DIRECTORY | FS_OPEN_READ;
          } else {
            if (wantRead) openFlags |= FS_OPEN_READ;
            if (wantWrite) openFlags |= FS_OPEN_WRITE;
            if ((oflags & OFLAGS_CREAT) !== 0) openFlags |= FS_OPEN_CREATE;
            if ((oflags & OFLAGS_TRUNC) !== 0) openFlags |= FS_OPEN_TRUNC;
            if ((oflags & OFLAGS_EXCL) !== 0) openFlags |= FS_OPEN_EXCL;
            if ((fdflags & FDFLAGS_APPEND) !== 0) openFlags |= FS_OPEN_APPEND;
          }
          if ((dirflags & 1) === 0) {
            openFlags |= FS_OPEN_NOFOLLOW;
          }

          try {
            const hostFd = b.fsOpenAtSync(dir.hostFd, rel, openFlags, 0o666);
            const newFd = self._allocFd();
            if (wantDir) {
              self._fds.set(newFd, {
                kind: 'dir',
                hostFd,
                owned: true,
                filetype: FILETYPE_DIRECTORY,
                fdflags,
                rightsBase: rb,
                rightsInh: ri,
                preopen: false,
              });
            } else {
              let filetype = FILETYPE_REGULAR_FILE;
              try { filetype = modeToFiletype(b.fsFstatSync(hostFd).mode || 0); } catch (_) {}
              self._fds.set(newFd, {
                kind: 'file',
                hostFd,
                owned: true,
                filetype,
                fdflags,
                rightsBase: rb,
                rightsInh: ri,
                offset: 0,
              });
            }
            dv.setUint32(openedFdPtr, newFd, true);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_filestat_get(fdRaw, flagsRaw, pathPtrRaw, pathLenRaw, bufPtrRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_FILESTAT_GET) === 0n) return ERRNO_NOTCAPABLE;
          const flags = flagsRaw >>> 0;
          const pathPtr = pathPtrRaw >>> 0;
          const pathLen = pathLenRaw >>> 0;
          const bufPtr = bufPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, bufPtr, 64)) return ERRNO_FAULT;
          const rawRel = self._readStr(u8, pathPtr, pathLen);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          try {
            const st = b.fsStatAtSync(dir.hostFd, rel, (flags & 1) === 0);
            return writeFilestat(u8, dv, bufPtr, st);
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_filestat_set_times(fdRaw, flagsRaw, pathPtrRaw, pathLenRaw, atimRaw, mtimRaw, fstFlagsRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_FILESTAT_SET_TIMES) === 0n) return ERRNO_NOTCAPABLE;
          const rawRel = self._readStr(self._mem().u8, pathPtrRaw >>> 0, pathLenRaw >>> 0);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          const decoded = decodeUtimensArgs(atimRaw, mtimRaw, (fstFlagsRaw >>> 0) & 0xffff);
          if (!decoded) return ERRNO_INVAL;
          try {
            b.fsUtimensSync(dir.hostFd, rel, decoded[0], decoded[1], decoded[2], decoded[3], ((flagsRaw >>> 0) & 1) === 0);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_create_directory(fdRaw, pathPtrRaw, pathLenRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_CREATE_DIRECTORY) === 0n) return ERRNO_NOTCAPABLE;
          const rawRel = self._readStr(self._mem().u8, pathPtrRaw >>> 0, pathLenRaw >>> 0);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          try { b.fsMkdirAtSync(dir.hostFd, rel, 0o777); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_remove_directory(fdRaw, pathPtrRaw, pathLenRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_REMOVE_DIRECTORY) === 0n) return ERRNO_NOTCAPABLE;
          const rawRel = self._readStr(self._mem().u8, pathPtrRaw >>> 0, pathLenRaw >>> 0);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          try { b.fsUnlinkAtSync(dir.hostFd, rel, true); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_unlink_file(fdRaw, pathPtrRaw, pathLenRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_UNLINK_FILE) === 0n) return ERRNO_NOTCAPABLE;
          const rawRel = self._readStr(self._mem().u8, pathPtrRaw >>> 0, pathLenRaw >>> 0);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          try { b.fsUnlinkAtSync(dir.hostFd, rel, false); return ERRNO_SUCCESS; } catch (err) { return errCodeToWasi(err); }
        },
        path_rename(oldFdRaw, oldPtrRaw, oldLenRaw, newFdRaw, newPtrRaw, newLenRaw) {
          const d1 = self._fds.get(oldFdRaw >>> 0);
          const d2 = self._fds.get(newFdRaw >>> 0);
          if (!d1 || !d2) return ERRNO_BADF;
          if (d1.kind !== 'dir' || d2.kind !== 'dir') return ERRNO_NOTDIR;
          if ((d1.rightsBase & RIGHT_PATH_RENAME_SOURCE) === 0n || (d2.rightsBase & RIGHT_PATH_RENAME_TARGET) === 0n) {
            return ERRNO_NOTCAPABLE;
          }
          const { u8 } = self._mem();
          const r1 = self._readStr(u8, oldPtrRaw >>> 0, oldLenRaw >>> 0);
          const r2 = self._readStr(u8, newPtrRaw >>> 0, newLenRaw >>> 0);
          if (r1 === null || r2 === null) return ERRNO_FAULT;
          const p1 = validateRelPath(r1);
          const p2 = validateRelPath(r2);
          if (!p1 || !p2) return ERRNO_NOTCAPABLE;
          try {
            b.fsRenameAtSync(d1.hostFd, p1, d2.hostFd, p2);
            return ERRNO_SUCCESS;
          } catch (err) {
            if (err && err.code === 'EXDEV') return ERRNO_XDEV;
            return errCodeToWasi(err);
          }
        },
        path_link(oldFdRaw, oldFlagsRaw, oldPtrRaw, oldLenRaw, newFdRaw, newPtrRaw, newLenRaw) {
          const d1 = self._fds.get(oldFdRaw >>> 0);
          const d2 = self._fds.get(newFdRaw >>> 0);
          if (!d1 || !d2) return ERRNO_BADF;
          if (d1.kind !== 'dir' || d2.kind !== 'dir') return ERRNO_NOTDIR;
          if ((d1.rightsBase & RIGHT_PATH_LINK_SOURCE) === 0n || (d2.rightsBase & RIGHT_PATH_LINK_TARGET) === 0n) {
            return ERRNO_NOTCAPABLE;
          }
          const { u8 } = self._mem();
          const r1 = self._readStr(u8, oldPtrRaw >>> 0, oldLenRaw >>> 0);
          const r2 = self._readStr(u8, newPtrRaw >>> 0, newLenRaw >>> 0);
          if (r1 === null || r2 === null) return ERRNO_FAULT;
          const p1 = validateRelPath(r1);
          const p2 = validateRelPath(r2);
          if (!p1 || !p2) return ERRNO_NOTCAPABLE;
          try {
            b.fsLinkAtSync(d1.hostFd, p1, d2.hostFd, p2, ((oldFlagsRaw >>> 0) & 1) !== 0);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_symlink(oldPtrRaw, oldLenRaw, fdRaw, newPtrRaw, newLenRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_SYMLINK) === 0n) return ERRNO_NOTCAPABLE;
          const { u8 } = self._mem();
          const target = self._readStr(u8, oldPtrRaw >>> 0, oldLenRaw >>> 0);
          const linkRaw = self._readStr(u8, newPtrRaw >>> 0, newLenRaw >>> 0);
          if (target === null || linkRaw === null) return ERRNO_FAULT;
          if (!target || target.indexOf('\0') !== -1 || target.startsWith('/')) return ERRNO_NOTCAPABLE;
          const linkRel = validateRelPath(linkRaw);
          if (!linkRel) return ERRNO_NOTCAPABLE;
          try {
            b.fsSymlinkAtSync(target, dir.hostFd, linkRel);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        path_readlink(fdRaw, pathPtrRaw, pathLenRaw, bufPtrRaw, bufLenRaw, bufusedPtrRaw) {
          const dir = self._fds.get(fdRaw >>> 0);
          if (!dir) return ERRNO_BADF;
          if (dir.kind !== 'dir') return ERRNO_NOTDIR;
          if ((dir.rightsBase & RIGHT_PATH_READLINK) === 0n) return ERRNO_NOTCAPABLE;
          const bufPtr = bufPtrRaw >>> 0;
          const bufLen = bufLenRaw >>> 0;
          const bufusedPtr = bufusedPtrRaw >>> 0;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, bufPtr, bufLen) || !checkRange(u8, bufusedPtr, 4)) return ERRNO_FAULT;
          const rawRel = self._readStr(u8, pathPtrRaw >>> 0, pathLenRaw >>> 0);
          if (rawRel === null) return ERRNO_FAULT;
          const rel = validateRelPath(rawRel);
          if (!rel) return ERRNO_NOTCAPABLE;
          try {
            const bytes = b.fsReadlinkAtSync(dir.hostFd, rel, Math.max(1, Math.min(bufLen, 4096)));
            const n = Math.min(bufLen, bytes.length);
            if (n > 0) u8.set(bytes.subarray(0, n), bufPtr);
            dv.setUint32(bufusedPtr, n >>> 0, true);
            return ERRNO_SUCCESS;
          } catch (err) {
            return errCodeToWasi(err);
          }
        },
        poll_oneoff(inPtrRaw, outPtrRaw, nsubsRaw, neventsPtrRaw) {
          const inPtr = inPtrRaw >>> 0;
          const outPtr = outPtrRaw >>> 0;
          const nsubs = nsubsRaw >>> 0;
          const neventsPtr = neventsPtrRaw >>> 0;
          if (nsubs === 0 || nsubs > 256) return ERRNO_INVAL;
          const { u8, dv } = self._mem();
          if (!checkRange(u8, inPtr, nsubs * 48) || !checkRange(u8, outPtr, nsubs * 32) || !checkRange(u8, neventsPtr, 4)) {
            return ERRNO_FAULT;
          }
          const events = [];
          const reqs = [];
          const meta = [];
          for (let i = 0; i < nsubs; i++) {
            const base = inPtr + i * 48;
            const userdata = dv.getBigUint64(base, true);
            const tag = dv.getUint8(base + 8);
            if (tag === EVENTTYPE_CLOCK) {
              const clockId = dv.getUint32(base + 16, true);
              const timeout = dv.getBigUint64(base + 24, true);
              const flags = dv.getUint16(base + 40, true);
              if (clockId > 3) {
                events.push({ userdata, err: ERRNO_INVAL, type: EVENTTYPE_CLOCK, nbytes: 0n, rwflags: 0 });
                continue;
              }
              let relNs = timeout;
              if ((flags & SUBCLOCKFLAGS_ABSTIME) !== 0) {
                const cflag = clockId === 0 ? CLOCK_REALTIME_NS : CLOCK_MONOTONIC_NS;
                const now = BigInt(b.clockReadNs(cflag));
                relNs = timeout > now ? timeout - now : 0n;
              }
              reqs.push({ kind: 0, relNs });
              meta.push({ userdata, type: EVENTTYPE_CLOCK });
            } else if (tag === EVENTTYPE_FD_READ || tag === EVENTTYPE_FD_WRITE) {
              const fd = dv.getUint32(base + 16, true);
              const e = self._fds.get(fd);
              const reqRight = RIGHT_POLL_FD_READWRITE | (tag === EVENTTYPE_FD_READ ? RIGHT_FD_READ : RIGHT_FD_WRITE);
              if (!e) {
                events.push({ userdata, err: ERRNO_BADF, type: tag, nbytes: 0n, rwflags: 0 });
              } else if ((e.rightsBase & reqRight) !== reqRight) {
                events.push({ userdata, err: ERRNO_NOTCAPABLE, type: tag, nbytes: 0n, rwflags: 0 });
              } else if (e.filetype === FILETYPE_REGULAR_FILE) {
                events.push({ userdata, err: ERRNO_SUCCESS, type: tag, nbytes: 1n, rwflags: 0 });
              } else {
                reqs.push({ kind: tag, handle: e.hostFd });
                meta.push({ userdata, type: tag });
              }
            } else {
              return ERRNO_INVAL;
            }
          }
          if (events.length === 0 && reqs.length > 0) {
            const ready = b.wasiPollOneoff(reqs);
            for (let i = 0; i < ready.length; i++) {
              const r = ready[i];
              const m = meta[r.index];
              const err = r.status < 0 ? ERRNO_IO : ERRNO_SUCCESS;
              const rwflags = (m.type !== EVENTTYPE_CLOCK && ((r.aux >>> 0) & IO_POLL_HUP_MASK) !== 0) ? EVENTRWFLAGS_HANGUP : 0;
              events.push({ userdata: m.userdata, err, type: m.type, nbytes: 1n, rwflags });
            }
          }
          for (let i = 0; i < events.length; i++) {
            const ev = events[i];
            const dst = outPtr + i * 32;
            u8.fill(0, dst, dst + 32);
            dv.setBigUint64(dst, ev.userdata, true);
            dv.setUint16(dst + 8, ev.err, true);
            dv.setUint8(dst + 10, ev.type);
            dv.setBigUint64(dst + 16, ev.nbytes, true);
            dv.setUint16(dst + 24, ev.rwflags, true);
          }
          dv.setUint32(neventsPtr, events.length >>> 0, true);
          return ERRNO_SUCCESS;
        },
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
      } finally {
        this._closeOwnedFds();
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
