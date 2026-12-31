(function registerProcBuiltins(b, internal) {
  'use strict';
  const { EventEmitter, makeRingError, SIGNAL_TO_NUM, toBuf, wrapBuf } = internal;
  const g = globalThis;
  const Buffer = g.Buffer;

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

  function parseStdioEntry(val, defaultMode) {
    if (val === undefined || val === null) return defaultMode;
    if (val === 'ignore') return 0;
    if (val === 'pipe') return 1;
    if (val === 'inherit') return 2;
    const err = new TypeError(`Invalid stdio option: ${String(val)}`);
    err.code = 'ERR_INVALID_ARG_VALUE';
    throw err;
  }

  function normalizeStdio(stdioOpt, isFork, silent) {
    if (stdioOpt === undefined || stdioOpt === null) {
      if (isFork) return silent ? [1, 1, 1] : [2, 2, 2];
      return [1, 1, 1];
    }
    if (typeof stdioOpt === 'string') {
      const m = parseStdioEntry(stdioOpt, 1);
      return [m, m, m];
    }
    if (Array.isArray(stdioOpt)) {
      if (isFork && !stdioOpt.includes('ipc')) {
        const err = new Error('Forked processes must have an IPC channel');
        err.code = 'ERR_CHILD_PROCESS_IPC_REQUIRED';
        throw err;
      }
      const def = isFork ? 1 : 1;
      const modes = [
        parseStdioEntry(stdioOpt[0], def),
        parseStdioEntry(stdioOpt[1], def),
        parseStdioEntry(stdioOpt[2], def),
      ];
      for (let i = 3; i < stdioOpt.length; i++) {
        const v = stdioOpt[i];
        if (v !== 'ipc' && v !== 'ignore' && v !== null && v !== undefined) {
          const err = new TypeError(`Unsupported extra stdio descriptor at index ${i}: ${String(v)}`);
          err.code = 'ERR_INVALID_ARG_VALUE';
          throw err;
        }
      }
      return modes;
    }
    const err = new TypeError('The "options.stdio" property must be a string or an Array');
    err.code = 'ERR_INVALID_ARG_TYPE';
    throw err;
  }

  const SANDBOX_VALUE_FLAGS = new Set([
    '--allow-read', '--allow-write', '--allow-net', '--allow-run', '--allow-env', '--env-file',
  ]);
  const SANDBOX_BOOL_FLAGS = new Set([
    '--deny-all', '--deny-fs', '--deny-net', '--deny-run', '--deny-env',
  ]);

  function enforceSandboxArgv(execArgv) {
    const sb = internal.sandboxArgv;
    if (!Array.isArray(sb) || sb.length === 0) return execArgv;
    // Strip any caller-supplied sandbox flags (both `--flag=val` and `--flag val`)
    // before prepending the parent's authoritative `sandboxArgv`, so custom
    // `opts.execArgv` can neither duplicate nor weaken the parent's sandbox.
    const filtered = [];
    for (let i = 0; i < execArgv.length; i++) {
      const tok = execArgv[i];
      if (SANDBOX_BOOL_FLAGS.has(tok)) continue;
      if (SANDBOX_VALUE_FLAGS.has(tok)) {
        i++; // skip paired value argument
        continue;
      }
      const eq = tok.indexOf('=');
      if (eq !== -1 && SANDBOX_VALUE_FLAGS.has(tok.slice(0, eq))) continue;
      filtered.push(tok);
    }
    return sb.concat(filtered);
  }

  function makePipeReadable(fd, onEof) {
    const { Readable } = internal.loadBuiltin('stream');
    const r = new Readable();
    let active = true;
    let refed = true;
    let readUd = 0;
    const pump = () => {
      if (!active || !fd) return;
      readUd = b.fsReadAsync(fd, 65536, null, (status, data) => {
        readUd = 0;
        if (status <= 0) {
          active = false;
          try { b.fsCloseSync(fd); } catch (_) {}
          r.push(null);
          if (onEof) onEof(r);
          return;
        }
        r.push(wrapBuf(data));
        if (active) pump();
      }, refed);
    };
    r._setRef = (flag) => {
      refed = Boolean(flag);
      if (readUd) b.ioSetRef(readUd, refed);
    };
    pump();
    return r;
  }

  function makePipeWritable(fd) {
    let closed = false;
    const closeFd = () => {
      if (!closed) { closed = true; try { b.fsCloseSync(fd); } catch (_) {} }
    };
    const { Writable } = internal.loadBuiltin('stream');
    const w = new Writable({
      write(chunk, _enc, cb) {
        if (closed) { cb(new Error('Pipe closed')); return; }
        const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        let off = 0;
        const sendNext = () => {
          if (off >= buf.length) { cb(); return; }
          const slice = off === 0 ? buf : buf.subarray(off);
          b.fsWriteAsync(fd, slice, null, (st, osErrno) => {
            if (st < 0) { cb(makeRingError(st, 'write', osErrno)); return; }
            if (st === 0) { cb(makeRingError(-10, 'write')); return; }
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

  class ChildProcess extends EventEmitter {
    constructor() {
      super();
      this.exitCode = null;
      this.signalCode = null;
      this.killed = false;
      this.connected = false;
      this.spawnfile = null;
    }
  }

  function spawn(command, args = [], opts = {}) {
    if (!Array.isArray(args)) { opts = args || {}; args = []; }
    const child = new ChildProcess();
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

    child.spawnfile = opts.shell ? prog : String(command);
    const stdioModes = normalizeStdio(opts.stdio, false, false);
    let info;
    try {
      const envArr = encodeEnvArray(opts.env !== undefined ? opts.env : g.process.env);
      info = b.procSpawn(prog, argv, envArr, opts.cwd || null, stdioModes[0], stdioModes[1], stdioModes[2], false);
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
      if (r.readableEnded || (!r._flowing && (r._buf === null || r._bufHead >= r._buf.length))) {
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
    child.ref = () => {
      if (child._waitUd) b.ioSetRef(child._waitUd, true);
      if (child.stdout && child.stdout._setRef) child.stdout._setRef(true);
      if (child.stderr && child.stderr._setRef) child.stderr._setRef(true);
      return child;
    };
    child.unref = () => {
      if (child._waitUd) b.ioSetRef(child._waitUd, false);
      if (child.stdout && child.stdout._setRef) child.stdout._setRef(false);
      if (child.stderr && child.stderr._setRef) child.stderr._setRef(false);
      return child;
    };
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
      const envArr = encodeEnvArray(opts.env !== undefined ? opts.env : g.process.env);
      res = b.procRunSync(prog, argv, envArr, opts.cwd || null, inp);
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
  const kPromisifyCustom = Symbol.for('nodejs.util.promisify.custom');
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

  function fork(modulePath, args, opts) {
    if (modulePath instanceof g.URL) {
      modulePath = internal.loadBuiltin('url').fileURLToPath(modulePath);
    } else if (typeof modulePath !== 'string' || modulePath.length === 0) {
      const err = new TypeError('The "modulePath" argument must be of type string');
      err.code = 'ERR_INVALID_ARG_TYPE';
      throw err;
    }
    if (!Array.isArray(args)) {
      opts = args || {};
      args = [];
    } else {
      opts = opts || {};
    }
    const serialization = opts.serialization || 'json';
    if (serialization !== 'json' && serialization !== 'advanced') {
      const err = new TypeError(`The property 'options.serialization' is invalid. Received '${serialization}'`);
      err.code = 'ERR_INVALID_ARG_VALUE';
      throw err;
    }

    const child = new ChildProcess();
    child.stdin = null;
    child.stdout = null;
    child.stderr = null;
    child.channel = null;

    const execPath = opts.execPath ? String(opts.execPath) : g.process.execPath;
    child.spawnfile = execPath;
    const rawExecArgv = Array.isArray(opts.execArgv) ? opts.execArgv.map(String) : g.process.execArgv.slice();
    const execArgv = enforceSandboxArgv(rawExecArgv);
    const argv = [...execArgv, modulePath, ...args.map(String)];
    const stdioModes = normalizeStdio(opts.stdio, true, Boolean(opts.silent));
    const baseEnv = opts.env !== undefined ? Object.assign({}, opts.env) : Object.assign({}, g.process.env);
    if (serialization === 'advanced') {
      baseEnv.NODE_CHANNEL_SERIALIZATION_MODE = 'advanced';
    } else {
      delete baseEnv.NODE_CHANNEL_SERIALIZATION_MODE;
    }

    let info;
    try {
      const envArr = encodeEnvArray(baseEnv);
      info = b.procSpawn(
        execPath,
        argv,
        envArr,
        opts.cwd || null,
        stdioModes[0],
        stdioModes[1],
        stdioModes[2],
        true,
      );
    } catch (err) {
      g.process.nextTick(() => child.emit('error', err));
      return child;
    }

    let exited = false;
    let openStreams = (info.stdoutFd ? 1 : 0) + (info.stderrFd ? 1 : 0) + (info.ipcFd ? 1 : 0);
    const maybeClose = () => {
      if (exited && openStreams <= 0) {
        child.emit('close', child.exitCode, child.signalCode);
      }
    };
    const onPipeEof = (r) => {
      if (r.readableEnded || (!r._flowing && (r._buf === null || r._bufHead >= r._buf.length))) {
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

    if (info.ipcFd) {
      internal.attachIpcChannel(info.ipcFd, child, serialization, true, {
        autoRefOnListener: false,
        onClose: () => {
          openStreams--;
          maybeClose();
        },
      });
    }

    child._waitUd = b.procWaitAsync(info.handle, (status, waitStatus) => {
      child._waitUd = 0;
      const dec = status === 0 ? decodeWaitStatus(waitStatus) : { exitCode: 1, signal: null };
      child.exitCode = dec.exitCode;
      child.signalCode = dec.signal;
      exited = true;
      if (child.stdin && child.stdin._closeFd) child.stdin._closeFd();
      try { b.fsCloseSync(child._handle); } catch (_) {}
      child.emit('exit', child.exitCode, child.signalCode);
      // Do NOT call `child.disconnect()` here: allow `pumpRead` to drain any
      // buffered trailing IPC messages from the exited child until EOF before
      // emitting 'disconnect' and 'close'.
      maybeClose();
    }, true);

    child.kill = (sig = 'SIGTERM') => {
      const sigNum = resolveSignalNumber(sig);
      child.killed = true;
      return b.procKill(child._handle, sigNum);
    };
    child.ref = () => {
      if (child._waitUd) b.ioSetRef(child._waitUd, true);
      if (child.channel) child.channel.ref();
      if (child.stdout && child.stdout._setRef) child.stdout._setRef(true);
      if (child.stderr && child.stderr._setRef) child.stderr._setRef(true);
      return child;
    };
    child.unref = () => {
      if (child._waitUd) b.ioSetRef(child._waitUd, false);
      if (child.channel) child.channel.unref();
      if (child.stdout && child.stdout._setRef) child.stdout._setRef(false);
      if (child.stderr && child.stderr._setRef) child.stderr._setRef(false);
      return child;
    };
    if (opts.signal) {
      const onAbort = () => {
        if (!exited) child.kill();
      };
      if (opts.signal.aborted) g.process.nextTick(onAbort);
      else opts.signal.addEventListener('abort', onAbort, { once: true });
    }
    g.process.nextTick(() => child.emit('spawn'));
    return child;
  }

  internal.registerBuiltin('child_process', () => ({
    ChildProcess, spawn, spawnSync, execFile, execFileSync, exec, execSync, fork,
  }));
});
