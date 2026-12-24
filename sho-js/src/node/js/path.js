(function registerPathBuiltins(b, internal) {
  'use strict';

  // -------------------------------------------------------------------------
  // node:path (posix + win32)
  // -------------------------------------------------------------------------
  function createPathImpl(isWin32) {
    const sep = isWin32 ? '\\' : '/';
    const delimiter = isWin32 ? ';' : ':';
    const isSep = (c) => c === '/' || (isWin32 && c === '\\');

    function hasWinDrive(s) {
      if (s.length < 2 || s[1] !== ':') return false;
      const c = s.charCodeAt(0);
      return (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
    }

    function isAbsolute(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return false;
      if (isSep(p[0])) return true;
      if (isWin32 && p.length >= 3 && hasWinDrive(p) && isSep(p[2])) return true;
      return false;
    }

    function normalize(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return '.';
      let prefix = '';
      let rest = p;
      if (isWin32 && hasWinDrive(rest)) {
        prefix = rest.slice(0, 2);
        rest = rest.slice(2);
      }
      const rlen = rest.length;
      const abs = rlen > 0 && isSep(rest[0]);
      const trailing = rlen > 1 && isSep(rest[rlen - 1]);
      const parts = [];
      let i = 0;
      while (i < rlen) {
        while (i < rlen && isSep(rest[i])) i++;
        if (i >= rlen) break;
        const start = i;
        while (i < rlen && !isSep(rest[i])) i++;
        const seg = rest.slice(start, i);
        if (seg === '.') continue;
        if (seg === '..') {
          if (parts.length > 0 && parts[parts.length - 1] !== '..') parts.pop();
          else if (!abs) parts.push('..');
        } else {
          parts.push(seg);
        }
      }
      let out = prefix + (abs ? sep : '') + parts.join(sep);
      if (out.length === 0 || out === prefix) out = prefix + (abs ? sep : '.');
      if (trailing && !out.endsWith(sep)) out += sep;
      return out;
    }

    function join(...segments) {
      let joined = '';
      for (let i = 0; i < segments.length; i++) {
        const s = segments[i];
        if (typeof s !== 'string') throw new TypeError('Path must be a string');
        if (s.length > 0) joined = joined ? joined + sep + s : s;
      }
      return joined.length === 0 ? '.' : normalize(joined);
    }

    function resolve(...segments) {
      let resolved = '';
      let abs = false;
      for (let i = segments.length - 1; i >= -1 && !abs; i--) {
        const s = i >= 0 ? segments[i] : b.cwd();
        if (typeof s !== 'string') throw new TypeError('Path must be a string');
        if (s.length === 0) continue;
        resolved = resolved ? s + sep + resolved : s;
        abs = isAbsolute(s);
      }
      const norm = normalize(resolved);
      if (norm.length > 1 && norm.endsWith(sep) && !(isWin32 && /^[A-Za-z]:\\$/.test(norm))) {
        return norm.slice(0, -1);
      }
      return norm;
    }

    function dirname(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      if (p.length === 0) return '.';
      let end = p.length - 1;
      while (end > 0 && isSep(p[end])) end--;
      while (end >= 0 && !isSep(p[end])) end--;
      if (end < 0) return '.';
      while (end > 0 && isSep(p[end])) end--;
      return end === 0 && isSep(p[0]) ? p[0] : p.slice(0, end + 1);
    }

    function basename(p, suffix) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      let end = p.length;
      while (end > 0 && isSep(p[end - 1])) end--;
      let start = end;
      while (start > 0 && !isSep(p[start - 1])) start--;
      let base = p.slice(start, end);
      if (suffix && base.endsWith(suffix) && base.length > suffix.length) {
        base = base.slice(0, base.length - suffix.length);
      } else if (suffix && base === suffix) {
        base = '';
      }
      return base;
    }

    function extname(p) {
      const base = basename(p);
      const dot = base.lastIndexOf('.');
      if (dot <= 0) return '';
      return base.slice(dot);
    }

    function relative(from, to) {
      const a = resolve(from);
      const b2 = resolve(to);
      if (a === b2) return '';
      const aParts = a.split(sep).filter(Boolean);
      const bParts = b2.split(sep).filter(Boolean);
      let common = 0;
      while (common < aParts.length && common < bParts.length && aParts[common] === bParts[common]) {
        common++;
      }
      const up = [];
      for (let i = common; i < aParts.length; i++) up.push('..');
      return up.concat(bParts.slice(common)).join(sep);
    }

    function parse(p) {
      if (typeof p !== 'string') throw new TypeError('Path must be a string');
      let root = '';
      if (isWin32 && /^[A-Za-z]:[\\/]/.test(p)) root = p.slice(0, 3);
      else if (isWin32 && /^[A-Za-z]:/.test(p)) root = p.slice(0, 2);
      else if (p.length > 0 && isSep(p[0])) root = p[0];
      const base = basename(p);
      const ext = extname(base);
      const name = ext ? base.slice(0, -ext.length) : base;
      const dir = p === root ? root : (dirname(p) === '.' && !p.startsWith('.') ? '' : dirname(p));
      return { root, dir, base, ext, name };
    }

    function format(obj) {
      if (!obj || typeof obj !== 'object') throw new TypeError('The "pathObject" argument must be of type Object');
      const dir = obj.dir || obj.root || '';
      const base = obj.base || ((obj.name || '') + (obj.ext || ''));
      if (!dir) return base;
      return dir === obj.root ? dir + base : dir + sep + base;
    }

    function toNamespacedPath(p) { return p; }

    return { sep, delimiter, isAbsolute, normalize, join, resolve, dirname, basename, extname, relative, parse, format, toNamespacedPath };
  }

  const pathPosix = createPathImpl(false);
  const pathWin32 = createPathImpl(true);
  pathPosix.posix = pathPosix;
  pathPosix.win32 = pathWin32;
  pathWin32.posix = pathPosix;
  pathWin32.win32 = pathWin32;
  internal.registerBuiltin('path', () => pathPosix);
  internal.registerBuiltin('path/posix', () => pathPosix);
  internal.registerBuiltin('path/win32', () => pathWin32);
});
