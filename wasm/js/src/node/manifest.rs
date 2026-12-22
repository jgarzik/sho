//! Single source of truth for Node/Web JS runtime bundles, built-in module
//! mappings, lazy global definitions, ring/Linux errno tables, POSIX signals,
//! and kernel ABI constants injected into JS at Node host bootstrap.
//!
//! JS bundles (`globals.js`, `fs.js`, `wasi.js`, `misc_t1.js`) read these
//! tables from `b.nodeManifest()` rather than hand-mirroring numeric IDs or
//! `sho-abi` bit flags.

use sho_abi::ring::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, FS_OPEN_APPEND,
    FS_OPEN_CREATE, FS_OPEN_DIRECTORY, FS_OPEN_EXCL, FS_OPEN_NOFOLLOW, FS_OPEN_READ, FS_OPEN_TRUNC,
    FS_OPEN_WRITE, FS_UTIME_NOW, FS_UTIME_OMIT, RING_EBUFFER_TOO_SMALL, RING_ECANCELED,
    RING_ECLOSED, RING_EFAULT, RING_EINVAL, RING_EIO, RING_ELIMIT, RING_ENOENT, RING_EPERM,
};

use crate::gc::PropertyAttrs;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue};

pub const BUNDLE_GLOBALS: u32 = 0;
pub const BUNDLE_WEB_CORE: u32 = 1;
pub const BUNDLE_WEB_EXTRA: u32 = 2;
pub const BUNDLE_PATH: u32 = 3;
pub const BUNDLE_FS: u32 = 4;
pub const BUNDLE_STREAM: u32 = 5;
pub const BUNDLE_UTIL_ASSERT: u32 = 6;
pub const BUNDLE_MISC_T1: u32 = 7;
pub const BUNDLE_CRYPTO_ZLIB: u32 = 8;
pub const BUNDLE_NET_DNS: u32 = 9;
pub const BUNDLE_TLS_HTTP: u32 = 10;
pub const BUNDLE_PROC: u32 = 11;
pub const BUNDLE_WORKER_VM_TEST: u32 = 12;
pub const BUNDLE_WASI: u32 = 13;

const GLOBALS_JS: &str = include_str!("js/globals.js");
const WEB_CORE_JS: &str = include_str!("js/web_core.js");
const WEB_EXTRA_JS: &str = include_str!("js/web_extra.js");
const PATH_JS: &str = include_str!("js/path.js");
const FS_JS: &str = include_str!("js/fs.js");
const STREAM_JS: &str = include_str!("js/stream.js");
const UTIL_ASSERT_JS: &str = include_str!("js/util_assert.js");
const MISC_T1_JS: &str = include_str!("js/misc_t1.js");
const CRYPTO_ZLIB_JS: &str = include_str!("js/crypto_zlib.js");
const NET_DNS_JS: &str = include_str!("js/net_dns.js");
const TLS_HTTP_JS: &str = include_str!("js/tls_http.js");
pub(super) const PROC_JS: &str = include_str!("js/proc.js");
const WORKER_VM_TEST_JS: &str = include_str!("js/worker_vm_test.js");
const WASI_JS: &str = include_str!("js/wasi.js");

/// Ordered table of all 14 built-in Node/Web JS runtime bundles (`0..14`).
/// Shared between runtime lazy loading and `precompile_node_bundles` AOT build.
pub const NODE_BUNDLE_SOURCES: [(&str, &str); 14] = [
    ("globals", GLOBALS_JS),
    ("web_core", WEB_CORE_JS),
    ("web_extra", WEB_EXTRA_JS),
    ("path", PATH_JS),
    ("fs", FS_JS),
    ("stream", STREAM_JS),
    ("util_assert", UTIL_ASSERT_JS),
    ("misc_t1", MISC_T1_JS),
    ("crypto_zlib", CRYPTO_ZLIB_JS),
    ("net_dns", NET_DNS_JS),
    ("tls_http", TLS_HTTP_JS),
    ("proc", PROC_JS),
    ("worker_vm_test", WORKER_VM_TEST_JS),
    ("wasi", WASI_JS),
];

/// Built-in `node:*` module names recognized by `shojs`.
pub const BUILTIN_MODULES: &[&str] = &[
    "assert",
    "assert/strict",
    "async_hooks",
    "buffer",
    "child_process",
    "console",
    "crypto",
    "dgram",
    "diagnostics_channel",
    "dns",
    "dns/promises",
    "events",
    "fs",
    "fs/promises",
    "http",
    "https",
    "module",
    "net",
    "os",
    "path",
    "path/posix",
    "path/win32",
    "perf_hooks",
    "process",
    "querystring",
    "readline",
    "readline/promises",
    "stream",
    "stream/consumers",
    "stream/promises",
    "stream/web",
    "string_decoder",
    "test",
    "timers",
    "timers/promises",
    "tls",
    "tty",
    "url",
    "util",
    "util/types",
    "vm",
    "wasi",
    "worker_threads",
    "zlib",
];

/// Lazy built-in modules mapped to the JS runtime bundle ID that registers
/// their factory. Eagerly registered modules (`buffer`, `console`, `events`,
/// `module`, `perf_hooks`, `process`) are installed directly by `globals.js`.
pub const MODULE_BUNDLE_MAP: &[(&str, u32)] = &[
    ("path", BUNDLE_PATH),
    ("path/posix", BUNDLE_PATH),
    ("path/win32", BUNDLE_PATH),
    ("fs", BUNDLE_FS),
    ("fs/promises", BUNDLE_FS),
    ("stream", BUNDLE_STREAM),
    ("stream/consumers", BUNDLE_STREAM),
    ("stream/promises", BUNDLE_STREAM),
    ("stream/web", BUNDLE_STREAM),
    ("assert", BUNDLE_UTIL_ASSERT),
    ("assert/strict", BUNDLE_UTIL_ASSERT),
    ("util", BUNDLE_UTIL_ASSERT),
    ("util/types", BUNDLE_UTIL_ASSERT),
    ("os", BUNDLE_MISC_T1),
    ("async_hooks", BUNDLE_MISC_T1),
    ("diagnostics_channel", BUNDLE_MISC_T1),
    ("querystring", BUNDLE_MISC_T1),
    ("url", BUNDLE_MISC_T1),
    ("string_decoder", BUNDLE_MISC_T1),
    ("timers", BUNDLE_MISC_T1),
    ("timers/promises", BUNDLE_MISC_T1),
    ("tty", BUNDLE_MISC_T1),
    ("readline", BUNDLE_MISC_T1),
    ("readline/promises", BUNDLE_MISC_T1),
    ("crypto", BUNDLE_CRYPTO_ZLIB),
    ("zlib", BUNDLE_CRYPTO_ZLIB),
    ("dns", BUNDLE_NET_DNS),
    ("dns/promises", BUNDLE_NET_DNS),
    ("dgram", BUNDLE_NET_DNS),
    ("net", BUNDLE_NET_DNS),
    ("tls", BUNDLE_TLS_HTTP),
    ("http", BUNDLE_TLS_HTTP),
    ("https", BUNDLE_TLS_HTTP),
    ("child_process", BUNDLE_PROC),
    ("worker_threads", BUNDLE_WORKER_VM_TEST),
    ("vm", BUNDLE_WORKER_VM_TEST),
    ("test", BUNDLE_WORKER_VM_TEST),
    ("wasi", BUNDLE_WASI),
];

/// Lazy Web globals installed on first access by `BUNDLE_WEB_CORE`.
pub const WEB_CORE_GLOBALS: &[&str] = &[
    "DOMException",
    "btoa",
    "atob",
    "TextEncoder",
    "TextDecoder",
    "URL",
    "URLSearchParams",
    "structuredClone",
    "Event",
    "CustomEvent",
    "MessageEvent",
    "CloseEvent",
    "EventTarget",
    "AbortSignal",
    "AbortController",
    "MessagePort",
    "MessageChannel",
    "Blob",
    "File",
    "FormData",
    "performance",
];

/// Lazy Web globals installed on first access by `BUNDLE_WEB_EXTRA`.
pub const WEB_EXTRA_GLOBALS: &[&str] = &[
    "crypto",
    "CryptoKey",
    "ReadableStream",
    "WritableStream",
    "TransformStream",
    "CompressionStream",
    "DecompressionStream",
    "CountQueuingStrategy",
    "ByteLengthQueuingStrategy",
    "Headers",
    "Request",
    "Response",
    "fetch",
    "WebSocket",
];

/// Single source of truth mapping negative `sho.ring_enter` status codes and
/// positive Linux errnos to `(POSIX code, human message)`.
pub const ERRNO_TABLE: &[(i32, &str, &str)] = &[
    // Negative `sho.ring_enter` status codes
    (RING_EPERM, "EACCES", "permission denied"),
    (RING_ECLOSED, "EBADF", "bad file descriptor"),
    (RING_EFAULT, "EFAULT", "bad address"),
    (RING_ELIMIT, "EMFILE", "resource limit exceeded"),
    (RING_EBUFFER_TOO_SMALL, "ERANGE", "buffer too small"),
    (RING_EINVAL, "EINVAL", "invalid argument"),
    (RING_ECANCELED, "ECANCELED", "operation canceled"),
    (RING_ENOENT, "ENOENT", "no such file or directory"),
    (RING_EIO, "EIO", "i/o error"),
    // Positive Linux errnos
    (1, "EPERM", "operation not permitted"),
    (2, "ENOENT", "no such file or directory"),
    (4, "EINTR", "interrupted system call"),
    (5, "EIO", "i/o error"),
    (9, "EBADF", "bad file descriptor"),
    (11, "EAGAIN", "resource temporarily unavailable"),
    (12, "ENOMEM", "not enough memory"),
    (13, "EACCES", "permission denied"),
    (14, "EFAULT", "bad address"),
    (17, "EEXIST", "file already exists"),
    (18, "EXDEV", "cross-device link not permitted"),
    (20, "ENOTDIR", "not a directory"),
    (21, "EISDIR", "illegal operation on a directory"),
    (22, "EINVAL", "invalid argument"),
    (24, "EMFILE", "too many open files"),
    (28, "ENOSPC", "no space left on device"),
    (32, "EPIPE", "broken pipe"),
    (36, "ENAMETOOLONG", "name too long"),
    (39, "ENOTEMPTY", "directory not empty"),
    (40, "ELOOP", "too many symbolic links encountered"),
    (98, "EADDRINUSE", "address already in use"),
    (99, "EADDRNOTAVAIL", "address not available"),
    (103, "ECONNABORTED", "software caused connection abort"),
    (104, "ECONNRESET", "connection reset by peer"),
    (107, "ENOTCONN", "socket is not connected"),
    (110, "ETIMEDOUT", "connection timed out"),
    (111, "ECONNREFUSED", "connection refused"),
    (113, "EHOSTUNREACH", "host is unreachable"),
    (125, "ECANCELED", "operation canceled"),
];

/// Lookup `(code, description)` for a negative ring status or positive Linux errno.
pub fn lookup_ring_errno(status: i32) -> (&'static str, &'static str) {
    for &(k, code, desc) in ERRNO_TABLE {
        if k == status {
            return (code, desc);
        }
    }
    ("EIO", "i/o error")
}

/// POSIX signal numbers shared by `globals.js` (`process.kill`) and `os.constants.signals`.
pub const SIGNAL_ENTRIES: &[(&str, u32)] = &[
    ("SIGHUP", 1),
    ("SIGINT", 2),
    ("SIGQUIT", 3),
    ("SIGILL", 4),
    ("SIGTRAP", 5),
    ("SIGABRT", 6),
    ("SIGBUS", 7),
    ("SIGFPE", 8),
    ("SIGKILL", 9),
    ("SIGUSR1", 10),
    ("SIGSEGV", 11),
    ("SIGUSR2", 12),
    ("SIGPIPE", 13),
    ("SIGALRM", 14),
    ("SIGTERM", 15),
    ("SIGSTKFLT", 16),
    ("SIGCHLD", 17),
    ("SIGCONT", 18),
    ("SIGSTOP", 19),
    ("SIGTSTP", 20),
    ("SIGTTIN", 21),
    ("SIGTTOU", 22),
    ("SIGURG", 23),
    ("SIGXCPU", 24),
    ("SIGXFSZ", 25),
    ("SIGVTALRM", 26),
    ("SIGPROF", 27),
    ("SIGWINCH", 28),
    ("SIGIO", 29),
    ("SIGPWR", 30),
    ("SIGSYS", 31),
];

/// Kernel ring ABI constants exported to Node JS bundles (`fs.js`, `wasi.js`).
const ABI_CONSTANTS: &[(&str, u64)] = &[
    ("FS_OPEN_READ", FS_OPEN_READ as u64),
    ("FS_OPEN_WRITE", FS_OPEN_WRITE as u64),
    ("FS_OPEN_CREATE", FS_OPEN_CREATE as u64),
    ("FS_OPEN_TRUNC", FS_OPEN_TRUNC as u64),
    ("FS_OPEN_APPEND", FS_OPEN_APPEND as u64),
    ("FS_OPEN_EXCL", FS_OPEN_EXCL as u64),
    ("FS_OPEN_DIRECTORY", FS_OPEN_DIRECTORY as u64),
    ("FS_OPEN_NOFOLLOW", FS_OPEN_NOFOLLOW as u64),
    ("CLOCK_REALTIME_NS", CLOCK_REALTIME_NS as u64),
    ("CLOCK_MONOTONIC_NS", CLOCK_MONOTONIC_NS as u64),
    ("CLOCK_REALTIME_RES", CLOCK_REALTIME_RES as u64),
    ("CLOCK_MONOTONIC_RES", CLOCK_MONOTONIC_RES as u64),
    ("FS_UTIME_NOW", FS_UTIME_NOW as u64),
    ("FS_UTIME_OMIT", FS_UTIME_OMIT as u64),
];

fn set_data_prop(rt: &mut Runtime, obj: crate::value::GcRef, key: &str, val: JsValue) {
    let sym = rt.interner.intern(key);
    rt.define_own_data_property(obj, sym, val, PropertyAttrs::DATA_DEFAULT);
}

fn alloc_str_array(rt: &mut Runtime, items: &[&str]) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    let mut vals = Vec::with_capacity(items.len());
    for &s in items {
        let v = rt.alloc_string(s);
        rt.root(v)?;
        vals.push(v);
    }
    Ok(rt.alloc_array(vals))
}

/// Builds the JS `manifest` object exposed to `globals.js` via `b.nodeManifest()`.
pub(super) fn build_js_manifest(rt: &mut Runtime) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    let root_val = rt.alloc_ordinary_object();
    let root_ref = root_val.as_object_ref().unwrap();
    rt.root(root_val)?;

    // 1. `bundles`: `{ webCore: 1, webExtra: 2, ... }`
    let bundles_val = rt.alloc_ordinary_object();
    let bundles_ref = bundles_val.as_object_ref().unwrap();
    rt.root(bundles_val)?;
    for (id, &(name, _)) in NODE_BUNDLE_SOURCES.iter().enumerate() {
        set_data_prop(&mut rt, bundles_ref, name, JsValue::from_i32(id as i32));
    }
    set_data_prop(&mut rt, root_ref, "bundles", bundles_val);

    // 2. `moduleBundles`: `{ path: 3, fs: 4, ... }` (null-prototype map)
    let mod_bundles_ref = rt.alloc_object_with_proto(None);
    let mod_bundles_val = JsValue::from_object(mod_bundles_ref);
    rt.root(mod_bundles_val)?;
    for &(name, bundle_id) in MODULE_BUNDLE_MAP {
        set_data_prop(
            &mut rt,
            mod_bundles_ref,
            name,
            JsValue::from_i32(bundle_id as i32),
        );
    }
    set_data_prop(&mut rt, root_ref, "moduleBundles", mod_bundles_val);

    // 3. `webCoreGlobals` / `webExtraGlobals`
    let web_core = alloc_str_array(&mut rt, WEB_CORE_GLOBALS)?;
    rt.root(web_core)?;
    set_data_prop(&mut rt, root_ref, "webCoreGlobals", web_core);
    let web_extra = alloc_str_array(&mut rt, WEB_EXTRA_GLOBALS)?;
    rt.root(web_extra)?;
    set_data_prop(&mut rt, root_ref, "webExtraGlobals", web_extra);

    // 4. `errnoMap`: `{ [-1]: ['EACCES', 'permission denied'], ... }`
    let errno_ref = rt.alloc_object_with_proto(None);
    let errno_val = JsValue::from_object(errno_ref);
    rt.root(errno_val)?;
    for &(key, code, desc) in ERRNO_TABLE {
        let mut inner = rt.shadow_scope();
        let code_v = inner.alloc_string(code);
        inner.root(code_v)?;
        let desc_v = inner.alloc_string(desc);
        inner.root(desc_v)?;
        let pair = inner.alloc_array(vec![code_v, desc_v]);
        inner.root(pair)?;
        let key_s = key.to_string();
        set_data_prop(&mut inner, errno_ref, &key_s, pair);
    }
    set_data_prop(&mut rt, root_ref, "errnoMap", errno_val);

    // 5. `osErrno`: `{ EPERM: 1, ENOENT: 2, ... }` (positive Linux errnos by name)
    let os_errno_val = rt.alloc_ordinary_object();
    let os_errno_ref = os_errno_val.as_object_ref().unwrap();
    rt.root(os_errno_val)?;
    for &(key, code, _) in ERRNO_TABLE {
        if key > 0 {
            set_data_prop(&mut rt, os_errno_ref, code, JsValue::from_i32(key));
        }
    }
    set_data_prop(&mut rt, root_ref, "osErrno", os_errno_val);

    // 6. `signals`: `{ SIGHUP: 1, ... }`
    let sig_val = rt.alloc_ordinary_object();
    let sig_ref = sig_val.as_object_ref().unwrap();
    rt.root(sig_val)?;
    for &(name, num) in SIGNAL_ENTRIES {
        set_data_prop(&mut rt, sig_ref, name, JsValue::from_i32(num as i32));
    }
    set_data_prop(&mut rt, root_ref, "signals", sig_val);

    // 7. `abi`: `FS_OPEN_*`, `CLOCK_*`, `FS_UTIME_*` from `sho-abi::ring`
    let abi_val = rt.alloc_ordinary_object();
    let abi_ref = abi_val.as_object_ref().unwrap();
    rt.root(abi_val)?;
    for &(name, val) in ABI_CONSTANTS {
        set_data_prop(&mut rt, abi_ref, name, JsValue::from_number(val as f64));
    }
    set_data_prop(&mut rt, root_ref, "abi", abi_val);

    Ok(root_val)
}

#[cfg(test)]
mod tests {
    use super::{
        BUILTIN_MODULES, ERRNO_TABLE, MODULE_BUNDLE_MAP, NODE_BUNDLE_SOURCES, SIGNAL_ENTRIES,
        WEB_CORE_GLOBALS, WEB_EXTRA_GLOBALS,
    };

    #[test]
    fn node_manifest_tables_are_consistent_and_unique() {
        for &(mod_name, bundle_id) in MODULE_BUNDLE_MAP {
            assert!(
                (1..NODE_BUNDLE_SOURCES.len()).contains(&(bundle_id as usize)),
                "module `{mod_name}` points to invalid bundle_id {bundle_id}"
            );
            assert!(
                BUILTIN_MODULES.contains(&mod_name),
                "module `{mod_name}` missing from BUILTIN_MODULES"
            );
        }
        let mut seen_mods = std::collections::HashSet::new();
        for &(mod_name, _) in MODULE_BUNDLE_MAP {
            assert!(seen_mods.insert(mod_name), "duplicate module `{mod_name}`");
        }
        let mut seen_errnos = std::collections::HashSet::new();
        for &(errno, _, _) in ERRNO_TABLE {
            assert!(seen_errnos.insert(errno), "duplicate errno {errno}");
        }
        let mut seen_sigs = std::collections::HashSet::new();
        for &(sig, _) in SIGNAL_ENTRIES {
            assert!(seen_sigs.insert(sig), "duplicate signal `{sig}`");
        }
        for g in WEB_CORE_GLOBALS.iter().chain(WEB_EXTRA_GLOBALS.iter()) {
            assert!(
                crate::node::LAZY_NODE_GLOBALS.contains(g),
                "web global `{g}` missing from LAZY_NODE_GLOBALS"
            );
        }
    }

    #[test]
    fn portable_node_bundles_compile_and_roundtrip_metadata() {
        use crate::compiler::{compile_program_portable, decode_program_meta, encode_program_meta};
        use crate::parser::parse_program;

        for (idx, &(name, src)) in NODE_BUNDLE_SOURCES.iter().enumerate() {
            let prog = parse_program(src, false)
                .unwrap_or_else(|e| panic!("parse bundle `{name}` failed: {e}"));
            let compiled = compile_program_portable(idx as u32, &prog)
                .unwrap_or_else(|e| panic!("portable compile `{name}` failed: {e}"));
            assert!(compiled.wasm.starts_with(b"\0asm\x01\x00\x00\x00"));
            assert!(!compiled.funcs.is_empty());

            let encoded = encode_program_meta(&compiled);
            let mut padded = encoded.clone();
            padded.extend_from_slice(&[0u8; 64]);
            let decoded = decode_program_meta(&padded)
                .unwrap_or_else(|| panic!("decode metadata for `{name}` failed"));
            assert_eq!(decoded.funcs.len(), compiled.funcs.len());
            assert_eq!(decoded.const_strings.len(), compiled.const_strings.len());
            assert_eq!(decoded.const_syms.len(), compiled.const_syms.len());
            assert_eq!(decoded.const_shapes, compiled.const_shapes);
            assert_eq!(decoded.const_bigints, compiled.const_bigints);
            assert_eq!(decoded.template_sites.len(), compiled.template_sites.len());
            assert_eq!(decoded.env_metas, compiled.env_metas);
        }
    }
}
