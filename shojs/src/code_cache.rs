//! Authenticated persistent disk code cache for `shojs` Cranelift Tier-2 artifacts.
//!
//! Uses `sha2::Sha256` and `hmac::Hmac<Sha256>` with a per-user `0600` 32-byte
//! key stored in `<cache_dir>/key` inside a verified `0700` user-owned
//! directory pinned via an `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` directory fd.
//! All file operations use `*at(dir_fd, ...)` (`openat`/`linkat`/`renameat`/
//! `unlinkat` with `O_NOFOLLOW`), preventing post-init path TOCTOU and symlink
//! substitution. Reads are strictly length-capped via `Read::take`, writes are
//! atomic (`O_CREAT | O_EXCL | O_NOFOLLOW` temp file + `renameat`), cache usage
//! is bounded with oldest-mtime eviction, and all errors fail open.
//!
//! Initialization is lazy (`OnceLock`) on the first `load()` or `store()` call
//! so cold tiny scripts that stay on baseline T1 pay zero filesystem overhead.

use std::env;
use std::ffi::{CStr, CString};
use std::fs::{self, DirBuilder, File};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use hmac::{Hmac, Mac};
use rand_core::{OsRng, RngCore};
use sha2::{Digest, Sha256};
use shoken::{CodeCache, CodeCacheKey};

type HmacSha256 = Hmac<Sha256>;

const KEY_FILE_NAME: &str = "key";
const KEY_BYTES: usize = 32;
const MAC_BYTES: usize = 32;
const MAX_ENTRY_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MAX_CACHE_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_MAX_CACHE_ENTRIES: usize = 512;

const ID_DOMAIN: &[u8] = b"shojs-code-cache-v1-id";
const MAC_DOMAIN: &[u8] = b"shojs-code-cache-v1-mac";

struct CacheState {
    dir_fd: OwnedFd,
    mac_key: [u8; KEY_BYTES],
    exe_stamp: [u8; 32],
    euid: u32,
}

/// Persistent HMAC-SHA256 authenticated disk cache implementing [`shoken::CodeCache`].
pub(crate) struct DiskCodeCache {
    dir: PathBuf,
    max_total_bytes: u64,
    max_entries: usize,
    state: OnceLock<Option<CacheState>>,
    tmp_seq: AtomicU64,
}

impl DiskCodeCache {
    /// Creates a lazy disk code cache rooted at `dir` with default size caps
    /// (64 MiB / 512 entries). Performs no filesystem I/O until first use.
    pub(crate) fn new(dir: PathBuf) -> Arc<Self> {
        Self::with_limits(dir, DEFAULT_MAX_CACHE_BYTES, DEFAULT_MAX_CACHE_ENTRIES)
    }

    pub(crate) fn with_limits(dir: PathBuf, max_total_bytes: u64, max_entries: usize) -> Arc<Self> {
        Arc::new(Self {
            dir,
            max_total_bytes,
            max_entries,
            state: OnceLock::new(),
            tmp_seq: AtomicU64::new(1),
        })
    }

    /// Resolves the default cache directory from `--code-cache-dir`,
    /// `SHO_CODE_CACHE_DIR`, `XDG_CACHE_HOME`, or `HOME`.
    ///
    /// Returns `None` when disabled by `--no-code-cache`, when filesystem
    /// access is denied (`policy.deny_fs`), or when ANY sandbox restriction is
    /// active and guest filesystem capabilities overlap the cache directory
    /// (preventing untrusted guest JS from reading `<cache_dir>/key` or forging
    /// authenticated `.shocache` machine code to escape the sandbox).
    pub(crate) fn from_cli(
        no_code_cache: bool,
        policy: &crate::sandbox::SandboxPolicy,
        override_dir: Option<&Path>,
    ) -> Option<Arc<dyn CodeCache>> {
        if no_code_cache || policy.deny_fs {
            return None;
        }
        let raw_dir = resolve_cache_dir(override_dir)?;
        let dir = crate::sandbox::resolve_canonical_prefix(&raw_dir);
        if policy.is_sandboxed()
            && (policy.fs_overlaps_dir(&raw_dir) || policy.fs_overlaps_dir(&dir))
        {
            return None;
        }
        Some(Self::new(dir))
    }

    fn init_state(&self) -> Option<&CacheState> {
        self.state
            .get_or_init(|| init_cache_state(&self.dir, &self.tmp_seq))
            .as_ref()
    }

    fn entry_name(st: &CacheState, key: &CodeCacheKey) -> CString {
        let mut hasher = Sha256::new();
        hasher.update(ID_DOMAIN);
        hasher.update(st.exe_stamp);
        hasher.update(key.to_key_bytes());
        let digest = hasher.finalize();
        let mut name = String::with_capacity(64 + 9);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(name, "{b:02x}");
        }
        name.push_str(".shocache");
        CString::new(name).expect("hex filename contains no interior NUL")
    }

    fn compute_mac(st: &CacheState, key: &CodeCacheKey, payload: &[u8]) -> [u8; MAC_BYTES] {
        let mut mac =
            HmacSha256::new_from_slice(&st.mac_key).expect("HMAC-SHA256 accepts 32-byte key");
        mac.update(MAC_DOMAIN);
        mac.update(&st.exe_stamp);
        mac.update(&key.to_key_bytes());
        mac.update(payload);
        let bytes = mac.finalize().into_bytes();
        let mut out = [0u8; MAC_BYTES];
        out.copy_from_slice(&bytes);
        out
    }

    fn verify_mac(st: &CacheState, key: &CodeCacheKey, mac_tag: &[u8], payload: &[u8]) -> bool {
        let Ok(mut mac) = HmacSha256::new_from_slice(&st.mac_key) else {
            return false;
        };
        mac.update(MAC_DOMAIN);
        mac.update(&st.exe_stamp);
        mac.update(&key.to_key_bytes());
        mac.update(payload);
        mac.verify_slice(mac_tag).is_ok()
    }

    fn evict_if_needed(&self, st: &CacheState) {
        let dir_fd = st.dir_fd.as_raw_fd();
        let Some(entries) = list_shocache_entries(dir_fd) else {
            return;
        };
        let mut total_bytes: u64 = entries.iter().fold(0u64, |acc, e| acc.saturating_add(e.1));
        if entries.len() <= self.max_entries && total_bytes <= self.max_total_bytes {
            return;
        }
        let mut files = entries;
        // Evict oldest-mtime entries first until within both byte and count caps.
        files.sort_unstable_by_key(|e| (e.2, e.3));
        let mut remaining_count = files.len();
        for (name, size, _, _) in files {
            if remaining_count <= self.max_entries && total_bytes <= self.max_total_bytes {
                break;
            }
            if unlink_at(dir_fd, &name) {
                remaining_count -= 1;
                total_bytes = total_bytes.saturating_sub(size);
            }
        }
    }
}

impl CodeCache for DiskCodeCache {
    fn hash_wasm(&self, wasm_bytes: &[u8]) -> [u8; 32] {
        let digest = Sha256::digest(wasm_bytes);
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
        let st = self.init_state()?;
        let dir_fd = st.dir_fd.as_raw_fd();
        let name = Self::entry_name(st, key);
        let file = open_file_at(
            dir_fd,
            &name,
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0,
        )?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.uid() != st.euid {
            return None;
        }
        let len = usize::try_from(meta.len()).ok()?;
        let max_total = MAC_BYTES + MAX_ENTRY_BYTES;
        if !(MAC_BYTES..=max_total).contains(&len) {
            return None;
        }
        // Strictly cap bytes read even if the file grows concurrently after fstat.
        let mut buf = Vec::with_capacity(len);
        file.take((max_total + 1) as u64)
            .read_to_end(&mut buf)
            .ok()?;
        if !(MAC_BYTES..=max_total).contains(&buf.len()) {
            return None;
        }
        let (tag, payload) = buf.split_at(MAC_BYTES);
        if !Self::verify_mac(st, key, tag, payload) {
            // Tampered or key-rotated entry: remove best-effort and fail open.
            let _ = unlink_at(dir_fd, &name);
            return None;
        }
        // Refresh mtime on verified cache hits so eviction behaves as LRU and
        // frequently used large built-in bundles are not displaced by cold kernels.
        // SAFETY: `dir_fd` is a pinned directory fd, `name` is NUL-terminated,
        // and `times = NULL` atomically sets atime/mtime to `UTIME_NOW` without
        // following symlinks (`AT_SYMLINK_NOFOLLOW`).
        let _ = unsafe {
            libc::utimensat(
                dir_fd,
                name.as_ptr(),
                std::ptr::null(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        Some(payload.to_vec())
    }

    fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
        if artifact.len() > MAX_ENTRY_BYTES {
            return;
        }
        let Some(st) = self.init_state() else {
            return;
        };
        let dir_fd = st.dir_fd.as_raw_fd();
        let tag = Self::compute_mac(st, key, artifact);
        let final_name = Self::entry_name(st, key);
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_name = CString::new(format!(".tmp.{}.{seq}", std::process::id()))
            .expect("tmp filename contains no interior NUL");

        let write_ok = (|| -> std::io::Result<()> {
            let mut file = open_file_at(
                dir_fd,
                &tmp_name,
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            )
            .ok_or_else(std::io::Error::last_os_error)?;
            file.write_all(&tag)?;
            file.write_all(artifact)?;
            file.flush()?;
            Ok(())
        })();

        if write_ok.is_err() {
            let _ = unlink_at(dir_fd, &tmp_name);
            return;
        }
        if !rename_at(dir_fd, &tmp_name, &final_name) {
            let _ = unlink_at(dir_fd, &tmp_name);
            return;
        }
        self.evict_if_needed(st);
    }
}

fn resolve_cache_dir(override_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = override_dir {
        return Some(dir.to_path_buf());
    }
    if let Some(env_dir) = env::var_os("SHO_CODE_CACHE_DIR")
        && !env_dir.is_empty()
    {
        return Some(PathBuf::from(env_dir));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("shojs").join("code-cache"));
    }
    let home = env::var_os("HOME")?;
    if home.is_empty() {
        return None;
    }
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("shojs")
            .join("code-cache"),
    )
}

fn current_exe_stamp() -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    if let Ok(meta) = fs::metadata("/proc/self/exe") {
        hasher.update(meta.dev().to_le_bytes());
        hasher.update(meta.ino().to_le_bytes());
        hasher.update(meta.size().to_le_bytes());
        hasher.update(meta.mtime().to_le_bytes());
        hasher.update(meta.mtime_nsec().to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn open_verified_dir_fd(dir: &Path, euid: u32) -> Option<OwnedFd> {
    let c_dir = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c_dir` is a valid NUL-terminated path; returned fd is checked >= 0.
    let raw = unsafe {
        libc::open(
            c_dir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if raw < 0 {
        return None;
    }
    // SAFETY: `raw` is a newly opened valid file descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(raw) };
    // SAFETY: `libc::stat` is a plain C struct valid when zero-initialized before `fstat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `owned` is a valid open fd and `st` is writable.
    if unsafe { libc::fstat(owned.as_raw_fd(), &raw mut st) } != 0 {
        return None;
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return None;
    }
    if st.st_uid != euid || (st.st_mode & 0o077) != 0 {
        return None;
    }
    Some(owned)
}

fn open_file_at(
    dir_fd: RawFd,
    name: &CStr,
    flags: libc::c_int,
    mode: libc::mode_t,
) -> Option<File> {
    // SAFETY: `dir_fd` is a pinned open directory fd and `name` is NUL-terminated.
    let raw = unsafe { libc::openat(dir_fd, name.as_ptr(), flags, mode) };
    if raw < 0 {
        return None;
    }
    // SAFETY: `raw` is a newly opened valid file descriptor.
    Some(unsafe { File::from_raw_fd(raw) })
}

fn unlink_at(dir_fd: RawFd, name: &CStr) -> bool {
    // SAFETY: `dir_fd` is valid and `name` is NUL-terminated.
    unsafe { libc::unlinkat(dir_fd, name.as_ptr(), 0) == 0 }
}

fn rename_at(dir_fd: RawFd, from: &CStr, to: &CStr) -> bool {
    // SAFETY: `dir_fd` is valid and both names are NUL-terminated.
    unsafe { libc::renameat(dir_fd, from.as_ptr(), dir_fd, to.as_ptr()) == 0 }
}

fn link_at(dir_fd: RawFd, from: &CStr, to: &CStr) -> bool {
    // SAFETY: `dir_fd` is valid and both names are NUL-terminated.
    unsafe { libc::linkat(dir_fd, from.as_ptr(), dir_fd, to.as_ptr(), 0) == 0 }
}

/// Lists regular `*.shocache` entries inside pinned `dir_fd` returning
/// `(name, byte_size, mtime_sec, mtime_nsec)`.
fn list_shocache_entries(dir_fd: RawFd) -> Option<Vec<(CString, u64, i64, i64)>> {
    // Duplicate `dir_fd` so `fdopendir` / `closedir` does not close the pinned handle.
    // SAFETY: `dir_fd` is a valid open directory descriptor.
    let dup_fd = unsafe { libc::fcntl(dir_fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        return None;
    }
    // SAFETY: `dup_fd` is exclusively owned and transferred to `fdopendir`.
    let dirp = unsafe { libc::fdopendir(dup_fd) };
    if dirp.is_null() {
        // SAFETY: `fdopendir` failed, so we still own `dup_fd`.
        unsafe { libc::close(dup_fd) };
        return None;
    }
    // `F_DUPFD_CLOEXEC` shares the open file description's directory offset
    // with `dir_fd`; rewind so repeated eviction scans always read from entry 0.
    // SAFETY: `dirp` is a valid open `DIR*`.
    unsafe { libc::rewinddir(dirp) };
    let mut out = Vec::new();
    loop {
        // SAFETY: `dirp` is a valid open `DIR*`.
        let ent = unsafe { libc::readdir(dirp) };
        if ent.is_null() {
            break;
        }
        // SAFETY: `d_name` in a returned `dirent` is NUL-terminated.
        let cname = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
        if !cname.to_bytes().ends_with(b".shocache") {
            continue;
        }
        // SAFETY: `libc::stat` is a plain C POD struct valid when zero-initialized before `fstatat`.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `dir_fd` and `cname` are valid; `AT_SYMLINK_NOFOLLOW` avoids symlinks.
        let rc = unsafe {
            libc::fstatat(
                dir_fd,
                cname.as_ptr(),
                &raw mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            continue;
        }
        out.push((
            cname.to_owned(),
            st.st_size.max(0) as u64,
            st.st_mtime,
            st.st_mtime_nsec,
        ));
    }
    // SAFETY: `dirp` is valid and closes `dup_fd` as well.
    unsafe { libc::closedir(dirp) };
    Some(out)
}

fn init_cache_state(dir: &Path, tmp_seq: &AtomicU64) -> Option<CacheState> {
    // SAFETY: `geteuid()` has no preconditions.
    let euid = unsafe { libc::geteuid() };

    // Create missing directories with 0700, then ALWAYS open and verify via
    // `O_DIRECTORY | O_NOFOLLOW` + `fstat` (catches pre-existing 0755/0777 dirs,
    // foreign owners, and symlink races during create).
    if fs::symlink_metadata(dir).is_err() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .ok()?;
    }
    let dir_fd = open_verified_dir_fd(dir, euid)?;
    let mac_key = load_or_create_key(dir_fd.as_raw_fd(), euid, tmp_seq)?;
    let exe_stamp = current_exe_stamp();
    Some(CacheState {
        dir_fd,
        mac_key,
        exe_stamp,
        euid,
    })
}

fn read_verified_key(dir_fd: RawFd, key_name: &CStr, euid: u32) -> Option<[u8; KEY_BYTES]> {
    let mut file = open_file_at(
        dir_fd,
        key_name,
        libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        0,
    )?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != KEY_BYTES as u64 {
        return None;
    }
    if meta.uid() != euid || (meta.mode() & 0o077) != 0 {
        return None;
    }
    let mut key = [0u8; KEY_BYTES];
    file.read_exact(&mut key).ok()?;
    Some(key)
}

fn load_or_create_key(dir_fd: RawFd, euid: u32, tmp_seq: &AtomicU64) -> Option<[u8; KEY_BYTES]> {
    let key_name = CString::new(KEY_FILE_NAME).expect("static key name");
    if let Some(k) = read_verified_key(dir_fd, &key_name, euid) {
        return Some(k);
    }

    let mut fresh = [0u8; KEY_BYTES];
    OsRng.fill_bytes(&mut fresh);

    let seq = tmp_seq.fetch_add(1, Ordering::Relaxed);
    let tmp_name =
        CString::new(format!(".key.tmp.{}.{seq}", std::process::id())).expect("tmp key name");
    let write_res = (|| -> std::io::Result<()> {
        let mut f = open_file_at(
            dir_fd,
            &tmp_name,
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
        .ok_or_else(std::io::Error::last_os_error)?;
        f.write_all(&fresh)?;
        f.flush()?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = unlink_at(dir_fd, &tmp_name);
        return read_verified_key(dir_fd, &key_name, euid);
    }

    // Use `linkat` so concurrent first-run processes never overwrite a winning key.
    let linked = link_at(dir_fd, &tmp_name, &key_name);
    let _ = unlink_at(dir_fd, &tmp_name);
    if linked {
        Some(fresh)
    } else {
        read_verified_key(dir_fd, &key_name, euid)
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use shoken::{Engine, Imports, Instance, InstanceConfig, Val};

    use super::*;

    fn temp_cache_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "shojs-code-cache-test-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn minimal_add_wasm() -> Vec<u8> {
        vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ]
    }

    #[test]
    fn disk_cache_authenticates_roundtrip_and_rejects_tampering() {
        let dir = temp_cache_dir("roundtrip");
        let cache = DiskCodeCache::new(dir.clone());
        let wasm = minimal_add_wasm();
        let engine = Engine::new().with_code_cache(cache.clone());

        // Cold compile creates 0700 dir, 0600 key, and stores authenticated cache file.
        let m1 = engine.compile_optimized(&wasm).expect("cold compile");
        let dir_meta = fs::metadata(&dir).expect("dir created");
        assert_eq!(dir_meta.permissions().mode() & 0o777, 0o700);
        let key_meta = fs::metadata(dir.join(KEY_FILE_NAME)).expect("key created");
        assert_eq!(key_meta.permissions().mode() & 0o777, 0o600);

        let cache_files: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("shocache"))
            .collect();
        assert_eq!(cache_files.len(), 1);

        // Warm compile hits disk cache cleanly and executes identically.
        let m2 = engine.compile_optimized(&wasm).expect("warm compile");
        for m in [m1, m2] {
            let mut inst =
                Instance::instantiate(m, &Imports::new(), InstanceConfig::default()).unwrap();
            assert_eq!(
                inst.call("add", &[Val::I32(13), Val::I32(29)]),
                Ok(vec![Val::I32(42)])
            );
        }

        // Tamper 1 byte in the cached payload -> MAC verification rejects and
        // fails open cleanly to recompile!
        let mut raw = fs::read(&cache_files[0]).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&cache_files[0], &raw).unwrap();

        let key = CodeCacheKey::for_cranelift(cache.hash_wasm(&wasm), engine.config());
        assert!(cache.load(&key).is_none(), "tampered MAC must return None");
        let m3 = engine
            .compile_optimized(&wasm)
            .expect("fail-open recompile");
        let mut inst =
            Instance::instantiate(m3, &Imports::new(), InstanceConfig::default()).unwrap();
        assert_eq!(
            inst.call("add", &[Val::I32(100), Val::I32(23)]),
            Ok(vec![Val::I32(123)])
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_cache_rejects_world_readable_dir_and_symlink_dir() {
        // 1. Pre-existing 0755 directory must fail open (refuse to write key/entries).
        let open_dir = temp_cache_dir("mode755");
        fs::create_dir_all(&open_dir).unwrap();
        fs::set_permissions(&open_dir, fs::Permissions::from_mode(0o755)).unwrap();
        let cache = DiskCodeCache::new(open_dir.clone());
        let key = CodeCacheKey::for_cranelift([0x11; 32], shoken::CompileConfig::default());
        cache.store(&key, b"payload");
        assert!(cache.load(&key).is_none());
        assert!(!open_dir.join(KEY_FILE_NAME).exists());
        let _ = fs::remove_dir_all(&open_dir);

        // 2. Symlink cache directory must fail open (O_NOFOLLOW rejects it).
        let target_dir = temp_cache_dir("sym_target");
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&target_dir)
            .unwrap();
        let link_dir = temp_cache_dir("sym_link");
        std::os::unix::fs::symlink(&target_dir, &link_dir).unwrap();
        let sym_cache = DiskCodeCache::new(link_dir.clone());
        sym_cache.store(&key, b"payload");
        assert!(sym_cache.load(&key).is_none());
        assert!(!target_dir.join(KEY_FILE_NAME).exists());
        let _ = fs::remove_file(&link_dir);
        let _ = fs::remove_dir_all(&target_dir);
    }

    #[test]
    fn disk_cache_enforces_entry_cap_and_cli_sandbox_disabling() {
        use crate::sandbox::SandboxPolicy;

        let unsandboxed = SandboxPolicy::default();
        assert!(
            DiskCodeCache::from_cli(true, &unsandboxed, Some(Path::new("/tmp/sho_cc"))).is_none()
        );
        assert!(
            DiskCodeCache::from_cli(false, &unsandboxed, Some(Path::new("/tmp/sho_cc"))).is_some()
        );

        let deny_fs = SandboxPolicy {
            deny_fs: true,
            ..SandboxPolicy::default()
        };
        assert!(DiskCodeCache::from_cli(false, &deny_fs, Some(Path::new("/tmp/sho_cc"))).is_none());

        // Sandboxed (`--deny-run --deny-net`) with implicit `/` RW overlaps every cache dir -> disabled.
        let deny_run_net = SandboxPolicy {
            deny_run: true,
            deny_net: true,
            ..SandboxPolicy::default()
        };
        assert!(
            DiskCodeCache::from_cli(false, &deny_run_net, Some(Path::new("/tmp/sho_cc"))).is_none()
        );

        // Explicit `--allow-write` overlapping `<cache_dir>` -> disabled.
        let overlap_write = SandboxPolicy {
            deny_run: true,
            allow_read: vec![PathBuf::from("/tmp/sho_cc_parent")],
            allow_write: vec![PathBuf::from("/tmp/sho_cc_parent")],
            ..SandboxPolicy::default()
        };
        assert!(
            DiskCodeCache::from_cli(
                false,
                &overlap_write,
                Some(Path::new("/tmp/sho_cc_parent/cache"))
            )
            .is_none()
        );

        // Disjoint `--allow-read` with sandboxed policy -> enabled.
        let disjoint_read = SandboxPolicy {
            deny_run: true,
            deny_net: true,
            allow_read: vec![PathBuf::from("/tmp/sho_work_only")],
            ..SandboxPolicy::default()
        };
        assert!(
            DiskCodeCache::from_cli(
                false,
                &disjoint_read,
                Some(Path::new("/tmp/sho_disjoint_cache"))
            )
            .is_some()
        );

        // Symlink + `..` traversal escaping into an `--allow-write` root -> disabled.
        let sym_base = temp_cache_dir("sym_dotdot");
        let work_sub = sym_base.join("work").join("sub");
        let decoy = sym_base.join("decoy");
        fs::create_dir_all(&work_sub).unwrap();
        fs::create_dir_all(&decoy).unwrap();
        let link = decoy.join("sym");
        std::os::unix::fs::symlink(&work_sub, &link).unwrap();
        let sym_policy = SandboxPolicy {
            deny_run: true,
            allow_read: vec![fs::canonicalize(sym_base.join("work")).unwrap()],
            allow_write: vec![fs::canonicalize(sym_base.join("work")).unwrap()],
            ..SandboxPolicy::default()
        };
        let escaping_cache = link.join("..").join("cache");
        assert!(
            DiskCodeCache::from_cli(false, &sym_policy, Some(&escaping_cache)).is_none(),
            "symlink/.. cache dir escaping into allow_write root MUST disable DiskCodeCache"
        );
        let _ = fs::remove_dir_all(&sym_base);

        let dir = temp_cache_dir("evict");
        let cache = DiskCodeCache::with_limits(dir.clone(), 1024 * 1024, 2);
        for i in 0..4u8 {
            let key = CodeCacheKey::for_cranelift([i; 32], shoken::CompileConfig::default());
            cache.store(&key, &[i; 64]);
        }
        let count = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("shocache"))
            .count();
        assert!(count <= 2, "eviction must cap entries to 2, got {count}");
        let _ = fs::remove_dir_all(&dir);

        // LRU touch test: loading an older hot entry refreshes its mtime so it
        // survives eviction ahead of a newer cold entry.
        let lru_dir = temp_cache_dir("lru");
        let lru = DiskCodeCache::with_limits(lru_dir.clone(), 1024 * 1024, 2);
        let k_hot = CodeCacheKey::for_cranelift([10u8; 32], shoken::CompileConfig::default());
        let k_cold = CodeCacheKey::for_cranelift([20u8; 32], shoken::CompileConfig::default());
        let k_new = CodeCacheKey::for_cranelift([30u8; 32], shoken::CompileConfig::default());
        lru.store(&k_hot, b"hot-bundle");
        std::thread::sleep(std::time::Duration::from_millis(15));
        lru.store(&k_cold, b"cold-kernel");
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(lru.load(&k_hot).as_deref(), Some(b"hot-bundle".as_slice()));
        std::thread::sleep(std::time::Duration::from_millis(15));
        lru.store(&k_new, b"new-kernel");
        assert_eq!(
            lru.load(&k_hot).as_deref(),
            Some(b"hot-bundle".as_slice()),
            "recently loaded hot entry must survive LRU eviction"
        );
        assert!(
            lru.load(&k_cold).is_none(),
            "least-recently-used cold entry must be evicted"
        );
        let _ = fs::remove_dir_all(&lru_dir);
    }
}
