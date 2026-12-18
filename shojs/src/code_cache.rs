//! Authenticated persistent disk code cache for `shojs` Cranelift Tier-2 artifacts.
//!
//! Uses `sha2::Sha256` and `hmac::Hmac<Sha256>` with a per-user `0600` 32-byte
//! key stored in `<cache_dir>/key` (directory mode `0700`, `O_NOFOLLOW` on all
//! opens). Writes are atomic (`O_CREAT | O_EXCL | O_NOFOLLOW` temp file +
//! `rename`), bounded by byte and file-count caps with oldest-mtime eviction,
//! and strictly fail-open on any I/O, permission, corruption, or MAC error.
//!
//! Initialization is lazy (`OnceLock`) on the first `load()` or `store()` call
//! so cold tiny scripts that stay on baseline T1 pay zero filesystem overhead.

use std::env;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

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
    dir: PathBuf,
    mac_key: [u8; KEY_BYTES],
    exe_stamp: [u8; 32],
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
    /// `SHO_CODE_CACHE_DIR`, `XDG_CACHE_HOME`, or `HOME`. Returns `None` when
    /// disabled by `--no-code-cache` or filesystem-denying sandbox flags.
    pub(crate) fn from_cli(
        no_code_cache: bool,
        deny_all: bool,
        deny_fs: bool,
        override_dir: Option<&Path>,
    ) -> Option<Arc<dyn CodeCache>> {
        if no_code_cache || deny_all || deny_fs {
            return None;
        }
        let dir = resolve_cache_dir(override_dir)?;
        Some(Self::new(dir))
    }

    fn init_state(&self) -> Option<&CacheState> {
        self.state
            .get_or_init(|| init_cache_state(&self.dir, &self.tmp_seq))
            .as_ref()
    }

    fn entry_path(st: &CacheState, key: &CodeCacheKey) -> PathBuf {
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
        st.dir.join(name)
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
        let Ok(entries) = fs::read_dir(&st.dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total_bytes: u64 = 0;
        for ent in entries.flatten() {
            let path = ent.path();
            if path.extension().and_then(|e| e.to_str()) != Some("shocache") {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.file_type().is_file() {
                continue;
            }
            let size = meta.len();
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            total_bytes = total_bytes.saturating_add(size);
            files.push((path, size, mtime));
        }
        if files.len() <= self.max_entries && total_bytes <= self.max_total_bytes {
            return;
        }
        // Evict oldest-mtime entries first until within both byte and count caps.
        files.sort_unstable_by_key(|&(_, _, mtime)| mtime);
        let mut remaining_count = files.len();
        for (path, size, _) in files {
            if remaining_count <= self.max_entries && total_bytes <= self.max_total_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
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
        let path = Self::entry_path(st, key);
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
            .ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() {
            return None;
        }
        let len = usize::try_from(meta.len()).ok()?;
        if !(MAC_BYTES..=MAC_BYTES + MAX_ENTRY_BYTES).contains(&len) {
            return None;
        }
        let mut buf = Vec::with_capacity(len);
        file.read_to_end(&mut buf).ok()?;
        if buf.len() < MAC_BYTES {
            return None;
        }
        let (tag, payload) = buf.split_at(MAC_BYTES);
        if !Self::verify_mac(st, key, tag, payload) {
            // Tampered or key-rotated entry: remove best-effort and fail open.
            let _ = fs::remove_file(&path);
            return None;
        }
        Some(payload.to_vec())
    }

    fn store(&self, key: &CodeCacheKey, artifact: &[u8]) {
        if artifact.len() > MAX_ENTRY_BYTES {
            return;
        }
        let Some(st) = self.init_state() else {
            return;
        };
        let tag = Self::compute_mac(st, key, artifact);
        let final_path = Self::entry_path(st, key);
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = st.dir.join(format!(".tmp.{}.{seq}", std::process::id()));

        let write_ok = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&tmp_path)?;
            file.write_all(&tag)?;
            file.write_all(artifact)?;
            file.flush()?;
            Ok(())
        })();

        if write_ok.is_err() {
            let _ = fs::remove_file(&tmp_path);
            return;
        }
        if fs::rename(&tmp_path, &final_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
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

fn init_cache_state(dir: &Path, tmp_seq: &AtomicU64) -> Option<CacheState> {
    // Reject symlinks on the cache directory itself and create with 0700.
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if !meta.file_type().is_dir() {
                return None;
            }
        }
        Err(_) => {
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .ok()?;
        }
    }

    let key_path = dir.join(KEY_FILE_NAME);
    let mac_key = load_or_create_key(dir, &key_path, tmp_seq)?;
    let exe_stamp = current_exe_stamp();
    Some(CacheState {
        dir: dir.to_path_buf(),
        mac_key,
        exe_stamp,
    })
}

fn read_verified_key(key_path: &Path) -> Option<[u8; KEY_BYTES]> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(key_path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != KEY_BYTES as u64 {
        return None;
    }
    // Verify current effective UID owns the key file and no group/other bits are set.
    // SAFETY: `geteuid()` has no preconditions.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid || (meta.mode() & 0o077) != 0 {
        return None;
    }
    let mut key = [0u8; KEY_BYTES];
    file.read_exact(&mut key).ok()?;
    Some(key)
}

fn load_or_create_key(dir: &Path, key_path: &Path, tmp_seq: &AtomicU64) -> Option<[u8; KEY_BYTES]> {
    if let Some(k) = read_verified_key(key_path) {
        return Some(k);
    }

    let mut fresh = [0u8; KEY_BYTES];
    OsRng.fill_bytes(&mut fresh);

    let seq = tmp_seq.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".key.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp_path)?;
        f.write_all(&fresh)?;
        f.flush()?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return read_verified_key(key_path);
    }

    // Use `hard_link` so concurrent first-run processes never overwrite a winning key.
    match fs::hard_link(&tmp_path, key_path) {
        Ok(()) => {
            let _ = fs::remove_file(&tmp_path);
            Some(fresh)
        }
        Err(_) => {
            let _ = fs::remove_file(&tmp_path);
            read_verified_key(key_path)
        }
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
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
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

        // Cold compile creates key (0600) and stores authenticated cache file.
        let m1 = engine.compile_optimized(&wasm).expect("cold compile");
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
        // Recompile succeeds fail-open and re-populates a valid authenticated entry.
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
    fn disk_cache_enforces_entry_cap_and_cli_sandbox_disabling() {
        assert!(DiskCodeCache::from_cli(true, false, false, Some(Path::new("/tmp"))).is_none());
        assert!(DiskCodeCache::from_cli(false, true, false, Some(Path::new("/tmp"))).is_none());
        assert!(DiskCodeCache::from_cli(false, false, true, Some(Path::new("/tmp"))).is_none());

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
    }
}
