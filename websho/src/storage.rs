//! Origin-partitioned in-memory Web Storage (`localStorage`) with strict
//! per-origin and global byte quotas.

use std::collections::BTreeMap;

/// Maximum retained bytes per origin (5 MiB, matching standard browser quotas).
pub const MAX_ORIGIN_STORAGE_BYTES: usize = 5 * 1024 * 1024;
/// Maximum retained bytes across all origins in one browser session (32 MiB).
pub const MAX_TOTAL_STORAGE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum distinct origins tracked in one session.
pub const MAX_STORAGE_ORIGINS: usize = 256;
/// Maximum entries per origin.
pub const MAX_KEYS_PER_ORIGIN: usize = 4_096;

#[derive(Default, Debug)]
struct OriginBucket {
    entries: BTreeMap<String, String>,
    bytes: usize,
}

/// Origin-scoped key/value storage store with byte-level quotas.
#[derive(Default, Debug)]
pub struct OriginStorage {
    origins: BTreeMap<String, OriginBucket>,
    total_bytes: usize,
}

impl OriginStorage {
    pub fn set(&mut self, origin: &str, key: String, value: String) -> Result<(), String> {
        let entry_bytes = key.len().saturating_add(value.len());
        if entry_bytes > MAX_ORIGIN_STORAGE_BYTES {
            return Err("QuotaExceededError: localStorage entry exceeds 5 MiB quota".to_owned());
        }
        if !self.origins.contains_key(origin) && self.origins.len() >= MAX_STORAGE_ORIGINS {
            return Err("QuotaExceededError: too many localStorage origins".to_owned());
        }
        let bucket = self.origins.entry(origin.to_owned()).or_default();
        let old_bytes = bucket
            .entries
            .get(&key)
            .map_or(0, |old| key.len() + old.len());
        if old_bytes == 0 && bucket.entries.len() >= MAX_KEYS_PER_ORIGIN {
            return Err("QuotaExceededError: localStorage key count exceeded".to_owned());
        }
        let next_origin_bytes = bucket
            .bytes
            .saturating_sub(old_bytes)
            .saturating_add(entry_bytes);
        let next_total_bytes = self
            .total_bytes
            .saturating_sub(old_bytes)
            .saturating_add(entry_bytes);
        if next_origin_bytes > MAX_ORIGIN_STORAGE_BYTES
            || next_total_bytes > MAX_TOTAL_STORAGE_BYTES
        {
            return Err("QuotaExceededError: localStorage byte quota exceeded".to_owned());
        }
        bucket.entries.insert(key, value);
        bucket.bytes = next_origin_bytes;
        self.total_bytes = next_total_bytes;
        Ok(())
    }

    pub fn remove(&mut self, origin: &str, key: &str) {
        if let Some(bucket) = self.origins.get_mut(origin)
            && let Some(old) = bucket.entries.remove(key)
        {
            let freed = key.len() + old.len();
            bucket.bytes = bucket.bytes.saturating_sub(freed);
            self.total_bytes = self.total_bytes.saturating_sub(freed);
        }
    }

    pub fn clear(&mut self, origin: &str) {
        if let Some(bucket) = self.origins.remove(origin) {
            self.total_bytes = self.total_bytes.saturating_sub(bucket.bytes);
        }
    }

    pub fn dump(&self, origin: &str) -> BTreeMap<String, String> {
        self.origins
            .get(origin)
            .map(|b| b.entries.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::OriginStorage;

    #[test]
    fn origin_storage_enforces_byte_quota_and_reclaims_on_remove() {
        let mut s = OriginStorage::default();
        let chunk = "x".repeat(2 * 1024 * 1024);
        s.set("https://a.test", "k1".to_owned(), chunk.clone())
            .expect("2 MiB fits");
        s.set("https://a.test", "k2".to_owned(), chunk.clone())
            .expect("4 MiB fits");
        let err = s
            .set("https://a.test", "k3".to_owned(), chunk)
            .expect_err("6 MiB exceeds 5 MiB quota");
        assert!(err.contains("QuotaExceededError"));

        s.remove("https://a.test", "k1");
        s.set("https://a.test", "k3".to_owned(), "ok".to_owned())
            .expect("reclaimed space");
    }
}
