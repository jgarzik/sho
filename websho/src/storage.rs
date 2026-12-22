//! Origin-partitioned in-memory Web Storage (`localStorage`).

use std::collections::BTreeMap;

/// Origin-scoped key/value storage store.
#[derive(Default, Debug)]
pub struct OriginStorage {
    origins: BTreeMap<String, BTreeMap<String, String>>,
}

impl OriginStorage {
    pub fn set(&mut self, origin: &str, key: String, value: String) {
        let map = self.origins.entry(origin.to_owned()).or_default();
        if map.len() < 4_096 || map.contains_key(&key) {
            map.insert(key, value);
        }
    }

    pub fn remove(&mut self, origin: &str, key: &str) {
        if let Some(map) = self.origins.get_mut(origin) {
            map.remove(key);
        }
    }

    pub fn clear(&mut self, origin: &str) {
        self.origins.remove(origin);
    }

    pub fn dump(&self, origin: &str) -> BTreeMap<String, String> {
        self.origins.get(origin).cloned().unwrap_or_default()
    }
}
