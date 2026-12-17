//! Dense, `Send + Sync` reference-counted string interning pool.
//!
//! Replaces `Rc<str>` / `Arc<str>` + `BTreeMap<String, Weak<str>>` so:
//! - Interned handles ([`AtomId`]) are 4-byte `Copy` integers (no atomic
//!   `lock xadd` overhead on x86-64 and no 16-byte fat pointers).
//! - Every string is stored exactly once in a contiguous slot table with an
//!   open-addressed hash index (zero duplicate key storage).
//! - Dead strings are reclaimed immediately when their refcount hits zero and
//!   total interned byte footprint is accounted exactly against [`Dom`]'s
//!   memory cap.

use crate::{DomError, Result};

/// Opaque 32-bit interned string handle inside a [`StringPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AtomId(u32);

impl AtomId {
    /// Handle for the canonical empty string `""` (pinned permanently at slot 0).
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

struct PoolEntry {
    text: String,
    hash: u64,
    refs: u32,
}

/// Sentinel values in the open-addressed bucket table.
const BUCKET_EMPTY: u32 = 0;
const BUCKET_TOMBSTONE: u32 = u32::MAX;

/// Reference-counted string interning pool with exact byte accounting.
pub struct StringPool {
    entries: Vec<Option<PoolEntry>>,
    free: Vec<u32>,
    buckets: Vec<u32>,
    occupied: usize,
    tombstones: usize,
    total_bytes: usize,
}

impl Default for StringPool {
    fn default() -> Self {
        Self::new()
    }
}

impl StringPool {
    /// Creates an empty pool with [`AtomId::EMPTY`] permanently pinned at slot 0.
    pub fn new() -> Self {
        let mut entries = Vec::with_capacity(64);
        entries.push(Some(PoolEntry {
            text: String::new(),
            hash: fnv1a(b""),
            refs: u32::MAX,
        }));
        Self {
            entries,
            free: Vec::new(),
            buckets: vec![BUCKET_EMPTY; 64],
            occupied: 0,
            tombstones: 0,
            total_bytes: 0,
        }
    }

    /// Total UTF-8 bytes currently held by live interned strings.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of live non-empty interned strings.
    #[inline]
    pub fn live_strings(&self) -> usize {
        self.occupied
    }

    /// Resolves `id` to its interned `&str`.
    #[inline]
    pub fn get(&self, id: AtomId) -> &str {
        self.entries
            .get(id.0 as usize)
            .and_then(|slot| slot.as_ref())
            .map_or("", |e| e.text.as_str())
    }

    /// Increments the reference count of an existing [`AtomId`].
    #[inline]
    pub fn retain(&mut self, id: AtomId) {
        if id == AtomId::EMPTY {
            return;
        }
        if let Some(Some(entry)) = self.entries.get_mut(id.0 as usize) {
            entry.refs = entry.refs.saturating_add(1);
        }
    }

    /// Interns `s`, incrementing its reference count.
    ///
    /// If `s` is not yet interned, enforces `extra_bytes + self.total_bytes + s.len() <= max_bytes`.
    pub fn intern(&mut self, s: &str, other_bytes: usize, max_bytes: usize) -> Result<AtomId> {
        if s.is_empty() {
            return Ok(AtomId::EMPTY);
        }
        let hash = fnv1a(s.as_bytes());
        if let Some(existing) = self.find_bucket(s, hash) {
            let id = AtomId(self.buckets[existing]);
            if let Some(Some(entry)) = self.entries.get_mut(id.0 as usize) {
                entry.refs = entry.refs.saturating_add(1);
            }
            return Ok(id);
        }

        let new_total = self
            .total_bytes
            .checked_add(s.len())
            .and_then(|b| b.checked_add(other_bytes))
            .ok_or(DomError::Limit)?;
        if new_total > max_bytes {
            return Err(DomError::Limit);
        }

        if (self.occupied + self.tombstones + 1) * 10 >= self.buckets.len() * 7 {
            let new_cap = if self.occupied * 2 >= self.buckets.len() {
                self.buckets.len().checked_mul(2).ok_or(DomError::Limit)?
            } else {
                // Rehash in place to purge tombstones without growing.
                self.buckets.len()
            };
            self.rehash(new_cap);
        }

        let slot_idx = if let Some(idx) = self.free.pop() {
            idx
        } else {
            let idx = u32::try_from(self.entries.len()).map_err(|_| DomError::Limit)?;
            if idx == BUCKET_TOMBSTONE {
                return Err(DomError::Limit);
            }
            self.entries.push(None);
            idx
        };

        self.entries[slot_idx as usize] = Some(PoolEntry {
            text: s.to_owned(),
            hash,
            refs: 1,
        });
        self.total_bytes += s.len();
        self.occupied += 1;
        self.insert_bucket(slot_idx, hash);
        Ok(AtomId(slot_idx))
    }

    /// Decrements the reference count of `id` and immediately reclaims its
    /// backing `String` and byte count when the count reaches zero.
    pub fn release(&mut self, id: AtomId) {
        if id == AtomId::EMPTY {
            return;
        }
        let Some(Some(entry)) = self.entries.get_mut(id.0 as usize) else {
            return;
        };
        if entry.refs > 1 {
            entry.refs -= 1;
            return;
        }
        let Some(removed) = self.entries[id.0 as usize].take() else {
            return;
        };
        self.total_bytes = self.total_bytes.saturating_sub(removed.text.len());
        self.occupied = self.occupied.saturating_sub(1);
        self.remove_bucket(id.0, removed.hash);
        self.free.push(id.0);
    }

    fn find_bucket(&self, s: &str, hash: u64) -> Option<usize> {
        let mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.buckets[pos];
            if slot == BUCKET_EMPTY {
                return None;
            }
            if slot != BUCKET_TOMBSTONE
                && let Some(Some(entry)) = self.entries.get(slot as usize)
                && entry.hash == hash
                && entry.text == s
            {
                return Some(pos);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert_bucket(&mut self, slot_idx: u32, hash: u64) {
        let mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let cur = self.buckets[pos];
            if cur == BUCKET_EMPTY {
                self.buckets[pos] = slot_idx;
                return;
            }
            if cur == BUCKET_TOMBSTONE {
                self.buckets[pos] = slot_idx;
                self.tombstones = self.tombstones.saturating_sub(1);
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn remove_bucket(&mut self, slot_idx: u32, hash: u64) {
        let mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let cur = self.buckets[pos];
            if cur == BUCKET_EMPTY {
                return;
            }
            if cur == slot_idx {
                self.buckets[pos] = BUCKET_TOMBSTONE;
                self.tombstones += 1;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        self.buckets = vec![BUCKET_EMPTY; new_cap];
        self.tombstones = 0;
        let mask = new_cap - 1;
        for (idx, slot) in self.entries.iter().enumerate().skip(1) {
            if let Some(entry) = slot {
                let mut pos = (entry.hash as usize) & mask;
                while self.buckets[pos] != BUCKET_EMPTY {
                    pos = (pos + 1) & mask;
                }
                self.buckets[pos] = idx as u32;
            }
        }
    }
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
