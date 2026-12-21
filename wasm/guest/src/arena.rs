//! Packed generational handle table (`GenHandle` + `GenArena<T>`).
//!
//! Handle layout (`u64`):
//! - low 32 bits: 1-based slot index (`0` is reserved as invalid/null)
//! - high 32 bits: non-zero generation counter incremented on every removal
//!   so stale handles fail ABA checks deterministically.

/// Opaque non-zero generational handle into a [`GenArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct GenHandle(pub u64);

impl GenHandle {
    /// Sentinel invalid handle (`0`).
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn from_parts(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | ((index as u64) + 1))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        (self.0 & 0xFFFF_FFFF) != 0 && (self.0 >> 32) != 0
    }

    #[inline]
    pub const fn index(self) -> Option<usize> {
        let low = (self.0 & 0xFFFF_FFFF) as u32;
        if low == 0 {
            None
        } else {
            Some((low - 1) as usize)
        }
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// O(1) generational arena with free-list slot reuse and ABA protection.
pub struct GenArena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
}

impl<T> Default for GenArena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> GenArena<T> {
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free: Vec::new(),
            live: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Inserts `value` and returns its generational [`GenHandle`].
    pub fn insert(&mut self, value: T) -> GenHandle {
        self.live += 1;
        if let Some(idx) = self.free.pop() {
            let slot = &mut self.slots[idx as usize];
            slot.value = Some(value);
            GenHandle::from_parts(idx, slot.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Slot {
                generation: 1,
                value: Some(value),
            });
            GenHandle::from_parts(idx, 1)
        }
    }

    #[inline]
    pub fn get(&self, handle: GenHandle) -> Option<&T> {
        let idx = handle.index()?;
        let slot = self.slots.get(idx)?;
        if slot.generation != handle.generation() {
            return None;
        }
        slot.value.as_ref()
    }

    #[inline]
    pub fn get_mut(&mut self, handle: GenHandle) -> Option<&mut T> {
        let idx = handle.index()?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != handle.generation() {
            return None;
        }
        slot.value.as_mut()
    }

    /// Removes the entry for `handle`, bumping its slot generation to
    /// invalidate all outstanding copies of `handle`.
    pub fn remove(&mut self, handle: GenHandle) -> Option<T> {
        let idx = handle.index()?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != handle.generation() {
            return None;
        }
        let val = slot.value.take()?;
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation == 0 {
            slot.generation = 1;
        }
        self.free.push(idx as u32);
        self.live -= 1;
        Some(val)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
        self.live = 0;
    }

    pub fn iter(&self) -> impl Iterator<Item = (GenHandle, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value
                .as_ref()
                .map(|v| (GenHandle::from_parts(idx as u32, slot.generation), v))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{GenArena, GenHandle};

    #[test]
    fn gen_arena_insert_get_remove_and_aba_invalidation() {
        let mut arena = GenArena::new();
        assert!(arena.is_empty());
        assert_eq!(arena.get(GenHandle::INVALID), None);

        let h1 = arena.insert("first");
        let h2 = arena.insert("second");
        assert!(h1.is_valid());
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.get(h1), Some(&"first"));
        assert_eq!(arena.get(h2), Some(&"second"));

        assert_eq!(arena.remove(h1), Some("first"));
        assert_eq!(arena.remove(h1), None);
        assert_eq!(arena.get(h1), None);
        assert_eq!(arena.len(), 1);

        // Slot 0 is reused with incremented generation; old handle `h1` stays invalid.
        let h3 = arena.insert("third");
        assert_eq!(h3.index(), h1.index());
        assert_ne!(h3.generation(), h1.generation());
        assert_eq!(arena.get(h1), None);
        assert_eq!(arena.get(h3), Some(&"third"));
    }
}
