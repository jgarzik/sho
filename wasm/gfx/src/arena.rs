//! Bounded generational arena producing positive `i64` cross-module handles
//! laid out as `(generation << 32) | slot_index`.
//!
//! Generations never wrap: a slot freed at [`MAX_GENERATION`] is retired
//! permanently, so a stale handle can never alias a newer value.

/// Largest generation; keeps every handle strictly positive as an `i64`.
pub const MAX_GENERATION: u32 = i32::MAX as u32;

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Arena with O(1) insert, lookup, and removal, capped at `max` slots.
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
    max: usize,
}

impl<T> Arena<T> {
    pub const fn new(max: usize) -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
            max,
        }
    }

    /// Number of live handles.
    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    fn index(raw: i64) -> Option<(u32, usize)> {
        let bits = u64::try_from(raw).ok()?;
        let generation = (bits >> 32) as u32;
        (generation != 0).then_some((generation, (bits & 0xFFFF_FFFF) as usize))
    }

    /// Stores `value`, or returns `None` when every slot is live or retired.
    pub fn insert(&mut self, value: T) -> Option<i64> {
        let idx = match self.free.pop() {
            Some(idx) => idx,
            None if self.slots.len() < self.max => {
                let idx = u32::try_from(self.slots.len()).ok()?;
                self.slots.push(Slot {
                    generation: 1,
                    value: None,
                });
                idx
            }
            None => return None,
        };
        let slot = &mut self.slots[idx as usize];
        slot.value = Some(value);
        self.live += 1;
        Some((i64::from(slot.generation) << 32) | i64::from(idx))
    }

    pub fn get(&self, raw: i64) -> Option<&T> {
        let (generation, idx) = Self::index(raw)?;
        let slot = self.slots.get(idx)?;
        (slot.generation == generation)
            .then_some(slot.value.as_ref())
            .flatten()
    }

    pub fn get_mut(&mut self, raw: i64) -> Option<&mut T> {
        let (generation, idx) = Self::index(raw)?;
        let slot = self.slots.get_mut(idx)?;
        (slot.generation == generation)
            .then_some(slot.value.as_mut())
            .flatten()
    }

    /// Frees `raw`, returning its value, or `None` if it is stale.
    pub fn remove(&mut self, raw: i64) -> Option<T> {
        let (generation, idx) = Self::index(raw)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != generation {
            return None;
        }
        let value = slot.value.take()?;
        self.live -= 1;
        if generation == MAX_GENERATION {
            slot.generation = 0;
        } else {
            slot.generation += 1;
            self.free.push(idx as u32);
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{Arena, MAX_GENERATION};

    #[test]
    fn handles_are_generational_bounded_and_never_wrap() {
        let mut a = Arena::new(2);
        let x = a.insert('x').unwrap();
        let y = a.insert('y').unwrap();
        assert!(a.insert('z').is_none());
        assert_eq!(a.remove(x), Some('x'));
        assert_eq!(a.remove(x), None);
        let z = a.insert('z').unwrap();
        assert_ne!(x, z);
        assert_eq!((a.get(x), a.get(z), a.len()), (None, Some(&'z'), 2));
        for bad in [0, -1, i64::MIN, i64::MAX, y + 7] {
            assert!(a.get(bad).is_none() && a.get_mut(bad).is_none());
        }

        a.slots[1].generation = MAX_GENERATION;
        let last = (i64::from(MAX_GENERATION) << 32) | 1;
        assert_eq!(a.remove(last), Some('y'));
        assert!(a.insert('w').is_none(), "retired slot must not be reused");
        assert_eq!(a.len(), 1);
    }
}
