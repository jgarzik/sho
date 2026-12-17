//! Bounded generational arena producing positive `i64` cross-module handles.
//!
//! Layout: `(generation << 32) | slot_index`, where `generation` is in
//! `1..=MAX_GENERATION` (`0x7FFF_FFFF`), guaranteeing every valid handle is
//! strictly positive (`>= 1 << 32`). `0` is reserved for null/absent and
//! negative `i64` values are reserved for ABI error codes.
//!
//! Generations never wrap: when a slot reaches [`MAX_GENERATION`] and is freed,
//! it is permanently retired (`generation = 0`) and never pushed back onto the
//! free list. Both live handle count and backing slot vector capacity are
//! strictly bounded by `max_handles`.

/// Maximum generation before a slot is permanently retired (`0x7FFF_FFFF`).
///
/// Kept within `i32::MAX` so `(generation << 32) | slot_index` never sets bit 63
/// and remains strictly positive as a signed `i64`.
pub const MAX_GENERATION: u32 = i32::MAX as u32;

struct Slot<T> {
    /// `1..=MAX_GENERATION` when occupied or reusable; `0` when permanently retired.
    generation: u32,
    value: Option<T>,
}

/// Bounded generational arena with O(1) insert, lookup, and removal.
pub struct GenArena<T> {
    slots: Vec<Slot<T>>,
    free_list: Vec<u32>,
    live_count: usize,
    retired_count: usize,
    max_handles: usize,
}

impl<T> GenArena<T> {
    /// Creates an empty arena whose live count and slot capacity never exceed `max_handles`.
    pub fn new(max_handles: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            retired_count: 0,
            max_handles,
        }
    }

    /// Number of currently live handles.
    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    /// Configured maximum number of live handles and total arena slots.
    #[inline]
    pub fn max_handles(&self) -> usize {
        self.max_handles
    }

    /// Number of permanently retired slots whose generation reached [`MAX_GENERATION`].
    #[inline]
    pub fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Total backing slots currently allocated (always `<= max_handles`).
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Packs `(generation, slot_index)` into a positive `i64` handle.
    #[inline]
    pub const fn pack(generation: u32, slot_index: u32) -> i64 {
        debug_assert!(generation >= 1 && generation <= MAX_GENERATION);
        ((generation as u64) << 32 | (slot_index as u64)) as i64
    }

    /// Validates and unpacks a raw `i64` handle into `(generation, slot_index)`.
    #[inline]
    pub const fn unpack(raw: i64) -> Option<(u32, u32)> {
        if raw <= 0 {
            return None;
        }
        let bits = raw as u64;
        let generation = (bits >> 32) as u32;
        let slot_index = (bits & 0xFFFF_FFFF) as u32;
        if generation == 0 || generation > MAX_GENERATION {
            return None;
        }
        Some((generation, slot_index))
    }

    /// Inserts `value` and returns its positive `i64` generational handle,
    /// or `None` if the arena has reached `max_handles` (or all slots are retired).
    pub fn insert(&mut self, value: T) -> Option<i64> {
        if self.live_count >= self.max_handles {
            return None;
        }
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.value.is_none());
            debug_assert!(slot.generation >= 1 && slot.generation <= MAX_GENERATION);
            slot.value = Some(value);
            self.live_count += 1;
            return Some(Self::pack(slot.generation, idx));
        }
        if self.slots.len() >= self.max_handles {
            return None;
        }
        let idx = u32::try_from(self.slots.len()).ok()?;
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        self.live_count += 1;
        Some(Self::pack(1, idx))
    }

    /// Looks up a live value by handle, returning `None` if invalid, stale, or freed.
    #[inline]
    pub fn get(&self, raw: i64) -> Option<&T> {
        let (generation, idx) = Self::unpack(raw)?;
        let slot = self.slots.get(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        slot.value.as_ref()
    }

    /// Removes and returns the value for `raw`, advancing the slot generation
    /// (or permanently retiring the slot at [`MAX_GENERATION`]).
    ///
    /// Returns `None` without side effects if `raw` is invalid, stale, or already freed.
    pub fn remove(&mut self, raw: i64) -> Option<T> {
        let (generation, idx) = Self::unpack(raw)?;
        let slot = self.slots.get_mut(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        let val = slot.value.take()?;
        self.live_count -= 1;
        if slot.generation == MAX_GENERATION {
            slot.generation = 0;
            self.retired_count += 1;
        } else {
            slot.generation += 1;
            self.free_list.push(idx);
        }
        Some(val)
    }

    /// Test helper: sets the generation of the occupied slot referenced by `raw`
    /// and returns the updated handle so tests can exercise [`MAX_GENERATION`]
    /// exhaustion deterministically.
    #[cfg(test)]
    pub(crate) fn set_slot_generation_for_test(&mut self, raw: i64, new_gen: u32) -> i64 {
        assert!((1..=MAX_GENERATION).contains(&new_gen));
        let (generation, idx) = Self::unpack(raw).expect("valid handle");
        let slot = self.slots.get_mut(idx as usize).expect("valid slot");
        assert_eq!(slot.generation, generation);
        assert!(slot.value.is_some());
        slot.generation = new_gen;
        Self::pack(new_gen, idx)
    }
}
