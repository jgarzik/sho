//! Shared bounded word/byte staging buffers and C-ABI export macro for
//! `shomado` scalar-ABI guest modules (`dom`, `html`, `css`, and future
//! document/browser modules).

use sho_abi::dom::DomError;

/// Instance-local staging state for `SLOTS` input buffers, one output buffer,
/// and a UTF-8 diagnostic `last_error` string.
pub struct Staging<const SLOTS: usize> {
    pub input: [Vec<u8>; SLOTS],
    pub output: Vec<u8>,
    pub last_error: String,
}

impl<const SLOTS: usize> Default for Staging<SLOTS> {
    fn default() -> Self {
        Self {
            input: core::array::from_fn(|_| Vec::new()),
            output: Vec::new(),
            last_error: String::new(),
        }
    }
}

impl<const SLOTS: usize> Staging<SLOTS> {
    #[inline]
    pub fn set_error(&mut self, code: DomError, detail: &str) -> i64 {
        self.last_error.clear();
        self.last_error.push_str(detail);
        code as i64
    }

    #[inline]
    pub fn clear_error(&mut self) {
        self.last_error.clear();
    }

    /// Clears `slot` and reserves `cap` bytes safely with `try_reserve`.
    pub fn reset(&mut self, slot: i32, cap: i32, max_bytes: usize) -> Result<i64, DomError> {
        let want = usize::try_from(cap).map_err(|_| DomError::Invalid)?;
        if want > max_bytes {
            return Err(DomError::Limit);
        }
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let buf = self.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        buf.clear();
        if want > 0 && buf.capacity() < want {
            buf.try_reserve(want - buf.len())
                .map_err(|_| DomError::Limit)?;
        }
        Ok(0)
    }

    /// Appends `len` (`1..=8`) little-endian bytes from `word` to `slot`.
    pub fn push_u64(
        &mut self,
        slot: i32,
        word: i64,
        len: i32,
        max_bytes: usize,
    ) -> Result<i64, DomError> {
        if !(1..=8).contains(&len) {
            return Err(DomError::Invalid);
        }
        let bytes = word.to_le_bytes();
        let chunk = &bytes[..len as usize];
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let buf = self.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        if buf
            .len()
            .checked_add(chunk.len())
            .is_none_or(|n| n > max_bytes)
        {
            return Err(DomError::Limit);
        }
        buf.extend_from_slice(chunk);
        Ok(0)
    }

    /// Single-byte convenience staging: `byte == -1` clears `slot`, otherwise
    /// appends `byte` (`0..=255`).
    pub fn stage_byte(&mut self, slot: i32, byte: i32, max_bytes: usize) -> Result<i64, DomError> {
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let buf = self.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        if byte == -1 {
            buf.clear();
            return Ok(0);
        }
        if buf.len() >= max_bytes {
            return Err(DomError::Limit);
        }
        let b = u8::try_from(byte).map_err(|_| DomError::Invalid)?;
        buf.push(b);
        Ok(0)
    }

    /// Reads up to 8 little-endian bytes from `output` starting at `offset`
    /// (zero-padded; returns `0` when out of range).
    #[inline]
    pub fn pull_u64(&self, offset: i32) -> i64 {
        let Ok(off) = usize::try_from(offset) else {
            return 0;
        };
        let Some(slice) = self.output.get(off..) else {
            return 0;
        };
        let mut word = [0u8; 8];
        let take = slice.len().min(8);
        word[..take].copy_from_slice(&slice[..take]);
        i64::from_le_bytes(word)
    }

    /// Reads a single byte from `output` at `index`.
    #[inline]
    pub fn read_byte(&self, index: i32) -> Result<i64, DomError> {
        let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
        self.output
            .get(idx)
            .map(|&b| i64::from(b))
            .ok_or(DomError::Invalid)
    }

    #[inline]
    pub fn read_len(&self) -> i64 {
        self.output.len() as i64
    }

    #[inline]
    pub fn last_error_len(&self) -> i64 {
        self.last_error.len() as i64
    }

    #[inline]
    pub fn last_error_byte(&self, index: i32) -> i64 {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.last_error.as_bytes().get(i))
            .map_or(-1, |&b| i64::from(b))
    }

    /// Borrows `input[slot]` as UTF-8.
    #[inline]
    pub fn staged_str(&self, slot: usize) -> Result<&str, DomError> {
        let buf = self.input.get(slot).ok_or(DomError::Invalid)?;
        core::str::from_utf8(buf).map_err(|_| DomError::Invalid)
    }
}

/// Defines the 8 standard `shomado` staging/diagnostic C-ABI exports backed by
/// a `thread_local! { static GUEST: RefCell<Guest> }` whose `Guest` struct has
/// a `staging: sho_guest::staging::Staging<N>` field.
///
/// Supports both single-slot (`html`, `css`) and multi-slot (`dom`) signatures.
#[macro_export]
macro_rules! define_staging_exports {
    (
        single_slot,
        guest = $guest:ident,
        field = $field:ident,
        max_bytes = $max:expr,
        stage_reset = $reset:ident,
        push_u64 = $push:ident,
        pull_u64 = $pull:ident,
        stage = $stage:ident,
        byte = $byte:ident,
        read_len = $read_len:ident,
        last_error_len = $err_len:ident,
        last_error_byte = $err_byte:ident $(,)?
    ) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $reset(cap_bytes: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.reset(0, cap_bytes, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $push(word: i64, len: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.push_u64(0, word, len, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $pull(offset: i32) -> i64 {
            $guest.with_borrow(|g| g.$field.pull_u64(offset))
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $stage(b: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.stage_byte(0, b, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $byte(index: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.read_byte(index) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $read_len() -> i64 {
            $guest.with_borrow(|g| g.$field.read_len())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $err_len() -> i64 {
            $guest.with_borrow(|g| g.$field.last_error_len())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $err_byte(index: i32) -> i64 {
            $guest.with_borrow(|g| g.$field.last_error_byte(index))
        }
    };
    (
        multi_slot,
        guest = $guest:ident,
        field = $field:ident,
        max_bytes = $max:expr,
        stage_reset = $reset:ident,
        push_u64 = $push:ident,
        pull_u64 = $pull:ident,
        stage = $stage:ident,
        byte = $byte:ident,
        read_len = $read_len:ident,
        last_error_len = $err_len:ident,
        last_error_byte = $err_byte:ident $(,)?
    ) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $reset(slot: i32, cap: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.reset(slot, cap, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $push(slot: i32, word: i64, len: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.push_u64(slot, word, len, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $pull(offset: i32) -> i64 {
            $guest.with_borrow(|g| g.$field.pull_u64(offset))
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $stage(slot: i32, byte: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.stage_byte(slot, byte, $max) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $byte(index: i32) -> i64 {
            $guest.with_borrow_mut(|g| match g.$field.read_byte(index) {
                Ok(v) => {
                    g.$field.clear_error();
                    v
                }
                Err(e) => g.$field.set_error(e, e.message()),
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $read_len() -> i64 {
            $guest.with_borrow(|g| g.$field.read_len())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $err_len() -> i64 {
            $guest.with_borrow(|g| g.$field.last_error_len())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn $err_byte(index: i32) -> i64 {
            $guest.with_borrow(|g| g.$field.last_error_byte(index))
        }
    };
}

#[cfg(test)]
mod tests {
    use super::Staging;
    use sho_abi::dom::DomError;

    #[test]
    fn staging_word_and_byte_roundtrip_and_limits() {
        let mut st = Staging::<2>::default();
        assert_eq!(st.reset(0, 16, 16), Ok(0));
        assert_eq!(st.reset(0, 17, 16), Err(DomError::Limit));
        assert_eq!(st.reset(2, 0, 16), Err(DomError::Invalid));

        let word = i64::from_le_bytes(*b"hello123");
        assert_eq!(st.push_u64(0, word, 5, 16), Ok(0));
        assert_eq!(st.staged_str(0), Ok("hello"));
        assert_eq!(st.stage_byte(0, b'!' as i32, 16), Ok(0));
        assert_eq!(st.staged_str(0), Ok("hello!"));
        assert_eq!(st.stage_byte(0, -1, 16), Ok(0));
        assert_eq!(st.staged_str(0), Ok(""));

        st.output = b"abcdefghi".to_vec();
        assert_eq!(st.read_len(), 9);
        assert_eq!(st.pull_u64(0), i64::from_le_bytes(*b"abcdefgh"));
        assert_eq!(st.pull_u64(8), i64::from(b'i'));
        assert_eq!(st.pull_u64(9), 0);
        assert_eq!(st.read_byte(0), Ok(i64::from(b'a')));
        assert_eq!(st.read_byte(9), Err(DomError::Invalid));
    }
}
