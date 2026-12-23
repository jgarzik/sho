//! Bounds-checked big-endian reads. Font data is hostile: every accessor
//! returns `None` instead of indexing out of range.

#[inline]
pub fn u8_at(d: &[u8], off: usize) -> Option<u8> {
    d.get(off).copied()
}

#[inline]
pub fn u16_at(d: &[u8], off: usize) -> Option<u16> {
    let b = d.get(off..)?.first_chunk::<2>()?;
    Some(u16::from_be_bytes(*b))
}

#[inline]
pub fn i16_at(d: &[u8], off: usize) -> Option<i16> {
    u16_at(d, off).map(|v| v as i16)
}

#[inline]
pub fn u32_at(d: &[u8], off: usize) -> Option<u32> {
    let b = d.get(off..)?.first_chunk::<4>()?;
    Some(u32::from_be_bytes(*b))
}

/// Big-endian unsigned integer of `size` (`1..=4`) bytes.
#[inline]
pub fn uint_at(d: &[u8], off: usize, size: usize) -> Option<usize> {
    let b = d.get(off..off.checked_add(size)?)?;
    Some(b.iter().fold(0, |v, &x| (v << 8) | usize::from(x)))
}

/// Follows a 16-bit offset stored at `at`, relative to the start of `d`.
/// A zero offset means the subtable is absent.
#[inline]
pub fn sub16(d: &[u8], at: usize) -> Option<&[u8]> {
    let off = usize::from(u16_at(d, at)?);
    if off == 0 { None } else { d.get(off..) }
}

/// Sequential reader over one stream.
pub struct Cursor<'a> {
    pub d: &'a [u8],
}

impl<'a> Cursor<'a> {
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.d.split_at_checked(n)?;
        self.d = tail;
        Some(head)
    }

    pub fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    pub fn u16(&mut self) -> Option<u16> {
        self.take(2).and_then(|b| u16_at(b, 0))
    }

    pub fn u32(&mut self) -> Option<u32> {
        self.take(4).and_then(|b| u32_at(b, 0))
    }
}
