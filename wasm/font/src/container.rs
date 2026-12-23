//! Font containers: bare sfnt (TrueType, OpenType), TTC collections, WOFF, and
//! WOFF2, all normalized to one buffer plus a table directory.

use std::ops::Range;

use sho_gfx::inflate::{InflateError, zlib};

use crate::FontError;
use crate::reader::{Cursor, u16_at, u32_at};
use crate::woff2;

/// Largest total size of decompressed tables per font.
pub const MAX_DECOMPRESSED: usize = 64 << 20;

/// Most table records read per face; registered tags number under a hundred.
pub const MAX_TABLES: usize = 256;

pub type Tag = [u8; 4];

/// Table data with every range already clamped to `data`.
#[derive(Default)]
pub struct Tables {
    pub data: Vec<u8>,
    pub dir: Vec<(Tag, Range<usize>)>,
    /// Set when `loca` was rebuilt with 32-bit offsets regardless of `head`.
    pub rebuilt_loca: bool,
}

impl Tables {
    /// Table bytes, empty when absent.
    pub fn get(&self, tag: &Tag) -> &[u8] {
        self.dir
            .iter()
            .find(|(t, _)| t == tag)
            .and_then(|(_, r)| self.data.get(r.clone()))
            .unwrap_or(&[])
    }

    /// Appends a table copied from elsewhere.
    pub fn add(&mut self, tag: Tag, bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.dir.push((tag, start..self.data.len()));
    }
}

/// Unpacks face `index` of `data`.
pub fn unpack(data: Vec<u8>, index: usize) -> Result<Tables, FontError> {
    let magic = data.first_chunk::<4>().ok_or(FontError::Malformed)?;
    match magic {
        b"wOF2" => woff2::unpack(&data, index),
        b"ttcf" => {
            let count = u32_at(&data, 8).ok_or(FontError::Malformed)? as usize;
            if index >= count {
                return Err(FontError::Missing);
            }
            let at = index
                .checked_mul(4)
                .and_then(|o| u32_at(&data, o + 12))
                .ok_or(FontError::Malformed)?;
            sfnt(data, at as usize)
        }
        _ if index != 0 => Err(FontError::Missing),
        b"wOFF" => woff(&data),
        _ => sfnt(data, 0),
    }
}

/// True for the sfnt flavors this module can read.
pub fn known_flavor(tag: &Tag) -> bool {
    matches!(tag, [0, 1, 0, 0] | b"OTTO" | b"true")
}

fn sfnt(data: Vec<u8>, at: usize) -> Result<Tables, FontError> {
    let head = data.get(at..).ok_or(FontError::Malformed)?;
    let flavor = head.first_chunk::<4>().ok_or(FontError::Malformed)?;
    if !known_flavor(flavor) {
        return Err(FontError::Unsupported);
    }
    let count = usize::from(u16_at(head, 4).ok_or(FontError::Malformed)?).min(MAX_TABLES);
    let mut dir = Vec::with_capacity(count);
    for rec in head
        .get(12..)
        .unwrap_or(&[])
        .as_chunks::<16>()
        .0
        .iter()
        .take(count)
    {
        let (Some(off), Some(len)) = (u32_at(rec, 8), u32_at(rec, 12)) else {
            continue;
        };
        let start = (off as usize).min(data.len());
        let end = start.saturating_add(len as usize).min(data.len());
        dir.push(([rec[0], rec[1], rec[2], rec[3]], start..end));
    }
    Ok(Tables {
        data,
        dir,
        rebuilt_loca: false,
    })
}

fn woff(data: &[u8]) -> Result<Tables, FontError> {
    let flavor = data.get(4..8).and_then(|f| f.first_chunk::<4>());
    if !flavor.is_some_and(known_flavor) {
        return Err(FontError::Unsupported);
    }
    let count = usize::from(u16_at(data, 12).ok_or(FontError::Malformed)?).min(MAX_TABLES);
    let mut dir = Cursor {
        d: data.get(44..).ok_or(FontError::Malformed)?,
    };
    let mut out = Tables::default();
    for _ in 0..count {
        let rec = dir.take(20).ok_or(FontError::Malformed)?;
        let field = |i| u32_at(rec, i).map_or(0, |v| v as usize);
        let (off, comp, orig) = (field(4), field(8), field(12));
        let src = off
            .checked_add(comp)
            .and_then(|end| data.get(off..end))
            .ok_or(FontError::Malformed)?;
        if orig > MAX_DECOMPRESSED - out.data.len() {
            return Err(FontError::Limit);
        }
        let tag = [rec[0], rec[1], rec[2], rec[3]];
        if comp >= orig {
            out.add(tag, src);
            continue;
        }
        let start = out.data.len();
        match zlib(src, start + orig, &mut out.data) {
            Ok(_) => out.dir.push((tag, start..out.data.len())),
            Err(InflateError::Limit) => return Err(FontError::Limit),
            Err(_) => return Err(FontError::Malformed),
        }
    }
    Ok(out)
}
