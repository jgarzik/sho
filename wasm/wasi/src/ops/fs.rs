//! Shared capability-gated `OP_FS_*` ring primitives and wire codecs shared by
//! WASI 0.1 (`preview1`), WASI 0.2 (`fs`), and WASI 0.3 (`wasi03`, `async_abi`).

use crate::host::{
    FS_FSYNC_DATA, FS_LINK_FOLLOW, FS_STAT_NOFOLLOW, FS_UNLINK_DIR, GuestCqe, GuestSqe,
    MAX_IO_CHUNK_BYTES, OP_FS_FSYNC, OP_FS_LINK, OP_FS_MKDIR, OP_FS_OPENAT, OP_FS_READ,
    OP_FS_READDIR, OP_FS_READLINK, OP_FS_RENAME, OP_FS_STAT, OP_FS_SYMLINK, OP_FS_TRUNCATE,
    OP_FS_UNLINK, OP_FS_UTIMENS, OP_FS_WRITE, RING_EBUFFER_TOO_SMALL, ring_submit_one,
};

/// Decoded 88-byte `OP_FS_STAT` wire record returned by `shoken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat88 {
    pub size: u64,
    pub ino: u64,
    pub dev: u64,
    pub nlink: u32,
    pub mode: u32,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub atime_sec: i64,
    pub atime_nsec: u32,
    pub ctime_sec: i64,
    pub ctime_nsec: u32,
}

impl Stat88 {
    pub fn from_bytes(raw: &[u8; 88]) -> Self {
        Self {
            size: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            ino: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            dev: u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            nlink: u32::from_le_bytes(raw[24..28].try_into().unwrap()),
            mode: u32::from_le_bytes(raw[28..32].try_into().unwrap()),
            mtime_sec: i64::from_le_bytes(raw[52..60].try_into().unwrap()),
            mtime_nsec: u32::from_le_bytes(raw[60..64].try_into().unwrap()),
            atime_sec: i64::from_le_bytes(raw[64..72].try_into().unwrap()),
            atime_nsec: u32::from_le_bytes(raw[72..76].try_into().unwrap()),
            ctime_sec: i64::from_le_bytes(raw[76..84].try_into().unwrap()),
            ctime_nsec: u32::from_le_bytes(raw[84..88].try_into().unwrap()),
        }
    }

    pub fn is_same_inode(&self, other: &Self) -> bool {
        self.ino == other.ino && self.dev == other.dev
    }
}

/// One decoded record from a kernel `OP_FS_READDIR` batch buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawDirEntry<'a> {
    pub d_type: u8,
    pub ino: u64,
    pub next_cookie: u64,
    pub name: &'a [u8],
}

/// Parses all complete 20-byte-header + name entries from an `OP_FS_READDIR` buffer.
pub fn parse_dirents(raw: &[u8]) -> Vec<RawDirEntry<'_>> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 20 <= raw.len() {
        let d_type = raw[pos];
        let name_len = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
        let ino = u64::from_le_bytes(raw[pos + 4..pos + 12].try_into().unwrap());
        let next_cookie = u64::from_le_bytes(raw[pos + 12..pos + 20].try_into().unwrap());
        let name_start = pos + 20;
        let name_end = name_start.saturating_add(name_len);
        if name_end > raw.len() {
            break;
        }
        entries.push(RawDirEntry {
            d_type,
            ino,
            next_cookie,
            name: &raw[name_start..name_end],
        });
        pos = name_end;
    }
    entries
}

/// Encodes a 16-byte `[ptr_a, len_a, ptr_b, len_b]` descriptor used by
/// `OP_FS_{STAT,LINK,RENAME,SYMLINK,READLINK}`.
pub fn encode_pair_desc(ptr_a: u32, len_a: u32, ptr_b: u32, len_b: u32) -> [u8; 16] {
    let mut desc = [0u8; 16];
    desc[0..4].copy_from_slice(&ptr_a.to_le_bytes());
    desc[4..8].copy_from_slice(&len_a.to_le_bytes());
    desc[8..12].copy_from_slice(&ptr_b.to_le_bytes());
    desc[12..16].copy_from_slice(&len_b.to_le_bytes());
    desc
}

/// Encodes `(atime_sec, atime_nsec, mtime_sec, mtime_nsec)` into the 32-byte
/// `OP_FS_UTIMENS` wire buffer.
pub fn encode_utimens_pair(a_sec: i64, a_nsec: i64, m_sec: i64, m_nsec: i64) -> [u8; 32] {
    let mut buf = [0u8; 32];
    buf[0..8].copy_from_slice(&a_sec.to_le_bytes());
    buf[8..16].copy_from_slice(&a_nsec.to_le_bytes());
    buf[16..24].copy_from_slice(&m_sec.to_le_bytes());
    buf[24..32].copy_from_slice(&m_nsec.to_le_bytes());
    buf
}

pub fn openat(dir_cap: u32, path: &[u8], flags: u16, mode: u64) -> Result<u32, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_OPENAT,
        flags,
        handle: dir_cap,
        ptr: path.as_ptr() as u32,
        len: path.len() as u32,
        arg: mode,
        user_data: 0,
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.aux)
    }
}

pub fn stat(cap_handle: u32, rel_path: Option<&[u8]>, nofollow: bool) -> Result<Stat88, GuestCqe> {
    let mut out = [0u8; 88];
    let (p_ptr, p_len) = match rel_path {
        Some(p) => (p.as_ptr() as u32, p.len() as u32),
        None => (0u32, 0u32),
    };
    let desc = encode_pair_desc(p_ptr, p_len, out.as_mut_ptr() as u32, 88);
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_STAT,
        flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
        handle: cap_handle,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(Stat88::from_bytes(&out))
    }
}

pub fn read(cap_handle: u32, dst: &mut [u8], offset: u64) -> Result<usize, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_READ,
        handle: cap_handle,
        ptr: dst.as_mut_ptr() as u32,
        len: dst.len() as u32,
        arg: offset,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok((cqe.status as usize).min(dst.len()))
    }
}

pub fn write(cap_handle: u32, data: &[u8], offset: u64, flags: u16) -> Result<usize, GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_WRITE,
        flags,
        handle: cap_handle,
        ptr: data.as_ptr() as u32,
        len: data.len() as u32,
        arg: offset,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok(cqe.status as usize)
    }
}

/// Reads one kernel `OP_FS_READDIR` batch into `raw`, growing `raw` on
/// `RING_EBUFFER_TOO_SMALL` up to `MAX_IO_CHUNK_BYTES`.
pub fn readdir_raw(cap_handle: u32, cookie: u64, raw: &mut Vec<u8>) -> Result<usize, GuestCqe> {
    if raw.is_empty() {
        raw.resize(4096, 0);
    }
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_FS_READDIR,
            handle: cap_handle,
            ptr: raw.as_mut_ptr() as u32,
            len: raw.len() as u32,
            arg: cookie,
            ..GuestSqe::default()
        });
        if cqe.status == RING_EBUFFER_TOO_SMALL {
            let needed = (cqe.aux as usize).max(raw.len().saturating_mul(2));
            if needed > MAX_IO_CHUNK_BYTES || raw.len() >= MAX_IO_CHUNK_BYTES {
                return Err(cqe);
            }
            raw.resize(needed.min(MAX_IO_CHUNK_BYTES), 0);
            continue;
        }
        if cqe.status < 0 {
            return Err(cqe);
        }
        return Ok((cqe.status as usize).min(raw.len()));
    }
}

pub fn mkdir(dir_cap: u32, path: &[u8], mode: u64) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_MKDIR,
        handle: dir_cap,
        ptr: path.as_ptr() as u32,
        len: path.len() as u32,
        arg: mode,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn unlink(dir_cap: u32, path: &[u8], is_dir: bool) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_UNLINK,
        flags: if is_dir { FS_UNLINK_DIR } else { 0 },
        handle: dir_cap,
        ptr: path.as_ptr() as u32,
        len: path.len() as u32,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn rename(
    old_dir: u32,
    old_path: &[u8],
    new_dir: u32,
    new_path: &[u8],
) -> Result<(), GuestCqe> {
    let desc = encode_pair_desc(
        old_path.as_ptr() as u32,
        old_path.len() as u32,
        new_path.as_ptr() as u32,
        new_path.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_RENAME,
        handle: old_dir,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(new_dir),
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn link(
    old_dir: u32,
    old_path: &[u8],
    new_dir: u32,
    new_path: &[u8],
    follow: bool,
) -> Result<(), GuestCqe> {
    let desc = encode_pair_desc(
        old_path.as_ptr() as u32,
        old_path.len() as u32,
        new_path.as_ptr() as u32,
        new_path.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_LINK,
        flags: if follow { FS_LINK_FOLLOW } else { 0 },
        handle: old_dir,
        ptr: desc.as_ptr() as u32,
        len: 16,
        arg: u64::from(new_dir),
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn symlink(dir_cap: u32, target: &[u8], linkpath: &[u8]) -> Result<(), GuestCqe> {
    let desc = encode_pair_desc(
        target.as_ptr() as u32,
        target.len() as u32,
        linkpath.as_ptr() as u32,
        linkpath.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_SYMLINK,
        handle: dir_cap,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn readlink(dir_cap: u32, path: &[u8], dst: &mut [u8]) -> Result<usize, GuestCqe> {
    let desc = encode_pair_desc(
        path.as_ptr() as u32,
        path.len() as u32,
        dst.as_mut_ptr() as u32,
        dst.len() as u32,
    );
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_READLINK,
        handle: dir_cap,
        ptr: desc.as_ptr() as u32,
        len: 16,
        ..GuestSqe::default()
    });
    if cqe.status < 0 {
        Err(cqe)
    } else {
        Ok((cqe.status as usize).min(dst.len()))
    }
}

pub fn truncate(cap_handle: u32, size: u64) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_TRUNCATE,
        handle: cap_handle,
        arg: size,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn fsync(cap_handle: u32, datasync: bool) -> Result<(), GuestCqe> {
    let cqe = ring_submit_one(GuestSqe {
        opcode: OP_FS_FSYNC,
        flags: if datasync { FS_FSYNC_DATA } else { 0 },
        handle: cap_handle,
        ..GuestSqe::default()
    });
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

pub fn utimens(
    cap_handle: u32,
    times: &[u8; 32],
    rel_path: Option<&[u8]>,
    nofollow: bool,
) -> Result<(), GuestCqe> {
    let cqe = match rel_path {
        None => ring_submit_one(GuestSqe {
            opcode: OP_FS_UTIMENS,
            handle: cap_handle,
            ptr: times.as_ptr() as u32,
            len: 32,
            ..GuestSqe::default()
        }),
        Some(path) => {
            let mut payload = Vec::with_capacity(32 + path.len());
            payload.extend_from_slice(times);
            payload.extend_from_slice(path);
            ring_submit_one(GuestSqe {
                opcode: OP_FS_UTIMENS,
                flags: if nofollow { FS_STAT_NOFOLLOW } else { 0 },
                handle: cap_handle,
                ptr: payload.as_ptr() as u32,
                len: payload.len() as u32,
                ..GuestSqe::default()
            })
        }
    };
    if cqe.status < 0 { Err(cqe) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::{RawDirEntry, Stat88, parse_dirents};

    #[test]
    fn stat88_decodes_kernel_wire_layout() {
        let mut raw = [0u8; 88];
        raw[0..8].copy_from_slice(&4096u64.to_le_bytes());
        raw[8..16].copy_from_slice(&99u64.to_le_bytes());
        raw[16..24].copy_from_slice(&7u64.to_le_bytes());
        raw[24..28].copy_from_slice(&2u32.to_le_bytes());
        raw[28..32].copy_from_slice(&0o100644u32.to_le_bytes());
        raw[52..60].copy_from_slice(&1700i64.to_le_bytes());
        raw[60..64].copy_from_slice(&123u32.to_le_bytes());
        raw[64..72].copy_from_slice(&1800i64.to_le_bytes());
        raw[72..76].copy_from_slice(&456u32.to_le_bytes());
        raw[76..84].copy_from_slice(&1900i64.to_le_bytes());
        raw[84..88].copy_from_slice(&789u32.to_le_bytes());

        let st = Stat88::from_bytes(&raw);
        assert_eq!(st.size, 4096);
        assert_eq!(st.ino, 99);
        assert_eq!(st.dev, 7);
        assert_eq!(st.nlink, 2);
        assert_eq!(st.mode, 0o100644);
        assert_eq!((st.mtime_sec, st.mtime_nsec), (1700, 123));
        assert_eq!((st.atime_sec, st.atime_nsec), (1800, 456));
        assert_eq!((st.ctime_sec, st.ctime_nsec), (1900, 789));
        assert!(st.is_same_inode(&st));
    }

    #[test]
    fn parse_dirents_decodes_entries_and_stops_on_truncated_tail() {
        let mut buf = Vec::new();
        for (d_type, ino, cookie, name) in [
            (8u8, 10u64, 1u64, b"a.txt".as_slice()),
            (4u8, 20u64, 2u64, b"sub".as_slice()),
        ] {
            buf.push(d_type);
            buf.push(0);
            buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
            buf.extend_from_slice(&ino.to_le_bytes());
            buf.extend_from_slice(&cookie.to_le_bytes());
            buf.extend_from_slice(name);
        }
        // Append truncated trailing header.
        buf.extend_from_slice(&[8, 0, 5, 0, 0, 0, 0, 0]);

        let parsed = parse_dirents(&buf);
        assert_eq!(
            parsed,
            vec![
                RawDirEntry {
                    d_type: 8,
                    ino: 10,
                    next_cookie: 1,
                    name: b"a.txt",
                },
                RawDirEntry {
                    d_type: 4,
                    ino: 20,
                    next_cookie: 2,
                    name: b"sub",
                },
            ]
        );
    }
}
