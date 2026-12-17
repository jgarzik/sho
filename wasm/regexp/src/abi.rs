//! Core 1.0 WebAssembly scalar ABI (`rx_*` exports) for `shomado_regexp.wasm`.
//!
//! Compiled exclusively under `#[cfg(target_arch = "wasm32")]` so native `rlib`
//! consumers use [`crate::RegExpStore`] directly with explicitly owned state and
//! zero `thread_local!` or staging-buffer overhead.
//!
//! All handles are positive `i64` generational handles (`(gen << 32) | slot`);
//! `0` is null and negative values are ABI error codes (`ERR_*`).

use std::cell::RefCell;

use crate::{
    ERR_INVALID_ARG, ERR_INVALID_HANDLE, ERR_LIMIT, RegExpError, RegExpHandle, RegExpStore,
};

/// Maximum UTF-16 staging buffer size accepted per call (16M code units = 32 MiB).
const MAX_STAGING_U16: usize = 16 * 1024 * 1024;

struct GuestEngine {
    store: RegExpStore,
    pat_buf: Vec<u16>,
    flags_buf: Vec<u16>,
    input_buf: Vec<u16>,
    buf_overflow: [bool; 3],
    last_match: Vec<(i32, i32)>,
    last_error: String,
}

impl GuestEngine {
    fn new() -> Self {
        Self {
            store: RegExpStore::new(),
            pat_buf: Vec::new(),
            flags_buf: Vec::new(),
            input_buf: Vec::new(),
            buf_overflow: [false; 3],
            last_match: Vec::new(),
            last_error: String::new(),
        }
    }

    fn buf_slot(&mut self, which: i32) -> Option<(&mut Vec<u16>, &mut bool)> {
        match which {
            0 => Some((&mut self.pat_buf, &mut self.buf_overflow[0])),
            1 => Some((&mut self.flags_buf, &mut self.buf_overflow[1])),
            2 => Some((&mut self.input_buf, &mut self.buf_overflow[2])),
            _ => None,
        }
    }

    fn set_error(&mut self, err: &RegExpError) -> i32 {
        self.last_error.clear();
        self.last_error.push_str(err.message());
        err.code()
    }

    fn buf_reset(&mut self, which: i32, cap_u16: i32) -> i32 {
        let Some((buf, overflow)) = self.buf_slot(which) else {
            return ERR_INVALID_ARG;
        };
        buf.clear();
        let Ok(cap) = usize::try_from(cap_u16) else {
            *overflow = true;
            return ERR_INVALID_ARG;
        };
        if cap > MAX_STAGING_U16 {
            *overflow = true;
            return ERR_LIMIT;
        }
        *overflow = false;
        if buf.capacity() < cap {
            buf.reserve(cap - buf.len());
        }
        0
    }

    fn buf_write_u64(&mut self, which: i32, word: u64, count_u16: i32) -> i32 {
        let Some((buf, overflow)) = self.buf_slot(which) else {
            return ERR_INVALID_ARG;
        };
        if *overflow {
            return ERR_LIMIT;
        }
        if !(0..=4).contains(&count_u16) {
            *overflow = true;
            return ERR_INVALID_ARG;
        }
        let count = count_u16 as usize;
        if buf.len().saturating_add(count) > MAX_STAGING_U16 {
            *overflow = true;
            return ERR_LIMIT;
        }
        for i in 0..count {
            buf.push(((word >> (i * 16)) & 0xFFFF) as u16);
        }
        0
    }

    fn compile_staged(&mut self) -> i64 {
        if self.buf_overflow[0] || self.buf_overflow[1] {
            let err = RegExpError::LimitExceeded("RegExp staging buffer limit exceeded");
            return i64::from(self.set_error(&err));
        }
        match self.store.compile(&self.pat_buf, &self.flags_buf) {
            Ok(handle) => {
                self.last_error.clear();
                handle.raw()
            }
            Err(err) => i64::from(self.set_error(&err)),
        }
    }

    fn free_handle(&mut self, raw: i64) -> i32 {
        let Some(handle) = RegExpHandle::from_raw(raw) else {
            return ERR_INVALID_HANDLE;
        };
        if self.store.free(handle) {
            0
        } else {
            ERR_INVALID_HANDLE
        }
    }

    fn exec_staged(&mut self, raw: i64, start_pos: i32, sticky_override: bool) -> i32 {
        self.last_match.clear();
        let Some(handle) = RegExpHandle::from_raw(raw) else {
            return self.set_error(&RegExpError::InvalidHandle);
        };
        if self.buf_overflow[2] {
            let err = RegExpError::LimitExceeded("RegExp input staging buffer limit exceeded");
            return self.set_error(&err);
        }
        let Ok(start) = usize::try_from(start_pos) else {
            return self.set_error(&RegExpError::InvalidArgument("negative start offset"));
        };
        match self
            .store
            .exec(handle, &self.input_buf, start, sticky_override)
        {
            Ok(Some(m)) => {
                self.last_error.clear();
                self.last_match = m.groups;
                1
            }
            Ok(None) => {
                self.last_error.clear();
                0
            }
            Err(err) => self.set_error(&err),
        }
    }

    fn get(&self, raw: i64) -> Option<&crate::CompiledRegExp> {
        let handle = RegExpHandle::from_raw(raw)?;
        self.store.get(handle)
    }

    fn flags(&self, raw: i64) -> i32 {
        self.get(raw)
            .map_or(ERR_INVALID_HANDLE, |re| i32::from(re.flags.0))
    }

    fn group_count(&self, raw: i64) -> i32 {
        self.get(raw)
            .map_or(ERR_INVALID_HANDLE, |re| i32::from(re.capture_count) + 1)
    }

    fn group_start(&self, group_idx: i32) -> i32 {
        let Ok(idx) = usize::try_from(group_idx) else {
            return -1;
        };
        self.last_match.get(idx).map_or(-1, |&(s, _)| s)
    }

    fn group_end(&self, group_idx: i32) -> i32 {
        let Ok(idx) = usize::try_from(group_idx) else {
            return -1;
        };
        self.last_match.get(idx).map_or(-1, |&(_, e)| e)
    }

    fn named_group_count(&self, raw: i64) -> i32 {
        self.get(raw).map_or(ERR_INVALID_HANDLE, |re| {
            i32::try_from(re.named_groups.len()).unwrap_or(ERR_LIMIT)
        })
    }

    fn named_group_index(&self, raw: i64, nth: i32) -> i32 {
        let Ok(nth) = usize::try_from(nth) else {
            return ERR_INVALID_ARG;
        };
        self.get(raw)
            .and_then(|re| re.named_groups.get(nth))
            .map_or(ERR_INVALID_HANDLE, |&(idx, _)| i32::from(idx))
    }

    fn named_group_name_len(&self, raw: i64, nth: i32) -> i32 {
        let Ok(nth) = usize::try_from(nth) else {
            return ERR_INVALID_ARG;
        };
        self.get(raw)
            .and_then(|re| re.named_groups.get(nth))
            .map_or(ERR_INVALID_HANDLE, |(_, name)| {
                i32::try_from(name.len()).unwrap_or(ERR_LIMIT)
            })
    }

    fn named_group_name_u64(&self, raw: i64, nth: i32, byte_off: i32) -> u64 {
        let (Ok(nth), Ok(off)) = (usize::try_from(nth), usize::try_from(byte_off)) else {
            return 0;
        };
        let Some(name) = self
            .get(raw)
            .and_then(|re| re.named_groups.get(nth))
            .map(|(_, n)| n.as_bytes())
        else {
            return 0;
        };
        read_bytes_u64(name, off)
    }

    fn error_len(&self) -> i32 {
        i32::try_from(self.last_error.len()).unwrap_or(0)
    }

    fn error_u64(&self, byte_off: i32) -> u64 {
        let Ok(off) = usize::try_from(byte_off) else {
            return 0;
        };
        read_bytes_u64(self.last_error.as_bytes(), off)
    }
}

#[inline]
fn read_bytes_u64(bytes: &[u8], off: usize) -> u64 {
    let Some(slice) = bytes.get(off..) else {
        return 0;
    };
    let n = slice.len().min(8);
    let mut word = 0u64;
    for (i, &b) in slice[..n].iter().enumerate() {
        word |= u64::from(b) << (i * 8);
    }
    word
}

thread_local! {
    static ENGINE: RefCell<GuestEngine> = RefCell::new(GuestEngine::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_buf_reset(which: i32, cap_u16: i32) -> i32 {
    ENGINE.with(|e| e.borrow_mut().buf_reset(which, cap_u16))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_buf_write_u64(which: i32, word: i64, count_u16: i32) -> i32 {
    ENGINE.with(|e| e.borrow_mut().buf_write_u64(which, word as u64, count_u16))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_compile() -> i64 {
    ENGINE.with(|e| e.borrow_mut().compile_staged())
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_free(handle: i64) -> i32 {
    ENGINE.with(|e| e.borrow_mut().free_handle(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_live_count() -> i32 {
    ENGINE.with(|e| i32::try_from(e.borrow().store.live_count()).unwrap_or(i32::MAX))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_flags(handle: i64) -> i32 {
    ENGINE.with(|e| e.borrow().flags(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_exec(handle: i64, start_pos: i32, sticky_override: i32) -> i32 {
    ENGINE.with(|e| {
        e.borrow_mut()
            .exec_staged(handle, start_pos, sticky_override != 0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_count(handle: i64) -> i32 {
    ENGINE.with(|e| e.borrow().group_count(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_start(group_idx: i32) -> i32 {
    ENGINE.with(|e| e.borrow().group_start(group_idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_end(group_idx: i32) -> i32 {
    ENGINE.with(|e| e.borrow().group_end(group_idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_count(handle: i64) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_count(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_index(handle: i64, nth: i32) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_index(handle, nth))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_name_len(handle: i64, nth: i32) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_name_len(handle, nth))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_name_u64(handle: i64, nth: i32, byte_off: i32) -> i64 {
    ENGINE.with(|e| e.borrow().named_group_name_u64(handle, nth, byte_off) as i64)
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_error_len() -> i32 {
    ENGINE.with(|e| e.borrow().error_len())
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_error_u64(byte_off: i32) -> i64 {
    ENGINE.with(|e| e.borrow().error_u64(byte_off) as i64)
}
