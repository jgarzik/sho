//! Core 1.0 WebAssembly C-ABI exports for `shomado_css.wasm`.
//!
//! Uses symmetric 64-bit little-endian word staging (`css_stage_reset`,
//! `css_push_u64`, `css_pull_u64`) alongside single-byte convenience exports
//! (`css_stage`, `css_byte`, `css_read_len`) and structured diagnostics
//! (`css_last_error_len`, `css_last_error_byte`).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::dom_bridge::{DomError, NodeId, PeerResult, WasmDom};
use crate::selector::Selector;
use crate::sheet::{MAX_SHEET_BYTES, Origin, Sheet};

/// Maximum concurrent active stylesheets inside one guest instance.
const MAX_SHEETS: usize = 128;

#[derive(Default)]
struct Guest {
    sheets: BTreeMap<NodeId, Sheet>,
    links: BTreeMap<NodeId, Vec<(NodeId, Origin)>>,
    dirty: BTreeSet<NodeId>,
    next_id: NodeId,
    input: Vec<u8>,
    output: Vec<u8>,
    last_error: String,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest::default());
}

impl Guest {
    fn set_error(&mut self, err: DomError, detail: &'static str) -> i64 {
        self.last_error.clear();
        self.last_error.push_str(detail);
        err as i64
    }

    fn clear_error(&mut self) {
        self.last_error.clear();
    }

    fn staged_str(&self) -> PeerResult<&str> {
        std::str::from_utf8(&self.input).map_err(|_| DomError::Invalid)
    }

    fn sheet_mut(&mut self, id: NodeId) -> PeerResult<&mut Sheet> {
        self.sheets.get_mut(&id).ok_or(DomError::Stale)
    }

    fn refresh(&mut self, id: NodeId) -> PeerResult<()> {
        if !self.dirty.contains(&id) {
            return Ok(());
        }
        let mut adopted = Vec::new();
        let mut total_bytes = 0usize;
        for &(other, origin) in self.links.get(&id).into_iter().flatten() {
            let rules = &self.sheets.get(&other).ok_or(DomError::Stale)?.source;
            total_bytes = total_bytes.saturating_add(rules.iter().map(String::len).sum::<usize>());
            if total_bytes > MAX_SHEET_BYTES {
                return Err(DomError::Limit);
            }
            adopted.push((origin, rules.clone()));
        }
        let sheet = self.sheet_mut(id)?;
        sheet.adopted = adopted;
        sheet.rebuild()?;
        self.dirty.remove(&id);
        Ok(())
    }
}

fn run(detail: &'static str, f: impl FnOnce(&mut Guest) -> PeerResult<i64>) -> i64 {
    GUEST.with_borrow_mut(|g| match f(g) {
        Ok(val) => {
            g.clear_error();
            val
        }
        Err(err) => g.set_error(err, detail),
    })
}

/// Resets the staged input buffer and reserves `cap_bytes` (up to 1 MiB).
#[unsafe(no_mangle)]
pub extern "C" fn css_stage_reset(cap_bytes: i32) -> i64 {
    run("invalid or oversized css stage capacity", |g| {
        let cap = usize::try_from(cap_bytes).map_err(|_| DomError::Invalid)?;
        if cap > MAX_SHEET_BYTES {
            return Err(DomError::Limit);
        }
        g.input.clear();
        if g.input.capacity() < cap {
            g.input.reserve(cap - g.input.len());
        }
        Ok(0)
    })
}

/// Appends `len` bytes (`1..=8`) from little-endian `word` to the staged input buffer.
#[unsafe(no_mangle)]
pub extern "C" fn css_push_u64(word: i64, len: i32) -> i64 {
    run("invalid css_push_u64 length or buffer limit", |g| {
        if !(1..=8).contains(&len) {
            return Err(DomError::Invalid);
        }
        let count = len as usize;
        if g.input.len().saturating_add(count) > MAX_SHEET_BYTES {
            return Err(DomError::Limit);
        }
        let bytes = word.to_le_bytes();
        g.input.extend_from_slice(&bytes[..count]);
        Ok(0)
    })
}

/// Reads up to 8 bytes starting at byte `offset` from the output buffer as a
/// zero-padded little-endian `i64`. Returns `0` when `offset` is out of range.
#[unsafe(no_mangle)]
pub extern "C" fn css_pull_u64(offset: i32) -> i64 {
    GUEST.with_borrow(|g| {
        let Ok(off) = usize::try_from(offset) else {
            return 0;
        };
        if off >= g.output.len() {
            return 0;
        }
        let mut word = [0u8; 8];
        let avail = (g.output.len() - off).min(8);
        word[..avail].copy_from_slice(&g.output[off..off + avail]);
        i64::from_le_bytes(word)
    })
}

/// Single-byte input staging convenience export (`b == -1` clears the buffer).
#[unsafe(no_mangle)]
pub extern "C" fn css_stage(b: i32) -> i64 {
    run("invalid css_stage byte or buffer limit", |g| {
        if b == -1 {
            g.input.clear();
            return Ok(0);
        }
        if g.input.len() >= MAX_SHEET_BYTES {
            return Err(DomError::Limit);
        }
        let byte = u8::try_from(b).map_err(|_| DomError::Invalid)?;
        g.input.push(byte);
        Ok(0)
    })
}

/// Single-byte output read convenience export (`-5` if out of bounds).
#[unsafe(no_mangle)]
pub extern "C" fn css_byte(index: i32) -> i64 {
    run("css_byte index out of range", |g| {
        let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
        g.output
            .get(idx)
            .map(|&b| i64::from(b))
            .ok_or(DomError::Invalid)
    })
}

/// Returns the byte length of the current output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn css_read_len() -> i64 {
    GUEST.with_borrow(|g| g.output.len() as i64)
}

/// Returns the byte length of the last diagnostic error message.
#[unsafe(no_mangle)]
pub extern "C" fn css_last_error_len() -> i64 {
    GUEST.with_borrow(|g| g.last_error.len() as i64)
}

/// Returns byte `index` of the last diagnostic error message, or `-1`.
#[unsafe(no_mangle)]
pub extern "C" fn css_last_error_byte(index: i32) -> i64 {
    GUEST.with_borrow(|g| {
        usize::try_from(index)
            .ok()
            .and_then(|i| g.last_error.as_bytes().get(i))
            .map_or(-1, |&x| i64::from(x))
    })
}

/// Parses staged CSS text into a new stylesheet handle.
#[unsafe(no_mangle)]
pub extern "C" fn css_parse() -> i64 {
    run("css_parse failed", |g| {
        if g.sheets.len() >= MAX_SHEETS {
            return Err(DomError::Limit);
        }
        let sheet = Sheet::parse(g.staged_str()?)?;
        g.next_id = g.next_id.checked_add(1).ok_or(DomError::Limit)?;
        g.sheets.insert(g.next_id, sheet);
        Ok(g.next_id)
    })
}

/// Matches the staged CSS selector against `node` relative to `scope`.
#[unsafe(no_mangle)]
pub extern "C" fn css_matches(node: NodeId, scope: NodeId) -> i64 {
    run("css_matches failed", |g| {
        let sel = Selector::parse(g.staged_str()?)?;
        let dom = WasmDom;
        Ok(i64::from(sel.matches(&dom, node, scope)?))
    })
}

/// Inserts (`delete == 0`) or deletes (`delete != 0`) rule `index` in sheet `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn css_edit(handle: NodeId, index: i32, delete: i32) -> i64 {
    run("css_edit failed", |g| {
        let idx = usize::try_from(index).map_err(|_| DomError::Missing)?;
        let text = if delete == 0 {
            Some(g.staged_str()?.to_owned())
        } else {
            None
        };
        g.sheet_mut(handle)?.edit(idx, text.as_deref())?;
        for (&parent_id, children) in &g.links {
            if children.iter().any(|&(child_id, _)| child_id == handle) {
                g.dirty.insert(parent_id);
            }
        }
        Ok(0)
    })
}

/// Adopts (`origin in 0..=2`) or detaches (`origin == -1`) stylesheet `other` into `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn css_adopt(handle: NodeId, other: NodeId, origin: i32) -> i64 {
    run("css_adopt failed", |g| {
        if handle == other {
            return Err(DomError::Invalid);
        }
        let parsed_origin = if origin == -1 {
            None
        } else {
            Some(Origin::from_i32(origin).ok_or(DomError::Invalid)?)
        };
        g.sheet_mut(handle)?;
        g.sheet_mut(other)?;
        let list = g.links.entry(handle).or_default();
        list.retain(|&(id, _)| id != other);
        if let Some(orig) = parsed_origin {
            list.push((other, orig));
        }
        g.dirty.insert(handle);
        Ok(0)
    })
}

/// Returns top-level rule count (`index == -1`) or copies rule `index` into the output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn css_rule(handle: NodeId, index: i32) -> i64 {
    run("css_rule failed", |g| {
        let sheet = g.sheet_mut(handle)?;
        if index == -1 {
            return Ok(sheet.source.len() as i64);
        }
        let idx = usize::try_from(index).map_err(|_| DomError::Missing)?;
        let bytes = sheet
            .source
            .get(idx)
            .ok_or(DomError::Missing)?
            .as_bytes()
            .to_vec();
        let len = bytes.len() as i64;
        g.output = bytes;
        Ok(len)
    })
}

/// Registers a `@property` definition staged as `"--name\n<syntax>\ninitial"`.
#[unsafe(no_mangle)]
pub extern "C" fn css_register(handle: NodeId, inherits: i32) -> i64 {
    run("css_register failed", |g| {
        let text = g.staged_str()?.to_owned();
        let mut parts = text.splitn(3, '\n');
        let name = parts.next().ok_or(DomError::Invalid)?;
        let syntax = parts.next().ok_or(DomError::Invalid)?;
        let initial = parts.next().ok_or(DomError::Invalid)?;
        g.sheet_mut(handle)?
            .register_property(name, syntax, inherits != 0, initial)?;
        Ok(0)
    })
}

/// Updates the viewport/container widths and default scope for `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn css_environment(
    handle: NodeId,
    scope: NodeId,
    width: i32,
    container: i32,
) -> i64 {
    run("css_environment failed", |g| {
        let w = u32::try_from(width).map_err(|_| DomError::Invalid)?;
        let c = u32::try_from(container).map_err(|_| DomError::Invalid)?;
        let sheet = g.sheet_mut(handle)?;
        sheet.scope = scope;
        sheet.width = w;
        sheet.container = c;
        sheet.clear_cache();
        Ok(0)
    })
}

/// Computes the staged CSS property name on `node` using stylesheet `handle`
/// and writes the result to the output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn css_get(handle: NodeId, node: NodeId) -> i64 {
    run("css_get failed", |g| {
        let key = g.staged_str()?.to_owned();
        g.refresh(handle)?;
        let dom = WasmDom;
        let bytes = g.sheet_mut(handle)?.get(&dom, node, &key)?.into_bytes();
        let len = bytes.len() as i64;
        g.output = bytes;
        Ok(len)
    })
}

/// Clears the computed-style cache of stylesheet `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn css_clear_cache(handle: NodeId) -> i64 {
    run("css_clear_cache failed", |g| {
        g.sheet_mut(handle)?.clear_cache();
        Ok(0)
    })
}

/// Returns the number of ignored/unsupported rules or declarations in `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn css_unsupported(handle: NodeId) -> i64 {
    run("css_unsupported failed", |g| {
        g.refresh(handle)?;
        Ok(g.sheet_mut(handle)?.unsupported as i64)
    })
}

/// Releases stylesheet `handle` (fails with `Hierarchy` if adopted by another sheet).
#[unsafe(no_mangle)]
pub extern "C" fn css_free(handle: NodeId) -> i64 {
    run("css_free failed", |g| {
        if g.links
            .values()
            .flatten()
            .any(|&(other_id, _)| other_id == handle)
        {
            return Err(DomError::Hierarchy);
        }
        g.links.remove(&handle);
        g.dirty.remove(&handle);
        g.sheets.remove(&handle).map(|_| 0).ok_or(DomError::Stale)
    })
}

/// Returns the number of live stylesheets in this guest instance.
#[unsafe(no_mangle)]
pub extern "C" fn css_live_count() -> i64 {
    GUEST.with_borrow(|g| g.sheets.len() as i64)
}
