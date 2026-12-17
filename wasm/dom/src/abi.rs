//! Core 1.0 WebAssembly `dom_*` scalar ABI over instance-local staging buffers.
//!
//! All text transfers support symmetric 64-bit little-endian word chunks
//! (`dom_stage_reset`, `dom_push_u64`, `dom_pull_u64`) alongside byte helpers
//! (`dom_stage`, `dom_byte`), and every negative error populates a diagnostic
//! string readable via `dom_last_error_len` / `dom_last_error_byte`.

use std::cell::RefCell;

use crate::{
    AttachMode, BoundaryKey, Dom, DomError, GetKey, MAX_BYTES, MAX_TRACKED_HANDLES, Namespace,
    NodeId, NodeKind, Point, ReadKey, RecordKey, Result,
};

#[derive(Default)]
struct Guest {
    dom: Dom,
    next_tracked: NodeId,
    input: [Vec<u8>; 2],
    output: Vec<u8>,
    last_error: String,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::default();
}

impl Guest {
    fn staged_str(&self, slot: usize) -> Result<&str> {
        let buf = self.input.get(slot).ok_or(DomError::Invalid)?;
        std::str::from_utf8(buf).map_err(|_| DomError::Invalid)
    }
}

fn run(f: impl FnOnce(&mut Guest) -> Result<i64>) -> i64 {
    GUEST.with_borrow_mut(|g| match f(g) {
        Ok(v) => {
            g.last_error.clear();
            v
        }
        Err(e) => {
            g.last_error.clear();
            g.last_error.push_str(e.message());
            e as i64
        }
    })
}

/// Clears input staging buffer `slot` (`0` or `1`) and optionally reserves `cap` bytes.
#[unsafe(no_mangle)]
pub extern "C" fn dom_stage_reset(slot: i32, cap: i32) -> i64 {
    run(|g| {
        let want = usize::try_from(cap).map_err(|_| DomError::Invalid)?;
        if want > MAX_BYTES {
            return Err(DomError::Limit);
        }
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let buf = g.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        buf.clear();
        if want > 0 && buf.capacity() < want {
            buf.try_reserve(want - buf.len())
                .map_err(|_| DomError::Limit)?;
        }
        Ok(0)
    })
}

/// Appends `len` little-endian bytes (`1..=8`) from `word` to staging `slot`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_push_u64(slot: i32, word: i64, len: i32) -> i64 {
    run(|g| {
        if !(1..=8).contains(&len) {
            return Err(DomError::Invalid);
        }
        let bytes = word.to_le_bytes();
        let chunk = &bytes[..len as usize];
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let input = g.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        if input
            .len()
            .checked_add(chunk.len())
            .is_none_or(|n| n > MAX_BYTES)
        {
            return Err(DomError::Limit);
        }
        input.extend_from_slice(chunk);
        Ok(0)
    })
}

/// Convenience byte staging: `byte == -1` clears `slot`, otherwise pushes `0..=255`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_stage(slot: i32, byte: i32) -> i64 {
    run(|g| {
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let buf = g.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        if byte == -1 {
            buf.clear();
            return Ok(0);
        }
        if buf.len() >= MAX_BYTES {
            return Err(DomError::Limit);
        }
        let b = u8::try_from(byte).map_err(|_| DomError::Invalid)?;
        buf.push(b);
        Ok(0)
    })
}

/// Reads up to 8 little-endian bytes starting at `offset` from the last output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn dom_pull_u64(offset: i32) -> i64 {
    GUEST.with_borrow(|g| {
        let Ok(off) = usize::try_from(offset) else {
            return 0;
        };
        let Some(slice) = g.output.get(off..) else {
            return 0;
        };
        let mut word = [0u8; 8];
        let take = slice.len().min(8);
        word[..take].copy_from_slice(&slice[..take]);
        i64::from_le_bytes(word)
    })
}

/// Reads a single byte at `index` from the last output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn dom_byte(index: i32) -> i64 {
    run(|g| {
        let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
        let b = *g.output.get(idx).ok_or(DomError::Invalid)?;
        Ok(i64::from(b))
    })
}

/// Returns the byte length of the last output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn dom_read_len() -> i64 {
    GUEST.with_borrow(|g| g.output.len() as i64)
}

/// Returns the UTF-8 byte length of the last error diagnostic message.
#[unsafe(no_mangle)]
pub extern "C" fn dom_last_error_len() -> i64 {
    GUEST.with_borrow(|g| g.last_error.len() as i64)
}

/// Reads byte `index` of the last error diagnostic message, or `-1` if out of range.
#[unsafe(no_mangle)]
pub extern "C" fn dom_last_error_byte(index: i32) -> i64 {
    GUEST.with_borrow(|g| {
        usize::try_from(index)
            .ok()
            .and_then(|i| g.last_error.as_bytes().get(i))
            .map_or(-1, |&b| i64::from(b))
    })
}

/// Creates a detached node of `kind` and `ns` initialized from staging slot 0.
#[unsafe(no_mangle)]
pub extern "C" fn dom_create(kind: i32, ns: i32) -> NodeId {
    run(|g| {
        let kind = NodeKind::from_i32(kind).ok_or(DomError::Invalid)?;
        let ns = Namespace::from_i32(ns).ok_or(DomError::Invalid)?;
        let text = g.staged_str(0)?.to_owned();
        g.dom.create(kind, ns, &text)
    })
}

/// Attaches a template content fragment (`0`), open shadow (`1`), or closed shadow (`2`).
#[unsafe(no_mangle)]
pub extern "C" fn dom_attach(host: NodeId, mode: i32) -> NodeId {
    run(|g| {
        let mode = AttachMode::from_i32(mode).ok_or(DomError::Invalid)?;
        g.dom.attach(host, mode)
    })
}

/// Inserts `child` into `parent` before `before` (`0` appends).
#[unsafe(no_mangle)]
pub extern "C" fn dom_insert(parent: NodeId, child: NodeId, before: NodeId) -> i64 {
    run(|g| {
        g.dom.insert(parent, child, before)?;
        Ok(0)
    })
}

/// Replaces `old` inside `parent` with `child`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_replace(parent: NodeId, child: NodeId, old: NodeId) -> i64 {
    run(|g| {
        g.dom.replace(parent, child, old)?;
        Ok(0)
    })
}

/// Detaches `node` from its parent.
#[unsafe(no_mangle)]
pub extern "C" fn dom_remove(node: NodeId) -> i64 {
    run(|g| {
        g.dom.remove(node)?;
        Ok(0)
    })
}

/// Clones `node` (`deep != 0` clones descendants and template contents).
#[unsafe(no_mangle)]
pub extern "C" fn dom_clone(node: NodeId, deep: i32) -> NodeId {
    run(|g| g.dom.clone_node(node, deep != 0))
}

/// Adopts `node` into `doc`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_adopt(doc: NodeId, node: NodeId) -> i64 {
    run(|g| {
        g.dom.adopt(doc, node)?;
        Ok(0)
    })
}

/// Releases detached subtree `node` and reclaims all resources.
#[unsafe(no_mangle)]
pub extern "C" fn dom_free(node: NodeId) -> i64 {
    run(|g| {
        g.dom.free(node)?;
        Ok(0)
    })
}

/// Returns the number of currently live nodes.
#[unsafe(no_mangle)]
pub extern "C" fn dom_live_count() -> i64 {
    run(|g| Ok(g.dom.live() as i64))
}

/// Returns the node handle recorded for revision `rev`, or `0` if evicted.
#[unsafe(no_mangle)]
pub extern "C" fn dom_change(rev: i64) -> NodeId {
    run(|g| {
        if rev <= 0 {
            return Ok(0);
        }
        Ok(g.dom.change(rev as u64))
    })
}

/// Returns the monotonic DOM mutation revision counter.
#[unsafe(no_mangle)]
pub extern "C" fn dom_revision() -> i64 {
    run(|g| Ok(g.dom.revision as i64))
}

/// Updates pseudo-class state bitflags on `node`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_set_state(node: NodeId, state: i32) -> i64 {
    run(|g| {
        g.dom.state(node, state as u32)?;
        Ok(0)
    })
}

/// Replaces character data of `node` from staging slot 0.
#[unsafe(no_mangle)]
pub extern "C" fn dom_set_data(node: NodeId) -> i64 {
    run(|g| {
        let s = g.staged_str(0)?.to_owned();
        g.dom.data(node, &s)?;
        Ok(0)
    })
}

/// Appends staging slot 0 directly to character data of `node` in O(chunk) time.
#[unsafe(no_mangle)]
pub extern "C" fn dom_append_data(node: NodeId) -> i64 {
    run(|g| {
        let s = g.staged_str(0)?.to_owned();
        g.dom.append_data(node, &s)?;
        Ok(0)
    })
}

/// Sets (`mode == 0`), removes (`mode == 1`), or silently initializes (`mode == 2`,
/// for parser element creation) attribute slot 0 (with value in slot 1 for `0`/`2`).
#[unsafe(no_mangle)]
pub extern "C" fn dom_set_attr(node: NodeId, mode: i32) -> i64 {
    run(|g| {
        let key = g.staged_str(0)?.to_owned();
        match mode {
            0 => {
                let val = g.staged_str(1)?.to_owned();
                g.dom.attr(node, &key, Some(&val))?;
            }
            1 => {
                g.dom.attr(node, &key, None)?;
            }
            2 => {
                let val = g.staged_str(1)?.to_owned();
                g.dom.init_attr(node, &key, &val)?;
            }
            _ => return Err(DomError::Invalid),
        }
        Ok(0)
    })
}

/// Reads scalar property `key` (`GetKey`) of `node`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_get(node: NodeId, key: i32) -> i64 {
    run(|g| {
        let key = GetKey::from_i32(key).ok_or(DomError::Invalid)?;
        g.dom.get_scalar(node, key)
    })
}

/// Populates the output buffer with string/serialization `key` (`ReadKey`) of `node`
/// and returns its UTF-8 byte length.
#[unsafe(no_mangle)]
pub extern "C" fn dom_read(node: NodeId, key: i32) -> i64 {
    run(|g| {
        let n = g.dom.get(node)?;
        let out = match key {
            ReadKey::NAME => g.dom.pool_str(n.name).as_bytes().to_vec(),
            ReadKey::DATA => n.data.as_bytes().to_vec(),
            ReadKey::ATTR_VALUE => {
                let attr_name = g.staged_str(0)?;
                match g.dom.node_attr(n, attr_name) {
                    Some(v) => v.as_bytes().to_vec(),
                    None => return Err(DomError::Missing),
                }
            }
            ReadKey::TEXT_CONTENT => g.dom.text_content(node)?.into_bytes(),
            ReadKey::HTML => g.dom.serialize(node, false)?.into_bytes(),
            ReadKey::TEST_TREE => g.dom.serialize(node, true)?.into_bytes(),
            i if i >= ReadKey::ATTR_BASE => {
                let offset = (i - ReadKey::ATTR_BASE) as usize;
                let &(k_id, v_id) = n.attrs.get(offset / 2).ok_or(DomError::Missing)?;
                let s = if offset.is_multiple_of(2) {
                    g.dom.pool_str(k_id)
                } else {
                    g.dom.pool_str(v_id)
                };
                s.as_bytes().to_vec()
            }
            _ => return Err(DomError::Invalid),
        };
        g.output = out;
        Ok(g.output.len() as i64)
    })
}

/// Enables (`enabled != 0`) or disables (`enabled == 0`) mutation observation on `node`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_watch(node: NodeId, enabled: i32) -> i64 {
    run(|g| {
        g.dom.set_watch(node, enabled != 0)?;
        Ok(0)
    })
}

/// Queries or pops queued mutation records on watched subtree `node`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_record(node: NodeId, key: i32, index: i32) -> i64 {
    run(|g| {
        let key = RecordKey::from_i32(key).ok_or(DomError::Invalid)?;
        if key == RecordKey::Pop {
            return Ok(g.dom.pop_record(node)?.target);
        }
        let queue = g.dom.observers.get(&node).ok_or(DomError::Missing)?;
        if key == RecordKey::Count {
            return Ok(queue.len() as i64);
        }
        let rec = queue.front().ok_or(DomError::Missing)?;
        match key {
            RecordKey::Target => Ok(rec.target),
            RecordKey::PreviousSibling => Ok(rec.previous),
            RecordKey::NextSibling => Ok(rec.next),
            RecordKey::AddedCount => Ok(rec.added.len() as i64),
            RecordKey::RemovedCount => Ok(rec.removed.len() as i64),
            RecordKey::AddedAt => {
                let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
                rec.added.get(idx).copied().ok_or(DomError::Missing)
            }
            RecordKey::RemovedAt => {
                let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
                rec.removed.get(idx).copied().ok_or(DomError::Missing)
            }
            RecordKey::AttributeName | RecordKey::OldValue => {
                let field = if key == RecordKey::AttributeName {
                    &rec.attribute
                } else {
                    &rec.old
                };
                let bytes = field.as_ref().ok_or(DomError::Missing)?.as_bytes().to_vec();
                g.output = bytes;
                Ok(g.output.len() as i64)
            }
            RecordKey::Count | RecordKey::Pop => unreachable!(),
        }
    })
}

/// Registers a live range `(start_node, start_off)..=(end_node, end_off)`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_range(
    start_node: NodeId,
    start_off: i32,
    end_node: NodeId,
    end_off: i32,
) -> NodeId {
    run(|g| {
        let s_off = usize::try_from(start_off).map_err(|_| DomError::Invalid)?;
        let e_off = usize::try_from(end_off).map_err(|_| DomError::Invalid)?;
        let start = Point(start_node, s_off);
        let end = Point(end_node, e_off);
        g.dom.validate_range(start, end)?;
        if g.dom.ranges.len().saturating_add(g.dom.iterators.len()) >= MAX_TRACKED_HANDLES {
            return Err(DomError::Limit);
        }
        g.next_tracked = g.next_tracked.checked_add(1).ok_or(DomError::Limit)?;
        g.dom.ranges.insert(g.next_tracked, [start, end]);
        Ok(g.next_tracked)
    })
}

/// Queries live range boundary `key` (`BoundaryKey`).
#[unsafe(no_mangle)]
pub extern "C" fn dom_boundary(range_id: NodeId, key: i32) -> i64 {
    run(|g| {
        let key = BoundaryKey::from_i32(key).ok_or(DomError::Invalid)?;
        let &[start, end] = g.dom.ranges.get(&range_id).ok_or(DomError::Stale)?;
        Ok(match key {
            BoundaryKey::StartNode => start.0,
            BoundaryKey::StartOffset => start.1 as i64,
            BoundaryKey::EndNode => end.0,
            BoundaryKey::EndOffset => end.1 as i64,
        })
    })
}

/// Starts a live tree-order iterator rooted at `root`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_iterator(root: NodeId) -> NodeId {
    run(|g| {
        g.dom.get(root)?;
        if g.dom.ranges.len().saturating_add(g.dom.iterators.len()) >= MAX_TRACKED_HANDLES {
            return Err(DomError::Limit);
        }
        g.next_tracked = g.next_tracked.checked_add(1).ok_or(DomError::Limit)?;
        g.dom.iterators.insert(g.next_tracked, (root, root));
        Ok(g.next_tracked)
    })
}

/// Advances live tree iterator `iter_id` in pre-order traversal, returning `0` at end.
#[unsafe(no_mangle)]
pub extern "C" fn dom_next(iter_id: NodeId) -> NodeId {
    run(|g| g.dom.iterator_next(iter_id))
}

/// Releases a live range or tree iterator handle.
#[unsafe(no_mangle)]
pub extern "C" fn dom_release(handle: NodeId) -> i64 {
    run(|g| {
        if g.dom.ranges.remove(&handle).is_none() && g.dom.iterators.remove(&handle).is_none() {
            return Err(DomError::Stale);
        }
        Ok(0)
    })
}

/// Reads flattened child `index` of `node`, or the flattened child count when `index == -1`.
#[unsafe(no_mangle)]
pub extern "C" fn dom_flat(node: NodeId, index: i32) -> i64 {
    run(|g| {
        let children = g.dom.flat_children(node)?;
        if index == -1 {
            return Ok(children.len() as i64);
        }
        let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
        children.get(idx).copied().ok_or(DomError::Missing)
    })
}

/// Queries event dispatch path entry `index` (`-1` returns path length).
#[unsafe(no_mangle)]
pub extern "C" fn dom_event(node: NodeId, composed: i32, index: i32, retarget: i32) -> i64 {
    run(|g| {
        let path = g.dom.event_path(node, composed != 0)?;
        if index == -1 {
            return Ok(path.len() as i64);
        }
        let idx = usize::try_from(index).map_err(|_| DomError::Invalid)?;
        let &(current, target) = path.get(idx).ok_or(DomError::Missing)?;
        Ok(if retarget == 0 { current } else { target })
    })
}

/// Drains one coalesced slot-change notification (`0` when empty).
#[unsafe(no_mangle)]
pub extern "C" fn dom_slot_change() -> NodeId {
    run(|g| Ok(g.dom.slot_changes.pop_front().unwrap_or(0)))
}

/// Peeks (`pop == 0`) the element or pops (`pop != 0`) the payload of the next custom reaction.
#[unsafe(no_mangle)]
pub extern "C" fn dom_reaction(pop: i32) -> NodeId {
    run(|g| {
        if pop == 0 {
            Ok(g.dom.reactions.front().map_or(0, |r| r.0))
        } else {
            g.dom
                .reactions
                .pop_front()
                .map(|r| r.1)
                .ok_or(DomError::Missing)
        }
    })
}

/// Converts a staged UTF-16LE buffer in `slot` to UTF-8 in place, rejecting unpaired surrogates.
#[unsafe(no_mangle)]
pub extern "C" fn dom_decode_utf16(slot: i32) -> i64 {
    run(|g| {
        let slot_idx = usize::try_from(slot).map_err(|_| DomError::Invalid)?;
        let input = g.input.get_mut(slot_idx).ok_or(DomError::Invalid)?;
        if !input.len().is_multiple_of(2) {
            return Err(DomError::Invalid);
        }
        let mut out = String::new();
        for decoded in char::decode_utf16(
            input
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes),
        ) {
            let ch = decoded.map_err(|_| DomError::Invalid)?;
            if out.len().saturating_add(ch.len_utf8()) > MAX_BYTES {
                return Err(DomError::Limit);
            }
            out.push(ch);
        }
        *input = out.into_bytes();
        Ok(input.len() as i64)
    })
}

/// Converts the last output buffer from UTF-8 to UTF-16LE in place, returning code-unit length.
#[unsafe(no_mangle)]
pub extern "C" fn dom_encode_utf16() -> i64 {
    run(|g| {
        let s = std::str::from_utf8(&g.output).map_err(|_| DomError::Invalid)?;
        if s.len() > MAX_BYTES / 2 && s.encode_utf16().count() > MAX_BYTES / 2 {
            return Err(DomError::Limit);
        }
        g.output = s.encode_utf16().flat_map(u16::to_le_bytes).collect();
        Ok((g.output.len() / 2) as i64)
    })
}
