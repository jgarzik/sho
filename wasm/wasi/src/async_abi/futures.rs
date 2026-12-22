//! Component Model async `future.*` operations and item transfer.

use crate::canon::{CanonVal, LiftCtx, ResolvedType, lift_value_from_mem, size_align};

use super::{
    AsyncState, BLOCKED, CallerResultSink, DeferredLowerResult, EVENT_FUTURE_READ,
    EVENT_FUTURE_WRITE, FuturePair, GuestIoBuf, RETURN_CANCELLED, RETURN_COMPLETED, RETURN_DROPPED,
    WaitEvent,
};

impl AsyncState {
    pub fn future_new(&mut self, elem_ty: Option<ResolvedType>) -> Result<(u32, u32), String> {
        let readable_h = self.alloc_handle()?;
        let writable_h = self.alloc_handle()?;
        let pair_id = readable_h;
        self.futures.insert(
            pair_id,
            FuturePair {
                readable_h,
                writable_h,
                elem_ty,
                readable_dropped: false,
                writable_dropped: false,
                completed: false,
                pending_read: None,
                pending_write: None,
                host_value: None,
                read_ws: None,
                write_ws: None,
                read_event: None,
                write_event: None,
            },
        );
        self.future_end_to_pair.insert(readable_h, (pair_id, true));
        self.future_end_to_pair.insert(writable_h, (pair_id, false));
        Ok((readable_h, writable_h))
    }

    /// Creates a host-backed readable future (either already resolved or pending).
    pub fn future_from_host(
        &mut self,
        elem_ty: Option<ResolvedType>,
        initial_val: Option<Option<CanonVal>>,
    ) -> Result<u32, String> {
        let (rh, wh) = self.future_new(elem_ty)?;
        if let Some(pair) = self.futures.get_mut(&rh) {
            pair.host_value = initial_val;
        }
        self.future_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Resolves a host-backed readable future, waking any waiting reader immediately.
    pub fn resolve_host_future(
        &mut self,
        readable_h: u32,
        val: Option<CanonVal>,
    ) -> Result<(), String> {
        let Some(&(pair_id, true)) = self.future_end_to_pair.get(&readable_h) else {
            return Ok(());
        };
        let mut deferred_item: Option<DeferredLowerResult> = None;
        let wake = {
            let Some(pair) = self.futures.get_mut(&pair_id) else {
                return Ok(());
            };
            if pair.completed || pair.readable_dropped {
                return Ok(());
            }
            if let Some(reader) = pair.pending_read.take() {
                if let (Some(ty), Some(v)) = (pair.elem_ty.as_ref(), val) {
                    let (_, align) = size_align(ty)?;
                    if !reader.ptr.is_multiple_of(align) {
                        return Err("misaligned future.read destination pointer".to_owned());
                    }
                    deferred_item = Some(DeferredLowerResult {
                        sink: CallerResultSink {
                            mem_id: reader.mem_id,
                            realloc_slot: reader.realloc_slot,
                            encoding: reader.encoding,
                            retptr: reader.ptr,
                            result_ty: Some(ty.clone()),
                        },
                        val: v,
                    });
                }
                pair.completed = true;
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_READ,
                        handle: readable_h,
                        payload: RETURN_COMPLETED,
                    },
                ))
            } else {
                pair.host_value = Some(val);
                None
            }
        };
        if let Some(item) = deferred_item {
            self.deferred_lowers.push_back(item);
        }
        if let Some((ws, ev)) = wake {
            self.emit_waitable_event(ws, ev);
        }
        Ok(())
    }

    pub fn future_read(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        self.future_read_typed(handle, buf, None)
    }

    pub fn future_read_typed(
        &mut self,
        handle: u32,
        buf: GuestIoBuf,
        reader_elem_ty: Option<&ResolvedType>,
    ) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.completed {
            return Err(format!("future.read on already-completed handle {handle}"));
        }
        if pair.pending_read.is_some() {
            return Err(format!("concurrent future.read on handle {handle}"));
        }

        // 1. Pre-resolved host value.
        if pair.host_value.is_some() {
            let ty_opt = reader_elem_ty.or(pair.elem_ty.as_ref()).cloned();
            if let Some(ref ty) = ty_opt {
                let (_, align) = size_align(ty)?;
                if !buf.ptr.is_multiple_of(align) {
                    return Err("misaligned future.read destination pointer".to_owned());
                }
            }
            let val_opt = pair.host_value.take().unwrap();
            pair.completed = true;
            if let (Some(ty), Some(v)) = (ty_opt, val_opt) {
                self.deferred_lowers.push_back(DeferredLowerResult {
                    sink: CallerResultSink {
                        mem_id: buf.mem_id,
                        realloc_slot: buf.realloc_slot,
                        encoding: buf.encoding,
                        retptr: buf.ptr,
                        result_ty: Some(ty),
                    },
                    val: v,
                });
            }
            return Ok(RETURN_COMPLETED);
        }

        // 2. Rendezvous with an already-waiting guest writer.
        if let Some(writer) = pair.pending_write.take() {
            let elem_ty = pair.elem_ty.clone();
            let deferred = transfer_future_item(elem_ty.as_ref(), &writer, &buf)?;
            pair.completed = true;
            let write_ws = pair.write_ws;
            let writable_h = pair.writable_h;
            if let Some(item) = deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                write_ws,
                WaitEvent {
                    code: EVENT_FUTURE_WRITE,
                    handle: writable_h,
                    payload: RETURN_COMPLETED,
                },
            );
            return Ok(RETURN_COMPLETED);
        }

        if pair.writable_dropped {
            return Ok(RETURN_DROPPED);
        }

        pair.pending_read = Some(buf);
        Ok(BLOCKED)
    }

    pub fn future_write(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if pair.completed {
            return Err(format!("future.write on already-completed handle {handle}"));
        }
        if pair.pending_write.is_some() {
            return Err(format!("concurrent future.write on handle {handle}"));
        }

        if let Some(reader) = pair.pending_read.take() {
            let elem_ty = pair.elem_ty.clone();
            let deferred = transfer_future_item(elem_ty.as_ref(), &buf, &reader)?;
            pair.completed = true;
            let read_ws = pair.read_ws;
            let readable_h = pair.readable_h;
            if let Some(item) = deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                read_ws,
                WaitEvent {
                    code: EVENT_FUTURE_READ,
                    handle: readable_h,
                    payload: RETURN_COMPLETED,
                },
            );
            return Ok(RETURN_COMPLETED);
        }

        if pair.readable_dropped {
            return Ok(RETURN_DROPPED);
        }

        pair.pending_write = Some(buf);
        Ok(BLOCKED)
    }

    pub fn future_cancel_read(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let read_ws = self
            .futures
            .get(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?
            .read_ws;
        if let Some(ev) = self.take_waitable_set_event(read_ws, handle, EVENT_FUTURE_READ) {
            return Ok(ev);
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if let Some(ev) = pair.read_event.take() {
            Ok(ev)
        } else {
            let _ = pair.pending_read.take();
            Ok(RETURN_CANCELLED)
        }
    }

    pub fn future_cancel_write(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .future_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let write_ws = self
            .futures
            .get(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?
            .write_ws;
        if let Some(ev) = self.take_waitable_set_event(write_ws, handle, EVENT_FUTURE_WRITE) {
            return Ok(ev);
        }
        let pair = self
            .futures
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing future {pair_id}"))?;
        if let Some(ev) = pair.write_event.take() {
            Ok(ev)
        } else {
            let _ = pair.pending_write.take();
            Ok(RETURN_CANCELLED)
        }
    }

    pub fn future_drop_readable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .future_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid future readable handle {handle}"))?;
        if !is_readable {
            self.future_end_to_pair.insert(handle, (pair_id, false));
            return Err(format!("handle {handle} is not a readable future end"));
        }
        let (read_ws, wake_writer, should_remove) = {
            let pair = self
                .futures
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing future {pair_id}"))?;
            pair.readable_dropped = true;
            pair.pending_read = None;
            let wake = if pair.pending_write.take().is_some() {
                Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_WRITE,
                        handle: pair.writable_h,
                        payload: RETURN_DROPPED,
                    },
                ))
            } else {
                None
            };
            let remove =
                pair.writable_dropped || !self.future_end_to_pair.contains_key(&pair.writable_h);
            (pair.read_ws.take(), wake, remove)
        };
        self.detach_from_waitable_set(read_ws, handle);
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.futures.remove(&pair_id);
        }
        Ok(())
    }

    pub fn future_drop_writable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .future_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid future writable handle {handle}"))?;
        if is_readable {
            self.future_end_to_pair.insert(handle, (pair_id, true));
            return Err(format!("handle {handle} is not a writable future end"));
        }
        let (write_ws, wake_reader, should_remove) = {
            let pair = self
                .futures
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing future {pair_id}"))?;
            pair.writable_dropped = true;
            pair.pending_write = None;
            let wake = if pair.pending_read.take().is_some() {
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_FUTURE_READ,
                        handle: pair.readable_h,
                        payload: RETURN_DROPPED,
                    },
                ))
            } else {
                None
            };
            (pair.write_ws.take(), wake, pair.readable_dropped)
        };
        self.detach_from_waitable_set(write_ws, handle);
        if let Some((ws, ev)) = wake_reader {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.futures.remove(&pair_id);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Tasks & Subtasks
    // -----------------------------------------------------------------------
}

/// Transfers one item between a guest future writer and guest future reader,
/// returning a deferred lower executed outside `ACTIVE`'s `RefCell` borrow.
fn transfer_future_item(
    elem_ty: Option<&ResolvedType>,
    writer: &GuestIoBuf,
    reader: &GuestIoBuf,
) -> Result<Option<DeferredLowerResult>, String> {
    let Some(ty) = elem_ty else {
        return Ok(None);
    };
    let (elem_sz, elem_align) = size_align(ty)?;
    if elem_sz == 0 {
        return Ok(None);
    }
    if !writer.ptr.is_multiple_of(elem_align) || !reader.ptr.is_multiple_of(elem_align) {
        return Err("misaligned future buffer pointer".to_owned());
    }
    let lift_ctx = LiftCtx {
        mem_id: writer.mem_id,
        encoding: writer.encoding,
    };
    let mut budget = 16 * 1024 * 1024usize;
    let val = lift_value_from_mem(lift_ctx, ty, writer.ptr, 0, &mut budget)?;
    Ok(Some(DeferredLowerResult {
        sink: CallerResultSink {
            mem_id: reader.mem_id,
            realloc_slot: reader.realloc_slot,
            encoding: reader.encoding,
            retptr: reader.ptr,
            result_ty: Some(ty.clone()),
        },
        val,
    }))
}
