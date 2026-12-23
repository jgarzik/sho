//! Native Rust host bindings bridging the Browser Web IDL JS layer to
//! [`crate::browser::bridge::DocEngine`] and the `websho` host service broker.

use sho_abi::broker::{
    SVC_BROWSER_CONSOLE, SVC_BROWSER_COOKIE, SVC_BROWSER_FETCH, SVC_BROWSER_NAVIGATE,
    SVC_BROWSER_STORAGE,
};

#[cfg(test)]
use crate::browser::bridge::NodeId;
use crate::browser::bridge::{AttachMode, DomError, GetKey, Namespace, NodeKind};
use crate::browser::state::{browser_state, browser_state_mut};
use crate::compiler::eval_script_source;
use crate::ext::HostFnCallback;
use crate::gc::{
    ArrayBufferData, JsObject, ObjectKind, PropertyAttrs, TypedArrayData, TypedArrayKind,
};
use crate::host::{CLOCK_MONOTONIC_NS, host_clock_now_ms, host_clock_read_u64, host_random_bytes};
use crate::runtime::Runtime;
use crate::typed_array::typed_array_live_len;
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

fn throw_err(rt: &mut Runtime, msg: &str) -> JsThrow {
    let proto = rt.intrinsics.error_proto;
    rt.throw_error(proto, "Error", msg);
    JsThrow
}

fn throw_dom_err(rt: &mut Runtime, op: &str, err: DomError) -> JsThrow {
    throw_err(rt, &format!("{op}: {}", err.message()))
}

fn arg_str(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<String> {
    rt.to_string_rust(args.get(idx).copied().unwrap_or(JsValue::UNDEFINED))
}

fn arg_i64(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<i64> {
    let v = args.get(idx).copied().unwrap_or(JsValue::UNDEFINED);
    if v.is_undefined() || v.is_null() {
        return Ok(0);
    }
    Ok(rt.to_number(v)? as i64)
}

fn arg_i32(rt: &mut Runtime, args: &[JsValue], idx: usize) -> JsResult<i32> {
    Ok(arg_i64(rt, args, idx)? as i32)
}

fn arg_bool(rt: &mut Runtime, args: &[JsValue], idx: usize) -> bool {
    args.get(idx).copied().is_some_and(|v| rt.to_boolean(v))
}

fn require_state_mut(rt: &mut Runtime) -> JsResult<&mut crate::browser::state::BrowserState> {
    if browser_state(rt).is_none() {
        return Err(throw_err(rt, "browser host state not installed"));
    }
    Ok(browser_state_mut(rt).expect("checked above"))
}

fn require_state(rt: &mut Runtime) -> JsResult<&crate::browser::state::BrowserState> {
    if browser_state(rt).is_none() {
        return Err(throw_err(rt, "browser host state not installed"));
    }
    Ok(browser_state(rt).expect("checked above"))
}

fn register_fn(rt: &mut Runtime, obj: GcRef, name: &str, cb: HostFnCallback, arity: u32) {
    let id = rt.register_host_fn(cb);
    let f_ref = rt.alloc_host_fn(name, id, arity, false);
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(
        obj,
        sym,
        JsValue::from_object(f_ref),
        PropertyAttrs::DATA_DEFAULT,
    );
}

fn define_prop_str(rt: &mut Runtime, obj: GcRef, key: &str, val: &str) -> JsResult<()> {
    let s = rt.alloc_string(val);
    let sym = rt.interner.intern(key);
    rt.define_own_data_property(obj, sym, s, PropertyAttrs::DATA_DEFAULT);
    Ok(())
}

fn alloc_uint8_array(rt: &mut Runtime, data: Vec<u8>) -> JsResult<JsValue> {
    let len = data.len();
    let mut ab_obj = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
    ab_obj.kind = ObjectKind::ArrayBuffer(Box::new(ArrayBufferData {
        data,
        max_byte_length: len,
        resizable: false,
        detached: false,
        wasm_memory: None,
    }));
    let ab_ref = rt.heap.alloc_object(ab_obj);
    let mut rt = rt.shadow_scope();
    rt.root(JsValue::from_object(ab_ref))?;
    let proto = rt.intrinsics.typed_array_protos[TypedArrayKind::Uint8.intrinsic_index()];
    let mut ta_obj = JsObject::new_ordinary(Some(proto));
    ta_obj.kind = ObjectKind::TypedArray(Box::new(TypedArrayData {
        buffer: ab_ref,
        kind: TypedArrayKind::Uint8,
        byte_offset: 0,
        length: len,
        auto_length: false,
    }));
    let ta_ref = rt.heap.alloc_object(ta_obj);
    Ok(JsValue::from_object(ta_ref))
}

fn extract_bytes(rt: &Runtime, val: JsValue) -> Option<Vec<u8>> {
    let r = val.as_object_ref()?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::TypedArray(ta) => {
            let ta = **ta;
            let len = typed_array_live_len(&rt.heap, ta)?;
            let start = ta.byte_offset;
            let end = start + len * ta.kind.elem_size();
            match &rt.heap.get_object(ta.buffer).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached && end <= ab.data.len() => {
                    Some(ab.data[start..end].to_vec())
                }
                ObjectKind::SharedArrayBuffer(sab) if end <= sab.data.len() => {
                    Some(sab.data[start..end].to_vec())
                }
                _ => None,
            }
        }
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(ab.data.clone()),
        ObjectKind::DataView(dv) => {
            let dv = **dv;
            match &rt.heap.get_object(dv.buffer).kind {
                ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                    let end = if dv.auto_length {
                        ab.data.len()
                    } else {
                        (dv.byte_offset + dv.byte_length).min(ab.data.len())
                    };
                    Some(ab.data[dv.byte_offset.min(end)..end].to_vec())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// DOM bindings
// ---------------------------------------------------------------------------

fn b_dom_create(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let kind_raw = arg_i32(rt, args, 0)?;
    let ns_raw = arg_i32(rt, args, 1)?;
    let text = arg_str(rt, args, 2)?;
    let kind = NodeKind::from_i32(kind_raw)
        .ok_or_else(|| throw_err(rt, "domCreate: invalid node kind"))?;
    let ns =
        Namespace::from_i32(ns_raw).ok_or_else(|| throw_err(rt, "domCreate: invalid namespace"))?;
    let res = require_state_mut(rt)?.doc_engine.create(kind, ns, &text);
    match res {
        Ok(id) => Ok(JsValue::from_i64(id)),
        Err(e) => Err(throw_dom_err(rt, "domCreate", e)),
    }
}

fn b_dom_attach(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let host = arg_i64(rt, args, 0)?;
    let mode_raw = arg_i32(rt, args, 1)?;
    let mode = AttachMode::from_i32(mode_raw)
        .ok_or_else(|| throw_err(rt, "domAttach: invalid attach mode"))?;
    let res = require_state_mut(rt)?.doc_engine.attach(host, mode);
    match res {
        Ok(id) => Ok(JsValue::from_i64(id)),
        Err(e) => Err(throw_dom_err(rt, "domAttach", e)),
    }
}

fn b_dom_insert(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let parent = arg_i64(rt, args, 0)?;
    let child = arg_i64(rt, args, 1)?;
    let before = arg_i64(rt, args, 2)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .insert(parent, child, before);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domInsert", e)),
    }
}

fn b_dom_replace(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let parent = arg_i64(rt, args, 0)?;
    let child = arg_i64(rt, args, 1)?;
    let old = arg_i64(rt, args, 2)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .replace(parent, child, old);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domReplace", e)),
    }
}

fn b_dom_remove(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.remove(node);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domRemove", e)),
    }
}

fn b_dom_clone(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let deep = arg_bool(rt, args, 1);
    let res = require_state_mut(rt)?.doc_engine.clone_node(node, deep);
    match res {
        Ok(id) => Ok(JsValue::from_i64(id)),
        Err(e) => Err(throw_dom_err(rt, "domClone", e)),
    }
}

fn b_dom_adopt(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let doc = arg_i64(rt, args, 0)?;
    let node = arg_i64(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.adopt(doc, node);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domAdopt", e)),
    }
}

fn b_dom_free(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.free(node);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domFree", e)),
    }
}

fn b_dom_live_count(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let n = require_state(rt)?.doc_engine.live_count();
    Ok(JsValue::from_i64(n))
}

fn b_dom_revision(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let n = require_state(rt)?.doc_engine.revision();
    Ok(JsValue::from_i64(n))
}

fn b_dom_set_state(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let bits = arg_i32(rt, args, 1)? as u32;
    let res = require_state_mut(rt)?.doc_engine.set_state(node, bits);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domSetState", e)),
    }
}

fn b_dom_set_data(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let text = arg_str(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.set_data(node, &text);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domSetData", e)),
    }
}

fn b_dom_append_data(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let text = arg_str(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.append_data(node, &text);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domAppendData", e)),
    }
}

fn b_dom_set_attr(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let key = arg_str(rt, args, 1)?;
    let val = arg_str(rt, args, 2)?;
    let res = require_state_mut(rt)?.doc_engine.set_attr(node, &key, &val);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domSetAttr", e)),
    }
}

fn b_dom_remove_attr(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let key = arg_str(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.remove_attr(node, &key);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domRemoveAttr", e)),
    }
}

fn b_dom_get(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let key_raw = arg_i32(rt, args, 1)?;
    let key = GetKey::from_i32(key_raw).ok_or_else(|| throw_err(rt, "domGet: invalid key"))?;
    let res = require_state(rt)?.doc_engine.get(node, key);
    match res {
        Ok(v) => Ok(JsValue::from_i64(v)),
        Err(e) => Err(throw_dom_err(rt, "domGet", e)),
    }
}

fn b_dom_read(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let key = arg_i32(rt, args, 1)?;
    let res = require_state(rt)?.doc_engine.read(node, key);
    match res {
        Ok(s) => Ok(rt.alloc_string(s)),
        Err(e) => Err(throw_dom_err(rt, "domRead", e)),
    }
}

fn b_dom_read_attr(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let name = arg_str(rt, args, 1)?;
    let res = require_state(rt)?.doc_engine.read_attr(node, &name);
    match res {
        Ok(Some(v)) => Ok(rt.alloc_string(v)),
        Ok(None) => Ok(JsValue::NULL),
        Err(e) => Err(throw_dom_err(rt, "domReadAttr", e)),
    }
}

fn b_dom_event_path(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let composed = arg_bool(rt, args, 1);
    let path = match require_state(rt)?.doc_engine.event_path(node, composed) {
        Ok(p) => p,
        Err(e) => return Err(throw_dom_err(rt, "domEventPath", e)),
    };
    let mut elems = Vec::with_capacity(path.len() * 2);
    for (cur, tgt) in path {
        elems.push(JsValue::from_i64(cur));
        elems.push(JsValue::from_i64(tgt));
    }
    Ok(rt.alloc_array(elems))
}

fn b_dom_watch(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let enabled = arg_bool(rt, args, 1);
    let res = require_state_mut(rt)?.doc_engine.watch(node, enabled);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "domWatch", e)),
    }
}

fn b_dom_poll_records(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let records = match require_state_mut(rt)?.doc_engine.poll_records(node) {
        Ok(r) => r,
        Err(e) => return Err(throw_dom_err(rt, "domPollRecords", e)),
    };
    let mut rt = rt.shadow_scope();
    let mut out = Vec::with_capacity(records.len());
    for rec in records {
        let obj = rt.alloc_ordinary_object();
        rt.root(obj)?;
        let obj_ref = obj
            .as_object_ref()
            .ok_or_else(|| throw_err(&mut rt, "alloc"))?;

        let s_target = rt.interner.intern("target");
        rt.define_own_data_property(
            obj_ref,
            s_target,
            JsValue::from_i64(rec.target),
            PropertyAttrs::DATA_DEFAULT,
        );
        let s_prev = rt.interner.intern("previousSibling");
        rt.define_own_data_property(
            obj_ref,
            s_prev,
            JsValue::from_i64(rec.previous_sibling),
            PropertyAttrs::DATA_DEFAULT,
        );
        let s_next = rt.interner.intern("nextSibling");
        rt.define_own_data_property(
            obj_ref,
            s_next,
            JsValue::from_i64(rec.next_sibling),
            PropertyAttrs::DATA_DEFAULT,
        );
        let added_vals: Vec<JsValue> = rec.added.into_iter().map(JsValue::from_i64).collect();
        let added_arr = rt.alloc_array(added_vals);
        rt.root(added_arr)?;
        let s_added = rt.interner.intern("added");
        rt.define_own_data_property(obj_ref, s_added, added_arr, PropertyAttrs::DATA_DEFAULT);

        let removed_vals: Vec<JsValue> = rec.removed.into_iter().map(JsValue::from_i64).collect();
        let removed_arr = rt.alloc_array(removed_vals);
        rt.root(removed_arr)?;
        let s_removed = rt.interner.intern("removed");
        rt.define_own_data_property(obj_ref, s_removed, removed_arr, PropertyAttrs::DATA_DEFAULT);

        let attr_val = match rec.attribute_name {
            Some(name) => rt.alloc_string(name),
            None => JsValue::NULL,
        };
        rt.root(attr_val)?;
        let s_attr = rt.interner.intern("attributeName");
        rt.define_own_data_property(obj_ref, s_attr, attr_val, PropertyAttrs::DATA_DEFAULT);

        let old_val = match rec.old_value {
            Some(old) => rt.alloc_string(old),
            None => JsValue::NULL,
        };
        rt.root(old_val)?;
        let s_old = rt.interner.intern("oldValue");
        rt.define_own_data_property(obj_ref, s_old, old_val, PropertyAttrs::DATA_DEFAULT);

        out.push(obj);
    }
    Ok(rt.alloc_array(out))
}

fn b_dom_flat_children(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let node = arg_i64(rt, args, 0)?;
    let list = match require_state(rt)?.doc_engine.flat_children(node) {
        Ok(v) => v,
        Err(e) => return Err(throw_dom_err(rt, "domFlatChildren", e)),
    };
    let vals = list.into_iter().map(JsValue::from_i64).collect();
    Ok(rt.alloc_array(vals))
}

// ---------------------------------------------------------------------------
// Wrapper cache bindings (GC-traced by BrowserState)
// ---------------------------------------------------------------------------

fn b_wrap_get(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_i64(rt, args, 0)?;
    Ok(require_state(rt)?.wrapper(id).unwrap_or(JsValue::UNDEFINED))
}

fn b_wrap_set(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_i64(rt, args, 0)?;
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    require_state_mut(rt)?.set_wrapper(id, val);
    Ok(JsValue::UNDEFINED)
}

fn b_wrap_delete(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let id = arg_i64(rt, args, 0)?;
    require_state_mut(rt)?.delete_wrapper(id);
    Ok(JsValue::UNDEFINED)
}

fn b_wrap_clear(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    require_state_mut(rt)?.clear_wrappers();
    Ok(JsValue::UNDEFINED)
}

// ---------------------------------------------------------------------------
// HTML parser bindings
// ---------------------------------------------------------------------------

fn b_html_begin(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let ctx = arg_str(rt, args, 0)?;
    let flags = arg_i32(rt, args, 1)?;
    let res = require_state_mut(rt)?.doc_engine.html_begin(&ctx, flags);
    match res {
        Ok(doc) => Ok(JsValue::from_i64(doc)),
        Err(e) => Err(throw_dom_err(rt, "htmlBegin", e)),
    }
}

fn b_html_feed(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let doc = arg_i64(rt, args, 0)?;
    let text = arg_str(rt, args, 1)?;
    let flags = arg_i32(rt, args, 2)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .html_feed(doc, text.as_bytes(), flags);
    match res {
        Ok(status) => Ok(JsValue::from_i64(status)),
        Err(e) => Err(throw_dom_err(rt, "htmlFeed", e)),
    }
}

fn b_html_info_pause(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let doc = arg_i64(rt, args, 0)?;
    let res = require_state(rt)?.doc_engine.html_info_pause(doc);
    match res {
        Ok(node) => Ok(JsValue::from_i64(node)),
        Err(e) => Err(throw_dom_err(rt, "htmlInfoPause", e)),
    }
}

fn b_html_info_quirks(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let doc = arg_i64(rt, args, 0)?;
    let res = require_state(rt)?.doc_engine.html_info_quirks(doc);
    match res {
        Ok(q) => Ok(JsValue::from_i64(q)),
        Err(e) => Err(throw_dom_err(rt, "htmlInfoQuirks", e)),
    }
}

fn b_html_free(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let doc = arg_i64(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.html_free(doc);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "htmlFree", e)),
    }
}

// ---------------------------------------------------------------------------
// CSS engine bindings
// ---------------------------------------------------------------------------

fn b_css_parse(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let text = arg_str(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.css_parse(&text);
    match res {
        Ok(h) => Ok(JsValue::from_i64(h)),
        Err(e) => Err(throw_dom_err(rt, "cssParse", e)),
    }
}

fn b_css_free(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.css_free(handle);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "cssFree", e)),
    }
}

fn b_css_adopt(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let other = arg_i64(rt, args, 1)?;
    let origin = arg_i32(rt, args, 2)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .css_adopt(handle, other, origin);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "cssAdopt", e)),
    }
}

fn b_css_matches(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let selector = arg_str(rt, args, 0)?;
    let node = arg_i64(rt, args, 1)?;
    let scope = arg_i64(rt, args, 2)?;
    let res = require_state(rt)?
        .doc_engine
        .css_matches(&selector, node, scope);
    match res {
        Ok(b) => Ok(JsValue::from_bool(b)),
        Err(e) => Err(throw_dom_err(rt, "cssMatches", e)),
    }
}

fn b_css_get(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let node = arg_i64(rt, args, 1)?;
    let prop = arg_str(rt, args, 2)?;
    let res = require_state_mut(rt)?
        .doc_engine
        .css_get(handle, node, &prop);
    match res {
        Ok(val) => Ok(rt.alloc_string(val)),
        Err(e) => Err(throw_dom_err(rt, "cssGet", e)),
    }
}

fn b_css_set_env(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let scope = arg_i64(rt, args, 1)?;
    let width = arg_i32(rt, args, 2)?.max(1) as u32;
    let container = arg_i32(rt, args, 3)?.max(1) as u32;
    let res = require_state_mut(rt)?
        .doc_engine
        .css_set_env(handle, scope, width, container);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "cssSetEnv", e)),
    }
}

fn b_css_clear_cache(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let handle = arg_i64(rt, args, 0)?;
    let res = require_state_mut(rt)?.doc_engine.css_clear_cache(handle);
    match res {
        Ok(()) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(throw_dom_err(rt, "cssClearCache", e)),
    }
}

// ---------------------------------------------------------------------------
// Host service broker, eval, encoding, and runtime utilities
// ---------------------------------------------------------------------------

fn b_boot_config(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let cfg = require_state(rt)?.boot.clone();
    let mut rt = rt.shadow_scope();
    let obj = rt.alloc_ordinary_object();
    rt.root(obj)?;
    let r = obj
        .as_object_ref()
        .ok_or_else(|| throw_err(&mut rt, "alloc"))?;
    define_prop_str(&mut rt, r, "url", &cfg.url)?;
    define_prop_str(&mut rt, r, "origin", &cfg.origin)?;
    define_prop_str(&mut rt, r, "userAgent", &cfg.user_agent)?;
    let s_w = rt.interner.intern("viewportW");
    rt.define_own_data_property(
        r,
        s_w,
        JsValue::from_i64(i64::from(cfg.viewport_w)),
        PropertyAttrs::DATA_DEFAULT,
    );
    let s_h = rt.interner.intern("viewportH");
    rt.define_own_data_property(
        r,
        s_h,
        JsValue::from_i64(i64::from(cfg.viewport_h)),
        PropertyAttrs::DATA_DEFAULT,
    );
    let s_host = rt.interner.intern("hasHost");
    rt.define_own_data_property(
        r,
        s_host,
        JsValue::from_bool(cfg.svc_call != 0),
        PropertyAttrs::DATA_DEFAULT,
    );
    Ok(obj)
}

fn b_host_fetch(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let req_json = arg_str(rt, args, 0)?;
    let res = require_state(rt)?.service_call(SVC_BROWSER_FETCH, req_json.as_bytes());
    match res {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(rt.alloc_string(text))
        }
        Err(msg) => Err(throw_err(rt, &msg)),
    }
}

fn b_host_cookie(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let req_json = arg_str(rt, args, 0)?;
    let st = require_state(rt)?;
    if st.boot.svc_call == 0 {
        return Ok(JsValue::NULL);
    }
    match st.service_call(SVC_BROWSER_COOKIE, req_json.as_bytes()) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(rt.alloc_string(text))
        }
        Err(msg) => Err(throw_err(rt, &msg)),
    }
}

fn b_host_storage(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let req_json = arg_str(rt, args, 0)?;
    let st = require_state(rt)?;
    if st.boot.svc_call == 0 {
        return Ok(JsValue::NULL);
    }
    match st.service_call(SVC_BROWSER_STORAGE, req_json.as_bytes()) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(rt.alloc_string(text))
        }
        Err(msg) => Err(throw_err(rt, &msg)),
    }
}

fn b_host_console(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let level = arg_str(rt, args, 0)?;
    let message = arg_str(rt, args, 1)?;
    let svc_call = {
        let st = require_state_mut(rt)?;
        if st.console_logs.len() >= 4096 {
            st.console_logs.remove(0);
        }
        st.console_logs.push((level.clone(), message.clone()));
        st.boot.svc_call
    };
    if svc_call != 0 {
        let mut payload = Vec::with_capacity(level.len() + 1 + message.len());
        payload.extend_from_slice(level.as_bytes());
        payload.push(b'\n');
        payload.extend_from_slice(message.as_bytes());
        if let Some(st) = browser_state(rt) {
            let _ = st.service_call(SVC_BROWSER_CONSOLE, &payload);
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn b_get_console_logs(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let logs = require_state(rt)?.console_logs.clone();
    let mut rt = rt.shadow_scope();
    let mut out = Vec::with_capacity(logs.len());
    for (level, msg) in logs {
        let obj = rt.alloc_ordinary_object();
        rt.root(obj)?;
        let r = obj
            .as_object_ref()
            .ok_or_else(|| throw_err(&mut rt, "alloc"))?;
        define_prop_str(&mut rt, r, "level", &level)?;
        define_prop_str(&mut rt, r, "message", &msg)?;
        out.push(obj);
    }
    Ok(rt.alloc_array(out))
}

fn b_clear_console_logs(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    require_state_mut(rt)?.console_logs.clear();
    Ok(JsValue::UNDEFINED)
}

fn b_host_navigate(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let url = arg_str(rt, args, 0)?;
    let st = require_state(rt)?;
    if st.boot.svc_call == 0 {
        return Ok(JsValue::from_bool(false));
    }
    match st.service_call(SVC_BROWSER_NAVIGATE, url.as_bytes()) {
        Ok(_) => Ok(JsValue::from_bool(true)),
        Err(msg) => Err(throw_err(rt, &msg)),
    }
}

fn b_eval_script(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let src = arg_str(rt, args, 0)?;
    eval_script_source(rt, &src, false)
}

fn b_eval_module(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let spec = arg_str(rt, args, 0)?;
    let src = arg_str(rt, args, 1)?;
    rt.module_sources.insert(spec.clone(), src);
    crate::modules::evaluate_module_entry(rt, &spec)?;
    Ok(JsValue::UNDEFINED)
}

fn b_base64_decode_bytes(
    rt: &mut Runtime,
    _: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let input = arg_str(rt, args, 0)?;
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(throw_err(rt, "invalid base64 character")),
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    alloc_uint8_array(rt, out)
}

/// Resolves relative ES module specifiers against the importing module URL or
/// current browser URL.
pub fn browser_resolve_module(rt: &mut Runtime, referrer: Option<&str>, spec: &str) -> String {
    if spec.starts_with("http://")
        || spec.starts_with("https://")
        || spec.starts_with("file://")
        || spec.starts_with("data:")
    {
        return spec.to_owned();
    }
    let base = referrer
        .map(str::to_owned)
        .or_else(|| browser_state(rt).map(|s| s.boot.url.clone()))
        .unwrap_or_else(|| "about:blank".to_owned());
    resolve_url_relative(&base, spec)
}

fn resolve_url_relative(base: &str, rel: &str) -> String {
    let Some((scheme, rest)) = base.split_once("://") else {
        return crate::modules::resolve_specifier(Some(base), rel);
    };
    let rest_no_hash = rest.split('#').next().unwrap_or(rest);
    let (authority, path_q) = match rest_no_hash.find('/') {
        Some(idx) => (&rest_no_hash[..idx], &rest_no_hash[idx..]),
        None => (rest_no_hash, "/"),
    };
    if rel.starts_with("//") {
        return format!("{scheme}:{rel}");
    }
    if rel.starts_with('/') {
        return format!("{scheme}://{authority}{rel}");
    }
    let path_only = path_q.split('?').next().unwrap_or("/");
    let dir = match path_only.rfind('/') {
        Some(idx) => &path_only[..=idx],
        None => "/",
    };
    let combined = format!("{dir}{rel}");
    let normalized = crate::modules::resolve_specifier(None, &combined);
    format!("{scheme}://{authority}{normalized}")
}

/// Fetches an ES module specifier via `SVC_BROWSER_FETCH` on demand.
pub fn browser_load_module(rt: &mut Runtime, spec: &str) -> JsResult<bool> {
    if rt.module_sources.contains_key(spec) {
        return Ok(false);
    }
    let svc_call = browser_state(rt).map_or(0, |s| s.boot.svc_call);
    if svc_call == 0 {
        return Ok(false);
    }
    let mut req = String::from("{\"method\":\"GET\",\"url\":\"");
    for ch in spec.chars() {
        match ch {
            '"' => req.push_str("\\\""),
            '\\' => req.push_str("\\\\"),
            c => req.push(c),
        }
    }
    req.push_str("\",\"headers\":{}}");
    let raw = match require_state(rt)?.service_call(SVC_BROWSER_FETCH, req.as_bytes()) {
        Ok(b) => b,
        Err(msg) => return Err(throw_err(rt, &msg)),
    };
    let resp_str = String::from_utf8_lossy(&raw).into_owned();
    let mut rt = rt.shadow_scope();
    let parsed = crate::json::parse(&mut rt, &resp_str)?;
    rt.root(parsed)?;
    let sym_err = rt.interner.intern("error");
    let err_v = rt.get_property_sym(parsed, sym_err)?;
    if !err_v.is_undefined() && !err_v.is_null() {
        let msg = rt.to_string_rust(err_v)?;
        return Err(throw_err(&mut rt, &format!("module fetch failed: {msg}")));
    }
    let sym_status = rt.interner.intern("status");
    let status_n = rt.get_property_sym(parsed, sym_status)?;
    let status = rt.to_number(status_n)? as i32;
    if !(200..300).contains(&status) {
        return Err(throw_err(
            &mut rt,
            &format!("module fetch HTTP {status}: {spec}"),
        ));
    }
    let sym_body = rt.interner.intern("body");
    let body_v = rt.get_property_sym(parsed, sym_body)?;
    let body = rt.to_string_rust(body_v)?;
    rt.module_sources.insert(spec.to_owned(), body);
    Ok(false)
}

/// Bounded browser event-loop turn driver (`on_drive_event_loop`).
///
/// Drains microtasks and fires only timers whose deadline has already arrived
/// (`due_ms <= now_ms`), capped at 64 ticks per turn so pages using
/// `setInterval(fn, 1000)` or long `setTimeout`s never hang navigation or eval.
pub fn drive_browser_event_loop(rt: &mut Runtime) -> JsResult<()> {
    const MAX_TURN_TICKS: usize = 64;
    rt.drain_microtasks();
    let _ = rt.run_checkpoint();
    for _ in 0..MAX_TURN_TICKS {
        if rt.timers.is_empty() {
            break;
        }
        let mut best_idx = 0usize;
        for i in 1..rt.timers.len() {
            let a = &rt.timers[i];
            let b = &rt.timers[best_idx];
            if a.due_ms < b.due_ms || (a.due_ms == b.due_ms && a.id < b.id) {
                best_idx = i;
            }
        }
        let now = host_clock_now_ms();
        if rt.timers[best_idx].due_ms > now {
            // Remaining timers are scheduled for the future; return promptly.
            break;
        }
        let entry = rt.timers.remove(best_idx);
        rt.async_waiters.retain(|w| w.timer_id != Some(entry.id));
        if let Some(iv) = entry.interval_ms {
            let step = iv.max(1);
            rt.timers.push(crate::runtime::TimerEntry {
                id: entry.id,
                callback: entry.callback,
                args: entry.args.clone(),
                due_ms: now.saturating_add(step),
                interval_ms: Some(step),
                refed: entry.refed,
                async_ctx: entry.async_ctx,
            });
        }
        let mut scope = rt.shadow_scope();
        let _ = scope.root(entry.callback);
        let _ = scope.root(entry.async_ctx.context);
        for &a in &entry.args {
            let _ = scope.root(a);
        }
        scope.push_async_context(entry.async_ctx);
        let saved_exc = scope.pending_exception;
        scope.pending_exception = JsValue::UNDEFINED;
        let global_this = JsValue::from_object(scope.global_obj);
        let call_res = if scope.is_callable(entry.callback) {
            scope.call_value(entry.callback, global_this, &entry.args)
        } else if let Some(eval_fn) = scope.eval_compiler {
            match scope.to_string_rust(entry.callback) {
                Ok(src) => eval_fn(&mut scope, &src, false),
                Err(JsThrow) => Err(JsThrow),
            }
        } else {
            Ok(JsValue::UNDEFINED)
        };
        if call_res.is_err() {
            let exc = scope.pending_exception;
            scope.pending_exception = JsValue::UNDEFINED;
            let msg = scope.format_display(exc);
            scope.pop_async_context();
            if let Some(st) = browser_state_mut(&mut scope) {
                if st.console_logs.len() >= 4096 {
                    st.console_logs.remove(0);
                }
                st.console_logs.push(("error".to_owned(), msg));
            }
        } else {
            scope.pop_async_context();
        }
        scope.pending_exception = saved_exc;
        drop(scope);
        rt.drain_microtasks();
        let _ = rt.run_checkpoint();
    }
    Ok(())
}

fn b_drain_microtasks(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    rt.drain_microtasks();
    Ok(JsValue::UNDEFINED)
}

fn b_set_root(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let name = arg_str(rt, args, 0)?;
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    require_state_mut(rt)?.set_root(name, val);
    Ok(JsValue::UNDEFINED)
}

fn b_perf_now(rt: &mut Runtime, _: JsValue, _: &[JsValue], _: bool) -> JsResult<JsValue> {
    let st = require_state(rt)?;
    if let Some(now_ns) = host_clock_read_u64(CLOCK_MONOTONIC_NS) {
        return Ok(JsValue::from_number(
            now_ns.saturating_sub(st.boot_mono_ns) as f64 / 1_000_000.0,
        ));
    }
    let elapsed = (host_clock_now_ms() as f64 - st.boot_ms).max(0.0);
    Ok(JsValue::from_number(elapsed))
}

fn b_utf8_encode(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let s = arg_str(rt, args, 0)?;
    alloc_uint8_array(rt, s.into_bytes())
}

fn b_utf8_decode(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let bytes = match extract_bytes(rt, val) {
        Some(b) => b,
        None => return Ok(rt.alloc_string("")),
    };
    let text = String::from_utf8_lossy(&bytes).into_owned();
    Ok(rt.alloc_string(text))
}

fn b_random_bytes(rt: &mut Runtime, _: JsValue, args: &[JsValue], _: bool) -> JsResult<JsValue> {
    let len = arg_i32(rt, args, 0)?.clamp(0, 65_536) as usize;
    let mut buf = vec![0u8; len];
    if host_random_bytes(&mut buf).is_err() {
        let mut seed = (host_clock_now_ms() as u64) ^ 0x9e37_79b9_7f4a_7c15;
        for b in &mut buf {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = seed as u8;
        }
    }
    alloc_uint8_array(rt, buf)
}

/// Microtask checkpoint hook registered on `Runtime::host_hooks.on_checkpoint`
/// so pending `MutationObserver` records are delivered automatically.
pub fn browser_checkpoint_hook(rt: &mut Runtime) -> JsResult<()> {
    let flush_fn = browser_state(rt)
        .and_then(|s| s.root("flushMutations"))
        .unwrap_or(JsValue::UNDEFINED);
    if rt.is_callable(flush_fn) {
        let _ = rt.call_value(flush_fn, JsValue::UNDEFINED, &[])?;
    }
    Ok(())
}

/// Allocates the private native binding object passed into `browser.js`.
pub fn create_browser_binding_object(rt: &mut Runtime) -> JsResult<JsValue> {
    let mut rt = rt.shadow_scope();
    let obj = rt.alloc_ordinary_object();
    rt.root(obj)?;
    let r = obj
        .as_object_ref()
        .ok_or_else(|| throw_err(&mut rt, "alloc browser bindings"))?;

    // DOM bindings
    register_fn(&mut rt, r, "domCreate", b_dom_create, 3);
    register_fn(&mut rt, r, "domAttach", b_dom_attach, 2);
    register_fn(&mut rt, r, "domInsert", b_dom_insert, 3);
    register_fn(&mut rt, r, "domReplace", b_dom_replace, 3);
    register_fn(&mut rt, r, "domRemove", b_dom_remove, 1);
    register_fn(&mut rt, r, "domClone", b_dom_clone, 2);
    register_fn(&mut rt, r, "domAdopt", b_dom_adopt, 2);
    register_fn(&mut rt, r, "domFree", b_dom_free, 1);
    register_fn(&mut rt, r, "domLiveCount", b_dom_live_count, 0);
    register_fn(&mut rt, r, "domRevision", b_dom_revision, 0);
    register_fn(&mut rt, r, "domSetState", b_dom_set_state, 2);
    register_fn(&mut rt, r, "domSetData", b_dom_set_data, 2);
    register_fn(&mut rt, r, "domAppendData", b_dom_append_data, 2);
    register_fn(&mut rt, r, "domSetAttr", b_dom_set_attr, 3);
    register_fn(&mut rt, r, "domRemoveAttr", b_dom_remove_attr, 2);
    register_fn(&mut rt, r, "domGet", b_dom_get, 2);
    register_fn(&mut rt, r, "domRead", b_dom_read, 2);
    register_fn(&mut rt, r, "domReadAttr", b_dom_read_attr, 2);
    register_fn(&mut rt, r, "domEventPath", b_dom_event_path, 2);
    register_fn(&mut rt, r, "domWatch", b_dom_watch, 2);
    register_fn(&mut rt, r, "domPollRecords", b_dom_poll_records, 1);
    register_fn(&mut rt, r, "domFlatChildren", b_dom_flat_children, 1);

    // Wrapper cache
    register_fn(&mut rt, r, "wrapGet", b_wrap_get, 1);
    register_fn(&mut rt, r, "wrapSet", b_wrap_set, 2);
    register_fn(&mut rt, r, "wrapDelete", b_wrap_delete, 1);
    register_fn(&mut rt, r, "wrapClear", b_wrap_clear, 0);

    // HTML parser
    register_fn(&mut rt, r, "htmlBegin", b_html_begin, 2);
    register_fn(&mut rt, r, "htmlFeed", b_html_feed, 3);
    register_fn(&mut rt, r, "htmlInfoPause", b_html_info_pause, 1);
    register_fn(&mut rt, r, "htmlInfoQuirks", b_html_info_quirks, 1);
    register_fn(&mut rt, r, "htmlFree", b_html_free, 1);

    // CSS engine
    register_fn(&mut rt, r, "cssParse", b_css_parse, 1);
    register_fn(&mut rt, r, "cssFree", b_css_free, 1);
    register_fn(&mut rt, r, "cssAdopt", b_css_adopt, 3);
    register_fn(&mut rt, r, "cssMatches", b_css_matches, 3);
    register_fn(&mut rt, r, "cssGet", b_css_get, 3);
    register_fn(&mut rt, r, "cssSetEnv", b_css_set_env, 4);
    register_fn(&mut rt, r, "cssClearCache", b_css_clear_cache, 1);

    // Visual pipeline (CSS UA/viewport, font, layout, compositor broker RPCs)
    crate::browser::visual::register_visual_bindings(&mut rt, r);

    // Host service broker & utilities
    register_fn(&mut rt, r, "bootConfig", b_boot_config, 0);
    register_fn(&mut rt, r, "hostFetch", b_host_fetch, 1);
    register_fn(&mut rt, r, "hostCookie", b_host_cookie, 1);
    register_fn(&mut rt, r, "hostStorage", b_host_storage, 1);
    register_fn(&mut rt, r, "hostConsole", b_host_console, 2);
    register_fn(&mut rt, r, "hostNavigate", b_host_navigate, 1);
    register_fn(&mut rt, r, "getConsoleLogs", b_get_console_logs, 0);
    register_fn(&mut rt, r, "clearConsoleLogs", b_clear_console_logs, 0);
    register_fn(&mut rt, r, "evalScript", b_eval_script, 1);
    register_fn(&mut rt, r, "evalModule", b_eval_module, 2);
    register_fn(&mut rt, r, "base64DecodeBytes", b_base64_decode_bytes, 1);
    register_fn(&mut rt, r, "drainMicrotasks", b_drain_microtasks, 0);
    register_fn(&mut rt, r, "setRoot", b_set_root, 2);
    register_fn(&mut rt, r, "perfNow", b_perf_now, 0);
    register_fn(&mut rt, r, "utf8Encode", b_utf8_encode, 1);
    register_fn(&mut rt, r, "utf8Decode", b_utf8_decode, 1);
    register_fn(&mut rt, r, "randomBytes", b_random_bytes, 1);

    Ok(obj)
}

/// Helper for native unit tests to inspect [`NodeId`] round-trips directly.
#[cfg(test)]
pub(crate) fn test_dom_create_and_wrap(rt: &mut Runtime, tag: &str) -> JsResult<NodeId> {
    let mut rt = rt.shadow_scope();
    let kind = JsValue::from_i32(NodeKind::Element as i32);
    let ns = JsValue::from_i32(Namespace::Html as i32);
    let tag_val = rt.alloc_string(tag);
    rt.root(tag_val)?;
    let id_val = b_dom_create(&mut rt, JsValue::UNDEFINED, &[kind, ns, tag_val], false)?;
    Ok(rt.to_number(id_val)? as NodeId)
}
