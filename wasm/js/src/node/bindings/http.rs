//! Fast zero-copy HTTP/1.1 parser, chunked transfer decoder, and wire serializer.
//!
//! Mirrors Node.js's native `llhttp` boundary: all header scanning, RFC 9110/9112
//! validation, smuggling rejection, chunked framing, and wire serialization run
//! directly on borrowed guest `Buffer` slices with zero regexes and minimal
//! JS object allocation.

use crate::gc::ObjectKind;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    alloc_buffer, arg_bool, arg_str, arg_u32, borrow_js_bytes, js_buf_slice, set_prop,
    throw_msg_error,
};

use sho_http::{
    ByteSpan, HeadParseOpts, MAX_HTTP_HEADER_BYTES, MAX_SAFE_INT_U64, decode_chunked_incremental,
    has_conn_token as has_conn_token_bytes, is_tchar, parse_head, trim_ows,
};

#[inline]
fn bytes_to_latin1_string(b: &[u8]) -> String {
    if b.is_ascii() {
        // SAFETY: verified pure ASCII, which is valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(b) }.to_owned()
    } else {
        b.iter().map(|&c| char::from(c)).collect()
    }
}

fn validate_header_value_val(rt: &mut Runtime, name: &str, val: JsValue) -> JsResult<()> {
    if let Some(sref) = val.as_string_ref()
        && let Some(ascii) = rt.heap.get_string(sref).as_ascii_str()
    {
        if ascii.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            rt.throw_type_error(&format!("Invalid characters in HTTP header \"{name}\""));
            return Err(JsThrow);
        }
        return Ok(());
    }
    if val.is_number() || val.is_bool() {
        return Ok(());
    }
    let s = rt.to_string_rust(val)?;
    if s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        rt.throw_type_error(&format!("Invalid characters in HTTP header \"{name}\""));
        return Err(JsThrow);
    }
    Ok(())
}

/// Allocates a JS string from raw HTTP Latin-1 bytes, reusing cached common
/// HTTP string atoms when matched and avoiding intermediate `String` allocation
/// on the ASCII fast path.
#[inline]
fn alloc_latin1_js_string(rt: &mut Runtime, bytes: &[u8]) -> JsValue {
    if let Some(atoms) = crate::node::node_state(rt).and_then(|n| n.http_atoms())
        && let Some(cached) = atoms.lookup_str(bytes)
    {
        return cached;
    }
    if bytes.is_ascii() {
        // SAFETY: `bytes.is_ascii()` guarantees valid UTF-8.
        let s = unsafe { std::str::from_utf8_unchecked(bytes) };
        rt.alloc_string(crate::js_string::JsString::from_str_slice(s))
    } else {
        rt.alloc_string(bytes_to_latin1_string(bytes))
    }
}

/// Interns an ASCII HTTP header name in lowercase without heap-allocating a `String`
/// for names up to 64 bytes (using cached common header `SymId`s first).
#[inline]
fn intern_lowercase_header(rt: &mut Runtime, key_b: &[u8]) -> crate::value::SymId {
    if let Some(atoms) = crate::node::node_state(rt).and_then(|n| n.http_atoms())
        && let Some(sym) = atoms.lookup_header_sym(key_b)
    {
        return sym;
    }
    let mut stack = [0u8; 64];
    if key_b.len() <= stack.len() {
        for (dst, &src) in stack[..key_b.len()].iter_mut().zip(key_b) {
            *dst = src.to_ascii_lowercase();
        }
        // SAFETY: `is_tchar` guarantees every byte in `key_b` is printable ASCII.
        let s = unsafe { std::str::from_utf8_unchecked(&stack[..key_b.len()]) };
        rt.interner.intern(s)
    } else {
        let owned: String = key_b
            .iter()
            .map(|&b| char::from(b.to_ascii_lowercase()))
            .collect();
        rt.interner.intern(&owned)
    }
}

fn ensure_http_atoms(rt: &mut Runtime) {
    if crate::node::node_state(rt).is_some_and(|n| n.http_atoms().is_none()) {
        let cache = Box::new(crate::node::HttpAtomCache::init(rt));
        if let Some(node) = crate::node::node_state_mut(rt) {
            node.set_http_atoms(cache);
        }
    }
}

/// Fast-path header object validator and flattener for `writeHead(code, obj)`
/// and `new ClientRequest({ headers: obj })`.
///
/// For plain ordinary objects without index properties or accessors, validates
/// every own enumerable header name and value in one Rust pass (zero
/// `Object.keys()` Array, zero JS `toLowerCase()`, zero per-header tuple
/// arrays) and returns a flat Array `[k0, v0, k1, v1, ..., flags]` where:
/// - bit 0 (1): `content-length` present
/// - bit 1 (2): `transfer-encoding` present
/// - bit 2 (4): `transfer-encoding` ends with `chunked`
/// - bit 3 (8): `connection` present
/// - bit 4 (16): `connection` contains `close`
/// - bit 5 (32): `host` present
///
/// Returns `null` for non-ordinary/Proxy/accessor/indexed objects so JS falls
/// back cleanly to the general `Object.keys` + `setHeader` loop.
pub(super) fn b_http_collect_headers(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let hdrs_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(obj_ref) = hdrs_val.as_object_ref() else {
        return Ok(JsValue::NULL);
    };
    ensure_http_atoms(rt);

    // Collect `(key_sym, val)` pairs from ordinary objects with no accessors/indices.
    let mut raw_entries: Vec<(crate::value::SymId, JsValue)> = Vec::new();
    let fast_ok = {
        let obj = rt.heap.get_object(obj_ref);
        if !matches!(obj.kind, ObjectKind::Ordinary) || obj.has_index_props {
            false
        } else {
            let mut ok = true;
            obj.for_each_own_prop(&rt.shapes, |p| {
                if !ok || !p.attrs.enumerable() || p.key.is_symbol() {
                    return;
                }
                if p.attrs.is_accessor() {
                    ok = false;
                    return;
                }
                if let Some(&val) = obj.slots.get(p.slot as usize)
                    && !val.is_empty()
                {
                    raw_entries.push((p.key, val));
                }
            });
            ok
        }
    };
    if !fast_ok {
        return Ok(JsValue::NULL);
    }

    // Validate names/values, deduplicate case-insensitively (last write wins),
    // and compute header flags in one pass.
    let mut flags: i32 = 0;
    let mut dedup: Vec<(crate::value::SymId, JsValue)> = Vec::with_capacity(raw_entries.len());
    for (key_sym, val) in raw_entries {
        let Some(key_str) = rt.interner.try_get(key_sym) else {
            return Ok(JsValue::NULL);
        };
        let kb = key_str.as_bytes();
        if kb.is_empty() || !kb.iter().copied().all(is_tchar) {
            let msg = format!("Invalid HTTP header name: {key_str}");
            rt.throw_type_error(&msg);
            return Err(JsThrow);
        }
        // Validate value (fast path for ASCII string / number / bool; bail to JS
        // fallback for exotic objects/arrays so `toString()` / array handling stays unified).
        let val_ascii_owned: Option<Vec<u8>> = if val.is_number() || val.is_bool() {
            None
        } else if let Some(vref) = val.as_string_ref() {
            let Some(va) = rt.heap.get_string(vref).as_ascii_str() else {
                return Ok(JsValue::NULL);
            };
            if va.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
                let msg = format!("Invalid characters in HTTP header \"{key_str}\"");
                rt.throw_type_error(&msg);
                return Err(JsThrow);
            }
            if kb.eq_ignore_ascii_case(b"connection")
                || kb.eq_ignore_ascii_case(b"transfer-encoding")
            {
                Some(va.as_bytes().to_vec())
            } else {
                None
            }
        } else {
            return Ok(JsValue::NULL);
        };

        if kb.eq_ignore_ascii_case(b"content-length") {
            flags |= 1;
        } else if kb.eq_ignore_ascii_case(b"transfer-encoding") {
            flags |= 2;
            flags &= !4;
            if let Some(ref vb) = val_ascii_owned {
                let last_tok = vb
                    .split(|&b| b == b',')
                    .map(trim_ows)
                    .rfind(|s| !s.is_empty());
                if last_tok.is_some_and(|t| t.eq_ignore_ascii_case(b"chunked")) {
                    flags |= 4;
                }
            }
        } else if kb.eq_ignore_ascii_case(b"connection") {
            flags |= 8;
            flags &= !16;
            if let Some(ref vb) = val_ascii_owned
                && has_conn_token_bytes(vb, b"close")
            {
                flags |= 16;
            }
        } else if kb.eq_ignore_ascii_case(b"host") {
            flags |= 32;
        }

        if let Some(pos) = dedup.iter().position(|&(prev_sym, _)| {
            rt.interner
                .try_get(prev_sym)
                .is_some_and(|ps| ps.as_bytes().eq_ignore_ascii_case(kb))
        }) {
            dedup[pos] = (key_sym, val);
        } else {
            dedup.push((key_sym, val));
        }
    }

    let mut rt = rt.shadow_scope();
    let arr_val = rt.alloc_boxed_array_with_capacity(dedup.len() * 2 + 1);
    rt.root(arr_val)?;
    let arr_ref = arr_val.as_object_ref().expect("array");
    for (key_sym, val) in dedup {
        let cached_ks = rt.interner.try_get(key_sym).and_then(|s| {
            crate::node::node_state(&rt)
                .and_then(|n| n.http_atoms())
                .and_then(|a| a.lookup_str(s.as_bytes()))
        });
        let ks = if let Some(v) = cached_ks {
            v
        } else {
            let mut stack = [0u8; 64];
            let len = rt.interner.try_get(key_sym).map_or(0, str::len);
            if len <= stack.len() {
                if let Some(s) = rt.interner.try_get(key_sym) {
                    stack[..len].copy_from_slice(s.as_bytes());
                }
                alloc_latin1_js_string(&mut rt, &stack[..len])
            } else {
                let owned = rt
                    .interner
                    .try_get(key_sym)
                    .expect("valid sym")
                    .as_bytes()
                    .to_vec();
                alloc_latin1_js_string(&mut rt, &owned)
            }
        };
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
            arr.push(ks);
            arr.push(val);
        }
    }
    if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
        arr.push(JsValue::from_i32(flags));
    }
    Ok(arr_val)
}

/// Validates an HTTP header name and value (or array of values) without regexes
/// or heap allocations on the common ASCII fast path.
pub(super) fn b_http_validate_header(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let name_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);

    // Zero-alloc fast path: ASCII string header name + (ASCII string | number | bool) value.
    if let Some(nref) = name_val.as_string_ref()
        && let Some(name_ascii) = rt.heap.get_string(nref).as_ascii_str()
    {
        if name_ascii.is_empty() || !name_ascii.bytes().all(is_tchar) {
            let msg = format!("Invalid HTTP header name: {name_ascii}");
            rt.throw_type_error(&msg);
            return Err(JsThrow);
        }
        if val.is_number() || val.is_bool() {
            return Ok(JsValue::UNDEFINED);
        }
        if let Some(vref) = val.as_string_ref()
            && let Some(val_ascii) = rt.heap.get_string(vref).as_ascii_str()
        {
            if val_ascii
                .bytes()
                .any(|b| b == b'\r' || b == b'\n' || b == 0)
            {
                let msg = format!("Invalid characters in HTTP header \"{name_ascii}\"");
                rt.throw_type_error(&msg);
                return Err(JsThrow);
            }
            return Ok(JsValue::UNDEFINED);
        }
        let name = name_ascii.to_owned();
        if let Some(r) = val.as_object_ref()
            && matches!(&rt.heap.get_object(r).kind, ObjectKind::Array(_))
        {
            let mut i = 0usize;
            while let Some(item) = match &rt.heap.get_object(r).kind {
                ObjectKind::Array(arr) => arr.get_val(i),
                _ => None,
            } {
                i += 1;
                let saved_sp = rt.shadow.sp();
                rt.root_push(item)?;
                let res = validate_header_value_val(rt, &name, item);
                rt.shadow.pop_to(saved_sp);
                res?;
            }
            return Ok(JsValue::UNDEFINED);
        }
        validate_header_value_val(rt, &name, val)?;
        return Ok(JsValue::UNDEFINED);
    }

    let name = rt.to_string_rust(name_val)?;
    if name.is_empty() || !name.bytes().all(is_tchar) {
        rt.throw_type_error(&format!("Invalid HTTP header name: {name}"));
        return Err(JsThrow);
    }
    if let Some(r) = val.as_object_ref()
        && matches!(&rt.heap.get_object(r).kind, ObjectKind::Array(_))
    {
        let mut i = 0usize;
        while let Some(item) = match &rt.heap.get_object(r).kind {
            ObjectKind::Array(arr) => arr.get_val(i),
            _ => None,
        } {
            i += 1;
            let saved_sp = rt.shadow.sp();
            rt.root_push(item)?;
            let res = validate_header_value_val(rt, &name, item);
            rt.shadow.pop_to(saved_sp);
            res?;
        }
        return Ok(JsValue::UNDEFINED);
    }
    validate_header_value_val(rt, &name, val)?;
    Ok(JsValue::UNDEFINED)
}

/// Parses an HTTP/1.1 request or response header block from `buf[offset..]`.
///
/// Returns `null` when `\r\n\r\n` has not arrived yet, throws on malformed
/// syntax / oversized headers / smuggling conflicts, or returns:
/// `{ headEnd, httpVersion, method, url, statusCode, statusMessage, headers,
///    rawHeaders, chunked, contentLength, keepAlive }`.
pub(super) fn b_http_parse_head(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let buf_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let offset = arg_u32(rt, args, 1, 0)? as usize;
    let is_response = arg_bool(rt, args, 2);

    let Some((bref, base, base_end)) = borrow_js_bytes(rt, buf_val) else {
        return Ok(JsValue::NULL);
    };
    let total_len = base_end - base;
    if offset >= total_len {
        return Ok(JsValue::NULL);
    }

    // Phase 1: zero-copy parse delegated to shared `sho_http::parse_head`, then
    // merge duplicate header spans for Node's `req.headers` / `res.headers`.
    enum HeaderSpan {
        Single(usize),
        Joined(Vec<usize>),
        SetCookie(Vec<usize>),
    }

    struct ParsedHead {
        head_end: usize,
        head_len: usize,
        http_version: ByteSpan,
        method: Option<ByteSpan>,
        url: Option<ByteSpan>,
        status_code: i32,
        status_message: Option<ByteSpan>,
        raw_pairs: Vec<(ByteSpan, ByteSpan)>,
        merged_headers: Vec<(ByteSpan, HeaderSpan)>,
        chunked: bool,
        content_length: Option<u64>,
        keep_alive: bool,
    }

    let mut head_stack = [0u8; 2048];
    let mut head_heap: Vec<u8> = Vec::new();

    let parsed: Result<Option<ParsedHead>, &'static str> = (|| {
        let data = js_buf_slice(rt, bref, base + offset, base_end);
        let opts = HeadParseOpts {
            is_response,
            max_header_bytes: MAX_HTTP_HEADER_BYTES,
            max_headers: 2_000,
            max_content_length: MAX_SAFE_INT_U64,
            strict_wasi: false,
        };
        let Some(p) = parse_head(data, opts).map_err(|e| e.message())? else {
            return Ok(None);
        };
        let sep = p.head_len;
        let head_bytes = &data[..sep];
        let raw_pairs = p.headers;
        let mut merged_headers: Vec<(ByteSpan, HeaderSpan)> = Vec::with_capacity(raw_pairs.len());
        let mut header_index: Option<crate::fxhash::FxHashMap<String, usize>> = None;
        let mut seen_cl = false;

        for (raw_idx, &(key_span, _)) in raw_pairs.iter().enumerate() {
            let key_b = &head_bytes[key_span.0 as usize..key_span.1 as usize];
            if key_b.eq_ignore_ascii_case(b"content-length") {
                if seen_cl {
                    continue;
                }
                seen_cl = true;
            }
            let is_set_cookie = key_b.eq_ignore_ascii_case(b"set-cookie");
            if header_index.is_none() && merged_headers.len() >= 32 {
                let mut idx_map = crate::fxhash::FxHashMap::default();
                idx_map.reserve(merged_headers.len() * 2);
                for (mi, &(ks, _)) in merged_headers.iter().enumerate() {
                    let k = head_bytes[ks.0 as usize..ks.1 as usize]
                        .iter()
                        .map(|&b| b.to_ascii_lowercase() as char)
                        .collect::<String>();
                    idx_map.insert(k, mi);
                }
                header_index = Some(idx_map);
            }
            let existing_idx = if let Some(ref map) = header_index {
                let lk: String = key_b
                    .iter()
                    .map(|&b| b.to_ascii_lowercase() as char)
                    .collect();
                map.get(&lk).copied()
            } else {
                merged_headers.iter().position(|(ks, _)| {
                    head_bytes[ks.0 as usize..ks.1 as usize].eq_ignore_ascii_case(key_b)
                })
            };
            if let Some(mi) = existing_idx {
                match &mut merged_headers[mi].1 {
                    HeaderSpan::Single(prev_idx) => {
                        let first = *prev_idx;
                        merged_headers[mi].1 = HeaderSpan::Joined(vec![first, raw_idx]);
                    }
                    HeaderSpan::Joined(list) | HeaderSpan::SetCookie(list) => list.push(raw_idx),
                }
            } else {
                let new_idx = merged_headers.len();
                let entry = if is_set_cookie {
                    HeaderSpan::SetCookie(vec![raw_idx])
                } else {
                    HeaderSpan::Single(raw_idx)
                };
                merged_headers.push((key_span, entry));
                if let Some(ref mut map) = header_index {
                    let lk: String = key_b
                        .iter()
                        .map(|&b| b.to_ascii_lowercase() as char)
                        .collect();
                    map.insert(lk, new_idx);
                }
            }
        }

        if sep <= head_stack.len() {
            head_stack[..sep].copy_from_slice(head_bytes);
        } else {
            head_heap.extend_from_slice(head_bytes);
        }

        Ok(Some(ParsedHead {
            head_end: offset + p.body_offset,
            head_len: sep,
            http_version: p.http_version,
            method: p.method,
            url: p.target,
            status_code: i32::from(p.status_code),
            status_message: p.status_message,
            raw_pairs,
            merged_headers,
            chunked: p.chunked,
            content_length: p.content_length,
            keep_alive: p.keep_alive,
        }))
    })();

    let parsed = match parsed {
        Ok(Some(p)) => p,
        Ok(None) => return Ok(JsValue::NULL),
        Err(msg) => return Err(throw_msg_error(rt, msg)),
    };
    let head_buf: &[u8] = if parsed.head_len <= head_stack.len() {
        &head_stack[..parsed.head_len]
    } else {
        &head_heap
    };
    let slice_span = |sp: ByteSpan| -> &[u8] { &head_buf[sp.0 as usize..sp.1 as usize] };

    // Phase 2: materialize compact JS result objects directly from `head_buf`,
    // sharing each allocated `JsString` between `rawHeaders` and `headers[lk]`.
    ensure_http_atoms(rt);
    let mut rt = rt.shadow_scope();
    let res_ref = rt.alloc_ordinary_ref();
    let res_val = JsValue::from_object(res_ref);
    rt.root(res_val)?;

    let headers_ref = rt.alloc_object_with_proto(None);
    let headers_val = JsValue::from_object(headers_ref);
    rt.root(headers_val)?;

    let raw_headers_val = rt.alloc_boxed_array_with_capacity(parsed.raw_pairs.len() * 2);
    rt.root(raw_headers_val)?;
    let raw_headers_ref = raw_headers_val.as_object_ref().expect("array");
    let mut raw_val_refs = Vec::with_capacity(parsed.raw_pairs.len());
    for &(ks_span, vs_span) in &parsed.raw_pairs {
        let ks = alloc_latin1_js_string(&mut rt, slice_span(ks_span));
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(raw_headers_ref).kind {
            arr.push(ks);
        }
        let vs = alloc_latin1_js_string(&mut rt, slice_span(vs_span));
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(raw_headers_ref).kind {
            arr.push(vs);
        }
        raw_val_refs.push(vs);
    }

    for (key_span, val) in parsed.merged_headers {
        let sym = intern_lowercase_header(&mut rt, slice_span(key_span));
        match val {
            HeaderSpan::Single(raw_idx) => {
                rt.define_own_data_property(
                    headers_ref,
                    sym,
                    raw_val_refs[raw_idx],
                    crate::gc::PropertyAttrs::DATA_DEFAULT,
                );
            }
            HeaderSpan::Joined(indices) => {
                let mut joined = String::new();
                for (j, raw_idx) in indices.into_iter().enumerate() {
                    if j > 0 {
                        joined.push_str(", ");
                    }
                    let b = slice_span(parsed.raw_pairs[raw_idx].1);
                    if b.is_ascii() {
                        // SAFETY: `b.is_ascii()` guarantees every byte is valid UTF-8.
                        joined.push_str(unsafe { std::str::from_utf8_unchecked(b) });
                    } else {
                        for &c in b {
                            joined.push(char::from(c));
                        }
                    }
                }
                let vs = rt.alloc_string(joined);
                rt.define_own_data_property(
                    headers_ref,
                    sym,
                    vs,
                    crate::gc::PropertyAttrs::DATA_DEFAULT,
                );
            }
            HeaderSpan::SetCookie(indices) => {
                let arr_val = rt.alloc_boxed_array_with_capacity(indices.len());
                let arr_ref = arr_val.as_object_ref().expect("array");
                rt.define_own_data_property(
                    headers_ref,
                    sym,
                    arr_val,
                    crate::gc::PropertyAttrs::DATA_DEFAULT,
                );
                for raw_idx in indices {
                    let vs = raw_val_refs[raw_idx];
                    if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
                        arr.push(vs);
                    }
                }
            }
        }
    }

    let ver_v = alloc_latin1_js_string(&mut rt, slice_span(parsed.http_version));
    rt.root(ver_v)?;
    let meth_v = match parsed.method {
        Some(sp) => {
            let v = alloc_latin1_js_string(&mut rt, slice_span(sp));
            rt.root(v)?;
            v
        }
        None => JsValue::UNDEFINED,
    };
    let url_v = match parsed.url {
        Some(sp) => {
            let v = alloc_latin1_js_string(&mut rt, slice_span(sp));
            rt.root(v)?;
            v
        }
        None => JsValue::UNDEFINED,
    };
    let sm_v = match parsed.status_message {
        Some(sp) => {
            let v = alloc_latin1_js_string(&mut rt, slice_span(sp));
            rt.root(v)?;
            v
        }
        None => JsValue::NULL,
    };

    let head_shape =
        if let Some(cached) = crate::node::node_state(&rt).and_then(|n| n.http_head_shape()) {
            cached
        } else {
            let mut s = crate::gc::ShapeTable::EMPTY;
            for name in [
                "headEnd",
                "httpVersion",
                "method",
                "url",
                "statusCode",
                "statusMessage",
                "headers",
                "rawHeaders",
                "chunked",
                "contentLength",
                "keepAlive",
            ] {
                let sym = rt.interner.intern(name);
                let (next, _) =
                    rt.shapes
                        .transition_add(s, sym, crate::gc::PropertyAttrs::DATA_DEFAULT);
                s = next;
            }
            if let Some(node) = crate::node::node_state_mut(&mut rt) {
                node.set_http_head_shape(s);
            }
            s
        };
    let o = rt.heap.get_object_mut(res_ref);
    o.shape = head_shape;
    o.slots.resize(11, JsValue::UNDEFINED);
    o.slots[0] = JsValue::from_i32(parsed.head_end as i32);
    o.slots[1] = ver_v;
    o.slots[2] = meth_v;
    o.slots[3] = url_v;
    o.slots[4] = JsValue::from_i32(parsed.status_code);
    o.slots[5] = sm_v;
    o.slots[6] = headers_val;
    o.slots[7] = raw_headers_val;
    o.slots[8] = JsValue::from_bool(parsed.chunked);
    o.slots[9] = match parsed.content_length {
        Some(n) => JsValue::from_number(n as f64),
        None => JsValue::from_i32(-1),
    };
    o.slots[10] = JsValue::from_bool(parsed.keep_alive);
    Ok(res_val)
}

/// Incrementally decodes all complete HTTP/1.1 chunked-transfer chunks starting
/// at `buf[offset..]`, coalescing all decoded payloads into a single `Buffer`.
///
/// Returns `{ done, consumed, data }` where `consumed` is relative to `offset`.
pub(super) fn b_http_parse_chunked(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let buf_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let offset = arg_u32(rt, args, 1, 0)? as usize;

    let Some((bref, base, base_end)) = borrow_js_bytes(rt, buf_val) else {
        let mut rt = rt.shadow_scope();
        let r = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(r);
        rt.root(o)?;
        set_prop(&mut rt, r, "done", JsValue::from_bool(false));
        set_prop(&mut rt, r, "consumed", JsValue::from_i32(0));
        set_prop(&mut rt, r, "data", JsValue::NULL);
        return Ok(o);
    };
    let total_len = base_end - base;
    if offset >= total_len {
        let mut rt = rt.shadow_scope();
        let r = rt.alloc_ordinary_ref();
        let o = JsValue::from_object(r);
        rt.root(o)?;
        set_prop(&mut rt, r, "done", JsValue::from_bool(false));
        set_prop(&mut rt, r, "consumed", JsValue::from_i32(0));
        set_prop(&mut rt, r, "data", JsValue::NULL);
        return Ok(o);
    }

    let decoded = {
        let data = js_buf_slice(rt, bref, base + offset, base_end);
        decode_chunked_incremental(data, MAX_HTTP_HEADER_BYTES, None).map_err(|e| e.message())
    };

    let (done, consumed, out) = match decoded {
        Ok(slice) => (slice.done, slice.consumed, slice.data),
        Err(msg) => return Err(throw_msg_error(rt, msg)),
    };

    let mut rt = rt.shadow_scope();
    let r = rt.alloc_ordinary_ref();
    let o = JsValue::from_object(r);
    rt.root(o)?;
    set_prop(&mut rt, r, "done", JsValue::from_bool(done));
    set_prop(&mut rt, r, "consumed", JsValue::from_i32(consumed as i32));
    let data_v = if out.is_empty() {
        JsValue::NULL
    } else {
        alloc_buffer(&mut rt, out)?
    };
    set_prop(&mut rt, r, "data", data_v);
    Ok(o)
}

fn push_http_latin1_str(rt: &mut Runtime, out: &mut Vec<u8>, s: &str) -> JsResult<()> {
    if s.is_ascii() {
        out.extend_from_slice(s.as_bytes());
        return Ok(());
    }
    out.reserve(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        if code > 0xFF {
            rt.throw_type_error("Invalid character in HTTP header");
            return Err(JsThrow);
        }
        out.push(code as u8);
    }
    Ok(())
}

#[inline]
fn push_i64_decimal(out: &mut Vec<u8>, mut n: i64) {
    let mut buf = [0u8; 24];
    let neg = n < 0;
    let mut u = if neg {
        n.wrapping_neg() as u64
    } else {
        n as u64
    };
    let mut pos = buf.len();
    if u == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while u > 0 {
            pos -= 1;
            buf[pos] = b'0' + (u % 10) as u8;
            u /= 10;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    let _ = &mut n;
    out.extend_from_slice(&buf[pos..]);
}

fn push_http_latin1_val(rt: &mut Runtime, out: &mut Vec<u8>, val: JsValue) -> JsResult<()> {
    if let Some(sref) = val.as_string_ref()
        && let Some(ascii) = rt.heap.get_string(sref).as_ascii_str()
    {
        out.extend_from_slice(ascii.as_bytes());
        return Ok(());
    }
    if let Some(i) = val.as_int() {
        push_i64_decimal(out, i);
        return Ok(());
    }
    let s = rt.to_string_rust(val)?;
    push_http_latin1_str(rt, out, &s)
}

pub(super) fn b_http_format_head(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let is_request = arg_bool(rt, args, 0);
    let field_a_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let field_b_val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let headers_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let body_val = args.get(4).copied().unwrap_or(JsValue::UNDEFINED);

    let mut out = Vec::with_capacity(256);

    // Zero-alloc ASCII/Int fast path for start-line formatting (`GET /path HTTP/1.1` / `HTTP/1.1 200 OK`).
    let start_line_done = if is_request {
        if let Some(aref) = field_a_val.as_string_ref()
            && let Some(bref) = field_b_val.as_string_ref()
            && let Some(fa) = rt.heap.get_string(aref).as_ascii_str()
            && let Some(fb) = rt.heap.get_string(bref).as_ascii_str()
        {
            if fa.is_empty()
                || !fa.bytes().all(is_tchar)
                || fb.is_empty()
                || fb
                    .bytes()
                    .any(|b| b == b'\r' || b == b'\n' || b == 0 || b.is_ascii_whitespace())
            {
                rt.throw_type_error("Invalid HTTP request method or path");
                return Err(JsThrow);
            }
            out.extend_from_slice(fa.as_bytes());
            out.push(b' ');
            out.extend_from_slice(fb.as_bytes());
            out.extend_from_slice(b" HTTP/1.1\r\n");
            true
        } else {
            false
        }
    } else if let Some(bref) = field_b_val.as_string_ref()
        && let Some(fb) = rt.heap.get_string(bref).as_ascii_str()
    {
        if let Some(code) = field_a_val.as_int()
            && (0..=9999).contains(&code)
        {
            if fb.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
                rt.throw_type_error("Invalid HTTP status code or message");
                return Err(JsThrow);
            }
            out.extend_from_slice(b"HTTP/1.1 ");
            push_i64_decimal(&mut out, code);
            out.push(b' ');
            out.extend_from_slice(fb.as_bytes());
            out.extend_from_slice(b"\r\n");
            true
        } else if let Some(aref) = field_a_val.as_string_ref()
            && let Some(fa) = rt.heap.get_string(aref).as_ascii_str()
        {
            if fa.is_empty()
                || !fa.bytes().all(|b| b.is_ascii_digit())
                || fb.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
            {
                rt.throw_type_error("Invalid HTTP status code or message");
                return Err(JsThrow);
            }
            out.extend_from_slice(b"HTTP/1.1 ");
            out.extend_from_slice(fa.as_bytes());
            out.push(b' ');
            out.extend_from_slice(fb.as_bytes());
            out.extend_from_slice(b"\r\n");
            true
        } else {
            false
        }
    } else {
        false
    };

    if !start_line_done {
        let field_a = arg_str(rt, args, 1)?;
        let field_b = arg_str(rt, args, 2)?;
        if is_request {
            if field_a.is_empty()
                || !field_a.bytes().all(is_tchar)
                || field_b.is_empty()
                || field_b
                    .bytes()
                    .any(|b| b == b'\r' || b == b'\n' || b == 0 || b.is_ascii_whitespace())
            {
                rt.throw_type_error("Invalid HTTP request method or path");
                return Err(JsThrow);
            }
            push_http_latin1_str(rt, &mut out, &field_a)?;
            out.push(b' ');
            push_http_latin1_str(rt, &mut out, &field_b)?;
            out.extend_from_slice(b" HTTP/1.1\r\n");
        } else {
            if field_a.is_empty()
                || !field_a.bytes().all(|b| b.is_ascii_digit())
                || field_b.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
            {
                rt.throw_type_error("Invalid HTTP status code or message");
                return Err(JsThrow);
            }
            out.extend_from_slice(b"HTTP/1.1 ");
            push_http_latin1_str(rt, &mut out, &field_a)?;
            out.push(b' ');
            push_http_latin1_str(rt, &mut out, &field_b)?;
            out.extend_from_slice(b"\r\n");
        }
    }

    if let Some(arr_ref) = headers_val.as_object_ref()
        && matches!(&rt.heap.get_object(arr_ref).kind, ObjectKind::Array(_))
    {
        let mut i = 0usize;
        while let Some((k_val, v_val)) = match &rt.heap.get_object(arr_ref).kind {
            ObjectKind::Array(arr) => {
                if i + 1 < arr.len() {
                    Some((
                        arr.get_val(i).unwrap_or(JsValue::UNDEFINED),
                        arr.get_val(i + 1).unwrap_or(JsValue::UNDEFINED),
                    ))
                } else {
                    None
                }
            }
            _ => None,
        } {
            i += 2;
            // Zero-rooting fast path when both header name and value are valid ASCII or Int50.
            if let Some(ksr) = k_val.as_string_ref()
                && let Some(ka) = rt.heap.get_string(ksr).as_ascii_str()
            {
                if ka.is_empty() || !ka.bytes().all(is_tchar) {
                    rt.throw_type_error("Invalid HTTP header name");
                    return Err(JsThrow);
                }
                if let Some(vsr) = v_val.as_string_ref()
                    && let Some(va) = rt.heap.get_string(vsr).as_ascii_str()
                {
                    if va.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
                        rt.throw_type_error("Invalid HTTP header value");
                        return Err(JsThrow);
                    }
                    out.extend_from_slice(ka.as_bytes());
                    out.extend_from_slice(b": ");
                    out.extend_from_slice(va.as_bytes());
                    out.extend_from_slice(b"\r\n");
                    continue;
                }
                if let Some(n) = v_val.as_int() {
                    out.extend_from_slice(ka.as_bytes());
                    out.extend_from_slice(b": ");
                    push_i64_decimal(&mut out, n);
                    out.extend_from_slice(b"\r\n");
                    continue;
                }
            }
            let saved_sp = rt.shadow.sp();
            if rt.root_push_all(&[k_val, v_val]).is_err() {
                rt.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
            let res: JsResult<()> = (|| {
                if let Some(vr) = v_val.as_object_ref()
                    && matches!(&rt.heap.get_object(vr).kind, ObjectKind::Array(_))
                {
                    let mut j = 0usize;
                    while let Some(item) = match &rt.heap.get_object(vr).kind {
                        ObjectKind::Array(varr) => varr.get_val(j),
                        _ => None,
                    } {
                        j += 1;
                        let item_sp = rt.shadow.sp();
                        rt.root_push(item)?;
                        let r = (|| {
                            let name_start = out.len();
                            push_http_latin1_val(rt, &mut out, k_val)?;
                            if out.len() == name_start
                                || !out[name_start..].iter().copied().all(is_tchar)
                            {
                                rt.throw_type_error("Invalid HTTP header name");
                                return Err(JsThrow);
                            }
                            out.extend_from_slice(b": ");
                            let val_start = out.len();
                            push_http_latin1_val(rt, &mut out, item)?;
                            if out[val_start..]
                                .iter()
                                .any(|&b| b == b'\r' || b == b'\n' || b == 0)
                            {
                                rt.throw_type_error("Invalid HTTP header value");
                                return Err(JsThrow);
                            }
                            out.extend_from_slice(b"\r\n");
                            Ok(())
                        })();
                        rt.shadow.pop_to(item_sp);
                        r?;
                    }
                } else {
                    let name_start = out.len();
                    push_http_latin1_val(rt, &mut out, k_val)?;
                    if out.len() == name_start || !out[name_start..].iter().copied().all(is_tchar) {
                        rt.throw_type_error("Invalid HTTP header name");
                        return Err(JsThrow);
                    }
                    out.extend_from_slice(b": ");
                    let val_start = out.len();
                    push_http_latin1_val(rt, &mut out, v_val)?;
                    if out[val_start..]
                        .iter()
                        .any(|&b| b == b'\r' || b == b'\n' || b == 0)
                    {
                        rt.throw_type_error("Invalid HTTP header value");
                        return Err(JsThrow);
                    }
                    out.extend_from_slice(b"\r\n");
                }
                Ok(())
            })();
            rt.shadow.pop_to(saved_sp);
            res?;
        }
    }
    out.extend_from_slice(b"\r\n");
    // Borrow `body_val` AFTER all header coercions have run so user `toString()`
    // hooks cannot invalidate or detach `body_val`'s backing ArrayBuffer.
    if let Some((bref, lo, hi)) = borrow_js_bytes(rt, body_val) {
        if hi > lo {
            out.extend_from_slice(js_buf_slice(rt, bref, lo, hi));
        }
    } else if let Some(sr) = body_val.as_string_ref()
        && let Some(ascii) = rt.heap.get_string(sr).as_ascii_str()
    {
        out.extend_from_slice(ascii.as_bytes());
    } else if body_val.is_string() {
        let s = rt.to_string_rust(body_val)?;
        out.extend_from_slice(s.as_bytes());
    }
    alloc_buffer(rt, out)
}

/// Frames an HTTP/1.1 chunked body payload into a single `Buffer`:
/// `[optionalHeadBuf] + <hex-len>\r\n + <chunk> + \r\n + [optional 0\r\n\r\n]`.
pub(super) fn b_http_frame_chunk(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let chunk_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let head_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let is_final = arg_bool(rt, args, 2);

    let chunk_borrowed = borrow_js_bytes(rt, chunk_val);
    let head_borrowed = borrow_js_bytes(rt, head_val);
    let chunk_len = chunk_borrowed.map_or(0, |(_, lo, hi)| hi - lo);
    let head_len = head_borrowed.map_or(0, |(_, lo, hi)| hi - lo);

    let mut hex_buf = [0u8; 18];
    let hex_len = if chunk_len > 0 {
        use std::io::Write;
        let mut cursor = std::io::Cursor::new(&mut hex_buf[..]);
        let _ = write!(cursor, "{chunk_len:x}\r\n");
        cursor.position() as usize
    } else {
        0
    };
    let tail_len = if is_final { 5 } else { 0 };
    let extra = if chunk_len > 0 {
        hex_len + chunk_len + 2
    } else {
        0
    };

    let mut out = Vec::with_capacity(head_len + extra + tail_len);
    if let Some((href, lo, hi)) = head_borrowed
        && hi > lo
    {
        out.extend_from_slice(js_buf_slice(rt, href, lo, hi));
    }
    if let Some((cref, lo, hi)) = chunk_borrowed
        && hi > lo
    {
        out.extend_from_slice(&hex_buf[..hex_len]);
        out.extend_from_slice(js_buf_slice(rt, cref, lo, hi));
        out.extend_from_slice(b"\r\n");
    }
    if is_final {
        out.extend_from_slice(b"0\r\n\r\n");
    }
    alloc_buffer(rt, out)
}

/// Maximum single WebSocket frame payload accepted by `wsDecodeFrame` (64 MiB).
const MAX_WS_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Encodes a single RFC 6455 WebSocket frame.
///
/// Arguments: `(opcode: i32, payload: BufferSource | null, fin: bool, maskKey: BufferSource | null)`
pub(super) fn b_ws_encode_frame(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let opcode = arg_u32(rt, args, 0, 0)?;
    if opcode > 0x0f {
        rt.throw_range_error("Invalid WebSocket opcode");
        return Err(JsThrow);
    }
    let fin = arg_bool(rt, args, 2);
    let payload_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let payload_borrowed = if payload_val.is_null() || payload_val.is_undefined() {
        None
    } else {
        borrow_js_bytes(rt, payload_val)
    };
    let payload_len = payload_borrowed.map_or(0, |(_, lo, hi)| hi - lo);
    if opcode >= 0x08 && (!fin || payload_len > 125) {
        rt.throw_range_error("WebSocket control frames must be unfragmented and <= 125 bytes");
        return Err(JsThrow);
    }
    let mask_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let mask_key: Option<[u8; 4]> = if mask_val.is_null() || mask_val.is_undefined() {
        None
    } else if let Some((mref, mlo, mhi)) = borrow_js_bytes(rt, mask_val)
        && mhi - mlo == 4
    {
        let s = js_buf_slice(rt, mref, mlo, mhi);
        Some([s[0], s[1], s[2], s[3]])
    } else {
        rt.throw_type_error("WebSocket mask key must be 4 bytes");
        return Err(JsThrow);
    };

    let mask_bit = if mask_key.is_some() { 0x80u8 } else { 0x00u8 };
    let hdr_extra = if payload_len < 126 {
        0
    } else if payload_len <= 0xffff {
        2
    } else {
        8
    };
    let mask_len = if mask_key.is_some() { 4 } else { 0 };
    let mut out = Vec::with_capacity(2 + hdr_extra + mask_len + payload_len);
    out.push((if fin { 0x80 } else { 0x00 }) | (opcode as u8));
    if payload_len < 126 {
        out.push(mask_bit | (payload_len as u8));
    } else if payload_len <= 0xffff {
        out.push(mask_bit | 126);
        out.extend_from_slice(&(payload_len as u16).to_be_bytes());
    } else {
        out.push(mask_bit | 127);
        out.extend_from_slice(&(payload_len as u64).to_be_bytes());
    }
    if let Some(mk) = mask_key {
        out.extend_from_slice(&mk);
    }
    if let Some((pref, plo, phi)) = payload_borrowed {
        let src = js_buf_slice(rt, pref, plo, phi);
        if let Some(mk) = mask_key {
            let start = out.len();
            out.extend_from_slice(src);
            for (i, byte) in out[start..].iter_mut().enumerate() {
                *byte ^= mk[i & 3];
            }
        } else {
            out.extend_from_slice(src);
        }
    }
    alloc_buffer(rt, out)
}

/// Decodes one RFC 6455 WebSocket frame from `buf[offset..]`.
///
/// Arguments: `(buf: BufferSource, offset: i32, expectMasked: bool)`
/// Returns `null` if incomplete, or `{ fin, opcode, payload, nextOff }`.
pub(super) fn b_ws_decode_frame(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let buf_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some((bref, blo, bhi)) = borrow_js_bytes(rt, buf_val) else {
        rt.throw_type_error("wsDecodeFrame: expected BufferSource");
        return Err(JsThrow);
    };
    let raw_off = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => rt.to_number(v)?,
        _ => 0.0,
    };
    if !raw_off.is_finite() || raw_off < 0.0 || raw_off > u32::MAX as f64 {
        rt.throw_range_error("wsDecodeFrame: invalid offset");
        return Err(JsThrow);
    }
    let off = raw_off as usize;
    let expect_masked = arg_bool(rt, args, 2);
    let data = js_buf_slice(rt, bref, blo, bhi);
    if off >= data.len() || data.len() - off < 2 {
        return Ok(JsValue::NULL);
    }
    let slice = &data[off..];
    let b0 = slice[0];
    let b1 = slice[1];
    let fin = (b0 & 0x80) != 0;
    let rsv = b0 & 0x70;
    let opcode = b0 & 0x0f;
    let masked = (b1 & 0x80) != 0;

    if rsv != 0 {
        return Err(throw_msg_error(
            rt,
            "WebSocket protocol error: non-zero RSV bits",
        ));
    }
    if matches!(opcode, 3..=7 | 11..=15) {
        return Err(throw_msg_error(
            rt,
            "WebSocket protocol error: reserved opcode",
        ));
    }
    if masked != expect_masked {
        return Err(throw_msg_error(
            rt,
            "WebSocket protocol error: unexpected frame mask bit",
        ));
    }

    let mut pos = 2usize;
    let payload_len: usize = match b1 & 0x7f {
        n @ 0..=125 => n as usize,
        126 => {
            if slice.len() < pos + 2 {
                return Ok(JsValue::NULL);
            }
            let len = u16::from_be_bytes([slice[pos], slice[pos + 1]]) as usize;
            pos += 2;
            len
        }
        _ => {
            if slice.len() < pos + 8 {
                return Ok(JsValue::NULL);
            }
            let raw = u64::from_be_bytes([
                slice[pos],
                slice[pos + 1],
                slice[pos + 2],
                slice[pos + 3],
                slice[pos + 4],
                slice[pos + 5],
                slice[pos + 6],
                slice[pos + 7],
            ]);
            pos += 8;
            if (raw & (1u64 << 63)) != 0 || raw > MAX_WS_FRAME_BYTES as u64 {
                return Err(throw_msg_error(
                    rt,
                    "WebSocket protocol error: invalid or oversized payload length",
                ));
            }
            raw as usize
        }
    };

    if opcode >= 0x08 && (!fin || payload_len > 125) {
        return Err(throw_msg_error(
            rt,
            "WebSocket protocol error: invalid control frame",
        ));
    }
    if payload_len > MAX_WS_FRAME_BYTES {
        return Err(throw_msg_error(
            rt,
            "WebSocket frame exceeds maximum allowed size",
        ));
    }

    let mask_key = if masked {
        if slice.len() < pos + 4 {
            return Ok(JsValue::NULL);
        }
        let mk = [slice[pos], slice[pos + 1], slice[pos + 2], slice[pos + 3]];
        pos += 4;
        Some(mk)
    } else {
        None
    };

    let Some(frame_end) = pos.checked_add(payload_len) else {
        return Err(throw_msg_error(rt, "WebSocket frame length overflow"));
    };
    if slice.len() < frame_end {
        return Ok(JsValue::NULL);
    }

    let mut payload = slice[pos..frame_end].to_vec();
    if let Some(mk) = mask_key {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mk[i & 3];
        }
    }
    let next_off = off + frame_end;

    let mut rt = rt.shadow_scope();
    let payload_buf = alloc_buffer(&mut rt, payload)?;
    rt.root(payload_buf)?;
    let obj = rt.alloc_ordinary_object();
    let obj_ref = obj.as_object_ref().unwrap();
    rt.root(obj)?;
    set_prop(&mut rt, obj_ref, "fin", JsValue::from_bool(fin));
    set_prop(&mut rt, obj_ref, "opcode", JsValue::from_i32(opcode as i32));
    set_prop(&mut rt, obj_ref, "payload", payload_buf);
    set_prop(
        &mut rt,
        obj_ref,
        "nextOff",
        JsValue::from_number(next_off as f64),
    );
    Ok(obj)
}
