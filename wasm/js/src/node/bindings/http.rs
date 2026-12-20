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

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_SAFE_INT_U64: u64 = 9_007_199_254_740_991; // 2^53 - 1

/// RFC 9110 `tchar`: token characters allowed in HTTP field names and methods.
#[inline]
const fn is_tchar(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#'
            | b'$'
            | b'%'
            | b'&'
            | b'\''
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'^'
            | b'_'
            | b'`'
            | b'|'
            | b'~'
            | b'0'..=b'9'
            | b'A'..=b'Z'
            | b'a'..=b'z'
    )
}

#[inline]
fn find_crlf(hay: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + 1 < hay.len() {
        let rel = hay[i..hay.len() - 1].iter().position(|&b| b == b'\r')?;
        i += rel;
        if hay[i + 1] == b'\n' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_crlf_crlf(hay: &[u8]) -> Option<usize> {
    if hay.len() < 4 {
        return None;
    }
    let limit = hay.len() - 4;
    let mut i = 0;
    while i <= limit {
        let rel = hay[i..=limit].iter().position(|&b| b == b'\r')?;
        i += rel;
        if hay[i + 1] == b'\n' && hay[i + 2] == b'\r' && hay[i + 3] == b'\n' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn trim_ows(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b == b' ' || b == b'\t' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b == b' ' || b == b'\t' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn bytes_to_latin1_string(b: &[u8]) -> String {
    if b.is_ascii() {
        // SAFETY: verified pure ASCII, which is valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(b) }.to_owned()
    } else {
        b.iter().map(|&c| char::from(c)).collect()
    }
}

#[inline]
fn has_conn_token_bytes(hdr: &[u8], token_lower: &[u8]) -> bool {
    for part in hdr.split(|&b| b == b',') {
        let t = trim_ows(part);
        if t.len() == token_lower.len()
            && t.iter()
                .zip(token_lower)
                .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        {
            return true;
        }
    }
    false
}

fn parse_strict_content_length_bytes(b: &[u8]) -> Option<u64> {
    let t = trim_ows(b);
    if t.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &c in t {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u64::from(c - b'0'))?;
        if acc > MAX_SAFE_INT_U64 {
            return None;
        }
    }
    Some(acc)
}

fn parse_http_version(b: &[u8]) -> Option<&[u8]> {
    let rest = b.strip_prefix(b"HTTP/")?;
    let dot = rest.iter().position(|&c| c == b'.')?;
    let major = &rest[..dot];
    let minor = &rest[dot + 1..];
    if major.is_empty()
        || minor.is_empty()
        || !major.iter().all(u8::is_ascii_digit)
        || !minor.iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    Some(rest)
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
    if let Some(atoms) = rt.node.as_ref().and_then(|n| n.http_atoms.as_ref())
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
    if let Some(atoms) = rt.node.as_ref().and_then(|n| n.http_atoms.as_ref())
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
    if rt.node.as_ref().is_some_and(|n| n.http_atoms.is_none()) {
        let cache = Box::new(crate::node::HttpAtomCache::init(rt));
        if let Some(node) = rt.node.as_mut() {
            node.http_atoms = Some(cache);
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
            rt.node
                .as_ref()
                .and_then(|n| n.http_atoms.as_ref())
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
                if rt.shadow.push(item).is_none() {
                    rt.throw_range_error("Shadow stack overflow");
                    return Err(JsThrow);
                }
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
            if rt.shadow.push(item).is_none() {
                rt.throw_range_error("Shadow stack overflow");
                return Err(JsThrow);
            }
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

    // Phase 1: zero-copy parse storing byte-offset spans `(start, end)` relative
    // to `head_bytes` — zero per-header Rust `String` heap allocations.
    type ByteSpan = (u32, u32);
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
        let scan_lim = data.len().min(MAX_HTTP_HEADER_BYTES + 4);
        let Some(sep) = find_crlf_crlf(&data[..scan_lim]) else {
            if data.len() > MAX_HTTP_HEADER_BYTES {
                return Err("HTTP headers too large");
            }
            return Ok(None);
        };
        if sep > MAX_HTTP_HEADER_BYTES {
            return Err("HTTP headers too large");
        }
        let head_bytes = &data[..sep];
        let base_ptr = head_bytes.as_ptr() as usize;
        let to_span = |slice: &[u8]| -> ByteSpan {
            let start = (slice.as_ptr() as usize - base_ptr) as u32;
            (start, start + slice.len() as u32)
        };

        let first_end = find_crlf(head_bytes).unwrap_or(head_bytes.len());
        let first_line = &head_bytes[..first_end];
        if first_line.iter().any(|&b| b == b'\r' || b == b'\n') {
            return Err("Malformed HTTP start line");
        }

        let (http_version, method, url, status_code, status_message, is_http_11) = if is_response {
            let sp1 = first_line
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .ok_or("Malformed HTTP response line")?;
            let ver =
                parse_http_version(&first_line[..sp1]).ok_or("Malformed HTTP response line")?;
            let mut rest = &first_line[sp1..];
            while rest.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                rest = &rest[1..];
            }
            if rest.len() < 3 || !rest[..3].iter().all(u8::is_ascii_digit) {
                return Err("Malformed HTTP response line");
            }
            let code = i32::from(rest[0] - b'0') * 100
                + i32::from(rest[1] - b'0') * 10
                + i32::from(rest[2] - b'0');
            let after_code = &rest[3..];
            let msg = if after_code.is_empty() {
                None
            } else if after_code[0] == b' ' || after_code[0] == b'\t' {
                let mut m = after_code;
                while m.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                    m = &m[1..];
                }
                if m.is_empty() { None } else { Some(to_span(m)) }
            } else {
                return Err("Malformed HTTP response line");
            };
            (to_span(ver), None, None, code, msg, ver == b"1.1")
        } else {
            let sp1 = first_line
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .ok_or("Malformed HTTP request line")?;
            let meth = &first_line[..sp1];
            if meth.is_empty() || !meth.iter().copied().all(is_tchar) {
                return Err("Malformed HTTP request line");
            }
            let mut rest = &first_line[sp1..];
            while rest.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                rest = &rest[1..];
            }
            let sp2 = rest
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .ok_or("Malformed HTTP request line")?;
            let target = &rest[..sp2];
            if target.is_empty() {
                return Err("Malformed HTTP request line");
            }
            let mut ver_part = &rest[sp2..];
            while ver_part.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                ver_part = &ver_part[1..];
            }
            let ver = parse_http_version(ver_part).ok_or("Malformed HTTP request line")?;
            (
                to_span(ver),
                Some(to_span(meth)),
                Some(to_span(target)),
                0,
                None,
                ver == b"1.1",
            )
        };

        const MAX_HTTP_HEADERS: usize = 2_000;
        let mut raw_pairs: Vec<(ByteSpan, ByteSpan)> = Vec::with_capacity(8);
        let mut merged_headers: Vec<(ByteSpan, HeaderSpan)> = Vec::with_capacity(8);
        // Lazy O(1) header dedup map promoted only when a message carries >= 32
        // unique headers, keeping common requests zero-alloc and preventing O(N^2) DoS.
        let mut header_index: Option<crate::fxhash::FxHashMap<String, usize>> = None;
        let mut has_te = false;
        let mut chunked = false;
        let mut chunked_count: usize = 0;
        let mut seen_cl: Option<&[u8]> = None;
        let mut conn_close = false;
        let mut conn_keep_alive = false;

        let mut pos = if first_end + 2 <= head_bytes.len() {
            first_end + 2
        } else {
            head_bytes.len()
        };
        while pos < head_bytes.len() {
            if raw_pairs.len() >= MAX_HTTP_HEADERS {
                return Err("Too many HTTP headers");
            }
            let line_end = find_crlf(&head_bytes[pos..]).map_or(head_bytes.len(), |r| pos + r);
            let line = &head_bytes[pos..line_end];
            pos = if line_end + 2 <= head_bytes.len() {
                line_end + 2
            } else {
                head_bytes.len()
            };
            if line.iter().any(|&b| b == b'\r' || b == b'\n') {
                return Err("Invalid bare CR or LF in HTTP header");
            }
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                return Err("Malformed HTTP header line");
            };
            let key_b = &line[..colon];
            if key_b.is_empty() || !key_b.iter().copied().all(is_tchar) {
                return Err("Invalid HTTP header name");
            }
            let val_b = trim_ows(&line[colon + 1..]);
            let key_span = to_span(key_b);
            let val_span = to_span(val_b);

            if key_b.eq_ignore_ascii_case(b"content-length") {
                if let Some(prev) = seen_cl {
                    if prev != val_b {
                        return Err("Conflicting duplicate Content-Length headers");
                    }
                    raw_pairs.push((key_span, val_span));
                    continue;
                }
                seen_cl = Some(val_b);
            } else if key_b.eq_ignore_ascii_case(b"transfer-encoding") {
                has_te = true;
                let mut last_tok: Option<&[u8]> = None;
                for part in val_b.split(|&b| b == b',') {
                    let t = trim_ows(part);
                    if !t.is_empty() {
                        if t.eq_ignore_ascii_case(b"chunked") {
                            chunked_count += 1;
                        }
                        last_tok = Some(t);
                    }
                }
                chunked = last_tok.is_some_and(|t| t.eq_ignore_ascii_case(b"chunked"));
            } else if key_b.eq_ignore_ascii_case(b"connection") {
                if has_conn_token_bytes(val_b, b"close") {
                    conn_close = true;
                }
                if has_conn_token_bytes(val_b, b"keep-alive") {
                    conn_keep_alive = true;
                }
            }

            let raw_idx = raw_pairs.len();
            raw_pairs.push((key_span, val_span));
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

        if !is_response && has_te && (seen_cl.is_some() || !chunked || chunked_count > 1) {
            return Err("Invalid or conflicting Transfer-Encoding header");
        }
        let content_length = if !has_te {
            if let Some(cl_b) = seen_cl {
                Some(parse_strict_content_length_bytes(cl_b).ok_or("Invalid Content-Length")?)
            } else {
                None
            }
        } else {
            None
        };
        let keep_alive = if is_http_11 {
            !conn_close
        } else {
            conn_keep_alive
        };

        if sep <= head_stack.len() {
            head_stack[..sep].copy_from_slice(head_bytes);
        } else {
            head_heap.extend_from_slice(head_bytes);
        }

        Ok(Some(ParsedHead {
            head_end: offset + sep + 4,
            head_len: sep,
            http_version,
            method,
            url,
            status_code,
            status_message,
            raw_pairs,
            merged_headers,
            chunked,
            content_length,
            keep_alive,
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

    let head_shape = if let Some(cached) = rt.node.as_ref().and_then(|n| n.http_head_shape) {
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
        if let Some(node) = rt.node.as_mut() {
            node.http_head_shape = Some(s);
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

    let decoded: Result<(bool, usize, Vec<u8>), &'static str> = (|| {
        let data = js_buf_slice(rt, bref, base + offset, base_end);
        let mut pos = 0usize;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut total_bytes = 0usize;
        let mut done = false;

        while let Some(rel_crlf) = find_crlf(&data[pos..]) {
            if rel_crlf > MAX_HTTP_HEADER_BYTES {
                return Err("Chunk header too large");
            }
            let crlf = pos + rel_crlf;
            let raw_size = &data[pos..crlf];
            if raw_size.iter().any(|&b| b == b'\r' || b == b'\n') {
                return Err("Invalid chunked encoding size");
            }
            let before_ext = raw_size
                .iter()
                .position(|&b| b == b';')
                .map_or(raw_size, |semi| &raw_size[..semi]);
            let hex_b = trim_ows(before_ext);
            if hex_b.is_empty() {
                return Err("Invalid chunked encoding size");
            }
            let mut size_u64: u64 = 0;
            for &c in hex_b {
                let d = match c {
                    b'0'..=b'9' => u64::from(c - b'0'),
                    b'a'..=b'f' => u64::from(c - b'a' + 10),
                    b'A'..=b'F' => u64::from(c - b'A' + 10),
                    _ => return Err("Invalid chunked encoding size"),
                };
                size_u64 = size_u64
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(d))
                    .ok_or("Invalid chunked encoding size")?;
                if size_u64 > MAX_SAFE_INT_U64 {
                    return Err("Invalid chunked encoding size");
                }
            }
            if size_u64 == 0 {
                let after_zero = crlf + 2;
                if after_zero + 2 > data.len() {
                    break;
                }
                if data[after_zero] == b'\r' && data[after_zero + 1] == b'\n' {
                    pos = after_zero + 2;
                    done = true;
                    break;
                }
                let scan_lim = (data.len() - after_zero).min(MAX_HTTP_HEADER_BYTES + 4);
                let Some(end_rel) = find_crlf_crlf(&data[after_zero..after_zero + scan_lim]) else {
                    if data.len() - after_zero > MAX_HTTP_HEADER_BYTES {
                        return Err("Chunk trailers too large");
                    }
                    break;
                };
                if end_rel > MAX_HTTP_HEADER_BYTES {
                    return Err("Chunk trailers too large");
                }
                pos = after_zero + end_rel + 4;
                done = true;
                break;
            }
            let Ok(size) = usize::try_from(size_u64) else {
                return Err("Invalid chunked encoding size");
            };
            let data_start = crlf + 2;
            let Some(after_chunk) = data_start.checked_add(size).and_then(|v| v.checked_add(2))
            else {
                return Err("Invalid chunked encoding size");
            };
            if after_chunk > data.len() {
                break;
            }
            if data[data_start + size] != b'\r' || data[data_start + size + 1] != b'\n' {
                return Err("Missing CRLF after chunk payload");
            }
            ranges.push((data_start, size));
            total_bytes = total_bytes.saturating_add(size);
            pos = after_chunk;
        }
        if !done && find_crlf(&data[pos..]).is_none() && data.len() - pos > MAX_HTTP_HEADER_BYTES {
            return Err("Chunk header too large");
        }

        let mut out = Vec::with_capacity(total_bytes);
        for (start, len) in ranges {
            out.extend_from_slice(&data[start..start + len]);
        }
        Ok((done, pos, out))
    })();

    let (done, consumed, out) = match decoded {
        Ok(v) => v,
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
            if rt.shadow.push(k_val).is_none() || rt.shadow.push(v_val).is_none() {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Shadow stack overflow");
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
                        if rt.shadow.push(item).is_none() {
                            rt.throw_range_error("Shadow stack overflow");
                            return Err(JsThrow);
                        }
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
