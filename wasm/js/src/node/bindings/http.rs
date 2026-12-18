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

/// Validates an HTTP header name and value (or array of values) without regexes.
pub(super) fn b_http_validate_header(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let name_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let name = if let Some(sref) = name_val.as_string_ref()
        && let Some(ascii) = rt.heap.get_string(sref).as_ascii_str()
    {
        if ascii.is_empty() || !ascii.bytes().all(is_tchar) {
            let msg = format!("Invalid HTTP header name: {ascii}");
            rt.throw_type_error(&msg);
            return Err(JsThrow);
        }
        ascii.to_owned()
    } else {
        let s = rt.to_string_rust(name_val)?;
        if s.is_empty() || !s.bytes().all(is_tchar) {
            rt.throw_type_error(&format!("Invalid HTTP header name: {s}"));
            return Err(JsThrow);
        }
        s
    };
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

    // Phase 1: zero-copy parse directly on borrowed guest linear memory bytes.
    enum HeaderValue {
        Single(String),
        SetCookie(Vec<String>),
    }

    struct ParsedHead {
        head_end: usize,
        http_version: String,
        method: Option<String>,
        url: Option<String>,
        status_code: i32,
        status_message: Option<String>,
        raw_pairs: Vec<(String, String)>,
        merged_headers: Vec<(String, HeaderValue)>,
        chunked: bool,
        content_length: Option<u64>,
        keep_alive: bool,
    }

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
        let first_end = find_crlf(head_bytes).unwrap_or(head_bytes.len());
        let first_line = &head_bytes[..first_end];
        if first_line.iter().any(|&b| b == b'\r' || b == b'\n') {
            return Err("Malformed HTTP start line");
        }

        let (http_version, method, url, status_code, status_message, is_http_11) = if is_response {
            // `HTTP/X.Y SP DDD [SP REASON]`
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
                if m.is_empty() {
                    None
                } else {
                    Some(bytes_to_latin1_string(m))
                }
            } else {
                return Err("Malformed HTTP response line");
            };
            (
                bytes_to_latin1_string(ver),
                None,
                None,
                code,
                msg,
                ver == b"1.1",
            )
        } else {
            // `METHOD SP TARGET SP HTTP/X.Y`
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
                bytes_to_latin1_string(ver),
                Some(bytes_to_latin1_string(meth)),
                Some(bytes_to_latin1_string(target)),
                0,
                None,
                ver == b"1.1",
            )
        };

        let mut raw_pairs: Vec<(String, String)> = Vec::with_capacity(8);
        let mut merged_headers: Vec<(String, HeaderValue)> = Vec::with_capacity(8);
        let mut has_te = false;
        let mut chunked = false;
        let mut seen_cl: Option<&[u8]> = None;
        let mut conn_close = false;
        let mut conn_keep_alive = false;

        let mut pos = if first_end + 2 <= head_bytes.len() {
            first_end + 2
        } else {
            head_bytes.len()
        };
        while pos < head_bytes.len() {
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
            let mut lk_stack = [0u8; 64];
            let lk_owned: Vec<u8>;
            let lk_b: &[u8] = if key_b.len() <= lk_stack.len() {
                for (dst, &src) in lk_stack[..key_b.len()].iter_mut().zip(key_b) {
                    *dst = src.to_ascii_lowercase();
                }
                &lk_stack[..key_b.len()]
            } else {
                lk_owned = key_b.iter().map(u8::to_ascii_lowercase).collect();
                &lk_owned
            };

            if lk_b == b"content-length" {
                if let Some(prev) = seen_cl {
                    if prev != val_b {
                        return Err("Conflicting duplicate Content-Length headers");
                    }
                    raw_pairs.push((bytes_to_latin1_string(key_b), bytes_to_latin1_string(val_b)));
                    continue;
                }
                seen_cl = Some(val_b);
            } else if lk_b == b"transfer-encoding" {
                has_te = true;
                let mut last_tok: Option<&[u8]> = None;
                for part in val_b.split(|&b| b == b',') {
                    let t = trim_ows(part);
                    if !t.is_empty() {
                        last_tok = Some(t);
                    }
                }
                chunked = last_tok.is_some_and(|t| t.eq_ignore_ascii_case(b"chunked"));
            } else if lk_b == b"connection" {
                if has_conn_token_bytes(val_b, b"close") {
                    conn_close = true;
                }
                if has_conn_token_bytes(val_b, b"keep-alive") {
                    conn_keep_alive = true;
                }
            }

            let key_s = bytes_to_latin1_string(key_b);
            let val_s = bytes_to_latin1_string(val_b);
            let lk_s = bytes_to_latin1_string(lk_b);
            raw_pairs.push((key_s, val_s.clone()));
            if lk_s == "set-cookie" {
                if let Some((_, HeaderValue::SetCookie(list))) =
                    merged_headers.iter_mut().find(|(k, _)| k == "set-cookie")
                {
                    list.push(val_s);
                } else {
                    merged_headers.push((lk_s, HeaderValue::SetCookie(vec![val_s])));
                }
            } else if let Some((_, HeaderValue::Single(prev))) =
                merged_headers.iter_mut().find(|(k, _)| *k == lk_s)
            {
                prev.push_str(", ");
                prev.push_str(&val_s);
            } else {
                merged_headers.push((lk_s, HeaderValue::Single(val_s)));
            }
        }

        if !is_response && has_te && (seen_cl.is_some() || !chunked) {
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

        Ok(Some(ParsedHead {
            head_end: offset + sep + 4,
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

    // Phase 2: materialize compact JS result objects, sharing a single allocated
    // JS string ref between `rawHeaders` and `headers[lk]` for non-duplicated headers.
    let mut rt = rt.shadow_scope();
    let res_ref = rt.alloc_ordinary_ref();
    let res_val = JsValue::from_object(res_ref);
    rt.root(res_val)?;

    let headers_ref = rt.alloc_object_with_proto(None);
    let headers_val = JsValue::from_object(headers_ref);
    rt.root(headers_val)?;

    // Root the `rawHeaders` Array once and push elements directly into it so
    // GC traces every string via the array (O(1) shadow-stack slots even with
    // thousands of headers).
    let raw_headers_val = rt.alloc_array(Vec::with_capacity(parsed.raw_pairs.len() * 2));
    rt.root(raw_headers_val)?;
    let raw_headers_ref = raw_headers_val.as_object_ref().expect("array");
    let mut raw_val_refs = Vec::with_capacity(parsed.raw_pairs.len());
    for (k, v) in parsed.raw_pairs {
        let ks = rt.alloc_string(k);
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(raw_headers_ref).kind {
            arr.push(ks);
        }
        let vs = rt.alloc_string(v);
        if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(raw_headers_ref).kind {
            arr.push(vs);
        }
        raw_val_refs.push(vs);
    }

    for (idx, (lk, val)) in parsed.merged_headers.into_iter().enumerate() {
        let sym = rt.interner.intern(&lk);
        match val {
            HeaderValue::Single(s) => {
                let vs = if let Some(&rv) = raw_val_refs.get(idx)
                    && let Some(sr) = rv.as_string_ref()
                    && rt.heap.get_string(sr).as_ascii_str() == Some(s.as_str())
                {
                    rv
                } else {
                    rt.alloc_string(s)
                };
                rt.define_own_data_property(
                    headers_ref,
                    sym,
                    vs,
                    crate::gc::PropertyAttrs::DATA_DEFAULT,
                );
            }
            HeaderValue::SetCookie(list) => {
                let arr_val = rt.alloc_array(Vec::with_capacity(list.len()));
                let arr_ref = arr_val.as_object_ref().expect("array");
                rt.define_own_data_property(
                    headers_ref,
                    sym,
                    arr_val,
                    crate::gc::PropertyAttrs::DATA_DEFAULT,
                );
                for item in list {
                    let vs = rt.alloc_string(item);
                    if let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(arr_ref).kind {
                        arr.push(vs);
                    }
                }
            }
        }
    }

    let ver_v = rt.alloc_string(parsed.http_version);
    rt.root(ver_v)?;
    let meth_v = match parsed.method {
        Some(m) => {
            let v = rt.alloc_string(m);
            rt.root(v)?;
            v
        }
        None => JsValue::UNDEFINED,
    };
    let url_v = match parsed.url {
        Some(u) => {
            let v = rt.alloc_string(u);
            rt.root(v)?;
            v
        }
        None => JsValue::UNDEFINED,
    };
    let sm_v = match parsed.status_message {
        Some(s) => {
            let v = rt.alloc_string(s);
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

fn push_http_latin1_val(rt: &mut Runtime, out: &mut Vec<u8>, val: JsValue) -> JsResult<()> {
    if let Some(sref) = val.as_string_ref()
        && let Some(ascii) = rt.heap.get_string(sref).as_ascii_str()
    {
        out.extend_from_slice(ascii.as_bytes());
        return Ok(());
    }
    let s = rt.to_string_rust(val)?;
    push_http_latin1_str(rt, out, &s)
}

/// Serializes an HTTP/1.1 request or response header block (plus optional
/// inline body Buffer/string) into a single `Buffer` in one Rust call.
///
/// Signature: `httpFormatHead(isRequest, fieldA, fieldB, headerPairs, bodyBuf)`
/// - Request:  `{fieldA} {fieldB} HTTP/1.1\r\n`
/// - Response: `HTTP/1.1 {fieldA} {fieldB}\r\n`
/// - `headerPairs`: flat JS Array `[name0, val0, name1, val1, ...]`
///   (where each `val` may be a scalar or an Array of values).
pub(super) fn b_http_format_head(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let is_request = arg_bool(rt, args, 0);
    let field_a = arg_str(rt, args, 1)?;
    let field_b = arg_str(rt, args, 2)?;
    let headers_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let body_val = args.get(4).copied().unwrap_or(JsValue::UNDEFINED);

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
    } else if field_a.is_empty()
        || !field_a.bytes().all(|b| b.is_ascii_digit())
        || field_b.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
    {
        rt.throw_type_error("Invalid HTTP status code or message");
        return Err(JsThrow);
    }

    let mut out = Vec::with_capacity(256);
    if is_request {
        push_http_latin1_str(rt, &mut out, &field_a)?;
        out.push(b' ');
        push_http_latin1_str(rt, &mut out, &field_b)?;
        out.extend_from_slice(b" HTTP/1.1\r\n");
    } else {
        out.extend_from_slice(b"HTTP/1.1 ");
        push_http_latin1_str(rt, &mut out, &field_a)?;
        out.push(b' ');
        push_http_latin1_str(rt, &mut out, &field_b)?;
        out.extend_from_slice(b"\r\n");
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
                            push_http_latin1_val(rt, &mut out, k_val)?;
                            out.extend_from_slice(b": ");
                            push_http_latin1_val(rt, &mut out, item)?;
                            out.extend_from_slice(b"\r\n");
                            Ok(())
                        })();
                        rt.shadow.pop_to(item_sp);
                        r?;
                    }
                } else {
                    push_http_latin1_val(rt, &mut out, k_val)?;
                    out.extend_from_slice(b": ");
                    push_http_latin1_val(rt, &mut out, v_val)?;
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
