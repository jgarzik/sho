//! Buffer encoding/decoding (UTF-8, hex, base64, base64url, latin1, UTF-16LE) and CSPRNG bindings.

use crate::gc::ObjectKind;
use crate::host::{MAX_RANDOM_BYTES, host_random_bytes};
use crate::runtime::Runtime;
use crate::typed_array::typed_array_live_len;
use crate::value::{JsResult, JsThrow, JsValue};

use super::{
    alloc_buffer, alloc_uint8_array, arg_f64, arg_str, arg_u32, borrow_js_bytes, extract_bytes,
    js_buf_slice, throw_msg_error, throw_sys_error, write_into_js_bytes,
};

// ---------------------------------------------------------------------------
// Fast Encoding / Decoding (UTF-8, hex, base64, base64url, latin1, ascii, utf16le)
// ---------------------------------------------------------------------------

fn normalize_encoding(raw: &str) -> &'static str {
    match raw.to_ascii_lowercase().as_str() {
        "" | "utf8" | "utf-8" => "utf8",
        "hex" => "hex",
        "base64" => "base64",
        "base64url" => "base64url",
        "latin1" | "binary" => "latin1",
        "ascii" => "ascii",
        "utf16le" | "utf-16le" | "ucs2" | "ucs-2" => "utf16le",
        _ => "unknown",
    }
}

fn encode_base64(data: &[u8], url_safe: bool) -> String {
    const STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let tbl = if url_safe { URL } else { STD };
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= data.len() {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8) | u32::from(data[i + 2]);
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        out.push(tbl[((n >> 6) & 63) as usize] as char);
        out.push(tbl[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = u32::from(data[i]) << 16;
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        if !url_safe {
            out.push('=');
            out.push('=');
        }
    } else if rem == 2 {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8);
        out.push(tbl[((n >> 18) & 63) as usize] as char);
        out.push(tbl[((n >> 12) & 63) as usize] as char);
        out.push(tbl[((n >> 6) & 63) as usize] as char);
        if !url_safe {
            out.push('=');
        }
    }
    out
}

fn decode_base64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64(input: &str) -> Vec<u8> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b == b'=' {
            break;
        }
        if let Some(v) = decode_base64_val(b) {
            vals.push(v);
        }
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = (u32::from(vals[i]) << 18)
            | (u32::from(vals[i + 1]) << 12)
            | (u32::from(vals[i + 2]) << 6)
            | u32::from(vals[i + 3]);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = (u32::from(vals[i]) << 18) | (u32::from(vals[i + 1]) << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let n = (u32::from(vals[i]) << 18)
            | (u32::from(vals[i + 1]) << 12)
            | (u32::from(vals[i + 2]) << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    }
    out
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn encode_string_bytes(s: &str, enc: &str) -> Result<Vec<u8>, &'static str> {
    match normalize_encoding(enc) {
        "utf8" => Ok(s.as_bytes().to_vec()),
        "latin1" | "ascii" => Ok(s.encode_utf16().map(|u| (u & 0xff) as u8).collect()),
        "utf16le" => {
            let mut out = Vec::with_capacity(s.len() * 2);
            for u in s.encode_utf16() {
                out.extend_from_slice(&u.to_le_bytes());
            }
            Ok(out)
        }
        "hex" => {
            let bs = s.as_bytes();
            let mut out = Vec::with_capacity(bs.len() / 2);
            let mut i = 0;
            while i + 1 < bs.len() {
                let (Some(hi), Some(lo)) = (decode_hex_nibble(bs[i]), decode_hex_nibble(bs[i + 1]))
                else {
                    break;
                };
                out.push((hi << 4) | lo);
                i += 2;
            }
            Ok(out)
        }
        "base64" | "base64url" => Ok(decode_base64(s)),
        _ => Err("Unknown encoding"),
    }
}

fn decode_bytes_to_string(data: &[u8], enc: &str) -> Result<String, &'static str> {
    match normalize_encoding(enc) {
        "utf8" => Ok(String::from_utf8_lossy(data).into_owned()),
        "latin1" => Ok(data.iter().map(|&b| b as char).collect()),
        "ascii" => Ok(data.iter().map(|&b| (b & 0x7f) as char).collect()),
        "hex" => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut out = String::with_capacity(data.len() * 2);
            for &b in data {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            Ok(out)
        }
        "base64" => Ok(encode_base64(data, false)),
        "base64url" => Ok(encode_base64(data, true)),
        "utf16le" => {
            let units: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(String::from_utf16_lossy(&units))
        }
        _ => Err("Unknown encoding"),
    }
}

// ---------------------------------------------------------------------------
// Buffer / Encoding / Random Bindings
// ---------------------------------------------------------------------------

pub(super) fn b_encode_string(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let s = arg_str(rt, args, 0)?;
    let enc = if args.get(1).is_none_or(|v| v.is_undefined()) {
        "utf8".to_owned()
    } else {
        arg_str(rt, args, 1)?
    };
    let bytes = encode_string_bytes(&s, &enc).map_err(|e| throw_msg_error(rt, e))?;
    alloc_uint8_array(rt, bytes)
}

pub(super) fn b_byte_length(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let enc_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let is_utf8 = enc_val.is_undefined()
        || enc_val.is_null()
        || enc_val.as_string_ref().is_some_and(|sr| {
            rt.heap.get_string(sr).as_ascii_str().is_some_and(|e| {
                e.is_empty() || e.eq_ignore_ascii_case("utf8") || e.eq_ignore_ascii_case("utf-8")
            })
        });
    if let Some(sref) = val.as_string_ref() {
        let js_str = rt.heap.get_string(sref);
        if is_utf8 {
            if let Some(ascii) = js_str.as_ascii_str() {
                return Ok(JsValue::from_i32(ascii.len() as i32));
            }
            let s = rt.to_string_rust(val)?;
            return Ok(JsValue::from_number(s.len() as f64));
        }
        let enc = arg_str(rt, args, 1)?;
        let s = rt.to_string_rust(val)?;
        let bytes = encode_string_bytes(&s, &enc).map_err(|e| throw_msg_error(rt, e))?;
        return Ok(JsValue::from_number(bytes.len() as f64));
    }
    let s = rt.to_string_rust(val)?;
    if is_utf8 {
        return Ok(JsValue::from_number(s.len() as f64));
    }
    let enc = arg_str(rt, args, 1)?;
    let bytes = encode_string_bytes(&s, &enc).map_err(|e| throw_msg_error(rt, e))?;
    Ok(JsValue::from_number(bytes.len() as f64))
}

pub(super) fn b_decode_bytes(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let enc = if args.get(3).is_none_or(|v| v.is_undefined()) {
        "utf8".to_owned()
    } else {
        arg_str(rt, args, 3)?
    };
    let start_arg = (arg_f64(rt, args, 1, 0.0)? as isize).max(0) as usize;
    let end_arg = if args.get(2).is_none_or(|v| v.is_undefined()) {
        None
    } else {
        Some((arg_f64(rt, args, 2, 0.0)? as isize).max(0) as usize)
    };
    if let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target) {
        let len = base_end - base;
        let lo = start_arg.min(len);
        let hi = end_arg.unwrap_or(len).min(len).max(lo);
        let slice = js_buf_slice(rt, buf_ref, base + lo, base + hi);
        let s = decode_bytes_to_string(slice, &enc).map_err(|e| throw_msg_error(rt, e))?;
        return Ok(rt.alloc_string(s));
    }
    let bytes = extract_bytes(rt, target)?;
    let lo = start_arg.min(bytes.len());
    let hi = end_arg.unwrap_or(bytes.len()).min(bytes.len()).max(lo);
    let s = decode_bytes_to_string(&bytes[lo..hi], &enc).map_err(|e| throw_msg_error(rt, e))?;
    Ok(rt.alloc_string(s))
}

#[inline]
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > haystack.len() {
        return None;
    }
    let first = needle[0];
    if nlen == 1 {
        return haystack.iter().position(|&b| b == first);
    }
    let last_idx = nlen - 1;
    let last = needle[last_idx];
    let limit = haystack.len() - nlen;
    let mut i = 0usize;
    while i <= limit {
        // Fast scan for first byte, then check last byte before inner slice compare.
        let rel = haystack[i..=limit].iter().position(|&b| b == first)?;
        i += rel;
        if haystack[i + last_idx] == last && haystack[i..i + nlen] == *needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Upper bound for a single `Buffer.alloc` / `Buffer.concat` allocation (256 MiB)
/// so hostile or malformed sizes throw `RangeError` instead of OOM-aborting WASM.
const MAX_BUFFER_LEN: usize = 256 * 1024 * 1024;

pub(super) fn b_buf_index_of(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let raw_off = arg_f64(rt, args, 2, 0.0)? as isize;
    if val.is_number() {
        let needle = [(rt.to_number(val)? as i64 & 0xff) as u8];
        let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target) else {
            return Ok(JsValue::from_i32(-1));
        };
        let len = base_end - base;
        let start = if raw_off < 0 {
            (len as isize + raw_off).max(0) as usize
        } else {
            raw_off as usize
        };
        if start >= len {
            return Ok(JsValue::from_i32(-1));
        }
        let hay = js_buf_slice(rt, buf_ref, base + start, base_end);
        let pos = find_bytes(hay, &needle).map_or(-1i32, |p| (start + p) as i32);
        return Ok(JsValue::from_i32(pos));
    }
    if let Some(sref) = val.as_string_ref() {
        let enc_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
        let enc_is_default = enc_val.is_undefined()
            || enc_val.is_null()
            || enc_val.as_string_ref().is_some_and(|sr| {
                rt.heap.get_string(sr).as_ascii_str().is_some_and(|e| {
                    e.is_empty()
                        || e.eq_ignore_ascii_case("utf8")
                        || e.eq_ignore_ascii_case("utf-8")
                })
            });
        if enc_is_default && let Some(ascii) = rt.heap.get_string(sref).as_ascii_str() {
            let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target) else {
                return Ok(JsValue::from_i32(-1));
            };
            let len = base_end - base;
            let start = if raw_off < 0 {
                (len as isize + raw_off).max(0) as usize
            } else {
                raw_off as usize
            };
            let needle = ascii.as_bytes();
            if needle.is_empty() {
                return Ok(JsValue::from_i32(start.min(len) as i32));
            }
            if start > len || needle.len() > len - start {
                return Ok(JsValue::from_i32(-1));
            }
            let hay = js_buf_slice(rt, buf_ref, base + start, base_end);
            let pos = find_bytes(hay, needle).map_or(-1i32, |p| (start + p) as i32);
            return Ok(JsValue::from_i32(pos));
        }
        // Coerce `encoding` and `val` BEFORE borrowing `target` so user
        // `toString()` hooks cannot detach/resize `target`'s ArrayBuffer.
        let enc = if enc_is_default {
            "utf8".to_owned()
        } else {
            arg_str(rt, args, 3)?
        };
        let s = rt.to_string_rust(val)?;
        let needle = encode_string_bytes(&s, &enc).map_err(|e| throw_msg_error(rt, e))?;
        let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target) else {
            return Ok(JsValue::from_i32(-1));
        };
        let len = base_end - base;
        let start = if raw_off < 0 {
            (len as isize + raw_off).max(0) as usize
        } else {
            raw_off as usize
        };
        if needle.is_empty() {
            return Ok(JsValue::from_i32(start.min(len) as i32));
        }
        if start > len || needle.len() > len - start {
            return Ok(JsValue::from_i32(-1));
        }
        let hay = js_buf_slice(rt, buf_ref, base + start, base_end);
        let pos = find_bytes(hay, &needle).map_or(-1i32, |p| (start + p) as i32);
        return Ok(JsValue::from_i32(pos));
    }
    if let Some((buf_ref, base, base_end)) = borrow_js_bytes(rt, target)
        && let Some((n_ref, n_base, n_end)) = borrow_js_bytes(rt, val)
    {
        let len = base_end - base;
        let start = if raw_off < 0 {
            (len as isize + raw_off).max(0) as usize
        } else {
            raw_off as usize
        };
        let nlen = n_end - n_base;
        if nlen == 0 {
            return Ok(JsValue::from_i32(start.min(len) as i32));
        }
        if start > len || nlen > len - start {
            return Ok(JsValue::from_i32(-1));
        }
        let hay = js_buf_slice(rt, buf_ref, base + start, base_end);
        let needle = js_buf_slice(rt, n_ref, n_base, n_end);
        let pos = find_bytes(hay, needle).map_or(-1i32, |p| (start + p) as i32);
        return Ok(JsValue::from_i32(pos));
    }
    Ok(JsValue::from_i32(-1))
}

pub(super) fn b_buf_alloc(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let size = arg_f64(rt, args, 0, 0.0)?;
    if !size.is_finite() || size < 0.0 || size > MAX_BUFFER_LEN as f64 {
        rt.throw_range_error("The value of \"size\" is out of range");
        return Err(JsThrow);
    }
    let n = size as usize;
    alloc_buffer(rt, vec![0u8; n])
}

pub(super) fn b_buf_concat(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let list_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(arr_ref) = list_val.as_object_ref() else {
        rt.throw_type_error("The \"list\" argument must be an instance of Array");
        return Err(JsThrow);
    };
    if !matches!(&rt.heap.get_object(arr_ref).kind, ObjectKind::Array(_)) {
        rt.throw_type_error("The \"list\" argument must be an instance of Array");
        return Err(JsThrow);
    }
    // Coerce optional `totalLength` BEFORE borrowing buffer slices so a hostile
    // `valueOf()` on `totalLength` cannot detach/shrink buffers in `list`.
    let explicit_total = if args.get(1).is_none_or(|v| v.is_undefined()) {
        None
    } else {
        let v = arg_f64(rt, args, 1, 0.0)?;
        if !v.is_finite() || v < 0.0 || v > MAX_BUFFER_LEN as f64 {
            rt.throw_range_error("The value of \"totalLength\" is out of range");
            return Err(JsThrow);
        }
        Some(v as usize)
    };
    let elems: Vec<JsValue> = match &rt.heap.get_object(arr_ref).kind {
        ObjectKind::Array(v) => v.to_vec(),
        _ => {
            rt.throw_type_error("The \"list\" argument must be an instance of Array");
            return Err(JsThrow);
        }
    };
    let mut slices = Vec::with_capacity(elems.len());
    let mut sum = 0usize;
    for item in elems {
        if let Some((bref, lo, hi)) = borrow_js_bytes(rt, item) {
            sum = sum.saturating_add(hi - lo);
            slices.push((bref, lo, hi));
        } else {
            rt.throw_type_error(
                "The \"list\" argument must contain Buffer or Uint8Array instances",
            );
            return Err(JsThrow);
        }
    }
    let total = explicit_total.unwrap_or(sum);
    if total > MAX_BUFFER_LEN {
        rt.throw_range_error("Buffer length exceeds maximum allowed size");
        return Err(JsThrow);
    }
    let mut out = vec![0u8; total];
    let mut pos = 0usize;
    for (bref, lo, hi) in slices {
        if pos >= total {
            break;
        }
        let avail = hi - lo;
        let take = avail.min(total - pos);
        let src = js_buf_slice(rt, bref, lo, lo + take);
        out[pos..pos + take].copy_from_slice(src);
        pos += take;
    }
    alloc_buffer(rt, out)
}

pub(super) fn b_random_bytes(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let len = arg_f64(rt, args, 0, 0.0)?;
    if !len.is_finite() || len < 0.0 || len > 16.0 * 1024.0 * 1024.0 {
        rt.throw_range_error("Invalid randomBytes length");
        return Err(JsThrow);
    }
    let total = len as usize;
    let mut out = vec![0u8; total];
    let mut off = 0usize;
    while off < total {
        let chunk = (total - off).min(MAX_RANDOM_BYTES);
        if let Err(code) = host_random_bytes(&mut out[off..off + chunk]) {
            return Err(throw_sys_error(rt, code, "randomBytes", None));
        }
        off += chunk;
    }
    alloc_uint8_array(rt, out)
}

pub(super) fn target_js_byte_len(rt: &Runtime, target: JsValue) -> Option<usize> {
    let r = target.as_object_ref()?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::TypedArray(ta) => {
            let ta = **ta;
            Some(typed_array_live_len(&rt.heap, ta).unwrap_or(0) * ta.kind.elem_size())
        }
        ObjectKind::ArrayBuffer(ab) if !ab.detached => Some(ab.data.len()),
        ObjectKind::SharedArrayBuffer(sab) => Some(sab.data.len()),
        _ => None,
    }
}

pub(super) fn b_random_fill(
    rt: &mut Runtime,
    _this: JsValue,
    args: &[JsValue],
    _: bool,
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(cap) = target_js_byte_len(rt, target) else {
        rt.throw_type_error("Expected Uint8Array, Buffer, or ArrayBuffer");
        return Err(JsThrow);
    };
    let offset = arg_u32(rt, args, 1, 0)? as usize;
    let req_len = arg_u32(rt, args, 2, 0)? as usize;
    if offset > cap || req_len > cap - offset || req_len > 16 * 1024 * 1024 {
        rt.throw_range_error("Invalid randomFill offset or length");
        return Err(JsThrow);
    }
    let mut tmp = vec![0u8; req_len];
    let mut off = 0usize;
    while off < req_len {
        let chunk = (req_len - off).min(MAX_RANDOM_BYTES);
        if let Err(code) = host_random_bytes(&mut tmp[off..off + chunk]) {
            return Err(throw_sys_error(rt, code, "randomFill", None));
        }
        off += chunk;
    }
    let _ = write_into_js_bytes(rt, target, offset, &tmp)?;
    Ok(target)
}
