//! Zero-dependency `#![no_std]` + `alloc` RFC 9110 / RFC 9112 HTTP/1.1 codec.
//!
//! Single source of truth for HTTP header validation, zero-copy request and
//! response head parsing with smuggling defenses, incremental chunked-transfer
//! decoding, and wire serialization across `shomado-wasi`, `shomado-js`, and
//! future `shomado-fetch`.

#![no_std]

extern crate alloc;

pub mod chunked;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub use chunked::{
    ChunkError, ChunkFrameScanner, ChunkedSlice, decode_chunked_complete,
    decode_chunked_incremental, parse_chunk_size_line, write_chunked_body_and_trailers,
};

/// Default maximum HTTP header block size (64 KiB).
pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
/// Maximum JavaScript safe integer (`2^53 - 1`), default upper bound for Node `Content-Length`.
pub const MAX_SAFE_INT_U64: u64 = 9_007_199_254_740_991;

/// Half-open byte range `[start, end)` inside the parsed header slice.
pub type ByteSpan = (u32, u32);

/// RFC 9110 `tchar`: token characters allowed in HTTP field names and methods.
#[inline]
pub const fn is_tchar(b: u8) -> bool {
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

/// Validates an RFC 9110 HTTP header field name (non-empty `tchar` token, max 256 bytes).
#[inline]
pub fn is_valid_header_name(name: &[u8]) -> bool {
    !name.is_empty() && name.len() <= 256 && name.iter().copied().all(is_tchar)
}

/// Validates an HTTP header field value (no CR, LF, or NUL; max 16 KiB).
#[inline]
pub fn is_valid_header_value(val: &[u8]) -> bool {
    val.len() <= 16_384 && !val.iter().any(|&b| matches!(b, b'\r' | b'\n' | 0))
}

/// Returns `true` if `bytes` contains bare CR, LF, or NUL.
#[inline]
pub fn has_ctl_line_break(bytes: &[u8]) -> bool {
    bytes.iter().any(|&b| matches!(b, b'\r' | b'\n' | 0))
}

/// Finds the first `\r\n` sequence in `hay`.
#[inline]
pub fn find_crlf(hay: &[u8]) -> Option<usize> {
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

/// Finds the first `\r\n\r\n` header-block terminator in `hay`.
#[inline]
pub fn find_crlf_crlf(hay: &[u8]) -> Option<usize> {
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

/// Trims optional HTTP whitespace (`SP` / `HTAB`) from both ends of `s`.
#[inline]
pub fn trim_ows(mut s: &[u8]) -> &[u8] {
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

/// Returns `true` when comma-separated header value `hdr` contains ASCII token `token_lower`.
#[inline]
pub fn has_conn_token(hdr: &[u8], token_lower: &[u8]) -> bool {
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

/// Parses an HTTP version token `HTTP/<major>.<minor>`, returning the `<major>.<minor>` slice.
pub fn parse_http_version(b: &[u8]) -> Option<&[u8]> {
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

/// Parses a strict non-negative ASCII decimal `Content-Length` capped at `max_val`.
pub fn parse_strict_content_length(b: &[u8], max_val: u64) -> Option<u64> {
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
        if acc > max_val {
            return None;
        }
    }
    Some(acc)
}

/// Standard HTTP reason phrase for wire serialization.
pub const fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        303 => "See Other",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "",
    }
}

/// Returns `true` when `name` is a hop-by-hop or serializer-managed header.
pub fn is_hop_by_hop_or_managed(name: &str, include_host: bool) -> bool {
    (include_host && name.eq_ignore_ascii_case("host"))
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-connection")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("upgrade")
}

/// Policy knobs for [`parse_head`].
#[derive(Clone, Copy, Debug)]
pub struct HeadParseOpts {
    pub is_response: bool,
    pub max_header_bytes: usize,
    pub max_headers: usize,
    pub max_content_length: u64,
    /// When `true`, enforce strict WASI HTTP/1.1 framing rules (exact `HTTP/1.0`
    /// or `HTTP/1.1`, reject TE+CL on both requests and responses, require single
    /// `chunked` TE, require exactly one `Host` header on HTTP/1.1 requests,
    /// reject NUL/oversized header values and non-VCHAR request targets).
    pub strict_wasi: bool,
}

/// Failure returned by [`parse_head`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadParseError {
    HeadersTooLarge,
    TooManyHeaders,
    MalformedStartLine,
    MalformedRequestLine,
    MalformedResponseLine,
    BareCrLf,
    MalformedHeaderLine,
    InvalidHeaderName,
    InvalidHeaderValue,
    ConflictingContentLength,
    InvalidContentLength,
    InvalidTransferEncoding,
    MissingHostHeader,
}

impl HeadParseError {
    /// Human-readable error message matching Node.js / WASI diagnostics.
    pub const fn message(self) -> &'static str {
        match self {
            Self::HeadersTooLarge => "HTTP headers too large",
            Self::TooManyHeaders => "Too many HTTP headers",
            Self::MalformedStartLine => "Malformed HTTP start line",
            Self::MalformedRequestLine => "Malformed HTTP request line",
            Self::MalformedResponseLine => "Malformed HTTP response line",
            Self::BareCrLf => "Invalid bare CR or LF in HTTP header",
            Self::MalformedHeaderLine => "Malformed HTTP header line",
            Self::InvalidHeaderName => "Invalid HTTP header name",
            Self::InvalidHeaderValue => "Invalid HTTP header value",
            Self::ConflictingContentLength => "Conflicting duplicate Content-Length headers",
            Self::InvalidContentLength => "Invalid Content-Length",
            Self::InvalidTransferEncoding => "Invalid or conflicting Transfer-Encoding header",
            Self::MissingHostHeader => "HTTP/1.1 request must include exactly one Host header",
        }
    }
}

/// Zero-copy parsed HTTP/1.x request or response header block.
///
/// All [`ByteSpan`] offsets are relative to `data[..head_len]`.
#[derive(Clone, Debug)]
pub struct ParsedHeadSpans {
    /// Byte offset immediately after `\r\n\r\n` (body start).
    pub body_offset: usize,
    /// Byte length of the header block excluding `\r\n\r\n`.
    pub head_len: usize,
    pub http_version: ByteSpan,
    pub method: Option<ByteSpan>,
    pub target: Option<ByteSpan>,
    pub status_code: u16,
    pub status_message: Option<ByteSpan>,
    pub headers: Vec<(ByteSpan, ByteSpan)>,
    pub chunked: bool,
    pub content_length: Option<u64>,
    pub keep_alive: bool,
}

/// Parses an HTTP/1.x request or response header block from `data`.
///
/// Returns `Ok(None)` when `\r\n\r\n` has not yet arrived (within `max_header_bytes`).
pub fn parse_head(
    data: &[u8],
    opts: HeadParseOpts,
) -> Result<Option<ParsedHeadSpans>, HeadParseError> {
    let scan_lim = data.len().min(opts.max_header_bytes + 4);
    let Some(sep) = find_crlf_crlf(&data[..scan_lim]) else {
        if data.len() > opts.max_header_bytes {
            return Err(HeadParseError::HeadersTooLarge);
        }
        return Ok(None);
    };
    if sep > opts.max_header_bytes {
        return Err(HeadParseError::HeadersTooLarge);
    }
    let head_bytes = &data[..sep];
    let base_ptr = head_bytes.as_ptr() as usize;
    let to_span = |slice: &[u8]| -> ByteSpan {
        let start = (slice.as_ptr() as usize - base_ptr) as u32;
        (start, start + slice.len() as u32)
    };

    let first_end = find_crlf(head_bytes).unwrap_or(head_bytes.len());
    let first_line = &head_bytes[..first_end];
    if first_line
        .iter()
        .any(|&b| b == b'\r' || b == b'\n' || (opts.strict_wasi && b == 0))
    {
        return Err(HeadParseError::MalformedStartLine);
    }

    let (http_version, method, target, status_code, status_message, is_http_11) =
        if opts.is_response {
            let sp1 = first_line
                .iter()
                .position(|&b| b == b' ' || (!opts.strict_wasi && b == b'\t'))
                .ok_or(HeadParseError::MalformedResponseLine)?;
            let ver = parse_http_version(&first_line[..sp1])
                .ok_or(HeadParseError::MalformedResponseLine)?;
            if opts.strict_wasi && ver != b"1.1" && ver != b"1.0" {
                return Err(HeadParseError::MalformedResponseLine);
            }
            let mut rest = &first_line[sp1 + 1..];
            if !opts.strict_wasi {
                while rest.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                    rest = &rest[1..];
                }
            }
            if rest.len() < 3 || !rest[..3].iter().all(u8::is_ascii_digit) {
                return Err(HeadParseError::MalformedResponseLine);
            }
            let code = u16::from(rest[0] - b'0') * 100
                + u16::from(rest[1] - b'0') * 10
                + u16::from(rest[2] - b'0');
            if opts.strict_wasi && !(100..=599).contains(&code) {
                return Err(HeadParseError::MalformedResponseLine);
            }
            let after_code = &rest[3..];
            let msg = if after_code.is_empty() {
                None
            } else if after_code[0] == b' ' || (!opts.strict_wasi && after_code[0] == b'\t') {
                let mut m = &after_code[1..];
                if !opts.strict_wasi {
                    while m.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                        m = &m[1..];
                    }
                }
                if m.is_empty() { None } else { Some(to_span(m)) }
            } else {
                return Err(HeadParseError::MalformedResponseLine);
            };
            (to_span(ver), None, None, code, msg, ver == b"1.1")
        } else {
            let sp1 = first_line
                .iter()
                .position(|&b| b == b' ' || (!opts.strict_wasi && b == b'\t'))
                .ok_or(HeadParseError::MalformedRequestLine)?;
            let meth = &first_line[..sp1];
            if meth.is_empty() || !meth.iter().copied().all(is_tchar) {
                return Err(HeadParseError::MalformedRequestLine);
            }
            let mut rest = &first_line[sp1 + 1..];
            if !opts.strict_wasi {
                while rest.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                    rest = &rest[1..];
                }
            }
            let sp2 = rest
                .iter()
                .position(|&b| b == b' ' || (!opts.strict_wasi && b == b'\t'))
                .ok_or(HeadParseError::MalformedRequestLine)?;
            let req_target = &rest[..sp2];
            if req_target.is_empty()
                || (opts.strict_wasi && !req_target.iter().all(|&b| b > 0x20 && b != 0x7f))
            {
                return Err(HeadParseError::MalformedRequestLine);
            }
            let mut ver_part = &rest[sp2 + 1..];
            if !opts.strict_wasi {
                while ver_part.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                    ver_part = &ver_part[1..];
                }
            }
            let ver = parse_http_version(ver_part).ok_or(HeadParseError::MalformedRequestLine)?;
            if opts.strict_wasi && ver != b"1.1" && ver != b"1.0" {
                return Err(HeadParseError::MalformedRequestLine);
            }
            (
                to_span(ver),
                Some(to_span(meth)),
                Some(to_span(req_target)),
                0,
                None,
                ver == b"1.1",
            )
        };

    let mut headers = Vec::with_capacity(8);
    let mut has_te = false;
    let mut te_count = 0usize;
    let mut chunked = false;
    let mut chunked_count = 0usize;
    let mut seen_cl: Option<&[u8]> = None;
    let mut host_count = 0usize;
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
        if opts.strict_wasi && line.is_empty() {
            continue;
        }
        if headers.len() >= opts.max_headers {
            return Err(HeadParseError::TooManyHeaders);
        }
        if line
            .iter()
            .any(|&b| b == b'\r' || b == b'\n' || (opts.strict_wasi && b == 0))
        {
            return Err(HeadParseError::BareCrLf);
        }
        let colon = line
            .iter()
            .position(|&b| b == b':')
            .ok_or(HeadParseError::MalformedHeaderLine)?;
        let key_b = &line[..colon];
        if key_b.is_empty()
            || (opts.strict_wasi && key_b.len() > 256)
            || !key_b.iter().copied().all(is_tchar)
        {
            return Err(HeadParseError::InvalidHeaderName);
        }
        let val_b = trim_ows(&line[colon + 1..]);
        if opts.strict_wasi && !is_valid_header_value(val_b) {
            return Err(HeadParseError::InvalidHeaderValue);
        }

        if key_b.eq_ignore_ascii_case(b"content-length") {
            if let Some(prev) = seen_cl {
                if opts.strict_wasi {
                    let prev_n = parse_strict_content_length(prev, opts.max_content_length)
                        .ok_or(HeadParseError::InvalidContentLength)?;
                    let cur_n = parse_strict_content_length(val_b, opts.max_content_length)
                        .ok_or(HeadParseError::InvalidContentLength)?;
                    if prev_n != cur_n {
                        return Err(HeadParseError::ConflictingContentLength);
                    }
                } else if prev != val_b {
                    return Err(HeadParseError::ConflictingContentLength);
                }
            } else {
                seen_cl = Some(val_b);
            }
        } else if key_b.eq_ignore_ascii_case(b"transfer-encoding") {
            has_te = true;
            te_count += 1;
            if opts.strict_wasi {
                if te_count > 1 || !val_b.eq_ignore_ascii_case(b"chunked") {
                    return Err(HeadParseError::InvalidTransferEncoding);
                }
                chunked = true;
                chunked_count = 1;
            } else {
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
            }
        } else if key_b.eq_ignore_ascii_case(b"connection") {
            if has_conn_token(val_b, b"close") {
                conn_close = true;
            }
            if has_conn_token(val_b, b"keep-alive") {
                conn_keep_alive = true;
            }
        } else if key_b.eq_ignore_ascii_case(b"host") {
            host_count += 1;
        }

        headers.push((to_span(key_b), to_span(val_b)));
    }

    if opts.strict_wasi {
        if has_te && seen_cl.is_some() {
            return Err(HeadParseError::InvalidTransferEncoding);
        }
        if !opts.is_response && is_http_11 && host_count != 1 {
            return Err(HeadParseError::MissingHostHeader);
        }
    } else if !opts.is_response && has_te && (seen_cl.is_some() || !chunked || chunked_count > 1) {
        return Err(HeadParseError::InvalidTransferEncoding);
    }

    let content_length = if !has_te {
        if let Some(cl_b) = seen_cl {
            Some(
                parse_strict_content_length(cl_b, opts.max_content_length)
                    .ok_or(HeadParseError::InvalidContentLength)?,
            )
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

    Ok(Some(ParsedHeadSpans {
        body_offset: sep + 4,
        head_len: sep,
        http_version,
        method,
        target,
        status_code,
        status_message,
        headers,
        chunked,
        content_length,
        keep_alive,
    }))
}

/// Serializes an HTTP/1.1 response with optional trailers (emitting chunked
/// transfer encoding when non-empty trailers are supplied, enforcing RFC 9110
/// 1xx/204/304 rules, and stripping hop-by-hop headers).
pub fn serialize_response_with_trailers(
    status: u16,
    headers: &[(String, Vec<u8>)],
    body: &[u8],
    trailers: Option<&[(String, Vec<u8>)]>,
) -> Vec<u8> {
    let reason = status_reason(status);
    let forbid_content_length = (100..200).contains(&status) || status == 204;
    let is_304 = status == 304;
    let forbid_body = forbid_content_length || is_304;
    let use_chunked = !forbid_body && trailers.is_some_and(|t| !t.is_empty());
    let mut out = Vec::with_capacity(256 + if forbid_body { 0 } else { body.len() });
    out.extend_from_slice(format!("HTTP/1.1 {status} {reason}\r\n").as_bytes());
    let mut guest_304_cl: Option<&[u8]> = None;
    for (k, v) in headers {
        if is_304
            && k.eq_ignore_ascii_case("content-length")
            && !v.is_empty()
            && v.iter().all(|b| b.is_ascii_digit())
        {
            guest_304_cl = Some(v.as_slice());
            continue;
        }
        if is_hop_by_hop_or_managed(k, false)
            || !is_valid_header_name(k.as_bytes())
            || !is_valid_header_value(v)
        {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    if is_304 {
        if let Some(cl) = guest_304_cl {
            out.extend_from_slice(b"Content-Length: ");
            out.extend_from_slice(cl);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"Connection: close\r\n\r\n");
    } else if use_chunked {
        out.extend_from_slice(b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        write_chunked_body_and_trailers(&mut out, body, trailers.unwrap());
    } else {
        if !forbid_content_length {
            out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        }
        out.extend_from_slice(b"Connection: close\r\n\r\n");
        if !forbid_body {
            out.extend_from_slice(body);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn smuggling_attacks_rejected_in_both_modes() {
        let te_cl = b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n";
        let dup_cl =
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n";
        let space_before_colon = b"GET / HTTP/1.1\r\nHost : a\r\n\r\n";
        let bare_lf = b"GET / HTTP/1.1\r\nHost: a\nX-Evil: 1\r\n\r\n";
        for strict_wasi in [false, true] {
            let opts = HeadParseOpts {
                is_response: false,
                max_header_bytes: MAX_HTTP_HEADER_BYTES,
                max_headers: 256,
                max_content_length: MAX_SAFE_INT_U64,
                strict_wasi,
            };
            assert_eq!(
                parse_head(te_cl, opts).unwrap_err(),
                HeadParseError::InvalidTransferEncoding
            );
            assert_eq!(
                parse_head(dup_cl, opts).unwrap_err(),
                HeadParseError::ConflictingContentLength
            );
            assert_eq!(
                parse_head(space_before_colon, opts).unwrap_err(),
                HeadParseError::InvalidHeaderName
            );
            assert_eq!(
                parse_head(bare_lf, opts).unwrap_err(),
                HeadParseError::BareCrLf
            );
        }
    }

    #[test]
    fn chunked_roundtrip_with_trailers_and_incremental_scanner() {
        let body = b"hello chunked world";
        let trailers = vec![(String::from("x-checksum"), b"abc123".to_vec())];
        let resp = serialize_response_with_trailers(200, &[], body, Some(&trailers));
        let opts = HeadParseOpts {
            is_response: true,
            max_header_bytes: MAX_HTTP_HEADER_BYTES,
            max_headers: 256,
            max_content_length: 32 * 1024 * 1024,
            strict_wasi: true,
        };
        let head = parse_head(&resp, opts).unwrap().unwrap();
        assert_eq!(head.status_code, 200);
        assert!(head.chunked);
        let raw_body = &resp[head.body_offset..];
        let mut scanner = ChunkFrameScanner::new(32 * 1024 * 1024, 256);
        assert_eq!(scanner.advance(raw_body), Ok(true));
        let (decoded, tr) = decode_chunked_complete(raw_body, 256, 32 * 1024 * 1024).unwrap();
        assert_eq!(decoded, body);
        assert_eq!(tr, Some(trailers));

        let inc = decode_chunked_incremental(raw_body, MAX_HTTP_HEADER_BYTES, None).unwrap();
        assert!(inc.done);
        assert_eq!(inc.consumed, raw_body.len());
        assert_eq!(inc.data, body);
    }
}
