//! HTTP/1.1 chunked transfer-coding decoder, scanner, and serializer.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    MAX_SAFE_INT_U64, find_crlf, find_crlf_crlf, has_ctl_line_break, is_valid_header_name,
    is_valid_header_value, trim_ows,
};

/// Error produced during chunked transfer decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkError {
    Incomplete,
    HeaderTooLarge,
    TrailersTooLarge,
    InvalidSize,
    MissingCrlf,
    InvalidTrailer,
    BodyTooLarge,
}

impl ChunkError {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Incomplete => "Incomplete chunked body",
            Self::HeaderTooLarge => "Chunk header too large",
            Self::TrailersTooLarge => "Chunk trailers too large",
            Self::InvalidSize => "Invalid chunked encoding size",
            Self::MissingCrlf => "Missing CRLF after chunk payload",
            Self::InvalidTrailer => "Invalid chunked trailer header",
            Self::BodyTooLarge => "Chunked body exceeds maximum size",
        }
    }
}

/// Output of [`decode_chunked_incremental`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkedSlice {
    pub done: bool,
    pub consumed: usize,
    pub data: Vec<u8>,
}

/// Parses one chunk-size line (`<hex>[;<ext>]`), rejecting bare CR/LF/NUL.
pub fn parse_chunk_size_line(raw_size: &[u8]) -> Result<u64, ChunkError> {
    if has_ctl_line_break(raw_size) {
        return Err(ChunkError::InvalidSize);
    }
    let before_ext = raw_size
        .iter()
        .position(|&b| b == b';')
        .map_or(raw_size, |semi| &raw_size[..semi]);
    let hex_b = trim_ows(before_ext);
    if hex_b.is_empty() {
        return Err(ChunkError::InvalidSize);
    }
    let mut size_u64: u64 = 0;
    for &c in hex_b {
        let d = match c {
            b'0'..=b'9' => u64::from(c - b'0'),
            b'a'..=b'f' => u64::from(c - b'a' + 10),
            b'A'..=b'F' => u64::from(c - b'A' + 10),
            _ => return Err(ChunkError::InvalidSize),
        };
        size_u64 = size_u64
            .checked_mul(16)
            .and_then(|v| v.checked_add(d))
            .ok_or(ChunkError::InvalidSize)?;
        if size_u64 > MAX_SAFE_INT_U64 {
            return Err(ChunkError::InvalidSize);
        }
    }
    Ok(size_u64)
}

/// Incrementally decodes all complete chunks available in `data`, returning
/// `(done, consumed, data)`. Partial trailing chunks are left unconsumed.
pub fn decode_chunked_incremental(
    data: &[u8],
    max_header_bytes: usize,
    max_body_bytes: Option<usize>,
) -> Result<ChunkedSlice, ChunkError> {
    let mut pos = 0usize;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut total_bytes = 0usize;
    let mut done = false;

    while let Some(rel_crlf) = find_crlf(&data[pos..]) {
        if rel_crlf > max_header_bytes {
            return Err(ChunkError::HeaderTooLarge);
        }
        let crlf = pos + rel_crlf;
        let size_u64 = parse_chunk_size_line(&data[pos..crlf])?;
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
            let scan_lim = (data.len() - after_zero).min(max_header_bytes + 4);
            let Some(end_rel) = find_crlf_crlf(&data[after_zero..after_zero + scan_lim]) else {
                if data.len() - after_zero > max_header_bytes {
                    return Err(ChunkError::TrailersTooLarge);
                }
                break;
            };
            if end_rel > max_header_bytes {
                return Err(ChunkError::TrailersTooLarge);
            }
            pos = after_zero + end_rel + 4;
            done = true;
            break;
        }
        let size = usize::try_from(size_u64).map_err(|_| ChunkError::InvalidSize)?;
        if let Some(max_b) = max_body_bytes
            && total_bytes.saturating_add(size) > max_b
        {
            return Err(ChunkError::BodyTooLarge);
        }
        let data_start = crlf + 2;
        let after_chunk = data_start
            .checked_add(size)
            .and_then(|v| v.checked_add(2))
            .ok_or(ChunkError::InvalidSize)?;
        if after_chunk > data.len() {
            break;
        }
        if data[data_start + size] != b'\r' || data[data_start + size + 1] != b'\n' {
            return Err(ChunkError::MissingCrlf);
        }
        ranges.push((data_start, size));
        total_bytes = total_bytes.saturating_add(size);
        pos = after_chunk;
    }
    if !done && find_crlf(&data[pos..]).is_none() && data.len() - pos > max_header_bytes {
        return Err(ChunkError::HeaderTooLarge);
    }

    let mut out = Vec::with_capacity(total_bytes);
    for (start, len) in ranges {
        out.extend_from_slice(&data[start..start + len]);
    }
    Ok(ChunkedSlice {
        done,
        consumed: pos,
        data: out,
    })
}

/// Decodes a complete chunked HTTP/1.1 body and validates any optional trailer headers.
#[allow(clippy::type_complexity)]
pub fn decode_chunked_complete(
    raw: &[u8],
    max_headers: usize,
    max_body_bytes: usize,
) -> Result<(Vec<u8>, Option<Vec<(String, Vec<u8>)>>), ChunkError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let crlf = find_crlf(&raw[pos..]).ok_or(ChunkError::Incomplete)?;
        let chunk_len = usize::try_from(parse_chunk_size_line(&raw[pos..pos + crlf])?)
            .map_err(|_| ChunkError::InvalidSize)?;
        pos += crlf + 2;
        if chunk_len == 0 {
            let mut trailers = Vec::new();
            let mut saw_end = false;
            while pos < raw.len() {
                if raw[pos..].starts_with(b"\r\n") {
                    saw_end = true;
                    break;
                }
                let Some(line_end) = find_crlf(&raw[pos..]) else {
                    return Err(ChunkError::Incomplete);
                };
                let line = core::str::from_utf8(&raw[pos..pos + line_end])
                    .map_err(|_| ChunkError::InvalidTrailer)?;
                if has_ctl_line_break(line.as_bytes()) {
                    return Err(ChunkError::InvalidTrailer);
                }
                let (k, v) = line.split_once(':').ok_or(ChunkError::InvalidTrailer)?;
                let vt = trim_ows(v.as_bytes());
                if !is_valid_header_name(k.as_bytes())
                    || !is_valid_header_value(vt)
                    || trailers.len() >= max_headers
                {
                    return Err(ChunkError::InvalidTrailer);
                }
                trailers.push((k.to_ascii_lowercase(), vt.to_vec()));
                pos += line_end + 2;
            }
            if !saw_end {
                return Err(ChunkError::Incomplete);
            }
            return Ok((
                out,
                if trailers.is_empty() {
                    None
                } else {
                    Some(trailers)
                },
            ));
        }
        if out.len().saturating_add(chunk_len) > max_body_bytes {
            return Err(ChunkError::BodyTooLarge);
        }
        let end = pos
            .checked_add(chunk_len)
            .filter(|&e| e + 2 <= raw.len())
            .ok_or(ChunkError::Incomplete)?;
        out.extend_from_slice(&raw[pos..end]);
        if &raw[end..end + 2] != b"\r\n" {
            return Err(ChunkError::MissingCrlf);
        }
        pos = end + 2;
    }
}

/// Incremental O(N) chunked framing scanner used during streaming socket reads
/// so large chunked payloads never trigger O(N²) full-body re-decodes.
enum ChunkScanState {
    SizeLine,
    Data(usize),
    Trailers,
}

pub struct ChunkFrameScanner {
    pos: usize,
    total_body: usize,
    trailer_count: usize,
    max_body_bytes: usize,
    max_headers: usize,
    state: ChunkScanState,
}

impl ChunkFrameScanner {
    pub const fn new(max_body_bytes: usize, max_headers: usize) -> Self {
        Self {
            pos: 0,
            total_body: 0,
            trailer_count: 0,
            max_body_bytes,
            max_headers,
            state: ChunkScanState::SizeLine,
        }
    }

    /// Advances over `buf`, returning `Ok(true)` when the final `0\r\n...\r\n`
    /// terminator has been reached, `Ok(false)` when more bytes are needed, or
    /// `Err(ChunkError)` on invalid framing/limits.
    pub fn advance(&mut self, buf: &[u8]) -> Result<bool, ChunkError> {
        loop {
            match self.state {
                ChunkScanState::SizeLine => {
                    let Some(crlf) = find_crlf(&buf[self.pos..]) else {
                        return Ok(false);
                    };
                    let chunk_len =
                        usize::try_from(parse_chunk_size_line(&buf[self.pos..self.pos + crlf])?)
                            .map_err(|_| ChunkError::InvalidSize)?;
                    self.pos += crlf + 2;
                    if chunk_len == 0 {
                        self.state = ChunkScanState::Trailers;
                    } else {
                        self.total_body = self
                            .total_body
                            .checked_add(chunk_len)
                            .filter(|&t| t <= self.max_body_bytes)
                            .ok_or(ChunkError::BodyTooLarge)?;
                        self.state = ChunkScanState::Data(chunk_len);
                    }
                }
                ChunkScanState::Data(chunk_len) => {
                    let Some(end) = self
                        .pos
                        .checked_add(chunk_len)
                        .and_then(|e| e.checked_add(2))
                    else {
                        return Err(ChunkError::InvalidSize);
                    };
                    if end > buf.len() {
                        return Ok(false);
                    }
                    if &buf[end - 2..end] != b"\r\n" {
                        return Err(ChunkError::MissingCrlf);
                    }
                    self.pos = end;
                    self.state = ChunkScanState::SizeLine;
                }
                ChunkScanState::Trailers => {
                    if self.pos + 2 <= buf.len() && &buf[self.pos..self.pos + 2] == b"\r\n" {
                        self.pos += 2;
                        return Ok(true);
                    }
                    let Some(line_end) = find_crlf(&buf[self.pos..]) else {
                        return Ok(false);
                    };
                    self.trailer_count += 1;
                    if self.trailer_count > self.max_headers {
                        return Err(ChunkError::InvalidTrailer);
                    }
                    self.pos += line_end + 2;
                }
            }
        }
    }
}

/// Appends a chunked HTTP/1.1 body and validated trailer headers onto `out`.
pub fn write_chunked_body_and_trailers(
    out: &mut Vec<u8>,
    body: &[u8],
    trailers: &[(String, Vec<u8>)],
) {
    if !body.is_empty() {
        out.extend_from_slice(format!("{:x}\r\n", body.len()).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n");
    for (k, v) in trailers {
        if crate::is_hop_by_hop_or_managed(k, true)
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
    out.extend_from_slice(b"\r\n");
}
