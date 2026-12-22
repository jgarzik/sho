//! Binary wire codecs for `shojs` service broker IPC frames and cached
//! HTTP/1.1 string/symbol atoms.

use crate::ext::HostTracer;
use crate::js_string::JsString;
use crate::runtime::Runtime;
use crate::value::{JsValue, SymId};

/// Little-endian binary request encoder for `shojs` `SVC_*` IPC frames.
#[derive(Default)]
pub struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn push_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn push_len16_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len().min(u16::MAX as usize);
        self.push_u16(len as u16);
        self.buf.extend_from_slice(&bytes[..len]);
    }

    #[inline]
    pub fn push_len32_bytes(&mut self, data: &[u8]) {
        self.push_u32(data.len() as u32);
        self.buf.extend_from_slice(data);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

/// Little-endian binary response reader for `shojs` `SVC_*` IPC frames.
pub struct WireReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Option<u32> {
        let end = self.pos.checked_add(4)?;
        let bytes: [u8; 4] = self.data.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(u32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn read_len32_bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.read_u32()? as usize;
        let end = self.pos.checked_add(len)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
}

/// Cached common HTTP/1.1 JS strings and interned header `SymId`s (GC-rooted
/// by `NodeState::trace_roots`), avoiding repeated per-request string heap
/// allocations and interner lookups inside `b_http_parse_head` / `b_http_collect_headers`.
pub struct HttpAtomCache {
    pub s_11: JsValue,
    pub s_10: JsValue,
    pub s_get: JsValue,
    pub s_post: JsValue,
    pub s_put: JsValue,
    pub s_delete: JsValue,
    pub s_head: JsValue,
    pub s_ok: JsValue,
    pub s_keep_alive: JsValue,
    pub s_close: JsValue,
    pub s_app_json: JsValue,
    pub s_text_plain: JsValue,
    pub s_app_octet: JsValue,
    pub s_chunked: JsValue,
    pub s_host_h: JsValue,
    pub s_conn_h: JsValue,
    pub s_ct_h: JsValue,
    pub s_cl_h: JsValue,
    pub s_te_h: JsValue,
    pub s_date_h: JsValue,
    pub sym_host: SymId,
    pub sym_connection: SymId,
    pub sym_content_type: SymId,
    pub sym_content_length: SymId,
    pub sym_transfer_encoding: SymId,
    pub sym_accept: SymId,
    pub sym_user_agent: SymId,
    pub sym_date: SymId,
}

impl HttpAtomCache {
    pub fn init(rt: &mut Runtime) -> Self {
        // Trigger any pending GC once up front, then allocate all 20 atom
        // strings directly on the heap without intervening `maybe_gc()` checks
        // so none can be collected before being stored into `NodeState`.
        rt.maybe_gc();
        let mut alloc =
            |s: &str| JsValue::from_string(rt.heap.alloc_string(JsString::from_str_slice(s)));
        let s_11 = alloc("1.1");
        let s_10 = alloc("1.0");
        let s_get = alloc("GET");
        let s_post = alloc("POST");
        let s_put = alloc("PUT");
        let s_delete = alloc("DELETE");
        let s_head = alloc("HEAD");
        let s_ok = alloc("OK");
        let s_keep_alive = alloc("keep-alive");
        let s_close = alloc("close");
        let s_app_json = alloc("application/json");
        let s_text_plain = alloc("text/plain");
        let s_app_octet = alloc("application/octet-stream");
        let s_chunked = alloc("chunked");
        let s_host_h = alloc("Host");
        let s_conn_h = alloc("Connection");
        let s_ct_h = alloc("Content-Type");
        let s_cl_h = alloc("Content-Length");
        let s_te_h = alloc("Transfer-Encoding");
        let s_date_h = alloc("Date");
        let sym_host = rt.interner.intern("host");
        let sym_connection = rt.interner.intern("connection");
        let sym_content_type = rt.interner.intern("content-type");
        let sym_content_length = rt.interner.intern("content-length");
        let sym_transfer_encoding = rt.interner.intern("transfer-encoding");
        let sym_accept = rt.interner.intern("accept");
        let sym_user_agent = rt.interner.intern("user-agent");
        let sym_date = rt.interner.intern("date");
        Self {
            s_11,
            s_10,
            s_get,
            s_post,
            s_put,
            s_delete,
            s_head,
            s_ok,
            s_keep_alive,
            s_close,
            s_app_json,
            s_text_plain,
            s_app_octet,
            s_chunked,
            s_host_h,
            s_conn_h,
            s_ct_h,
            s_cl_h,
            s_te_h,
            s_date_h,
            sym_host,
            sym_connection,
            sym_content_type,
            sym_content_length,
            sym_transfer_encoding,
            sym_accept,
            sym_user_agent,
            sym_date,
        }
    }

    #[inline]
    pub fn lookup_str(&self, bytes: &[u8]) -> Option<JsValue> {
        match bytes {
            b"1.1" => Some(self.s_11),
            b"1.0" => Some(self.s_10),
            b"GET" => Some(self.s_get),
            b"POST" => Some(self.s_post),
            b"PUT" => Some(self.s_put),
            b"DELETE" => Some(self.s_delete),
            b"HEAD" => Some(self.s_head),
            b"OK" => Some(self.s_ok),
            b"keep-alive" => Some(self.s_keep_alive),
            b"close" => Some(self.s_close),
            b"application/json" => Some(self.s_app_json),
            b"text/plain" => Some(self.s_text_plain),
            b"application/octet-stream" => Some(self.s_app_octet),
            b"chunked" => Some(self.s_chunked),
            b"Host" => Some(self.s_host_h),
            b"Connection" => Some(self.s_conn_h),
            b"Content-Type" => Some(self.s_ct_h),
            b"Content-Length" => Some(self.s_cl_h),
            b"Transfer-Encoding" => Some(self.s_te_h),
            b"Date" => Some(self.s_date_h),
            _ => None,
        }
    }

    #[inline]
    pub fn lookup_header_sym(&self, key_b: &[u8]) -> Option<SymId> {
        match key_b.len() {
            4 => {
                if key_b.eq_ignore_ascii_case(b"host") {
                    Some(self.sym_host)
                } else if key_b.eq_ignore_ascii_case(b"date") {
                    Some(self.sym_date)
                } else {
                    None
                }
            }
            6 if key_b.eq_ignore_ascii_case(b"accept") => Some(self.sym_accept),
            10 => {
                if key_b.eq_ignore_ascii_case(b"connection") {
                    Some(self.sym_connection)
                } else if key_b.eq_ignore_ascii_case(b"user-agent") {
                    Some(self.sym_user_agent)
                } else {
                    None
                }
            }
            12 if key_b.eq_ignore_ascii_case(b"content-type") => Some(self.sym_content_type),
            14 if key_b.eq_ignore_ascii_case(b"content-length") => Some(self.sym_content_length),
            17 if key_b.eq_ignore_ascii_case(b"transfer-encoding") => {
                Some(self.sym_transfer_encoding)
            }
            _ => None,
        }
    }

    pub fn trace_roots(&self, tracer: &mut HostTracer<'_>) {
        for v in [
            self.s_11,
            self.s_10,
            self.s_get,
            self.s_post,
            self.s_put,
            self.s_delete,
            self.s_head,
            self.s_ok,
            self.s_keep_alive,
            self.s_close,
            self.s_app_json,
            self.s_text_plain,
            self.s_app_octet,
            self.s_chunked,
            self.s_host_h,
            self.s_conn_h,
            self.s_ct_h,
            self.s_cl_h,
            self.s_te_h,
            self.s_date_h,
        ] {
            tracer.mark_value(v);
        }
    }
}
