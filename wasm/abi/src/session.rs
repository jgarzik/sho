//! Framed `shojs` <-> `shomado_js` (`eval_ipc`) session protocol and
//! canonical kernel-to-guest dynamic export hook names.
//!
//! Control frames and structured replies begin with [`FRAME_MAGIC`] (`0x00`)
//! followed by a 1-byte tag so arbitrary UTF-8 JavaScript source strings and
//! return values (including strings starting with `"Error: "` or containing
//! newlines / NUL bytes in boot metadata) are never ambiguous.

use core::str;

/// Leading sentinel byte for framed control requests and structured replies.
pub const FRAME_MAGIC: u8 = 0x00;

/// Canonical kernel-to-guest export hook names resolved by `shoken` on guest
/// instances that participate in dynamic `OP_WASM_CTL` memory/callback calls.
pub const GUEST_EXPORT_ALLOC: &str = "__sho_wasm_alloc";
pub const GUEST_EXPORT_FREE: &str = "__sho_wasm_free";
pub const GUEST_EXPORT_IMPORT_CALLBACK: &str = "__sho_wasm_js_import";

/// Control request tags (byte 1 after [`FRAME_MAGIC`]).
pub const REQ_LAZY_FORCE: u8 = 0x01;
pub const REQ_LAZY_DISABLE: u8 = 0x02;
pub const REQ_RESET: u8 = 0x03;
pub const REQ_RESET_TEST262: u8 = 0x04;
pub const REQ_TEST262_HOST: u8 = 0x05;
pub const REQ_NODE_HOST: u8 = 0x06;
pub const REQ_SET_BASE: u8 = 0x07;
pub const REQ_REGISTER_MODULE: u8 = 0x08;
pub const REQ_RUN_MODULE: u8 = 0x09;
pub const REQ_EVAL_SCRIPT: u8 = 0x0A;
pub const REQ_CHECK_SYNTAX: u8 = 0x0B;
pub const REQ_BROWSER_HOST: u8 = 0x0C;

/// Structured reply tags (byte 1 after [`FRAME_MAGIC`]).
pub const REPLY_VALUE: u8 = 0x01;
pub const REPLY_ERROR: u8 = 0x02;
pub const REPLY_EXIT: u8 = 0x03;

/// Decoded request sent over the `eval_ipc` input channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionReq<'a> {
    /// Raw UTF-8 JavaScript script to evaluate.
    EvalScript(&'a str),
    LazyForce,
    LazyDisable,
    Reset {
        test262: bool,
    },
    Test262Host,
    /// Length-prefixed `(key, value)` boot payload parsed via [`KvIter`].
    NodeHost(&'a [u8]),
    /// Length-prefixed `(key, value)` boot payload for `websho` browser domains.
    BrowserHost(&'a [u8]),
    SetBase(&'a str),
    RegisterModule {
        spec: &'a str,
        source: &'a str,
    },
    RunModule(&'a str),
    /// Parse-only syntax check (plus erasable TypeScript stripping when enabled)
    /// without compiling or executing code (`shojs -c` / `--check`).
    CheckSyntax {
        is_module: bool,
        path: &'a str,
        source: &'a str,
    },
}

/// Decoded structured reply sent over the `eval_ipc` output channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionReply<'a> {
    /// Normal script/command value (may legally begin with `"Error: "`).
    Value(&'a str),
    /// Uncaught JS exception or protocol/compile error message.
    Error(&'a str),
    /// Explicit guest process exit with exit code and optional body.
    Exit { code: i32, body: &'a str },
}

/// Returns the 2-byte frame header `[FRAME_MAGIC, tag]`.
#[inline]
pub const fn frame_header(tag: u8) -> [u8; 2] {
    [FRAME_MAGIC, tag]
}

/// Returns the 6-byte `REPLY_EXIT` header `[FRAME_MAGIC, REPLY_EXIT, code_le..]`.
#[inline]
pub const fn exit_reply_header(code: i32) -> [u8; 6] {
    let c = code.to_le_bytes();
    [FRAME_MAGIC, REPLY_EXIT, c[0], c[1], c[2], c[3]]
}

/// Decodes a request received on `eval_ipc`'s input channel.
pub fn decode_req(raw: &[u8]) -> Result<SessionReq<'_>, &'static str> {
    if raw.first() != Some(&FRAME_MAGIC) {
        let s = str::from_utf8(raw).map_err(|_| "invalid UTF-8 script")?;
        return Ok(SessionReq::EvalScript(s));
    }
    let Some(&tag) = raw.get(1) else {
        return Err("truncated session control frame");
    };
    let payload = &raw[2..];
    match tag {
        REQ_LAZY_FORCE => Ok(SessionReq::LazyForce),
        REQ_LAZY_DISABLE => Ok(SessionReq::LazyDisable),
        REQ_RESET => Ok(SessionReq::Reset { test262: false }),
        REQ_RESET_TEST262 => Ok(SessionReq::Reset { test262: true }),
        REQ_TEST262_HOST => Ok(SessionReq::Test262Host),
        REQ_NODE_HOST => Ok(SessionReq::NodeHost(payload)),
        REQ_BROWSER_HOST => Ok(SessionReq::BrowserHost(payload)),
        REQ_SET_BASE => {
            let s = str::from_utf8(payload).map_err(|_| "invalid UTF-8 base specifier")?;
            Ok(SessionReq::SetBase(s))
        }
        REQ_REGISTER_MODULE => {
            if payload.len() < 4 {
                return Err("malformed module registration frame");
            }
            let spec_len =
                u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
            let rest = &payload[4..];
            if spec_len > rest.len() {
                return Err("truncated module specifier in registration frame");
            }
            let spec =
                str::from_utf8(&rest[..spec_len]).map_err(|_| "invalid UTF-8 module specifier")?;
            let source =
                str::from_utf8(&rest[spec_len..]).map_err(|_| "invalid UTF-8 module source")?;
            Ok(SessionReq::RegisterModule { spec, source })
        }
        REQ_RUN_MODULE => {
            let s = str::from_utf8(payload).map_err(|_| "invalid UTF-8 module specifier")?;
            Ok(SessionReq::RunModule(s))
        }
        REQ_EVAL_SCRIPT => {
            let s = str::from_utf8(payload).map_err(|_| "invalid UTF-8 script")?;
            Ok(SessionReq::EvalScript(s))
        }
        REQ_CHECK_SYNTAX => {
            if payload.len() < 5 {
                return Err("malformed syntax-check frame");
            }
            let is_module = payload[0] != 0;
            let path_len =
                u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]) as usize;
            let rest = &payload[5..];
            if path_len > rest.len() {
                return Err("truncated path in syntax-check frame");
            }
            let path = str::from_utf8(&rest[..path_len]).map_err(|_| "invalid UTF-8 check path")?;
            let source =
                str::from_utf8(&rest[path_len..]).map_err(|_| "invalid UTF-8 check source")?;
            Ok(SessionReq::CheckSyntax {
                is_module,
                path,
                source,
            })
        }
        _ => Err("unknown session control frame tag"),
    }
}

/// Decodes a structured reply received on `eval_ipc`'s output channel.
pub fn decode_reply(raw: &[u8]) -> Option<SessionReply<'_>> {
    if raw.len() < 2 || raw[0] != FRAME_MAGIC {
        return None;
    }
    match raw[1] {
        REPLY_VALUE => str::from_utf8(&raw[2..]).ok().map(SessionReply::Value),
        REPLY_ERROR => str::from_utf8(&raw[2..]).ok().map(SessionReply::Error),
        REPLY_EXIT => {
            if raw.len() < 6 {
                return None;
            }
            let code = i32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]);
            let body = str::from_utf8(&raw[6..]).ok()?;
            Some(SessionReply::Exit { code, body })
        }
        _ => None,
    }
}

/// Zero-allocation iterator over length-prefixed `(key, value)` UTF-8 entries
/// inside a [`SessionReq::NodeHost`] payload.
pub struct KvIter<'a> {
    rest: &'a [u8],
}

impl<'a> KvIter<'a> {
    #[inline]
    pub const fn new(payload: &'a [u8]) -> Self {
        Self { rest: payload }
    }
}

impl<'a> Iterator for KvIter<'a> {
    type Item = (&'a str, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.len() < 4 {
            self.rest = &[];
            return None;
        }
        let klen =
            u32::from_le_bytes([self.rest[0], self.rest[1], self.rest[2], self.rest[3]]) as usize;
        let after_klen = self.rest.get(4..)?;
        if klen > after_klen.len() {
            self.rest = &[];
            return None;
        }
        let kbytes = &after_klen[..klen];
        let after_k = &after_klen[klen..];
        if after_k.len() < 4 {
            self.rest = &[];
            return None;
        }
        let vlen = u32::from_le_bytes([after_k[0], after_k[1], after_k[2], after_k[3]]) as usize;
        let after_vlen = after_k.get(4..)?;
        if vlen > after_vlen.len() {
            self.rest = &[];
            return None;
        }
        let vbytes = &after_vlen[..vlen];
        self.rest = &after_vlen[vlen..];
        let k = str::from_utf8(kbytes).ok()?;
        let v = str::from_utf8(vbytes).ok()?;
        Some((k, v))
    }
}
