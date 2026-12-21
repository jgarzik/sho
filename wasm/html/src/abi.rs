//! Core 1.0 WebAssembly C-ABI exports for `shomado_html.wasm`.
//!
//! Uses symmetric 64-bit little-endian word staging (`html_stage_reset`,
//! `html_push_u64`, `html_pull_u64`) alongside single-byte convenience exports
//! (`html_stage`, `html_byte`, `html_read_len`) and structured error
//! diagnostics (`html_last_error_len`, `html_last_error_byte`).

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::dom_bridge::{DomError, NodeId, WasmDom};
use crate::token::TokenizerMode;
use crate::tree::{InfoKey, Parser, feed_flags};

/// Maximum staged input / buffered parser input size (4 MiB).
const MAX_INPUT_BYTES: usize = 4 << 20;
/// Maximum concurrent active parsers inside one guest instance.
const MAX_PARSERS: usize = 128;

use sho_guest::staging::Staging;

#[derive(Default)]
struct Guest {
    parsers: BTreeMap<NodeId, Parser>,
    staging: Staging<1>,
}

impl Guest {
    fn set_error(&mut self, code: DomError, detail: &str) -> i64 {
        self.staging.set_error(code, detail)
    }

    fn clear_error(&mut self) {
        self.staging.clear_error();
    }
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest::default());
}

sho_guest::define_staging_exports!(
    single_slot,
    guest = GUEST,
    field = staging,
    max_bytes = MAX_INPUT_BYTES,
    stage_reset = html_stage_reset,
    push_u64 = html_push_u64,
    pull_u64 = html_pull_u64,
    stage = html_stage,
    byte = html_byte,
    read_len = html_read_len,
    last_error_len = html_last_error_len,
    last_error_byte = html_last_error_byte,
);

/// Tokenizes staged input (`input[..last_len]` = `last_start_tag`,
/// `input[last_len..]` = HTML text) in `mode` (`0..=5`) and writes the
/// length-prefixed token stream to the output buffer.
#[unsafe(no_mangle)]
pub extern "C" fn html_tokenize(mode: i32, last_len: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(tok_mode) = TokenizerMode::from_i32(mode) else {
            return g.set_error(DomError::Invalid, "invalid tokenizer mode");
        };
        let Ok(split) = usize::try_from(last_len) else {
            return g.set_error(DomError::Invalid, "negative last_len");
        };
        let Some((last, input)) = g.staging.input[0].split_at_checked(split) else {
            return g.set_error(DomError::Invalid, "last_len exceeds staged input");
        };
        let Ok(last) = std::str::from_utf8(last) else {
            return g.set_error(DomError::Invalid, "invalid UTF-8 in last_start_tag");
        };
        g.staging.output = match std::str::from_utf8(input) {
            Ok(s) => crate::tokenize(s, tok_mode, last).into_bytes(),
            // Tokenizer clients can supply isolated UTF-16 surrogates in WTF-8.
            // Preserve ordinary character runs verbatim, including unpaired units.
            Err(_)
                if tok_mode == TokenizerMode::Data
                    && !input.iter().any(|b| matches!(b, b'<' | b'&' | b'\r')) =>
            {
                let mut tail = input;
                while let Err(e) = std::str::from_utf8(tail) {
                    let [0xED, 0xA0..=0xBF, 0x80..=0xBF, rest @ ..] = &tail[e.valid_up_to()..]
                    else {
                        return g.set_error(DomError::Invalid, "invalid UTF-8/WTF-8 input");
                    };
                    tail = rest;
                }
                let mut out = format!("T{}:", input.len()).into_bytes();
                out.extend_from_slice(input);
                out
            }
            Err(_) => return g.set_error(DomError::Invalid, "invalid UTF-8 input"),
        };
        g.clear_error();
        g.staging.output.len() as i64
    })
}

/// Starts a new streaming document or fragment parser using staged context tag
/// name (`""` for full document) and bitflags (`parser_flags`). Returns the
/// root DOM node handle.
#[unsafe(no_mangle)]
pub extern "C" fn html_begin(flags: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        if g.parsers.len() >= MAX_PARSERS {
            return g.set_error(DomError::Limit, "parser limit exceeded");
        }
        let Ok(ctx) = std::str::from_utf8(&g.staging.input[0]) else {
            return g.set_error(DomError::Invalid, "invalid UTF-8 context tag");
        };
        let mut dom = WasmDom;
        match Parser::new(&mut dom, ctx, flags) {
            Ok(parser) => {
                let doc = parser.doc;
                g.parsers.insert(doc, parser);
                g.staging.input[0].clear();
                g.clear_error();
                doc
            }
            Err(err) => g.set_error(err, "dom error during html_begin"),
        }
    })
}

/// Feeds staged bytes into parser `doc` with `feed_flags` (`EOF`, `DOCUMENT_WRITE`).
#[unsafe(no_mangle)]
pub extern "C" fn html_feed(doc: NodeId, flags: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(parser) = g.parsers.get_mut(&doc) else {
            return g.set_error(DomError::Stale, "unknown parser handle");
        };
        if parser.done || parser.failed {
            return g.set_error(DomError::Invalid, "parser already finished or failed");
        }
        if parser.input.len().saturating_add(g.staging.input[0].len()) > MAX_INPUT_BYTES {
            return g.set_error(DomError::Limit, "parser input exceeds 4 MiB");
        }
        let is_doc_write = flags & feed_flags::DOCUMENT_WRITE != 0;
        if is_doc_write {
            parser.input.splice(..0, g.staging.input[0].drain(..));
        } else {
            parser.input.append(&mut g.staging.input[0]);
        }
        parser.eof |= flags & feed_flags::EOF != 0;
        let mut dom = WasmDom;
        match parser.run(&mut dom, is_doc_write) {
            Ok(status) => {
                g.clear_error();
                status as i64
            }
            Err(err) => g.set_error(err, "parser/dom error during html_feed"),
        }
    })
}

/// Queries parser metadata (`InfoKey`: `PauseNode`, `QuirksMode`, `Encoding`).
#[unsafe(no_mangle)]
pub extern "C" fn html_info(doc: NodeId, key: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(info_key) = InfoKey::from_i32(key) else {
            return g.set_error(DomError::Invalid, "invalid html_info key");
        };
        let Some(parser) = g.parsers.get(&doc) else {
            return g.set_error(DomError::Stale, "unknown parser handle");
        };
        match info_key {
            InfoKey::PauseNode => parser.pause,
            InfoKey::QuirksMode => i64::from(parser.quirks as i32),
            InfoKey::Encoding => {
                let bytes = parser.encoding.as_bytes().to_vec();
                let len = bytes.len() as i64;
                g.staging.output = bytes;
                g.clear_error();
                len
            }
        }
    })
}

/// Releases parser state associated with `doc` (does not free DOM nodes).
#[unsafe(no_mangle)]
pub extern "C" fn html_free(doc: NodeId) -> i64 {
    GUEST.with_borrow_mut(|g| {
        if g.parsers.remove(&doc).is_some() {
            g.clear_error();
            0
        } else {
            g.set_error(DomError::Stale, "unknown parser handle")
        }
    })
}

/// Registers a staged element or attribute name to drop during parsing.
#[unsafe(no_mangle)]
pub extern "C" fn html_filter(doc: NodeId, is_attribute: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(parser) = g.parsers.get_mut(&doc) else {
            return g.set_error(DomError::Stale, "unknown parser handle");
        };
        let Ok(name) = std::str::from_utf8(&g.staging.input[0]) else {
            return g.set_error(DomError::Invalid, "invalid UTF-8 filter name");
        };
        let res = parser.filter(name, is_attribute != 0);
        g.staging.input[0].clear();
        match res {
            Ok(()) => {
                g.clear_error();
                0
            }
            Err(err) => g.set_error(err, "invalid or full html_filter list"),
        }
    })
}

/// Returns the number of currently active parser handles.
#[unsafe(no_mangle)]
pub extern "C" fn html_live_count() -> i64 {
    GUEST.with_borrow(|g| g.parsers.len() as i64)
}
