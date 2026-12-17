//! Sandboxed pure-Rust WHATWG HTML5 tokenizer and tree builder (`sho-html`).
//!
//! Compiles with zero Cargo dependencies on `wasm32-unknown-unknown`, importing
//! peer DOM operations from `"dom"` via symmetric 64-bit word staging. On native
//! targets, callers pass `&mut sho_dom::Dom` directly to [`tree::Parser`] with
//! zero `thread_local!` state.

#[cfg(target_arch = "wasm32")]
mod abi;
pub mod dom_bridge;
mod entities;
mod tags;
pub mod token;
pub mod tree;

use std::fmt::Write as _;

use token::{Token, TokenizerMode};

fn write_field(out: &mut String, value: &str) {
    let _ = write!(out, "{}:", value.len());
    out.push_str(value);
}

/// Tokenizes `input` in `mode` using `last_start_tag` and encodes the token
/// stream in the compact length-prefixed wire format used by `html_tokenize`.
pub fn tokenize(input: &str, mut mode: TokenizerMode, last_start_tag: &str) -> String {
    let normalized = token::normalize(input);
    let mut tail = normalized.as_str();
    let mut out = String::new();
    let mut text = String::new();
    loop {
        let (tok, rest) = token::next(tail, &mut mode, last_start_tag, false);
        tail = rest;
        if let Some(Token::Text(v)) = tok {
            text.push_str(&v);
            continue;
        }
        if !text.is_empty() {
            out.push('T');
            write_field(&mut out, &text);
            text.clear();
        }
        match tok {
            None => break,
            Some(Token::Text(_)) => unreachable!(),
            Some(Token::Start(name, mut attrs, self_closing)) => {
                out.push('S');
                write_field(&mut out, &name);
                attrs.sort();
                for (k, v) in attrs {
                    write_field(&mut out, &k);
                    write_field(&mut out, &v);
                }
                out.push(if self_closing { '/' } else { '>' });
            }
            Some(Token::End(name)) => {
                out.push('E');
                write_field(&mut out, &name);
            }
            Some(Token::Comment(body)) => {
                out.push('C');
                write_field(&mut out, &body);
            }
            Some(Token::Pi(target, data)) => {
                out.push('P');
                write_field(&mut out, &target);
                write_field(&mut out, &data);
            }
            Some(Token::Doctype(name, public_id, system_id, valid)) => {
                out.push('D');
                for part in [name, public_id, system_id] {
                    if let Some(v) = part {
                        write_field(&mut out, &v);
                    } else {
                        out.push('-');
                    }
                }
                out.push(if valid { '1' } else { '0' });
            }
        }
    }
    out
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::dom_bridge::{Dom, GetKey};
    use crate::entities;
    use crate::token::TokenizerMode;
    use crate::tokenize;
    use crate::tree::{FeedStatus, Parser, QuirksMode, parser_flags};

    fn parse_doc(html: &[u8], flags: i32) -> (Dom, Parser) {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", flags).expect("parser init");
        parser.input.extend_from_slice(html);
        parser.eof = true;
        let status = parser.run(&mut dom, false).expect("parse run");
        assert_eq!(status, FeedStatus::Done);
        (dom, parser)
    }

    #[test]
    fn static_entity_table_is_sorted_and_resolves() {
        assert!(entities::ENTITIES.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(entities::lookup("amp;"), Some("&"));
        assert_eq!(entities::lookup("nbsp;"), Some("\u{A0}"));
        assert_eq!(entities::lookup("NotEqualTilde;"), Some("\u{2242}\u{0338}"));
        assert_eq!(entities::lookup("nonexistent_entity;"), None);
    }

    #[test]
    fn tokenizer_handles_comments_entities_and_rawtext() {
        let out = tokenize("<!--a--!><p>&amp;&copy;</p>", TokenizerMode::Data, "");
        assert_eq!(out, "C1:aS1:p>T3:&\u{a9}E1:p");

        let raw = tokenize("a < b </style>", TokenizerMode::RawText, "style");
        assert_eq!(raw, "T6:a < b E5:style");
    }

    #[test]
    fn doctype_splits_name_and_ids_for_html_and_test_tree() {
        let html = br#"<!DOCTYPE html PUBLIC "-//W3C//DTD HTML 4.01 Transitional//EN" "http://www.w3.org/TR/html4/loose.dtd"><p>hi</p>"#;
        let (dom, parser) = parse_doc(html, 0);
        assert_eq!(parser.quirks, QuirksMode::LimitedQuirks);
        let serialized = dom.serialize(parser.doc, false).expect("html");
        assert!(serialized.starts_with("<!DOCTYPE html><html>"));
        let dumped = dom.serialize(parser.doc, true).expect("test_tree");
        assert!(dumped.starts_with(
            "| <!DOCTYPE html \"-//W3C//DTD HTML 4.01 Transitional//EN\" \"http://www.w3.org/TR/html4/loose.dtd\">\n"
        ));
    }

    #[test]
    fn large_adjacent_text_chunks_merge_via_append_data() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "div", 0).expect("fragment");
        let mut html = String::new();
        for _ in 0..1000 {
            html.push_str("a&amp;");
        }
        parser.input.extend_from_slice(html.as_bytes());
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        let text = dom.text_content(parser.doc).expect("text");
        assert_eq!(text.len(), 2000);
        assert!(text.starts_with("a&a&"));
    }

    #[test]
    fn declarative_shadow_dom_honors_open_closed_and_host_validation() {
        let (dom, parser) = parse_doc(
            b"<div id=a><template shadowrootmode=closed><p>x</p></template></div>\
              <div id=b><template shadowrootmode=open><p>y</p></template></div>\
              <a id=c><template shadowrootmode=open><p>z</p></template></a>",
            0,
        );
        let html_el = dom.get_scalar(parser.doc, GetKey::FirstChild).unwrap();
        let body = dom.get_scalar(html_el, GetKey::LastChild).unwrap();
        let div_a = dom.get_scalar(body, GetKey::FirstChild).unwrap();
        let div_b = dom.get_scalar(div_a, GetKey::NextSibling).unwrap();
        let anchor_c = dom.get_scalar(div_b, GetKey::NextSibling).unwrap();

        let shadow_a = dom.get_scalar(div_a, GetKey::ShadowRoot).unwrap();
        assert_ne!(shadow_a, 0);
        assert_eq!(dom.get_scalar(shadow_a, GetKey::ShadowClosed).unwrap(), 1);

        let shadow_b = dom.get_scalar(div_b, GetKey::ShadowRoot).unwrap();
        assert_ne!(shadow_b, 0);
        assert_eq!(dom.get_scalar(shadow_b, GetKey::ShadowClosed).unwrap(), 0);

        // `<a>` is not a valid shadow host, so `<template>` remains a normal template child.
        assert_eq!(dom.get_scalar(anchor_c, GetKey::ShadowRoot).unwrap(), 0);
        assert_ne!(dom.get_scalar(anchor_c, GetKey::FirstChild).unwrap(), 0);
    }

    #[test]
    fn streaming_utf16_bom_signals_transcode_before_tag_close() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", 0).expect("parser");
        parser.input.extend_from_slice(&[0xFF, 0xFE, b'<', 0]);
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Transcode));
        assert_eq!(parser.encoding, "utf-16le");
    }

    #[test]
    fn meta_charset_prescan_respects_1024_byte_cap_and_whitespace() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", 0).expect("parser");
        parser.input.extend_from_slice(
            br#"<meta http-equiv="Content-Type" content="text/html; charset = ISO-8859-1">"#,
        );
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Transcode));
        assert_eq!(parser.encoding, "windows-1252");

        // Beyond 1024 bytes, `<meta charset>` must NOT trigger transcode.
        let mut dom2 = Dom::default();
        let mut parser2 = Parser::new(&mut dom2, "", 0).expect("parser2");
        let pad = " ".repeat(1100);
        let late = format!("<!--{pad}--><meta charset=\"windows-1252\"><p>ok</p>");
        parser2.input.extend_from_slice(late.as_bytes());
        parser2.eof = true;
        assert_eq!(parser2.run(&mut dom2, false), Ok(FeedStatus::Done));
        assert!(parser2.encoding.is_empty());
    }

    #[test]
    fn filter_handles_foreign_self_closing_inside_skipped_subtree() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "div", 0).expect("fragment");
        parser.filter("svg", false).unwrap();
        parser
            .input
            .extend_from_slice(b"<svg><path/></svg><p>kept</p>");
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        assert_eq!(dom.serialize(parser.doc, false).unwrap(), "<p>kept</p>");
    }

    #[test]
    fn fragment_html_context_handles_head_elements_cleanly() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "html", parser_flags::SCRIPTING).expect("fragment");
        parser
            .input
            .extend_from_slice(b"<title>t</title><p>body</p>");
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        let out = dom.serialize(parser.doc, false).unwrap();
        assert_eq!(out, "<head><title>t</title></head><body><p>body</p></body>");
    }

    #[test]
    fn template_barrier_prevents_heading_or_table_open_stack_corruption() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", parser_flags::NO_SNIFF).expect("parser");
        parser
            .input
            .extend_from_slice(b"<h1><template></h2><td><html a=1></body><!--ok-->");
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
    }

    #[test]
    fn filter_self_closing_foreign_root_preserves_following_markup() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "div", 0).expect("fragment");
        parser.filter("svg", false).unwrap();
        parser.input.extend_from_slice(b"<svg/><p>after</p>");
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        assert_eq!(dom.serialize(parser.doc, false).unwrap(), "<p>after</p>");
    }

    #[test]
    fn document_write_plain_text_runs_synchronously_before_eof() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", parser_flags::NO_SNIFF).expect("parser");
        parser.input.extend_from_slice(b"<p>");
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::NeedMore));
        parser.input.splice(..0, b"hello".iter().copied());
        assert_eq!(parser.run(&mut dom, true), Ok(FeedStatus::NeedMore));
        assert_eq!(dom.text_content(parser.doc).unwrap(), "hello");
    }

    #[test]
    fn no_sniff_and_fragment_do_not_trigger_utf16_bom_transcode() {
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", parser_flags::NO_SNIFF).expect("parser");
        parser
            .input
            .extend_from_slice(&[0xFF, 0xFE, b'<', b'p', b'>']);
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        assert!(parser.encoding.is_empty());
    }
}
