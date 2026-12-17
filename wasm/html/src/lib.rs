//! Sandboxed pure-Rust WHATWG HTML5 tokenizer and tree builder (`shomado-html`).
//!
//! Compiles with zero Cargo dependencies on `wasm32-unknown-unknown`, importing
//! peer DOM operations from `"dom"` via symmetric 64-bit word staging. On native
//! targets, callers pass `&mut shomado_dom::Dom` directly to [`tree::Parser`] with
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

    #[test]
    fn streams_large_script_and_pre_chunks_without_gt_or_utf8_corruption() {
        // 5 MiB script body fed in 64 KiB chunks without any `>`: must flush incrementally.
        let mut dom = Dom::default();
        let mut parser = Parser::new(&mut dom, "", parser_flags::NO_SNIFF).expect("parser");
        parser.input.extend_from_slice(b"<script>");
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::NeedMore));
        let chunk = vec![b'x'; 64 * 1024];
        for _ in 0..80 {
            parser.input.extend_from_slice(&chunk);
            assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::NeedMore));
            assert!(parser.input.len() <= 32);
        }
        parser.input.extend_from_slice(b"</script>");
        parser.eof = true;
        assert_eq!(parser.run(&mut dom, false), Ok(FeedStatus::Done));
        assert_eq!(dom.text_content(parser.doc).unwrap().len(), 80 * 64 * 1024);

        // Incomplete multi-byte UTF-8 (`caf\xC3`) preserved across immediate run (`document.write`).
        let mut dom2 = Dom::default();
        let mut p2 = Parser::new(&mut dom2, "", parser_flags::NO_SNIFF).expect("parser2");
        p2.input.extend_from_slice(b"<p>caf\xC3");
        assert_eq!(p2.run(&mut dom2, true), Ok(FeedStatus::NeedMore));
        p2.input.extend_from_slice(b"\xA9</p>");
        p2.eof = true;
        assert_eq!(p2.run(&mut dom2, false), Ok(FeedStatus::Done));
        assert_eq!(dom2.text_content(p2.doc).unwrap(), "caf\u{00E9}");
    }

    #[test]
    fn adoption_agency_bookmark_stale_active_and_foreign_barrier() {
        // Misnested `<a>1<b>2<p>3</a>4</p>5` closes `<a>` inside `<p>` while keeping `<b>` open.
        let (dom, parser) = parse_doc(b"<a>1<b>2<p>3</a>4</p>5", parser_flags::NO_SNIFF);
        let html = dom.serialize(parser.doc, false).unwrap();
        assert_eq!(
            html,
            "<html><head></head><body><a>1<b>2</b></a><b><p><a>3</a>4</p>5</b></body></html>"
        );

        // AAA bookmark: when 9 nested blocks exceed the 8-iteration outer cap, `b'`
        // stays in `active` AFTER `i'` (at bookmark), so trailing text reconstructs `<i><b>...`.
        let (dom_bm, p_bm) = parse_doc(
            b"<b><i><p><div><div><div><div><div><div><div><div>1</b></div></div></div></div></div></div></div></div></p>2",
            parser_flags::NO_SNIFF,
        );
        let html_bm = dom_bm.serialize(p_bm.doc, false).unwrap();
        assert!(html_bm.contains("<b>2</b></i>"), "got: {html_bm}");

        // Inner loop > 3 removes stale `b` from active list.
        let (dom2, p2) = parse_doc(
            b"<div><a><b><u><i><code><div></a></div></div>Z",
            parser_flags::NO_SNIFF,
        );
        let html2 = dom2.serialize(p2.doc, false).unwrap();
        assert!(
            html2.ends_with("<u><i><code>Z</code></i></u></body></html>"),
            "got: {html2}"
        );

        // Foreign integration point barrier: `<b><svg><desc></b>X` keeps `X` inside `<desc>`.
        let (dom3, p3) = parse_doc(b"<b><svg><desc></b>X", parser_flags::NO_SNIFF);
        let html3 = dom3.serialize(p3.doc, false).unwrap();
        assert!(html3.contains("<desc>X</desc>"), "got: {html3}");
    }

    #[test]
    fn scoped_end_tags_list_items_deep_clamp_and_silent_attrs() {
        // `</td>` must not pop across inner `<table>`.
        let (dom, parser) = parse_doc(b"<table><tr><td><table></td>X", parser_flags::NO_SNIFF);
        let html = dom.serialize(parser.doc, false).unwrap();
        assert!(html.contains("<td>X<table></table></td>"), "got: {html}");

        // `</button>` must not pop `<table>`.
        let (dom2, p2) = parse_doc(b"<button><table><tr><td></button>X", parser_flags::NO_SNIFF);
        let html2 = dom2.serialize(p2.doc, false).unwrap();
        assert!(html2.contains("<td>X</td>"), "got: {html2}");

        // `<li>` start tag stops at `<blockquote>`.
        let (dom3, p3) = parse_doc(b"<ul><li><blockquote><li>X", parser_flags::NO_SNIFF);
        let html3 = dom3.serialize(p3.doc, false).unwrap();
        assert!(
            html3.contains("<blockquote><li>X</li></blockquote>"),
            "got: {html3}"
        );

        // Attributes set on detached elements emit zero observer attribute records
        // and zero bogus custom-element attribute reactions.
        let mut dom4 = Dom::default();
        let mut p4 = Parser::new(&mut dom4, "", parser_flags::NO_SNIFF).expect("p4");
        dom4.set_watch(p4.doc, true).unwrap();
        p4.input
            .extend_from_slice(b"<x-card id=\"a\" data-v=\"1\"></x-card>");
        p4.eof = true;
        assert_eq!(p4.run(&mut dom4, false), Ok(FeedStatus::Done));
        assert!(
            dom4.observers[&p4.doc]
                .iter()
                .all(|rec| rec.attribute.is_none())
        );
        // Only the single connected reaction for `<x-card>` on insert, zero attribute reactions.
        assert_eq!(dom4.reactions.len(), 1);

        // Deep nesting (> 512) clamps cleanly without aborting parse.
        let deep = "<div>".repeat(550);
        let (_, _) = parse_doc(deep.as_bytes(), parser_flags::NO_SNIFF);
    }

    #[test]
    fn quirks_tables_and_unknown_meta_encoding_ignored() {
        let (_, p1) = parse_doc(
            br#"<!DOCTYPE html PUBLIC "-//IETF//DTD HTML 2.0//EN"><p>x</p>"#,
            parser_flags::NO_SNIFF,
        );
        assert_eq!(p1.quirks, QuirksMode::Quirks);

        let (_, p2) = parse_doc(
            br#"<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"><p>x</p>"#,
            parser_flags::NO_SNIFF,
        );
        assert_eq!(p2.quirks, QuirksMode::LimitedQuirks);

        let (_, p3) = parse_doc(
            br#"<!DOCTYPE html PUBLIC "-//w3c//dtd html 4.01 transitional//en"><p>x</p>"#,
            parser_flags::NO_SNIFF,
        );
        assert_eq!(p3.quirks, QuirksMode::Quirks);

        // Unknown `<meta charset="bogus">` and `"unicode"` must NOT trigger transcode.
        let (_, p4) = parse_doc(
            b"<meta charset=\"bogus\"><meta charset=\"unicode\"><p>ok</p>",
            0,
        );
        assert!(p4.encoding.is_empty());
    }
}
