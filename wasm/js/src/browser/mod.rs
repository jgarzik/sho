//! Opt-in Browser Web Platform host (`--features browser`) wiring `wasm/js`
//! directly to `shomado_dom`, `shomado_html`, and `shomado_css`.
//!
//! Keeps `shojs` (default build without `--features browser`) completely free
//! of `"dom"`/`"html"`/`"css"` WASM imports while enabling O(1) direct WASM
//! linking inside `websho` and in-process native testing.

pub mod bridge;
pub mod state;

use crate::browser::state::{BrowserBootConfig, BrowserState, browser_state_mut};
use crate::gc::PropertyAttrs;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue};

/// Parses a framed `BrowserHost` boot payload and installs the browser host on `rt`.
pub fn boot_browser_host(rt: &mut Runtime, payload: &[u8]) -> JsResult<()> {
    install_browser_host(rt, BrowserBootConfig::parse_framed(payload))
}

/// Installs [`BrowserState`] and core browser globals on `rt`.
pub fn install_browser_host(rt: &mut Runtime, boot: BrowserBootConfig) -> JsResult<()> {
    let state = BrowserState::from_boot(boot);
    rt.set_host_state(Box::new(state));

    let global_obj = rt.global_obj;
    let global_val = JsValue::from_object(global_obj);
    for alias in ["window", "self"] {
        let sym = rt.interner.intern(alias);
        rt.define_own_data_property(global_obj, sym, global_val, PropertyAttrs::DATA_DEFAULT);
    }

    if let Some(st) = browser_state_mut(rt) {
        st.set_root("window", global_val);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::browser::bridge::{
        DocEngine, GetKey, Namespace, NodeKind, ReadKey, css_origin, html_feed_flags,
        html_feed_status, html_parser_flags,
    };
    use crate::browser::install_browser_host;
    use crate::browser::state::{BrowserBootConfig, browser_state, browser_state_mut};
    use crate::runtime::Runtime;

    #[test]
    fn doc_engine_dom_html_script_pause_and_css_round_trip() {
        let mut eng = DocEngine::default();
        let doc = eng
            .html_begin("", html_parser_flags::SCRIPTING)
            .expect("html_begin");
        let html = b"<!doctype html><html><head><style>.hi { color: red; }</style></head><body><script>document.write('<p id=gen class=hi>hi</p>')</script><div id=after>ok</div></body></html>";
        let status = eng
            .html_feed(doc, html, html_feed_flags::EOF)
            .expect("first feed");
        assert_eq!(status, html_feed_status::PAUSED);

        let script_node = eng.html_info_pause(doc).expect("pause node");
        assert!(script_node > 0);
        assert_eq!(
            eng.read(script_node, ReadKey::NAME).as_deref(),
            Ok("script")
        );

        // Re-entrant document.write inserts markup ahead of pending input.
        let status2 = eng
            .html_feed(
                doc,
                b"<p id=gen class=hi>hello</p>",
                html_feed_flags::DOCUMENT_WRITE,
            )
            .expect("doc write feed");
        assert_eq!(status2, html_feed_status::DONE);
        eng.html_free(doc).expect("html_free");

        let serialized = eng.read(doc, ReadKey::HTML).expect("serialize");
        assert!(serialized.contains("<p id=\"gen\" class=\"hi\">hello</p>"));
        assert!(serialized.contains("<div id=\"after\">ok</div>"));

        // Walk to <p id="gen"> and verify CSS selector matching + computed style.
        let html_el = eng.get(doc, GetKey::LastChild).expect("html el");
        let body_el = eng.get(html_el, GetKey::LastChild).expect("body el");
        let mut cur = eng.get(body_el, GetKey::FirstChild).expect("body first");
        let mut gen_p = 0;
        while cur != 0 {
            if eng.read_attr(cur, "id").expect("attr").as_deref() == Some("gen") {
                gen_p = cur;
                break;
            }
            cur = eng.get(cur, GetKey::NextSibling).expect("next");
        }
        assert!(gen_p > 0);
        assert!(
            eng.css_matches("body > p#gen.hi", gen_p, doc)
                .expect("matches")
        );
        assert!(!eng.css_matches("div#gen", gen_p, doc).expect("non-match"));

        let master = eng.css_parse("").expect("master sheet");
        let author = eng
            .css_parse(".hi { color: rgb(255, 0, 0); }")
            .expect("author");
        eng.css_adopt(master, author, css_origin::AUTHOR)
            .expect("adopt");
        eng.css_set_env(master, doc, 1280, 1280).expect("set env");
        let color = eng.css_get(master, gen_p, "color").expect("css_get");
        assert_eq!(color, "rgb(255, 0, 0)");

        // Mutation observer records + event path work over DocEngine.
        eng.watch(body_el, true).expect("watch");
        let span = eng
            .create(NodeKind::Element, Namespace::Html, "span")
            .expect("create span");
        eng.insert(body_el, span, 0).expect("insert span");
        let records = eng.poll_records(body_el).expect("poll records");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].added, vec![span]);

        let path = eng.event_path(span, true).expect("event path");
        assert!(path.len() >= 4);
        assert_eq!(path[0], (span, span));
        assert_eq!(path.last().copied(), Some((doc, span)));
    }

    #[test]
    fn browser_state_preserves_dom_wrappers_across_gc() {
        let mut rt = Runtime::new();
        let cfg = BrowserBootConfig {
            url: "https://example.test/app".to_owned(),
            origin: "https://example.test".to_owned(),
            ..BrowserBootConfig::default()
        };
        install_browser_host(&mut rt, cfg).expect("install browser host");

        let obj_val = rt.alloc_ordinary_object();
        let saved_sp = rt.shadow.sp();
        rt.root_push(obj_val).expect("root push");
        let obj_ref = obj_val.as_object_ref().expect("object ref");
        let sym = rt.interner.intern("tag");
        let val_str = rt.alloc_string("preserved");
        rt.define_own_data_property(
            obj_ref,
            sym,
            val_str,
            crate::gc::PropertyAttrs::DATA_DEFAULT,
        );

        browser_state_mut(&mut rt)
            .expect("browser state")
            .set_wrapper(42, obj_val);
        rt.shadow.pop_to(saved_sp);

        // Trigger explicit GC cycles; wrapper must stay live via HostState::trace_roots.
        rt.gc_collect();
        rt.gc_collect();

        let wrapped = browser_state(&rt)
            .expect("browser state")
            .wrapper(42)
            .expect("wrapper 42");
        assert_eq!(wrapped.0, obj_val.0);
        let read_back = rt.get_property_sym(wrapped, sym).expect("get tag");
        assert_eq!(rt.format_display(read_back), "preserved");
    }
}
