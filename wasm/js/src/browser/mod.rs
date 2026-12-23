//! Opt-in Browser Web Platform host (`--features browser`) wiring `wasm/js`
//! directly to `shomado_dom`, `shomado_html`, and `shomado_css`.
//!
//! Keeps `shojs` (default build without `--features browser`) completely free
//! of `"dom"`/`"html"`/`"css"` WASM imports while enabling O(1) direct WASM
//! linking inside `websho` and in-process native testing.

pub mod bindings;
pub mod bridge;
pub mod state;
pub mod visual;

use crate::browser::bindings::{
    browser_checkpoint_hook, browser_load_module, browser_resolve_module,
    create_browser_binding_object, drive_browser_event_loop,
};
use crate::browser::state::{BrowserBootConfig, BrowserState, browser_state_mut};
use crate::compiler::eval_script_source;
use crate::gc::PropertyAttrs;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsValue};

/// Embedded Browser Web Platform bootstrap script (`DOM`, `Events`, `CSS`,
/// `MutationObserver`, `DOMParser`, `URL`, `fetch`, `Storage`, `Location`,
/// `History`, `Navigator`, `console`, and live `<script>` / `document.write()`).
pub const BROWSER_PLATFORM_JS: &str = include_str!("browser.js");

/// Parses a framed `BrowserHost` boot payload and installs the browser host on `rt`.
pub fn boot_browser_host(rt: &mut Runtime, payload: &[u8]) -> JsResult<()> {
    install_browser_host(rt, BrowserBootConfig::parse_framed(payload))
}

/// Installs [`BrowserState`], native DOM/HTML/CSS bindings, microtask
/// checkpoint hook, and Browser Web Platform globals on `rt`.
pub fn install_browser_host(rt: &mut Runtime, boot: BrowserBootConfig) -> JsResult<()> {
    let state = BrowserState::from_boot(boot);
    rt.set_host_state(Box::new(state));
    rt.host_hooks.on_checkpoint = Some(browser_checkpoint_hook);
    rt.host_hooks.on_drive_event_loop = Some(drive_browser_event_loop);
    rt.host_hooks.on_resolve_module = Some(browser_resolve_module);
    rt.host_hooks.on_load_module = Some(browser_load_module);

    let global_obj = rt.global_obj;
    let global_val = JsValue::from_object(global_obj);
    for alias in ["window", "self"] {
        let sym = rt.interner.intern(alias);
        rt.define_own_data_property(global_obj, sym, global_val, PropertyAttrs::DATA_DEFAULT);
    }

    let binding = create_browser_binding_object(rt)?;
    if let Some(st) = browser_state_mut(rt) {
        st.set_root("window", global_val);
        st.set_root("binding", binding);
    }

    let mut rt = rt.shadow_scope();
    rt.root(binding)?;
    let init_fn = eval_script_source(&mut rt, BROWSER_PLATFORM_JS, false)?;
    rt.root(init_fn)?;
    rt.call_value(init_fn, JsValue::UNDEFINED, &[binding])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::browser::BROWSER_PLATFORM_JS;
    use crate::browser::bindings::{create_browser_binding_object, test_dom_create_and_wrap};
    use crate::browser::bridge::{
        DocEngine, GetKey, Namespace, NodeKind, ReadKey, css_origin, html_feed_flags,
        html_feed_status, html_parser_flags,
    };
    use crate::browser::state::{
        BrowserBootConfig, BrowserState, browser_state, browser_state_mut,
    };
    use crate::compiler::compile_program_to_wasm;
    use crate::parser::parse_program;
    use crate::runtime::Runtime;

    #[test]
    fn browser_platform_js_parses_and_compiles_to_valid_wasm() {
        let mut rt = Runtime::new();
        let prog = parse_program(BROWSER_PLATFORM_JS, false)
            .unwrap_or_else(|e| panic!("browser.js parse failed: {e}"));
        let compiled = compile_program_to_wasm(&mut rt, 0, &prog)
            .unwrap_or_else(|e| panic!("browser.js compile failed: {e}"));
        assert!(compiled.wasm.starts_with(b"\0asm\x01\x00\x00\x00"));
        assert!(compiled.wasm.len() > 256);
    }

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
    fn browser_state_and_bindings_survive_gc_stress() {
        let mut rt = Runtime::new();
        let cfg = BrowserBootConfig {
            url: "https://example.test/app".to_owned(),
            origin: "https://example.test".to_owned(),
            ..BrowserBootConfig::default()
        };
        rt.set_host_state(Box::new(BrowserState::from_boot(cfg)));
        let binding = create_browser_binding_object(&mut rt).expect("binding object");
        browser_state_mut(&mut rt)
            .expect("browser state")
            .set_root("binding", binding);

        let doc_id = browser_state_mut(&mut rt)
            .expect("browser state")
            .doc_engine
            .create(NodeKind::Document, Namespace::None, "")
            .expect("create doc");
        let node_id = test_dom_create_and_wrap(&mut rt, "section").expect("domCreate");
        assert!(node_id > 0);
        // Attach node_id to doc so it is connected and stays strongly rooted.
        browser_state_mut(&mut rt)
            .expect("browser state")
            .doc_engine
            .insert(doc_id, node_id, 0)
            .expect("attach connected node");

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
            .set_wrapper(node_id, obj_val);
        rt.shadow.pop_to(saved_sp);

        rt.gc_collect();
        rt.gc_collect();

        let wrapped = browser_state(&rt)
            .expect("browser state")
            .wrapper(node_id)
            .expect("connected wrapper preserved");
        assert_eq!(wrapped.0, obj_val.0);
        let read_back = rt.get_property_sym(wrapped, sym).expect("get tag");
        assert_eq!(rt.format_display(read_back), "preserved");

        // Detach node_id with no JS reference -> GC weak sweep reclaims wrapper AND DOM node!
        let live_before = browser_state(&rt)
            .expect("browser state")
            .doc_engine
            .live_count();
        browser_state_mut(&mut rt)
            .expect("browser state")
            .doc_engine
            .remove(node_id)
            .expect("detach node");
        rt.gc_collect();
        assert!(
            browser_state(&rt)
                .expect("browser state")
                .wrapper(node_id)
                .is_none(),
            "detached unreachable wrapper must be swept"
        );
        assert!(
            browser_state(&rt)
                .expect("browser state")
                .doc_engine
                .live_count()
                < live_before,
            "detached unreachable DOM node must be freed on GC"
        );
    }
}
