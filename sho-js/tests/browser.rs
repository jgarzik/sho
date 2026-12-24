//! End-to-end Browser Web Platform integration tests running `shomado_js.wasm`
//! (`--features browser`) directly linked to `shomado_dom.wasm`,
//! `shomado_html.wasm`, `shomado_css.wasm`, `shomado_unicode.wasm`, and
//! `shomado_regexp.wasm` inside a single `shoken::Kernel` domain.

mod common;

#[test]
fn browser_dom_crud_wrappers_inner_html_classlist_and_dataset() {
    let replies = common::eval_browser_batch(
        &[("url", "https://example.test/page")],
        &[r##"
            const root = document.createElement("div");
            root.id = "app";
            root.classList.add("card", "active");
            root.dataset.userId = "42";
            document.body.appendChild(root);

            root.innerHTML = `<span class="label">Hello</span><button id="go">Go</button>`;
            root.insertAdjacentHTML("beforeend", `<em data-role="badge">New</em>`);

            // Wrapper identity: querying the same node must return identical JS object.
            const q1 = document.getElementById("app");
            const q2 = document.querySelector("#app.card.active");
            const sameIdentity = (q1 === root) && (q2 === root);

            const label = root.querySelector(".label");
            const btn = document.getElementById("go");
            const badge = root.querySelector("[data-role=badge]");

            root.classList.toggle("active");
            JSON.stringify({
                sameIdentity,
                tag: root.tagName,
                userId: root.dataset.userId,
                dataAttr: root.getAttribute("data-user-id"),
                classes: root.className,
                hasActive: root.classList.contains("active"),
                labelText: label.textContent,
                closestCard: btn.closest(".card") === root,
                matchesBtn: btn.matches("div#app > button#go"),
                badgeText: badge.textContent,
                childCount: root.childElementCount,
                outer: btn.outerHTML,
            });
        "##],
    );
    assert_eq!(
        replies[0],
        r#"{"sameIdentity":true,"tag":"DIV","userId":"42","dataAttr":"42","classes":"card","hasActive":false,"labelText":"Hello","closestCard":true,"matchesBtn":true,"badgeText":"New","childCount":3,"outer":"<button id=\"go\">Go</button>"}"#
    );
}

#[test]
fn browser_events_capture_target_bubble_stop_and_click() {
    let replies = common::eval_browser_batch(
        &[("url", "https://example.test/events")],
        &[r#"
            document.body.innerHTML = `<section id="outer"><div id="inner"><button id="btn">Tap</button></div></section>`;
            const outer = document.getElementById("outer");
            const inner = document.getElementById("inner");
            const btn = document.getElementById("btn");

            const log = [];
            window.addEventListener("click", (e) => log.push("win-cap:" + e.eventPhase), true);
            outer.addEventListener("click", (e) => log.push("outer-cap:" + e.eventPhase), true);
            inner.addEventListener("click", (e) => log.push("inner-cap:" + e.eventPhase), true);
            btn.addEventListener("click", (e) => log.push("btn-at:" + e.eventPhase + ":" + (e.target === btn)));
            inner.addEventListener("click", (e) => log.push("inner-bub:" + e.eventPhase));
            outer.addEventListener("click", (e) => {
                log.push("outer-bub:" + e.eventPhase);
                e.preventDefault();
            });
            window.addEventListener("click", (e) => log.push("win-bub:" + e.eventPhase));

            btn.click();

            // Verify stopPropagation halts bubbling.
            const stopLog = [];
            inner.addEventListener("ping", (e) => { stopLog.push("inner"); e.stopPropagation(); });
            outer.addEventListener("ping", () => stopLog.push("outer"));
            const ce = new CustomEvent("ping", { bubbles: true, cancelable: true, detail: { ok: 1 } });
            btn.dispatchEvent(ce);

            JSON.stringify({ log, stopLog, detail: ce.detail });
        "#],
    );
    assert_eq!(
        replies[0],
        r#"{"log":["win-cap:1","outer-cap:1","inner-cap:1","btn-at:2:true","inner-bub:3","outer-bub:3","win-bub:3"],"stopLog":["inner"],"detail":{"ok":1}}"#
    );
}

#[test]
fn browser_css_cascade_inline_style_and_computed_style() {
    let replies = common::eval_browser_batch(
        &[("url", "https://example.test/css")],
        &[r#"
            __websho.loadHtml(`<!doctype html>
                <html>
                <head>
                    <style>
                        .box { color: rgb(10, 20, 30); display: flex; }
                        #hero.box { color: rgb(255, 0, 0); }
                    </style>
                </head>
                <body>
                    <div id="hero" class="box">Hero</div>
                    <span id="plain" style="color: rgb(0, 128, 0)">Plain</span>
                </body>
                </html>`, "https://example.test/css");

            const hero = document.getElementById("hero");
            const plain = document.getElementById("plain");
            const beforeHeroColor = getComputedStyle(hero).color;
            const beforeHeroDisplay = getComputedStyle(hero).display;
            const plainColor = getComputedStyle(plain).color;

            hero.style.color = "rgb(0, 0, 255)";
            const afterHeroColor = getComputedStyle(hero).color;

            JSON.stringify({
                beforeHeroColor,
                beforeHeroDisplay,
                plainColor,
                afterHeroColor,
            });
        "#],
    );
    assert_eq!(
        replies[0],
        r#"{"beforeHeroColor":"rgb(255, 0, 0)","beforeHeroDisplay":"flex","plainColor":"rgb(0, 128, 0)","afterHeroColor":"rgb(0, 0, 255)"}"#
    );
}

#[test]
fn browser_mutation_observer_dom_parser_storage_history_and_url() {
    let replies = common::eval_browser_batch(
        &[("url", "https://example.test/start?a=1#top")],
        &[
            r#"
            const observed = [];
            const mo = new MutationObserver((records) => {
                for (const r of records) {
                    observed.push({
                        type: r.type,
                        attr: r.attributeName,
                        old: r.oldValue,
                        added: r.addedNodes.length,
                    });
                }
            });
            mo.observe(document.body, {
                childList: true,
                attributes: true,
                attributeOldValue: true,
                subtree: true,
            });

            const el = document.createElement("p");
            document.body.appendChild(el);
            el.setAttribute("data-v", "1");
            el.setAttribute("data-v", "2");

            // Drain via takeRecords + test microtask checkpoint delivery.
            const direct = mo.takeRecords();
            el.setAttribute("data-v", "3");

            Promise.resolve().then(() => {
                // Microtask checkpoint flushes observer callback.
            });

            const parsed = new DOMParser().parseFromString("<main><h1>Title</h1></main>", "text/html");
            localStorage.setItem("theme", "dark");
            sessionStorage.setItem("step", "2");
            document.cookie = "sid=abc123; Path=/";
            history.pushState({ page: 2 }, "", "/next?b=2");
            console.log("hello", 123);

            const u = new URL("../other?x=9", location.href);
            JSON.stringify({
                directCount: direct.length,
                parsedH1: parsed.querySelector("h1").textContent,
                theme: localStorage.getItem("theme"),
                step: sessionStorage.getItem("step"),
                cookie: document.cookie,
                locPath: location.pathname,
                locSearch: location.search,
                histState: history.state,
                resolved: u.href,
                logs: JSON.parse(__websho.getConsoleLogs()),
            });
        "#,
            r#"JSON.stringify(observed)"#,
        ],
    );
    assert_eq!(
        replies[0],
        r#"{"directCount":3,"parsedH1":"Title","theme":"dark","step":"2","cookie":"sid=abc123","locPath":"/next","locSearch":"?b=2","histState":{"page":2},"resolved":"https://example.test/other?x=9","logs":[{"level":"log","message":"hello 123"}]}"#
    );
    assert_eq!(
        replies[1],
        r#"[{"type":"attributes","attr":"data-v","old":"2","added":0}]"#
    );
}

#[test]
fn browser_live_script_document_write_lifecycle_and_error_resilience() {
    let replies = common::eval_browser_batch(
        &[("url", "https://example.test/live")],
        &[r##"
            const events = [];
            window.addEventListener("DOMContentLoaded", () => events.push("dcl:" + document.readyState));
            window.addEventListener("load", () => events.push("load:" + document.readyState));
            window.addEventListener("error", (e) => events.push("err:" + e.message));

            __websho.loadHtml(`<!doctype html>
                <html>
                <head><title>Initial</title></head>
                <body>
                    <div id="a">A</div>
                    <script>
                        events.push("s1:" + (document.currentScript && document.currentScript.tagName));
                        document.write('<p id="gen">Written</p>');
                        document.writeln('<span id="gen2">Line</span>');
                    </script>
                    <script type="application/json">{"ignored": true}</script>
                    <script>
                        throw new Error("boom");
                    </script>
                    <script>
                        events.push("s2:" + document.getElementById("gen").textContent + ":" + document.getElementById("gen2").textContent);
                        document.title = "Updated";
                    </script>
                    <div id="after">After</div>
                </body>
                </html>`, "https://example.test/live");

            JSON.stringify({
                events,
                title: document.title,
                readyState: document.readyState,
                after: document.getElementById("after").textContent,
                gen: document.getElementById("gen").textContent,
                gen2: document.getElementById("gen2").textContent,
                currentScriptAfter: document.currentScript,
            });
        "##],
    );
    assert_eq!(
        replies[0],
        r#"{"events":["s1:SCRIPT","err:boom","s2:Written:Line","dcl:interactive","load:complete"],"title":"Updated","readyState":"complete","after":"After","gen":"Written","gen2":"Line","currentScriptAfter":null}"#
    );
}

#[test]
fn html5lib_scripted_tree_construction_fixtures_pass() {
    use std::process::Command;

    let script = common::repo_root().join("tests/document/cases.py");
    let out = Command::new("python3")
        .arg(&script)
        .arg("scripted")
        .output()
        .expect("run tests/document/cases.py scripted");
    assert!(
        out.status.success(),
        "cases.py scripted failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Parse framed 4-tuples: (name, meta, input_html, expected_tree)
    let raw = out.stdout;
    let mut off = 0usize;
    let mut read_str = || -> Option<String> {
        let hdr = raw.get(off..off + 4)?;
        let len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        off += 4;
        let bytes = raw.get(off..off + len)?;
        off += len;
        Some(String::from_utf8(bytes.to_vec()).expect("utf8"))
    };

    let mut cases = Vec::new();
    while let (Some(name), Some(meta), Some(input), Some(expected)) =
        (read_str(), read_str(), read_str(), read_str())
    {
        cases.push((name, meta, input, expected));
    }
    assert!(
        cases.len() >= 6,
        "expected at least 6 upstream scripted_*.dat cases, got {}",
        cases.len()
    );

    let mut scripts = Vec::with_capacity(cases.len());
    for (_name, _meta, input, _expected) in &cases {
        let escaped = serde_json_escape(input);
        scripts.push(format!(
            "__websho.loadHtml({escaped}, 'https://html5lib.test/'); __websho.getTestTree();"
        ));
    }
    let script_refs: Vec<&str> = scripts.iter().map(String::as_str).collect();
    let replies = common::eval_browser_batch(&[("url", "https://html5lib.test/")], &script_refs);

    let mut failures = Vec::new();
    for ((name, _meta, _input, expected), got) in cases.iter().zip(replies.iter()) {
        let got_trimmed = got.trim_end_matches('\n');
        let exp_trimmed = expected.trim_end_matches('\n');
        if got_trimmed != exp_trimmed {
            failures.push(format!(
                "=== {name} ===\nEXPECTED:\n{exp_trimmed}\nGOT:\n{got_trimmed}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "html5lib scripted_*.dat failures ({}/{}):\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n\n")
    );
}

fn serde_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[test]
fn browser_meta_charset_listener_isolation_lenient_url_template_media_and_dom_reclaim() {
    let replies = common::eval_browser_batch(
        &[("url", "https://shop.test/?q=100%&name=caf%E9")],
        &[r##"
            // 1. Lenient URL parsing with malformed percent escapes.
            const qVal = new URL(location.href).searchParams.get("q");
            const badPercentOk = (qVal === "100%");

            // 2. Cross-origin history.pushState throws SecurityError.
            let pushErr = "";
            try { history.pushState({}, "", "https://other.test/steal"); }
            catch (e) { pushErr = e.name; }

            // 3. <meta charset="windows-1252">, print/alternate stylesheet filtering,
            //    and per-listener exception isolation on DOMContentLoaded / load.
            const lifecycle = [];
            window.addEventListener("DOMContentLoaded", () => {
                lifecycle.push("dcl-1");
                throw new Error("listener-boom");
            });
            window.addEventListener("DOMContentLoaded", () => lifecycle.push("dcl-2"));
            window.addEventListener("load", () => lifecycle.push("load-ok"));

            __websho.loadHtml(`<!doctype html>
                <html>
                <head>
                    <meta charset="windows-1252">
                    <title>MetaOK</title>
                    <style>nav { display: block; }</style>
                    <style media="print">nav { display: none; }</style>
                    <link rel="alternate stylesheet" href="/alt.css">
                </head>
                <body>
                    <nav id="nav">Menu</nav>
                    <template id="tpl"><b>FromParser</b></template>
                    <div id="list"></div>
                    <script>
                        setInterval(() => {}, 1000);
                        setTimeout(() => {}, 60000);
                    </script>
                </body>
                </html>`, "https://shop.test/?q=100%");

            // 4. <template> .content & innerHTML on both parsed and createElement templates.
            const parsedTpl = document.getElementById("tpl");
            const parsedTplInner = parsedTpl.innerHTML;
            const createdTpl = document.createElement("template");
            createdTpl.innerHTML = "<i>Created</i>";
            const createdHasContent = createdTpl.content !== null;
            const createdChildText = createdTpl.content.firstChild.textContent;

            // 5. Repeated innerHTML re-renders reclaim unwrapped detached nodes.
            const list = document.getElementById("list");
            for (let i = 0; i < 120; i++) {
                list.innerHTML = "<span>a</span><span>b</span><span>c</span>";
            }

            JSON.stringify({
                badPercentOk,
                pushErr,
                title: document.title,
                readyState: document.readyState,
                lifecycle,
                navDisplay: getComputedStyle(document.getElementById("nav")).display,
                parsedTplInner,
                createdHasContent,
                createdChildText,
                listChildren: list.childElementCount,
                webshoConfigurable: Object.getOwnPropertyDescriptor(window, "__websho").configurable,
            });
        "##],
    );
    assert_eq!(
        replies[0],
        r#"{"badPercentOk":true,"pushErr":"SecurityError","title":"MetaOK","readyState":"complete","lifecycle":["dcl-1","dcl-2","load-ok"],"navDisplay":"block","parsedTplInner":"<b>FromParser</b>","createdHasContent":true,"createdChildText":"Created","listChildren":3,"webshoConfigurable":false}"#
    );
}
