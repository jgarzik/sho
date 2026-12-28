//! End-to-end integration tests for `websho`:
//! - Local HTTP/1.1 test server with external `<link rel="stylesheet">`,
//!   external `<script src>`, `defer` scripts, `Set-Cookie` (`HttpOnly` +
//!   non-`HttpOnly`), `fetch()` with cookies, interactive `click()`,
//!   `localStorage`, and `console.log` capture.
//! - Default-deny sandbox enforcement (`file://` blocked by default, opt-in
//!   `--allow-file`, `--fuel` cap on infinite loops, `--timeout-ms` cap).
//! - Live RFC 6455 WebSocket + Protobuf v1 (`websho.v1`) remote control
//!   session including real-time streamed `ConsoleEvent` frames.
//! - One-shot `websho` CLI binary tests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use base64ct::{Base64, Encoding};
use prost::Message;
use websho::compositor::{BG_WHITE, Compositor, SCALE_ONE, decode_image_isolated};
use websho::page::{BrowserConfig, BrowserPage, ScreenshotOptions};
use websho::protocol::{
    BrowserEnvelope, BrowserRequest, ClickReq, CloseReq, EvalReq, GetComputedStyleReq,
    GetCookiesReq, GetHtmlReq, GetStorageReq, NavigateReq, QuerySelectorReq, ScreenshotReq,
    browser_envelope, browser_event, browser_request, browser_response,
};
use websho::ws_server::{
    WS_OP_BINARY, WS_OP_CONT, WS_OP_PING, WS_OP_PONG, WsAuthConfig, WsControlServer,
    compute_ws_accept, read_ws_message, write_ws_frame, write_ws_frame_ex,
};

/// Minimal single-test local HTTP/1.1 server serving HTML, CSS, JS, and API routes.
struct TestHttpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl TestHttpServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test HTTP server");
        listener
            .set_nonblocking(true)
            .expect("set_nonblocking listener");
        let addr = listener.local_addr().expect("local addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        serve_http_connection(&mut stream);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            stop,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for TestHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn serve_http_connection(stream: &mut TcpStream) {
    let mut buf = [0u8; 8192];
    let Ok(n) = stream.read(&mut buf) else {
        return;
    };
    if n == 0 {
        return;
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let path = first_line.split_whitespace().nth(1).unwrap_or("/");
    let cookie_hdr = req
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case("cookie")
                .then(|| v.trim().to_owned())
        })
        .unwrap_or_default();

    let (status, content_type, extra_headers, body) = match path {
        "/" => (
            "200 OK",
            "text/html; charset=utf-8",
            "Set-Cookie: sid=secret123; HttpOnly; Path=/\r\nSet-Cookie: theme=ocean; Path=/\r\n",
            r#"<!doctype html>
<html>
<head>
  <title>WebSho Demo</title>
  <link rel="stylesheet" href="/style.css">
  <script src="/deferred.js" defer></script>
</head>
<body>
  <h1 id="title">WebSho</h1>
  <div id="count">0</div>
  <button id="inc">Increment</button>
  <div id="order"></div>
  <script src="/app.js"></script>
</body>
</html>"#
                .to_owned(),
        ),
        "/style.css" => (
            "200 OK",
            "text/css",
            "",
            "#title { color: rgb(12, 34, 56); }\n".to_owned(),
        ),
        "/app.js" => (
            "200 OK",
            "application/javascript",
            "",
            r#"
window.__order = ["app"];
let count = 0;
document.getElementById("inc").addEventListener("click", () => {
    count += 1;
    document.getElementById("count").textContent = String(count);
    console.log("clicked:" + count);
});
localStorage.setItem("booted", "yes");
console.log("app ready");
"#
            .to_owned(),
        ),
        "/deferred.js" => (
            "200 OK",
            "application/javascript",
            "",
            r#"
window.__order.push("defer");
document.getElementById("order").textContent = window.__order.join(",");
"#
            .to_owned(),
        ),
        "/api/whoami" => (
            "200 OK",
            "application/json",
            "",
            format!("{{\"cookie\":\"{cookie_hdr}\"}}"),
        ),
        "/upload.txt" => (
            "200 OK",
            "text/plain; charset=utf-8",
            "X-Content-Type-Options: nosniff\r\n",
            "<script>window.__xss = 1;</script>plain upload".to_owned(),
        ),
        "/binary.bin" => {
            let raw = [0x89u8, 0x50, 0x4E, 0x47, 0xFF, 0x00];
            let hdr = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: application/octet-stream\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                raw.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&raw);
            let _ = stream.flush();
            return;
        }
        "/latin1.html" => {
            let body_bytes = b"<!doctype html><html><body><p id=lat>caf\xe9</p></body></html>";
            let hdr = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: text/html; charset=iso-8859-1\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body_bytes.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(body_bytes);
            let _ = stream.flush();
            return;
        }
        "/mod-page" => (
            "200 OK",
            "text/html; charset=utf-8",
            "",
            r#"<!doctype html>
<html>
<head>
  <script type="module" src="/mod-entry.js"></script>
</head>
<body><div id="mod-out">init</div></body>
</html>"#
                .to_owned(),
        ),
        "/mod-entry.js" => (
            "200 OK",
            "application/javascript",
            "",
            r#"import { greeting } from "./mod-dep.js";
document.getElementById("mod-out").textContent = greeting;
"#
                .to_owned(),
        ),
        "/mod-dep.js" => (
            "200 OK",
            "application/javascript",
            "",
            "export const greeting = 'esm-ok';\n".to_owned(),
        ),
        "/redirect-me" => (
            "200 OK",
            "text/html; charset=utf-8",
            "",
            r#"<!doctype html><html><head><title>Before</title></head><body><script>window.location = "/landed";</script></body></html>"#
                .to_owned(),
        ),
        "/landed" => (
            "200 OK",
            "text/html; charset=utf-8",
            "",
            r#"<!doctype html><html><head><title>Landed</title></head><body><p id="dst">arrived</p></body></html>"#
                .to_owned(),
        ),
        _ => ("404 Not Found", "text/plain", "", "not found".to_owned()),
    };

    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         {extra_headers}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

#[test]
fn browser_page_fetches_external_assets_cookies_fetch_api_and_click() {
    let srv = TestHttpServer::start();
    let mut page = BrowserPage::new(BrowserConfig::default()).expect("spawn BrowserPage");

    let nav = page
        .navigate(&format!("{}/", srv.base_url()))
        .expect("navigate");
    assert_eq!(nav.status, 200);
    assert_eq!(nav.title, "WebSho Demo");

    // External stylesheet applied via <link rel="stylesheet">.
    assert_eq!(
        page.get_computed_style("#title", "color")
            .expect("computed color"),
        "rgb(12, 34, 56)"
    );

    // Classic external script ran before deferred script.
    assert_eq!(
        page.eval("document.getElementById('order').textContent")
            .expect("order"),
        "app,defer"
    );

    // HttpOnly cookie is hidden from document.cookie, visible to fetch('/api/whoami')!
    assert_eq!(page.get_cookies().expect("document.cookie"), "theme=ocean");
    let fetch_res = page
        .eval("let out = ''; fetch('/api/whoami').then(r => r.json()).then(d => { out = d.cookie; }); undefined;")
        .expect("start fetch");
    assert_eq!(fetch_res, "undefined");
    let echoed_cookie = page.eval("out").expect("read fetch cookie");
    assert!(
        echoed_cookie.contains("sid=secret123") && echoed_cookie.contains("theme=ocean"),
        "expected HttpOnly + normal cookie in fetch, got: {echoed_cookie}"
    );

    // Interactive click triggers event listener + DOM update + console capture.
    assert!(page.click("#inc").expect("click 1"));
    assert!(page.click("#inc").expect("click 2"));
    assert_eq!(
        page.eval("document.getElementById('count').textContent")
            .expect("count"),
        "2"
    );
    assert_eq!(
        page.get_local_storage().expect("localStorage"),
        r#"{"booted":"yes"}"#
    );

    let logs = page.console_logs();
    assert!(
        logs.iter()
            .any(|(lvl, msg)| lvl == "log" && msg == "app ready"),
        "missing app ready log: {logs:?}"
    );
    assert!(
        logs.iter()
            .any(|(lvl, msg)| lvl == "log" && msg == "clicked:2"),
        "missing clicked:2 log: {logs:?}"
    );
    page.close();
}

#[test]
fn sandbox_default_deny_file_urls_opt_in_file_and_fuel_cap() {
    // 1. Default-deny blocks file:// URLs.
    let mut page = BrowserPage::new(BrowserConfig::default()).expect("spawn page");
    let err = page
        .navigate("file:///etc/hosts")
        .expect_err("file:// must be blocked by default");
    assert!(err.contains("--allow-file"), "unexpected error: {err}");
    page.close();

    // 2. Opt-in allow_file permits loading a local HTML fixture.
    let tmp_path = std::env::temp_dir().join(format!("websho_test_{}.html", std::process::id()));
    std::fs::write(
        &tmp_path,
        "<!doctype html><html><head><title>Local</title></head><body><p id=p>FileOK</p></body></html>",
    )
    .expect("write temp html");
    let file_url = format!("file://{}", tmp_path.display());

    let mut file_page = BrowserPage::new(BrowserConfig {
        allow_file: true,
        ..BrowserConfig::default()
    })
    .expect("spawn allow_file page");
    let nav = file_page.navigate(&file_url).expect("navigate file://");
    assert_eq!(nav.title, "Local");
    assert_eq!(
        file_page
            .eval("document.getElementById('p').textContent")
            .expect("read p"),
        "FileOK"
    );
    file_page.close();
    let _ = std::fs::remove_file(&tmp_path);

    // 3. Fuel budget stops an infinite JS loop deterministically.
    let mut fuel_page = BrowserPage::new(BrowserConfig {
        fuel: Some(50_000_000),
        timeout_ms: 5_000,
        ..BrowserConfig::default()
    })
    .expect("spawn fuel page");
    let loop_err = fuel_page
        .eval("while (true) {}")
        .expect_err("infinite loop must trap OutOfFuel");
    assert!(
        loop_err.contains("OutOfFuel") || loop_err.contains("terminated"),
        "unexpected fuel error: {loop_err}"
    );

    // 4. Jailed renderer child enforces holistic confinement + seccomp-bpf:
    //    `openat("/etc/passwd")`, `socket(AF_INET, ...)`, non-thread `fork`,
    //    and `fcntl(F_DUPFD_CLOEXEC)` all fail with EPERM, inherited env is
    //    empty, `PR_SET_DUMPABLE == 0`, `RLIMIT_CORE == 0`, `RLIMIT_FSIZE == 0`,
    //    and IPC runs over sealed `memfd` SPSC rings.
    let mut jail_page = BrowserPage::new(BrowserConfig::default()).expect("spawn jailed page");
    let probe = jail_page
        .probe_renderer_sandbox()
        .expect("probe renderer seccomp sandbox");
    for required in [
        "openat=EPERM",
        "socket=EPERM",
        "fork=EPERM",
        "fcntl_dup=EPERM",
        "env=0",
        "dumpable=0",
        "rlimit_core=0",
        "rlimit_fsize=0",
        "ipc=memfd_ring",
        "dumpable_disabled=1",
        "nnp=1",
        "rlimits=1",
        "seccomp=1",
    ] {
        assert!(
            probe.contains(required),
            "missing `{required}` in renderer sandbox probe: {probe}"
        );
    }

    // 5. Broker-owned read-only SharedCodeMemfd transferred via SCM_RIGHTS:
    //    trusted parent precompiles & seals a WASM module; jailed renderer
    //    verifies F_SEAL_* (via allowed `fcntl(F_GET_SEALS)`), proves
    //    `write()` and `mprotect(PROT_READ|PROT_WRITE)` are denied by the
    //    kernel, runs `verify_x64_v3`, and executes `add(19, 23) == 42`.
    let wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f,
        0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00,
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
    ];
    jail_page
        .broker_code_cache()
        .precompile_wasm(wasm)
        .expect("broker precompile wasm into SharedCodeMemfd");
    let code_probe = jail_page
        .probe_shared_code_cache(wasm)
        .expect("renderer shared code cache probe");
    assert_eq!(
        code_probe, "shared_hit=1,write_denied=1,mprotect_rw_denied=1,sum=42",
        "unexpected shared code probe output: {code_probe}"
    );
    jail_page.close();

    // 6. `--strict-sandbox` fails closed when host restricts unprivileged userns
    //    (e.g. Ubuntu 24.04 AppArmor), or succeeds with all 4 namespaces active.
    match BrowserPage::new(BrowserConfig {
        strict_sandbox: true,
        ..BrowserConfig::default()
    }) {
        Ok(mut strict_page) => {
            let sp = strict_page
                .probe_renderer_sandbox()
                .expect("strict sandbox probe");
            for ns in ["user_ns=1", "net_ns=1", "mount_ns=1", "ipc_ns=1"] {
                assert!(sp.contains(ns), "strict sandbox missing {ns}: {sp}");
            }
            strict_page.close();
        }
        Err(err) => {
            assert!(
                err.contains("strict sandbox requires namespaces"),
                "unexpected strict sandbox failure: {err}"
            );
        }
    }
}

#[test]
fn websocket_protobuf_v1_control_server_end_to_end() {
    let http_srv = TestHttpServer::start();
    let ws_srv = WsControlServer::bind("127.0.0.1:0", BrowserConfig::default())
        .expect("bind ws control server");
    let ws_addr = ws_srv.local_addr().expect("ws addr");

    let srv_thread = thread::spawn(move || {
        ws_srv.accept_one().expect("handle single ws session");
    });

    // Connect pure-Rust RFC 6455 client over TCP.
    let mut client = TcpStream::connect(ws_addr).expect("connect ws");
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set timeout");
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    let handshake = format!(
        "GET / HTTP/1.1\r\n\
         Host: {ws_addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {ws_key}\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    client
        .write_all(handshake.as_bytes())
        .expect("send upgrade");
    client.flush().expect("flush upgrade");

    let mut hdr_buf = Vec::new();
    let mut byte = [0u8; 1];
    while !hdr_buf.ends_with(b"\r\n\r\n") {
        client.read_exact(&mut byte).expect("read handshake");
        hdr_buf.push(byte[0]);
    }
    let hdr_str = String::from_utf8_lossy(&hdr_buf);
    assert!(
        hdr_str.starts_with("HTTP/1.1 101"),
        "bad upgrade: {hdr_str}"
    );
    assert!(hdr_str.contains(&compute_ws_accept(ws_key)));

    let mut console_events: Vec<(String, String)> = Vec::new();
    let mut rpc = |id: u64, cmd: browser_request::Command| -> websho::protocol::BrowserResponse {
        let req = BrowserRequest {
            id,
            command: Some(cmd),
        };
        write_ws_frame(&mut client, WS_OP_BINARY, &req.encode_to_vec(), true).expect("write req");
        loop {
            let (op, payload) = read_ws_message(&mut client, false)
                .expect("read ws msg")
                .expect("expected frame");
            assert_eq!(op, WS_OP_BINARY);
            let env = BrowserEnvelope::decode(payload.as_slice()).expect("decode envelope");
            match env.kind.expect("envelope kind") {
                browser_envelope::Kind::Event(ev) => {
                    if let Some(browser_event::Kind::Console(c)) = ev.kind {
                        console_events.push((c.level, c.message));
                    }
                }
                browser_envelope::Kind::Response(resp) => {
                    assert_eq!(resp.id, id);
                    assert!(
                        resp.error.is_empty(),
                        "RPC error on id {id}: {}",
                        resp.error
                    );
                    return resp;
                }
            }
        }
    };

    // 1. Navigate
    let nav = rpc(
        1,
        browser_request::Command::Navigate(NavigateReq {
            url: format!("{}/", http_srv.base_url()),
        }),
    );
    match nav.result {
        Some(browser_response::Result::Navigate(n)) => {
            assert_eq!(n.status, 200);
            assert_eq!(n.title, "WebSho Demo");
        }
        other => panic!("unexpected navigate resp: {other:?}"),
    }

    // 2. QuerySelector
    let qs = rpc(
        2,
        browser_request::Command::QuerySelector(QuerySelectorReq {
            selector: "#title".to_owned(),
            all: false,
        }),
    );
    match qs.result {
        Some(browser_response::Result::QuerySelector(q)) => {
            assert!(q.matches_json.contains("WebSho"));
        }
        other => panic!("unexpected qs resp: {other:?}"),
    }

    // 3. GetComputedStyle
    let style = rpc(
        3,
        browser_request::Command::GetComputedStyle(GetComputedStyleReq {
            selector: "#title".to_owned(),
            property: "color".to_owned(),
        }),
    );
    match style.result {
        Some(browser_response::Result::GetComputedStyle(s)) => {
            assert_eq!(s.value, "rgb(12, 34, 56)");
        }
        other => panic!("unexpected style resp: {other:?}"),
    }

    // 4. Click + Eval
    let clk = rpc(
        4,
        browser_request::Command::Click(ClickReq {
            selector: "#inc".to_owned(),
        }),
    );
    assert!(matches!(
        clk.result,
        Some(browser_response::Result::Click(c)) if c.clicked
    ));

    let ev = rpc(
        5,
        browser_request::Command::Eval(EvalReq {
            script: "document.getElementById('count').textContent".to_owned(),
        }),
    );
    assert!(matches!(
        ev.result,
        Some(browser_response::Result::Eval(e)) if e.value == "1"
    ));

    // 5. GetCookies + GetStorage + GetHtml
    let ck = rpc(6, browser_request::Command::GetCookies(GetCookiesReq {}));
    assert!(matches!(
        ck.result,
        Some(browser_response::Result::GetCookies(c)) if c.cookies == "theme=ocean"
    ));

    let st = rpc(7, browser_request::Command::GetStorage(GetStorageReq {}));
    assert!(matches!(
        st.result,
        Some(browser_response::Result::GetStorage(s)) if s.storage_json == r#"{"booted":"yes"}"#
    ));

    let html = rpc(
        8,
        browser_request::Command::GetHtml(GetHtmlReq {
            selector: "#count".to_owned(),
        }),
    );
    assert!(matches!(
        html.result,
        Some(browser_response::Result::GetHtml(h)) if h.html == r#"<div id="count">1</div>"#
    ));

    // 6. Close
    let _ = rpc(9, browser_request::Command::Close(CloseReq {}));

    // Verify live streamed ConsoleEvents arrived during Navigate and Click!
    assert!(
        console_events
            .iter()
            .any(|(lvl, msg)| lvl == "log" && msg == "app ready"),
        "expected streamed app ready console event, got: {console_events:?}"
    );
    assert!(
        console_events
            .iter()
            .any(|(lvl, msg)| lvl == "log" && msg == "clicked:1"),
        "expected streamed clicked:1 console event, got: {console_events:?}"
    );

    srv_thread.join().expect("ws server thread exited cleanly");
}

#[test]
fn websho_cli_binary_one_shot_and_sandbox_denial() {
    let bin = env!("CARGO_BIN_EXE_websho");
    let out = Command::new(bin)
        .args([
            "data:text/html,<!doctype html><html><head><title>CLI</title></head><body><p id=x>ok</p><script>document.getElementById('x').textContent='ran'</script></body></html>",
            "--eval",
            "document.getElementById('x').textContent",
        ])
        .output()
        .expect("run websho bin");
    assert!(
        out.status.success(),
        "websho CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ran");

    let denied = Command::new(bin)
        .args(["file:///etc/hosts", "--dump-dom"])
        .output()
        .expect("run websho denied");
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("--allow-file"));
}

#[test]
fn cross_origin_session_storage_isolation_and_repeated_navigation_reclaims_dom() {
    let mut page = BrowserPage::new(BrowserConfig::default()).expect("spawn page");
    page.load_html("<!doctype html><p>A</p>", "https://origin-a.test/")
        .expect("load A");
    page.eval("sessionStorage.setItem('secret', 'only-a');")
        .expect("set sessionStorage A");
    assert_eq!(
        page.eval("sessionStorage.getItem('secret')")
            .expect("get A"),
        "only-a"
    );

    // Navigating to a different origin isolates sessionStorage and frees previous DOM.
    page.load_html("<!doctype html><p>B</p>", "https://origin-b.test/")
        .expect("load B");
    assert_eq!(
        page.eval("String(sessionStorage.getItem('secret'))")
            .expect("get B"),
        "null"
    );
    page.close();
}

#[test]
fn navigation_realm_isolation_plain_text_xss_set_cookie_strip_file_initiator_and_location() {
    let srv = TestHttpServer::start();
    let mut page = BrowserPage::new(BrowserConfig {
        allow_file: true,
        ..BrowserConfig::default()
    })
    .expect("spawn page");

    // 1. Navigate to / twice: fresh JS realm means top-level `let count = 0` in /app.js
    //    never throws SyntaxError on second load, and Set-Cookie is stripped from fetch headers.
    page.navigate(&format!("{}/", srv.base_url()))
        .expect("first nav");
    page.eval("window.addEventListener('load', () => { window.__leaked = true; });")
        .expect("register old listener");
    page.navigate(&format!("{}/", srv.base_url()))
        .expect("second nav in fresh realm");
    assert_eq!(
        page.eval("String(window.__leaked)").expect("check leak"),
        "undefined"
    );
    assert_eq!(
        page.eval("document.getElementById('order').textContent")
            .expect("re-ran app.js"),
        "app,defer"
    );

    // 2. Set-Cookie header must be stripped from fetch() Response.headers.
    page.eval(
        "let sc = 'unset'; fetch('/').then(r => { sc = String(r.headers.get('set-cookie')); });",
    )
    .expect("fetch /");
    assert_eq!(page.eval("sc").expect("read sc"), "null");

    // 3. Remote http:// page MUST NOT be able to fetch file:// even with --allow-file!
    page.eval("let fileErr = ''; fetch('file:///etc/hosts').catch(e => { fileErr = String(e); });")
        .expect("attempt file fetch");
    let file_err = page.eval("fileErr").expect("read fileErr");
    assert!(
        file_err.contains("file://") || file_err.contains("fetch failed"),
        "expected file:// subresource denial from http:// page, got: {file_err}"
    );

    // 4. Plain-text response must be wrapped in escaped <pre> and never execute <script>.
    page.navigate(&format!("{}/upload.txt", srv.base_url()))
        .expect("nav text/plain");
    assert_eq!(
        page.eval("String(window.__xss)").expect("no xss"),
        "undefined"
    );
    assert!(
        page.eval("document.querySelector('pre').textContent")
            .expect("pre text")
            .contains("<script>window.__xss = 1;</script>")
    );

    // 5. Binary ArrayBuffer fetch preserves exact raw bytes & iso-8859-1 HTML decodes properly.
    page.navigate(&format!("{}/latin1.html", srv.base_url()))
        .expect("nav latin1");
    assert_eq!(
        page.eval("document.getElementById('lat').textContent")
            .expect("latin1 text"),
        "café"
    );
    page.eval("let bytesHex = ''; fetch('/binary.bin').then(r => r.arrayBuffer()).then(b => { bytesHex = Array.from(new Uint8Array(b)).join(','); });")
        .expect("fetch binary");
    assert_eq!(
        page.eval("bytesHex").expect("read binary bytes"),
        "137,80,78,71,255,0"
    );

    // 6. <script type="module"> executes in defer order with real ES module imports.
    page.navigate(&format!("{}/mod-page", srv.base_url()))
        .expect("nav esm");
    assert_eq!(
        page.eval("document.getElementById('mod-out').textContent")
            .expect("esm result"),
        "esm-ok"
    );

    // 7. Assigning window.location = "/landed" performs a real navigation in a fresh realm.
    let landed = page
        .navigate(&format!("{}/redirect-me", srv.base_url()))
        .expect("nav with window.location redirect");
    assert_eq!(landed.title, "Landed");
    assert!(landed.url.ends_with("/landed"));
    assert_eq!(
        page.eval("document.getElementById('dst').textContent")
            .expect("dst"),
        "arrived"
    );
    page.close();
}

#[test]
fn cross_origin_redirect_drops_authorization_and_slow_drip_hits_overall_deadline() {
    // Target server on origin B echoes whether Authorization header was sent.
    let target_listener = TcpListener::bind("127.0.0.1:0").expect("bind target");
    let target_addr = target_listener.local_addr().expect("target addr");
    let target_thread = thread::spawn(move || {
        if let Ok((mut s, _)) = target_listener.accept() {
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let has_auth = req
                .lines()
                .any(|l| l.to_ascii_lowercase().starts_with("authorization:"));
            let body = if has_auth { "LEAKED" } else { "CLEAN" };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });

    // Origin A redirects to Origin B (different port -> different origin).
    let redir_listener = TcpListener::bind("127.0.0.1:0").expect("bind redir");
    let redir_addr = redir_listener.local_addr().expect("redir addr");
    let redir_thread = thread::spawn(move || {
        if let Ok((mut s, _)) = redir_listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{target_addr}/dest\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });

    let mut page = BrowserPage::new(BrowserConfig::default()).expect("spawn page");
    page.load_html(
        "<!doctype html><html><body></body></html>",
        &format!("http://{redir_addr}/"),
    )
    .expect("load");
    page.eval(&format!(
        "let redirRes = ''; fetch('http://{redir_addr}/go', {{ headers: {{ Authorization: 'Bearer secret' }} }}).then(r => r.text()).then(t => {{ redirRes = t; }});"
    ))
    .expect("fetch redirect");
    assert_eq!(page.eval("redirRes").expect("redirRes"), "CLEAN");
    page.close();
    let _ = redir_thread.join();
    let _ = target_thread.join();

    // Slow-drip server sends 1 byte every 120ms -> overall 350ms fetch deadline must abort cleanly!
    let drip_listener = TcpListener::bind("127.0.0.1:0").expect("bind drip");
    let drip_addr = drip_listener.local_addr().expect("drip addr");
    let drip_thread = thread::spawn(move || {
        if let Ok((mut s, _)) = drip_listener.accept() {
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n");
            for _ in 0..20 {
                if s.write_all(b"x").is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(120));
            }
        }
    });

    let mut timed_page = BrowserPage::new(BrowserConfig {
        timeout_ms: 350,
        ..BrowserConfig::default()
    })
    .expect("spawn timed page");
    let start = std::time::Instant::now();
    let err = timed_page
        .navigate(&format!("http://{drip_addr}/slow"))
        .expect_err("slow-drip must hit overall deadline");
    assert!(
        err.to_ascii_lowercase().contains("timed out"),
        "expected timeout error, got: {err}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "slow-drip took too long: {:?}",
        start.elapsed()
    );
    timed_page.close();
    let _ = drip_thread.join();
}

#[test]
fn websocket_origin_rejection_auth_token_and_interleaved_ping_during_fragmentation() {
    let auth = WsAuthConfig {
        allowed_origins: vec!["https://trusted.local".to_owned()],
        auth_token: Some("topsecret".to_owned()),
    };
    let ws_srv = WsControlServer::bind_with_auth("127.0.0.1:0", BrowserConfig::default(), auth)
        .expect("bind authed ws");
    let ws_addr = ws_srv.local_addr().expect("ws addr");

    let srv_thread = thread::spawn(move || {
        // 1. Disallowed Origin -> 403
        assert!(ws_srv.accept_one().is_err());
        // 2. Missing auth token -> 401
        assert!(ws_srv.accept_one().is_err());
        // 3. Valid token + no Origin -> 101 + fragmented request with interleaved Ping
        ws_srv.accept_one().expect("valid session");
    });

    // Case 1: Cross-site browser Origin rejected with 403 Forbidden.
    {
        let mut c = TcpStream::connect(ws_addr).expect("connect 1");
        let req = format!(
            "GET / HTTP/1.1\r\nHost: {ws_addr}\r\nOrigin: https://evil.example\r\n\
             Upgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        c.write_all(req.as_bytes()).expect("write 1");
        let mut resp = [0u8; 256];
        let n = c.read(&mut resp).expect("read 1");
        assert!(String::from_utf8_lossy(&resp[..n]).starts_with("HTTP/1.1 403"));
    }

    // Case 2: Missing bearer token rejected with 401 Unauthorized.
    {
        let mut c = TcpStream::connect(ws_addr).expect("connect 2");
        let req = format!(
            "GET / HTTP/1.1\r\nHost: {ws_addr}\r\n\
             Upgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        c.write_all(req.as_bytes()).expect("write 2");
        let mut resp = [0u8; 256];
        let n = c.read(&mut resp).expect("read 2");
        assert!(String::from_utf8_lossy(&resp[..n]).starts_with("HTTP/1.1 401"));
    }

    // Case 3: Authorized session sends a 2-fragment EvalReq with an interleaved Ping!
    {
        let mut c = TcpStream::connect(ws_addr).expect("connect 3");
        c.set_read_timeout(Some(Duration::from_secs(10)))
            .expect("set timeout");
        let req = format!(
            "GET / HTTP/1.1\r\nHost: {ws_addr}\r\nAuthorization: Bearer topsecret\r\n\
             Upgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        c.write_all(req.as_bytes()).expect("write 3");
        let mut hdr = Vec::new();
        let mut b = [0u8; 1];
        while !hdr.ends_with(b"\r\n\r\n") {
            c.read_exact(&mut b).expect("read hdr");
            hdr.push(b[0]);
        }
        assert!(String::from_utf8_lossy(&hdr).starts_with("HTTP/1.1 101"));

        let eval_req = BrowserRequest {
            id: 42,
            command: Some(browser_request::Command::Eval(EvalReq {
                script: "21 + 21".to_owned(),
            })),
        };
        let encoded = eval_req.encode_to_vec();
        let mid = encoded.len() / 2;
        // Fragment 1 (FIN=0, BINARY)
        write_ws_frame_ex(&mut c, false, WS_OP_BINARY, &encoded[..mid], true).expect("frag 1");
        // Interleaved Ping mid-message!
        write_ws_frame(&mut c, WS_OP_PING, b"ka", true).expect("ping");
        // Fragment 2 (FIN=1, CONT)
        write_ws_frame_ex(&mut c, true, WS_OP_CONT, &encoded[mid..], true).expect("frag 2");

        // Server must reply Pong for the Ping AND reassemble the full EvalResp ("42")!
        let mut got_pong = false;
        let mut got_eval = false;
        while !got_eval {
            let mut hdr_bytes = [0u8; 2];
            c.read_exact(&mut hdr_bytes).expect("read server hdr");
            let op = hdr_bytes[0] & 0x0F;
            let len = (hdr_bytes[1] & 0x7F) as usize;
            let mut body = vec![0u8; len];
            c.read_exact(&mut body).expect("read server body");
            if op == WS_OP_PONG {
                assert_eq!(body, b"ka");
                got_pong = true;
            } else if op == WS_OP_BINARY {
                let env = BrowserEnvelope::decode(body.as_slice()).expect("decode env");
                if let Some(browser_envelope::Kind::Response(r)) = env.kind {
                    assert_eq!(r.id, 42);
                    assert!(matches!(
                        r.result,
                        Some(browser_response::Result::Eval(e)) if e.value == "42"
                    ));
                    got_eval = true;
                }
            }
        }
        assert!(got_pong, "expected Pong response to interleaved Ping");

        let close_req = BrowserRequest {
            id: 43,
            command: Some(browser_request::Command::Close(CloseReq {})),
        };
        write_ws_frame(&mut c, WS_OP_BINARY, &close_req.encode_to_vec(), true).expect("close");
        let (close_op, _) = read_ws_message(&mut c, false)
            .expect("read close resp")
            .expect("close resp frame");
        assert_eq!(close_op, WS_OP_BINARY);
    }

    srv_thread.join().expect("server thread finished");
}

#[test]
fn cssom_view_geometry_ua_sheet_scroll_hit_test_and_used_computed_lengths() {
    let mut page = BrowserPage::new(BrowserConfig {
        viewport_w: 400,
        viewport_h: 300,
        ..BrowserConfig::default()
    })
    .expect("spawn browser page");

    let html = r#"<!doctype html><html><head><style>
        body { margin: 0; }
        #wrap { position: relative; width: 300px; padding: 10%; }
        #box { width: 50%; height: 80px; padding: 10px; border: 5px solid black; margin: 0 auto; }
        #bbox { box-sizing: border-box; width: 100px; height: 50px; padding: 10px; border: 4px solid red; }
        #hidden { display: none; width: 50%; }
        #scroller { width: 100px; height: 50px; overflow: auto; }
        #inner { height: 200px; }
        #tall { height: 900px; }
    </style></head><body>
        <div id="wrap"><div id="box"></div></div>
        <div id="bbox"></div>
        <div id="hidden"></div>
        <div id="scroller"><div id="inner"></div></div>
        <h1>Heading</h1>
        <div id="tall"></div>
    </body></html>"#;

    page.load_html(html, "https://example.test/layout")
        .expect("load html");

    let text = page
        .eval(
            r#"(() => {
                const box = document.getElementById("box");
                const bbox = document.getElementById("bbox");
                const hidden = document.getElementById("hidden");
                const scroller = document.getElementById("scroller");
                const h1 = document.querySelector("h1");

                const br = box.getBoundingClientRect();
                const csWrap = getComputedStyle(document.getElementById("wrap"));
                const csBox = getComputedStyle(box);
                const csBbox = getComputedStyle(bbox);
                const csHidden = getComputedStyle(hidden);
                const csH1 = getComputedStyle(h1);

                const hitBefore = document.elementFromPoint(br.left + 5, br.top + 5);
                const stack = document.elementsFromPoint(br.left + 5, br.top + 5).map(e => e.id || e.localName);

                scroller.scrollTop = 40;
                const scrollerTop = scroller.scrollTop;
                window.scrollTo(0, 120);
                const winScrollY = window.scrollY;
                const brAfterScroll = box.getBoundingClientRect();

                return JSON.stringify({
                    br: br.toJSON(),
                    clientRectCount: box.getClientRects().length,
                    offsetParentId: box.offsetParent ? box.offsetParent.id : null,
                    offsetW: box.offsetWidth,
                    offsetH: box.offsetHeight,
                    clientL: box.clientLeft,
                    clientT: box.clientTop,
                    clientW: box.clientWidth,
                    clientH: box.clientHeight,
                    wrapPadLeft: csWrap.paddingLeft,
                    boxW: csBox.width,
                    boxH: csBox.height,
                    boxMarginLeft: csBox.marginLeft,
                    bboxW: csBbox.width,
                    bboxH: csBbox.height,
                    hiddenW: csHidden.width,
                    h1Weight: csH1.fontWeight,
                    hitId: hitBefore ? hitBefore.id : null,
                    stackHead: stack.slice(0, 2),
                    scrollerTop,
                    scrollerH: scroller.scrollHeight,
                    winScrollY,
                    brAfterScrollTop: brAfterScroll.top,
                    scrollingEl: document.scrollingElement ? document.scrollingElement.localName : null,
                    paintInfo: JSON.parse(__websho.preparePaint(JSON.stringify({ fullPage: true }))),
                });
            })()"#,
        )
        .expect("eval geometry");

    assert!(text.contains("\"offsetParentId\":\"wrap\""), "got: {text}");
    assert!(text.contains("\"offsetW\":180"), "got: {text}");
    assert!(text.contains("\"offsetH\":110"), "got: {text}");
    assert!(text.contains("\"clientL\":5"), "got: {text}");
    assert!(text.contains("\"clientT\":5"), "got: {text}");
    assert!(text.contains("\"clientW\":170"), "got: {text}");
    assert!(text.contains("\"clientH\":100"), "got: {text}");
    assert!(text.contains("\"wrapPadLeft\":\"40px\""), "got: {text}");
    assert!(text.contains("\"boxW\":\"150px\""), "got: {text}");
    assert!(text.contains("\"boxH\":\"80px\""), "got: {text}");
    assert!(text.contains("\"boxMarginLeft\":\"60px\""), "got: {text}");
    assert!(text.contains("\"bboxW\":\"100px\""), "got: {text}");
    assert!(text.contains("\"bboxH\":\"50px\""), "got: {text}");
    assert!(text.contains("\"hiddenW\":\"50%\""), "got: {text}");
    assert!(text.contains("\"h1Weight\":\"700\""), "got: {text}");
    assert!(text.contains("\"hitId\":\"box\""), "got: {text}");
    assert!(
        text.contains("\"stackHead\":[\"box\",\"wrap\"]"),
        "got: {text}"
    );
    assert!(text.contains("\"scrollerTop\":40"), "got: {text}");
    assert!(text.contains("\"scrollerH\":200"), "got: {text}");
    assert!(text.contains("\"winScrollY\":120"), "got: {text}");
    assert!(text.contains("\"brAfterScrollTop\":-80"), "got: {text}");
    assert!(text.contains("\"scrollingEl\":\"html\""), "got: {text}");
    assert!(text.contains("\"pageW\":400"), "got: {text}");

    // Verify `preparePaint` submitted a non-empty binary display list to the host broker.
    let snap = page
        .broker_state()
        .take_last_paint()
        .expect("display list submitted");
    assert_eq!(snap.page_w, 400);
    assert!(snap.page_h >= 1000);
    assert!(!snap.display_list.is_empty());

    // Verify NaN and tiny negative coordinates return null from elementFromPoint.
    assert_eq!(
        page.eval("String(document.elementFromPoint(NaN, NaN))")
            .expect("hit NaN"),
        "null"
    );
    assert_eq!(
        page.eval("String(document.elementFromPoint(-0.001, 0))")
            .expect("hit neg"),
        "null"
    );

    // Default UA stylesheet (wasm/css ua.css) applies 8px body margin when unstyled.
    page.load_html(
        "<!doctype html><html><body><p id='p'>hello</p></body></html>",
        "https://example.test/ua",
    )
    .expect("load ua page");
    assert_eq!(
        page.get_computed_style("body", "margin-top")
            .expect("body margin-top"),
        "8px"
    );
    let p_rect = page
        .eval("JSON.stringify(document.getElementById('p').getBoundingClientRect().toJSON())")
        .expect("p rect");
    assert!(p_rect.contains("\"left\":8"), "got: {p_rect}");

    page.close();
}

fn make_solid_png(w: i32, h: i32, rgba: [u8; 4]) -> Vec<u8> {
    let color = i32::from_le_bytes(rgba);
    let mut comp = Compositor::default();
    comp.render_png(&[], 0, 0, w, h, SCALE_ONE, color)
        .expect("render solid test png")
}

#[test]
fn screenshot_viewport_full_page_scale_transparent_selector_and_images_with_hostile_containment() {
    let green_png = make_solid_png(12, 8, [0, 200, 0, 255]);
    let blue_png = make_solid_png(10, 10, [0, 0, 220, 255]);
    let green_b64 = Base64::encode_string(&green_png);

    // Local HTTP server serving a valid PNG, a CSS background PNG, and a corrupt PNG.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind image test server");
    let addr = listener.local_addr().expect("img server addr");
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let blue_srv = blue_png.clone();
    let srv = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let (status, ct, body): (&str, &str, &[u8]) = match path {
                        "/blue.png" => ("200 OK", "image/png", &blue_srv),
                        "/corrupt.png" => ("200 OK", "image/png", b"\x89PNG\r\n\x1a\nCORRUPT"),
                        _ => ("404 Not Found", "text/plain", b"not found"),
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(body);
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let mut page = BrowserPage::new(BrowserConfig {
        viewport_w: 120,
        viewport_h: 80,
        ..BrowserConfig::default()
    })
    .expect("spawn page");

    let html = format!(
        r#"<!doctype html><html><head><style>
            html, body {{ margin: 0; padding: 0; }}
            #red {{ width: 40px; height: 40px; background: rgb(255, 0, 0); }}
            #bg {{ width: 20px; height: 20px; background-image: url("http://{addr}/blue.png"); }}
            #badbg {{ width: 10px; height: 10px; background-image: url("http://{addr}/corrupt.png"); }}
            #hidden {{ display: none; }}
            #tail {{ height: 150px; background: rgb(10, 20, 30); }}
        </style></head><body>
            <div id="red"></div>
            <img id="good" src="data:image/png;base64,{green_b64}">
            <img id="bad" src="http://{addr}/corrupt.png">
            <div id="bg"></div>
            <div id="badbg"></div>
            <div id="hidden"></div>
            <div id="tail"></div>
        </body></html>"#
    );

    page.load_html(&html, &format!("http://{addr}/page"))
        .expect("load html");

    // Verify <img> naturalWidth/naturalHeight/complete for both valid and corrupt images.
    let img_info = page
        .eval(
            r#"(() => {
                const g = document.getElementById('good');
                const b = document.getElementById('bad');
                return JSON.stringify({
                    gw: g.naturalWidth,
                    gh: g.naturalHeight,
                    gc: g.complete,
                    gRectW: g.getBoundingClientRect().width,
                    gRectH: g.getBoundingClientRect().height,
                    bw: b.naturalWidth,
                    bh: b.naturalHeight,
                    bc: b.complete,
                });
            })()"#,
        )
        .expect("eval img info");
    assert!(img_info.contains("\"gw\":12"), "got: {img_info}");
    assert!(img_info.contains("\"gh\":8"), "got: {img_info}");
    assert!(img_info.contains("\"gc\":true"), "got: {img_info}");
    assert!(img_info.contains("\"gRectW\":12"), "got: {img_info}");
    assert!(img_info.contains("\"gRectH\":8"), "got: {img_info}");
    assert!(img_info.contains("\"bw\":0"), "got: {img_info}");
    assert!(img_info.contains("\"bh\":0"), "got: {img_info}");
    assert!(img_info.contains("\"bc\":true"), "got: {img_info}");

    // 1. Default viewport screenshot (120x80) checks red box, decoded green <img>, blue CSS bg, and white fill.
    let shot = page
        .screenshot(&ScreenshotOptions::default())
        .expect("viewport screenshot");
    assert_eq!((shot.width, shot.height), (120, 80));
    let dec = decode_image_isolated(&shot.png).expect("decode viewport screenshot");
    assert_eq!((dec.width, dec.height), (120, 80));
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * dec.width as usize + x) * 4;
        [
            dec.rgba[i],
            dec.rgba[i + 1],
            dec.rgba[i + 2],
            dec.rgba[i + 3],
        ]
    };
    assert_eq!(px(10, 10), [255, 0, 0, 255], "red div pixel");
    assert_eq!(px(100, 10), [255, 255, 255, 255], "white background pixel");
    // Green <img> aligns with its getBoundingClientRect() box (inline baseline-aligned).
    let good_rect_raw = page
        .eval("JSON.stringify(document.getElementById('good').getBoundingClientRect().toJSON())")
        .expect("good rect");
    let good_rect = websho::json::parse(&good_rect_raw).expect("parse good rect");
    let good_x = good_rect.get_f64("left").expect("good left").round() as usize;
    let good_y = good_rect.get_f64("top").expect("good top").round() as usize;
    assert_eq!(
        px(good_x + 4, good_y + 4),
        [0, 200, 0, 255],
        "decoded data: <img> pixel"
    );
    // Blue CSS background-image div sits below the inline img line box.
    let bg_rect_raw = page
        .eval("JSON.stringify(document.getElementById('bg').getBoundingClientRect().toJSON())")
        .expect("bg rect");
    let bg_rect = websho::json::parse(&bg_rect_raw).expect("parse bg rect");
    let bg_y = bg_rect.get_f64("top").expect("bg top").round() as usize;
    assert_eq!(px(5, bg_y + 5), [0, 0, 220, 255], "decoded CSS bg pixel");

    // 2. Scroll down, take full_page screenshot, verify height > viewport AND scroll preserved.
    page.eval("window.scrollTo(0, 60);").expect("scroll");
    let full = page
        .screenshot(&ScreenshotOptions {
            full_page: true,
            ..ScreenshotOptions::default()
        })
        .expect("full-page screenshot");
    assert_eq!(full.width, 120);
    assert!(full.height >= 200, "full page height: {}", full.height);
    assert_eq!(
        page.eval("String(window.scrollY)").expect("scrollY"),
        "60",
        "full-page capture must preserve viewport scroll position"
    );

    // 3. Scaled (2.0x) + omit_background transparent screenshot.
    let scaled = page
        .screenshot(&ScreenshotOptions {
            full_page: false,
            scale: 2.0,
            omit_background: true,
            selector: None,
        })
        .expect("scaled transparent screenshot");
    assert_eq!((scaled.width, scaled.height), (240, 160));
    let dec_s = decode_image_isolated(&scaled.png).expect("decode scaled");
    // Top-right corner has no painted box at scrollY=60 -> transparent pixel (alpha == 0).
    let right_idx = (10 * dec_s.width as usize + 230) * 4;
    assert_eq!(
        dec_s.rgba[right_idx + 3],
        0,
        "omit_background must produce transparent alpha"
    );

    // 4. Selector crop screenshot & error paths.
    page.eval("window.scrollTo(0, 0);").expect("scroll back");
    let cropped = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#red".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("selector screenshot");
    assert_eq!((cropped.width, cropped.height), (40, 40));
    let dec_c = decode_image_isolated(&cropped.png).expect("decode crop");
    assert!(
        dec_c
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&p| p == [255, 0, 0, 255]),
        "selector crop should be solid red"
    );
    assert!(
        page.screenshot(&ScreenshotOptions {
            selector: Some("#does-not-exist".to_owned()),
            ..ScreenshotOptions::default()
        })
        .is_err()
    );
    assert!(
        page.screenshot(&ScreenshotOptions {
            selector: Some("#hidden".to_owned()),
            ..ScreenshotOptions::default()
        })
        .is_err()
    );
    assert!(
        page.screenshot(&ScreenshotOptions {
            scale: 0.0,
            ..ScreenshotOptions::default()
        })
        .is_err()
    );

    // 5. Prototype pollution on Object.prototype.selector must not hijack viewport screenshots.
    page.eval("Object.prototype.selector = '#red';")
        .expect("pollute Object.prototype");
    let unhijacked = page
        .screenshot(&ScreenshotOptions::default())
        .expect("viewport screenshot after prototype pollution");
    assert_eq!((unhijacked.width, unhijacked.height), (120, 80));
    page.eval("delete Object.prototype.selector;")
        .expect("clean prototype");

    // 6. Remote http:// page with allow_file=true must still be blocked from loading file:// images.
    let secret_png = std::env::temp_dir().join(format!("websho_secret_{}.png", std::process::id()));
    std::fs::write(&secret_png, &green_png).expect("write secret png");
    let file_img_url = format!("file://{}", secret_png.display());
    let mut file_page = BrowserPage::new(BrowserConfig {
        viewport_w: 80,
        viewport_h: 60,
        allow_file: true,
        ..BrowserConfig::default()
    })
    .expect("spawn allow_file page");
    file_page
        .load_html(
            &format!(
                "<!doctype html><html><body style='margin:0'><img id='sec' src='{file_img_url}'></body></html>"
            ),
            &format!("http://{addr}/remote"),
        )
        .expect("load remote page");
    assert_eq!(
        file_page
            .eval("String(document.getElementById('sec').naturalWidth)")
            .expect("secret img width"),
        "0",
        "http:// page must not load file:// images even with --allow-file"
    );
    file_page.close();
    let _ = std::fs::remove_file(&secret_png);

    // 7. CLI `--screenshot` binary test with `--scale`, `--omit-background`, and cleanup.
    let bin = env!("CARGO_BIN_EXE_websho");
    let out_path = std::env::temp_dir().join(format!(
        "websho_cli_shot_{}_{}.png",
        std::process::id(),
        BG_WHITE.unsigned_abs()
    ));
    let _ = std::fs::remove_file(&out_path);
    let cli_out = Command::new(bin)
        .args([
            "data:text/html,<style>body{margin:0}#b{width:30px;height:20px;background:%2300ff00}</style><div id=b></div>",
            "--viewport",
            "60x40",
            "--scale",
            "2",
            "--omit-background",
            "--screenshot",
            out_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run websho --screenshot");
    assert!(
        cli_out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let file_png = std::fs::read(&out_path).expect("read cli screenshot");
    let _ = std::fs::remove_file(&out_path);
    let cli_dec = decode_image_isolated(&file_png).expect("decode cli png");
    assert_eq!((cli_dec.width, cli_dec.height), (120, 80));
    assert_eq!(&cli_dec.rgba[0..4], &[0, 255, 0, 255]);
    let right_px = (10 * 120 + 110) * 4;
    assert_eq!(cli_dec.rgba[right_px + 3], 0);

    page.close();
    stop.store(true, Ordering::Relaxed);
    let _ = srv.join();
}

#[test]
fn websocket_protobuf_v1_screenshot_rpc_modes_and_errors() {
    let cfg = BrowserConfig {
        viewport_w: 100,
        viewport_h: 60,
        ..BrowserConfig::default()
    };
    let ws = WsControlServer::bind("127.0.0.1:0", cfg).expect("bind ws screenshot server");
    let ws_addr = ws.local_addr().expect("ws addr");
    let srv_thread = thread::spawn(move || {
        ws.accept_one().expect("accept screenshot ws client");
    });

    let mut client = TcpStream::connect(ws_addr).expect("connect ws");
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    let key = "dGhlIHNhbXBsZSBub25jZQ==";
    let upgrade = format!(
        "GET / HTTP/1.1\r\nHost: {ws_addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    client.write_all(upgrade.as_bytes()).expect("send upgrade");
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        client.read_exact(&mut byte).expect("read upgrade head");
        head.push(byte[0]);
    }
    let head_str = String::from_utf8_lossy(&head);
    assert!(head_str.contains("101 Switching Protocols"), "{head_str}");
    assert!(head_str.contains(&compute_ws_accept(key)));

    let send_rpc =
        |stream: &mut TcpStream, req: BrowserRequest| -> websho::protocol::BrowserResponse {
            write_ws_frame(stream, WS_OP_BINARY, &req.encode_to_vec(), true).expect("send rpc");
            loop {
                let (op, payload) = read_ws_message(stream, false)
                    .expect("read ws")
                    .expect("ws frame");
                assert_eq!(op, WS_OP_BINARY);
                let env = BrowserEnvelope::decode(payload.as_slice()).expect("decode env");
                if let Some(browser_envelope::Kind::Response(resp)) = env.kind {
                    return resp;
                }
            }
        };

    // Navigate to a styled data: page.
    let nav_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 1,
            command: Some(browser_request::Command::Navigate(NavigateReq {
                url: "data:text/html,<style>body{margin:0}#card{width:30px;height:20px;background:rgb(12,34,56)}#tail{height:120px}</style><div id=card></div><div id=tail></div>".to_owned(),
            })),
        },
    );
    assert!(nav_resp.error.is_empty(), "nav err: {}", nav_resp.error);

    // 1. Default scale (0.0 -> 1.0) viewport screenshot.
    let vp_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 2,
            command: Some(browser_request::Command::Screenshot(ScreenshotReq {
                full_page: false,
                scale: 0.0,
                omit_background: false,
                selector: String::new(),
            })),
        },
    );
    assert!(vp_resp.error.is_empty(), "vp err: {}", vp_resp.error);
    let Some(browser_response::Result::Screenshot(vp)) = vp_resp.result else {
        panic!("expected ScreenshotResp");
    };
    assert_eq!((vp.width, vp.height), (100, 60));
    let dec_vp = decode_image_isolated(&vp.png).expect("decode ws vp png");
    assert_eq!(&dec_vp.rgba[0..4], &[12, 34, 56, 255]);

    // 2. Selector crop + 2x scale + transparent background.
    let crop_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 3,
            command: Some(browser_request::Command::Screenshot(ScreenshotReq {
                full_page: false,
                scale: 2.0,
                omit_background: true,
                selector: "#card".to_owned(),
            })),
        },
    );
    assert!(crop_resp.error.is_empty(), "crop err: {}", crop_resp.error);
    let Some(browser_response::Result::Screenshot(crop)) = crop_resp.result else {
        panic!("expected ScreenshotResp");
    };
    assert_eq!((crop.width, crop.height), (60, 40));
    let dec_crop = decode_image_isolated(&crop.png).expect("decode ws crop png");
    assert!(
        dec_crop
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&px| px == [12, 34, 56, 255])
    );

    // 3. Full-page screenshot captures total height >= 140.
    let full_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 4,
            command: Some(browser_request::Command::Screenshot(ScreenshotReq {
                full_page: true,
                scale: 1.0,
                omit_background: false,
                selector: String::new(),
            })),
        },
    );
    assert!(full_resp.error.is_empty(), "full err: {}", full_resp.error);
    let Some(browser_response::Result::Screenshot(full)) = full_resp.result else {
        panic!("expected ScreenshotResp");
    };
    assert_eq!(full.width, 100);
    assert!(
        full.height >= 140,
        "expected full height >= 140, got {}",
        full.height
    );

    // 4. Unknown selector returns RPC error without closing session.
    let err_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 5,
            command: Some(browser_request::Command::Screenshot(ScreenshotReq {
                full_page: false,
                scale: 1.0,
                omit_background: false,
                selector: "#missing".to_owned(),
            })),
        },
    );
    assert!(!err_resp.error.is_empty());

    let close_resp = send_rpc(
        &mut client,
        BrowserRequest {
            id: 6,
            command: Some(browser_request::Command::Close(CloseReq {})),
        },
    );
    assert!(close_resp.error.is_empty());
    srv_thread.join().expect("ws screenshot server finished");
}

#[test]
fn visual_edge_cases_slow_image_stylesheet_urls_scrolled_selector_forms_pseudos_and_hit_stack() {
    let hero_png = make_solid_png(16, 16, [0, 180, 90, 255]);

    // Local HTTP server serving:
    // - `/static/css/site.css` referencing `url(../img/hero.png)`
    // - `/static/img/hero.png` (green PNG)
    // - `/stall.png` (accepts TCP connection and stalls longer than image budget)
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind edge-case HTTP server");
    let addr = listener.local_addr().expect("edge server addr");
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let hero_srv = hero_png.clone();
    let srv = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    if path == "/stall.png" {
                        let stop_wait = Arc::clone(&stop_bg);
                        thread::spawn(move || {
                            let _hold = stream;
                            for _ in 0..40 {
                                if stop_wait.load(Ordering::Relaxed) {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(50));
                            }
                        });
                        continue;
                    }
                    let (status, ct, body): (&str, &str, &[u8]) = match path {
                        "/static/css/site.css" => (
                            "200 OK",
                            "text/css",
                            b"#hero { width: 20px; height: 20px; background-image: url(../img/hero.png); }",
                        ),
                        "/static/img/hero.png" => ("200 OK", "image/png", &hero_srv),
                        _ => ("404 Not Found", "text/plain", b"not found"),
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(body);
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // Short 2s page timeout -> image fetch cap is 500ms, so `/stall.png` fails
    // soft well before the 2s script deadline!
    let mut page = BrowserPage::new(BrowserConfig {
        viewport_w: 160,
        viewport_h: 240,
        timeout_ms: 2_000,
        ..BrowserConfig::default()
    })
    .expect("spawn page");

    let html = format!(
        r#"<!doctype html><html><head>
            <link rel="stylesheet" href="http://{addr}/static/css/site.css">
            <style>
                html, body {{ margin: 0; background: rgb(17, 17, 17); color: rgb(238, 238, 238); }}
                #header {{ width: 40px; height: 20px; }}
                #pwrap {{ width: 50px; }}
                #inl {{ padding: 0 10px; }}
                #pseudo {{ color: rgb(1, 2, 3); }}
                #pseudo::before {{ content: "tag"; color: rgb(200, 10, 20); }}
                #flex {{ display: flex; width: 120px; }}
                #flex-a {{ width: 40px; }}
                #flex-b {{ width: 20px; margin-left: auto; }}
                #stack-wrap {{ position: relative; height: 40px; }}
                #under {{ position: absolute; left: 0; top: 0; width: 40px; height: 40px; z-index: 1; }}
                #overlay {{ position: absolute; left: 0; top: 0; width: 40px; height: 40px; z-index: 2; }}
                #tail {{ height: 300px; }}
            </style>
        </head><body>
            <div id="header"></div>
            <div id="hero"></div>
            <img id="stalled" src="http://{addr}/stall.png">
            <div id="pwrap"><span id="inl">word1 word2 word3 word4</span></div>
            <div id="pseudo"></div>
            <div id="flex"><div id="flex-a"></div><div id="flex-b"></div></div>
            <div id="stack-wrap"><button id="under"></button><div id="overlay"></div></div>
            <input id="user" value=""><input id="agree" type="checkbox">
            <div id="tail"></div>
        </body></html>"#
    );

    page.load_html(&html, &format!("http://{addr}/blog/post.html"))
        .expect("load html");

    // 1. Stalled image fails soft without killing layout or the page domain;
    //    check wrapped inline padding, ::before pseudo style, flex auto margin,
    //    inert DOMParser elementFromPoint, and paint-order elementsFromPoint!
    let checks = page
        .eval(
            r#"(() => {
                const inl = document.getElementById("inl");
                const pseudo = document.getElementById("pseudo");
                const flexB = document.getElementById("flex-b");
                const under = document.getElementById("under");
                const overlay = document.getElementById("overlay");
                const ovRect = overlay.getBoundingClientRect();
                const hitStack = document.elementsFromPoint(ovRect.left + 10, ovRect.top + 10)
                    .map(e => e.id || e.localName);
                const inertDoc = new DOMParser().parseFromString("<div id=x style='width:50px;height:50px'></div>", "text/html");
                return JSON.stringify({
                    stalledW: document.getElementById("stalled").naturalWidth,
                    headerW: document.getElementById("header").offsetWidth,
                    inlPadRight: getComputedStyle(inl).paddingRight,
                    pseudoColor: getComputedStyle(pseudo, "::before").color,
                    pseudoContent: getComputedStyle(pseudo, "::before").content,
                    flexBMarginLeft: getComputedStyle(flexB).marginLeft,
                    inertHit: inertDoc.elementFromPoint(5, 5),
                    hitOverlayFirst: hitStack[0] === "overlay",
                    hitContainsUnder: hitStack.includes("under"),
                });
            })()"#,
        )
        .expect("eval visual edge checks");
    assert!(checks.contains("\"stalledW\":0"), "got: {checks}");
    assert!(checks.contains("\"headerW\":40"), "got: {checks}");
    assert!(checks.contains("\"inlPadRight\":\"10px\""), "got: {checks}");
    assert!(
        checks.contains("\"pseudoColor\":\"rgb(200, 10, 20)\""),
        "got: {checks}"
    );
    assert!(
        checks.contains("\"pseudoContent\":\"\\\"tag\\\"\""),
        "got: {checks}"
    );
    assert!(
        checks.contains("\"flexBMarginLeft\":\"auto\""),
        "got: {checks}"
    );
    assert!(checks.contains("\"inertHit\":null"), "got: {checks}");
    assert!(checks.contains("\"hitOverlayFirst\":true"), "got: {checks}");
    assert!(
        checks.contains("\"hitContainsUnder\":true"),
        "got: {checks}"
    );

    // 2. External stylesheet relative `url(../img/hero.png)` resolved to `/static/img/hero.png` and painted!
    let hero_shot = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#hero".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("hero selector screenshot");
    let dec_hero = decode_image_isolated(&hero_shot.png).expect("decode hero");
    assert_eq!(&dec_hero.rgba[0..4], &[0, 180, 90, 255]);

    // 3. Fractional scroll (60.5) is preserved across full-page AND scrolled selector screenshots,
    //    and scrolled-above `#header` retains the dark `#111` body canvas background!
    page.eval("window.scrollTo(0, 60.5);")
        .expect("fractional scroll");
    let hdr_shot = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#header".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("scrolled selector screenshot");
    let dec_hdr = decode_image_isolated(&hdr_shot.png).expect("decode header");
    assert_eq!(
        &dec_hdr.rgba[0..4],
        &[17, 17, 17, 255],
        "scrolled selector crop must retain dark canvas background"
    );
    assert_eq!(
        page.eval("String(window.scrollY)")
            .expect("scrollY after selector"),
        "60.5",
        "fractional scroll must not be rounded by screenshot"
    );
    let _ = page
        .screenshot(&ScreenshotOptions {
            full_page: true,
            ..ScreenshotOptions::default()
        })
        .expect("full-page screenshot");
    assert_eq!(
        page.eval("String(window.scrollY)")
            .expect("scrollY after full-page"),
        "60.5"
    );

    // 4. Live form state (`value` and `checked`) changes painted output while keeping attributes unchanged.
    let before_user = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#user".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("user before");
    let before_agree = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#agree".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("agree before");
    let form_attrs = page
        .eval(
            r#"(() => {
                const u = document.getElementById("user");
                const a = document.getElementById("agree");
                u.value = "alice";
                a.checked = true;
                return JSON.stringify({
                    valAttr: u.getAttribute("value"),
                    chkAttr: a.getAttribute("checked"),
                });
            })()"#,
        )
        .expect("set live form state");
    assert!(form_attrs.contains("\"valAttr\":\"\""), "got: {form_attrs}");
    assert!(form_attrs.contains("\"chkAttr\":null"), "got: {form_attrs}");
    let after_user = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#user".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("user after");
    let after_agree = page
        .screenshot(&ScreenshotOptions {
            selector: Some("#agree".to_owned()),
            ..ScreenshotOptions::default()
        })
        .expect("agree after");
    assert_ne!(
        before_user.png, after_user.png,
        "input.value mutation must render in screenshot"
    );
    assert_ne!(
        before_agree.png, after_agree.png,
        "checkbox.checked mutation must render in screenshot"
    );

    page.close();
    stop.store(true, Ordering::Relaxed);
    let _ = srv.join();
}
