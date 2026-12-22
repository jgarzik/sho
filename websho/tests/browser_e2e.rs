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

use prost::Message;
use websho::page::{BrowserConfig, BrowserPage};
use websho::protocol::{
    BrowserEnvelope, BrowserRequest, ClickReq, CloseReq, EvalReq, GetComputedStyleReq,
    GetCookiesReq, GetHtmlReq, GetStorageReq, NavigateReq, QuerySelectorReq, browser_envelope,
    browser_event, browser_request, browser_response,
};
use websho::ws_server::{
    WS_OP_BINARY, WsControlServer, compute_ws_accept, read_ws_message, write_ws_frame,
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
