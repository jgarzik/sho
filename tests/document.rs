//! End-to-end integration, WPT/html5lib compliance, Chromium computed-value
//! golden, and P0/P1 hardening tests for the standalone `wasm/{dom,html,css}`
//! guest modules running inside a shared `shoken::Store`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};

use Val::{I32, I64};
use shoken::{Engine, Imports, InstanceConfig, InstanceId, Module, Store, Val};

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn build_guest(name: &str) -> Arc<Module> {
    let dir = repo_root().join("wasm").join(name);
    let status = Command::new("cargo")
        .current_dir(&dir)
        .args([
            "build",
            "--release",
            "--locked",
            "--target",
            "wasm32-unknown-unknown",
        ])
        .status()
        .expect("spawn cargo build for guest");
    assert!(status.success(), "guest build failed for wasm/{name}");
    let wasm_path = dir.join(format!(
        "target/wasm32-unknown-unknown/release/shomado_{name}.wasm"
    ));
    let bytes = std::fs::read(&wasm_path).expect("read compiled guest wasm");
    Engine::new().compile(&bytes).expect("compile guest wasm")
}

fn dom_module() -> Arc<Module> {
    static MODULE: OnceLock<Arc<Module>> = OnceLock::new();
    MODULE.get_or_init(|| build_guest("dom")).clone()
}

fn html_instance(store: &mut Store, dom: InstanceId) -> InstanceId {
    static MODULE: OnceLock<Arc<Module>> = OnceLock::new();
    let mut imports = Imports::new();
    imports.add_instance("dom", store, dom);
    store
        .instantiate(MODULE.get_or_init(|| build_guest("html")).clone(), &imports)
        .expect("instantiate shomado_html")
}

fn css_instance(store: &mut Store, dom: InstanceId) -> InstanceId {
    static MODULE: OnceLock<Arc<Module>> = OnceLock::new();
    let mut imports = Imports::new();
    imports.add_instance("dom", store, dom);
    store
        .instantiate(MODULE.get_or_init(|| build_guest("css")).clone(), &imports)
        .expect("instantiate shomado_css")
}

fn shojs_bin() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let status = Command::new("cargo")
            .current_dir(repo_root())
            .args([
                "build",
                "-p",
                "shojs",
                "--bin",
                "shojs",
                "--release",
                "--locked",
            ])
            .status()
            .expect("build shojs binary");
        assert!(status.success(), "failed to build shojs");
        repo_root().join("target/release/shojs")
    })
    .clone()
}

fn call(store: &mut Store, inst: InstanceId, func: &str, args: &[Val]) -> i64 {
    match store.call(inst, func, args).expect(func).as_slice() {
        [I64(v)] => *v,
        other => panic!("{func}: unexpected return {other:?}"),
    }
}

/// Stages bytes into a single-buffer guest (`html` or `css`) using 64-bit word staging.
fn stage_words(store: &mut Store, inst: InstanceId, prefix: &str, bytes: &[u8]) {
    let reset = format!("{prefix}_stage_reset");
    let push = format!("{prefix}_push_u64");
    assert_eq!(call(store, inst, &reset, &[I32(bytes.len() as i32)]), 0);
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        assert_eq!(
            call(
                store,
                inst,
                &push,
                &[I64(i64::from_le_bytes(word)), I32(chunk.len() as i32)]
            ),
            0
        );
    }
}

/// Reads `len` bytes from a guest output buffer using 64-bit word pulls.
fn pull_words(store: &mut Store, inst: InstanceId, prefix: &str, len: i64) -> Vec<u8> {
    assert!(len >= 0, "{prefix} pull negative length {len}");
    let pull = format!("{prefix}_pull_u64");
    let total = len as usize;
    let mut out = Vec::with_capacity(total);
    let mut off = 0usize;
    while off < total {
        let word = call(store, inst, &pull, &[I32(off as i32)]);
        let bytes = word.to_le_bytes();
        let take = (total - off).min(8);
        out.extend_from_slice(&bytes[..take]);
        off += take;
    }
    out
}

/// Stages bytes into a DOM slot (`0` or `1`) using 64-bit word staging.
fn stage_dom(store: &mut Store, dom: InstanceId, slot: i32, bytes: &[u8]) {
    assert_eq!(
        call(
            store,
            dom,
            "dom_stage_reset",
            &[I32(slot), I32(bytes.len() as i32)]
        ),
        0
    );
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        assert_eq!(
            call(
                store,
                dom,
                "dom_push_u64",
                &[
                    I32(slot),
                    I64(i64::from_le_bytes(word)),
                    I32(chunk.len() as i32)
                ]
            ),
            0
        );
    }
}

fn read_dom(store: &mut Store, dom: InstanceId, handle: i64, key: i32) -> Vec<u8> {
    let len = call(store, dom, "dom_read", &[I64(handle), I32(key)]);
    pull_words(store, dom, "dom", len)
}

fn read_last_error(store: &mut Store, inst: InstanceId, prefix: &str) -> String {
    let len = call(store, inst, &format!("{prefix}_last_error_len"), &[]);
    assert!(len >= 0);
    let byte_fn = format!("{prefix}_last_error_byte");
    let bytes: Vec<u8> = (0..len)
        .map(|i| call(store, inst, &byte_fn, &[I32(i as i32)]) as u8)
        .collect();
    String::from_utf8(bytes).expect("error string utf8")
}

fn read_style(store: &mut Store, css: InstanceId, sheet: i64, node: i64, key: &str) -> String {
    stage_words(store, css, "css", key.as_bytes());
    let len = call(store, css, "css_get", &[I64(sheet), I64(node)]);
    assert!(len >= 0, "{key} error {len}");
    String::from_utf8(pull_words(store, css, "css", len)).expect("css utf8")
}

fn run_cases(kind: &str, mut run: impl FnMut(&[u8], &[u8]) -> Vec<u8>) {
    let script = repo_root().join("tests/document/cases.py");
    let data = Command::new("python3")
        .arg(&script)
        .arg(kind)
        .output()
        .expect("run cases.py");
    assert!(
        data.status.success(),
        "{}",
        String::from_utf8_lossy(&data.stderr)
    );
    let mut bytes = data.stdout.as_slice();
    let mut count = 0usize;
    let mut failed = Vec::new();
    while !bytes.is_empty() {
        let [name, opt, input, want] = std::array::from_fn(|_| {
            let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
            let item = &bytes[4..4 + len];
            bytes = &bytes[4 + len..];
            item
        });
        let got = run(opt, input);
        if got != want {
            let name = std::str::from_utf8(name).unwrap();
            if failed.len() < 3 {
                eprintln!(
                    "{name} {:?} got {:?}, want {:?}",
                    String::from_utf8_lossy(input),
                    String::from_utf8_lossy(&got),
                    String::from_utf8_lossy(want)
                );
            }
            failed.push(name);
        }
        count += 1;
    }
    assert_eq!(count, if kind == "tokens" { 7046 } else { 1967 });
    eprintln!("{kind}: {} failures", failed.len());
    let expected = std::fs::read_to_string(repo_root().join(format!("tests/document/{kind}.fail")))
        .expect("read expected fail list");
    assert_eq!(failed, expected.lines().collect::<Vec<_>>());
}

#[test]
fn dom_lifetime_and_fuel() {
    let mut s = Store::new(InstanceConfig::default());
    let m = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let doc = call(&mut s, m, "dom_create", &[I32(9), I32(0)]);
    let el = call(&mut s, m, "dom_create", &[I32(1), I32(1)]);
    assert_eq!(
        call(&mut s, m, "dom_insert", &[I64(doc), I64(el), I64(0)]),
        0
    );
    assert_eq!(
        call(&mut s, m, "dom_insert", &[I64(el), I64(el), I64(0)]),
        -2
    );
    assert!(!read_last_error(&mut s, m, "dom").is_empty());
    assert_eq!(call(&mut s, m, "dom_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, m, "dom_live_count", &[]), 0);
    let new = call(&mut s, m, "dom_create", &[I32(1), I32(1)]);
    assert_ne!(new, el);
    assert_eq!(call(&mut s, m, "dom_get", &[I64(el), I32(0)]), -1);

    let mut fuel_store = Store::new(InstanceConfig {
        fuel_budget: 1,
        ..Default::default()
    });
    let fm = fuel_store
        .instantiate(dom_module(), &Imports::new())
        .unwrap();
    assert!(
        fuel_store
            .call(fm, "dom_create", &[I32(1), I32(1)])
            .is_err()
    );
}

#[test]
fn dom_random_mutations() {
    let mut s = Store::new(InstanceConfig::default());
    let m = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let nodes: Vec<_> = (0..34)
        .map(|_| call(&mut s, m, "dom_create", &[I32(1), I32(1)]))
        .collect();
    let mut lists = [Vec::new(), Vec::new()];
    let host = nodes[0];
    let shadow = call(&mut s, m, "dom_attach", &[I64(host), I32(1)]);
    stage_dom(&mut s, m, 0, b"slot");
    let slot = call(&mut s, m, "dom_create", &[I32(1), I32(1)]);
    assert_eq!(
        call(&mut s, m, "dom_insert", &[I64(shadow), I64(slot), I64(0)]),
        0
    );
    let mut seed = 0x0001_2345_6789_u64;
    for _ in 0..100_000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let x = nodes[2 + (seed >> 59) as usize];
        let p = ((seed >> 33) & 1) as usize;
        let list = &lists[p];
        let offset = (seed >> 16) as usize % (lists[0].len() + 1);
        let range = call(
            &mut s,
            m,
            "dom_range",
            &[I64(host), I32(0), I64(host), I32(offset as i32)],
        );
        assert!(range > 0);
        let mut end = offset;
        let mut records = Vec::new();
        assert_eq!(call(&mut s, m, "dom_watch", &[I64(host), I32(1)]), 0);
        let before = list
            .get((seed >> 12) as usize % (list.len() + 1))
            .copied()
            .unwrap_or(0);
        assert_eq!(
            call(
                &mut s,
                m,
                "dom_insert",
                &[I64(nodes[p]), I64(x), I64(before)]
            ),
            0
        );
        if x != before {
            if let Some(i) = lists[0].iter().position(|&v| v == x) {
                let l = &lists[0];
                if i < end {
                    end -= 1;
                }
                records.push((
                    8,
                    *l.get(i.wrapping_sub(1)).unwrap_or(&0),
                    *l.get(i + 1).unwrap_or(&0),
                ));
            }
            for l in &mut lists {
                l.retain(|&v| v != x);
            }
            let list = &mut lists[p];
            let idx = list.iter().position(|&v| v == before).unwrap_or(list.len());
            if p == 0 {
                records.push((7, *list.get(idx.wrapping_sub(1)).unwrap_or(&0), before));
                if idx < end {
                    end += 1;
                }
            }
            list.insert(idx, x);
        }
        assert_eq!(
            call(&mut s, m, "dom_boundary", &[I64(range), I32(3)]),
            end as i64
        );
        assert_eq!(call(&mut s, m, "dom_release", &[I64(range)]), 0);
        assert_eq!(
            call(&mut s, m, "dom_get", &[I64(x), I32(13)]),
            if p == 0 { slot } else { 0 }
        );
        assert_eq!(
            call(&mut s, m, "dom_slot_change", &[]),
            if records.is_empty() { 0 } else { slot }
        );
        let mut record = |k| call(&mut s, m, "dom_record", &[I64(host), I32(k), I32(0)]);
        assert_eq!(record(0), records.len() as i64);
        for (kind, prev, next) in records {
            assert_eq!(record(kind), x);
            assert_eq!(record(3), prev);
            assert_eq!(record(4), next);
            assert_eq!(record(1), host);
        }
        let list = &lists[p];
        let idx = list.iter().position(|&v| v == x).unwrap();
        for (k, want) in [
            (2, nodes[p]),
            (5, *list.get(idx.wrapping_sub(1)).unwrap_or(&0)),
            (6, *list.get(idx + 1).unwrap_or(&0)),
        ] {
            assert_eq!(call(&mut s, m, "dom_get", &[I64(x), I32(k)]), want);
        }
    }
}

#[test]
fn html_tokens() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = html_instance(&mut s, d);
    run_cases("tokens", |opt, input| {
        stage_words(&mut s, m, "html", &[&opt[1..], input].concat());
        let len = call(
            &mut s,
            m,
            "html_tokenize",
            &[I32((opt[0] - b'0') as i32), I32(opt.len() as i32 - 1)],
        );
        pull_words(&mut s, m, "html", len)
    });
}

#[test]
fn html_trees() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = html_instance(&mut s, d);
    run_cases("trees", |opt, input| {
        let mut parse = |chunk: usize| {
            stage_words(&mut s, m, "html", &opt[1..]);
            let doc = call(&mut s, m, "html_begin", &[I32(4 | (opt[0] - b'0') as i32)]);
            assert!(doc > 0);
            let mut status = 0;
            for bytes in input.chunks(chunk) {
                stage_words(&mut s, m, "html", bytes);
                status = call(&mut s, m, "html_feed", &[I64(doc), I32(0)]);
                if status < 0 {
                    break;
                }
            }
            while status == 0 || status == 2 {
                status = call(&mut s, m, "html_feed", &[I64(doc), I32(1)]);
            }
            let mut out = read_dom(&mut s, d, doc, 4);
            if status != 1 {
                out = format!("error {status}").into_bytes();
            }
            assert_eq!(call(&mut s, m, "html_free", &[I64(doc)]), 0);
            assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);
            if out.last() == Some(&b'\n') {
                out.pop();
            }
            out
        };
        let bulk = parse(usize::MAX);
        let bytewise = parse(1);
        if bulk != bytewise {
            return b"chunk mismatch".to_vec();
        }
        bulk
    });
}

#[test]
fn script_pause_and_write() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = html_instance(&mut s, d);
    stage_words(&mut s, m, "html", b"");
    let doc = call(&mut s, m, "html_begin", &[I32(1)]);
    stage_words(&mut s, m, "html", b"<p>1<script></script>3");
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(1)]), 2);
    let script = call(&mut s, m, "html_info", &[I64(doc), I32(0)]);
    assert_eq!(read_dom(&mut s, d, script, 0), b"script");
    stage_words(&mut s, m, "html", b"<b>2</b>");
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(2)]), 1);
    assert_eq!(read_dom(&mut s, d, doc, -1), b"123");
}

#[test]
fn incremental_restyle() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = css_instance(&mut s, d);
    let nodes: Vec<_> = (0..10)
        .map(|_| call(&mut s, d, "dom_create", &[I32(1), I32(1)]))
        .collect();
    for &x in &nodes[2..] {
        call(&mut s, d, "dom_insert", &[I64(nodes[0]), I64(x), I64(0)]);
    }
    stage_words(
        &mut s,
        m,
        "css",
        b"* {color:inherit} .a{color:red} .b{color:blue} .c{color:#123}",
    );
    let sheet = call(&mut s, m, "css_parse", &[]);
    assert!(sheet > 0);
    let mut seed = 111u64;
    for _ in 0..10_000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let target = nodes[((seed >> 32) % 10) as usize];
        let x = nodes[2 + (seed >> 61) as usize];
        if seed & 7 == 0 {
            assert_eq!(
                call(
                    &mut s,
                    d,
                    "dom_insert",
                    &[I64(nodes[(seed >> 12) as usize & 1]), I64(x), I64(0)]
                ),
                0
            );
        } else {
            let v = [b'a' + ((seed >> 8) % 4) as u8];
            stage_dom(&mut s, d, 0, b"class");
            stage_dom(&mut s, d, 1, &v);
            assert_eq!(call(&mut s, d, "dom_set_attr", &[I64(target), I32(0)]), 0);
        }
        let cached = read_style(&mut s, m, sheet, x, "color");
        assert_eq!(call(&mut s, m, "css_clear_cache", &[I64(sheet)]), 0);
        assert_eq!(cached, read_style(&mut s, m, sheet, x, "color"));
    }
    assert_eq!(call(&mut s, m, "css_free", &[I64(sheet)]), 0);
    assert_eq!(call(&mut s, m, "css_live_count", &[]), 0);
    assert_eq!(call(&mut s, m, "css_free", &[I64(sheet)]), -1);
}

#[test]
fn chromium_computed_values() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let parser = html_instance(&mut s, d);
    let m = css_instance(&mut s, d);
    stage_words(&mut s, parser, "html", b"");
    let doc = call(&mut s, parser, "html_begin", &[I32(0)]);
    stage_words(
        &mut s,
        parser,
        "html",
        include_bytes!("document/style.html"),
    );
    assert_eq!(call(&mut s, parser, "html_feed", &[I64(doc), I32(1)]), 1);
    let mut node = |h: i64, k: i32| call(&mut s, d, "dom_get", &[I64(h), I32(k)]);
    let html_el = node(doc, 4);
    let head = node(html_el, 3);
    let body = node(html_el, 4);
    let rules = node(head, 3);
    let main = node(body, 3);
    let p = node(main, 3);
    let css_text = read_dom(&mut s, d, rules, -1);
    stage_words(&mut s, m, "css", &css_text);
    let sheet = call(&mut s, m, "css_parse", &[]);
    for line in include_str!("document/style.golden").lines() {
        let (key, want) = line.split_once('=').unwrap();
        assert_eq!(read_style(&mut s, m, sheet, p, key), want, "{key}");
    }
    assert_eq!(call(&mut s, m, "css_free", &[I64(sheet)]), 0);
    assert_eq!(call(&mut s, parser, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_live_count", &[]), 0);
}

#[test]
fn adopted_styles_and_registered_properties() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = css_instance(&mut s, d);
    let h = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    stage_words(
        &mut s,
        m,
        "css",
        b"@layer base { * { opacity: .75 } } * { opacity: revert-layer; width:var(--size); color:red!important;position:fixed;position:bad }",
    );
    let author = call(&mut s, m, "css_parse", &[]);
    stage_words(&mut s, m, "css", b"--size\n<length>\n18px");
    assert_eq!(call(&mut s, m, "css_register", &[I64(author), I32(0)]), 0);
    assert_eq!(read_style(&mut s, m, author, h, "width"), "18px");
    assert_eq!(read_style(&mut s, m, author, h, "opacity"), "0.75");
    assert_eq!(read_style(&mut s, m, author, h, "position"), "fixed");
    stage_words(&mut s, m, "css", b"* { color:blue!important }");
    let user = call(&mut s, m, "css_parse", &[]);
    assert_eq!(
        call(&mut s, m, "css_adopt", &[I64(author), I64(user), I32(1)]),
        0
    );
    assert_eq!(read_style(&mut s, m, author, h, "color"), "rgb(0, 0, 255)");
    assert_eq!(call(&mut s, m, "css_free", &[I64(user)]), -2);
    assert_eq!(call(&mut s, m, "css_edit", &[I64(user), I32(0), I32(1)]), 0);
    assert_eq!(read_style(&mut s, m, author, h, "color"), "rgb(255, 0, 0)");
}

#[test]
fn parser_configuration_and_encoding() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let m = html_instance(&mut s, d);
    stage_words(&mut s, m, "html", b"");
    let doc = call(&mut s, m, "html_begin", &[I32(0)]);
    stage_words(&mut s, m, "html", b"<meta charset=iso-8859-1>");
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(1)]), 3);
    let len = call(&mut s, m, "html_info", &[I64(doc), I32(2)]);
    assert_eq!(pull_words(&mut s, m, "html", len), b"windows-1252");
    assert_eq!(call(&mut s, m, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);

    stage_words(&mut s, m, "html", b"");
    let doc = call(&mut s, m, "html_begin", &[I32(5)]);
    for (kind, key) in [(0, "script"), (1, "data-x")] {
        stage_words(&mut s, m, "html", key.as_bytes());
        assert_eq!(call(&mut s, m, "html_filter", &[I64(doc), I32(kind)]), 0);
    }
    stage_words(&mut s, m, "html", b"<p DATA-X='v'>a<script>1 < 2</script>b");
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(1)]), 1);
    assert_eq!(
        read_dom(&mut s, d, doc, 3),
        b"<html><head></head><body><p>ab</p></body></html>"
    );
}

#[test]
fn utf16_dom_and_guest_limits() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let bytes: Vec<u8> = "a🌳b".encode_utf16().flat_map(u16::to_le_bytes).collect();
    let word = i64::from_le_bytes(bytes.clone().try_into().unwrap());
    assert_eq!(
        call(&mut s, d, "dom_push_u64", &[I32(0), I64(word), I32(9)]),
        -5
    );
    assert_eq!(
        call(&mut s, d, "dom_push_u64", &[I32(0), I64(word), I32(8)]),
        0
    );
    assert_eq!(call(&mut s, d, "dom_decode_utf16", &[I32(0)]), 6);
    let text = call(&mut s, d, "dom_create", &[I32(3), I32(0)]);
    assert!(
        call(
            &mut s,
            d,
            "dom_range",
            &[I64(text), I32(0), I64(text), I32(4)]
        ) > 0
    );
    assert_eq!(
        call(
            &mut s,
            d,
            "dom_range",
            &[I64(text), I32(0), I64(text), I32(5)]
        ),
        -5
    );
    assert_eq!(read_dom(&mut s, d, text, 1), "a🌳b".as_bytes());
    assert_eq!(call(&mut s, d, "dom_encode_utf16", &[]), 4);
    for (i, b) in bytes.iter().enumerate() {
        assert_eq!(call(&mut s, d, "dom_byte", &[I32(i as i32)]), i64::from(*b));
    }

    // HTML parser clamps excessive nesting (> 510) cleanly instead of aborting,
    // while direct `dom_insert` enforces DOM `MAX_DEPTH = 512`.
    let m = html_instance(&mut s, d);
    stage_words(&mut s, m, "html", b"");
    let doc = call(&mut s, m, "html_begin", &[I32(4)]);
    stage_words(&mut s, m, "html", &b"<div>".repeat(550));
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(1)]), 1);
    // Feeding a finished parser returns Invalid (`-5`), not Limit (`-3`).
    stage_words(&mut s, m, "html", b"x");
    assert_eq!(call(&mut s, m, "html_feed", &[I64(doc), I32(1)]), -5);
    assert_eq!(call(&mut s, m, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);

    stage_dom(&mut s, d, 0, b"div");
    let mut cur = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    let root = cur;
    let mut hit_depth_limit = false;
    for _ in 0..520 {
        stage_dom(&mut s, d, 0, b"div");
        let child = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
        let rc = call(&mut s, d, "dom_insert", &[I64(cur), I64(child), I64(0)]);
        if rc == -3 {
            hit_depth_limit = true;
            assert_eq!(call(&mut s, d, "dom_free", &[I64(child)]), 0);
            break;
        }
        assert_eq!(rc, 0);
        cur = child;
    }
    assert!(hit_depth_limit);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(root)]), 0);

    let c = css_instance(&mut s, d);
    stage_words(
        &mut s,
        c,
        "css",
        format!("{}a{}", ":not(".repeat(80), ")".repeat(80)).as_bytes(),
    );
    assert_eq!(call(&mut s, c, "css_matches", &[I64(text), I64(0)]), -3);
}

#[test]
fn document_engine_hardening_regressions() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let h = html_instance(&mut s, d);
    let c = css_instance(&mut s, d);

    // 1. `dom_append_data`, inverted range rejection, and open/closed shadow mode.
    stage_dom(&mut s, d, 0, b"hello");
    let t = call(&mut s, d, "dom_create", &[I32(3), I32(0)]);
    stage_dom(&mut s, d, 0, b" world");
    assert_eq!(call(&mut s, d, "dom_append_data", &[I64(t)]), 0);
    assert_eq!(read_dom(&mut s, d, t, 1), b"hello world");
    assert_eq!(
        call(&mut s, d, "dom_range", &[I64(t), I32(5), I64(t), I32(2)]),
        -5
    );
    assert!(!read_last_error(&mut s, d, "dom").is_empty());

    stage_dom(&mut s, d, 0, b"div");
    let host = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    let closed_shadow = call(&mut s, d, "dom_attach", &[I64(host), I32(2)]);
    assert!(closed_shadow > 0);
    assert_eq!(
        call(&mut s, d, "dom_get", &[I64(closed_shadow), I32(15)]),
        1
    );
    assert_eq!(call(&mut s, d, "dom_free", &[I64(host)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(t)]), 0);

    // 2. HTML streaming UTF-16 BOM before `>`, foreign filter, and error diagnostics.
    stage_words(&mut s, h, "html", b"");
    let doc = call(&mut s, h, "html_begin", &[I32(0)]);
    stage_words(&mut s, h, "html", &[0xFF, 0xFE, b'<', 0]);
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(0)]), 3);
    assert_eq!(call(&mut s, h, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, h, "html_info", &[I64(999_999), I32(0)]), -1);
    assert!(!read_last_error(&mut s, h, "html").is_empty());

    // `<template>` barrier must prevent heading/table end tags from popping `<html>`.
    stage_words(&mut s, h, "html", b"");
    let doc = call(&mut s, h, "html_begin", &[I32(4)]);
    stage_words(
        &mut s,
        h,
        "html",
        b"<h1><template></h2><td><html a=1></body><!--ok-->",
    );
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(1)]), 1);
    assert_eq!(call(&mut s, h, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);

    // Unified ABI boundary checks across dom/html/css.
    assert_eq!(call(&mut s, d, "dom_stage_reset", &[I32(0), I32(-1)]), -5);
    assert_eq!(
        call(&mut s, d, "dom_push_u64", &[I32(0), I64(0), I32(0)]),
        -5
    );
    assert_eq!(call(&mut s, d, "dom_last_error_byte", &[I32(9999)]), -1);
    assert_eq!(call(&mut s, h, "html_byte", &[I32(9999)]), -5);

    // 3. CSS `var()` billion-laughs DoS cap, comment token boundary, top-level
    // shorthand splitting, `rem` from `:root`, `@supports` value validation, and `NaN` opacity.
    stage_words(&mut s, h, "html", b"");
    let doc = call(&mut s, h, "html_begin", &[I32(4)]);
    stage_words(&mut s, h, "html", b"<!doctype html><p>hi</p>");
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(1)]), 1);
    let html_el = call(&mut s, d, "dom_get", &[I64(doc), I32(4)]);
    let body = call(&mut s, d, "dom_get", &[I64(html_el), I32(4)]);
    let p = call(&mut s, d, "dom_get", &[I64(body), I32(3)]);

    let mut css_src = String::from(
        "html { font-size: 20px; } \
         html/**/p { width: 2rem; border-color: rgb(1, 2, 3) red; opacity: NaN; --v0: x;",
    );
    for i in 1..=16 {
        css_src.push_str(&format!(" --v{i}: var(--v{}) var(--v{});", i - 1, i - 1));
    }
    css_src.push_str(
        " font-family: var(--v16); } \
         @supports (position: bogus) { p { color: red; } }",
    );
    stage_words(&mut s, c, "css", css_src.as_bytes());
    let sheet = call(&mut s, c, "css_parse", &[]);
    assert!(sheet > 0);
    assert_eq!(read_style(&mut s, c, sheet, p, "width"), "40px");
    assert_eq!(
        read_style(&mut s, c, sheet, p, "border-top-color"),
        "rgb(1, 2, 3)"
    );
    assert_eq!(
        read_style(&mut s, c, sheet, p, "border-right-color"),
        "rgb(255, 0, 0)"
    );
    assert_eq!(read_style(&mut s, c, sheet, p, "opacity"), "1");
    assert_eq!(read_style(&mut s, c, sheet, p, "font-family"), "serif");
    assert_eq!(read_style(&mut s, c, sheet, p, "color"), "rgb(0, 0, 0)");

    assert_eq!(call(&mut s, c, "css_free", &[I64(999_999)]), -1);
    assert!(!read_last_error(&mut s, c, "css").is_empty());
    assert_eq!(call(&mut s, c, "css_free", &[I64(sheet)]), 0);
    assert_eq!(call(&mut s, h, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_live_count", &[]), 0);
}

#[test]
fn dom_wasm_exports_and_external_review_regressions() {
    let mut s = Store::new(InstanceConfig::default());
    let d = s.instantiate(dom_module(), &Imports::new()).unwrap();
    let h = html_instance(&mut s, d);
    let c = css_instance(&mut s, d);

    // Exercise all WASM DOM exports: `dom_clone`, `dom_adopt`, `dom_replace`,
    // `dom_remove`, `dom_set_state`, `dom_iterator`, `dom_next`, `dom_flat`,
    // `dom_event`, and `dom_reaction`.
    let doc1 = call(&mut s, d, "dom_create", &[I32(9), I32(0)]);
    let doc2 = call(&mut s, d, "dom_create", &[I32(9), I32(0)]);
    stage_dom(&mut s, d, 0, b"x-host");
    let host = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    assert_eq!(
        call(&mut s, d, "dom_insert", &[I64(doc1), I64(host), I64(0)]),
        0
    );
    // Custom element connected reaction queued on insert.
    assert_eq!(call(&mut s, d, "dom_reaction", &[I32(0)]), host);
    assert_eq!(call(&mut s, d, "dom_reaction", &[I32(1)]), doc1);

    let shadow = call(&mut s, d, "dom_attach", &[I64(host), I32(1)]);
    stage_dom(&mut s, d, 0, b"slot");
    let slot = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    assert_eq!(
        call(&mut s, d, "dom_insert", &[I64(shadow), I64(slot), I64(0)]),
        0
    );
    stage_dom(&mut s, d, 0, b"span");
    let a = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    stage_dom(&mut s, d, 0, b"em");
    let b = call(&mut s, d, "dom_create", &[I32(1), I32(1)]);
    assert_eq!(
        call(&mut s, d, "dom_insert", &[I64(host), I64(a), I64(0)]),
        0
    );
    assert_eq!(call(&mut s, d, "dom_flat", &[I64(slot), I32(-1)]), 1);
    assert_eq!(call(&mut s, d, "dom_flat", &[I64(slot), I32(0)]), a);
    assert!(
        call(
            &mut s,
            d,
            "dom_event",
            &[I64(slot), I32(1), I32(-1), I32(0)]
        ) >= 3
    );

    // `dom_replace`, `dom_clone`, `dom_adopt`, `dom_remove`, `dom_set_state`.
    assert_eq!(
        call(&mut s, d, "dom_replace", &[I64(host), I64(b), I64(a)]),
        0
    );
    assert_eq!(call(&mut s, d, "dom_flat", &[I64(slot), I32(0)]), b);
    let b_clone = call(&mut s, d, "dom_clone", &[I64(b), I32(1)]);
    assert!(b_clone > 0);
    assert_eq!(call(&mut s, d, "dom_adopt", &[I64(doc2), I64(b_clone)]), 0);
    assert_eq!(call(&mut s, d, "dom_get", &[I64(b_clone), I32(7)]), doc2);
    assert_eq!(call(&mut s, d, "dom_set_state", &[I64(b), I32(1)]), 0);
    stage_words(&mut s, c, "css", b":hover");
    assert_eq!(call(&mut s, c, "css_matches", &[I64(b), I64(0)]), 1);

    // `dom_iterator` / `dom_next` pre-order walk.
    let iter = call(&mut s, d, "dom_iterator", &[I64(doc1)]);
    assert_eq!(call(&mut s, d, "dom_next", &[I64(iter)]), host);
    assert_eq!(call(&mut s, d, "dom_next", &[I64(iter)]), b);
    assert_eq!(call(&mut s, d, "dom_next", &[I64(iter)]), 0);
    assert_eq!(call(&mut s, d, "dom_release", &[I64(iter)]), 0);

    assert_eq!(call(&mut s, d, "dom_remove", &[I64(b)]), 0);
    for id in [a, b, b_clone, doc1, doc2] {
        assert_eq!(call(&mut s, d, "dom_free", &[I64(id)]), 0);
    }

    // End-to-end WASM streaming > 4 MiB script body without `>` in chunks.
    stage_words(&mut s, h, "html", b"");
    let doc = call(&mut s, h, "html_begin", &[I32(4)]);
    stage_words(&mut s, h, "html", b"<script>");
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(0)]), 0);
    let chunk = vec![b'a'; 128 * 1024];
    for _ in 0..40 {
        stage_words(&mut s, h, "html", &chunk);
        assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(0)]), 0);
    }
    stage_words(&mut s, h, "html", b"</script>");
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(1)]), 1);
    assert_eq!(read_dom(&mut s, d, doc, -1).len(), 40 * 128 * 1024);
    assert_eq!(call(&mut s, h, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);

    // End-to-end WASM CSS checks: comma `@media`, `only print`, pre-order mixed
    // rules, inherited `var()`, nested `@layer`, shorthand `var()`, `:host(.dark)`.
    stage_words(&mut s, h, "html", b"");
    let doc = call(&mut s, h, "html_begin", &[I32(4)]);
    stage_words(
        &mut s,
        h,
        "html",
        b"<!doctype html><div class=dark><a id=x>ok</a></div>",
    );
    assert_eq!(call(&mut s, h, "html_feed", &[I64(doc), I32(1)]), 1);
    let html_el = call(&mut s, d, "dom_get", &[I64(doc), I32(4)]);
    let body = call(&mut s, d, "dom_get", &[I64(html_el), I32(4)]);
    let div = call(&mut s, d, "dom_get", &[I64(body), I32(3)]);
    let a_el = call(&mut s, d, "dom_get", &[I64(div), I32(3)]);

    stage_words(
        &mut s,
        c,
        "css",
        b"html { --base: 4px; --gap: var(--base); --pad: 3px 6px; } \
          div { --base: 2px; padding: var(--pad); margin-top: var(--gap); } \
          @media (min-width: 600px), (max-width: 300px) { \
            @media (min-width: 0px) { a { color: red; } } \
            a { color: blue; } \
          } \
          @media only print { a { color: green; } } \
          @layer outer { a { opacity: 0.5; } @layer inner { a { opacity: 0.25; } } }",
    );
    let sheet = call(&mut s, c, "css_parse", &[]);
    assert!(sheet > 0);
    assert_eq!(read_style(&mut s, c, sheet, div, "margin-top"), "4px");
    assert_eq!(read_style(&mut s, c, sheet, div, "padding-left"), "6px");
    assert_eq!(
        read_style(&mut s, c, sheet, a_el, "color"),
        "rgb(0, 0, 255)"
    );
    assert_eq!(read_style(&mut s, c, sheet, a_el, "opacity"), "0.5");

    stage_words(&mut s, c, "css", b":host(.dark)");
    assert_eq!(call(&mut s, c, "css_matches", &[I64(div), I64(div)]), 1);

    assert_eq!(call(&mut s, c, "css_free", &[I64(sheet)]), 0);
    assert_eq!(call(&mut s, h, "html_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_free", &[I64(doc)]), 0);
    assert_eq!(call(&mut s, d, "dom_live_count", &[]), 0);
}

#[test]
fn wpt_harness_four_styles() {
    let fetch = repo_root().join("tests/document/fetch.py");
    let fixture = Command::new("python3")
        .arg(&fetch)
        .arg("resources/testharness.js")
        .output()
        .expect("fetch testharness.js");
    assert!(
        fixture.status.success(),
        "{}",
        String::from_utf8_lossy(&fixture.stderr)
    );
    let path_line = String::from_utf8(fixture.stdout).expect("utf8 path");
    let harness_path = path_line.trim().split_once(' ').expect("name and path").1;
    let harness = std::fs::read_to_string(harness_path).expect("read testharness.js");
    let script = format!(
        "globalThis.self=globalThis;\n{harness}\n\
         test(()=>assert_true(true),\"sync\");\n\
         async_test(function(t){{t.done()}},\"async\");\n\
         promise_test(async()=>{{await null;assert_equals(2,2)}},\"promise\");\n\
         async_test(function(t){{setTimeout(t.step_func_done(function(){{assert_true(true)}}),1)}},\"timer\");\n\
         add_completion_callback(function(tests,status){{\n\
             tests.forEach(function(t){{console.log(t.name,t.status)}}); console.log(\"complete\",status.status);\n\
         }});\n"
    );
    let mut child = Command::new(shojs_bin())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn shojs");
    use std::io::Write as _;
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write script");
    let out = child.wait_with_output().expect("wait shojs");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).expect("stdout utf8"),
        "sync 0\nasync 0\npromise 0\ntimer 0\ncomplete 0\n"
    );
}
