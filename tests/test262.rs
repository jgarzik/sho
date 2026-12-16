//! Hash-locked upstream TC39 Test262 compliance runner executing official
//! ECMAScript tests on `wasm/js`'s compiled JS-to-WASM engine inside `sho`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use sho::{CapTable, DomainSpec, Engine, InstanceConfig, Kernel, Module, Val};

/// Test262 flags that require runtime/module features not yet implemented.
const UNSUPPORTED_FLAGS: &[&str] = &[
    "module",
    "CanBlockIsFalse",
    "CanBlockIsTrue",
    "non-deterministic",
];

/// Test262 feature tags that require proposals/built-ins not yet implemented.
const UNSUPPORTED_FEATURES: &[&str] = &[
    "Float16Array",
    "IsHTMLDDA",
    "Promise.allSettled",
    "Promise.any",
    "Promise.try",
    "Promise.withResolvers",
    "RegExp.escape",
    "cross-realm",
    "decorators",
    "dynamic-import",
    "explicit-resource-management",
    "immutable-arraybuffer",
    "import-assertions",
    "import-attributes",
    "iterator-helpers",
    "json-parse-with-source",
    "regexp-buffer-boundaries",
    "regexp-duplicate-named-groups",
    "regexp-modifiers",
    "resizable-arraybuffer",
    "set-methods",
    "tail-call-optimization",
    "top-level-await",
    "u180e",
];

/// Curated Test262 directories executed end-to-end on compiled JS-to-WASM.
const CURATED_SUBDIRS: &[&str] = &[
    "test/language/expressions/addition",
    "test/language/expressions/subtraction",
    "test/language/expressions/multiplication",
    "test/language/expressions/division",
    "test/language/expressions/modulus",
    "test/language/expressions/strict-equals",
    "test/language/expressions/strict-does-not-equals",
    "test/language/expressions/logical-and",
    "test/language/expressions/logical-or",
    "test/language/expressions/logical-not",
    "test/language/expressions/coalesce",
    "test/language/expressions/conditional",
    "test/language/expressions/typeof",
    "test/language/expressions/void",
    "test/language/expressions/bitwise-and",
    "test/language/expressions/bitwise-or",
    "test/language/expressions/bitwise-xor",
    "test/language/expressions/left-shift",
    "test/language/expressions/right-shift",
    "test/language/expressions/unsigned-right-shift",
    "test/language/expressions/generators",
    "test/language/expressions/yield",
    "test/language/statements/if",
    "test/language/statements/while",
    "test/language/statements/do-while",
    "test/language/statements/switch",
    "test/language/statements/try",
    "test/language/statements/throw",
    "test/language/statements/return",
    "test/language/statements/for-of",
    "test/language/statements/generators",
    "test/language/types",
    "test/built-ins/Boolean",
    "test/built-ins/JSON",
    "test/built-ins/Math/abs",
    "test/built-ins/Math/floor",
    "test/built-ins/Math/ceil",
    "test/built-ins/Math/sqrt",
    "test/built-ins/Math/min",
    "test/built-ins/Math/max",
    "test/built-ins/Object/keys",
    "test/built-ins/Object/is",
    "test/built-ins/Object/create",
    "test/built-ins/Object/freeze",
    "test/built-ins/Array/isArray",
    "test/built-ins/Array/prototype/push",
    "test/built-ins/Array/prototype/pop",
    "test/built-ins/Array/prototype/join",
    "test/built-ins/Array/prototype/map",
    "test/built-ins/Array/prototype/filter",
    "test/built-ins/Array/prototype/keys",
    "test/built-ins/Array/prototype/values",
    "test/built-ins/Array/prototype/entries",
    "test/built-ins/Symbol",
    "test/built-ins/Promise",
    "test/built-ins/GeneratorFunction",
    "test/built-ins/GeneratorPrototype",
    "test/built-ins/Map",
    "test/built-ins/Set",
    "test/language/literals/regexp",
    "test/built-ins/RegExp",
    "test/built-ins/String/prototype/match",
    "test/built-ins/String/prototype/matchAll",
    "test/built-ins/String/prototype/replace",
    "test/built-ins/String/prototype/replaceAll",
    "test/built-ins/String/prototype/search",
    "test/built-ins/String/prototype/split",
    "test/language/expressions/await",
    "test/language/expressions/async-function",
    "test/language/expressions/async-arrow-function",
    "test/language/expressions/async-generator",
    "test/language/statements/async-function",
    "test/language/statements/async-generator",
    "test/language/statements/for-await-of",
    "test/built-ins/AsyncFunction",
    "test/built-ins/AsyncGeneratorFunction",
    "test/built-ins/AsyncGeneratorPrototype",
    "test/built-ins/AsyncIteratorPrototype",
    "test/built-ins/AsyncFromSyncIteratorPrototype",
    "test/built-ins/Proxy",
    "test/built-ins/Reflect",
    "test/built-ins/WeakMap",
    "test/built-ins/WeakSet",
    "test/built-ins/BigInt",
    "test/built-ins/Date",
    "test/built-ins/ArrayBuffer",
    "test/built-ins/DataView",
    "test/built-ins/TypedArray",
    "test/built-ins/TypedArrayConstructors",
    "test/built-ins/String/fromCodePoint",
    "test/built-ins/String/raw",
    "test/built-ins/String/prototype/codePointAt",
    "test/language/expressions/new.target",
    "test/language/expressions/tagged-template",
    "test/built-ins/ShadowRealm",
    "test/built-ins/WeakRef",
    "test/built-ins/FinalizationRegistry",
    "test/built-ins/SharedArrayBuffer",
    "test/built-ins/Atomics",
    "test/language/statements/class/elements",
    "test/language/expressions/class/elements",
    "test/intl402/Intl",
    "test/intl402/Locale",
    "test/intl402/PluralRules",
    "test/intl402/ListFormat",
    "test/intl402/RelativeTimeFormat",
    "test/intl402/Segmenter",
    "test/built-ins/Temporal/Now",
    "test/built-ins/Temporal/Instant",
    "test/built-ins/Temporal/PlainDate",
    "test/built-ins/Temporal/PlainTime",
    "test/built-ins/Temporal/PlainMonthDay",
];

/// Zero-failure gated directories: any failure in these directories fails CI immediately.
const ZERO_FAILURE_SUBDIRS: &[&str] = &[
    "test/language/expressions/addition",
    "test/language/expressions/subtraction",
    "test/language/expressions/multiplication",
    "test/language/expressions/division",
    "test/language/expressions/modulus",
    "test/language/expressions/strict-equals",
    "test/language/expressions/strict-does-not-equals",
    "test/language/expressions/logical-and",
    "test/language/expressions/logical-or",
    "test/language/expressions/logical-not",
    "test/language/expressions/coalesce",
    "test/language/expressions/conditional",
    "test/language/expressions/typeof",
    "test/language/expressions/void",
    "test/language/expressions/await",
    "test/language/expressions/bitwise-and",
    "test/language/expressions/bitwise-or",
    "test/language/expressions/bitwise-xor",
    "test/language/expressions/left-shift",
    "test/language/expressions/right-shift",
    "test/language/expressions/unsigned-right-shift",
    "test/language/expressions/new.target",
    "test/language/expressions/tagged-template",
    "test/language/statements/return",
    "test/language/statements/throw",
    "test/built-ins/Array/isArray",
    "test/built-ins/Array/prototype/entries",
    "test/built-ins/Array/prototype/keys",
    "test/built-ins/Array/prototype/values",
    "test/built-ins/AsyncFromSyncIteratorPrototype",
    "test/built-ins/AsyncFunction",
    "test/built-ins/AsyncGeneratorFunction",
    "test/built-ins/AsyncGeneratorPrototype",
    "test/built-ins/AsyncIteratorPrototype",
    "test/built-ins/Atomics",
    "test/built-ins/BigInt",
    "test/built-ins/FinalizationRegistry",
    "test/built-ins/GeneratorPrototype",
    "test/built-ins/Math/abs",
    "test/built-ins/Math/ceil",
    "test/built-ins/Math/floor",
    "test/built-ins/Math/sqrt",
    "test/built-ins/Object/is",
    "test/built-ins/RegExp/Symbol.species",
    "test/built-ins/RegExp/dotall",
    "test/built-ins/RegExp/lookBehind",
    "test/built-ins/RegExp/match-indices",
    "test/built-ins/RegExp/named-groups",
    "test/built-ins/RegExp/prototype/Symbol.match",
    "test/built-ins/RegExp/prototype/Symbol.matchAll",
    "test/built-ins/RegExp/prototype/Symbol.replace",
    "test/built-ins/RegExp/prototype/Symbol.search",
    "test/built-ins/RegExp/prototype/test",
    "test/built-ins/RegExp/prototype/toString",
    "test/built-ins/SharedArrayBuffer",
    "test/built-ins/String/fromCodePoint",
    "test/built-ins/String/raw",
    "test/built-ins/String/prototype/codePointAt",
    "test/built-ins/String/prototype/match",
    "test/built-ins/String/prototype/matchAll",
    "test/built-ins/String/prototype/replace",
    "test/built-ins/String/prototype/replaceAll",
    "test/built-ins/String/prototype/search",
    "test/built-ins/String/prototype/split",
    "test/built-ins/WeakRef",
    "test/built-ins/WeakSet",
];

/// Monotonic minimum pass count across `CURATED_SUBDIRS`.
const MIN_PASS_FLOOR: usize = 16_000;

fn js_wasm_module() -> Arc<Module> {
    static JS_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(JS_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/js");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .output()
            .expect("build wasm/js");
        assert!(
            output.status.success(),
            "building wasm/js failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/sho_js.wasm");
        let bytes = fs::read(&wasm_path).expect("read sho_js.wasm");
        Engine::new().compile(&bytes).expect("compile sho_js.wasm")
    }))
}

fn regexp_wasm_module() -> Arc<Module> {
    static REGEXP_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(REGEXP_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/regexp");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .output()
            .expect("build wasm/regexp");
        assert!(
            output.status.success(),
            "building wasm/regexp failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/sho_regexp.wasm");
        let bytes = fs::read(&wasm_path).expect("read sho_regexp.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("compile sho_regexp.wasm")
    }))
}

fn unicode_wasm_module() -> Arc<Module> {
    static UNICODE_MOD: OnceLock<Arc<Module>> = OnceLock::new();
    Arc::clone(UNICODE_MOD.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let wasm_dir = root.join("wasm/unicode");
        let manifest = wasm_dir.join("Cargo.toml");
        let output = Command::new("cargo")
            .current_dir(&wasm_dir)
            .args([
                "build",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--locked",
            ])
            .output()
            .expect("build wasm/unicode");
        assert!(
            output.status.success(),
            "building wasm/unicode failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/sho_unicode.wasm");
        let bytes = fs::read(&wasm_path).expect("read sho_unicode.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("compile sho_unicode.wasm")
    }))
}

fn ensure_test262_dir() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("tests/test262/fetch.py");
    let out = Command::new("python3")
        .arg(&script)
        .output()
        .expect("run tests/test262/fetch.py");
    assert!(
        out.status.success(),
        "tests/test262/fetch.py failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim())
}

#[derive(Default, Debug)]
struct Frontmatter {
    negative_phase: Option<String>,
    negative_type: Option<String>,
    flags: Vec<String>,
    features: Vec<String>,
    includes: Vec<String>,
}

fn parse_frontmatter(src: &str) -> Frontmatter {
    let mut fm = Frontmatter::default();
    let Some(start) = src.find("/*---") else {
        return fm;
    };
    let rest = &src[start + 5..];
    let Some(end) = rest.find("---*/") else {
        return fm;
    };
    let yaml = &rest[..end];

    let mut cur_list: Option<&str> = None;
    let mut in_negative = false;

    for raw in yaml.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if indent == 0 {
            cur_list = None;
            in_negative = false;
            if trimmed == "negative:" {
                in_negative = true;
            } else if let Some(val) = trimmed.strip_prefix("flags:") {
                parse_inline_or_start_list(val.trim(), &mut fm.flags, &mut cur_list, "flags");
            } else if let Some(val) = trimmed.strip_prefix("features:") {
                parse_inline_or_start_list(val.trim(), &mut fm.features, &mut cur_list, "features");
            } else if let Some(val) = trimmed.strip_prefix("includes:") {
                parse_inline_or_start_list(val.trim(), &mut fm.includes, &mut cur_list, "includes");
            }
        } else if in_negative {
            if let Some(p) = trimmed.strip_prefix("phase:") {
                fm.negative_phase = Some(p.trim().trim_matches('"').trim_matches('\'').to_owned());
            } else if let Some(t) = trimmed.strip_prefix("type:") {
                fm.negative_type = Some(t.trim().trim_matches('"').trim_matches('\'').to_owned());
            }
        } else if let Some(item) = trimmed.strip_prefix("- ") {
            let item = item.trim().trim_matches('"').trim_matches('\'').to_owned();
            match cur_list {
                Some("flags") => fm.flags.push(item),
                Some("features") => fm.features.push(item),
                Some("includes") => fm.includes.push(item),
                _ => {}
            }
        }
    }
    fm
}

fn parse_inline_or_start_list(
    val: &str,
    out: &mut Vec<String>,
    cur_list: &mut Option<&'static str>,
    list_name: &'static str,
) {
    if val.is_empty() {
        *cur_list = Some(list_name);
        return;
    }
    let inner = val.trim_start_matches('[').trim_end_matches(']');
    for part in inner.split(',') {
        let s = part.trim().trim_matches('"').trim_matches('\'');
        if !s.is_empty() {
            out.push(s.to_owned());
        }
    }
}

fn collect_js_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_js_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("js") {
            out.push(p);
        }
    }
}

fn strip_frontmatter(src: &str) -> &str {
    if let Some(start) = src.find("/*---")
        && let Some(end_rel) = src[start + 5..].find("---*/")
    {
        return &src[start + 5 + end_rel + 5..];
    }
    src
}

fn is_unsupported(fm: &Frontmatter, src: &str) -> Option<&'static str> {
    for flag in &fm.flags {
        if let Some(&u) = UNSUPPORTED_FLAGS.iter().find(|&&u| u == flag) {
            return Some(u);
        }
    }
    for feat in &fm.features {
        if let Some(&u) = UNSUPPORTED_FEATURES.iter().find(|&&u| u == feat) {
            return Some(u);
        }
    }
    let body = strip_frontmatter(src);
    if body.contains("$262") {
        return Some("$262-host");
    }
    if body.contains("with (") || body.contains("with(") {
        return Some("with-stmt");
    }
    None
}

fn run_single_test(
    kernel: &Kernel,
    js_mod: &Arc<Module>,
    harness_prefix: &str,
    src: &str,
    fm: &Frontmatter,
) -> Result<(), String> {
    let (in_tx, in_rx) = kernel.create_channel(4, 2 * 1024 * 1024);
    let (out_tx, out_rx) = kernel.create_channel(4, 256 * 1024);

    let mut caps = CapTable::new();
    caps.set_allow_code_load(true);
    let h_in = caps.insert(in_rx).unwrap();
    let h_out = caps.insert(out_tx).unwrap();

    let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc")
        .with_linked_module("unicode", unicode_wasm_module())
        .with_linked_module("regexp", regexp_wasm_module());
    spec.caps = caps;
    spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
    let needs_large_unicode_budget = fm.includes.iter().any(|inc| inc == "regExpUtils.js");
    spec.config = InstanceConfig {
        fuel_budget: if needs_large_unicode_budget {
            250_000_000
        } else {
            20_000_000
        },
        fuel_slice: 500_000,
        max_memory_pages: 512,
        ..InstanceConfig::default()
    };

    let handle = kernel.spawn(spec).map_err(|e| format!("spawn: {e}"))?;

    let is_async = fm.flags.iter().any(|f| f == "async");
    let mut expect_replies = 0usize;
    let mut prefix = String::new();
    if !fm.flags.iter().any(|f| f == "raw") && !harness_prefix.is_empty() {
        prefix.push_str(harness_prefix);
    }
    if is_async {
        prefix.push_str(
            "\nvar __sho_done_called = false;\n\
             var __sho_done_err = null;\n\
             function $DONE(err) {\n\
               if (__sho_done_called) { if (!__sho_done_err) __sho_done_err = '$DONE called multiple times'; return; }\n\
               __sho_done_called = true;\n\
                if (err) {\n\
                 __sho_done_err = 'async error';\n\
                 try {\n\
                   __sho_done_err = (err && typeof err === 'object' && 'message' in err)\n\
                     ? ((err.name || 'Error') + ': ' + err.message)\n\
                     : String(err);\n\
                 } catch (_) {\n\
                   __sho_done_err = 'unprintable error';\n\
                 }\n\
               }\n\
             }\n",
        );
    }
    if !prefix.is_empty() {
        in_tx
            .send_blocking(prefix.into_bytes())
            .map_err(|e| format!("send harness: {e:?}"))?;
        expect_replies += 1;
    }

    let test_code = if fm.flags.iter().any(|f| f == "onlyStrict") {
        format!("\"use strict\";\n{src}")
    } else {
        src.to_owned()
    };
    in_tx
        .send_blocking(test_code.into_bytes())
        .map_err(|e| format!("send test: {e:?}"))?;
    expect_replies += 1;

    if is_async {
        in_tx
            .send_blocking(
                b"__sho_done_called ? (__sho_done_err ? 'ASYNC_ERR:' + __sho_done_err : 'ASYNC_OK') : 'ASYNC_NOT_CALLED'"
                    .to_vec(),
            )
            .map_err(|e| format!("send async check: {e:?}"))?;
        expect_replies += 1;
    }
    drop(in_tx);

    let outcome = handle.join();
    if let Err(trap) = outcome.result {
        return Err(format!("wasm trap: {trap}"));
    }

    let mut replies = Vec::new();
    while let Ok(msg) = out_rx.recv_host() {
        replies.push(String::from_utf8_lossy(&msg).into_owned());
    }
    if replies.len() != expect_replies {
        return Err(format!(
            "expected {expect_replies} replies, got {}: {replies:?}",
            replies.len()
        ));
    }
    let has_prefix =
        expect_replies >= 2 + usize::from(is_async) || (!is_async && expect_replies == 2);
    if has_prefix && replies[0].starts_with("Error: ") {
        return Err(format!("harness failed: {}", replies[0]));
    }
    let test_idx = usize::from(has_prefix);
    let test_reply = &replies[test_idx];
    if let Some(expected_err) = &fm.negative_type {
        let matched = test_reply.strip_prefix("Error: ").is_some_and(|rest| {
            let phase_ok = match fm.negative_phase.as_deref() {
                Some("parse") => rest.starts_with("SyntaxError"),
                _ => true,
            };
            let type_ok =
                rest == expected_err.as_str() || rest.starts_with(&format!("{expected_err}:"));
            phase_ok && type_ok
        });
        if matched {
            Ok(())
        } else {
            Err(format!(
                "expected negative error `{expected_err}` (phase={:?}), got `{test_reply}`",
                fm.negative_phase
            ))
        }
    } else if test_reply.starts_with("Error: ") {
        Err(test_reply.clone())
    } else if is_async {
        let async_reply = replies.last().unwrap();
        if async_reply == "ASYNC_OK" {
            Ok(())
        } else {
            Err(format!("async test failed: {async_reply}"))
        }
    } else {
        Ok(())
    }
}

struct PreparedTest {
    rel: String,
    src: String,
    fm: Frontmatter,
    harness: String,
    zero_fail_gated: bool,
}

#[test]
fn test262_curated_ecmascript_compliance() {
    let suite_root = ensure_test262_dir();
    let harness_dir = suite_root.join("harness");
    let assert_js = fs::read_to_string(harness_dir.join("assert.js")).expect("read assert.js");
    let sta_js = fs::read_to_string(harness_dir.join("sta.js")).expect("read sta.js");
    let base_harness = format!("function print() {{}}\n{sta_js}\n{assert_js}\n");

    let mut harness_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut files = Vec::new();
    for subdir in CURATED_SUBDIRS {
        collect_js_files(&suite_root.join(subdir), &mut files);
    }
    assert!(!files.is_empty(), "expected extracted Test262 files");

    let mut prepared = Vec::with_capacity(files.len());
    let mut unsupported = 0usize;
    let mut skipped = 0usize;

    for path in &files {
        let rel = path
            .strip_prefix(&suite_root)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let src = fs::read_to_string(path).expect("read test262 file");
        let fm = parse_frontmatter(&src);

        if is_unsupported(&fm, &src).is_some() {
            unsupported += 1;
            continue;
        }
        let mut full_harness = base_harness.clone();
        let mut skip_include = false;
        for inc in &fm.includes {
            if inc == "doneprintHandle.js" {
                continue;
            }
            let content = harness_cache
                .entry(inc.clone())
                .or_insert_with(|| fs::read_to_string(harness_dir.join(inc)).unwrap_or_default());
            if content.is_empty() || content.contains("$262") || content.contains("Reflect.") {
                skip_include = true;
                break;
            }
            full_harness.push_str(content);
            full_harness.push('\n');
        }
        if skip_include {
            skipped += 1;
            continue;
        }

        let zero_fail_gated = ZERO_FAILURE_SUBDIRS
            .iter()
            .any(|dir| rel.starts_with(dir) && rel.as_bytes().get(dir.len()) == Some(&b'/'));
        prepared.push(PreparedTest {
            rel,
            src,
            fm,
            harness: full_harness,
            zero_fail_gated,
        });
    }

    let js_mod = js_wasm_module();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let kernel = Kernel::new(workers);

    let next_idx = AtomicUsize::new(0);
    #[derive(Default)]
    struct DirStat {
        passed: usize,
        failed: usize,
        samples: Vec<String>,
    }

    let passed = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let gated_failures: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    let show_stats = std::env::var_os("SHO_TEST262_STATS").is_some();
    let max_samples = if std::env::var("SHO_TEST262_STATS").as_deref() == Ok("all") {
        usize::MAX
    } else {
        4
    };
    let dir_stats: Mutex<BTreeMap<String, DirStat>> = Mutex::new(BTreeMap::new());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(t) = prepared.get(idx) else {
                        break;
                    };
                    let subdir = CURATED_SUBDIRS
                        .iter()
                        .copied()
                        .find(|d| {
                            t.rel.starts_with(d) && t.rel.as_bytes().get(d.len()) == Some(&b'/')
                        })
                        .unwrap_or("other");
                    match run_single_test(&kernel, &js_mod, &t.harness, &t.src, &t.fm) {
                        Ok(()) => {
                            passed.fetch_add(1, Ordering::Relaxed);
                            if show_stats {
                                dir_stats
                                    .lock()
                                    .unwrap()
                                    .entry(subdir.to_owned())
                                    .or_default()
                                    .passed += 1;
                            }
                        }
                        Err(err) => {
                            failed.fetch_add(1, Ordering::Relaxed);
                            if show_stats {
                                let mut map = dir_stats.lock().unwrap();
                                let entry = map.entry(subdir.to_owned()).or_default();
                                entry.failed += 1;
                                if entry.samples.len() < max_samples {
                                    entry.samples.push(format!("{}: {err}", t.rel));
                                }
                            }
                            if t.zero_fail_gated {
                                gated_failures.lock().unwrap().push((t.rel.clone(), err));
                            }
                        }
                    }
                }
            });
        }
    });

    if show_stats {
        for (dir, stat) in dir_stats.into_inner().unwrap() {
            eprintln!("  {dir}: passed={} failed={}", stat.passed, stat.failed);
            for s in stat.samples {
                eprintln!("    FAIL {s}");
            }
        }
    }

    let passed_count = passed.load(Ordering::Relaxed);
    let failed_count = failed.load(Ordering::Relaxed);
    let gated_fails = gated_failures.into_inner().unwrap();

    eprintln!(
        "Test262 summary: total={} passed={} failed={} skipped={} unsupported={}",
        files.len(),
        passed_count,
        failed_count,
        skipped,
        unsupported
    );
    for (rel, err) in &gated_fails {
        eprintln!("  GATED FAIL {rel}: {err}");
    }

    assert!(
        gated_fails.is_empty(),
        "{} unexpected failure(s) in zero-failure gated Test262 directories",
        gated_fails.len()
    );
    assert!(
        passed_count >= MIN_PASS_FLOOR,
        "Test262 pass floor regression: {passed_count} < {MIN_PASS_FLOOR}"
    );
}
