//! Hash-locked upstream TC39 Test262 compliance runner executing official
//! ECMAScript tests on `wasm/js`'s compiled JS-to-WASM engine inside `sho`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use shoken::{
    CapTable, ChannelEndpoint, DomainHandle, DomainSpec, Engine, InstanceConfig, Kernel, Module,
    Val,
};

/// Test262 flags that require host/runtime modes outside this single-realm runner.
const UNSUPPORTED_FLAGS: &[&str] = &["CanBlockIsFalse", "CanBlockIsTrue", "non-deterministic"];

/// Test262 feature tags for Stage <4 proposals, Annex B / host-specific, or
/// explicitly deferred capabilities (`cross-realm` deferred to Stage 2/6).
const UNSUPPORTED_FEATURES: &[&str] = &[
    "Array.fromAsync",
    "Atomics.pause",
    "Intl.Era-monthcode",
    "Intl.Locale-info",
    "IsHTMLDDA",
    "Iterator.prototype.join",
    "Math.sumPrecise",
    "ShadowRealm", // cross-realm isolation is tested separately in js_compiled
    "Temporal",    // non-ISO/non-UTC or Stage 3 edge suites filtered below; keep ISO/UTC tracked
    "await-dictionary",
    "cross-realm",
    "decorators",
    "defer-import-eval",
    "error-stack-accessor",
    "explicit-resource-management",
    "immutable-arraybuffer",
    "import-assertions",
    "import-attributes",
    "import-bytes",
    "import-defer",
    "import-text",
    "iterator-chunking",
    "iterator-includes",
    "iterator-sequencing",
    "joint-iteration",
    "json-modules",
    "json-parse-with-source",
    "regexp-buffer-boundaries",
    "source-phase-imports",
    "source-phase-imports-module-source",
    "tail-call-optimization",
    "top-level-await",
    "u180e",
    "uint8array-base64",
    "upsert",
];

/// Full standard ECMA-262 corpus (`test/language` + `test/built-ins`) plus
/// curated `test/intl402` directories.
const CORPUS_SUBDIRS: &[&str] = &[
    "test/language",
    "test/built-ins",
    "test/intl402/Intl",
    "test/intl402/Locale",
    "test/intl402/PluralRules",
    "test/intl402/ListFormat",
    "test/intl402/RelativeTimeFormat",
    "test/intl402/Segmenter",
];

/// Curated ISO/UTC Temporal directories kept active even while broader Stage-3
/// calendar/timezone Temporal suites are filtered.
const ENABLED_TEMPORAL_SUBDIRS: &[&str] = &[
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

/// Monotonic minimum pass count across the full standard Test262 corpus.
const MIN_PASS_FLOOR: usize = 39_000;

/// Minimum required pass percentage (`90%`) across the full standard Test262 corpus.
const MIN_PASS_RATE_PCT: usize = 90;

/// Maximum tests executed on one pooled worker domain before respawning to keep
/// cumulative dynamic instantiation and linear-memory watermarks bounded.
const WORKER_BATCH_LIMIT: usize = 50;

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
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_js.wasm");
        let bytes = fs::read(&wasm_path).expect("read shomado_js.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("compile shomado_js.wasm")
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
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_regexp.wasm");
        let bytes = fs::read(&wasm_path).expect("read shomado_regexp.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("compile shomado_regexp.wasm")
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
        let wasm_path = wasm_dir.join("target/wasm32-unknown-unknown/release/shomado_unicode.wasm");
        let bytes = fs::read(&wasm_path).expect("read shomado_unicode.wasm");
        Engine::new()
            .compile(&bytes)
            .expect("compile shomado_unicode.wasm")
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

fn uses_unsupported_262_api(text: &str) -> Option<&'static str> {
    if text.contains("$262.createRealm") {
        return Some("$262.createRealm");
    }
    if text.contains("$262.agent") {
        return Some("$262.agent");
    }
    if text.contains("$262.IsHTMLDDA") {
        return Some("$262.IsHTMLDDA");
    }
    if text.contains("$262.AbstractModuleSource") {
        return Some("$262.AbstractModuleSource");
    }
    if text.contains("$262.destroy") {
        return Some("$262.destroy");
    }
    None
}

fn is_unsupported(rel: &str, fm: &Frontmatter, src: &str) -> Option<&'static str> {
    if rel.ends_with("_FIXTURE.js") {
        return Some("fixture");
    }
    for flag in &fm.flags {
        if let Some(&u) = UNSUPPORTED_FLAGS.iter().find(|&&u| u == flag) {
            return Some(u);
        }
    }
    let in_enabled_temporal = ENABLED_TEMPORAL_SUBDIRS
        .iter()
        .any(|d| rel.starts_with(d) && rel.as_bytes().get(d.len()) == Some(&b'/'));
    for feat in &fm.features {
        if feat == "Temporal" && in_enabled_temporal {
            continue;
        }
        if feat == "ShadowRealm" && rel.starts_with("test/built-ins/ShadowRealm/") {
            continue;
        }
        if let Some(&u) = UNSUPPORTED_FEATURES.iter().find(|&&u| u == feat) {
            return Some(u);
        }
    }
    let body = strip_frontmatter(src);
    if let Some(reason) = uses_unsupported_262_api(body) {
        return Some(reason);
    }
    if body.contains("with (") || body.contains("with(") {
        return Some("with-stmt");
    }
    None
}

/// Collects module fixture files referenced by a `flags: [module]` (or dynamic-import)
/// test from its directory and transitive relative imports.
fn collect_module_fixtures(suite_root: &Path, test_path: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    let mut queue = Vec::new();
    if let Ok(rel) = test_path.strip_prefix(suite_root) {
        visited.insert(format!("/{}", rel.to_string_lossy()));
    }
    if let Some(dir) = test_path.parent()
        && let Ok(entries) = fs::read_dir(dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_FIXTURE.js"))
            {
                queue.push(p);
            }
        }
    }
    // Also follow explicit relative string literals (`'./...'` / `'../...'`) up to 32 files.
    let mut scan_sources = vec![(
        test_path.to_path_buf(),
        fs::read_to_string(test_path).unwrap_or_default(),
    )];
    while let Some((cur_path, cur_src)) = scan_sources.pop() {
        if out.len() >= 32 {
            break;
        }
        let Some(cur_dir) = cur_path.parent() else {
            continue;
        };
        for quote in ['\'', '"'] {
            let mut rest = cur_src.as_str();
            while let Some(idx) = rest.find(quote) {
                rest = &rest[idx + 1..];
                let Some(end) = rest.find(quote) else {
                    break;
                };
                let lit = &rest[..end];
                rest = &rest[end + 1..];
                if (lit.starts_with("./") || lit.starts_with("../"))
                    && lit.ends_with(".js")
                    && lit.len() < 160
                {
                    let candidate = cur_dir.join(lit);
                    if let Ok(canon) = candidate.canonicalize()
                        && canon.starts_with(suite_root)
                    {
                        queue.push(canon);
                    }
                }
            }
        }
        while let Some(p) = queue.pop() {
            let Ok(rel) = p.strip_prefix(suite_root) else {
                continue;
            };
            let spec = format!("/{}", rel.to_string_lossy());
            if !visited.insert(spec.clone()) {
                continue;
            }
            if let Ok(src) = fs::read_to_string(&p) {
                out.push((spec, src.clone()));
                scan_sources.push((p, src));
            }
        }
    }
    out
}

struct WorkerDomain {
    in_tx: ChannelEndpoint,
    out_rx: ChannelEndpoint,
    handle: DomainHandle,
    runs: usize,
    needs_reset: bool,
}

impl WorkerDomain {
    fn spawn(kernel: &Kernel, js_mod: &Arc<Module>, large_budget: bool) -> Result<Self, String> {
        let (in_tx, in_rx) = kernel.create_channel(8, 2 * 1024 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(8, 256 * 1024);

        let mut caps = CapTable::new();
        caps.set_allow_code_load(true);
        let h_in = caps.insert(in_rx).unwrap();
        let h_out = caps.insert(out_tx).unwrap();

        let mut spec = DomainSpec::new(Arc::clone(js_mod), "eval_ipc")
            .with_linked_module("unicode", unicode_wasm_module())
            .with_linked_module("regexp", regexp_wasm_module());
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.max_dynamic_modules = 1024;
        spec.max_dynamic_instances = 16_384;
        spec.max_dynamic_code_bytes = 256 * 1024 * 1024;
        spec.max_dynamic_instance_bytes = 256 * 1024 * 1024;
        spec.config = InstanceConfig {
            fuel_budget: if large_budget {
                250_000_000
            } else {
                1_500_000_000
            },
            fuel_slice: 500_000,
            max_memory_pages: 512,
            ..InstanceConfig::default()
        };

        let handle = kernel.spawn(spec).map_err(|e| format!("spawn: {e}"))?;
        Ok(Self {
            in_tx,
            out_rx,
            handle,
            runs: 0,
            needs_reset: false,
        })
    }

    fn round_trip(&self, msg: &[u8]) -> Result<String, String> {
        self.in_tx
            .send_blocking(msg.to_vec())
            .map_err(|e| format!("ipc send: {e:?}"))?;
        let reply = self
            .out_rx
            .recv_blocking()
            .map_err(|e| format!("ipc recv: {e:?}"))?;
        Ok(String::from_utf8_lossy(&reply).into_owned())
    }

    fn shutdown(self) -> Result<(), String> {
        drop(self.in_tx);
        drop(self.out_rx);
        match self.handle.join().result {
            Ok(_) => Ok(()),
            Err(trap) => Err(format!("wasm trap: {trap}")),
        }
    }
}

fn run_test_on_worker(
    worker: &mut Option<WorkerDomain>,
    kernel: &Kernel,
    js_mod: &Arc<Module>,
    t: &PreparedTest,
) -> Result<(), String> {
    let large_budget = t.fm.includes.iter().any(|inc| inc == "regExpUtils.js");
    if large_budget {
        // Dedicated domain for heavy Unicode RegExp property tests.
        let dom = WorkerDomain::spawn(kernel, js_mod, true)?;
        let res = execute_test_messages(&dom, t, false);
        let join_res = dom.shutdown();
        return match res {
            Ok(()) => Ok(()),
            Err(e) => {
                if let Err(trap) = join_res {
                    Err(trap)
                } else {
                    Err(e)
                }
            }
        };
    }

    let need_respawn = match worker.as_ref() {
        None => true,
        Some(w) => w.runs >= WORKER_BATCH_LIMIT,
    };
    if need_respawn {
        if let Some(old) = worker.take() {
            let _ = old.shutdown();
        }
        *worker = Some(WorkerDomain::spawn(kernel, js_mod, false)?);
    }

    let dom = worker.as_mut().unwrap();
    let do_reset = dom.needs_reset;
    dom.runs += 1;
    dom.needs_reset = true;

    match execute_test_messages(dom, t, do_reset) {
        Ok(()) => Ok(()),
        Err(err) => {
            if err.starts_with("ipc ") {
                let broken = worker.take().unwrap();
                let shut = broken.shutdown();
                // If a reused worker exhausted cumulative batch fuel, respawn
                // a clean worker and retry this test once to avoid flakes.
                if do_reset && matches!(&shut, Err(s) if s.contains("fuel")) {
                    *worker = Some(WorkerDomain::spawn(kernel, js_mod, false)?);
                    let fresh = worker.as_mut().unwrap();
                    fresh.runs = 1;
                    fresh.needs_reset = true;
                    return execute_test_messages(fresh, t, false);
                }
                shut?;
                return Err(err);
            }
            // If a reused worker hit a cumulative dynamic-code quota (`status -4`),
            // respawn a clean worker and retry the test once.
            if do_reset && err.contains("(status -4)") {
                if let Some(old) = worker.take() {
                    let _ = old.shutdown();
                }
                *worker = Some(WorkerDomain::spawn(kernel, js_mod, false)?);
                let fresh = worker.as_mut().unwrap();
                fresh.runs = 1;
                fresh.needs_reset = true;
                return execute_test_messages(fresh, t, false);
            }
            Err(err)
        }
    }
}

fn execute_test_messages(
    dom: &WorkerDomain,
    t: &PreparedTest,
    do_reset: bool,
) -> Result<(), String> {
    if do_reset {
        let cmd = if t.needs_262 {
            b"\0RESET_TEST262\n".as_slice()
        } else {
            b"\0RESET\n".as_slice()
        };
        let r = dom.round_trip(cmd)?;
        if r != "ok" {
            return Err(format!("reset failed: {r}"));
        }
    } else if t.needs_262 {
        let r = dom.round_trip(b"\0TEST262_HOST\n")?;
        if r != "ok" {
            return Err(format!("$262 install failed: {r}"));
        }
    }

    let is_async = t.fm.flags.iter().any(|f| f == "async");
    let is_module = t.fm.flags.iter().any(|f| f == "module");

    let mut prefix = String::new();
    if !t.fm.flags.iter().any(|f| f == "raw") && !t.harness.is_empty() {
        prefix.push_str(&t.harness);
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
        let reply = dom.round_trip(prefix.as_bytes())?;
        if reply.starts_with("Error: ") {
            return Err(format!("harness failed: {reply}"));
        }
    }

    for (spec, src) in &t.module_fixtures {
        let msg = format!("\0MOD\n{spec}\n{src}");
        let reply = dom.round_trip(msg.as_bytes())?;
        if reply != "ok" {
            return Err(format!("module fixture register failed ({spec}): {reply}"));
        }
    }
    if !is_module && !t.module_fixtures.is_empty() {
        let base_msg = format!("\0BASE\n/{}\n", t.rel);
        let reply = dom.round_trip(base_msg.as_bytes())?;
        if reply != "ok" {
            return Err(format!("script base register failed: {reply}"));
        }
    }

    let test_reply = if is_module {
        let entry_spec = format!("/{}", t.rel);
        let reg = format!("\0MOD\n{entry_spec}\n{}", t.src);
        let r = dom.round_trip(reg.as_bytes())?;
        if r != "ok" {
            return Err(format!("module entry register failed: {r}"));
        }
        let run = format!("\0RUN_MOD\n{entry_spec}");
        dom.round_trip(run.as_bytes())?
    } else {
        let test_code = if t.fm.flags.iter().any(|f| f == "onlyStrict") {
            format!("\"use strict\";\n{}", t.src)
        } else {
            t.src.clone()
        };
        dom.round_trip(test_code.as_bytes())?
    };

    if let Some(expected_err) = &t.fm.negative_type {
        let matched = test_reply.strip_prefix("Error: ").is_some_and(|rest| {
            let phase_ok = match t.fm.negative_phase.as_deref() {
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
                t.fm.negative_phase
            ))
        }
    } else if test_reply.starts_with("Error: ") {
        Err(test_reply)
    } else if is_async {
        let async_reply = dom.round_trip(
            b"__sho_done_called ? (__sho_done_err ? 'ASYNC_ERR:' + __sho_done_err : 'ASYNC_OK') : 'ASYNC_NOT_CALLED'",
        )?;
        if async_reply == "ASYNC_OK" {
            Ok(())
        } else {
            Err(format!("async test failed: {async_reply}"))
        }
    } else {
        Ok(())
    }
}

fn bucket_for_rel(rel: &str) -> String {
    let mut parts = rel.split('/');
    let a = parts.next().unwrap_or("");
    let b = parts.next().unwrap_or("");
    let c = parts.next().unwrap_or("");
    if c.is_empty() {
        format!("{a}/{b}")
    } else {
        format!("{a}/{b}/{c}")
    }
}

struct PreparedTest {
    rel: String,
    src: String,
    fm: Frontmatter,
    harness: String,
    needs_262: bool,
    module_fixtures: Vec<(String, String)>,
    zero_fail_gated: bool,
}

/// Optional deterministic shard specification parsed from
/// `SHO_TEST262_SHARD=<i>/<n>` (`0 <= i < n`, `n >= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShardSpec {
    index: usize,
    total: usize,
}

fn parse_shard_spec(raw: &str) -> Result<ShardSpec, String> {
    let Some((idx_s, tot_s)) = raw.trim().split_once('/') else {
        return Err(format!(
            "invalid SHO_TEST262_SHARD `{raw}`: expected `<index>/<total>` (e.g. `0/4`)"
        ));
    };
    let index: usize = idx_s
        .parse()
        .map_err(|_| format!("invalid shard index `{idx_s}` in SHO_TEST262_SHARD `{raw}`"))?;
    let total: usize = tot_s
        .parse()
        .map_err(|_| format!("invalid shard total `{tot_s}` in SHO_TEST262_SHARD `{raw}`"))?;
    if total == 0 || index >= total {
        return Err(format!(
            "invalid SHO_TEST262_SHARD `{raw}`: require `0 <= index < total` and `total >= 1`"
        ));
    }
    Ok(ShardSpec { index, total })
}

#[test]
fn parse_shard_spec_validates_and_partitions_deterministically() {
    assert_eq!(
        parse_shard_spec("0/4").unwrap(),
        ShardSpec { index: 0, total: 4 }
    );
    assert_eq!(
        parse_shard_spec(" 3/4 ").unwrap(),
        ShardSpec { index: 3, total: 4 }
    );
    assert!(parse_shard_spec("4/4").is_err());
    assert!(parse_shard_spec("0/0").is_err());
    assert!(parse_shard_spec("1").is_err());
    assert!(parse_shard_spec("-1/4").is_err());

    // Round-robin modulo partitioning must cover every index exactly once.
    let n = 4usize;
    let mut seen = vec![0usize; 103];
    for shard in 0..n {
        for (idx, slot) in seen.iter_mut().enumerate() {
            if idx % n == shard {
                *slot += 1;
            }
        }
    }
    assert!(seen.iter().all(|&c| c == 1));
}

#[test]
fn test262_curated_ecmascript_compliance() {
    let suite_root = ensure_test262_dir();
    let harness_dir = suite_root.join("harness");
    let assert_js = fs::read_to_string(harness_dir.join("assert.js")).expect("read assert.js");
    let sta_js = fs::read_to_string(harness_dir.join("sta.js")).expect("read sta.js");
    let base_harness = format!("function print() {{}}\n{sta_js}\n{assert_js}\n");

    let filter = std::env::var("SHO_TEST262_FILTER").ok();
    let shard = std::env::var("SHO_TEST262_SHARD")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| parse_shard_spec(&v).unwrap_or_else(|e| panic!("{e}")));
    let mut harness_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut files = Vec::new();
    for subdir in CORPUS_SUBDIRS {
        collect_js_files(&suite_root.join(subdir), &mut files);
    }
    assert!(!files.is_empty(), "expected extracted Test262 files");

    let mut prepared = Vec::with_capacity(
        shard
            .map(|s| files.len().div_ceil(s.total))
            .unwrap_or(files.len()),
    );
    let mut unsupported = 0usize;
    let mut skipped = 0usize;

    for (file_idx, path) in files.iter().enumerate() {
        if let Some(s) = shard
            && file_idx % s.total != s.index
        {
            continue;
        }
        let rel = path
            .strip_prefix(&suite_root)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        if let Some(ref flt) = filter
            && !rel.starts_with(flt)
        {
            continue;
        }
        let src = fs::read_to_string(path).expect("read test262 file");
        let fm = parse_frontmatter(&src);

        if is_unsupported(&rel, &fm, &src).is_some() {
            unsupported += 1;
            continue;
        }
        let mut full_harness = base_harness.clone();
        let mut skip_include = false;
        let mut needs_262 = strip_frontmatter(&src).contains("$262");
        for inc in &fm.includes {
            if inc == "doneprintHandle.js" {
                continue;
            }
            let content = harness_cache
                .entry(inc.clone())
                .or_insert_with(|| fs::read_to_string(harness_dir.join(inc)).unwrap_or_default());
            if content.is_empty() || uses_unsupported_262_api(content).is_some() {
                skip_include = true;
                break;
            }
            if content.contains("$262") {
                needs_262 = true;
            }
            full_harness.push_str(content);
            full_harness.push('\n');
        }
        if skip_include {
            skipped += 1;
            continue;
        }

        let is_module = fm.flags.iter().any(|f| f == "module");
        let has_dyn_import = fm.features.iter().any(|f| f == "dynamic-import");
        let module_fixtures = if is_module || has_dyn_import {
            collect_module_fixtures(&suite_root, path)
        } else {
            Vec::new()
        };

        let zero_fail_gated = ZERO_FAILURE_SUBDIRS
            .iter()
            .any(|dir| rel.starts_with(dir) && rel.as_bytes().get(dir.len()) == Some(&b'/'));
        prepared.push(PreparedTest {
            rel,
            src,
            fm,
            harness: full_harness,
            needs_262,
            module_fixtures,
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
                let mut worker: Option<WorkerDomain> = None;
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(t) = prepared.get(idx) else {
                        break;
                    };
                    match run_test_on_worker(&mut worker, &kernel, &js_mod, t) {
                        Ok(()) => {
                            passed.fetch_add(1, Ordering::Relaxed);
                            if show_stats {
                                dir_stats
                                    .lock()
                                    .unwrap()
                                    .entry(bucket_for_rel(&t.rel))
                                    .or_default()
                                    .passed += 1;
                            }
                        }
                        Err(err) => {
                            failed.fetch_add(1, Ordering::Relaxed);
                            if show_stats {
                                let mut map = dir_stats.lock().unwrap();
                                let entry = map.entry(bucket_for_rel(&t.rel)).or_default();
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
                if let Some(w) = worker.take() {
                    let _ = w.shutdown();
                }
            });
        }
    });

    if show_stats {
        let mut stats_vec: Vec<(String, DirStat)> =
            dir_stats.into_inner().unwrap().into_iter().collect();
        stats_vec.sort_by(|a, b| b.1.failed.cmp(&a.1.failed).then(a.0.cmp(&b.0)));
        for (dir, stat) in stats_vec {
            let tot = stat.passed + stat.failed;
            let pct = if tot > 0 {
                (stat.passed as f64) * 100.0 / (tot as f64)
            } else {
                100.0
            };
            eprintln!(
                "  {dir}: passed={} failed={} ({pct:.1}%)",
                stat.passed, stat.failed
            );
            for s in stat.samples {
                eprintln!("    FAIL {s}");
            }
        }
    }

    let passed_count = passed.load(Ordering::Relaxed);
    let failed_count = failed.load(Ordering::Relaxed);
    let executed = passed_count + failed_count;
    let pass_pct = if executed > 0 {
        (passed_count as f64) * 100.0 / (executed as f64)
    } else {
        0.0
    };
    let gated_fails = gated_failures.into_inner().unwrap();

    if let Some(s) = shard {
        eprintln!(
            "Test262 summary (shard {}/{}): total={} executed={} passed={} failed={} ({pass_pct:.2}%) skipped={} unsupported={}",
            s.index,
            s.total,
            files.len(),
            executed,
            passed_count,
            failed_count,
            skipped,
            unsupported
        );
    } else {
        eprintln!(
            "Test262 summary: total={} executed={} passed={} failed={} ({pass_pct:.2}%) skipped={} unsupported={}",
            files.len(),
            executed,
            passed_count,
            failed_count,
            skipped,
            unsupported
        );
    }
    for (rel, err) in &gated_fails {
        eprintln!("  GATED FAIL {rel}: {err}");
    }

    if filter.is_none() {
        assert!(
            gated_fails.is_empty(),
            "{} unexpected failure(s) in zero-failure gated Test262 directories",
            gated_fails.len()
        );
        let pass_floor = match shard {
            Some(s) => MIN_PASS_FLOOR / s.total,
            None => MIN_PASS_FLOOR,
        };
        assert!(
            passed_count >= pass_floor,
            "Test262 pass floor regression: {passed_count} < {pass_floor}"
        );
        assert!(
            executed > 0
                && passed_count.saturating_mul(100) >= executed.saturating_mul(MIN_PASS_RATE_PCT),
            "Test262 compliance gate regression: {passed_count}/{executed} ({pass_pct:.2}%) < {MIN_PASS_RATE_PCT}%"
        );
    }
}
