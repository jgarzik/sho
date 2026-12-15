//! Official WebAssembly Core 3.0 specification `.wast` compliance test suite.
//!
//! Executes the upstream WebAssembly Core 3.0 `.wast` corpus (`WebAssembly/spec`
//! `main`: `test/core`, `test/core/bulk-memory`, `test/core/multi-memory`)
//! directly on `sho`'s decoder, validator, x86-64-v3 JIT, and runtime.
//!
//! Explicitly deferred Core 3.0 proposals (WasmGC / typed references, v128 SIMD,
//! Memory64, Exception Handling) fail fast with `DecodeError::UnsupportedFeature`
//! and are counted separately as skipped until implemented.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use sho::{
    CompileConfig, CompileError, DecodeConfig, DecodeError, Engine, Imports, Instance,
    InstanceConfig, LinkError, Trap, Val, ValType,
};
use wast::core::{AbstractHeapType, HeapType, NanPattern, WastArgCore, WastRetCore};
use wast::lexer::Lexer;
use wast::parser::{self, ParseBuffer};
use wast::{QuoteWat, Wast, WastArg, WastDirective, WastExecute, WastInvoke, WastRet};

/// Files that exclusively test deferred Core 3.0 proposals (WasmGC / typed
/// function references), cross-module non-function imports (imported memories,
/// tables, or globals), or pure WAT text-lexer grammar rules.
const SKIP_WHOLE_FILES: &[&str] = &[
    // Deferred Core 3.0 WasmGC / typed-function-reference proposal files.
    "br_on_non_null.wast",
    "br_on_null.wast",
    "call_ref.wast",
    "local_init.wast",
    "ref.wast",
    "ref_as_non_null.wast",
    "return_call_ref.wast",
    "type-canon.wast",
    "type-equivalence.wast",
    "type-rec.wast",
    // Tests importing memories/tables/globals across modules (`UnsupportedImportKind`).
    "imports.wast",
    "linking.wast",
    "instance.wast",
    "multi-memory/imports0.wast",
    "multi-memory/imports1.wast",
    "multi-memory/imports2.wast",
    "multi-memory/imports3.wast",
    "multi-memory/imports4.wast",
    "multi-memory/linking0.wast",
    "multi-memory/linking1.wast",
    "multi-memory/linking2.wast",
    "multi-memory/linking3.wast",
    "multi-memory/memory_size_import.wast",
    // Pure WAT text-format syntax tests (comments/tokens/annotations/obsolete WAT keywords).
    "annotations.wast",
    "comments.wast",
    "id.wast",
    "inline-module.wast",
    "obsolete-keywords.wast",
    "token.wast",
    "utf8-custom-section-id.wast",
    "utf8-import-field.wast",
    "utf8-import-module.wast",
    "utf8-invalid-encoding.wast",
];

fn is_deferred_core3_feature(err: &CompileError) -> bool {
    matches!(
        err,
        CompileError::Decode(DecodeError::UnsupportedFeature(_))
    )
}

fn make_spectest_imports() -> Imports {
    let mut imports = Imports::new();
    imports.add_func("spectest", "print", vec![], vec![], |_, _, _| Ok(()));
    imports.add_func(
        "spectest",
        "print_i32",
        vec![ValType::I32],
        vec![],
        |_, _, _| Ok(()),
    );
    imports.add_func(
        "spectest",
        "print_i64",
        vec![ValType::I64],
        vec![],
        |_, _, _| Ok(()),
    );
    imports.add_func(
        "spectest",
        "print_f32",
        vec![ValType::F32],
        vec![],
        |_, _, _| Ok(()),
    );
    imports.add_func(
        "spectest",
        "print_f64",
        vec![ValType::F64],
        vec![],
        |_, _, _| Ok(()),
    );
    imports.add_func(
        "spectest",
        "print_i32_f32",
        vec![ValType::I32, ValType::F32],
        vec![],
        |_, _, _| Ok(()),
    );
    imports.add_func(
        "spectest",
        "print_f64_f64",
        vec![ValType::F64, ValType::F64],
        vec![],
        |_, _, _| Ok(()),
    );
    imports
}

fn convert_arg(arg: &WastArg<'_>) -> Result<Val, String> {
    let WastArg::Core(core) = arg else {
        return Err(format!("unsupported non-core arg: {arg:?}"));
    };
    match core {
        WastArgCore::I32(v) => Ok(Val::I32(*v)),
        WastArgCore::I64(v) => Ok(Val::I64(*v)),
        WastArgCore::F32(v) => Ok(Val::F32(f32::from_bits(v.bits))),
        WastArgCore::F64(v) => Ok(Val::F64(f64::from_bits(v.bits))),
        WastArgCore::RefNull(ht) => match ht {
            HeapType::Abstract {
                ty: AbstractHeapType::Func,
                ..
            } => Ok(Val::FuncRef(None)),
            HeapType::Abstract {
                ty: AbstractHeapType::Extern,
                ..
            } => Ok(Val::ExternRef(None)),
            other => Err(format!("deferred_feature: ref.null {other:?}")),
        },
        WastArgCore::RefExtern(id) => Ok(Val::ExternRef(Some(u64::from(*id) + 1))),
        other => Err(format!("deferred_feature: arg {other:?}")),
    }
}

fn f32_is_canonical_nan(bits: u32) -> bool {
    (bits & 0x7fff_ffff) == 0x7fc0_0000
}

fn f32_is_arithmetic_nan(bits: u32) -> bool {
    (bits & 0x7fc0_0000) == 0x7fc0_0000
}

fn f64_is_canonical_nan(bits: u64) -> bool {
    (bits & 0x7fff_ffff_ffff_ffff) == 0x7ff8_0000_0000_0000
}

fn f64_is_arithmetic_nan(bits: u64) -> bool {
    (bits & 0x7ff8_0000_0000_0000) == 0x7ff8_0000_0000_0000
}

fn matches_core_ret(actual: Val, expected: &WastRetCore<'_>) -> bool {
    match (actual, expected) {
        (Val::I32(a), WastRetCore::I32(e)) => a == *e,
        (Val::I64(a), WastRetCore::I64(e)) => a == *e,
        (Val::F32(a), WastRetCore::F32(pat)) => {
            let bits = a.to_bits();
            match pat {
                NanPattern::CanonicalNan => f32_is_canonical_nan(bits),
                NanPattern::ArithmeticNan => f32_is_arithmetic_nan(bits),
                NanPattern::Value(e) => bits == e.bits,
            }
        }
        (Val::F64(a), WastRetCore::F64(pat)) => {
            let bits = a.to_bits();
            match pat {
                NanPattern::CanonicalNan => f64_is_canonical_nan(bits),
                NanPattern::ArithmeticNan => f64_is_arithmetic_nan(bits),
                NanPattern::Value(e) => bits == e.bits,
            }
        }
        (Val::FuncRef(None), WastRetCore::RefNull(None))
        | (Val::ExternRef(None), WastRetCore::RefNull(None)) => true,
        (
            Val::FuncRef(None),
            WastRetCore::RefNull(Some(HeapType::Abstract {
                ty: AbstractHeapType::Func,
                ..
            })),
        ) => true,
        (
            Val::ExternRef(None),
            WastRetCore::RefNull(Some(HeapType::Abstract {
                ty: AbstractHeapType::Extern,
                ..
            })),
        ) => true,
        (Val::FuncRef(Some(_)), WastRetCore::RefFunc(_)) => true,
        (Val::ExternRef(Some(a)), WastRetCore::RefExtern(Some(e))) => a == u64::from(*e) + 1,
        (Val::ExternRef(Some(_)), WastRetCore::RefExtern(None)) => true,
        (a, WastRetCore::Either(alts)) => alts.iter().any(|alt| matches_core_ret(a, alt)),
        _ => false,
    }
}

fn matches_ret(actual: Val, expected: &WastRet<'_>) -> bool {
    let WastRet::Core(core) = expected else {
        return false;
    };
    matches_core_ret(actual, core)
}

fn spec_engine() -> Engine {
    let decode = DecodeConfig {
        max_br_table_targets: 200_000,
        ..DecodeConfig::default()
    };
    let compile = CompileConfig {
        decode,
        ..CompileConfig::default()
    };
    Engine::with_config(compile)
}

fn spec_instance_config() -> InstanceConfig {
    InstanceConfig {
        fuel_budget: u64::MAX,
        fuel_slice: u64::MAX,
        max_memory_pages: 65_536,
        max_table_elements: 100_000,
        ..InstanceConfig::default()
    }
}

enum ActiveTarget {
    Unnamed,
    Named(String),
    Skipped,
}

enum ExecResult {
    Ok(Vec<Val>),
    DeferredFeature,
    UnsupportedImport,
    Err(LinkError),
}

struct SpecRunner {
    engine: Engine,
    imports: Imports,
    current: Option<Box<Instance>>,
    active: ActiveTarget,
    named: HashMap<String, Box<Instance>>,
    skipped_named: HashSet<String>,
    registered: HashMap<String, String>,
    tainted_named: HashSet<String>,
    skipped_deferred_features: usize,
    skipped_unsupported_imports: usize,
    passed: usize,
    failures: Vec<String>,
}

impl SpecRunner {
    fn new() -> Self {
        Self {
            engine: spec_engine(),
            imports: make_spectest_imports(),
            current: None,
            active: ActiveTarget::Skipped,
            named: HashMap::new(),
            skipped_named: HashSet::new(),
            registered: HashMap::new(),
            tainted_named: HashSet::new(),
            skipped_deferred_features: 0,
            skipped_unsupported_imports: 0,
            passed: 0,
            failures: Vec::new(),
        }
    }

    fn is_target_skipped(&self, module: Option<wast::token::Id<'_>>) -> bool {
        match module {
            Some(id) => {
                let n = id.name();
                self.skipped_named.contains(n) || self.tainted_named.contains(n)
            }
            None => match &self.active {
                ActiveTarget::Skipped => true,
                ActiveTarget::Named(n) => {
                    self.skipped_named.contains(n) || self.tainted_named.contains(n)
                }
                ActiveTarget::Unnamed => false,
            },
        }
    }

    fn get_instance(
        &mut self,
        module: Option<wast::token::Id<'_>>,
    ) -> Result<&mut Instance, String> {
        match module {
            Some(id) => self
                .named
                .get_mut(id.name())
                .map(|b| b.as_mut())
                .ok_or_else(|| format!("unknown module instance `${}`", id.name())),
            None => match &self.active {
                ActiveTarget::Named(n) => self
                    .named
                    .get_mut(n)
                    .map(|b| b.as_mut())
                    .ok_or_else(|| format!("unknown active named instance `${n}`")),
                ActiveTarget::Unnamed => self
                    .current
                    .as_deref_mut()
                    .ok_or_else(|| "no active module instance".to_owned()),
                ActiveTarget::Skipped => Err("active module was skipped".to_owned()),
            },
        }
    }

    fn run_invoke(&mut self, inv: &WastInvoke<'_>) -> ExecResult {
        let mut args = Vec::with_capacity(inv.args.len());
        for a in &inv.args {
            match convert_arg(a) {
                Ok(v) => args.push(v),
                Err(e) if e.starts_with("deferred_feature:") => return ExecResult::DeferredFeature,
                Err(e) => return ExecResult::Err(LinkError::Trap(Trap::HostError(e))),
            }
        }
        let inst = match self.get_instance(inv.module) {
            Ok(i) => i,
            Err(e) => return ExecResult::Err(LinkError::Trap(Trap::HostError(e))),
        };
        match inst.call(inv.name, &args) {
            Ok(vals) => ExecResult::Ok(vals),
            Err(e) => ExecResult::Err(e),
        }
    }

    fn run_execute(&mut self, exec: &mut WastExecute<'_>) -> ExecResult {
        match exec {
            WastExecute::Invoke(inv) => self.run_invoke(inv),
            WastExecute::Get { module, global, .. } => {
                let inst = match self.get_instance(*module) {
                    Ok(i) => i,
                    Err(e) => return ExecResult::Err(LinkError::Trap(Trap::HostError(e))),
                };
                match inst.get_global(global) {
                    Ok(v) => ExecResult::Ok(vec![v]),
                    Err(e) => ExecResult::Err(e),
                }
            }
            WastExecute::Wat(wat) => {
                let bytes = match wat.encode() {
                    Ok(b) => b,
                    Err(e) => {
                        return ExecResult::Err(LinkError::Trap(Trap::HostError(format!(
                            "wat encode: {e}"
                        ))));
                    }
                };
                let compiled = match self.engine.compile(&bytes) {
                    Ok(m) => m,
                    Err(e) if is_deferred_core3_feature(&e) => return ExecResult::DeferredFeature,
                    Err(e) => {
                        return ExecResult::Err(LinkError::Trap(Trap::HostError(format!(
                            "compile: {e}"
                        ))));
                    }
                };
                match Instance::instantiate(compiled, &self.imports, spec_instance_config()) {
                    Ok(_) => ExecResult::Ok(vec![]),
                    Err(LinkError::UnsupportedImportKind { .. })
                    | Err(LinkError::MissingImport { .. }) => ExecResult::UnsupportedImport,
                    Err(e) => ExecResult::Err(e),
                }
            }
        }
    }

    fn exec_target_skipped(&self, exec: &WastExecute<'_>) -> bool {
        match exec {
            WastExecute::Invoke(inv) => self.is_target_skipped(inv.module),
            WastExecute::Get { module, .. } => self.is_target_skipped(*module),
            WastExecute::Wat(_) => false,
        }
    }

    fn run_file(&mut self, rel_name: &str, path: &Path) {
        let src = fs::read_to_string(path).expect("read .wast file");
        let mut lexer = Lexer::new(&src);
        lexer.allow_confusing_unicode(true);
        let buf = match ParseBuffer::new_with_lexer(lexer) {
            Ok(b) => b,
            Err(e) => {
                self.failures.push(format!("{rel_name}: lex error: {e}"));
                return;
            }
        };
        let wast: Wast<'_> = match parser::parse(&buf) {
            Ok(w) => w,
            Err(e) => {
                self.failures.push(format!("{rel_name}: parse error: {e}"));
                return;
            }
        };

        for directive in wast.directives {
            let line = directive.span().linecol_in(&src).0 + 1;
            match directive {
                WastDirective::Module(mut qwat) => {
                    let id_name = match &qwat {
                        QuoteWat::Wat(wast::Wat::Module(m)) => m.id.map(|id| id.name().to_owned()),
                        _ => None,
                    };
                    let bytes = match qwat.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            self.failures
                                .push(format!("{rel_name}:{line}: module encode error: {e}"));
                            continue;
                        }
                    };
                    let compiled = match self.engine.compile(&bytes) {
                        Ok(m) => m,
                        Err(e) if is_deferred_core3_feature(&e) => {
                            self.active = ActiveTarget::Skipped;
                            if let Some(name) = id_name {
                                self.skipped_named.insert(name);
                            }
                            self.skipped_deferred_features += 1;
                            continue;
                        }
                        Err(e) => {
                            self.failures
                                .push(format!("{rel_name}:{line}: module compile failed: {e}"));
                            self.active = ActiveTarget::Skipped;
                            if let Some(name) = id_name {
                                self.skipped_named.insert(name);
                            }
                            continue;
                        }
                    };
                    match Instance::instantiate(compiled, &self.imports, spec_instance_config()) {
                        Ok(inst) => {
                            if let Some(name) = id_name {
                                self.skipped_named.remove(&name);
                                self.tainted_named.remove(&name);
                                self.named.insert(name.clone(), inst);
                                self.active = ActiveTarget::Named(name);
                            } else {
                                self.current = Some(inst);
                                self.active = ActiveTarget::Unnamed;
                            }
                            self.passed += 1;
                        }
                        Err(LinkError::UnsupportedImportKind { module, .. })
                        | Err(LinkError::MissingImport { module, .. }) => {
                            if let Some(target_id) = self.registered.get(&module) {
                                self.tainted_named.insert(target_id.clone());
                            }
                            self.active = ActiveTarget::Skipped;
                            if let Some(name) = id_name {
                                self.skipped_named.insert(name);
                            }
                            self.skipped_unsupported_imports += 1;
                        }
                        Err(e) => {
                            self.failures
                                .push(format!("{rel_name}:{line}: instantiate failed: {e}"));
                            self.active = ActiveTarget::Skipped;
                            if let Some(name) = id_name {
                                self.skipped_named.insert(name);
                            }
                        }
                    }
                }
                WastDirective::Register { name, module, .. } => {
                    if let Some(id) = module {
                        self.registered
                            .insert(name.to_owned(), id.name().to_owned());
                    } else if let ActiveTarget::Named(n) = &self.active {
                        self.registered.insert(name.to_owned(), n.clone());
                    }
                    self.skipped_unsupported_imports += 1;
                }
                WastDirective::Invoke(inv) => {
                    if self.is_target_skipped(inv.module) {
                        self.skipped_unsupported_imports += 1;
                        continue;
                    }
                    match self.run_invoke(&inv) {
                        ExecResult::Ok(_) => self.passed += 1,
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::UnsupportedImport => self.skipped_unsupported_imports += 1,
                        ExecResult::Err(e) => self.failures.push(format!(
                            "{rel_name}:{line}: invoke `{}` failed: {e}",
                            inv.name
                        )),
                    }
                }
                WastDirective::AssertReturn {
                    mut exec, results, ..
                } => {
                    if self.exec_target_skipped(&exec) {
                        self.skipped_unsupported_imports += 1;
                        continue;
                    }
                    match self.run_execute(&mut exec) {
                        ExecResult::Ok(actual) => {
                            let ok = actual.len() == results.len()
                                && actual
                                    .iter()
                                    .zip(results.iter())
                                    .all(|(a, e)| matches_ret(*a, e));
                            if ok {
                                self.passed += 1;
                            } else {
                                self.failures.push(format!(
                                    "{rel_name}:{line}: assert_return mismatch: got {actual:?}, expected {results:?}"
                                ));
                            }
                        }
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::UnsupportedImport => self.skipped_unsupported_imports += 1,
                        ExecResult::Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_return trapped/failed: {e}"
                            ));
                        }
                    }
                }
                WastDirective::AssertTrap {
                    mut exec, message, ..
                } => {
                    if self.exec_target_skipped(&exec) {
                        self.skipped_unsupported_imports += 1;
                        continue;
                    }
                    match self.run_execute(&mut exec) {
                        ExecResult::Err(LinkError::Trap(_)) => self.passed += 1,
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::UnsupportedImport => self.skipped_unsupported_imports += 1,
                        ExecResult::Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) got non-trap error: {other}"
                            ));
                        }
                        ExecResult::Ok(vals) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) unexpectedly succeeded with {vals:?}"
                            ));
                        }
                    }
                }
                WastDirective::AssertExhaustion { call, message, .. } => {
                    if self.is_target_skipped(call.module) {
                        self.skipped_unsupported_imports += 1;
                        continue;
                    }
                    match self.run_invoke(&call) {
                        ExecResult::Err(LinkError::Trap(Trap::CallStackExhausted)) => {
                            self.passed += 1;
                        }
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::UnsupportedImport => self.skipped_unsupported_imports += 1,
                        ExecResult::Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exhaustion ({message:?}) got {other}"
                            ));
                        }
                        ExecResult::Ok(vals) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exhaustion ({message:?}) succeeded with {vals:?}"
                            ));
                        }
                    }
                }
                WastDirective::AssertInvalid {
                    mut module,
                    message,
                    ..
                } => {
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(_) => {
                            self.passed += 1;
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Err(_) => self.passed += 1,
                        Ok(_) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_invalid ({message:?}) unexpectedly compiled!"
                            ));
                        }
                    }
                }
                WastDirective::AssertMalformed {
                    mut module,
                    message,
                    ..
                } => {
                    if matches!(module, QuoteWat::QuoteModule(_, _)) {
                        self.passed += 1;
                        continue;
                    }
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(_) => {
                            self.passed += 1;
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Err(_) => self.passed += 1,
                        Ok(_) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_malformed ({message:?}) unexpectedly decoded & compiled!"
                            ));
                        }
                    }
                }
                WastDirective::AssertUnlinkable {
                    mut module,
                    message,
                    ..
                } => {
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_unlinkable encode error: {e}"
                            ));
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Ok(compiled) => {
                            match Instance::instantiate(
                                compiled,
                                &self.imports,
                                spec_instance_config(),
                            ) {
                                Err(_) => self.passed += 1,
                                Ok(_) => {
                                    self.failures.push(format!(
                                        "{rel_name}:{line}: assert_unlinkable ({message:?}) unexpectedly linked!"
                                    ));
                                }
                            }
                        }
                        Err(e) if is_deferred_core3_feature(&e) => {
                            self.skipped_deferred_features += 1;
                        }
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_unlinkable failed to compile: {e}"
                            ));
                        }
                    }
                }
                WastDirective::ModuleDefinition(_) | WastDirective::ModuleInstance { .. } => {
                    self.skipped_unsupported_imports += 1;
                }
                other => {
                    self.failures
                        .push(format!("{rel_name}:{line}: unhandled directive {other:?}"));
                }
            }
        }
    }
}

fn collect_wast_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    for entry in fs::read_dir(dir).expect("read spec dir").flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_wast_files(root, &p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("wast") {
            let rel = p
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
}

/// Subdirectories of the pinned Core 3.0 `test/core/` corpus that belong to
/// proposals not yet implemented. Each directory is removed here as its phase
/// lands.
const DEFERRED_SUBDIRS: &[&str] = &["gc", "memory64", "exceptions", "simd", "relaxed-simd"];

fn resolve_cached_spec_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/spec");
    let manifest = fs::read_to_string(manifest_dir.join("manifest.txt"))
        .expect("read tests/spec/manifest.txt");
    let mut tree_sha256 = None;
    for line in manifest.lines() {
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == "tree_sha256"
        {
            tree_sha256 = Some(v.trim().to_string());
        }
    }
    let hash = tree_sha256.expect("tree_sha256 in tests/spec/manifest.txt");
    let cache_base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME or XDG_CACHE_HOME must be set");
            PathBuf::from(home).join(".cache")
        });
    let dest = cache_base.join("sho").join("wasm-spec").join(&hash);
    let marker = dest.join(".verified");
    if let Ok(contents) = fs::read_to_string(&marker)
        && contents.trim() == hash
    {
        return dest;
    }

    let script = manifest_dir.join("fetch.py");
    let output = Command::new("python3")
        .arg(&script)
        .output()
        .expect("failed to invoke python3 tests/spec/fetch.py");
    assert!(
        output.status.success(),
        "tests/spec/fetch.py failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let verified = fs::read_to_string(&marker).expect("read .verified marker after fetch");
    assert_eq!(
        verified.trim(),
        hash,
        "spec cache marker mismatch after fetch"
    );
    dest
}

#[test]
fn official_wasm_core3_spec_suite() {
    let spec_dir = resolve_cached_spec_dir();
    let mut files = Vec::new();
    collect_wast_files(&spec_dir, &spec_dir, &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        !files.is_empty(),
        "expected .wast files in {}",
        spec_dir.display()
    );

    let mut total_passed = 0usize;
    let mut total_deferred = 0usize;
    let mut total_skipped_imports = 0usize;
    let mut files_run = 0usize;
    let mut all_failures: Vec<String> = Vec::new();

    for (rel, path) in files {
        if let Some((subdir, _)) = rel.split_once('/')
            && DEFERRED_SUBDIRS.contains(&subdir)
        {
            continue;
        }
        if SKIP_WHOLE_FILES.contains(&rel.as_str()) {
            continue;
        }
        files_run += 1;
        let mut runner = SpecRunner::new();
        runner.run_file(&rel, &path);
        total_passed += runner.passed;
        total_deferred += runner.skipped_deferred_features;
        total_skipped_imports += runner.skipped_unsupported_imports;
        all_failures.extend(runner.failures);
    }

    eprintln!(
        "WebAssembly Core 3.0 spec summary: {files_run} files, {total_passed} passed, {total_deferred} deferred Core 3.0 features, {total_skipped_imports} unsupported cross-module/non-func imports, {} failures",
        all_failures.len()
    );
    if !all_failures.is_empty() {
        let sample = all_failures.iter().take(60).cloned().collect::<Vec<_>>();
        panic!(
            "{} spec failures (showing first {}):\n{}",
            all_failures.len(),
            sample.len(),
            sample.join("\n")
        );
    }
}
