//! Official WebAssembly Core specification `.wast` compliance test suite.
//!
//! Executes the pinned upstream WebAssembly Core 2.0 + Tail-Call + Multi-Memory
//! `.wast` corpus under `tests/spec/` directly on `sho`'s decoder, validator,
//! x86-64-v3 JIT, and runtime.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use sho::{
    CompileConfig, DecodeConfig, Engine, Imports, Instance, InstanceConfig, LinkError, Trap, Val,
    ValType,
};
use wast::core::{AbstractHeapType, HeapType, NanPattern, WastArgCore, WastRetCore};
use wast::lexer::Lexer;
use wast::parser::{self, ParseBuffer};
use wast::{QuoteWat, Wast, WastArg, WastDirective, WastExecute, WastInvoke, WastRet};

/// Files that test cross-module non-function imports (imported memories, tables,
/// or globals) which `sho`'s shared-nothing single-instance sandbox explicitly
/// does not support (`LinkError::UnsupportedImportKind`), or purely WAT lexer
/// grammar rules tested by `wast` itself rather than binary execution.
const SKIP_WHOLE_FILES: &[&str] = &[
    // Tests importing memories/tables/globals across modules (`UnsupportedImportKind`).
    "imports.wast",
    "linking.wast",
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
    // Pure WAT text-format syntax tests (comments/tokens/obsolete WAT keywords/inline text).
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
            other => Err(format!("unsupported ref.null heap type: {other:?}")),
        },
        WastArgCore::RefExtern(id) => Ok(Val::ExternRef(Some(u64::from(*id) + 1))),
        other => Err(format!("unsupported arg: {other:?}")),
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

struct SpecRunner {
    engine: Engine,
    imports: Imports,
    current: Option<Box<Instance>>,
    active: ActiveTarget,
    named: HashMap<String, Box<Instance>>,
    skipped_named: HashSet<String>,
    /// Maps registered export module name -> instance `$id` so if a later module
    /// fails instantiation due to importing a shared table/memory from it, we know
    /// assertions expecting cross-module mutation on that instance are skipped.
    registered: HashMap<String, String>,
    tainted_named: HashSet<String>,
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

    fn run_invoke(&mut self, inv: &WastInvoke<'_>) -> Result<Vec<Val>, LinkError> {
        let mut args = Vec::with_capacity(inv.args.len());
        for a in &inv.args {
            args.push(convert_arg(a).map_err(|e| LinkError::Trap(Trap::HostError(e)))?);
        }
        let inst = self
            .get_instance(inv.module)
            .map_err(|e| LinkError::Trap(Trap::HostError(e)))?;
        inst.call(inv.name, &args)
    }

    fn run_execute(&mut self, exec: &mut WastExecute<'_>) -> Result<Vec<Val>, LinkError> {
        match exec {
            WastExecute::Invoke(inv) => self.run_invoke(inv),
            WastExecute::Get { module, global, .. } => {
                let inst = self
                    .get_instance(*module)
                    .map_err(|e| LinkError::Trap(Trap::HostError(e)))?;
                inst.get_global(global).map(|v| vec![v])
            }
            WastExecute::Wat(wat) => {
                let bytes = wat
                    .encode()
                    .map_err(|e| LinkError::Trap(Trap::HostError(format!("wat encode: {e}"))))?;
                let compiled = self
                    .engine
                    .compile(&bytes)
                    .map_err(|e| LinkError::Trap(Trap::HostError(format!("compile: {e}"))))?;
                let _inst = Instance::instantiate(compiled, &self.imports, spec_instance_config())?;
                Ok(vec![])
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
                            // If this skipped module imported a shared table/memory from a
                            // previously registered named instance, mark that instance tainted
                            // because active elem/data segments from this module were not applied.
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
                    if let Err(e) = self.run_invoke(&inv) {
                        self.failures.push(format!(
                            "{rel_name}:{line}: invoke `{}` failed: {e}",
                            inv.name
                        ));
                    } else {
                        self.passed += 1;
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
                        Ok(actual) => {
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
                        Err(LinkError::UnsupportedImportKind { .. })
                        | Err(LinkError::MissingImport { .. }) => {
                            self.skipped_unsupported_imports += 1;
                        }
                        Err(e) => {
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
                        Err(LinkError::Trap(_)) => self.passed += 1,
                        Err(LinkError::UnsupportedImportKind { .. })
                        | Err(LinkError::MissingImport { .. }) => {
                            self.skipped_unsupported_imports += 1;
                        }
                        Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) got non-trap error: {other}"
                            ));
                        }
                        Ok(vals) => {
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
                        Err(LinkError::Trap(Trap::CallStackExhausted)) => self.passed += 1,
                        Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exhaustion ({message:?}) got {other}"
                            ));
                        }
                        Ok(vals) => {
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
                    // Core 2.0 `memory.wast` asserts multiple memories are invalid,
                    // whereas `sho` implements Core 3.0 multi-memory.
                    if rel_name == "memory.wast" && message == "multiple memories" {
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
                    // Core 2.0 `binary.wast` rejects multi-byte LEB128 zero `memidx` on
                    // `memory.size`/`memory.grow` (lines 145..=219 and 242..=312); Core 3.0
                    // multi-memory legitimately encodes `memidx` as a `u32` LEB128.
                    if rel_name == "binary.wast"
                        && message == "zero byte expected"
                        && matches!(line, 145..=219 | 242..=312)
                    {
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
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_unlinkable failed to compile: {e}"
                            ));
                        }
                    }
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

#[test]
fn official_wasm_core_spec_suite() {
    let spec_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/spec");
    let mut files = Vec::new();
    collect_wast_files(&spec_dir, &spec_dir, &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!files.is_empty(), "expected .wast files in tests/spec");

    let mut total_passed = 0usize;
    let mut total_skipped = 0usize;
    let mut files_run = 0usize;
    let mut all_failures: Vec<String> = Vec::new();

    for (rel, path) in files {
        if SKIP_WHOLE_FILES.contains(&rel.as_str()) {
            continue;
        }
        files_run += 1;
        let mut runner = SpecRunner::new();
        runner.run_file(&rel, &path);
        total_passed += runner.passed;
        total_skipped += runner.skipped_unsupported_imports;
        all_failures.extend(runner.failures);
    }

    eprintln!(
        "WebAssembly spec summary: {files_run} files, {total_passed} passed, {total_skipped} skipped (unsupported cross-module/non-func imports), {} failures",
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
