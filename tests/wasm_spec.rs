//! Official WebAssembly Core 3.0 specification `.wast` compliance test suite.
//!
//! Executes the upstream WebAssembly Core 3.0 `.wast` corpus (`WebAssembly/spec`
//! `test/core`, including `bulk-memory`, `multi-memory`, `memory64`,
//! `exceptions`, `simd`, and `relaxed-simd`) directly on `sho`'s decoder,
//! validator, x86-64-v3 JIT, and runtime.
//!
//! Explicitly deferred Core 3.0 proposals (WasmGC / typed function references)
//! fail fast with `DecodeError::UnsupportedFeature` and are counted separately
//! as skipped until implemented.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use sho::{
    CompileConfig, CompileError, DecodeConfig, DecodeError, Engine, GlobalType, Imports,
    InstanceConfig, InstanceId, Limits, LinkError, MemType, Module, RefType, Store, TableType,
    Trap, Val, ValType,
};
use wast::core::{AbstractHeapType, HeapType, NanPattern, V128Pattern, WastArgCore, WastRetCore};
use wast::lexer::Lexer;
use wast::parser::{self, ParseBuffer};
use wast::{QuoteWat, Wast, WastArg, WastDirective, WastExecute, WastInvoke, WastRet};

/// Files that exclusively test deferred Core 3.0 proposals (WasmGC / typed
/// function references) or pure WAT text-lexer grammar rules.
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
            | CompileError::UnsupportedFeature(_)
    )
}

fn make_spectest_imports(store: &mut Store) -> Imports {
    let mut imports = Imports::new();
    let p0 = store.new_func(vec![], vec![], |_, _, _| Ok(()));
    let p_i32 = store.new_func(vec![ValType::I32], vec![], |_, _, _| Ok(()));
    let p_i64 = store.new_func(vec![ValType::I64], vec![], |_, _, _| Ok(()));
    let p_f32 = store.new_func(vec![ValType::F32], vec![], |_, _, _| Ok(()));
    let p_f64 = store.new_func(vec![ValType::F64], vec![], |_, _, _| Ok(()));
    let p_i32_f32 = store.new_func(vec![ValType::I32, ValType::F32], vec![], |_, _, _| Ok(()));
    let p_f64_f64 = store.new_func(vec![ValType::F64, ValType::F64], vec![], |_, _, _| Ok(()));
    imports.add_func_handle("spectest", "print", p0);
    imports.add_func_handle("spectest", "print_i32", p_i32);
    imports.add_func_handle("spectest", "print_i64", p_i64);
    imports.add_func_handle("spectest", "print_f32", p_f32);
    imports.add_func_handle("spectest", "print_f64", p_f64);
    imports.add_func_handle("spectest", "print_i32_f32", p_i32_f32);
    imports.add_func_handle("spectest", "print_f64_f64", p_f64_f64);

    let g_i32 = store
        .new_global(
            GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            Val::I32(666),
        )
        .unwrap();
    let g_i64 = store
        .new_global(
            GlobalType {
                val_type: ValType::I64,
                mutable: false,
            },
            Val::I64(666),
        )
        .unwrap();
    let g_f32 = store
        .new_global(
            GlobalType {
                val_type: ValType::F32,
                mutable: false,
            },
            Val::F32(666.6),
        )
        .unwrap();
    let g_f64 = store
        .new_global(
            GlobalType {
                val_type: ValType::F64,
                mutable: false,
            },
            Val::F64(666.6),
        )
        .unwrap();
    imports.add_global("spectest", "global_i32", g_i32);
    imports.add_global("spectest", "global_i64", g_i64);
    imports.add_global("spectest", "global_f32", g_f32);
    imports.add_global("spectest", "global_f64", g_f64);

    let tab = store
        .new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(10, Some(20)),
            },
            Val::FuncRef(None),
        )
        .unwrap();
    imports.add_table("spectest", "table", tab);

    let tab64 = store
        .new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new64(10, Some(20)),
            },
            Val::FuncRef(None),
        )
        .unwrap();
    imports.add_table("spectest", "table64", tab64);

    let mem = store
        .new_memory(MemType {
            limits: Limits::new(1, Some(2)),
        })
        .unwrap();
    imports.add_memory("spectest", "memory", mem);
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
        WastArgCore::V128(v) => Ok(Val::V128(u128::from_le_bytes(v.to_le_bytes()))),
        WastArgCore::RefNull(ht) => match ht {
            HeapType::Abstract {
                ty: AbstractHeapType::Func,
                ..
            } => Ok(Val::FuncRef(None)),
            HeapType::Abstract {
                ty: AbstractHeapType::Extern,
                ..
            } => Ok(Val::ExternRef(None)),
            HeapType::Abstract {
                ty: AbstractHeapType::Exn,
                ..
            } => Ok(Val::ExnRef(None)),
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
        (Val::V128(a), WastRetCore::V128(pat)) => {
            let bytes = a.to_le_bytes();
            match pat {
                V128Pattern::I8x16(exp) => {
                    let mut exp_bytes = [0u8; 16];
                    for i in 0..16 {
                        exp_bytes[i] = exp[i] as u8;
                    }
                    bytes == exp_bytes
                }
                V128Pattern::I16x8(exp) => {
                    let mut exp_bytes = [0u8; 16];
                    for i in 0..8 {
                        exp_bytes[i * 2..i * 2 + 2].copy_from_slice(&exp[i].to_le_bytes());
                    }
                    bytes == exp_bytes
                }
                V128Pattern::I32x4(exp) => {
                    let mut exp_bytes = [0u8; 16];
                    for i in 0..4 {
                        exp_bytes[i * 4..i * 4 + 4].copy_from_slice(&exp[i].to_le_bytes());
                    }
                    bytes == exp_bytes
                }
                V128Pattern::I64x2(exp) => {
                    let mut exp_bytes = [0u8; 16];
                    exp_bytes[0..8].copy_from_slice(&exp[0].to_le_bytes());
                    exp_bytes[8..16].copy_from_slice(&exp[1].to_le_bytes());
                    bytes == exp_bytes
                }
                V128Pattern::F32x4(pats) => (0..4).all(|i| {
                    let bits = u32::from_le_bytes([
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ]);
                    match pats[i] {
                        NanPattern::CanonicalNan => f32_is_canonical_nan(bits),
                        NanPattern::ArithmeticNan => f32_is_arithmetic_nan(bits),
                        NanPattern::Value(e) => bits == e.bits,
                    }
                }),
                V128Pattern::F64x2(pats) => (0..2).all(|i| {
                    let bits = u64::from_le_bytes([
                        bytes[i * 8],
                        bytes[i * 8 + 1],
                        bytes[i * 8 + 2],
                        bytes[i * 8 + 3],
                        bytes[i * 8 + 4],
                        bytes[i * 8 + 5],
                        bytes[i * 8 + 6],
                        bytes[i * 8 + 7],
                    ]);
                    match pats[i] {
                        NanPattern::CanonicalNan => f64_is_canonical_nan(bits),
                        NanPattern::ArithmeticNan => f64_is_arithmetic_nan(bits),
                        NanPattern::Value(e) => bits == e.bits,
                    }
                }),
            }
        }
        (Val::FuncRef(None), WastRetCore::RefNull(None))
        | (Val::ExternRef(None), WastRetCore::RefNull(None))
        | (Val::ExnRef(None), WastRetCore::RefNull(None)) => true,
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
        (
            Val::ExnRef(None),
            WastRetCore::RefNull(Some(HeapType::Abstract {
                ty: AbstractHeapType::Exn,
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
    Inst(InstanceId),
    Skipped,
}

enum ExecResult {
    Ok(Vec<Val>),
    DeferredFeature,
    Err(LinkError),
    HarnessError(String),
}

fn trap_matches_message(trap: &Trap, message: &str) -> bool {
    match trap {
        Trap::Unreachable => message.contains("unreachable"),
        Trap::IntegerDivideByZero => message.contains("integer divide by zero"),
        Trap::IntegerOverflow => message.contains("integer overflow"),
        Trap::InvalidConversionToInteger => message.contains("invalid conversion to integer"),
        Trap::MemoryOutOfBounds => message.contains("out of bounds memory access"),
        Trap::UndefinedElement => {
            message.contains("undefined element") || message.contains("out of bounds table access")
        }
        Trap::UninitializedElement => message.contains("uninitialized element"),
        Trap::IndirectCallTypeMismatch => message.contains("indirect call type mismatch"),
        Trap::CallStackExhausted => message.contains("call stack exhausted"),
        Trap::NullExnReference => message.contains("null exception reference"),
        Trap::NullReference => message.contains("null reference"),
        Trap::NullFuncReference => message.contains("null function reference"),
        Trap::NullStructReference => message.contains("null structure reference"),
        Trap::NullArrayReference => message.contains("null array reference"),
        Trap::NullI31Reference => message.contains("null i31 reference"),
        Trap::CastFailure => message.contains("cast failure"),
        Trap::ArrayOutOfBounds => message.contains("out of bounds array access"),
        Trap::OutOfFuel | Trap::HostError(_) | Trap::Cancelled | Trap::UncaughtException(_) => {
            false
        }
    }
}

struct SpecRunner {
    engine: Engine,
    store: Store,
    imports: Imports,
    active: ActiveTarget,
    named: HashMap<String, InstanceId>,
    defs: HashMap<String, Arc<Module>>,
    skipped_named: HashSet<String>,
    skipped_defs: HashSet<String>,
    skipped_registered: HashSet<String>,
    skipped_deferred_features: usize,
    skipped_text_only: usize,
    passed: usize,
    failures: Vec<String>,
}

impl SpecRunner {
    fn new() -> Self {
        let mut store = Store::new(spec_instance_config());
        let imports = make_spectest_imports(&mut store);
        Self {
            engine: spec_engine(),
            store,
            imports,
            active: ActiveTarget::Skipped,
            named: HashMap::new(),
            defs: HashMap::new(),
            skipped_named: HashSet::new(),
            skipped_defs: HashSet::new(),
            skipped_registered: HashSet::new(),
            skipped_deferred_features: 0,
            skipped_text_only: 0,
            passed: 0,
            failures: Vec::new(),
        }
    }

    fn is_target_skipped(&self, module: Option<wast::token::Id<'_>>) -> bool {
        match module {
            Some(id) => self.skipped_named.contains(id.name()),
            None => matches!(self.active, ActiveTarget::Skipped),
        }
    }

    fn get_instance_id(&self, module: Option<wast::token::Id<'_>>) -> Result<InstanceId, String> {
        match module {
            Some(id) => self
                .named
                .get(id.name())
                .copied()
                .ok_or_else(|| format!("unknown module instance `${}`", id.name())),
            None => match self.active {
                ActiveTarget::Inst(id) => Ok(id),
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
                Err(e) => return ExecResult::HarnessError(e),
            }
        }
        let inst = match self.get_instance_id(inv.module) {
            Ok(i) => i,
            Err(e) => return ExecResult::HarnessError(e),
        };
        match self.store.call(inst, inv.name, &args) {
            Ok(vals) => ExecResult::Ok(vals),
            Err(e) => ExecResult::Err(e),
        }
    }

    fn run_execute(&mut self, exec: &mut WastExecute<'_>) -> ExecResult {
        match exec {
            WastExecute::Invoke(inv) => self.run_invoke(inv),
            WastExecute::Get { module, global, .. } => {
                let inst = match self.get_instance_id(*module) {
                    Ok(i) => i,
                    Err(e) => return ExecResult::HarnessError(e),
                };
                match self.store.get_export_global(inst, global) {
                    Ok(v) => ExecResult::Ok(vec![v]),
                    Err(e) => ExecResult::Err(e),
                }
            }
            WastExecute::Wat(wat) => {
                let bytes = match wat.encode() {
                    Ok(b) => b,
                    Err(e) => return ExecResult::HarnessError(format!("wat encode: {e}")),
                };
                let compiled = match self.engine.compile(&bytes) {
                    Ok(m) => m,
                    Err(e) if is_deferred_core3_feature(&e) => return ExecResult::DeferredFeature,
                    Err(e) => return ExecResult::HarnessError(format!("compile: {e}")),
                };
                match self.store.instantiate(compiled, &self.imports) {
                    Ok(_) => ExecResult::Ok(vec![]),
                    Err(LinkError::MissingImport { module, .. })
                        if self.skipped_registered.contains(&module) =>
                    {
                        ExecResult::DeferredFeature
                    }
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
                    match self.store.instantiate(compiled, &self.imports) {
                        Ok(inst) => {
                            if let Some(name) = id_name {
                                self.skipped_named.remove(&name);
                                self.named.insert(name, inst);
                            }
                            self.active = ActiveTarget::Inst(inst);
                            self.passed += 1;
                        }
                        Err(LinkError::MissingImport { module, .. })
                            if self.skipped_registered.contains(&module) =>
                        {
                            self.active = ActiveTarget::Skipped;
                            if let Some(name) = id_name {
                                self.skipped_named.insert(name);
                            }
                            self.skipped_deferred_features += 1;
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
                WastDirective::ModuleDefinition(mut qwat) => {
                    let id_name = match &qwat {
                        QuoteWat::Wat(wast::Wat::Module(m)) => m.id.map(|id| id.name().to_owned()),
                        _ => None,
                    };
                    let bytes = match qwat.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: module definition encode error: {e}"
                            ));
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Ok(m) => {
                            if let Some(name) = id_name {
                                self.skipped_defs.remove(&name);
                                self.defs.insert(name, m);
                            }
                            self.passed += 1;
                        }
                        Err(e) if is_deferred_core3_feature(&e) => {
                            if let Some(name) = id_name {
                                self.skipped_defs.insert(name);
                            }
                            self.skipped_deferred_features += 1;
                        }
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: module definition compile failed: {e}"
                            ));
                        }
                    }
                }
                WastDirective::ModuleInstance {
                    instance, module, ..
                } => {
                    let def_name = module.map(|id| id.name().to_owned());
                    let inst_name = instance.map(|id| id.name().to_owned());
                    if def_name
                        .as_deref()
                        .is_some_and(|n| self.skipped_defs.contains(n))
                    {
                        self.active = ActiveTarget::Skipped;
                        if let Some(name) = inst_name {
                            self.skipped_named.insert(name);
                        }
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    let Some(compiled) =
                        def_name.as_deref().and_then(|n| self.defs.get(n)).cloned()
                    else {
                        self.failures.push(format!(
                            "{rel_name}:{line}: unknown module definition `{def_name:?}`"
                        ));
                        continue;
                    };
                    match self.store.instantiate(compiled, &self.imports) {
                        Ok(inst) => {
                            if let Some(name) = inst_name {
                                self.skipped_named.remove(&name);
                                self.named.insert(name, inst);
                            }
                            self.active = ActiveTarget::Inst(inst);
                            self.passed += 1;
                        }
                        Err(e) => {
                            self.failures
                                .push(format!("{rel_name}:{line}: module instance failed: {e}"));
                        }
                    }
                }
                WastDirective::Register { name, module, .. } => {
                    if self.is_target_skipped(module) {
                        self.skipped_registered.insert(name.to_owned());
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    match self.get_instance_id(module) {
                        Ok(inst) => {
                            self.skipped_registered.remove(name);
                            self.imports.add_instance(name, &self.store, inst);
                            self.passed += 1;
                        }
                        Err(e) => {
                            self.failures
                                .push(format!("{rel_name}:{line}: register `{name}` failed: {e}"));
                        }
                    }
                }
                WastDirective::Invoke(inv) => {
                    if self.is_target_skipped(inv.module) {
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    match self.run_invoke(&inv) {
                        ExecResult::Ok(_) => self.passed += 1,
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::Err(e) => self.failures.push(format!(
                            "{rel_name}:{line}: invoke `{}` failed: {e}",
                            inv.name
                        )),
                        ExecResult::HarnessError(e) => self.failures.push(format!(
                            "{rel_name}:{line}: invoke `{}` harness error: {e}",
                            inv.name
                        )),
                    }
                }
                WastDirective::AssertReturn {
                    mut exec, results, ..
                } => {
                    if self.exec_target_skipped(&exec) {
                        self.skipped_deferred_features += 1;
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
                        ExecResult::Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_return trapped/failed: {e}"
                            ));
                        }
                        ExecResult::HarnessError(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_return harness error: {e}"
                            ));
                        }
                    }
                }
                WastDirective::AssertTrap {
                    mut exec, message, ..
                } => {
                    if self.exec_target_skipped(&exec) {
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    match self.run_execute(&mut exec) {
                        ExecResult::Err(LinkError::Trap(ref t))
                            if trap_matches_message(t, message) =>
                        {
                            self.passed += 1;
                        }
                        ExecResult::Err(LinkError::Trap(t)) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap expected {message:?}, got {t:?}"
                            ));
                        }
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) got non-trap error: {other}"
                            ));
                        }
                        ExecResult::HarnessError(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) harness error: {e}"
                            ));
                        }
                        ExecResult::Ok(vals) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_trap ({message:?}) unexpectedly succeeded with {vals:?}"
                            ));
                        }
                    }
                }
                WastDirective::AssertException { mut exec, .. } => {
                    if self.exec_target_skipped(&exec) {
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    match self.run_execute(&mut exec) {
                        ExecResult::Err(LinkError::Trap(Trap::UncaughtException(_))) => {
                            self.passed += 1;
                        }
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exception got non-exception error: {other}"
                            ));
                        }
                        ExecResult::HarnessError(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exception harness error: {e}"
                            ));
                        }
                        ExecResult::Ok(vals) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exception unexpectedly succeeded with {vals:?}"
                            ));
                        }
                    }
                }
                WastDirective::AssertExhaustion { call, message, .. } => {
                    if self.is_target_skipped(call.module) {
                        self.skipped_deferred_features += 1;
                        continue;
                    }
                    match self.run_invoke(&call) {
                        ExecResult::Err(LinkError::Trap(Trap::CallStackExhausted)) => {
                            self.passed += 1;
                        }
                        ExecResult::DeferredFeature => self.skipped_deferred_features += 1,
                        ExecResult::Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exhaustion ({message:?}) got {other}"
                            ));
                        }
                        ExecResult::HarnessError(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_exhaustion ({message:?}) harness error: {e}"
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
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_invalid ({message:?}) encode error: {e}"
                            ));
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Err(e) if is_deferred_core3_feature(&e) => {
                            self.skipped_deferred_features += 1;
                        }
                        Err(CompileError::Validate(_)) | Err(CompileError::Decode(_)) => {
                            self.passed += 1;
                        }
                        Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_invalid ({message:?}) got unexpected error: {other}"
                            ));
                        }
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
                        self.skipped_text_only += 1;
                        continue;
                    }
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_malformed ({message:?}) encode error: {e}"
                            ));
                            continue;
                        }
                    };
                    match self.engine.compile(&bytes) {
                        Err(e) if is_deferred_core3_feature(&e) => {
                            self.skipped_deferred_features += 1;
                        }
                        Err(CompileError::Decode(_)) | Err(CompileError::Validate(_)) => {
                            self.passed += 1;
                        }
                        Err(other) => {
                            self.failures.push(format!(
                                "{rel_name}:{line}: assert_malformed ({message:?}) got unexpected error: {other}"
                            ));
                        }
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
                        Ok(compiled) => match self.store.instantiate(compiled, &self.imports) {
                            Err(LinkError::MissingImport { .. })
                            | Err(LinkError::ImportTypeMismatch { .. })
                            | Err(LinkError::UnsupportedImportKind { .. }) => self.passed += 1,
                            Err(other) => {
                                self.failures.push(format!(
                                    "{rel_name}:{line}: assert_unlinkable ({message:?}) got unexpected error: {other}"
                                ));
                            }
                            Ok(_) => {
                                self.failures.push(format!(
                                    "{rel_name}:{line}: assert_unlinkable ({message:?}) unexpectedly linked!"
                                ));
                            }
                        },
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
const DEFERRED_SUBDIRS: &[&str] = &["gc"];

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
        .filter(|s| !s.is_empty())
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
    let mut total_text_only = 0usize;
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
        total_text_only += runner.skipped_text_only;
        all_failures.extend(runner.failures);
    }

    eprintln!(
        "WebAssembly Core 3.0 spec summary: {files_run} files, {total_passed} passed, {total_deferred} deferred Core 3.0 features, {total_text_only} text-only skipped, {} failures",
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

/// Validates every `Module`, `AssertInvalid`, and `AssertMalformed` across all
/// 27 WasmGC and typed-function-reference `.wast` suites (Phase 2 gate).
#[test]
fn official_wasm_core3_gc_decode_and_validate() {
    use sho::binary::decode_module_with_config;
    use sho::validate::validate_module_with_config;

    let spec_dir = resolve_cached_spec_dir();
    let mut files = Vec::new();
    collect_wast_files(&spec_dir, &spec_dir, &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let gc_top_level: &[&str] = &[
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
    ];

    let cfg = DecodeConfig {
        max_br_table_targets: 200_000,
        ..DecodeConfig::default()
    };

    let mut files_checked = 0usize;
    let mut passed = 0usize;
    let mut failures = Vec::new();

    for (rel, path) in files {
        let is_gc_subdir = rel.starts_with("gc/");
        let is_gc_top = gc_top_level.contains(&rel.as_str());
        if !is_gc_subdir && !is_gc_top {
            continue;
        }
        files_checked += 1;
        let src = fs::read_to_string(&path).expect("read gc .wast");
        let mut lexer = Lexer::new(&src);
        lexer.allow_confusing_unicode(true);
        let buf = ParseBuffer::new_with_lexer(lexer).expect("lex gc .wast");
        let wast: Wast<'_> = parser::parse(&buf).expect("parse gc .wast");

        for directive in wast.directives {
            let line = directive.span().linecol_in(&src).0 + 1;
            match directive {
                WastDirective::Module(mut qwat) | WastDirective::ModuleDefinition(mut qwat) => {
                    let bytes = match qwat.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            failures.push(format!("{rel}:{line}: encode error: {e}"));
                            continue;
                        }
                    };
                    match decode_module_with_config(&bytes, cfg)
                        .map_err(|e| format!("decode: {e}"))
                        .and_then(|m| {
                            validate_module_with_config(m, cfg)
                                .map_err(|e| format!("validate: {e}"))
                        }) {
                        Ok(_) => passed += 1,
                        Err(e) => failures.push(format!("{rel}:{line}: valid module failed: {e}")),
                    }
                }
                WastDirective::AssertInvalid {
                    mut module,
                    message,
                    ..
                } => {
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            failures
                                .push(format!("{rel}:{line}: assert_invalid encode error: {e}"));
                            continue;
                        }
                    };
                    let res = decode_module_with_config(&bytes, cfg)
                        .map_err(|e| format!("decode: {e}"))
                        .and_then(|m| {
                            validate_module_with_config(m, cfg)
                                .map_err(|e| format!("validate: {e}"))
                        });
                    if res.is_err() {
                        passed += 1;
                    } else {
                        failures.push(format!(
                            "{rel}:{line}: assert_invalid ({message:?}) unexpectedly validated!"
                        ));
                    }
                }
                WastDirective::AssertMalformed {
                    mut module,
                    message,
                    ..
                } => {
                    if matches!(module, QuoteWat::QuoteModule(_, _)) {
                        continue;
                    }
                    let bytes = match module.encode() {
                        Ok(b) => b,
                        Err(e) => {
                            failures
                                .push(format!("{rel}:{line}: assert_malformed encode error: {e}"));
                            continue;
                        }
                    };
                    let res = decode_module_with_config(&bytes, cfg)
                        .map_err(|e| format!("decode: {e}"))
                        .and_then(|m| {
                            validate_module_with_config(m, cfg)
                                .map_err(|e| format!("validate: {e}"))
                        });
                    if res.is_err() {
                        passed += 1;
                    } else {
                        failures.push(format!(
                            "{rel}:{line}: assert_malformed ({message:?}) unexpectedly decoded!"
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    eprintln!(
        "Core 3.0 WasmGC decode+validate summary: {files_checked} files, {passed} passed, {} failures",
        failures.len()
    );
    assert_eq!(
        files_checked, 27,
        "expected all 27 WasmGC / typed-ref .wast files"
    );
    if !failures.is_empty() {
        let sample = failures.iter().take(60).cloned().collect::<Vec<_>>();
        panic!(
            "{} WasmGC decode/validate failures (showing first {}):\n{}",
            failures.len(),
            sample.len(),
            sample.join("\n")
        );
    }
}
