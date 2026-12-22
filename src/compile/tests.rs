use super::*;
use crate::binary::{BlockType, CatchClause, FuncType, Instr, MemArg, ValType};
use crate::binary::{
    DataMode, DataSegment, ElemItems, ElemMode, ElemSegment, Export, ExportKind, FuncBody,
    GlobalDef, GlobalType, Import, ImportDesc, Limits, MemType, Module, RefType, TableType,
};
use crate::runtime::{Imports, Instance, InstanceConfig, LinkError, Val};
use crate::trap::Trap;
use crate::validate::{ValidatedModule, validate_module_with_config};
use crate::x64::{Asm, AsmError};
use std::sync::Arc;

fn validate_module(module: Module) -> Result<ValidatedModule, crate::validate::ValidateError> {
    validate_module_with_config(module, crate::binary::DecodeConfig::default())
}

fn run_module(module: Module, imports: &Imports, cfg: InstanceConfig) -> Box<Instance> {
    let vm = validate_module(module).expect("valid module");
    let compiled = CompiledModule::compile(vm).expect("compile module");
    Instance::instantiate(compiled, imports, cfg).expect("instantiate module")
}

#[test]
fn jit_execute_minimal_add_binary() {
    let wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type
        0x03, 0x02, 0x01, 0x00, // func
        0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code
    ];
    let compiled = CompiledModule::from_bytes(wasm).unwrap();
    let mut inst =
        Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
    let out = inst.call("add", &[Val::I32(17), Val::I32(25)]).unwrap();
    assert_eq!(out, vec![Val::I32(42)]);
}

#[test]
fn jit_guard_page_memory_and_oob_sigsegv_trap() {
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(2),
        },
    });
    m.functions.push(0);
    m.exports.push(Export {
        name: "load".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.data.push(DataSegment {
        mode: DataMode::Active {
            mem_idx: 0,
            offset: vec![Instr::I32Const(16), Instr::End],
        },
        data: 0x1234_5678u32.to_le_bytes().to_vec(),
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    assert_eq!(
        inst.call("load", &[Val::I32(16)]).unwrap(),
        vec![Val::I32(0x1234_5678)]
    );
    // Out-of-bounds into PROT_NONE guard slab must trap cleanly via SIGSEGV!
    assert_eq!(
        inst.call("load", &[Val::I32(65_536)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    // Instance remains usable after recovering from SIGSEGV trap.
    assert_eq!(
        inst.call("load", &[Val::I32(16)]).unwrap(),
        vec![Val::I32(0x1234_5678)]
    );
}

#[test]
fn jit_div_rem_edge_cases_and_bitops() {
    let mut m = Module::default();
    let bin32 = FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    };
    let un32 = FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    };
    m.types
        .extend([bin32, un32].into_iter().map(crate::binary::SubType::func));
    m.functions.extend([0, 0, 1, 1, 1]);
    for (i, name) in ["div_s", "rem_s", "clz", "ctz", "popcnt"]
        .into_iter()
        .enumerate()
    {
        m.exports.push(Export {
            name: name.to_owned(),
            kind: ExportKind::Func,
            index: i as u32,
        });
    }
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32DivS,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32RemS,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::I32Clz, Instr::End],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::I32Ctz, Instr::End],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::I32Popcnt, Instr::End],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    assert_eq!(
        inst.call("div_s", &[Val::I32(-20), Val::I32(3)]).unwrap(),
        vec![Val::I32(-6)]
    );
    assert_eq!(
        inst.call("div_s", &[Val::I32(10), Val::I32(0)]),
        Err(LinkError::Trap(Trap::IntegerDivideByZero))
    );
    assert_eq!(
        inst.call("div_s", &[Val::I32(i32::MIN), Val::I32(-1)]),
        Err(LinkError::Trap(Trap::IntegerOverflow))
    );
    // Signed MIN % -1 must return 0 without trapping!
    assert_eq!(
        inst.call("rem_s", &[Val::I32(i32::MIN), Val::I32(-1)])
            .unwrap(),
        vec![Val::I32(0)]
    );
    assert_eq!(
        inst.call("clz", &[Val::I32(0)]).unwrap(),
        vec![Val::I32(32)]
    );
    assert_eq!(
        inst.call("ctz", &[Val::I32(0)]).unwrap(),
        vec![Val::I32(32)]
    );
    assert_eq!(
        inst.call("popcnt", &[Val::I32(0b1011_0100)]).unwrap(),
        vec![Val::I32(4)]
    );
}

#[test]
fn jit_floating_point_nan_and_rounding_semantics() {
    let mut m = Module::default();
    let bin64 = FuncType {
        params: vec![ValType::F64, ValType::F64],
        results: vec![ValType::F64],
    };
    let cmp64 = FuncType {
        params: vec![ValType::F64, ValType::F64],
        results: vec![ValType::I32],
    };
    let un64 = FuncType {
        params: vec![ValType::F64],
        results: vec![ValType::F64],
    };
    m.types.extend(
        [bin64, cmp64, un64]
            .into_iter()
            .map(crate::binary::SubType::func),
    );
    m.functions.extend([0, 0, 1, 1, 2]);
    for (i, name) in ["min", "max", "lt", "ne", "nearest"]
        .into_iter()
        .enumerate()
    {
        m.exports.push(Export {
            name: name.to_owned(),
            kind: ExportKind::Func,
            index: i as u32,
        });
    }
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Min,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Max,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Lt,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Ne,
            Instr::End,
        ],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::F64Nearest, Instr::End],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    let min_zero = inst.call("min", &[Val::F64(0.0), Val::F64(-0.0)]).unwrap()[0]
        .as_f64()
        .unwrap();
    assert!(min_zero == 0.0 && min_zero.is_sign_negative());
    let max_zero = inst.call("max", &[Val::F64(-0.0), Val::F64(0.0)]).unwrap()[0]
        .as_f64()
        .unwrap();
    assert!(max_zero == 0.0 && max_zero.is_sign_positive());
    assert_eq!(
        inst.call("lt", &[Val::F64(f64::NAN), Val::F64(1.0)])
            .unwrap(),
        vec![Val::I32(0)]
    );
    assert_eq!(
        inst.call("ne", &[Val::F64(f64::NAN), Val::F64(f64::NAN)])
            .unwrap(),
        vec![Val::I32(1)]
    );
    // Banker's rounding (round-to-even).
    assert_eq!(
        inst.call("nearest", &[Val::F64(2.5)]).unwrap(),
        vec![Val::F64(2.0)]
    );
    assert_eq!(
        inst.call("nearest", &[Val::F64(3.5)]).unwrap(),
        vec![Val::F64(4.0)]
    );
}

#[test]
fn jit_br_table_multi_value_tail_call_and_indirect_call() {
    let mut m = Module::default();
    // type 0: (i32, i32) -> i32 (tail-recursive sum_to(n, acc))
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    }));
    // type 1: (i32) -> (i32, i32) (multi-value return via br_table)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32, ValType::I32],
    }));
    m.tables.push(
        TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: 2,
                max: Some(4),
            },
        }
        .into(),
    );
    m.elements.push(ElemSegment {
        elem_type: RefType::FUNCREF,
        mode: ElemMode::Active {
            table_idx: 0,
            offset: vec![Instr::I32Const(0), Instr::End],
        },
        items: ElemItems::FuncIndices(vec![0, 1]),
    });
    m.functions.extend([0, 1, 0]);
    m.exports.push(Export {
        name: "sum_tail".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.exports.push(Export {
        name: "dispatch".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.exports.push(Export {
        name: "call_ind".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });

    // func 0: if n == 0 return acc else return_call 0 (n - 1, acc + n)
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Eqz,
            Instr::If(BlockType::Val(ValType::I32)),
            Instr::LocalGet(1),
            Instr::Else,
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalGet(1),
            Instr::LocalGet(0),
            Instr::I32Add,
            Instr::ReturnCall(0),
            Instr::End,
            Instr::End,
        ],
    });

    // func 1: br_table returning two i32s
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Block(BlockType::Empty),
            Instr::Block(BlockType::Empty),
            Instr::LocalGet(0),
            Instr::BrTable {
                targets: vec![0, 1],
                default: 1,
            },
            Instr::End,
            Instr::I32Const(10),
            Instr::I32Const(20),
            Instr::Return,
            Instr::End,
            Instr::I32Const(30),
            Instr::I32Const(40),
            Instr::End,
        ],
    });

    // func 2: call_indirect(slot = arg0, value = arg1) using type 0
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(1),
            Instr::I32Const(0),
            Instr::LocalGet(0),
            Instr::CallIndirect {
                type_idx: 0,
                table_idx: 0,
            },
            Instr::End,
        ],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    // 10,000-deep tail recursion proves O(1) stack frame reuse!
    let sum = inst
        .call("sum_tail", &[Val::I32(10_000), Val::I32(0)])
        .unwrap();
    assert_eq!(sum, vec![Val::I32(50_005_000)]);

    assert_eq!(
        inst.call("dispatch", &[Val::I32(0)]).unwrap(),
        vec![Val::I32(10), Val::I32(20)]
    );
    assert_eq!(
        inst.call("dispatch", &[Val::I32(5)]).unwrap(),
        vec![Val::I32(30), Val::I32(40)]
    );

    // Valid indirect call to slot 0 (sum_tail)
    assert_eq!(
        inst.call("call_ind", &[Val::I32(0), Val::I32(10)]).unwrap(),
        vec![Val::I32(55)]
    );
    // Indirect call to slot 1 (wrong type!) traps with IndirectCallTypeMismatch.
    assert_eq!(
        inst.call("call_ind", &[Val::I32(1), Val::I32(10)]),
        Err(LinkError::Trap(Trap::IndirectCallTypeMismatch))
    );
}

#[test]
fn jit_host_import_default_deny_and_fuel_exhaustion() {
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.imports.push(Import {
        module: "env".to_owned(),
        name: "double".to_owned(),
        desc: ImportDesc::Func(0),
    });
    m.globals.push(GlobalDef {
        ty: GlobalType {
            val_type: ValType::I32,
            mutable: true,
        },
        init: vec![Instr::I32Const(0), Instr::End],
    });
    m.functions.extend([0, 0]);
    m.exports.push(Export {
        name: "call_host".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.exports.push(Export {
        name: "spin".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::Call(0), Instr::End],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::Br(0),
            Instr::End,
            Instr::I32Const(0),
            Instr::End,
        ],
    });

    let compiled = CompiledModule::compile(validate_module(m).unwrap()).unwrap();
    // Default-deny: missing import rejected.
    assert!(matches!(
        Instance::instantiate(
            Arc::clone(&compiled),
            &Imports::new(),
            InstanceConfig::default()
        ),
        Err(LinkError::MissingImport { .. })
    ));

    let mut imports = Imports::new();
    imports.add_func(
        "env",
        "double",
        vec![ValType::I32],
        vec![ValType::I32],
        |_caller, args, rets| {
            rets[0] = Val::I32(args[0].as_i32().unwrap() * 2);
            Ok(())
        },
    );
    let cfg = InstanceConfig {
        fuel_budget: 200,
        fuel_slice: 50,
        ..InstanceConfig::default()
    };
    let mut inst = Instance::instantiate(compiled, &imports, cfg).unwrap();
    assert_eq!(
        inst.call("call_host", &[Val::I32(21)]).unwrap(),
        vec![Val::I32(42)]
    );
    // Infinite loop must trap cleanly with OutOfFuel!
    assert_eq!(
        inst.call("spin", &[Val::I32(0)]),
        Err(LinkError::Trap(Trap::OutOfFuel))
    );
}

#[test]
fn jit_multi_memory_bulk_memory_and_passive_data_drop() {
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(2),
        },
    });
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(2),
        },
    });
    m.data_count = Some(1);
    m.data.push(DataSegment {
        mode: DataMode::Passive,
        data: b"ABCD".to_vec(),
    });
    m.functions.push(0);
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    // Initialize mem 0 from passive data 0, copy mem 0 -> mem 1, fill mem 0
    // with 0xFF, drop data 0, then load little-endian u32 from mem 1!
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Const(0),
            Instr::I32Const(4),
            Instr::MemoryInit {
                data_idx: 0,
                mem_idx: 0,
            },
            Instr::I32Const(8),
            Instr::I32Const(0),
            Instr::I32Const(4),
            Instr::MemoryCopy { dst: 1, src: 0 },
            Instr::I32Const(0),
            Instr::I32Const(0xff),
            Instr::I32Const(4),
            Instr::MemoryFill(0),
            Instr::DataDrop(0),
            Instr::I32Const(8),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 1,
            }),
            Instr::End,
        ],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    let expected = i32::from_le_bytes(*b"ABCD");
    assert_eq!(inst.call("run", &[]).unwrap(), vec![Val::I32(expected)]);
    assert_eq!(&inst.memory(0).unwrap()[0..4], &[0xff; 4]);
}

#[test]
fn jit_reference_types_tables_and_trunc_sat_conversions() {
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::F64],
        results: vec![ValType::I32],
    }));
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    m.tables.push(
        TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(4),
            },
        }
        .into(),
    );
    m.functions.extend([0, 0, 1]);
    for (i, name) in ["trunc_s", "trunc_sat_s", "table_ops"]
        .into_iter()
        .enumerate()
    {
        m.exports.push(Export {
            name: name.to_owned(),
            kind: ExportKind::Func,
            index: i as u32,
        });
    }
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::I32TruncF64S, Instr::End],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::I32TruncSatF64S, Instr::End],
    });
    // Grow table by 2 with ref.func 2, check ref.is_null on slot 0 (true=1) and slot 1 (false=0).
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::RefFunc(2),
            Instr::I32Const(2),
            Instr::TableGrow(0),
            Instr::Drop,
            Instr::I32Const(0),
            Instr::TableGet(0),
            Instr::RefIsNull,
            Instr::I32Const(1),
            Instr::TableGet(0),
            Instr::RefIsNull,
            Instr::I32Sub, // 1 - 0 == 1
            Instr::TableSize(0),
            Instr::I32Add, // 1 + 3 == 4
            Instr::End,
        ],
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    assert_eq!(
        inst.call("trunc_s", &[Val::F64(f64::NAN)]),
        Err(LinkError::Trap(Trap::InvalidConversionToInteger))
    );
    assert_eq!(
        inst.call("trunc_s", &[Val::F64(1e20)]),
        Err(LinkError::Trap(Trap::IntegerOverflow))
    );
    assert_eq!(
        inst.call("trunc_sat_s", &[Val::F64(f64::NAN)]).unwrap(),
        vec![Val::I32(0)]
    );
    assert_eq!(
        inst.call("trunc_sat_s", &[Val::F64(1e20)]).unwrap(),
        vec![Val::I32(i32::MAX)]
    );
    assert_eq!(inst.call("table_ops", &[]).unwrap(), vec![Val::I32(4)]);
}

#[test]
fn compact_local_zeroing_and_compile_code_size_limit() {
    // Function with 500 numeric + 500 funcref locals must zero-init accurately
    // and emit compact loop code rather than 7+ KB of linear stores.
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.functions.push(0);
    m.exports.push(Export {
        name: "check_locals".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    let mut locals = vec![ValType::I32; 500];
    locals.extend(std::iter::repeat_n(ValType::FUNCREF, 500));
    m.codes.push(FuncBody {
        locals,
        body: vec![
            // param 0 + local 1 (0) + local 500 (0) + ref.is_null(local 501) (1) + ref.is_null(local 1000) (1)
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32Add,
            Instr::LocalGet(500),
            Instr::I32Add,
            Instr::LocalGet(501),
            Instr::RefIsNull,
            Instr::I32Add,
            Instr::LocalGet(1000),
            Instr::RefIsNull,
            Instr::I32Add,
            Instr::End,
        ],
    });

    let compiled = CompiledModule::compile(validate_module(m.clone()).unwrap()).unwrap();
    assert!(
        compiled.arena().code_len() < 1024,
        "expected compact loop local init, got {} bytes",
        compiled.arena().code_len()
    );
    let mut inst = Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default())
        .expect("instantiate");
    assert_eq!(
        inst.call("check_locals", &[Val::I32(40)]).unwrap(),
        vec![Val::I32(42)]
    );

    // Enforcing a tiny code-size cap must fail cleanly with LimitExceeded.
    let tiny_cfg = CompileConfig {
        max_code_bytes: 32,
        ..CompileConfig::default()
    };
    let res = CompiledModule::compile_with_config(validate_module(m).unwrap(), tiny_cfg);
    assert!(matches!(
        res,
        Err(CompileError::LimitExceeded("emitted code size"))
    ));
}

#[test]
fn emitted_machine_code_is_pic_and_deterministic() {
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.imports.push(Import {
        module: "env".to_owned(),
        name: "cb".to_owned(),
        desc: ImportDesc::Func(0),
    });
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: None,
        },
    });
    m.functions.push(0);
    m.exports.push(Export {
        name: "run".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::Call(0),
            Instr::MemorySize(0),
            Instr::I32Add,
            Instr::End,
        ],
    });
    let vm = validate_module(m).unwrap();
    let a = compile_to_pic(&vm, CompileConfig::default()).unwrap();
    let b = compile_to_pic(&vm, CompileConfig::default()).unwrap();
    assert_eq!(a.code, b.code);
    assert_eq!(a.func_offsets, b.func_offsets);

    // Verify none of the live process helper addresses appear verbatim in PIC bytes.
    for addr in [
        crate::runtime::rt_trap as *const () as usize as u64,
        crate::runtime::rt_fuel_check as *const () as usize as u64,
        crate::runtime::rt_call_host as *const () as usize as u64,
        crate::runtime::rt_memory_size as *const () as usize as u64,
    ] {
        let needle = addr.to_le_bytes();
        assert!(
            !a.code.windows(8).any(|w| w == needle),
            "found non-PIC absolute helper address {addr:#x} in emitted code"
        );
    }
}

#[test]
fn build_try_index_nested_identical_and_sibling_spans() {
    let mk = |start_pc, end_pc| TryTableEntry {
        start_pc,
        end_pc,
        frame_bytes: 0,
        clause_start: 0,
        clause_len: 0,
        parent: u32::MAX,
    };
    // Post-order: inner closed before outer!
    // 0: inner1 [20, 30) inside 3
    // 1: inner2 [40, 50) inside 3
    // 2: inner_same [40, 50) (strictly inside 1? No, 1 closed before 2 so 2 encloses 1!)
    // 3: outer [10, 60)
    // 4: sibling [70, 80)
    let mut entries = vec![
        mk(20, 30), // 0: inner1
        mk(40, 50), // 1: innermost at [40, 50)
        mk(40, 50), // 2: enclosing [40, 50)
        mk(10, 60), // 3: outer
        mk(70, 80), // 4: disjoint sibling
    ];
    let spans = build_try_index(&mut entries);
    assert_eq!(entries[0].parent, 3);
    assert_eq!(entries[1].parent, 2);
    assert_eq!(entries[2].parent, 3);
    assert_eq!(entries[3].parent, u32::MAX);
    assert_eq!(entries[4].parent, u32::MAX);
    assert_eq!(
        spans,
        vec![
            TrySpan {
                start_pc: 10,
                end_pc: 20,
                entry_idx: 3
            },
            TrySpan {
                start_pc: 20,
                end_pc: 30,
                entry_idx: 0
            },
            TrySpan {
                start_pc: 30,
                end_pc: 40,
                entry_idx: 3
            },
            TrySpan {
                start_pc: 40,
                end_pc: 50,
                entry_idx: 1
            },
            TrySpan {
                start_pc: 50,
                end_pc: 60,
                entry_idx: 3
            },
            TrySpan {
                start_pc: 70,
                end_pc: 80,
                entry_idx: 4
            },
        ]
    );
}

#[test]
fn sho_debug_flag_parsing_and_perfmap_formatting() {
    assert_eq!(
        parse_debug_flags(""),
        Ok(DebugFlags {
            perfmap: false,
            tierup: false,
        })
    );
    assert_eq!(
        parse_debug_flags(" perfmap , "),
        Ok(DebugFlags {
            perfmap: true,
            tierup: false,
        })
    );
    assert_eq!(
        parse_debug_flags("tierup,perfmap"),
        Ok(DebugFlags {
            perfmap: true,
            tierup: true,
        })
    );
    assert!(parse_debug_flags("bogus").is_err());

    assert_eq!(
        format_perfmap_line(0x7f12_3400_1000, 0x1a0, "sho_jit#1::js_rt get\nprop"),
        "7f1234001000 1a0 sho_jit#1::js_rt_get_prop\n"
    );
}

#[test]
fn compiled_module_exposes_code_len_and_func_machine_code() {
    let wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
        0x03, 0x02, 0x01, 0x00, // func 0
        0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
    ];
    let m = CompiledModule::from_bytes(wasm).expect("compile add");
    assert_eq!(m.func_count(), 1);
    assert!(m.code_len() > 0);
    let code = m.func_machine_code(0).expect("func 0 machine code");
    assert!(!code.is_empty() && code.len() < m.code_len());
    assert!(m.func_machine_code(1).is_none());
}

#[test]
fn t1_register_cache_spills_aliasing_eh_and_fused_nan_branches() {
    use crate::binary::TagType;

    let mut m = Module::default();
    // Type 0: (i32, i32) -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    }));
    // Type 1: (i32) -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    // Type 2: () -> () (tag type)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    // Type 3: (f64, f64) -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::F64, ValType::F64],
        results: vec![ValType::I32],
    }));
    m.tags.push(TagType { type_idx: 2 });
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });

    // Func 0: deep_spill(a, b) -> sum of 12 simultaneously live computed values (> 9 volatile GPRs).
    m.functions.push(0);
    let mut deep_body = Vec::new();
    for k in 1..=12i32 {
        deep_body.push(Instr::LocalGet(0));
        deep_body.push(Instr::I32Const(k));
        deep_body.push(Instr::I32Add);
    }
    for _ in 0..11 {
        deep_body.push(Instr::I32Add);
    }
    deep_body.push(Instr::LocalGet(1));
    deep_body.push(Instr::I32Add);
    deep_body.push(Instr::End);
    m.codes.push(FuncBody {
        locals: vec![],
        body: deep_body,
    });

    // Func 1: alias_and_shift(a, b) -> exercises VSlot::Local aliasing across local.set/tee
    // for pinned locals (r14/r15) and variable shift when lhs/rhs collide on rcx.
    m.functions.push(0);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            // Push old `a` (Local(0), pinned) twice, overwrite `a` via local.tee & local.set,
            // then compute `(old_a1 + old_a2) + (new_a << (b & 7))`
            Instr::LocalGet(0),
            Instr::LocalGet(0),
            Instr::LocalGet(0),
            Instr::I32Const(10),
            Instr::I32Add,
            Instr::LocalTee(0),
            Instr::I32Const(5),
            Instr::I32Add,
            Instr::LocalSet(0),
            // Stack now has [old_a, old_a]; compute old_a + old_a
            Instr::I32Add,
            // Add (new_a << (b & 7)) with extra live values to stress rcx eviction
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32Const(7),
            Instr::I32And,
            Instr::I32Shl,
            Instr::I32Add,
            // Touch local 2 once (unpinned)
            Instr::LocalTee(2),
            Instr::LocalGet(2),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // Func 2: swap_sub(a, b) -> a - b (used to verify parallel-move cycle breaking)
    m.functions.push(0);
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32Sub,
            Instr::End,
        ],
    });

    // Func 3: call_swap(a, b) -> swap_sub(b + 1, a + 2) + swap_sub(a, b)
    m.functions.push(0);
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(1),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::LocalGet(0),
            Instr::I32Const(2),
            Instr::I32Add,
            Instr::Call(2),
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::Call(2),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // Func 4: thrower_pinned(x) -> pins x in r14, mutates r14/r15, then throws tag 0.
    m.functions.push(1);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(999),
            Instr::I32Add,
            Instr::LocalTee(0),
            Instr::LocalSet(1),
            Instr::LocalGet(1),
            Instr::LocalGet(0),
            Instr::I32Add,
            Instr::LocalSet(1),
            Instr::Throw(0),
            Instr::End,
        ],
    });

    // Func 5: catcher(x) -> has try_table, calls thrower_pinned(x), catches and returns 77.
    m.functions.push(1);
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Block(BlockType::Empty),
            Instr::TryTable {
                block_type: BlockType::Empty,
                catches: vec![CatchClause::Catch {
                    tag_idx: 0,
                    label_idx: 0,
                }],
            },
            Instr::LocalGet(0),
            Instr::Call(4),
            Instr::Drop,
            Instr::End,
            Instr::I32Const(0),
            Instr::Return,
            Instr::End,
            Instr::I32Const(77),
            Instr::End,
        ],
    });

    // Func 6: eh_preserve_pinned(a, b) -> pins a & b in r14/r15, calls catcher(a),
    // then returns `a * 1000 + b * 10 + catch_ret` proving caller's r14/r15 survived EH unwind!
    m.functions.push(0);
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::LocalSet(0),
            Instr::LocalGet(1),
            Instr::I32Const(2),
            Instr::I32Add,
            Instr::LocalSet(1),
            Instr::LocalGet(0),
            Instr::Call(5), // catches throw from pinned callee
            Instr::LocalGet(0),
            Instr::I32Const(1000),
            Instr::I32Mul,
            Instr::I32Add,
            Instr::LocalGet(1),
            Instr::I32Const(10),
            Instr::I32Mul,
            Instr::I32Add,
            Instr::End,
        ],
    });

    // Func 7: f64_fused_nan(a, b) -> tests fused f64.lt + br_if AND f64.le + if with NaN!
    // Returns bitmask: bit 0 = (a < b via br_if), bit 1 = (a <= b via if).
    m.functions.push(3);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            Instr::Block(BlockType::Empty),
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Lt,
            Instr::BrIf(0), // MUST NOT jump on NaN
            Instr::I32Const(0),
            Instr::LocalSet(2),
            Instr::Br(0),
            Instr::End,
            // Check via separate block so bit 0 is 1 iff a < b:
            Instr::Block(BlockType::Empty),
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Lt,
            Instr::If(BlockType::Empty),
            Instr::I32Const(1),
            Instr::LocalSet(2),
            Instr::End,
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::F64Le,
            Instr::If(BlockType::Empty),
            Instr::LocalGet(2),
            Instr::I32Const(2),
            Instr::I32Or,
            Instr::LocalSet(2),
            Instr::End,
            Instr::End,
            Instr::LocalGet(2),
            Instr::End,
        ],
    });

    // Func 8: high_offset_oob(addr) -> i32.load offset=0x8000_0000 MUST NOT sign-extend negatively!
    m.functions.push(1);
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0x8000_0000,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });

    // Func 9: fuel_loop(n) -> tight loop with pinned locals + live operand across fuel refills.
    m.functions.push(1);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32, ValType::I32],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::LocalGet(2),
            Instr::LocalGet(1),
            Instr::I32Add,
            Instr::LocalSet(2),
            Instr::LocalGet(1),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::LocalTee(1),
            Instr::LocalGet(0),
            Instr::I32LtS,
            Instr::BrIf(0),
            Instr::End,
            Instr::LocalGet(2),
            Instr::End,
        ],
    });

    for (i, name) in [
        "deep_spill",
        "alias_and_shift",
        "swap_sub",
        "call_swap",
        "thrower_pinned",
        "catcher",
        "eh_preserve_pinned",
        "f64_fused_nan",
        "high_offset_oob",
        "fuel_loop",
    ]
    .iter()
    .enumerate()
    {
        m.exports.push(Export {
            name: (*name).to_owned(),
            kind: ExportKind::Func,
            index: i as u32,
        });
    }

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    // 1. Deep spill (> 9 live GPRs): sum_{k=1..=12}(10 + k) + 5 = 120 + 78 + 5 = 203
    assert_eq!(
        inst.call("deep_spill", &[Val::I32(10), Val::I32(5)])
            .unwrap(),
        vec![Val::I32(203)]
    );
    // 2. Local aliasing + shift: old_a=3, new_a=18, b=2 -> ((3+3) + (18<<2)) * 2 = (6 + 72) * 2 = 156
    assert_eq!(
        inst.call("alias_and_shift", &[Val::I32(3), Val::I32(2)])
            .unwrap(),
        vec![Val::I32(156)]
    );
    // 3. Call arg permutation: swap_sub(20+1, 10+2) + swap_sub(10, 20) = (21-12) + (10-20) = -1
    assert_eq!(
        inst.call("call_swap", &[Val::I32(10), Val::I32(20)])
            .unwrap(),
        vec![Val::I32(-1)]
    );
    // 4. EH unwind preserves ancestor's pinned r14/r15: a'=4, b'=9 -> 4000 + 90 + 77 = 4167
    assert_eq!(
        inst.call("eh_preserve_pinned", &[Val::I32(3), Val::I32(7)])
            .unwrap(),
        vec![Val::I32(4167)]
    );
    // 5. Fused f64 cmp + branch NaN unordered semantics:
    assert_eq!(
        inst.call("f64_fused_nan", &[Val::F64(f64::NAN), Val::F64(1.0)])
            .unwrap(),
        vec![Val::I32(0)]
    );
    assert_eq!(
        inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(f64::NAN)])
            .unwrap(),
        vec![Val::I32(0)]
    );
    assert_eq!(
        inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(1.0)])
            .unwrap(),
        vec![Val::I32(2)]
    );
    assert_eq!(
        inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(2.0)])
            .unwrap(),
        vec![Val::I32(3)]
    );
    // 6. High memory32 offset (>= 0x8000_0000) MUST trap OOB (never wrap negatively!).
    assert_eq!(
        inst.call("high_offset_oob", &[Val::I32(0)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    // 7. Tight loop across multiple fuel-slice refills preserves r14/r15 cleanly.
    assert_eq!(
        inst.call("fuel_loop", &[Val::I32(5000)]).unwrap(),
        vec![Val::I32(5000 * 4999 / 2)]
    );
}

#[test]
fn t1_overlapping_multi_value_branch_under_register_pressure() {
    // Tests `emit_branch` when `dst_base = 0`, `src_base = 1`, `arity = 10` (overlapping!)
    // while all 9 volatile GPRs are occupied by live `VSlot::Reg` values.
    let mut m = Module::default();
    let ten_i32 = vec![ValType::I32; 10];
    // Type 0: () -> (i32 x 10)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: ten_i32.clone(),
    }));
    // Type 1: (i32) -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.functions.push(1);
    let mut body = vec![
        Instr::Block(BlockType::TypeIdx(0)),
        // Extra dead slot at stack[0] so `src_base = 1`, `dst_base = 0` overlap!
        Instr::I32Const(999),
    ];
    // Push 10 distinct non-constant computed values (`x + 1 .. x + 10`) to saturate all 9 GPRs.
    for k in 1..=10i32 {
        body.push(Instr::LocalGet(0));
        body.push(Instr::I32Const(k));
        body.push(Instr::I32Add);
    }
    body.push(Instr::Br(0));
    body.push(Instr::End);
    // Combine all 10 results with weighted coefficients so any overwrite/permutation fails!
    // Stack has [v1, v2, ..., v10]; fold from top: sum_{k=1..=10} k * (x + k).
    body.push(Instr::I32Const(10));
    body.push(Instr::I32Mul);
    for k in (1..=9i32).rev() {
        body.push(Instr::LocalSet(1)); // acc
        body.push(Instr::I32Const(k));
        body.push(Instr::I32Mul);
        body.push(Instr::LocalGet(1));
        body.push(Instr::I32Add);
    }
    body.push(Instr::End);
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body,
    });
    m.exports.push(Export {
        name: "mv_br".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });

    let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
    let x = 100i32;
    let expected: i32 = (1..=10).map(|k| k * (x + k)).sum();
    assert_eq!(
        inst.call("mv_br", &[Val::I32(x)]).unwrap(),
        vec![Val::I32(expected)]
    );
}

#[test]
fn compact_array_new_fixed_loop_and_asm_fixup_preservation() {
    // 1. Asm::try_finish must preserve pending fixups on error so binding
    //    the missing label and finalizing via try_into_bytes succeeds.
    let mut a = Asm::with_capacity(32);
    let target = a.label();
    a.jmp(target);
    assert_eq!(a.try_finish(), Err(AsmError::UnboundLabel));
    assert_eq!(a.fixup_count(), 1);
    a.bind(target);
    a.ret();
    let bytes = a.try_into_bytes().expect("bound fixup finalizes");
    assert_eq!(bytes.last(), Some(&0xc3));

    // 2. Large `array.new_fixed` (n = 64) uses a compact loop and produces
    //    exact ordered element values for both scalar i32 and v128 arrays.
    let mut scalar_items = String::new();
    for i in 0..64i32 {
        scalar_items.push_str(&format!("(i32.const {}) ", i * 3 + 7));
    }
    let wat = format!(
        r#"(module
            (type $a32 (array i32))
            (type $av128 (array v128))
            (func (export "get_i32") (param $i i32) (result i32)
                (array.get $a32
                    (array.new_fixed $a32 64 {scalar_items})
                    (local.get $i)))
            (func (export "get_v128_lane") (param $i i32) (result i32)
                (i32x4.extract_lane 0
                    (array.get $av128
                        (array.new_fixed $av128 8
                            (v128.const i32x4 10 0 0 0)
                            (v128.const i32x4 20 0 0 0)
                            (v128.const i32x4 30 0 0 0)
                            (v128.const i32x4 40 0 0 0)
                            (v128.const i32x4 50 0 0 0)
                            (v128.const i32x4 60 0 0 0)
                            (v128.const i32x4 70 0 0 0)
                            (v128.const i32x4 80 0 0 0))
                        (local.get $i))))
        )"#
    );
    let buf = wast::parser::ParseBuffer::new(&wat).expect("parse buf");
    let mut ast = wast::parser::parse::<wast::Wat>(&buf).expect("parse wat");
    let wasm = ast.encode().expect("encode wat");
    let compiled = CompiledModule::from_bytes(&wasm).expect("compile array_new_fixed");
    let mut inst =
        Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
    for i in [0i32, 1, 31, 63] {
        assert_eq!(
            inst.call("get_i32", &[Val::I32(i)]).unwrap(),
            vec![Val::I32(i * 3 + 7)]
        );
    }
    for i in 0..8i32 {
        assert_eq!(
            inst.call("get_v128_lane", &[Val::I32(i)]).unwrap(),
            vec![Val::I32((i + 1) * 10)]
        );
    }
}
