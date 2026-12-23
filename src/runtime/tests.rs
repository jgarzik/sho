use super::abi::MAX_STORE_EXN_SLOTS;
use super::*;
use crate::binary::{
    BlockType, ElemSegment, Export, FuncBody, Import, Limits, MemArg, Module, RefType, TableType,
};
use crate::binary::{
    ElemItems, ElemMode, ExportKind, FuncType, GlobalType, HeapType, ImportDesc, Instr,
    MAX_MEM32_PAGES, MemType, SimdInstr, ValType,
};
use crate::compile::CompiledModule;
use crate::gc::I31;
use crate::memory::{LinearMemory, MemoryError};
use crate::trap::Trap;
use crate::types::{CanonHeapType, CanonicalTypeId};
use crate::validate::validate_module_with_config;
use std::ptr;
use std::sync::Arc;

fn compile(m: Module) -> Arc<CompiledModule> {
    CompiledModule::compile(
        validate_module_with_config(m, crate::binary::DecodeConfig::default()).unwrap(),
    )
    .unwrap()
}

fn wat_bytes(src: &str) -> Vec<u8> {
    let buf = wast::parser::ParseBuffer::new(src).expect("parse buffer");
    let mut ast = wast::parser::parse::<wast::Wat>(&buf).expect("parse wat");
    ast.encode().expect("encode wat")
}

#[test]
fn host_call_and_callback_enforce_full_value_and_panic_contract() {
    // Module with:
    // - import 0: host.bad_ret() -> (i32)
    // - import 1: host.bad_ref() -> (funcref)
    // - import 2: host.bad_ext() -> (externref)
    // - import 3: host.panics() -> (i32)
    // - func 4 (export "f0"): (i32, i32) -> i32 (returns a + b)
    // - func 5 (export "f1"): (i32) -> i32 (returns x)
    // - func 6 (export "use_fref"): (funcref) -> () (table.set 0, 0, local 0; call_indirect)
    // - func 7 (export "use_eref"): (externref) -> externref
    // - func 8..11: call imports 0..3
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 0
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::FUNCREF],
    })); // 1
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::EXTERNREF],
    })); // 2
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    })); // 3
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 4
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::FUNCREF],
        results: vec![],
    })); // 5
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::EXTERNREF],
        results: vec![ValType::EXTERNREF],
    })); // 6

    for (name, ty) in [
        ("bad_ret", 0),
        ("bad_ref", 1),
        ("bad_ext", 2),
        ("panics", 0),
    ] {
        m.imports.push(Import {
            module: "host".to_owned(),
            name: name.to_owned(),
            desc: ImportDesc::Func(ty),
        });
    }
    m.tables.push(
        TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: 1,
                max: None,
            },
        }
        .into(),
    );
    m.functions.extend([3, 4, 5, 6, 0, 1, 2, 0]);
    m.exports.extend([
        Export {
            name: "f0".to_owned(),
            kind: ExportKind::Func,
            index: 4,
        },
        Export {
            name: "f1".to_owned(),
            kind: ExportKind::Func,
            index: 5,
        },
        Export {
            name: "use_fref".to_owned(),
            kind: ExportKind::Func,
            index: 6,
        },
        Export {
            name: "use_eref".to_owned(),
            kind: ExportKind::Func,
            index: 7,
        },
        Export {
            name: "call_bad_ret".to_owned(),
            kind: ExportKind::Func,
            index: 8,
        },
        Export {
            name: "call_bad_ref".to_owned(),
            kind: ExportKind::Func,
            index: 9,
        },
        Export {
            name: "call_bad_ext".to_owned(),
            kind: ExportKind::Func,
            index: 10,
        },
        Export {
            name: "call_panics".to_owned(),
            kind: ExportKind::Func,
            index: 11,
        },
    ]);
    m.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Add,
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::LocalGet(0),
                Instr::TableSet(0),
                Instr::I32Const(0),
                Instr::CallIndirect {
                    type_idx: 0,
                    table_idx: 0,
                },
                Instr::Drop,
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::Call(0), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::Call(1), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::Call(2), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::Call(3), Instr::End],
        },
    ]);

    let compiled = compile(m);
    let mut imports = Imports::new();
    imports.add_func(
        "host",
        "bad_ret",
        vec![],
        vec![ValType::I32],
        |_, _, rets| {
            rets[0] = Val::I64(123);
            Ok(())
        },
    );
    imports.add_func(
        "host",
        "bad_ref",
        vec![],
        vec![ValType::FUNCREF],
        |_, _, rets| {
            rets[0] = Val::FuncRef(Some(9999));
            Ok(())
        },
    );
    imports.add_func(
        "host",
        "bad_ext",
        vec![],
        vec![ValType::EXTERNREF],
        |_, _, rets| {
            rets[0] = Val::ExternRef(Some(u64::MAX));
            Ok(())
        },
    );
    imports.add_func("host", "panics", vec![], vec![ValType::I32], |_, _, _| {
        panic!("boom from callback")
    });

    let mut inst =
        Instance::instantiate(compiled, &imports, InstanceConfig::default()).expect("instantiate");

    // Consecutive indexed calls with different arg counts, call_into, & invalid index.
    assert_eq!(
        inst.call_func_idx(4, &[Val::I32(10), Val::I32(32)]),
        Ok(vec![Val::I32(42)])
    );
    let mut out = [Val::I32(0)];
    inst.call_into("f0", &[Val::I32(20), Val::I32(22)], &mut out)
        .expect("call_into");
    assert_eq!(out, [Val::I32(42)]);
    assert_eq!(
        inst.call_into("f0", &[Val::I32(1), Val::I32(2)], &mut []),
        Err(LinkError::ResultMismatch {
            expected: 1,
            found: 0
        })
    );
    assert_eq!(
        inst.call_func_idx(4, &[Val::I32(10)]),
        Err(LinkError::ArgumentMismatch {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        inst.call_func_idx(5, &[Val::I32(7), Val::I32(8)]),
        Err(LinkError::ArgumentMismatch {
            expected: 1,
            found: 2
        })
    );
    assert_eq!(
        inst.call_func_idx(999, &[]),
        Err(LinkError::InvalidFuncIndex(999))
    );

    // Invalid FuncRef and reserved ExternRef(Some(u64::MAX)) rejected at call boundary.
    assert!(matches!(
        inst.call("use_fref", &[Val::FuncRef(Some(9999))]),
        Err(LinkError::InvalidFuncRef { func_idx: 9999, .. })
    ));
    assert_eq!(
        inst.call("use_eref", &[Val::ExternRef(Some(u64::MAX))]),
        Err(LinkError::InvalidExternRef { index: 0 })
    );
    // Maximum non-reserved ExternRef round-trips intact.
    assert_eq!(
        inst.call("use_eref", &[Val::ExternRef(Some(u64::MAX - 1))]),
        Ok(vec![Val::ExternRef(Some(u64::MAX - 1))])
    );

    // Bad callback return types, invalid refs, and panics convert to Trap::HostError.
    assert!(matches!(
        inst.call("call_bad_ret", &[]),
        Err(LinkError::Trap(Trap::HostError(_)))
    ));
    assert!(matches!(
        inst.call("call_bad_ref", &[]),
        Err(LinkError::Trap(Trap::HostError(_)))
    ));
    assert!(matches!(
        inst.call("call_bad_ext", &[]),
        Err(LinkError::Trap(Trap::HostError(_)))
    ));
    match inst.call("call_panics", &[]) {
        Err(LinkError::Trap(Trap::HostError(msg))) => {
            assert!(msg.contains("boom from callback"), "got: {msg}");
        }
        other => panic!("expected HostError trap on callback panic, got {other:?}"),
    }
}

#[test]
fn aggregate_memory_and_table_limits_and_overlap_table_copy() {
    use crate::binary::MemType;

    // 1. Aggregate memory page cap across multiple memories.
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 2,
            max: Some(10),
        },
    });
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 2,
            max: Some(10),
        },
    });
    m.functions.push(0);
    m.exports.push(Export {
        name: "grow0".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::LocalGet(0), Instr::MemoryGrow(0), Instr::End],
    });
    let compiled = compile(m);

    // Total initial = 4 pages > cap 3 -> rejected at instantiation.
    let tight = InstanceConfig {
        max_memory_pages: 3,
        ..InstanceConfig::default()
    };
    assert!(matches!(
        Instance::instantiate(Arc::clone(&compiled), &Imports::new(), tight),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));

    // Cap 1 memory -> rejected at instantiation.
    let one_mem = InstanceConfig {
        max_memories: 1,
        ..InstanceConfig::default()
    };
    assert!(matches!(
        Instance::instantiate(Arc::clone(&compiled), &Imports::new(), one_mem),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));

    // Cap 5 pages -> instantiates (4 pages), grow(1) succeeds (-> 5), grow(1) returns -1.
    let cap5 = InstanceConfig {
        max_memory_pages: 5,
        ..InstanceConfig::default()
    };
    let mut inst = Instance::instantiate(compiled, &Imports::new(), cap5).unwrap();
    assert_eq!(inst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(2)]));
    assert_eq!(inst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(-1)]));

    // 2. Huge table min = u32::MAX returns LimitExceeded without aborting.
    let mut huge_tab = Module::default();
    huge_tab.tables.push(
        TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: u64::from(u32::MAX),
                max: None,
            },
        }
        .into(),
    );
    let huge_compiled = compile(huge_tab);
    assert!(matches!(
        Instance::instantiate(huge_compiled, &Imports::new(), InstanceConfig::default()),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));

    // 3. Aggregate table limit, table.grow(0) above 65536, and overlapping table.copy.
    let mut tm = Module::default();
    tm.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 0: grow0(delta) -> old
    tm.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32, ValType::I32],
        results: vec![],
    })); // 1: copy0(dst, src, len)
    tm.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::EXTERNREF],
        results: vec![],
    })); // 2: set0(idx, val)
    tm.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::EXTERNREF],
    })); // 3: get0(idx) -> val
    tm.tables.push(
        TableType {
            elem_type: RefType::EXTERNREF,
            limits: Limits {
                is_64: false,
                min: 4,
                max: None,
            },
        }
        .into(),
    );
    tm.tables.push(
        TableType {
            elem_type: RefType::EXTERNREF,
            limits: Limits {
                is_64: false,
                min: 4,
                max: None,
            },
        }
        .into(),
    );
    tm.functions.extend([0, 1, 2, 3]);
    tm.exports.extend([
        Export {
            name: "grow0".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "copy0".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        },
        Export {
            name: "set0".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "get0".to_owned(),
            kind: ExportKind::Func,
            index: 3,
        },
    ]);
    tm.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::RefNull(crate::binary::HeapType::Extern),
                Instr::LocalGet(0),
                Instr::TableGrow(0),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::LocalGet(2),
                Instr::TableCopy { dst: 0, src: 0 },
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::TableSet(0),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::TableGet(0), Instr::End],
        },
    ]);
    let tm_compiled = compile(tm);
    // Aggregate initial = 8 > cap 7 -> rejected.
    assert!(matches!(
        Instance::instantiate(
            Arc::clone(&tm_compiled),
            &Imports::new(),
            InstanceConfig {
                max_table_elements: 7,
                ..InstanceConfig::default()
            }
        ),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));
    let mut tinst = Instance::instantiate(
        tm_compiled,
        &Imports::new(),
        InstanceConfig {
            max_table_elements: 10,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(tinst.call("grow0", &[Val::I32(0)]), Ok(vec![Val::I32(4)]));
    assert_eq!(tinst.call("grow0", &[Val::I32(2)]), Ok(vec![Val::I32(4)]));
    // Total now 10 == max_table_elements; growing by 1 fails, growing by 0 succeeds.
    assert_eq!(tinst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(-1)]));
    assert_eq!(tinst.call("grow0", &[Val::I32(0)]), Ok(vec![Val::I32(6)]));

    // Verify overlapping table.copy in both directions.
    for i in 0..4u64 {
        tinst
            .call("set0", &[Val::I32(i as i32), Val::ExternRef(Some(100 + i))])
            .unwrap();
    }
    // Forward overlap: dst=1, src=0, len=3 -> [100, 100, 101, 102]
    tinst
        .call("copy0", &[Val::I32(1), Val::I32(0), Val::I32(3)])
        .unwrap();
    assert_eq!(
        tinst.call("get0", &[Val::I32(3)]),
        Ok(vec![Val::ExternRef(Some(102))])
    );
    // Backward overlap: dst=0, src=1, len=3 -> [100, 101, 102, 102]
    tinst
        .call("copy0", &[Val::I32(0), Val::I32(1), Val::I32(3)])
        .unwrap();
    assert_eq!(
        tinst.call("get0", &[Val::I32(2)]),
        Ok(vec![Val::ExternRef(Some(102))])
    );
}

#[test]
fn direct_call_recursion_host_headroom_huge_frame_and_moved_thread() {
    // 1. Plain infinite recursion with NO memory traps CallStackExhausted (not MemoryOutOfBounds).
    let mut rec = Module::default();
    rec.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    rec.functions.push(0);
    rec.exports.push(Export {
        name: "rec".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    rec.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Call(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::End,
        ],
    });
    let rec_compiled = compile(rec);
    let mut inst = Instance::instantiate(
        Arc::clone(&rec_compiled),
        &Imports::new(),
        InstanceConfig {
            stack_bytes: 64 * 1024,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        inst.call("rec", &[]),
        Err(LinkError::Trap(Trap::CallStackExhausted))
    );

    // 2. Moving a Send Instance to a brand-new OS thread initializes alt stack and traps cleanly.
    let moved_res = std::thread::spawn(move || inst.call("rec", &[]))
        .join()
        .expect("thread did not panic or die");
    assert_eq!(moved_res, Err(LinkError::Trap(Trap::CallStackExhausted)));

    // 3. Recursion calling a host import with a 16 KiB Rust stack buffer across varied frame sizes.
    for num_locals in [0usize, 1, 7, 31, 127, 511] {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        m.imports.push(Import {
            module: "host".to_owned(),
            name: "big_frame".to_owned(),
            desc: ImportDesc::Func(0),
        });
        m.functions.push(0);
        m.exports.push(Export {
            name: "go".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.codes.push(FuncBody {
            locals: vec![ValType::I64; num_locals],
            body: vec![Instr::Call(0), Instr::Call(1), Instr::End],
        });
        let mut imports = Imports::new();
        imports.add_func("host", "big_frame", vec![], vec![], |_, _, _| {
            let buf = std::hint::black_box([0x5au8; 16 * 1024]);
            let _ = std::hint::black_box(buf[16 * 1024 - 1]);
            Ok(())
        });
        let mut inst = Instance::instantiate(
            compile(m),
            &imports,
            InstanceConfig {
                stack_bytes: 64 * 1024,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            inst.call("go", &[]),
            Err(LinkError::Trap(Trap::CallStackExhausted)),
            "failed for num_locals={num_locals}"
        );
    }

    // 4. Single giant frame (50,000 locals = 400 KiB > 64 KiB stack) traps without skipping guard.
    let mut huge = Module::default();
    huge.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    huge.functions.push(0);
    huge.exports.push(Export {
        name: "huge".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    huge.codes.push(FuncBody {
        locals: vec![ValType::I64; 50_000],
        body: vec![Instr::End],
    });
    let mut hinst = Instance::instantiate(
        compile(huge),
        &Imports::new(),
        InstanceConfig {
            stack_bytes: 64 * 1024,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        hinst.call("huge", &[]),
        Err(LinkError::Trap(Trap::CallStackExhausted))
    );
}

#[test]
fn fuel_boundary_slice_invariance_trap_reconciliation_and_bulk_metering() {
    use crate::binary::{BlockType, GlobalDef, GlobalType, MemArg, MemType};

    // 1. Exact 1-check boundary: budget=0 traps, budget=1 succeeds with 0 remaining, next call traps.
    let mut simple = Module::default();
    simple.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    simple.functions.push(0);
    simple.exports.push(Export {
        name: "f".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    simple.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(42), Instr::End],
    });
    let simple_c = compile(simple);

    let mut i0 = Instance::instantiate(
        Arc::clone(&simple_c),
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 0,
            fuel_slice: 10,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(i0.call("f", &[]), Err(LinkError::Trap(Trap::OutOfFuel)));
    assert_eq!(i0.fuel_remaining(), 0);

    let mut i1 = Instance::instantiate(
        simple_c,
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 1,
            fuel_slice: 10,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(i1.call("f", &[]), Ok(vec![Val::I32(42)]));
    assert_eq!(i1.fuel_remaining(), 0);
    assert_eq!(i1.call("f", &[]), Err(LinkError::Trap(Trap::OutOfFuel)));

    // 2. Slice-size invariance: infinite loop incrementing global 0 stops at identical count
    //    under fuel_budget = 25 regardless of fuel_slice.
    let mut loop_mod = Module::default();
    loop_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    loop_mod.globals.push(GlobalDef {
        ty: GlobalType {
            val_type: ValType::I32,
            mutable: true,
        },
        init: vec![Instr::I32Const(0), Instr::End],
    });
    loop_mod.functions.push(0);
    loop_mod.exports.extend([
        Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "count".to_owned(),
            kind: ExportKind::Global,
            index: 0,
        },
    ]);
    loop_mod.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::Loop(BlockType::Empty),
            Instr::GlobalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::GlobalSet(0),
            Instr::Br(0),
            Instr::End,
            Instr::End,
        ],
    });
    let loop_c = compile(loop_mod);
    for slice in [1u64, 2, 3, 5, 7, 25, 1000] {
        let mut inst = Instance::instantiate(
            Arc::clone(&loop_c),
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 25,
                fuel_slice: slice,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            inst.call("spin", &[]),
            Err(LinkError::Trap(Trap::OutOfFuel))
        );
        assert_eq!(inst.fuel_remaining(), 0);
        // 1 entry check + 24 loop-head checks = 24 iterations!
        assert_eq!(
            inst.get_global("count").unwrap(),
            Val::I32(24),
            "slice={slice} diverged"
        );
    }

    // 3. Fuel reconciliation across software trap (unreachable) and hardware trap (SIGSEGV OOB).
    let mut trap_mod = Module::default();
    trap_mod.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![],
    }));
    trap_mod.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    trap_mod.functions.extend([0, 0]);
    trap_mod.exports.extend([
        Export {
            name: "sw_trap".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "hw_trap".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        },
    ]);
    // Runs `n` loop iterations then hits unreachable (or OOB load).
    let make_loop_then = |tail: Vec<Instr>| -> FuncBody {
        let mut body = vec![
            Instr::Loop(BlockType::Empty),
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalTee(0),
            Instr::BrIf(0),
            Instr::End,
        ];
        body.extend(tail);
        body.push(Instr::End);
        FuncBody {
            locals: vec![],
            body,
        }
    };
    trap_mod
        .codes
        .push(make_loop_then(vec![Instr::Unreachable]));
    trap_mod.codes.push(make_loop_then(vec![
        Instr::I32Const(0x20000), // OOB for 1-page memory -> SIGSEGV
        Instr::I32Load(MemArg {
            align: 2,
            offset: 0,
            mem_idx: 0,
        }),
        Instr::Drop,
    ]));
    let trap_c = compile(trap_mod);
    let mut tinst = Instance::instantiate(
        trap_c,
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 100,
            fuel_slice: 100,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    // 1 entry + 10 loop heads = 11 fuel consumed on software trap -> 89 remaining.
    assert_eq!(
        tinst.call("sw_trap", &[Val::I32(10)]),
        Err(LinkError::Trap(Trap::Unreachable))
    );
    assert_eq!(tinst.fuel_remaining(), 89);
    // 1 entry + 10 loop heads = 11 fuel consumed on hardware SIGSEGV trap -> 78 remaining.
    assert_eq!(
        tinst.call("hw_trap", &[Val::I32(10)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    assert_eq!(tinst.fuel_remaining(), 78);

    // 4. Bulk memory metering & chunked overlapping copy correctness under tiny slice.
    let mut bulk = Module::default();
    bulk.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32, ValType::I32],
        results: vec![],
    }));
    bulk.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(1),
        },
    });
    bulk.functions.extend([0, 0]);
    bulk.exports.extend([
        Export {
            name: "fill".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "copy".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        },
    ]);
    bulk.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::LocalGet(2),
                Instr::MemoryFill(0),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::LocalGet(2),
                Instr::MemoryCopy { dst: 0, src: 0 },
                Instr::End,
            ],
        },
    ]);
    let bulk_c = compile(bulk);
    // Filling 1024 bytes costs 1 (entry) + 16 (1024/64) = 17 fuel.
    let mut binst = Instance::instantiate(
        Arc::clone(&bulk_c),
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 20,
            fuel_slice: 2,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    binst
        .call("fill", &[Val::I32(0), Val::I32(0xab), Val::I32(1024)])
        .unwrap();
    assert_eq!(binst.fuel_remaining(), 3);
    // Another 1024-byte fill exceeds remaining 3 fuel -> traps OutOfFuel.
    assert_eq!(
        binst.call("fill", &[Val::I32(0), Val::I32(0xcd), Val::I32(1024)]),
        Err(LinkError::Trap(Trap::OutOfFuel))
    );

    // Chunked overlapping memory.copy across multiple slices (fuel_slice = 1 => 64-byte chunks).
    let mut oinst = Instance::instantiate(
        Arc::clone(&bulk_c),
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 1000,
            fuel_slice: 1,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    {
        let mem = oinst.memory_mut(0).unwrap();
        for (i, b) in mem[..512].iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
    }
    let expected_src: Vec<u8> = oinst.memory(0).unwrap()[0..300].to_vec();
    // Forward overlap: dst=50, src=0, len=300
    oinst
        .call("copy", &[Val::I32(50), Val::I32(0), Val::I32(300)])
        .unwrap();
    assert_eq!(&oinst.memory(0).unwrap()[50..350], expected_src.as_slice());
    // Backward overlap: dst=10, src=50, len=300
    oinst
        .call("copy", &[Val::I32(10), Val::I32(50), Val::I32(300)])
        .unwrap();
    assert_eq!(&oinst.memory(0).unwrap()[10..310], expected_src.as_slice());

    // Single-slice fast path (fuel_slice covers full copy/fill): verify exact
    // fuel metering, overlapping copy, fill, zero-length, and OOB trapping.
    let mut finst = Instance::instantiate(
        bulk_c,
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 1000,
            fuel_slice: 1000,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    finst
        .call("fill", &[Val::I32(0), Val::I32(0x5a), Val::I32(256)])
        .unwrap();
    assert_eq!(finst.fuel_remaining(), 1000 - (1 + 4));
    assert!(finst.memory(0).unwrap()[..256].iter().all(|&b| b == 0x5a));
    finst.memory_mut(0).unwrap()[..300].copy_from_slice(&expected_src);
    finst
        .call("copy", &[Val::I32(40), Val::I32(0), Val::I32(300)])
        .unwrap();
    assert_eq!(&finst.memory(0).unwrap()[40..340], expected_src.as_slice());
    assert_eq!(
        finst.fuel_remaining(),
        1000 - (1 + 4) - (1 + 300usize.div_ceil(64) as u64)
    );
    finst
        .call("copy", &[Val::I32(0), Val::I32(40), Val::I32(300)])
        .unwrap();
    assert_eq!(&finst.memory(0).unwrap()[0..300], expected_src.as_slice());
    assert_eq!(
        finst.call("copy", &[Val::I32(65_500), Val::I32(0), Val::I32(100)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    assert_eq!(
        finst.call("fill", &[Val::I32(65_500), Val::I32(1), Val::I32(100)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
}

#[test]
fn table_initializer_expression_fills_and_calls_indirect() {
    // Module: func 0 returns 77; table 0 has 5 slots initialized with `(ref.func 0)`;
    // export `call_slot(idx)` runs `call_indirect (type 0) idx`.
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 0: () -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 1: (i32) -> i32
    m.functions.extend([0, 1]);
    m.tables.push(crate::binary::TableDef {
        ty: TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: 5,
                max: Some(8),
            },
        },
        init: Some(vec![Instr::RefFunc(0), Instr::End]),
    });
    m.exports.push(Export {
        name: "call_slot".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(77), Instr::End],
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::CallIndirect {
                type_idx: 0,
                table_idx: 0,
            },
            Instr::End,
        ],
    });

    let compiled = compile(m);
    let mut inst =
        Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
    for slot in 0..5 {
        assert_eq!(
            inst.call("call_slot", &[Val::I32(slot)]),
            Ok(vec![Val::I32(77)])
        );
    }
    assert_eq!(
        inst.call("call_slot", &[Val::I32(5)]),
        Err(LinkError::Trap(Trap::UndefinedElement))
    );

    // Local (non-imported) global in a table init expression must fail validation.
    let mut bad = Module::default();
    bad.globals.push(crate::binary::GlobalDef {
        ty: crate::binary::GlobalType {
            val_type: ValType::FUNCREF,
            mutable: false,
        },
        init: vec![Instr::RefNull(crate::binary::HeapType::Func), Instr::End],
    });
    bad.tables.push(crate::binary::TableDef {
        ty: TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits {
                is_64: false,
                min: 1,
                max: None,
            },
        },
        init: Some(vec![Instr::GlobalGet(0), Instr::End]),
    });
    assert!(
        crate::validate::validate_module_with_config(bad, crate::binary::DecodeConfig::default())
            .is_err()
    );
}

#[test]
fn store_cross_module_linking_shared_state_o1_tail_calls_and_callee_sigsegv() {
    let mut store = Store::new(InstanceConfig {
        stack_bytes: 64 * 1024,
        ..InstanceConfig::default()
    });

    // Host function registered in store and stored into a shared table later.
    let host_inc = store
        .new_func(vec![ValType::I32], vec![ValType::I32], |_, args, rets| {
            rets[0] = Val::I32(args[0].as_i32().unwrap() + 100);
            Ok(())
        })
        .unwrap();

    // Module A: defines memory (1..4), mutable global (10), table (4 funcref),
    // func `even(n)` tail-calling imported `B.odd`, plus `oob_read()` that faults in A.
    // First build Module B: imports mem, glob, tab, host_inc; exports `grow_and_write`,
    // `odd(n)` tail-calling `A` via `return_call_indirect` slot 0, and `oob_in_b`.
    let shared_mem = store
        .new_memory(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(4),
            },
        })
        .unwrap();
    let shared_glob = store
        .new_global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
            },
            Val::I32(10),
        )
        .unwrap();
    let shared_tab = store
        .new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: Some(8),
                },
            },
            Val::FuncRef(None),
        )
        .unwrap();

    // Module B:
    // imports:
    //   mem 0 = shared_mem, mem 1 = shared_mem (aliased!)
    //   tab 0 = shared_tab, tab 1 = shared_tab (aliased!)
    //   glob 0 = shared_glob
    //   func 0 = host_inc
    // funcs:
    //   func 1 (`odd(n) -> i32`): if n == 0 return 0; else return_call_indirect tab0[0] (n - 1)
    //   func 2 (`grow_and_alias_copy() -> i32`): grow mem0 by 1, write bytes, aliased memory.copy mem0<-mem1,
    //           inc glob0, install host_inc at tab0[1], aliased table.copy tab0[2]<-tab1[1],
    //           return call_indirect tab0[2](7) -> 107
    //   func 3 (`oob_in_b() -> i32`): i32.load mem0 at 200_000 (SIGSEGV trap!)
    let mut mb = Module::default();
    mb.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 0: (i32) -> i32
    mb.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 1: () -> i32
    mb.imports.extend([
        Import {
            module: "env".into(),
            name: "mem0".into(),
            desc: ImportDesc::Memory(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(4),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "mem1".into(),
            desc: ImportDesc::Memory(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(4),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "tab0".into(),
            desc: ImportDesc::Table(TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: Some(8),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "tab1".into(),
            desc: ImportDesc::Table(TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: Some(8),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "g".into(),
            desc: ImportDesc::Global(GlobalType {
                val_type: ValType::I32,
                mutable: true,
            }),
        },
        Import {
            module: "env".into(),
            name: "host_inc".into(),
            desc: ImportDesc::Func(0),
        },
    ]);
    mb.functions.extend([0, 1, 1]);
    mb.elements.push(ElemSegment {
        elem_type: RefType::FUNCREF,
        mode: ElemMode::Declarative,
        items: ElemItems::FuncIndices(vec![0]),
    });
    mb.exports.extend([
        Export {
            name: "odd".into(),
            kind: ExportKind::Func,
            index: 1,
        },
        Export {
            name: "grow_and_alias_copy".into(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "oob_in_b".into(),
            kind: ExportKind::Func,
            index: 3,
        },
    ]);
    // func 1: odd(n)
    mb.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Eqz,
            Instr::If(BlockType::Empty),
            Instr::I32Const(0),
            Instr::Return,
            Instr::End,
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::I32Const(0), // tab0[0] = A.even
            Instr::ReturnCallIndirect {
                type_idx: 0,
                table_idx: 0,
            },
            Instr::End,
        ],
    });
    // func 2: grow_and_alias_copy() -> i32
    mb.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            // grow mem0 by 1 (now 2 pages)
            Instr::I32Const(1),
            Instr::MemoryGrow(0),
            Instr::Drop,
            // store 0x11223344 at offset 0 in mem0
            Instr::I32Const(0),
            Instr::I32Const(0x1122_3344),
            Instr::I32Store(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            // aliased overlapping memory.copy from mem1[0..4] -> mem0[2..6]
            Instr::I32Const(2),
            Instr::I32Const(0),
            Instr::I32Const(4),
            Instr::MemoryCopy { dst: 0, src: 1 },
            // increment shared global by 5
            Instr::GlobalGet(0),
            Instr::I32Const(5),
            Instr::I32Add,
            Instr::GlobalSet(0),
            // tab0[1] = host_inc; aliased table.copy tab0[2..3] <- tab1[1..2]
            Instr::I32Const(1),
            Instr::RefFunc(0),
            Instr::TableSet(0),
            Instr::I32Const(2),
            Instr::I32Const(1),
            Instr::I32Const(1),
            Instr::TableCopy { dst: 0, src: 1 },
            // call_indirect host_inc via tab0[2](7) -> 107
            Instr::I32Const(7),
            Instr::I32Const(2),
            Instr::CallIndirect {
                type_idx: 0,
                table_idx: 0,
            },
            Instr::End,
        ],
    });
    // func 3: oob_in_b() -> i32
    mb.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(200_000),
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::End,
        ],
    });

    let mut imp_b = Imports::new();
    imp_b.add_memory("env", "mem0", shared_mem);
    imp_b.add_memory("env", "mem1", shared_mem);
    imp_b.add_table("env", "tab0", shared_tab);
    imp_b.add_table("env", "tab1", shared_tab);
    imp_b.add_global("env", "g", shared_glob);
    imp_b.add_func_handle("env", "host_inc", host_inc);

    let inst_b = store.instantiate(compile(mb), &imp_b).unwrap();

    // Module A:
    // imports:
    //   mem 0 = shared_mem, tab 0 = shared_tab, glob 0 = shared_glob
    //   func 0 = B.odd, func 1 = B.oob_in_b
    // active elem: tab0[0] = A.even (func 2)
    // funcs:
    //   func 2 (`even(n) -> i32`): if n == 0 return 1; else return_call B.odd(n - 1)
    //   func 3 (`mem_size_and_glob() -> (i32, i32)`): (memory.size 0, global.get 0)
    //   func 4 (`call_b_oob() -> i32`): call B.oob_in_b()
    let mut ma = Module::default();
    ma.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    })); // 0: (i32) -> i32
    ma.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    })); // 1: () -> i32
    ma.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32, ValType::I32],
    })); // 2: () -> (i32, i32)
    ma.imports.extend([
        Import {
            module: "env".into(),
            name: "mem".into(),
            desc: ImportDesc::Memory(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(4),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "tab".into(),
            desc: ImportDesc::Table(TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: Some(8),
                },
            }),
        },
        Import {
            module: "env".into(),
            name: "g".into(),
            desc: ImportDesc::Global(GlobalType {
                val_type: ValType::I32,
                mutable: true,
            }),
        },
        Import {
            module: "B".into(),
            name: "odd".into(),
            desc: ImportDesc::Func(0),
        },
        Import {
            module: "B".into(),
            name: "oob_in_b".into(),
            desc: ImportDesc::Func(1),
        },
    ]);
    ma.functions.extend([0, 2, 1]);
    ma.elements.push(ElemSegment {
        elem_type: RefType::FUNCREF,
        mode: ElemMode::Active {
            table_idx: 0,
            offset: vec![Instr::I32Const(0), Instr::End],
        },
        items: ElemItems::FuncIndices(vec![2]),
    });
    ma.exports.extend([
        Export {
            name: "even".into(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "mem_size_and_glob".into(),
            kind: ExportKind::Func,
            index: 3,
        },
        Export {
            name: "call_b_oob".into(),
            kind: ExportKind::Func,
            index: 4,
        },
    ]);
    ma.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Eqz,
            Instr::If(BlockType::Empty),
            Instr::I32Const(1),
            Instr::Return,
            Instr::End,
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::ReturnCall(0), // cross-instance tail call to B.odd!
            Instr::End,
        ],
    });
    ma.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::MemorySize(0), Instr::GlobalGet(0), Instr::End],
    });
    ma.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::Call(1), Instr::End],
    });

    let mut imp_a = Imports::new();
    imp_a.add_memory("env", "mem", shared_mem);
    imp_a.add_table("env", "tab", shared_tab);
    imp_a.add_global("env", "g", shared_glob);
    imp_a.add_instance("B", &store, inst_b);

    let inst_a = store.instantiate(compile(ma), &imp_a).unwrap();

    // 1. Live cross-instance memory grow, aliased memory.copy, global.set, aliased table.copy,
    //    and indirect call to a Host function stored in the shared table.
    assert_eq!(
        store.call(inst_b, "grow_and_alias_copy", &[]),
        Ok(vec![Val::I32(107)])
    );
    assert_eq!(
        store.call(inst_a, "mem_size_and_glob", &[]),
        Ok(vec![Val::I32(2), Val::I32(15)])
    );
    let mem_bytes = store.memory(shared_mem).unwrap();
    assert_eq!(&mem_bytes[0..6], &[0x44, 0x33, 0x44, 0x33, 0x22, 0x11]);

    // 2. Deep O(1)-stack mutual cross-instance tail calls (50,000 hops on 64 KiB stack!).
    assert_eq!(
        store.call(inst_a, "even", &[Val::I32(50_000)]),
        Ok(vec![Val::I32(1)])
    );
    assert_eq!(
        store.call(inst_a, "even", &[Val::I32(50_001)]),
        Ok(vec![Val::I32(0)])
    );

    // 3. Hardware SIGSEGV OOB trap in callee instance B recovers cleanly to caller A / Rust.
    assert_eq!(
        store.call(inst_a, "call_b_oob", &[]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    // Store remains completely healthy after callee SIGSEGV recovery.
    assert_eq!(
        store.call(inst_a, "mem_size_and_glob", &[]),
        Ok(vec![Val::I32(2), Val::I32(15)])
    );
}

#[test]
fn memory64_and_table64_security_and_mixed_copy() {
    // Verify Memory64 allocates a bounded reservation + 64 KiB guard tail (not 8 GiB).
    let m64 = LinearMemory::new_with_mode(true, 0, Some(4), 64).unwrap();
    assert_eq!(m64.slab_len(), 5 * 65_536);
    assert_eq!(m64.pages(), 0);
    drop(m64);

    let mut m = Module::default();
    // Type 0: (i64) -> (i32)
    // Type 1: () -> (i64)
    // Type 2: (i64, i32) -> ()
    // Type 3: () -> (i32)
    m.types.extend(
        [
            FuncType {
                params: vec![ValType::I64],
                results: vec![ValType::I32],
            },
            FuncType {
                params: vec![],
                results: vec![ValType::I64],
            },
            FuncType {
                params: vec![ValType::I64, ValType::I32],
                results: vec![],
            },
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    // mem 0: 64-bit starting at 0 pages, max 4
    // mem 1: 32-bit starting at 1 page, max 2
    m.memories.extend([
        MemType {
            limits: Limits::new64(0, Some(4)),
        },
        MemType {
            limits: Limits::new(1, Some(2)),
        },
    ]);
    // table 0: 64-bit funcref min 2 max 4
    // table 1: 32-bit funcref min 2 max 4
    m.tables.extend([
        crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new64(2, Some(4)),
            },
            init: None,
        },
        crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(2, Some(4)),
            },
            init: None,
        },
    ]);
    // Functions:
    // 0: load64_offset8(addr: i64) -> i32  (i32.load mem0 offset=8)
    // 1: grow_m64() -> i64                 (memory.grow 0 (i64.const 1))
    // 2: store64(addr: i64, v: i32)        (i32.store mem0)
    // 3: copy_64_to_32() -> i32            (memory.copy dst=1 src=0, i32.load mem1 0)
    // 4: callee_42() -> i32                (i32.const 42)
    // 5: call_tab64(idx: i64) -> i32       (table.copy dst=0 src=1; call_indirect tab0 type 3)
    m.functions.extend([0, 1, 2, 3, 3, 0]);
    m.elements.push(ElemSegment {
        elem_type: RefType::FUNCREF,
        mode: ElemMode::Active {
            table_idx: 1,
            offset: vec![Instr::I32Const(1), Instr::End],
        },
        items: ElemItems::FuncIndices(vec![4]),
    });
    m.exports.extend([
        Export {
            name: "load64_offset8".into(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "grow_m64".into(),
            kind: ExportKind::Func,
            index: 1,
        },
        Export {
            name: "store64".into(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "copy_64_to_32".into(),
            kind: ExportKind::Func,
            index: 3,
        },
        Export {
            name: "call_tab64".into(),
            kind: ExportKind::Func,
            index: 5,
        },
    ]);
    m.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 8,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::I64Const(1), Instr::MemoryGrow(0), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                // dst=mem1 (i32), src=mem0 (i64), len=(i32 because mixed!)
                Instr::I32Const(0),
                Instr::I64Const(16),
                Instr::I32Const(4),
                Instr::MemoryCopy { dst: 1, src: 0 },
                Instr::I32Const(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 1,
                }),
                Instr::End,
            ],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(42), Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![
                // table.copy dst=tab0 (i64), src=tab1 (i32), len=(i32 because mixed!)
                Instr::I64Const(0),
                Instr::I32Const(1),
                Instr::I32Const(1),
                Instr::TableCopy { dst: 0, src: 1 },
                Instr::LocalGet(0),
                Instr::CallIndirect {
                    type_idx: 3,
                    table_idx: 0,
                },
                Instr::End,
            ],
        },
    ]);

    let mut inst =
        Instance::instantiate(compile(m), &Imports::new(), InstanceConfig::default()).unwrap();
    // 0-page Memory64 load must trap cleanly (no underflow in byte_len - width).
    assert_eq!(
        inst.call("load64_offset8", &[Val::I64(0)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    // Grow Memory64 to 1 page and write sentinel at offset 16.
    assert_eq!(inst.call("grow_m64", &[]), Ok(vec![Val::I64(0)]));
    assert_eq!(
        inst.call("store64", &[Val::I64(16), Val::I32(0x1234_5678)]),
        Ok(vec![])
    );
    // Valid offset-added load succeeds.
    assert_eq!(
        inst.call("load64_offset8", &[Val::I64(8)]),
        Ok(vec![Val::I32(0x1234_5678)])
    );
    // u64 wrap-around (u64::MAX - 4 + 8 == 3) MUST trap, never wrap into low memory!
    assert_eq!(
        inst.call("load64_offset8", &[Val::I64(-5i64)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    // Mixed 64 -> 32 memory.copy succeeds.
    assert_eq!(
        inst.call("copy_64_to_32", &[]),
        Ok(vec![Val::I32(0x1234_5678)])
    );
    // Mixed 32 -> 64 table.copy + 64-bit call_indirect succeeds, and huge i64 idx traps.
    assert_eq!(
        inst.call("call_tab64", &[Val::I64(0)]),
        Ok(vec![Val::I32(42)])
    );
    assert_eq!(
        inst.call("call_tab64", &[Val::I64(i64::MAX)]),
        Err(LinkError::Trap(Trap::UndefinedElement))
    );
}

#[test]
fn exception_handling_wasm_host_wasm_and_tail_call_unwind() {
    let mut store = Store::new(InstanceConfig::default());
    let shared_tag = store.new_tag(vec![ValType::I32, ValType::I64]).unwrap();

    // Host function 0: allocates a fresh exception with `shared_tag` and throws it into WASM.
    let host_throw_new = store
        .new_func(
            vec![ValType::I32, ValType::I64],
            vec![],
            move |caller, args, _| {
                let exn = caller
                    .new_exception(shared_tag, args)
                    .map_err(|e| HostError::new(e.to_string()))?;
                Err(HostError::throw(exn))
            },
        )
        .unwrap();

    // Host function 1: inspects an incoming `exnref` and rethrows it via `HostError::throw`.
    let host_rethrow = store
        .new_func(vec![ValType::EXNREF], vec![], move |caller, args, _| {
            let Val::ExnRef(Some(exn)) = args[0] else {
                return Err(HostError::new("expected non-null exnref"));
            };
            assert_eq!(caller.exception_tag(exn), Some(shared_tag));
            Err(HostError::throw(exn))
        })
        .unwrap();

    let mut m = Module::default();
    // Type 0: (i32, i64) -> ()   (tag type + host_throw_new)
    // Type 1: (exnref) -> ()     (host_rethrow)
    // Type 2: () -> (i32, i64)
    // Type 3: (exnref) -> (i32, i64)
    // Type 4: () -> ()
    // Type 5: (i32) -> (i32)
    m.types.extend(
        [
            FuncType {
                params: vec![ValType::I32, ValType::I64],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::EXNREF],
                results: vec![],
            },
            FuncType {
                params: vec![],
                results: vec![ValType::I32, ValType::I64],
            },
            FuncType {
                params: vec![ValType::EXNREF],
                results: vec![ValType::I32, ValType::I64],
            },
            FuncType {
                params: vec![],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    m.imports.extend([
        Import {
            module: "env".into(),
            name: "tag".into(),
            desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
        },
        Import {
            module: "env".into(),
            name: "host_throw_new".into(),
            desc: ImportDesc::Func(0),
        },
        Import {
            module: "env".into(),
            name: "host_rethrow".into(),
            desc: ImportDesc::Func(1),
        },
    ]);
    // Local functions (indices 2..7):
    // 2: catch_from_host() -> (i32, i64)     -- calls host_throw_new(99, 777) inside try_table
    // 3: throw_uncaught() -> ()              -- throws shared_tag(12, 345) uncaught to Rust
    // 4: catch_host_rethrow(exnref) -> (i32, i64) -- calls host_rethrow inside try_table
    // 5: tail_call_host_throw() -> ()        -- return_call host_throw_new inside try_table (MUST NOT catch!)
    // 6: null_throw_ref_traps() -> ()        -- throw_ref(null) inside catch_all (MUST trap NullExnReference!)
    // 7: catch_to_loop(n: i32) -> i32        -- catches back to enclosing loop label `n` times
    m.functions.extend([2, 4, 3, 4, 4, 5]);
    m.exports.extend([
        Export {
            name: "catch_from_host".into(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "throw_uncaught".into(),
            kind: ExportKind::Func,
            index: 3,
        },
        Export {
            name: "catch_host_rethrow".into(),
            kind: ExportKind::Func,
            index: 4,
        },
        Export {
            name: "tail_call_host_throw".into(),
            kind: ExportKind::Func,
            index: 5,
        },
        Export {
            name: "null_throw_ref_traps".into(),
            kind: ExportKind::Func,
            index: 6,
        },
        Export {
            name: "catch_to_loop".into(),
            kind: ExportKind::Func,
            index: 7,
        },
    ]);
    m.codes.extend([
        // 2: catch_from_host
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::TypeIdx(2)),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::Catch {
                        tag_idx: 0,
                        label_idx: 0,
                    }],
                },
                Instr::I32Const(99),
                Instr::I64Const(777),
                Instr::Call(0),
                Instr::End,
                Instr::Unreachable,
                Instr::End,
                Instr::End,
            ],
        },
        // 3: throw_uncaught
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(12),
                Instr::I64Const(345),
                Instr::Throw(0),
                Instr::End,
            ],
        },
        // 4: catch_host_rethrow
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::TypeIdx(2)),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::Catch {
                        tag_idx: 0,
                        label_idx: 0,
                    }],
                },
                Instr::LocalGet(0),
                Instr::Call(1),
                Instr::End,
                Instr::Unreachable,
                Instr::End,
                Instr::End,
            ],
        },
        // 5: tail_call_host_throw (return_call inside try_table must bypass local catch!)
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::Empty),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                },
                Instr::I32Const(1),
                Instr::I64Const(2),
                Instr::ReturnCall(0),
                Instr::End,
                Instr::End,
                Instr::End,
            ],
        },
        // 6: null_throw_ref_traps (traps are NEVER caught by catch_all!)
        FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::Empty),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                },
                Instr::RefNull(crate::binary::HeapType::Exn),
                Instr::ThrowRef,
                Instr::End,
                Instr::End,
                Instr::End,
            ],
        },
        // 7: catch_to_loop(n: i32) -> i32
        FuncBody {
            locals: vec![ValType::I32], // local 1 = counter
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::LocalGet(1),
                Instr::LocalGet(0),
                Instr::I32GeS,
                Instr::If(BlockType::Empty),
                Instr::LocalGet(1),
                Instr::Return,
                Instr::End,
                Instr::LocalGet(1),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::LocalSet(1),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                },
                Instr::I32Const(0),
                Instr::I64Const(0),
                Instr::Throw(0),
                Instr::End,
                Instr::End,
                Instr::I32Const(-1),
                Instr::End,
            ],
        },
    ]);

    let mut imports = Imports::new();
    imports.add_tag("env", "tag", shared_tag);
    imports.add_func_handle("env", "host_throw_new", host_throw_new);
    imports.add_func_handle("env", "host_rethrow", host_rethrow);

    let inst = store.instantiate(compile(m), &imports).unwrap();

    // 1. Host allocates and throws exception -> caught by WASM try_table.
    assert_eq!(
        store.call(inst, "catch_from_host", &[]),
        Ok(vec![Val::I32(99), Val::I64(777)])
    );

    // 2. WASM throws uncaught -> Rust inspects tag & payload -> passes ExnRef to WASM ->
    //    WASM calls Host -> Host rethrows -> WASM catches payload!
    let err = store.call(inst, "throw_uncaught", &[]).unwrap_err();
    let LinkError::Trap(Trap::UncaughtException(exn)) = err else {
        panic!("expected UncaughtException, got {err:?}");
    };
    assert_eq!(store.exception_tag(exn), Some(shared_tag));
    assert_eq!(
        store.exception_fields(exn),
        Some(vec![Val::I32(12), Val::I64(345)])
    );
    assert_eq!(
        store.call(inst, "catch_host_rethrow", &[Val::ExnRef(Some(exn))]),
        Ok(vec![Val::I32(12), Val::I64(345)])
    );

    // 3. `return_call` to throwing host function skips the tail-caller's `try_table`.
    assert!(matches!(
        store.call(inst, "tail_call_host_throw", &[]),
        Err(LinkError::Trap(Trap::UncaughtException(_)))
    ));

    // 4. `throw_ref` on null `exnref` traps with `NullExnReference` (not caught by `catch_all`).
    assert_eq!(
        store.call(inst, "null_throw_ref_traps", &[]),
        Err(LinkError::Trap(Trap::NullExnReference))
    );

    // 5. Catching directly to an enclosing `loop` label works and stays live across iterations.
    assert_eq!(
        store.call(inst, "catch_to_loop", &[Val::I32(10)]),
        Ok(vec![Val::I32(10)])
    );
}

#[test]
fn v128_simd_with_host_imports_exceptions_globals_and_memory64() {
    let mut store = Store::new(InstanceConfig::default());
    let v128_tag = store.new_tag(vec![ValType::V128]).unwrap();
    let v128_glob = store
        .new_global(
            GlobalType {
                val_type: ValType::V128,
                mutable: true,
            },
            Val::V128(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00u128),
        )
        .unwrap();
    let host_xor = store
        .new_func(
            vec![ValType::V128, ValType::V128],
            vec![ValType::V128],
            |_caller, args, rets| {
                let a = args[0].as_v128().unwrap();
                let b = args[1].as_v128().unwrap();
                rets[0] = Val::V128(a ^ b);
                Ok(())
            },
        )
        .unwrap();

    let mut m = Module::default();
    // Type 0: (v128) -> ()
    // Type 1: (v128, v128) -> (v128)
    // Type 2: (v128) -> (v128)
    m.types.extend(
        [
            FuncType {
                params: vec![ValType::V128],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::V128, ValType::V128],
                results: vec![ValType::V128],
            },
            FuncType {
                params: vec![ValType::V128],
                results: vec![ValType::V128],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    m.imports.extend([
        Import {
            module: "env".into(),
            name: "tag".into(),
            desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
        },
        Import {
            module: "env".into(),
            name: "g".into(),
            desc: ImportDesc::Global(GlobalType {
                val_type: ValType::V128,
                mutable: true,
            }),
        },
        Import {
            module: "env".into(),
            name: "host_xor".into(),
            desc: ImportDesc::Func(1),
        },
    ]);
    m.memories.push(MemType {
        limits: Limits::new64(1, Some(2)),
    });
    // Func 1: roundtrip(x: v128) -> v128
    //   - throws `x ^ global` via `tag` and catches it back via `try_table`
    //   - stores into Memory64 at offset 32, loads back, calls `host_xor` with `global`
    m.functions.push(2);
    m.exports.push(Export {
        name: "roundtrip".into(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.codes.push(FuncBody {
        locals: vec![ValType::V128],
        body: vec![
            Instr::Block(BlockType::Val(ValType::V128)),
            Instr::TryTable {
                block_type: BlockType::Empty,
                catches: vec![crate::binary::CatchClause::Catch {
                    tag_idx: 0,
                    label_idx: 0,
                }],
            },
            Instr::LocalGet(0),
            Instr::GlobalGet(0),
            Instr::Simd(SimdInstr::V128Xor),
            Instr::Throw(0),
            Instr::End,
            Instr::Unreachable,
            Instr::End,
            Instr::LocalSet(1),
            // Store caught v128 to Memory64 offset 32 and load it back.
            Instr::I64Const(32),
            Instr::LocalGet(1),
            Instr::Simd(SimdInstr::V128Store(MemArg {
                align: 4,
                offset: 0,
                mem_idx: 0,
            })),
            Instr::I64Const(32),
            Instr::Simd(SimdInstr::V128Load(MemArg {
                align: 4,
                offset: 0,
                mem_idx: 0,
            })),
            // Call host_xor with global to undo the xor and recover original `x`!
            Instr::GlobalGet(0),
            Instr::Call(0),
            Instr::End,
        ],
    });

    let mut imports = Imports::new();
    imports.add_tag("env", "tag", v128_tag);
    imports.add_global("env", "g", v128_glob);
    imports.add_func_handle("env", "host_xor", host_xor);

    let inst = store.instantiate(compile(m), &imports).unwrap();
    let input = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
    assert_eq!(
        store.call(inst, "roundtrip", &[Val::V128(input)]),
        Ok(vec![Val::V128(input)])
    );
}

#[test]
fn failed_instantiation_cleanup_leaves_store_untouched() {
    // Module with 1 local function + 1 table exceeding `max_table_elements`
    // (and separately a memory exceeding `max_memory_pages`).
    // Must fail in Phase 2 BEFORE mutating `funcs`, `memories`, `tables`,
    // `code_ranges`, or `instances`.
    let mut m = Module::default();
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    m.functions.push(0);
    m.tables.push(crate::binary::TableDef {
        ty: TableType {
            elem_type: RefType::FUNCREF,
            limits: Limits::new(64, None),
        },
        init: None,
    });
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(1), Instr::End],
    });
    let compiled = compile(m);

    let mut store = Store::new(InstanceConfig {
        max_table_elements: 16,
        ..InstanceConfig::default()
    });
    assert!(matches!(
        store.instantiate(compiled, &Imports::new()),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));
    assert!(store.instances.is_empty());
    assert!(store.funcs.is_empty());
    assert!(store.tables.is_empty());
    assert!(store.memories.is_empty());
    assert!(store.code_ranges.is_empty());
    assert_eq!(store.total_table_elements, 0);
    assert_eq!(store.total_memory_pages, 0);
}

#[test]
fn cross_store_handle_isolation_rejects_foreign_handles_and_exnrefs() {
    let mut mod_export = Module::default();
    mod_export.types.extend(
        [
            FuncType {
                params: vec![ValType::EXNREF],
                results: vec![],
            },
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    mod_export.functions.push(0);
    mod_export.functions.push(1);
    mod_export.exports.extend([
        Export {
            name: "take_exn".into(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "const42".into(),
            kind: ExportKind::Func,
            index: 1,
        },
    ]);
    mod_export.codes.extend([
        FuncBody {
            locals: vec![],
            body: vec![Instr::End],
        },
        FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(42), Instr::End],
        },
    ]);
    let compiled_export = compile(mod_export);

    let mut store_a = Store::new(InstanceConfig::default());
    let mut store_b = Store::new(InstanceConfig::default());

    let inst_a = store_a
        .instantiate(Arc::clone(&compiled_export), &Imports::new())
        .unwrap();
    let inst_b = store_b
        .instantiate(compiled_export, &Imports::new())
        .unwrap();

    let func_a = match store_a.export(inst_a, "const42").unwrap() {
        ExternVal::Func(h) => h,
        _ => unreachable!(),
    };
    let mem_a = store_a
        .new_memory(MemType {
            limits: Limits::new(1, Some(2)),
        })
        .unwrap();
    let _mem_b = store_b
        .new_memory(MemType {
            limits: Limits::new(1, Some(2)),
        })
        .unwrap();
    let tab_a = store_a
        .new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(2, Some(4)),
            },
            Val::FuncRef(None),
        )
        .unwrap();
    let _tab_b = store_b
        .new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(2, Some(4)),
            },
            Val::FuncRef(None),
        )
        .unwrap();
    let glob_a = store_a
        .new_global(
            GlobalType {
                val_type: ValType::EXNREF,
                mutable: true,
            },
            Val::ExnRef(None),
        )
        .unwrap();
    let glob_b = store_b
        .new_global(
            GlobalType {
                val_type: ValType::EXNREF,
                mutable: true,
            },
            Val::ExnRef(None),
        )
        .unwrap();
    let tag_a = store_a.new_tag(vec![ValType::I32]).unwrap();
    let tag_b = store_b.new_tag(vec![ValType::I32]).unwrap();
    let exn_a = store_a.new_exception(tag_a, &[Val::I32(111)]).unwrap();
    let _exn_b = store_b.new_exception(tag_b, &[Val::I32(222)]).unwrap();

    // Direct store queries reject foreign handles even when numeric IDs match (0 == 0).
    assert!(store_b.export(inst_a, "const42").is_none());
    assert!(store_b.exports(inst_a).is_empty());
    assert!(store_b.memory(mem_a).is_none());
    assert!(store_b.memory_mut(mem_a).is_none());
    assert!(store_b.get_global(glob_a).is_none());
    assert!(store_b.set_global(glob_a, Val::ExnRef(None)).is_err());
    assert!(store_b.call_func(func_a, &[]).is_err());
    assert!(
        store_b
            .call_func_into(func_a, &[], &mut [Val::I32(0)])
            .is_err()
    );
    assert!(store_b.exception_tag(exn_a).is_none());
    assert!(store_b.exception_fields(exn_a).is_none());
    assert!(store_b.new_exception(tag_a, &[Val::I32(1)]).is_err());

    // Passing foreign ExnRef as Val argument or global value is rejected.
    assert!(matches!(
        store_b.call(inst_b, "take_exn", &[Val::ExnRef(Some(exn_a))]),
        Err(LinkError::InvalidExnRef { index: 0 })
    ));
    assert!(matches!(
        store_b.set_global(glob_b, Val::ExnRef(Some(exn_a))),
        Err(LinkError::InvalidExnRef { index: 0 })
    ));

    // Direct host call throwing foreign ExnRef fails with HostError (never aliases exn_b).
    let bad_host = store_b
        .new_func(vec![], vec![], move |_, _, _| Err(HostError::throw(exn_a)))
        .unwrap();
    assert!(matches!(
        store_b.call_func(bad_host, &[]),
        Err(LinkError::Trap(Trap::HostError(_)))
    ));

    // WASM-to-host call throwing foreign ExnRef also fails with HostError.
    let mut mod_call_host = Module::default();
    mod_call_host
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
    mod_call_host.imports.push(Import {
        module: "env".into(),
        name: "bad".into(),
        desc: ImportDesc::Func(0),
    });
    mod_call_host.functions.push(0);
    mod_call_host.exports.push(Export {
        name: "run".into(),
        kind: ExportKind::Func,
        index: 1,
    });
    mod_call_host.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::Call(0), Instr::End],
    });
    let mut imp_bad = Imports::new();
    imp_bad.add_func_handle("env", "bad", bad_host);
    let inst_bad = store_b
        .instantiate(compile(mod_call_host), &imp_bad)
        .unwrap();
    assert!(matches!(
        store_b.call(inst_bad, "run", &[]),
        Err(LinkError::Trap(Trap::HostError(_)))
    ));

    // Imports carrying foreign handles fail type/store matching cleanly.
    let mut mod_imp_all = Module::default();
    mod_imp_all
        .types
        .push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        }));
    mod_imp_all.imports.extend([
        Import {
            module: "a".into(),
            name: "m".into(),
            desc: ImportDesc::Memory(MemType {
                limits: Limits::new(1, None),
            }),
        },
        Import {
            module: "a".into(),
            name: "t".into(),
            desc: ImportDesc::Table(TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(1, None),
            }),
        },
        Import {
            module: "a".into(),
            name: "g".into(),
            desc: ImportDesc::Global(GlobalType {
                val_type: ValType::EXNREF,
                mutable: true,
            }),
        },
        Import {
            module: "a".into(),
            name: "tag".into(),
            desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
        },
    ]);
    let mut foreign_imports = Imports::new();
    foreign_imports.add_memory("a", "m", mem_a);
    foreign_imports.add_table("a", "t", tab_a);
    foreign_imports.add_global("a", "g", glob_a);
    foreign_imports.add_tag("a", "tag", tag_a);
    assert!(matches!(
        store_b.instantiate(compile(mod_imp_all), &foreign_imports),
        Err(LinkError::ImportTypeMismatch { .. })
    ));
}

#[test]
fn store_limits_and_exception_payload_budget_enforced() {
    let mut store = Store::new(InstanceConfig::default());

    // Standalone memory & table limits reject inverted or out-of-range bounds.
    assert!(matches!(
        store.new_memory(MemType {
            limits: Limits::new(5, Some(2)),
        }),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));
    assert!(matches!(
        store.new_memory(MemType {
            limits: Limits {
                is_64: false,
                min: 0,
                max: Some(u64::from(MAX_MEM32_PAGES) + 1),
            },
        }),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));
    assert!(matches!(
        store.new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(5, Some(2)),
            },
            Val::FuncRef(None),
        ),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));
    assert!(matches!(
        store.new_table(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 0,
                    max: Some(u64::from(u32::MAX) + 1),
                },
            },
            Val::FuncRef(None),
        ),
        Err(LinkError::Memory(MemoryError::LimitExceeded))
    ));

    // Exception payload slot budget stops wide-tag OOM cleanly.
    let wide_tag = store.new_tag(vec![ValType::I64; 1024]).unwrap();
    let payload = vec![Val::I64(7); 1024];
    let mut allocated = 0usize;
    loop {
        match store.new_exception(wide_tag, &payload) {
            Ok(_) => allocated += 1,
            Err(LinkError::Memory(MemoryError::LimitExceeded)) => break,
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert_eq!(allocated, MAX_STORE_EXN_SLOTS / 1024);
}

#[test]
fn imported_host_start_and_reexported_call_access_guest_memory_and_share_tag_params() {
    let mut m = Module::default();
    m.types.extend(
        [
            FuncType {
                params: vec![],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::I64; 16],
                results: vec![],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    m.imports.push(Import {
        module: "env".into(),
        name: "init_mem".into(),
        desc: ImportDesc::Func(0),
    });
    m.memories.push(MemType {
        limits: Limits::new(1, Some(1)),
    });
    // Two tags sharing type 1 must share a single `Arc<[ValType]>` allocation.
    m.tags.push(crate::binary::TagType { type_idx: 1 });
    m.tags.push(crate::binary::TagType { type_idx: 1 });
    m.exports.extend([
        Export {
            name: "mem".into(),
            kind: ExportKind::Memory,
            index: 0,
        },
        Export {
            name: "init_mem".into(),
            kind: ExportKind::Func,
            index: 0,
        },
    ]);
    m.start = Some(0);

    let mut store = Store::new(InstanceConfig::default());
    let mut imports = Imports::new();
    imports.add_func("env", "init_mem", vec![], vec![], |caller, _, _| {
        let cur = caller
            .memory(0)
            .ok_or_else(|| HostError::from("missing mem0"))?[0];
        caller
            .write_bytes(0, &[cur.wrapping_add(1), 0xAB])
            .map_err(HostError::from)
    });

    // `start` executes the imported host function with guest memory 0 visible.
    let inst = store.instantiate(compile(m), &imports).unwrap();
    let mem_h = match store.export(inst, "mem").unwrap() {
        ExternVal::Memory(h) => h,
        _ => unreachable!(),
    };
    assert_eq!(&store.memory(mem_h).unwrap()[..2], &[1, 0xAB]);

    // Re-exported host import invoked via `Store::call` also sees guest memory 0.
    store.call(inst, "init_mem", &[]).unwrap();
    assert_eq!(&store.memory(mem_h).unwrap()[..2], &[2, 0xAB]);

    // Both tags share the exact same underlying `Arc<[ValType]>` buffer.
    assert!(Arc::ptr_eq(&store.tags[0].params, &store.tags[1].params));
}

#[test]
fn exception_reclamation_and_proportional_unwind_payload_fuel() {
    let mut m = Module::default();
    // Type 0: () -> ()
    // Type 1: (i64 x 64) -> ()   (wide tag payload)
    // Type 2: (i32) -> (i32)     (loop count / recursion depth)
    // Type 3: () -> (exnref)     (catch_ref escape)
    m.types.extend(
        [
            FuncType {
                params: vec![],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::I64; 64],
                results: vec![],
            },
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            FuncType {
                params: vec![],
                results: vec![ValType::EXNREF],
            },
        ]
        .into_iter()
        .map(crate::binary::SubType::func),
    );
    // Tag 0: 0 params; Tag 1: 64 i64 params.
    m.tags.push(crate::binary::TagType { type_idx: 0 });
    m.tags.push(crate::binary::TagType { type_idx: 1 });
    m.functions.extend([2, 2, 3, 2]);
    m.exports.extend([
        Export {
            name: "throw_wide_loop".into(),
            kind: ExportKind::Func,
            index: 0,
        },
        Export {
            name: "throw_empty_loop".into(),
            kind: ExportKind::Func,
            index: 1,
        },
        Export {
            name: "catch_ref_escape".into(),
            kind: ExportKind::Func,
            index: 2,
        },
        Export {
            name: "deep_unwind".into(),
            kind: ExportKind::Func,
            index: 3,
        },
    ]);

    // Func 0: throw_wide_loop(n: i32) -> i32
    // Throws tag 1 (64 i64s) and catches via `catch_all` `n` times.
    let mut wide_body = vec![Instr::Loop(BlockType::Empty)];
    wide_body.push(Instr::Block(BlockType::Empty));
    wide_body.push(Instr::TryTable {
        block_type: BlockType::Empty,
        catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
    });
    for i in 0..64 {
        wide_body.push(Instr::I64Const(i));
    }
    wide_body.push(Instr::Throw(1));
    wide_body.push(Instr::End); // try_table
    wide_body.push(Instr::End); // block
    wide_body.extend([
        Instr::LocalGet(0),
        Instr::I32Const(1),
        Instr::I32Sub,
        Instr::LocalTee(0),
        Instr::BrIf(0),
        Instr::End, // loop
        Instr::I32Const(1),
        Instr::End,
    ]);

    // Func 1: throw_empty_loop(n: i32) -> i32
    let empty_body = vec![
        Instr::Loop(BlockType::Empty),
        Instr::Block(BlockType::Empty),
        Instr::TryTable {
            block_type: BlockType::Empty,
            catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
        },
        Instr::Throw(0),
        Instr::End,
        Instr::End,
        Instr::LocalGet(0),
        Instr::I32Const(1),
        Instr::I32Sub,
        Instr::LocalTee(0),
        Instr::BrIf(0),
        Instr::End,
        Instr::I32Const(1),
        Instr::End,
    ];

    // Func 2: catch_ref_escape() -> exnref
    let escape_body = vec![
        Instr::Block(BlockType::Val(ValType::EXNREF)),
        Instr::TryTable {
            block_type: BlockType::Empty,
            catches: vec![crate::binary::CatchClause::CatchAllRef { label_idx: 0 }],
        },
        Instr::Throw(0),
        Instr::End,
        Instr::Unreachable,
        Instr::End,
        Instr::End,
    ];

    // Func 3: deep_unwind(depth: i32) -> i32
    // Recurses `depth` frames, throws tag 0 at the bottom, caught by outer `catch_all` at depth==0?
    // Simpler: recurse `depth` times without catch; at depth == 0 throw tag 0!
    let deep_body = vec![
        Instr::LocalGet(0),
        Instr::I32Eqz,
        Instr::If(BlockType::Empty),
        Instr::Throw(0),
        Instr::End,
        Instr::LocalGet(0),
        Instr::I32Const(1),
        Instr::I32Sub,
        Instr::Call(3),
        Instr::End,
    ];

    m.codes.extend([
        FuncBody {
            locals: vec![],
            body: wide_body,
        },
        FuncBody {
            locals: vec![],
            body: empty_body,
        },
        FuncBody {
            locals: vec![],
            body: escape_body,
        },
        FuncBody {
            locals: vec![],
            body: deep_body,
        },
    ]);
    let compiled = compile(m);

    // 1. Throwing/catching 10,000 wide exceptions reclaims every slot in O(1).
    let mut store = Store::new(InstanceConfig::default());
    let inst = store
        .instantiate(Arc::clone(&compiled), &Imports::new())
        .unwrap();
    assert_eq!(
        store.call(inst, "throw_wide_loop", &[Val::I32(10_000)]),
        Ok(vec![Val::I32(1)])
    );
    assert_eq!(store.exns.live_count, 0);
    assert_eq!(store.exns.total_payload_slots, 0);
    assert!(store.exns.slots.is_empty());

    // 2. Escaped `catch_all_ref` retains its slot, and subsequent throws still reclaim cleanly.
    let escaped = store.call(inst, "catch_ref_escape", &[]).unwrap();
    let Val::ExnRef(Some(exn)) = escaped[0] else {
        panic!("expected non-null exnref");
    };
    assert_eq!(store.exns.live_count, 1);
    assert_eq!(
        store.call(inst, "throw_wide_loop", &[Val::I32(1_000)]),
        Ok(vec![Val::I32(1)])
    );
    assert_eq!(store.exns.live_count, 1);
    assert!(store.exception_tag(exn).is_some());

    // 3. Wide-payload throw charges strictly more fuel than empty-payload throw.
    let mut s_wide = Store::new(InstanceConfig {
        fuel_budget: 100_000,
        ..InstanceConfig::default()
    });
    let i_wide = s_wide
        .instantiate(Arc::clone(&compiled), &Imports::new())
        .unwrap();
    s_wide
        .call(i_wide, "throw_wide_loop", &[Val::I32(50)])
        .unwrap();
    let used_wide = 100_000 - s_wide.fuel_remaining();

    let mut s_empty = Store::new(InstanceConfig {
        fuel_budget: 100_000,
        ..InstanceConfig::default()
    });
    let i_empty = s_empty
        .instantiate(Arc::clone(&compiled), &Imports::new())
        .unwrap();
    s_empty
        .call(i_empty, "throw_empty_loop", &[Val::I32(50)])
        .unwrap();
    let used_empty = 100_000 - s_empty.fuel_remaining();
    assert!(
        used_wide > used_empty + 300,
        "expected wide throw fuel ({used_wide}) >> empty throw fuel ({used_empty})"
    );

    // 4. Deep unwinding meters every unwound frame and traps OutOfFuel when budget is tight.
    let mut s_deep = Store::new(InstanceConfig {
        fuel_budget: 150,
        fuel_slice: 32,
        ..InstanceConfig::default()
    });
    let i_deep = s_deep.instantiate(compiled, &Imports::new()).unwrap();
    // 100 recursive calls take ~101 fuel to reach the bottom, leaving ~49 fuel
    // — not enough to unwind 100 frames (100+ unwind fuel units).
    assert_eq!(
        s_deep.call(i_deep, "deep_unwind", &[Val::I32(100)]),
        Err(LinkError::Trap(Trap::OutOfFuel))
    );
    assert_eq!(s_deep.exns.live_count, 0);
}

#[test]
fn store_gc_isolation_stale_rejection_rooting_and_val_boundaries() {
    let mut s1 = Store::new(InstanceConfig::default());
    let mut s2 = Store::new(InstanceConfig::default());

    // 1. Store-scoped GcRef creation, rooting, and cross-store isolation.
    let h1 = s1.new_host_any(0xCAFE_BABE).unwrap();
    assert_eq!(s1.gc_ref_host_extern(h1), Some(0xCAFE_BABE));
    assert_eq!(s2.gc_ref_host_extern(h1), None);
    assert!(s1.gc_ref_is_live(h1));
    assert!(!s2.gc_ref_is_live(h1));
    assert_eq!(
        s2.root_gc_ref(h1),
        Err(LinkError::InvalidGcRef { index: 0 })
    );

    // 2. Rooted GcRef survives GC; unrooted GcRef is collected and rejected on reuse.
    s1.root_gc_ref(h1).unwrap();
    let unrooted = s1.new_host_any(99).unwrap();
    assert_eq!(s1.gc_live_objects(), 2);
    s1.collect_gc();
    assert_eq!(s1.gc_live_objects(), 1);
    assert!(s1.gc_ref_is_live(h1));
    assert!(!s1.gc_ref_is_live(unrooted));

    // Passing collected stale GcRef into a global or host call fails cleanly.
    let g_any = s1
        .new_global(
            GlobalType {
                val_type: ValType::ANYREF,
                mutable: true,
            },
            Val::GcRef(Some(h1)),
        )
        .unwrap();
    assert_eq!(s1.get_global(g_any), Some(Val::GcRef(Some(h1))));
    assert_eq!(
        s1.set_global(g_any, Val::GcRef(Some(unrooted))),
        Err(LinkError::InvalidGcRef { index: 0 })
    );

    // Unroot h1; it stays alive because `g_any` still holds it!
    s1.unroot_gc_ref(h1).unwrap();
    s1.collect_gc();
    assert!(s1.gc_ref_is_live(h1));

    // Overwrite `g_any` with null -> now `h1` is collected.
    s1.set_global(g_any, Val::GcRef(None)).unwrap();
    assert_eq!(s1.get_global(g_any), Some(Val::GcRef(None)));
    s1.collect_gc();
    assert_eq!(s1.gc_live_objects(), 0);
    assert!(!s1.gc_ref_is_live(h1));

    // 3. I31 round-trips through globals with zero heap allocation.
    let i31_val = I31::new_i32(-42).unwrap();
    s1.set_global(g_any, Val::I31(i31_val)).unwrap();
    assert_eq!(s1.get_global(g_any), Some(Val::I31(i31_val)));
    assert_eq!(s1.gc_live_objects(), 0);

    // 4. Separate null families are enforced at the typed API boundary.
    assert!(matches!(
        s1.set_global(g_any, Val::FuncRef(None)),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));
    assert!(matches!(
        s1.set_global(g_any, Val::ExternRef(None)),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));
    assert!(matches!(
        s1.set_global(g_any, Val::ExnRef(None)),
        Err(LinkError::ArgumentTypeMismatch { .. })
    ));

    // 5. Host ExternRef values with top bits resembling GC tags never collide.
    let tricky_host = crate::gc::TAG_GC_OBJ | 0x0001_0000_0000;
    let g_ext = s1
        .new_global(
            GlobalType {
                val_type: ValType::EXTERNREF,
                mutable: true,
            },
            Val::ExternRef(Some(tricky_host)),
        )
        .unwrap();
    assert_eq!(
        s1.get_global(g_ext),
        Some(Val::ExternRef(Some(tricky_host)))
    );
    s1.collect_gc();
    assert_eq!(
        s1.get_global(g_ext),
        Some(Val::ExternRef(Some(tricky_host)))
    );

    // 6. Heap-type PIC immediate encoding round-trips all abstract and concrete heap types.
    let sample_ids = [7u32, 42u32];
    for (ht, expected) in [
        (HeapType::Func, CanonHeapType::Func),
        (HeapType::Extern, CanonHeapType::Extern),
        (HeapType::Exn, CanonHeapType::Exn),
        (HeapType::Any, CanonHeapType::Any),
        (HeapType::Eq, CanonHeapType::Eq),
        (HeapType::I31, CanonHeapType::I31),
        (HeapType::Struct, CanonHeapType::Struct),
        (HeapType::Array, CanonHeapType::Array),
        (HeapType::NoFunc, CanonHeapType::NoFunc),
        (HeapType::NoExtern, CanonHeapType::NoExtern),
        (HeapType::NoExn, CanonHeapType::NoExn),
        (HeapType::None, CanonHeapType::None),
        (
            HeapType::Concrete(1),
            CanonHeapType::Canonical(CanonicalTypeId(42)),
        ),
    ] {
        let imm = encode_heap_type_imm(ht);
        assert_eq!(decode_heap_type_imm(imm, &sample_ids), Some(expected));
    }
    assert_eq!(
        decode_heap_type_imm(HT_IMM_ABSTRACT_BIT | 99, &sample_ids),
        None
    );
}

#[test]
fn instantiate_gc_quota_exceeded_is_transactional_and_array_ops_bounded() {
    let wat_bytes = |src: &str| -> Vec<u8> {
        let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
        let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
        wat.encode().expect("encode wat")
    };
    // 1. Transactional instantiation: failing const-expr GC allocation leaves
    //    Store untouched (no leaked funcs/globals/memories, no dangling VmCtx).
    let ok_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (func (export "ping") (result i32) (i32.const 7)))"#,
    ))
    .unwrap();
    let oom_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
            (type $arr (array (mut i32)))
            (global (ref $arr) (array.new_default $arr (i32.const 2048)))
            (func (export "boom") (result i32) (i32.const 1))
        )"#,
    ))
    .unwrap();

    let cfg = InstanceConfig {
        max_gc_bytes: 512,
        ..InstanceConfig::default()
    };
    let mut store = Store::new(cfg);
    let id1 = store
        .instantiate_unstarted(ok_mod, &Imports::new())
        .unwrap();
    let pre_funcs = store.funcs.len();
    let pre_globals = store.globals.len();
    let pre_instances = store.instances.len();
    assert!(matches!(
        store.instantiate_unstarted(oom_mod, &Imports::new()),
        Err(LinkError::GcQuotaExceeded)
    ));
    assert_eq!(store.funcs.len(), pre_funcs);
    assert_eq!(store.globals.len(), pre_globals);
    assert_eq!(store.instances.len(), pre_instances);
    assert_eq!(store.call(id1, "ping", &[]).unwrap(), vec![Val::I32(7)]);

    // 2. `array.new_default` exceeding `max_gc_bytes` traps with HostError
    //    BEFORE charging huge element-proportional fuel.
    let big_arr_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
            (type $arr (array (mut i32)))
            (func (export "alloc")
                (drop (array.new_default $arr (i32.const 1000000)))
            )
        )"#,
    ))
    .unwrap();
    let mut inst = Instance::instantiate(
        big_arr_mod,
        &Imports::new(),
        InstanceConfig {
            fuel_budget: 50,
            max_gc_bytes: 4096,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    match inst.call("alloc", &[]) {
        Err(LinkError::Trap(Trap::HostError(msg))) => {
            assert!(msg.contains("WasmGC"), "unexpected msg: {msg}");
        }
        other => panic!("expected WasmGC quota HostError before OutOfFuel, got {other:?}"),
    }

    // 3. Chunked `array.copy` with tiny fuel slice handles both overlapping
    //    backward and overlapping forward self-copies identically to memmove.
    let copy_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
            (type $arr (array (mut i32)))
            (func (export "test_overlap") (result i32)
                (local $a (ref $arr))
                (local $i i32)
                (local $sum i32)
                (local.set $a (array.new_default $arr (i32.const 64)))
                (loop $init
                    (array.set $arr (local.get $a) (local.get $i) (local.get $i))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $init (i32.lt_u (local.get $i) (i32.const 64)))
                )
                ;; Backward overlap: copy [0..40) -> [10..50)
                (array.copy $arr $arr (local.get $a) (i32.const 10) (local.get $a) (i32.const 0) (i32.const 40))
                ;; Verify a[10] == 0, a[49] == 39, a[50] == 50
                (if (i32.ne (array.get $arr (local.get $a) (i32.const 10)) (i32.const 0)) (then (return (i32.const -1))))
                (if (i32.ne (array.get $arr (local.get $a) (i32.const 49)) (i32.const 39)) (then (return (i32.const -2))))
                (if (i32.ne (array.get $arr (local.get $a) (i32.const 50)) (i32.const 50)) (then (return (i32.const -3))))
                ;; Forward overlap: copy [10..50) -> [0..40)
                (array.copy $arr $arr (local.get $a) (i32.const 0) (local.get $a) (i32.const 10) (i32.const 40))
                (if (i32.ne (array.get $arr (local.get $a) (i32.const 0)) (i32.const 0)) (then (return (i32.const -4))))
                (if (i32.ne (array.get $arr (local.get $a) (i32.const 39)) (i32.const 39)) (then (return (i32.const -5))))
                (i32.const 1)
            )
        )"#,
    ))
    .unwrap();
    let mut copy_inst = Instance::instantiate(
        copy_mod,
        &Imports::new(),
        InstanceConfig {
            fuel_slice: 2,
            ..InstanceConfig::default()
        },
    )
    .unwrap();
    assert_eq!(copy_inst.call("test_overlap", &[]), Ok(vec![Val::I32(1)]));
}

#[test]
fn tier2_upgrade_eh_standalone_reftest_and_released_handles() {
    // 1. Standalone host function matches open `(sub (func ...))` in both
    //    `validate_val_canon` (call argument) and `ref.test`.
    let reftest_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
            (type $open_fn (sub (func (param i32) (result i32))))
            (func (export "check") (param $f (ref null $open_fn)) (result i32)
                (ref.test (ref $open_fn) (local.get $f)))
        )"#,
    ))
    .unwrap();
    let mut store = Store::new(InstanceConfig::default());
    let host_fn = store
        .new_func(vec![ValType::I32], vec![ValType::I32], |_c, args, rets| {
            rets[0] = args[0];
            Ok(())
        })
        .unwrap();
    let inst = store.instantiate(reftest_mod, &Imports::new()).unwrap();
    let got = store
        .call(inst, "check", &[Val::FuncRef(Some(host_fn.id))])
        .unwrap();
    assert_eq!(got, vec![Val::I32(1)]);

    // 2. Releasing a dynamic memory or funcref global tombstones it cleanly:
    //    re-importing fails with ImportTypeMismatch and get_global returns None.
    let mem_h = store
        .new_memory(MemType {
            limits: Limits {
                min: 1,
                max: Some(2),
                is_64: false,
            },
        })
        .unwrap();
    let glob_h = store
        .new_global(
            GlobalType {
                val_type: ValType::FUNCREF,
                mutable: true,
            },
            Val::FuncRef(Some(host_fn.id)),
        )
        .unwrap();
    let mut caller = HostCaller {
        store: &mut store,
        caller_inst_id: None,
        caller_ctx: ptr::null_mut(),
    };
    caller.release_dynamic_memory(mem_h);
    caller.release_dynamic_global(glob_h);
    assert!(caller.read_dynamic_memory(mem_h, 0, 4).is_none());
    assert!(store.memory(mem_h).is_none());
    assert!(store.get_global(glob_h).is_none());
    assert!(store.set_global(glob_h, Val::FuncRef(None)).is_err());

    let import_mem_mod =
        CompiledModule::from_bytes(&wat_bytes(r#"(module (import "env" "m" (memory 0)))"#))
            .unwrap();
    let mut bad_imps = Imports::new();
    bad_imps.add_memory("env", "m", mem_h);
    assert!(matches!(
        store.instantiate(import_mem_mod, &bad_imps),
        Err(LinkError::ImportTypeMismatch { .. })
    ));

    // 3. In-place Tier-2 upgrade while a T1 `try_table` frame is active on the
    //    call stack must STILL resolve the retired T1 module's catch handler.
    let t1_wat = r#"(module
        (import "env" "upgrade_and_throw" (func $u (result i32)))
        (tag $e (export "e") (param i32))
        (func (export "run") (result i32)
            (block $caught (result i32)
                (try_table (catch $e $caught)
                    (return (call $u)))
                (unreachable)))
    )"#;
    let t1_mod = CompiledModule::from_bytes(&wat_bytes(t1_wat)).unwrap();
    let t1_mod_alt = CompiledModule::from_bytes(&wat_bytes(t1_wat)).unwrap();
    let mut store2 = Store::new(InstanceConfig::default());
    let alt_clone = Arc::clone(&t1_mod_alt);
    let mut imps2 = Imports::new();
    imps2.add_func(
        "env",
        "upgrade_and_throw",
        vec![],
        vec![ValType::I32],
        move |caller, _args, _rets| {
            let cur_inst = caller.caller_instance().expect("caller inst");
            let tag = match caller.store().export(cur_inst, "e") {
                Some(ExternVal::Tag(t)) => t,
                _ => unreachable!(),
            };
            // Replace active instance's compiled module in place, retiring the
            // T1 arena whose `try_table` frame is currently live on the stack!
            caller
                .store_mut()
                .upgrade_instance_code(cur_inst, Arc::clone(&alt_clone))
                .expect("upgrade active instance");
            let exn = caller
                .new_exception(tag, &[Val::I32(4242)])
                .expect("new_exception");
            Err(HostError::throw(exn))
        },
    );
    let inst2 = store2.instantiate(t1_mod, &imps2).unwrap();
    assert_eq!(store2.call(inst2, "run", &[]), Ok(vec![Val::I32(4242)]));

    // 4. OOB active data segment on a local memory fails BEFORE committing
    //    local memories/quotas so subsequent instantiations still have full quota.
    let mut store3 = Store::new(InstanceConfig {
        max_memory_pages: 1,
        ..InstanceConfig::default()
    });
    let oob_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (memory 1) (data (i32.const 65536) "x"))"#,
    ))
    .unwrap();
    assert!(matches!(
        store3.instantiate(oob_mod, &Imports::new()),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    ));
    let ok_mod = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (memory 1) (data (i32.const 0) "ok"))"#,
    ))
    .unwrap();
    assert!(store3.instantiate(ok_mod, &Imports::new()).is_ok());
}

#[test]
fn background_osr_executes_pinned_locals_nested_loops_multivalue_grow_and_traps() {
    let wat = r#"
    (module
      (memory (export "mem") 1 4)
      (func $bump (param i32) (result i32)
        (i32.add (local.get 0) (i32.const 3))
      )
      ;; 1. 5 locals (exercises both r14/r15 pinned locals and spilled frame locals)
      (func (export "five_locals") (param $n i64) (result i64)
        (local $i i64) (local $a i64) (local $b i64) (local $c i64) (local $d i64)
        (local.set $a (i64.const 1))
        (local.set $b (i64.const 3))
        (local.set $c (i64.const 7))
        (local.set $d (i64.const 11))
        (loop $lp
          (local.set $a (i64.add (local.get $a) (local.get $i)))
          (local.set $b (i64.xor (local.get $b) (local.get $a)))
          (local.set $c (i64.add (local.get $c) (i64.mul (local.get $b) (i64.const 3))))
          (local.set $d (i64.xor (local.get $d) (local.get $c)))
          (local.set $i (i64.add (local.get $i) (i64.const 1)))
          (br_if $lp (i64.lt_u (local.get $i) (local.get $n)))
        )
        (i64.xor (i64.add (local.get $a) (local.get $b)) (i64.add (local.get $c) (local.get $d)))
      )
      ;; 2. Nested loops (inner OSR continues into outer loop) + sibling call + f64
      (func (export "nested_f64") (param $outer_n i32) (param $inner_n i32) (result f64)
        (local $i i32) (local $j i32) (local $acc f64)
        (loop $outer
          (local.set $j (i32.const 0))
          (loop $inner
            (local.set $acc
              (f64.add (local.get $acc) (f64.convert_i32_s (call $bump (local.get $j)))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br_if $inner (i32.lt_s (local.get $j) (local.get $inner_n)))
          )
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $outer (i32.lt_s (local.get $i) (local.get $outer_n)))
        )
        (local.get $acc)
      )
      ;; 3. Loop inside if/else with base_height=0 + loop block param + multi-value return
      (func (export "if_stack_mv") (param $n i32) (result i32 i64)
        (local $acc i64)
        (local $cur i32)
        (if (result i32) (i32.gt_s (local.get $n) (i32.const 0))
          (then
            (i32.const 5)
            (loop $lp (param i32) (result i32)
              (if (i32.and (local.get $cur) (i32.const 1))
                (then (local.set $acc (i64.add (local.get $acc) (i64.extend_i32_s (local.get $cur)))))
                (else (local.set $acc (i64.add (local.get $acc) (i64.const 3))))
              )
              (local.set $cur (i32.add (local.get $cur) (i32.const 1)))
              (i32.add (i32.const 2))
              (br_if $lp (i32.lt_s (local.get $cur) (local.get $n)))
            )
            (if (i32.gt_s (local.get $cur) (i32.const 0))
              (then (local.set $acc (i64.add (local.get $acc) (i64.const 11))))
              (else (local.set $acc (i64.add (local.get $acc) (i64.const 17))))
            )
          )
          (else
            (i32.const 7)
          )
        )
        (i32.add (i32.const 100))
        (local.get $acc)
      )
      ;; 4. memory.grow inside OSR loop (caller verifies grown memory via MEM0 reload)
      (func $grow_loop (param $n i32) (result i32)
        (local $i i32)
        (loop $lp
          (if (i32.eq (local.get $i) (i32.sub (local.get $n) (i32.const 1)))
            (then
              (drop (memory.grow (i32.const 1)))
              (i32.store (i32.const 65536) (i32.const 7777))
            )
          )
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $lp (i32.lt_s (local.get $i) (local.get $n)))
        )
        (i32.load (i32.const 65536))
      )
      (func (export "caller_after_grow") (param $n i32) (result i32)
        (drop (call $grow_loop (local.get $n)))
        (i32.load (i32.const 65536))
      )
      ;; 5. Traps inside OSR loop: mode 1 = div0, mode 2 = oob load
      (func (export "trap_in_osr") (param $n i32) (param $mode i32) (result i32)
        (local $i i32) (local $s i32)
        (loop $lp
          (local.set $s (i32.add (local.get $s) (local.get $i)))
          (if (i32.eq (local.get $i) (i32.sub (local.get $n) (i32.const 1)))
            (then
              (if (i32.eq (local.get $mode) (i32.const 1))
                (then (local.set $s (i32.div_s (local.get $s) (i32.const 0))))
              )
              (if (i32.eq (local.get $mode) (i32.const 2))
                (then (local.set $s (i32.load (i32.const 0x40000))))
              )
            )
          )
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $lp (i32.lt_s (local.get $i) (local.get $n)))
        )
        (local.get $s)
      )
    )"#;

    let wasm = wat_bytes(wat);
    let t1_ref = CompiledModule::from_bytes(&wasm).unwrap();

    // Baseline pure-T1 reference (background_osr = false).
    let mut ref_store = Store::new(InstanceConfig {
        fuel_slice: 2_000,
        background_osr: false,
        ..InstanceConfig::default()
    });
    let ref_id = ref_store
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();

    // OSR-enabled store with small slice/threshold so every loop triggers OSR
    // mid-execution well within ~200k iterations.
    let mut osr_store = Store::new(InstanceConfig {
        fuel_slice: 2_000,
        background_osr: true,
        osr_fuel_threshold: 4_000,
        ..InstanceConfig::default()
    });
    let osr_id = osr_store
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();

    // 1. Five locals + exact fuel equality on pure leaf loop!
    let fuel_ref_before = ref_store.fuel_consumed();
    let expected_five = ref_store
        .call(ref_id, "five_locals", &[Val::I64(4_000_000)])
        .unwrap();
    let fuel_ref_delta = ref_store.fuel_consumed() - fuel_ref_before;

    // Fresh store for five_locals so `five_locals` itself hasn't been upgraded yet.
    let mut single_osr = Store::new(InstanceConfig {
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let single_id = single_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    let fuel_osr_before = single_osr.fuel_consumed();
    let actual_five = single_osr
        .call(single_id, "five_locals", &[Val::I64(4_000_000)])
        .unwrap();
    let fuel_osr_delta = single_osr.fuel_consumed() - fuel_osr_before;
    assert_eq!(actual_five, expected_five);
    assert!(
        single_osr.osr_entries() >= 1,
        "expected five_locals to OSR mid-loop (osr_entries={})",
        single_osr.osr_entries()
    );
    assert_eq!(
        fuel_osr_delta, fuel_ref_delta,
        "OSR must preserve exact per-iteration fuel accounting"
    );

    // 2. Nested loops + sibling call + f64
    let expected_nested = ref_store
        .call(ref_id, "nested_f64", &[Val::I32(10), Val::I32(400_000)])
        .unwrap();
    let actual_nested = osr_store
        .call(osr_id, "nested_f64", &[Val::I32(10), Val::I32(400_000)])
        .unwrap();
    assert_eq!(actual_nested, expected_nested);
    assert!(osr_store.osr_entries() >= 1, "expected nested_f64 OSR");

    // 3. Loop inside if/else with live stack value + block param + multi-value return
    let mut mv_osr = Store::new(InstanceConfig {
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let mv_id = mv_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    let expected_mv = ref_store
        .call(ref_id, "if_stack_mv", &[Val::I32(4_000_000)])
        .unwrap();
    let actual_mv = mv_osr
        .call(mv_id, "if_stack_mv", &[Val::I32(4_000_000)])
        .unwrap();
    assert_eq!(actual_mv, expected_mv);
    assert!(mv_osr.osr_entries() >= 1, "expected if_stack_mv OSR");

    // 4. memory.grow inside OSR loop visible to T1 caller
    let mut grow_osr = Store::new(InstanceConfig {
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let grow_id = grow_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    let grow_res = grow_osr
        .call(grow_id, "caller_after_grow", &[Val::I32(15_000_000)])
        .unwrap();
    assert_eq!(grow_res, vec![Val::I32(7777)]);
    assert!(grow_osr.osr_entries() >= 1, "expected grow_loop OSR");

    // 5a. IntegerDivideByZero (`ud2` / SIGILL) trap inside OSR code
    let mut trap_osr = Store::new(InstanceConfig {
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let trap_id = trap_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    assert_eq!(
        trap_osr.call(trap_id, "trap_in_osr", &[Val::I32(15_000_000), Val::I32(1)]),
        Err(LinkError::Trap(Trap::IntegerDivideByZero))
    );
    assert!(trap_osr.osr_entries() >= 1, "expected trap_in_osr div0 OSR");

    // 5b. MemoryOutOfBounds (SIGSEGV) trap inside OSR code
    let mut oob_osr = Store::new(InstanceConfig {
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let oob_id = oob_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    assert_eq!(
        oob_osr.call(oob_id, "trap_in_osr", &[Val::I32(15_000_000), Val::I32(2)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
    assert!(oob_osr.osr_entries() >= 1, "expected trap_in_osr oob OSR");

    // 5c. OutOfFuel trap inside OSR code
    let mut fuel_osr = Store::new(InstanceConfig {
        fuel_budget: 10_000_000,
        fuel_slice: 10_000,
        background_osr: true,
        osr_fuel_threshold: 20_000,
        ..InstanceConfig::default()
    });
    let fuel_id = fuel_osr
        .instantiate(Arc::clone(&t1_ref), &Imports::new())
        .unwrap();
    assert_eq!(
        fuel_osr.call(fuel_id, "five_locals", &[Val::I64(20_000_000)]),
        Err(LinkError::Trap(Trap::OutOfFuel))
    );
    assert_eq!(fuel_osr.fuel_remaining(), 0);
    assert!(fuel_osr.osr_entries() >= 1, "expected fuel_osr OSR");
}

fn osr_repro_store(osr: bool) -> Store {
    Store::new(InstanceConfig {
        fuel_slice: 2_001,
        background_osr: osr,
        osr_fuel_threshold: 4_000,
        ..InstanceConfig::default()
    })
}

#[test]
fn osr_stack_under_enclosing_block_matches_t1() {
    let wasm = wat_bytes(
        r#"(module (func (export "f") (param $n i32) (param $m i32) (result i32)
          (local $i i32) (local $j i32) (local $acc i32)
          (loop $outer
            (local.get $i)
            (block $b
              (br_if $b (i32.and (local.get $i) (i32.const 1)))
              (local.set $j (i32.const 0))
              (loop $inner
                (local.set $j (i32.add (local.get $j) (i32.const 1)))
                (br_if $inner (i32.lt_s (local.get $j) (local.get $m)))))
            (local.set $acc (i32.add (local.get $acc)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $outer (i32.lt_s (local.get $i) (local.get $n))))
          (local.get $acc)))"#,
    );
    let m = CompiledModule::from_bytes(&wasm).unwrap();
    let mut out = Vec::new();
    for osr in [false, true] {
        let mut s = osr_repro_store(osr);
        let id = s.instantiate(Arc::clone(&m), &Imports::new()).unwrap();
        let r = s.call(id, "f", &[Val::I32(20), Val::I32(5_000_000)]);
        out.push(r);
    }
    assert_eq!(out[0], Ok(vec![Val::I32(190)]));
    assert_eq!(out[0], out[1]);
}

#[test]
fn osr_exception_unwind_across_osr_frame_preserves_catch_and_uncaught() {
    // 1. Uncaught exception thrown by callee through an OSR frame.
    let a = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (tag $t)
          (func (export "t") (param i32) (param i32)
            (if (i32.eq (local.get 0) (local.get 1)) (then (throw $t)))))"#,
    ))
    .unwrap();
    let b = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
          (import "A" "t" (func $t (param i32) (param i32)))
          (func (export "f") (param $n i32) (local $i i32)
            (loop $l
              (call $t (local.get $i) (local.get $n))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br $l))))"#,
    ))
    .unwrap();
    // 2. Caught exception by an outer T1 try_table across an OSR frame.
    let c = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
          (import "A" "t_tag" (tag $t))
          (import "B" "f" (func $f (param i32)))
          (func (export "catch_it") (param $n i32) (result i32)
            (block $caught
              (try_table (catch $t $caught)
                (call $f (local.get $n))
              )
              (return (i32.const 0))
            )
            (i32.const 777)
          ))"#,
    ))
    .unwrap();
    let a_exported = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (tag $t (export "t_tag"))
          (func (export "t") (param i32) (param i32)
            (if (i32.eq (local.get 0) (local.get 1)) (then (throw $t)))))"#,
    ))
    .unwrap();

    for osr in [false, true] {
        let mut s = osr_repro_store(osr);
        let ia = s.instantiate(Arc::clone(&a), &Imports::new()).unwrap();
        let mut imp = Imports::new();
        imp.add_instance("A", &s, ia);
        let ib = s.instantiate(Arc::clone(&b), &imp).unwrap();
        let r = s.call(ib, "f", &[Val::I32(15_000_000)]);
        assert!(
            matches!(r, Err(LinkError::Trap(Trap::UncaughtException(_)))),
            "expected UncaughtException, got {r:?}"
        );
        if osr {
            assert!(s.osr_entries() >= 1, "expected OSR before throw");
        }
    }

    let mut s = osr_repro_store(true);
    let ia = s.instantiate(a_exported, &Imports::new()).unwrap();
    let mut imp = Imports::new();
    imp.add_instance("A", &s, ia);
    let ib = s.instantiate(b, &imp).unwrap();
    imp.add_instance("B", &s, ib);
    let ic = s.instantiate(c, &imp).unwrap();
    assert_eq!(
        s.call(ic, "catch_it", &[Val::I32(15_000_000)]),
        Ok(vec![Val::I32(777)])
    );
    assert!(s.osr_entries() >= 1, "expected OSR before caught throw");
}

#[test]
fn osr_tail_recursion_preserves_o1_stack() {
    let m = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
          (func $f (export "f") (param $n i32) (result i32) (local $i i32)
            (loop $l
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $l (i32.lt_s (local.get $i) (i32.const 3000))))
            (if (i32.eqz (local.get $n)) (then (return (i32.const 42))))
            (return_call $f (i32.sub (local.get $n) (i32.const 1)))))"#,
    ))
    .unwrap();
    for osr in [false, true] {
        let mut s = osr_repro_store(osr);
        let id = s.instantiate(Arc::clone(&m), &Imports::new()).unwrap();
        let r = s.call(id, "f", &[Val::I32(30_000)]);
        assert_eq!(r, Ok(vec![Val::I32(42)]));
    }
}

#[test]
fn osr_gc_traces_outer_roots_across_osr_frame() {
    let g = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (type $s (struct (field i32)))
          (func (export "alloc") (param i32) (drop (struct.new $s (local.get 0)))))"#,
    ))
    .unwrap();
    let b = CompiledModule::from_bytes(&wat_bytes(
        r#"(module
          (import "G" "alloc" (func $a (param i32)))
          (func (export "f") (param $n i32) (local $i i32)
            (loop $l
              (call $a (local.get $i))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $l (i32.lt_s (local.get $i) (local.get $n))))))"#,
    ))
    .unwrap();
    let h = CompiledModule::from_bytes(&wat_bytes(
        r#"(module (type $s (struct (field i32)))
          (import "B" "f" (func $f (param i32)))
          (func (export "outer") (param $n i32) (result i32) (local $r (ref null $s))
            (local.set $r (struct.new $s (i32.const 4242)))
            (call $f (local.get $n))
            (struct.get $s 0 (local.get $r))))"#,
    ))
    .unwrap();
    for osr in [false, true] {
        let mut s = osr_repro_store(osr);
        let ig = s.instantiate(Arc::clone(&g), &Imports::new()).unwrap();
        let mut imp = Imports::new();
        imp.add_instance("G", &s, ig);
        let ib = s.instantiate(Arc::clone(&b), &imp).unwrap();
        let mut imp = Imports::new();
        imp.add_instance("B", &s, ib);
        let ih = s.instantiate(Arc::clone(&h), &imp).unwrap();
        let r = s.call(ih, "outer", &[Val::I32(5_000_000)]);
        assert_eq!(r, Ok(vec![Val::I32(4242)]));
        if osr {
            assert!(s.osr_entries() >= 1, "expected OSR during GC stress");
        }
    }
}
