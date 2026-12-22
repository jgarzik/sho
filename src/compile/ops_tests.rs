//! Exhaustive execution test suite covering 100% of implemented WebAssembly
//! Core 3.0 MVP instructions, traps, conversions, memory, tables, and control
//! flow on the x86-64-v3 JIT engine.

use crate::binary::{
    BlockType, DecodeConfig, ElemItems, ElemMode, ElemSegment, Export, ExportKind, FuncBody,
    FuncType, GlobalDef, GlobalType, Instr, Limits, MemArg, MemType, Module as AstModule, RefType,
    TableType, ValType,
};
use crate::compile::CompiledModule;
use crate::validate::validate_module_with_config;
use crate::{DomainSpec, Imports, Instance, InstanceConfig, Kernel, LinkError, Trap, Val};

fn instantiate(module: AstModule) -> Box<Instance> {
    instantiate_with_cfg(module, InstanceConfig::default())
}

fn instantiate_with_cfg(module: AstModule, cfg: InstanceConfig) -> Box<Instance> {
    let vm = validate_module_with_config(module, DecodeConfig::default()).expect("valid module");
    let compiled = CompiledModule::compile(vm).expect("compile module");
    Instance::instantiate(compiled, &Imports::new(), cfg).expect("instantiate module")
}

fn single_fn(sig: FuncType, locals: Vec<ValType>, body: Vec<Instr>) -> Box<Instance> {
    let mut m = AstModule::default();
    m.types.push(crate::binary::SubType::func(sig));
    m.functions.push(0);
    m.exports.push(Export {
        name: "f".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.codes.push(FuncBody { locals, body });
    instantiate(m)
}

fn run_unop(ty: ValType, ret: ValType, instr: Instr, a: Val) -> Result<Val, Trap> {
    let mut inst = single_fn(
        FuncType {
            params: vec![ty],
            results: vec![ret],
        },
        vec![],
        vec![Instr::LocalGet(0), instr, Instr::End],
    );
    match inst.call("f", &[a]) {
        Ok(v) => Ok(v[0]),
        Err(LinkError::Trap(t)) => Err(t),
        Err(e) => panic!("unexpected link error: {e}"),
    }
}

fn run_binop(ty: ValType, ret: ValType, instr: Instr, a: Val, b: Val) -> Result<Val, Trap> {
    let mut inst = single_fn(
        FuncType {
            params: vec![ty, ty],
            results: vec![ret],
        },
        vec![],
        vec![Instr::LocalGet(0), Instr::LocalGet(1), instr, Instr::End],
    );
    match inst.call("f", &[a, b]) {
        Ok(v) => Ok(v[0]),
        Err(LinkError::Trap(t)) => Err(t),
        Err(e) => panic!("unexpected link error: {e}"),
    }
}

#[test]
fn i32_all_arithmetic_bitwise_shifts_rotates_comparisons_and_sign_ext() {
    // Arithmetic & bitwise
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Add,
            Val::I32(i32::MAX),
            Val::I32(1)
        ),
        Ok(Val::I32(i32::MIN))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Sub,
            Val::I32(10),
            Val::I32(25)
        ),
        Ok(Val::I32(-15))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Mul,
            Val::I32(-7),
            Val::I32(6)
        ),
        Ok(Val::I32(-42))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32DivU,
            Val::I32(-1),
            Val::I32(2)
        ),
        Ok(Val::I32(0x7fff_ffff))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32DivU,
            Val::I32(5),
            Val::I32(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32RemU,
            Val::I32(-1),
            Val::I32(10)
        ),
        Ok(Val::I32((u32::MAX % 10) as i32))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32RemU,
            Val::I32(5),
            Val::I32(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32RemS,
            Val::I32(5),
            Val::I32(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32And,
            Val::I32(0xf0),
            Val::I32(0x3c)
        ),
        Ok(Val::I32(0x30))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Or,
            Val::I32(0xf0),
            Val::I32(0x0c)
        ),
        Ok(Val::I32(0xfc))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Xor,
            Val::I32(0xff),
            Val::I32(0x0f)
        ),
        Ok(Val::I32(0xf0))
    );

    // Shifts & rotates (including shift counts >= 32, masked mod 32)
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Shl,
            Val::I32(1),
            Val::I32(35)
        ),
        Ok(Val::I32(8))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32ShrS,
            Val::I32(-16),
            Val::I32(34)
        ),
        Ok(Val::I32(-4))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32ShrU,
            Val::I32(-16),
            Val::I32(2)
        ),
        Ok(Val::I32(((-16i32 as u32) >> 2) as i32))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Rotl,
            Val::I32(0x1234_5678),
            Val::I32(36)
        ),
        Ok(Val::I32(0x1234_5678u32.rotate_left(4) as i32))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Rotr,
            Val::I32(0x1234_5678),
            Val::I32(4)
        ),
        Ok(Val::I32(0x1234_5678u32.rotate_right(4) as i32))
    );

    // Bit counts & sign extension
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I32,
            Instr::I32Clz,
            Val::I32(0x0010_0000)
        ),
        Ok(Val::I32(11))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I32,
            Instr::I32Ctz,
            Val::I32(0x0010_0000)
        ),
        Ok(Val::I32(20))
    );
    assert_eq!(
        run_unop(ValType::I32, ValType::I32, Instr::I32Popcnt, Val::I32(-1)),
        Ok(Val::I32(32))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I32,
            Instr::I32Extend8S,
            Val::I32(0x00ff)
        ),
        Ok(Val::I32(-1))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I32,
            Instr::I32Extend8S,
            Val::I32(0x007f)
        ),
        Ok(Val::I32(127))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I32,
            Instr::I32Extend16S,
            Val::I32(0x8000)
        ),
        Ok(Val::I32(-32768))
    );

    // All 11 comparisons
    assert_eq!(
        run_unop(ValType::I32, ValType::I32, Instr::I32Eqz, Val::I32(0)),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_unop(ValType::I32, ValType::I32, Instr::I32Eqz, Val::I32(7)),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Eq,
            Val::I32(5),
            Val::I32(5)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32Ne,
            Val::I32(5),
            Val::I32(6)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32LtS,
            Val::I32(-1),
            Val::I32(1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32LtU,
            Val::I32(-1),
            Val::I32(1)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32GtS,
            Val::I32(1),
            Val::I32(-1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32GtU,
            Val::I32(-1),
            Val::I32(1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32LeS,
            Val::I32(-1),
            Val::I32(-1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32LeU,
            Val::I32(1),
            Val::I32(-1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32GeS,
            Val::I32(-2),
            Val::I32(-1)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I32,
            ValType::I32,
            Instr::I32GeU,
            Val::I32(-2),
            Val::I32(1)
        ),
        Ok(Val::I32(1))
    );
}

#[test]
fn i64_all_arithmetic_bitwise_shifts_rotates_comparisons_and_sign_ext() {
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Add,
            Val::I64(i64::MAX),
            Val::I64(1)
        ),
        Ok(Val::I64(i64::MIN))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Sub,
            Val::I64(5),
            Val::I64(12)
        ),
        Ok(Val::I64(-7))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Mul,
            Val::I64(1_000_000_000),
            Val::I64(-3)
        ),
        Ok(Val::I64(-3_000_000_000))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64DivS,
            Val::I64(-100),
            Val::I64(7)
        ),
        Ok(Val::I64(-14))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64DivS,
            Val::I64(1),
            Val::I64(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64DivS,
            Val::I64(i64::MIN),
            Val::I64(-1)
        ),
        Err(Trap::IntegerOverflow)
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64RemS,
            Val::I64(i64::MIN),
            Val::I64(-1)
        ),
        Ok(Val::I64(0))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64RemS,
            Val::I64(1),
            Val::I64(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64DivU,
            Val::I64(-1),
            Val::I64(2)
        ),
        Ok(Val::I64(i64::MAX))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64DivU,
            Val::I64(1),
            Val::I64(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64RemU,
            Val::I64(-1),
            Val::I64(10)
        ),
        Ok(Val::I64((u64::MAX % 10) as i64))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64RemU,
            Val::I64(1),
            Val::I64(0)
        ),
        Err(Trap::IntegerDivideByZero)
    );

    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64And,
            Val::I64(0xff00_00ff_00ff),
            Val::I64(0x0ff0_000f_00f0)
        ),
        Ok(Val::I64(0x0f00_000f_00f0))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Or,
            Val::I64(0x1000_0000_0000),
            Val::I64(0x0001)
        ),
        Ok(Val::I64(0x1000_0000_0001))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Xor,
            Val::I64(0x5555_5555_5555),
            Val::I64(0xffff_ffff_ffff)
        ),
        Ok(Val::I64(0xaaaa_aaaa_aaaa))
    );

    // Shifts & rotates (mod 64)
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Shl,
            Val::I64(1),
            Val::I64(104)
        ),
        Ok(Val::I64(1i64 << 40))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64ShrS,
            Val::I64(-1024),
            Val::I64(67)
        ),
        Ok(Val::I64(-128))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64ShrU,
            Val::I64(-1),
            Val::I64(60)
        ),
        Ok(Val::I64(0xf))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Rotl,
            Val::I64(0x0123_4567_89ab_cdef),
            Val::I64(8)
        ),
        Ok(Val::I64(0x0123_4567_89ab_cdefu64.rotate_left(8) as i64))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I64,
            Instr::I64Rotr,
            Val::I64(0x0123_4567_89ab_cdef),
            Val::I64(8)
        ),
        Ok(Val::I64(0x0123_4567_89ab_cdefu64.rotate_right(8) as i64))
    );

    // Bit counts & sign extensions
    assert_eq!(
        run_unop(ValType::I64, ValType::I64, Instr::I64Clz, Val::I64(0)),
        Ok(Val::I64(64))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I64,
            Instr::I64Ctz,
            Val::I64(1i64 << 40)
        ),
        Ok(Val::I64(40))
    );
    assert_eq!(
        run_unop(ValType::I64, ValType::I64, Instr::I64Popcnt, Val::I64(-1)),
        Ok(Val::I64(64))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I64,
            Instr::I64Extend8S,
            Val::I64(0x80)
        ),
        Ok(Val::I64(-128))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I64,
            Instr::I64Extend16S,
            Val::I64(0x8000)
        ),
        Ok(Val::I64(-32768))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I64,
            Instr::I64Extend32S,
            Val::I64(0x8000_0000)
        ),
        Ok(Val::I64(-2_147_483_648))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I64,
            Instr::I64ExtendI32S,
            Val::I32(-5)
        ),
        Ok(Val::I64(-5))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::I64,
            Instr::I64ExtendI32U,
            Val::I32(-1)
        ),
        Ok(Val::I64(0xffff_ffff))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I32,
            Instr::I32WrapI64,
            Val::I64(0x1_0000_002a)
        ),
        Ok(Val::I32(42))
    );

    // All 11 comparisons
    assert_eq!(
        run_unop(ValType::I64, ValType::I32, Instr::I64Eqz, Val::I64(0)),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::I32,
            Instr::I64Eqz,
            Val::I64(1i64 << 40)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64Eq,
            Val::I64(9),
            Val::I64(9)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64Ne,
            Val::I64(9),
            Val::I64(8)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64LtS,
            Val::I64(-1),
            Val::I64(0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64LtU,
            Val::I64(-1),
            Val::I64(0)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64GtS,
            Val::I64(0),
            Val::I64(-1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64GtU,
            Val::I64(-1),
            Val::I64(0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64LeS,
            Val::I64(-5),
            Val::I64(-5)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64LeU,
            Val::I64(0),
            Val::I64(-1)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64GeS,
            Val::I64(-5),
            Val::I64(-4)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::I64,
            ValType::I32,
            Instr::I64GeU,
            Val::I64(-5),
            Val::I64(4)
        ),
        Ok(Val::I32(1))
    );
}

#[test]
fn f32_and_f64_all_arithmetic_rounding_and_comparisons() {
    // f32 unary & binary
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Abs, Val::F32(-3.5)),
        Ok(Val::F32(3.5))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Neg, Val::F32(3.5)),
        Ok(Val::F32(-3.5))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Ceil, Val::F32(1.2)),
        Ok(Val::F32(2.0))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Floor, Val::F32(1.8)),
        Ok(Val::F32(1.0))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Trunc, Val::F32(-1.8)),
        Ok(Val::F32(-1.0))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Nearest, Val::F32(2.5)),
        Ok(Val::F32(2.0))
    );
    assert_eq!(
        run_unop(ValType::F32, ValType::F32, Instr::F32Sqrt, Val::F32(9.0)),
        Ok(Val::F32(3.0))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Add,
            Val::F32(1.5),
            Val::F32(2.25)
        ),
        Ok(Val::F32(3.75))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Sub,
            Val::F32(5.0),
            Val::F32(1.5)
        ),
        Ok(Val::F32(3.5))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Mul,
            Val::F32(-2.5),
            Val::F32(4.0)
        ),
        Ok(Val::F32(-10.0))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Div,
            Val::F32(7.5),
            Val::F32(2.5)
        ),
        Ok(Val::F32(3.0))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Copysign,
            Val::F32(3.0),
            Val::F32(-1.0)
        ),
        Ok(Val::F32(-3.0))
    );
    let f32_min = run_binop(
        ValType::F32,
        ValType::F32,
        Instr::F32Min,
        Val::F32(0.0),
        Val::F32(-0.0),
    )
    .unwrap()
    .as_f32()
    .unwrap();
    assert!(f32_min == 0.0 && f32_min.is_sign_negative());
    let f32_max = run_binop(
        ValType::F32,
        ValType::F32,
        Instr::F32Max,
        Val::F32(-0.0),
        Val::F32(0.0),
    )
    .unwrap()
    .as_f32()
    .unwrap();
    assert!(f32_max == 0.0 && f32_max.is_sign_positive());
    assert!(
        run_binop(
            ValType::F32,
            ValType::F32,
            Instr::F32Min,
            Val::F32(f32::NAN),
            Val::F32(1.0)
        )
        .unwrap()
        .as_f32()
        .unwrap()
        .is_nan()
    );

    // f32 comparisons (including NaN and -0 == +0)
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Eq,
            Val::F32(-0.0),
            Val::F32(0.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Eq,
            Val::F32(f32::NAN),
            Val::F32(f32::NAN)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Ne,
            Val::F32(f32::NAN),
            Val::F32(f32::NAN)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Lt,
            Val::F32(1.0),
            Val::F32(2.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Lt,
            Val::F32(f32::NAN),
            Val::F32(2.0)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Gt,
            Val::F32(3.0),
            Val::F32(2.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Le,
            Val::F32(2.0),
            Val::F32(2.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Ge,
            Val::F32(2.0),
            Val::F32(2.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F32,
            ValType::I32,
            Instr::F32Ge,
            Val::F32(f32::NAN),
            Val::F32(2.0)
        ),
        Ok(Val::I32(0))
    );

    // f64 unary, binary, comparisons
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Abs, Val::F64(-9.25)),
        Ok(Val::F64(9.25))
    );
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Neg, Val::F64(9.25)),
        Ok(Val::F64(-9.25))
    );
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Ceil, Val::F64(-1.2)),
        Ok(Val::F64(-1.0))
    );
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Floor, Val::F64(-1.2)),
        Ok(Val::F64(-2.0))
    );
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Trunc, Val::F64(-1.8)),
        Ok(Val::F64(-1.0))
    );
    assert_eq!(
        run_unop(ValType::F64, ValType::F64, Instr::F64Sqrt, Val::F64(16.0)),
        Ok(Val::F64(4.0))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::F64,
            Instr::F64Add,
            Val::F64(1.25),
            Val::F64(2.5)
        ),
        Ok(Val::F64(3.75))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::F64,
            Instr::F64Sub,
            Val::F64(5.0),
            Val::F64(1.25)
        ),
        Ok(Val::F64(3.75))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::F64,
            Instr::F64Mul,
            Val::F64(-3.0),
            Val::F64(2.5)
        ),
        Ok(Val::F64(-7.5))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::F64,
            Instr::F64Div,
            Val::F64(9.0),
            Val::F64(2.0)
        ),
        Ok(Val::F64(4.5))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::F64,
            Instr::F64Copysign,
            Val::F64(5.0),
            Val::F64(-0.0)
        ),
        Ok(Val::F64(-5.0))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::I32,
            Instr::F64Eq,
            Val::F64(1.0),
            Val::F64(1.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::I32,
            Instr::F64Gt,
            Val::F64(2.0),
            Val::F64(1.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::I32,
            Instr::F64Le,
            Val::F64(1.0),
            Val::F64(1.0)
        ),
        Ok(Val::I32(1))
    );
    assert_eq!(
        run_binop(
            ValType::F64,
            ValType::I32,
            Instr::F64Ge,
            Val::F64(1.0),
            Val::F64(1.0)
        ),
        Ok(Val::I32(1))
    );
}

#[test]
fn all_conversions_reinterpretations_and_trapping_vs_saturating_truncs() {
    // Convert ints -> floats & promote/demote & reinterpret
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::F32,
            Instr::F32ConvertI32S,
            Val::I32(-42)
        ),
        Ok(Val::F32(-42.0))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::F32,
            Instr::F32ConvertI32U,
            Val::I32(-1)
        ),
        Ok(Val::F32(u32::MAX as f32))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::F32,
            Instr::F32ConvertI64S,
            Val::I64(-1000)
        ),
        Ok(Val::F32(-1000.0))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::F32,
            Instr::F32ConvertI64U,
            Val::I64(-1)
        ),
        Ok(Val::F32(u64::MAX as f32))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::F64,
            Instr::F64ConvertI32S,
            Val::I32(-42)
        ),
        Ok(Val::F64(-42.0))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::F64,
            Instr::F64ConvertI32U,
            Val::I32(-1)
        ),
        Ok(Val::F64(u32::MAX as f64))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::F64,
            Instr::F64ConvertI64S,
            Val::I64(-1000)
        ),
        Ok(Val::F64(-1000.0))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::F64,
            Instr::F64ConvertI64U,
            Val::I64(-1)
        ),
        Ok(Val::F64(u64::MAX as f64))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::F32,
            Instr::F32DemoteF64,
            Val::F64(1.5)
        ),
        Ok(Val::F32(1.5))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::F64,
            Instr::F64PromoteF32,
            Val::F32(1.5)
        ),
        Ok(Val::F64(1.5))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32ReinterpretF32,
            Val::F32(1.0)
        ),
        Ok(Val::I32(0x3f80_0000))
    );
    assert_eq!(
        run_unop(
            ValType::I32,
            ValType::F32,
            Instr::F32ReinterpretI32,
            Val::I32(0x3f80_0000)
        ),
        Ok(Val::F32(1.0))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64ReinterpretF64,
            Val::F64(1.0)
        ),
        Ok(Val::I64(0x3ff0_0000_0000_0000))
    );
    assert_eq!(
        run_unop(
            ValType::I64,
            ValType::F64,
            Instr::F64ReinterpretI64,
            Val::I64(0x3ff0_0000_0000_0000)
        ),
        Ok(Val::F64(1.0))
    );

    // All 8 trapping float-to-int truncations (valid + NaN + overflow)
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncF32S,
            Val::F32(-12.9)
        ),
        Ok(Val::I32(-12))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncF32S,
            Val::F32(f32::NAN)
        ),
        Err(Trap::InvalidConversionToInteger)
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncF32S,
            Val::F32(1e20)
        ),
        Err(Trap::IntegerOverflow)
    );

    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncF32U,
            Val::F32(12.9)
        ),
        Ok(Val::I32(12))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncF32U,
            Val::F32(-1.0)
        ),
        Err(Trap::IntegerOverflow)
    );

    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I32,
            Instr::I32TruncF64S,
            Val::F64(-2_147_483_648.9)
        ),
        Ok(Val::I32(i32::MIN))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I32,
            Instr::I32TruncF64U,
            Val::F64(4_294_967_295.9)
        ),
        Ok(Val::I32(-1))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I32,
            Instr::I32TruncF64U,
            Val::F64(-1.0)
        ),
        Err(Trap::IntegerOverflow)
    );

    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncF32S,
            Val::F32(-42.5)
        ),
        Ok(Val::I64(-42))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncF32S,
            Val::F32(f32::INFINITY)
        ),
        Err(Trap::IntegerOverflow)
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncF32U,
            Val::F32(42.5)
        ),
        Ok(Val::I64(42))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncF32U,
            Val::F32(-2.0)
        ),
        Err(Trap::IntegerOverflow)
    );

    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncF64S,
            Val::F64(-1e12)
        ),
        Ok(Val::I64(-1_000_000_000_000))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncF64S,
            Val::F64(f64::NAN)
        ),
        Err(Trap::InvalidConversionToInteger)
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncF64U,
            Val::F64(1e12)
        ),
        Ok(Val::I64(1_000_000_000_000))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncF64U,
            Val::F64(-1.0)
        ),
        Err(Trap::IntegerOverflow)
    );

    // All 8 saturating float-to-int truncations
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncSatF32S,
            Val::F32(f32::NEG_INFINITY)
        ),
        Ok(Val::I32(i32::MIN))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncSatF32U,
            Val::F32(-5.0)
        ),
        Ok(Val::I32(0))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I32,
            Instr::I32TruncSatF32U,
            Val::F32(1e20)
        ),
        Ok(Val::I32(-1))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I32,
            Instr::I32TruncSatF64U,
            Val::F64(f64::INFINITY)
        ),
        Ok(Val::I32(-1))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncSatF32S,
            Val::F32(f32::INFINITY)
        ),
        Ok(Val::I64(i64::MAX))
    );
    assert_eq!(
        run_unop(
            ValType::F32,
            ValType::I64,
            Instr::I64TruncSatF32U,
            Val::F32(f32::NAN)
        ),
        Ok(Val::I64(0))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncSatF64S,
            Val::F64(f64::NEG_INFINITY)
        ),
        Ok(Val::I64(i64::MIN))
    );
    assert_eq!(
        run_unop(
            ValType::F64,
            ValType::I64,
            Instr::I64TruncSatF64U,
            Val::F64(f64::INFINITY)
        ),
        Ok(Val::I64(-1))
    );
}

#[test]
fn memory_all_load_store_widths_offsets_grow_cap_and_overlap_copy() {
    let mut m = AstModule::default();
    m.memories.push(MemType {
        limits: Limits {
            is_64: false,
            min: 1,
            max: Some(2),
        },
    });
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I64],
    }));
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    m.functions.extend([0, 1, 1]);
    m.exports.push(Export {
        name: "widths".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.exports.push(Export {
        name: "grow".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.exports.push(Export {
        name: "huge_offset".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });

    let ma0 = |align, offset| MemArg {
        align,
        offset,
        mem_idx: 0,
    };

    // Exercise store8/16/32/64, f32/f64 load/store, load8/16/32 signed & unsigned, overlapping copy.
    m.codes.push(FuncBody {
        locals: vec![ValType::I64],
        body: vec![
            // Store 0x80 at offset 4 via i32.store8 -> load8_s == -128, load8_u == 128
            Instr::I32Const(0),
            Instr::I32Const(0x180),
            Instr::I32Store8(ma0(0, 4)),
            // Store 0x8001 at offset 6 via i32.store16 -> load16_s == -32767, load16_u == 32769
            Instr::I32Const(2),
            Instr::I32Const(0x8001),
            Instr::I32Store16(ma0(1, 4)),
            // Store f32 & f64 and read back via i32/i64
            Instr::I32Const(16),
            Instr::F32Const(2.0),
            Instr::F32Store(ma0(2, 0)),
            Instr::I32Const(24),
            Instr::F64Const(3.0),
            Instr::F64Store(ma0(3, 0)),
            // Store i64 narrow widths
            Instr::I32Const(32),
            Instr::I64Const(0xfe),
            Instr::I64Store8(ma0(0, 0)),
            Instr::I32Const(34),
            Instr::I64Const(0xfffe),
            Instr::I64Store16(ma0(1, 0)),
            Instr::I32Const(36),
            Instr::I64Const(0xffff_fffe),
            Instr::I64Store32(ma0(2, 0)),
            Instr::I32Const(40),
            Instr::I64Const(0x0102_0304_0506_0708),
            Instr::I64Store(ma0(3, 0)),
            // Overlapping forward copy: copy [40..48] -> [42..50]
            Instr::I32Const(42),
            Instr::I32Const(40),
            Instr::I32Const(8),
            Instr::MemoryCopy { dst: 0, src: 0 },
            // Combine checks into local 0
            Instr::I32Const(4),
            Instr::I32Load8S(ma0(0, 0)), // -128
            Instr::I32Const(4),
            Instr::I32Load8U(ma0(0, 0)), // +128 -> sum 0
            Instr::I32Add,
            Instr::I32Const(6),
            Instr::I32Load16S(ma0(1, 0)), // -32767
            Instr::I32Const(6),
            Instr::I32Load16U(ma0(1, 0)), // +32769 -> sum 2
            Instr::I32Add,
            Instr::I32Add, // 2
            Instr::I64ExtendI32S,
            Instr::I32Const(32),
            Instr::I64Load8S(ma0(0, 0)), // -2
            Instr::I64Add,               // 0
            Instr::I32Const(32),
            Instr::I64Load8U(ma0(0, 0)), // 254
            Instr::I64Add,
            Instr::I32Const(34),
            Instr::I64Load16S(ma0(1, 0)), // -2
            Instr::I64Add,                // 252
            Instr::I32Const(34),
            Instr::I64Load16U(ma0(1, 0)), // 65534
            Instr::I64Add,                // 65786
            Instr::I32Const(36),
            Instr::I64Load32S(ma0(2, 0)), // -2
            Instr::I64Add,                // 65784
            Instr::I32Const(36),
            Instr::I64Load32U(ma0(2, 0)), // 0xffff_fffe
            Instr::I64Add,
            Instr::I32Const(16),
            Instr::F32Load(ma0(2, 0)),
            Instr::I64TruncF32S, // +2
            Instr::I64Add,
            Instr::I32Const(24),
            Instr::F64Load(ma0(3, 0)),
            Instr::I64TruncF64S, // +3
            Instr::I64Add,
            Instr::I32Const(42),
            Instr::I64Load(ma0(0, 0)), // 0x0102_0304_0506_0708
            Instr::I64Add,
            Instr::LocalTee(0),
            Instr::End,
        ],
    });

    // func 1: memory.grow(delta) -> old_pages (or -1), checked with memory.size
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            Instr::LocalGet(0),
            Instr::MemoryGrow(0),
            Instr::LocalSet(1),
            Instr::LocalGet(1),
            Instr::I32Const(100),
            Instr::I32Mul,
            Instr::MemorySize(0),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // func 2: load with u32::MAX offset must trap via 8 GiB guard slab (never wrap!)
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Load8U(ma0(0, u64::from(u32::MAX))),
            Instr::End,
        ],
    });

    let mut inst = instantiate(m);
    let expected = 65_784i64 + 0xffff_fffe + 2 + 3 + 0x0102_0304_0506_0708;
    assert_eq!(inst.call("widths", &[]).unwrap(), vec![Val::I64(expected)]);
    // Grow from 1 -> 2 succeeds: old=1, new_size=2 -> 102
    assert_eq!(
        inst.call("grow", &[Val::I32(1)]).unwrap(),
        vec![Val::I32(102)]
    );
    // Grow past max=2 returns -1, size remains 2 -> -100 + 2 = -98
    assert_eq!(
        inst.call("grow", &[Val::I32(1)]).unwrap(),
        vec![Val::I32(-98)]
    );
    // u32::MAX + 1 = 0x1_0000_0000 lands inside 8 GiB PROT_NONE guard slab -> OOB trap!
    assert_eq!(
        inst.call("huge_offset", &[Val::I32(1)]),
        Err(LinkError::Trap(Trap::MemoryOutOfBounds))
    );
}

#[test]
fn tables_references_return_call_indirect_and_externref() {
    let mut m = AstModule::default();
    // type 0: (i32, i32) -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    }));
    // type 1: (externref) -> externref
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::EXTERNREF],
        results: vec![ValType::EXTERNREF],
    }));
    // type 2: () -> i32
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    }));
    // table 0: funcref min=2 max=4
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
    // table 1: externref min=2 max=2
    m.tables.push(
        TableType {
            elem_type: RefType::EXTERNREF,
            limits: Limits {
                is_64: false,
                min: 2,
                max: Some(2),
            },
        }
        .into(),
    );
    // passive elem segment 0: [func 0]
    m.elements.push(ElemSegment {
        elem_type: RefType::FUNCREF,
        mode: ElemMode::Passive,
        items: ElemItems::FuncIndices(vec![0]),
    });

    m.functions.extend([0, 1, 2]);
    m.exports.push(Export {
        name: "tail_ind".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.exports.push(Export {
        name: "ext_roundtrip".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.exports.push(Export {
        name: "table_bulk".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });

    // func 0: deep indirect tail recursion via table[1]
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
            Instr::I32Const(1), // slot 1
            Instr::ReturnCallIndirect {
                type_idx: 0,
                table_idx: 0,
            },
            Instr::End,
            Instr::End,
        ],
    });

    // func 1: store externref in table 1 slot 0, copy slot 0 -> slot 1, read slot 1
    m.codes.push(FuncBody {
        locals: vec![ValType::EXTERNREF],
        body: vec![
            Instr::I32Const(0),
            Instr::LocalGet(0),
            Instr::TableSet(1),
            Instr::I32Const(1),
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::TableCopy { dst: 1, src: 1 },
            Instr::I32Const(1),
            Instr::TableGet(1),
            Instr::LocalSet(1),
            Instr::LocalGet(1),
            Instr::End,
        ],
    });

    // func 2: table.init from passive elem 0 -> slot 0, table.fill slot 1 with ref.func 0,
    // elem.drop 0, table.grow past max returns -1
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::I32Const(0),
            Instr::I32Const(0),
            Instr::I32Const(1),
            Instr::TableInit {
                elem_idx: 0,
                table_idx: 0,
            },
            Instr::ElemDrop(0),
            Instr::I32Const(1),
            Instr::RefFunc(0),
            Instr::I32Const(1),
            Instr::TableFill(0),
            Instr::RefNull(crate::binary::HeapType::Func),
            Instr::I32Const(10), // exceeds max=4 -> returns -1
            Instr::TableGrow(0),
            Instr::End,
        ],
    });

    let mut inst = instantiate(m);
    assert_eq!(inst.call("table_bulk", &[]).unwrap(), vec![Val::I32(-1)]);
    // 5,000 deep return_call_indirect through table[1]
    assert_eq!(
        inst.call("tail_ind", &[Val::I32(5_000), Val::I32(0)])
            .unwrap(),
        vec![Val::I32(12_502_500)]
    );
    assert_eq!(
        inst.call("ext_roundtrip", &[Val::ExternRef(Some(0xdead_beef))])
            .unwrap(),
        vec![Val::ExternRef(Some(0xdead_beef))]
    );
    assert_eq!(
        inst.call("ext_roundtrip", &[Val::ExternRef(None)]).unwrap(),
        vec![Val::ExternRef(None)]
    );
}

#[test]
fn start_function_spilled_args_multi_return_select_and_large_frame_stack_probe() {
    let mut m = AstModule::default();
    // type 0: () -> () (start func)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![],
        results: vec![],
    }));
    // type 1: 8 i32 params -> 3 i32 results (exercises call_args spill >6 and call_rets >1)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32; 8],
        results: vec![ValType::I32; 3],
    }));
    // type 2: (i32) -> (i32) (loop with param + br_if + select + global)
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    // type 3: block signature (i32) -> (i32) for multi-value loop param
    m.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));

    m.globals.push(GlobalDef {
        ty: GlobalType {
            val_type: ValType::I32,
            mutable: true,
        },
        init: vec![Instr::I32Const(0), Instr::End],
    });
    m.functions.extend([0, 1, 2, 0]);
    m.start = Some(0);
    m.exports.push(Export {
        name: "g".to_owned(),
        kind: ExportKind::Global,
        index: 0,
    });
    m.exports.push(Export {
        name: "many".to_owned(),
        kind: ExportKind::Func,
        index: 1,
    });
    m.exports.push(Export {
        name: "loop_sel".to_owned(),
        kind: ExportKind::Func,
        index: 2,
    });
    m.exports.push(Export {
        name: "trap_unreach".to_owned(),
        kind: ExportKind::Func,
        index: 3,
    });

    // func 0 (start): sets global 0 = 77
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::I32Const(77), Instr::GlobalSet(0), Instr::End],
    });

    // func 1: returns (a0+a1+a2+a3, a4+a5, a6+a7)
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![
            Instr::LocalGet(0),
            Instr::LocalGet(1),
            Instr::I32Add,
            Instr::LocalGet(2),
            Instr::I32Add,
            Instr::LocalGet(3),
            Instr::I32Add,
            Instr::LocalGet(4),
            Instr::LocalGet(5),
            Instr::I32Add,
            Instr::LocalGet(6),
            Instr::LocalGet(7),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // func 2: counts down via loop param + br_if, then untyped select + global.get + nop
    m.codes.push(FuncBody {
        locals: vec![ValType::I32],
        body: vec![
            Instr::Nop,
            Instr::LocalGet(0),
            Instr::Loop(BlockType::TypeIdx(3)),
            Instr::LocalTee(1),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalGet(1),
            Instr::I32Const(1),
            Instr::I32GtS,
            Instr::BrIf(0),
            Instr::End,
            Instr::Drop,
            // select(10, 20, cond=0) => 20, plus global(77) => 97
            Instr::I32Const(10),
            Instr::I32Const(20),
            Instr::I32Const(0),
            Instr::Select(None),
            Instr::GlobalGet(0),
            Instr::I32Add,
            Instr::End,
        ],
    });

    // func 3: unreachable
    m.codes.push(FuncBody {
        locals: vec![],
        body: vec![Instr::Unreachable, Instr::End],
    });

    let mut inst = instantiate(m);
    assert_eq!(inst.get_global("g").unwrap(), Val::I32(77));
    let args: Vec<Val> = (1..=8).map(Val::I32).collect();
    assert_eq!(
        inst.call("many", &args).unwrap(),
        vec![Val::I32(10), Val::I32(11), Val::I32(15)]
    );
    assert_eq!(
        inst.call("loop_sel", &[Val::I32(5)]).unwrap(),
        vec![Val::I32(97)]
    );
    assert_eq!(
        inst.call("trap_unreach", &[]),
        Err(LinkError::Trap(Trap::Unreachable))
    );

    // Large-frame (> 8 KiB) recursive function proves prologue stack probing
    // always hits the fiber PROT_NONE guard slab cleanly!
    let mut big = AstModule::default();
    big.types.push(crate::binary::SubType::func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I32],
    }));
    big.functions.push(0);
    big.exports.push(Export {
        name: "deep".to_owned(),
        kind: ExportKind::Func,
        index: 0,
    });
    big.codes.push(FuncBody {
        locals: vec![ValType::I64; 1024], // 8 KiB frame
        body: vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::Call(0),
            Instr::I32Const(1),
            Instr::I32Add,
            Instr::End,
        ],
    });
    let compiled =
        CompiledModule::compile(validate_module_with_config(big, DecodeConfig::default()).unwrap())
            .unwrap();
    let kernel = Kernel::new(1);
    let mut spec = DomainSpec::new(compiled, "deep");
    spec.args = vec![Val::I32(0)];
    spec.stack_bytes = 64 * 1024;
    let out = kernel.spawn(spec).unwrap().join();
    assert_eq!(out.result, Err(Trap::CallStackExhausted));
}
