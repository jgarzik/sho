//! Direct structured IR (`ClifOp`, `ClifFunc`, `ClifModule`) recorded by
//! [`FuncBody`] and [`WasmModuleBuilder`] on native x86-64 builds.
//!
//! Avoids encoding/decoding/validating intermediate WebAssembly binary bytes
//! while reusing 100% of the JS compiler's lowering passes unchanged. Every
//! `ClifModule` is `Send + Sync + 'static` so Tier-2 background optimization
//! compiles directly from `Arc<ClifModule>`.

use crate::rt_abi::RtFn;
use crate::wasm_emit::{FuncSig, WasmType};

/// Chunk of recorded instructions swapped in/out for generator basic blocks.
pub type CodeChunk = Vec<ClifOp>;

/// Single structured stack-machine operation lowered directly to Cranelift IR
/// by [`crate::clif_emit`].
#[derive(Clone, Debug)]
pub enum ClifOp {
    BlockVoid,
    LoopVoid,
    IfVoid,
    IfI32,
    IfI64,
    IfF64,
    Else,
    End,
    Br(u32),
    BrIf(u32),
    BrTable(Box<[u32]>, u32),
    Return,
    CallImport(u32),
    CallDefined(u32),
    CallIndirect(u32),
    Drop,
    Select,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    I32Load(u32),
    I32Load8S(u32),
    I32Load8U(u32),
    I32Load16S(u32),
    I32Load16U(u32),
    I64Load(u32),
    F32Load(u32),
    F64Load(u32),
    I32Store(u32),
    I32Store8(u32),
    I32Store16(u32),
    I64Store(u32),
    F32Store(u32),
    F64Store(u32),
    I32Const(i32),
    I64Const(i64),
    F64Const(u64),
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtU,
    I32GtU,
    I32LeU,
    I32GeU,
    I32Clz,
    I32Add,
    I32Sub,
    I32Mul,
    I32DivU,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,
    I64Add,
    I64Sub,
    I64Mul,
    I64RemS,
    I64And,
    I64Or,
    I64Shl,
    I64ShrU,
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,
    F64Abs,
    F64Neg,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Sqrt,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    I32WrapI64,
    I64ExtendI32S,
    I64ExtendI32U,
    F64ConvertI64S,
    I64TruncF64S,
    F32DemoteF64,
    F64PromoteF32,
    I64ReinterpretF64,
    F64ReinterpretI64,
}

/// One compiled JS function body ready for direct Cranelift lowering.
#[derive(Clone, Debug)]
pub struct ClifFunc {
    pub export_name: String,
    pub type_idx: u32,
    pub locals: Vec<WasmType>,
    pub ops: Vec<ClifOp>,
}

/// Complete self-contained module IR (`Send + Sync + 'static`) lowered directly
/// to x86-64-v3 machine code via Cranelift (Tier-1 baseline and Tier-2 speed).
#[derive(Clone, Debug)]
pub struct ClifModule {
    pub types: Vec<FuncSig>,
    pub imports: Vec<(RtFn, u32)>,
    pub funcs: Vec<ClifFunc>,
}

impl ClifModule {
    /// Total number of [`ClifOp`] instructions across all defined functions.
    pub fn total_ops(&self) -> usize {
        self.funcs.iter().map(|f| f.ops.len()).sum()
    }

    /// Encodes a deterministic structural fingerprint of this module (including
    /// baked `Runtime` ABI offsets and `RtFn` symbol names) for content-addressed
    /// [`shoken::CodeCache`] keys.
    pub fn encode_fingerprint(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.total_ops() * 4);
        out.extend_from_slice(b"CLIF2");
        // Hash ABI offsets baked directly by `clif_emit` outside `ClifOp` immediates.
        for off in [
            crate::gc::RT_OFF_FUNC_TABLE_PTR,
            crate::gc::RT_OFF_IC_TABLE_PTR,
            crate::gc::RT_OFF_FAST_CALL_DISABLED,
            crate::gc::RT_OFF_CALL_DEPTH,
            crate::gc::RT_OFF_GLOBAL_OBJ,
            crate::gc::RT_OFF_PROTO_EPOCH,
            crate::gc::RT_OFF_SCRIPT_FAST_OK_PTR,
            crate::gc::RT_OFF_GLOBAL_LEX_PTR,
        ] {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&(self.types.len() as u32).to_le_bytes());
        for t in &self.types {
            out.extend_from_slice(&(t.params.len() as u32).to_le_bytes());
            for &p in &t.params {
                out.push(p as u8);
            }
            out.extend_from_slice(&(t.results.len() as u32).to_le_bytes());
            for &r in &t.results {
                out.push(r as u8);
            }
        }
        out.extend_from_slice(&(self.imports.len() as u32).to_le_bytes());
        for &(rt_fn, ti) in &self.imports {
            let name = rt_fn.name().as_bytes();
            out.extend_from_slice(&(rt_fn as u16).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(&ti.to_le_bytes());
        }
        out.extend_from_slice(&(self.funcs.len() as u32).to_le_bytes());
        for f in &self.funcs {
            out.push(u8::from(!f.export_name.is_empty()));
            out.extend_from_slice(&f.type_idx.to_le_bytes());
            out.extend_from_slice(&(f.locals.len() as u32).to_le_bytes());
            for &l in &f.locals {
                out.push(l as u8);
            }
            out.extend_from_slice(&(f.ops.len() as u32).to_le_bytes());
            for op in &f.ops {
                encode_clif_op(op, &mut out);
            }
        }
        out
    }
}

fn encode_clif_op(op: &ClifOp, out: &mut Vec<u8>) {
    match op {
        ClifOp::BlockVoid => out.push(0),
        ClifOp::LoopVoid => out.push(1),
        ClifOp::IfVoid => out.push(2),
        ClifOp::IfI32 => out.push(3),
        ClifOp::IfI64 => out.push(4),
        ClifOp::IfF64 => out.push(5),
        ClifOp::Else => out.push(6),
        ClifOp::End => out.push(7),
        ClifOp::Br(d) => {
            out.push(8);
            out.extend_from_slice(&d.to_le_bytes());
        }
        ClifOp::BrIf(d) => {
            out.push(9);
            out.extend_from_slice(&d.to_le_bytes());
        }
        ClifOp::BrTable(ts, def) => {
            out.push(10);
            out.extend_from_slice(&(ts.len() as u32).to_le_bytes());
            for &t in ts {
                out.extend_from_slice(&t.to_le_bytes());
            }
            out.extend_from_slice(&def.to_le_bytes());
        }
        ClifOp::Return => out.push(11),
        ClifOp::CallImport(i) => {
            out.push(12);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::CallDefined(i) => {
            out.push(13);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::CallIndirect(i) => {
            out.push(14);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::Drop => out.push(15),
        ClifOp::Select => out.push(16),
        ClifOp::LocalGet(i) => {
            out.push(17);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::LocalSet(i) => {
            out.push(18);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::LocalTee(i) => {
            out.push(19);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ClifOp::I32Load(o) => {
            out.push(20);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Load8S(o) => {
            out.push(21);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Load8U(o) => {
            out.push(22);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Load16S(o) => {
            out.push(23);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Load16U(o) => {
            out.push(24);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I64Load(o) => {
            out.push(25);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::F32Load(o) => {
            out.push(26);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::F64Load(o) => {
            out.push(27);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Store(o) => {
            out.push(28);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Store8(o) => {
            out.push(29);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Store16(o) => {
            out.push(30);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I64Store(o) => {
            out.push(31);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::F32Store(o) => {
            out.push(32);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::F64Store(o) => {
            out.push(33);
            out.extend_from_slice(&o.to_le_bytes());
        }
        ClifOp::I32Const(v) => {
            out.push(34);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ClifOp::I64Const(v) => {
            out.push(35);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ClifOp::F64Const(v) => {
            out.push(36);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ClifOp::I32Eqz => out.push(37),
        ClifOp::I32Eq => out.push(38),
        ClifOp::I32Ne => out.push(39),
        ClifOp::I32LtU => out.push(40),
        ClifOp::I32GtU => out.push(41),
        ClifOp::I32LeU => out.push(42),
        ClifOp::I32GeU => out.push(43),
        ClifOp::I32Clz => out.push(44),
        ClifOp::I32Add => out.push(45),
        ClifOp::I32Sub => out.push(46),
        ClifOp::I32Mul => out.push(47),
        ClifOp::I32DivU => out.push(48),
        ClifOp::I32And => out.push(49),
        ClifOp::I32Or => out.push(50),
        ClifOp::I32Xor => out.push(51),
        ClifOp::I32Shl => out.push(52),
        ClifOp::I32ShrS => out.push(53),
        ClifOp::I32ShrU => out.push(54),
        ClifOp::I64Eq => out.push(55),
        ClifOp::I64Ne => out.push(56),
        ClifOp::I64LtS => out.push(57),
        ClifOp::I64LtU => out.push(58),
        ClifOp::I64GtS => out.push(59),
        ClifOp::I64GtU => out.push(60),
        ClifOp::I64LeS => out.push(61),
        ClifOp::I64LeU => out.push(62),
        ClifOp::I64GeS => out.push(63),
        ClifOp::I64GeU => out.push(64),
        ClifOp::I64Add => out.push(65),
        ClifOp::I64Sub => out.push(66),
        ClifOp::I64Mul => out.push(67),
        ClifOp::I64RemS => out.push(68),
        ClifOp::I64And => out.push(69),
        ClifOp::I64Or => out.push(70),
        ClifOp::I64Shl => out.push(71),
        ClifOp::I64ShrU => out.push(72),
        ClifOp::F64Eq => out.push(73),
        ClifOp::F64Ne => out.push(74),
        ClifOp::F64Lt => out.push(75),
        ClifOp::F64Gt => out.push(76),
        ClifOp::F64Le => out.push(77),
        ClifOp::F64Ge => out.push(78),
        ClifOp::F64Abs => out.push(79),
        ClifOp::F64Neg => out.push(80),
        ClifOp::F64Ceil => out.push(81),
        ClifOp::F64Floor => out.push(82),
        ClifOp::F64Trunc => out.push(83),
        ClifOp::F64Sqrt => out.push(84),
        ClifOp::F64Add => out.push(85),
        ClifOp::F64Sub => out.push(86),
        ClifOp::F64Mul => out.push(87),
        ClifOp::F64Div => out.push(88),
        ClifOp::F64Min => out.push(89),
        ClifOp::F64Max => out.push(90),
        ClifOp::I32WrapI64 => out.push(91),
        ClifOp::I64ExtendI32S => out.push(92),
        ClifOp::I64ExtendI32U => out.push(93),
        ClifOp::F64ConvertI64S => out.push(94),
        ClifOp::I64TruncF64S => out.push(95),
        ClifOp::F32DemoteF64 => out.push(96),
        ClifOp::F64PromoteF32 => out.push(97),
        ClifOp::I64ReinterpretF64 => out.push(98),
        ClifOp::F64ReinterpretI64 => out.push(99),
    }
}

/// Mutable instruction stream builder for a single function body.
pub struct FuncBody {
    pub(crate) locals: Vec<WasmType>,
    pub(crate) ops: Vec<ClifOp>,
    call_inval_locals: Vec<(u32, bool)>,
    var_inval_locals: Vec<(u32, u32, bool)>,
}

impl FuncBody {
    pub fn new() -> Self {
        Self {
            locals: Vec::new(),
            ops: Vec::with_capacity(128),
            call_inval_locals: Vec::new(),
            var_inval_locals: Vec::new(),
        }
    }

    pub fn save_inval_marks(&self) -> (usize, usize) {
        (self.call_inval_locals.len(), self.var_inval_locals.len())
    }

    pub fn restore_inval_marks(&mut self, marks: (usize, usize)) {
        self.call_inval_locals.truncate(marks.0);
        self.var_inval_locals.truncate(marks.1);
    }

    pub fn register_call_inval(&mut self, cache_loc: u32) {
        self.call_inval_locals.push((cache_loc, false));
    }

    pub fn register_call_inval_ptr(&mut self, cache_loc: u32) {
        self.call_inval_locals.push((cache_loc, true));
    }

    pub fn register_var_inval(&mut self, var_loc: u32, cache_loc: u32) {
        self.var_inval_locals.push((var_loc, cache_loc, false));
    }

    pub fn register_var_inval_ptr(&mut self, var_loc: u32, cache_loc: u32) {
        self.var_inval_locals.push((var_loc, cache_loc, true));
    }

    #[inline]
    fn emit_zero_local(&mut self, loc: u32, is_ptr: bool) {
        if is_ptr {
            self.ops.push(ClifOp::I64Const(0));
        } else {
            self.ops.push(ClifOp::I32Const(0));
        }
        self.ops.push(ClifOp::LocalSet(loc));
    }

    #[inline]
    fn emit_call_invalidations(&mut self) {
        let len = self.call_inval_locals.len();
        for i in 0..len {
            let (loc, is_ptr) = self.call_inval_locals[i];
            self.emit_zero_local(loc, is_ptr);
        }
    }

    #[inline]
    fn emit_var_invalidations(&mut self, idx: u32) {
        let len = self.var_inval_locals.len();
        for i in 0..len {
            let (var_loc, cache_loc, is_ptr) = self.var_inval_locals[i];
            if var_loc == idx {
                self.emit_zero_local(cache_loc, is_ptr);
            }
        }
    }

    pub fn add_local(&mut self, param_count: u32, ty: WasmType) -> u32 {
        let idx = param_count + self.locals.len() as u32;
        self.locals.push(ty);
        idx
    }

    pub fn append_raw(&mut self, chunk: &[ClifOp]) {
        self.ops.extend_from_slice(chunk);
    }

    pub fn swap_code(&mut self, other: &mut CodeChunk) {
        std::mem::swap(&mut self.ops, other);
    }

    pub fn prepend_prologue(prologue: FuncBody, body: FuncBody) -> FuncBody {
        let mut ops = Vec::with_capacity(prologue.ops.len() + body.ops.len());
        ops.extend(prologue.ops);
        ops.extend(body.ops);
        FuncBody {
            locals: body.locals,
            ops,
            call_inval_locals: Vec::new(),
            var_inval_locals: Vec::new(),
        }
    }

    #[inline]
    pub fn block_void(&mut self) {
        self.ops.push(ClifOp::BlockVoid);
    }

    #[inline]
    pub fn loop_void(&mut self) {
        self.ops.push(ClifOp::LoopVoid);
    }

    #[inline]
    pub fn if_void(&mut self) {
        self.ops.push(ClifOp::IfVoid);
    }

    #[inline]
    pub fn if_i32(&mut self) {
        self.ops.push(ClifOp::IfI32);
    }

    #[inline]
    pub fn if_i64(&mut self) {
        self.ops.push(ClifOp::IfI64);
    }

    #[inline]
    pub fn if_f64(&mut self) {
        self.ops.push(ClifOp::IfF64);
    }

    #[inline]
    pub fn else_op(&mut self) {
        self.ops.push(ClifOp::Else);
    }

    #[inline]
    pub fn end(&mut self) {
        self.ops.push(ClifOp::End);
    }

    #[inline]
    pub fn br(&mut self, depth: u32) {
        self.ops.push(ClifOp::Br(depth));
    }

    #[inline]
    pub fn br_if(&mut self, depth: u32) {
        self.ops.push(ClifOp::BrIf(depth));
    }

    #[inline]
    pub fn br_table(&mut self, targets: &[u32], default: u32) {
        self.ops.push(ClifOp::BrTable(
            targets.to_vec().into_boxed_slice(),
            default,
        ));
    }

    #[inline]
    pub fn return_op(&mut self) {
        self.ops.push(ClifOp::Return);
    }

    #[inline]
    pub fn call(&mut self, func_idx: u32) {
        self.ops.push(ClifOp::CallImport(func_idx));
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    #[inline]
    pub fn call_no_inval(&mut self, func_idx: u32) {
        self.ops.push(ClifOp::CallImport(func_idx));
    }

    #[inline]
    pub fn call_defined(&mut self, defined_idx: usize) {
        self.ops.push(ClifOp::CallDefined(defined_idx as u32));
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    #[inline]
    pub fn call_indirect(&mut self, type_idx: u32, _table_idx: u32) {
        self.ops.push(ClifOp::CallIndirect(type_idx));
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    #[inline]
    pub fn drop_op(&mut self) {
        self.ops.push(ClifOp::Drop);
    }

    #[inline]
    pub fn select(&mut self) {
        self.ops.push(ClifOp::Select);
    }

    #[inline]
    pub fn local_get(&mut self, idx: u32) {
        self.ops.push(ClifOp::LocalGet(idx));
    }

    #[inline]
    pub fn local_set(&mut self, idx: u32) {
        self.ops.push(ClifOp::LocalSet(idx));
        if !self.var_inval_locals.is_empty() {
            self.emit_var_invalidations(idx);
        }
    }

    #[inline]
    pub fn local_tee(&mut self, idx: u32) {
        self.ops.push(ClifOp::LocalTee(idx));
        if !self.var_inval_locals.is_empty() {
            self.emit_var_invalidations(idx);
        }
    }

    #[inline]
    pub fn i32_load(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Load(offset));
    }

    #[inline]
    pub fn i32_load8_s(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Load8S(offset));
    }

    #[inline]
    pub fn i32_load8_u(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Load8U(offset));
    }

    #[inline]
    pub fn i32_load16_s(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Load16S(offset));
    }

    #[inline]
    pub fn i32_load16_u(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Load16U(offset));
    }

    #[inline]
    pub fn i64_load(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I64Load(offset));
    }

    #[inline]
    pub fn f32_load(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::F32Load(offset));
    }

    #[inline]
    pub fn f64_load(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::F64Load(offset));
    }

    #[inline]
    pub fn i32_store(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Store(offset));
    }

    #[inline]
    pub fn i32_store8(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Store8(offset));
    }

    #[inline]
    pub fn i32_store16(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I32Store16(offset));
    }

    #[inline]
    pub fn i64_store(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::I64Store(offset));
    }

    #[inline]
    pub fn f32_store(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::F32Store(offset));
    }

    #[inline]
    pub fn f64_store(&mut self, _align: u32, offset: u32) {
        self.ops.push(ClifOp::F64Store(offset));
    }

    #[inline]
    pub fn i32_const(&mut self, v: i32) {
        self.ops.push(ClifOp::I32Const(v));
    }

    #[inline]
    pub fn i64_const(&mut self, v: i64) {
        self.ops.push(ClifOp::I64Const(v));
    }

    #[inline]
    pub fn f64_const(&mut self, v: f64) {
        self.ops.push(ClifOp::F64Const(v.to_bits()));
    }

    #[inline]
    pub fn i32_eqz(&mut self) {
        self.ops.push(ClifOp::I32Eqz);
    }

    #[inline]
    pub fn i32_eq(&mut self) {
        self.ops.push(ClifOp::I32Eq);
    }

    #[inline]
    pub fn i32_ne(&mut self) {
        self.ops.push(ClifOp::I32Ne);
    }

    #[inline]
    pub fn i32_lt_u(&mut self) {
        self.ops.push(ClifOp::I32LtU);
    }

    #[inline]
    pub fn i32_gt_u(&mut self) {
        self.ops.push(ClifOp::I32GtU);
    }

    #[inline]
    pub fn i32_le_u(&mut self) {
        self.ops.push(ClifOp::I32LeU);
    }

    #[inline]
    pub fn i32_ge_u(&mut self) {
        self.ops.push(ClifOp::I32GeU);
    }

    #[inline]
    pub fn i32_clz(&mut self) {
        self.ops.push(ClifOp::I32Clz);
    }

    #[inline]
    pub fn i32_add(&mut self) {
        self.ops.push(ClifOp::I32Add);
    }

    #[inline]
    pub fn i32_sub(&mut self) {
        self.ops.push(ClifOp::I32Sub);
    }

    #[inline]
    pub fn i32_mul(&mut self) {
        self.ops.push(ClifOp::I32Mul);
    }

    #[inline]
    pub fn i32_div_u(&mut self) {
        self.ops.push(ClifOp::I32DivU);
    }

    #[inline]
    pub fn i32_and(&mut self) {
        self.ops.push(ClifOp::I32And);
    }

    #[inline]
    pub fn i32_or(&mut self) {
        self.ops.push(ClifOp::I32Or);
    }

    #[inline]
    pub fn i32_xor(&mut self) {
        self.ops.push(ClifOp::I32Xor);
    }

    #[inline]
    pub fn i32_shl(&mut self) {
        self.ops.push(ClifOp::I32Shl);
    }

    #[inline]
    pub fn i32_shr_s(&mut self) {
        self.ops.push(ClifOp::I32ShrS);
    }

    #[inline]
    pub fn i32_shr_u(&mut self) {
        self.ops.push(ClifOp::I32ShrU);
    }

    #[inline]
    pub fn i64_eq(&mut self) {
        self.ops.push(ClifOp::I64Eq);
    }

    #[inline]
    pub fn i64_ne(&mut self) {
        self.ops.push(ClifOp::I64Ne);
    }

    #[inline]
    pub fn i64_lt_s(&mut self) {
        self.ops.push(ClifOp::I64LtS);
    }

    #[inline]
    pub fn i64_lt_u(&mut self) {
        self.ops.push(ClifOp::I64LtU);
    }

    #[inline]
    pub fn i64_gt_s(&mut self) {
        self.ops.push(ClifOp::I64GtS);
    }

    #[inline]
    pub fn i64_gt_u(&mut self) {
        self.ops.push(ClifOp::I64GtU);
    }

    #[inline]
    pub fn i64_le_s(&mut self) {
        self.ops.push(ClifOp::I64LeS);
    }

    #[inline]
    pub fn i64_le_u(&mut self) {
        self.ops.push(ClifOp::I64LeU);
    }

    #[inline]
    pub fn i64_ge_s(&mut self) {
        self.ops.push(ClifOp::I64GeS);
    }

    #[inline]
    pub fn i64_ge_u(&mut self) {
        self.ops.push(ClifOp::I64GeU);
    }

    #[inline]
    pub fn i64_add(&mut self) {
        self.ops.push(ClifOp::I64Add);
    }

    #[inline]
    pub fn i64_sub(&mut self) {
        self.ops.push(ClifOp::I64Sub);
    }

    #[inline]
    pub fn i64_mul(&mut self) {
        self.ops.push(ClifOp::I64Mul);
    }

    #[inline]
    pub fn i64_rem_s(&mut self) {
        self.ops.push(ClifOp::I64RemS);
    }

    #[inline]
    pub fn i64_and(&mut self) {
        self.ops.push(ClifOp::I64And);
    }

    #[inline]
    pub fn i64_or(&mut self) {
        self.ops.push(ClifOp::I64Or);
    }

    #[inline]
    pub fn i64_shl(&mut self) {
        self.ops.push(ClifOp::I64Shl);
    }

    #[inline]
    pub fn i64_shr_u(&mut self) {
        self.ops.push(ClifOp::I64ShrU);
    }

    #[inline]
    pub fn i32_wrap_i64(&mut self) {
        self.ops.push(ClifOp::I32WrapI64);
    }

    #[inline]
    pub fn i64_extend_i32_s(&mut self) {
        self.ops.push(ClifOp::I64ExtendI32S);
    }

    #[inline]
    pub fn i64_extend_i32_u(&mut self) {
        self.ops.push(ClifOp::I64ExtendI32U);
    }

    #[inline]
    pub fn f64_convert_i64_s(&mut self) {
        self.ops.push(ClifOp::F64ConvertI64S);
    }

    #[inline]
    pub fn f64_eq(&mut self) {
        self.ops.push(ClifOp::F64Eq);
    }

    #[inline]
    pub fn f64_ne(&mut self) {
        self.ops.push(ClifOp::F64Ne);
    }

    #[inline]
    pub fn f64_lt(&mut self) {
        self.ops.push(ClifOp::F64Lt);
    }

    #[inline]
    pub fn f64_gt(&mut self) {
        self.ops.push(ClifOp::F64Gt);
    }

    #[inline]
    pub fn f64_le(&mut self) {
        self.ops.push(ClifOp::F64Le);
    }

    #[inline]
    pub fn f64_ge(&mut self) {
        self.ops.push(ClifOp::F64Ge);
    }

    #[inline]
    pub fn f64_abs(&mut self) {
        self.ops.push(ClifOp::F64Abs);
    }

    #[inline]
    pub fn f64_neg(&mut self) {
        self.ops.push(ClifOp::F64Neg);
    }

    #[inline]
    pub fn f64_ceil(&mut self) {
        self.ops.push(ClifOp::F64Ceil);
    }

    #[inline]
    pub fn f64_floor(&mut self) {
        self.ops.push(ClifOp::F64Floor);
    }

    #[inline]
    pub fn f64_trunc(&mut self) {
        self.ops.push(ClifOp::F64Trunc);
    }

    #[inline]
    pub fn f64_sqrt(&mut self) {
        self.ops.push(ClifOp::F64Sqrt);
    }

    #[inline]
    pub fn f64_add(&mut self) {
        self.ops.push(ClifOp::F64Add);
    }

    #[inline]
    pub fn f64_sub(&mut self) {
        self.ops.push(ClifOp::F64Sub);
    }

    #[inline]
    pub fn f64_mul(&mut self) {
        self.ops.push(ClifOp::F64Mul);
    }

    #[inline]
    pub fn f64_div(&mut self) {
        self.ops.push(ClifOp::F64Div);
    }

    #[inline]
    pub fn f64_min(&mut self) {
        self.ops.push(ClifOp::F64Min);
    }

    #[inline]
    pub fn f64_max(&mut self) {
        self.ops.push(ClifOp::F64Max);
    }

    #[inline]
    pub fn i64_reinterpret_f64(&mut self) {
        self.ops.push(ClifOp::I64ReinterpretF64);
    }

    #[inline]
    pub fn f64_reinterpret_i64(&mut self) {
        self.ops.push(ClifOp::F64ReinterpretI64);
    }

    #[inline]
    pub fn i64_trunc_f64_s(&mut self) {
        self.ops.push(ClifOp::I64TruncF64S);
    }

    #[inline]
    pub fn f32_demote_f64(&mut self) {
        self.ops.push(ClifOp::F32DemoteF64);
    }

    #[inline]
    pub fn f64_promote_f32(&mut self) {
        self.ops.push(ClifOp::F64PromoteF32);
    }

    // -----------------------------------------------------------------------
    // 64-bit native pointer-width helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub fn ptr_const(&mut self, v: usize) {
        self.i64_const(v as i64);
    }

    #[inline]
    pub fn ptr_load(&mut self, offset: u32) {
        self.i64_load(3, offset);
    }

    #[inline]
    pub fn ptr_store(&mut self, offset: u32) {
        self.i64_store(3, offset);
    }

    #[inline]
    pub fn ptr_add(&mut self) {
        self.i64_add();
    }

    #[inline]
    pub fn ptr_sub(&mut self) {
        self.i64_sub();
    }

    #[inline]
    pub fn ptr_wrap_u32(&mut self) {
        self.i32_wrap_i64();
    }

    #[inline]
    pub fn ptr_shr_u32(&mut self, shift: u32) {
        if shift != 0 {
            self.i64_const(shift as i64);
            self.i64_shr_u();
        }
        self.i32_wrap_i64();
    }

    #[inline]
    pub fn ptr_extend_u32(&mut self) {
        self.i64_extend_i32_u();
    }

    #[inline]
    pub fn ptr_shl_u32(&mut self, shift: u32) {
        self.i64_extend_i32_u();
        if shift != 0 {
            self.i64_const(shift as i64);
            self.i64_shl();
        }
    }

    #[inline]
    pub fn ptr_shl(&mut self, shift: u32) {
        if shift != 0 {
            self.i64_const(shift as i64);
            self.i64_shl();
        }
    }

    #[inline]
    pub fn ptr_is_non_null(&mut self) {
        self.i64_const(0);
        self.i64_ne();
    }

    #[inline]
    pub fn ptr_is_null(&mut self) {
        self.i64_const(0);
        self.i64_eq();
    }

    #[inline]
    pub fn ptr_lt_u(&mut self) {
        self.i64_lt_u();
    }
}

impl Default for FuncBody {
    fn default() -> Self {
        Self::new()
    }
}

/// Native module IR builder accumulating signatures, runtime helper imports,
/// and defined [`ClifFunc`] bodies for direct Cranelift compilation.
pub struct WasmModuleBuilder {
    types: Vec<FuncSig>,
    import_funcs: Vec<(RtFn, u32)>,
    defined_funcs: Vec<(String, u32, Option<FuncBody>)>,
}

impl WasmModuleBuilder {
    pub fn new() -> Self {
        Self {
            types: Vec::new(),
            import_funcs: Vec::new(),
            defined_funcs: Vec::new(),
        }
    }

    pub fn enable_table_import(&mut self) {}

    pub fn intern_type(&mut self, sig: FuncSig) -> u32 {
        if let Some(idx) = self.types.iter().position(|t| t == &sig) {
            return idx as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(sig);
        idx
    }

    pub fn import_rt(&mut self, rt_fn: RtFn) -> u32 {
        if let Some(idx) = self.import_funcs.iter().position(|&(r, _)| r == rt_fn) {
            return idx as u32;
        }
        let type_idx = self.intern_type(rt_fn.func_sig());
        let idx = self.import_funcs.len() as u32;
        self.import_funcs.push((rt_fn, type_idx));
        idx
    }

    pub fn export_count(&self) -> u32 {
        self.defined_funcs
            .iter()
            .filter(|(name, _, _)| !name.is_empty())
            .count() as u32
    }

    pub fn reserve_defined_func(&mut self, export_name: String, type_idx: u32) -> usize {
        let idx = self.defined_funcs.len();
        self.defined_funcs.push((export_name, type_idx, None));
        idx
    }

    pub fn set_defined_func_body(&mut self, idx: usize, body: FuncBody) {
        self.defined_funcs[idx].2 = Some(body);
    }

    pub fn finish_clif(self) -> ClifModule {
        let funcs = self
            .defined_funcs
            .into_iter()
            .map(|(export_name, type_idx, body)| {
                let body = body.expect("defined function body set");
                ClifFunc {
                    export_name,
                    type_idx,
                    locals: body.locals,
                    ops: body.ops,
                }
            })
            .collect();
        ClifModule {
            types: self.types,
            imports: self.import_funcs,
            funcs,
        }
    }
}

impl Default for WasmModuleBuilder {
    fn default() -> Self {
        Self::new()
    }
}
