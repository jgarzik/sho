//! Core IR value types and function signatures shared by the JS compiler and
//! direct x86-64-v3 Cranelift code generator (`clif_ir` / `clif_emit`).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WasmType {
    I32 = 0x7F,
    I64 = 0x7E,
    F64 = 0x7C,
}

/// Byte width of native x86-64 target pointers.
pub const PTR_SIZE: u32 = 8;

impl WasmType {
    /// Target pointer type on x86-64.
    pub const PTR: Self = Self::I64;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncSig {
    pub params: Vec<WasmType>,
    pub results: Vec<WasmType>,
}

pub use crate::clif_ir::{ClifFunc, ClifModule, ClifOp, CodeChunk, FuncBody, WasmModuleBuilder};
