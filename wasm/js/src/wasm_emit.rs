//! Compact pure-Rust WebAssembly binary encoder used by the JS-to-WASM
//! compiler inside `wasm/js`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WasmType {
    I32 = 0x7F,
    I64 = 0x7E,
    F64 = 0x7C,
}

/// Byte width of target pointers (`4` on `wasm32` or `precompile`, `8` on native x86-64).
#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub const PTR_SIZE: u32 = 4;
/// Byte width of target pointers (`4` on `wasm32` or `precompile`, `8` on native x86-64).
#[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
pub const PTR_SIZE: u32 = 8;

impl WasmType {
    /// Target pointer type (`I32` on `wasm32`/`precompile`, `I64` on native x86-64).
    #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
    pub const PTR: Self = Self::I32;
    /// Target pointer type (`I32` on `wasm32`/`precompile`, `I64` on native x86-64).
    #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
    pub const PTR: Self = Self::I64;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncSig {
    pub params: Vec<WasmType>,
    pub results: Vec<WasmType>,
}

#[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
pub use crate::clif_ir::{ClifFunc, ClifModule, ClifOp, CodeChunk, FuncBody, WasmModuleBuilder};

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub type CodeChunk = Vec<u8>;

/// Mutable instruction stream builder for a single WebAssembly function body.
#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub struct FuncBody {
    locals: Vec<WasmType>,
    code: Vec<u8>,
    /// Patch sites `(code_offset, defined_func_idx)` for module-internal calls
    /// resolved once the final import count (`base_func_idx`) is known in `finish()`.
    defined_call_patches: Vec<(usize, u32)>,
    /// Active property-CSE cache locals `(local_idx, is_ptr)` automatically zeroed after every `call*`.
    call_inval_locals: Vec<(u32, bool)>,
    /// Active `(var_local, cache_local, is_ptr)` tuples automatically zeroed on
    /// `local_set`/`local_tee` of `var_local`.
    var_inval_locals: Vec<(u32, u32, bool)>,
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
impl FuncBody {
    pub fn new() -> Self {
        Self {
            locals: Vec::new(),
            code: Vec::with_capacity(256),
            defined_call_patches: Vec::new(),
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
            self.ptr_const(0);
        } else {
            self.op(0x41);
            push_sleb32(&mut self.code, 0);
        }
        self.op(0x21);
        push_uleb32(&mut self.code, loc);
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

    /// Allocates a fresh WASM local variable of `ty` (index = `param_count + local_offset`).
    pub fn add_local(&mut self, param_count: u32, ty: WasmType) -> u32 {
        let idx = param_count + self.locals.len() as u32;
        self.locals.push(ty);
        idx
    }

    #[inline]
    pub fn op(&mut self, b: u8) {
        self.code.push(b);
    }

    pub fn append_raw(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    pub fn swap_code(&mut self, other: &mut Vec<u8>) {
        debug_assert!(
            self.defined_call_patches.is_empty(),
            "swap_code must not be used on a FuncBody with defined_call_patches"
        );
        std::mem::swap(&mut self.code, other);
    }

    /// Prepends `prologue`'s instructions before `body`'s instructions while
    /// keeping `body`'s full local declarations and shifting `body`'s
    /// `defined_call_patches` offsets by `prologue.code.len()`.
    pub fn prepend_prologue(prologue: FuncBody, body: FuncBody) -> FuncBody {
        let shift = prologue.code.len();
        let mut code = Vec::with_capacity(shift + body.code.len());
        code.extend_from_slice(&prologue.code);
        code.extend_from_slice(&body.code);
        let mut patches = Vec::with_capacity(
            prologue.defined_call_patches.len() + body.defined_call_patches.len(),
        );
        patches.extend_from_slice(&prologue.defined_call_patches);
        for (off, def_idx) in body.defined_call_patches {
            patches.push((off + shift, def_idx));
        }
        FuncBody {
            locals: body.locals,
            code,
            defined_call_patches: patches,
            call_inval_locals: Vec::new(),
            var_inval_locals: Vec::new(),
        }
    }

    pub fn block_void(&mut self) {
        self.op(0x02);
        self.op(0x40);
    }

    pub fn loop_void(&mut self) {
        self.op(0x03);
        self.op(0x40);
    }

    pub fn if_void(&mut self) {
        self.op(0x04);
        self.op(0x40);
    }

    pub fn if_i32(&mut self) {
        self.op(0x04);
        self.op(WasmType::I32 as u8);
    }

    pub fn if_i64(&mut self) {
        self.op(0x04);
        self.op(WasmType::I64 as u8);
    }

    pub fn else_op(&mut self) {
        self.op(0x05);
    }

    pub fn end(&mut self) {
        self.op(0x0B);
    }

    pub fn br(&mut self, depth: u32) {
        self.op(0x0C);
        push_uleb32(&mut self.code, depth);
    }

    pub fn br_if(&mut self, depth: u32) {
        self.op(0x0D);
        push_uleb32(&mut self.code, depth);
    }

    pub fn br_table(&mut self, targets: &[u32], default: u32) {
        self.op(0x0E);
        push_uleb32(&mut self.code, targets.len() as u32);
        for &t in targets {
            push_uleb32(&mut self.code, t);
        }
        push_uleb32(&mut self.code, default);
    }

    pub fn return_op(&mut self) {
        self.op(0x0F);
    }

    pub fn call(&mut self, func_idx: u32) {
        self.op(0x10);
        push_uleb32(&mut self.code, func_idx);
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    /// Calls a pure-leaf runtime helper (e.g. generational write barrier or
    /// stack-overflow trap) that cannot trigger GC or mutate object shapes/slots,
    /// avoiding redundant PropCSE cache invalidation stores.
    pub fn call_no_inval(&mut self, func_idx: u32) {
        self.op(0x10);
        push_uleb32(&mut self.code, func_idx);
    }

    /// Calls a module-defined function (`defined_idx` returned by
    /// `WasmModuleBuilder::reserve_defined_func`), patched with the final
    /// `import_count + defined_idx` when the module is finalized.
    pub fn call_defined(&mut self, defined_idx: usize) {
        self.op(0x10);
        let patch_off = self.code.len();
        self.defined_call_patches
            .push((patch_off, defined_idx as u32));
        // Reserve 5-byte fixed-width padded ULEB32 placeholder.
        self.code.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x00]);
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    pub fn call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        self.op(0x11);
        push_uleb32(&mut self.code, type_idx);
        push_uleb32(&mut self.code, table_idx);
        if !self.call_inval_locals.is_empty() {
            self.emit_call_invalidations();
        }
    }

    pub fn drop_op(&mut self) {
        self.op(0x1A);
    }

    pub fn select(&mut self) {
        self.op(0x1B);
    }

    pub fn local_get(&mut self, idx: u32) {
        self.op(0x20);
        push_uleb32(&mut self.code, idx);
    }

    pub fn local_set(&mut self, idx: u32) {
        self.op(0x21);
        push_uleb32(&mut self.code, idx);
        if !self.var_inval_locals.is_empty() {
            self.emit_var_invalidations(idx);
        }
    }

    pub fn local_tee(&mut self, idx: u32) {
        self.op(0x22);
        push_uleb32(&mut self.code, idx);
        if !self.var_inval_locals.is_empty() {
            self.emit_var_invalidations(idx);
        }
    }

    pub fn i32_load(&mut self, align: u32, offset: u32) {
        self.op(0x28);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_load8_s(&mut self, align: u32, offset: u32) {
        self.op(0x2C);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_load8_u(&mut self, align: u32, offset: u32) {
        self.op(0x2D);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_load16_s(&mut self, align: u32, offset: u32) {
        self.op(0x2E);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_load16_u(&mut self, align: u32, offset: u32) {
        self.op(0x2F);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i64_load(&mut self, align: u32, offset: u32) {
        self.op(0x29);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn f32_load(&mut self, align: u32, offset: u32) {
        self.op(0x2A);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn f64_load(&mut self, align: u32, offset: u32) {
        self.op(0x2B);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_store(&mut self, align: u32, offset: u32) {
        self.op(0x36);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_store8(&mut self, align: u32, offset: u32) {
        self.op(0x3A);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_store16(&mut self, align: u32, offset: u32) {
        self.op(0x3B);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i64_store(&mut self, align: u32, offset: u32) {
        self.op(0x37);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn f32_store(&mut self, align: u32, offset: u32) {
        self.op(0x38);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn f64_store(&mut self, align: u32, offset: u32) {
        self.op(0x39);
        push_uleb32(&mut self.code, align);
        push_uleb32(&mut self.code, offset);
    }

    pub fn i32_const(&mut self, v: i32) {
        self.op(0x41);
        push_sleb32(&mut self.code, v);
    }

    pub fn i64_const(&mut self, v: i64) {
        self.op(0x42);
        push_sleb64(&mut self.code, v);
    }

    pub fn f64_const(&mut self, v: f64) {
        self.op(0x44);
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    pub fn i32_eqz(&mut self) {
        self.op(0x45);
    }

    pub fn i32_eq(&mut self) {
        self.op(0x46);
    }

    pub fn i32_ne(&mut self) {
        self.op(0x47);
    }

    pub fn i32_lt_u(&mut self) {
        self.op(0x49);
    }

    pub fn i32_gt_u(&mut self) {
        self.op(0x4B);
    }

    pub fn i32_le_u(&mut self) {
        self.op(0x4D);
    }

    pub fn i32_ge_u(&mut self) {
        self.op(0x4F);
    }

    pub fn i32_add(&mut self) {
        self.op(0x6A);
    }

    pub fn i32_clz(&mut self) {
        self.op(0x67);
    }

    pub fn i32_sub(&mut self) {
        self.op(0x6B);
    }

    pub fn i32_and(&mut self) {
        self.op(0x71);
    }

    pub fn i32_or(&mut self) {
        self.op(0x72);
    }

    pub fn i32_mul(&mut self) {
        self.op(0x6C);
    }

    pub fn i32_div_u(&mut self) {
        self.op(0x6E);
    }

    pub fn i32_xor(&mut self) {
        self.op(0x73);
    }

    pub fn i32_shl(&mut self) {
        self.op(0x74);
    }

    pub fn i32_shr_s(&mut self) {
        self.op(0x75);
    }

    pub fn i32_shr_u(&mut self) {
        self.op(0x76);
    }

    pub fn i64_eq(&mut self) {
        self.op(0x51);
    }

    pub fn i64_ne(&mut self) {
        self.op(0x52);
    }

    pub fn i64_lt_s(&mut self) {
        self.op(0x53);
    }

    pub fn i64_lt_u(&mut self) {
        self.op(0x54);
    }

    pub fn i64_gt_s(&mut self) {
        self.op(0x55);
    }

    pub fn i64_gt_u(&mut self) {
        self.op(0x56);
    }

    pub fn i64_le_s(&mut self) {
        self.op(0x57);
    }

    pub fn i64_le_u(&mut self) {
        self.op(0x58);
    }

    pub fn i64_ge_s(&mut self) {
        self.op(0x59);
    }

    pub fn i64_ge_u(&mut self) {
        self.op(0x5A);
    }

    pub fn i64_add(&mut self) {
        self.op(0x7C);
    }

    pub fn i64_sub(&mut self) {
        self.op(0x7D);
    }

    pub fn i64_mul(&mut self) {
        self.op(0x7E);
    }

    pub fn i64_and(&mut self) {
        self.op(0x83);
    }

    pub fn i64_or(&mut self) {
        self.op(0x84);
    }

    pub fn i64_shl(&mut self) {
        self.op(0x86);
    }

    pub fn i64_shr_u(&mut self) {
        self.op(0x88);
    }

    pub fn i32_wrap_i64(&mut self) {
        self.op(0xA7);
    }

    pub fn i64_extend_i32_s(&mut self) {
        self.op(0xAC);
    }

    pub fn i64_extend_i32_u(&mut self) {
        self.op(0xAD);
    }

    pub fn f64_convert_i64_s(&mut self) {
        self.op(0xB9);
    }

    pub fn f64_eq(&mut self) {
        self.op(0x61);
    }

    pub fn f64_ne(&mut self) {
        self.op(0x62);
    }

    pub fn f64_lt(&mut self) {
        self.op(0x63);
    }

    pub fn f64_gt(&mut self) {
        self.op(0x64);
    }

    pub fn f64_le(&mut self) {
        self.op(0x65);
    }

    pub fn f64_ge(&mut self) {
        self.op(0x66);
    }

    pub fn f64_abs(&mut self) {
        self.op(0x99);
    }

    pub fn f64_neg(&mut self) {
        self.op(0x9A);
    }

    pub fn f64_ceil(&mut self) {
        self.op(0x9B);
    }

    pub fn f64_floor(&mut self) {
        self.op(0x9C);
    }

    pub fn f64_trunc(&mut self) {
        self.op(0x9D);
    }

    pub fn f64_sqrt(&mut self) {
        self.op(0x9F);
    }

    pub fn f64_add(&mut self) {
        self.op(0xA0);
    }

    pub fn f64_sub(&mut self) {
        self.op(0xA1);
    }

    pub fn f64_mul(&mut self) {
        self.op(0xA2);
    }

    pub fn f64_min(&mut self) {
        self.op(0xA4);
    }

    pub fn f64_max(&mut self) {
        self.op(0xA5);
    }

    pub fn if_f64(&mut self) {
        self.op(0x04);
        self.op(0x7C);
    }

    pub fn i64_rem_s(&mut self) {
        self.op(0x81);
    }

    pub fn i64_reinterpret_f64(&mut self) {
        self.op(0xBD);
    }

    pub fn f64_reinterpret_i64(&mut self) {
        self.op(0xBF);
    }

    pub fn f64_div(&mut self) {
        self.op(0xA3);
    }

    pub fn i64_trunc_f64_s(&mut self) {
        self.op(0xB0);
    }

    pub fn f32_demote_f64(&mut self) {
        self.op(0xB6);
    }

    pub fn f64_promote_f32(&mut self) {
        self.op(0xBB);
    }

    // -----------------------------------------------------------------------
    // Pointer-width helpers (`i32` on `wasm32`, `i64` on native x86-64)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn ptr_const(&mut self, v: usize) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_const(v as i32);
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_const(v as i64);
    }

    #[inline]
    pub fn ptr_load(&mut self, offset: u32) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_load(2, offset);
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_load(3, offset);
    }

    #[inline]
    pub fn ptr_store(&mut self, offset: u32) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_store(2, offset);
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_store(3, offset);
    }

    #[inline]
    pub fn ptr_add(&mut self) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_add();
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_add();
    }

    #[inline]
    pub fn ptr_sub(&mut self) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_sub();
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_sub();
    }

    /// Wraps a `WasmType::PTR` delta/offset on top of the stack to `u32`/`i32`.
    #[inline]
    pub fn ptr_wrap_u32(&mut self) {
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i32_wrap_i64();
    }

    /// Shifts a `WasmType::PTR` byte delta right by `shift` and narrows to `u32`/`i32`.
    #[inline]
    pub fn ptr_shr_u32(&mut self, shift: u32) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        {
            if shift != 0 {
                self.i32_const(shift as i32);
                self.i32_shr_u();
            }
        }
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        {
            if shift != 0 {
                self.i64_const(shift as i64);
                self.i64_shr_u();
            }
            self.i32_wrap_i64();
        }
    }

    /// Zero-extends a `u32` on top of the stack to `WasmType::PTR`.
    #[inline]
    pub fn ptr_extend_u32(&mut self) {
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_extend_i32_u();
    }

    /// Zero-extends a `u32` on top of the stack to `WasmType::PTR` and shifts left by `shift`.
    #[inline]
    pub fn ptr_shl_u32(&mut self, shift: u32) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        {
            if shift != 0 {
                self.i32_const(shift as i32);
                self.i32_shl();
            }
        }
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        {
            self.i64_extend_i32_u();
            if shift != 0 {
                self.i64_const(shift as i64);
                self.i64_shl();
            }
        }
    }

    /// Shifts a `WasmType::PTR` value left by `shift`.
    #[inline]
    pub fn ptr_shl(&mut self, shift: u32) {
        if shift == 0 {
            return;
        }
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        {
            self.i32_const(shift as i32);
            self.i32_shl();
        }
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        {
            self.i64_const(shift as i64);
            self.i64_shl();
        }
    }

    /// Converts a `WasmType::PTR` value to an `i32` boolean (`1` if non-null, `0` if null).
    #[inline]
    pub fn ptr_is_non_null(&mut self) {
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        {
            self.i64_const(0);
            self.i64_ne();
        }
    }

    /// Converts a `WasmType::PTR` value to an `i32` boolean (`1` if null, `0` if non-null).
    #[inline]
    pub fn ptr_is_null(&mut self) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_eqz();
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        {
            self.i64_const(0);
            self.i64_eq();
        }
    }

    /// Unsigned `<` comparison between two `WasmType::PTR` values, pushing `i32`.
    #[inline]
    pub fn ptr_lt_u(&mut self) {
        #[cfg(any(target_arch = "wasm32", feature = "precompile"))]
        self.i32_lt_u();
        #[cfg(not(any(target_arch = "wasm32", feature = "precompile")))]
        self.i64_lt_u();
    }

    pub fn encode_with_base(&self, base_func_idx: u32) -> Vec<u8> {
        // Compress contiguous local types into (count, type) runs.
        let mut runs: Vec<(u32, WasmType)> = Vec::new();
        for &ty in &self.locals {
            if let Some(last) = runs.last_mut()
                && last.1 == ty
            {
                last.0 += 1;
            } else {
                runs.push((1, ty));
            }
        }
        let mut body = Vec::with_capacity(self.code.len() + 16);
        push_uleb32(&mut body, runs.len() as u32);
        for (count, ty) in runs {
            push_uleb32(&mut body, count);
            body.push(ty as u8);
        }
        let code_start = body.len();
        body.extend_from_slice(&self.code);
        for &(patch_off, def_idx) in &self.defined_call_patches {
            let abs_idx = base_func_idx + def_idx;
            let dst = &mut body[code_start + patch_off..code_start + patch_off + 5];
            dst[0] = ((abs_idx & 0x7F) as u8) | 0x80;
            dst[1] = (((abs_idx >> 7) & 0x7F) as u8) | 0x80;
            dst[2] = (((abs_idx >> 14) & 0x7F) as u8) | 0x80;
            dst[3] = (((abs_idx >> 21) & 0x7F) as u8) | 0x80;
            dst[4] = ((abs_idx >> 28) & 0x0F) as u8;
        }
        body.push(0x0B); // function `end`
        body
    }
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
impl Default for FuncBody {
    fn default() -> Self {
        Self::new()
    }
}

/// WebAssembly binary module builder linking against `"env"` (caller's exports).
#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub struct WasmModuleBuilder {
    types: Vec<FuncSig>,
    import_funcs: Vec<(String, u32)>, // (name, type_idx)
    defined_funcs: Vec<(String, u32, Option<FuncBody>)>, // (export_name, type_idx, body)
    import_table: bool,
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
impl WasmModuleBuilder {
    pub fn new() -> Self {
        Self {
            types: Vec::new(),
            import_funcs: Vec::new(),
            defined_funcs: Vec::new(),
            import_table: false,
        }
    }

    /// Requests importing `"env"."__indirect_function_table"` (table 0) so
    /// compiled JS functions can emit inline `call_indirect` fast paths.
    pub fn enable_table_import(&mut self) {
        self.import_table = true;
    }

    pub fn intern_type(&mut self, sig: FuncSig) -> u32 {
        if let Some(idx) = self.types.iter().position(|t| t == &sig) {
            return idx as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(sig);
        idx
    }

    pub fn import_rt(&mut self, rt_fn: crate::rt_abi::RtFn) -> u32 {
        self.import_func(rt_fn.name(), rt_fn.func_sig())
    }

    /// Imports `"env".<name>` with `sig`, returning its WASM function index.
    pub fn import_func(&mut self, name: &str, sig: FuncSig) -> u32 {
        if let Some(idx) = self.import_funcs.iter().position(|(n, _)| n == name) {
            return idx as u32;
        }
        let type_idx = self.intern_type(sig);
        let idx = self.import_funcs.len() as u32;
        self.import_funcs.push((name.to_owned(), type_idx));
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

    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4096);
        // Magic + version 1
        out.extend_from_slice(b"\0asm\x01\x00\x00\x00");

        // Section 1: Type
        let mut sec = Vec::new();
        push_uleb32(&mut sec, self.types.len() as u32);
        for sig in &self.types {
            sec.push(0x60);
            push_uleb32(&mut sec, sig.params.len() as u32);
            for &p in &sig.params {
                sec.push(p as u8);
            }
            push_uleb32(&mut sec, sig.results.len() as u32);
            for &r in &sig.results {
                sec.push(r as u8);
            }
        }
        push_section(&mut out, 1, &sec);

        // Section 2: Import (memory + optional indirect table + imported runtime helpers)
        sec.clear();
        let extra_imports = 1 + usize::from(self.import_table);
        push_uleb32(&mut sec, (extra_imports + self.import_funcs.len()) as u32);
        // Import `"env"."memory"` with min = 1 page, unbounded max (matches caller linear memory)
        push_str(&mut sec, "env");
        push_str(&mut sec, "memory");
        sec.push(0x02); // memory import
        sec.push(0x00); // flags: min only
        push_uleb32(&mut sec, 1);
        if self.import_table {
            // Import `"env"."__indirect_function_table"` with min = 0, unbounded max (funcref = 0x70)
            push_str(&mut sec, "env");
            push_str(&mut sec, "__indirect_function_table");
            sec.push(0x01); // table import
            sec.push(0x70); // funcref
            sec.push(0x00); // flags: min only
            push_uleb32(&mut sec, 0);
        }
        for (name, type_idx) in &self.import_funcs {
            push_str(&mut sec, "env");
            push_str(&mut sec, name);
            sec.push(0x00); // func import
            push_uleb32(&mut sec, *type_idx);
        }
        push_section(&mut out, 2, &sec);

        // Section 3: Function
        sec.clear();
        push_uleb32(&mut sec, self.defined_funcs.len() as u32);
        for (_, type_idx, _) in &self.defined_funcs {
            push_uleb32(&mut sec, *type_idx);
        }
        push_section(&mut out, 3, &sec);

        // Section 7: Export (skip internal non-exported helpers with empty name)
        sec.clear();
        let base_func_idx = self.import_funcs.len() as u32;
        let export_count = self
            .defined_funcs
            .iter()
            .filter(|(name, _, _)| !name.is_empty())
            .count() as u32;
        push_uleb32(&mut sec, export_count);
        for (i, (name, _, _)) in self.defined_funcs.iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            push_str(&mut sec, name);
            sec.push(0x00); // func export
            push_uleb32(&mut sec, base_func_idx + i as u32);
        }
        push_section(&mut out, 7, &sec);

        // Section 10: Code
        sec.clear();
        push_uleb32(&mut sec, self.defined_funcs.len() as u32);
        for (_, _, body) in &self.defined_funcs {
            let encoded = body
                .as_ref()
                .expect("defined function body set")
                .encode_with_base(base_func_idx);
            push_uleb32(&mut sec, encoded.len() as u32);
            sec.extend_from_slice(&encoded);
        }
        push_section(&mut out, 10, &sec);

        out
    }
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
impl Default for WasmModuleBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_uleb32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub fn push_uleb32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub fn push_sleb32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

#[cfg(any(target_arch = "wasm32", feature = "precompile"))]
pub fn push_sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}
