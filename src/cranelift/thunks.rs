//! Hand-assembled 100% PIC x86-64-v3 trampolines bridging Cranelift `CallConv::Tail`
//! / `CallConv::PreserveAll` code with `shoken`'s baseline T1 calling convention.

use std::mem::offset_of;

use crate::binary::{FuncType, ValType};
use crate::compile::emit_import_stub;
use crate::runtime::{ResolvedFunc, RuntimeHelpers, StoreRuntime, VmCtx};
use crate::x64::{Asm, Cc, Reg, Xmm};

/// Baseline T1 scalar argument registers (first 6 parameters).
const T1_ARG_REGS: [Reg; 6] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];

/// Cranelift `CallConv::Tail` integer argument registers AFTER `rdi` (`vmctx`).
const CLIF_INT_REGS: [Reg; 5] = [Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];

/// Cranelift `CallConv::Tail` floating-point argument registers.
const CLIF_FLT_REGS: [Xmm; 8] = [
    Xmm::Xmm0,
    Xmm::Xmm1,
    Xmm::Xmm2,
    Xmm::Xmm3,
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
];

const ALL_XMM: [Xmm; 16] = [
    Xmm::Xmm0,
    Xmm::Xmm1,
    Xmm::Xmm2,
    Xmm::Xmm3,
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
    Xmm::Xmm8,
    Xmm::Xmm9,
    Xmm::Xmm10,
    Xmm::Xmm11,
    Xmm::Xmm12,
    Xmm::Xmm13,
    Xmm::Xmm14,
    Xmm::Xmm15,
];

const VMCTX: Reg = Reg::Rbx;
const MEM0: Reg = Reg::R12;
const FUEL: Reg = Reg::R13;

/// Returns `true` when `ft` fits entirely in Cranelift `CallConv::Tail`
/// registers (no stack arguments, single scalar/void return) so we can emit a
/// zero-spill register-only T1→Cranelift entry thunk.
pub(super) fn uses_fast_t1_to_clif_thunk(ft: &FuncType) -> bool {
    if ft.results.len() > 1 {
        return false;
    }
    if ft.results.first().is_some_and(|ty| {
        !matches!(
            ty,
            ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64
        )
    }) {
        return false;
    }
    let mut ints = 0usize;
    let mut flts = 0usize;
    for &ty in &ft.params {
        match ty {
            ValType::I32 | ValType::I64 => ints += 1,
            ValType::F32 | ValType::F64 => flts += 1,
            _ => return false,
        }
    }
    ints <= CLIF_INT_REGS.len() && flts <= CLIF_FLT_REGS.len()
}

/// Emits a 100% PIC Cranelift `CallConv::Tail` import dispatcher stub for
/// `import_idx` when `ft` satisfies [`uses_fast_t1_to_clif_thunk`] (no stack
/// arguments, at most one scalar result), bypassing Cranelift IR/egraph/regalloc2.
///
/// Fast path (Cranelift->Cranelift) is a 6-instruction zero-frame tail jump;
/// slow path handles T1 WASM callees (`clif_to_t1_tramp`) and host callbacks
/// (`helpers.call_host`). Returns `Some((bytes, clif_to_t1_patch_off))` on
/// success, or `None` when the signature or offset requires `build_import_stub_ir`.
pub(super) fn emit_clif_import_stub(import_idx: u32, ft: &FuncType) -> Option<(Vec<u8>, usize)> {
    if !uses_fast_t1_to_clif_thunk(ft) {
        return None;
    }
    let rf_size = std::mem::size_of::<ResolvedFunc>();
    let base_bytes = (import_idx as usize).checked_mul(rf_size)?;
    // Verify `base_off + any field offset` fits in `i32`.
    let _end = i32::try_from(base_bytes.checked_add(rf_size)?).ok()?;
    let base_off = base_bytes as i32;

    let mut asm = Asm::with_capacity(160);
    let slow_lbl = asm.label();
    let host_lbl = asm.label();
    let done_lbl = asm.label();

    // Fast path: Cranelift -> Cranelift tail jump (zero stack frame).
    // Entry: `rdi = vmctx`, `rsi..r9` = int args, `xmm0..xmm7` = float args,
    // `rsp % 16 == 8`.
    asm.load64(Reg::R10, Reg::Rdi, offset_of!(VmCtx, import_targets) as i32);
    asm.load64(
        Reg::Rax,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, clif_entry_ptr) as i32,
    );
    asm.test_rr64(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, slow_lbl);
    asm.load64(
        Reg::Rdi,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, vmctx) as i32,
    );
    asm.jmp_r(Reg::Rax);

    // Slow path: Cranelift -> T1 WASM or Host callback.
    // Entry `rsp % 16 == 8`. `push rbp` (0) + `push rbx` (8) + `push r12` (0)
    // yields 16-byte stack alignment (`rsp % 16 == 0`) for System V calls.
    asm.bind(slow_lbl);
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);
    asm.push(Reg::Rbx);
    asm.push(Reg::R12);
    asm.mov_rr64(Reg::Rbx, Reg::Rdi);
    if base_off == 0 {
        asm.mov_rr64(Reg::R12, Reg::R10);
    } else {
        asm.lea_mem(Reg::R12, Reg::R10, base_off);
    }

    // Spill register parameters into `store_rt.call_args[0..N]` (`ValSlot`s).
    if !ft.params.is_empty() {
        asm.load64(Reg::R10, Reg::Rbx, offset_of!(VmCtx, store_rt) as i32);
        asm.load64(
            Reg::R10,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        let mut int_idx = 0usize;
        let mut flt_idx = 0usize;
        for (param_idx, &ty) in ft.params.iter().enumerate() {
            let slot_off = (param_idx as i32) * VAL_SLOT_BYTES;
            match ty {
                ValType::I32 => {
                    // Zero-extend 32-bit arg (upper 32 bits in CallConv::Tail may be undef).
                    asm.mov_rr32(Reg::Rax, CLIF_INT_REGS[int_idx]);
                    asm.store64(Reg::R10, slot_off, Reg::Rax);
                    int_idx += 1;
                }
                ValType::I64 => {
                    asm.store64(Reg::R10, slot_off, CLIF_INT_REGS[int_idx]);
                    int_idx += 1;
                }
                ValType::F32 => {
                    asm.movd_rx(Reg::Rax, CLIF_FLT_REGS[flt_idx]);
                    asm.store64(Reg::R10, slot_off, Reg::Rax);
                    flt_idx += 1;
                }
                ValType::F64 => {
                    asm.movq_rx(Reg::Rax, CLIF_FLT_REGS[flt_idx]);
                    asm.store64(Reg::R10, slot_off, Reg::Rax);
                    flt_idx += 1;
                }
                _ => unreachable!("fast import stub only accepts i32/i64/f32/f64"),
            }
        }
    }

    // Branch on `callee_vmctx != 0` (T1 WASM) vs `0` (Host callback).
    asm.load64(Reg::Rdi, Reg::R12, offset_of!(ResolvedFunc, vmctx) as i32);
    asm.test_rr64(Reg::Rdi, Reg::Rdi);
    asm.jcc(Cc::E, host_lbl);

    // T1 WASM callee: `clif_to_t1_tramp(rdi = callee_vmctx, rsi = entry_ptr, rdx = mem0_base)`.
    asm.load64(
        Reg::Rsi,
        Reg::R12,
        offset_of!(ResolvedFunc, entry_ptr) as i32,
    );
    asm.load64(
        Reg::Rdx,
        Reg::R12,
        offset_of!(ResolvedFunc, mem0_base) as i32,
    );
    let clif_to_t1_patch_off = asm.call_rel32_placeholder();
    asm.jmp(done_lbl);

    // Host callback: `helpers.call_host(rdi = vmctx, esi = func_addr, rdx = prev_fp, rcx = ra, r8d = 1)`.
    asm.bind(host_lbl);
    asm.mov_rr64(Reg::Rdi, Reg::Rbx);
    asm.load32(
        Reg::Rsi,
        Reg::R12,
        offset_of!(ResolvedFunc, func_addr) as i32,
    );
    asm.load64(Reg::Rdx, Reg::Rbp, 0);
    asm.load64(Reg::Rcx, Reg::Rbp, 8);
    asm.mov_ri32(Reg::R8, 1);
    asm.load64(Reg::Rax, Reg::Rbx, offset_of!(VmCtx, helpers) as i32);
    asm.load64(
        Reg::Rax,
        Reg::Rax,
        offset_of!(RuntimeHelpers, call_host) as i32,
    );
    asm.call_r(Reg::Rax);

    // Reload scalar return value from `store_rt.call_rets[0]` (fresh load in case
    // re-entrant instantiation grew `Store::call_rets`).
    asm.bind(done_lbl);
    if let Some(&ret_ty) = ft.results.first() {
        asm.load64(Reg::R10, Reg::Rbx, offset_of!(VmCtx, store_rt) as i32);
        asm.load64(
            Reg::R10,
            Reg::R10,
            offset_of!(StoreRuntime, call_rets) as i32,
        );
        match ret_ty {
            ValType::I32 => asm.load32(Reg::Rax, Reg::R10, 0),
            ValType::I64 => asm.load64(Reg::Rax, Reg::R10, 0),
            ValType::F32 => {
                asm.load32(Reg::Rax, Reg::R10, 0);
                asm.movd_xr(Xmm::Xmm0, Reg::Rax);
            }
            ValType::F64 => {
                asm.load64(Reg::Rax, Reg::R10, 0);
                asm.movq_xr(Xmm::Xmm0, Reg::Rax);
            }
            _ => unreachable!("fast import stub only accepts scalar results"),
        }
    }

    asm.pop(Reg::R12);
    asm.pop(Reg::Rbx);
    asm.pop(Reg::Rbp);
    asm.ret();

    let bytes = asm
        .try_into_bytes()
        .expect("clif_import_stub has no unbound labels");
    Some((bytes, clif_to_t1_patch_off))
}

/// Emits a `CallConv::PreserveAll` helper trampoline called by Cranelift cold
/// blocks: `fn(rdi = vmctx)` calling `vmctx->helpers[helper_off](vmctx)` with
/// ZERO clobbered caller registers.
fn emit_preserve_all_helper_tramp(helper_off: i32) -> Vec<u8> {
    let mut asm = Asm::with_capacity(256);
    // Entry `rsp % 16 == 8`. Push rbp -> `rsp % 16 == 0`.
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);

    // Save all 9 SysV volatile GPRs (72 B) + 8 B alignment pad = 80 B (`rsp % 16 == 0`).
    let volatile_gprs = [
        Reg::Rax,
        Reg::Rcx,
        Reg::Rdx,
        Reg::Rsi,
        Reg::Rdi,
        Reg::R8,
        Reg::R9,
        Reg::R10,
        Reg::R11,
    ];
    for &r in &volatile_gprs {
        asm.push(r);
    }
    // 8 B alignment pad + 16 * 16 = 256 B XMM save area -> total 264 B (80 + 256 = 336, %16 == 0).
    asm.sub_ri64(Reg::Rsp, 8 + 16 * 16);
    for (i, &x) in ALL_XMM.iter().enumerate() {
        asm.movdqu_mx(Reg::Rsp, (i as i32) * 16, x);
    }

    // `rdi` still holds `vmctx`. Call `vmctx->helpers[helper_off](vmctx)`.
    asm.load64(Reg::Rax, Reg::Rdi, offset_of!(VmCtx, helpers) as i32);
    asm.load64(Reg::Rax, Reg::Rax, helper_off);
    asm.call_r(Reg::Rax);

    for (i, &x) in ALL_XMM.iter().enumerate() {
        asm.movdqu_xm(x, Reg::Rsp, (i as i32) * 16);
    }
    asm.add_ri64(Reg::Rsp, 8 + 16 * 16);
    for &r in volatile_gprs.iter().rev() {
        asm.pop(r);
    }
    asm.mov_rr64(Reg::Rsp, Reg::Rbp);
    asm.pop(Reg::Rbp);
    asm.ret();

    asm.try_finish()
        .expect("preserve_all_helper_tramp has no unbound labels")
        .to_vec()
}

/// Emits the shared `CallConv::PreserveAll` fuel-refill trampoline called by
/// exact-fuel Cranelift cold blocks: `fn(rdi = vmctx)` with ZERO clobbered registers.
pub(super) fn emit_fuel_tramp_clif() -> Vec<u8> {
    emit_preserve_all_helper_tramp(offset_of!(RuntimeHelpers, fuel_check) as i32)
}

/// Emits the shared `CallConv::PreserveAll` epoch-interrupt trampoline called by
/// epoch-preemption Cranelift cold blocks: `fn(rdi = vmctx)` with ZERO clobbered registers.
pub(super) fn emit_epoch_tramp_clif() -> Vec<u8> {
    emit_preserve_all_helper_tramp(offset_of!(RuntimeHelpers, epoch_check) as i32)
}

const VAL_SLOT_BYTES: i32 = std::mem::size_of::<crate::runtime::ValSlot>() as i32;
const _: () = assert!(VAL_SLOT_BYTES == 16);

/// Emits the shared `CallConv::SystemV` Cranelift→T1 bridge:
/// `extern "C" fn(rdi = callee_vmctx, rsi = callee_entry, rdx = callee_mem0)`.
///
/// Caller has already written all arguments to `store_rt.call_args[0..N]` and
/// reads results from `store_rt.call_rets[0..M]` after return.
pub(super) fn emit_clif_to_t1_tramp() -> Vec<u8> {
    let mut asm = Asm::with_capacity(192);
    // Entry `rsp % 16 == 8`. Save rbp + 5 callee-saved regs (VMCTX/rbx, MEM0/r12,
    // FUEL/r13, r14, r15 -> 6 pushes = 48 B -> `rsp % 16 == 8`). Saving r14/r15
    // prevents cross-tier EH unwinding (`Cranelift -> T1(try_table) -> Cranelift -> throw`)
    // from clobbering the outer Cranelift caller's callee-saved r14/r15.
    // Subtract 8 B before `call` so callee sees `rsp % 16 == 8`.
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);
    asm.push(VMCTX);
    asm.push(MEM0);
    asm.push(FUEL);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    asm.sub_ri64(Reg::Rsp, 8);

    asm.mov_rr64(VMCTX, Reg::Rdi);
    asm.mov_rr64(Reg::R11, Reg::Rsi);
    asm.mov_rr64(MEM0, Reg::Rdx);

    // Load `FUEL = store_rt.fuel_remaining` and `r10 = store_rt.call_args`.
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        FUEL,
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
    );
    asm.load64(
        Reg::R10,
        Reg::R10,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    for (i, &r) in T1_ARG_REGS.iter().enumerate() {
        asm.load64(r, Reg::R10, (i as i32) * VAL_SLOT_BYTES);
    }

    asm.call_r(Reg::R11);

    // Write `rax` into `store_rt.call_rets[0]` and flush updated `FUEL` back to memory.
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.store64(
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        FUEL,
    );
    asm.load64(
        Reg::R10,
        Reg::R10,
        offset_of!(StoreRuntime, call_rets) as i32,
    );
    asm.store64(Reg::R10, 0, Reg::Rax);

    asm.add_ri64(Reg::Rsp, 8);
    asm.pop(Reg::R15);
    asm.pop(Reg::R14);
    asm.pop(FUEL);
    asm.pop(MEM0);
    asm.pop(VMCTX);
    asm.mov_rr64(Reg::Rsp, Reg::Rbp);
    asm.pop(Reg::Rbp);
    asm.ret();

    asm.try_finish()
        .expect("clif_to_t1_tramp has no unbound labels")
        .to_vec()
}

/// Emits a register-only T1→Cranelift entry thunk for a signature satisfying
/// [`uses_fast_t1_to_clif_thunk`]. Returns `(bytes, call_rel32_patch_offset)`.
pub(super) fn emit_t1_to_clif_fast_thunk(ft: &FuncType) -> (Vec<u8>, usize) {
    let mut asm = Asm::with_capacity(128);
    // Entry `rsp % 16 == 8`. `push rbp` aligns `rsp % 16 == 0` for `call`.
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);

    // Flush T1's pinned `FUEL` (`r13`) to `store_rt.fuel_remaining`.
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.store64(
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        FUEL,
    );

    // Load `r10 = store_rt.call_args` if any parameter has index >= 6.
    if ft.params.len() > T1_ARG_REGS.len() {
        asm.load64(
            Reg::R10,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
    }

    // Step 1: Move float parameters into `xmm0..xmm7` (never clobbers GPRs).
    let mut flt_idx = 0usize;
    let mut int_moves: Vec<(usize, Reg)> = Vec::new(); // (t1_param_idx, clif_dst_reg)
    let mut int_idx = 0usize;
    for (param_idx, &ty) in ft.params.iter().enumerate() {
        match ty {
            ValType::F32 => {
                let dst = CLIF_FLT_REGS[flt_idx];
                flt_idx += 1;
                if param_idx < T1_ARG_REGS.len() {
                    asm.movd_xr(dst, T1_ARG_REGS[param_idx]);
                } else {
                    asm.load64(Reg::Rax, Reg::R10, (param_idx as i32) * 16);
                    asm.movd_xr(dst, Reg::Rax);
                }
            }
            ValType::F64 => {
                let dst = CLIF_FLT_REGS[flt_idx];
                flt_idx += 1;
                if param_idx < T1_ARG_REGS.len() {
                    asm.movq_xr(dst, T1_ARG_REGS[param_idx]);
                } else {
                    asm.load64(Reg::Rax, Reg::R10, (param_idx as i32) * 16);
                    asm.movq_xr(dst, Reg::Rax);
                }
            }
            ValType::I32 | ValType::I64 => {
                int_moves.push((param_idx, CLIF_INT_REGS[int_idx]));
                int_idx += 1;
            }
            _ => unreachable!("fast thunk only accepts i32/i64/f32/f64"),
        }
    }

    // Step 2: Parallel-move register-resident int params (`param_idx < 6`) into
    // `CLIF_INT_REGS` (`rsi..r9`), using `rax` as cycle breaker if needed.
    #[derive(Clone, Copy)]
    enum IntSrc {
        Reg(Reg),
        CallArg(usize),
    }
    let mut srcs: Vec<(IntSrc, Reg, bool)> = int_moves
        .iter()
        .map(|&(pidx, dst)| {
            let src = if pidx < T1_ARG_REGS.len() {
                IntSrc::Reg(T1_ARG_REGS[pidx])
            } else {
                IntSrc::CallArg(pidx)
            };
            let done = matches!(src, IntSrc::Reg(r) if r == dst);
            (src, dst, done)
        })
        .collect();

    loop {
        let mut progressed = false;
        let mut any_reg = false;
        for i in 0..srcs.len() {
            if srcs[i].2 {
                continue;
            }
            if let IntSrc::Reg(src_r) = srcs[i].0 {
                any_reg = true;
                let dst_r = srcs[i].1;
                let blocked = srcs.iter().enumerate().any(|(j, &(s, _, done))| {
                    !done && j != i && matches!(s, IntSrc::Reg(r) if r == dst_r)
                });
                if !blocked {
                    if src_r != dst_r {
                        asm.mov_rr64(dst_r, src_r);
                    }
                    srcs[i].2 = true;
                    progressed = true;
                }
            }
        }
        if !any_reg {
            break;
        }
        if !progressed {
            // Break cycle via `rax` (never in `T1_ARG_REGS` or `CLIF_INT_REGS`).
            for item in &mut srcs {
                if !item.2
                    && let IntSrc::Reg(src_r) = item.0
                {
                    asm.mov_rr64(Reg::Rax, src_r);
                    item.0 = IntSrc::Reg(Reg::Rax);
                    break;
                }
            }
        }
    }
    for &(src, dst, done) in &srcs {
        if !done && let IntSrc::CallArg(pidx) = src {
            asm.load64(dst, Reg::R10, (pidx as i32) * 16);
        }
    }

    // Step 3: Place `vmctx` in `rdi` and invoke the Cranelift `CallConv::Tail` body.
    asm.mov_rr64(Reg::Rdi, VMCTX);
    let patch_off = asm.call_rel32_placeholder();

    // Step 4: Move float return into `rax` (T1 returns all scalar results in `rax`).
    if let Some(&ret_ty) = ft.results.first() {
        match ret_ty {
            ValType::F32 => asm.movd_rx(Reg::Rax, Xmm::Xmm0),
            ValType::F64 => asm.movq_rx(Reg::Rax, Xmm::Xmm0),
            _ => {}
        }
    }

    // Step 5: Reload T1 `FUEL` from `store_rt.fuel_remaining` (`rbx` is callee-saved).
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        FUEL,
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
    );

    asm.mov_rr64(Reg::Rsp, Reg::Rbp);
    asm.pop(Reg::Rbp);
    asm.ret();

    let bytes = asm
        .try_finish()
        .expect("t1_to_clif_fast_thunk has no unbound labels")
        .to_vec();
    (bytes, patch_off)
}

/// Emits a general T1→Cranelift entry thunk for arbitrary signatures (>5 int
/// params, >8 float params, or multi-value returns) that delegates to a
/// Cranelift-compiled `CallConv::SystemV` bridge `fn(vmctx, call_args)`.
/// Returns `(bytes, call_rel32_patch_offset)`.
pub(super) fn emit_t1_to_clif_general_thunk(ft: &FuncType) -> (Vec<u8>, usize) {
    let mut asm = Asm::with_capacity(128);
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);

    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.store64(
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        FUEL,
    );

    // Spill first `min(6, params.len())` scalar register params to `call_args[0..6]`.
    // Params `>= 6` were already written to `call_args[6..]` by the T1 caller.
    asm.load64(
        Reg::R11,
        Reg::R10,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    for (i, &r) in T1_ARG_REGS.iter().take(ft.params.len()).enumerate() {
        asm.store64(Reg::R11, (i as i32) * VAL_SLOT_BYTES, r);
    }

    // Call `clif_general_bridge(rdi = vmctx, rsi = call_args)`.
    // The bridge reloads `store_rt.call_rets` after the call returns so any
    // re-entrant `Store::call_rets` growth never causes a stale-pointer write.
    asm.mov_rr64(Reg::Rdi, VMCTX);
    asm.mov_rr64(Reg::Rsi, Reg::R11);
    let patch_off = asm.call_rel32_placeholder();

    // Reload `rax = call_rets[0]` (if any results) and `FUEL = store_rt.fuel_remaining`.
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    if !ft.results.is_empty() {
        asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_rets) as i32,
        );
        asm.load64(Reg::Rax, Reg::R11, 0);
    }
    asm.load64(
        FUEL,
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
    );

    asm.mov_rr64(Reg::Rsp, Reg::Rbp);
    asm.pop(Reg::Rbp);
    asm.ret();

    let bytes = asm
        .try_finish()
        .expect("t1_to_clif_general_thunk has no unbound labels")
        .to_vec();
    (bytes, patch_off)
}

/// Emits a standard T1-ABI import stub for an imported function index (used if
/// an imported function is re-exported and entered from `enter_jit` / T1).
pub(super) fn emit_t1_import_stub_bytes(import_idx: u32, param_tys: &[ValType]) -> Vec<u8> {
    let mut asm = Asm::with_capacity(128);
    let lbl = asm.label();
    emit_import_stub(&mut asm, lbl, import_idx, param_tys);
    asm.try_finish()
        .expect("t1_import_stub has no unbound labels")
        .to_vec()
}
