//! Signal-safe trap recovery and JIT entry trampoline for x86-64 Linux.
//!
//! Hardware faults (`SIGSEGV` on 8 GiB linear-memory guard pages or fiber stack
//! guard pages) and software traps (`unreachable`, integer divide by zero,
//! overflow, indirect call mismatch, `OutOfFuel`, host errors) unwind through
//! one uniform recovery frame stored per thread in [`TrapFrame`].

use std::cell::UnsafeCell;
use std::fmt;
use std::mem::offset_of;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{Ordering, compiler_fence};

use crate::memory::{
    CodeArena, CodeOffset, GUARD_SLAB_BYTES, MapKind, MemoryError, MmapRegion, Prot,
};
use crate::runtime::MemoryView;
use crate::x64::{Asm, Reg};

/// WebAssembly runtime trap reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trap {
    Unreachable,
    MemoryOutOfBounds,
    IntegerDivideByZero,
    IntegerOverflow,
    InvalidConversionToInteger,
    UndefinedElement,
    UninitializedElement,
    IndirectCallTypeMismatch,
    CallStackExhausted,
    OutOfFuel,
    Cancelled,
    HostError(String),
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreachable => write!(f, "wasm trap: unreachable executed"),
            Self::MemoryOutOfBounds => write!(f, "wasm trap: out of bounds memory access"),
            Self::IntegerDivideByZero => write!(f, "wasm trap: integer divide by zero"),
            Self::IntegerOverflow => write!(f, "wasm trap: integer overflow"),
            Self::InvalidConversionToInteger => {
                write!(f, "wasm trap: invalid conversion to integer")
            }
            Self::UndefinedElement => write!(f, "wasm trap: undefined table element"),
            Self::UninitializedElement => write!(f, "wasm trap: uninitialized table element"),
            Self::IndirectCallTypeMismatch => {
                write!(f, "wasm trap: indirect call type mismatch")
            }
            Self::CallStackExhausted => write!(f, "wasm trap: call stack exhausted"),
            Self::OutOfFuel => write!(f, "wasm trap: execution fuel exhausted"),
            Self::Cancelled => write!(f, "wasm trap: domain cancelled"),
            Self::HostError(msg) => write!(f, "wasm trap: host error: {msg}"),
        }
    }
}

impl std::error::Error for Trap {}

/// Numeric trap codes passed between JIT code, signal handlers, and Rust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum TrapCode {
    None = 0,
    Unreachable = 1,
    MemoryOutOfBounds = 2,
    IntegerDivideByZero = 3,
    IntegerOverflow = 4,
    InvalidConversionToInteger = 5,
    UndefinedElement = 6,
    UninitializedElement = 7,
    IndirectCallTypeMismatch = 8,
    CallStackExhausted = 9,
    OutOfFuel = 10,
    HostError = 11,
    Cancelled = 12,
}

impl TrapCode {
    pub fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Unreachable,
            2 => Self::MemoryOutOfBounds,
            3 => Self::IntegerDivideByZero,
            4 => Self::IntegerOverflow,
            5 => Self::InvalidConversionToInteger,
            6 => Self::UndefinedElement,
            7 => Self::UninitializedElement,
            8 => Self::IndirectCallTypeMismatch,
            9 => Self::CallStackExhausted,
            10 => Self::OutOfFuel,
            11 => Self::HostError,
            12 => Self::Cancelled,
            _ => Self::None,
        }
    }

    pub fn into_trap(self, host_error: Option<String>) -> Trap {
        match self {
            Self::None => Trap::Unreachable,
            Self::Unreachable => Trap::Unreachable,
            Self::MemoryOutOfBounds => Trap::MemoryOutOfBounds,
            Self::IntegerDivideByZero => Trap::IntegerDivideByZero,
            Self::IntegerOverflow => Trap::IntegerOverflow,
            Self::InvalidConversionToInteger => Trap::InvalidConversionToInteger,
            Self::UndefinedElement => Trap::UndefinedElement,
            Self::UninitializedElement => Trap::UninitializedElement,
            Self::IndirectCallTypeMismatch => Trap::IndirectCallTypeMismatch,
            Self::CallStackExhausted => Trap::CallStackExhausted,
            Self::OutOfFuel => Trap::OutOfFuel,
            Self::HostError => Trap::HostError(host_error.unwrap_or_default()),
            Self::Cancelled => Trap::Cancelled,
        }
    }
}

/// Active thread-local recovery frame consulted by `SIGSEGV` and software traps.
///
/// All fields are plain machine words so the Linux signal handler reads them
/// with zero locking or allocation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrapFrame {
    pub active: u64,
    pub recover_rip: u64,
    pub saved_rsp: u64,
    pub saved_rbp: u64,
    pub saved_rbx: u64,
    pub saved_r12: u64,
    pub saved_r13: u64,
    pub saved_r14: u64,
    pub saved_r15: u64,
    pub code_start: u64,
    pub code_end: u64,
    pub stack_guard_start: u64,
    pub stack_guard_end: u64,
    pub mem_views: *const MemoryView,
    pub mem_count: usize,
    pub trapped_fuel: u64,
    pub has_trapped_fuel: u64,
}

impl Default for TrapFrame {
    fn default() -> Self {
        Self {
            active: 0,
            recover_rip: 0,
            saved_rsp: 0,
            saved_rbp: 0,
            saved_rbx: 0,
            saved_r12: 0,
            saved_r13: 0,
            saved_r14: 0,
            saved_r15: 0,
            code_start: 0,
            code_end: 0,
            stack_guard_start: 0,
            stack_guard_end: 0,
            mem_views: ptr::null(),
            mem_count: 0,
            trapped_fuel: 0,
            has_trapped_fuel: 0,
        }
    }
}

/// Previous `SIGSEGV` action saved when our handler is installed so unrelated
/// host faults chain cleanly to the embedder or Rust's stack-overflow handler.
struct PrevSigAction(UnsafeCell<libc::sigaction>);

// SAFETY: Written once inside `install_signal_handler`'s `OnceLock` before
// `segv_handler` can read it, and only read (by copy) thereafter.
unsafe impl Sync for PrevSigAction {}

impl PrevSigAction {
    const fn zeroed() -> Self {
        // SAFETY: `libc::sigaction` is a plain C POD struct where all-zeros is valid.
        Self(UnsafeCell::new(unsafe { std::mem::zeroed() }))
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut libc::sigaction {
        self.0.get()
    }

    #[inline]
    unsafe fn load(&self) -> libc::sigaction {
        // SAFETY: Initialized once during `sigaction` installation before `segv_handler` runs.
        unsafe { *self.0.get() }
    }
}

static PREV_SIGACTION: PrevSigAction = PrevSigAction::zeroed();

thread_local! {
    /// Pointer to the currently executing domain/fiber's [`TrapFrame`] on this OS thread.
    static ACTIVE_TRAP_FRAME: UnsafeCell<*mut TrapFrame> = const { UnsafeCell::new(ptr::null_mut()) };
    /// Fast-path flag indicating whether this OS thread already installed its alt stack.
    static ALT_STACK_READY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Per-thread alternate signal stack so stack-guard `SIGSEGV` faults can always be handled.
    static ALT_STACK: UnsafeCell<Option<AltSignalStack>> = const { UnsafeCell::new(None) };
}

struct AltSignalStack {
    _region: MmapRegion,
}

impl Drop for AltSignalStack {
    fn drop(&mut self) {
        let disable = libc::stack_t {
            ss_sp: ptr::null_mut(),
            ss_flags: libc::SS_DISABLE,
            ss_size: 0,
        };
        // SAFETY: Disables the thread's alternate stack BEFORE `_region`'s
        // `Drop` impl unmaps the stack pages.
        unsafe {
            libc::sigaltstack(&disable, ptr::null_mut());
        }
    }
}

/// Installs an alternate signal stack on the calling OS thread once.
#[inline]
pub fn ensure_thread_alt_stack() -> Result<(), MemoryError> {
    if ALT_STACK_READY.with(std::cell::Cell::get) {
        return Ok(());
    }
    ensure_thread_alt_stack_slow()
}

#[cold]
#[inline(never)]
fn ensure_thread_alt_stack_slow() -> Result<(), MemoryError> {
    ALT_STACK.with(|cell| {
        // SAFETY: Thread-local access; initialized at most once per thread.
        let slot = unsafe { &mut *cell.get() };
        if slot.is_some() {
            ALT_STACK_READY.with(|f| f.set(true));
            return Ok(());
        }
        let len = 64 * 1024;
        let region = MmapRegion::new(len, Prot::ReadWrite, MapKind::PrivateAnon)?;
        let ss = libc::stack_t {
            ss_sp: region.as_ptr().cast::<libc::c_void>(),
            ss_flags: 0,
            ss_size: region.len(),
        };
        // SAFETY: `region` stays mapped for the lifetime of `AltSignalStack`; if
        // `sigaltstack` fails, `region` drops immediately and unmaps cleanly.
        let rc = unsafe { libc::sigaltstack(&ss, ptr::null_mut()) };
        if rc == 0 {
            *slot = Some(AltSignalStack { _region: region });
            ALT_STACK_READY.with(|f| f.set(true));
            Ok(())
        } else {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            Err(MemoryError::MprotectFailed(err))
        }
    })
}

/// Swaps the calling thread's active [`TrapFrame`] pointer and returns the previous one.
#[inline(always)]
fn swap_active_trap_frame(new_frame: *mut TrapFrame) -> *mut TrapFrame {
    ACTIVE_TRAP_FRAME.with(|cell| {
        compiler_fence(Ordering::SeqCst);
        // SAFETY: Thread-local pointer read/write.
        let slot = unsafe { &mut *cell.get() };
        let prev = *slot;
        *slot = new_frame;
        compiler_fence(Ordering::SeqCst);
        prev
    })
}

/// RAII guard that activates a [`TrapFrame`] on the current OS thread and
/// unconditionally restores the previous frame on [`Drop`].
pub(crate) struct TrapFrameGuard {
    prev: *mut TrapFrame,
}

impl TrapFrameGuard {
    #[inline(never)]
    pub(crate) fn activate(new_frame: *mut TrapFrame) -> Self {
        Self {
            prev: swap_active_trap_frame(new_frame),
        }
    }
}

impl Drop for TrapFrameGuard {
    #[inline(never)]
    fn drop(&mut self) {
        let _ = swap_active_trap_frame(self.prev);
    }
}

/// Installs the process-wide `SIGSEGV` trap handler once and ensures the calling
/// thread has an alternate signal stack.
pub fn install_signal_handler() -> Result<(), MemoryError> {
    static INSTALLED: OnceLock<Result<(), i32>> = OnceLock::new();
    let res = *INSTALLED.get_or_init(|| {
        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = segv_handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        // SAFETY: Registers an async-signal-safe `SIGSEGV` handler and atomically
        // stores the previous disposition in `PREV_SIGACTION`.
        unsafe {
            libc::sigemptyset(&mut sa.sa_mask);
            let rc = libc::sigaction(libc::SIGSEGV, &sa, PREV_SIGACTION.as_mut_ptr());
            if rc == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
            }
        }
    });
    if let Err(err) = res {
        return Err(MemoryError::MprotectFailed(err));
    }
    ensure_thread_alt_stack()
}

unsafe extern "C" fn segv_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
) {
    let frame_ptr = ACTIVE_TRAP_FRAME.with(|cell| unsafe { *cell.get() });
    if !frame_ptr.is_null() {
        let frame = unsafe { &mut *frame_ptr };
        if frame.active != 0 && !uctx.is_null() && !info.is_null() {
            let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
            let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
            let fault_addr = unsafe { (*info).si_addr() as u64 };

            // Only recover faults whose faulting instruction lies strictly inside
            // registered JIT code so Rust/libc frames (and mutex guards/allocators)
            // are never skipped by nonlocal recovery.
            let in_jit_code = rip >= frame.code_start && rip < frame.code_end;
            if in_jit_code {
                let in_stack_guard = frame.stack_guard_start != 0
                    && fault_addr >= frame.stack_guard_start
                    && fault_addr < frame.stack_guard_end;

                let trap_code = if in_stack_guard {
                    Some(TrapCode::CallStackExhausted as u64)
                } else if !frame.mem_views.is_null() {
                    let mut in_mem_slab = false;
                    let slab_len = GUARD_SLAB_BYTES as u64;
                    for i in 0..frame.mem_count {
                        let base = unsafe { (*frame.mem_views.add(i)).base as u64 };
                        if base != 0
                            && fault_addr >= base
                            && fault_addr < base.saturating_add(slab_len)
                        {
                            in_mem_slab = true;
                            break;
                        }
                    }
                    if in_mem_slab {
                        Some(TrapCode::MemoryOutOfBounds as u64)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(code) = trap_code {
                    // Reconcile the live guest fuel counter in pinned register `r13`
                    // (guaranteed to be the guest counter since `rip` is in JIT code).
                    let live_r13 = uc.uc_mcontext.gregs[libc::REG_R13 as usize];
                    frame.trapped_fuel = live_r13.max(0) as u64;
                    frame.has_trapped_fuel = 1;
                    frame.active = 0;
                    uc.uc_mcontext.gregs[libc::REG_RAX as usize] = code as i64;
                    uc.uc_mcontext.gregs[libc::REG_RSP as usize] = frame.saved_rsp as i64;
                    uc.uc_mcontext.gregs[libc::REG_RBP as usize] = frame.saved_rbp as i64;
                    uc.uc_mcontext.gregs[libc::REG_RBX as usize] = frame.saved_rbx as i64;
                    uc.uc_mcontext.gregs[libc::REG_R12 as usize] = frame.saved_r12 as i64;
                    uc.uc_mcontext.gregs[libc::REG_R13 as usize] = frame.saved_r13 as i64;
                    uc.uc_mcontext.gregs[libc::REG_R14 as usize] = frame.saved_r14 as i64;
                    uc.uc_mcontext.gregs[libc::REG_R15 as usize] = frame.saved_r15 as i64;
                    uc.uc_mcontext.gregs[libc::REG_RIP as usize] = frame.recover_rip as i64;
                    return;
                }
            }
        }
    }

    // Not a recognized guest fault: chain to the previously installed handler
    // (preserving embedder handlers and Rust's stack-overflow reporting), or
    // restore default disposition and re-raise so host bugs never go masked.
    unsafe {
        let old = PREV_SIGACTION.load();
        let handler_addr = old.sa_sigaction;
        if (old.sa_flags & libc::SA_SIGINFO) != 0 && handler_addr != 0 {
            let prev: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                std::mem::transmute(handler_addr);
            prev(sig, info, uctx);
            return;
        }
        if handler_addr != libc::SIG_DFL && handler_addr != libc::SIG_IGN && handler_addr != 0 {
            let prev: extern "C" fn(libc::c_int) = std::mem::transmute(handler_addr);
            prev(sig);
            return;
        }
        libc::sigaction(sig, &old, ptr::null_mut());
        libc::raise(sig);
    }
}

/// Compiled trampolines for entering JIT code and unwinding software traps.
struct Trampolines {
    _arena: CodeArena,
    enter: EnterJitFn,
    raise: RaiseTrapFn,
}

// SAFETY: Function pointers live inside the immutable `CodeArena`.
unsafe impl Send for Trampolines {}
unsafe impl Sync for Trampolines {}

/// Trampoline calling convention:
/// `(trap_frame, vmctx, func_ptr, mem0_base, initial_fuel) -> trap_code`
///
/// Uses `vmctx` offsets for `call_args`, `call_rets`, and `fuel_remaining`.
pub(crate) type EnterJitFn = unsafe extern "C" fn(
    trap_frame: *mut TrapFrame,
    vmctx: *mut u8,
    func_ptr: *const u8,
    mem0_base: *mut u8,
    initial_fuel: u64,
) -> u64;

/// Software trap unwind routine: restores callee-saved registers from `trap_frame`
/// and jumps directly to `trap_frame.recover_rip` with `rax = code`.
pub(crate) type RaiseTrapFn = unsafe extern "C" fn(trap_frame: *mut TrapFrame, code: u64) -> !;

fn trampolines() -> &'static Trampolines {
    static TRAMPOLINES: OnceLock<Trampolines> = OnceLock::new();
    TRAMPOLINES.get_or_init(build_trampolines)
}

fn build_trampolines() -> Trampolines {
    use crate::runtime::VmCtx;

    let mut asm = Asm::with_capacity(256);

    // -----------------------------------------------------------------------
    // 1. enter_jit(rdi=trap_frame, rsi=vmctx, rdx=func_ptr, rcx=mem0_base, r8=fuel) -> u64
    // -----------------------------------------------------------------------
    let enter_lbl = asm.label();
    let recover_lbl = asm.label();
    let exit_lbl = asm.label();

    asm.bind(enter_lbl);
    // SysV call enters with rsp % 16 == 8. Pushing 6 callee-saved regs + 1 slot = 7*8 = 56 bytes
    // -> rsp % 16 == 0 (16-byte aligned for all guest calls).
    asm.push(Reg::Rbx);
    asm.push(Reg::Rbp);
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    asm.push(Reg::Rdi); // [rsp] = trap_frame*

    // Populate TrapFrame recovery context.
    asm.lea_rip(Reg::Rax, recover_lbl);
    asm.store64(
        Reg::Rdi,
        offset_of!(TrapFrame, recover_rip) as i32,
        Reg::Rax,
    );
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_rsp) as i32, Reg::Rsp);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_rbp) as i32, Reg::Rbp);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_rbx) as i32, Reg::Rbx);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_r12) as i32, Reg::R12);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_r13) as i32, Reg::R13);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_r14) as i32, Reg::R14);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, saved_r15) as i32, Reg::R15);
    asm.mov_ri32(Reg::Rax, 1);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, active) as i32, Reg::Rax);

    // Load pinned JIT registers: rbx = vmctx, r12 = mem0_base, r13 = fuel, r11 = target fn.
    asm.mov_rr64(Reg::Rbx, Reg::Rsi);
    asm.mov_rr64(Reg::R12, Reg::Rcx);
    asm.mov_rr64(Reg::R13, Reg::R8);
    asm.mov_rr64(Reg::R11, Reg::Rdx);

    // Load first 6 call arguments from vmctx.call_args into rdi..r9.
    asm.load64(Reg::R10, Reg::Rbx, offset_of!(VmCtx, call_args) as i32);
    asm.load64(Reg::Rdi, Reg::R10, 0);
    asm.load64(Reg::Rsi, Reg::R10, 8);
    asm.load64(Reg::Rdx, Reg::R10, 16);
    asm.load64(Reg::Rcx, Reg::R10, 24);
    asm.load64(Reg::R8, Reg::R10, 32);
    asm.load64(Reg::R9, Reg::R10, 40);

    // Invoke compiled WASM function.
    asm.call_r(Reg::R11);

    // Normal return: store primary return value `rax` to vmctx.call_rets[0] and save remaining fuel.
    asm.load64(Reg::R10, Reg::Rbx, offset_of!(VmCtx, call_rets) as i32);
    asm.store64(Reg::R10, 0, Reg::Rax);
    asm.store64(Reg::Rbx, offset_of!(VmCtx, fuel_remaining) as i32, Reg::R13);

    // Mark TrapFrame inactive and return TrapCode::None (0).
    asm.load64(Reg::Rdi, Reg::Rsp, 0);
    asm.mov_ri32(Reg::Rax, 0);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, active) as i32, Reg::Rax);
    asm.jmp(exit_lbl);

    // Hardware or software trap recovery lands here with `rax = trap_code` and `rsp` restored.
    asm.bind(recover_lbl);

    asm.bind(exit_lbl);
    asm.add_ri64(Reg::Rsp, 8);
    asm.pop(Reg::R15);
    asm.pop(Reg::R14);
    asm.pop(Reg::R13);
    asm.pop(Reg::R12);
    asm.pop(Reg::Rbp);
    asm.pop(Reg::Rbx);
    asm.ret();

    // -----------------------------------------------------------------------
    // 2. raise_trap(rdi=trap_frame, rsi=trap_code) -> !
    // -----------------------------------------------------------------------
    let raise_lbl = asm.label();
    asm.bind(raise_lbl);
    // Clear active flag, move trap_code into rax, restore registers, jump to recover_rip.
    asm.mov_ri32(Reg::Rax, 0);
    asm.store64(Reg::Rdi, offset_of!(TrapFrame, active) as i32, Reg::Rax);
    asm.mov_rr64(Reg::Rax, Reg::Rsi);
    asm.load64(
        Reg::Rcx,
        Reg::Rdi,
        offset_of!(TrapFrame, recover_rip) as i32,
    );
    asm.load64(Reg::Rsp, Reg::Rdi, offset_of!(TrapFrame, saved_rsp) as i32);
    asm.load64(Reg::Rbp, Reg::Rdi, offset_of!(TrapFrame, saved_rbp) as i32);
    asm.load64(Reg::Rbx, Reg::Rdi, offset_of!(TrapFrame, saved_rbx) as i32);
    asm.load64(Reg::R12, Reg::Rdi, offset_of!(TrapFrame, saved_r12) as i32);
    asm.load64(Reg::R13, Reg::Rdi, offset_of!(TrapFrame, saved_r13) as i32);
    asm.load64(Reg::R14, Reg::Rdi, offset_of!(TrapFrame, saved_r14) as i32);
    asm.load64(Reg::R15, Reg::Rdi, offset_of!(TrapFrame, saved_r15) as i32);
    asm.jmp_r(Reg::Rcx);

    let enter_off = CodeOffset(asm.label_offset(enter_lbl).expect("bound enter"));
    let raise_off = CodeOffset(asm.label_offset(raise_lbl).expect("bound raise"));
    let code = asm.finish();
    let arena = CodeArena::publish(code).expect("publish trap trampolines");

    // SAFETY: Emitted trampolines strictly follow SysV x86-64 ABI.
    let enter: EnterJitFn = unsafe { arena.fn_ptr(enter_off) };
    let raise: RaiseTrapFn = unsafe { arena.fn_ptr(raise_off) };
    Trampolines {
        _arena: arena,
        enter,
        raise,
    }
}

/// Returns the compiled JIT entry trampoline pointer.
#[inline]
pub(crate) fn enter_jit_fn() -> EnterJitFn {
    trampolines().enter
}

/// Unwinds immediately out of active JIT code into the trampoline with `code`.
///
/// # Safety
/// `trap_frame` must point to the currently active [`TrapFrame`] on this thread.
#[inline]
pub(crate) unsafe fn raise_trap(trap_frame: *mut TrapFrame, code: TrapCode) -> ! {
    // SAFETY: Caller guarantees `trap_frame` is active on the current stack.
    unsafe { (trampolines().raise)(trap_frame, code as u64) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn current_active_trap_frame() -> *mut TrapFrame {
        ACTIVE_TRAP_FRAME.with(|cell| unsafe { *cell.get() })
    }

    #[test]
    fn trap_frame_guard_restores_nested_and_unwound_frames() {
        let before = current_active_trap_frame();
        let mut outer = TrapFrame::default();
        let mut inner = TrapFrame::default();
        let outer_ptr = &raw mut outer;
        let inner_ptr = &raw mut inner;

        {
            let _g1 = TrapFrameGuard::activate(outer_ptr);
            assert_eq!(current_active_trap_frame(), outer_ptr);

            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g2 = TrapFrameGuard::activate(inner_ptr);
                assert_eq!(current_active_trap_frame(), inner_ptr);
                panic!("unwind inner guard");
            }));
            assert!(caught.is_err());
            assert_eq!(current_active_trap_frame(), outer_ptr);
        }

        assert_eq!(current_active_trap_frame(), before);
    }
}
