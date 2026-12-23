//! Signal-safe trap recovery and JIT entry trampoline for x86-64 Linux.
//!
//! Hardware faults (`SIGSEGV` on 8 GiB linear-memory guard pages or fiber stack
//! guard pages) and software traps (`unreachable`, integer divide by zero,
//! overflow, indirect call mismatch, `OutOfFuel`, host errors) unwind through
//! one uniform recovery frame stored per thread in [`TrapFrame`].

use std::cell::{Cell, UnsafeCell};
use std::fmt;
use std::mem::{ManuallyDrop, offset_of};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering, compiler_fence};

use crate::memory::{CodeArena, CodeOffset, MapKind, MemoryError, MmapRegion, Prot};
use crate::runtime::ExnRef;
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
    NullExnReference,
    NullReference,
    NullFuncReference,
    NullStructReference,
    NullArrayReference,
    NullI31Reference,
    CastFailure,
    ArrayOutOfBounds,
    UncaughtException(ExnRef),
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
            Self::NullExnReference => write!(f, "wasm trap: null exception reference"),
            Self::NullReference => write!(f, "wasm trap: null reference"),
            Self::NullFuncReference => write!(f, "wasm trap: null function reference"),
            Self::NullStructReference => write!(f, "wasm trap: null structure reference"),
            Self::NullArrayReference => write!(f, "wasm trap: null array reference"),
            Self::NullI31Reference => write!(f, "wasm trap: null i31 reference"),
            Self::CastFailure => write!(f, "wasm trap: cast failure"),
            Self::ArrayOutOfBounds => write!(f, "wasm trap: out of bounds array access"),
            Self::UncaughtException(_) => write!(f, "wasm exception: uncaught exception"),
            Self::HostError(msg) => write!(f, "wasm trap: host error: {msg}"),
        }
    }
}

impl std::error::Error for Trap {}

impl Trap {
    pub(crate) fn code(&self) -> TrapCode {
        match self {
            Self::Unreachable => TrapCode::Unreachable,
            Self::MemoryOutOfBounds => TrapCode::MemoryOutOfBounds,
            Self::IntegerDivideByZero => TrapCode::IntegerDivideByZero,
            Self::IntegerOverflow => TrapCode::IntegerOverflow,
            Self::InvalidConversionToInteger => TrapCode::InvalidConversionToInteger,
            Self::UndefinedElement => TrapCode::UndefinedElement,
            Self::UninitializedElement => TrapCode::UninitializedElement,
            Self::IndirectCallTypeMismatch => TrapCode::IndirectCallTypeMismatch,
            Self::CallStackExhausted => TrapCode::CallStackExhausted,
            Self::OutOfFuel => TrapCode::OutOfFuel,
            Self::Cancelled => TrapCode::Cancelled,
            Self::NullExnReference => TrapCode::NullExnReference,
            Self::NullReference => TrapCode::NullReference,
            Self::NullFuncReference => TrapCode::NullFuncReference,
            Self::NullStructReference => TrapCode::NullStructReference,
            Self::NullArrayReference => TrapCode::NullArrayReference,
            Self::NullI31Reference => TrapCode::NullI31Reference,
            Self::CastFailure => TrapCode::CastFailure,
            Self::ArrayOutOfBounds => TrapCode::ArrayOutOfBounds,
            Self::UncaughtException(_) => TrapCode::UncaughtException,
            Self::HostError(_) => TrapCode::HostError,
        }
    }
}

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
    NullExnReference = 13,
    UncaughtException = 14,
    NullReference = 15,
    NullFuncReference = 16,
    NullStructReference = 17,
    NullArrayReference = 18,
    NullI31Reference = 19,
    CastFailure = 20,
    ArrayOutOfBounds = 21,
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
            13 => Self::NullExnReference,
            14 => Self::UncaughtException,
            15 => Self::NullReference,
            16 => Self::NullFuncReference,
            17 => Self::NullStructReference,
            18 => Self::NullArrayReference,
            19 => Self::NullI31Reference,
            20 => Self::CastFailure,
            21 => Self::ArrayOutOfBounds,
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
            Self::NullExnReference => Trap::NullExnReference,
            Self::UncaughtException => Trap::UncaughtException(ExnRef::INVALID),
            Self::NullReference => Trap::NullReference,
            Self::NullFuncReference => Trap::NullFuncReference,
            Self::NullStructReference => Trap::NullStructReference,
            Self::NullArrayReference => Trap::NullArrayReference,
            Self::NullI31Reference => Trap::NullI31Reference,
            Self::CastFailure => Trap::CastFailure,
            Self::ArrayOutOfBounds => Trap::ArrayOutOfBounds,
        }
    }
}

/// PC-indexed software trap entry (`ud2` / `SIGILL`) emitted by Cranelift AOT/T2.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrapSite {
    /// Byte offset from the module `CodeArena` base to the trapping `ud2` instruction.
    pub pc_off: u32,
    /// [`TrapCode`] discriminant (`u8`).
    pub trap_code: u8,
    pub _pad: [u8; 3],
}

impl TrapSite {
    /// Constructs a [`TrapSite`] entry for a sorted PC-indexed trap table.
    #[inline]
    pub const fn new(pc_off: u32, trap_code: u8) -> Self {
        Self {
            pc_off,
            trap_code,
            _pad: [0; 3],
        }
    }
}

/// Registered immutable JIT/AOT code range `[start, end)` checked by signal handlers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CodeRange {
    pub start: u64,
    pub end: u64,
    /// Sorted PC-indexed `ud2` trap table (null / 0 for baseline T1 modules).
    pub trap_table: *const TrapSite,
    pub trap_count: usize,
    /// `1` if this code range pins live slice fuel in `r13` (baseline T1),
    /// `0` if fuel lives authoritatively in `StoreRuntime.fuel_remaining` (Cranelift).
    pub fuel_in_r13: u8,
    pub _pad: [u8; 7],
}

impl Default for CodeRange {
    fn default() -> Self {
        Self {
            start: 0,
            end: 0,
            trap_table: ptr::null(),
            trap_count: 0,
            fuel_in_r13: 1,
            _pad: [0; 7],
        }
    }
}

// SAFETY: `trap_table` points to immutable `'static` `.rodata` or `CompiledModule`-owned
// `Vec<TrapSite>` kept alive for the lifetime of the `Store`.
unsafe impl Send for CodeRange {}
// SAFETY: `CodeRange` holds immutable code address bounds and a pointer to an immutable trap table.
unsafe impl Sync for CodeRange {}

/// Registered linear-memory virtual address slab `[start, end)` checked by `segv_handler`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemSlab {
    pub start: u64,
    pub end: u64,
}

/// Active thread-local recovery frame consulted by `SIGSEGV` and software traps.
///
/// All fields are plain machine words so the Linux signal handler reads them
/// with zero locking or allocation.
/// Disposition of fuel reconciliation recorded by signal trap handlers.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrappedFuelKind {
    /// No signal-side fuel override; `store_rt.fuel_remaining` is already current.
    None = 0,
    /// Baseline T1 frame trapped while holding exact live fuel in `r13`.
    ExactR13 = 1,
    /// Cranelift leaf-loop trapped with an uncharged SSA slice; forfeit the slice.
    ForfeitSlice = 2,
}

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
    pub code_ranges: *const CodeRange,
    pub code_range_count: usize,
    pub stack_guard_start: u64,
    pub stack_guard_end: u64,
    pub mem_slabs: *const MemSlab,
    pub mem_slab_count: usize,
    pub trapped_fuel: u64,
    pub trapped_fuel_kind: TrappedFuelKind,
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
            code_ranges: ptr::null(),
            code_range_count: 0,
            stack_guard_start: 0,
            stack_guard_end: 0,
            mem_slabs: ptr::null(),
            mem_slab_count: 0,
            trapped_fuel: 0,
            trapped_fuel_kind: TrappedFuelKind::None,
        }
    }
}

/// Previous `SIGSEGV` action saved BEFORE our handler is installed so unrelated
/// host faults chain cleanly without racing against `sigaction` publication.
struct PrevSigAction(UnsafeCell<libc::sigaction>);

// SAFETY: Written once inside `install_signal_handler`'s `OnceLock` and
// published via `PREV_SIGACTION_READY` (`Ordering::Release`) before
// `segv_handler` is installed or reads it (`Ordering::Acquire`).
unsafe impl Sync for PrevSigAction {}

impl PrevSigAction {
    const fn zeroed() -> Self {
        // SAFETY: `libc::sigaction` is a plain C POD struct where all-zeros is valid.
        Self(UnsafeCell::new(unsafe { std::mem::zeroed() }))
    }

    #[inline]
    unsafe fn store(&self, sa: libc::sigaction) {
        // SAFETY: Called once inside `OnceLock` before `PREV_SIGACTION_READY` is set.
        unsafe { *self.0.get() = sa };
    }

    #[inline]
    unsafe fn load(&self) -> libc::sigaction {
        // SAFETY: Synchronized via `PREV_SIGACTION_READY` (`Acquire`/`Release`).
        unsafe { *self.0.get() }
    }
}

static PREV_SIGACTION: PrevSigAction = PrevSigAction::zeroed();
static PREV_SIGACTION_READY: AtomicBool = AtomicBool::new(false);
static PREV_SIGILL_ACTION: PrevSigAction = PrevSigAction::zeroed();
static PREV_SIGILL_ACTION_READY: AtomicBool = AtomicBool::new(false);
static PREV_SIGFPE_ACTION: PrevSigAction = PrevSigAction::zeroed();
static PREV_SIGFPE_ACTION_READY: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Pointer to the currently executing domain/fiber's [`TrapFrame`] on this OS thread.
    ///
    /// Note: `shoken` is a static Rust library (`rlib`), so `ACTIVE_TRAP_FRAME` uses
    /// `initial-exec`/`local-exec` static TLS (async-signal-safe without `__tls_get_addr`).
    static ACTIVE_TRAP_FRAME: AtomicPtr<TrapFrame> = const { AtomicPtr::new(ptr::null_mut()) };
    /// Fast-path flag indicating whether this OS thread already installed its alt stack.
    static ALT_STACK_READY: Cell<bool> = const { Cell::new(false) };
    /// Per-thread alternate signal stack so stack-guard `SIGSEGV` faults can always be handled.
    static ALT_STACK: UnsafeCell<Option<AltSignalStack>> = const { UnsafeCell::new(None) };
}

struct AltSignalStack {
    region: ManuallyDrop<MmapRegion>,
    prev: libc::stack_t,
}

impl Drop for AltSignalStack {
    fn drop(&mut self) {
        let _ = ALT_STACK_READY.try_with(|f| f.set(false));
        // Restore whatever alternate signal stack was previously installed on
        // this thread (e.g. Rust std's stack-overflow alt stack) BEFORE
        // unmapping `self.region`. Clear `SS_ONSTACK` (a status-only bit that
        // causes `EINVAL` if passed back to `sigaltstack`). If restoration fails,
        // intentionally leak `self.region` rather than unmapping an active stack.
        let restore = if self.prev.ss_sp.is_null() && self.prev.ss_size == 0 {
            libc::stack_t {
                ss_sp: ptr::null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            }
        } else {
            let mut prev = self.prev;
            prev.ss_flags &= !libc::SS_ONSTACK;
            prev
        };
        // SAFETY: Restores prior thread alt stack prior to unmapping `self.region`.
        let rc = unsafe { libc::sigaltstack(&restore, ptr::null_mut()) };
        if rc == 0 {
            // SAFETY: `self.region` is no longer registered as the thread alt stack.
            unsafe { ManuallyDrop::drop(&mut self.region) };
        }
    }
}

/// Installs an alternate signal stack on the calling OS thread once.
#[inline]
pub fn ensure_thread_alt_stack() -> Result<(), MemoryError> {
    if ALT_STACK_READY.try_with(Cell::get).unwrap_or(false) {
        return Ok(());
    }
    ensure_thread_alt_stack_slow()
}

#[cold]
#[inline(never)]
fn ensure_thread_alt_stack_slow() -> Result<(), MemoryError> {
    ALT_STACK
        .try_with(|cell| {
            // SAFETY: Thread-local access; initialized at most once per thread.
            let slot = unsafe { &mut *cell.get() };
            if slot.is_some() {
                let _ = ALT_STACK_READY.try_with(|f| f.set(true));
                return Ok(());
            }
            // Query Linux auxiliary vector `AT_MINSIGSTKSZ` (51, accounts for
            // dynamic XSAVE/AMX signal frames) with a 64 KiB floor, page-aligned.
            const AT_MINSIGSTKSZ: libc::c_ulong = 51;
            // SAFETY: `getauxval` has no preconditions and returns 0 if unavailable.
            let kernel_min = unsafe { libc::getauxval(AT_MINSIGSTKSZ) } as usize;
            let min_len = kernel_min.saturating_mul(2).max(64 * 1024);
            let page = crate::host_page_size();
            let len = min_len
                .checked_add(page - 1)
                .map_or(min_len, |n| n & !(page - 1));
            let region = MmapRegion::new(len, Prot::ReadWrite, MapKind::PrivateAnon)?;
            let ss = libc::stack_t {
                ss_sp: region.as_ptr().cast::<libc::c_void>(),
                ss_flags: 0,
                ss_size: region.len(),
            };
            // SAFETY: `libc::stack_t` is a plain C POD struct where all-zeros is valid.
            let mut prev: libc::stack_t = unsafe { std::mem::zeroed() };
            // SAFETY: `region` stays mapped for the lifetime of `AltSignalStack`; if
            // `sigaltstack` fails, `region` drops immediately and unmaps cleanly.
            let rc = unsafe { libc::sigaltstack(&ss, &mut prev) };
            if rc == 0 {
                *slot = Some(AltSignalStack {
                    region: ManuallyDrop::new(region),
                    prev,
                });
                let _ = ALT_STACK_READY.try_with(|f| f.set(true));
                Ok(())
            } else {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                Err(MemoryError::SignalSetupFailed(err))
            }
        })
        .unwrap_or(Err(MemoryError::SignalSetupFailed(libc::EINVAL)))
}

/// Swaps the calling thread's active [`TrapFrame`] pointer and returns the previous one.
#[inline(always)]
fn swap_active_trap_frame(new_frame: *mut TrapFrame) -> *mut TrapFrame {
    ACTIVE_TRAP_FRAME
        .try_with(|slot| {
            compiler_fence(Ordering::SeqCst);
            let prev = slot.load(Ordering::Relaxed);
            slot.store(new_frame, Ordering::Relaxed);
            compiler_fence(Ordering::SeqCst);
            prev
        })
        .unwrap_or(ptr::null_mut())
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

/// Installs one signal handler after capturing and publishing its previous action.
unsafe fn install_one_signal(
    sig: libc::c_int,
    handler: usize,
    prev_slot: &PrevSigAction,
    prev_ready: &AtomicBool,
) -> Result<libc::sigaction, i32> {
    // SAFETY: Installs a valid signal handler with `SA_SIGINFO | SA_ONSTACK` and saves the prior action.
    unsafe {
        let mut prev: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(sig, ptr::null(), &mut prev) != 0 {
            return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0));
        }
        prev_slot.store(prev);
        prev_ready.store(true, Ordering::Release);

        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        libc::sigemptyset(&mut sa.sa_mask);
        if libc::sigaction(sig, &sa, ptr::null_mut()) != 0 {
            return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0));
        }
        Ok(prev)
    }
}

/// Installs the process-wide `SIGSEGV`, `SIGILL`, and `SIGFPE` trap handlers
/// (once) and ensures the current thread has an alternate signal stack.
pub fn install_signal_handler() -> Result<(), MemoryError> {
    static INSTALLED: OnceLock<Result<(), i32>> = OnceLock::new();
    let res = *INSTALLED.get_or_init(|| {
        // SAFETY: Runs once inside `OnceLock`; rolls back already-installed handlers
        // if a subsequent `sigaction` call fails.
        unsafe {
            let prev_segv = install_one_signal(
                libc::SIGSEGV,
                segv_handler as *const () as usize,
                &PREV_SIGACTION,
                &PREV_SIGACTION_READY,
            )?;
            let prev_ill = match install_one_signal(
                libc::SIGILL,
                ill_handler as *const () as usize,
                &PREV_SIGILL_ACTION,
                &PREV_SIGILL_ACTION_READY,
            ) {
                Ok(p) => p,
                Err(e) => {
                    libc::sigaction(libc::SIGSEGV, &prev_segv, ptr::null_mut());
                    return Err(e);
                }
            };
            if let Err(e) = install_one_signal(
                libc::SIGFPE,
                fpe_handler as *const () as usize,
                &PREV_SIGFPE_ACTION,
                &PREV_SIGFPE_ACTION_READY,
            ) {
                libc::sigaction(libc::SIGILL, &prev_ill, ptr::null_mut());
                libc::sigaction(libc::SIGSEGV, &prev_segv, ptr::null_mut());
                return Err(e);
            }
            Ok(())
        }
    });
    if let Err(err) = res {
        return Err(MemoryError::SignalSetupFailed(err));
    }
    ensure_thread_alt_stack()
}

/// Async-signal-safe lookup of the [`CodeRange`] containing `rip`.
#[inline]
unsafe fn find_code_range(frame_ptr: *mut TrapFrame, rip: u64) -> Option<CodeRange> {
    // SAFETY: Caller guarantees `frame_ptr` is the active thread-local `TrapFrame`.
    let code_ranges = unsafe { (*frame_ptr).code_ranges };
    // SAFETY: Caller guarantees `frame_ptr` is the active thread-local `TrapFrame`.
    let code_range_count = unsafe { (*frame_ptr).code_range_count };
    if code_ranges.is_null() {
        return None;
    }
    for i in 0..code_range_count {
        // SAFETY: `code_ranges` points to `code_range_count` initialized `CodeRange` entries.
        let r = unsafe { *code_ranges.add(i) };
        if rip >= r.start && rip < r.end {
            return Some(r);
        }
    }
    None
}

/// Async-signal-safe binary search over a sorted `TrapSite` table.
#[inline]
unsafe fn lookup_trap_site(table: *const TrapSite, count: usize, rel_pc: u32) -> Option<u8> {
    if table.is_null() || count == 0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: Caller guarantees `table` points to `count` sorted `TrapSite` entries and `mid < count`.
        let entry = unsafe { *table.add(mid) };
        if entry.pc_off < rel_pc {
            lo = mid + 1;
        } else if entry.pc_off > rel_pc {
            hi = mid;
        } else {
            return Some(entry.trap_code);
        }
    }
    None
}

/// Redirects `ucontext_t` to `TrapFrame::recover_rip` with `rax = trap_code`.
#[inline]
unsafe fn redirect_to_trap_frame(
    frame_ptr: *mut TrapFrame,
    uc: &mut libc::ucontext_t,
    code: u64,
    fuel_in_r13: bool,
) {
    // SAFETY: Caller guarantees `frame_ptr` and `uc` are valid signal-frame pointers for the active JIT call.
    unsafe {
        if fuel_in_r13 {
            let live_r13 = uc.uc_mcontext.gregs[libc::REG_R13 as usize];
            (*frame_ptr).trapped_fuel = live_r13.max(0) as u64;
            (*frame_ptr).trapped_fuel_kind = TrappedFuelKind::ExactR13;
        } else if code == TrapCode::MemoryOutOfBounds as u64 {
            // Cranelift leaf-loop functions cache the active fuel slice in an
            // SSA register; signal Store::call_func to forfeit the active slice
            // on OOB SIGSEGV so leaf loops cannot bypass metering (explicit traps
            // such as `unreachable`, `div`, and `fcvt` call `flush_fuel()` first).
            (*frame_ptr).trapped_fuel_kind = TrappedFuelKind::ForfeitSlice;
        } else {
            (*frame_ptr).trapped_fuel_kind = TrappedFuelKind::None;
        }
        (*frame_ptr).active = 0;
        uc.uc_mcontext.gregs[libc::REG_RAX as usize] = code as i64;
        uc.uc_mcontext.gregs[libc::REG_RSP as usize] = (*frame_ptr).saved_rsp as i64;
        uc.uc_mcontext.gregs[libc::REG_RBP as usize] = (*frame_ptr).saved_rbp as i64;
        uc.uc_mcontext.gregs[libc::REG_RBX as usize] = (*frame_ptr).saved_rbx as i64;
        uc.uc_mcontext.gregs[libc::REG_R12 as usize] = (*frame_ptr).saved_r12 as i64;
        uc.uc_mcontext.gregs[libc::REG_R13 as usize] = (*frame_ptr).saved_r13 as i64;
        uc.uc_mcontext.gregs[libc::REG_R14 as usize] = (*frame_ptr).saved_r14 as i64;
        uc.uc_mcontext.gregs[libc::REG_R15 as usize] = (*frame_ptr).saved_r15 as i64;
        uc.uc_mcontext.gregs[libc::REG_RIP as usize] = (*frame_ptr).recover_rip as i64;
    }
}

/// Chains an unrecognized signal to its prior action or restores default and re-raises.
unsafe fn chain_prev_signal(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
    prev_ready: &AtomicBool,
    prev_action: &PrevSigAction,
) {
    // SAFETY: Invoked inside signal handler with kernel-supplied `info`/`uctx` and saved prior `sigaction`.
    unsafe {
        let is_sync_fault = !info.is_null() && (*info).si_code > 0;
        if prev_ready.load(Ordering::Acquire) {
            let old = prev_action.load();
            let handler_addr = old.sa_sigaction;
            let is_custom_handler =
                handler_addr != 0 && handler_addr != libc::SIG_DFL && handler_addr != libc::SIG_IGN;
            if is_custom_handler {
                if (old.sa_flags & libc::SA_RESETHAND) != 0 {
                    let mut dfl: libc::sigaction = std::mem::zeroed();
                    dfl.sa_sigaction = libc::SIG_DFL;
                    libc::sigemptyset(&mut dfl.sa_mask);
                    libc::sigaction(sig, &dfl, ptr::null_mut());
                }
                let mut saved_mask: libc::sigset_t = std::mem::zeroed();
                let masked =
                    libc::pthread_sigmask(libc::SIG_BLOCK, &old.sa_mask, &mut saved_mask) == 0;
                if (old.sa_flags & libc::SA_SIGINFO) != 0 {
                    let prev: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                        std::mem::transmute(handler_addr);
                    prev(sig, info, uctx);
                } else {
                    let prev: extern "C" fn(libc::c_int) = std::mem::transmute(handler_addr);
                    prev(sig);
                }
                if masked {
                    libc::pthread_sigmask(libc::SIG_SETMASK, &saved_mask, ptr::null_mut());
                }
                return;
            }
            if handler_addr == libc::SIG_IGN && !is_sync_fault {
                return;
            }
        }
        let mut dfl: libc::sigaction = std::mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut dfl.sa_mask);
        libc::sigaction(sig, &dfl, ptr::null_mut());

        let mut unblock: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut unblock);
        libc::sigaddset(&mut unblock, sig);
        libc::pthread_sigmask(libc::SIG_UNBLOCK, &unblock, ptr::null_mut());
        if !is_sync_fault {
            libc::raise(sig);
        }
        // For synchronous hardware faults (`si_code > 0`), returning with `SIG_DFL`
        // re-executes the faulting instruction and preserves exact `rip`/`si_addr`.
    }
}

/// Recovers a `SIGILL` (`ud2`) or `SIGFPE` (`idiv`/`div`) trap recorded in the
/// active `CodeRange`'s sorted `TrapSite` table.
unsafe fn try_recover_table_trap(uctx: *mut libc::c_void) -> bool {
    let frame_ptr = ACTIVE_TRAP_FRAME
        .try_with(|slot| slot.load(Ordering::Relaxed))
        .unwrap_or(ptr::null_mut());
    if !frame_ptr.is_null() && !uctx.is_null() {
        // SAFETY: `frame_ptr` is the active thread-local `TrapFrame` installed by `TrapFrameGuard`.
        let active = unsafe { (*frame_ptr).active };
        if active != 0 {
            // SAFETY: Kernel passes a valid `ucontext_t` pointer to `SA_SIGINFO` signal handlers.
            let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
            let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
            // SAFETY: `frame_ptr` is active and its `code_ranges` slice is valid for the JIT call lifetime.
            if let Some(range) = unsafe { find_code_range(frame_ptr, rip) }
                && let Ok(rel_pc) = u32::try_from(rip - range.start)
                && let Some(code) =
                    // SAFETY: `range.trap_table` points to `range.trap_count` sorted `TrapSite` entries.
                    unsafe { lookup_trap_site(range.trap_table, range.trap_count, rel_pc) }
            {
                // SAFETY: Faulting PC matched a compiled trap site inside the active `TrapFrame`.
                unsafe {
                    redirect_to_trap_frame(frame_ptr, uc, u64::from(code), range.fuel_in_r13 != 0);
                }
                return true;
            }
        }
    }
    false
}

unsafe extern "C" fn ill_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
) {
    // SAFETY: `uctx` is the kernel-provided `ucontext_t` for this `SIGILL` delivery.
    if unsafe { try_recover_table_trap(uctx) } {
        return;
    }
    // SAFETY: Unhandled `SIGILL` chains to the saved prior handler or restores default disposition.
    unsafe {
        chain_prev_signal(
            sig,
            info,
            uctx,
            &PREV_SIGILL_ACTION_READY,
            &PREV_SIGILL_ACTION,
        );
    }
}

unsafe extern "C" fn fpe_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
) {
    // SAFETY: `uctx` is the kernel-provided `ucontext_t` for this `SIGFPE` delivery.
    if unsafe { try_recover_table_trap(uctx) } {
        return;
    }
    // SAFETY: Unhandled `SIGFPE` chains to the saved prior handler or restores default disposition.
    unsafe {
        chain_prev_signal(
            sig,
            info,
            uctx,
            &PREV_SIGFPE_ACTION_READY,
            &PREV_SIGFPE_ACTION,
        );
    }
}

unsafe extern "C" fn segv_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
) {
    let frame_ptr = ACTIVE_TRAP_FRAME
        .try_with(|slot| slot.load(Ordering::Relaxed))
        .unwrap_or(ptr::null_mut());
    if !frame_ptr.is_null() && !uctx.is_null() && !info.is_null() {
        // Access `TrapFrame` strictly via raw pointers (never forming `&mut TrapFrame`)
        // so unrelated recoverable host faults cannot alias live Rust references.
        // SAFETY: `frame_ptr` is the live thread-local `TrapFrame` installed by `TrapFrameGuard`.
        let active = unsafe { (*frame_ptr).active };
        if active != 0 {
            // SAFETY: Kernel passes a valid `ucontext_t` pointer to `SA_SIGINFO` signal handlers.
            let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
            let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
            // SAFETY: Kernel passes a valid `siginfo_t` pointer (`!info.is_null()` checked above).
            let fault_addr = unsafe { (*info).si_addr() as u64 };

            // Only recover faults whose faulting instruction lies strictly inside
            // registered JIT/AOT code so Rust/libc frames (and mutex guards/allocators)
            // are never skipped by nonlocal recovery.
            // SAFETY: `frame_ptr` is active and its `code_ranges` pointer is valid for the JIT call.
            if let Some(range) = unsafe { find_code_range(frame_ptr, rip) } {
                // SAFETY: `frame_ptr` is the active `TrapFrame`.
                let stack_guard_start = unsafe { (*frame_ptr).stack_guard_start };
                // SAFETY: `frame_ptr` is the active `TrapFrame`.
                let stack_guard_end = unsafe { (*frame_ptr).stack_guard_end };
                let in_stack_guard = stack_guard_start != 0
                    && fault_addr >= stack_guard_start
                    && fault_addr < stack_guard_end;

                // SAFETY: `frame_ptr` is the active `TrapFrame`.
                let mem_slabs = unsafe { (*frame_ptr).mem_slabs };
                // SAFETY: `frame_ptr` is the active `TrapFrame`.
                let mem_slab_count = unsafe { (*frame_ptr).mem_slab_count };
                let trap_code = if in_stack_guard {
                    Some(TrapCode::CallStackExhausted as u64)
                } else if !mem_slabs.is_null() {
                    let mut in_mem_slab = false;
                    for i in 0..mem_slab_count {
                        // SAFETY: `frame_ptr` is the active `TrapFrame` on this thread, whose
                        // `mem_slabs` array stays live for `mem_slab_count` entries for the call.
                        let s = unsafe { *mem_slabs.add(i) };
                        if s.start != 0 && fault_addr >= s.start && fault_addr < s.end {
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
                    // SAFETY: Faulting PC and address match a registered JIT trap inside the active `TrapFrame`.
                    unsafe {
                        redirect_to_trap_frame(frame_ptr, uc, code, range.fuel_in_r13 != 0);
                    }
                    return;
                }
            }
        }
    }

    // Not a recognized guest fault: chain to the previously installed handler
    // (preserving embedder handlers and Rust's stack-overflow reporting), or
    // restore default disposition, unblock the signal, and re-raise so host
    // faults terminate immediately and never go masked.
    // SAFETY: Unhandled `SIGSEGV` chains to the saved prior handler or restores default disposition.
    unsafe {
        chain_prev_signal(sig, info, uctx, &PREV_SIGACTION_READY, &PREV_SIGACTION);
    }
}

/// Compiled trampolines for entering JIT code and unwinding traps / exceptions.
struct Trampolines {
    _arena: CodeArena,
    enter: EnterJitFn,
    enter_ret_addr: u64,
    raise: RaiseTrapFn,
    resume_catch: ResumeCatchFn,
}

// SAFETY: Function pointers live inside the immutable `CodeArena`.
unsafe impl Send for Trampolines {}
// SAFETY: `Trampolines` holds immutable W^X executable trampoline code and function pointers.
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

/// Exception handler resume trampoline: restores a catching JIT frame's pinned
/// registers (`rbp`, `rsp`, `rbx = vmctx`, `r12 = mem0`, `r13 = fuel`) and jumps
/// directly to `handler_rip`.
pub(crate) type ResumeCatchFn = unsafe extern "C" fn(
    handler_rip: u64,
    frame_rbp: u64,
    frame_rsp: u64,
    vmctx: u64,
    mem0: u64,
    fuel: u64,
) -> !;

fn trampolines() -> &'static Trampolines {
    static TRAMPOLINES: OnceLock<Trampolines> = OnceLock::new();
    TRAMPOLINES.get_or_init(build_trampolines)
}

fn build_trampolines() -> Trampolines {
    use crate::runtime::{StoreRuntime, VmCtx};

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

    // Load first 6 scalar call arguments from store_rt.call_args[i] (16-byte ValSlot stride) into rdi..r9.
    asm.load64(Reg::R10, Reg::Rbx, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        Reg::R10,
        Reg::R10,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    asm.load64(Reg::Rdi, Reg::R10, 0);
    asm.load64(Reg::Rsi, Reg::R10, 16);
    asm.load64(Reg::Rdx, Reg::R10, 32);
    asm.load64(Reg::Rcx, Reg::R10, 48);
    asm.load64(Reg::R8, Reg::R10, 64);
    asm.load64(Reg::R9, Reg::R10, 80);

    // Invoke compiled WASM function.
    let enter_ret_lbl = asm.label();
    asm.call_r(Reg::R11);
    asm.bind(enter_ret_lbl);

    // Normal return: store primary return value `rax` to store_rt.call_rets[0]
    // and save remaining fuel. Works even if callee tail-called another instance
    // because all instances in a Store share the same `store_rt`.
    asm.load64(Reg::R11, Reg::Rbx, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        Reg::R10,
        Reg::R11,
        offset_of!(StoreRuntime, call_rets) as i32,
    );
    asm.store64(Reg::R10, 0, Reg::Rax);
    asm.store64(
        Reg::R11,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        Reg::R13,
    );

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

    // -----------------------------------------------------------------------
    // 3. resume_catch(rdi=rip, rsi=rbp, rdx=rsp, rcx=vmctx, r8=mem0, r9=fuel) -> !
    // -----------------------------------------------------------------------
    let resume_catch_lbl = asm.label();
    asm.bind(resume_catch_lbl);
    asm.mov_rr64(Reg::Rbp, Reg::Rsi);
    asm.mov_rr64(Reg::Rsp, Reg::Rdx);
    asm.mov_rr64(Reg::Rbx, Reg::Rcx);
    asm.mov_rr64(Reg::R12, Reg::R8);
    asm.mov_rr64(Reg::R13, Reg::R9);
    asm.jmp_r(Reg::Rdi);

    let enter_off = CodeOffset(asm.label_offset(enter_lbl).expect("bound enter"));
    let enter_ret_off = CodeOffset(asm.label_offset(enter_ret_lbl).expect("bound enter_ret"));
    let raise_off = CodeOffset(asm.label_offset(raise_lbl).expect("bound raise"));
    let resume_catch_off = CodeOffset(
        asm.label_offset(resume_catch_lbl)
            .expect("bound resume_catch"),
    );
    let code = asm.try_finish().expect("valid trap enter_jit stub");
    let arena = CodeArena::publish(code).expect("publish trap trampolines");

    // SAFETY: Emitted trampolines strictly follow SysV x86-64 ABI.
    let enter: EnterJitFn = unsafe { arena.fn_ptr(enter_off) };
    let enter_ret_addr = arena.ptr_at(enter_ret_off) as usize as u64;
    // SAFETY: `raise_off` points to the emitted `RaiseTrapFn` machine code inside `arena`.
    let raise: RaiseTrapFn = unsafe { arena.fn_ptr(raise_off) };
    // SAFETY: `resume_catch_off` points to the emitted `ResumeCatchFn` machine code inside `arena`.
    let resume_catch: ResumeCatchFn = unsafe { arena.fn_ptr(resume_catch_off) };
    Trampolines {
        _arena: arena,
        enter,
        enter_ret_addr,
        raise,
        resume_catch,
    }
}

/// Returns the compiled JIT entry trampoline pointer.
#[inline]
pub(crate) fn enter_jit_fn() -> EnterJitFn {
    trampolines().enter
}

/// Returns the exact return address pushed onto the stack by `enter_jit_fn`'s
/// `call r11` instruction, serving as the unwinding boundary for JIT exceptions.
#[inline]
pub(crate) fn enter_jit_ret_addr() -> u64 {
    trampolines().enter_ret_addr
}

/// Restores a catching JIT frame's pinned registers and jumps directly to its
/// `try_table` catch target label.
///
/// # Safety
/// All register values must describe a live JIT frame above the current stack
/// pointer inside the active `enter_jit_fn` invocation with no intervening Rust
/// frames requiring unwinding.
#[inline]
pub(crate) unsafe fn resume_catch(
    handler_rip: u64,
    frame_rbp: u64,
    frame_rsp: u64,
    vmctx: u64,
    mem0: u64,
    fuel: u64,
) -> ! {
    // SAFETY: Caller guarantees `handler_rip`, `frame_rbp`, `frame_rsp`, `vmctx`, and `mem0`
    // describe a valid live JIT catch frame on the current stack.
    unsafe { (trampolines().resume_catch)(handler_rip, frame_rbp, frame_rsp, vmctx, mem0, fuel) }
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
        ACTIVE_TRAP_FRAME.with(|slot| slot.load(Ordering::Relaxed))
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

    #[test]
    fn alt_signal_stack_installs_and_restores_previous_stack_on_drop() {
        let handle = std::thread::spawn(|| {
            ensure_thread_alt_stack().expect("install thread alt stack");
            assert!(ALT_STACK_READY.with(Cell::get));
            // SAFETY: `libc::stack_t` is a plain C struct valid when zero-initialized.
            let mut active: libc::stack_t = unsafe { std::mem::zeroed() };
            // SAFETY: Querying current thread's `sigaltstack` into valid writable `active`.
            assert_eq!(unsafe { libc::sigaltstack(ptr::null(), &mut active) }, 0);
            assert_eq!(active.ss_flags & libc::SS_DISABLE, 0);
            assert!(active.ss_size >= 64 * 1024);
        });
        handle.join().expect("thread exits cleanly");
    }

    #[test]
    fn sigill_handler_recovers_cranelift_ud2_trap_without_clobbering_fuel() {
        use crate::runtime::{ResolvedFunc, StoreRuntime, ValSlot, VmCtx};

        install_signal_handler().expect("install SIGSEGV+SIGILL handlers");

        // Publish a tiny RX code snippet: `mov r13, 0x123456789abcdef0; ud2; ret`
        // (simulating Cranelift using `r13` as a scratch callee-saved reg before `ud2`).
        let mut asm = Asm::with_capacity(64);
        asm.mov_ri64(Reg::R13, 0x1234_5678_9abc_def0);
        let ud2_off = asm.pos() as u32;
        asm.ud2();
        asm.ret();
        let code = asm.try_finish().expect("valid snippet");
        let arena = CodeArena::publish(code).expect("publish RX arena");

        let traps = [
            TrapSite::new(0, TrapCode::Unreachable as u8),
            TrapSite::new(ud2_off, TrapCode::IntegerDivideByZero as u8),
            TrapSite::new(ud2_off + 2, TrapCode::IntegerOverflow as u8),
        ];
        let ranges = [CodeRange {
            start: arena.base() as u64,
            end: arena.end() as u64,
            trap_table: traps.as_ptr(),
            trap_count: traps.len(),
            fuel_in_r13: 0,
            _pad: [0; 7],
        }];

        let mut frame = TrapFrame {
            code_ranges: ranges.as_ptr(),
            code_range_count: ranges.len(),
            ..TrapFrame::default()
        };
        let mut call_args = [ValSlot::ZERO; 6];
        let mut call_rets = [ValSlot::ZERO; 1];
        let mut store_rt = StoreRuntime {
            call_args: call_args.as_mut_ptr(),
            call_rets: call_rets.as_mut_ptr(),
            fuel_remaining: 777,
            fuel_budget: u64::MAX,
            fuel_slice: u64::MAX,
            fuel_yield_hook: None,
            yield_user_data: ptr::null_mut(),
            trap_frame: &raw mut frame,
            stack_limit: 0,
            cancelled: ptr::null(),
            indirect_target: ResolvedFunc::null(),
            store: ptr::null_mut(),
            fuel_granted: 0,
            funcs_ptr: ptr::null(),
            funcs_len: 0,
            gc_safepoint_rbp: 0,
            gc_safepoint_pc: 0,
            epoch_interrupt: ptr::null(),
        };
        let mut vmctx = VmCtx {
            store_rt: &raw mut store_rt,
            helpers: ptr::null(),
            memories: ptr::null(),
            globals: ptr::null(),
            func_addrs: ptr::null(),
            import_targets: ptr::null(),
            mem0_base: ptr::null_mut(),
            instance_id: 0,
            tables: ptr::null(),
            type_ids: ptr::null(),
        };

        let code_ret = {
            let _guard = TrapFrameGuard::activate(&raw mut frame);
            // SAFETY: Test invokes a valid 2-byte `ud2` JIT stub under an active `TrapFrameGuard`.
            unsafe {
                enter_jit_fn()(
                    &raw mut frame,
                    (&raw mut vmctx).cast(),
                    arena.base(),
                    ptr::null_mut(),
                    777,
                )
            }
        };
        assert_eq!(code_ret, TrapCode::IntegerDivideByZero as u64);
        assert_eq!(
            frame.trapped_fuel_kind,
            TrappedFuelKind::None,
            "Cranelift range (fuel_in_r13 == 0) must NOT read r13 as guest fuel"
        );
        assert_eq!(store_rt.fuel_remaining, 777);
    }
}
